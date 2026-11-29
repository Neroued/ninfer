#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "core/platform.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/moe_ep.h"
#include "ops/moe/ep_fixture.h"
#if NINFER_TARGET_SPARK
#    include "ops/moe/clamped_ep_fixture.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace ninfer::test::moe_ep {
void launch_sim_varlen_copy(const void* src_base, const std::uint64_t* src_offset_dev,
                            void* dst_base, const std::uint64_t* src_bytes_dev,
                            std::uint64_t* dst_bytes_dev, cudaStream_t stream);
} // namespace ninfer::test::moe_ep

namespace {
using namespace ninfer;
namespace ep = test::moe_ep;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

// Simulates the FULL L2 Device-Driven MoE EP pipeline captured ONCE into a CUDA Graph and replayed
// across diverse dynamic routing patterns (balanced + padded -1 rows, ZeroSource-like all-padded,
// all-local 0B cross-rank, all-remote 100% cross-rank) WITHOUT re-capturing, verifying numerical
// accuracy against independent single-GPU routed_swiglu(side0) + routed_swiglu(side1)!
// Independent pure-C++ mathematical reference for FP8 E4M3FN (1-4-3, bias=7, max=448)
// round-to-nearest-even quantization of a single group of up to 128 BF16 elements.
float quant_dequant_fp8_e4m3fn_scalar(float v) {
    if (v == 0.0f) return 0.0f;
    const float sign = v < 0.0f ? -1.0f : 1.0f;
    float a          = std::abs(v);
    if (a >= 448.0f) return sign * 448.0f;
    // Subnormals: exponent = -6, step = 2^-9 = 1/512, range [0, 7/512]
    constexpr float kSubStep = 1.0f / 512.0f;
    if (a < 8.0f * kSubStep) {
        const float q = std::nearbyint(a / kSubStep);
        return sign * q * kSubStep;
    }
    int exp = 0;
    const float m = std::frexp(a, &exp); // a = m * 2^exp, m in [0.5, 1)
    // m * 2 in [1, 2), 3 mantissa bits -> 8 steps in [1, 2)
    const float scaled = m * 16.0f; // in [8, 16)
    const float q      = std::nearbyint(scaled);
    return sign * std::ldexp(q / 16.0f, exp);
}

std::vector<__nv_bfloat16> cpu_fp8_group128_roundtrip(const std::vector<__nv_bfloat16>& x_bf16,
                                                      std::uint32_t tokens, std::uint32_t hidden) {
    std::vector<__nv_bfloat16> out(std::size_t(tokens) * hidden);
    const std::uint32_t groups = (hidden + ops::kEpFp8GroupSize - 1U) / ops::kEpFp8GroupSize;
    for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t g = 0; g < groups; ++g) {
            const std::uint32_t h0 = g * ops::kEpFp8GroupSize;
            const std::uint32_t h1 = std::min(h0 + ops::kEpFp8GroupSize, hidden);
            float gmax             = 0.0f;
            for (std::uint32_t h = h0; h < h1; ++h)
                gmax = std::max(gmax, std::abs(__bfloat162float(x_bf16[std::size_t(t) * hidden + h])));
            const float scale = std::max(gmax / 448.0f, 1e-12f);
            const float inv   = 1.0f / scale;
            for (std::uint32_t h = h0; h < h1; ++h) {
                const float v = __bfloat162float(x_bf16[std::size_t(t) * hidden + h]);
                const float q = quant_dequant_fp8_e4m3fn_scalar(v * inv) * scale;
                out[std::size_t(t) * hidden + h] = __float2bfloat16(q);
            }
        }
    }
    return out;
}

void run_ep2_l2_graph_simulation(DeviceContext& device, bool fp8, bool zero_source_rank0 = false,
                                 ops::EpWireFormat wire_fmt = ops::EpWireFormat::Bf16) {
    constexpr std::uint32_t kEp      = 2;
    constexpr std::uint32_t kMaxTok  = 24;
    constexpr std::uint32_t kRecvCap = kEp * kMaxTok;

    ep::Weights w0(device.device(), ep::Placement::Interleaved, 0, fp8);
    ep::Weights w1(device.device(), ep::Placement::Interleaved, 1, fp8);
    w0.publish(0, false);
    w1.publish(0, false);
    const auto profile = w0.profile();
    std::array<ops::CudaSwiGLUExperts, kEp> experts{w0.experts(), w1.experts()};
    std::array<ep::Weights*, kEp> wptrs{&w0, &w1};

    std::vector<std::int32_t> owner_h(ep::E);
    for (int e = 0; e < ep::E; ++e) owner_h[e] = e % 2;
    DeviceBuffer owner_dev(device.device(), owner_h.size() * sizeof(std::int32_t));
    owner_dev.copy_from_host(owner_h.data(), owner_dev.size());

    void* guarded = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(guarded != MAP_FAILED, "mmap PROT_NONE");

    const std::size_t tok_wire = ops::ep_wire_token_bytes(ep::H, wire_fmt);
    const std::size_t peer_cap = ops::ep_align16(std::max(
        sizeof(ops::EpWireHeader) + ops::ep_align16(std::size_t(kMaxTok) * tok_wire) +
            ops::ep_align16(std::size_t(kMaxTok) * ep::K * sizeof(ops::EpWireRoute)),
        ops::ep_align16(std::size_t(kMaxTok) * ep::H * 2U)));

    const auto rws_bytes = std::max<std::size_t>(
        ops::routed_swiglu_workspace_capacity_bytes(profile, ops::ExpertSubsetKind::MaskOnes,
                                                    DType::BF16, ops::MoeEpilogue::Write, 1,
                                                    static_cast<std::int32_t>(kRecvCap)),
        256);

    struct RankState {
        DeviceBuffer x_dev, rids_dev, rw_dev, out_dev;
        DeviceBuffer meta_dev, peer_tok_idx, uniq_to_tok;
        DeviceBuffer send_buf, recv_buf;
        DeviceBuffer tok_cur, recv_rids, recv_rw, x_recv, y_recv, routed_ws;
    };

    std::array<std::unique_ptr<RankState>, kEp> rs;
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto s          = std::make_unique<RankState>();
        s->x_dev        = DeviceBuffer(device.device(), std::size_t(kMaxTok) * ep::H * 2);
        s->rids_dev     = DeviceBuffer(device.device(), std::size_t(kMaxTok) * ep::K * 4);
        s->rw_dev       = DeviceBuffer(device.device(), std::size_t(kMaxTok) * ep::K * 4);
        s->out_dev      = DeviceBuffer(device.device(), std::size_t(kMaxTok) * ep::H * 2);
        s->meta_dev     = DeviceBuffer(device.device(), sizeof(ops::EpDeviceMeta));
        s->peer_tok_idx = DeviceBuffer(device.device(), kEp * kMaxTok * 4);
        s->uniq_to_tok  = DeviceBuffer(device.device(), kEp * kMaxTok * 4);
        s->send_buf     = DeviceBuffer(device.device(), kEp * peer_cap);
        s->recv_buf     = DeviceBuffer(device.device(), kEp * peer_cap);
        s->tok_cur      = DeviceBuffer(device.device(), kRecvCap * 4);
        s->recv_rids    = DeviceBuffer(device.device(), kRecvCap * ep::K * 4);
        s->recv_rw      = DeviceBuffer(device.device(), kRecvCap * ep::K * 4);
        s->x_recv       = DeviceBuffer(device.device(), std::size_t(kRecvCap) * ep::H * 2);
        s->y_recv       = DeviceBuffer(device.device(), std::size_t(kRecvCap) * ep::H * 2);
        s->routed_ws    = DeviceBuffer(device.device(), rws_bytes);
        rs[r]           = std::move(s);
    }

    auto cuda = device.execution_view();
    const std::array<std::uint32_t, kEp> owned_cnt{zero_source_rank0 ? 0U : kMaxTok, kMaxTok};

    // Capture the entire 2-rank L2 pipeline ONCE into a CUDA Graph.
    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda.stream(), cudaStreamCaptureModeRelaxed));
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto& s       = *rs[r];
        auto* meta    = static_cast<ops::EpDeviceMeta*>(s.meta_dev.data());
        const bool zs = (owned_cnt[r] == 0);
        ops::ep_prepare_dispatch_device(
            zs ? guarded : s.x_dev.data(),
            zs ? static_cast<const std::int32_t*>(guarded)
               : static_cast<const std::int32_t*>(s.rids_dev.data()),
            zs ? static_cast<const float*>(guarded) : static_cast<const float*>(s.rw_dev.data()),
            static_cast<const std::int32_t*>(owner_dev.data()),
            static_cast<std::int32_t*>(s.peer_tok_idx.data()),
            static_cast<std::int32_t*>(s.uniq_to_tok.data()), s.send_buf.data(), s.recv_buf.data(),
            peer_cap, meta, ep::H, 0, owned_cnt[r], ep::K, r, kEp, cuda, wire_fmt);
    }
    // Simulated device-driven Dispatch A2A (rank 0 <-> rank 1).
    for (std::uint32_t src = 0; src < kEp; ++src) {
        const std::uint32_t dst = 1U - src;
        auto* src_meta          = static_cast<ops::EpDeviceMeta*>(rs[src]->meta_dev.data());
        auto* dst_meta          = static_cast<ops::EpDeviceMeta*>(rs[dst]->meta_dev.data());
        ep::launch_sim_varlen_copy(
            static_cast<const std::byte*>(rs[src]->send_buf.data()) + dst * peer_cap, nullptr,
            static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap,
            src_meta->dispatch_send_bytes + dst, dst_meta->dispatch_recv_bytes + src,
            cuda.stream());
    }
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto& s    = *rs[r];
        auto* meta = static_cast<ops::EpDeviceMeta*>(s.meta_dev.data());
        ops::ep_unpack_recv_device(
            s.recv_buf.data(), peer_cap, meta, kEp, ep::H, ep::K, kRecvCap,
            static_cast<std::uint32_t*>(s.tok_cur.data()), s.x_recv.data(),
            static_cast<std::int32_t*>(s.recv_rids.data()),
            static_cast<float*>(s.recv_rw.data()), cuda, wire_fmt);
        Tensor xt(MemorySpan{s.x_recv.data(), std::size_t(kRecvCap) * ep::H * 2, device.device()},
                  DType::BF16, {ep::H, static_cast<std::int32_t>(kRecvCap)});
        Tensor yt(MemorySpan{s.y_recv.data(), std::size_t(kRecvCap) * ep::H * 2, device.device()},
                  DType::BF16, {ep::H, static_cast<std::int32_t>(kRecvCap)});
        Tensor rids_t(MemorySpan{s.recv_rids.data(), std::size_t(kRecvCap) * ep::K * 4,
                                 device.device()},
                      DType::I32, {ep::K, static_cast<std::int32_t>(kRecvCap)});
        Tensor rw_t(MemorySpan{s.recv_rw.data(), std::size_t(kRecvCap) * ep::K * 4,
                               device.device()},
                    DType::FP32, {ep::K, static_cast<std::int32_t>(kRecvCap)});
        MemoryArena rws(s.routed_ws.span());
        ops::routed_swiglu(xt, profile, experts[r], {rids_t, rw_t}, wptrs[r]->subset(),
                           ops::MoeEpilogue::Write, yt, rws, cuda, &meta->live_recv_tokens);
    }
    // Simulated zero-copy device-driven Combine A2A (directly from y_recv + combine_send_offsets).
    for (std::uint32_t src = 0; src < kEp; ++src) {
        const std::uint32_t dst = 1U - src;
        auto* src_meta          = static_cast<ops::EpDeviceMeta*>(rs[src]->meta_dev.data());
        auto* dst_meta          = static_cast<ops::EpDeviceMeta*>(rs[dst]->meta_dev.data());
        ep::launch_sim_varlen_copy(
            rs[src]->y_recv.data(), src_meta->combine_send_offsets + dst,
            static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap,
            src_meta->combine_send_bytes + dst, dst_meta->combine_recv_bytes + src, cuda.stream());
    }
    for (std::uint32_t r = 0; r < kEp; ++r) {
        if (owned_cnt[r] == 0) continue;
        auto& s    = *rs[r];
        auto* meta = static_cast<const ops::EpDeviceMeta*>(s.meta_dev.data());
        ops::ep_combine_outputs_bf16_device(
            nullptr, s.y_recv.data(), meta, s.recv_buf.data(), peer_cap,
            static_cast<const std::int32_t*>(s.peer_tok_idx.data()), s.out_dev.data(), ep::H,
            owned_cnt[r], 0, owned_cnt[r], r, kEp, ops::MoeEpilogue::Write, cuda);
    }
    CUDA_CHECK(cudaStreamEndCapture(cuda.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));

    enum class Pattern { BalancedPadded, AllZeroRank0, AllLocal, AllRemote };
    const std::vector<Pattern> patterns =
        zero_source_rank0 ? std::vector<Pattern>{Pattern::BalancedPadded}
                          : std::vector<Pattern>{Pattern::BalancedPadded, Pattern::AllZeroRank0,
                                                 Pattern::AllLocal, Pattern::AllRemote};

    std::mt19937 rng((fp8 ? 900 : 300) + int(zero_source_rank0) * 17);
    std::uniform_real_distribution<float> xdist(-0.7f, 0.7f);
    std::uniform_real_distribution<float> cdist(0.05f, 0.25f);

    for (std::size_t round = 0; round < patterns.size(); ++round) {
        const auto pat = patterns[round];
        std::array<std::uint32_t, kEp> active{13, 19};
        if (zero_source_rank0)
            active = {0, 19};
        else if (pat == Pattern::AllZeroRank0)
            active = {0, 21};
        else if (pat == Pattern::AllLocal)
            active = {16, 12};
        else if (pat == Pattern::AllRemote)
            active = {11, 15};

        for (std::uint32_t r = 0; r < kEp; ++r) {
            if (owned_cnt[r] == 0) continue;
            auto& s = *rs[r];
            std::vector<__nv_bfloat16> x_h(std::size_t(kMaxTok) * ep::H, __float2bfloat16(0.0f));
            std::vector<std::int32_t> rids_h(std::size_t(kMaxTok) * ep::K, -1);
            std::vector<float> rw_h(std::size_t(kMaxTok) * ep::K, 0.0f);

            std::vector<int> pool;
            for (int e = 0; e < ep::E; ++e) {
                if (pat == Pattern::AllLocal && (e % 2) != int(r)) continue;
                if (pat == Pattern::AllRemote && (e % 2) == int(r)) continue;
                pool.push_back(e);
            }
            for (std::uint32_t t = 0; t < active[r]; ++t) {
                for (int h = 0; h < ep::H; ++h)
                    x_h[std::size_t(t) * ep::H + h] = __float2bfloat16(xdist(rng));
                float sum = 0.0f;
                for (int k = 0; k < ep::K; ++k) {
                    std::uniform_int_distribution<int> d(k, static_cast<int>(pool.size()) - 1);
                    std::swap(pool[k], pool[d(rng)]);
                    rids_h[std::size_t(t) * ep::K + k] = pool[k];
                    const float c                      = cdist(rng);
                    rw_h[std::size_t(t) * ep::K + k]   = c;
                    sum += c;
                }
                for (int k = 0; k < ep::K; ++k) rw_h[std::size_t(t) * ep::K + k] /= sum;
            }
            s.x_dev.copy_from_host(x_h.data(), x_h.size() * 2);
            s.rids_dev.copy_from_host(rids_h.data(), rids_h.size() * 4);
            s.rw_dev.copy_from_host(rw_h.data(), rw_h.size() * 4);
            s.out_dev.fill(0x55);
        }

        // Replay the SINGLE captured CUDA Graph without re-capturing.
        CUDA_CHECK(cudaGraphLaunch(gexec, cuda.stream()));
        device.synchronize();

        // Check device metadata invariants (trap-free overflow_flag == 0, live_recv_tokens <= kRecvCap).
        for (std::uint32_t r = 0; r < kEp; ++r) {
            ops::EpDeviceMeta meta_h{};
            rs[r]->meta_dev.copy_to_host(&meta_h, sizeof(meta_h));
            require(meta_h.overflow_flag == 0, "unexpected EP overflow_flag set");
            require(meta_h.live_recv_tokens <= kRecvCap, "live_recv_tokens exceeded kRecvCap");
        }

        // Check outputs on every active rank against independent single-GPU routed_swiglu reference.
        for (std::uint32_t r = 0; r < kEp; ++r) {
            if (owned_cnt[r] == 0) continue;
            auto& s = *rs[r];
            std::vector<__nv_bfloat16> got_bf16(std::size_t(kMaxTok) * ep::H);
            s.out_dev.copy_to_host(got_bf16.data(), got_bf16.size() * 2);

            if (active[r] > 0) {
                const auto T = active[r];
                std::vector<float> ref_sum(std::size_t(T) * ep::H, 0.0f);
                DeviceBuffer x_ref_buf;
                void* x_ref_ptr = s.x_dev.data();
                if (wire_fmt == ops::EpWireFormat::Fp8E4m3) {
                    std::vector<__nv_bfloat16> x_orig(std::size_t(T) * ep::H);
                    s.x_dev.copy_to_host(x_orig.data(), x_orig.size() * 2);
                    const auto x_q = cpu_fp8_group128_roundtrip(x_orig, T, ep::H);
                    x_ref_buf      = DeviceBuffer(device.device(), x_q.size() * 2);
                    x_ref_buf.copy_from_host(x_q.data(), x_q.size() * 2);
                    x_ref_ptr = x_ref_buf.data();
                }
                Tensor xt(MemorySpan{x_ref_ptr, std::size_t(T) * ep::H * 2, device.device()},
                          DType::BF16, {ep::H, static_cast<std::int32_t>(T)});
                ops::ExpertRoutes routes{
                    Tensor(MemorySpan{s.rids_dev.data(), std::size_t(T) * ep::K * 4,
                                      device.device()},
                           DType::I32, {ep::K, static_cast<std::int32_t>(T)}),
                    Tensor(MemorySpan{s.rw_dev.data(), std::size_t(T) * ep::K * 4, device.device()},
                           DType::FP32, {ep::K, static_cast<std::int32_t>(T)})};
                for (std::uint32_t side = 0; side < kEp; ++side) {
                    DeviceBuffer y_side(device.device(), std::size_t(T) * ep::H * 4);
                    const auto ws_b = ops::routed_swiglu_workspace_capacity_bytes(
                        profile, wptrs[side]->subset().kind, DType::FP32, ops::MoeEpilogue::Write,
                        T, T);
                    DeviceBuffer ws_d(device.device(), std::max<std::size_t>(ws_b, 256));
                    MemoryArena arena(ws_d.span());
                    Tensor yt(y_side.span(), DType::FP32, {ep::H, static_cast<std::int32_t>(T)});
                    ops::routed_swiglu(xt, profile, experts[side], routes, wptrs[side]->subset(),
                                       ops::MoeEpilogue::Write, yt, arena, cuda);
                    device.synchronize();
                    std::vector<float> part(std::size_t(T) * ep::H);
                    y_side.copy_to_host(part.data(), part.size() * 4);
                    for (std::size_t i = 0; i < ref_sum.size(); ++i) ref_sum[i] += part[i];
                }
                double err2 = 0.0, ref2 = 0.0;
                for (std::size_t i = 0; i < ref_sum.size(); ++i) {
                    const double g = __bfloat162float(got_bf16[i]);
                    const double d = g - double(ref_sum[i]);
                    err2 += d * d;
                    ref2 += double(ref_sum[i]) * double(ref_sum[i]);
                }
                const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
                const char* wname   = wire_fmt == ops::EpWireFormat::Fp8E4m3 ? "FP8_G128 " : "BF16_wire";
                std::cout << "L2_GRAPH " << (fp8 ? "FP8   " : "NVFP4 ") << wname << " "
                          << "round=" << round << " zs0=" << zero_source_rank0 << " rank=" << r
                          << " active=" << active[r] << " rel_l2=" << rel_l2 << '\n';
                const double tol = 0.015;
                require(rel_l2 < tol,
                        "L2 Graph replay rel_l2 exceeded tol: " + std::to_string(rel_l2));
            }
            // Padded rows [active[r] .. kMaxTok - 1] must be exact zeros.
            for (std::uint32_t t = active[r]; t < kMaxTok; ++t) {
                for (int h = 0; h < ep::H; ++h) {
                    const float v = __bfloat162float(got_bf16[std::size_t(t) * ep::H + h]);
                    require(v == 0.0f, "L2 Graph padded row output is non-zero");
                }
            }
        }
    }

    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    munmap(guarded, 4096);
}

#if NINFER_TARGET_SPARK
// Verifies the GLM5Next Sigmoid-routed + Clamped BlockScaled EP2 L2 CUDA Graph pipeline
// (topk_sigmoid_route -> ep_prepare_dispatch_device -> varlen A2A -> ep_unpack_recv_device
//  -> routed_swiglu(MaskOnes) -> zero-copy combine A2A -> ep_combine_outputs_bf16_device),
// including ZeroSource PROT_NONE guard, against independent single-GPU side0 + side1 reference.
void run_clamped_sigmoid_ep2_l2_graph_simulation(DeviceContext& device, bool fp8,
                                                 bool zero_source_rank0 = false) {
    namespace cep                    = test::clamped_ep;
    constexpr std::uint32_t kEp      = 2;
    constexpr std::uint32_t kMaxTok  = 16;
    constexpr std::uint32_t kRecvCap = kEp * kMaxTok;

    cep::Weights w0(device.device(), cep::Placement::Interleaved, 0, fp8);
    cep::Weights w1(device.device(), cep::Placement::Interleaved, 1, fp8);
    w0.publish(0, false);
    w1.publish(0, false);
    const auto profile = w0.profile();
    std::array<ops::CudaSwiGLUExperts, kEp> experts{w0.experts(), w1.experts()};
    std::array<cep::Weights*, kEp> wptrs{&w0, &w1};

    std::vector<std::int32_t> owner_h(cep::E);
    for (int e = 0; e < cep::E; ++e) owner_h[e] = e % 2;
    DeviceBuffer owner_dev(device.device(), owner_h.size() * sizeof(std::int32_t));
    owner_dev.copy_from_host(owner_h.data(), owner_dev.size());

    // Build BF16 router control weight [E, H] and FP32 correction bias [E].
    std::mt19937 rng((fp8 ? 1900 : 1300) + int(zero_source_rank0) * 19);
    std::uniform_real_distribution<float> wdist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> bdist(-0.15f, 0.15f);
    std::vector<__nv_bfloat16> ctrl_h(std::size_t(cep::E) * cep::H);
    for (auto& v : ctrl_h) v = __float2bfloat16(wdist(rng));
    DeviceBuffer ctrl_dev(device.device(), ctrl_h.size() * 2);
    ctrl_dev.copy_from_host(ctrl_h.data(), ctrl_dev.size());
    Weight control_w{};
    control_w.qdata         = ctrl_dev.data();
    control_w.payload_bytes = ctrl_dev.size();
    control_w.qtype         = QType::BF16;
    control_w.layout        = QuantLayout::Contiguous;
    control_w.device        = device.device();
    control_w.ndim            = 2;
    control_w.shape[0]        = cep::E;
    control_w.shape[1]        = cep::H;
    control_w.shape[2]        = 1;
    control_w.shape[3]        = 1;
    control_w.padded_shape[0] = cep::E;
    control_w.padded_shape[1] = cep::H;
    control_w.padded_shape[2] = 1;
    control_w.padded_shape[3] = 1;
    control_w.n             = cep::E;
    control_w.k             = cep::H;

    std::vector<float> bias_h(cep::E);
    for (auto& v : bias_h) v = bdist(rng);
    DeviceBuffer bias_dev(device.device(), bias_h.size() * sizeof(float));
    bias_dev.copy_from_host(bias_h.data(), bias_dev.size());
    Tensor bias_t(bias_dev.span(), DType::FP32, {cep::E});

    const ops::SigmoidRouteProfile rprof{{cep::H, cep::E, cep::K}, 2.5f, 1e-20f};

    void* guarded = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(guarded != MAP_FAILED, "mmap PROT_NONE");

    const std::size_t tok_wire = ops::ep_wire_token_bytes(cep::H);
    const std::size_t peer_cap = ops::ep_align16(std::max(
        sizeof(ops::EpWireHeader) + ops::ep_align16(std::size_t(kMaxTok) * tok_wire) +
            ops::ep_align16(std::size_t(kMaxTok) * cep::K * sizeof(ops::EpWireRoute)),
        ops::ep_align16(std::size_t(kMaxTok) * cep::H * 2U)));

    const auto route_ws_bytes =
        ops::topk_sigmoid_route_workspace_capacity_bytes(rprof, 1, static_cast<int>(kMaxTok));
    const auto routed_ws_bytes = ops::routed_swiglu_workspace_capacity_bytes(
        profile, ops::ExpertSubsetKind::MaskOnes, DType::BF16, ops::MoeEpilogue::Write, 1,
        static_cast<std::int32_t>(kRecvCap));
    const auto arena_bytes = std::max<std::size_t>({route_ws_bytes, routed_ws_bytes, 256U});

    struct RankState {
        DeviceBuffer x_dev, rids_dev, rw_dev, out_dev, valid_dev;
        DeviceBuffer meta_dev, peer_tok_idx, uniq_to_tok;
        DeviceBuffer send_buf, recv_buf;
        DeviceBuffer tok_cur, recv_rids, recv_rw, x_recv, y_recv, arena_buf;
    };

    std::array<std::unique_ptr<RankState>, kEp> rs;
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto s          = std::make_unique<RankState>();
        s->x_dev        = DeviceBuffer(device.device(), std::size_t(kMaxTok) * cep::H * 2);
        s->rids_dev     = DeviceBuffer(device.device(), std::size_t(kMaxTok) * cep::K * 4);
        s->rw_dev       = DeviceBuffer(device.device(), std::size_t(kMaxTok) * cep::K * 4);
        s->out_dev      = DeviceBuffer(device.device(), std::size_t(kMaxTok) * cep::H * 2);
        s->valid_dev    = DeviceBuffer(device.device(), sizeof(std::int32_t));
        s->meta_dev     = DeviceBuffer(device.device(), sizeof(ops::EpDeviceMeta));
        s->peer_tok_idx = DeviceBuffer(device.device(), kEp * kMaxTok * 4);
        s->uniq_to_tok  = DeviceBuffer(device.device(), kEp * kMaxTok * 4);
        s->send_buf     = DeviceBuffer(device.device(), kEp * peer_cap);
        s->recv_buf     = DeviceBuffer(device.device(), kEp * peer_cap);
        s->tok_cur      = DeviceBuffer(device.device(), kRecvCap * 4);
        s->recv_rids    = DeviceBuffer(device.device(), kRecvCap * cep::K * 4);
        s->recv_rw      = DeviceBuffer(device.device(), kRecvCap * cep::K * 4);
        s->x_recv       = DeviceBuffer(device.device(), std::size_t(kRecvCap) * cep::H * 2);
        s->y_recv       = DeviceBuffer(device.device(), std::size_t(kRecvCap) * cep::H * 2);
        s->arena_buf    = DeviceBuffer(device.device(), arena_bytes);
        rs[r]           = std::move(s);
    }

    auto cuda = device.execution_view();
    const std::array<std::uint32_t, kEp> owned_cnt{zero_source_rank0 ? 0U : kMaxTok, kMaxTok};

    // Capture the entire 2-rank Sigmoid-routed L2 pipeline ONCE into a CUDA Graph.
    cudaGraph_t graph     = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cuda.stream(), cudaStreamCaptureModeRelaxed));
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto& s       = *rs[r];
        auto* meta    = static_cast<ops::EpDeviceMeta*>(s.meta_dev.data());
        const bool zs = (owned_cnt[r] == 0);
        if (!zs) {
            Tensor xt(s.x_dev.span(), DType::BF16, {cep::H, static_cast<std::int32_t>(kMaxTok)});
            Tensor ids_t(s.rids_dev.span(), DType::I32,
                         {cep::K, static_cast<std::int32_t>(kMaxTok)});
            Tensor coef_t(s.rw_dev.span(), DType::FP32,
                          {cep::K, static_cast<std::int32_t>(kMaxTok)});
            Tensor valid_t(s.valid_dev.span(), DType::I32, {1});
            ops::ExpertRoutes routes{ids_t, coef_t};
            MemoryArena ws(s.arena_buf.span());
            ops::topk_sigmoid_route(xt, rprof, control_w, bias_t, routes,
                                    {valid_t, static_cast<std::int32_t>(kMaxTok)}, ws, cuda);
        }
        ops::ep_prepare_dispatch_device(
            zs ? guarded : s.x_dev.data(),
            zs ? static_cast<const std::int32_t*>(guarded)
               : static_cast<const std::int32_t*>(s.rids_dev.data()),
            zs ? static_cast<const float*>(guarded) : static_cast<const float*>(s.rw_dev.data()),
            static_cast<const std::int32_t*>(owner_dev.data()),
            static_cast<std::int32_t*>(s.peer_tok_idx.data()),
            static_cast<std::int32_t*>(s.uniq_to_tok.data()), s.send_buf.data(), s.recv_buf.data(),
            peer_cap, meta, cep::H, 0, owned_cnt[r], cep::K, r, kEp, cuda);
    }
    for (std::uint32_t src = 0; src < kEp; ++src) {
        const std::uint32_t dst = 1U - src;
        auto* src_meta          = static_cast<ops::EpDeviceMeta*>(rs[src]->meta_dev.data());
        auto* dst_meta          = static_cast<ops::EpDeviceMeta*>(rs[dst]->meta_dev.data());
        ep::launch_sim_varlen_copy(
            static_cast<const std::byte*>(rs[src]->send_buf.data()) + dst * peer_cap, nullptr,
            static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap,
            src_meta->dispatch_send_bytes + dst, dst_meta->dispatch_recv_bytes + src,
            cuda.stream());
    }
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto& s    = *rs[r];
        auto* meta = static_cast<ops::EpDeviceMeta*>(s.meta_dev.data());
        ops::ep_unpack_recv_device(
            s.recv_buf.data(), peer_cap, meta, kEp, cep::H, cep::K, kRecvCap,
            static_cast<std::uint32_t*>(s.tok_cur.data()), s.x_recv.data(),
            static_cast<std::int32_t*>(s.recv_rids.data()),
            static_cast<float*>(s.recv_rw.data()), cuda);
        Tensor xt(s.x_recv.span(), DType::BF16, {cep::H, static_cast<std::int32_t>(kRecvCap)});
        Tensor yt(s.y_recv.span(), DType::BF16, {cep::H, static_cast<std::int32_t>(kRecvCap)});
        Tensor rids_t(s.recv_rids.span(), DType::I32,
                      {cep::K, static_cast<std::int32_t>(kRecvCap)});
        Tensor rw_t(s.recv_rw.span(), DType::FP32, {cep::K, static_cast<std::int32_t>(kRecvCap)});
        MemoryArena ws(s.arena_buf.span());
        ops::routed_swiglu(xt, profile, experts[r], {rids_t, rw_t}, wptrs[r]->subset(),
                           ops::MoeEpilogue::Write, yt, ws, cuda, &meta->live_recv_tokens);
    }
    for (std::uint32_t src = 0; src < kEp; ++src) {
        const std::uint32_t dst = 1U - src;
        auto* src_meta          = static_cast<ops::EpDeviceMeta*>(rs[src]->meta_dev.data());
        auto* dst_meta          = static_cast<ops::EpDeviceMeta*>(rs[dst]->meta_dev.data());
        ep::launch_sim_varlen_copy(
            rs[src]->y_recv.data(), src_meta->combine_send_offsets + dst,
            static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap,
            src_meta->combine_send_bytes + dst, dst_meta->combine_recv_bytes + src, cuda.stream());
    }
    for (std::uint32_t r = 0; r < kEp; ++r) {
        if (owned_cnt[r] == 0) continue;
        auto& s    = *rs[r];
        auto* meta = static_cast<const ops::EpDeviceMeta*>(s.meta_dev.data());
        ops::ep_combine_outputs_bf16_device(
            nullptr, s.y_recv.data(), meta, s.recv_buf.data(), peer_cap,
            static_cast<const std::int32_t*>(s.peer_tok_idx.data()), s.out_dev.data(), cep::H,
            owned_cnt[r], 0, owned_cnt[r], r, kEp, ops::MoeEpilogue::Write, cuda);
    }
    CUDA_CHECK(cudaStreamEndCapture(cuda.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));

    std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);
    const std::array<std::uint32_t, kEp> active{zero_source_rank0 ? 0U : 11U, 13U};
    for (std::uint32_t r = 0; r < kEp; ++r) {
        if (owned_cnt[r] == 0) continue;
        auto& s = *rs[r];
        std::vector<__nv_bfloat16> x_h(std::size_t(kMaxTok) * cep::H, __float2bfloat16(0.0f));
        for (std::uint32_t t = 0; t < active[r]; ++t)
            for (int h = 0; h < cep::H; ++h)
                x_h[std::size_t(t) * cep::H + h] = __float2bfloat16(xdist(rng));
        const std::int32_t v = static_cast<std::int32_t>(active[r]);
        s.x_dev.copy_from_host(x_h.data(), x_h.size() * 2);
        s.valid_dev.copy_from_host(&v, sizeof(v));
        s.out_dev.fill(0x55);
    }

    CUDA_CHECK(cudaGraphLaunch(gexec, cuda.stream()));
    device.synchronize();

    for (std::uint32_t r = 0; r < kEp; ++r) {
        if (owned_cnt[r] == 0) continue;
        auto& s = *rs[r];
        std::vector<__nv_bfloat16> got_bf16(std::size_t(kMaxTok) * cep::H);
        s.out_dev.copy_to_host(got_bf16.data(), got_bf16.size() * 2);

        if (active[r] > 0) {
            const auto T = active[r];
            std::vector<float> ref_sum(std::size_t(T) * cep::H, 0.0f);
            Tensor xt(MemorySpan{s.x_dev.data(), std::size_t(T) * cep::H * 2, device.device()},
                      DType::BF16, {cep::H, static_cast<std::int32_t>(T)});
            ops::ExpertRoutes routes{
                Tensor(MemorySpan{s.rids_dev.data(), std::size_t(T) * cep::K * 4, device.device()},
                       DType::I32, {cep::K, static_cast<std::int32_t>(T)}),
                Tensor(MemorySpan{s.rw_dev.data(), std::size_t(T) * cep::K * 4, device.device()},
                       DType::FP32, {cep::K, static_cast<std::int32_t>(T)})};
            for (std::uint32_t side = 0; side < kEp; ++side) {
                DeviceBuffer y_side(device.device(), std::size_t(T) * cep::H * 4);
                const auto ws_b = ops::routed_swiglu_workspace_capacity_bytes(
                    profile, wptrs[side]->subset().kind, DType::FP32, ops::MoeEpilogue::Write, T,
                    T);
                DeviceBuffer ws_d(device.device(), std::max<std::size_t>(ws_b, 256));
                MemoryArena arena(ws_d.span());
                Tensor yt(y_side.span(), DType::FP32, {cep::H, static_cast<std::int32_t>(T)});
                ops::routed_swiglu(xt, profile, experts[side], routes, wptrs[side]->subset(),
                                   ops::MoeEpilogue::Write, yt, arena, cuda);
                device.synchronize();
                std::vector<float> part(std::size_t(T) * cep::H);
                y_side.copy_to_host(part.data(), part.size() * 4);
                for (std::size_t i = 0; i < ref_sum.size(); ++i) ref_sum[i] += part[i];
            }
            double err2 = 0.0, ref2 = 0.0;
            for (std::size_t i = 0; i < ref_sum.size(); ++i) {
                const double g = __bfloat162float(got_bf16[i]);
                const double d = g - double(ref_sum[i]);
                err2 += d * d;
                ref2 += double(ref_sum[i]) * double(ref_sum[i]);
            }
            const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
            std::cout << "L2_GRAPH SIGMOID_CLAMPED " << (fp8 ? "FP8   " : "NVFP4 ")
                      << "zs0=" << zero_source_rank0 << " rank=" << r << " active=" << active[r]
                      << " rel_l2=" << rel_l2 << '\n';
            constexpr double tol = 0.015;
            require(rel_l2 < tol,
                    "Sigmoid Clamped L2 Graph rel_l2 exceeded tol: " + std::to_string(rel_l2));
        }
        for (std::uint32_t t = active[r]; t < kMaxTok; ++t) {
            for (int h = 0; h < cep::H; ++h) {
                const float v = __bfloat162float(got_bf16[std::size_t(t) * cep::H + h]);
                require(v == 0.0f, "Sigmoid Clamped L2 Graph padded row output is non-zero");
            }
        }
    }

    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    munmap(guarded, 4096);
}
#endif

// Verifies that finalize_recv_meta_warp_kernel is 100% trap-free: when received unique tokens
// exceed recv_cap, it sets overflow_flag = 1, safely clamps live_recv_tokens == recv_cap, and
// leaves the CUDA context completely healthy (no cudaErrorIllegalInstruction from __trap()).
void test_trap_free_overflow_safety(DeviceContext& device) {
    constexpr std::uint32_t kEp      = 2;
    constexpr std::uint32_t kMaxTok  = 16;
    constexpr std::uint32_t kSmallCap = 4; // intentionally smaller than dispatched tokens
    constexpr std::uint32_t kH       = 256;
    constexpr std::uint32_t kK       = 2;

    std::vector<std::int32_t> owner_h(8, 0); // all experts owned by rank 0
    DeviceBuffer owner_dev(device.device(), owner_h.size() * sizeof(std::int32_t));
    owner_dev.copy_from_host(owner_h.data(), owner_dev.size());

    const std::size_t tok_wire = ops::ep_wire_token_bytes(kH, ops::EpWireFormat::Fp8E4m3);
    const std::size_t peer_cap = ops::ep_align16(
        sizeof(ops::EpWireHeader) + ops::ep_align16(std::size_t(kMaxTok) * tok_wire) +
        ops::ep_align16(std::size_t(kMaxTok) * kK * sizeof(ops::EpWireRoute)));

    DeviceBuffer x_dev(device.device(), std::size_t(kMaxTok) * kH * 2);
    DeviceBuffer rids_dev(device.device(), std::size_t(kMaxTok) * kK * 4);
    DeviceBuffer rw_dev(device.device(), std::size_t(kMaxTok) * kK * 4);
    DeviceBuffer meta_dev(device.device(), sizeof(ops::EpDeviceMeta));
    DeviceBuffer peer_tok_idx(device.device(), kEp * kMaxTok * 4);
    DeviceBuffer uniq_to_tok(device.device(), kEp * kMaxTok * 4);
    DeviceBuffer send_buf(device.device(), kEp * peer_cap);
    DeviceBuffer recv_buf(device.device(), kEp * peer_cap);
    DeviceBuffer tok_cur(device.device(), kSmallCap * 4);
    DeviceBuffer x_recv(device.device(), std::size_t(kSmallCap) * kH * 2);
    DeviceBuffer recv_rids(device.device(), kSmallCap * kK * 4);
    DeviceBuffer recv_rw(device.device(), kSmallCap * kK * 4);

    std::vector<__nv_bfloat16> x_h(std::size_t(kMaxTok) * kH, __float2bfloat16(0.25f));
    std::vector<std::int32_t> rids_h(std::size_t(kMaxTok) * kK);
    std::vector<float> rw_h(std::size_t(kMaxTok) * kK, 0.5f);
    for (std::uint32_t t = 0; t < kMaxTok; ++t) {
        rids_h[t * kK + 0] = 0;
        rids_h[t * kK + 1] = 1;
    }
    x_dev.copy_from_host(x_h.data(), x_h.size() * 2);
    rids_dev.copy_from_host(rids_h.data(), rids_h.size() * 4);
    rw_dev.copy_from_host(rw_h.data(), rw_h.size() * 4);
    recv_buf.fill(0);

    auto cuda  = device.execution_view();
    auto* meta = static_cast<ops::EpDeviceMeta*>(meta_dev.data());
    ops::ep_prepare_dispatch_device(
        x_dev.data(), static_cast<const std::int32_t*>(rids_dev.data()),
        static_cast<const float*>(rw_dev.data()), static_cast<const std::int32_t*>(owner_dev.data()),
        static_cast<std::int32_t*>(peer_tok_idx.data()),
        static_cast<std::int32_t*>(uniq_to_tok.data()), send_buf.data(), recv_buf.data(), peer_cap,
        meta, kH, 0, kMaxTok, kK, 0, kEp, cuda, ops::EpWireFormat::Fp8E4m3);
    // Unpack with recv_cap = 4 < 16 local unique tokens: must NOT __trap()!
    ops::ep_unpack_recv_device(recv_buf.data(), peer_cap, meta, kEp, kH, kK, kSmallCap,
                               static_cast<std::uint32_t*>(tok_cur.data()), x_recv.data(),
                               static_cast<std::int32_t*>(recv_rids.data()),
                               static_cast<float*>(recv_rw.data()), cuda,
                               ops::EpWireFormat::Fp8E4m3);
    device.synchronize();

    ops::EpDeviceMeta meta_h{};
    meta_dev.copy_to_host(&meta_h, sizeof(meta_h));
    require(meta_h.overflow_flag == 1, "overflow_flag must be set to 1 on recv_cap overflow");
    require(meta_h.live_recv_tokens == kSmallCap,
            "live_recv_tokens must clamp safely to recv_cap");
    // Verify CUDA context is still completely healthy after overflow!
    require(cudaGetLastError() == cudaSuccess, "CUDA context poisoned after overflow");
    std::cout << "TRAP_FREE_OVERFLOW_SAFETY PASS (overflow_flag=1, live_recv_tokens="
              << meta_h.live_recv_tokens << ")\n";
}

// Verifies vectorized ep_add_shared_and_epilogue_bf16_device (used by DenseAgRsReferenceBackend)
// across Write and AddResidual epilogues with validity masking.
void test_ep_add_shared_and_epilogue(DeviceContext& device) {
    constexpr std::uint32_t kH = 512;
    constexpr std::uint32_t kP = 3;
    constexpr std::uint32_t kW = 4;
    constexpr std::uint32_t kT = kP * kW;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<__nv_bfloat16> routed_h(kT * kH), shared_h(kT * kH), out_init_h(kT * kH);
    for (std::size_t i = 0; i < routed_h.size(); ++i) {
        routed_h[i]   = __float2bfloat16(dist(rng));
        shared_h[i]   = __float2bfloat16(dist(rng));
        out_init_h[i] = __float2bfloat16(dist(rng));
    }
    const std::array<std::int32_t, kP> valid_h{4, 1, 0};

    DeviceBuffer routed_d(device.device(), routed_h.size() * 2);
    DeviceBuffer shared_d(device.device(), shared_h.size() * 2);
    DeviceBuffer out_d(device.device(), out_init_h.size() * 2);
    DeviceBuffer valid_d(device.device(), valid_h.size() * sizeof(std::int32_t));
    routed_d.copy_from_host(routed_h.data(), routed_d.size());
    shared_d.copy_from_host(shared_h.data(), shared_d.size());
    valid_d.copy_from_host(valid_h.data(), valid_d.size());
    Tensor valid_t(valid_d.span(), DType::I32, {static_cast<std::int32_t>(kP)});
    const ops::MoeTokenValidity validity{valid_t, static_cast<std::int32_t>(kW)};
    auto cuda = device.execution_view();

    for (auto epil : {ops::MoeEpilogue::Write, ops::MoeEpilogue::AddResidual}) {
        out_d.copy_from_host(out_init_h.data(), out_d.size());
        ops::ep_add_shared_and_epilogue_bf16_device(routed_d.data(), shared_d.data(), out_d.data(),
                                                    kH, kT, epil, cuda, validity);
        device.synchronize();
        std::vector<__nv_bfloat16> got_h(kT * kH);
        out_d.copy_to_host(got_h.data(), got_h.size() * 2);
        for (std::uint32_t t = 0; t < kT; ++t) {
            const bool active = static_cast<std::int32_t>(t % kW) < valid_h[t / kW];
            for (std::uint32_t h = 0; h < kH; ++h) {
                const std::size_t idx = std::size_t(t) * kH + h;
                const float got       = __bfloat162float(got_h[idx]);
                float expected        = 0.0f;
                if (active) {
                    expected = __bfloat162float(routed_h[idx]) + __bfloat162float(shared_h[idx]);
                    if (epil == ops::MoeEpilogue::AddResidual)
                        expected += __bfloat162float(out_init_h[idx]);
                } else if (epil == ops::MoeEpilogue::AddResidual) {
                    expected = __bfloat162float(out_init_h[idx]);
                }
                const float exp_bf16 = __bfloat162float(__float2bfloat16(expected));
                require(std::abs(got - exp_bf16) <= 1e-4f,
                        "ep_add_shared_and_epilogue mismatch at t=" + std::to_string(t));
            }
        }
    }
    std::cout << "EP_ADD_SHARED_AND_EPILOGUE PASS (Write + AddResidual + ValidityMask)\n";
}

// Directly verifies per-128-group FP8 E4M3 wire quantization + dequantization accuracy
// inside ep_prepare_dispatch_device -> ep_unpack_recv_device on non-trivial hidden vectors
// (including odd group counts like H = 384 and standard H = 2560).
void test_fp8_wire_roundtrip_accuracy(DeviceContext& device) {
    for (std::uint32_t kH : {384U, 2560U}) {
        constexpr std::uint32_t kEp     = 2;
        constexpr std::uint32_t kMaxTok = 8;
        constexpr std::uint32_t kK      = 2;

        std::vector<std::int32_t> owner_h(8, 0);
        DeviceBuffer owner_dev(device.device(), owner_h.size() * sizeof(std::int32_t));
        owner_dev.copy_from_host(owner_h.data(), owner_dev.size());

        const std::size_t tok_wire = ops::ep_wire_token_bytes(kH, ops::EpWireFormat::Fp8E4m3);
        const std::size_t peer_cap = ops::ep_align16(
            sizeof(ops::EpWireHeader) + ops::ep_align16(std::size_t(kMaxTok) * tok_wire) +
            ops::ep_align16(std::size_t(kMaxTok) * kK * sizeof(ops::EpWireRoute)));

        DeviceBuffer x_dev(device.device(), std::size_t(kMaxTok) * kH * 2);
        DeviceBuffer rids_dev(device.device(), std::size_t(kMaxTok) * kK * 4);
        DeviceBuffer rw_dev(device.device(), std::size_t(kMaxTok) * kK * 4);
        DeviceBuffer meta_dev(device.device(), sizeof(ops::EpDeviceMeta));
        DeviceBuffer peer_tok_idx(device.device(), kEp * kMaxTok * 4);
        DeviceBuffer uniq_to_tok(device.device(), kEp * kMaxTok * 4);
        DeviceBuffer send_buf(device.device(), kEp * peer_cap);
        DeviceBuffer recv_buf(device.device(), kEp * peer_cap);
        DeviceBuffer tok_cur(device.device(), kMaxTok * 4);
        DeviceBuffer x_recv(device.device(), std::size_t(kMaxTok) * kH * 2);
        DeviceBuffer recv_rids(device.device(), kMaxTok * kK * 4);
        DeviceBuffer recv_rw(device.device(), kMaxTok * kK * 4);

        std::mt19937 rng(42 + kH);
        std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
        std::vector<__nv_bfloat16> x_h(std::size_t(kMaxTok) * kH);
        for (auto& v : x_h) v = __float2bfloat16(dist(rng));
        std::vector<std::int32_t> rids_h(std::size_t(kMaxTok) * kK, 0);
        std::vector<float> rw_h(std::size_t(kMaxTok) * kK, 0.5f);
        for (std::uint32_t t = 0; t < kMaxTok; ++t) rids_h[t * kK + 1] = 1;

        x_dev.copy_from_host(x_h.data(), x_h.size() * 2);
        rids_dev.copy_from_host(rids_h.data(), rids_h.size() * 4);
        rw_dev.copy_from_host(rw_h.data(), rw_h.size() * 4);
        recv_buf.fill(0);

        auto cuda  = device.execution_view();
        auto* meta = static_cast<ops::EpDeviceMeta*>(meta_dev.data());
        ops::ep_prepare_dispatch_device(
            x_dev.data(), static_cast<const std::int32_t*>(rids_dev.data()),
            static_cast<const float*>(rw_dev.data()),
            static_cast<const std::int32_t*>(owner_dev.data()),
            static_cast<std::int32_t*>(peer_tok_idx.data()),
            static_cast<std::int32_t*>(uniq_to_tok.data()), send_buf.data(), recv_buf.data(),
            peer_cap, meta, kH, 0, kMaxTok, kK, 0, kEp, cuda, ops::EpWireFormat::Fp8E4m3);
        ops::ep_unpack_recv_device(recv_buf.data(), peer_cap, meta, kEp, kH, kK, kMaxTok,
                                   static_cast<std::uint32_t*>(tok_cur.data()), x_recv.data(),
                                   static_cast<std::int32_t*>(recv_rids.data()),
                                   static_cast<float*>(recv_rw.data()), cuda,
                                   ops::EpWireFormat::Fp8E4m3);
        device.synchronize();

        std::vector<std::int32_t> u2t(kEp * kMaxTok);
        uniq_to_tok.copy_to_host(u2t.data(), u2t.size() * 4);
        std::vector<__nv_bfloat16> x_got(std::size_t(kMaxTok) * kH);
        x_recv.copy_to_host(x_got.data(), x_got.size() * 2);

        double err2 = 0.0, ref2 = 0.0;
        for (std::uint32_t u = 0; u < kMaxTok; ++u) {
            const std::uint32_t t = static_cast<std::uint32_t>(u2t[u]);
            for (std::uint32_t h = 0; h < kH; ++h) {
                const double r = __bfloat162float(x_h[std::size_t(t) * kH + h]);
                const double g = __bfloat162float(x_got[std::size_t(u) * kH + h]);
                err2 += (g - r) * (g - r);
                ref2 += r * r;
            }
        }
        const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
        std::cout << "FP8_G128_ROUNDTRIP H=" << kH << " rel_l2=" << rel_l2 << '\n';
        require(rel_l2 < 0.035,
                "FP8_G128 wire roundtrip rel_l2 too high: " + std::to_string(rel_l2));
    }
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    try {
        DeviceContext device(0);
        test_fp8_wire_roundtrip_accuracy(device);
        test_trap_free_overflow_safety(device);
        test_ep_add_shared_and_epilogue(device);
        // L2 Device-Driven CUDA Graph single-capture multi-replay:
        // Both BF16 and per-128-group FP8 E4M3 wire formats + active_tokens_dev compaction + ZeroSource.
        run_ep2_l2_graph_simulation(device, false, false, ops::EpWireFormat::Bf16);
        run_ep2_l2_graph_simulation(device, true, false, ops::EpWireFormat::Bf16);
        run_ep2_l2_graph_simulation(device, false, true, ops::EpWireFormat::Bf16);
        run_ep2_l2_graph_simulation(device, true, true, ops::EpWireFormat::Bf16);
        run_ep2_l2_graph_simulation(device, false, false, ops::EpWireFormat::Fp8E4m3);
        run_ep2_l2_graph_simulation(device, true, false, ops::EpWireFormat::Fp8E4m3);
        run_ep2_l2_graph_simulation(device, false, true, ops::EpWireFormat::Fp8E4m3);
        run_ep2_l2_graph_simulation(device, true, true, ops::EpWireFormat::Fp8E4m3);
#if NINFER_TARGET_SPARK
        run_clamped_sigmoid_ep2_l2_graph_simulation(device, false, false);
        run_clamped_sigmoid_ep2_l2_graph_simulation(device, true, false);
        run_clamped_sigmoid_ep2_l2_graph_simulation(device, false, true);
#endif
        std::cout << "PASS: DistributedMoe EP2 L2 CUDA Graph (BF16+FP8-G128 wire, active_tokens_dev, trap-free, DenseAgRs epilogue)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
