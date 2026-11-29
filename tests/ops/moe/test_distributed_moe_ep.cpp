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
void run_ep2_l2_graph_simulation(DeviceContext& device, bool fp8, bool zero_source_rank0 = false) {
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

    const std::size_t tok_wire = ops::ep_wire_token_bytes(ep::H);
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
            peer_cap, meta, ep::H, 0, owned_cnt[r], ep::K, r, kEp, cuda);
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
            static_cast<float*>(s.recv_rw.data()), cuda);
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
                           ops::MoeEpilogue::Write, yt, rws, cuda);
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

        // Check outputs on every active rank against independent single-GPU routed_swiglu reference.
        for (std::uint32_t r = 0; r < kEp; ++r) {
            if (owned_cnt[r] == 0) continue;
            auto& s = *rs[r];
            std::vector<__nv_bfloat16> got_bf16(std::size_t(kMaxTok) * ep::H);
            s.out_dev.copy_to_host(got_bf16.data(), got_bf16.size() * 2);

            if (active[r] > 0) {
                const auto T = active[r];
                std::vector<float> ref_sum(std::size_t(T) * ep::H, 0.0f);
                Tensor xt(MemorySpan{s.x_dev.data(), std::size_t(T) * ep::H * 2, device.device()},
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
                std::cout << "L2_GRAPH " << (fp8 ? "FP8   " : "NVFP4 ") << "BF16_wire "
                          << "round=" << round << " zs0=" << zero_source_rank0 << " rank=" << r
                          << " active=" << active[r] << " rel_l2=" << rel_l2 << '\n';
                constexpr double tol = 0.015;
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
                           ops::MoeEpilogue::Write, yt, ws, cuda);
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

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    try {
        DeviceContext device(0);
        // L2 Device-Driven CUDA Graph single-capture multi-replay (NVFP4/FP8 + ZeroSource PROT_NONE).
        run_ep2_l2_graph_simulation(device, false, false);
        run_ep2_l2_graph_simulation(device, true, false);
        run_ep2_l2_graph_simulation(device, false, true);
        run_ep2_l2_graph_simulation(device, true, true);
#if NINFER_TARGET_SPARK
        run_clamped_sigmoid_ep2_l2_graph_simulation(device, false, false);
        run_clamped_sigmoid_ep2_l2_graph_simulation(device, true, false);
        run_clamped_sigmoid_ep2_l2_graph_simulation(device, false, true);
#endif
        std::cout << "PASS: DistributedMoe EP2 L2 Device-Driven CUDA Graph pipeline (BF16 wire, ZeroSource PROT_NONE)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
