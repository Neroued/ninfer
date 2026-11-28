#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/moe_ep.h"
#include "ops/moe/ep_fixture.h"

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

namespace {
using namespace ninfer;
namespace ep = test::moe_ep;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

// Simulates a 2-rank EP cluster IN-PROCESS on 1 GPU executing the exact same 7-step GPU kernel
// pipeline as EagerVarlenMoeBackend (ep_count_dispatch -> host metadata exchange -> ep_pack_dispatch
// -> variable P2P copy -> chunked ep_unpack_group_chunk + Tensor Core ops::grouped_expert_swiglu +
// ep_accumulate_partial -> ep_cast_partial_bf16 -> return P2P copy -> ep_combine_outputs), and
// verifies exact numerical match against single-GPU routed_swiglu(side0) + routed_swiglu(side1)!
void run_ep2_simulation(DeviceContext& device, bool fp8, ops::EpWireCompression comp,
                        std::uint32_t t0, std::uint32_t t1, std::uint32_t chunk_routes,
                        bool use_native_routed = false) {
    constexpr std::uint32_t kEp = 2;
    ep::Weights w0(device.device(), ep::Placement::Interleaved, 0, fp8);
    ep::Weights w1(device.device(), ep::Placement::Interleaved, 1, fp8);
    w0.publish(0, false);
    w1.publish(0, false);
    const auto profile = w0.profile();
    std::array<ops::CudaSwiGLUExperts, kEp> experts{w0.experts(), w1.experts()};
    std::array<ep::Weights*, kEp> wptrs{&w0, &w1};

    // Owner table: even experts -> rank 0, odd experts -> rank 1 (Interleaved placement).
    std::vector<std::int32_t> owner_h(ep::E);
    for (int e = 0; e < ep::E; ++e) owner_h[e] = e % 2;
    DeviceBuffer owner_dev(device.device(), owner_h.size() * sizeof(std::int32_t));
    owner_dev.copy_from_host(owner_h.data(), owner_dev.size());

    std::array<std::uint32_t, kEp> toks{t0, t1};
    const std::uint32_t max_tok = std::max({t0, t1, 1U});
    std::mt19937 rng((fp8 ? 500 : 100) + int(comp) * 31 + t0 * 7 + t1 * 13 + chunk_routes);
    std::uniform_real_distribution<float> xdist(-0.7f, 0.7f);
    std::uniform_real_distribution<float> cdist(0.05f, 0.25f);

    void* guarded = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(guarded != MAP_FAILED, "mmap PROT_NONE");

    const std::size_t tok_wire  = ops::ep_wire_token_bytes(ep::H, comp);
    const std::size_t peer_cap  = ops::ep_align16(
        std::max(ops::ep_align16(std::size_t(max_tok) * tok_wire) +
                     ops::ep_align16(std::size_t(max_tok) * ep::K * sizeof(ops::EpWireRoute)),
                 ops::ep_align16(std::size_t(max_tok) * ep::H * 2U)));

    struct RankState {
        std::vector<__nv_bfloat16> x_h;
        std::vector<std::int32_t> rids_h;
        std::vector<float> rw_h;
        DeviceBuffer x_dev, rids_dev, rw_dev, out_dev;
        DeviceBuffer meta_dev, peer_tok_idx, uniq_to_tok, peer_cur;
        DeviceBuffer send_buf, recv_buf, partial_sum;
        DeviceBuffer counts, offsets, cursors;
        DeviceBuffer p_dest_u, p_weight, p_src_p, p_src_u, x_packed, y_packed, grouped_ws;
        DeviceBuffer tok_cur, recv_rids, recv_rw, x_recv, y_recv, routed_ws;
        std::array<std::uint32_t, kEp * 2> meta_h{};
    };

    const auto gws_bytes = std::max<std::size_t>(
        ops::grouped_expert_swiglu_workspace_capacity_bytes(profile, DType::FP32, chunk_routes), 256);
    const auto rws_bytes = std::max<std::size_t>(
        ops::routed_swiglu_workspace_capacity_bytes(profile, ops::ExpertSubsetKind::MaskOnes,
                                                    DType::BF16, ops::MoeEpilogue::Write, 1,
                                                    static_cast<std::int32_t>(kEp * max_tok)),
        256);

    std::array<std::unique_ptr<RankState>, kEp> rs;
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto s = std::make_unique<RankState>();
        const auto T = toks[r];
        s->x_dev    = DeviceBuffer(device.device(), std::max<std::size_t>(1, std::size_t(T) * ep::H * 2));
        s->rids_dev = DeviceBuffer(device.device(), std::max<std::size_t>(1, std::size_t(T) * ep::K * 4));
        s->rw_dev   = DeviceBuffer(device.device(), std::max<std::size_t>(1, std::size_t(T) * ep::K * 4));
        s->out_dev  = DeviceBuffer(device.device(), std::max<std::size_t>(1, std::size_t(T) * ep::H * 2));
        if (T > 0) {
            s->x_h.resize(std::size_t(T) * ep::H);
            for (auto& v : s->x_h) v = __float2bfloat16(xdist(rng));
            s->x_dev.copy_from_host(s->x_h.data(), s->x_h.size() * 2);

            s->rids_h.resize(std::size_t(T) * ep::K);
            s->rw_h.resize(std::size_t(T) * ep::K);
            std::vector<int> pool(ep::E);
            std::iota(pool.begin(), pool.end(), 0);
            for (std::uint32_t t = 0; t < T; ++t) {
                float sum = 0.0f;
                for (int k = 0; k < ep::K; ++k) {
                    std::uniform_int_distribution<int> d(k, ep::E - 1);
                    std::swap(pool[k], pool[d(rng)]);
                    s->rids_h[std::size_t(t) * ep::K + k] = pool[k];
                    const float c                         = cdist(rng);
                    s->rw_h[std::size_t(t) * ep::K + k]   = c;
                    sum += c;
                }
                for (int k = 0; k < ep::K; ++k) s->rw_h[std::size_t(t) * ep::K + k] /= sum;
            }
            s->rids_dev.copy_from_host(s->rids_h.data(), s->rids_h.size() * 4);
            s->rw_dev.copy_from_host(s->rw_h.data(), s->rw_h.size() * 4);
        }
        s->meta_dev     = DeviceBuffer(device.device(), kEp * 2 * 4);
        s->peer_tok_idx = DeviceBuffer(device.device(), kEp * max_tok * 4);
        s->uniq_to_tok  = DeviceBuffer(device.device(), kEp * max_tok * 4);
        s->peer_cur     = DeviceBuffer(device.device(), kEp * 4);
        s->send_buf     = DeviceBuffer(device.device(), kEp * peer_cap);
        s->recv_buf     = DeviceBuffer(device.device(), kEp * peer_cap);
        s->partial_sum  = DeviceBuffer(device.device(), kEp * max_tok * ep::H * 4);
        s->counts       = DeviceBuffer(device.device(), ep::E * 4);
        s->offsets      = DeviceBuffer(device.device(), (ep::E + 1) * 4);
        s->cursors      = DeviceBuffer(device.device(), ep::E * 4);
        s->p_dest_u     = DeviceBuffer(device.device(), chunk_routes * 4);
        s->p_weight     = DeviceBuffer(device.device(), chunk_routes * 4);
        s->p_src_p      = DeviceBuffer(device.device(), chunk_routes * 4);
        s->p_src_u      = DeviceBuffer(device.device(), chunk_routes * 4);
        s->x_packed     = DeviceBuffer(device.device(), std::size_t(chunk_routes) * ep::H * 2);
        s->y_packed     = DeviceBuffer(device.device(), std::size_t(chunk_routes) * ep::H * 4);
        s->grouped_ws   = DeviceBuffer(device.device(), gws_bytes);
        s->tok_cur      = DeviceBuffer(device.device(), kEp * max_tok * 4);
        s->recv_rids    = DeviceBuffer(device.device(), kEp * max_tok * ep::K * 4);
        s->recv_rw      = DeviceBuffer(device.device(), kEp * max_tok * ep::K * 4);
        s->x_recv       = DeviceBuffer(device.device(), kEp * max_tok * ep::H * 2);
        s->y_recv       = DeviceBuffer(device.device(), kEp * max_tok * ep::H * 2);
        s->routed_ws    = DeviceBuffer(device.device(), rws_bytes);
        rs[r]           = std::move(s);
    }

    auto cuda = device.execution_view();

    // Step 2: ep_count_dispatch on each rank (T==0 passes PROT_NONE route_ids!).
    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto& s = *rs[r];
        const auto* rids_ptr =
            toks[r] > 0 ? static_cast<const std::int32_t*>(s.rids_dev.data())
                        : static_cast<const std::int32_t*>(guarded);
        ops::ep_count_dispatch(rids_ptr, static_cast<const std::int32_t*>(owner_dev.data()), 0,
                               toks[r], ep::K, kEp, static_cast<std::uint32_t*>(s.meta_dev.data()),
                               static_cast<std::int32_t*>(s.peer_tok_idx.data()),
                               static_cast<std::int32_t*>(s.uniq_to_tok.data()), cuda);
    }
    device.synchronize();
    for (std::uint32_t r = 0; r < kEp; ++r)
        rs[r]->meta_dev.copy_to_host(rs[r]->meta_h.data(), rs[r]->meta_dev.size());

    // Step 3 & 4: Pack + simulated varlen All-to-All dispatch (0 bytes for zero-token peers!).
    std::array<ops::EpPeerRecvTable, kEp> recv_tables{};
    std::array<std::uint32_t, kEp> total_recv_u{}, total_recv_r{};
    std::array<std::array<std::size_t, kEp>, kEp> send_bytes{};

    for (std::uint32_t r = 0; r < kEp; ++r) {
        auto& s = *rs[r];
        ops::EpPeerPackTable pack_table{};
        auto* send_base = static_cast<std::byte*>(s.send_buf.data());
        auto* recv_base = static_cast<std::byte*>(s.recv_buf.data());
        for (std::uint32_t p = 0; p < kEp; ++p) {
            const auto su   = s.meta_h[p];
            const auto sr   = s.meta_h[kEp + p];
            const auto st_b = ops::ep_align16(std::size_t(su) * tok_wire);
            const auto sr_b = ops::ep_align16(std::size_t(sr) * sizeof(ops::EpWireRoute));
            send_bytes[r][p] = su ? (st_b + sr_b) : 0U;
            auto* dst        = (p == r) ? (recv_base + p * peer_cap) : (send_base + p * peer_cap);
            pack_table.token_dst[p]   = dst;
            pack_table.route_dst[p]   = dst + st_b;
            pack_table.send_unique[p] = su;

            const auto ru   = rs[p]->meta_h[r];
            const auto rr   = rs[p]->meta_h[kEp + r];
            const auto rt_b = ops::ep_align16(std::size_t(ru) * tok_wire);
            auto* rx_src    = recv_base + p * peer_cap;
            recv_tables[r].token_src[p]      = rx_src;
            recv_tables[r].route_src[p]      = rx_src + rt_b;
            recv_tables[r].unique_offsets[p] = total_recv_u[r];
            recv_tables[r].route_offsets[p]  = total_recv_r[r];
            total_recv_u[r] += ru;
            total_recv_r[r] += rr;
        }
        recv_tables[r].unique_offsets[kEp] = total_recv_u[r];
        recv_tables[r].route_offsets[kEp]  = total_recv_r[r];

        if (toks[r] > 0) {
            ops::ep_pack_dispatch(s.x_dev.data(), static_cast<const std::int32_t*>(s.rids_dev.data()),
                                  static_cast<const float*>(s.rw_dev.data()),
                                  static_cast<const std::int32_t*>(owner_dev.data()),
                                  static_cast<const std::int32_t*>(s.peer_tok_idx.data()),
                                  static_cast<const std::int32_t*>(s.uniq_to_tok.data()),
                                  static_cast<std::uint32_t*>(s.peer_cur.data()), pack_table, ep::H,
                                  0, toks[r], ep::K, kEp, comp, cuda);
        }
    }

    // Simulated variable_all_to_all dispatch: copy only non-zero remote buffers!
    for (std::uint32_t src = 0; src < kEp; ++src) {
        for (std::uint32_t dst = 0; dst < kEp; ++dst) {
            if (src == dst || send_bytes[src][dst] == 0) continue;
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap,
                static_cast<const std::byte*>(rs[src]->send_buf.data()) + dst * peer_cap,
                send_bytes[src][dst], cudaMemcpyDeviceToDevice, cuda.stream()));
        }
    }

    // Step 5 & 6 & 7: Execute either native single-pass routed_swiglu(MaskOnes) or chunked grouped_expert_swiglu.
    std::array<ops::EpPeerReturnTable, kEp> ret_tables{};
    if (use_native_routed) {
        for (std::uint32_t r = 0; r < kEp; ++r) {
            auto& s = *rs[r];
            if (total_recv_u[r] == 0) continue;
            ops::ep_unpack_routed_tokens(
                recv_tables[r], kEp, ep::H, ep::K, total_recv_u[r], total_recv_r[r], comp,
                static_cast<std::uint32_t*>(s.tok_cur.data()), s.x_recv.data(),
                static_cast<std::int32_t*>(s.recv_rids.data()),
                static_cast<float*>(s.recv_rw.data()), cuda);
            Tensor xt(MemorySpan{s.x_recv.data(), std::size_t(total_recv_u[r]) * ep::H * 2,
                                 device.device()},
                      DType::BF16, {ep::H, static_cast<std::int32_t>(total_recv_u[r])});
            Tensor yt(MemorySpan{s.y_recv.data(), std::size_t(total_recv_u[r]) * ep::H * 2,
                                 device.device()},
                      DType::BF16, {ep::H, static_cast<std::int32_t>(total_recv_u[r])});
            Tensor rids_t(MemorySpan{s.recv_rids.data(),
                                     std::size_t(total_recv_u[r]) * ep::K * 4, device.device()},
                          DType::I32, {ep::K, static_cast<std::int32_t>(total_recv_u[r])});
            Tensor rw_t(MemorySpan{s.recv_rw.data(), std::size_t(total_recv_u[r]) * ep::K * 4,
                                   device.device()},
                        DType::FP32, {ep::K, static_cast<std::int32_t>(total_recv_u[r])});
            MemoryArena rws(s.routed_ws.span());
            ops::routed_swiglu(xt, profile, experts[r], {rids_t, rw_t}, wptrs[r]->subset(),
                               ops::MoeEpilogue::Write, yt, rws, cuda);
        }
        for (std::uint32_t r = 0; r < kEp; ++r) {
            auto& s = *rs[r];
            for (std::uint32_t p = 0; p < kEp; ++p) {
                ret_tables[r].send_unique[p] = s.meta_h[p];
                if (p != r)
                    ret_tables[r].recv_bf16[p] = static_cast<std::byte*>(s.recv_buf.data()) + p * peer_cap;
            }
        }
        for (std::uint32_t src = 0; src < kEp; ++src) {
            for (std::uint32_t dst = 0; dst < kEp; ++dst) {
                if (src == dst) continue;
                const auto ru = rs[dst]->meta_h[src];
                if (ru == 0) continue;
                const auto* tx_src = static_cast<const std::byte*>(rs[src]->y_recv.data()) +
                                     std::size_t(recv_tables[src].unique_offsets[dst]) * ep::H * 2;
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap, tx_src,
                    std::size_t(ru) * ep::H * 2, cudaMemcpyDeviceToDevice, cuda.stream()));
            }
        }
        for (std::uint32_t r = 0; r < kEp; ++r) {
            if (toks[r] == 0) continue;
            auto& s = *rs[r];
            ops::ep_combine_outputs_bf16(nullptr, nullptr, s.y_recv.data(),
                                         recv_tables[r].unique_offsets[r], ret_tables[r],
                                         static_cast<const std::int32_t*>(s.peer_tok_idx.data()),
                                         s.out_dev.data(), ep::H, toks[r], 0, toks[r], r, kEp,
                                         ops::MoeEpilogue::Write, cuda);
        }
    } else {
        for (std::uint32_t r = 0; r < kEp; ++r) {
            auto& s = *rs[r];
            if (total_recv_u[r] > 0)
                CUDA_CHECK(cudaMemsetAsync(s.partial_sum.data(), 0,
                                           std::size_t(total_recv_u[r]) * ep::H * 4, cuda.stream()));
            Tensor counts_t(s.counts.span(), DType::I32, {ep::E});
            Tensor offsets_t(s.offsets.span(), DType::I32, {ep::E + 1});
            MemoryArena gws(s.grouped_ws.span());
            for (std::uint32_t cb = 0; cb < total_recv_r[r]; cb += chunk_routes) {
                const auto mc = std::min(chunk_routes, total_recv_r[r] - cb);
                ops::ep_unpack_group_chunk(
                    recv_tables[r], kEp, ep::H, ep::E, cb, mc, comp,
                    static_cast<std::int32_t*>(s.counts.data()),
                    static_cast<std::int32_t*>(s.offsets.data()),
                    static_cast<std::int32_t*>(s.cursors.data()),
                    static_cast<std::uint32_t*>(s.p_dest_u.data()),
                    static_cast<float*>(s.p_weight.data()),
                    static_cast<std::uint32_t*>(s.p_src_p.data()),
                    static_cast<std::uint32_t*>(s.p_src_u.data()), s.x_packed.data(), cuda);
                Tensor xt(MemorySpan{s.x_packed.data(), std::size_t(mc) * ep::H * 2, device.device()},
                          DType::BF16, {ep::H, static_cast<std::int32_t>(mc)});
                Tensor yt(MemorySpan{s.y_packed.data(), std::size_t(mc) * ep::H * 4, device.device()},
                          DType::FP32, {ep::H, static_cast<std::int32_t>(mc)});
                ops::grouped_expert_swiglu(xt, profile, experts[r], {counts_t, offsets_t}, yt, gws, cuda);
                ops::ep_accumulate_partial(static_cast<const float*>(s.y_packed.data()),
                                           static_cast<const std::uint32_t*>(s.p_dest_u.data()),
                                           static_cast<const float*>(s.p_weight.data()),
                                           static_cast<float*>(s.partial_sum.data()), ep::H, mc, cuda);
            }
        }
        for (std::uint32_t r = 0; r < kEp; ++r) {
            auto& s = *rs[r];
            for (std::uint32_t p = 0; p < kEp; ++p) {
                ret_tables[r].send_unique[p] = s.meta_h[p];
                if (p == r) continue;
                const auto ru = rs[p]->meta_h[r];
                auto* tx_dst  = static_cast<std::byte*>(s.send_buf.data()) + p * peer_cap;
                auto* rx_dst  = static_cast<std::byte*>(s.recv_buf.data()) + p * peer_cap;
                ret_tables[r].recv_bf16[p] = rx_dst;
                if (ru > 0) {
                    ops::ep_cast_partial_bf16(
                        static_cast<const float*>(s.partial_sum.data()) +
                            std::size_t(recv_tables[r].unique_offsets[p]) * ep::H,
                        tx_dst, ep::H, ru, cuda);
                }
            }
        }
        for (std::uint32_t src = 0; src < kEp; ++src) {
            for (std::uint32_t dst = 0; dst < kEp; ++dst) {
                if (src == dst) continue;
                const auto ru = rs[dst]->meta_h[src];
                if (ru == 0) continue;
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(rs[dst]->recv_buf.data()) + src * peer_cap,
                    static_cast<const std::byte*>(rs[src]->send_buf.data()) + dst * peer_cap,
                    std::size_t(ru) * ep::H * 2, cudaMemcpyDeviceToDevice, cuda.stream()));
            }
        }
        for (std::uint32_t r = 0; r < kEp; ++r) {
            if (toks[r] == 0) continue;
            auto& s = *rs[r];
            ops::ep_combine_outputs(nullptr, nullptr, static_cast<const float*>(s.partial_sum.data()),
                                    recv_tables[r].unique_offsets[r], ret_tables[r],
                                    static_cast<const std::int32_t*>(s.peer_tok_idx.data()),
                                    s.out_dev.data(), ep::H, toks[r], 0, toks[r], r, kEp,
                                    ops::MoeEpilogue::Write, cuda);
        }
    }
    device.synchronize();

    // Verify EVERY active rank's output against single-GPU routed_swiglu(w0) + routed_swiglu(w1)!
    for (std::uint32_t r = 0; r < kEp; ++r) {
        const auto T = toks[r];
        if (T == 0) continue;
        auto& s = *rs[r];
        std::vector<__nv_bfloat16> got_bf16(std::size_t(T) * ep::H);
        s.out_dev.copy_to_host(got_bf16.data(), got_bf16.size() * 2);

        std::vector<float> ref_sum(std::size_t(T) * ep::H, 0.0f);
        Tensor xt(s.x_dev.span(), DType::BF16, {ep::H, static_cast<std::int32_t>(T)});
        ops::ExpertRoutes routes{
            Tensor(s.rids_dev.span(), DType::I32, {ep::K, static_cast<std::int32_t>(T)}),
            Tensor(s.rw_dev.span(), DType::FP32, {ep::K, static_cast<std::int32_t>(T)})};
        for (std::uint32_t side = 0; side < kEp; ++side) {
            DeviceBuffer y_side(device.device(), std::size_t(T) * ep::H * 4);
            const auto ws_b = ops::routed_swiglu_workspace_capacity_bytes(
                profile, wptrs[side]->subset().kind, DType::FP32, ops::MoeEpilogue::Write, T, T);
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

        double err2 = 0.0, ref2 = 0.0, max_diff = 0.0;
        for (std::size_t i = 0; i < ref_sum.size(); ++i) {
            const double g = __bfloat162float(got_bf16[i]);
            const double d = g - double(ref_sum[i]);
            err2 += d * d;
            ref2 += double(ref_sum[i]) * double(ref_sum[i]);
            max_diff = std::max(max_diff, std::abs(d));
        }
        const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
        std::cout << (fp8 ? "FP8   " : "NVFP4 ")
                  << (comp == ops::EpWireCompression::Bf16 ? "BF16_wire " : "FP8_wire  ")
                  << "T=(" << t0 << "," << t1 << ") chunk=" << chunk_routes << " rank=" << r
                  << " rel_l2=" << rel_l2 << " max_diff=" << max_diff << '\n';
        // BF16 wire matches routed_swiglu(side0)+routed_swiglu(side1) to pure BF16 rounding (~0.002);
        // FP8 wire adds E4M3 quantization (~0.03 on FP8 weights; up to kA4=0.25 on NVFP4 E2M1 weights).
        const double tol = (comp == ops::EpWireCompression::Bf16) ? 0.015 : (fp8 ? 0.06 : 0.25);
        require(rel_l2 < tol, "EP2 simulation rel_l2 exceeded tol: " + std::to_string(rel_l2));
    }

    munmap(guarded, 4096);
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    try {
        DeviceContext device(0);
        // 1. Asymmetric ZeroSource (T0=13, T1=0 with PROT_NONE) on NVFP4 & FP8, BF16 wire!
        run_ep2_simulation(device, false, ops::EpWireCompression::Bf16, 13, 0, 8192);
        run_ep2_simulation(device, true, ops::EpWireCompression::Bf16, 13, 0, 8192);
        // 2. Simultaneous active ranks (T0=17, T1=29) with chunking (chunk=64) on NVFP4 & FP8!
        run_ep2_simulation(device, false, ops::EpWireCompression::Bf16, 17, 29, 64);
        run_ep2_simulation(device, true, ops::EpWireCompression::Bf16, 17, 29, 64);
        // 3. FP8Group128 compressed wire mode on NVFP4 & FP8!
        run_ep2_simulation(device, false, ops::EpWireCompression::Fp8Group128, 17, 29, 8192);
        run_ep2_simulation(device, true, ops::EpWireCompression::Fp8Group128, 17, 29, 8192);
        // 4. Native single-pass ops::routed_swiglu(MaskOnes) + zero-copy BF16 return path!
        run_ep2_simulation(device, false, ops::EpWireCompression::Bf16, 13, 0, 8192, true);
        run_ep2_simulation(device, true, ops::EpWireCompression::Bf16, 13, 0, 8192, true);
        run_ep2_simulation(device, false, ops::EpWireCompression::Bf16, 17, 29, 8192, true);
        run_ep2_simulation(device, true, ops::EpWireCompression::Bf16, 17, 29, 8192, true);
        run_ep2_simulation(device, false, ops::EpWireCompression::Fp8Group128, 17, 29, 8192, true);
        run_ep2_simulation(device, true, ops::EpWireCompression::Fp8Group128, 17, 29, 8192, true);
        std::cout << "PASS: DistributedMoe EP2 GPU pipeline (grouped & native routed_swiglu, BF16/FP8 wire, ZeroSource PROT_NONE)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
