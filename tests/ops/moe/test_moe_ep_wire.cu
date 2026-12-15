#include "../common/test_support.h"
#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "../common/poison_arena.cuh"
#include "ninfer/ops/moe/ep_wire.h"
#include "common/moe/bucket_hash.h"
#include "common/numeric/math.h"
#include "common/testing/prng.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

void h2d(void* dst, const void* src, std::size_t n) {
    if (n > 0) { CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }
}
void d2h(void* dst, const void* src, std::size_t n) {
    if (n > 0) { CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }
}

// Simulated single-rank round-trip over arbitrary ep_size (all ranks simulated in host-coordinated
// loop using device kernels on a single GPU — validates exact multi-peer protocol up to ep_size=64).
void verify_ep_roundtrip(DeviceContext& ctx, std::uint32_t ep_size, std::uint32_t hidden,
                         std::uint32_t experts, std::uint32_t top_k,
                         const std::vector<std::uint32_t>& tokens_per_rank,
                         EpWireFormat wire_format, bool use_replicas, bool add_residual,
                         bool use_aux_residual, bool use_shared, bool test_validity,
                         bool test_graph, std::uint64_t seed) {
    REQUIRE(tokens_per_rank.size() == ep_size);
    auto exec = ctx.compute_view();

    // Build owner map: default primary_owner[e] = e % ep_size; optional 2-way replicas for even experts.
    std::vector<std::int32_t> h_primary(experts);
    std::vector<std::uint32_t> h_rep_off;
    std::vector<std::int32_t> h_rep_peers;
    if (use_replicas) { h_rep_off.push_back(0U); }
    for (std::uint32_t e = 0; e < experts; ++e) {
        h_primary[e] = static_cast<std::int32_t>(e % ep_size);
        if (use_replicas) {
            if ((e % 2U) == 0U && ep_size >= 2U) {
                h_rep_peers.push_back(static_cast<std::int32_t>(e % ep_size));
                h_rep_peers.push_back(static_cast<std::int32_t>((e + 1U) % ep_size));
            } else {
                h_rep_peers.push_back(static_cast<std::int32_t>(e % ep_size));
            }
            h_rep_off.push_back(static_cast<std::uint32_t>(h_rep_peers.size()));
        }
    }

    auto resolve_owner_cpu = [&](std::int32_t e, std::uint32_t t,
                                 std::uint32_t global_tok_off) -> std::uint32_t {
        if (use_replicas) {
            const std::uint32_t b = h_rep_off[e];
            const std::uint32_t c = h_rep_off[e + 1] - b;
            if (c > 1U) {
                const std::uint32_t h =
                    moe_bucket32(global_tok_off + t, static_cast<std::uint32_t>(e));
                return static_cast<std::uint32_t>(h_rep_peers[b + (h % c)]);
            }
            return static_cast<std::uint32_t>(h_rep_peers[b]);
        }
        return static_cast<std::uint32_t>(h_primary[e]);
    };

    DeviceBuffer d_primary(ctx.device_id(), h_primary.size() * sizeof(std::int32_t));
    h2d(d_primary.data(), h_primary.data(), d_primary.size());
    DeviceBuffer d_rep_off, d_rep_peers;
    if (use_replicas) {
        d_rep_off   = DeviceBuffer(ctx.device_id(), h_rep_off.size() * sizeof(std::uint32_t));
        d_rep_peers = DeviceBuffer(ctx.device_id(), h_rep_peers.size() * sizeof(std::int32_t));
        h2d(d_rep_off.data(), h_rep_off.data(), d_rep_off.size());
        h2d(d_rep_peers.data(), h_rep_peers.data(), d_rep_peers.size());
    }

    // Per-expert deterministic linear scale factor f(e) so routed output = sum_{k owned by p} w_k * scale(e_k) * x.
    std::vector<float> expert_gain(experts);
    for (std::uint32_t e = 0; e < experts; ++e) {
        expert_gain[e] = 0.25F + 0.03125F * static_cast<float>((e * 7U + 3U) % 19U);
    }

    const std::size_t tok_wire  = ep_wire_token_bytes(hidden, wire_format);
    const std::uint32_t max_tok = *std::max_element(tokens_per_rank.begin(), tokens_per_rank.end());
    const std::uint32_t total_all_tok =
        std::accumulate(tokens_per_rank.begin(), tokens_per_rank.end(), 0U);
    const std::size_t peer_stride =
        ep_align256(sizeof(EpWireHeader) + ep_align16(std::size_t(max_tok) * tok_wire) +
                    ep_align16(std::size_t(max_tok) * top_k * sizeof(EpWireRoute)) +
                    std::size_t(max_tok) * hidden * 2U);
    const auto layout = plan_ep_dispatch_meta(ep_size);
    REQUIRE(layout.total_bytes % 256U == 0U);

    struct RankSim {
        std::uint32_t T = 0;
        std::vector<std::uint16_t> h_x;
        std::vector<std::int32_t> h_ids;
        std::vector<float> h_wts;
        std::vector<std::uint16_t> h_shared;
        std::vector<std::uint16_t> h_res;
        std::vector<std::int32_t> h_valid;
        DeviceBuffer d_x, d_ids, d_wts, d_shared, d_res, d_out, d_valid;
        DeviceBuffer d_meta, d_pti, d_u2t, d_send, d_recv;
        DeviceBuffer d_cursor, d_x_recv, d_r_ids, d_r_wts, d_local_partial;
        EpDispatchMetaView meta{};
        std::vector<std::byte> host_send;
        std::vector<std::uint64_t> host_send_bytes;
        std::vector<std::byte> host_comb_send;
        std::vector<std::uint64_t> host_comb_bytes;
        std::vector<std::uint64_t> host_comb_offs;
        std::vector<std::uint16_t> host_local_partial;
    };

    std::vector<RankSim> ranks(ep_size);
    std::uint64_t seq = 0;
    const std::uint32_t recv_cap = std::max<std::uint32_t>(total_all_tok, 1U);

    for (std::uint32_t r = 0; r < ep_size; ++r) {
        auto& rs = ranks[r];
        rs.T     = tokens_per_rank[r];
        rs.d_meta = DeviceBuffer(ctx.device_id(), layout.total_bytes);
        test_poison::poison_u8_ff(rs.d_meta, cuda_stream_of(exec));
        rs.meta = bind_ep_dispatch_meta(rs.d_meta.data(), layout);
        REQUIRE(rs.meta.valid());

        rs.d_send = DeviceBuffer(ctx.device_id(), std::size_t(ep_size) * peer_stride);
        rs.d_recv = DeviceBuffer(ctx.device_id(), std::size_t(ep_size) * peer_stride);
        test_poison::poison_u8_ff(rs.d_send, cuda_stream_of(exec));
        test_poison::poison_u8_ff(rs.d_recv, cuda_stream_of(exec));

        rs.d_cursor        = DeviceBuffer(ctx.device_id(), std::size_t(recv_cap) * 4U);
        rs.d_x_recv        = DeviceBuffer(ctx.device_id(), std::size_t(recv_cap) * hidden * 2U);
        rs.d_r_ids         = DeviceBuffer(ctx.device_id(), std::size_t(recv_cap) * top_k * 4U);
        rs.d_r_wts         = DeviceBuffer(ctx.device_id(), std::size_t(recv_cap) * top_k * 4U);
        rs.d_local_partial = DeviceBuffer(ctx.device_id(), std::size_t(recv_cap) * hidden * 2U);

        test_poison::poison_u8_ff(rs.d_cursor, cuda_stream_of(exec));
        test_poison::poison_bf16_qnan(rs.d_x_recv, cuda_stream_of(exec));
        test_poison::poison_f32_qnan(rs.d_r_ids, cuda_stream_of(exec));
        test_poison::poison_f32_qnan(rs.d_r_wts, cuda_stream_of(exec));
        if (rs.T > 0U) {
            rs.h_x.resize(std::size_t(rs.T) * hidden);
            for (auto& v : rs.h_x) {
                v = float_to_bf16_bits_rn(uniform_f32(seq++, seed + r * 97U, -1.5F, 1.5F));
            }
            rs.h_ids.resize(std::size_t(rs.T) * top_k);
            rs.h_wts.resize(std::size_t(rs.T) * top_k);
            for (std::uint32_t t = 0; t < rs.T; ++t) {
                // Distinct experts per token; optionally mark last token inactive.
                const bool inactive = test_validity && (t % 2U == 1U);
                for (std::uint32_t k = 0; k < top_k; ++k) {
                    if (inactive) {
                        rs.h_ids[t * top_k + k] = -1;
                        rs.h_wts[t * top_k + k] = 0.0F;
                    } else {
                        rs.h_ids[t * top_k + k] =
                            static_cast<std::int32_t>((t * 13U + r * 5U + k * 3U) % experts);
                        rs.h_wts[t * top_k + k] =
                            0.1F + 0.08F * static_cast<float>((k + t + r) % 7U);
                    }
                }
            }
            rs.h_shared.resize(std::size_t(rs.T) * hidden);
            rs.h_res.resize(std::size_t(rs.T) * hidden);
            for (std::size_t i = 0; i < rs.h_shared.size(); ++i) {
                rs.h_shared[i] = float_to_bf16_bits_rn(uniform_f32(seq++, seed + 1000U + r, -0.5F, 0.5F));
                rs.h_res[i]    = float_to_bf16_bits_rn(uniform_f32(seq++, seed + 2000U + r, -0.5F, 0.5F));
            }

            rs.d_x      = DeviceBuffer(ctx.device_id(), rs.h_x.size() * 2U);
            rs.d_ids    = DeviceBuffer(ctx.device_id(), rs.h_ids.size() * 4U);
            rs.d_wts    = DeviceBuffer(ctx.device_id(), rs.h_wts.size() * 4U);
            rs.d_shared = DeviceBuffer(ctx.device_id(), rs.h_shared.size() * 2U);
            rs.d_res    = DeviceBuffer(ctx.device_id(), rs.h_res.size() * 2U);
            rs.d_out    = DeviceBuffer(ctx.device_id(), rs.h_res.size() * 2U);
            rs.d_pti    = DeviceBuffer(ctx.device_id(), std::size_t(ep_size) * rs.T * 4U);
            rs.d_u2t    = DeviceBuffer(ctx.device_id(), std::size_t(ep_size) * rs.T * 4U);
            h2d(rs.d_x.data(), rs.h_x.data(), rs.d_x.size());
            h2d(rs.d_ids.data(), rs.h_ids.data(), rs.d_ids.size());
            h2d(rs.d_wts.data(), rs.h_wts.data(), rs.d_wts.size());
            h2d(rs.d_shared.data(), rs.h_shared.data(), rs.d_shared.size());
            h2d(rs.d_res.data(), rs.h_res.data(), rs.d_res.size());
            h2d(rs.d_out.data(), rs.h_res.data(), rs.d_out.size());
            if (test_validity && (rs.T % 2U == 0U)) {
                rs.h_valid.assign(rs.T / 2U, 1); // tokens_per_row = 2, valid_columns = 1
                rs.d_valid = DeviceBuffer(ctx.device_id(), rs.h_valid.size() * 4U);
                h2d(rs.d_valid.data(), rs.h_valid.data(), rs.d_valid.size());
            }
        }
    }

    // Step 1: ep_prepare_dispatch on every rank (including ZeroSource ranks with nullptr inputs!).
    for (std::uint32_t r = 0; r < ep_size; ++r) {
        auto& rs = ranks[r];
        EpOwnerMap omap{};
        omap.primary_owner       = reinterpret_cast<const std::int32_t*>(d_primary.data());
        omap.replica_offsets     = use_replicas ? reinterpret_cast<const std::uint32_t*>(d_rep_off.data()) : nullptr;
        omap.replica_peers       = use_replicas ? reinterpret_cast<const std::int32_t*>(d_rep_peers.data()) : nullptr;
        omap.global_token_offset = r * 100U;

        auto launch_prep = [&]() {
            if (rs.T == 0U) {
                // ZeroSource contract: must NOT dereference any input pointer!
                ep_prepare_dispatch(nullptr, nullptr, nullptr, omap, nullptr, nullptr,
                                    rs.d_send.data(), rs.d_recv.data(), peer_stride, rs.meta,
                                    hidden, 0U, 0U, top_k, r, exec, wire_format);
            } else {
                ep_prepare_dispatch(rs.d_x.data(), reinterpret_cast<const std::int32_t*>(rs.d_ids.data()),
                                    reinterpret_cast<const float*>(rs.d_wts.data()), omap,
                                    reinterpret_cast<std::int32_t*>(rs.d_pti.data()),
                                    reinterpret_cast<std::int32_t*>(rs.d_u2t.data()),
                                    rs.d_send.data(), rs.d_recv.data(), peer_stride, rs.meta,
                                    hidden, 0U, rs.T, top_k, r, exec, wire_format);
            }
        };

        if (test_graph && r == 0U) {
            DecodeGraphDefinition def;
            def.capture(cuda_stream_of(exec), [&]() { launch_prep(); });
            DecodeGraphExecutable exe;
            exe.instantiate(def);
            exe.launch(cuda_stream_of(exec));
        } else {
            launch_prep();
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::int32_t initial_live = -1;
        d2h(&initial_live, rs.meta.live_recv_tokens, sizeof(initial_live));
        CHECK(initial_live == 0);
        rs.host_send_bytes.resize(ep_size);
        d2h(rs.host_send_bytes.data(), rs.meta.dispatch_send_bytes, ep_size * sizeof(std::uint64_t));
        rs.host_send.resize(std::size_t(ep_size) * peer_stride);
        d2h(rs.host_send.data(), rs.d_send.data(), rs.host_send.size());
    }

    // Step 2: Simulated Dispatch VarlenA2A exchange between all pairs (src -> dst, src != dst).
    for (std::uint32_t dst = 0; dst < ep_size; ++dst) {
        std::vector<std::uint64_t> recv_bytes(ep_size, 0ULL);
        d2h(recv_bytes.data(), ranks[dst].meta.dispatch_recv_bytes, ep_size * sizeof(std::uint64_t));
        for (std::uint32_t src = 0; src < ep_size; ++src) {
            if (src == dst) { continue; }
            const std::uint64_t bytes = ranks[src].host_send_bytes[dst];
            recv_bytes[src]           = bytes;
            if (bytes > 0ULL) {
                h2d(static_cast<std::byte*>(ranks[dst].d_recv.data()) + std::size_t(src) * peer_stride,
                    ranks[src].host_send.data() + std::size_t(dst) * peer_stride, bytes);
            }
        }
        h2d(ranks[dst].meta.dispatch_recv_bytes, recv_bytes.data(), ep_size * sizeof(std::uint64_t));
    }

    // Step 3: ep_unpack_recv + mock local routed expert computation on every rank.
    for (std::uint32_t r = 0; r < ep_size; ++r) {
        auto& rs = ranks[r];
        auto launch_unpack = [&]() {
            ep_unpack_recv(rs.d_recv.data(), peer_stride, rs.meta, hidden, top_k, recv_cap,
                           reinterpret_cast<std::uint32_t*>(rs.d_cursor.data()), rs.d_x_recv.data(),
                           reinterpret_cast<std::int32_t*>(rs.d_r_ids.data()),
                           reinterpret_cast<float*>(rs.d_r_wts.data()), exec, wire_format);
        };
        if (test_graph && r == 0U) {
            DecodeGraphDefinition def;
            def.capture(cuda_stream_of(exec), [&]() { launch_unpack(); });
            DecodeGraphExecutable exe;
            exe.instantiate(def);
            exe.launch(cuda_stream_of(exec));
        } else {
            launch_unpack();
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::int32_t live_i = -1;
        std::uint32_t overflow = 99U;
        d2h(&live_i, rs.meta.live_recv_tokens, sizeof(live_i));
        REQUIRE(live_i >= 0);
        const auto live = static_cast<std::uint32_t>(live_i);
        d2h(&overflow, rs.meta.overflow_flag, sizeof(std::uint32_t));
        CHECK(overflow == 0U);
        REQUIRE(live <= recv_cap);

        std::vector<std::uint16_t> h_x_recv(std::size_t(live) * hidden);
        std::vector<std::int32_t> h_r_ids(std::size_t(recv_cap) * top_k);
        std::vector<float> h_r_wts(std::size_t(recv_cap) * top_k);
        d2h(h_x_recv.data(), rs.d_x_recv.data(), h_x_recv.size() * 2U);
        d2h(h_r_ids.data(), rs.d_r_ids.data(), h_r_ids.size() * 4U);
        d2h(h_r_wts.data(), rs.d_r_wts.data(), h_r_wts.size() * 4U);

        // Inactive slots [live..recv_cap) must have route_ids == -1.
        for (std::uint32_t u = live; u < recv_cap; ++u) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                CHECK(h_r_ids[std::size_t(u) * top_k + k] == -1);
                CHECK(h_r_wts[std::size_t(u) * top_k + k] == 0.0F);
            }
        }

        // Compute mock local routed partial sums for [0..live).
        rs.host_local_partial.assign(std::size_t(recv_cap) * hidden, 0U);
        for (std::uint32_t u = 0; u < live; ++u) {
            float eff_scale = 0.0F;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::int32_t e = h_r_ids[std::size_t(u) * top_k + k];
                if (e < 0) { continue; }
                eff_scale += h_r_wts[std::size_t(u) * top_k + k] * expert_gain[e];
            }
            for (std::uint32_t h = 0; h < hidden; ++h) {
                const float xval = bf16_bits_to_float(h_x_recv[std::size_t(u) * hidden + h]);
                rs.host_local_partial[std::size_t(u) * hidden + h] =
                    float_to_bf16_bits_rn(eff_scale * xval);
            }
        }
        h2d(rs.d_local_partial.data(), rs.host_local_partial.data(), rs.host_local_partial.size() * 2U);

        rs.host_comb_bytes.resize(ep_size);
        rs.host_comb_offs.resize(ep_size);
        d2h(rs.host_comb_bytes.data(), rs.meta.combine_send_bytes, ep_size * sizeof(std::uint64_t));
        d2h(rs.host_comb_offs.data(), rs.meta.combine_send_offsets, ep_size * sizeof(std::uint64_t));
    }

    // Step 4: Simulated Combine VarlenA2A exchange (remote partials land in dst.d_recv + src * peer_stride).
    for (std::uint32_t dst = 0; dst < ep_size; ++dst) {
        std::vector<std::uint64_t> expected_recv(ep_size);
        d2h(expected_recv.data(), ranks[dst].meta.combine_recv_bytes, ep_size * sizeof(std::uint64_t));
        for (std::uint32_t src = 0; src < ep_size; ++src) {
            CHECK(ranks[src].host_comb_bytes[dst] == expected_recv[src]);
            if (src == dst || expected_recv[src] == 0ULL) { continue; }
            const auto* src_ptr = reinterpret_cast<const std::byte*>(ranks[src].host_local_partial.data()) +
                                  ranks[src].host_comb_offs[dst];
            h2d(static_cast<std::byte*>(ranks[dst].d_recv.data()) + std::size_t(src) * peer_stride,
                src_ptr, expected_recv[src]);
        }
    }

    // Step 5: ep_combine_outputs and verify against exact CPU reference!
    for (std::uint32_t r = 0; r < ep_size; ++r) {
        auto& rs = ranks[r];
        if (rs.T == 0U) { continue; }
        TokenValidity val{};
        if (rs.d_valid.size() > 0) {
            val.valid_columns  = Tensor(rs.d_valid.span(), DType::I32, {static_cast<std::int32_t>(rs.h_valid.size())});
            val.stride_per_row = 2;
        }
        const void* sh_ptr  = use_shared ? rs.d_shared.data() : nullptr;
        const void* aux_ptr = (add_residual && use_aux_residual) ? rs.d_res.data() : nullptr;
        if (!add_residual || use_aux_residual) {
            test_poison::poison_bf16_qnan(rs.d_out, cuda_stream_of(exec));
        }
        ep_combine_outputs(sh_ptr, rs.d_local_partial.data(), rs.meta, rs.d_recv.data(),
                           peer_stride, reinterpret_cast<const std::int32_t*>(rs.d_pti.data()),
                           rs.d_out.data(), hidden, rs.T, 0U, rs.T, r,
                           add_residual ? MoeEpilogue::AddResidual : MoeEpilogue::Write, exec, val,
                           aux_ptr);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> h_out(std::size_t(rs.T) * hidden);
        d2h(h_out.data(), rs.d_out.data(), h_out.size() * 2U);

        double max_abs = 0.0;
        double sum_sq  = 0.0;
        double ref_sq  = 0.0;
        for (std::uint32_t t = 0; t < rs.T; ++t) {
            const bool masked_out = (val.valid_columns.data != nullptr) && ((t % 2U) >= 1U);
            // Reference routed scale per peer (re-verifies multi-peer dedup + owner_map!).
            std::vector<float> peer_scales(ep_size, 0.0F);
            if (!masked_out) {
                for (std::uint32_t k = 0; k < top_k; ++k) {
                    const std::int32_t e = rs.h_ids[t * top_k + k];
                    if (e < 0) { continue; }
                    const std::uint32_t p = resolve_owner_cpu(e, t, r * 100U);
                    peer_scales[p] += rs.h_wts[t * top_k + k] * expert_gain[e];
                }
            }
            for (std::uint32_t h = 0; h < hidden; ++h) {
                const std::size_t idx = std::size_t(t) * hidden + h;
                float ref = 0.0F;
                if (masked_out) {
                    ref = add_residual ? bf16_bits_to_float(rs.h_res[idx]) : 0.0F;
                } else {
                    const float xv = bf16_bits_to_float(rs.h_x[idx]);
                    if (use_shared) { ref += bf16_bits_to_float(rs.h_shared[idx]); }
                    for (std::uint32_t p = 0; p < ep_size; ++p) {
                        if (peer_scales[p] != 0.0F) {
                            ref += bf16_bits_to_float(float_to_bf16_bits_rn(peer_scales[p] * xv));
                        }
                    }
                    if (add_residual) { ref += bf16_bits_to_float(rs.h_res[idx]); }
                }
                const float got = bf16_bits_to_float(h_out[idx]);
                const double diff = std::abs(double(got) - double(ref));
                max_abs = std::max(max_abs, diff);
                sum_sq += diff * diff;
                ref_sq += double(ref) * double(ref);
            }
        }
        const double rel_l2 = ref_sq > 0.0 ? std::sqrt(sum_sq / ref_sq) : max_abs;
        if (wire_format == EpWireFormat::Bf16) {
            CHECK(max_abs <= 0.03);
            CHECK(rel_l2 <= 5e-3);
        } else {
            // FP8 E4M3 group-128 quantization tolerance.
            CHECK(rel_l2 <= 0.06);
        }
    }
}

} // namespace

TEST_CASE("ep_wire: BF16 & FP8-g128 roundtrip across ep_size=2,4,40,64 (no kEpMaxPeers cap)") {
    DeviceContext ctx(0);
    // 1. ep_size = 2 (2x Spark) with BF16, ZeroSource on rank 1, shared + AddResidual + aux_residual + Graph
    verify_ep_roundtrip(ctx, 2, 256, 32, 4, {6, 0}, EpWireFormat::Bf16, false, true, true, true,
                        true, true, 101);
    // 2. ep_size = 4 with FP8-g128 + EPLB multi-replica + validity mask
    verify_ep_roundtrip(ctx, 4, 384, 64, 4, {8, 4, 0, 6}, EpWireFormat::Fp8E4m3, true, true, false,
                        true, true, false, 202);
    // 3. ep_size = 40 (> old kEpMaxPeers=32 cap!) with BF16 + non-128-multiple hidden
    std::vector<std::uint32_t> tok40(40, 1U);
    tok40[0]  = 3U;
    tok40[17] = 0U; // ZeroSource
    tok40[39] = 2U;
    verify_ep_roundtrip(ctx, 40, 144, 80, 3, tok40, EpWireFormat::Bf16, true, false, false, false,
                        false, false, 303);
    // 4. ep_size = 64 (> 32, verifying block-wide scan & binary-search peer lookup) with FP8-g128
    std::vector<std::uint32_t> tok64(64, 0U);
    for (std::uint32_t r = 0; r < 64; r += 4) { tok64[r] = 2U; }
    verify_ep_roundtrip(ctx, 64, 256, 128, 4, tok64, EpWireFormat::Fp8E4m3, false, true, true, true,
                        false, false, 404);
    // Multi-block count and header finalization with absent routes and a zero source.
    verify_ep_roundtrip(ctx, 2, 128, 8, 2, {258, 0}, EpWireFormat::Bf16, false, false, false,
                        true, true, false, 505);
}

TEST_CASE("ep_wire: trap-free recv_cap overflow clamping and ep_add_shared_and_epilogue") {
    DeviceContext ctx(0);
    auto exec = ctx.compute_view();

    constexpr std::uint32_t ep_size = 2;
    constexpr std::uint32_t hidden  = 128;
    constexpr std::uint32_t top_k   = 2;
    constexpr std::uint32_t T       = 10;
    constexpr std::uint32_t recv_cap = 4; // intentionally smaller than T=10!

    const auto layout = plan_ep_dispatch_meta(ep_size);
    const std::size_t tok_w = ep_wire_token_bytes(hidden, EpWireFormat::Bf16);
    const std::size_t peer_stride =
        ep_align256(sizeof(EpWireHeader) + ep_align16(T * tok_w) + ep_align16(T * top_k * sizeof(EpWireRoute)));

    DeviceBuffer d_meta(ctx.device_id(), layout.total_bytes);
    CUDA_CHECK(cudaMemset(d_meta.data(), 0, layout.total_bytes));
    auto meta = bind_ep_dispatch_meta(d_meta.data(), layout);

    std::vector<std::int32_t> h_owner(4, 0); // all experts owned by rank 0
    std::vector<std::int32_t> h_ids(T * top_k, 0);
    std::vector<float> h_wts(T * top_k, 0.5F);
    std::vector<std::uint16_t> h_x(T * hidden, float_to_bf16_bits_rn(1.0F));

    DeviceBuffer d_owner(ctx.device_id(), h_owner.size() * 4);
    DeviceBuffer d_ids(ctx.device_id(), h_ids.size() * 4);
    DeviceBuffer d_wts(ctx.device_id(), h_wts.size() * 4);
    DeviceBuffer d_x(ctx.device_id(), h_x.size() * 2);
    DeviceBuffer d_pti(ctx.device_id(), ep_size * T * 4);
    DeviceBuffer d_u2t(ctx.device_id(), ep_size * T * 4);
    DeviceBuffer d_send(ctx.device_id(), ep_size * peer_stride);
    DeviceBuffer d_recv(ctx.device_id(), ep_size * peer_stride);
    DeviceBuffer d_cursor(ctx.device_id(), recv_cap * 4);
    DeviceBuffer d_x_recv(ctx.device_id(), recv_cap * hidden * 2);
    DeviceBuffer d_r_ids(ctx.device_id(), recv_cap * top_k * 4);
    DeviceBuffer d_r_wts(ctx.device_id(), recv_cap * top_k * 4);
    h2d(d_owner.data(), h_owner.data(), d_owner.size());
    h2d(d_ids.data(), h_ids.data(), d_ids.size());
    h2d(d_wts.data(), h_wts.data(), d_wts.size());
    h2d(d_x.data(), h_x.data(), d_x.size());

    EpOwnerMap omap{reinterpret_cast<const std::int32_t*>(d_owner.data()), nullptr, nullptr, 0U};
    ep_prepare_dispatch(d_x.data(), reinterpret_cast<const std::int32_t*>(d_ids.data()),
                        reinterpret_cast<const float*>(d_wts.data()), omap,
                        reinterpret_cast<std::int32_t*>(d_pti.data()),
                        reinterpret_cast<std::int32_t*>(d_u2t.data()), d_send.data(), d_recv.data(),
                        peer_stride, meta, hidden, 0U, T, top_k, 0U, exec, EpWireFormat::Bf16);
    ep_unpack_recv(d_recv.data(), peer_stride, meta, hidden, top_k, recv_cap,
                   reinterpret_cast<std::uint32_t*>(d_cursor.data()), d_x_recv.data(),
                   reinterpret_cast<std::int32_t*>(d_r_ids.data()),
                   reinterpret_cast<float*>(d_r_wts.data()), exec, EpWireFormat::Bf16);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

    std::int32_t live = -1;
    std::uint32_t overflow = 0U;
    d2h(&live, meta.live_recv_tokens, 4);
    d2h(&overflow, meta.overflow_flag, 4);
    CHECK(live == static_cast<std::int32_t>(recv_cap));
    CHECK(overflow == 1U);

    // Verify ep_add_shared_and_epilogue with aux_residual and validity mask.
    std::vector<std::uint16_t> h_routed(4 * hidden, float_to_bf16_bits_rn(1.25F));
    std::vector<std::uint16_t> h_shared(4 * hidden, float_to_bf16_bits_rn(0.5F));
    std::vector<std::uint16_t> h_aux(4 * hidden, float_to_bf16_bits_rn(2.0F));
    std::vector<std::int32_t> h_vc = {1, 2}; // 2 rows x 2 cols -> col 1 of row 0 masked out
    DeviceBuffer d_routed(ctx.device_id(), h_routed.size() * 2);
    DeviceBuffer d_shared(ctx.device_id(), h_shared.size() * 2);
    DeviceBuffer d_aux(ctx.device_id(), h_aux.size() * 2);
    DeviceBuffer d_out(ctx.device_id(), h_aux.size() * 2);
    DeviceBuffer d_vc(ctx.device_id(), h_vc.size() * 4);
    h2d(d_routed.data(), h_routed.data(), d_routed.size());
    h2d(d_shared.data(), h_shared.data(), d_shared.size());
    h2d(d_aux.data(), h_aux.data(), d_aux.size());
    h2d(d_vc.data(), h_vc.data(), d_vc.size());

    TokenValidity val{Tensor(d_vc.span(), DType::I32, {2}), 2};
    ep_add_shared_and_epilogue(d_routed.data(), d_shared.data(), d_out.data(), hidden, 4,
                               MoeEpilogue::AddResidual, exec, val, d_aux.data());
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    std::vector<std::uint16_t> h_out(4 * hidden);
    d2h(h_out.data(), d_out.data(), h_out.size() * 2);
    CHECK(bf16_bits_to_float(h_out[0 * hidden]) == doctest::Approx(3.75F).epsilon(0.01));
    CHECK(bf16_bits_to_float(h_out[1 * hidden]) == doctest::Approx(2.00F).epsilon(0.01)); // masked -> aux_residual
    CHECK(bf16_bits_to_float(h_out[2 * hidden]) == doctest::Approx(3.75F).epsilon(0.01));
    CHECK(bf16_bits_to_float(h_out[3 * hidden]) == doctest::Approx(3.75F).epsilon(0.01));
}

TEST_CASE("ep_wire poisoned combined validity slices and exact inactive epilogues") {
    using namespace ninfer::test_poison;
    DeviceContext ctx(0);
    const auto exec = ctx.compute_view();
    const auto stream = cuda_stream_of(exec);
    constexpr int H = 128, T = 4;
    const std::int32_t columns[] = {2, 1, 2};
    DeviceBuffer vc(0, sizeof(columns)), limit(0, 4), scratch(0, 512);
    h2d(vc.data(), columns, vc.size());
    TokenValidity full{Tensor(vc.span(), DType::I32, {3}), 2, Tensor(limit.span(), DType::I32, {1}), 5};
    WorkspaceArena ws(scratch.span());
    poison_u8_ff(scratch, stream);
    const auto aligned = slice_token_validity(full, 2, 4, ws, exec);
    CHECK(aligned.valid_columns.data == static_cast<std::byte*>(vc.data()) + 4);
    CHECK(aligned.stride_per_row == 2);
    CHECK(aligned.active_limit.data == limit.data());
    CHECK(aligned.active_offset == 7U);
    const auto val = slice_token_validity(full, 1, T, ws, exec);
    CHECK(val.active_limit.data == limit.data());
    CHECK(val.active_offset == 6U);
    CHECK(val.stride_per_row == 1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> mask(T);
    d2h(mask.data(), val.valid_columns.data, T * 4);
    CHECK(mask == std::vector<int>{1, 1, 0, 1});

    const auto layout = plan_ep_dispatch_meta(1);
    DeviceBuffer buf(0, layout.total_bytes), index(0, T * 4);
    auto meta = bind_ep_dispatch_meta(buf.data(), layout);
    poison_u8_ff(buf, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Single local peer, identity mapping. Rows 2 and 3 contain poison.
    const std::int32_t map[] = {0, 1, 2, 3}, zero = 0, cap = T;
    h2d(index.data(), map, sizeof(map));
    h2d(meta.live_recv_tokens, &cap, 4);
    h2d(meta.unique_offsets, &zero, 4);
    DeviceBuffer routed(0, T * H * 2), shared(0, routed.size()), aux(0, routed.size()), out(0, routed.size());
    std::vector<std::uint16_t> res(T * H, 0x4000U), got(T * H);
    res[2 * H] = 0xffc1U;
    res[3 * H] = 0x8000U;
    h2d(aux.data(), res.data(), aux.size());
    for (int end : {9, 6, 4}) {
        h2d(limit.data(), &end, 4);
        std::vector<std::uint16_t> data(T * H, kBf16QuietNaN);
        if (end == 9) { std::fill_n(data.begin(), 2 * H, 0x3f80U); }
        h2d(routed.data(), data.data(), routed.size());
        h2d(shared.data(), data.data(), shared.size());
        CUDA_CHECK(cudaDeviceSynchronize());
        for (bool combine : {false, true}) {
            for (int mode : {0, 1, 2}) {
                const auto ep = mode ? MoeEpilogue::AddResidual : MoeEpilogue::Write;
                const void* residual = mode == 1 ? aux.data() : nullptr;
                if (mode == 2) {
                    CUDA_CHECK(cudaMemcpyAsync(out.data(), aux.data(), aux.size(), cudaMemcpyDeviceToDevice, stream));
                } else {
                    poison_bf16_qnan(out, stream);
                }
                if (combine) {
                    ep_combine_outputs(shared.data(), routed.data(), meta, nullptr, 0,
                                       reinterpret_cast<const std::int32_t*>(index.data()), out.data(),
                                       H, T, 0, T, 0, ep, exec, val, residual);
                } else {
                    ep_add_shared_and_epilogue(routed.data(), shared.data(), out.data(), H, T,
                                               ep, exec, val, residual);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                d2h(got.data(), out.data(), out.size());
                for (int i = 0; i < T * H; ++i) {
                    const auto want = (end == 9 && i < 2 * H) ? (mode ? 0x4080U : 0x4000U)
                                                               : (mode ? res[i] : 0U);
                    REQUIRE(got[i] == want);
                }
            }
        }
    }
}
