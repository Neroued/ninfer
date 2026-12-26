#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"
#include "common/linear/operands.h"
#include "common/moe/operands.h"
#include "common/residual/engram_operands.h"
#include "common/residual/mhc_operands.h"
#include "common/testing/attention/csa2_reference.h"
#include "common/testing/base/reference.h"
#include "common/testing/linear/reference.h"
#include "common/testing/moe/reference.h"
#include "common/testing/residual/engram_reference.h"
#include "common/testing/residual/mhc_reference.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/grouped_linear.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/residual/engram.h"
#include "ninfer/ops/residual/mhc.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/views.h"

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

namespace {

std::uint16_t f32_to_fp16_bits(float v) noexcept {
    // Simple exact helper for test scale factors (powers of two and small rationals).
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t s = static_cast<std::uint16_t>((b >> 16) & 0x8000U);
    const int exp         = static_cast<int>((b >> 23) & 0xFFU) - 127;
    const std::uint32_t m = b & 0x7FFFFFU;
    if (exp < -14) { return s; }
    if (exp > 15) { return static_cast<std::uint16_t>(s | 0x7BFFU); }
    return static_cast<std::uint16_t>(s | (static_cast<std::uint32_t>(exp + 15) << 10) | (m >> 13));
}

context::ContextSchema make_dsv41_main_schema(const Csa2KvFormat& fmt) {
    context::ContextSchema schema;
    schema.model_id = "deepseek_v41_flash";
    context::PagedTrackSpec tr;
    tr.name         = "main_compressed";
    tr.residency    = context::TrackResidency::DeviceResident;
    tr.block_tokens = fmt.page_tokens; // 32

    auto add_group = [&](const std::string& tag, std::uint32_t layers, std::uint32_t ratio) {
        context::PlaneDesc kv_codes;
        kv_codes.name           = tag + "_kv_codes";
        kv_codes.dtype          = fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                      ? DType::FP4_E2M1
                                      : DType::FP8_E4M3FN;
        kv_codes.quant          = fmt.compressed_kv_quant;
        kv_codes.leading_extent = 512;
        kv_codes.head_extent    = 1;
        kv_codes.tokens_per_row = ratio;
        kv_codes.layers         = layers;
        tr.planes.push_back(kv_codes);

        context::PlaneDesc kv_scales;
        kv_scales.name           = tag + "_kv_scales";
        kv_scales.dtype          = fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                       ? DType::FP8_E4M3FN
                                       : DType::UE8M0;
        kv_scales.quant          = fmt.compressed_kv_quant;
        kv_scales.leading_extent = fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                       ? 32U
                                       : 4U;
        kv_scales.head_extent    = 1;
        kv_scales.tokens_per_row = ratio;
        kv_scales.layers         = layers;
        tr.planes.push_back(kv_scales);

        context::PlaneDesc ik_codes;
        ik_codes.name           = tag + "_index_k_codes";
        ik_codes.dtype          = fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                                      ? DType::FP4_E2M1
                                      : DType::FP8_E4M3FN;
        ik_codes.quant          = fmt.index_k_quant;
        ik_codes.leading_extent = 128;
        ik_codes.head_extent    = 1;
        ik_codes.tokens_per_row = ratio;
        ik_codes.layers         = layers;
        tr.planes.push_back(ik_codes);

        context::PlaneDesc ik_scales;
        ik_scales.name           = tag + "_index_k_scales";
        ik_scales.dtype          = DType::UE8M0;
        ik_scales.quant          = fmt.index_k_quant;
        ik_scales.leading_extent = fmt.index_k_quant == context::KvQuantFormat::Mxfp4Group32Ue8m0
                                       ? 4U
                                       : 1U;
        ik_scales.head_extent    = 1;
        ik_scales.tokens_per_row = ratio;
        ik_scales.layers         = layers;
        tr.planes.push_back(ik_scales);
    };

    add_group("c2", 3, 2); // L2, L8, L14
    add_group("c1", 1, 1); // L20
    schema.paged_tracks.push_back(std::move(tr));
    return schema;
}

} // namespace

TEST_CASE("dsv41: L0 QType, QuantLayout, KvQuantFormat & 8-plane ContextSchema contract") {
    CHECK(kMaxPagedTrackPlanes == 8);

    // Format and layout spelling round-trips
    for (const auto qt : {QType::EXL3_MUL1_B2, QType::EXL3_MUL1_B3, QType::EXL3_MUL1_B4}) {
        const auto name = artifact::format_name(qt);
        CHECK(!name.empty());
        CHECK(artifact::parse_format(name) == qt);
    }
    for (const auto lay : {QuantLayout::Exl3TileNMajor, QuantLayout::Exl3TileKMajor,
                           QuantLayout::RowInterleavedMxfp8}) {
        const auto name = artifact::layout_name(lay);
        CHECK(!name.empty());
        CHECK(artifact::parse_layout(name) == lay);
    }

    // Native 3-track FP4/FP8: exact 28,672 B = 28.00 KiB/page (73 pages / 2 MiB slab)
    const auto native_fmt = Csa2KvFormat::native_fp4_fp8(32);
    CHECK(native_fmt.swa_slot_bytes(512) == 528);
    CHECK(is_valid_csa2_kv_format(native_fmt, 512, 128));
    const auto native_compiled = context::compile_schema(make_dsv41_main_schema(native_fmt),
                                                         std::size_t{8} << 30);
    REQUIRE(native_compiled.paged_tracks.size() == 1);
    CHECK(native_compiled.paged_tracks[0].planes.size() == 8);
    CHECK(native_compiled.paged_tracks[0].stride_bytes == 28672);
    CHECK(native_compiled.paged_tracks[0].slots_per_slab >= 73);

    // Unified FP8 G128: exact 52,224 B = 51.00 KiB/page (40 pages / 2 MiB slab)
    const auto fp8_fmt = Csa2KvFormat::fp8_g128_unified(32);
    CHECK(fp8_fmt.swa_slot_bytes(512) == 516);
    CHECK(is_valid_csa2_kv_format(fp8_fmt, 512, 128));
    const auto fp8_compiled = context::compile_schema(make_dsv41_main_schema(fp8_fmt),
                                                      std::size_t{20} << 30);
    REQUIRE(fp8_compiled.paged_tracks.size() == 1);
    CHECK(fp8_compiled.paged_tracks[0].planes.size() == 8);
    CHECK(fp8_compiled.paged_tracks[0].stride_bytes == 52224);
    CHECK(fp8_compiled.paged_tracks[0].slots_per_slab >= 40);

    // Distinct ABI fingerprints prevent heterogeneous KV cache reuse across formats.
    CHECK(native_compiled.kv_abi_fingerprint != fp8_compiled.kv_abi_fingerprint);
}

TEST_CASE("dsv41: CSA2 L20 candidate block pin boundaries & DCP=2 67-slot SWA ring invariant") {
    // 1. L20 candidate block pin boundaries: Cq = 0, 7, 8, 9, 511, 512, 513, 16384, 16385
    struct PinCase {
        std::int32_t cq;
        std::int32_t expected_pin;
    };
    const std::array cases = {
        PinCase{0, -1},     PinCase{1, 0},       PinCase{7, 0},
        PinCase{8, 0},      PinCase{9, 1},       PinCase{511, 63},
        PinCase{512, 63},   PinCase{513, 64},    PinCase{16384, 2047},
        PinCase{16385, 2048},
    };
    for (const auto& tc : cases) {
        CHECK(Csa2Geometry::pinned_candidate_block(tc.cq, 8) == tc.expected_pin);
    }

    // Verify L20 pin forces block inclusion even when block has worst score, WITHOUT modifying slot top-K!
    Csa2IndexerGeometry g{};
    g.head_dim              = 32;
    g.index_heads           = 2;
    g.compress_ratio        = 1;
    g.top_k                 = 4;
    g.candidate_topk_blocks = 2;
    g.candidate_block_size  = 8;

    // 24 slots = 3 blocks [0..7], [8..15], [16..23]. Query at pos=23 (Cq=24 => pin block 2).
    // Make block 2 have score 0.0 (worst), blocks 0 and 1 have large positive scores.
    const std::int32_t K_len = 24;
    std::vector<double> q(static_cast<std::size_t>(g.index_heads * g.head_dim), 1.0);
    std::vector<double> w(static_cast<std::size_t>(g.index_heads), 1.0);
    std::vector<double> k(static_cast<std::size_t>(K_len * g.head_dim), 0.0);
    for (std::int32_t j = 0; j < 16; ++j) {
        for (std::int32_t d = 0; d < g.head_dim; ++d) {
            k[static_cast<std::size_t>(j * g.head_dim + d)] = static_cast<double>(j + 1);
        }
    }
    // Block 2 slots [16..23] stay 0.0 (score 0.0 < all slots in blocks 0 & 1).
    const std::array<std::int32_t, 1> qpos = {23};
    const auto res = reference_csa2_sparse_indexer_f64(q, w, k, qpos, g, true, {}, {});
    REQUIRE(res.cand_counts[0] == 2);
    // Block 1 (max slot 15) + pinned Block 2 MUST win over Block 0!
    CHECK(res.cand_block_ids[0] == 1);
    CHECK(res.cand_block_ids[1] == 2);
    // Meanwhile, L20's own slot top-4 MUST remain [12, 13, 14, 15] (pin does NOT pollute slot scores!).
    REQUIRE(res.slot_counts[0] == 4);
    CHECK(res.slot_ids[0] == 12);
    CHECK(res.slot_ids[1] == 13);
    CHECK(res.slot_ids[2] == 14);
    CHECK(res.slot_ids[3] == 15);

    // 2. DCP=2 token-interleaved SWA ring invariant: zero collisions in ANY 134-token window!
    Csa2Geometry csa{};
    CHECK(csa.valid());
    CHECK(csa.local_swa_ring_slots(1) == 134);
    CHECK(csa.local_swa_ring_slots(2) == 67);
    for (std::int32_t start = 0; start <= 268; ++start) {
        std::set<std::pair<std::uint32_t, std::int32_t>> used;
        for (std::int32_t p = start; p < start + 134; ++p) {
            const auto owner = Csa2Geometry::swa_owner_rank(p, 2);
            const auto lslot = csa.swa_local_slot(p, 2);
            CHECK(lslot >= 0);
            CHECK(lslot < 67);
            CHECK(used.insert({owner, lslot}).second);
        }
        CHECK(used.size() == 134);
    }

    // 3. O(1) workspace capacity invariants (independent of sequence length L)
    Csa2IndexerGeometry full_idx_g{}; // D=128, H_I=32, ratio=2, top_k=512
    const std::size_t idx_ws_fp8 = compute_csa2_indexer_workspace_bytes(
        full_idx_g, context::KvQuantFormat::Fp8Group128Ue8m0, 4, 1, 6, 48);
    const std::size_t idx_ws_fp4 = compute_csa2_indexer_workspace_bytes(
        full_idx_g, context::KvQuantFormat::Mxfp4Group32Ue8m0, 4, 1, 6, 48);
    CHECK(idx_ws_fp8 > 0);
    CHECK(idx_ws_fp4 > 0);
    // Fp8Group128Ue8m0 must reject head_dim=32 (not a multiple of 128)
    CHECK_THROWS_AS(
        (void)compute_csa2_indexer_workspace_bytes(
            g, context::KvQuantFormat::Fp8Group128Ue8m0, 4, 1, 6, 48),
        std::invalid_argument);
    const std::size_t attn_ws_a = compute_csa2_attention_workspace_bytes(
        csa, Csa2KvFormat::fp8_g128_unified(), 4, 1, 6, 48);
    const std::size_t attn_ws_b = compute_csa2_attention_workspace_bytes(
        csa, Csa2KvFormat::native_fp4_fp8(), 4, 1, 6, 48);
    CHECK(attn_ws_a > 0);
    CHECK(attn_ws_b > 0);
}

TEST_CASE("dsv41: CSA2 DCP=2 sharded Indexer + LSE-merged Attention match single-rank exactly") {
    // 1. Sharded Indexer CP=2 (page = 8 slots -> 2 ranks alternate pages of 8 slots)
    Csa2IndexerGeometry ig{};
    ig.head_dim              = 32;
    ig.index_heads           = 4;
    ig.compress_ratio        = 2;
    ig.top_k                 = 6;
    ig.candidate_topk_blocks = 3;
    ig.candidate_block_size  = 8;

    const std::int32_t K_len      = 40; // 5 pages of 8 slots
    const std::uint32_t slots_pg  = 8;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    const std::array<std::int32_t, 2> qpos = {65, 79}; // Cq = 33, 40
    std::vector<double> iq(static_cast<std::size_t>(2 * ig.index_heads * ig.head_dim));
    std::vector<double> iw(static_cast<std::size_t>(2 * ig.index_heads));
    std::vector<double> ik(static_cast<std::size_t>(K_len * ig.head_dim));
    for (double& v : iq) { v = dist(rng); }
    for (double& v : iw) { v = std::abs(dist(rng)) + 0.1; }
    for (double& v : ik) { v = dist(rng); }

    const auto full = reference_csa2_sparse_indexer_f64(iq, iw, ik, qpos, ig, true, {}, {});

    std::vector<std::uint8_t> mask0(K_len), mask1(K_len);
    for (std::int32_t s = 0; s < K_len; ++s) {
        const std::uint32_t owner = (static_cast<std::uint32_t>(s) / slots_pg) % 2U;
        mask0[static_cast<std::size_t>(s)] = owner == 0U ? 1U : 0U;
        mask1[static_cast<std::size_t>(s)] = owner == 1U ? 1U : 0U;
    }
    const auto r0 = reference_csa2_sparse_indexer_f64(iq, iw, ik, qpos, ig, true, {}, {}, mask0);
    const auto r1 = reference_csa2_sparse_indexer_f64(iq, iw, ik, qpos, ig, true, {}, {}, mask1);

    // Gather candidate block keys & merge
    std::vector<std::uint64_t> gathered_cand;
    gathered_cand.insert(gathered_cand.end(), r0.cand_keys.begin(), r0.cand_keys.end());
    gathered_cand.insert(gathered_cand.end(), r1.cand_keys.begin(), r1.cand_keys.end());
    std::vector<std::int32_t> merged_cands, merged_cand_counts;
    reference_csa2_candidate_block_merge(gathered_cand, 2, ig.candidate_topk_blocks, 2,
                                         merged_cands, merged_cand_counts);
    CHECK(merged_cand_counts == full.cand_counts);
    CHECK(merged_cands == full.cand_block_ids);

    // Gather slot keys & merge per rank; union of rank0 + rank1 local slots MUST equal full top-k!
    std::vector<std::uint64_t> gathered_slots;
    gathered_slots.insert(gathered_slots.end(), r0.slot_keys.begin(), r0.slot_keys.end());
    gathered_slots.insert(gathered_slots.end(), r1.slot_keys.begin(), r1.slot_keys.end());
    std::vector<std::int32_t> s0_ids, s0_cnt, s1_ids, s1_cnt;
    reference_csa2_index_topk_merge(gathered_slots, 2, ig.top_k, slots_pg, 0, 2, s0_ids, s0_cnt);
    reference_csa2_index_topk_merge(gathered_slots, 2, ig.top_k, slots_pg, 1, 2, s1_ids, s1_cnt);

    for (std::int32_t q = 0; q < 2; ++q) {
        std::vector<std::int32_t> combined;
        for (std::int32_t i = 0; i < s0_cnt[static_cast<std::size_t>(q)]; ++i) {
            combined.push_back(s0_ids[static_cast<std::size_t>(q * ig.top_k + i)]);
        }
        for (std::int32_t i = 0; i < s1_cnt[static_cast<std::size_t>(q)]; ++i) {
            combined.push_back(s1_ids[static_cast<std::size_t>(q * ig.top_k + i)]);
        }
        std::sort(combined.begin(), combined.end());
        std::vector<std::int32_t> expected(
            full.slot_ids.begin() + q * ig.top_k,
            full.slot_ids.begin() + q * ig.top_k + full.slot_counts[static_cast<std::size_t>(q)]);
        CHECK(combined == expected);
    }

    // 2. Sharded DCP=2 CSA2 Attention + LSE Merge matches single-rank to FP64 precision!
    Csa2Geometry ag{};
    ag.query_heads    = 4;
    ag.head_dim       = 128;
    ag.rope_dim       = 32;
    ag.window_size    = 16;
    ag.swa_ring_slots = 22;
    ag.compress_ratio = 2;
    ag.index_heads    = 4;
    ag.index_dim      = 32;
    ag.index_topk     = 6;

    const auto swa_q = context::KvQuantFormat::Fp8Group128Ue8m0;
    Csa2KvFormat kvf{};
    kvf.swa_kv_quant         = swa_q;
    const std::size_t slot_b = kvf.swa_slot_bytes(ag.head_dim);
    const std::int32_t hist_n = 20;
    const std::int32_t step_n = 4;

    std::vector<std::uint8_t> hist_temp(static_cast<std::size_t>(hist_n) * slot_b);
    std::vector<std::int32_t> hist_pos(static_cast<std::size_t>(hist_n));
    for (std::int32_t p = 0; p < hist_n; ++p) {
        hist_pos[static_cast<std::size_t>(p)] = p;
        std::vector<double> v(static_cast<std::size_t>(ag.head_dim));
        for (double& x : v) { x = dist(rng); }
        csa2_encode_swa_slot(v, swa_q,
                             std::span<std::uint8_t>(hist_temp).subspan(static_cast<std::size_t>(p) * slot_b, slot_b));
    }
    std::vector<std::uint8_t> ring_full(static_cast<std::size_t>(ag.local_swa_ring_slots(1)) * slot_b, 0);
    std::vector<std::uint8_t> ring_r0(static_cast<std::size_t>(ag.local_swa_ring_slots(2)) * slot_b, 0);
    std::vector<std::uint8_t> ring_r1(static_cast<std::size_t>(ag.local_swa_ring_slots(2)) * slot_b, 0);
    reference_csa2_swa_commit_host(ring_full, hist_temp, hist_pos, hist_n, ag.swa_ring_slots, slot_b, 0, 1, ring_full);
    reference_csa2_swa_commit_host(ring_r0, hist_temp, hist_pos, hist_n, ag.swa_ring_slots, slot_b, 0, 2, ring_r0);
    reference_csa2_swa_commit_host(ring_r1, hist_temp, hist_pos, hist_n, ag.swa_ring_slots, slot_b, 1, 2, ring_r1);

    std::vector<std::uint8_t> cur_temp(static_cast<std::size_t>(step_n) * slot_b);
    std::vector<std::int32_t> cur_pos = {20, 21, 22, 23};
    for (std::int32_t t = 0; t < step_n; ++t) {
        std::vector<double> v(static_cast<std::size_t>(ag.head_dim));
        for (double& x : v) { x = dist(rng); }
        csa2_encode_swa_slot(v, swa_q,
                             std::span<std::uint8_t>(cur_temp).subspan(static_cast<std::size_t>(t) * slot_b, slot_b));
    }
    std::vector<double> q_f64(static_cast<std::size_t>(step_n * ag.query_heads * ag.head_dim));
    std::vector<double> sink_f64(static_cast<std::size_t>(ag.query_heads));
    for (double& x : q_f64) { x = dist(rng); }
    for (double& x : sink_f64) { x = dist(rng); }

    // Compressed KV slots [0..11], selected slots split cleanly between CP rank 0 and CP rank 1.
    std::vector<double> comp_kv(static_cast<std::size_t>(12 * ag.head_dim));
    for (double& x : comp_kv) { x = dist(rng); }
    std::vector<std::int32_t> sel_full = {0, 1, 8, 9,  0, 2, 8, 9,  1, 3, 9, 10,  2, 4, 10, 11};
    std::vector<std::int32_t> sel_cnt  = {4, 4, 4, 4};
    std::vector<std::int32_t> sel_r0   = {0, 1, -1, -1, 0, 2, -1, -1, 1, 3, -1, -1, 2, 4, -1, -1};
    std::vector<std::int32_t> cnt_r0   = {2, 2, 2, 2};
    std::vector<std::int32_t> sel_r1   = {8, 9, -1, -1, 8, 9, -1, -1, 9, 10, -1, -1, 10, 11, -1, -1};
    std::vector<std::int32_t> cnt_r1   = {2, 2, 2, 2};

    std::vector<double> out_full, lse_full, out_0, lse_0, out_1, lse_1;
    reference_csa2_attention_seq_f64(q_f64, ring_full, hist_n, cur_temp, cur_pos, comp_kv, sel_full,
                                     sel_cnt, sink_f64, 0, false, ag, swa_q, 0, 1, 0.0, out_full,
                                     lse_full);
    // CRITICAL: attn_sink injected ONLY on cp_rank == 0!
    reference_csa2_attention_seq_f64(q_f64, ring_r0, hist_n, cur_temp, cur_pos, comp_kv, sel_r0,
                                     cnt_r0, sink_f64, 0, false, ag, swa_q, 0, 2, 0.0, out_0, lse_0);
    reference_csa2_attention_seq_f64(q_f64, ring_r1, hist_n, cur_temp, cur_pos, comp_kv, sel_r1,
                                     cnt_r1, {}, 0, false, ag, swa_q, 1, 2, 0.0, out_1, lse_1);

    for (std::int32_t q = 0; q < step_n; ++q) {
        for (std::int32_t h = 0; h < ag.query_heads; ++h) {
            const std::size_t li = static_cast<std::size_t>(q * ag.query_heads + h);
            const double m       = std::max(lse_0[li], lse_1[li]);
            const double w0      = std::exp(lse_0[li] - m);
            const double w1      = std::exp(lse_1[li] - m);
            const double lse_m   = m + std::log(w0 + w1);
            CHECK(lse_m == doctest::Approx(lse_full[li]).epsilon(1e-12));
            for (std::int32_t d = 0; d < ag.head_dim; ++d) {
                const std::size_t oi = li * static_cast<std::size_t>(ag.head_dim) + static_cast<std::size_t>(d);
                const double merged  = (w0 * out_0[oi] + w1 * out_1[oi]) / (w0 + w1);
                CHECK(merged == doctest::Approx(out_full[oi]).epsilon(1e-12));
            }
        }
    }
}

TEST_CASE("dsv41: EXL3 mul1 decoder, H_128 involution, KMajor/NMajor parity & ETP=2 slice math") {
    // Verify mul1 codebook constants stay finite & bounded in [-10.4, +4.0] across sampled 16-bit codes.
    for (std::uint32_t code = 0; code < 65536; code += 257) {
        const float val = decode_exl3_mul1_code_f32(static_cast<std::uint16_t>(code));
        CHECK(std::isfinite(val));
        CHECK(val >= -11.0F);
        CHECK(val <= 5.0F);
    }

    // H_128 is self-inverse orthogonal: H_128(H_128(x)) == x
    std::vector<double> vec(256);
    for (std::size_t i = 0; i < vec.size(); ++i) { vec[i] = std::sin(static_cast<double>(i) * 0.37); }
    const auto orig = vec;
    fwht_128_blocks_f64(vec);
    fwht_128_blocks_f64(vec);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        CHECK(vec[i] == doctest::Approx(orig[i]).epsilon(1e-12));
    }

    // Verify Exl3TileKMajor vs Exl3TileNMajor equivalence & ETP=2 N-split + K-split exact matvec!
    const std::int32_t K = 256, N = 256;
    for (const int bits : {2, 3, 4}) {
        const std::size_t kt = K / 16, nt = N / 16, tile_u16 = static_cast<std::size_t>(16 * bits);
        std::vector<std::uint16_t> kmajor(kt * nt * tile_u16);
        std::mt19937 rng(static_cast<std::uint32_t>(100 + bits));
        for (auto& w : kmajor) { w = static_cast<std::uint16_t>(rng() & 0xFFFFU); }

        std::vector<std::uint16_t> nmajor(kmajor.size());
        for (std::size_t kti = 0; kti < kt; ++kti) {
            for (std::size_t nti = 0; nti < nt; ++nti) {
                std::copy_n(kmajor.data() + (kti * nt + nti) * tile_u16, tile_u16,
                            nmajor.data() + (nti * kt + kti) * tile_u16);
            }
        }
        std::vector<std::uint16_t> suh(K), svh(N);
        for (std::int32_t i = 0; i < K; ++i) { suh[static_cast<std::size_t>(i)] = f32_to_fp16_bits(0.5F + 0.01F * static_cast<float>(i % 16)); }
        for (std::int32_t i = 0; i < N; ++i) { svh[static_cast<std::size_t>(i)] = f32_to_fp16_bits(0.75F - 0.02F * static_cast<float>(i % 16)); }

        std::vector<double> w_km, w_nm;
        decode_exl3_matrix_f64(kmajor.data(), suh.data(), svh.data(), K, N, bits,
                               QuantLayout::Exl3TileKMajor, w_km);
        decode_exl3_matrix_f64(nmajor.data(), suh.data(), svh.data(), K, N, bits,
                               QuantLayout::Exl3TileNMajor, w_nm);
        REQUIRE(w_km.size() == w_nm.size());
        for (std::size_t i = 0; i < w_km.size(); ++i) {
            CHECK(w_km[i] == doctest::Approx(w_nm[i]).epsilon(1e-12));
        }

        // ETP=2 N-split (w1/w3): split NMajor tiles in half along N ([0..127] and [128..255])
        const std::size_t half_nt = nt / 2;
        std::vector<double> w_n0, w_n1;
        decode_exl3_matrix_f64(nmajor.data(), suh.data(), svh.data(), K, N / 2, bits,
                               QuantLayout::Exl3TileNMajor, w_n0);
        decode_exl3_matrix_f64(nmajor.data() + half_nt * kt * tile_u16, suh.data(),
                               svh.data() + N / 2, K, N / 2, bits, QuantLayout::Exl3TileNMajor, w_n1);
        for (std::int32_t r = 0; r < K; ++r) {
            for (std::int32_t c = 0; c < N / 2; ++c) {
                CHECK(w_n0[static_cast<std::size_t>(r * (N / 2) + c)] ==
                      doctest::Approx(w_km[static_cast<std::size_t>(r * N + c)]).epsilon(1e-12));
                CHECK(w_n1[static_cast<std::size_t>(r * (N / 2) + c)] ==
                      doctest::Approx(w_km[static_cast<std::size_t>(r * N + (N / 2) + c)]).epsilon(1e-12));
            }
        }
    }

    // Verify MoE operand validator accepts EXL3_MUL1_B2/B3/B4 with 128-alignment (H=5120, I_etp2=1152)
    MoeFfnSpec ffn{};
    ffn.hidden         = 5120;
    ffn.intermediate   = 1152;
    ffn.gate_up_qtype  = QType::EXL3_MUL1_B3;
    ffn.down_qtype     = QType::EXL3_MUL1_B2;
    ffn.gate_up_layout = QuantLayout::Exl3TileNMajor;
    ffn.down_layout    = QuantLayout::Exl3TileKMajor;
    ffn.activation     = {MoeActivationKind::ClampedSwiGlu, 10.0F, 0.0F, 0.0F};
    CHECK_NOTHROW(validate_moe_ffn_spec(ffn, "exl3_etp2"));

    // Unaligned intermediate (e.g. 1200 % 128 != 0) MUST throw
    ffn.intermediate = 1200;
    CHECK_THROWS_AS(validate_moe_ffn_spec(ffn, "exl3_bad"), std::invalid_argument);
}

TEST_CASE("dsv41: TopKSqrtSoftplus routing with bias_vl & image_token_mask") {
    MoeRoutingSpec spec{};
    spec.hidden                = 16;
    spec.experts               = 8;
    spec.top_k                 = 3;
    spec.kind                  = MoeRoutingKind::TopKSqrtSoftplus;
    spec.renormalize           = true;
    spec.scaling_factor        = 1.5F;
    spec.normalization_epsilon = 1e-20F;
    spec.gate_temperature      = 2.0F;
    CHECK_NOTHROW(validate_moe_routing_spec(spec));

    // Reject invalid gate_temperature or shared_gate
    MoeRoutingSpec bad = spec;
    bad.gate_temperature = 0.0F;
    CHECK_THROWS_AS(validate_moe_routing_spec(bad), std::invalid_argument);
    bad = spec;
    bad.has_shared_gate = true;
    CHECK_THROWS_AS(validate_moe_routing_spec(bad), std::invalid_argument);

    // Two identical input tokens: token 0 text (uses bias), token 1 image (uses bias_vl)
    std::vector<std::uint16_t> x(2 * 16, float_to_bf16_bits_rn(1.0F));
    std::vector<std::uint16_t> ctrl(8 * 16, float_to_bf16_bits_rn(0.0F));
    for (int e = 0; e < 8; ++e) {
        ctrl[static_cast<std::size_t>(e * 16)] = float_to_bf16_bits_rn(static_cast<float>(e) * 0.25F);
    }
    const std::array<float, 8> bias    = {10.0F, 9.0F, 8.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    const std::array<float, 8> bias_vl = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 8.0F, 9.0F, 10.0F};
    const std::array<std::uint8_t, 2> img_mask = {0, 1};

    std::vector<std::int32_t> ids;
    std::vector<float> wts;
    reference_route_tokens_f64(x.data(), 2, spec, ctrl.data(), bias.data(), nullptr, 1, 2, ids, wts,
                               nullptr, bias_vl.data(), img_mask.data());
    // Token 0 selects {0, 1, 2} from bias; Token 1 selects {7, 6, 5} from bias_vl
    CHECK(ids[0] == 0);
    CHECK(ids[1] == 1);
    CHECK(ids[2] == 2);
    CHECK(ids[3] == 7);
    CHECK(ids[4] == 6);
    CHECK(ids[5] == 5);
    // Weights sum to scaling_factor = 1.5 (raw unbiased sqrt(softplus) normalized!)
    CHECK(wts[0] + wts[1] + wts[2] == doctest::Approx(1.5F).epsilon(1e-5));
    CHECK(wts[3] + wts[4] + wts[5] == doctest::Approx(1.5F).epsilon(1e-5));
}

TEST_CASE("dsv41: RoPE head_dim=512, rotary_offset=448 & inverse exact invertibility") {
    const std::int32_t D = 512, H = 2, T = 3;
    std::vector<std::uint16_t> x(static_cast<std::size_t>(T * H * D));
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = float_to_bf16_bits_rn(std::sin(static_cast<float>(i) * 0.13F));
    }
    const std::array<std::int32_t, 3> pos = {0, 17, 131072};
    RopeSpec fwd{};
    fwd.layout        = RopeLayout::Interleaved;
    fwd.rotary_dim    = 64;
    fwd.rotary_offset = 448;
    fwd.theta         = 160000.0F;
    fwd.inverse       = false;

    std::vector<double> y_fwd;
    reference_rope_1d_f64(x, pos, D, H, fwd, {}, y_fwd);

    // Prefix [0, 448) MUST be untouched!
    for (std::int32_t t = 0; t < T; ++t) {
        for (std::int32_t h = 0; h < H; ++h) {
            const std::size_t base = static_cast<std::size_t>((t * H + h) * D);
            for (std::int32_t d = 0; d < 448; ++d) {
                CHECK(y_fwd[base + static_cast<std::size_t>(d)] ==
                      static_cast<double>(bf16_bits_to_float(x[base + static_cast<std::size_t>(d)])));
            }
        }
    }

    // Apply inverse RoPE on BF16-rounded forward output -> recovers original tail within BF16 precision
    std::vector<std::uint16_t> y_fwd_bf16(y_fwd.size());
    for (std::size_t i = 0; i < y_fwd.size(); ++i) {
        y_fwd_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(y_fwd[i]));
    }
    RopeSpec inv = fwd;
    inv.inverse  = true;
    std::vector<double> y_inv;
    reference_rope_1d_f64(y_fwd_bf16, pos, D, H, inv, {}, y_inv);
    for (std::size_t i = 0; i < x.size(); ++i) {
        CHECK(y_inv[i] == doctest::Approx(static_cast<double>(bf16_bits_to_float(x[i]))).epsilon(2e-2));
    }
}

TEST_CASE("dsv41: Interleaved pre_mix mHC with BF16 projection, FP32 base/scale & DSpark pre-norm tap") {
    const MhcGeometry g{32, 4};
    const int rows = g.projection_rows(), width = g.residual_width(), m = 2;
    std::vector<std::uint16_t> res(static_cast<std::size_t>(m * width));
    for (std::size_t i = 0; i < res.size(); ++i) {
        res[i] = float_to_bf16_bits_rn(std::cos(static_cast<float>(i) * 0.11F));
    }
    std::vector<std::uint16_t> proj_bf16(static_cast<std::size_t>(rows * width),
                                         float_to_bf16_bits_rn(0.01F));
    std::vector<float> base_f32(static_cast<std::size_t>(rows), 0.05F);
    std::vector<float> scale_f32 = {0.1F, 0.1F, 0.1F};
    std::vector<float> gamma_f32(static_cast<std::size_t>(g.hidden), 1.0F);
    std::vector<float> ext_pre   = {1.0F, 0.0F, 0.0F, 0.0F, 0.25F, 0.25F, 0.25F, 0.25F};

    MhcPreWeights w{};
    w.projection.qtype  = QType::BF16;
    w.projection.layout = QuantLayout::Contiguous;
    w.projection.qdata  = proj_bf16.data();
    w.base.dtype        = DType::FP32;
    w.base.data         = base_f32.data();
    w.scale.dtype       = DType::FP32;
    w.scale.data        = scale_f32.data();
    w.gamma.dtype       = DType::FP32;
    w.gamma.data        = gamma_f32.data();

    MhcParams p{};
    p.coeff_epsilon              = 1e-20F;
    p.branch_epsilon             = 1e-20F;
    p.pre_epsilon      = 1e-6F;
    p.sinkhorn_epsilon = 1e-6F;

    const auto pre_out = reference_mhc_pre_f64(g, res, w, p, ext_pre);
    REQUIRE(pre_out.pre.size() == static_cast<std::size_t>(m * g.streams));
    // Column 0 external_pre_mix = [1, 0, 0, 0] -> block_input equals RMSNorm(stream 0)
    double sq0 = 0.0;
    for (int d = 0; d < g.hidden; ++d) {
        const double v = static_cast<double>(bf16_bits_to_float(res[static_cast<std::size_t>(d)]));
        sq0 += v * v;
    }
    const double inv0 = 1.0 / std::sqrt(sq0 / g.hidden + 1e-20);
    for (int d = 0; d < g.hidden; ++d) {
        const double v = static_cast<double>(bf16_bits_to_float(res[static_cast<std::size_t>(d)]));
        CHECK(pre_out.block_input[static_cast<std::size_t>(d)] == doctest::Approx(v * inv0).epsilon(1e-6));
    }

    // Final weighted collapse with collapse_pre_mix (L39 / DSpark) + pre-norm tap check
    std::vector<std::uint16_t> blk(static_cast<std::size_t>(m * g.hidden), float_to_bf16_bits_rn(0.5F));
    std::vector<float> post_f(pre_out.post.begin(), pre_out.post.end());
    std::vector<float> mix_f(pre_out.mix.begin(), pre_out.mix.end());
    std::vector<float> ffn_pre_f(pre_out.pre.begin(), pre_out.pre.end());
    const auto post_res = reference_mhc_post_f64(g, res, blk, post_f, mix_f, w.gamma, 1e-20F,
                                                 nullptr, ffn_pre_f);
    REQUIRE(post_res.collapsed_pre_norm.size() == static_cast<std::size_t>(m * g.hidden));
    CHECK(post_res.hidden.size() == static_cast<std::size_t>(m * g.hidden));
}

TEST_CASE("dsv41: Engram 64-bit hash chunk invariance, DEAD isolation, 264B MXFP8 & gated residual") {
    // 1. Deterministic 64-bit hash: full sequence MUST equal arbitrary chunked split via history_in/out!
    const std::array<std::int32_t, 16> cmap = {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<std::int64_t, 4> mult  = {1000003LL, 2000003LL, 3000017LL, 4000037LL};
    const std::array<std::int64_t, 6> primes  = {101, 103, 107, 109, 113, 127};
    const std::array<std::int64_t, 6> offsets = {0, 101, 204, 311, 420, 533};

    EngramHashSpec hspec{};
    hspec.max_ngram_size       = 4;
    hspec.num_heads            = 2;
    hspec.pad_compressed_id    = 2;
    hspec.compressed_token_map = cmap;
    hspec.multipliers          = mult;
    hspec.primes               = primes;
    hspec.offsets              = offsets;

    const std::array<std::int32_t, 8> seq   = {3, 4, 5, 6, 7, 8, 9, 10};
    const std::array<std::uint8_t, 8> mask  = {1, 1, 1, 0, 1, 1, 1, 1}; // pos 3 is image/DEAD
    std::vector<std::int64_t> full_hashes(8 * 6);
    compute_engram_hashes_cpu(hspec, {}, seq, mask, full_hashes);

    // Split into [0..2], [3..4], [5..7] with history handoff
    std::vector<std::int64_t> chunk_hashes(8 * 6);
    std::array<std::int32_t, 3> hist = {kEngramDeadToken, kEngramDeadToken, kEngramDeadToken};
    compute_engram_hashes_cpu(hspec, {}, std::span(seq).subspan(0, 3), std::span(mask).subspan(0, 3),
                              std::span(chunk_hashes).subspan(0, 3 * 6), hist);
    compute_engram_hashes_cpu(hspec, hist, std::span(seq).subspan(3, 2), std::span(mask).subspan(3, 2),
                              std::span(chunk_hashes).subspan(3 * 6, 2 * 6), hist);
    compute_engram_hashes_cpu(hspec, hist, std::span(seq).subspan(5, 3), std::span(mask).subspan(5, 3),
                              std::span(chunk_hashes).subspan(5 * 6, 3 * 6), hist);
    CHECK(chunk_hashes == full_hashes);

    // DEAD isolation: token 4 (right after DEAD at pos 3) MUST hash identically to a fresh sequence starting at token 4!
    std::vector<std::int64_t> fresh_from_4(6);
    compute_engram_hashes_cpu(hspec, {}, std::span(seq).subspan(4, 1), {}, fresh_from_4);
    for (int c = 0; c < 6; ++c) {
        CHECK(full_hashes[4 * 6 + c] == fresh_from_4[static_cast<std::size_t>(c)]);
    }

    // 2. 264 B MXFP8 dequant + gated residual with active_mask==0 exact bit passthrough
    std::vector<std::uint8_t> row264(kEngramMxfp8RowBytes, 0);
    for (int i = 0; i < 256; ++i) { row264[static_cast<std::size_t>(i)] = 0x38; } // FP8 E4M3FN 1.0
    for (int g = 0; g < 8; ++g) { row264[256 + g] = 128; }                         // UE8M0 2^1 = 2.0
    std::vector<double> dq;
    reference_engram_mxfp8_dequant_f64(row264, 1, 1, 256, dq);
    REQUIRE(dq.size() == 256);
    CHECK(dq[0] == doctest::Approx(2.0).epsilon(1e-12));
    CHECK(dq[255] == doctest::Approx(2.0).epsilon(1e-12));

    const std::int32_t H = 16, S = 4, T = 2;
    std::vector<std::uint16_t> key(static_cast<std::size_t>(T * S * H), float_to_bf16_bits_rn(1.0F));
    std::vector<std::uint16_t> val(static_cast<std::size_t>(T * H), float_to_bf16_bits_rn(3.0F));
    std::vector<double> qkw(static_cast<std::size_t>(S * H), 1.0);
    std::vector<std::uint16_t> res(static_cast<std::size_t>(T * S * H), float_to_bf16_bits_rn(1.5F));
    const std::array<std::uint8_t, 2> amask = {1, 0};
    std::vector<double> out_f64;
    std::vector<std::uint16_t> out_bf16;
    reference_engram_gated_residual_f64(key, val, qkw, res, amask, H, S, T, {}, out_f64, &out_bf16);

    // Token 1 (active_mask == 0): bit-exact residual passthrough
    for (std::size_t i = static_cast<std::size_t>(S * H); i < res.size(); ++i) {
        CHECK(out_bf16[i] == res[i]);
    }
    // Token 0 (active_mask == 1): dot = H * 1 * 1 / sqrt(H) = 4.0 -> sqrt(4) = 2.0 -> gate = sigmoid(2.0)
    const double expected_t0 = 1.5 + (1.0 / (1.0 + std::exp(-2.0))) * 3.0;
    CHECK(out_f64[0] == doctest::Approx(expected_t0).epsilon(1e-10));
}

TEST_CASE("dsv41: DSpark Markov logits, pre-norm confidence_head & exact lossless rejection sampling") {
    // 1. Markov logits + confidence_head
    const std::int32_t V = 4, R = 8, B = 2, H = 16;
    std::vector<double> base_logits(static_cast<std::size_t>(B * V), 1.0);
    std::vector<std::uint16_t> m_emb(static_cast<std::size_t>(B * R), float_to_bf16_bits_rn(0.5F));
    std::vector<std::uint16_t> m_head(static_cast<std::size_t>(V * R), float_to_bf16_bits_rn(0.25F));
    std::vector<double> m_out;
    reference_markov_logits_f64(base_logits, m_emb, m_head, V, R, B, m_out);
    CHECK(m_out[0] == doctest::Approx(1.0 + 8 * 0.5 * 0.25).epsilon(1e-12));

    std::vector<std::uint16_t> pre_norm_h(static_cast<std::size_t>(B * H), float_to_bf16_bits_rn(2.0F));
    std::vector<double> proj(static_cast<std::size_t>(H + R), 0.1);
    std::vector<double> conf;
    reference_markov_confidence_head_f64(pre_norm_h, m_emb, proj, H, R, B, conf);
    CHECK(conf[0] == doctest::Approx(H * 2.0 * 0.1 + R * 0.5 * 0.1).epsilon(1e-12));

    // 2. Exact speculative rejection sampling: RNG step_nonce decoupling + exact target distribution preservation!
    const double u_a = reference_exact_uniform_f64(12345ULL, 77, SamplePurpose::SpeculativeAccept, 0);
    const double u_b = reference_exact_uniform_f64(12345ULL, 77, SamplePurpose::SpeculativeAccept, 1);
    CHECK(u_a != u_b);

    // 1-step Monte Carlo unbiasedness check: P = [0.10, 0.20, 0.30, 0.40], Q = [0.40, 0.30, 0.20, 0.10]
    const std::array<double, 8> target_p   = {0.10, 0.20, 0.30, 0.40, 0.25, 0.25, 0.25, 0.25};
    const std::array<double, 4> proposal_q = {0.40, 0.30, 0.20, 0.10};
    std::array<std::int64_t, 4> counts     = {0, 0, 0, 0};
    constexpr int kTrials                  = 40000;
    for (int trial = 0; trial < kTrials; ++trial) {
        const double uq = reference_exact_uniform_f64(999ULL, 0, SamplePurpose::MarkovProposal,
                                                       static_cast<std::uint64_t>(trial));
        std::int32_t draft = 3;
        double cdf         = 0.0;
        for (int v = 0; v < 4; ++v) {
            cdf += proposal_q[static_cast<std::size_t>(v)];
            if (uq < cdf) {
                draft = v;
                break;
            }
        }
        const std::array<std::int32_t, 1> drafts = {draft};
        const auto res = reference_accept_exact_f64(
            target_p, proposal_q, drafts, 4, 1, 10, 7777ULL, static_cast<std::uint64_t>(trial), false);
        counts[static_cast<std::size_t>(res.licensed_tokens[0])] += 1;
    }
    for (int v = 0; v < 4; ++v) {
        const double emp = static_cast<double>(counts[static_cast<std::size_t>(v)]) / kTrials;
        CHECK(emp == doctest::Approx(target_p[static_cast<std::size_t>(v)]).epsilon(0.015));
    }
}

TEST_CASE("dsv41: native_weight Raw 3D & grouped_linear contract and FP64 reference") {
    constexpr std::uint64_t G = 4, N_g = 16, K_g = 64;
    const std::uint64_t shape3[3] = {G, N_g, K_g};

    for (const auto& [qt, lay] : std::array{
             std::pair{QType::BF16, QuantLayout::Contiguous},
             std::pair{QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale},
             std::pair{QType::MXFP8, QuantLayout::RowGroupScale},
         }) {
        const auto geom = weight_geometry(qt, lay, shape3);
        std::vector<std::byte> buf(geom.bytes, std::byte{0x38});
        WeightParent parent{geom, MemoryKind::Device, 0, buf.data(), {}, {}};
        WeightView full_view{{G, N_g, K_g}, {{&parent, 0U, geom.elements}}};
        const Weight w3 = native_weight(full_view);
        CHECK(w3.ndim == 3);
        CHECK(w3.shape[0] == static_cast<std::int32_t>(G));
        CHECK(w3.shape[1] == static_cast<std::int32_t>(N_g));
        CHECK(w3.shape[2] == static_cast<std::int32_t>(K_g));
        CHECK(w3.n == static_cast<std::int32_t>(N_g));
        CHECK(w3.k == static_cast<std::int32_t>(K_g));
        CHECK(w3.prepared.storage_tag == 0U);
        CHECK_NOTHROW(validate_device_weight_3d_raw(w3, "test_3d"));
        // 3D weight MUST be rejected by 2D linear validator!
        CHECK_THROWS_AS(validate_device_weight_2d(w3, "test_2d_reject"), std::invalid_argument);

        // Group sub-slice [1..3) along axis 0
        const std::uint64_t g_elems = N_g * K_g;
        WeightView sub_view{{2, N_g, K_g}, {{&parent, g_elems, 3 * g_elems}}};
        const Weight w_sub = native_weight(sub_view);
        CHECK(w_sub.ndim == 3);
        CHECK(w_sub.shape[0] == 2);
        CHECK(w_sub.qdata == buf.data() + N_g * geom.code_bytes_per_row);
        if (geom.scale_bytes > 0) {
            CHECK(w_sub.scales == buf.data() + geom.scale_offset + N_g * geom.scale_row_bytes);
        }

        // Unaligned group slice must throw
        CHECK_THROWS_AS((void)native_weight({{2, N_g, K_g}, {{&parent, K_g, K_g + 2 * g_elems}}}),
                        std::invalid_argument);
        // Prepared 3D weight must throw
        WeightParent prep_parent       = parent;
        prep_parent.prepared.storage_tag = 7U;
        CHECK_THROWS_AS((void)native_weight({{G, N_g, K_g}, {{&prep_parent, 0U, geom.elements}}}),
                        std::invalid_argument);

        // Grouped linear operand validation (Tensor, Packet, T==0)
        std::vector<std::byte> xbuf(3 * G * K_g * 2), ybuf(3 * G * N_g * 2), obuf(1024);
        Tensor xt(xbuf.data(), MemoryKind::Device, 0, DType::BF16,
                  {static_cast<std::int32_t>(K_g), static_cast<std::int32_t>(G), 3});
        Tensor yt(ybuf.data(), MemoryKind::Device, 0, DType::BF16,
                  {static_cast<std::int32_t>(N_g), static_cast<std::int32_t>(G), 3});
        CHECK_NOTHROW(validate_grouped_linear_operands(xt, w3, yt, 0));
        CHECK_NOTHROW(validate_grouped_linear_operands(Tensor{}, w3, Tensor{}, 0));
        CHECK_THROWS_AS(validate_grouped_linear_operands(Tensor{}, w3, yt, 0),
                        std::invalid_argument);

        ActivationPacket pkt{};
        pkt.k              = static_cast<std::int32_t>(K_g);
        pkt.tokens         = static_cast<std::int32_t>(G * 3);
        pkt.opaque_storage = MemorySpan{obuf.data(), obuf.size(), MemoryKind::Device, 0};
        CHECK_NOTHROW(validate_grouped_linear_packet_operands(pkt, w3, yt, 0));
        pkt.tokens = 3; // Wrong: must be G * T
        CHECK_THROWS_AS(validate_grouped_linear_packet_operands(pkt, w3, yt, 0),
                        std::invalid_argument);
    }

    // Verify reference_grouped_linear_f64 matches independent per-group reference_linear_f64
    const std::int32_t g_cnt = 3, ng = 8, kg = 32, T = 5;
    std::vector<std::uint16_t> w_bf16(static_cast<std::size_t>(g_cnt * ng * kg));
    std::vector<std::uint16_t> x_bf16(static_cast<std::size_t>(T * g_cnt * kg));
    for (std::size_t i = 0; i < w_bf16.size(); ++i) {
        w_bf16[i] = float_to_bf16_bits_rn(std::sin(static_cast<float>(i) * 0.17F));
    }
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        x_bf16[i] = float_to_bf16_bits_rn(std::cos(static_cast<float>(i) * 0.23F));
    }
    HostWeightView w0{QType::BF16, QuantLayout::Contiguous, ng, kg, kg, w_bf16.data(), nullptr,
                      nullptr, 1.0F};
    std::vector<double> grouped_out;
    reference_grouped_linear_f64(w0, g_cnt, x_bf16.data(), T, grouped_out);
    for (std::int32_t g = 0; g < g_cnt; ++g) {
        HostWeightView wg = w0;
        wg.qdata          = w_bf16.data() + static_cast<std::size_t>(g) * ng * kg;
        std::vector<std::uint16_t> xg(static_cast<std::size_t>(T * kg));
        for (std::int32_t t = 0; t < T; ++t) {
            std::copy_n(x_bf16.data() + static_cast<std::size_t>(t * g_cnt + g) * kg, kg,
                        xg.data() + static_cast<std::size_t>(t) * kg);
        }
        std::vector<double> lin_out;
        reference_linear_f64(wg, xg.data(), T, nullptr, nullptr, {}, lin_out);
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t r = 0; r < ng; ++r) {
                const double a = grouped_out[static_cast<std::size_t>(t * g_cnt + g) * ng + r];
                const double b = lin_out[static_cast<std::size_t>(t * ng + r)];
                CHECK(a == doctest::Approx(b).epsilon(1e-12));
            }
        }
    }
}

TEST_CASE("dsv41: CSA2 4-slot ring ca_state rollback, attention options & inverse_rope DCP=2 linearity") {
    // 1. Power-of-two ca_slots and batched T <= 2*(ca_slots-1) contract checks
    Csa2CaStateView ca{};
    CHECK(ca.ca_slots == 4);
    CHECK_NOTHROW(validate_csa2_ca_batched_tokens(6, 2, 4, "ca_batched"));
    CHECK_THROWS_AS(validate_csa2_ca_batched_tokens(7, 2, 4, "ca_batched"), std::invalid_argument);
    CHECK_THROWS_AS(validate_csa2_ca_batched_tokens(4, 2, 7, "ca_pow2"), std::invalid_argument);

    // 2. Odd & even start x W=6 speculative step: every accept count k=0..6 has exact uncorrupted carry!
    const std::int32_t D = 32;
    std::vector<double> gain(D, 1.0);
    for (const std::int32_t start_pos : {28, 29}) {
        std::vector<float> init_kv(4 * D, 0.0F), init_s(4 * D, -1e9F);
        if (start_pos & 1) {
            const int pre_slot = ((start_pos - 1) >> 1) & 3;
            for (int d = 0; d < D; ++d) {
                init_kv[pre_slot * D + d] = 1.25F + 0.01F * d;
                init_s[pre_slot * D + d]  = 0.5F;
            }
        }
        std::vector<float> step_kv(6 * D), step_g(6 * D);
        for (int i = 0; i < 6 * D; ++i) {
            step_kv[i] = 0.2F + 0.03F * ((i * 7) % 19);
            step_g[i]  = -0.5F + 0.1F * ((i * 5) % 11);
        }
        std::vector<float> after_kv = init_kv, after_s = init_s;
        (void)reference_csa2_compress_host(step_kv, step_g, gain, 1e-20F, D, 2, start_pos, 6,
                                           after_kv, after_s, 4, false);
        // For every k in [0..6], if (start_pos + k) is odd, the carried token at (start_pos + k - 1)
        // MUST sit intact in after_kv / after_s at slot ((start_pos + k - 1) >> 1) & 3!
        for (int k = 0; k <= 6; ++k) {
            const int next_f = start_pos + k;
            if ((next_f & 1) == 0) { continue; }
            const int carried_pos = next_f - 1;
            const int slot        = (carried_pos >> 1) & 3;
            for (int d = 0; d < D; ++d) {
                const float exp_kv = (k == 0) ? init_kv[slot * D + d] : step_kv[(k - 1) * D + d];
                const float exp_s  = (k == 0) ? init_s[slot * D + d] : step_g[(k - 1) * D + d];
                CHECK(after_kv[slot * D + d] == exp_kv);
                CHECK(after_s[slot * D + d] == exp_s);
            }
        }
    }

    // 3. Csa2AttentionOptions validation: lse_out + out_packet forbidden, inverse_rope validated
    Csa2Geometry g{};
    std::vector<std::byte> dummy(4096);
    Tensor out_t(dummy.data(), MemoryKind::Device, 0, DType::BF16, {512, 64, 2});
    Tensor lse_t(dummy.data(), MemoryKind::Device, 0, DType::FP32, {64, 2});
    ActivationPacketPlan plan{};
    plan.packet_bytes  = 1024;
    plan.requires_bf16 = false;
    ActivationPacket pkt{};
    pkt.k              = 4096;
    pkt.tokens         = 16; // G = (64*512)/4096 = 8, total_q = 2 -> 16
    pkt.opaque_storage = MemorySpan{dummy.data(), 1024, MemoryKind::Device, 0};

    RopeSpec inv_rope{};
    inv_rope.layout        = RopeLayout::Interleaved;
    inv_rope.rotary_dim    = 64;
    inv_rope.rotary_offset = 448;
    inv_rope.theta         = 160000.0F;
    inv_rope.inverse       = true;

    Csa2AttentionOptions opts{};
    opts.inverse_rope = &inv_rope;
    opts.out_plan     = &plan;
    opts.out_packet   = &pkt;
    CHECK_NOTHROW(validate_csa2_attention_options(opts, g, 2, Tensor{}, 0, "csa2_opts"));

    // Forbidden: lse_out != nullptr && out_packet != nullptr
    opts.lse_out = &lse_t;
    CHECK_THROWS_AS(validate_csa2_attention_options(opts, g, 2, out_t, 0, "csa2_opts"),
                    std::invalid_argument);
    opts.lse_out = nullptr;

    // Forbidden: inverse_rope with inverse == false
    RopeSpec fwd_rope = inv_rope;
    fwd_rope.inverse  = false;
    opts.inverse_rope = &fwd_rope;
    CHECK_THROWS_AS(validate_csa2_attention_options(opts, g, 2, out_t, 0, "csa2_opts"),
                    std::invalid_argument);
    opts.inverse_rope = &inv_rope;

    // Forbidden: empty out when requires_bf16 == true
    plan.requires_bf16 = true;
    CHECK_THROWS_AS(validate_csa2_attention_options(opts, g, 2, Tensor{}, 0, "csa2_opts"),
                    std::invalid_argument);
    plan.requires_bf16 = false;

    // Forbidden: out_plan without out_packet
    opts.out_packet = nullptr;
    CHECK_THROWS_AS(validate_csa2_attention_options(opts, g, 2, out_t, 0, "csa2_opts"),
                    std::invalid_argument);

    // 4. Epilogue inverse_rope commutes linearly with DCP=2 LSE merge!
    Csa2Geometry ag{};
    ag.query_heads = 2;
    ag.head_dim    = 128;
    ag.rope_dim    = 32;
    ag.window_size = 16;
    ag.swa_ring_slots = 22;
    ag.compress_ratio = 0;
    const auto swa_q = context::KvQuantFormat::None;
    Csa2KvFormat kvf{};
    kvf.swa_kv_quant = swa_q;
    const std::size_t sb = kvf.swa_slot_bytes(ag.head_dim);
    std::mt19937 rng(77);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<std::uint8_t> cur_temp(static_cast<std::size_t>(4) * sb);
    std::vector<std::int32_t> cur_pos = {10, 11, 12, 13};
    for (int t = 0; t < 4; ++t) {
        std::vector<double> v(ag.head_dim);
        for (double& x : v) { x = dist(rng); }
        csa2_encode_swa_slot(v, swa_q, std::span(cur_temp).subspan(t * sb, sb));
    }
    std::vector<std::uint8_t> r_full(ag.local_swa_ring_slots(1) * sb, 0);
    std::vector<std::uint8_t> r_0(ag.local_swa_ring_slots(2) * sb, 0);
    std::vector<std::uint8_t> r_1(ag.local_swa_ring_slots(2) * sb, 0);
    std::vector<double> q_f64(4 * ag.query_heads * ag.head_dim);
    for (double& x : q_f64) { x = dist(rng); }
    RopeSpec inv128{};
    inv128.layout        = RopeLayout::Interleaved;
    inv128.rotary_dim    = 32;
    inv128.rotary_offset = 96;
    inv128.theta         = 160000.0F;
    inv128.inverse       = true;
    std::vector<double> o_full, l_full, o_0, l_0, o_1, l_1;
    reference_csa2_attention_seq_f64(q_f64, r_full, 10, cur_temp, cur_pos, {}, {}, {}, {}, 0, false,
                                     ag, swa_q, 0, 1, 0.0, o_full, l_full, &inv128);
    reference_csa2_attention_seq_f64(q_f64, r_0, 10, cur_temp, cur_pos, {}, {}, {}, {}, 0, false,
                                     ag, swa_q, 0, 2, 0.0, o_0, l_0, &inv128);
    reference_csa2_attention_seq_f64(q_f64, r_1, 10, cur_temp, cur_pos, {}, {}, {}, {}, 0, false,
                                     ag, swa_q, 1, 2, 0.0, o_1, l_1, &inv128);
    for (int q = 1; q < 4; ++q) { // q>=1 has non-empty domain on both ranks
        for (int h = 0; h < ag.query_heads; ++h) {
            const std::size_t li = static_cast<std::size_t>(q * ag.query_heads + h);
            const double m       = std::max(l_0[li], l_1[li]);
            const double w0      = std::exp(l_0[li] - m);
            const double w1      = std::exp(l_1[li] - m);
            for (int d = 0; d < ag.head_dim; ++d) {
                const std::size_t oi = li * ag.head_dim + d;
                CHECK((w0 * o_0[oi] + w1 * o_1[oi]) / (w0 + w1) ==
                      doctest::Approx(o_full[oi]).epsilon(1e-12));
            }
        }
    }
}

TEST_CASE("dsv41: sample_proposal_candidates CPU reference & vision_unfold_3x3 C-order [C,3,3]") {
    // 1. sample_proposal_candidates multi-rank merge + ParallelFilter + exact marginal with accept_exact
    constexpr std::array<double, 4> q_probs = {0.40, 0.30, 0.20, 0.10};
    constexpr std::array<double, 8> p_probs = {0.10, 0.20, 0.30, 0.40, 0.25, 0.25, 0.25, 0.25};
    constexpr std::int32_t K_in = 4, R = 2;
    std::vector<std::uint64_t> gathered(static_cast<std::size_t>(K_in * 1 * R), 0ULL);
    for (int i = 0; i < 4; ++i) {
        const int r   = i % R;
        const int idx = i / R;
        gathered[static_cast<std::size_t>(r * K_in + idx)] =
            pack_candidate_order_key(static_cast<float>(std::log(q_probs[i])), i);
    }
    SamplingConfig cfg{};
    cfg.temperature = 1.0F;
    cfg.top_k       = 20;
    cfg.seed        = 5555ULL;
    const std::array<SamplingConfig, 1> cfgs = {cfg};
    const std::array<std::int32_t, 1> pos    = {42};
    std::array<std::int64_t, 4> hist         = {0, 0, 0, 0};
    constexpr int kTrials                    = 20000;
    for (int t = 0; t < kTrials; ++t) {
        const std::array<std::uint64_t, 1> nonces = {static_cast<std::uint64_t>(t)};
        const auto prop = reference_sample_proposal_f64(
            gathered, K_in, 1, R, CandidateFormat::Keys, cfgs, pos, nonces, 0, {}, 4);
        std::array<double, 4> q_dense{};
        for (int i = 0; i < 4; ++i) {
            if (prop.candidate_ids[i] >= 0) { q_dense[prop.candidate_ids[i]] = prop.proposal_probs[i]; }
        }
        const std::array<std::int32_t, 1> draft = {prop.drafts[0]};
        const auto acc = reference_accept_exact_f64(p_probs, q_dense, draft, 4, 1, 42, 7777ULL,
                                                    static_cast<std::uint64_t>(t), false);
        hist[acc.licensed_tokens[0]] += 1;
    }
    for (int v = 0; v < 4; ++v) {
        CHECK(static_cast<double>(hist[v]) / kTrials == doctest::Approx(p_probs[v]).epsilon(0.02));
    }

    // 2. vision_unfold_3x3 exact C-order [C, kh=3, kw=3]: out[c * 9 + kh * 3 + kw, out_tok]
    const std::int32_t C = 4;
    // Two images: img0 = 4x5 (20 patches -> 2x2=4 out tokens), img1 = 2x2 (4 patches -> 1x1=1 out token)
    const std::array<std::int32_t, 4> grid_hw = {4, 5, 2, 2};
    std::vector<std::uint16_t> patches(24 * C);
    for (std::size_t i = 0; i < patches.size(); ++i) {
        patches[i] = static_cast<std::uint16_t>(0x3C00U + i); // unique bit pattern per element
    }
    const auto unfolded = reference_vision_unfold_3x3_u16(patches, grid_hw, C);
    REQUIRE(unfolded.size() == 5ULL * 9ULL * C);
    // Token 0 (img0, oh=0, ow=0): (kh=1, kw=2) -> patch (1, 2) = index 1*5+2 = 7
    for (std::int32_t c = 0; c < C; ++c) {
        CHECK(unfolded[0 * 9 * C + c * 9 + 1 * 3 + 2] == patches[7 * C + c]);
    }
    // Token 3 (img0, oh=1, ow=1): ih=3, iw=3 -> valid patch 3*5+3=18; ih=4 or iw=5 -> 0x0000 pad!
    for (std::int32_t c = 0; c < C; ++c) {
        CHECK(unfolded[3 * 9 * C + c * 9 + 0 * 3 + 0] == patches[18 * C + c]);
        CHECK(unfolded[3 * 9 * C + c * 9 + 1 * 3 + 0] == 0U);
        CHECK(unfolded[3 * 9 * C + c * 9 + 0 * 3 + 2] == 0U);
    }
    // Token 4 (img1, oh=0, ow=0): in_base = 20, (kh=1, kw=1) -> patch 20 + 1*2+1 = 23; kh=2 -> 0x0000
    for (std::int32_t c = 0; c < C; ++c) {
        CHECK(unfolded[4 * 9 * C + c * 9 + 1 * 3 + 1] == patches[23 * C + c]);
        CHECK(unfolded[4 * 9 * C + c * 9 + 2 * 3 + 0] == 0U);
    }

    // Operand validation checks
    std::vector<std::byte> pb(24 * C * 2), gb(4 * 4), ob(5 * 9 * C * 2);
    Tensor pt(pb.data(), MemoryKind::Device, 0, DType::BF16, {C, 24});
    Tensor gt(gb.data(), MemoryKind::Device, 0, DType::I32, {2, 2});
    Tensor ot(ob.data(), MemoryKind::Device, 0, DType::BF16, {9 * C, 5});
    CHECK_NOTHROW(validate_vision_unfold_3x3(pt, gt, ot, 0));
    Tensor bad_ot(ob.data(), MemoryKind::Device, 0, DType::BF16, {8 * C, 5});
    CHECK_THROWS_AS(validate_vision_unfold_3x3(pt, gt, bad_ot, 0), std::invalid_argument);
}
