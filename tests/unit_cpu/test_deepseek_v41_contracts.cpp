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
#include "common/speculative_config.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/engram_hasher.h"
#include "deepseek_v41/sharding.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/framing.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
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
                                       : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32
                                              ? DType::FP32
                                              : DType::UE8M0);
        kv_scales.quant          = fmt.compressed_kv_quant;
        kv_scales.leading_extent = fmt.compressed_kv_quant == context::KvQuantFormat::Nvfp4Group16Ue4m3
                                       ? 32U
                                       : (fmt.compressed_kv_quant == context::KvQuantFormat::Fp8PerTokenFp32
                                              ? 1U
                                              : 4U);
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

        if (fmt.has_index_k_scale_plane()) {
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
        }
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

    // Per-token FP8 + static-scale FP8 Indexer (page_tokens=64): 6 planes, exact 103,168 B/page!
    const auto fp8_pt_fmt = Csa2KvFormat::fp8_pertoken_static_idx(64);
    CHECK(fp8_pt_fmt.swa_slot_bytes(512) == 516);
    CHECK(fp8_pt_fmt.swa_code_row_bytes(512) == 512);
    CHECK(fp8_pt_fmt.swa_ring_scale_offset_bytes(512, 134) == 68608);
    CHECK(fp8_pt_fmt.swa_layer_bytes(512, 134) == 69144);
    CHECK(fp8_pt_fmt.planes_per_group() == 3U);
    CHECK(is_valid_csa2_kv_format(fp8_pt_fmt, 512, 128));
    const auto fp8_pt_compiled = context::compile_schema(make_dsv41_main_schema(fp8_pt_fmt),
                                                         std::size_t{20} << 30);
    REQUIRE(fp8_pt_compiled.paged_tracks.size() == 1);
    CHECK(fp8_pt_compiled.paged_tracks[0].planes.size() == 6);
    CHECK(fp8_pt_compiled.paged_tracks[0].stride_bytes == 103168);
    CHECK(fp8_pt_compiled.paged_tracks[0].slots_per_slab >= 20);
    CHECK(fp8_pt_compiled.kv_abi_fingerprint != native_compiled.kv_abi_fingerprint);
    CHECK(fp8_pt_compiled.kv_abi_fingerprint != fp8_compiled.kv_abi_fingerprint);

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
    SamplingRowDesc cfg{};
    cfg.temperature = 1.0F;
    cfg.top_k       = 20;
    cfg.seed        = 5555ULL;
    const std::array<SamplingRowDesc, 1> cfgs = {cfg};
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

namespace {

namespace dsv41 = ninfer::models::deepseek_v41;

void write_u64_le_dsv(std::byte* dst, std::uint64_t v) {
    for (unsigned i = 0; i < 8U; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    }
}

struct SyntheticDsv41Spec {
    std::uint32_t hidden_size        = 256;
    std::uint32_t vocab_size         = 256;
    std::uint32_t num_layers         = 40;
    std::uint32_t num_heads          = 16;
    std::uint32_t head_dim           = 512;
    std::uint32_t rope_head_dim      = 64;
    std::uint32_t q_lora_rank        = 128;
    std::uint32_t o_lora_rank        = 128;
    std::uint32_t o_groups           = 4;
    std::uint32_t window_size        = 128;
    std::uint32_t index_n_heads      = 32;
    std::uint32_t index_head_dim     = 128;
    std::uint32_t index_topk         = 64;
    std::uint32_t n_routed_experts   = 8;
    std::uint32_t n_activated        = 6;
    std::uint32_t moe_intermediate   = 256;
    std::uint32_t dspark_layers      = 3;
    std::uint32_t dspark_experts     = 4;
    std::uint32_t dspark_activated   = 3;
    std::uint32_t dspark_markov_rank = 32;
    std::uint32_t vision_layers      = 2;
    std::uint32_t vision_hidden      = 64;
    std::uint32_t vision_heads       = 4;
    std::uint32_t vision_inter       = 128;
    bool use_exl3_experts            = false;
    bool include_vision              = true;
    bool include_proposal_head       = true;
    bool include_confidence_head     = true;
    bool include_bias_vl             = true;
    bool include_engram              = true;
    bool fuse_q_kv_and_comp          = true;
    bool use_legacy_alias_keys       = false;
};

struct TempDsv41Archive {
    std::filesystem::path dir;
    std::filesystem::path path;

    TempDsv41Archive() = default;
    TempDsv41Archive(const TempDsv41Archive&) = delete;
    TempDsv41Archive& operator=(const TempDsv41Archive&) = delete;
    TempDsv41Archive(TempDsv41Archive&& o) noexcept : dir(std::move(o.dir)), path(std::move(o.path)) {
        o.dir.clear();
        o.path.clear();
    }
    ~TempDsv41Archive() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

// Build a minimal metadata-valid v3 .ninfer archive for CPU contract & sharding tests.
// Uses compact zero-filled objects (only geometry/bindings/resources are exercised on CPU).
TempDsv41Archive write_synthetic_dsv41_archive(const SyntheticDsv41Spec& s, std::string_view tag) {
    struct TensorEntry {
        std::string id;
        std::vector<std::uint64_t> shape;
        QType format;
        QuantLayout layout;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct ResourceEntry {
        std::string id;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct Part {
        std::string object;
        std::uint64_t begin = 0;
        std::uint64_t end   = 0;
    };
    struct Binding {
        std::string name;
        std::string whole;
        std::vector<Part> parts;
    };

    std::vector<TensorEntry> tensors;
    std::vector<ResourceEntry> resources;
    std::vector<Binding> bindings;
    std::uint64_t cursor = 0;

    // For CPU metadata/sharding tests, we pack small tensors tightly into an actual file;
    // keep payload compact by using minimal synthetic dims (E=8 or logical shapes for EP144).
    std::vector<std::pair<std::uint64_t, std::vector<std::byte>>> resource_blobs;

    auto add_tensor = [&](std::string id, std::vector<std::uint64_t> shape, QType fmt,
                          QuantLayout lay) -> std::string {
        const auto geom = weight_geometry(fmt, lay, shape);
        const auto off  = artifact::align_up(cursor, std::max<std::uint64_t>(256U, geom.alignment),
                                             "tensor align");
        cursor          = off + geom.bytes;
        tensors.push_back(TensorEntry{id, std::move(shape), fmt, lay, off, geom.bytes});
        return id;
    };
    auto add_resource = [&](std::string id, const void* data, std::size_t n) {
        const auto off = artifact::align_up(cursor, 256U, "res align");
        cursor         = off + n;
        std::vector<std::byte> blob(n);
        if (n > 0) { std::memcpy(blob.data(), data, n); }
        resource_blobs.push_back({off, std::move(blob)});
        resources.push_back(ResourceEntry{std::move(id), off, n});
    };
    auto bind_whole = [&](std::string name, std::string obj) {
        bindings.push_back(Binding{std::move(name), std::move(obj), {}});
    };
    auto bind_part = [&](std::string name, std::string obj, std::uint64_t b, std::uint64_t e) {
        bindings.push_back(Binding{std::move(name), {}, {{std::move(obj), b, e}}});
    };

    const std::uint64_t H  = s.hidden_size;
    const std::uint64_t V  = s.vocab_size;
    const std::uint64_t Hq = s.num_heads;
    const std::uint64_t D  = s.head_dim;
    const std::uint64_t Qr = s.q_lora_rank;
    const std::uint64_t Or = s.o_lora_rank;
    const std::uint64_t G  = s.o_groups;
    const std::uint64_t Kg = (Hq * D) / G;
    const std::uint64_t Hi = s.index_n_heads;
    const std::uint64_t Di = s.index_head_dim;
    const std::uint64_t I  = s.moe_intermediate;
    const std::uint64_t S  = 4U;
    const std::uint64_t Em = s.n_routed_experts;
    const std::uint64_t Ed = s.dspark_experts;
    const std::uint64_t R  = s.dspark_markov_rank;

    // Pick 24 primes per Engram layer whose exact sums match engram_num_embeddings[0..1].
    const std::array<std::int64_t, 24> primes_l0 = {
        31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
        83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
    };
    const std::array<std::int64_t, 24> primes_l1 = {
        37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
        89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
    };
    std::uint64_t sum_p0 = 0, sum_p1 = 0;
    for (auto p : primes_l0) sum_p0 += static_cast<std::uint64_t>(p);
    for (auto p : primes_l1) sum_p1 += static_cast<std::uint64_t>(p);

    const QType lin_fmt       = QType::BF16;
    const QuantLayout lin_lay = QuantLayout::Contiguous;

    bind_whole("text/token_embedding", add_tensor("obj_embed", {V, H}, lin_fmt, lin_lay));
    bind_whole("text/final_norm", add_tensor("obj_fnorm", {H}, QType::FP32, lin_lay));
    bind_whole("text/output_head", add_tensor("obj_head", {V, H}, lin_fmt, lin_lay));
    if (s.include_proposal_head) {
        bind_whole("proposal/head", add_tensor("obj_phead", {V, H}, QType::FP8_E4M3FN_ROW_BF16,
                                               QuantLayout::RowScale));
    }

    auto is_kv_src = [](std::uint32_t l) { return l == 2 || l == 8 || l == 14 || l == 20; };
    auto is_idx_src = [](std::uint32_t l) {
        return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
    };
    auto ratio_of = [](std::uint32_t l) -> std::uint32_t {
        if (l < 2) return 0U;
        if (l < 20) return 2U;
        return 1U;
    };

    auto add_mhc = [&](const std::string& p, const std::string& kind) {
        const std::string hc = p + "hc_" + kind + "_";
        bind_whole(hc + "fn", add_tensor(hc + "fn", {S * (S + 2U), S * H}, lin_fmt, lin_lay));
        bind_whole(hc + "base", add_tensor(hc + "base", {S * (S + 2U)}, QType::FP32, lin_lay));
        bind_whole(hc + "scale", add_tensor(hc + "scale", {3U}, QType::FP32, lin_lay));
        bind_whole(p + kind + "_norm", add_tensor(p + kind + "_norm", {H}, QType::FP32, lin_lay));
    };

    auto add_moe = [&](const std::string& p, std::uint64_t E, bool with_bias_vl) {
        const std::string f = p + "ffn/";
        bind_whole(f + "gate", add_tensor(f + "gate", {E, H}, lin_fmt, lin_lay));
        bind_whole(f + "gate/bias", add_tensor(f + "gate/bias", {E}, QType::FP32, lin_lay));
        if (with_bias_vl) {
            bind_whole(f + "gate/bias_vl",
                       add_tensor(f + "gate/bias_vl", {E}, QType::FP32, lin_lay));
        }
        bind_whole(f + "shared_experts/w1",
                   add_tensor(f + "shared_experts/w1", {I, H}, lin_fmt, lin_lay));
        bind_whole(f + "shared_experts/w3",
                   add_tensor(f + "shared_experts/w3", {I, H}, lin_fmt, lin_lay));
        bind_whole(f + "shared_experts/w2",
                   add_tensor(f + "shared_experts/w2", {H, I}, lin_fmt, lin_lay));
        if (s.use_exl3_experts) {
            bind_whole(f + "experts/w1", add_tensor(f + "experts/w1", {E, I, H},
                                                    QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor));
            bind_whole(f + "experts/w3", add_tensor(f + "experts/w3", {E, I, H},
                                                    QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor));
            bind_whole(f + "experts/w2", add_tensor(f + "experts/w2", {E, H, I},
                                                    QType::EXL3_MUL1_B2, QuantLayout::Exl3TileKMajor));
        } else {
            bind_whole(f + "experts/w1",
                       add_tensor(f + "experts/w1", {E, I, H}, lin_fmt, lin_lay));
            bind_whole(f + "experts/w3",
                       add_tensor(f + "experts/w3", {E, I, H}, lin_fmt, lin_lay));
            bind_whole(f + "experts/w2",
                       add_tensor(f + "experts/w2", {E, H, I}, lin_fmt, lin_lay));
        }
    };

    for (std::uint32_t l = 0; l < s.num_layers; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        add_mhc(p, "attn");
        add_mhc(p, "ffn");
        if (s.fuse_q_kv_and_comp) {
            const auto obj = add_tensor(p + "attn/wq_a_wkv_obj", {Qr + D, H}, lin_fmt, lin_lay);
            bind_part(p + "attn/wq_a", obj, 0U, Qr * H);
            bind_part(p + "attn/wkv", obj, Qr * H, (Qr + D) * H);
        } else {
            bind_whole(p + "attn/wq_a", add_tensor(p + "attn/wq_a", {Qr, H}, lin_fmt, lin_lay));
            bind_whole(p + "attn/wkv", add_tensor(p + "attn/wkv", {D, H}, lin_fmt, lin_lay));
        }
        bind_whole(p + "attn/q_norm", add_tensor(p + "attn/q_norm", {Qr}, QType::FP32, lin_lay));
        bind_whole(p + "attn/kv_norm", add_tensor(p + "attn/kv_norm", {D}, QType::FP32, lin_lay));
        bind_whole(p + "attn/wq_b", add_tensor(p + "attn/wq_b", {Hq * D, Qr}, lin_fmt, lin_lay));
        bind_whole(p + "attn/attn_sink",
                   add_tensor(p + "attn/attn_sink", {Hq}, QType::FP32, lin_lay));
        bind_whole(p + "attn/wo_a", add_tensor(p + "attn/wo_a", {G, Or, Kg}, lin_fmt, lin_lay));
        bind_whole(p + "attn/wo_b", add_tensor(p + "attn/wo_b", {H, G * Or}, lin_fmt, lin_lay));

        if (is_kv_src(l)) {
            const std::uint32_t r = ratio_of(l);
            if (r > 1U) {
                if (s.fuse_q_kv_and_comp) {
                    const auto obj = add_tensor(p + "attn/compressor/fused_obj", {2U * D, H},
                                                lin_fmt, lin_lay);
                    bind_part(p + "attn/compressor/wkv", obj, 0U, D * H);
                    bind_part(p + "attn/compressor/wgate", obj, D * H, 2U * D * H);
                } else {
                    bind_whole(p + "attn/compressor/wkv",
                               add_tensor(p + "attn/compressor/wkv", {D, H}, lin_fmt, lin_lay));
                    bind_whole(p + "attn/compressor/wgate",
                               add_tensor(p + "attn/compressor/wgate", {D, H}, lin_fmt, lin_lay));
                }
            } else {
                bind_whole(p + "attn/compressor/wkv",
                           add_tensor(p + "attn/compressor/wkv", {D, H}, lin_fmt, lin_lay));
            }
            bind_whole(p + "attn/compressor/norm",
                       add_tensor(p + "attn/compressor/norm", {D}, QType::FP32, lin_lay));
            bind_whole(p + "attn/indexer/wk",
                       add_tensor(p + "attn/indexer/wk", {Di, D}, lin_fmt, lin_lay));
            bind_whole(p + "attn/indexer/k_norm",
                       add_tensor(p + "attn/indexer/k_norm", {Di}, QType::FP32, lin_lay));
        }
        if (is_idx_src(l)) {
            bind_whole(p + "attn/indexer/wq_b",
                       add_tensor(p + "attn/indexer/wq_b", {Hi * Di, Qr}, lin_fmt, lin_lay));
            bind_whole(p + "attn/indexer/weights_proj",
                       add_tensor(p + "attn/indexer/weights_proj", {Hi, H}, lin_fmt, lin_lay));
        }
        if (s.include_engram && (l == 1U || l == 14U)) {
            const std::uint64_t cols = 3U * 8U;
            const std::uint64_t erows = (l == 1U) ? sum_p0 : sum_p1;
            bind_whole(p + "engram/wkv",
                       add_tensor(p + "engram/wkv", {(S + 1U) * H, cols * 256U}, lin_fmt, lin_lay));
            bind_whole(p + "engram/qk_weight",
                       add_tensor(p + "engram/qk_weight", {S, H}, QType::FP32, lin_lay));
            bind_whole(p + "engram/embed",
                       add_tensor(p + "engram/embed", {erows, 256U}, QType::MXFP8,
                                  QuantLayout::RowInterleavedMxfp8));
        }
        add_moe(p, Em, s.include_bias_vl);
    }

    // DSpark 3 layers
    if (s.dspark_layers > 0U) {
        bind_whole("dspark/layers/0/main_proj",
                   add_tensor("dspark/layers/0/main_proj", {H, 3U * H}, lin_fmt, lin_lay));
        bind_whole("dspark/layers/0/main_norm",
                   add_tensor("dspark/layers/0/main_norm", {H}, QType::FP32, lin_lay));
        for (std::uint32_t d = 0; d < s.dspark_layers; ++d) {
            const std::string p = "dspark/layers/" + std::to_string(d) + "/";
            add_mhc(p, "attn");
            add_mhc(p, "ffn");
            bind_whole(p + "attn/wkv", add_tensor(p + "attn/wkv", {D, H}, lin_fmt, lin_lay));
            bind_whole(p + "attn/kv_norm", add_tensor(p + "attn/kv_norm", {D}, QType::FP32, lin_lay));
            bind_whole(p + "attn/wq_a", add_tensor(p + "attn/wq_a", {Qr, H}, lin_fmt, lin_lay));
            bind_whole(p + "attn/q_norm", add_tensor(p + "attn/q_norm", {Qr}, QType::FP32, lin_lay));
            bind_whole(p + "attn/wq_b", add_tensor(p + "attn/wq_b", {Hq * D, Qr}, lin_fmt, lin_lay));
            bind_whole(p + "attn/attn_sink",
                       add_tensor(p + "attn/attn_sink", {Hq}, QType::FP32, lin_lay));
            bind_whole(p + "attn/wo_a", add_tensor(p + "attn/wo_a", {G, Or, Kg}, lin_fmt, lin_lay));
            bind_whole(p + "attn/wo_b", add_tensor(p + "attn/wo_b", {H, G * Or}, lin_fmt, lin_lay));
            add_moe(p, Ed, false);
        }
        const std::string plast = "dspark/layers/" + std::to_string(s.dspark_layers - 1U) + "/";
        bind_whole(plast + "norm", add_tensor(plast + "norm", {H}, QType::FP32, lin_lay));
        bind_whole(plast + "markov_head/embed",
                   add_tensor(plast + "markov_head/embed", {V, R}, lin_fmt, lin_lay));
        bind_whole(plast + "markov_head/head",
                   add_tensor(plast + "markov_head/head", {V, R}, lin_fmt, lin_lay));
        if (s.include_confidence_head) {
            bind_whole(plast + "confidence_head/proj",
                       add_tensor(plast + "confidence_head/proj", {1U, H + R}, QType::FP32, lin_lay));
        }
    }

    // Vision
    if (s.include_vision) {
        const std::uint64_t Hv = s.vision_hidden;
        const std::uint64_t Iv = s.vision_inter;
        const std::uint64_t Pw = 3U * 14U * 14U;
        const std::uint64_t Aw = 9U * Hv;
        bind_whole("vision/patch_embed/proj",
                   add_tensor("vision/patch_embed/proj", {Hv, Pw}, lin_fmt, lin_lay));
        bind_whole("vision/patch_embed/proj/bias",
                   add_tensor("vision/patch_embed/proj/bias", {Hv}, QType::FP32, lin_lay));
        bind_whole("vision/norm", add_tensor("vision/norm", {Hv}, QType::FP32, lin_lay));
        for (std::uint32_t i = 0; i < s.vision_layers; ++i) {
            const std::string b = "vision/blocks/" + std::to_string(i) + "/";
            bind_whole(b + "norm1", add_tensor(b + "norm1", {Hv}, QType::FP32, lin_lay));
            bind_whole(b + "norm2", add_tensor(b + "norm2", {Hv}, QType::FP32, lin_lay));
            bind_whole(b + "attn/wqkv", add_tensor(b + "attn/wqkv", {3U * Hv, Hv}, lin_fmt, lin_lay));
            bind_whole(b + "attn/wqkv/bias",
                       add_tensor(b + "attn/wqkv/bias", {3U * Hv}, QType::FP32, lin_lay));
            bind_whole(b + "attn/wo", add_tensor(b + "attn/wo", {Hv, Hv}, lin_fmt, lin_lay));
            bind_whole(b + "attn/wo/bias",
                       add_tensor(b + "attn/wo/bias", {Hv}, QType::FP32, lin_lay));
            bind_whole(b + "mlp/w1", add_tensor(b + "mlp/w1", {2U * Iv, Hv}, lin_fmt, lin_lay));
            bind_whole(b + "mlp/w2", add_tensor(b + "mlp/w2", {Hv, Iv}, lin_fmt, lin_lay));
        }
        bind_whole("vision/aligner/w1", add_tensor("vision/aligner/w1", {H, Aw}, lin_fmt, lin_lay));
        bind_whole("vision/aligner/w1/bias",
                   add_tensor("vision/aligner/w1/bias", {H}, QType::FP32, lin_lay));
        bind_whole("vision/aligner/w2", add_tensor("vision/aligner/w2", {H, H}, lin_fmt, lin_lay));
        bind_whole("vision/aligner/w2/bias",
                   add_tensor("vision/aligner/w2/bias", {H}, QType::FP32, lin_lay));
        bind_whole("vision/image_start", add_tensor("vision/image_start", {H}, lin_fmt, lin_lay));
        bind_whole("vision/image_newline",
                   add_tensor("vision/image_newline", {H}, lin_fmt, lin_lay));
        bind_whole("vision/image_end", add_tensor("vision/image_end", {H}, lin_fmt, lin_lay));
    }

    // Baked Engram resources
    if (s.include_engram) {
        std::vector<std::int32_t> cmap(V);
        for (std::uint64_t i = 0; i < V; ++i) { cmap[i] = static_cast<std::int32_t>(i % 64U); }
        std::vector<std::int64_t> mult = {
            1000003LL, 2000003LL, 3000017LL, 4000037LL,
            5000011LL, 6000011LL, 7000003LL, 8000009LL,
        };
        std::vector<std::int64_t> primes;
        primes.insert(primes.end(), primes_l0.begin(), primes_l0.end());
        primes.insert(primes.end(), primes_l1.begin(), primes_l1.end());
        add_resource("resource/text/compressed_token_map", cmap.data(), cmap.size() * sizeof(std::int32_t));
        add_resource("resource/text/engram_multipliers", mult.data(), mult.size() * sizeof(std::int64_t));
        add_resource("resource/text/engram_primes", primes.data(), primes.size() * sizeof(std::int64_t));
    }

    // Build compress_ratios JSON
    std::ostringstream ratios;
    ratios << "[";
    for (std::uint32_t l = 0; l < s.num_layers + s.dspark_layers; ++l) {
        if (l > 0) ratios << ',';
        ratios << (l >= s.num_layers ? 0U : ratio_of(l));
    }
    ratios << "]";

    std::ostringstream comp;
    comp << R"({"text":{"config":{)"
         << R"("model_type":"deepseek_v41_text","architectures":["DeepseekV41ForCausalLM"],)"
         << R"("hidden_size":)" << H << R"(,"vocab_size":)" << V << R"(,"num_hidden_layers":)"
         << s.num_layers << R"(,"num_nextn_predict_layers":)" << s.dspark_layers
         << R"(,"rms_norm_eps":1e-20,"swiglu_limit":10.0,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,)"
         << R"("rope_theta":10000.0,"compress_rope_theta":160000.0,)";
    if (s.use_legacy_alias_keys) {
        comp << R"("original_seq_len":65536,"rope_factor":16.0,"beta_fast":32.0,"beta_slow":1.0,)"
             << R"("num_attention_heads":)" << Hq << R"(,"head_dim":)" << D
             << R"(,"rope_head_dim":)" << s.rope_head_dim << R"(,"q_lora_rank":)" << Qr
             << R"(,"o_lora_rank":)" << Or << R"(,"o_groups":)" << G << R"(,"window_size":)"
             << s.window_size << R"(,"index_n_heads":)" << Hi << R"(,"index_head_dim":)" << Di
             << R"(,"index_topk":)" << s.index_topk
             << R"(,"candidate_source_layer":20,"candidate_topk_blocks":32,"candidate_block_size":8,)"
             << R"("compress_ratios":)" << ratios.str()
             << R"(,"kv_source_layer_ids":[2,8,14,20],"index_source_layer_ids":[2,8,14,20,24,28,32,36],)"
             << R"("score_func":"sqrtsoftplus","norm_topk_prob":true,"n_routed_experts":)" << Em
             << R"(,"n_shared_experts":1,"n_activated_experts":)" << s.n_activated
             << R"(,"moe_intermediate_size":)" << I << R"(,"gate_temp":1.0,"route_scale":1.5,)";
    } else {
        comp << R"("rope_scaling":{"rope_type":"yarn","factor":16.0,"beta_fast":32.0,"beta_slow":1.0,)"
             << R"("original_max_position_embeddings":65536},)"
             << R"("num_attention_heads":)" << Hq << R"(,"head_dim":)" << D
             << R"(,"qk_rope_head_dim":)" << s.rope_head_dim << R"(,"q_lora_rank":)" << Qr
             << R"(,"o_lora_rank":)" << Or << R"(,"o_groups":)" << G << R"(,"sliding_window":)"
             << s.window_size << R"(,"index_n_heads":)" << Hi << R"(,"index_head_dim":)" << Di
             << R"(,"index_topk":)" << s.index_topk
             << R"(,"candidate_source_layer_id":20,"candidate_topk_blocks":32,"candidate_block_size":8,)"
             << R"("compress_ratios":)" << ratios.str()
             << R"(,"kv_source_layer_ids":[2,8,14,20],"index_source_layer_ids":[2,8,14,20,24,28,32,36],)"
             << R"("scoring_func":"sqrtsoftplus","norm_topk_prob":true,"n_routed_experts":)" << Em
             << R"(,"n_shared_experts":1,"num_experts_per_tok":)" << s.n_activated
             << R"(,"moe_intermediate_size":)" << I
             << R"(,"gate_temp":1.0,"routed_scaling_factor":1.5,)";
    }
    comp << R"("image_token_id":)" << (V - 2U) << R"(,"eos_token_id":[1])";
    if (s.include_engram) {
        comp << R"(,"engram_layer_ids":[1,14],"engram_num_embeddings":[)" << sum_p0 << ',' << sum_p1
             << R"(],"engram_max_ngram_size":4,"engram_vocab_size":)" << V
             << R"(,"engram_compressed_vocab_size":64,"engram_n_heads":8,"engram_head_dim":256,)"
             << (s.use_legacy_alias_keys ? R"("engram_pad_id":2)" : R"("engram_pad_token_id":2)");
    }
    comp << "}";
    if (s.include_engram) {
        comp << R"(,"resources":{"compressed_token_map":"resource/text/compressed_token_map",)"
             << R"("engram_multipliers":"resource/text/engram_multipliers",)"
             << R"("engram_primes":"resource/text/engram_primes"})";
    }
    if (s.include_proposal_head) {
        comp << R"(,"proposal":{"domain":"full"})";
    }
    comp << "}";
    if (s.dspark_layers > 0U) {
        comp << R"(,"dspark":{"target":"text","config":{)"
             << R"("model_type":"deepseek_v41_dspark","num_hidden_layers":)" << s.dspark_layers
             << R"(,"dspark_block_size":5,"dspark_noise_token_id":)" << (V - 3U)
             << R"(,"dspark_target_layer_ids":[37,38,39],"dspark_markov_rank":)" << R
             << R"(,"dspark_n_routed_experts":)" << Ed << ","
             << (s.use_legacy_alias_keys ? R"("dspark_n_activated_experts":)"
                                         : R"("dspark_num_experts_per_tok":)")
             << s.dspark_activated << "}}";
    }
    if (s.include_vision) {
        comp << R"(,"vision":{"target":"text","config":{)"
             << R"("num_hidden_layers":)" << s.vision_layers << R"(,"hidden_size":)"
             << s.vision_hidden << R"(,"num_attention_heads":)" << s.vision_heads
             << R"(,"intermediate_size":)" << s.vision_inter
             << R"(,"patch_size":14,"downsample_ratio":3,"min_pixels":196,"max_image_tokens":256,)"
             << R"("rope_theta":10000.0,"norm_eps":1e-6}})";
    }
    comp << "}";

    const std::uint64_t payload_total =
        artifact::align_up(std::max<std::uint64_t>(cursor, 256U), 4096U, "payload total");

    std::ostringstream js;
    js << R"({"files":[{"path":null,"payload_bytes":)" << payload_total << R"(}],"objects":[)";
    bool first = true;
    for (const auto& t : tensors) {
        if (!first) js << ',';
        first = false;
        js << R"({"id":")" << t.id << R"(","kind":"tensor","shape":[)";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) js << ',';
            js << t.shape[d];
        }
        js << R"(],"format":")" << artifact::format_name(t.format) << R"(","layout":")"
           << artifact::layout_name(t.layout) << R"(","offset":)" << t.offset << R"(,"bytes":)"
           << t.bytes << "}";
    }
    for (const auto& r : resources) {
        if (!first) js << ',';
        first = false;
        js << R"({"id":")" << r.id << R"(","kind":"resource","encoding":"raw_bytes_v1","offset":)"
           << r.offset << R"(,"bytes":)" << r.bytes << "}";
    }
    js << R"(],"components":)" << comp.str() << R"(,"bindings":{)";
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        if (i > 0) js << ',';
        const auto& b = bindings[i];
        js << '"' << b.name << R"(":)";
        if (!b.whole.empty()) {
            js << R"({"object":")" << b.whole << R"("})";
        } else {
            js << R"({"parts":[)";
            for (std::size_t j = 0; j < b.parts.size(); ++j) {
                if (j > 0) js << ',';
                js << R"({"object":")" << b.parts[j].object << R"(","range":[)"
                   << b.parts[j].begin << ',' << b.parts[j].end << "]}";
            }
            js << "]}";
        }
    }
    js << R"(},"uses":[],"metadata":{"name":"dsv41-contract-synthetic"}})";

    const std::string json_str = js.str();
    std::array<std::byte, 32> header{};
    std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
    write_u64_le_dsv(header.data() + 8, json_str.size());
    for (std::size_t i = 0; i < 16U; ++i) { header[16U + i] = static_cast<std::byte>(0x41U + i); }
    const auto payload_start =
        artifact::align_up(32U + json_str.size(), artifact::kPayloadAlignment, "ps");

    TempDsv41Archive out;
    out.dir = std::filesystem::temp_directory_path() /
              ("ninfer_dsv41_contract_" + std::string(tag) + "_" + std::to_string(::getpid()));
    std::filesystem::create_directories(out.dir);
    out.path = out.dir / "model.ninfer";

    std::ofstream ofs(out.path, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(header.data()),
              static_cast<std::streamsize>(header.size()));
    ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
    // Sparse-extend to payload_start + payload_total and stamp only resource blobs so large
    // logical shapes (e.g. EP144 with 384 experts) write instantaneously without allocating GiB!
    const std::uint64_t total_size = payload_start + payload_total;
    ofs.seekp(static_cast<std::streamoff>(total_size - 1U));
    const char zero = 0;
    ofs.write(&zero, 1);
    for (const auto& [off, blob] : resource_blobs) {
        if (!blob.empty()) {
            ofs.seekp(static_cast<std::streamoff>(payload_start + off));
            ofs.write(reinterpret_cast<const char*>(blob.data()),
                      static_cast<std::streamsize>(blob.size()));
        }
    }
    ofs.close();
    REQUIRE(ofs.good());
    return out;
}

dsv41::DeepSeekV41Config make_prod_dsv41_config() {
    dsv41::DeepSeekV41Config cfg{};
    auto& tc              = cfg.text;
    tc.hidden_size        = 5120;
    tc.vocab_size         = 129280;
    tc.num_hidden_layers  = 40;
    tc.norm_epsilon       = 1e-20F;
    tc.swiglu_limit       = 10.0F;
    tc.mhc.streams        = 4;
    auto& c               = tc.csa2;
    c.num_attention_heads = 64;
    c.head_dim            = 512;
    c.rope_head_dim       = 64;
    c.q_lora_rank         = 1280;
    c.o_lora_rank         = 1024;
    c.o_groups            = 8;
    c.window_size         = 128;
    c.index_n_heads       = 32;
    c.index_head_dim      = 128;
    c.index_topk          = 512;
    c.candidate_source_layer = 20;
    c.candidate_topk_blocks  = 2048;
    c.candidate_block_size   = 8;
    c.compress_ratios.assign(40, 2U);
    c.compress_ratios[0] = 0U;
    c.compress_ratios[1] = 0U;
    for (std::uint32_t l = 20; l < 40; ++l) { c.compress_ratios[l] = 1U; }
    c.kv_source_layer_ids    = {2, 8, 14, 20};
    c.index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    c.c2_kv_source_layers    = {2, 8, 14};
    c.c1_kv_source_layers    = {20};
    c.decoder_start_layer    = 20;
    c.is_kv_source.assign(40, false);
    c.is_index_source.assign(40, false);
    c.kv_source_for_layer.assign(40, UINT32_MAX);
    c.index_source_for_layer.assign(40, UINT32_MAX);
    c.compressed_plane_layer_idx.assign(40, UINT32_MAX);
    c.ca_state_layer_idx.assign(40, UINT32_MAX);
    for (std::uint32_t i = 0; i < c.c2_kv_source_layers.size(); ++i) {
        const auto l                   = c.c2_kv_source_layers[i];
        c.is_kv_source[l]              = true;
        c.compressed_plane_layer_idx[l] = i;
        c.ca_state_layer_idx[l]        = i;
    }
    c.is_kv_source[20]              = true;
    c.compressed_plane_layer_idx[20] = 0;
    for (const auto l : c.index_source_layer_ids) { c.is_index_source[l] = true; }
    std::uint32_t ak = UINT32_MAX, ai = UINT32_MAX;
    for (std::uint32_t l = 0; l < 40; ++l) {
        if (c.is_kv_source[l]) ak = l;
        if (c.is_index_source[l]) ai = l;
        if (c.compress_ratios[l] > 0U) {
            c.kv_source_for_layer[l]        = ak;
            c.index_source_for_layer[l]     = ai;
            c.compressed_plane_layer_idx[l] = c.compressed_plane_layer_idx[ak];
        }
    }
    cfg.dspark.present             = true;
    cfg.dspark.num_layers          = 3;
    cfg.dspark.block_size          = 5;
    cfg.dspark.markov_rank         = 256;
    cfg.dspark.n_routed_experts    = 128;
    cfg.dspark.n_activated_experts = 3;
    cfg.dspark.target_layer_ids    = {37, 38, 39};
    return cfg;
}

const model::WeightParamSpec* find_spec(const dsv41::DeepSeekV41ShardingPlan& plan,
                                        std::string_view name) {
    for (const auto& s : plan.device_specs) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

model::RankWeightAssignment plan_one(const model::WeightParamSpec& spec,
                                     const model::ExecutionTopology& topo, model::RankId rank) {
    model::WeightParamSpec single = spec;
    single.param_id               = 0U;
    const std::array<model::WeightParamSpec, 1> arr = {std::move(single)};
    const auto plan = model::plan_rank_weights(arr, topo, rank);
    REQUIRE(plan.assignments.size() == 1U);
    return plan.assignments[0];
}

model::ExecutionTopology make_topo(model::ParallelConfig pc, std::uint32_t num_layers = 40U) {
    if (pc.stage_layers.empty()) {
        pc.stage_layers = {{0U, num_layers}};
    }
    return model::build_topology(pc);
}

} // namespace

TEST_CASE("dsv41 model: config parsing, CED stage planning & ContextSchema two-region/ABI contracts") {
    // 1. Parse narrow synthetic archive + verify matcher & baked Engram resources.
    SyntheticDsv41Spec spec{};
    const auto arc = write_synthetic_dsv41_archive(spec, "cfg");
    const artifact::Reader reader(arc.path.string());
    CHECK(dsv41::is_deepseek_v41_artifact(reader));
    CHECK(dsv41::deepseek_v41_artifact_matcher()
              .match_priority(reader.directory().component("text").config)
              .has_value());

    const auto cfg = dsv41::parse_config(reader);
    CHECK(cfg.text.hidden_size == 256);
    CHECK(cfg.text.num_hidden_layers == 40);
    CHECK(cfg.text.csa2.rope_head_dim == 64);
    CHECK(cfg.text.csa2.window_size == 128);
    CHECK(cfg.text.csa2.candidate_source_layer == 20);
    CHECK(cfg.text.csa2.decoder_start_layer == 20);
    CHECK(cfg.text.csa2.c2_kv_source_layers == std::vector<std::uint32_t>{2, 8, 14});
    CHECK(cfg.text.csa2.c1_kv_source_layers == std::vector<std::uint32_t>{20});
    CHECK(cfg.text.rope.original_seq_len == 65536);
    CHECK(cfg.text.rope.rope_factor == doctest::Approx(16.0F));
    CHECK(cfg.text.rope.beta_fast == doctest::Approx(32.0F));
    CHECK(cfg.text.rope.beta_slow == doctest::Approx(1.0F));
    CHECK(cfg.text.moe.n_activated_experts == 6);
    CHECK(cfg.text.moe.route_scale == doctest::Approx(1.5F));
    CHECK(cfg.text.engram.present);
    CHECK(cfg.text.engram.pad_id == 2);
    CHECK(cfg.text.engram.layer_ids == std::vector<std::uint32_t>{1, 14});
    CHECK(cfg.text.has_proposal_head);
    CHECK(cfg.text.has_bias_vl);
    CHECK(cfg.dspark.present);
    CHECK(cfg.dspark.num_layers == 3);
    CHECK(cfg.dspark.n_activated_experts == 3);
    CHECK(cfg.dspark.target_layer_ids == std::vector<std::uint32_t>{37, 38, 39});
    REQUIRE(cfg.vision.has_value());
    CHECK(cfg.vision->num_hidden_layers == 2);

    // 1b. Legacy inference-script alias keys MUST parse identically to canonical HF keys.
    {
        SyntheticDsv41Spec legacy_spec{};
        legacy_spec.use_legacy_alias_keys = true;
        const auto legacy_arc = write_synthetic_dsv41_archive(legacy_spec, "cfg_legacy");
        const artifact::Reader legacy_reader(legacy_arc.path.string());
        const auto legacy_cfg = dsv41::parse_config(legacy_reader);
        CHECK(legacy_cfg.text.csa2.rope_head_dim == cfg.text.csa2.rope_head_dim);
        CHECK(legacy_cfg.text.csa2.window_size == cfg.text.csa2.window_size);
        CHECK(legacy_cfg.text.csa2.candidate_source_layer == cfg.text.csa2.candidate_source_layer);
        CHECK(legacy_cfg.text.rope.original_seq_len == cfg.text.rope.original_seq_len);
        CHECK(legacy_cfg.text.rope.rope_factor == doctest::Approx(cfg.text.rope.rope_factor));
        CHECK(legacy_cfg.text.moe.n_activated_experts == cfg.text.moe.n_activated_experts);
        CHECK(legacy_cfg.text.moe.route_scale == doctest::Approx(cfg.text.moe.route_scale));
        CHECK(legacy_cfg.text.engram.pad_id == cfg.text.engram.pad_id);
        CHECK(legacy_cfg.dspark.n_activated_experts == cfg.dspark.n_activated_experts);
    }

    // PP2 MUST align cleanly with CED boundary [0, 20) / [20, 40).
    const auto pp2 = dsv41::plan_deepseek_v41_stage_layers(cfg, 2U);
    REQUIRE(pp2.size() == 2U);
    CHECK(pp2[0].begin == 0U);
    CHECK(pp2[0].end == 20U);
    CHECK(pp2[1].begin == 20U);
    CHECK(pp2[1].end == 40U);

    // 2. Production 40+3L ContextSchema: 8-plane pages, two-region StateImage, <5% slab waste,
    //    Form II Region-1-only + bridge_row_bytes=40,976 B, cross-pool logical_abi_fingerprint.
    const auto prod = make_prod_dsv41_config();
    CHECK(dsv41::compute_swa_ring_slots(prod) == 134U);
    CHECK(dsv41::compute_bridge_row_bytes(prod.text) == 40976U);

    model::ParallelConfig pc1{};
    const auto topo1 = make_topo(pc1);

    // FP8 (Fp8PerTokenFp32 + Fp8Static, 6 planes, block_tokens=64): exact 103,168 B/page
    dsv41::ContextBuildOptions opt_fp8{};
    opt_fp8.kv_quant              = model::KvQuantKind::Fp8G128;
    opt_fp8.reference_arena_bytes = std::size_t{32} << 30;
    const auto lay_fp8            = dsv41::build_context_layout(prod, topo1, 0U, opt_fp8);
    REQUIRE(lay_fp8.compiled.paged_tracks.size() == 1U);
    CHECK(lay_fp8.compiled.paged_tracks[0].planes.size() == 6U);
    CHECK(lay_fp8.compiled.paged_tracks[0].stride_bytes == 103168U);
    CHECK(lay_fp8.compiled.paged_tracks[0].slots_per_slab >= 20U);
    CHECK(lay_fp8.c2_plane_base == 0U);
    CHECK(lay_fp8.c1_plane_base == 3U);
    REQUIRE(lay_fp8.compiled.state_image.has_value());
    const auto& st_fp8 = *lay_fp8.compiled.state_image;
    CHECK(st_fp8.spec.persistence == context::StatePersistence::HybridBoundedReplay);
    CHECK(st_fp8.spec.exact_receptive_tokens == 128U);
    CHECK(lay_fp8.encoder_swa_field_idx == 0U);
    CHECK(lay_fp8.ca_kv_field_idx == 1U);
    CHECK(lay_fp8.ca_score_field_idx == 2U);
    CHECK(lay_fp8.decoder_swa_field_idx == 3U);
    CHECK(lay_fp8.dspark_swa_field_idx == 4U);
    // Exact Region 1 (~1.370 MiB) + Region 2 (~1.522 MiB) = ~2.892 MiB; multi-slot slab waste < 5%!
    CHECK(lay_fp8.region1_bytes > 1300000U);
    CHECK(lay_fp8.region1_bytes < 1500000U);
    CHECK(lay_fp8.region2_bytes > 1500000U);
    CHECK(lay_fp8.region2_bytes < 1700000U);
    CHECK(st_fp8.internal_waste_ratio < 0.05);

    // Spark 2x TP2+DCP2 with Nvfp4G16 (native_fp4_fp8, block_tokens=64): 57,088 B/page, 67 local SWA slots
    model::ParallelConfig pc_spark{};
    pc_spark.tp_size  = 2U;
    pc_spark.dcp_size = 2U;
    const auto topo_spark = make_topo(pc_spark);
    dsv41::ContextBuildOptions opt_nvfp4{};
    opt_nvfp4.kv_quant              = model::KvQuantKind::Nvfp4G16;
    opt_nvfp4.reference_arena_bytes = std::size_t{32} << 30;
    const auto lay_spark            = dsv41::build_context_layout(prod, topo_spark, 1U, opt_nvfp4);
    CHECK(lay_spark.compiled.paged_tracks[0].stride_bytes == 57088U);
    CHECK(lay_spark.compiled.paged_tracks[0].slots_per_slab >= 36U);
    CHECK(lay_spark.dcp_size == 2U);
    CHECK(lay_spark.dcp_rank == 1U);
    CHECK(lay_spark.local_swa_ring_slots == 67U);
    REQUIRE(lay_spark.compiled.state_image.has_value());
    CHECK(lay_spark.compiled.state_image->image_bytes > 1450000U);
    CHECK(lay_spark.compiled.state_image->image_bytes < 1700000U);
    CHECK(lay_spark.compiled.state_image->internal_waste_ratio < 0.05);

    // Form II Encoder-Only PrefillOnly (Region 1 ONLY + bridge_row_bytes == 40,976 B)
    dsv41::ContextBuildOptions opt_form2 = opt_fp8;
    opt_form2.serving_role               = ServingRole::PrefillOnly;
    opt_form2.pd_handoff_mode            = model::PdHandoffMode::EncoderBridge;
    const auto lay_form2                 = dsv41::build_context_layout(prod, topo1, 0U, opt_form2);
    CHECK(lay_form2.encoder_only_prefill);
    CHECK(lay_form2.owns_l20_kv_bridge);
    CHECK(lay_form2.decoder_swa_field_idx == UINT32_MAX);
    CHECK(lay_form2.dspark_swa_field_idx == UINT32_MAX);
    CHECK(lay_form2.region2_bytes == 0U);
    CHECK(lay_form2.bridge_row_bytes == 40976U);

    // Form I Full-40L PrefillOnly: dspark_swa present and marked optional_on_prefill == true
    dsv41::ContextBuildOptions opt_form1 = opt_fp8;
    opt_form1.serving_role               = ServingRole::PrefillOnly;
    opt_form1.pd_handoff_mode            = model::PdHandoffMode::FullState;
    const auto lay_form1                 = dsv41::build_context_layout(prod, topo1, 0U, opt_form1);
    CHECK_FALSE(lay_form1.encoder_only_prefill);
    CHECK(lay_form1.dspark_swa_field_idx != UINT32_MAX);
    bool found_optional_dspark = false;
    for (const auto& sf : lay_form1.pd_layout.state_fields) {
        if (sf.name == "dspark_swa") {
            CHECK(sf.optional_on_prefill);
            found_optional_dspark = true;
        }
    }
    CHECK(found_optional_dspark);

    // Cross-pool logical_abi_fingerprint MUST match across Unified, Form I, Form II, PP2, PCP4!
    model::ParallelConfig pc_pp2{};
    pc_pp2.pp_size      = 2U;
    pc_pp2.stage_layers = dsv41::plan_deepseek_v41_stage_layers(prod, 2U);
    const auto topo_pp2 = make_topo(pc_pp2);
    const auto lay_pp2_0 = dsv41::build_context_layout(prod, topo_pp2, 0U, opt_fp8);
    const auto lay_pp2_1 = dsv41::build_context_layout(prod, topo_pp2, 1U, opt_fp8);

    model::ParallelConfig pc_pcp4{};
    pc_pcp4.pcp_size = 4U;
    const auto topo_pcp4 = make_topo(pc_pcp4);
    const auto lay_pcp4  = dsv41::build_context_layout(prod, topo_pcp4, 3U, opt_form1);
    // PCP > 1 must NOT shard SWA ring (keeps contiguous 134 slots).
    CHECK(lay_pcp4.dcp_size == 1U);
    CHECK(lay_pcp4.local_swa_ring_slots == 134U);

    CHECK(lay_fp8.compiled.logical_abi_fingerprint == lay_form1.compiled.logical_abi_fingerprint);
    CHECK(lay_fp8.compiled.logical_abi_fingerprint == lay_form2.compiled.logical_abi_fingerprint);
    CHECK(lay_fp8.compiled.logical_abi_fingerprint == lay_pp2_0.compiled.logical_abi_fingerprint);
    CHECK(lay_fp8.compiled.logical_abi_fingerprint == lay_pp2_1.compiled.logical_abi_fingerprint);
    CHECK(lay_fp8.compiled.logical_abi_fingerprint == lay_pcp4.compiled.logical_abi_fingerprint);
    CHECK(lay_fp8.compiled.logical_abi_fingerprint != lay_spark.compiled.logical_abi_fingerprint);
    CHECK(lay_fp8.compiled.draft_abi_fingerprint != Hash128{});
    CHECK(lay_fp8.compiled.draft_abi_fingerprint != lay_fp8.compiled.logical_abi_fingerprint);
    // PP2 equalizes StateImage byte stride across Stage 0 and Stage 1.
    CHECK(lay_pp2_0.compiled.state_image->image_bytes ==
          lay_pp2_1.compiled.state_image->image_bytes);

    // Unified + EncoderBridge MUST throw.
    dsv41::ContextBuildOptions bad_opt = opt_fp8;
    bad_opt.serving_role               = ServingRole::Unified;
    bad_opt.pd_handoff_mode            = model::PdHandoffMode::EncoderBridge;
    CHECK_THROWS_AS((void)dsv41::build_context_layout(prod, topo1, 0U, bad_opt),
                    std::invalid_argument);
}

TEST_CASE("dsv41 model: sharding across Spark TP2+DCP2, Form I/II, DecodeOnly & EP144 uneven tail") {
    // 1. 2x DGX Spark (TP2+DCP2+ETP2+VTP2, EP=1) with EXL3 3-bank experts
    SyntheticDsv41Spec spark_spec{};
    spark_spec.use_exl3_experts = true;
    const auto spark_arc        = write_synthetic_dsv41_archive(spark_spec, "spark");
    const artifact::Reader spark_reader(spark_arc.path.string());
    const auto spark_cfg = dsv41::parse_config(spark_reader);

    model::ParallelConfig pc_spark{};
    pc_spark.tp_size       = 2U;
    pc_spark.dcp_size      = 2U;
    pc_spark.etp_size      = 2U;
    pc_spark.vocab_tp_size = 2U;
    const auto topo_spark  = make_topo(pc_spark);

    dsv41::DeepSeekV41LoadOptions spark_opts{};
    spark_opts.serving_role       = ServingRole::Unified;
    spark_opts.load_proposal_head = true;
    const auto sp_spark = dsv41::build_sharding_plan(spark_reader, spark_cfg, topo_spark, spark_opts);

    CHECK(sp_spark.loads_vision);
    CHECK(sp_spark.loads_output_head);
    CHECK(sp_spark.loads_proposal_head);
    CHECK(sp_spark.loads_dspark_full);
    CHECK(sp_spark.main_layers[0].experts_split_gate_up);
    CHECK(sp_spark.main_layers[0].wq_a_wkv_fused);
    CHECK(sp_spark.main_layers[2].comp_fused);
    CHECK(sp_spark.dspark_layers[0].experts_split_gate_up);

    // token_embedding replicated; output_head / proposal/head / markov_head VTP-sharded; markov_embed replicated
    const auto* emb = find_spec(sp_spark, "text/token_embedding");
    const auto* lmh = find_spec(sp_spark, "text/output_head");
    const auto* prp = find_spec(sp_spark, "proposal/head");
    const auto* me  = find_spec(sp_spark, "dspark/layers/2/markov_head/embed");
    const auto* mh  = find_spec(sp_spark, "dspark/layers/2/markov_head/head");
    REQUIRE(emb != nullptr);
    REQUIRE(lmh != nullptr);
    REQUIRE(prp != nullptr);
    REQUIRE(me != nullptr);
    REQUIRE(mh != nullptr);
    CHECK(emb->rule.inner_kind == model::ShardingKind::Replicated);
    CHECK(lmh->rule.inner_kind == model::ShardingKind::RowSharded);
    CHECK(lmh->rule.axis == model::ParallelAxis::VocabTp);
    CHECK(prp->rule.inner_kind == model::ShardingKind::RowSharded);
    CHECK(prp->rule.axis == model::ParallelAxis::VocabTp);
    CHECK(me->rule.inner_kind == model::ShardingKind::Replicated);
    CHECK(mh->rule.inner_kind == model::ShardingKind::RowSharded);
    CHECK(mh->rule.axis == model::ParallelAxis::VocabTp);

    // ALL 8 Indexer layers MUST be full-replicated (NOT TP-sharded) across dcp_group!
    for (const std::uint32_t l : {2U, 8U, 14U, 20U, 24U, 28U, 32U, 36U}) {
        const auto* iqb =
            find_spec(sp_spark, "text/layers/" + std::to_string(l) + "/attn/indexer/wq_b");
        const auto* iwp =
            find_spec(sp_spark, "text/layers/" + std::to_string(l) + "/attn/indexer/weights_proj");
        REQUIRE(iqb != nullptr);
        REQUIRE(iwp != nullptr);
        CHECK(iqb->rule.inner_kind == model::ShardingKind::Replicated);
        CHECK(iwp->rule.inner_kind == model::ShardingKind::Replicated);
    }

    // 3D wo_a sharded along G (axis 0) on TP; wo_b col-sharded on TP; EXL3 3-bank w1/w3/w2
    const auto* woa = find_spec(sp_spark, "text/layers/0/attn/wo_a");
    const auto* wob = find_spec(sp_spark, "text/layers/0/attn/wo_b");
    const auto* rw1 = find_spec(sp_spark, "text/layers/0/ffn/experts/w1");
    const auto* rw3 = find_spec(sp_spark, "text/layers/0/ffn/experts/w3");
    const auto* rw2 = find_spec(sp_spark, "text/layers/0/ffn/experts/w2");
    REQUIRE(woa != nullptr);
    REQUIRE(wob != nullptr);
    REQUIRE(rw1 != nullptr);
    REQUIRE(rw3 != nullptr);
    REQUIRE(rw2 != nullptr);
    CHECK(woa->global_shape == std::vector<std::uint64_t>{4U, 128U, 2048U});
    CHECK(woa->rule.inner_kind == model::ShardingKind::RowSharded);
    CHECK(woa->rule.axis == model::ParallelAxis::Tp);
    CHECK(woa->usage == WeightUsage::DirectTensor);
    CHECK(wob->rule.inner_kind == model::ShardingKind::ColSharded);
    CHECK(find_spec(sp_spark, "text/layers/0/ffn/experts/gate_up") == nullptr);

    // Vision single producer: rank 0 owns vision/patch_embed/proj, rank 1 does NOT!
    const auto* vproj = find_spec(sp_spark, "vision/patch_embed/proj");
    const auto* vsep  = find_spec(sp_spark, "vision/image_start");
    REQUIRE(vproj != nullptr);
    REQUIRE(vsep != nullptr);
    CHECK(plan_one(*vproj, topo_spark, 0U).ownership != model::WeightOwnership::Omitted);
    CHECK(plan_one(*vproj, topo_spark, 1U).ownership == model::WeightOwnership::Omitted);
    CHECK(plan_one(*vsep, topo_spark, 0U).ownership != model::WeightOwnership::Omitted);
    CHECK(plan_one(*vsep, topo_spark, 1U).ownership != model::WeightOwnership::Omitted);

    // 2. TG-V300 Form II (20L Encoder-Only P + L20.kv_bridge): 0 B DSpark, 0 B output_head
    SyntheticDsv41Spec prod_ep_spec{};
    prod_ep_spec.n_routed_experts = 384;
    prod_ep_spec.dspark_experts   = 128;
    const auto ep_arc             = write_synthetic_dsv41_archive(prod_ep_spec, "ep");
    const artifact::Reader ep_reader(ep_arc.path.string());
    const auto ep_cfg = dsv41::parse_config(ep_reader);

    model::ParallelConfig pc_pcp4{};
    pc_pcp4.pcp_size = 4U;
    pc_pcp4.ep_size  = 4U;
    const auto topo_pcp4 = make_topo(pc_pcp4);

    dsv41::DeepSeekV41LoadOptions opt_form2{};
    opt_form2.serving_role    = ServingRole::PrefillOnly;
    opt_form2.pd_handoff_mode = model::PdHandoffMode::EncoderBridge;
    const auto sp_form2 = dsv41::build_sharding_plan(ep_reader, ep_cfg, topo_pcp4, opt_form2);
    CHECK(sp_form2.encoder_only_prefill);
    CHECK_FALSE(sp_form2.loads_output_head);
    CHECK_FALSE(sp_form2.loads_dspark_full);
    CHECK_FALSE(sp_form2.loads_dspark_light);
    CHECK(sp_form2.main_layers[19].loaded);
    CHECK(sp_form2.main_layers[20].loaded);
    CHECK(sp_form2.main_layers[20].kv_bridge_only);
    CHECK_FALSE(sp_form2.main_layers[21].loaded);
    CHECK(find_spec(sp_form2, "text/output_head") == nullptr);
    CHECK(find_spec(sp_form2, "dspark/layers/0/main_proj") == nullptr);
    CHECK(find_spec(sp_form2, "text/layers/20/attn/compressor/wkv") != nullptr);
    CHECK(find_spec(sp_form2, "text/layers/20/attn/wq_b") == nullptr);
    CHECK(find_spec(sp_form2, "text/layers/20/ffn/experts/gate_up") == nullptr);

    // 3. TG-V300 Form I (40L Full P + Light DSpark 82.6 MiB)
    dsv41::DeepSeekV41LoadOptions opt_form1{};
    opt_form1.serving_role          = ServingRole::PrefillOnly;
    opt_form1.pd_handoff_mode       = model::PdHandoffMode::FullState;
    opt_form1.load_dspark_light_swa = true;
    const auto sp_form1 = dsv41::build_sharding_plan(ep_reader, ep_cfg, topo_pcp4, opt_form1);
    CHECK_FALSE(sp_form1.loads_dspark_full);
    CHECK(sp_form1.loads_dspark_light);
    CHECK(find_spec(sp_form1, "dspark/layers/0/main_proj") != nullptr);
    CHECK(find_spec(sp_form1, "dspark/layers/2/attn/wkv") != nullptr);
    CHECK(find_spec(sp_form1, "dspark/layers/0/ffn/experts/gate_up") == nullptr);
    CHECK(find_spec(sp_form1, "dspark/layers/2/markov_head/head") == nullptr);

    // 4. Decode-Only: 0 B Vision, full 40+3L
    dsv41::DeepSeekV41LoadOptions opt_dec{};
    opt_dec.serving_role = ServingRole::DecodeOnly;
    const auto sp_dec    = dsv41::build_sharding_plan(ep_reader, ep_cfg, topo_pcp4, opt_dec);
    CHECK_FALSE(sp_dec.loads_vision);
    CHECK(sp_dec.loads_dspark_full);
    CHECK(find_spec(sp_dec, "vision/patch_embed/proj") == nullptr);
    CHECK(find_spec(sp_dec, "vision/image_start") == nullptr);

    // 5. EP=144 uneven tail: main 384E/144 + DSpark 128E/144 allows empty tail ranks (>= 128)!
    model::ParallelConfig pc_ep144{};
    pc_ep144.dp_size = 144U;
    pc_ep144.ep_size = 144U;
    const auto topo_ep144 = make_topo(pc_ep144);
    const auto sp_ep144   = dsv41::build_sharding_plan(ep_reader, ep_cfg, topo_ep144, opt_dec);
    const auto* main_gu   = find_spec(sp_ep144, "text/layers/0/ffn/experts/gate_up");
    const auto* dsp_gu    = find_spec(sp_ep144, "dspark/layers/0/ffn/experts/gate_up");
    REQUIRE(main_gu != nullptr);
    REQUIRE(dsp_gu != nullptr);
    const auto m_r0   = plan_one(*main_gu, topo_ep144, 0U);
    const auto m_r143 = plan_one(*main_gu, topo_ep144, 143U);
    CHECK(m_r0.ownership == model::WeightOwnership::Expert);
    CHECK(m_r143.ownership == model::WeightOwnership::Expert);
    CHECK(m_r0.local_shape[0] == 3U);   // ceil(384/144)
    CHECK(m_r143.local_shape[0] == 2U); // floor(384/144)

    const auto d_r0   = plan_one(*dsp_gu, topo_ep144, 0U);
    const auto d_r127 = plan_one(*dsp_gu, topo_ep144, 127U);
    const auto d_r128 = plan_one(*dsp_gu, topo_ep144, 128U);
    const auto d_r143 = plan_one(*dsp_gu, topo_ep144, 143U);
    CHECK(d_r0.ownership == model::WeightOwnership::Expert);
    CHECK(d_r0.local_shape[0] == 1U);
    CHECK(d_r127.ownership == model::WeightOwnership::Expert);
    CHECK(d_r127.local_shape[0] == 1U);
    CHECK(d_r128.ownership == model::WeightOwnership::Omitted);
    CHECK(d_r143.ownership == model::WeightOwnership::Omitted);
}

TEST_CASE("dsv41 model: DeepSeekEngramHasher matches CPU reference, chunk handoff & DEAD masking") {
    SyntheticDsv41Spec spec{};
    const auto arc = write_synthetic_dsv41_archive(spec, "hasher");
    const artifact::Reader reader(arc.path.string());
    const auto cfg = dsv41::parse_config(reader);
    auto res       = dsv41::load_engram_resources(reader, cfg);

    dsv41::DeepSeekEngramHasher hasher(cfg, std::move(res));
    CHECK(hasher.layer_count() == 2U);
    CHECK(hasher.columns() == 24U);
    CHECK(hasher.row_bytes() == kEngramMxfp8RowBytes);
    CHECK(hasher.history_tokens() == 3U);

    namespace ng = ninfer::models::common::ngram;
    const TokenId img = cfg.text.image_token_id;
    const std::vector<TokenId> toks = {5, 6, 7, img, 8, 9, 10, 11};
    const std::array<TokenId, 3> hist_init = {1, 2, 3};
    const std::array<std::uint32_t, 2> offsets_full = {0U, static_cast<std::uint32_t>(toks.size())};

    ng::TokenBatch batch{};
    batch.ids     = toks;
    batch.rows    = 1U;
    batch.offsets = offsets_full;
    batch.history = hist_init;
    ng::LookupBatch out{};
    hasher.hash(batch, out);
    REQUIRE(out.tokens == toks.size());
    REQUIRE(out.rows.size() == 2U * toks.size() * 24U);
    REQUIRE(out.active_mask.size() == toks.size());
    CHECK(out.active_mask[3] == 0U);
    CHECK(out.active_mask[4] == 1U);

    // Compare directly against ops::compute_engram_hashes_cpu
    std::array<std::int32_t, 3> hist_comp = {
        hasher.layer_spec(0).compressed_token_map[1],
        hasher.layer_spec(0).compressed_token_map[2],
        hasher.layer_spec(0).compressed_token_map[3],
    };
    std::vector<std::uint8_t> active(toks.size(), 1U);
    active[3] = 0U; // image token at pos 3
    for (std::size_t li = 0; li < 2U; ++li) {
        std::vector<std::int64_t> ref_rows(toks.size() * 24U, 0);
        compute_engram_hashes_cpu(hasher.layer_spec(li), hist_comp, toks, active, ref_rows);
        for (std::size_t t = 0; t < toks.size(); ++t) {
            for (std::size_t c = 0; c < 24U; ++c) {
                const std::int64_t got = out.rows[(li * toks.size() + t) * 24U + c];
                if (t == 3U) {
                    CHECK(got == -1LL); // Image token produces masked -1 rows
                } else {
                    CHECK(got == ref_rows[t * 24U + c]);
                }
            }
        }
    }

    // Chunked split [0..3] + [4..7] must match full sequence identically.
    const std::array<std::uint32_t, 2> offsets_half = {0U, 4U};
    ng::TokenBatch b1{};
    b1.ids     = std::span<const TokenId>(toks.data(), 4U);
    b1.rows    = 1U;
    b1.offsets = offsets_half;
    b1.history = hist_init;
    ng::LookupBatch o1{};
    hasher.hash(b1, o1);

    // History entering pos 4 is {toks[1], toks[2], img}; DEAD at img resets lookback.
    const std::array<TokenId, 3> hist_mid = {toks[1], toks[2], img};
    ng::TokenBatch b2{};
    b2.ids     = std::span<const TokenId>(toks.data() + 4U, 4U);
    b2.rows    = 1U;
    b2.offsets = offsets_half;
    b2.history = hist_mid;
    ng::LookupBatch o2{};
    hasher.hash(b2, o2);

    for (std::size_t li = 0; li < 2U; ++li) {
        for (std::size_t t = 0; t < 4U; ++t) {
            for (std::size_t c = 0; c < 24U; ++c) {
                CHECK(o1.rows[(li * 4U + t) * 24U + c] ==
                      out.rows[(li * toks.size() + t) * 24U + c]);
                CHECK(o2.rows[(li * 4U + t) * 24U + c] ==
                      out.rows[(li * toks.size() + t + 4U) * 24U + c]);
            }
        }
    }

    // Stage-filtered single-Engram-layer hashers (for PP4 stages owning only L1 or only L14).
    for (const std::uint32_t slot : {0U, 1U}) {
        const std::array<std::uint32_t, 1> owned = {slot};
        auto res_slot                            = dsv41::load_engram_resources(reader, cfg);
        dsv41::DeepSeekEngramHasher single_hasher(cfg, std::move(res_slot), owned);
        REQUIRE(single_hasher.layer_count() == 1U);
        ng::LookupBatch single_out{};
        single_hasher.hash(batch, single_out);
        REQUIRE(single_out.rows.size() == toks.size() * 24U);
        for (std::size_t t = 0; t < toks.size(); ++t) {
            for (std::size_t c = 0; c < 24U; ++c) {
                CHECK(single_out.rows[t * 24U + c] ==
                      out.rows[(slot * toks.size() + t) * 24U + c]);
            }
        }
    }
}

TEST_CASE("dsv41 model: live Spark EXL3 artifact config, sharding & context smoke") {
    const char* env_path = std::getenv("NINFER_DSV41_LIVE_ARTIFACT");
    const std::filesystem::path artifact_path =
        (env_path != nullptr && env_path[0] != '\0')
            ? std::filesystem::path(env_path)
            : std::filesystem::path(
                  "/home/neroued/models/DeepSeek-V4.1-Flash-NInfer-Spark-EXL3/"
                  "deepseek_v41_spark_exl3.ninfer");
    if (!std::filesystem::exists(artifact_path)) {
        REQUIRE_MESSAGE(env_path == nullptr,
                        "NINFER_DSV41_LIVE_ARTIFACT points to missing file: " << artifact_path);
        return;
    }

    const artifact::Reader reader(artifact_path.string());
    REQUIRE(dsv41::is_deepseek_v41_artifact(reader));
    const auto cfg = dsv41::parse_config(reader);
    CHECK(cfg.text.hidden_size == 5120U);
    CHECK(cfg.text.vocab_size == 129280U);
    CHECK(cfg.text.num_hidden_layers == 40U);
    CHECK(cfg.text.csa2.num_attention_heads == 64U);
    CHECK(cfg.text.csa2.head_dim == 512U);
    CHECK(cfg.text.csa2.rope_head_dim == 64U);
    CHECK(cfg.text.csa2.window_size == 128U);
    CHECK(cfg.text.csa2.decoder_start_layer == 20U);
    CHECK(cfg.text.moe.n_routed_experts == 384U);
    CHECK(cfg.text.moe.n_activated_experts == 6U);
    CHECK(cfg.text.engram.present);
    CHECK(cfg.text.engram.layer_ids == std::vector<std::uint32_t>{1U, 14U});
    CHECK(cfg.dspark.present);
    CHECK(cfg.dspark.num_layers == 3U);
    CHECK(cfg.dspark.n_routed_experts == 128U);
    CHECK(cfg.dspark.n_activated_experts == 3U);
    CHECK(cfg.vision.has_value());

    model::ParallelConfig pc{};
    pc.tp_size       = 2U;
    pc.dcp_size      = 2U;
    pc.etp_size      = 2U;
    pc.vocab_tp_size = 2U;
    pc.stage_layers  = {{0U, cfg.text.num_hidden_layers}};
    const auto topo  = model::build_topology(pc);

    dsv41::DeepSeekV41LoadOptions lopt{};
    lopt.serving_role       = ServingRole::Unified;
    lopt.load_vision        = true;
    lopt.load_proposal_head = true;
    const auto sp = dsv41::build_sharding_plan(reader, cfg, topo, lopt);
    CHECK(sp.loads_vision);
    CHECK(sp.loads_dspark_full);
    CHECK(sp.loads_proposal_head);
    CHECK(sp.main_layers[0].experts_split_gate_up);
    CHECK(sp.main_layers[18].experts_split_gate_up);
    CHECK(sp.dspark_layers[0].experts_split_gate_up);
    // Verify heterogeneous EXL3 bitwidths are preserved verbatim from the real artifact:
    // L0=(b3,b3,b3), L18=(b2,b2,b3), DSpark L0=(b4,b4,b4).
    const auto* l0_w1  = find_spec(sp, "text/layers/0/ffn/experts/w1");
    const auto* l18_w1 = find_spec(sp, "text/layers/18/ffn/experts/w1");
    const auto* l18_w2 = find_spec(sp, "text/layers/18/ffn/experts/w2");
    const auto* d0_w1  = find_spec(sp, "dspark/layers/0/ffn/experts/w1");
    REQUIRE(l0_w1 != nullptr);
    REQUIRE(l18_w1 != nullptr);
    REQUIRE(l18_w2 != nullptr);
    REQUIRE(d0_w1 != nullptr);
    auto binding_qtype = [&](std::string_view param) {
        const auto& b = reader.directory().bindings.at(std::string(param));
        REQUIRE(!b.parts.empty());
        return reader.geometry(b.parts.front().object).format;
    };
    CHECK(binding_qtype("text/layers/0/ffn/experts/w1") == QType::EXL3_MUL1_B3);
    CHECK(binding_qtype("text/layers/18/ffn/experts/w1") == QType::EXL3_MUL1_B2);
    CHECK(binding_qtype("text/layers/18/ffn/experts/w2") == QType::EXL3_MUL1_B3);
    CHECK(binding_qtype("dspark/layers/0/ffn/experts/w1") == QType::EXL3_MUL1_B4);

    dsv41::ContextBuildOptions copt{};
    copt.kv_quant              = model::KvQuantKind::Nvfp4G16;
    copt.reference_arena_bytes = std::size_t{32} << 30;
    const auto lay             = dsv41::build_context_layout(cfg, topo, 0U, copt);
    REQUIRE(lay.compiled.paged_tracks.size() == 1U);
    CHECK(lay.compiled.paged_tracks[0].stride_bytes == 57088U);
    CHECK(lay.local_swa_ring_slots == 67U);
}

TEST_CASE("models common: resolve_speculative_config validates symmetrically across all kinds") {
    using models::common::SpeculativeCapability;
    using models::common::resolve_speculative_config;
    using model::SpeculativeKind;

    const std::array<SpeculativeCapability, 2> mtp_dflash{{
        {SpeculativeKind::Mtp, true, 3U, 0U},
        {SpeculativeKind::DFlash, false, 7U, 0U},
    }};
    const std::array<SpeculativeCapability, 1> dspark_only{{
        {SpeculativeKind::DSpark, true, 5U, 5U},
    }};

    // None clears draft_tokens regardless of capabilities.
    auto kind = SpeculativeKind::None;
    std::uint32_t drafts = 4U;
    resolve_speculative_config("TestModel", kind, drafts, dspark_only);
    CHECK(drafts == 0U);

    // Supported & present fills default draft_tokens when 0 and respects max bound.
    kind   = SpeculativeKind::DSpark;
    drafts = 0U;
    resolve_speculative_config("TestModel", kind, drafts, dspark_only);
    CHECK(drafts == 5U);

    drafts = 6U;
    CHECK_THROWS_AS(resolve_speculative_config("TestModel", kind, drafts, dspark_only),
                    std::invalid_argument);

    // Supported in model family but absent from artifact fails closed.
    kind   = SpeculativeKind::DFlash;
    drafts = 0U;
    CHECK_THROWS_AS(resolve_speculative_config("TestModel", kind, drafts, mtp_dflash),
                    std::invalid_argument);

    // Undeclared speculative kind fails closed symmetrically in both directions.
    kind   = SpeculativeKind::DSpark;
    drafts = 5U;
    CHECK_THROWS_AS(resolve_speculative_config("TestModel", kind, drafts, mtp_dflash),
                    std::invalid_argument);

    for (auto bad : {SpeculativeKind::Mtp, SpeculativeKind::DFlash}) {
        drafts = 3U;
        CHECK_THROWS_AS(resolve_speculative_config("TestModel", bad, drafts, dspark_only),
                        std::invalid_argument);
    }
}
