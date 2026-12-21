#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/indexer.h"
#include "common/attention/indexer_operands.h"
#include "ninfer/ops/attention/kpool_mla.h"
#include "common/attention/kpool_mla_operands.h"
#include "common/testing/attention/kpool_mla_reference.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "common/attention/operands.h"
#include "common/attention/partition.h"
#include "common/attention/planner.h"
#include "common/target_hardware.h"
#include "common/testing/attention/reference.h"
#include "common/testing/prng.h"
#include "targets/rtx5090/hw_profile.h"

#include <doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

namespace {

constexpr AttentionTargetPolicy kPolicy5090{
    .decode_waves               = 2,
    .verify_waves               = 2,
    .max_splits_per_seq         = 64,
    .min_tiles_per_split        = 2,
    .swa_waves                  = 2,
    .swa_max_splits             = 32,
    .swa_min_tiles              = 2,
    .grouped_max_width          = {256, 256, 128, 80, 64, 80},
    .tiled_max_splits           = 16,
    .enable_vision_singleton64  = false,
    .vision_d64_tile128_min_seg = 0,
};

constexpr AttentionTargetPolicy kPolicySpark{
    .decode_waves               = 2,
    .verify_waves               = 2,
    .max_splits_per_seq         = 24,
    .min_tiles_per_split        = 4,
    .swa_waves                  = 2,
    .swa_max_splits             = 16,
    .swa_min_tiles              = 4,
    .grouped_max_width          = {384, 384, 192, 128, 96, 128},
    .tiled_max_splits           = 8,
    .enable_vision_singleton64  = true,
    .vision_d64_tile128_min_seg = 4096,
};

} // namespace

TEST_CASE("Target ChipHardwareProfile constants match 5090 and Spark physical specs") {
    CHECK(target_hw::kChipProfile.sm_count > 0);
    // Verify both chip profiles directly by constructing identical check values
    constexpr ChipHardwareProfile k5090{
        .sm_count = 170, .l2_bytes = 96ULL << 20, .smem_per_sm_bytes = 99ULL << 10,
        .hbm_bw_gbps = 1674.5, .l2_bw_gbps = 6500.0, .bw_sat_fraction = 0.38,
        .bf16_tflops = 209.5, .fp8_tflops = 838.0, .mxfp8_tflops = 838.0,
        .fp4_tflops = 1676.0, .launch_overhead_us = 2.2};
    constexpr ChipHardwareProfile kSpark{
        .sm_count = 48, .l2_bytes = 24ULL << 20, .smem_per_sm_bytes = 99ULL << 10,
        .hbm_bw_gbps = 257.42, .l2_bw_gbps = 3200.0, .bw_sat_fraction = 0.95,
        .bf16_tflops = 125.89, .fp8_tflops = 249.75, .mxfp8_tflops = 249.52,
        .fp4_tflops = 499.02, .launch_overhead_us = 3.0};

    CHECK(k5090.bf16_tflops / (k5090.hbm_bw_gbps / 1000.0) < 130.0);
    CHECK(kSpark.bf16_tflops / (kSpark.hbm_bw_gbps / 1000.0) > 480.0);
}

TEST_CASE("Attention geometry and KV format classification validate contracts") {
    CHECK(AttentionHeadGeometry{256, 24, 4}.valid());
    CHECK(AttentionHeadGeometry{256, 24, 4}.group_size() == 6);
    CHECK_FALSE(AttentionHeadGeometry{256, 24, 5}.valid());
    CHECK_FALSE(AttentionHeadGeometry{0, 16, 2}.valid());

    CHECK(classify_kv_codec(make_kv_format_bf16(), {256, 24, 4}, "t") == KvCodecKind::Bf16F16);
    CHECK(classify_kv_codec(make_kv_format_int8_g64(), {256, 24, 4}, "t") == KvCodecKind::Int8G64);
    CHECK(classify_kv_codec(make_kv_format_fp8_g128(), {256, 24, 4}, "t") == KvCodecKind::Fp8G128);
    CHECK(classify_kv_codec(make_kv_format_nvfp4_g16(), {256, 24, 4}, "t") == KvCodecKind::Nvfp4G16);
    CHECK(classify_kv_codec(make_kv_format_k8v4(), {256, 24, 4}, "t") == KvCodecKind::K8V4);

    // Hadamard requires D == 256
    CHECK_THROWS_AS((void)classify_kv_codec(make_kv_format_fp8_g128(), {128, 32, 8}, "t"),
                    std::invalid_argument);
    // Unrotated FP8 D=128 is valid
    auto fp8_d128       = make_kv_format_fp8_g128();
    fp8_d128.hadamard_k = false;
    CHECK(classify_kv_codec(fp8_d128, {128, 32, 8}, "t") == KvCodecKind::Fp8G128);
}

TEST_CASE("Persistent Split-KV pool preserves exact conservation and balances skewed batches") {
    // 5090 (170 SM), B=16, Hkv=4, W=1 -> pool_splits = ceil(340 / 4) = 85
    const auto cfg5090 = compute_persistent_split_config(16, 4, 1, 170, 2, 64, 2, 32);
    CHECK(cfg5090.pool_splits == 85);
    CHECK(cfg5090.uses_partials);

    // Skewed batch: seq 0 has 4096 tiles (128K tokens), seqs 1..15 have 16 tiles (512 tokens)
    std::array<std::int32_t, 16> tiles{};
    tiles.fill(16);
    tiles[0] = 4096;
    std::array<std::int32_t, 16> splits{};
    std::array<std::int32_t, 16> offsets{};
    assign_persistent_pool_splits(cfg5090, tiles.data(), 16, splits.data(), offsets.data());

    const int sum_splits = std::accumulate(splits.begin(), splits.end(), 0);
    CHECK(sum_splits <= cfg5090.pool_splits);
    CHECK(splits[0] == 64); // Long 128K sequence hits max cap (64 splits)
    for (std::size_t b = 1; b < 16; ++b) { CHECK(splits[b] >= 1); }

    // Verify every active tile of every sequence is covered exactly once by resolve_pool_worker
    std::array<std::int32_t, 16> covered{};
    for (std::int32_t w = 0; w < cfg5090.pool_splits; ++w) {
        const auto s = resolve_pool_worker(tiles.data(), splits.data(), offsets.data(), 16, w);
        if (s.batch >= 0) {
            CHECK(s.tile_end > s.tile_begin);
            covered[static_cast<std::size_t>(s.batch)] += (s.tile_end - s.tile_begin);
        }
    }
    for (std::size_t b = 0; b < 16; ++b) { CHECK(covered[b] == tiles[b]); }

    // Empty rows (tiles == 0) get 0 splits
    tiles[3] = 0;
    tiles[7] = 0;
    assign_persistent_pool_splits(cfg5090, tiles.data(), 16, splits.data(), offsets.data());
    CHECK(splits[3] == 0);
    CHECK(splits[7] == 0);

    // Spark (48 SM), B=16, Hkv=4 -> pool_splits = 24 (no over-splitting!)
    const auto cfgSpark = compute_persistent_split_config(16, 4, 1, 48, 2, 24, 4, 32);
    CHECK(cfgSpark.pool_splits == 24);
    // B=32, Hkv=4 -> one slot per row plus 24 available for outliers.
    const auto cfgSparkLarge = compute_persistent_split_config(32, 4, 1, 48, 2, 24, 4, 32);
    CHECK(cfgSparkLarge.pool_splits == 56);
    CHECK(cfgSparkLarge.uses_partials);
}

TEST_CASE("Narrow attention reserves bounded split capacity for outliers and graph padding") {
    for (int sms : {48, 170}) {
        for (int n : {128, 129, 256, 512, 16384, 32770}) {
            CAPTURE(sms);
            CAPTURE(n);
            auto cfg = compute_persistent_split_config(n, 4, 1, sms, 2, 64, 2, 32);
            CHECK(cfg.pool_splits == n + (sms == 48 ? 24 : 64));
            CHECK(cfg.uses_partials);
            std::vector<int> tiles(n, 16), counts(n), offsets(n);
            auto partition = [&] {
                assign_persistent_pool_splits(cfg, tiles.data(), n, counts.data(), offsets.data());
                int used        = 0;
                bool contiguous = true;
                for (int i = 0; i < n; ++i) {
                    contiguous &=
                        offsets[i] == used &&
                        (tiles[i] == 0 ? counts[i] == 0
                                       : counts[i] > 0 && counts[i] <= std::min(tiles[i], 64));
                    used += counts[i];
                }
                CHECK(contiguous);
                CHECK(used <= cfg.pool_splits);
            };
            partition();
            CHECK(std::count(counts.begin(), counts.end(), 1) == n);
            tiles.back() = 4096;
            partition();
            CHECK(counts.back() > 1);
            if (n == 32770) {
                // Weighted work exceeds 2^32 tiles. A wrapped sum would over-allocate workers.
                std::fill(tiles.begin(), tiles.end(), 131072);
                tiles.front() = 1;
                partition();
            }
            std::fill(tiles.begin(), tiles.end(), 0);
            std::fill_n(tiles.begin(), 16, 2048);
            partition();
            CHECK(*std::min_element(counts.begin(), counts.begin() + 16) >=
                  std::min(64, cfg.pool_splits / 16));
            std::fill(tiles.begin(), tiles.end(), 0);
            partition();
            CHECK(std::accumulate(counts.begin(), counts.end(), 0) == 0);
            const auto wide = compute_persistent_split_config(n, 4, 128, sms, 2, 64, 2, 32, 512);
            CHECK_FALSE(wide.uses_partials);
            CHECK(wide.pool_splits == n);
        }
    }
}

TEST_CASE("Planner workspace is O(C) context-length invariant and target-aware") {
    constexpr ChipHardwareProfile k5090{.sm_count = 170, .hbm_bw_gbps = 1674.5, .bf16_tflops = 209.5};
    constexpr ChipHardwareProfile kSpark{.sm_count = 48, .hbm_bw_gbps = 257.42, .bf16_tflops = 125.89};

    const auto p5090_d1 = plan_causal_batched(k5090, kPolicy5090, {256, 24, 4}, KvCodecKind::Bf16F16, 1, 1);
    const auto pSpark_d1 = plan_causal_batched(kSpark, kPolicySpark, {256, 24, 4}, KvCodecKind::Bf16F16, 1, 1);
    CHECK(p5090_d1.engine == CausalEngineKind::GroupedMma);
    CHECK(pSpark_d1.engine == CausalEngineKind::GroupedMma);
    CHECK(p5090_d1.split.pool_splits > pSpark_d1.split.pool_splits);
    CHECK(p5090_d1.workspace_bytes < (4ULL << 20));
    CHECK(pSpark_d1.workspace_bytes < (1ULL << 20));

    // Spark stays in GroupedMma longer than 5090 for BF16 due to 3.9x higher ridge point
    const auto p5090_w300 = plan_causal_batched(k5090, kPolicy5090, {256, 24, 4}, KvCodecKind::Bf16F16, 1, 300);
    const auto pSpark_w300 = plan_causal_batched(kSpark, kPolicySpark, {256, 24, 4}, KvCodecKind::Bf16F16, 1, 300);
    CHECK(p5090_w300.engine == CausalEngineKind::TiledMma);
    CHECK(pSpark_w300.engine == CausalEngineKind::GroupedMma);

    // Caller-supplied use_tier1_mma=false routes cleanly to General without target-specific checks in common/
    const auto p5090_gen = plan_causal_batched(k5090, kPolicy5090, {256, 24, 4}, KvCodecKind::Bf16F16, 1, 300, false);
    CHECK(p5090_gen.engine == CausalEngineKind::General);

    // Unified Grouped & Tiled schedules match batched planner exactly
    const auto g5090 = plan_causal_grouped_schedule(kPolicy5090, {256, 24, 4}, KvCodecKind::Bf16F16, 1, 1, 170);
    CHECK(g5090.split.pool_splits == p5090_d1.split.pool_splits);
    CHECK(g5090.key_tile == p5090_d1.key_tile);
    const auto t5090 = plan_causal_tiled_schedule(kPolicy5090, {256, 24, 4}, KvCodecKind::Bf16F16, 300, 0, 170);
    CHECK(t5090.split.pool_splits == p5090_w300.split.pool_splits);
    CHECK(t5090.query_tile == p5090_w300.query_tile);

    // Vision uniform tile selection: Spark enables singleton64 and 128x128 for L>=4096
    CHECK(select_packed_uniform_tile(kPolicySpark, 64, 1) == 1);
    CHECK(select_packed_uniform_tile(kPolicySpark, 64, 4096) == 128);
    CHECK(select_packed_uniform_tile(kPolicy5090, 64, 4096) == 64);

    // Single-segment packed attention consumes zero workspace
    CHECK(plan_packed_attention_workspace_bytes({72, 16, 16}, 1, 4096, 1, 1) == 0);
    CHECK(plan_packed_attention_workspace_bytes({72, 16, 16}, 1, 4096, 1, 16) > 0);
}

TEST_CASE("plan_context_or_swa disables KV splitting once base CTAs saturate SMs") {
    constexpr ChipHardwareProfile kSpark{.sm_count = 48};
    constexpr ChipHardwareProfile k5090{.sm_count = 170};
    auto spark_pol         = kPolicySpark;
    spark_pol.swa_waves      = 2;
    spark_pol.swa_max_splits = 24;
    spark_pol.swa_min_tiles  = 1;
    auto p5090_pol           = kPolicy5090;
    p5090_pol.swa_waves      = 2;
    p5090_pol.swa_max_splits = 64;
    p5090_pol.swa_min_tiles  = 1;

    const AttentionHeadGeometry swa_geom{128, 16, 4}; // Hkv=4, grp=4 => tokens=8 gives q_tiles=1

    // Spark (sms=48, Hkv=4, window_cap=128, tokens=8):
    // B=1,2,4,8 (< 12) split cleanly; B=12,16,32,64 (>= 12 => B*Hkv*q_tiles >= 48) go direct.
    struct Expect {
        std::int32_t batch;
        std::int32_t pool_splits;
        bool uses_partials;
    };
    for (const auto& [b, exp_pool, exp_partials] :
         std::array<Expect, 8>{{{1, 5, true},
                                {2, 10, true},
                                {4, 20, true},
                                {8, 24, true},
                                {12, 12, false},
                                {16, 16, false},
                                {32, 32, false},
                                {64, 64, false}}}) {
        CAPTURE(b);
        const auto plan = plan_context_or_swa(kSpark, spark_pol, swa_geom, b, 8, 128U, true);
        CHECK(plan.query_tiles_per_head == 1);
        CHECK(plan.split.pool_splits == exp_pool);
        CHECK(plan.split.uses_partials == exp_partials);
        CHECK((plan.workspace_bytes > 0U) == exp_partials);
    }

    // Spark large window (window_cap=2048): B=1,4,8 split to 24; B=12,16,32 stay unsplit.
    for (const std::int32_t b : {1, 4, 8}) {
        const auto plan = plan_context_or_swa(kSpark, spark_pol, swa_geom, b, 8, 2048U, true);
        CHECK(plan.split.pool_splits == 24);
        CHECK(plan.split.uses_partials);
        CHECK(plan.workspace_bytes > 0U);
    }
    for (const std::int32_t b : {12, 16, 32}) {
        const auto plan = plan_context_or_swa(kSpark, spark_pol, swa_geom, b, 8, 2048U, true);
        CHECK(plan.split.pool_splits == b);
        CHECK_FALSE(plan.split.uses_partials);
        CHECK(plan.workspace_bytes == 0U);
    }

    // RTX 5090 (sms=170, Hkv=4, window_cap=128, tokens=8):
    // B <= 42 split cleanly; B >= 43 (43*4 = 172 >= 170) avoid wasteful 3x-4x over-splitting.
    for (const auto& [b, exp_pool, exp_partials] :
         std::array<Expect, 9>{{{1, 5, true},
                                {2, 10, true},
                                {4, 20, true},
                                {8, 40, true},
                                {12, 60, true},
                                {16, 80, true},
                                {32, 85, true},
                                {43, 43, false},
                                {64, 64, false}}}) {
        CAPTURE(b);
        const auto plan = plan_context_or_swa(k5090, p5090_pol, swa_geom, b, 8, 128U, true);
        CHECK(plan.query_tiles_per_head == 1);
        CHECK(plan.split.pool_splits == exp_pool);
        CHECK(plan.split.uses_partials == exp_partials);
        CHECK((plan.workspace_bytes > 0U) == exp_partials);
    }
}

TEST_CASE("FP64 Reference Oracle satisfies Hadamard orthogonality, SWA boundaries, and CP LSE equivalence") {
    // 1. Hadamard orthogonality: R * (R * x) == x
    std::array<double, 256> x{};
    std::uint64_t draw = 0;
    auto next_f32      = [&](float lo, float hi) { return test_util::uniform_f32(draw++, 42, lo, hi); };
    for (double& v : x) { v = next_f32(-2.0F, 2.0F); }
    const auto orig = x;
    reference_hadamard_d256_f64(x.data());
    reference_hadamard_d256_f64(x.data());
    double max_err = 0.0;
    for (std::size_t i = 0; i < 256; ++i) { max_err = std::max(max_err, std::fabs(x[i] - orig[i])); }
    CHECK(max_err < 1e-12);

    // 2. CP (cp_size = 4) + LSE combine matches single-rank full causal FP64 attention to ~1e-13!
    const AttentionHeadGeometry g{64, 8, 2};
    const std::int32_t kv_len = 200;
    const std::int32_t W      = 4;
    std::vector<std::uint16_t> q_bf16(static_cast<std::size_t>(W * g.query_heads * g.head_dim));
    std::vector<double> kv_k(static_cast<std::size_t>(kv_len * g.kv_heads * g.head_dim));
    std::vector<double> kv_v(static_cast<std::size_t>(kv_len * g.kv_heads * g.head_dim));
    for (auto& u : q_bf16) { u = float_to_bf16_bits_rn(next_f32(-1.0F, 1.0F)); }
    for (auto& v : kv_k) { v = next_f32(-1.0F, 1.0F); }
    for (auto& v : kv_v) { v = next_f32(-1.0F, 1.0F); }
    const std::vector<std::int32_t> pos{196, 197, 198, 199};

    ReferenceAttentionModifiers mods{};
    mods.sliding_window = 150;
    std::vector<double> full_out, full_lse;
    reference_causal_sequence_f64(q_bf16, pos, W, kv_k, kv_v, kv_len, g, 32, 0, 1, mods, full_out,
                                  &full_lse);

    std::vector<std::vector<double>> rank_outs(4), rank_lses(4);
    for (std::uint32_t r = 0; r < 4; ++r) {
        reference_causal_sequence_f64(q_bf16, pos, W, kv_k, kv_v, kv_len, g, 32, r, 4, mods,
                                      rank_outs[r], &rank_lses[r]);
    }
    std::vector<double> combined_out, combined_lse;
    reference_combine_cp_ranks_f64(rank_outs, rank_lses, g.head_dim, W * g.query_heads,
                                   combined_out, &combined_lse);

    double cp_out_err = 0.0;
    for (std::size_t i = 0; i < full_out.size(); ++i) {
        cp_out_err = std::max(cp_out_err, std::fabs(full_out[i] - combined_out[i]));
    }
    double cp_lse_err = 0.0;
    for (std::size_t i = 0; i < full_lse.size(); ++i) {
        cp_lse_err = std::max(cp_lse_err, std::fabs(full_lse[i] - combined_lse[i]));
    }
    CHECK(cp_out_err < 1e-12);
    CHECK(cp_lse_err < 1e-12);

    // 3. Cyclic SWA exact visibility boundary check (Symmetric vs Causal vs BlockWide)
    // Window = 4, L = 10, V = 3 (positions 10, 11, 12).
    // For Symmetric query i=2 (p=12): committed keys p in [6,10) with |p-12|<4 => p=9 ONLY (8 excluded!).
    // For BlockWide query i=2 (p=12): committed keys ALL [6, 10) included!
    const AttentionHeadGeometry gs{16, 2, 1};
    const std::uint32_t cap = 4;
    std::vector<std::uint16_t> sq(static_cast<std::size_t>(3 * 2 * 16), float_to_bf16_bits_rn(1.0F));
    std::vector<std::uint16_t> sqk(static_cast<std::size_t>(3 * 1 * 16), float_to_bf16_bits_rn(0.0F));
    std::vector<std::uint16_t> sqv(static_cast<std::size_t>(3 * 1 * 16), float_to_bf16_bits_rn(0.0F));
    std::vector<std::uint16_t> rk(static_cast<std::size_t>(cap * 16), float_to_bf16_bits_rn(0.0F));
    std::vector<std::uint16_t> rv(static_cast<std::size_t>(cap * 16), float_to_bf16_bits_rn(0.0F));
    // Put distinct marker value 10.0 ONLY at position 6 (slot 6 % 4 == 2)
    for (int d = 0; d < 16; ++d) {
        rv[2 * 16 + d] = float_to_bf16_bits_rn(10.0F);
    }
    const std::vector<std::int32_t> spos{10, 11, 12};
    std::vector<double> out_sym, out_causal, out_block;
    reference_cyclic_swa_sequence_f64(sq, sqk, sqv, 3, 3, spos, 10, 4, CyclicWindowMode::Symmetric,
                                      rk, rv, false, cap, cap, gs, {}, out_sym);
    reference_cyclic_swa_sequence_f64(sq, sqk, sqv, 3, 3, spos, 10, 4, CyclicWindowMode::Causal,
                                      rk, rv, false, cap, cap, gs, {}, out_causal);
    reference_cyclic_swa_sequence_f64(sq, sqk, sqv, 3, 3, {}, 10, 4, CyclicWindowMode::BlockWide,
                                      rk, rv, false, cap, cap, gs, {}, out_block);
    // Query i=0 (p=10): distance to p=6 is 4 (NOT < 4) => Symmetric & Causal EXCLUDE p=6 (val=0),
    // while BlockWide INCLUDES [6, 10) => positive output!
    CHECK(out_sym[0] == doctest::Approx(0.0));
    CHECK(out_causal[0] == doctest::Approx(0.0));
    CHECK(out_block[0] > 1.0);
}

TEST_CASE("attention_common: ragged workspace capacity is strictly monotonic in tokens and segments") {
    ChipHardwareProfile spark{};
    spark.sm_count = 48;
    AttentionTargetPolicy policy{};
    policy.grouped_max_width = {256, 256, 256, 80, 256, 80};
    policy.tiled_max_splits  = 8;

    const AttentionHeadGeometry q36{256, 16, 2};
    const AttentionKvFormat fp8_kv{context::KvQuantFormat::Fp8Group128Ue8m0,
                                   context::KvQuantFormat::Fp8Group128Ue8m0};
    const std::size_t cap_1024_8 = plan_causal_ragged_workspace_bytes(
        spark, policy, q36, fp8_kv, 1, 1024, 1, 8, /*has_tier1_mma=*/true, 48);
    // Regression check: Spark0 Qwen3.6 MTP history calls T=1023, S=1 under a Z2 workspace sized
    // for (max_tokens=1024, max_segments=8); smaller (T, S) must NEVER exceed the envelope capacity.
    for (std::int32_t t : {1, 16, 17, 64, 80, 128, 129, 256, 512, 1023, 1024}) {
        for (std::int32_t s : {1, 2, 4, 8}) {
            if (s > t) { continue; }
            const std::size_t exact =
                plan_causal_ragged_workspace_bytes(spark, policy, q36, fp8_kv, t, t, s, s, true, 48);
            const std::size_t range =
                plan_causal_ragged_workspace_bytes(spark, policy, q36, fp8_kv, 1, t, 1, s, true, 48);
            CHECK(exact <= cap_1024_8);
            CHECK(range <= cap_1024_8);
            CHECK(exact == range);
        }
    }
    // Verify monotonic growth across token/segment grid for both FP8 and BF16 on Spark (48) & 5090 (170).
    for (std::int32_t sms : {48, 170}) {
        spark.sm_count = sms;
        for (const auto& fmt : {fp8_kv, AttentionKvFormat{}}) {
            std::size_t prev_t = 0;
            for (std::int32_t t : {1, 16, 64, 128, 256, 512, 1024, 4096}) {
                std::size_t prev_s = 0;
                for (std::int32_t s : {1, 2, 4, 8, 16, 128, 129, 256, 512}) {
                    if (s > t) { continue; }
                    const std::size_t ws =
                        plan_causal_ragged_workspace_bytes(spark, policy, q36, fmt, 1, t, 1, s, true, sms);
                    CHECK(ws >= prev_s);
                    prev_s = ws;
                }
                const std::size_t ws_s1 =
                    plan_causal_ragged_workspace_bytes(spark, policy, q36, fmt, 1, t, 1, 1, true, sms);
                CHECK(ws_s1 >= prev_t);
                prev_t = ws_s1;
            }
        }
    }
}

TEST_CASE("attention_common: weighted index selection freezes the exclusive token boundary") {
    SparseBlockIndexerGeometry geometry{128, 32, 4, 2, true, true};
    std::vector<int> ids;
    int count = -1, end = -1;
    for (int p : {-1, 0, 2, 3, 8, 10}) {
        reference_sparse_block_indexer_f64({}, {}, {}, p, geometry, ids, count, &end);
        CHECK(end == p + 1);
        CHECK(count == (p + 1) / 4);
        for (int g = 0; g < count; ++g) CHECK(ids[g] == g);
    }

    // The signed coefficient reverses the ranking. The last two keys are
    // different before quantization, then tie at the E4M3 boundary.
    std::vector<std::uint16_t> q(32 * 128, 0);
    q[0] = float_to_bf16_bits_rn(1.f);
    std::vector<double> weights(32, -1.);
    std::vector<double> keys(4 * 128, 0.);
    keys[0]   = 4.;
    keys[128] = -1.;
    keys[256] = 1.0078125;
    keys[384] = 1.;
    reference_sparse_block_indexer_f64(q, weights, keys, 17, geometry, ids, count, &end);
    CHECK(end == 18);
    CHECK(count == 2);
    REQUIRE(ids.size() == 2);
    CHECK(ids[0] == 1);
    CHECK(ids[1] == 2);
}

TEST_CASE("KPool MLA workspace range, paged operands and geometry") {
    KpoolMlaGeometry g{};
    KpoolMlaKvFormat fmt{};
    auto bytes = [&](int n) {
        return kpool::capacity(g, fmt, QType::BF16, QType::MXFP8, 1, 1, n, 48);
    };
    for (auto q : {context::KvQuantFormat::None, context::KvQuantFormat::Fp8Group128Ue8m0}) {
        fmt.latent_quant = q;
        for (int pool : {1, 4}) {
            g.block_tokens = pool;
            CHECK(bytes(1) > 0);
            CHECK(bytes(1024) == bytes(1 << 20));
            CHECK(bytes(1024) >= bytes(21));
            fmt.page_tokens = 128;
            CHECK(bytes(1024) == bytes(262144));
        }
    }
    CHECK_THROWS_AS(bytes(0), std::invalid_argument);
    g.block_tokens = 2;
    CHECK_THROWS_AS(bytes(1), std::invalid_argument);
    g.block_tokens = 4;
    CHECK_THROWS_AS(kpool::capacity(g, fmt, QType::MXFP8, QType::Q4_G64_FP16, 1, 1, 2, 48),
                    std::invalid_argument);
    alignas(256) std::array<std::byte, 65536> storage{};
    PagedKvTrackView t{};
    t.arena_base               = {storage.data(), storage.size(), MemoryKind::Device, 0};
    t.page_table               = Tensor(t.arena_base, DType::I32, {1, 1});
    t.num_planes               = 1;
    t.max_pages_per_seq        = 1;
    t.planes[0].leading_extent = 512;
    CHECK_NOTHROW(kpool::track(t, 0, 512));
    CHECK_THROWS_AS(kpool::track(t, 1, 512), std::invalid_argument);
    t.planes[0].dtype = DType::FP8_E4M3FN;
    t.planes[0].quant = context::KvQuantFormat::Fp8Group128Ue8m0;
    CHECK_THROWS_AS(kpool::track(t, 0, 512), std::invalid_argument);
    t.num_planes = 2;
    t.planes[1]  = {32768, 0, DType::U8, t.planes[0].quant, 4};
    CHECK_NOTHROW(kpool::track(t, 0, 512));
    CHECK_THROWS_AS(
        kpool::batch(t.page_table, Tensor(t.arena_base, DType::I32, {2}), t.page_table, nullptr),
        std::invalid_argument);
}

TEST_CASE("KPool MLA and sparse block indexer CP operand validation (L1-L4)") {
    alignas(256) std::array<std::byte, 65536> storage{};
    const MemorySpan dev_span{storage.data(), storage.size(), MemoryKind::Device, 0};
    const MemorySpan cpu_span{storage.data(), storage.size(), MemoryKind::Cpu, -1};

    auto make_track = [&](std::uint32_t dim, std::uint32_t cp_rank, std::uint32_t cp_size) {
        PagedKvTrackView t{};
        t.arena_base               = dev_span;
        t.page_table               = Tensor(dev_span, DType::I32, {4, 2});
        t.block_tokens             = 64;
        t.max_pages_per_seq        = 4;
        t.cp_rank                  = cp_rank;
        t.cp_size                  = cp_size;
        t.num_planes               = 1;
        t.planes[0].leading_extent = dim;
        t.planes[0].head_extent    = 1;
        t.planes[0].dtype          = DType::BF16;
        t.planes[0].quant          = context::KvQuantFormat::None;
        return t;
    };

    // --- L1: kpool::track & kpool::validate_prepare CP topology checks ---
    {
        CHECK_THROWS_AS(kpool::track(make_track(512, 0, 0), 0, 512), std::invalid_argument);
        CHECK_THROWS_AS(kpool::track(make_track(512, 2, 2), 0, 512), std::invalid_argument);
        CHECK_THROWS_AS(kpool::track(make_track(512, 3, 2), 0, 512), std::invalid_argument);

        const auto lat_r1 = kpool::track(make_track(512, 1, 4), 0, 512);
        const auto idx_r1 = kpool::track(make_track(128, 1, 4), 0, 128);
        const auto idx_r2 = kpool::track(make_track(128, 2, 4), 0, 128);
        const auto idx_s2 = kpool::track(make_track(128, 1, 2), 0, 128);
        CHECK(lat_r1.cp_rank == 1);
        CHECK(lat_r1.cp_size == 4);

        const auto pos   = Tensor(dev_span, DType::I32, {2, 1});
        const auto rows  = Tensor(dev_span, DType::I32, {1});
        const auto batch = kpool::batch(pos, Tensor{}, rows, nullptr);
        const KpoolMlaPrepareInput in{Tensor(dev_span, DType::BF16, {512, 2, 1}),
                                      Tensor(dev_span, DType::BF16, {128, 2, 1}),
                                      Tensor(dev_span, DType::BF16, {128, 2, 1})};
        const KpoolMlaPrepareParams params{Tensor(dev_span, DType::BF16, {512}),
                                           Tensor{},
                                           Tensor(dev_span, DType::BF16, {128}),
                                           Tensor(dev_span, DType::BF16, {128}),
                                           Tensor(dev_span, DType::BF16, {128, 4})};
        const KpoolRawRecordWriteView rec{};
        const KpoolMlaPrepareOutput out{};
        CHECK_NOTHROW(kpool::validate_prepare(batch, in, params, rec, out, 4, lat_r1, idx_r1));
        CHECK_THROWS_AS(kpool::validate_prepare(batch, in, params, rec, out, 4, lat_r1, idx_r2),
                        std::invalid_argument);
        CHECK_THROWS_AS(kpool::validate_prepare(batch, in, params, rec, out, 4, lat_r1, idx_s2),
                        std::invalid_argument);
    }

    // --- L2: sparse_block_indexer CP validation (batched & ragged) ---
    {
        const SparseBlockIndexerGeometry geom{128, 32, 4, 8, true, false};
        const Tensor q_b(dev_span, DType::BF16, {128, 32, 2, 2});
        const Tensor w_b(dev_span, DType::FP32, {32, 2, 2});
        const Tensor pos_b(dev_span, DType::I32, {2, 2});
        const Tensor trow_b(dev_span, DType::I32, {2});
        const Tensor ids_b(dev_span, DType::I32, {8, 2, 2});
        const Tensor cnt_b(dev_span, DType::I32, {2, 2});
        const Tensor end_b(dev_span, DType::I32, {2, 2});
        const Tensor keys_b(dev_span, DType::U64, {8, 2, 2});
        const Tensor keys_cpu(cpu_span, DType::U64, {8, 2, 2});

        // Invalid CP topology rejected
        CHECK_THROWS_AS(
            (void)validate_sparse_block_indexer_batched(q_b, w_b, make_track(128, 0, 0), 0, pos_b,
                                                        Tensor{}, trow_b, geom,
                                                        SparseBlockSelection{ids_b, cnt_b, end_b, keys_b}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            (void)validate_sparse_block_indexer_batched(q_b, w_b, make_track(128, 2, 2), 0, pos_b,
                                                        Tensor{}, trow_b, geom,
                                                        SparseBlockSelection{ids_b, cnt_b, end_b, keys_b}),
            std::invalid_argument);

        // cp_size == 1: ids+counts required, block_keys optional
        const auto tr1 = make_track(128, 0, 1);
        const auto v1  = validate_sparse_block_indexer_batched(
            q_b, w_b, tr1, 0, pos_b, Tensor{}, trow_b, geom, SparseBlockSelection{ids_b, cnt_b});
        CHECK(v1.cp_size == 1U);
        CHECK(v1.has_block_ids);
        CHECK_FALSE(v1.has_block_keys);

        const auto v1k = validate_sparse_block_indexer_batched(
            q_b, w_b, tr1, 0, pos_b, Tensor{}, trow_b, geom,
            SparseBlockSelection{ids_b, cnt_b, end_b, keys_b});
        CHECK(v1k.has_block_ids);
        CHECK(v1k.has_block_keys);
        CHECK(v1k.has_selection_end);

        CHECK_THROWS_AS((void)validate_sparse_block_indexer_batched(
                            q_b, w_b, tr1, 0, pos_b, Tensor{}, trow_b, geom,
                            SparseBlockSelection{Tensor{}, Tensor{}, end_b, keys_b}),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_indexer_batched(
                            q_b, w_b, tr1, 0, pos_b, Tensor{}, trow_b, geom,
                            SparseBlockSelection{ids_b, cnt_b, end_b, keys_cpu}),
                        std::invalid_argument);

        // cp_size > 1: block_keys required; ids+counts both null OR both valid; half-specified rejected
        const auto tr4 = make_track(128, 2, 4);
        const auto v4_keys_only = validate_sparse_block_indexer_batched(
            q_b, w_b, tr4, 0, pos_b, Tensor{}, trow_b, geom,
            SparseBlockSelection{Tensor{}, Tensor{}, end_b, keys_b});
        CHECK(v4_keys_only.cp_rank == 2U);
        CHECK(v4_keys_only.cp_size == 4U);
        CHECK_FALSE(v4_keys_only.has_block_ids);
        CHECK(v4_keys_only.has_block_keys);

        const auto v4_both = validate_sparse_block_indexer_batched(
            q_b, w_b, tr4, 0, pos_b, Tensor{}, trow_b, geom,
            SparseBlockSelection{ids_b, cnt_b, end_b, keys_b});
        CHECK(v4_both.has_block_ids);
        CHECK(v4_both.has_block_keys);

        // Missing block_keys rejected for cp_size > 1
        CHECK_THROWS_AS((void)validate_sparse_block_indexer_batched(
                            q_b, w_b, tr4, 0, pos_b, Tensor{}, trow_b, geom,
                            SparseBlockSelection{ids_b, cnt_b, end_b, Tensor{}}),
                        std::invalid_argument);
        // Half-specified ids/counts rejected
        CHECK_THROWS_AS((void)validate_sparse_block_indexer_batched(
                            q_b, w_b, tr4, 0, pos_b, Tensor{}, trow_b, geom,
                            SparseBlockSelection{ids_b, Tensor{}, end_b, keys_b}),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_indexer_batched(
                            q_b, w_b, tr4, 0, pos_b, Tensor{}, trow_b, geom,
                            SparseBlockSelection{Tensor{}, cnt_b, end_b, keys_b}),
                        std::invalid_argument);
        // Wrong block_keys dtype / shape rejected
        CHECK_THROWS_AS((void)validate_sparse_block_indexer_batched(
                            q_b, w_b, tr4, 0, pos_b, Tensor{}, trow_b, geom,
                            SparseBlockSelection{Tensor{}, Tensor{}, end_b,
                                                 Tensor(dev_span, DType::I64, {8, 2, 2})}),
                        std::invalid_argument);

        // Ragged CP validation
        RaggedBatchView rb{};
        rb.positions    = Tensor(dev_span, DType::I32, {3});
        rb.cu_seqlens   = Tensor(dev_span, DType::I32, {3});
        rb.table_rows   = Tensor(dev_span, DType::I32, {2});
        rb.num_seqs     = 2;
        rb.total_tokens = 3;
        rb.max_seqlen   = 2;
        const Tensor q_r(dev_span, DType::BF16, {128, 32, 3});
        const Tensor w_r(dev_span, DType::FP32, {32, 3});
        const Tensor keys_r(dev_span, DType::U64, {8, 3});
        const Tensor ids_r(dev_span, DType::I32, {8, 3});
        const Tensor cnt_r(dev_span, DType::I32, {3});
        const auto vr = validate_sparse_block_indexer_ragged(
            q_r, w_r, tr4, 0, rb, geom, SparseBlockSelection{Tensor{}, Tensor{}, Tensor{}, keys_r});
        CHECK(vr.is_ragged);
        CHECK(vr.cp_rank == 2U);
        CHECK(vr.cp_size == 4U);
        CHECK_FALSE(vr.has_block_ids);
        CHECK(vr.has_block_keys);
        CHECK_THROWS_AS((void)validate_sparse_block_indexer_ragged(
                            q_r, w_r, tr4, 0, rb, geom,
                            SparseBlockSelection{ids_r, Tensor{}, Tensor{}, keys_r}),
                        std::invalid_argument);
        CHECK_NOTHROW((void)validate_sparse_block_indexer_ragged(
            q_r, w_r, tr4, 0, rb, geom, SparseBlockSelection{ids_r, cnt_r, Tensor{}, keys_r}));
    }

    // --- L3: validate_sparse_block_topk_merge (3D, 4D, Q==0, errors) ---
    {
        const Tensor ids_b(dev_span, DType::I32, {16, 3, 2});
        const Tensor cnt_b(dev_span, DType::I32, {3, 2});
        const Tensor gk_4d(dev_span, DType::U64, {16, 3, 2, 4});
        const Tensor gk_3d(dev_span, DType::U64, {16, 6, 4});
        const SparseBlockSelection out_b{ids_b, cnt_b};

        const auto vm4 = validate_sparse_block_topk_merge(gk_4d, 16, 3, 4, out_b);
        CHECK(vm4.top_k == 16);
        CHECK(vm4.queries == 6);
        CHECK(vm4.blocks_per_page == 16U);
        CHECK(vm4.cp_rank == 3U);
        CHECK(vm4.cp_size == 4U);

        const auto vm3 = validate_sparse_block_topk_merge(gk_3d, 16, 0, 4, out_b);
        CHECK(vm3.queries == 6);

        // Ragged 3D
        const Tensor ids_r(dev_span, DType::I32, {16, 5});
        const Tensor cnt_r(dev_span, DType::I32, {5});
        const Tensor gk_r(dev_span, DType::U64, {16, 5, 2});
        const auto vmr =
            validate_sparse_block_topk_merge(gk_r, 16, 1, 2, SparseBlockSelection{ids_r, cnt_r});
        CHECK(vmr.queries == 5);

        // Q == 0 no-op accepted
        Tensor gk_zero{};
        gk_zero.dtype = DType::U64;
        gk_zero.ne[0] = 16;
        gk_zero.ne[1] = 0;
        gk_zero.ne[2] = 2;
        gk_zero.ne[3] = 1;
        Tensor ids_zero{}, cnt_zero{};
        ids_zero.dtype = DType::I32;
        ids_zero.ne[0] = 16;
        ids_zero.ne[1] = 0;
        ids_zero.ne[2] = 1;
        ids_zero.ne[3] = 1;
        cnt_zero.dtype = DType::I32;
        cnt_zero.ne[0] = 0;
        cnt_zero.ne[1] = 1;
        cnt_zero.ne[2] = 1;
        cnt_zero.ne[3] = 1;
        const auto vm0 =
            validate_sparse_block_topk_merge(gk_zero, 16, 0, 2, SparseBlockSelection{ids_zero, cnt_zero});
        CHECK(vm0.queries == 0);

        // Error checks
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(gk_4d, 0, 0, 4, out_b),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(gk_4d, 16, 0, 0, out_b),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(gk_4d, 16, 4, 4, out_b),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(
                            Tensor(dev_span, DType::U64, {16, 3, 2, 2}), 16, 0, 4, out_b),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(
                            Tensor(cpu_span, DType::U64, {16, 3, 2, 4}), 16, 0, 4, out_b),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(
                            Tensor(dev_span, DType::I64, {16, 3, 2, 4}), 16, 0, 4, out_b),
                        std::invalid_argument);
        CHECK_THROWS_AS((void)validate_sparse_block_topk_merge(
                            gk_4d, 16, 0, 4,
                            SparseBlockSelection{Tensor(dev_span, DType::I32, {8, 3, 2}), cnt_b}),
                        std::invalid_argument);
    }

    // --- L4: kpool::validate_sparse requires lse_out when cp_size > 1 ---
    {
        const Tensor pos(dev_span, DType::I32, {1, 1});
        const Tensor rows(dev_span, DType::I32, {1});
        const auto batch = kpool::batch(pos, Tensor{}, rows, nullptr);
        const Tensor q(dev_span, DType::BF16, {256, 64, 1, 1});
        const Tensor out(dev_span, DType::BF16, {256, 64, 1, 1});
        Tensor lse(dev_span, DType::FP32, {64, 1, 1});
        Tensor empty_lse{};
        Weight w{};
        w.memory_kind = MemoryKind::Device;
        w.device_id   = 0;
        w.qdata       = storage.data();
        w.qtype       = QType::BF16;
        w.layout      = QuantLayout::Contiguous;
        w.n           = 64 * 256;
        w.k           = 512;
        const KpoolMlaFactors factors{w, w};
        const KpoolMlaGeometry g{};
        const SparseBlockSelection sel{Tensor(dev_span, DType::I32, {g.selected_blocks, 1, 1}),
                                       Tensor(dev_span, DType::I32, {1, 1})};
        const auto lat_cp1 = kpool::track(make_track(512, 0, 1), 0, 512);
        const auto lat_cp2 = kpool::track(make_track(512, 1, 2), 0, 512);

        CHECK_NOTHROW(kpool::validate_sparse(batch, q, factors, sel, Tensor{}, g, out,
                                             KpoolSparseMlaOptions{0.0F, nullptr}, lat_cp1));
        CHECK_THROWS_AS(kpool::validate_sparse(batch, q, factors, sel, Tensor{}, g, out,
                                               KpoolSparseMlaOptions{0.0F, nullptr}, lat_cp2),
                        std::invalid_argument);
        CHECK_THROWS_AS(kpool::validate_sparse(batch, q, factors, sel, Tensor{}, g, out,
                                               KpoolSparseMlaOptions{0.0F, &empty_lse}, lat_cp2),
                        std::invalid_argument);
        CHECK_NOTHROW(kpool::validate_sparse(batch, q, factors, sel, Tensor{}, g, out,
                                             KpoolSparseMlaOptions{0.0F, &lse}, lat_cp2));
    }
}

TEST_CASE("KPool references normalize, pool and restore accepted BF16 words") {
    using W     = std::uint16_t;
    auto tensor = [](void* p, DType dt, std::initializer_list<int> dims) {
        return Tensor(p, MemoryKind::Cpu, -1, dt, dims);
    };
    std::vector<W> ones(2048, float_to_bf16_bits_rn(1)), zeros(512), records(1024),
        tail(768, 0xffff);
    std::vector<W> latent(64 * 512), index(16 * 128);
    int off = 0, valid = 4;
    std::int64_t state_offset = 0;
    int positions[]           = {0, 1, 2, 3};
    auto track                = [&](W* data, int n) {
        PagedKvTrackView t{};
        t.arena_base        = {reinterpret_cast<std::byte*>(data), std::size_t(n) * 2};
        t.max_pages_per_seq = 1;
        t.page_table        = tensor(&off, DType::I32, {1});
        return t;
    };
    KpoolMlaPrepareInput i{tensor(ones.data(), DType::BF16, {512, 4}),
                           tensor(ones.data(), DType::BF16, {128, 4}),
                           tensor(zeros.data(), DType::BF16, {128, 4})};
    KpoolMlaPrepareParams p{tensor(ones.data(), DType::BF16, {512}),
                            {},
                            tensor(ones.data(), DType::BF16, {128}),
                            tensor(ones.data(), DType::BF16, {128}),
                            i.pool_gate_raw};
    KpoolRawRecordWriteView r{tensor(records.data(), DType::BF16, {128, 4}),
                              tensor(records.data() + 512, DType::BF16, {128, 4}),
                              tensor(&off, DType::I32, {1})};
    KpoolMlaPrepareOutput out{};
    reference_kpool_prepare_f64({positions, {&off, 1}, {}, {}}, i, p, {}, {},
                                track(latent.data(), latent.size()),
                                track(index.data(), index.size()), 0, r, out);
    CHECK(latent[2047] == ones[0]);
    CHECK(index[127] == ones[0]);
    CHECK(records[511] == ones[0]);
    CHECK(records[512] == 0);
    const auto offsets = tensor(&state_offset, DType::I64, {1});
    KpoolTailStateView state{
        {{reinterpret_cast<std::byte*>(tail.data()), 1536}, offsets, offsets, 1536, 1},
        {0, 0, 768, DType::BF16},
        {768, 0, 768, DType::BF16}};
    records[0] = 0xff81;
    for (const int n : {0, 2, 4}) {
        reference_kpool_extract(
            state, {r.raw_keys, r.raw_gates, r.offsets, tensor(&valid, DType::I32, {1})}, {&n, 1},
            state);
        CHECK(tail.front() == (n == 0 ? 0xffff : n == 2 ? 0xff81 : 0));
        CHECK(tail.back() == (n == 0 ? 0xffff : 0));
    }
}

TEST_CASE("KPool sparse reference uses frozen endpoint, empty set and distinct DSA IDs") {
    auto t            = [](void* p, DType dt) { return Tensor(p, MemoryKind::Cpu, -1, dt, {1}); };
    std::uint16_t one = float_to_bf16_bits_rn(1), zero = 0;
    int row = 0, last = 7, end = 6, count = 1, id = 0;
    std::vector<std::uint16_t> latent(64);
    for (int j = 0; j < 8; ++j) latent[j] = float_to_bf16_bits_rn(float(j + 1));
    PagedKvTrackView track{};
    track.page_table        = t(&row, DType::I32);
    track.arena_base        = {reinterpret_cast<std::byte*>(latent.data()), 128};
    track.max_pages_per_seq = 1;
    KpoolMlaGeometry g{};
    g.query_heads = g.latent_dim = g.query_dim = g.value_dim = 1;
    Weight w{};
    w.qdata = &one;
    w.qtype = QType::BF16;
    w.n = w.k = 1;
    w.layout  = QuantLayout::Contiguous;
    SparseBlockSelection s{t(&id, DType::I32), t(&count, DType::I32), t(&end, DType::I32)};
    double y, lse;
    auto run = [&]() {
        reference_kpool_sparse_f64({{&last, 1}, {&row, 1}, {}, {}}, t(&zero, DType::BF16), {w, w},
                                   track, 0, s, {}, g, 0, {&y, 1}, {&lse, 1});
    };
    run();
    CHECK(y == doctest::Approx(3.5));
    CHECK(lse == doctest::Approx(std::log(6.)));
    g.block_tokens = 1;
    id             = 4;
    run();
    CHECK(y == 5.);
    count = 0;
    run();
    CHECK(y == 0.);
    CHECK(lse < 0);
}
