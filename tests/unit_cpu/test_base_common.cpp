#include "ninfer/core/device.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"
#include "common/testing/base/reference.h"
#include "bench_audit.h"

#include <doctest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

TEST_CASE("Wave 1A FP64 reference math matches analytic values") {
    const std::vector<std::uint16_t> x = {
        float_to_bf16_bits_rn(3.0F),
        float_to_bf16_bits_rn(4.0F),
    };
    const std::vector<double> w = {1.0, 2.0};
    std::vector<double> out, inv;
    reference_rmsnorm_f64(x, w, 2, 1, 0.0F, false, {}, {}, false, NormGateKind::SiLU, out, nullptr,
                          &inv);
    // rms = sqrt((9+16)/2) = sqrt(12.5)
    const double expected_inv = 1.0 / std::sqrt(12.5);
    CHECK(inv[0] == doctest::Approx(expected_inv));
    CHECK(out[0] == doctest::Approx(3.0 * expected_inv * 1.0));
    CHECK(out[1] == doctest::Approx(4.0 * expected_inv * 2.0));

    std::vector<double> l2;
    reference_l2norm_f64(x, 2, 1, 0.0F, l2);
    CHECK(l2[0] == doctest::Approx(0.6));
    CHECK(l2[1] == doctest::Approx(0.8));
}


TEST_CASE("Wave 1B/1C pure-CPU contracts: views, rope, kv_cache, reduction, sampling, sequence") {
    // 1. PagedKvTrackView SWA circular slot mapping
    PagedKvTrackView tr{};
    tr.sliding_window_blocks = 0;
    CHECK(tr.logical_to_slot_page(17) == 17);
    tr.sliding_window_blocks = 4;
    CHECK(tr.logical_to_slot_page(17) == 1);

    // 2. Unified candidate order key: descending score, ascending ID, signed-zero canonicalization, NaN -> 0
    const auto k_pos_zero = pack_candidate_order_key(0.0F, 5);
    const auto k_neg_zero = pack_candidate_order_key(-0.0F, 5);
    CHECK(k_pos_zero == k_neg_zero);
    CHECK(pack_candidate_order_key(NAN, 3) == 0ULL);
    CHECK(pack_candidate_order_key(1.0F, INT_MAX) == 0ULL);
    CHECK(pack_candidate_order_key(2.5F, 10) > pack_candidate_order_key(2.5F, 11));
    CHECK(pack_candidate_order_key(2.5F, 99) > pack_candidate_order_key(-1.0F, 0));
    CHECK(unpack_candidate_id(pack_candidate_order_key(-3.25F, 12345)) == 12345);
    CHECK(unpack_candidate_score(pack_candidate_order_key(-3.25F, 12345)) == doctest::Approx(-3.25F));

    // 3. Pure-CPU header structs and defaults
    RopeSpec rspec{};
    CHECK(rspec.layout == RopeLayout::SplitHalf);
    CHECK(rspec.attention_scale == doctest::Approx(1.0F));
    ShardedGrammarMaskTable mask{};
    CHECK(mask.vocab_origin == 0);
    CHECK(mask.empty());
    SamplingRowDesc row_desc{};
    CHECK(sizeof(row_desc) == 96);
    LookaheadDeviceControl ctrl{};
    CHECK(sizeof(ctrl) == 16);
}

TEST_CASE("Benchmark harness protocol invariants, flush planning, and live-BW advisory check") {
    using namespace ninfer::ops::bench;

    // 1. Hard invariant #1: unindexed ColdPerCall forbids calls_per_sample > 1.
    CHECK_NOTHROW(validate_unindexed_measure_config(MeasureConfig{
        .cache = CacheProtocol::ColdPerCall, .timing = TimingMode::GraphBody, .calls_per_sample = 1}));
    CHECK_THROWS_AS(validate_unindexed_measure_config(MeasureConfig{
                        .cache = CacheProtocol::ColdPerCall,
                        .timing = TimingMode::GraphBody,
                        .calls_per_sample = 16}),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate_unindexed_measure_config(MeasureConfig{
                        .cache = CacheProtocol::WarmUpperBound,
                        .timing = TimingMode::Eager,
                        .calls_per_sample = 4}),
                    std::invalid_argument);
    CHECK_NOTHROW(validate_unindexed_measure_config(MeasureConfig{
        .cache = CacheProtocol::WarmUpperBound, .timing = TimingMode::GraphBody, .calls_per_sample = 16}));
    CHECK(std::string(warm_marker(CacheProtocol::ColdPerCall)).empty());
    CHECK(std::string(warm_marker(CacheProtocol::WarmUpperBound)) == "[WARM_CACHE_ONLY]");

    // 2. Hard invariant #2: cold flush storage cannot silently no-op on null or tiny buffers.
    const int dummy = 0;
    CHECK_THROWS_AS(validate_cold_flush_storage(nullptr, 256ULL << 20, 4096), std::invalid_argument);
    CHECK_THROWS_AS(validate_cold_flush_storage(&dummy, 1024, 4096), std::invalid_argument);
    CHECK_NOTHROW(validate_cold_flush_storage(&dummy, 65536, 4096));

    // 3. Auto flush sizing adapts to device L2 while permitting explicit VRAM-tight overrides.
    const auto spark_plan = plan_l2_flush(24ULL << 20, 0);
    CHECK(spark_plan.flush_bytes == (256ULL << 20));
    CHECK_FALSE(spark_plan.under_recommended);

    const auto rtx5090_plan = plan_l2_flush(96ULL << 20, 0);
    CHECK(rtx5090_plan.flush_bytes == (288ULL << 20));
    CHECK(rtx5090_plan.l2_multiplier == doctest::Approx(3.0));
    CHECK_FALSE(rtx5090_plan.under_recommended);

    const auto tight_override = plan_l2_flush(96ULL << 20, 128ULL << 20);
    CHECK(tight_override.flush_bytes == (128ULL << 20));
    CHECK(tight_override.under_recommended);

    // 4. Live-BW advisory check tracks overclocking and avoids false positives on intra-call reuse.
    HardwareRoofline oc_gpu{};
    oc_gpu.dram_spec_gbs      = 1792.0;
    oc_gpu.sustained_read_gbs = 1550.0;
    oc_gpu.live_read_gbs      = 1900.0; // Overclocked beyond static table
    const auto oc_ok = evaluate_roofline_check(
        oc_gpu, TimingStats{.median_us = 100.0, .min_us = 99.0, .p95_us = 101.0},
        WorkloadModel::total_io(185e6), CacheProtocol::ColdPerCall);
    CHECK_FALSE(oc_ok.flag_over_live_bw);

    HardwareRoofline spark{};
    spark.l2_bytes           = 24ULL << 20;
    spark.dram_spec_gbs      = 273.0;
    spark.sustained_read_gbs = 251.4;
    spark.live_read_gbs      = 252.0;
    // Unphysical 600 GB/s (>2.05x ref_bw even within 2*L2) on 273 GB/s chip -> flagged
    const auto contaminated = evaluate_roofline_check(
        spark, TimingStats{.median_us = 10.0, .min_us = 9.9, .p95_us = 10.2},
        WorkloadModel::total_io(6.0e6), CacheProtocol::ColdPerCall);
    CHECK(contaminated.flag_over_live_bw);

    // Genuine write-back L2 absorption on a single cold call (e.g. 64 MiB total on 96 MiB L2 at
    // 1.48x DRAM BW) -> NOT flagged; whereas >2x L2 working set at 1.30x DRAM BW -> flagged
    HardwareRoofline gpu96{};
    gpu96.l2_bytes           = 96ULL << 20;
    gpu96.dram_spec_gbs      = 1792.0;
    gpu96.sustained_read_gbs = 1785.0;
    gpu96.live_read_gbs      = 1500.0;
    const auto wb_absorb = evaluate_roofline_check(
        gpu96, TimingStats{.median_us = 25.5, .min_us = 25.0, .p95_us = 26.0},
        WorkloadModel::total_io(67.8e6), CacheProtocol::ColdPerCall);
    CHECK_FALSE(wb_absorb.flag_over_live_bw);
    const auto large_over = evaluate_roofline_check(
        gpu96, TimingStats{.median_us = 100.0, .min_us = 99.0, .p95_us = 101.0},
        WorkloadModel::total_io(240.0e6), CacheProtocol::ColdPerCall);
    CHECK(large_over.flag_over_live_bw);

    // Same numbers with expected intra-call reuse or WarmUpperBound -> not flagged
    const auto intra_reuse = evaluate_roofline_check(
        spark, TimingStats{.median_us = 10.0, .min_us = 9.9, .p95_us = 10.2},
        WorkloadModel::total_io(6.0e6, 0.0, 0.0, /*intra_call_reuse=*/true),
        CacheProtocol::ColdPerCall);
    CHECK_FALSE(intra_reuse.flag_over_live_bw);

    const auto warm_probe = evaluate_roofline_check(
        spark, TimingStats{.median_us = 10.0, .min_us = 9.9, .p95_us = 10.2},
        WorkloadModel::total_io(6.0e6), CacheProtocol::WarmUpperBound);
    CHECK_FALSE(warm_probe.flag_over_live_bw);

    // Tiny launch-dominated workload (<2 us physical floor) -> not flagged
    const auto tiny_op = evaluate_roofline_check(
        spark, TimingStats{.median_us = 0.5, .min_us = 0.48, .p95_us = 0.55},
        WorkloadModel::total_io(200e3), CacheProtocol::ColdPerCall);
    CHECK_FALSE(tiny_op.flag_over_live_bw);
}

TEST_CASE("Embedding and paired RMSNorm concatenate local lookup and hidden columns") {
    constexpr int d = 5, v = 3, m = 6;
    std::int32_t ids[m] = {2, 1, -1, v, 0, 2}, pos[m] = {7, 0, 1, 2, 3, 1};
    std::vector<std::uint16_t> table(d * v), hidden(d * m), ew(d), dst(2 * d * m);
    std::vector<float> hw(d);
    std::vector<double> we(d), wh(d);
    for (int i = 0; i < d * v; ++i) table[i] = float_to_bf16_bits_rn((i - 4) * 0.25F);
    for (int i = 0; i < d * m; ++i) hidden[i] = float_to_bf16_bits_rn((i - 7) * 0.125F);
    for (int i = 0; i < d; ++i) {
        ew[i] = float_to_bf16_bits_rn((i - 1) * 0.375F);
        we[i] = bf16_bits_to_float(ew[i]);
        wh[i] = hw[i] = i * 0.375F - 0.75F;
    }
    Weight w{};
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata  = table.data();
    w.k      = d;
    w.n      = v;
    Tensor out(dst.data(), MemoryKind::Cpu, -1, DType::BF16, {2 * d, m});
    for (bool offset : {false, true}) {
        embedding_paired_rmsnorm_concat({ids, MemoryKind::Cpu, -1, DType::I32, {m}}, w,
                                        {hidden.data(), MemoryKind::Cpu, -1, DType::BF16, {d, m}},
                                        {ew.data(), MemoryKind::Cpu, -1, DType::BF16, {d}},
                                        {hw.data(), MemoryKind::Cpu, -1, DType::FP32, {d}},
                                        {pos, MemoryKind::Cpu, -1, DType::I32, {m}}, 1e-6F, out, {},
                                        offset);
        std::vector<double> emb_ref, hid_ref, expected;
        reference_rmsnorm_f64(table, we, d, v, 1e-6F, offset, {}, {}, false, NormGateKind::SiLU,
                              emb_ref);
        reference_rmsnorm_f64(hidden, wh, d, m, 1e-6F, offset, {}, {}, false, NormGateKind::SiLU,
                              hid_ref);
        for (int col = 0; col < m; ++col) {
            for (int i = 0; i < d; ++i) {
                const int row = ids[col];
                expected.push_back(pos[col] && row >= 0 && row < v ? emb_ref[row * d + i] : 0.0);
            }
            expected.insert(expected.end(), hid_ref.begin() + col * d,
                            hid_ref.begin() + (col + 1) * d);
        }
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(bf16_bits_to_float(dst[i]) == doctest::Approx(expected[i]).epsilon(0.004));
        }
    }
}
