#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/views.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/routing_types.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/operands.h"
#include "common/testing/linear/reference.h"

#include <doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;

TEST_CASE("Paired linear validates both lanes and complete output spans before dispatch") {
    std::array<std::uint16_t, 96> storage{};
    auto matrix = [&](int begin, int rows = 4, int tokens = 2) {
        return Tensor(storage.data() + begin, MemoryKind::Device, 0, DType::BF16, {rows, tokens});
    };
    const auto input = matrix(0);
    const auto first = matrix(8);
    const auto second = matrix(16);
    const auto bias = matrix(24, 4, 1);
    const Weight weight{.memory_kind = MemoryKind::Device, .device_id = 0,
                        .payload = storage.data() + 32, .payload_bytes = 32,
                        .qtype = QType::BF16, .qdata = storage.data() + 32,
                        .n = 4, .k = 4, .layout = QuantLayout::Contiguous, .csf = {}};
    auto check = [&](const Tensor& other_input, const Weight& other_weight, const Tensor& output,
                     LinearEpilogue ep0 = {}, LinearEpilogue ep1 = {}) {
        validate_linear_pair_operands(input, other_input, weight, other_weight,
                                      first, output, ep0, ep1, 0);
    };
    // Identical read-only spans and two independent in-place residuals.
    CHECK_NOTHROW(check(input, weight, second, {&bias, &first}, {&bias, &second}));
    for (int start : {0, 4, 8, 12, 31, 40}) {
        CAPTURE(start);
        CHECK_THROWS_AS(check(input, weight, matrix(start)), std::invalid_argument);
    }
    const auto partial = matrix(9);
    const auto other_bias = matrix(14, 4, 1);
    CHECK_THROWS_AS(check(matrix(6), weight, second), std::invalid_argument);
    CHECK_THROWS_AS(check(input, weight, second, {nullptr, &partial}), std::invalid_argument);
    CHECK_THROWS_AS(check(input, weight, second, {nullptr, &second}), std::invalid_argument);
    CHECK_THROWS_AS(check(input, weight, second, {}, {&other_bias, nullptr}), std::invalid_argument);
    CHECK_THROWS_AS(check(matrix(48, 4, 3), weight, matrix(60, 4, 3)), std::invalid_argument);
    auto different = weight;
    different.k = 2;
    CHECK_THROWS_AS(check(matrix(48, 2), different, second), std::invalid_argument);
    different = weight;
    different.n = 8;
    CHECK_THROWS_AS(check(input, different, matrix(48, 8)), std::invalid_argument);
}

TEST_CASE("linear candidate order key packing preserves strict score desc and id asc order") {
    const auto k_pos_hi = pack_candidate_order_key(2.5F, 100);
    const auto k_pos_lo = pack_candidate_order_key(2.5F, 200);
    const auto k_zero   = pack_candidate_order_key(0.0F, 5);
    const auto k_neg_hi = pack_candidate_order_key(-1.25F, 10);
    const auto k_neg_lo = pack_candidate_order_key(-5.0F, 0);

    CHECK(k_pos_hi > k_pos_lo);
    CHECK(k_pos_lo > k_zero);
    CHECK(k_zero > k_neg_hi);
    CHECK(k_neg_hi > k_neg_lo);
    CHECK(unpack_candidate_score(k_neg_hi) == doctest::Approx(-1.25F));
    CHECK(unpack_candidate_id(k_neg_hi) == 10);
    CHECK(unpack_candidate_id(pack_candidate_order_key(1.0F, INT_MAX)) == INT_MAX);
}

TEST_CASE("FP64 reference decodes BF16 with bias/residual, SwiGLU, and Top1WithLse accurately") {
    std::vector<std::uint16_t> w_bf16 = {
        float_to_bf16_bits_rn(1.0F), float_to_bf16_bits_rn(-2.0F),
        float_to_bf16_bits_rn(0.5F), float_to_bf16_bits_rn(4.0F),
        float_to_bf16_bits_rn(-1.5F), float_to_bf16_bits_rn(0.25F),
        float_to_bf16_bits_rn(2.0F), float_to_bf16_bits_rn(-0.5F),
    };
    std::vector<std::uint16_t> x_bf16 = {
        float_to_bf16_bits_rn(2.0F), float_to_bf16_bits_rn(1.0F),
        float_to_bf16_bits_rn(-2.0F), float_to_bf16_bits_rn(0.5F),
        float_to_bf16_bits_rn(0.0F), float_to_bf16_bits_rn(4.0F),
        float_to_bf16_bits_rn(1.0F), float_to_bf16_bits_rn(-1.0F),
    };
    std::vector<std::uint16_t> bias = {
        float_to_bf16_bits_rn(0.5F), float_to_bf16_bits_rn(-0.5F)
    };
    std::vector<std::uint16_t> res = {
        float_to_bf16_bits_rn(10.0F), float_to_bf16_bits_rn(-10.0F),
        float_to_bf16_bits_rn(1.0F), float_to_bf16_bits_rn(2.0F),
    };
    HostWeightView wv{
        .qtype = QType::BF16, .layout = QuantLayout::Contiguous,
        .n = 2, .k = 4, .padded_k = 4, .qdata = w_bf16.data(),
    };
    std::vector<double> out;
    reference_linear_f64(wv, x_bf16.data(), 2, bias.data(), res.data(), {}, out);
    CHECK(out[0] == doctest::Approx(11.5));
    CHECK(out[1] == doctest::Approx(-17.5));

    CandidateSpec spec{.kind = CandidateKind::Top1WithLse, .k = 1, .token_begin = 100, .token_domain = 102};
    std::vector<std::int64_t> keys;
    reference_linear_candidates_f64(wv, x_bf16.data(), 2, bias.data(), spec, nullptr, keys);
    CHECK(unpack_candidate_id(static_cast<std::uint64_t>(keys[0])) == 100);
    CHECK(unpack_candidate_score(static_cast<std::uint64_t>(keys[0])) == doctest::Approx(1.5F));
    const double expected_lse = 1.5 + std::log(1.0 + std::exp(-7.5 - 1.5));
    CHECK(std::bit_cast<double>(keys[1]) == doctest::Approx(expected_lse));

    std::vector<double> swiglu_out;
    reference_linear_swiglu_f64(wv, x_bf16.data(), 2, bias.data(), 1.0F, {}, swiglu_out);
    const double expected_sw = (1.0 / (1.0 + std::exp(-1.0))) * (-1.0);
    CHECK(swiglu_out[0] == doctest::Approx(expected_sw));
}

TEST_CASE("FP64 reference decodes FP4_E2M1_G256 and standard INT8/INT4 formats accurately") {
    {
        const std::array<std::int8_t, 4> codes{2, -3, 4, -5};
        const std::array<float, 1> scales{0.5F};
        HostWeightView wv{.qtype = QType::INT8_ROW_FP32, .layout = QuantLayout::RowScale,
                          .n = 1, .k = 4, .padded_k = 4,
                          .qdata = codes.data(), .scales = scales.data()};
        std::array<double, 4> row{};
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(1.0));
        CHECK(row[1] == doctest::Approx(-1.5));
        CHECK(row[2] == doctest::Approx(2.0));
        CHECK(row[3] == doctest::Approx(-2.5));
    }
    {
        const std::array<std::uint8_t, 2> codes{0xE3U, 0x97U};
        const std::array<float, 1> scales{2.0F};
        HostWeightView wv{.qtype = QType::INT4_ROW_FP32, .layout = QuantLayout::RowScale,
                          .n = 1, .k = 4, .padded_k = 4,
                          .qdata = codes.data(), .scales = scales.data()};
        std::array<double, 4> row{};
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(6.0));
        CHECK(row[1] == doctest::Approx(-4.0));
        CHECK(row[2] == doctest::Approx(14.0));
        CHECK(row[3] == doctest::Approx(-14.0));
    }
    {
        std::vector<std::uint8_t> codes(128, 0x21U);
        const std::array<float, 2> scales{1.0F, 0.25F};
        HostWeightView wv{.qtype = QType::INT4_G128_FP32, .layout = QuantLayout::RowGroupScale,
                          .n = 1, .k = 256, .padded_k = 256,
                          .qdata = codes.data(), .scales = scales.data()};
        std::vector<double> row(256, 0.0);
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(1.0));
        CHECK(row[1] == doctest::Approx(2.0));
        CHECK(row[128] == doctest::Approx(0.25));
        CHECK(row[129] == doctest::Approx(0.50));
    }
    {
        std::vector<std::uint8_t> codes(128, 0xA2U);
        const std::array<float, 1> scales{3.0F};
        HostWeightView wv{.qtype = QType::FP4_E2M1_G256_FP32, .layout = QuantLayout::RowGroupScale,
                          .n = 1, .k = 256, .padded_k = 256,
                          .qdata = codes.data(), .scales = scales.data()};
        std::vector<double> row(256, 0.0);
        decode_weight_row_f64(wv, 0, row.data());
        CHECK(row[0] == doctest::Approx(3.0));
        CHECK(row[1] == doctest::Approx(-3.0));
    }
}

TEST_CASE("SM12x physics cost model distinguishes RTX 5090 vs DGX Spark and uses TailWave Split-K") {
    using namespace ninfer::ops::sm12x;
    constexpr TargetHardwareProfile k5090{
        .sm_count = 170, .l2_bytes = 96ULL << 20, .smem_per_sm_bytes = 99ULL << 10,
        .hbm_bw_gbps = 1674.5, .bf16_tflops = 209.5, .fp8_tflops = 419.0,
        .mxfp8_tflops = 838.0, .fp4_tflops = 1676.0,
    };
    constexpr TargetHardwareProfile kSpark{
        .sm_count = 48, .l2_bytes = 24ULL << 20, .smem_per_sm_bytes = 99ULL << 10,
        .hbm_bw_gbps = 257.42, .bf16_tflops = 125.89, .fp8_tflops = 249.75,
        .mxfp8_tflops = 249.52, .fp4_tflops = 499.02,
    };

    const std::array<KernelDescriptor, 3> pool = {{
        {.id = 1, .name = "gemv", .archetype = KernelArchetype::Gemv,
         .bm = 8, .bn = 1, .bk = 64, .k_warps = 4, .min_blocks_per_sm = 2,
         .max_tokens = 4, .bw_efficiency = 0.88, .mma_efficiency = 0.25, .fixed_us = 0.5},
        {.id = 2, .name = "sliced_16x16", .archetype = KernelArchetype::SlicedKMma,
         .bm = 16, .bn = 16, .bk = 64, .k_warps = 8, .min_blocks_per_sm = 2,
         .bw_efficiency = 0.84, .mma_efficiency = 0.55, .fixed_us = 1.0},
        {.id = 3, .name = "tma_128x128", .archetype = KernelArchetype::TmaMma,
         .split_k_cap = SplitKCapability::Both,
         .bm = 128, .bn = 128, .bk = 64, .min_blocks_per_sm = 1,
         .bw_efficiency = 0.85, .mma_efficiency = 0.82, .fixed_us = 1.5},
    }};

    const auto r_t1 = select_best_generic_kernel(k5090, pool,
        {.qtype = QType::BF16, .m = 4096, .n = 1, .k = 4096});
    CHECK(r_t1.found);
    CHECK(r_t1.kernel_id == 1);

    const auto r_t1024 = select_best_generic_kernel(k5090, pool,
        {.qtype = QType::BF16, .m = 4096, .n = 1024, .k = 4096});
    CHECK(r_t1024.found);
    CHECK(r_t1024.kernel_id == 3);

    const auto tw = compute_tail_wave_plan(192, 170, 64, 8);
    CHECK(tw.mode == SplitKMode::TailWave);
    CHECK(tw.full_tiles == 170);
    CHECK(tw.tail_tiles == 22);
    CHECK(tw.split_ctas == 170);

    const auto rast_5090  = choose_raster_plan(k5090, pool[2], {.qtype = QType::BF16, .m = 14336, .n = 1024, .k = 5120});
    const auto rast_spark = choose_raster_plan(kSpark, pool[2], {.qtype = QType::BF16, .m = 14336, .n = 1024, .k = 5120});
    CHECK(rast_spark.group_size <= rast_5090.group_size);
}

TEST_CASE("views.h PagedKvTrackView circular window & StateImageBatchView invariants") {
    PagedKvTrackView full{};
    full.sliding_window_blocks = 0;
    CHECK(full.logical_to_slot_page(0) == 0);
    CHECK(full.logical_to_slot_page(17) == 17);

    PagedKvTrackView swa{};
    swa.sliding_window_blocks = 8;
    CHECK(swa.logical_to_slot_page(0) == 0);
    CHECK(swa.logical_to_slot_page(7) == 7);
    CHECK(swa.logical_to_slot_page(8) == 0);
    CHECK(swa.logical_to_slot_page(19) == 3);
}

TEST_CASE("SM12x CostModel v2: 3-Roofline, Resident-Wave tail, L2 Split-K, RowFast, TMA M-OOB, fused_quantize") {
    using namespace ninfer::ops::sm12x;
    constexpr TargetHardwareProfile k5090{
        .sm_count = 170, .l2_bytes = 96ULL << 20, .smem_per_sm_bytes = 99ULL << 10,
        .hbm_bw_gbps = 1674.5, .l2_bw_gbps = 6500.0, .bw_sat_fraction = 0.38,
        .bf16_tflops = 209.5, .fp8_tflops = 838.0, .mxfp8_tflops = 838.0, .fp4_tflops = 1676.0,
        .launch_overhead_us = 1.5, .quant_bw_efficiency = 0.78, .reduce_bw_efficiency = 0.82,
    };

    // 1. Short-K output-write-dominated raster selects RowFast
    KernelDescriptor tma_bf16{
        .id = 10, .name = "tma_128x128", .archetype = KernelArchetype::TmaMma,
        .act_path = ActivationPath::A16, .split_k_cap = SplitKCapability::Both,
        .bm = 128, .bn = 128, .bk = 64, .min_blocks_per_sm = 1,
        .bw_efficiency = 0.90, .mma_efficiency = 0.85, .fixed_us = 1.0, .warps_per_cta = 8,
    };
    const auto rast_shortk = choose_raster_plan(
        k5090, tma_bf16, {.qtype = QType::BF16, .m = 10240, .n = 2048, .k = 320});
    CHECK(rast_shortk.order == RasterOrder::RowFast);

    // 2. L2-resident Split-K triggers deep/non-power-of-2 splits on narrow-N router (256x5120)
    KernelDescriptor bf16_sk{
        .id = 11, .name = "tma_64x32", .archetype = KernelArchetype::TmaMma,
        .act_path = ActivationPath::A16, .split_k_cap = SplitKCapability::Uniform,
        .bm = 64, .bn = 32, .bk = 64, .min_blocks_per_sm = 2,
        .bw_efficiency = 0.90, .mma_efficiency = 0.82, .fixed_us = 1.0, .warps_per_cta = 4,
    };
    const auto ev_router = evaluate_kernel_cost(
        k5090, bf16_sk, {.qtype = QType::BF16, .m = 256, .n = 32, .k = 5120});
    CHECK(ev_router.eligible);
    CHECK(ev_router.split_k.mode == SplitKMode::Uniform);
    CHECK(ev_router.split_k.splits >= 8);

    // 3. Resident-Wave memory integral penalizes 4-CTA tail wave (344 = 2*170+4) vs 340
    const auto wf_full = detail::compute_resident_wave_factors(k5090, tma_bf16, SplitKPlan{}, detail::SplitKOverhead{}, 1, 340);
    const auto wf_tail = detail::compute_resident_wave_factors(k5090, tma_bf16, SplitKPlan{}, detail::SplitKOverhead{}, 1, 344);
    CHECK(wf_tail.mem_wave_factor > wf_full.mem_wave_factor + 0.05);
    CHECK(wf_tail.comp_wave_factor > wf_full.comp_wave_factor + 0.40);

    // 4. 3rd Roofline cta_lat_ns_per_k raises predicted latency when serial K-loop dominates
    KernelDescriptor lat_zero = tma_bf16;
    lat_zero.split_k_cap = SplitKCapability::None;
    KernelDescriptor lat_high = lat_zero;
    lat_high.cta_lat_ns_per_k = 60.0; // 60 ns/K * 1024 = 61.44 us/wave (> ~30 us mem/comp)
    const ProblemDesc full_wave_k{.qtype = QType::BF16, .m = 170 * 128, .n = 128, .k = 1024};
    CHECK(evaluate_kernel_cost(k5090, lat_high, full_wave_k).est_us >
          evaluate_kernel_cost(k5090, lat_zero, full_wave_k).est_us + 20.0);

    // 5. TMA non-divisible M OOB penalty (bm=192 on m=16384 vs bm=128 on m=16384)
    KernelDescriptor tma_192 = lat_zero;
    tma_192.bm = 192;
    const ProblemDesc m16k{.qtype = QType::BF16, .m = 16384, .n = 512, .k = 1536};
    CHECK(evaluate_kernel_cost(k5090, tma_192, m16k).est_us >
          evaluate_kernel_cost(k5090, lat_zero, m16k).est_us);

    // 6. fused_quantize skips external quantize launch cost
    KernelDescriptor fp8_sep{
        .id = 20, .name = "fp8_sep", .archetype = KernelArchetype::TmaMma,
        .act_path = ActivationPath::A8, .bm = 64, .bn = 32, .bk = 128,
        .min_blocks_per_sm = 2, .bw_efficiency = 0.90, .mma_efficiency = 0.75,
        .fixed_us = 1.0, .fused_quantize = false,
    };
    KernelDescriptor fp8_fused = fp8_sep;
    fp8_fused.id = 21;
    fp8_fused.fused_quantize = true;
    const ProblemDesc fp8_p{.qtype = QType::FP8_E4M3FN_ROW_BF16, .m = 4096, .n = 16, .k = 4096,
                            .policy = ActivationPolicy::AllowA8, .prequantized = false};
    CHECK(evaluate_kernel_cost(k5090, fp8_fused, fp8_p).est_us + k5090.launch_overhead_us * 0.9 <
          evaluate_kernel_cost(k5090, fp8_sep, fp8_p).est_us);
}
