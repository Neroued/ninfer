#include "common/linear/cost_capi.h"
#include "shared/sm12x/linear/core/tier2_override.h"
#include "shared/sm12x/linear/core/registry.h"

#include <doctest.h>
#include <bit>
#include <cstdio>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::sm12x;
using namespace ninfer::ops::sm12x::v2;

TEST_CASE("Weight-dominated knees, saturation interpolation and two-pass auxiliary traffic") {
    CHECK(knee(134.5, 1000, 2) == 134.5);
    CHECK(knee(468.5, 1000, 2) == 468.5);
    CHECK(knee(538, 1000, 1) == 269);
    CHECK(knee(930, 1000, 1) == 465);
    CHECK(knee(2 * 302 / (9. / 16), 1000, 9. / 16) == 302);
    CHECK(knee(1856, 1000, 9. / 16) == 522);
    ChipHardwareProfile h{.sm_count           = 8,
                          .launch_overhead_us = .5,
                          .bw_sat_curve       = {{{.25, .5}, {1., 1.}}},
                          .bw_sat_points      = 2};
    CHECK(eval_bw_sat(h, .625) == .75);
    const AuxKernelCostModel a{.5, 1000, 8192, .5};
    CHECK(eval_aux_cost(h, a, 1e6, 2, 8192) == 3.);
    CHECK(eval_aux_cost(h, a, 1e6, 2, 8193) == 5.);
    h.l2_bytes = 10'000'000;
    const AuxKernelCostModel blended{.5, 1000, 8192, .5, 2000};
    CHECK(eval_aux_l2_blended(h, blended, 0) == .5);
    CHECK(eval_aux_l2_blended(h, blended, 1e6) == 1.);
    CHECK(eval_aux_l2_blended(h, blended, 6.75e6) == 5.);
    CHECK(eval_aux_l2_blended(h, blended, 9e6, 8193) == 18.5);
    CHECK(eval_aux_l2_blended(h, a, 1e6) == 1.5);
}

TEST_CASE("Explicit streams, cycle and FLOP units and independent unpack throughput") {
    ChipHardwareProfile h{.sm_count          = 1,
                          .l2_bytes          = 1 << 18,
                          .hbm_bw_gbps       = 1000,
                          .hbm_write_bw_gbps = 800,
                          .l2_bw_gbps        = 8000,
                          .bf16_tflops       = 1,
                          .sm_clock_ghz      = 2};
    LinearProblemDesc p{.m = 128, .n = 128, .k = 1024, .has_bias = 1, .has_residual = 1};
    KernelMeta d{.prototype = CostPrototype::Memory, .bm = 128, .bn = 128};
    KernelCalibV2 c{.bw_eff = 1, .comp_eff = 1, .deq_eff = 1, .cta_cycles_per_k = 4};
    const auto x = evaluate(h, p, d, c, {});
    CHECK(x.read_bytes == 2. * (128 * 1024 * 2 + 128 + 128 * 128));
    CHECK(x.write_bytes == 2. * 128 * 128);
    CHECK(x.memory_us == doctest::Approx((x.read_bytes + 1.25 * x.write_bytes) / 1e6));
    CHECK(x.serial_us == doctest::Approx(2.048));
    p.qtype = QType::Q4_G64_FP16;
    PathMeasurements path{.deq_telements_per_s = .001};
    const auto simt = evaluate(h, p, d, c, {}, path);
    CHECK(simt.mma_us == 0.);
    CHECK(simt.deq_us > 0.);
    CHECK(simt.body_us >= simt.deq_us);
    d.prototype      = CostPrototype::Compute;
    const auto large = evaluate(h, p, d, c, {}, path);
    CHECK(large.mma_us == doctest::Approx(2. * 128 * 128 * 1024 / 1e6));
    CHECK(large.serial_us == doctest::Approx(2.048));
    CHECK(large.body_us > large.deq_us);
    CHECK(large.body_us < large.deq_us + large.mma_us);
    d.bn             = 16;
    const auto small = evaluate(h, p, d, c, {}, path);
    CHECK(small.deq_us == doctest::Approx(8 * large.deq_us));
    CHECK(small.mma_us == doctest::Approx(large.mma_us));
    c.occ_overlap_alpha = 1;
    CHECK(evaluate(h, p, d, c, {}, path).body_us == small.body_us);
    d.real_occ            = 2;
    c.deq_eff             = .5;
    const auto multi      = evaluate(h, p, d, c, {}, path);
    c.occ_overlap_alpha   = .8;
    const auto discounted = evaluate(h, p, d, c, {}, path);
    CHECK(discounted.body_us < multi.body_us);
    CHECK(discounted.memory_us == multi.memory_us);

    // With one tile, a persistent CTA has no previous wave to overlap.
    // Predicated TMA elements consume issue slots but no DRAM bytes.
    h.sm_count        = 48;
    h.l2_bytes        = 24 << 20;
    p                 = {.m = 128, .n = 1, .k = 4096};
    d.prototype       = CostPrototype::TmaCompute;
    const auto narrow = evaluate(h, p, d, c, {});
    d.prototype       = CostPrototype::PersistentCompute;
    CHECK(evaluate(h, p, d, c, {}).body_us == narrow.body_us);
    d.bn              = 128;
    const auto padded = evaluate(h, p, d, c, {});
    CHECK(padded.memory_us == narrow.memory_us);
    CHECK(padded.serial_us > narrow.serial_us);
    h.l2_bytes = 1 << 18;
    CHECK(padded.memory_us < evaluate(h, p, d, c, {}).memory_us);
    p = {.m = 128 * 97, .n = 128, .k = 1024};
    const auto persistent = evaluate(h, p, d, c, {});
    d.prototype = CostPrototype::TmaCompute;
    CHECK(persistent.body_us == evaluate(h, p, d, c, {}).body_us);

    // A short body cannot hide more than one body duration even with
    // independent quantize and reduce stages on either side.
    h.sm_count = 1;
    h.fp8_tflops = 100.;
    d.act_path = ActivationPath::A8;
    d.real_occ = 1;
    c.cta_cycles_per_k = 0.;
    p = {.qtype = QType::FP8_E4M3FN_ROW_BF16, .m = 128, .n = 16, .k = 512};
    const PathMeasurements aux{.quantize = {10., 1000.}, .uniform_reduce = {10., 1000.}};
    const Plan split{{SplitKMode::Uniform, 2}};
    h.pdl_overlap_frac = 0.;
    const auto sequential = evaluate(h, p, d, c, split, aux);
    h.pdl_overlap_frac = .8;
    const auto overlapped = evaluate(h, p, d, c, split, aux);
    CHECK(sequential.total_us - overlapped.total_us == doctest::Approx(.8 * sequential.body_us));
    for (auto type : {QType::FP8_E4M3FN_BLOCK128X128_FP32, QType::FP8_E4M3FN_BLOCK128X128_BF16}) {
        p.qtype = type;
        h.pdl_overlap_frac = .8;
        const auto with_pdl = evaluate(h, p, d, c, split, aux);
        h.pdl_overlap_frac = 0.;
        const auto without_pdl = evaluate(h, p, d, c, split, aux);
        CHECK(without_pdl.total_us - with_pdl.total_us ==
              doctest::Approx(.8 * without_pdl.body_us));
    }

}

TEST_CASE("Tail wave uses longest actual K slice and conserves scheduled work") {
    // Both problems leave a partial wave after filling 48 dual-resident SMs.
    const ChipHardwareProfile dual{.sm_count = 48};
    const KernelMeta reg_b{.id = 1064, .prototype = CostPrototype::TmaCompute,
                           .bm = 128, .bn = 128, .bk = 64,
                           .split_k_cap = SplitKCapability::Both, .real_occ = 2};
    for (const auto& problem : {LinearProblemDesc{.m = 4096, .n = 512, .k = 8192},
                                LinearProblemDesc{.m = 2304, .n = 1024, .k = 4096}}) {
        int tails = 0;
        enumerate(dual, problem, reg_b, [&](const Plan& plan) {
            if (plan.split.mode != SplitKMode::TailWave) return;
            ++tails;
            CHECK(plan.split.split_ctas == 96);
            CHECK(schedule(problem, reg_b, plan.split).grid_ctas == 192);
            CHECK(plan.workspace_bytes == (6U << 20));
        });
        CHECK(tails == 1);
    }
    CHECK(compute_tail_wave_plan(3 * 96 + 48, 96, 8).split_ctas == 96);
    CHECK(compute_tail_wave_plan(3 * 96 + 49, 96, 8).mode == SplitKMode::None);
    CHECK(compute_tail_wave_plan(4 * 96 + 1, 96, 8).mode == SplitKMode::None);
    CHECK(compute_tail_wave_plan(96 + 32, 96, 7).mode == SplitKMode::None);
    const auto s = make_runtime_schedule(11 * 64, 64, 17 * 64, 64, 64, 64, {},
                                         {SplitKMode::TailWave, 1, 8, 3, 8});
    std::vector<Wave> waves;
    for_each_wave(s, 8, [&](Wave w) { waves.push_back(w); });
    REQUIRE(waves.size() == 2);
    CHECK(waves[0].longest_k_tiles == 17);
    CHECK(waves[1].longest_k_tiles == 9);
    CHECK(waves[1].work_tiles == 51);
    const ChipHardwareProfile h{.sm_count = 8, .bf16_tflops = 1, .sm_clock_ghz = 2};
    const LinearProblemDesc p{.m = 704, .n = 64, .k = 17 * 64};
    const KernelCalibV2 c{.comp_eff = 1};
    const auto split = evaluate(h, p, {}, c, {{SplitKMode::TailWave, 1, 8, 3, 8}});
    // The split CTAs fill the last wave. Charge the actual tail work
    // and the pipeline fill of the longest nine-step slice.
    const double tail_work = 3. * 17 * 1.06 * (1. + 1. / 9.);
    CHECK(split.mma_us == doctest::Approx(2. * 64 * 64 * 64 * (8 * 17 + tail_work) / 1e6));
    CHECK(split_k_partial_bytes(s, 704, 64, 64, 64) == 8 * 64 * 64 * 4);
    const auto u =
        make_runtime_schedule(3 * 64, 64, 17 * 64, 64, 64, 64, {}, {SplitKMode::Uniform, 4});
    double total = 0;
    for_each_wave(u, 8, [&](Wave w) { total += w.repeats * w.work_tiles; });
    CHECK(total == 51);
}

TEST_CASE("Routing chooses one legal raster, while sweep retains all distinct orientations") {
    ChipHardwareProfile hw{.sm_count = 48, .l2_bytes = 24ULL << 20};
    LinearProblemDesc p{.m = 4096, .n = 512, .k = 4096};
    KernelMeta d{
        .prototype = CostPrototype::TmaCompute, .bm = 128, .bn = 128, .supports_dynamic_raster = 1};
    auto check = [&](RasterOrder expected) {
        std::vector<Plan> selected, oracle;
        enumerate(hw, p, d, [&](auto plan) { selected.push_back(plan); }, false);
        enumerate(hw, p, d, [&](auto plan) { oracle.push_back(plan); });
        REQUIRE(selected.size() == 1);
        const auto choice = selected.front().raster;
        CHECK(choice.order == expected);
        CHECK(std::count_if(oracle.begin(), oracle.end(), [&](auto plan) {
                  return plan.raster.order == choice.order &&
                         plan.raster.group_size == choice.group_size;
              }) == 1);
    };
    check(RasterOrder::TokenFast);
    std::swap(p.m, p.n);
    check(RasterOrder::GroupedTokens);
    hw.l2_bytes = 96ULL << 20;
    p.m         = 16384;
    p.n         = 512;
    check(RasterOrder::TokenFast);
    p.n = 1;
    check(RasterOrder::RowFast);
}

TEST_CASE("Resident block scales and streamed token bands change the price of repeated reads") {
    ChipHardwareProfile hw{.sm_count = 48, .l2_bytes = 24ULL << 20, .sm_clock_ghz = 2.5};
    LinearProblemDesc p{.qtype = QType::FP8_E4M3FN_BLOCK128X128_FP32,
                        .m = 288, .n = 4096, .k = 4096};
    KernelMeta d{.prototype = CostPrototype::Compute, .bm = 64, .bn = 64, .bk = 128,
                 .real_occ = 2, .fixed_group_rows = 8};
    const auto narrow = evaluate(hw, p, d, {}, {});
    d.bm = 96;
    d.real_occ = 1;
    d.fixed_group_rows = 2;
    const auto wide = evaluate(hw, p, d, {}, {});
    CHECK(narrow.read_bytes < wide.read_bytes);
    p.qtype = QType::FP8_E4M3FN_BLOCK128X128_BF16;
    CHECK(evaluate(hw, p, d, {}, {}).read_bytes == wide.read_bytes);

    d = {.prototype = CostPrototype::TmaCompute, .act_path = ActivationPath::A8,
         .bm = 128, .bn = 192, .bk = 128, .supports_dynamic_raster = 1};
    p = {.qtype = QType::FP8_E4M3FN_ROW_BF16, .m = 9856, .n = 8192, .k = 2048,
         .policy = ActivationPolicy::AllowA8, .split_bm_gcd = 128,
         .kind = ProjectionKind::Split};
    const Plan chosen{.raster = choose_raster(hw, p, d)};
    for (auto order : {RasterOrder::TokenFast, RasterOrder::RowFast}) {
        const Plan plain{.raster = {order, 1}};
        CHECK(evaluate(hw, p, d, {}, chosen).read_bytes <= evaluate(hw, p, d, {}, plain).read_bytes);
    }
}

TEST_CASE("Four resident waves bound workspace and split binding is a geometry contract") {
    ChipHardwareProfile h{.sm_count = 16};
    LinearProblemDesc p{.m = 256, .n = 64, .k = 4096};
    KernelMeta d{.split_row_granularity = 128,
                 .split_k_cap           = SplitKCapability::Both,
                 .epilogue_mask         = EpilogueMask::Pure | EpilogueMask::SingleSegSplit};
    CHECK(capacity(h, p, d, 1, 64) == 16 * 256 * 64 * 4);
    p.kind = ProjectionKind::Split;
    for (const int g : {0, 7, 32, 64, 128, 256}) {
        p.split_bm_gcd = g;
        CHECK(can_run(h, p, d) == (g >= 128));
    }
    p.has_residual = 1;
    CHECK_FALSE(can_run(h, p, d));
    p.has_residual   = 0;
    p.has_bf16_input = 0;
    CHECK_FALSE(can_run(h, p, d));
    p.policy              = ActivationPolicy::AllowA8;
    p.prequantized        = 1;
    d.act_path            = ActivationPath::A8;
    d.scale_layout        = ScaleLayout::RowMajor;
    p.packet_scale_layout = ScaleLayout::Tiled128;
    CHECK_FALSE(can_run(h, p, d));
    p.packet_scale_layout = ScaleLayout::RowMajor;
    CHECK(can_run(h, p, d));
}

TEST_CASE("Split output normalization checks width, offset, stride and effective address") {
    alignas(16) std::uint16_t data[128]{};

    struct Slice {
        int ld, offset, rows, shift;
        bool valid;
    };

    for (const auto x :
         {Slice{16, 0, 0, 0, true}, Slice{24, 8, 16, 0, true}, Slice{16, 0, 8, 1, false},
          Slice{24, 1, 16, 0, false}, Slice{17, 0, 16, 0, false}, Slice{16, 0, 15, 0, false}}) {
        const Tensor dst(data + x.shift, MemoryKind::Cpu, -1, DType::BF16, {x.ld, 2});
        const SplitOutputSlice output[]{{dst, x.offset, x.rows}};
        auto validate = [&] {
            return validate_split_outputs(output, x.rows ? x.rows : x.ld, 2, MemoryKind::Cpu, -1);
        };
        if (x.valid)
            CHECK(validate().total_rows == 16);
        else
            CHECK_THROWS_AS(validate(), std::invalid_argument);
    }
}

TEST_CASE("Tier two overrides use complete discrete keys") {
    constexpr Tier2Key key{1,
                           QType::BF16,
                           QuantLayout::Contiguous,
                           128,
                           1536,
                           8,
                           ActivationPolicy::A16Only,
                           ScaleLayout::None,
                           EpilogueMask::Pure};
    constexpr auto table = Overrides(std::array{Override{key, 13, {}, 5}});
    static_assert(table.lookup(key)->kernel_id == 13);
    auto other = key;
    ++other.tokens;
    CHECK(table.lookup(other) == nullptr);
    other     = key;
    other.sku = 2;
    CHECK(table.lookup(other) == nullptr);
}

TEST_CASE("C API and inline plans have identical host arithmetic") {
    ChipHardwareProfile hw{.sm_count = 16, .sm_clock_ghz = 2.65};
    if (std::getenv("NINFER_INPUT_COST_PROFILE")) {
        int count = 0;
        std::cin >> hw.sm_count >> hw.sm_clock_ghz >> hw.l2_bytes >> hw.hbm_bw_gbps >>
            hw.hbm_write_bw_gbps >> hw.mixed_bw_gbps >> hw.l2_bw_gbps >> hw.bf16_tflops >>
            hw.launch_overhead_us >> hw.pdl_overlap_frac >> count;
        REQUIRE(count > 0);
        REQUIRE(count <= int(hw.bw_sat_curve.size()));
        hw.bw_sat_points = count;
        for (int i = 0; i < count; ++i) {
            std::cin >> hw.bw_sat_curve[i].active_sm_frac >> hw.bw_sat_curve[i].bw_frac;
        }
        REQUIRE(std::cin.good());
    }
    LinearProblemDesc p{.m = 256, .n = 64, .k = 4096};
    KernelMeta d{.id = 11, .split_k_cap = SplitKCapability::Both};
    NinferCostSample s{};
    auto& h             = s.hw;
    h.version           = NINFER_LINEAR_COST_CAPI_VERSION;
    h.arch              = NINFER_COST_ARCH_SM12X;
    h.sm_count          = hw.sm_count;
    h.sm_clock_ghz      = hw.sm_clock_ghz;
    h.hbm_write_bw_gbps = hw.hbm_write_bw_gbps;
    h.mixed_bw_gbps     = hw.mixed_bw_gbps;
    h.pdl_overlap_frac  = hw.pdl_overlap_frac;
    h.bw_sat_points     = hw.bw_sat_points;
    for (int i = 0; i < hw.bw_sat_points; ++i) {
        h.bw_sat_curve[2 * i]     = hw.bw_sat_curve[i].active_sm_frac;
        h.bw_sat_curve[2 * i + 1] = hw.bw_sat_curve[i].bw_frac;
    }
    h.hbm_bw_gbps        = hw.hbm_bw_gbps;
    h.l2_bw_gbps         = hw.l2_bw_gbps;
    h.l2_bytes           = hw.l2_bytes;
    h.bf16_tflops        = hw.bf16_tflops;
    h.launch_overhead_us = hw.launch_overhead_us;
    h.bw_sat_fraction    = hw.bw_sat_fraction;
    s.problem            = {4, 1, p.m, p.n, p.k, 0, 0, 0, 1, 0, 0, 0, 0, UINT64_MAX};
    auto& k              = s.kernel;
    k.id                 = d.id;
    k.prototype          = 2;
    k.bm = k.bn = k.bk = k.split_row_granularity = 64;
    k.align_m = k.align_k = k.real_occ = k.fixed_split_k = k.epilogue_mask = 1;
    k.max_tokens = k.max_k = INT32_MAX;
    k.split_k_cap          = 3;
    s.calib                = {11, .85, .7, .7, .55, 0, .8, 0};
    uint32_t count         = 0;
    REQUIRE(ninfer_cost_enumerate_legal_plans(&h, &s.problem, &k, 1, nullptr, 0, &count) == 0);
    REQUIRE(count == 9);
    std::vector<NinferCostPlan> plans(count);
    REQUIRE(ninfer_cost_enumerate_legal_plans(&h, &s.problem, &k, 1, plans.data(), count, &count) ==
            0);
    uint64_t bytes = 0;
    REQUIRE(ninfer_cost_workspace_bytes(&h, &s.problem, &k, 1, &bytes) == 0);
    CHECK(bytes == capacity(hw, p, d, 64, 64));
    double best = 0;
    REQUIRE(ninfer_cost_select_best(&h, &s.problem, &k, 1, &s.calib, &s.plan, &best) == 0);
    unsigned i = 0;
    enumerate(hw, p, d, [&](Plan plan) {
        const auto reference = evaluate(hw, p, d, {}, plan).total_us;
        s.plan               = plans.at(i++);
        double from_c        = 0;
        REQUIRE(ninfer_cost_eval_plan(&s, &from_c) == 0);
        CHECK(std::bit_cast<uint64_t>(from_c) == std::bit_cast<uint64_t>(reference));
        CHECK(from_c >= best);
        if (std::getenv("NINFER_PRINT_COST_REFERENCE"))
            std::printf("plan %d %a\n", s.plan.splits, reference);
    });
    s.problem.n               = 512;
    k.supports_dynamic_raster = 1;
    k.prototype               = static_cast<int>(CostPrototype::TmaCompute);
    REQUIRE(ninfer_cost_select_best(&h, &s.problem, &k, 1, &s.calib, &s.plan, &best) == 0);
    std::uint8_t selected = 0;
    REQUIRE(ninfer_cost_batch_raster_match(&s, 1, &selected) == 0);
    CHECK(selected == 1);
    ++s.plan.group_size;
    REQUIRE(ninfer_cost_batch_raster_match(&s, 1, &selected) == 0);
    CHECK(selected == 0);
    h.version++;
    CHECK(ninfer_cost_eval_plan(&s, &best) == -2);
}
