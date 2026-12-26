#include "ninfer/eplb/planner.h"

#include <doctest.h>

#include <fstream>
#include <numeric>
#include <set>
#include <unistd.h>

namespace {
using namespace ninfer::eplb;

TEST_CASE("Synthetic Probe A curves, PAVA, NNLS, and Poisson rank cost") {
    // Independent NumPy polyfit and SciPy isotonic/NNLS reference for PAVA merging and
    // zero-boundary faces, tail extrapolation, split point, and Poisson rank cost.
    struct Golden {
        const char* format;
        std::vector<double> latency;
        std::array<double, 16> fitted;
        double fixed, alpha, beta, slope, split, full_beta, rank_cost;
    };

    const Golden fixtures[] = {
        {"synthetic_active_tail",
         {83.12, 84.33, 85.36, 87.85, 90.34, 91.98, 103.75, 101.32,
          107.5, 121.58, 153.38, 178.13, 234.32, 286.01, 399.48, 513.8,
          125.36, 126.67, 129.36, 133.31, 138.68, 141.85, 162.44, 158.82,
          169.23, 195.74, 254.0, 298.31, 401.72, 495.23, 703.24, 912.2,
          167.6, 169.61, 172.88, 179.36, 186.37, 191.72, 221.72, 215.72,
          231.56, 269.3, 354.62, 419.09, 568.52, 705.05, 1006.4, 1310.6,
          209.24, 212.55, 217.05, 224.81, 234.7, 240.99, 281.01, 273.22,
          293.29, 343.46, 454.64, 539.87, 735.92, 914.27, 1310.16, 1708.4,
          251.7, 255.18, 261.66, 271.84, 283.85, 292.8, 342.61, 334.61,
          361.45, 424.8, 566.92, 675.6, 926.65, 1155.19, 1659.98, 2169.01},
         {6.01485714286, 6.10828571429, 6.28985714286, 6.564,
          6.90057142857, 7.154, 8.40907142857, 8.40907142857,
          9.028, 10.7737142857, 14.6817142857, 17.6642857143,
          24.5551428571, 30.82, 44.6845714286, 58.666},
         34.6850792527, 0, 0.0299343612856, 0.104098677478, 53.4604255319, 0.52, 107.406595809},
        {"synthetic_zero_beta_plateau",
         {146.9, 148.63, 150.36, 152.09, 158.76, 155.99, 157.33, 155.51,
          158.04, 167.68, 206.6, 239.95, 298.6, 361.2, 498.1, 614.5,
          230.9, 234.03, 237.16, 240.64, 253.11, 248.39, 250.78, 247.21,
          251.84, 269.88, 343.8, 406.55, 517.0, 634.9, 892.9, 1112.9,
          314.9, 319.43, 324.11, 329.19, 347.41, 340.79, 344.23, 338.91,
          345.64, 372.08, 481.0, 573.15, 735.4, 908.6, 1287.7, 1611.3,
          398.9, 404.83, 411.11, 417.74, 441.76, 433.19, 437.68, 430.61,
          439.44, 474.28, 618.2, 739.75, 953.8, 1182.3, 1682.5, 2109.7,
          483.38, 490.82, 499.14, 508.45, 539.3, 529.91, 537.61, 530.95,
          546.2, 593.76, 781.32, 940.91, 1224.04, 1525.12, 2180.98, 2746.34},
         {12.0137142857, 12.2168571429, 12.4501428571, 12.7117142857,
          13.44325, 13.44325, 13.44325, 13.44325,
          13.7702857143, 15.0937142857, 20.3405714286, 24.7874285714,
          32.6811428571, 41.0748571429, 59.3622857143, 75.1497142857},
         46.9639128423, 0, 0, 0.133720978092, 89.1776083642, 0.48, 136.067145919},
    };
    for (const auto& g : fixtures) {
        CAPTURE(g.format);
        ThreeProbeMeasurements m;
        m.probe_a  = {{8, 15, 22, 29, 36}, g.latency};
        auto c     = fit_three_probe_curve(m);
        auto match = [](double got, double expected) {
            if (expected == 0)
                CHECK(std::abs(got) < 1e-8);
            else
                CHECK(std::abs(got / expected - 1) < 1e-4);
        };
        for (std::size_t i = 0; i < g.fitted.size(); ++i) match(c.t_hat[i], g.fitted[i]);
        match(c.t_fixed_0, g.fixed);
        match(c.alpha_T, g.alpha);
        match(c.beta_tail, g.beta);
        match(c.tail_slope, g.slope);
        match(c.n_split, g.split);
        // Exercise an independent Poisson rank objective with an explicit full-fit beta_tail.
        c.beta_tail = g.full_beta;
        match(evaluate_placement_makespan_us(make_initial_placement(0, 4, 2, 0), c,
                                             std::array{.0006, .61, .05, .15}, 1000),
              g.rank_cost);
    }
}

TEST_CASE("Exp-3 RTX 5090 NVFP4 raw measurements, PAVA and extrapolation") {
    // exp3_5090_v2/exp3_glm5next_ep2_nvfp4.json uses 13 anchors. Interpolate the missing
    // 12 point and extend the plateau AFTER PAVA to preserve the 13 measured weights.
    ThreeProbeMeasurements m;
    m.probe_a = {{16, 32},
                 {
                     158.75, 158.88, 158.75, 158.98, 158.85, 158.72, 162.56, 162.34,
                     183.52, 191.23, 250.66, 314.37, 470.18, 420.86, 420.86, 420.86,
                     281.98, 281.63, 285.7,  285.47, 285.29, 285.82, 287.78, 290.21,
                     324.86, 332.93, 451.26, 580.86, 869.31, 754.69, 787.34, 787.34,
                 }};
    const std::array reported{7.687, 7.687, 7.902,  7.902,  7.902,  7.902, 7.992,
                              8.834, 8.856, 12.537, 16.656, 22.905, 22.905};
    const auto c = fit_three_probe_curve(m);
    for (std::size_t j = 0; j < reported.size(); ++j)
        CHECK(std::abs(c.t_hat[j + (j >= 4)] - reported[j]) <= .00051);
    CHECK(c.n_knee == 64);
    CHECK(std::ceil(c.n_split) == 94);
    CHECK(c.tail_slope > 0);
}

TEST_CASE("Probe grid, continuous split and joint nonnegative fit") {
    CHECK(build_probe_a_expert_grid(36, 8) == std::vector<std::uint32_t>{9, 16, 23, 29, 36});
    for (unsigned e = 1; e < 48; ++e) {
        auto grid = build_probe_a_expert_grid(e, 8);
        CHECK(grid.size() == std::min(5U, e));
        CHECK(grid.back() == e);
        CHECK(std::adjacent_find(grid.begin(), grid.end(), std::greater_equal<>()) == grid.end());
    }
    ThreeProbeMeasurements m;
    m.probe_a.e_grid = {8, 15, 22, 29, 36};
    // An exactly identifiable model. T_step-only overhead is zero so the marginal
    // slope of the synthetic data is independent of the number of active experts.
    for (auto e : m.probe_a.e_grid)
        for (auto n : kProbeAnchors)
            m.probe_a.latency_us.push_back(11 + (e + 1.5) * (10 + .01 * n));
    m.probe_b = {{16, 4, 11 + 5.5 * 10.04}, {32, 8, 11 + 9.5 * 10.04}};
    m.probe_c = {{35, 4, 512, 11 + 35 * 10.04 + 2.5 * 15.12}};
    auto c    = fit_three_probe_curve(m);
    CHECK(c.beta_tail == doctest::Approx(1.5));
    CHECK(c.t_fixed_0 == doctest::Approx(11));
    CHECK(c.alpha_T == doctest::Approx(0));
    CHECK(c.n_split > 512);
    CHECK(c.eval_expert(c.n_split) == doctest::Approx(16.016));
    m.probe_a.e_grid[2] = 15;
    CHECK_THROWS_AS((void)fit_three_probe_curve(m), std::invalid_argument);
}

TEST_CASE("EP16 full-span fit separates fixed overhead from 30 us wave quantization") {
    for (bool waves : {false, true}) {
        ThreeProbeMeasurements m;
        m.top_k = 8;
        m.probe_a.e_grid = build_probe_a_expert_grid(18, m.top_k);
        REQUIRE(m.probe_a.e_grid == std::vector<std::uint32_t>{4, 8, 11, 15, 18});
        // t(1) = 10 us, t(86) = 16 us. The exact case includes a token overhead.
        // Rounding to the closest wave adds up to +/-15 us in the noisy case.
        for (auto e : m.probe_a.e_grid)
            for (unsigned j = 0; j < kProbeAnchorCount; ++j) {
                const auto n        = kProbeAnchors[j];
                m.probe_a_tokens[j] = std::max(36U, 3 * n);
                const double fixed  = 30. + (waves ? 0. : .05 * m.probe_a_tokens[j]);
                const double us     = fixed + e * (10. + 6. * (n - 1.) / 85.);
                m.probe_a.latency_us.push_back(waves ? 30. * std::round(us / 30.) : us);
            }
        const auto c = fit_three_probe_curve(m);
        if (!waves) {
            for (unsigned j = 0; j < kProbeAnchorCount; ++j)
                CHECK(c.t_hat[j] == doctest::Approx(10. + 6. * (kProbeAnchors[j] - 1.) / 85.));
            CHECK(c.n_split == doctest::Approx(86.));
            CHECK(c.t_fixed_0 == doctest::Approx(30.));
            CHECK(c.alpha_T == doctest::Approx(.05));
        }
        CHECK(std::abs(c.t_hat.front() / 10. - 1.) < .1);
        CHECK(std::abs(c.n_split / 86. - 1.) < .1);
    }
}

TEST_CASE("A zero marginal cost at low occupancy preserves a measured rising tail") {
    ThreeProbeMeasurements m;
    m.probe_a.e_grid = {1, 2, 3, 4};
    for (const auto experts : m.probe_a.e_grid) {
        for (const auto n : kProbeAnchors) {
            const auto marginal = n > 8 ? (n - 8) * 0.01 : 0.0;
            m.probe_a.latency_us.push_back(12.0 + experts * marginal);
        }
    }
    const auto curve = fit_three_probe_curve(m);
    CHECK(curve.valid());
    CHECK(curve.eval_expert(1) == 0.0);
    CHECK(curve.eval_expert(8) == 0.0);
    CHECK(curve.eval_expert(128) == doctest::Approx(1.2));
    CHECK(curve.expected_expert_cost(1) == 0.0);
    std::ranges::fill(m.probe_a.latency_us, 12.0);
    CHECK_FALSE(fit_three_probe_curve(m).valid());
}

CalibratedCurve linear() {
    CalibratedCurve c;
    for (std::size_t i = 0; i < c.xs.size(); ++i) c.t_hat[i] = 10 + c.xs[i];
    c.n_split    = 7.6;
    c.tail_slope = 1;
    c.beta_tail  = .75;
    return c;
}

TEST_CASE("Cache key covers hardware, parallelism, backend, signature and build") {
    const auto dir =
        std::filesystem::temp_directory_path() / ("ninfer-eplb-" + std::to_string(getpid()));
    CalibCacheKey k{"accelerator", 4, 2, "dense", {}, "build"};
    const auto hash = compute_calib_cache_hash(k);
    CHECK(hash == "5eec6e70b811b964aa27a2f652e3e444c2ebe575a90fbc75b55f4b8a05ee8894");
    REQUIRE(save_calibrated_curve(dir, k, linear()));
    auto loaded = load_calibrated_curve(dir, k);
    REQUIRE(loaded.has_value());
    CHECK(loaded->t_hat == linear().t_hat);
    CHECK(loaded->beta_tail == linear().beta_tail);
    CHECK(loaded->n_split == linear().n_split);
    for (int field = 0; field < 10; ++field) {
        auto other = k;
        switch (field) {
        case 0:
            other.ep_size++;
            break;
        case 1:
            other.etp_size++;
            break;
        case 2:
            other.moe_backend_name = "a2a";
            break;
        case 3:
            other.kernel_build_fingerprint += "a";
            break;
        case 4:
            other.gpu_sku_fingerprint += "b";
            break;
        case 5:
            other.signature.split_gate_up = true;
            break;
        case 6:
            other.signature.prepared_storage_tag = 7;
            break;
        case 7:
            other.signature.slot_bytes = 777;
            break;
        case 8:
            other.signature.has_matrix_scales = true;
            break;
        case 9:
            other.signature.top_k = 4;
            break;
        }
        CHECK(compute_calib_cache_hash(other) != hash);
        CHECK_FALSE(load_calibrated_curve(dir, other).has_value());
    }
    std::ofstream(dir / (hash + ".json")) << "{";
    CHECK_FALSE(load_calibrated_curve(dir, k).has_value());
    std::filesystem::remove_all(dir);
}

TEST_CASE("Unified primary balance, dormant equivalence and rank-local table bijection") {
    const auto c = linear();
    for (auto n : {13U, 16U, 384U}) {
        const auto shape = make_initial_placement(8, n, 4, 2);
        auto broken      = shape;
        std::swap(broken.rank_slot_to_expert[0][0], broken.rank_slot_to_expert[0].back());
        CHECK_FALSE(validate_placement_invariants(broken));
        std::vector<double> p(n, .0001);
        p[0] = .8;
        const auto r0 =
            plan_unified_two_stage(make_initial_placement(8, n, 4, 0), c, p, 4, p, 1024);
        const auto gated = plan_unified_two_stage(shape, c, p, 4, p, 1024);
        REQUIRE(validate_placement_invariants(gated));
        CHECK(gated.expert_owners[0].size() == 4);
        CHECK(gated.expert_t_wake[0] == 16);
        CHECK(evaluate_placement_makespan_us(gated, c, p, 4) ==
              doctest::Approx(evaluate_placement_makespan_us(r0, c, p, 4)));
        CHECK(evaluate_placement_makespan_us(gated, c, p, 1024) <
              evaluate_placement_makespan_us(r0, c, p, 1024));
        for (unsigned r = 0; r < 4; ++r) {
            const auto t = pack_layer_routing_tables(gated, r);
            for (unsigned e = 0; e < n; ++e) {
                const auto& h      = t.a2a_headers[e];
                const auto& owners = gated.expert_owners[e];
                REQUIRE(h.max_r == owners.size());
                CHECK(h.t_wake_div8 == (e == 0 ? 2 : 0));
                unsigned idx = 255;
                for (unsigned j = 0; j < owners.size(); ++j) {
                    CHECK(t.a2a_owner_ranks[h.owner_offset + j] == owners[j]);
                    if (owners[j] == r) idx = j;
                }
                CHECK(t.local_replica_meta[e] ==
                      (idx | (h.max_r << 8) | (unsigned(h.t_wake_div8) << 16)));
                if (idx == 255)
                    CHECK(t.logical_to_physical[e] == kInvalidSlot);
                else
                    CHECK(gated.rank_slot_to_expert[r].at(t.logical_to_physical[e]) == e);
            }
        }
    }
}

TEST_CASE("PD prefill verifies split makespan and keeps CostR0 on a wide plateau") {
    const auto shape = make_initial_placement(1, 20, 4, 2);
    std::vector<double> p(20, .01);
    p[0] = .95;
    for (const bool plateau : {true, false}) {
        auto c = linear();
        if (plateau) {
            c.t_hat.fill(10);
            c.tail_slope = 0;
            c.n_split    = 2048;
        }
        const auto base =
            plan_unified_two_stage(make_initial_placement(1, 20, 4, 0), c, p, 1024, p, 1024);
        const auto pd = plan_pd_prefill_verified(shape, c, p, 1024);
        CHECK(validate_placement_invariants(pd));
        if (plateau)
            CHECK(pd.expert_owners == base.expert_owners);
        else
            CHECK(evaluate_placement_makespan_us(pd, c, p, 1024) <
                  evaluate_placement_makespan_us(base, c, p, 1024));
    }
}

TEST_CASE("Equal-cost primaries separate correlated experts and reject locally profitable splits") {
    const auto shape = make_initial_placement(3, 4, 2, 1);
    const auto c     = linear();
    const std::array p{.25, .25, .25, .25};
    const CoactivationTable pairs{{0, 2}, {0, 1, 1, 0}};
    auto placed = plan_unified_two_stage(shape, c, p, 8, p, 8, pairs);
    CHECK(placed.expert_owners[0].front() != placed.expert_owners[2].front());
    // Each 64 -> 32 split beats the single-expert threshold, but both ranks are
    // already balanced and each additional active expert incurs the plateau cost.
    const auto verified = plan_pd_prefill_verified(shape, c, p, 256);
    for (const auto& owners : verified.expert_owners) CHECK(owners.size() == 1);
}

TEST_CASE("Incremental transfer budget, exact wake, pure ROI and free stale eviction") {
    auto p = make_initial_placement(1, 12, 4, 1);
    auto c = linear();
    IncrementalPlanOptions opts;
    opts.max_moves = 1;
    std::vector<double> prob(12, .001);
    prob[0] = .8;
    CHECK_FALSE(plan_incremental_bounded(p, c, prob, 15, opts).accepted);
    auto r = plan_incremental_bounded(p, c, prob, 256, opts);
    REQUIRE(r.accepted);
    CHECK(r.plan.transfer_slots == 1);
    CHECK(r.plan.next_expert_t_wake[0] == 16);
    p.expert_owners       = r.plan.next_expert_owners;
    p.expert_t_wake       = r.plan.next_expert_t_wake;
    p.rank_slot_to_expert = r.plan.next_rank_slot_to_expert;
    CHECK(validate_placement_invariants(p));
    CHECK(r.proposed_makespan_us ==
          doctest::Approx(evaluate_placement_makespan_us(p, c, prob, 256)));
    opts.max_moves = 0;
    // Unified pool preserves dormant Prefill replicas across low-batch Decode windows...
    CHECK_FALSE(plan_incremental_bounded(p, c, prob, 1, opts).accepted);
    // ...and evicts them at zero transfer cost when domain drift cools them even at peak load.
    auto drifted   = prob;
    drifted[0]     = .001;
    CHECK_FALSE(plan_incremental_bounded(p, c, drifted, 1, opts).accepted);
    opts.max_moves = 1;
    auto drift_ev  = plan_incremental_bounded(p, c, drifted, 1, opts);
    REQUIRE(drift_ev.accepted);
    CHECK(drift_ev.plan.transfer_slots == 0);
    CHECK(drift_ev.evicted_count == 1);
    CHECK(build_transfer_rounds(drift_ev.plan).empty());
    CHECK(drift_ev.plan.next_expert_owners[0].size() == 1);
    // Dedicated PD pools evaluate eviction directly at the pool's active token count.
    opts.pool_mode = EplbPoolMode::PdDecode;
    r              = plan_incremental_bounded(p, c, prob, 1, opts);
    REQUIRE(r.accepted);
    CHECK(r.plan.transfer_slots == 0);
    CHECK(r.evicted_count == 1);
    CHECK(build_transfer_rounds(r.plan).empty());
    CHECK(r.plan.next_expert_owners[0].size() == 1);
    opts.pool_mode         = EplbPoolMode::Unified;
    opts.max_moves         = 2;
    opts.allow_replication = false;
    prob[1]                = .65;
    p                      = make_initial_placement(1, 12, 4, 0);
    const CoactivationTable table{{0, 1}, {0, 1, 1, 0}};
    auto swap = plan_incremental_bounded(p, c, prob, 128, opts, table);
    REQUIRE(swap.accepted);
    CHECK(swap.plan.transfer_slots == 2);
    // A bidirectional swap pays a single wire round plus two unpack costs.
    opts.slot_tax_us = swap.pure_gain_us * opts.amort_horizon / opts.roi_factor - 31.;
    CHECK(plan_incremental_bounded(p, c, prob, 128, opts, table).accepted);
    opts.slot_tax_us += 2.;
    CHECK_FALSE(plan_incremental_bounded(p, c, prob, 128, opts, table).accepted);
}

TEST_CASE("Two EP16 matching rounds balance simultaneous hot ranks at routed invocation size") {
    auto c           = linear();
    c.beta_tail      = 0.;
    const auto shape = make_initial_placement(5, 288, 16, 2);
    std::vector<double> p(288, 8. / 288.);
    // Four hotter and four colder primaries per rank pair. The transfer limit
    // requires spreading the correction across both rounds, with no idle receivers.
    for (unsigned r = 0; r < 8; ++r) {
        const double delta = .012 + .0007 * r;
        for (unsigned i = 0; i < 4; ++i) {
            p[18 * r + i] += delta;
            p[18 * (15 - r) + i] -= delta;
        }
    }
    CHECK(std::accumulate(p.begin(), p.end(), 0.) == doctest::Approx(8.));
    for (unsigned t : {3072U, 16384U}) {
        CAPTURE(t);
        IncrementalPlanOptions opts;
        opts.slot_tax_us = 500;
        const auto res   = plan_incremental_bounded(shape, c, p, t, opts);
        REQUIRE(res.accepted);
        const auto rounds = build_transfer_rounds(res.plan);
        REQUIRE(rounds.size() <= 2);
        for (const auto& round : rounds) {
            std::set<unsigned> busy;
            for (const auto& action : round.actions) {
                if (action.is_swap_partner) continue;
                CHECK(busy.insert(action.src_rank).second);
                CHECK(busy.insert(action.dst_rank).second);
            }
        }
        auto next                = shape;
        next.expert_owners       = res.plan.next_expert_owners;
        next.expert_t_wake       = res.plan.next_expert_t_wake;
        next.rank_slot_to_expert = res.plan.next_rank_slot_to_expert;
        REQUIRE(validate_placement_invariants(next));
        const auto after = evaluate_placement_makespan_us(next, c, p, t);
        // Every expert receives >= 33 hits. For t(n)=10+n the uniform lower
        // bound is fixed activation cost plus assignment count per rank.
        const double floor  = (288. * 10. + 8. * t) / 16.;
        const auto fraction = (res.current_makespan_us - after) / (res.current_makespan_us - floor);
        MESSAGE("T=" << t << " before=" << res.current_makespan_us << " after=" << after
                     << " floor=" << floor << " gain_fraction=" << fraction
                     << " rounds=" << rounds.size() << " slots=" << res.plan.transfer_slots);
        CHECK(fraction >= .85);
        opts.max_moves     = 8;
        const auto bounded = plan_incremental_bounded(shape, c, p, t, opts);
        CHECK(bounded.plan.transfer_slots <= 8);
    }
}

TEST_CASE("Domain shift replaces a still-active replica on a full receiver") {
    auto p                          = make_initial_placement(0, 4, 2, 1);
    p.rank_slot_to_expert[0].back() = 2;
    p.rank_slot_to_expert[1].back() = 0;
    p.expert_owners[0].push_back(1);
    p.expert_owners[2].push_back(0);
    p.expert_t_wake[0] = p.expert_t_wake[2] = 32;
    REQUIRE(validate_placement_invariants(p));
    IncrementalPlanOptions opts;
    opts.pool_mode = EplbPoolMode::PdDecode;
    opts.max_moves = 1;
    const auto c   = linear();
    const std::array probs{.1, .8, .1, .0};
    const auto res = plan_incremental_bounded(p, c, probs, 256, opts);
    REQUIRE(res.accepted);
    REQUIRE(res.plan.moves.size() == 2);
    const auto& remove = res.plan.moves[0];
    const auto& add    = res.plan.moves[1];
    CHECK(remove.kind == EplbMoveKind::EvictReplica);
    CHECK(remove.logical_expert_a == 0);
    CHECK(add.kind == EplbMoveKind::Replicate);
    CHECK(add.logical_expert_a == 1);
    CHECK(remove.rank_b == add.rank_b);
    CHECK(remove.slot_b == add.slot_b);
    CHECK(res.evicted_count == 1);
    CHECK(res.plan.transfer_slots == 1);
    CHECK(build_transfer_rounds(res.plan).size() == 1);
    p.expert_owners       = res.plan.next_expert_owners;
    p.expert_t_wake       = res.plan.next_expert_t_wake;
    p.rank_slot_to_expert = res.plan.next_rank_slot_to_expert;
    CHECK(validate_placement_invariants(p));
    CHECK(evaluate_placement_makespan_us(p, c, probs, 256) < res.current_makespan_us);
}

TEST_CASE("Incremental planner picks max-net-ROI prefix and scales cleanly to 512 experts") {
    auto p = make_initial_placement(0, 512, 2, 0);
    CalibratedCurve c;
    for (std::size_t i = 0; i < c.xs.size(); ++i) c.t_hat[i] = 10.0 + 0.08 * c.xs[i];
    c.n_split = 128.0;
    c.tail_slope = 0.08;
    c.beta_tail = 0.0;
    std::vector<double> prob(512, 0.005);
    // Single hot primary on rank 0 plus tiny noise imbalance on other experts:
    // 1 swap (2 slots) captures almost the entire imbalance; swaps 2..4 should be pruned by ROI.
    prob[0] = 0.90;
    for (std::size_t e = 1; e < 256; ++e) prob[e] = 0.0055;
    IncrementalPlanOptions opts;
    opts.max_moves         = 8;
    opts.allow_replication = false;
    opts.roi_factor        = 3.0;
    opts.slot_tax_us       = 500.0;
    opts.amort_horizon     = 256;
    // Below 3% relative layer-makespan gain: hysteresis rejects low-yield noise swap.
    CHECK_FALSE(plan_incremental_bounded(p, c, prob, 256.0, opts).accepted);
    // Genuine hotspot exceeding both absolute ROI and 3% relative makespan hysteresis:
    prob[0] = 4.0;
    const auto r = plan_incremental_bounded(p, c, prob, 256.0, opts);
    REQUIRE(r.accepted);
    CHECK(r.plan.transfer_slots == 2);
    CHECK(r.plan.moves.size() == 1);
    p.expert_owners       = r.plan.next_expert_owners;
    p.expert_t_wake       = r.plan.next_expert_t_wake;
    p.rank_slot_to_expert = r.plan.next_rank_slot_to_expert;
    CHECK(validate_placement_invariants(p));
    CHECK(r.proposed_makespan_us ==
          doctest::Approx(evaluate_placement_makespan_us(p, c, prob, 256.0)));
}

TEST_CASE("Active helpful replica is never evicted into a negative-ROI makespan regression") {
    ThreeProbeMeasurements m;
    m.probe_a = {{16, 32},
                 {
                     158.75, 158.88, 158.75, 158.98, 158.85, 158.72, 162.56, 162.34,
                     183.52, 191.23, 250.66, 314.37, 470.18, 420.86, 420.86, 420.86,
                     281.98, 281.63, 285.7,  285.47, 285.29, 285.82, 287.78, 290.21,
                     324.86, 332.93, 451.26, 580.86, 869.31, 754.69, 787.34, 787.34,
                 }};
    m.top_k       = 8;
    const auto c  = fit_three_probe_curve(m);
    auto p        = make_initial_placement(0, 288, 16, 2);
    std::vector<double> p_hot(288, 0.0);
    p_hot[0] = 0.40;
    p_hot[1] = 0.14;
    for (std::size_t e = 2; e <= 17; ++e) p_hot[e] = 0.04;
    for (std::size_t e = 18; e <= 35; ++e) p_hot[e] = 0.006;
    const double rem_hot = (8.0 - 0.40 - 0.14 - 16 * 0.04 - 18 * 0.006) / (288 - 36);
    for (std::size_t e = 36; e < 288; ++e) p_hot[e] = rem_hot;
    IncrementalPlanOptions opts;
    opts.pool_mode         = EplbPoolMode::PdPrefill;
    opts.max_moves         = 8;
    opts.roi_factor        = 3.0;
    opts.slot_tax_us       = 500.0;
    opts.amort_horizon     = 256;
    const auto create = plan_incremental_bounded(p, c, p_hot, 512.0, opts);
    REQUIRE(create.accepted);
    p.expert_owners       = create.plan.next_expert_owners;
    p.expert_t_wake       = create.plan.next_expert_t_wake;
    p.rank_slot_to_expert = create.plan.next_rank_slot_to_expert;
    REQUIRE(p.expert_owners[0].size() > 1);
    auto p_cool = p_hot;
    p_cool[0]   = 0.10;
    const auto res = plan_incremental_bounded(p, c, p_cool, 512.0, opts);
    if (res.accepted) {
        CHECK(res.pure_gain_us >= -1e-9);
        CHECK(res.proposed_makespan_us <= res.current_makespan_us + 1e-9);
    } else {
        CHECK(res.evicted_count == 0);
    }
}

TEST_CASE("Ordered conflict-free transfer rounds keep both swap partners together") {
    EplbMigrationPlan p;
    using Kind        = EplbMoveKind;
    p.moves           = {{Kind::SwapPrimary, 0, 0, 0, 1, 1, 0},
                         {Kind::Replicate, 2, 2, 0, 0, 3, 4},
                         {Kind::Replicate, 4, 4, 0, 0, 3, 5},
                         {Kind::Replicate, 2, 2, 0, 0, 1, 4}};
    const auto rounds = build_transfer_rounds(p);
    REQUIRE(rounds.size() == 2);
    std::size_t total = 0;
    for (const auto& r : rounds) {
        std::set<unsigned> src, dst;
        for (auto a : r.actions) {
            ++total;
            CHECK(src.insert(a.src_rank).second);
            CHECK(dst.insert(a.dst_rank).second);
            if (a.is_swap_partner) CHECK(src.contains(a.dst_rank));
        }
    }
    CHECK(total == 5);
}

TEST_CASE("Back two thirds mean cosine handles short and heterogeneous models") {
    std::vector<std::vector<double>> a{{1, 0}, {1, 1, 0}, {1, 0}}, b{{0, 1}, {0, 1, 1}, {1, 0}};
    CHECK(compute_back_two_thirds_cosine(a, b) == doctest::Approx(.75));
    a.resize(2);
    b.resize(2);
    CHECK(compute_back_two_thirds_cosine(a, b) == doctest::Approx(.25));
    a.resize(1);
    b.resize(1);
    CHECK(compute_back_two_thirds_cosine(a, b) == 0);
}

CalibratedCurve make_synthetic_curve(double n_split, double t0, double slope, double beta) {
    CalibratedCurve c;
    c.n_split    = n_split;
    c.n_knee     = n_split;
    c.tail_slope = slope;
    c.beta_tail  = beta;
    for (std::size_t i = 0; i < c.xs.size(); ++i) {
        c.t_hat[i] = t0 + slope * std::max(0.0, c.xs[i] - n_split);
    }
    return c;
}

TEST_CASE("Unified dual-regime incremental planning scores both Decode and Prefill") {
    const auto curve = make_synthetic_curve(64.0, 2.0, 0.04, 0.0);
    const auto init  = make_initial_placement(0, 16, 4, 2);
    // Expert 0 alone dominates rank 0 at Prefill (must replicate), while rank 1 holds two
    // medium-hot experts (4 and 5) that can be balanced via Swap for both Decode and Prefill.
    std::vector<double> probs(16, 0.01);
    probs[0] = 0.50;
    probs[4] = 0.20;
    probs[5] = 0.18;

    IncrementalPlanOptions opts;
    opts.pool_mode         = EplbPoolMode::Unified;
    opts.allow_replication = true;
    opts.max_moves         = 6;
    opts.amort_horizon     = 256;
    opts.slot_tax_us       = 20.0;
    opts.roi_factor        = 1.5;
    auto peak              = probs;
    peak[0]                = .60;
    peak[4]                = .10;
    opts.secondary_probs   = peak;
    opts.secondary_tokens  = 2048.0;
    opts.secondary_weight  = 0.20;

    const auto res = plan_incremental_bounded(init, curve, probs, 16.0, opts);
    REQUIRE(res.accepted);
    CHECK(res.pure_gain_us > 0.0);
    const bool has_replica = std::ranges::any_of(res.plan.moves, [](const EplbSlotMove& m) {
        return m.kind == EplbMoveKind::Replicate;
    });
    CHECK(has_replica);
    const double dec_before = evaluate_placement_makespan_us(init, curve, probs, 16.0);
    auto next               = init;
    next.expert_owners      = res.plan.next_expert_owners;
    next.expert_t_wake      = res.plan.next_expert_t_wake;
    next.rank_slot_to_expert = res.plan.next_rank_slot_to_expert;
    const double dec_after  = evaluate_placement_makespan_us(next, curve, probs, 16.0);
    const double pre_before  = evaluate_placement_makespan_us(init, curve, peak, 2048.0);
    const double pre_after   = evaluate_placement_makespan_us(next, curve, peak, 2048.0);
    CHECK(res.current_makespan_us == doctest::Approx(.8 * dec_before + .2 * pre_before));
    CHECK(res.proposed_makespan_us == doctest::Approx(.8 * dec_after + .2 * pre_after));
    CHECK(dec_after <= dec_before + 1e-6);
    CHECK(pre_after < pre_before);
}

TEST_CASE("PdPrefill incremental planning leverages SplitFirst targets within bounded budget") {
    const auto curve = make_synthetic_curve(64.0, 2.0, 0.04, 0.0);
    const auto init  = make_initial_placement(0, 16, 4, 2);
    std::vector<double> probs(16, 0.01);
    probs[0] = 0.55;
    probs[1] = 0.30;

    IncrementalPlanOptions opts;
    opts.pool_mode         = EplbPoolMode::PdPrefill;
    opts.allow_replication = true;
    opts.max_moves         = 4;
    opts.amort_horizon     = 256;
    opts.slot_tax_us       = 20.0;
    opts.roi_factor        = 1.5;

    const auto res = plan_incremental_bounded(init, curve, probs, 2048.0, opts);
    REQUIRE(res.accepted);
    CHECK(res.plan.transfer_slots <= opts.max_moves);
    CHECK(res.pure_gain_us > 0.0);
    CHECK(res.plan.next_expert_owners[0].size() >= 2U);
}
} // namespace
