#include "ninfer/eplb/lockstep.h"
#include "ninfer/eplb/runtime.h"

#include <doctest.h>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unistd.h>

namespace {
using namespace ninfer;
using namespace ninfer::eplb;
using U32 = std::uint32_t;

struct Channel final : ExpertTransferChannel {
    std::uint64_t active = 0;
    int stall = 0, progress = 0, steps = 0, aborts = 0, commits = 0;
    bool fail = false;

    void register_layer(U32, const ExpertSlotPayload&) override {}

    bool submit_plan(const EplbMigrationPlan& plan) override {
        if (active) return false;
        active   = plan.plan_id;
        progress = 0;
        return true;
    }

    void step_budget_advance() override {
        ++steps;
        if (active) ++progress;
    }

    TransferJobStatus poll_status(std::uint64_t id) override {
        REQUIRE(id == active);
        if (fail) return TransferJobStatus::Failed;
        return progress > stall ? TransferJobStatus::Ready : TransferJobStatus::InProgress;
    }

    void wait_unpack_on_compute(std::uint64_t id, const ExecutionView&) override {
        REQUIRE(id == active);
        REQUIRE(progress > stall);
        ++commits;
        active = 0;
    }

    void abort_plan(std::uint64_t id) override {
        REQUIRE(id == active);
        ++aborts;
        active = 0;
    }

    bool has_cross_node_peers() const noexcept override { return false; }

    std::size_t staging_device_bytes() const noexcept override { return 0; }

    std::string last_error() const override { return {}; }
};

struct Backend final : LayerCurveCalibrator {
    int& calls;

    explicit Backend(int& count) : calls(count) {}

    CalibratedCurve calibrate(const EplbLayerRegistration&, U32) override {
        ++calls;
        CalibratedCurve c;
        for (std::size_t i = 0; i < c.xs.size(); ++i) c.t_hat[i] = 10 + c.xs[i];
        c.n_split    = 7.6;
        c.tail_slope = 1;
        c.beta_tail  = .75;
        return c;
    }
};

model::ExecutionTopology topology() {
    model::ParallelConfig cfg;
    cfg.ep_size = cfg.tp_size = 4;
    return model::build_topology(cfg);
}

struct Cluster {
    model::ExecutionTopology topo = topology();
    U32 group                     = topo.role_group("ep", 0).value();
    EplbLockstepCoordinator leader{topo};
    std::array<std::unique_ptr<EplbRuntime>, 4> ranks;
    std::array<Channel*, 4> channels{};
    std::array<std::array<U32, 384>, 4> mappings{};
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("ninfer-eplb-lock-" + std::to_string(getpid()));
    int calls = 0;
    U32 step  = 0;

    Cluster() {
        std::filesystem::remove_all(dir);
        EplbRuntimeConfig cfg;
        cfg.config.mode                = EplbMode::On;
        cfg.ep_size                    = 4;
        cfg.ep_group_id                = group;
        cfg.config.fast_window_steps   = 1;
        cfg.config.slow_window_steps   = 2;
        cfg.config.max_moves_per_layer = 1;
        cfg.config.calib_cache_dir     = dir;
        for (U32 r = 0; r < 4; ++r) {
            cfg.ep_rank = r;
            auto ch     = std::make_unique<Channel>();
            channels[r] = ch.get();
            auto& rt    = ranks[r];
            rt          = std::make_unique<EplbRuntime>(cfg, nullptr, std::move(ch),
                                                        std::make_unique<Backend>(calls));
            for (U32 i = 0; i < 3; ++i) {
                EplbLayerRegistration l;
                l.layer_id                 = 10 + 2 * i;
                l.signature.global_experts = i == 1 ? 128 : 384;
                l.signature.top_k          = i == 1 ? 2 : 4;
                if (i == 0)
                    l.logical_to_physical_dev = {reinterpret_cast<std::byte*>(mappings[r].data()),
                                                 sizeof(mappings[r]), MemoryKind::Cpu, -1};
                REQUIRE(rt->register_layer(l) == i);
            }
            rt->finalize_and_calibrate();
        }
    }

    ~Cluster() { std::filesystem::remove_all(dir); }

    std::vector<EplbStepDirective> advance(U32 hot = 0) {
        ++step;
        auto ds = leader.take_directives();
        std::array<std::vector<U32>, 3> hits{std::vector<U32>(384), std::vector<U32>(128),
                                             std::vector<U32>(384)};
        hits[0][hot] = 64;
        hits[1][hot] = 128;
        hits[2][hot] = 32;
        const std::array<U32, 3> valid{64, 256, 64};
        const std::array<std::vector<int>, 3> samples{{{0, 1, 2, 3}, {0, 1}, {0, 1, 2, 3}}};
        for (U32 r = 0; r < 4; ++r) {
            auto& rt = *ranks[r];
            rt.on_step_begin(step, 64, ds);
            CHECK(*rt.global_active_tokens_dev() == 64);
            rt.inject_observed_step_for_test(hits, valid, 64, samples);
            const auto ack = rt.on_step_end(step);
            if (ack.has_proposed_plan) {
                CHECK(r == 0);
                // Draft records twice as many hits but has four times as many valid tokens.
                CHECK(ack.proposed_plan.layer_id == (rt.placement(0).epoch == 0 ? 10 : 12));
            }
            leader.observe_ack(r, ack);
        }
        return ds;
    }
};

TEST_CASE("Live EPLB samples keep completed steps and synchronous windows together") {
    EplbRuntimeConfig cfg;
    cfg.config.enable_calibration  = false;
    cfg.config.fast_window_steps   = 4;
    cfg.config.slow_window_steps   = 4;
    cfg.config.window_token_budget = 0;
    EplbRuntime rt(cfg, nullptr, nullptr);
    CHECK(rt.stats().last_drift_cosine == doctest::Approx(1.0));
    EplbLayerRegistration layer;
    layer.signature.global_experts = 8;
    layer.signature.top_k          = 1;
    (void)rt.register_layer(layer);
    rt.finalize_and_calibrate();

    std::barrier start{3};
    std::atomic<bool> done{false}, inconsistent{false};
    auto read = [&] {
        start.arrive_and_wait();
        std::uint64_t previous = 0;
        do {
            const auto s = rt.stats();
            if (s.steps_observed < previous || s.slow_windows != s.steps_observed / 4)
                inconsistent = true;
            previous = s.steps_observed;
        } while (!done.load());
    };
    std::thread a(read), b(read);
    start.arrive_and_wait();
    constexpr U32 steps = 16'384;
    for (U32 step = 1; step <= steps; ++step) {
        rt.on_step_begin(step, 1, {});
        (void)rt.on_step_end(step);
    }
    done = true;
    a.join();
    b.join();
    CHECK_FALSE(inconsistent.load());
    CHECK(rt.stats().steps_observed == steps);
    CHECK(rt.stats().slow_windows == steps / 4);
}

TEST_CASE("EPLB all-rank lockstep defers slow peers without blocking forward steps") {
    for (int stall : {0, 5}) {
        Cluster c;
        c.channels[3]->stall = stall;
        std::array<MoeLayerEplbView, 4> views{};
        for (U32 r = 0; r < 4; ++r) views[r] = *c.ranks[r]->layer_view(0);
        CHECK(c.advance().empty());
        CHECK(c.advance().empty());
        auto launch = c.advance();
        REQUIRE(launch.size() == 1);
        REQUIRE(launch[0].has_launch_plan);
        const auto id = launch[0].launch_plan_id;
        for (int i = 0; i < stall; ++i) {
            CHECK(c.advance().empty());
            for (auto& rt : c.ranks) CHECK(rt->placement(0).epoch == 0);
        }
        auto commit = c.advance();
        REQUIRE(commit.size() == 1);
        CHECK(commit[0].commit_plan_id == id);
        for (U32 r = 0; r < 4; ++r) {
            const auto& rt = *c.ranks[r];
            CHECK(c.channels[r]->steps == 4 + stall);
            CHECK(c.channels[r]->commits == 1);
            CHECK(rt.stats().plans_committed == 1);
            CHECK(rt.placement(0).epoch == 1);
            CHECK(rt.placement(0).expert_owners == launch[0].launch_plan.next_expert_owners);
            const auto& v = *rt.layer_view(0);
            CHECK(v.epoch == 1);
            CHECK(v.local_replica_meta_dev == views[r].local_replica_meta_dev);
            CHECK(v.a2a_route_header_dev == views[r].a2a_route_header_dev);
            CHECK(v.a2a_owner_ranks_dev == views[r].a2a_owner_ranks_dev);
            CHECK(v.global_active_tokens_dev == views[r].global_active_tokens_dev);
            CHECK(v.a2a_route_header_dev[0].max_r == 2);
            const auto slot = c.mappings[r][0];
            if (slot != kInvalidSlot) CHECK(rt.placement(0).rank_slot_to_expert[r].at(slot) == 0);
        }
    }
}

TEST_CASE("Transfer failure aborts every rank, stale ACKs cannot commit the retry") {
    Cluster c;
    c.channels[2]->fail = true;
    c.advance();
    c.advance();
    const auto launch = c.advance();
    REQUIRE(launch.size() == 1);
    const auto failed = launch[0].launch_plan_id;
    const auto abort  = c.advance();
    REQUIRE(abort.size() == 1);
    CHECK(abort[0].abort_plan_id == failed);
    for (U32 r = 0; r < 4; ++r) {
        CHECK(c.channels[r]->aborts == 1);
        CHECK(c.channels[r]->active == 0);
        CHECK(c.ranks[r]->placement(0).epoch == 0);
        CHECK(c.ranks[r]->stats().plans_aborted == 1);
    }
    c.channels[2]->fail  = false;
    c.channels[2]->stall = 1;
    auto retry           = c.advance();
    REQUIRE(retry.size() == 1);
    CHECK(retry[0].launch_plan_id > failed);
    c.leader.observe_ack(2, {true, c.group, failed});
    CHECK(c.advance().empty());
    const auto commit = c.advance();
    REQUIRE(commit.size() == 1);
    CHECK(commit[0].commit_plan_id == retry[0].launch_plan_id);
}

TEST_CASE("Heterogeneous Target/Draft, signature deduplication, warmup reset and fast drift") {
    Cluster c;
    REQUIRE(c.calls == 2);
    auto& rt = *c.ranks[0];
    CHECK(rt.stats().calib_cache_misses == 2);
    CHECK(c.ranks[1]->stats().calib_cache_hits == 2);
    CHECK(rt.layer_view(1)->num_global_experts == 128);
    CHECK(rt.layer_view(0)->num_global_experts == 384);
    CHECK(rt.hit_counter(1).base - rt.hit_counter(0).base == 384);
    CHECK(rt.hit_counter(2).base - rt.hit_counter(1).base == 128);
    c.advance(23);
    for (auto& rank : c.ranks) rank->reset_observations_after_warmup();
    CHECK(rt.stats().steps_observed == 0);
    for (U32 i = 0; i < 3; ++i) {
        const auto h = rt.hit_counter(i);
        CHECK(h.base[23] == 0);
        CHECK(h.base[23 + h.bank_stride] == 0);
        CHECK(h.valid_token_count[0] == 0);
        CHECK(h.valid_token_count[1] == 0);
        CHECK(h.coact_sample_dev[0] == -1);
    }
    c.advance();
    c.advance();
    CHECK(rt.stats().slow_windows == 1);
    c.advance(23);
    CHECK(rt.stats().fast_drifts == 1);
    CHECK(rt.stats().last_drift_cosine == doctest::Approx(0.));
}

struct Simulation {
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("ninfer-eplb-sim-" + std::to_string(getpid()));
    int probes = 0;
    EplbRuntime rt;
    std::vector<std::vector<U32>> hits;
    U32 step = 0;
    std::vector<EplbStepDirective> directives;

    Simulation(EplbRuntimeConfig cfg, U32 layers, U32 experts)
        : rt(
              [&] {
                  std::filesystem::remove_all(dir);
                  cfg.config.mode            = EplbMode::On;
                  cfg.config.calib_cache_dir = dir;
                  return cfg;
              }(),
              nullptr, std::make_unique<Channel>(), std::make_unique<Backend>(probes)),
          hits(layers, std::vector<U32>(experts)) {
        for (U32 i = 0; i < layers; ++i) {
            EplbLayerRegistration layer;
            layer.layer_id                 = i;
            layer.signature.global_experts = experts;
            layer.signature.top_k          = 1;
            (void)rt.register_layer(layer);
        }
        rt.finalize_and_calibrate();
    }

    ~Simulation() { std::filesystem::remove_all(dir); }

    EplbAckState advance(U32 tokens) {
        rt.on_step_begin(++step, tokens, directives);
        directives.clear();
        rt.inject_observed_step_for_test(hits, std::vector<U32>(hits.size(), tokens), tokens);
        bool pending = false;
        auto ack     = rt.on_step_end(step, nullptr, &pending);
        if (pending) rt.finish_window(ack);
        return ack;
    }

    EplbAckState commit(const EplbMigrationPlan& plan, U32 tokens, U32 hold = 0) {
        auto& launch           = directives.emplace_back();
        launch.has_launch_plan = true;
        launch.launch_plan_id  = plan.plan_id;
        launch.launch_plan     = plan;
        for (U32 i = 0; i <= hold; ++i) {
            const auto ack = advance(tokens);
            REQUIRE(ack.ready_plan_id == plan.plan_id);
            CHECK_FALSE(ack.has_proposed_plan);
        }
        directives.emplace_back().commit_plan_id = plan.plan_id;
        return advance(tokens);
    }
};

TEST_CASE("One 128-step window drains all 43 layers in descending gain order") {
    EplbRuntimeConfig cfg;
    cfg.ep_size                    = 4;
    cfg.config.max_moves_per_layer = 1;
    Simulation sim(cfg, 43, 16);
    for (U32 i = 0; i < 43; ++i) {
        sim.hits[i][0] = 86 + i;
        sim.hits[i][4] = 42 - i;
    }
    for (U32 i = 1; i < 128; ++i) CHECK_FALSE(sim.advance(128).has_proposed_plan);
    auto ack    = sim.advance(128);
    double prev = 1e6;
    for (U32 i = 0; i < 43; ++i) {
        REQUIRE(ack.has_proposed_plan);
        const auto& plan = ack.proposed_plan;
        CHECK(plan.layer_id == 42 - i);
        CHECK(plan.expected_gain_us <= prev);
        prev = plan.expected_gain_us;
        ack  = sim.commit(plan, 128);
        CHECK(sim.rt.placement(42 - i).epoch == 1);
    }
    CHECK_FALSE(ack.has_proposed_plan);
    CHECK(sim.rt.stats().slow_windows == 1);
    CHECK(sim.rt.stats().plans_committed == 43);
    CHECK(sim.step == 214);
}

TEST_CASE("A new window reranks pending work and skips the just-committed epoch") {
    EplbRuntimeConfig cfg;
    cfg.ep_size                    = 4;
    cfg.config.slow_window_steps   = 2;
    cfg.config.ema_alpha_slow      = 1.;
    cfg.config.max_moves_per_layer = 1;
    Simulation sim(cfg, 3, 16);
    for (U32 i = 0; i < 3; ++i) {
        sim.hits[i][0] = 88 + 20 * i;
        sim.hits[i][4] = 40 - 20 * i;
    }
    (void)sim.advance(128);
    const auto first = sim.advance(128);
    REQUIRE(first.has_proposed_plan);
    REQUIRE(first.proposed_plan.layer_id == 2);
    // While the coordinator waits for other ranks, layer 0 overtakes layer 1.
    std::swap(sim.hits[0], sim.hits[1]);
    const auto next = sim.commit(first.proposed_plan, 128, 1);
    REQUIRE(next.has_proposed_plan);
    CHECK(next.proposed_plan.layer_id == 0);
    CHECK(next.proposed_plan.plan_id > first.proposed_plan.plan_id);
}

TEST_CASE("Decode pool replaces a live replica only at the next lockstep commit") {
    EplbRuntimeConfig cfg;
    cfg.ep_size                     = 2;
    cfg.serving_role                = ServingRole::DecodeOnly;
    cfg.config.extra_slots_per_rank = 1;
    cfg.config.fast_window_steps = cfg.config.slow_window_steps = 1;
    cfg.config.ema_alpha_drift = cfg.config.ema_alpha_slow = 1.;
    cfg.config.max_moves_per_layer                         = 1;
    Simulation sim(cfg, 1, 4);
    sim.hits[0]      = {230, 0, 26, 0};
    const auto first = sim.advance(256);
    REQUIRE(first.has_proposed_plan);
    sim.hits[0]       = {26, 204, 26, 0};
    const auto second = sim.commit(first.proposed_plan, 256);
    REQUIRE(second.has_proposed_plan);
    const auto* route = sim.rt.layer_view(0)->a2a_route_header_dev;
    REQUIRE(route[0].max_r == 2);
    CHECK(route[1].max_r == 1);
    (void)sim.commit(second.proposed_plan, 256);
    CHECK(route[0].max_r == 1);
    CHECK(route[1].max_r == 2);
    CHECK(sim.rt.stats().replicas_created == 2);
    CHECK(sim.rt.stats().replicas_evicted == 1);
    CHECK(validate_placement_invariants(sim.rt.placement(0)));
}

TEST_CASE("Unified mixed windows keep separate routing distributions and detect real drift") {
    EplbRuntimeConfig cfg;
    cfg.ep_size                    = 4;
    cfg.config.fast_window_steps   = 2;
    cfg.config.slow_window_steps   = 4;
    cfg.config.max_moves_per_layer = 1;
    // E/K=384 and n_split=7.6 put the threshold at 729.6 global tokens.
    Simulation sim(cfg, 1, 384);
    auto observe = [&](unsigned expert, unsigned tokens) {
        auto& h = sim.hits[0];
        std::ranges::fill(h, 0);
        h[expert] = tokens;
        return sim.advance(tokens);
    };
    for (unsigned i = 0; i < 2; ++i) {
        (void)observe(0, 512);
        const auto ack = observe(1, 1024);
        if (i == 1) {
            REQUIRE(ack.has_proposed_plan);
            const auto& plan = ack.proposed_plan;
            REQUIRE(plan.next_expert_owners[1].size() == 2);
            CHECK(plan.next_expert_owners[0].size() == 1);
            // A half-weighted Prefill split saves (1024 - 512) * (1 + beta),
            // with no effect on the disjoint Decode expert.
            CHECK(plan.expected_gain_us == doctest::Approx(.5 * 512 * 1.75));
        }
    }
    for (unsigned i = 0; i < 2; ++i) (void)observe(0, 512);
    for (unsigned i = 0; i < 2; ++i) (void)observe(1, 1024);
    CHECK(sim.rt.stats().fast_drifts == 0);
    CHECK(sim.rt.stats().last_drift_cosine == doctest::Approx(1.));
    for (unsigned i = 0; i < 2; ++i) (void)observe(2, 512);
    CHECK(sim.rt.stats().fast_drifts == 1);
}

TEST_CASE("Unified 40+3 layers ignore unobserved Prefill banks and scale draft work") {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("ninfer-eplb-mixed-" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    EplbRuntimeConfig cfg;
    cfg.ep_size                    = 4;
    cfg.config.mode                = EplbMode::On;
    cfg.config.calib_cache_dir     = dir;
    cfg.config.fast_window_steps   = 2;
    cfg.config.slow_window_steps   = 4;
    cfg.config.max_moves_per_layer = 1;
    int probes                     = 0;
    EplbRuntime rt(cfg, nullptr, std::make_unique<Channel>(), std::make_unique<Backend>(probes));
    std::vector<std::vector<U32>> hits;
    for (U32 i = 0; i < 43; ++i) {
        EplbLayerRegistration layer;
        layer.layer_id                 = i;
        layer.signature.global_experts = i < 40 ? 384 : 128;
        layer.signature.top_k          = 6;
        if (i >= 40) layer.top_k_override = 3;
        REQUIRE(rt.register_layer(layer) == i);
        hits.emplace_back(layer.signature.global_experts);
    }
    rt.finalize_and_calibrate();
    CHECK(probes == 2);
    for (U32 step = 1; step <= 4; ++step) {
        const auto tokens = step == 4 ? 192U : 1024U;
        std::vector<U32> valid(43, tokens);
        for (U32 i = 0; i < 40; ++i) std::ranges::fill(hits[i], tokens * 6 / 384);
        for (U32 i = 40; i < 43; ++i) {
            valid[i] = step == 4 ? 160 : 0;
            for (auto expert : {0U, 1U, 2U}) hits[i][expert] = valid[i];
        }
        rt.on_step_begin(step, tokens, {});
        rt.inject_observed_step_for_test(hits, valid, tokens);
        auto ack = rt.on_step_end(step);
        if (step != 4) continue;
        REQUIRE(ack.has_proposed_plan);
        CHECK(ack.proposed_plan.layer_id >= 40);
        CHECK(ack.proposed_plan.next_expert_owners.size() == 128);
        CHECK(ack.proposed_plan.expected_gain_us <= 160 * 1.75);
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("Token windows count capped invocations, respect four steps and allow step-only mode") {
    struct Case {
        U32 cap, budget, steps;
    };

    for (const auto [cap, budget, steps] :
         {Case{8192, 65536, 8}, Case{16384, 65536, 4}, Case{0, 65536, 4}, Case{8192, 0, 128}}) {
        EplbRuntimeConfig cfg;
        cfg.ep_size                    = 8;
        cfg.max_routed_tokens_per_call = cap;
        cfg.config.window_token_budget = budget;
        Simulation sim(cfg, 1, 16);
        sim.hits[0][0] = 262144;
        for (U32 step = 1; step <= steps; ++step) {
            const auto ack = sim.advance(262144);
            CHECK(sim.rt.stats().slow_windows == (step == steps ? 1 : 0));
            CHECK(ack.has_proposed_plan == (step == steps));
        }
    }
}

TEST_CASE("Replica gates use the prepared backend invocation size and retain their address") {
    for (U32 cap : {0U, 8192U, 16384U}) {
        EplbRuntimeConfig cfg;
        cfg.ep_size = 16;
        cfg.config.enable_calibration = false;
        cfg.max_routed_tokens_per_call = cap;
        EplbRuntime rt(cfg, nullptr, nullptr);
        EplbLayerRegistration layer;
        layer.signature.global_experts = 288;
        layer.signature.top_k = 8;
        (void)rt.register_layer(layer);
        rt.finalize_and_calibrate();
        const auto* gate = rt.layer_view(0)->global_active_tokens_dev;
        U32 step = 0;
        for (U32 tokens : {32U, 8192U, 262144U, 16384U, 64U}) {
            rt.on_step_begin(++step, tokens, {});
            CHECK(gate == rt.global_active_tokens_dev());
            CHECK(*gate == (cap ? std::min(tokens, cap) : tokens));
            (void)rt.on_step_end(step);
        }
    }
}

TEST_CASE("Poisson-unbiased fast drift ignores under-sampled single-hit noise on 512 experts") {
    EplbRuntimeConfig cfg;
    cfg.config.mode              = EplbMode::On;
    cfg.ep_size                  = 2;
    cfg.ep_rank                  = 0;
    cfg.config.fast_window_steps = 1;
    cfg.config.slow_window_steps = 2;
    cfg.config.enable_calibration = false;
    EplbRuntime rt(cfg, nullptr, std::make_unique<Channel>());
    EplbLayerRegistration reg;
    reg.layer_id                 = 0;
    reg.signature.global_experts = 512;
    reg.signature.top_k          = 8;
    (void)rt.register_layer(reg);
    rt.finalize_and_calibrate();
    // Establish slow EMA across uniform 512 experts (2 steps).
    std::vector<U32> base(512, 4);
    for (U32 step = 1; step <= 2; ++step) {
        rt.on_step_begin(step, 256, {});
        rt.inject_observed_step_for_test(std::array{base}, std::array{256U}, 256);
        (void)rt.on_step_end(step);
    }
    CHECK(rt.stats().slow_windows == 1);
    // Inject a sparse single-hit fast window (8 tokens hitting 64 distinct experts once each):
    // raw cosine is ~0.35 (< 0.72), yet bb == sum_b/N (pure shot noise), so fast drift must not fire.
    std::vector<U32> sparse(512, 0);
    for (U32 e = 0; e < 64; ++e) sparse[e] = 1;
    rt.on_step_begin(3, 8, {});
    rt.inject_observed_step_for_test(std::array{sparse}, std::array{8U}, 8);
    (void)rt.on_step_end(3);
    CHECK(rt.stats().fast_drifts == 0);
}

// Two independent runtime instances rendezvous in the same sequence as a blocking CPU collective.
struct Rendezvous {
    std::barrier<> barrier{2};
    std::array<MemorySpan, 2> buffers{};
};

struct PairGroup final : comm::CollectiveGroup {
    Rendezvous& peers;
    U32 me;

    PairGroup(Rendezvous& p, U32 rank) : peers(p), me(rank) {}

    std::string_view backend_name() const noexcept override { return "cpu-test"; }

    model::GroupId group_id() const noexcept override { return 0; }

    U32 rank() const noexcept override { return me; }

    U32 size() const noexcept override { return 2; }

    StreamDomain stream_domain() const noexcept override { return StreamDomain::Compute; }

    Locality locality() const noexcept override { return {}; }

    model::GroupFabricProfile fabric_profile() const noexcept override {
        return model::GroupFabricProfile::Unknown;
    }

    comm::SymmetricWindowHandle register_window(MemorySpan) override { return {}; }

    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    void exchange(std::span<const comm::PeerTransfer>, const ExecutionView*,
                  comm::CommExecutionHint) override {
        FAIL("unexpected exchange");
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                             comm::CommExecutionHint) override {
        FAIL("unexpected all-to-all");
    }

    void enqueue(const comm::CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                 const ExecutionView*, comm::CommExecutionHint) override {
        if (call.operation == comm::Collective::AllGather) {
            CHECK(call.dtype == DType::U32);
            CHECK(destination.bytes == 2 * source.bytes);
            peers.buffers[me] = {const_cast<std::byte*>(source.data), source.bytes, source.kind,
                                 source.device_id};
            peers.barrier.arrive_and_wait();
            std::memcpy(destination.data, peers.buffers[0].data, source.bytes);
            std::memcpy(destination.data + source.bytes, peers.buffers[1].data, source.bytes);
            peers.barrier.arrive_and_wait();
            return;
        }
        if (source.data != destination.data)
            std::memcpy(destination.data, source.data, source.bytes);
        peers.buffers[me] = destination;
        peers.barrier.arrive_and_wait();
        if (!me) {
            auto& a = peers.buffers[0];
            auto& b = peers.buffers[1];
            CHECK(call.dtype == DType::U32);
            CHECK(a.bytes == b.bytes);
            if (call.operation == comm::Collective::AllReduce) {
                auto* x = reinterpret_cast<U32*>(a.data);
                auto* y = reinterpret_cast<U32*>(b.data);
                for (std::size_t i = 0; i < call.count; ++i) x[i] += y[i];
            } else
                CHECK(call.operation == comm::Collective::Broadcast);
            std::memcpy(b.data, a.data, a.bytes);
        }
        peers.barrier.arrive_and_wait();
    }
};

TEST_CASE(
    "EP leader calibrates once and uses remote hits across noncoincident fast and slow windows") {
    Rendezvous peers;
    const auto dir =
        std::filesystem::temp_directory_path() / ("ninfer-eplb-pair-" + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    std::array<int, 2> calls{};
    std::array<EplbAckState, 2> acks{};
    std::array<CalibratedCurve, 2> curves{};
    auto run = [&](U32 r, bool calibrate) {
        EplbRuntimeConfig cfg;
        cfg.ep_rank                    = r;
        cfg.ep_size                    = 2;
        cfg.config.mode                = EplbMode::On;
        cfg.config.fast_window_steps   = 2;
        cfg.config.slow_window_steps   = 3;
        cfg.config.max_moves_per_layer = 1;
        cfg.config.calib_cache_dir     = dir;
        cfg.config.enable_calibration = calibrate;
        PairGroup group(peers, r);
        EplbRuntime rt(cfg, &group, std::make_unique<Channel>(),
                       std::make_unique<Backend>(calls[r]));
        EplbLayerRegistration reg;
        reg.signature.global_experts = 16;
        reg.signature.top_k          = 1;
        reg.signature.slot_bytes     = 4096;
        (void)rt.register_layer(reg);
        rt.finalize_and_calibrate();
        curves[r] = rt.curve(0);
        for (U32 step = 1; step <= 3; ++step) {
            rt.on_step_begin(step, 64, {});
            std::array<std::vector<U32>, 1> hits{std::vector<U32>(16)};
            if (r)
                hits[0][3] = 48;
            else
                for (auto& v : hits[0]) v = 1;
            rt.inject_observed_step_for_test(hits, std::array{r ? 48U : 16U}, 64);
            bool pending = false;
            acks[r] = rt.on_step_end(step, nullptr, &pending);
            CHECK_FALSE(acks[r].has_proposed_plan);
            if (pending) rt.finish_window(acks[r]);
        }
    };
    // Empty cache, first cold probe, then cache-only reuse with no further probe.
    for (const auto& [calibrate, expected_probes] :
         {std::pair{false, 0}, std::pair{true, 1}, std::pair{false, 1}}) {
        std::jthread peer(run, 1, calibrate);
        run(0, calibrate);
        peer.join();
        CHECK(calls[1] == 0);
        CHECK(curves[0].t_hat == curves[1].t_hat);
        CHECK_FALSE(acks[1].has_proposed_plan);
        CHECK(calls[0] == expected_probes);
        if (expected_probes == 0) {
            CHECK_FALSE(curves[0].valid());
            CHECK_FALSE(acks[0].has_proposed_plan);
            continue;
        }
        REQUIRE(acks[0].has_proposed_plan);
        CHECK(acks[0].proposed_plan.next_expert_owners[3].size() == 2);
        CHECK(acks[0].proposed_plan.next_expert_t_wake[3] == 16);
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("Pipelined steps wait for LaunchPlan without dropping queued layers") {
    EplbRuntimeConfig cfg;
    cfg.ep_size                    = 4;
    cfg.config.mode                = EplbMode::On;
    cfg.config.extra_slots_per_rank = 1;
    cfg.config.fast_window_steps   = 2;
    cfg.config.slow_window_steps   = 2;
    cfg.config.max_moves_per_layer = 4;
    cfg.config.slot_tax_us_override = 10.0;
    cfg.config.calib_cache_dir =
        std::filesystem::temp_directory_path() / ("ninfer-eplb-pipe-" + std::to_string(getpid()));
    std::filesystem::remove_all(cfg.config.calib_cache_dir);
    int calls = 0;
    EplbRuntime rt(cfg, nullptr, std::make_unique<Channel>(), std::make_unique<Backend>(calls));
    for (U32 l = 0; l < 2; ++l) {
        EplbLayerRegistration reg;
        reg.layer_id                 = l;
        reg.signature.global_experts = 16;
        reg.signature.top_k          = 1;
        reg.signature.slot_bytes     = 4096;
        (void)rt.register_layer(reg);
    }
    rt.finalize_and_calibrate();
    std::vector<std::vector<U32>> hits(2, std::vector<U32>(16, 1U));
    hits[0][0] = 64;
    hits[1][1] = 48;
    const std::array<U32, 2> valid{80U, 64U};
    EplbAckState ack1;
    for (U32 step = 1; step <= 2; ++step) {
        rt.on_step_begin(step, 128, {});
        rt.inject_observed_step_for_test(hits, valid, 128);
        ack1 = rt.on_step_end(step);
    }
    REQUIRE(ack1.has_proposed_plan);
    const auto first_plan = ack1.proposed_plan;
    CHECK(first_plan.layer_id == 0U);

    // Simulate a second in-flight step retiring before LaunchPlan arrives for first_plan.
    rt.on_step_begin(3, 128, {});
    rt.inject_observed_step_for_test(hits, valid, 128);
    const auto overlap_ack = rt.on_step_end(3);
    CHECK_FALSE(overlap_ack.has_proposed_plan);

    // Deliver LaunchPlan, complete transfer, commit, then confirm layer 1 is still intact.
    EplbStepDirective launch{};
    launch.ep_group_id     = cfg.ep_group_id;
    launch.launch_plan_id  = first_plan.plan_id;
    launch.has_launch_plan = true;
    launch.launch_plan     = first_plan;
    rt.on_step_begin(4, 128, std::span(&launch, 1));
    rt.inject_observed_step_for_test(hits, valid, 128);
    auto ready_ack = rt.on_step_end(4);
    for (U32 s = 5; !ready_ack.ready_plan_id && s < 10; ++s) {
        rt.on_step_begin(s, 128, {});
        rt.inject_observed_step_for_test(hits, valid, 128);
        ready_ack = rt.on_step_end(s);
    }
    REQUIRE(ready_ack.ready_plan_id == first_plan.plan_id);
    EplbStepDirective commit{};
    commit.ep_group_id    = cfg.ep_group_id;
    commit.commit_plan_id = first_plan.plan_id;
    rt.on_step_begin(10, 128, std::span(&commit, 1));
    rt.inject_observed_step_for_test(hits, valid, 128);
    const auto ack2 = rt.on_step_end(10);
    REQUIRE(ack2.has_proposed_plan);
    CHECK(ack2.proposed_plan.layer_id == 1U);
    CHECK(rt.stats().plans_proposed == 2U);
    std::filesystem::remove_all(cfg.config.calib_cache_dir);
}

TEST_CASE("Adjacent EP groups calibrate concurrently over a shared bootstrap exchange") {
    struct SharedBootstrapExchange {
        struct Slot {
            U32 expected = 0;
            std::vector<std::vector<std::byte>> payloads;
            std::vector<bool> present;
            U32 arrived   = 0;
            U32 completed = 0;
        };
        std::mutex mu;
        std::condition_variable cv;
        std::unordered_map<U32, Slot> slots;

        std::vector<std::vector<std::byte>> exchange(U32 id, U32 count, U32 rank,
                                                     std::span<const std::byte> local, int) {
            std::unique_lock lock(mu);
            auto& slot = slots[id];
            if (slot.expected == 0) {
                slot.expected = count;
                slot.payloads.resize(count);
                slot.present.assign(count, false);
            }
            if (slot.expected != count || rank >= count || slot.present[rank]) {
                throw std::runtime_error("bootstrap exchange collision on id=" + std::to_string(id));
            }
            slot.present[rank].flip();
            slot.payloads[rank].assign(local.begin(), local.end());
            if (++slot.arrived == slot.expected) cv.notify_all();
            cv.wait(lock, [&] { return slot.arrived == slot.expected; });
            auto out = slot.payloads;
            if (++slot.completed == slot.expected) slots.erase(id);
            return out;
        }
    };

    struct DelayedBackend final : LayerCurveCalibrator {
        double base_us = 1.0;
        int delay_ms   = 0;
        DelayedBackend(double base, int delay) : base_us(base), delay_ms(delay) {}
        CalibratedCurve calibrate(const EplbLayerRegistration&, U32) override {
            if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            CalibratedCurve c;
            for (std::size_t i = 0; i < c.xs.size(); ++i)
                c.t_hat[i] = base_us + 0.1 * c.xs[i];
            c.n_split    = 32.0;
            c.tail_slope = 0.1;
            c.t_fixed_0  = 2.0;
            c.alpha_T    = 0.01;
            return c;
        }
    };

    SharedBootstrapExchange bootstrap;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("ninfer-eplb-multi-gid-" + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    std::array<std::array<CalibratedCurve, 2>, 2> curves{};
    std::atomic<bool> failed{false};
    std::string err_msg;
    std::mutex err_mu;

    auto run_rank = [&](U32 gid, U32 ep_rank) {
        try {
            EplbRuntimeConfig cfg;
            cfg.ep_group_id              = gid;
            cfg.ep_rank                  = ep_rank;
            cfg.ep_size                  = 2;
            cfg.config.mode              = EplbMode::On;
            cfg.config.calib_cache_dir   = dir / ("g" + std::to_string(gid));
            cfg.config.enable_calibration = true;
            cfg.endpoint_exchange        = [&](U32 id, U32 count, U32 rank,
                                        std::span<const std::byte> local, int timeout_ms) {
                return bootstrap.exchange(id, count, rank, local, timeout_ms);
            };
            // Group 0 leader pauses during calibration while group 1 enters concurrently,
            // guaranteeing overlap between group 0's broadcast and group 1's entry barrier.
            EplbRuntime rt(cfg, nullptr, std::make_unique<Channel>(),
                           std::make_unique<DelayedBackend>(gid == 0 ? 5.0 : 11.0,
                                                            gid == 0 && ep_rank == 0 ? 25 : 0));
            EplbLayerRegistration reg;
            reg.signature.global_experts = 16;
            reg.signature.top_k          = 1;
            reg.signature.slot_bytes     = 4096;
            (void)rt.register_layer(reg);
            rt.finalize_and_calibrate();
            curves[gid][ep_rank] = rt.curve(0);
        } catch (const std::exception& ex) {
            std::lock_guard lock(err_mu);
            failed.store(true);
            err_msg = ex.what();
        }
    };

    std::vector<std::jthread> threads;
    threads.emplace_back(run_rank, 0, 0);
    threads.emplace_back(run_rank, 0, 1);
    threads.emplace_back(run_rank, 1, 0);
    threads.emplace_back(run_rank, 1, 1);
    threads.clear();

    INFO(err_msg);
    REQUIRE_FALSE(failed.load());
    CHECK(curves[0][0].t_hat[0] == doctest::Approx(5.1));
    CHECK(curves[0][1].t_hat == curves[0][0].t_hat);
    CHECK(curves[1][0].t_hat[0] == doctest::Approx(11.1));
    CHECK(curves[1][1].t_hat == curves[1][0].t_hat);
    std::filesystem::remove_all(dir);
}
} // namespace
