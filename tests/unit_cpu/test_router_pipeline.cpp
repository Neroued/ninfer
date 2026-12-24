#include "ninfer/router/replica_router.h"

#include <doctest.h>

namespace {
using namespace ninfer::router;

TEST_CASE("An idle prefill replica still pays for cache misses after tagged queue departures") {
    ReplicaRouter router({.pd_handoff_overhead_ms = 0.0});
    ReplicaTelemetry t;
    t.prefill_ms_per_token = 0.025;
    DiscoveredEndpoint ep;
    ep.model_id     = "m";
    ep.instance_id  = "cold";
    ep.role         = ninfer::ServingRole::PrefillOnly;
    const auto slot = router.register_instance(ep, t);
    ep.instance_id  = "cached";
    (void)router.register_instance(ep, t);
    ep.instance_id = "d";
    ep.role        = ninfer::ServingRole::DecodeOnly;
    (void)router.register_instance(ep, t);

    const PrefillDispatch tag{7, 1};
    router.reserve_prefill(slot, 1024, {}, tag);
    for (const auto queued : {768U, 512U, 256U, 0U}) {
        ++t.sample_seq;
        t.active_requests       = queued ? 1 : 0;
        t.queued_prefill_tokens = queued;
        router.update_telemetry("cold", t, std::span(&tag, 1));
    }

    RouteRequest req;
    req.model_id      = "m";
    req.prompt_tokens = 128;
    req.block_tokens  = 64;
    const ninfer::Hash128 key{1, 2};
    req.prefix_keys = std::span(&key, 1);
    const auto miss = router.route(req);
    REQUIRE(miss.mode == RouteMode::DisaggregatedPd);
    CHECK(miss.prefill_slot == slot);
    CHECK(miss.estimated_cost_ms == doctest::Approx(3.2));

    const ninfer::context::PrefixDelta hit{1, ninfer::context::PrefixDeltaKind::Add,
                                           ninfer::context::StorageTier::Device, key};
    router.apply_prefix_deltas("cached", std::span(&hit, 1));
    const auto cached = router.route(req);
    REQUIRE(cached.mode == RouteMode::DisaggregatedPd);
    CHECK(cached.prefill_instance_id == "cached");
    CHECK(cached.prefill_cached_blocks == 1);
    CHECK(cached.estimated_cost_ms == doctest::Approx(1.6));

    // A delayed heartbeat cannot replace the current service rate.
    --t.sample_seq;
    t.prefill_ms_per_token = 0.001;
    router.update_telemetry("cold", t);
    CHECK(router.route(req).prefill_instance_id == "cached");
}

TEST_CASE("Identical unified replicas split cold and shared-prefix bursts before telemetry") {
    for (bool cached : {false, true}) {
        ReplicaRouter router;
        ReplicaTelemetry t;
        t.device_avail_bytes = 1ULL << 30;
        DiscoveredEndpoint ep;
        ep.model_id = "m";
        ep.role = ninfer::ServingRole::Unified;
        std::vector<ninfer::Hash128> keys;
        for (unsigned i = 1; i <= 104704 / 64; ++i) keys.push_back({i, 1});
        for (const auto* name : {"p0", "p1"}) {
            ep.instance_id = name;
            (void)router.register_instance(ep, t);
            if (cached) {
                std::vector<ninfer::context::PrefixDelta> deltas;
                for (const auto& key : keys)
                    deltas.push_back({deltas.size() + 1, ninfer::context::PrefixDeltaKind::Add,
                                      ninfer::context::StorageTier::Device, key});
                router.apply_prefix_deltas(name, deltas);
            }
        }
        RouteRequest req;
        req.model_id = "m";
        req.prompt_tokens = 112640;
        req.block_tokens = 64;
        req.prefix_keys = keys;
        int balance = 0;
        for (unsigned i = 1; i <= 38; ++i) {
            const auto dec = router.route(req);
            REQUIRE(dec.mode == RouteMode::DirectUnified);
            CHECK(dec.prefill_cached_blocks == (cached ? keys.size() : 0));
            balance += dec.prefill_instance_id == "p0" ? 1 : -1;
            CHECK(std::abs(balance) <= 1);
            router.reserve_prefill(dec.prefill_slot,
                                   req.prompt_tokens - dec.prefill_cached_blocks * req.block_tokens,
                                   std::nullopt, {});
            router.reserve_decode(dec.decode_slot, 0, 0);
        }
    }
}
TEST_CASE("Unified bursts tolerate skewed telemetry and untagged queue history") {
    for (bool history : {false, true}) {
        ReplicaRouter router;
        ReplicaTelemetry t;
        t.device_avail_bytes = 1ULL << 30;
        DiscoveredEndpoint ep;
        ep.model_id = "m";
        ep.role = ninfer::ServingRole::Unified;
        for (const auto* name : {"p0", "p1"}) {
            ep.instance_id = name;
            (void)router.register_instance(ep, t);
        }
        if (history) {
            // Previously cached long prompts can also have 8K left per request.
            for (auto queued : {32768U, 24576U, 16384U, 0U}) {
                ++t.sample_seq;
                t.queued_prefill_tokens = queued;
                t.active_requests = queued ? 4 : 0;
                router.update_telemetry("p0", t);
            }
        }
        RouteRequest req;
        req.model_id = "m";
        req.prompt_tokens = 8192;
        unsigned first = 0;
        for (unsigned i = 0; i < 8; ++i) {
            if (i == 4) {
                // Only one worker has reported its two running reservations.
                ++t.sample_seq;
                t.active_requests = 2;
                t.queued_prefill_tokens = 2 * req.prompt_tokens;
                router.update_telemetry("p0", t);
            }
            const auto d = router.route(req);
            REQUIRE(d.mode == RouteMode::DirectUnified);
            first += d.prefill_instance_id == "p0";
            router.reserve_prefill(d.prefill_slot, req.prompt_tokens, {}, {});
            router.reserve_decode(d.decode_slot, 0, 0);
        }
        CHECK(first == 4);
    }
}
TEST_CASE("Reporting reservations midway through a unified burst does not consume capacity twice") {
    ReplicaRouter router;
    ReplicaTelemetry t;
    t.device_avail_bytes = 1ULL << 30;
    t.max_prefill_concurrency = 32;
    DiscoveredEndpoint ep;
    ep.model_id = "m";
    ep.role = ninfer::ServingRole::Unified;
    for (const auto* name : {"p0", "p1"}) {
        ep.instance_id = name;
        (void)router.register_instance(ep, t);
    }
    RouteRequest req;
    req.model_id = "m";
    req.prompt_tokens = 7936;
    unsigned first = 0;
    for (unsigned i = 0; i < 2 * t.max_prefill_concurrency; ++i) {
        if (i == t.max_prefill_concurrency) {
            const auto before = router.route(req);
            REQUIRE(before.prefill_instance_id == "p0");
            t.active_requests = i / 2;
            t.queued_prefill_tokens = req.prompt_tokens * t.active_requests;
            ++t.sample_seq;
            router.update_telemetry("p0", t);
            const auto after = router.route(req);
            REQUIRE(after.prefill_instance_id == "p0");
            CHECK(after.estimated_cost_ms == doctest::Approx(before.estimated_cost_ms));
        }
        const auto d = router.route(req);
        REQUIRE(d.mode == RouteMode::DirectUnified);
        first += d.prefill_instance_id == "p0";
        router.reserve_prefill(d.prefill_slot, req.prompt_tokens, {}, {});
        router.reserve_decode(d.decode_slot, 0, 0);
        if (i == 37) CHECK(first == 19);
    }
    CHECK(first == t.max_prefill_concurrency);
    CHECK(router.route(req).mode == RouteMode::Rejected);
}
} // namespace
