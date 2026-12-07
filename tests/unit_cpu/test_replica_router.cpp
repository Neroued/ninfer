#include "ninfer/router/replica_router.h"

#include <doctest.h>

#include <array>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::router;
using namespace ninfer::context;
using ninfer::Hash128;
using ninfer::Locality;
using ninfer::ServingRole;

TEST_CASE("ShardedPrefixIndex 1024-shard 64B atomic bitmap handles concurrent read/write and slot "
          "clear") {
    ShardedPrefixIndex idx(1024);

    // 4 writer threads + 2 reader threads concurrently hammering overlapping keys across slots
    // 0..63.
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (std::uint32_t k = 0; k < 500; ++k) {
                const Hash128 key{k, static_cast<std::uint64_t>(k * 31)};
                idx.set_present(static_cast<std::uint32_t>(t * 10 + (k % 10)), key,
                                StorageTier::Device);
                idx.set_present(static_cast<std::uint32_t>(t * 10 + (k % 10)), key,
                                StorageTier::Host);
            }
        });
    }
    for (int r = 0; r < 2; ++r) {
        threads.emplace_back([&]() {
            std::vector<Hash128> keys;
            for (std::uint32_t k = 0; k < 100; ++k) keys.push_back(Hash128{k, k * 31});
            std::array<std::uint32_t, 64> dev{};
            std::array<std::uint32_t, 64> host{};
            for (int i = 0; i < 50; ++i) {
                dev.fill(0);
                host.fill(0);
                idx.score_keys(keys, dev, host);
            }
        });
    }
    for (auto& th : threads) th.join();

    CHECK(idx.total_entries() == 500);
    // Clear slot 0 -> its hits drop to 0 while slot 1 stays intact.
    idx.clear_slot(0);
    const Hash128 k0{0, 0};
    std::array<std::uint32_t, 16> dev{};
    std::array<std::uint32_t, 16> host{};
    idx.score_keys(std::span(&k0, 1), dev, host);
    CHECK(dev[0] == 0);
    CHECK(host[0] == 0);
}

TEST_CASE("ReplicaRouter enforces single-instance feasible KV gate (rejects sum-only illusion)") {
    ReplicaRouter router;

    // Two Decode instances each with 400 MiB free (sum = 800 MiB), but request needs 600 MiB!
    // Must REJECT (never fall for sum(free) >= need!).
    ReplicaTelemetry p_tel;
    p_tel.device_avail_bytes = 2ULL * 1024 * 1024 * 1024;
    (void)router.register_instance(
        DiscoveredEndpoint{
            "p0", 1, "127.0.0.1", 8001, ServingRole::PrefillOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        p_tel);

    ReplicaTelemetry d_tel;
    d_tel.device_avail_bytes = 400ULL * 1024 * 1024;
    (void)router.register_instance(
        DiscoveredEndpoint{
            "d0", 1, "127.0.0.1", 8002, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        d_tel);
    (void)router.register_instance(
        DiscoveredEndpoint{
            "d1", 1, "127.0.0.1", 8003, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        d_tel);

    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 4096;
    req.estimated_kv_bytes = 600ULL * 1024 * 1024;

    const auto dec = router.route(req);
    CHECK(dec.mode == RouteMode::Rejected);

    // Enable SparseDemand with 2 GiB Host on d1 -> now d1 is individually feasible!
    d_tel.supports_sparse_demand = true;
    d_tel.host_avail_bytes       = 2ULL * 1024 * 1024 * 1024;
    router.update_telemetry("d1", d_tel);

    const auto dec2 = router.route(req);
    CHECK(dec2.mode == RouteMode::DisaggregatedPd);
    CHECK(dec2.decode_instance_id == "d1");
}

TEST_CASE("ReplicaRouter joint cost honors Locality, importing_bytes queueing, warming dedup, and "
          "ITL SLO bypass") {
    ReplicaRouterConfig cfg;
    cfg.decode_itl_slo_ms = 30.0;
    ReplicaRouter router(cfg);

    ReplicaTelemetry ok_tel;
    ok_tel.device_avail_bytes = 10ULL * 1024 * 1024 * 1024;

    // P0 on clique 0, P1 on clique 1; D0 on clique 0, D1 on clique 1.
    const auto p0 = router.register_instance(
        DiscoveredEndpoint{
            "p0", 1, "127.0.0.1", 9001, ServingRole::PrefillOnly, "qwen4", {}, {0, 0, 0, 0}, 0, ""},
        ok_tel);
    const auto p1 = router.register_instance(
        DiscoveredEndpoint{
            "p1", 1, "127.0.0.1", 9002, ServingRole::PrefillOnly, "qwen4", {}, {1, 0, 1, 0}, 0, ""},
        ok_tel);
    const auto d0 = router.register_instance(
        DiscoveredEndpoint{
            "d0", 1, "127.0.0.1", 9003, ServingRole::DecodeOnly, "qwen4", {}, {0, 0, 0, 0}, 0, ""},
        ok_tel);
    const auto d1 = router.register_instance(
        DiscoveredEndpoint{
            "d1", 1, "127.0.0.1", 9004, ServingRole::DecodeOnly, "qwen4", {}, {1, 0, 1, 0}, 0, ""},
        ok_tel);

    // 1. Prefix warming on p1 attracts concurrent identical-prefix request to (p1, d1) same clique!
    const Hash128 k1{111, 222};
    router.reserve_prefill(p1, 512, k1);

    RouteRequest req;
    req.model_id           = "qwen4";
    req.prompt_tokens      = 512;
    req.block_tokens       = 64;
    req.bytes_per_kv_block = 1024 * 1024;
    req.estimated_kv_bytes = 8ULL * 1024 * 1024;
    req.prefix_keys        = std::span(&k1, 1);

    // Clear p1's queued penalty after warming test or check d1 locality affinity:
    router.release_prefill(p1, 512, std::nullopt); // Keep warming refcount without queued tokens!
    const auto dec1 = router.route(req);
    CHECK(dec1.mode == RouteMode::DisaggregatedPd);
    CHECK(dec1.prefill_slot == p1);
    CHECK(dec1.decode_slot == d1); // Same-clique affinity!

    // 2. Heavy importing_bytes on d1 pushes Decode to d0 (avoiding transfer queue congestion)!
    router.reserve_decode(d1, 8ULL * 1024 * 1024, 2ULL * 1024 * 1024 * 1024);
    const auto dec2 = router.route(req);
    CHECK(dec2.mode == RouteMode::DisaggregatedPd);
    CHECK(dec2.decode_slot == d0);
    router.finish_decode_import(d1, 2ULL * 1024 * 1024 * 1024);
    router.release_decode(d1, 8ULL * 1024 * 1024);
    router.release_prefill(p1, 0, k1);

    // 3. Adaptive Unified Bypass: healthy Unified with low ITL wins short request over P->D;
    //    when Unified decode_step_ms exceeds decode_itl_slo_ms (30 ms), bypass backs off to P->D!
    ReplicaTelemetry u_tel = ok_tel;
    u_tel.decode_step_ms   = 12.0; // Under 30 ms SLO!
    (void)router.register_instance(
        DiscoveredEndpoint{
            "u0", 1, "127.0.0.1", 9005, ServingRole::Unified, "qwen4", {}, {0, 0, 0, 0}, 0, ""},
        u_tel);
    const auto dec3 = router.route(req);
    CHECK(dec3.mode == RouteMode::DirectUnified);
    CHECK(dec3.prefill_instance_id == "u0");

    u_tel.decode_step_ms = 45.0; // Over 30 ms SLO -> protect Decode ITL, offload to P->D!
    router.update_telemetry("u0", u_tel);
    const auto dec4 = router.route(req);
    CHECK(dec4.mode == RouteMode::DisaggregatedPd);
    (void)p0;
}

} // namespace
