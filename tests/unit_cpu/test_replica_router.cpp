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

TEST_CASE("ShardedPrefixIndex apply_delta keeps Device bit on Write-Back Add(Host) and clears on DemoteToHost") {
    ShardedPrefixIndex idx(64);
    const Hash128 k_wb{101, 202};
    const Hash128 k_drop{303, 404};

    idx.apply_delta(0, ninfer::context::PrefixDelta{1, ninfer::context::PrefixDeltaKind::Add,
                                                    StorageTier::Device, k_wb});
    idx.apply_delta(0, ninfer::context::PrefixDelta{2, ninfer::context::PrefixDeltaKind::Add,
                                                    StorageTier::Host, k_wb});
    idx.apply_delta(0, ninfer::context::PrefixDelta{3, ninfer::context::PrefixDeltaKind::Add,
                                                    StorageTier::Device, k_drop});
    idx.apply_delta(0, ninfer::context::PrefixDelta{4, ninfer::context::PrefixDeltaKind::DemoteToHost,
                                                    StorageTier::Host, k_drop});

    std::array<std::uint32_t, 4> dev{};
    std::array<std::uint32_t, 4> host{};
    // Write-Back keeps k_wb hot on Device (host_hits counts host-only blocks: host & ~dev).
    idx.score_keys(std::span(&k_wb, 1), dev, host);
    CHECK(dev[0] == 1);
    CHECK(host[0] == 0);

    // Subsequent Device eviction exposes the Host mirror written during Write-Back.
    idx.apply_delta(0, ninfer::context::PrefixDelta{5, ninfer::context::PrefixDeltaKind::Remove,
                                                    StorageTier::Device, k_wb});
    dev.fill(0);
    host.fill(0);
    idx.score_keys(std::span(&k_wb, 1), dev, host);
    CHECK(dev[0] == 0);
    CHECK(host[0] == 1);

    dev.fill(0);
    host.fill(0);
    idx.score_keys(std::span(&k_drop, 1), dev, host);
    CHECK(dev[0] == 0);
    CHECK(host[0] == 1);
}

TEST_CASE("Exact prefixes stop at the first approximate-only key and recover after upgrades") {
    ShardedPrefixIndex index;
    const std::array keys{Hash128{1, 2}, Hash128{2, 3}, Hash128{3, 4}};
    constexpr unsigned slot = 299;
    for (auto key : keys) index.set_present(slot, key, StorageTier::Device);
    CHECK(index.approx_only_entries() == 0);
    const auto score = [&](bool exact) {
        std::array<std::uint32_t, 300> dev{}, host{};
        index.score_prefix_keys(keys, dev, host, exact);
        return std::pair{dev[slot], host[slot]};
    };
    index.apply_delta(slot, {1, PrefixDeltaKind::Add, StorageTier::Device, keys[1],
                             KvProvenance::ApproxEncoderReplay});
    CHECK(index.approx_only_entries() == 1);
    CHECK(score(false) == std::pair{3U, 0U});
    CHECK(score(true) == std::pair{1U, 0U});
    index.set_present(slot, keys[1], StorageTier::Host);
    CHECK(score(true) == std::pair{2U, 1U});
    index.clear_present(slot, keys[1], StorageTier::Host);
    CHECK(score(true) == std::pair{1U, 0U});
    index.set_present(slot, keys[1], StorageTier::Device);
    CHECK(score(true) == std::pair{3U, 0U});
    CHECK(index.approx_only_entries() == 0);
    index.set_present(slot, keys[1], StorageTier::Device, KvProvenance::ApproxEncoderReplay);
    index.clear_slot(slot);
    CHECK(index.approx_only_entries() == 0);
}

TEST_CASE("Exact SWA requires a compatible pool even on late binding") {
    ReplicaRouter router;
    DiscoveredEndpoint p;
    p.instance_id              = "encoder";
    p.role                     = ServingRole::PrefillOnly;
    p.pd_handoff_mode          = ninfer::model::PdHandoffMode::EncoderBridge;
    p.supports_exact_swa       = false;
    p.extra_decode_tail_tokens = 134;
    auto d                     = p;
    d.instance_id              = "tail";
    d.role                     = ServingRole::DecodeOnly;
    ReplicaTelemetry tel;
    tel.device_avail_bytes   = 1ULL << 30;
    tel.prefill_ms_per_token = .1;
    const auto id            = router.register_instance(p, tel);
    (void)router.register_instance(d, tel);
    RouteRequest req;
    req.prompt_tokens = 150;
    const auto pd     = router.route(req);
    REQUIRE(pd.mode == RouteMode::DisaggregatedPd);
    CHECK(pd.estimated_cost_ms >= 28.4);
    req.require_exact_swa = true;
    const auto reject     = router.route(req);
    CHECK(reject.reject_kind == RouteRejectKind::UnsupportedCapability);
    CHECK_FALSE(reject.transient_overload);
    req.fixed_prefill_slot = id;
    CHECK(router.route(req).mode == RouteMode::Rejected);
    req.fixed_prefill_slot.reset();
    DiscoveredEndpoint u;
    u.instance_id = "exact";
    (void)router.register_instance(u, tel);
    CHECK(router.route(req).prefill_instance_id == "exact");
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

    // Provide 2 GiB HostDirect KV capacity on d1 -> now d1 is individually feasible!
    d_tel.host_avail_bytes = 2ULL * 1024 * 1024 * 1024;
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

TEST_CASE("ReplicaRouter scales beyond 256 slots (512+ instances), enforces strict contiguous prefix scoring, evictable KV, and lock-free concurrent routing") {
    ReplicaRouterConfig cfg;
    cfg.max_slots = 1024;
    ReplicaRouter router(cfg);

    ReplicaTelemetry base_tel;
    base_tel.device_avail_bytes = 2ULL * 1024 * 1024 * 1024;
    base_tel.decode_step_ms     = 8.0;

    // 1. Register 520 instances (> 256 old hard cap!).
    for (std::uint32_t i = 0; i < 260; ++i) {
        (void)router.register_instance(
            DiscoveredEndpoint{"p-" + std::to_string(i), 1, "127.0.0.1",
                               static_cast<std::uint16_t>(10000 + i), ServingRole::PrefillOnly,
                               "scale-m", {}, {i / 8, i / 8, 0, 0}, 0, ""},
            base_tel);
        (void)router.register_instance(
            DiscoveredEndpoint{"d-" + std::to_string(i), 1, "127.0.0.1",
                               static_cast<std::uint16_t>(20000 + i), ServingRole::DecodeOnly,
                               "scale-m", {}, {i / 8, i / 8, 0, 0}, 0, ""},
            base_tel);
    }
    const auto high_slot = router.slot_of("p-259");
    REQUIRE(high_slot.has_value());
    CHECK(*high_slot >= 256U);

    // 2. Strict contiguous prefix scoring: slot 510 has block0+block1; slot 512 has ONLY block1!
    const Hash128 b0{10, 100};
    const Hash128 b1{20, 200};
    const std::array<Hash128, 2> pkeys{b0, b1};
    const auto p255_slot = *router.slot_of("p-255");
    const auto p259_slot = *router.slot_of("p-259");
    router.prefix_index().set_present(p255_slot, b0, StorageTier::Device);
    router.prefix_index().set_present(p255_slot, b1, StorageTier::Device);
    router.prefix_index().set_present(p259_slot, b1, StorageTier::Device); // Missing b0!

    std::vector<std::uint32_t> dev(600, 0), host(600, 0);
    router.prefix_index().score_prefix_keys(pkeys, dev, host);
    CHECK(dev[p255_slot] == 2);
    CHECK(dev[p259_slot] == 0); // Gap at block 0 zeroes subsequent block hits!

    RouteRequest req;
    req.model_id           = "scale-m";
    req.prompt_tokens      = 128;
    req.block_tokens       = 64;
    req.bytes_per_kv_block = 1024 * 1024;
    req.estimated_kv_bytes = 2ULL * 1024 * 1024;
    req.prefix_keys        = pkeys;
    const auto dec = router.route(req);
    CHECK(dec.mode == RouteMode::DisaggregatedPd);
    CHECK(dec.prefill_instance_id == "p-255");
    CHECK(dec.prefill_cached_blocks == 2);

    // 3. Concurrent lock-free readers + reservation churn + remove_instance (TSan torture!).
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            for (int iter = 0; iter < 40; ++iter) {
                const auto d = router.route(req);
                if (d.mode == RouteMode::DisaggregatedPd) {
                    router.reserve_prefill(d.prefill_slot, 64, b1);
                    router.reserve_decode(d.decode_slot, 1024 * 1024, 1024 * 1024);
                    router.observe_transfer(d.prefill_slot, d.decode_slot, 1024 * 1024, 1.0 + t);
                    router.finish_decode_import(d.decode_slot, 1024 * 1024);
                    router.release_decode(d.decode_slot, 1024 * 1024);
                    router.release_prefill(d.prefill_slot, 64, b1);
                }
            }
        });
    }
    CHECK(router.remove_instance("p-259"));
    for (auto& th : workers) th.join();
    CHECK_FALSE(router.slot_of("p-259").has_value());

    // 4. device_evictable_bytes counts toward feasible KV & Prefill KV capacity gate rejects 0-KV Prefill.
    ReplicaRouter r2;
    ReplicaTelemetry zero_kv;
    zero_kv.device_avail_bytes = 0;
    zero_kv.device_evictable_bytes = 0;
    (void)r2.register_instance(
        DiscoveredEndpoint{"p-zero", 1, "127.0.0.1", 31000, ServingRole::PrefillOnly, "kv-m", {}, {}, 0, ""},
        zero_kv);
    ReplicaTelemetry evict_d;
    evict_d.device_avail_bytes     = 100ULL * 1024 * 1024;
    evict_d.device_evictable_bytes = 600ULL * 1024 * 1024; // Total usable 700 MiB!
    (void)r2.register_instance(
        DiscoveredEndpoint{"d-evict", 1, "127.0.0.1", 31001, ServingRole::DecodeOnly, "kv-m", {}, {}, 0, ""},
        evict_d);

    RouteRequest kv_req;
    kv_req.model_id           = "kv-m";
    kv_req.prompt_tokens      = 512;
    kv_req.estimated_kv_bytes = 500ULL * 1024 * 1024;
    // Prefill has 0 usable KV -> rejected!
    CHECK(r2.route(kv_req).mode == RouteMode::Rejected);

    // Give Prefill evictable KV -> now both Prefill and Decode pass via device_evictable_bytes!
    zero_kv.device_evictable_bytes = 600ULL * 1024 * 1024;
    r2.update_telemetry("p-zero", zero_kv);
    const auto kv_dec = r2.route(kv_req);
    CHECK(kv_dec.mode == RouteMode::DisaggregatedPd);
    CHECK(kv_dec.decode_instance_id == "d-evict");
}


TEST_CASE("ReplicaRouter monotonic PrefixDelta seq_no dedup & P-D KV ABI isolation") {
    ReplicaRouter r;
    ReplicaTelemetry healthy;
    healthy.healthy            = true;
    healthy.device_avail_bytes = 512ULL * 1024 * 1024;

    const Hash128 abi_a{0xAAAA1111ULL, 0xBBBB2222ULL};
    const Hash128 abi_b{0xCCCC3333ULL, 0xDDDD4444ULL};

    (void)r.register_instance(
        DiscoveredEndpoint{"p-a", 1, "127.0.0.1", 32000, ServingRole::PrefillOnly, "m", abi_a, {}, 0, ""},
        healthy);
    (void)r.register_instance(
        DiscoveredEndpoint{"d-b", 1, "127.0.0.1", 32001, ServingRole::DecodeOnly, "m", abi_b, {}, 0, ""},
        healthy);

    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 64;
    req.estimated_kv_bytes = 1024 * 1024;
    // Mismatched KV ABI between P and D must be rejected!
    CHECK(r.route(req).mode == RouteMode::Rejected);

    // Once D updates to matching ABI, pairing succeeds!
    r.update_endpoint_abi("d-b", abi_a);
    CHECK(r.route(req).mode == RouteMode::DisaggregatedPd);

    // Monotonic seq_no dedup: Add(seq=10), Remove(seq=11), stale Add(seq=10) MUST NOT resurrect!
    const Hash128 key{0x12345678ULL, 0x9ABCDEF0ULL};
    ninfer::context::PrefixDelta add10{10, ninfer::context::PrefixDeltaKind::Add, ninfer::context::StorageTier::Device, key};
    ninfer::context::PrefixDelta rem11{11, ninfer::context::PrefixDeltaKind::Remove, ninfer::context::StorageTier::Device, key};
    r.apply_prefix_deltas("p-a", std::span(&add10, 1));
    CHECK(r.prefix_index().total_entries() == 1);
    r.apply_prefix_deltas("p-a", std::span(&rem11, 1));
    CHECK(r.prefix_index().total_entries() == 0);
    // Late duplicate Add(seq=10) arrives out of order -> dropped!
    r.apply_prefix_deltas("p-a", std::span(&add10, 1));
    CHECK(r.prefix_index().total_entries() == 0);
}

TEST_CASE("ReplicaRouter pairs P and D on logical_abi_fingerprint across shifted draft kv_abi_fingerprint") {
    ReplicaRouter r;
    ReplicaTelemetry healthy;
    healthy.healthy            = true;
    healthy.device_avail_bytes = 512ULL * 1024 * 1024;

    const Hash128 logical_abi{0x11112222ULL, 0x33334444ULL};
    const Hash128 shifted_kv_abi{0x55556666ULL, 0x77778888ULL};

    DiscoveredEndpoint p_ep{"p-unshifted", 1, "127.0.0.1", 32100, ServingRole::PrefillOnly,
                            "m", logical_abi, {}, 0, "", logical_abi};
    DiscoveredEndpoint d_ep{"d-shifted-mtp", 1, "127.0.0.1", 32101, ServingRole::DecodeOnly,
                            "m", shifted_kv_abi, {}, 0, "", logical_abi};
    (void)r.register_instance(p_ep, healthy);
    (void)r.register_instance(d_ep, healthy);

    const Hash128 p_key{0xA1A1ULL, 0xB2B2ULL};
    const Hash128 d_key{0xC3C3ULL, 0xD4D4ULL};
    ninfer::context::PrefixDelta dp{1, ninfer::context::PrefixDeltaKind::Add, ninfer::context::StorageTier::Device, p_key};
    ninfer::context::PrefixDelta dd{1, ninfer::context::PrefixDeltaKind::Add, ninfer::context::StorageTier::Device, d_key};
    r.apply_prefix_deltas("p-unshifted", std::span(&dp, 1));
    r.apply_prefix_deltas("d-shifted-mtp", std::span(&dd, 1));

    const std::array<Hash128, 1> p_keys{p_key};
    const std::array<Hash128, 1> d_keys{d_key};
    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 64;
    req.block_tokens       = 64;
    req.estimated_kv_bytes = 1024 * 1024;
    req.prefix_keys        = p_keys;
    req.alt_prefix_keys    = d_keys;
    const auto dec         = r.route(req);
    CHECK(dec.mode == RouteMode::DisaggregatedPd);
    CHECK(dec.prefill_instance_id == "p-unshifted");
    CHECK(dec.decode_instance_id == "d-shifted-mtp");
    CHECK(dec.prefill_cached_blocks == 1U);
    CHECK(dec.decode_cached_blocks == 1U);
}


TEST_CASE("ReplicaRouter balances multi-D bursts via decode_active reservations, ITL penalty, and cold-EWMA guard") {
    ReplicaRouter router;

    ReplicaTelemetry p_tel;
    p_tel.device_avail_bytes = 32ULL * 1024 * 1024 * 1024;
    const auto p0 = router.register_instance(
        DiscoveredEndpoint{"p0", 1, "127.0.0.1", 33000, ServingRole::PrefillOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        p_tel);

    ReplicaTelemetry d_tel;
    d_tel.device_avail_bytes = 32ULL * 1024 * 1024 * 1024;
    d_tel.decode_step_ms     = 15.0;
    const auto d0 = router.register_instance(
        DiscoveredEndpoint{"d0", 1, "127.0.0.1", 33001, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        d_tel);
    const auto d1 = router.register_instance(
        DiscoveredEndpoint{"d1", 1, "127.0.0.1", 33002, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        d_tel);

    // 1. Cold tiny handshake probe on (p0, d0) must NOT poison bw_table and starve d0.
    router.observe_transfer(p0, d0, 256ULL * 1024, 80.0);

    // 2. Burst of 32 dispatches before telemetry polls must split 16 / 16 across d0 and d1!
    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 8192;
    req.block_tokens       = 64;
    req.bytes_per_kv_block = 2ULL * 1024 * 1024;
    req.estimated_kv_bytes = 256ULL * 1024 * 1024;

    int cnt_d0 = 0, cnt_d1 = 0;
    std::vector<std::uint32_t> picked;
    for (int i = 0; i < 32; ++i) {
        const auto dec = router.route(req);
        REQUIRE(dec.mode == RouteMode::DisaggregatedPd);
        router.reserve_decode(dec.decode_slot, req.estimated_kv_bytes, req.estimated_kv_bytes);
        router.finish_decode_import(dec.decode_slot, req.estimated_kv_bytes);
        picked.push_back(dec.decode_slot);
        if (dec.decode_slot == d0) ++cnt_d0;
        if (dec.decode_slot == d1) ++cnt_d1;
    }
    CHECK(cnt_d0 == 16);
    CHECK(cnt_d1 == 16);
    for (auto slot : picked) router.release_decode(slot, req.estimated_kv_bytes);

    // 3. Even after a slow large transfer sample on (p0, d0), an overloaded d1 (decode_step_ms=180ms
    //    >> 40ms SLO) must NOT starve healthy d0 (decode_step_ms=15ms).
    router.observe_transfer(p0, d0, 64ULL * 1024 * 1024, 200.0);
    ReplicaTelemetry d1_hot = d_tel;
    d1_hot.active_requests  = 20;
    d1_hot.decode_step_ms   = 180.0;
    router.update_telemetry("d1", d1_hot);

    const auto dec_hot = router.route(req);
    REQUIRE(dec_hot.mode == RouteMode::DisaggregatedPd);
    CHECK(dec_hot.decode_slot == d0);
}

TEST_CASE("ReplicaRouter classifies transient saturation vs permanent model/topology rejection") {
    ReplicaRouter router;
    ReplicaTelemetry p_tel;
    p_tel.healthy                 = true;
    p_tel.max_prefill_concurrency = 1;
    p_tel.max_export_leases       = 4;
    p_tel.device_avail_bytes      = 4ULL << 30;
    ReplicaTelemetry d_tel;
    d_tel.healthy                 = true;
    d_tel.max_concurrent_imports  = 4;
    d_tel.device_avail_bytes      = 4ULL << 30;

    const auto p0 = router.register_instance(
        DiscoveredEndpoint{"p0", 1, "127.0.0.1", 33100, ServingRole::PrefillOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        p_tel);
    (void)router.register_instance(
        DiscoveredEndpoint{"d0", 1, "127.0.0.1", 33101, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""},
        d_tel);

    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 128;
    req.block_tokens       = 16;
    req.estimated_kv_bytes = 64ULL << 10;

    // Wrong model => structural rejection (transient_overload == false).
    RouteRequest bad_model = req;
    bad_model.model_id     = "missing-model";
    const auto d_bad       = router.route(bad_model);
    CHECK(d_bad.mode == RouteMode::Rejected);
    CHECK_FALSE(d_bad.transient_overload);

    // Saturate p0's prefill concurrency => transient rejection (transient_overload == true).
    router.reserve_prefill(p0, 128, std::nullopt);
    const auto d_busy = router.route(req);
    CHECK(d_busy.mode == RouteMode::Rejected);
    CHECK(d_busy.transient_overload);

    // Once prefill slot releases, routing immediately succeeds.
    router.release_prefill(p0, 128, std::nullopt);
    const auto d_ok = router.route(req);
    CHECK(d_ok.mode == RouteMode::DisaggregatedPd);
}

TEST_CASE("Idle Unified replicas prefer a cached prefix even below the bypass bonus") {
    ReplicaRouter router;
    ReplicaTelemetry t;
    t.prefill_ms_per_token = 0.01;
    DiscoveredEndpoint ep;
    ep.instance_id = "cold";
    (void)router.register_instance(ep, t);
    ep.instance_id = "cached";
    (void)router.register_instance(ep, t);
    const Hash128 key{1, 2};
    const PrefixDelta delta{1, PrefixDeltaKind::Add, StorageTier::Device, key};
    router.apply_prefix_deltas("cached", std::span(&delta, 1));

    RouteRequest req;
    req.prompt_tokens = 128;
    req.block_tokens  = 64;
    req.prefix_keys   = std::span(&key, 1);
    const auto d      = router.route(req);
    REQUIRE(d.mode == RouteMode::DirectUnified);
    CHECK(d.prefill_instance_id == "cached");
    CHECK(d.prefill_cached_blocks == 1);
    CHECK(d.estimated_cost_ms == doctest::Approx(0.64));
}

TEST_CASE(
    "Unified routing prices backlog and new work at each worker's rate or the configured prior") {
    ReplicaRouterConfig cfg;
    cfg.prefill_ms_per_token = 0.04;
    ReplicaRouter router(cfg);
    ReplicaTelemetry t;
    DiscoveredEndpoint ep;
    ep.instance_id = "first";
    (void)router.register_instance(ep, t);
    ep.instance_id = "second";
    (void)router.register_instance(ep, t);
    RouteRequest req;
    req.prompt_tokens = 1000;

    struct Case {
        double first_rate;
        double second_rate;
        std::uint64_t second_queue;
        const char* expected;
        double cost_ms;
    };

    for (const auto& c : {
             Case{0.05, 0.01, 1000, "second", 20.0},
             Case{0.05, 0.01, 5000, "first", 50.0},
             Case{0.0, 0.0, 1000, "first", 40.0},
             Case{0.0, 0.03, 500, "first", 30.0},
             Case{0.05, 0.0, 500, "first", 50.0},
         }) {
        CAPTURE(c.first_rate);
        CAPTURE(c.second_rate);
        CAPTURE(c.second_queue);
        ++t.sample_seq;
        t.prefill_ms_per_token  = c.first_rate;
        t.queued_prefill_tokens = 0;
        router.update_telemetry("first", t);
        t.prefill_ms_per_token  = c.second_rate;
        t.queued_prefill_tokens = c.second_queue;
        router.update_telemetry("second", t);
        const auto d = router.route(req);
        REQUIRE(d.mode == RouteMode::DirectUnified);
        CHECK(d.prefill_instance_id == c.expected);
        CHECK(d.estimated_cost_ms == doctest::Approx(c.cost_ms));
    }
}

TEST_CASE("ReplicaRouter balances DirectUnified bursts across unified workers via prefill and decode reservations") {
    ReplicaRouter router;
    ReplicaTelemetry u_tel;
    u_tel.healthy                 = true;
    u_tel.decode_step_ms          = 5.0;
    u_tel.max_prefill_concurrency = 32;
    u_tel.max_export_leases       = 16;
    u_tel.max_concurrent_imports  = 16;
    u_tel.device_avail_bytes      = 16ULL << 30;

    const auto s0 = router.register_instance(
        DiscoveredEndpoint{"u0", 1, "127.0.0.1", 33200, ServingRole::Unified, "m", {}, {1, 2, 0, 0}, 0, ""},
        u_tel);
    const auto s1 = router.register_instance(
        DiscoveredEndpoint{"u1", 1, "127.0.0.1", 33201, ServingRole::Unified, "m", {}, {1, 2, 0, 0}, 0, ""},
        u_tel);

    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 8192;
    req.block_tokens       = 64;
    req.estimated_kv_bytes = 64ULL << 20;

    std::uint32_t c0 = 0, c1 = 0;
    std::vector<std::uint32_t> slots;
    for (int i = 0; i < 8; ++i) {
        const auto dec = router.route(req);
        REQUIRE(dec.mode == RouteMode::DirectUnified);
        if (dec.prefill_slot == s0) ++c0;
        else if (dec.prefill_slot == s1) ++c1;
        router.reserve_prefill(dec.prefill_slot, req.prompt_tokens, std::nullopt, {});
        router.reserve_decode(dec.decode_slot, req.estimated_kv_bytes, 0);
        slots.push_back(dec.prefill_slot);
    }
    CHECK(c0 == 4U);
    CHECK(c1 == 4U);
    for (auto sl : slots) router.release_prefill(sl, req.prompt_tokens, std::nullopt, {});
    router.release_decode(s0, req.estimated_kv_bytes);
    const auto dec_after = router.route(req);
    CHECK(dec_after.mode == RouteMode::DirectUnified);
    CHECK(dec_after.decode_slot == s0);
}

TEST_CASE("ReplicaRouter uses per-endpoint KV block geometry for heterogeneous PP/DP gating and Decode Prefix-Delta transfer cost") {
    ReplicaRouterConfig rcfg;
    rcfg.default_intra_clique_bw_bpms = 1.0 * 1024.0 * 1024.0; // 1 MiB/ms so 16 MiB delta = 16 ms
    rcfg.decode_active_load_weight_ms = 4.0;
    rcfg.optimistic_budget_scale      = 1.0;
    ReplicaRouter router(rcfg);

    // PP4-like Prefill stage: 1 MiB/block + 2 MiB state, tight 8 MiB arena (fits 4 blocks + state = 6 MiB,
    // would fail if gated using full-model 4 MiB/block = 16 MiB).
    ReplicaTelemetry p_tel;
    p_tel.healthy                 = true;
    p_tel.max_prefill_concurrency = 8;
    p_tel.max_export_leases       = 8;
    p_tel.device_avail_bytes      = 8ULL << 20;
    DiscoveredEndpoint p_ep{"p0", 1, "127.0.0.1", 34000, ServingRole::PrefillOnly, "m", {}, {0, 0, 0, 0}, 0, ""};
    p_ep.kv_bytes_per_block = 1ULL << 20;
    p_ep.state_bytes        = 2ULL << 20;
    const auto p0           = router.register_instance(p_ep, p_tel);

    // Two full-model Decode instances (4 MiB/block + 2 MiB state):
    // d0 is idle (0 active) with 0 prefix hits; d1 has 1 active request (+4 ms) but all 4 blocks cached
    // locally (-16 ms Prefix-Delta skip). Even with req.bytes_per_kv_block == 0, d1 must win!
    ReplicaTelemetry d0_tel;
    d0_tel.healthy                = true;
    d0_tel.max_concurrent_imports = 8;
    d0_tel.device_avail_bytes     = 64ULL << 20;
    d0_tel.active_requests        = 0;
    DiscoveredEndpoint d0_ep{"d0", 1, "127.0.0.1", 34001, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""};
    d0_ep.kv_bytes_per_block = 4ULL << 20;
    d0_ep.state_bytes        = 2ULL << 20;
    (void)router.register_instance(d0_ep, d0_tel);

    ReplicaTelemetry d1_tel = d0_tel;
    d1_tel.active_requests  = 1;
    DiscoveredEndpoint d1_ep{"d1", 1, "127.0.0.1", 34002, ServingRole::DecodeOnly, "m", {}, {0, 0, 0, 0}, 0, ""};
    d1_ep.kv_bytes_per_block = 4ULL << 20;
    d1_ep.state_bytes        = 2ULL << 20;
    const auto d1            = router.register_instance(d1_ep, d1_tel);

    const std::array<Hash128, 4> keys{{{1, 10}, {2, 20}, {3, 30}, {4, 40}}};
    std::vector<ninfer::context::PrefixDelta> deltas;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        deltas.push_back({static_cast<std::uint64_t>(i + 1), ninfer::context::PrefixDeltaKind::Add,
                          ninfer::context::StorageTier::Device, keys[i]});
    }
    router.apply_prefix_deltas("d1", deltas);

    RouteRequest req;
    req.model_id           = "m";
    req.prompt_tokens      = 256;
    req.block_tokens       = 64; // 4 blocks
    req.bytes_per_kv_block = 0;  // Must use per-endpoint kv_bytes_per_block!
    req.estimated_kv_bytes = 256ULL << 20; // Deliberately oversized fallback to prove endpoint geometry governs.
    req.prefix_keys        = keys;

    const auto dec = router.route(req);
    REQUIRE(dec.mode == RouteMode::DisaggregatedPd);
    CHECK(dec.prefill_slot == p0);
    CHECK(dec.decode_slot == d1);
    CHECK(dec.decode_cached_blocks == 4U);
}

} // namespace
