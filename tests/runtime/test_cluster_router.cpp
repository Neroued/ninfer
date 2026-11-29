#include "runtime/context/plane.h"
#include "runtime/router/cluster_router.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace ninfer::runtime;
namespace cp = ninfer::runtime::context_plane;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

PrefixKey make_key(std::uint64_t tag, std::uint32_t frontier) {
    return PrefixKey{{tag, tag ^ 0x9e3779b97f4a7c15ULL}, frontier, 0};
}

void test_hot_prefix_spillover_and_variance_gate() {
    // 4 coupled EP replicas (max_concurrency = 16 each), all 64 incoming requests share the EXACT
    // same 4096-token hot system prefix initially cached ONLY on Replica 0!
    // Gate: load relative stddev (CV) across 4 replicas MUST be < 15% (no single-replica meltdown).
    const std::vector<ReplicaTopologyDescriptor> descs{
        {0, 0, 0, 16, true},
        {1, 0, 0, 16, true},
        {2, 0, 0, 16, true},
        {3, 0, 0, 16, true},
    };
    ClusterRouter router(descs, 64);

    std::vector<cp::LogicalPrefixCatalog> catalogs;
    for (std::uint32_t r = 0; r < 4; ++r) catalogs.emplace_back(r);

    const PrefixKey hot_4k = make_key(0xCAFEBABEULL, 4096);
    catalogs[0].insert(hot_4k, cp::StorageTier::Device);
    router.update_prefix_summary(catalogs[0].export_summary());

    std::vector<std::uint32_t> counts(4, 0);
    std::vector<cp::PhysicalPoolBacking> backings(4);
    for (auto& b : backings) {
        b.device.capacity_bytes  = 16ULL << 30;
        b.device.capacity_tokens = 131072;
    }

    // Submit 48 concurrent hot-prefix requests (75% of cluster residency capacity).
    for (std::uint64_t req_id = 1; req_id <= 48; ++req_id) {
        const auto snap = router.frontier_snapshot();
        auto keys       = compute_prefix_keys_off_lock(
            *snap, 4200, [&](std::uint32_t f) { return make_key(0xCAFEBABEULL, f); });
        const auto decision = router.admit_and_route(RouteRequestDescriptor{
            .request_id              = req_id,
            .prompt_tokens           = 4200,
            .estimated_output_tokens = 256,
            .allow_prefix_reuse      = true,
            .prefix_keys             = std::move(keys),
        });
        require(decision.kind == RouteOutcomeKind::Assigned,
                "hot-prefix request should be immediately assigned");
        ++counts[decision.replica_id];
        router.mark_bound(req_id);

        // Simulate replica populating its own prefix cache and updating KV backing pressure once
        // assigned, as real replicas do after prefill/binding!
        catalogs[decision.replica_id].insert(hot_4k, cp::StorageTier::Device);
        router.update_prefix_summary(catalogs[decision.replica_id].export_summary());
        backings[decision.replica_id].device.used_tokens += 2048;
        backings[decision.replica_id].device.used_bytes += 256ULL << 20;
        router.update_load_telemetry(decision.replica_id,
                                     {counts[decision.replica_id], 0, 0,
                                      backings[decision.replica_id]});
    }

    const double mean = 48.0 / 4.0;
    double var        = 0.0;
    for (auto c : counts) {
        const double diff = static_cast<double>(c) - mean;
        var += diff * diff;
    }
    const double stddev = std::sqrt(var / 4.0);
    const double cv_pct = (stddev / mean) * 100.0;
    std::cout << "hot_prefix_4replica_counts=[" << counts[0] << "," << counts[1] << ","
              << counts[2] << "," << counts[3] << "] cv=" << cv_pct << "%\n";
    require(cv_pct < 15.0, "hot-prefix 4-replica load CV exceeded 15% gate");
    for (auto c : counts)
        require(c >= 9 && c <= 15, "hot-prefix load failed to spill evenly to cold replicas");
}

void test_off_lock_prefix_hashing_zero_contention() {
    const std::vector<ReplicaTopologyDescriptor> descs{
        {0, 0, 0, 8, false},
        {1, 1, 1, 8, false},
    };
    ClusterRouter router(descs, 16);
    cp::LogicalPrefixCatalog cat(0);
    cat.insert(make_key(1, 512), cp::StorageTier::Device);
    router.update_prefix_summary(cat.export_summary());

    std::atomic<bool> in_hash{false};
    std::atomic<bool> done_concurrent{false};

    // Thread A performs a slow 40ms hash inside compute_prefix_keys_off_lock.
    std::thread slow_submitter([&] {
        const auto snap = router.frontier_snapshot();
        auto keys       = compute_prefix_keys_off_lock(*snap, 1024, [&](std::uint32_t f) {
            in_hash.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            return make_key(1, f);
        });
        const auto d = router.admit_and_route({999, 1024, 64, true, std::move(keys)});
        require(d.kind == RouteOutcomeKind::Assigned, "slow submitter failed");
    });

    while (!in_hash.load(std::memory_order_acquire)) std::this_thread::yield();
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint64_t i = 1; i <= 8; ++i) {
        const auto d = router.admit_and_route({i, 128, 32, false, {}});
        require(d.kind == RouteOutcomeKind::Assigned, "concurrent submitter blocked");
    }
    const auto elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    done_concurrent.store(true, std::memory_order_release);
    slow_submitter.join();
    std::cout << "concurrent_8_routes_during_40ms_hash_ms=" << elapsed_ms << "\n";
    require(elapsed_ms < 15.0, "off-lock prefix hashing unexpectedly blocked ClusterRouter mutex");
}

void test_dual_gates_restore_handoff_bounce_cut_and_isolation() {
    // Two independent failure domains: domain 0 (replicas 0,1) and domain 1 (replicas 2,3), C=1 each.
    const std::vector<ReplicaTopologyDescriptor> descs{
        {0, 0, 0, 1, false},
        {1, 0, 0, 1, false},
        {2, 1, 1, 1, false},
        {3, 1, 1, 1, false},
    };
    // Total residency = 4, max_pending = 2 -> total outstanding = 6.
    ClusterRouter router(descs, 2);

    // 1. Fill all 4 residency slots.
    std::vector<std::uint32_t> assigned_rep(5, 0);
    for (std::uint64_t id = 1; id <= 4; ++id) {
        const auto d = router.admit_and_route({id, 256, 32, false, {}});
        require(d.kind == RouteOutcomeKind::Assigned, "expected residency assignment");
        assigned_rep[id] = d.replica_id;
    }
    // Requests 5 & 6 go to central queue; Request 7 hits GlobalOutstandingGate -> Overloaded!
    require(router.admit_and_route({5, 256, 32, false, {}}).kind == RouteOutcomeKind::Queued,
            "expected req 5 queued");
    require(router.admit_and_route({6, 256, 32, false, {}}).kind == RouteOutcomeKind::Queued,
            "expected req 6 queued");
    require(router.admit_and_route({7, 256, 32, false, {}}).kind == RouteOutcomeKind::Overloaded,
            "GlobalOutstandingGate failed to reject overflow");

    // 2. Lossless Bounce: bounce unbound Request 4 from its replica -> must re-queue (since all
    //    other replicas are full) without losing its outstanding permit, then re-route when a slot
    //    frees on another replica!
    const auto bounced_rep = assigned_rep[4];
    const auto b_res       = router.bounce_unbound(4, bounced_rep, 1);
    require(b_res.kind == RouteOutcomeKind::Queued, "bounced request should re-queue at front");
    require(router.stats().total_bounces == 1 && router.stats().active_outstanding == 6,
            "bounce lost outstanding permit or counter");

    // Mark requests 1, 2, 3 bound.
    router.mark_bound(1);
    router.mark_bound(2);
    router.mark_bound(3);

    // 3. Preemption restore priority: pause req on replica 0 (`local_restore_waiting = 1`) and
    //    free req on replica 0 -> must hand off IN-PLACE to local restore BEFORE queued req 4/5/6!
    const auto rep0_req =
        assigned_rep[1] == 0 ? 1ULL : (assigned_rep[2] == 0 ? 2ULL : 3ULL);
    router.set_local_restore_waiting(0, 1);
    const auto handoff = router.on_resident_freed(0, rep0_req, true);
    require(handoff.action == SlotReleaseAction::HandoffLocalRestore && handoff.replica_id == 0,
            "preemption restore did not take priority over central pending queue");
    require(router.stats().total_restore_handoffs == 1, "restore handoff count mismatch");

    // 4. Bounce skipping same-revision replica: free replica 2 (different from bounced_rep if
    //    bounced_rep != 2), verify bounced req 4 is dispatched from front of queue!
    const auto free_rep = bounced_rep == 2 ? 1U : 2U;
    std::uint64_t free_req = 0;
    for (std::uint64_t id = 1; id <= 3; ++id)
        if (assigned_rep[id] == free_rep) free_req = id;
    if (free_req) {
        const auto disp = router.on_resident_freed(free_rep, free_req, true);
        require(disp.action == SlotReleaseAction::DispatchQueued && disp.request_id == 4 &&
                    disp.replica_id != bounced_rep,
                "bounced request was not re-dispatched ahead of FIFO queue to another replica");
    }

    // 5. SubmissionCutFence: open cut while requests are active; new admission returns CutBlocked;
    //    cancel queued & finish remaining pre-cut requests -> pre-cut drains cleanly!
    const auto cut_epoch = router.begin_submission_cut();
    require(cut_epoch == 1 && !router.is_pre_cut_drained(), "cut fence should not be drained yet");
    require(router.admit_and_route({100, 64, 16, false, {}}).kind == RouteOutcomeKind::CutBlocked,
            "SubmissionCutFence failed to block post-cut admission");

    // 6. Idempotent two-step failure-domain isolation: isolate failure domain 0 (replicas 0,1).
    const auto iso1 = router.isolate_failure_domain(0, "node 0 power loss");
    require(iso1.newly_isolated && !iso1.cluster_unavailable &&
                !router.is_replica_healthy(0) && !router.is_replica_healthy(1) &&
                router.is_replica_healthy(2) && router.is_replica_healthy(3),
            "failure domain 0 isolation did not isolate exactly domain 0");
    // Second call MUST be idempotent (newly_isolated == false).
    const auto iso2 = router.isolate_failure_domain(0, "duplicate notification");
    require(!iso2.newly_isolated, "failure domain isolation was not idempotent");
    router.finalize_domain_teardown(0);

    // Drain remaining queued & active requests on domain 1 -> verify cut drains cleanly!
    (void)router.cancel_queued(5);
    (void)router.cancel_queued(6);
    for (std::uint64_t id = 1; id <= 4; ++id) {
        (void)router.on_resident_freed(2, id, true);
        (void)router.on_resident_freed(3, id, true);
    }
    require(router.is_pre_cut_drained(), "SubmissionCutFence failed to drain after pre-cut exit");
    router.end_submission_cut();

    // Post-cut submission routes strictly to surviving failure domain 1 (replicas 2 or 3)!
    const auto after_iso = router.admit_and_route({200, 128, 32, false, {}});
    require(after_iso.kind == RouteOutcomeKind::Assigned &&
                (after_iso.replica_id == 2 || after_iso.replica_id == 3),
            "post-isolation request routed to dead domain or failed");
}

void test_decoupled_kv_context_plane() {
    cp::LogicalPrefixCatalog cat(3);
    const auto k1 = make_key(11, 256);
    const auto k2 = make_key(22, 512);
    cat.insert(k1, cp::StorageTier::Host);
    cat.insert(k2, cp::StorageTier::Device);
    auto s1 = cat.export_summary();
    require(s1.replica_id == 3 && s1.active_frontiers == std::vector<std::uint32_t>({256, 512}) &&
                s1.entries.at(k1) == cp::StorageTier::Host,
            "LogicalPrefixCatalog export mismatch");
    // Promote k1 Host -> Device bumps revision.
    const auto rev_before = cat.revision();
    cat.insert(k1, cp::StorageTier::Device);
    require(cat.revision() > rev_before &&
                cat.export_summary().entries.at(k1) == cp::StorageTier::Device,
            "Host -> Device prefix promotion failed");
    cat.erase(k2);
    require(cat.export_summary().active_frontiers == std::vector<std::uint32_t>({256}),
            "LogicalPrefixCatalog erase left stale frontier");

    cp::PhysicalPoolBacking backing;
    backing.device = {16ULL << 30, 8ULL << 30, 0, 100000, 50000, 20000};
    backing.host   = {32ULL << 30, 8ULL << 30, 0, 200000, 50000, 50000};
    require(backing.has_host_tier() && backing.total_free_tokens() == 200000 &&
                backing.total_reclaimable_tokens() == 270000,
            "PhysicalPoolBacking multi-tier token accounting mismatch");
}

void test_unbound_isolation_rebalance_stale_free_and_queue_helpers() {
    using Clock = std::chrono::steady_clock;
    // 1. Unbound request on domain 0 rebalanced to domain 1 must ignore stale on_resident_freed
    //    from failed replica 0.
    {
        const std::vector<ReplicaTopologyDescriptor> descs{
            {0, 0, 0, 1, false},
            {1, 1, 1, 1, false},
        };
        ClusterRouter router(descs, 4);
        const auto d1 = router.admit_and_route({1, 64, 16, false, {}});
        require(d1.kind == RouteOutcomeKind::Assigned, "req 1 should assign");
        const auto failed_dom = d1.domain_id;
        const auto failed_rep = d1.replica_id;
        const auto healthy_rep = 1U - failed_rep;

        const auto iso = router.isolate_failure_domain(failed_dom, "link down");
        require(iso.newly_isolated && !iso.cluster_unavailable, "expected clean isolation");
        require(iso.failed_bound_requests.empty() && iso.requeued_unbound_requests.empty() &&
                    iso.rebalanced_dispatches.size() == 1 &&
                    iso.rebalanced_dispatches[0].request_id == 1 &&
                    iso.rebalanced_dispatches[0].replica_id == healthy_rep,
                "unbound request did not rebalance cleanly onto surviving replica");

        // Stale cleanup callback from failed replica MUST NOT corrupt healthy replica's slot.
        const auto stale = router.on_resident_freed(failed_rep, 1, true);
        require(stale.action == SlotReleaseAction::None, "stale free unexpectedly dispatched");
        require(router.stats().active_outstanding == 1 && router.stats().active_resident == 1,
                "stale on_resident_freed corrupted healthy replica accounting");

        // Legitimate free from healthy replica drains cleanly.
        const auto clean = router.on_resident_freed(healthy_rep, 1, true);
        require(clean.action == SlotReleaseAction::None && router.stats().active_outstanding == 0 &&
                    router.stats().active_resident == 0,
                "healthy replica free failed to drain");
    }

    // 2. When surviving domain is full, unbound requests on isolated domain return in
    //    requeued_unbound_requests; earliest_queued_deadline() and dispatch_ready_queued() work.
    {
        const std::vector<ReplicaTopologyDescriptor> descs{
            {0, 0, 0, 1, false},
            {1, 1, 1, 1, false},
        };
        ClusterRouter router(descs, 4);
        const auto d1 = router.admit_and_route({10, 64, 16, false, {}});
        const auto d2 = router.admit_and_route({11, 64, 16, false, {}});
        require(d1.kind == RouteOutcomeKind::Assigned && d2.kind == RouteOutcomeKind::Assigned &&
                    d1.replica_id != d2.replica_id,
                "expected both replicas filled");
        const auto survive_rep = d1.replica_id;
        const auto fail_dom    = d2.domain_id;
        router.mark_bound(10); // Bind replica d1, leave req 11 unbound on d2.

        const auto dl = Clock::now() + std::chrono::milliseconds(50);
        require(router.admit_and_route({12, 64, 16, false, {}, dl}).kind == RouteOutcomeKind::Queued,
                "req 12 should queue");
        const auto earliest = router.earliest_queued_deadline();
        require(earliest.has_value() && *earliest == dl, "earliest_queued_deadline mismatch");

        const auto iso = router.isolate_failure_domain(fail_dom, "power off");
        require(iso.rebalanced_dispatches.empty() &&
                    iso.requeued_unbound_requests == std::vector<std::uint64_t>{11},
                "expected unbound req 11 moved to requeued_unbound_requests when survivor is full");

        // Temporarily mark survivor KV backing saturated so freeing req 10 leaves req 11 queued;
        // then publish refreshed KV telemetry and verify dispatch_ready_queued() dispatches req 11!
        cp::PhysicalPoolBacking tight;
        tight.device = {.capacity_bytes   = 1024,
                        .used_bytes       = 1024,
                        .capacity_tokens  = 1024,
                        .used_tokens      = 1024,
                        .evictable_tokens = 0};
        router.update_load_telemetry(survive_rep, {1, 0, 0, tight});
        const auto freed = router.on_resident_freed(survive_rep, 10, true);
        require(freed.action == SlotReleaseAction::None,
                "saturated KV backing should defer dispatch until telemetry recovers");
        cp::PhysicalPoolBacking recovered;
        recovered.device = {.capacity_bytes   = 1024,
                            .used_bytes       = 0,
                            .capacity_tokens  = 1024,
                            .used_tokens      = 0,
                            .evictable_tokens = 0};
        router.update_load_telemetry(survive_rep, {0, 0, 0, recovered});
        const auto dispatches = router.dispatch_ready_queued();
        require(dispatches.size() == 1 && dispatches[0].action == SlotReleaseAction::DispatchQueued &&
                    dispatches[0].request_id == 11 && dispatches[0].replica_id == survive_rep,
                "dispatch_ready_queued did not dispatch requeued unbound req 11");
    }
}

} // namespace

int main() {
    try {
        test_hot_prefix_spillover_and_variance_gate();
        test_off_lock_prefix_hashing_zero_contention();
        test_dual_gates_restore_handoff_bounce_cut_and_isolation();
        test_decoupled_kv_context_plane();
        test_unbound_isolation_rebalance_stale_free_and_queue_helpers();
        std::cout << "PASS ClusterRouter lock-free cost routing, dual permits, bounce, cut fence, "
                     "isolation, and KV plane\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
