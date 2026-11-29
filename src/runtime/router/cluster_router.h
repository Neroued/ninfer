#pragma once

#include "ninfer/deployment.h"
#include "runtime/context/plane.h"
#include "runtime/router/prefix_frontier.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime {

// Joint cost-model weights (R5.2):
//   Score(r) = alpha * saved_prefill_ms(r)
//            - beta  * queue_wait_ms(r)
//            - gamma * kv_pressure_penalty(r)
//            - delta * ep_skew_penalty(r)
struct RoutingCostPolicy {
    // Prefix reuse reward weight (`alpha`).
    double alpha_saved_prefill = 1.0;
    // Queue / active load contention weight (`beta`).
    double beta_queue_wait = 1.0;
    // KV cache pressure & eviction surcharge weight (`gamma`).
    double gamma_kv_pressure = 1.0;
    // Coupled EP domain load-skew penalty weight (`delta`).
    double delta_ep_skew = 1.0;

    // Physical cost scales (ms). Platform-independent defaults; can be calibrated from
    // ContextMachineCostModel at startup.
    double prefill_ms_per_token        = 0.01;  // ~100k tok/s reference -> 10 ms per 1k tokens
    double host_prefix_discount        = 0.70;  // Host-tier prefix reuse discount vs Device tier
    double active_request_wait_ms      = 25.0;  // Base contention per active resident request
    double load_convex_penalty_ms      = 120.0; // Super-linear pressure as active/max -> 1.0
    double kv_pressure_scale_ms        = 80.0;  // Penalty at high KV utilization
    double eviction_surcharge_ms       = 35.0;  // Extra cost when placement requires KV eviction
    double ep_skew_ms_per_excess_req   = 45.0;  // Penalty per request above coupled domain mean
    double hard_eviction_kv_threshold  = 0.90;  // Above this utilization, avoid unless no alternative

    [[nodiscard]] static RoutingCostPolicy from_options(const ClusterRoutingOptions& o) noexcept {
        return {.alpha_saved_prefill        = o.alpha_saved_prefill,
                .beta_queue_wait            = o.beta_queue_wait,
                .gamma_kv_pressure          = o.gamma_kv_pressure,
                .delta_ep_skew              = o.delta_ep_skew,
                .prefill_ms_per_token       = o.prefill_ms_per_token,
                .host_prefix_discount       = o.host_prefix_discount,
                .active_request_wait_ms     = o.active_request_wait_ms,
                .load_convex_penalty_ms     = o.load_convex_penalty_ms,
                .kv_pressure_scale_ms       = o.kv_pressure_scale_ms,
                .eviction_surcharge_ms      = o.eviction_surcharge_ms,
                .ep_skew_ms_per_excess_req  = o.ep_skew_ms_per_excess_req,
                .hard_eviction_kv_threshold = o.hard_eviction_kv_threshold};
    }
};

struct ReplicaTopologyDescriptor {
    std::uint32_t replica_id        = 0;
    std::uint32_t domain_id         = 0;
    std::uint32_t failure_domain_id = 0;
    std::uint32_t max_concurrency   = 1;
    bool coupled_ep                 = false;
    ReplicaRole role                = ReplicaRole::Unified;
};

struct ReplicaLoadTelemetry {
    std::uint32_t active_requests       = 0;
    std::uint32_t paused_waiting_restore = 0;
    std::uint64_t queued_prefill_tokens = 0;
    context_plane::PhysicalPoolBacking backing;
};

struct RouteRequestDescriptor {
    std::uint64_t request_id       = 0;
    std::uint32_t prompt_tokens    = 0;
    std::uint32_t estimated_output_tokens = 0;
    bool allow_prefix_reuse        = true;
    PrecomputedPrefixKeys prefix_keys;
    std::chrono::steady_clock::time_point deadline{};
};

enum class RouteOutcomeKind : std::uint8_t {
    Assigned,   // Immediately assigned to `replica_id` with BOTH outstanding & residency permits
    Queued,     // Admitted to global pending queue (holds outstanding permit; waits for residency)
    CutBlocked, // Blocked by active SubmissionCutFence (caller should wait outside or retry)
    Overloaded, // GlobalOutstandingGate full
    Unavailable // No healthy replicas remain or router is stopping
};

struct RouteDecision {
    RouteOutcomeKind kind          = RouteOutcomeKind::Unavailable;
    std::uint32_t replica_id       = 0;
    std::uint32_t domain_id        = 0;
    std::uint32_t matched_prefix_tokens = 0;
    double score                   = 0.0;
    std::uint64_t cut_epoch        = 0;
};

enum class SlotReleaseAction : std::uint8_t {
    None,
    // Preemption restore anti-starvation: freed residency slot handed in-place to a locally
    // paused request on this same replica, bypassing central pending queue!
    HandoffLocalRestore,
    // Freed residency slot assigned to the best eligible centrally queued request (returned below).
    DispatchQueued
};

struct SlotReleaseResult {
    SlotReleaseAction action  = SlotReleaseAction::None;
    std::uint64_t request_id  = 0; // Set when action == DispatchQueued
    std::uint32_t replica_id  = 0;
    std::uint32_t domain_id   = 0;
    std::uint32_t matched_prefix_tokens = 0;
};

struct FailureDomainIsolationResult {
    bool newly_isolated = false;
    // Requests already bound to the failed domain -> must be failed immediately by caller.
    std::vector<std::uint64_t> failed_bound_requests;
    // Previously assigned-but-unbound requests moved back into central_queue_ (not immediately
    // re-dispatched because surviving replicas are currently full).
    std::vector<std::uint64_t> requeued_unbound_requests;
    // Previously assigned-but-unbound or re-queued requests that were re-dispatched onto
    // surviving healthy replicas during isolation!
    std::vector<SlotReleaseResult> rebalanced_dispatches;
    bool cluster_unavailable = false;
};

struct ClusterRouterStats {
    std::size_t healthy_replicas    = 0;
    std::size_t total_residency_cap = 0;
    std::size_t total_outstanding_cap = 0;
    std::size_t active_outstanding  = 0;
    std::size_t active_resident     = 0;
    std::size_t central_queued      = 0;
    std::uint64_t total_bounces     = 0;
    std::uint64_t total_restore_handoffs = 0;
    std::uint64_t total_isolated_domains = 0;
};

// Lock-free-fingerprint, joint-cost ClusterRouter (R5).
// Thread-safe. Prefix key computation happens strictly OFF-LOCK via `frontier_snapshot()` +
// `compute_prefix_keys_off_lock(...)` before entering `admit_and_route(...)`.
class ClusterRouter {
public:
    ClusterRouter(std::span<const ReplicaTopologyDescriptor> replicas,
                  std::size_t max_pending_requests, RoutingCostPolicy policy = {});

    // Lock-free / minimal-overhead read of current active prefix frontiers across healthy replicas.
    [[nodiscard]] std::shared_ptr<const ActiveFrontierSnapshot> frontier_snapshot() const;

    // Publishes an immutable replica prefix summary and atomically refreshes `frontier_snapshot()`.
    void update_prefix_summary(const context_plane::ReplicaPrefixSummary& summary);

    // Publishes lightweight replica load & KV backing telemetry.
    void update_load_telemetry(std::uint32_t replica_id, const ReplicaLoadTelemetry& telemetry);

    // Admits a request through GlobalOutstandingGate and (if residency available) assigns it to
    // the highest-scoring healthy replica via the joint cost model.
    // In PD-disaggregated deployments, initial admission targets Prefill/Unified replicas only.
    // Callers MUST compute `request.prefix_keys` OFF-LOCK before invoking this method.
    [[nodiscard]] RouteDecision admit_and_route(RouteRequestDescriptor request);

    // Selects the optimal healthy Decode (or Unified fallback) replica for an in-flight PD handoff
    // after Prefill completes, using the same joint cost model without re-charging GlobalOutstandingGate.
    [[nodiscard]] RouteDecision
    select_decode_handoff_target(std::uint64_t request_id, std::uint32_t prompt_tokens,
                                 std::optional<std::uint32_t> exclude_replica = std::nullopt);

    // Marks an assigned request as physically bound on its replica (non-bounceable past this point).
    void mark_bound(std::uint64_t request_id);

    // Lossless bounce: when a replica's `assess_binding()` rejects an unbound request due to
    // transient capacity mismatch, returns its residency permit and immediately re-routes to
    // another healthy replica (skipping the bounced replica until its `catalog_revision` changes)
    // or re-queues it centrally without losing its global outstanding permit.
    [[nodiscard]] RouteDecision bounce_unbound(std::uint64_t request_id, std::uint32_t replica_id,
                                               std::uint64_t failed_catalog_revision);

    // Updates local paused-waiting-restore count on a replica (so `on_resident_freed` can enforce
    // in-place preemption restore priority over central queue arrivals).
    void set_local_restore_waiting(std::uint32_t replica_id, std::uint32_t count);

    // Called when a resident request exits/pauses on `replica_id`.
    // `release_outstanding`: true if the request completed/cancelled; false if paused (still
    // consumes an outstanding permit while waiting to restore).
    // Returns whether the freed residency permit was handed off in-place to a local restore or
    // dispatched to a centrally queued request.
    [[nodiscard]] SlotReleaseResult on_resident_freed(std::uint32_t replica_id,
                                                      std::uint64_t request_id,
                                                      bool release_outstanding);

    // Cancels a centrally queued request (releases its outstanding permit cleanly).
    bool cancel_queued(std::uint64_t request_id);

    // Expires centrally queued requests past `now`, returning their IDs and releasing permits.
    [[nodiscard]] std::vector<std::uint64_t>
    expire_queued(std::chrono::steady_clock::time_point now);

    // Earliest pending deadline across all centrally queued requests (nullopt if queue empty).
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point>
    earliest_queued_deadline() const;

    // Retries dispatching centrally queued requests after telemetry/restore-waiting updates free
    // up placement eligibility on surviving replicas.
    [[nodiscard]] std::vector<SlotReleaseResult> dispatch_ready_queued();

    // SubmissionCutFence (measurement boundary without blocking pre-cut drain):
    //  - `begin_submission_cut()` freezes new admissions (returning CutBlocked) while recording
    //    the exact set of pre-cut active requests that must drain before measurement proceeds.
    //  - `is_pre_cut_drained()` returns true once all pre-cut requests have released outstanding.
    //  - `end_submission_cut()` lifts the fence cleanly.
    [[nodiscard]] std::uint64_t begin_submission_cut();
    [[nodiscard]] bool is_pre_cut_drained() const;
    void end_submission_cut();

    // Idempotent two-step failure-domain isolation:
    //  Step 1 (`isolate_failure_domain`): immediately takes all replicas in `failure_domain_id`
    //    offline so no future request routes there, fails bound requests on that domain, and
    //    bounces/re-dispatches unbound requests to surviving healthy domains.
    //  Step 2 (`finalize_domain_teardown`): marks background destruction complete.
    [[nodiscard]] FailureDomainIsolationResult
    isolate_failure_domain(std::uint32_t failure_domain_id, std::string reason);
    void finalize_domain_teardown(std::uint32_t failure_domain_id);

    void request_stop();

    [[nodiscard]] ClusterRouterStats stats() const;
    [[nodiscard]] bool is_replica_healthy(std::uint32_t replica_id) const;

private:
    enum class RequestPhase : std::uint8_t { Queued, AssignedUnbound, Bound };

    struct ReplicaState {
        ReplicaTopologyDescriptor desc;
        bool healthy                 = true;
        bool teardown_complete       = false;
        std::string failure_reason;
        std::uint32_t assigned_slots = 0; // Resident + assigned-unbound count owned by router
        std::uint32_t paused_waiting_restore = 0;
        std::uint64_t queued_prefill_tokens  = 0;
        context_plane::PhysicalPoolBacking backing;
        context_plane::ReplicaPrefixSummary prefixes;
    };

    struct TrackedRequest {
        RouteRequestDescriptor desc;
        RequestPhase phase       = RequestPhase::Queued;
        std::uint32_t replica_id = 0;
        std::uint64_t cut_epoch  = 0;
        // Replica ID -> catalog revision at which this request bounced.
        std::map<std::uint32_t, std::uint64_t> bounced_revisions;
    };

    struct CandidateScore {
        std::uint32_t replica_id       = 0;
        std::uint32_t domain_id        = 0;
        std::uint32_t matched_tokens   = 0;
        int capacity_tier              = 2; // 0 = NoEviction, 1 = Evictable, 2 = Saturated
        double score                   = -1e30;
    };

    void rebuild_frontier_snapshot_locked();
    [[nodiscard]] std::size_t healthy_residency_capacity_locked() const noexcept;
    [[nodiscard]] std::size_t healthy_outstanding_capacity_locked() const noexcept;
    [[nodiscard]] std::optional<CandidateScore>
    select_best_replica_locked(const TrackedRequest& req,
                               std::optional<std::uint32_t> required_replica = {},
                               bool for_decode_handoff                       = false,
                               std::optional<std::uint32_t> exclude_replica  = {}) const;
    [[nodiscard]] std::pair<std::uint32_t, context_plane::StorageTier>
    match_prefix_locked(const ReplicaState& replica, const RouteRequestDescriptor& req) const;
    [[nodiscard]] double domain_mean_load_locked(std::uint32_t domain_id) const noexcept;
    [[nodiscard]] SlotReleaseResult dispatch_next_queued_locked(std::uint32_t preferred_replica);

    RoutingCostPolicy policy_;
    std::size_t max_pending_requests_ = 0;

    mutable std::mutex mutex_;
    std::vector<ReplicaState> replicas_;
    std::unordered_map<std::uint32_t, std::size_t> replica_index_;
    std::unordered_map<std::uint64_t, TrackedRequest> requests_;
    std::deque<std::uint64_t> central_queue_;

    // Snapshot pointer guarded by a tiny dedicated mutex so `frontier_snapshot()` NEVER contends
    // with `mutex_` (and can safely be called from many submitting threads concurrently).
    mutable std::mutex snapshot_mutex_;
    std::shared_ptr<const ActiveFrontierSnapshot> frontier_snapshot_;
    std::uint64_t snapshot_version_ = 0;

    std::size_t active_outstanding_ = 0;
    std::size_t active_resident_    = 0;
    bool cut_active_                = false;
    std::uint64_t cut_epoch_        = 0;
    std::size_t pre_cut_outstanding_ = 0;
    bool stopping_                  = false;

    std::uint64_t total_bounces_          = 0;
    std::uint64_t total_restore_handoffs_ = 0;
    std::uint64_t total_isolated_domains_ = 0;
};

} // namespace ninfer::runtime
