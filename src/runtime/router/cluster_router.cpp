#include "runtime/router/cluster_router.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace ninfer::runtime {

ClusterRouter::ClusterRouter(std::span<const ReplicaTopologyDescriptor> replicas,
                             std::size_t max_pending_requests, RoutingCostPolicy policy)
    : policy_(policy), max_pending_requests_(max_pending_requests),
      frontier_snapshot_(std::make_shared<const ActiveFrontierSnapshot>()) {
    if (replicas.empty())
        throw std::invalid_argument("ClusterRouter requires at least one replica");
    replicas_.reserve(replicas.size());
    for (std::size_t i = 0; i < replicas.size(); ++i) {
        const auto& desc = replicas[i];
        if (!desc.max_concurrency)
            throw std::invalid_argument("ClusterRouter replica max_concurrency must be positive");
        if (!replica_index_.emplace(desc.replica_id, i).second)
            throw std::invalid_argument("ClusterRouter duplicate replica_id");
        ReplicaState state;
        state.desc                   = desc;
        state.prefixes.replica_id    = desc.replica_id;
        state.prefixes.catalog_revision = 1;
        replicas_.push_back(std::move(state));
    }
}

std::shared_ptr<const ActiveFrontierSnapshot> ClusterRouter::frontier_snapshot() const {
    std::lock_guard lock(snapshot_mutex_);
    return frontier_snapshot_;
}

void ClusterRouter::rebuild_frontier_snapshot_locked() {
    std::set<std::uint32_t> merged;
    for (const auto& r : replicas_) {
        if (!r.healthy) continue;
        merged.insert(r.prefixes.active_frontiers.begin(), r.prefixes.active_frontiers.end());
    }
    auto next      = std::make_shared<ActiveFrontierSnapshot>();
    next->version  = ++snapshot_version_;
    next->frontiers.assign(merged.begin(), merged.end());
    std::lock_guard slock(snapshot_mutex_);
    frontier_snapshot_ = std::move(next);
}

void ClusterRouter::update_prefix_summary(const context_plane::ReplicaPrefixSummary& summary) {
    std::lock_guard lock(mutex_);
    const auto it = replica_index_.find(summary.replica_id);
    if (it == replica_index_.end())
        throw std::invalid_argument("ClusterRouter unknown replica_id in prefix summary");
    auto& state = replicas_[it->second];
    if (!state.healthy) return;
    if (summary.catalog_revision < state.prefixes.catalog_revision) return;
    state.prefixes = summary;
    rebuild_frontier_snapshot_locked();
}

void ClusterRouter::update_load_telemetry(std::uint32_t replica_id,
                                          const ReplicaLoadTelemetry& telemetry) {
    std::lock_guard lock(mutex_);
    const auto it = replica_index_.find(replica_id);
    if (it == replica_index_.end())
        throw std::invalid_argument("ClusterRouter unknown replica_id in load telemetry");
    auto& state                  = replicas_[it->second];
    state.paused_waiting_restore = telemetry.paused_waiting_restore;
    state.queued_prefill_tokens  = telemetry.queued_prefill_tokens;
    state.backing                = telemetry.backing;
}

std::size_t ClusterRouter::healthy_residency_capacity_locked() const noexcept {
    std::size_t total = 0;
    for (const auto& r : replicas_)
        if (r.healthy) total += r.desc.max_concurrency;
    return total;
}

std::size_t ClusterRouter::healthy_outstanding_capacity_locked() const noexcept {
    const auto cap = healthy_residency_capacity_locked();
    return cap ? cap + max_pending_requests_ : 0;
}

std::pair<std::uint32_t, context_plane::StorageTier>
ClusterRouter::match_prefix_locked(const ReplicaState& replica,
                                   const RouteRequestDescriptor& req) const {
    if (!req.allow_prefix_reuse || req.prefix_keys.empty() || replica.prefixes.entries.empty())
        return {0, context_plane::StorageTier::Device};
    // Scan precomputed keys from longest frontier downward for O(K) longest match.
    for (auto it = req.prefix_keys.keys.rbegin(); it != req.prefix_keys.keys.rend(); ++it) {
        const auto found = replica.prefixes.entries.find(it->second);
        if (found != replica.prefixes.entries.end()) return {it->first, found->second};
    }
    return {0, context_plane::StorageTier::Device};
}

double ClusterRouter::domain_mean_load_locked(std::uint32_t domain_id) const noexcept {
    double sum = 0.0;
    std::size_t n = 0;
    for (const auto& r : replicas_) {
        if (!r.healthy || r.desc.domain_id != domain_id) continue;
        sum += static_cast<double>(r.assigned_slots);
        ++n;
    }
    return n ? sum / static_cast<double>(n) : 0.0;
}

std::optional<ClusterRouter::CandidateScore>
ClusterRouter::select_best_replica_locked(const TrackedRequest& req,
                                          std::optional<std::uint32_t> required_replica,
                                          bool for_decode_handoff,
                                          std::optional<std::uint32_t> exclude_replica) const {
    std::optional<CandidateScore> best;
    std::optional<CandidateScore> bounced_fallback;

    for (const auto& r : replicas_) {
        if (!r.healthy) continue;
        if (required_replica && r.desc.replica_id != *required_replica) continue;
        if (exclude_replica && r.desc.replica_id == *exclude_replica) continue;
        if (for_decode_handoff) {
            if (r.desc.role == ReplicaRole::Prefill) continue;
        } else {
            if (r.desc.role == ReplicaRole::Decode) continue;
        }
        // Reserve room for locally paused requests waiting to restore on this replica.
        const std::uint32_t reserved_slots = r.assigned_slots + r.paused_waiting_restore;
        if (reserved_slots >= r.desc.max_concurrency) continue;

        const auto bounce_it = req.bounced_revisions.find(r.desc.replica_id);
        const bool bounced_same_rev =
            bounce_it != req.bounced_revisions.end() &&
            bounce_it->second == r.prefixes.catalog_revision;

        const auto [matched_tokens, match_tier] = match_prefix_locked(r, req.desc);
        const std::uint64_t new_tokens =
            req.desc.prompt_tokens > matched_tokens ? req.desc.prompt_tokens - matched_tokens : 0;

        // Capacity tier: 0 = fits without eviction (or unknown backing), 1 = fits via eviction.
        int cap_tier = 0;
        const bool has_backing_stats = r.backing.device.capacity_tokens > 0;
        const double kv_util         = r.backing.kv_pressure();
        if (has_backing_stats) {
            if (r.backing.total_free_tokens() >= new_tokens &&
                kv_util < policy_.hard_eviction_kv_threshold) {
                cap_tier = 0;
            } else if (r.backing.total_reclaimable_tokens() >= new_tokens) {
                cap_tier = 1;
            } else {
                // Replica physically cannot hold this prompt right now -> skip!
                continue;
            }
        } else if (kv_util >= policy_.hard_eviction_kv_threshold) {
            cap_tier = 1;
        }

        // Joint cost model:
        // Score(r) = alpha*saved_prefill - beta*queue_wait - gamma*kv_pressure - delta*ep_skew
        const double tier_factor =
            match_tier == context_plane::StorageTier::Device ? 1.0 : policy_.host_prefix_discount;
        const double saved_prefill =
            static_cast<double>(matched_tokens) * policy_.prefill_ms_per_token * tier_factor;

        const double load_ratio = static_cast<double>(r.assigned_slots) /
                                  static_cast<double>(r.desc.max_concurrency);
        const double queue_wait =
            static_cast<double>(r.assigned_slots) * policy_.active_request_wait_ms +
            (load_ratio * load_ratio) * policy_.load_convex_penalty_ms +
            static_cast<double>(r.queued_prefill_tokens) * policy_.prefill_ms_per_token;

        const double kv_penalty =
            (kv_util * kv_util) * policy_.kv_pressure_scale_ms +
            (cap_tier == 1 ? policy_.eviction_surcharge_ms : 0.0);

        double ep_skew = 0.0;
        if (r.desc.coupled_ep) {
            const double mean   = domain_mean_load_locked(r.desc.domain_id);
            const double excess = std::max(0.0, static_cast<double>(r.assigned_slots) - mean);
            ep_skew             = excess * policy_.ep_skew_ms_per_excess_req;
        }

        const double score = policy_.alpha_saved_prefill * saved_prefill -
                             policy_.beta_queue_wait * queue_wait -
                             policy_.gamma_kv_pressure * kv_penalty -
                             policy_.delta_ep_skew * ep_skew;

        const CandidateScore cand{r.desc.replica_id, r.desc.domain_id, matched_tokens, cap_tier,
                                  score};
        const auto better = [](const CandidateScore& a, const CandidateScore& b) {
            if (a.capacity_tier != b.capacity_tier) return a.capacity_tier < b.capacity_tier;
            if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
            return a.replica_id < b.replica_id;
        };

        if (bounced_same_rev) {
            if (!bounced_fallback || better(cand, *bounced_fallback)) bounced_fallback = cand;
        } else {
            if (!best || better(cand, *best)) best = cand;
        }
    }
    return best ? best : bounced_fallback;
}

RouteDecision ClusterRouter::admit_and_route(RouteRequestDescriptor request) {
    std::lock_guard lock(mutex_);
    if (stopping_) return {RouteOutcomeKind::Unavailable};
    if (cut_active_) return {RouteOutcomeKind::CutBlocked, 0, 0, 0, 0.0, cut_epoch_};

    const auto out_cap = healthy_outstanding_capacity_locked();
    const auto res_cap = healthy_residency_capacity_locked();
    if (!out_cap || !res_cap) return {RouteOutcomeKind::Unavailable};
    if (active_outstanding_ >= out_cap) return {RouteOutcomeKind::Overloaded};
    if (requests_.contains(request.request_id))
        throw std::invalid_argument("ClusterRouter duplicate request_id");

    const std::uint64_t req_id = request.request_id;
    TrackedRequest tracked;
    tracked.desc      = std::move(request);
    tracked.cut_epoch = cut_epoch_;

    ++active_outstanding_;

    // Try immediate residency assignment when GlobalResidencyGate allows and no central queue
    // backlog is waiting ahead (FIFO fairness).
    if (active_resident_ < res_cap && central_queue_.empty()) {
        if (const auto chosen = select_best_replica_locked(tracked)) {
            auto& replica = replicas_[replica_index_.at(chosen->replica_id)];
            ++replica.assigned_slots;
            replica.queued_prefill_tokens +=
                tracked.desc.prompt_tokens > chosen->matched_tokens
                    ? tracked.desc.prompt_tokens - chosen->matched_tokens
                    : 0;
            ++active_resident_;
            tracked.phase      = RequestPhase::AssignedUnbound;
            tracked.replica_id = chosen->replica_id;
            requests_.emplace(req_id, std::move(tracked));
            return {RouteOutcomeKind::Assigned, chosen->replica_id, chosen->domain_id,
                    chosen->matched_tokens, chosen->score, cut_epoch_};
        }
    }

    // Hold GlobalOutstandingGate permit and wait in central queue for residency.
    tracked.phase = RequestPhase::Queued;
    requests_.emplace(req_id, std::move(tracked));
    central_queue_.push_back(req_id);
    return {RouteOutcomeKind::Queued, 0, 0, 0, 0.0, cut_epoch_};
}

RouteDecision ClusterRouter::select_decode_handoff_target(
    std::uint64_t request_id, std::uint32_t prompt_tokens,
    std::optional<std::uint32_t> exclude_replica) {
    std::lock_guard lock(mutex_);
    if (stopping_) return {RouteOutcomeKind::Unavailable};
    TrackedRequest probe;
    probe.desc.request_id         = request_id;
    probe.desc.prompt_tokens      = prompt_tokens;
    probe.desc.allow_prefix_reuse = false;
    const auto chosen =
        select_best_replica_locked(probe, std::nullopt, /*for_decode_handoff=*/true,
                                   exclude_replica);
    if (!chosen) return {RouteOutcomeKind::Overloaded};
    return {RouteOutcomeKind::Assigned, chosen->replica_id, chosen->domain_id,
            chosen->matched_tokens, chosen->score, cut_epoch_};
}

void ClusterRouter::mark_bound(std::uint64_t request_id) {
    std::lock_guard lock(mutex_);
    const auto it = requests_.find(request_id);
    if (it == requests_.end()) return;
    if (it->second.phase == RequestPhase::AssignedUnbound) {
        it->second.phase = RequestPhase::Bound;
    }
}

RouteDecision ClusterRouter::bounce_unbound(std::uint64_t request_id, std::uint32_t replica_id,
                                            std::uint64_t failed_catalog_revision) {
    std::lock_guard lock(mutex_);
    const auto it = requests_.find(request_id);
    if (it == requests_.end())
        throw std::logic_error("ClusterRouter bounce_unbound for unknown request");
    auto& req = it->second;
    if (req.phase != RequestPhase::AssignedUnbound || req.replica_id != replica_id)
        throw std::logic_error("ClusterRouter bounce_unbound requires an assigned unbound request");

    auto& old_replica = replicas_[replica_index_.at(replica_id)];
    if (old_replica.assigned_slots > 0) --old_replica.assigned_slots;
    if (active_resident_ > 0) --active_resident_;
    ++total_bounces_;
    req.bounced_revisions[replica_id] = failed_catalog_revision;

    // Try immediately placing on another healthy replica (preserving GlobalOutstandingGate permit).
    const auto res_cap = healthy_residency_capacity_locked();
    if (!stopping_ && active_resident_ < res_cap) {
        if (const auto chosen = select_best_replica_locked(req)) {
            if (chosen->replica_id != replica_id ||
                old_replica.prefixes.catalog_revision != failed_catalog_revision) {
                auto& next_rep = replicas_[replica_index_.at(chosen->replica_id)];
                ++next_rep.assigned_slots;
                ++active_resident_;
                req.phase      = RequestPhase::AssignedUnbound;
                req.replica_id = chosen->replica_id;
                return {RouteOutcomeKind::Assigned, chosen->replica_id, chosen->domain_id,
                        chosen->matched_tokens, chosen->score, req.cut_epoch};
            }
        }
    }

    // Otherwise push to front of central queue so bounced request does not lose fairness.
    req.phase      = RequestPhase::Queued;
    req.replica_id = 0;
    central_queue_.push_front(request_id);
    return {RouteOutcomeKind::Queued, 0, 0, 0, 0.0, req.cut_epoch};
}

void ClusterRouter::set_local_restore_waiting(std::uint32_t replica_id, std::uint32_t count) {
    std::lock_guard lock(mutex_);
    const auto it = replica_index_.find(replica_id);
    if (it == replica_index_.end())
        throw std::invalid_argument("ClusterRouter unknown replica_id in restore count");
    replicas_[it->second].paused_waiting_restore = count;
}

SlotReleaseResult ClusterRouter::dispatch_next_queued_locked(std::uint32_t preferred_replica) {
    const auto res_cap = healthy_residency_capacity_locked();
    if (stopping_ || active_resident_ >= res_cap || central_queue_.empty()) return {};

    for (auto qit = central_queue_.begin(); qit != central_queue_.end(); ++qit) {
        const auto req_id = *qit;
        const auto rit    = requests_.find(req_id);
        if (rit == requests_.end() || rit->second.phase != RequestPhase::Queued) {
            central_queue_.erase(qit);
            return dispatch_next_queued_locked(preferred_replica);
        }
        auto& req = rit->second;
        // Prefer the replica that just freed a slot if it's healthy & not bounced at same rev,
        // otherwise select globally best replica.
        auto chosen = select_best_replica_locked(req);
        if (!chosen) continue;
        auto& replica = replicas_[replica_index_.at(chosen->replica_id)];
        ++replica.assigned_slots;
        ++active_resident_;
        req.phase      = RequestPhase::AssignedUnbound;
        req.replica_id = chosen->replica_id;
        central_queue_.erase(qit);
        return {SlotReleaseAction::DispatchQueued, req_id, chosen->replica_id, chosen->domain_id,
                chosen->matched_tokens};
    }
    return {};
}

SlotReleaseResult ClusterRouter::on_resident_freed(std::uint32_t replica_id,
                                                   std::uint64_t request_id,
                                                   bool release_outstanding) {
    std::lock_guard lock(mutex_);
    const auto rep_it = replica_index_.find(replica_id);
    if (rep_it == replica_index_.end())
        throw std::invalid_argument("ClusterRouter unknown replica_id in on_resident_freed");
    auto& replica = replicas_[rep_it->second];

    const auto req_it = requests_.find(request_id);
    if (req_it != requests_.end() && req_it->second.replica_id == replica_id &&
        req_it->second.phase != RequestPhase::Queued) {
        if (replica.assigned_slots > 0) --replica.assigned_slots;
        if (active_resident_ > 0) --active_resident_;
        if (release_outstanding) {
            if (cut_active_ && req_it->second.cut_epoch < cut_epoch_ && pre_cut_outstanding_ > 0)
                --pre_cut_outstanding_;
            if (active_outstanding_ > 0) --active_outstanding_;
            requests_.erase(req_it);
        } else {
            // Request paused locally: keeps its GlobalOutstandingGate permit, frees residency.
            req_it->second.phase = RequestPhase::Bound;
        }
    }

    // Anti-starvation invariant: if this healthy replica has locally paused/preempted requests
    // waiting to restore, hand the freed residency permit directly in-place to the local restore!
    if (replica.healthy && replica.paused_waiting_restore > 0 &&
        replica.assigned_slots < replica.desc.max_concurrency &&
        active_resident_ < healthy_residency_capacity_locked()) {
        --replica.paused_waiting_restore;
        ++replica.assigned_slots;
        ++active_resident_;
        ++total_restore_handoffs_;
        return {SlotReleaseAction::HandoffLocalRestore, 0, replica.desc.replica_id,
                replica.desc.domain_id, 0};
    }

    return dispatch_next_queued_locked(replica_id);
}

bool ClusterRouter::cancel_queued(std::uint64_t request_id) {
    std::lock_guard lock(mutex_);
    const auto it = requests_.find(request_id);
    if (it == requests_.end() || it->second.phase != RequestPhase::Queued) return false;
    if (cut_active_ && it->second.cut_epoch < cut_epoch_ && pre_cut_outstanding_ > 0)
        --pre_cut_outstanding_;
    if (active_outstanding_ > 0) --active_outstanding_;
    requests_.erase(it);
    std::erase(central_queue_, request_id);
    return true;
}

std::vector<std::uint64_t>
ClusterRouter::expire_queued(std::chrono::steady_clock::time_point now) {
    std::lock_guard lock(mutex_);
    std::vector<std::uint64_t> expired;
    for (auto it = central_queue_.begin(); it != central_queue_.end();) {
        const auto req_it = requests_.find(*it);
        if (req_it == requests_.end()) {
            it = central_queue_.erase(it);
            continue;
        }
        const auto dl = req_it->second.desc.deadline;
        if (dl != std::chrono::steady_clock::time_point{} && now >= dl) {
            expired.push_back(*it);
            if (cut_active_ && req_it->second.cut_epoch < cut_epoch_ && pre_cut_outstanding_ > 0)
                --pre_cut_outstanding_;
            if (active_outstanding_ > 0) --active_outstanding_;
            requests_.erase(req_it);
            it = central_queue_.erase(it);
        } else {
            ++it;
        }
    }
    return expired;
}

std::optional<std::chrono::steady_clock::time_point>
ClusterRouter::earliest_queued_deadline() const {
    std::lock_guard lock(mutex_);
    std::optional<std::chrono::steady_clock::time_point> earliest;
    for (const auto id : central_queue_) {
        const auto it = requests_.find(id);
        if (it == requests_.end()) continue;
        const auto dl = it->second.desc.deadline;
        if (dl == std::chrono::steady_clock::time_point{}) continue;
        if (!earliest || dl < *earliest) earliest = dl;
    }
    return earliest;
}

std::vector<SlotReleaseResult> ClusterRouter::dispatch_ready_queued() {
    std::lock_guard lock(mutex_);
    std::vector<SlotReleaseResult> dispatched;
    const auto res_cap = healthy_residency_capacity_locked();
    while (!stopping_ && active_resident_ < res_cap && !central_queue_.empty()) {
        auto next = dispatch_next_queued_locked(0);
        if (next.action != SlotReleaseAction::DispatchQueued) break;
        dispatched.push_back(next);
    }
    return dispatched;
}

std::uint64_t ClusterRouter::begin_submission_cut() {
    std::lock_guard lock(mutex_);
    if (cut_active_) throw std::logic_error("ClusterRouter overlapping SubmissionCutFence");
    cut_active_          = true;
    ++cut_epoch_;
    pre_cut_outstanding_ = active_outstanding_;
    return cut_epoch_;
}

bool ClusterRouter::is_pre_cut_drained() const {
    std::lock_guard lock(mutex_);
    return !cut_active_ || pre_cut_outstanding_ == 0;
}

void ClusterRouter::end_submission_cut() {
    std::lock_guard lock(mutex_);
    cut_active_          = false;
    pre_cut_outstanding_ = 0;
}

FailureDomainIsolationResult
ClusterRouter::isolate_failure_domain(std::uint32_t failure_domain_id, std::string reason) {
    std::lock_guard lock(mutex_);
    FailureDomainIsolationResult result;

    std::vector<std::uint32_t> affected_replicas;
    for (auto& r : replicas_) {
        if (r.desc.failure_domain_id != failure_domain_id) continue;
        if (r.healthy) {
            r.healthy        = false;
            r.failure_reason = reason;
            r.assigned_slots = 0;
            r.paused_waiting_restore = 0;
            r.prefixes.active_frontiers.clear();
            r.prefixes.entries.clear();
            affected_replicas.push_back(r.desc.replica_id);
        }
    }
    if (affected_replicas.empty()) {
        // Idempotent: already isolated (or unknown domain).
        result.newly_isolated      = false;
        result.cluster_unavailable = healthy_residency_capacity_locked() == 0;
        return result;
    }

    result.newly_isolated = true;
    ++total_isolated_domains_;
    rebuild_frontier_snapshot_locked();

    const auto is_affected = [&](std::uint32_t replica_id) {
        return std::find(affected_replicas.begin(), affected_replicas.end(), replica_id) !=
               affected_replicas.end();
    };

    std::vector<std::uint64_t> unbound_to_rebalance;
    for (auto it = requests_.begin(); it != requests_.end();) {
        auto& req = it->second;
        if (req.phase == RequestPhase::Bound && is_affected(req.replica_id)) {
            result.failed_bound_requests.push_back(it->first);
            if (active_resident_ > 0) --active_resident_;
            if (active_outstanding_ > 0) --active_outstanding_;
            if (cut_active_ && req.cut_epoch < cut_epoch_ && pre_cut_outstanding_ > 0)
                --pre_cut_outstanding_;
            it = requests_.erase(it);
        } else if (req.phase == RequestPhase::AssignedUnbound && is_affected(req.replica_id)) {
            // Unbound request can be transparently bounced to surviving healthy replicas!
            if (active_resident_ > 0) --active_resident_;
            req.phase      = RequestPhase::Queued;
            req.replica_id = 0;
            unbound_to_rebalance.push_back(it->first);
            ++it;
        } else {
            ++it;
        }
    }
    for (auto it = unbound_to_rebalance.rbegin(); it != unbound_to_rebalance.rend(); ++it)
        central_queue_.push_front(*it);

    result.cluster_unavailable = healthy_residency_capacity_locked() == 0;
    if (!result.cluster_unavailable) {
        while (active_resident_ < healthy_residency_capacity_locked() && !central_queue_.empty()) {
            auto dispatched = dispatch_next_queued_locked(0);
            if (dispatched.action != SlotReleaseAction::DispatchQueued) break;
            result.rebalanced_dispatches.push_back(dispatched);
        }
    }
    for (const auto id : unbound_to_rebalance) {
        const auto it = requests_.find(id);
        if (it != requests_.end() && it->second.phase == RequestPhase::Queued)
            result.requeued_unbound_requests.push_back(id);
    }
    return result;
}

void ClusterRouter::finalize_domain_teardown(std::uint32_t failure_domain_id) {
    std::lock_guard lock(mutex_);
    for (auto& r : replicas_)
        if (r.desc.failure_domain_id == failure_domain_id) r.teardown_complete = true;
}

void ClusterRouter::request_stop() {
    std::lock_guard lock(mutex_);
    stopping_ = true;
}

ClusterRouterStats ClusterRouter::stats() const {
    std::lock_guard lock(mutex_);
    std::size_t healthy = 0;
    for (const auto& r : replicas_)
        if (r.healthy) ++healthy;
    return {healthy,
            healthy_residency_capacity_locked(),
            healthy_outstanding_capacity_locked(),
            active_outstanding_,
            active_resident_,
            central_queue_.size(),
            total_bounces_,
            total_restore_handoffs_,
            total_isolated_domains_};
}

bool ClusterRouter::is_replica_healthy(std::uint32_t replica_id) const {
    std::lock_guard lock(mutex_);
    const auto it = replica_index_.find(replica_id);
    return it != replica_index_.end() && replicas_[it->second].healthy;
}

} // namespace ninfer::runtime
