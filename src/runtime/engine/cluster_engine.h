#pragma once

#include "runtime/domain/execution_domain.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/instance.h"
#include "runtime/router/cluster_router.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Multi-replica cluster Generation core (R2, R4, R5):
//  - Routes incoming requests OFF-LOCK through `ClusterRouter` (versioned prefix frontier
//    snapshot + joint cost model + GlobalOutstandingGate + GlobalResidencyGate).
//  - Runs one `ExecutionDomain` Reactor thread per `domain_id`:
//      * Decoupled DP (`ep <= tp`): 1 Replica = 1 ExecutionDomain = 1 Reactor thread (isolated fault).
//      * Coupled EP   (`ep > tp`):  M Replicas = 1 ExecutionDomain = 1 Reactor thread multiplexing
//        `wake_eventfd` + all M `ReplicaGroup::poll_fd()` via a single Linux `epoll`.
//  - Coordinates `MeasurementCommand` via `ClusterRouter::SubmissionCutFence` without blocking
//    pre-cut in-flight drain.
template <class Instance>
class ClusterEngineCore {
    friend class RequestSubmission<ClusterEngineCore,
                                   typename EngineCore<ReplicaInstance<typename Instance::ModelContract>>::Request>;

public:
    static constexpr EnginePurpose purpose = EnginePurpose::Generation;

    using ModelContract  = typename Instance::ModelContract;
    using ReplicaInst    = ReplicaInstance<ModelContract>;
    using ReplicaCore    = EngineCore<ReplicaInst>;
    using Request        = typename ReplicaCore::Request;
    using Submission     = RequestSubmission<ClusterEngineCore, Request>;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;
    using Clock          = std::chrono::steady_clock;

    ClusterEngineCore(Instance& instance, const EngineOptions& options,
                      ContextMachineCostModel context_cost)
        : instance_(instance),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)) {
        if (instance_.replicas.size() < 2)
            throw std::invalid_argument("ClusterEngineCore requires at least two replicas");

        std::vector<ReplicaTopologyDescriptor> descriptors;
        descriptors.reserve(instance_.replicas.size());
        std::map<std::uint32_t, std::vector<ReplicaInst*>> by_domain;
        for (const auto& rep : instance_.replicas) {
            descriptors.push_back({.replica_id        = rep->replica_id,
                                   .domain_id         = rep->domain_id,
                                   .failure_domain_id = rep->failure_domain_id,
                                   .max_concurrency   = options.max_concurrency,
                                   .coupled_ep        = rep->coupled_ep});
            by_domain[rep->domain_id].push_back(rep.get());
        }
        const RoutingCostPolicy routing_policy =
            options.deployment ? RoutingCostPolicy::from_options(options.deployment->routing)
                               : RoutingCostPolicy{};
        router_ = std::make_unique<ClusterRouter>(descriptors, options.max_pending_requests,
                                                  routing_policy);

        for (auto& [domain_id, reps] : by_domain) {
            const auto failure_domain_id = reps.front()->failure_domain_id;
            const bool coupled_ep        = reps.size() > 1 && reps.front()->coupled_ep;
            const bool coupled_mtp_ep    = coupled_ep && reps.front()->coupled_mtp_ep;
            const bool coupled_vocab     = coupled_ep && reps.front()->coupled_vocab;
            const auto pp_size           = reps.front()->pp_size;

            std::vector<std::unique_ptr<ReplicaCore>> domain_replicas;
            domain_replicas.reserve(reps.size());
            for (auto* rep : reps) {
                typename ReplicaCore::ReplicaHostHooks hooks;
                hooks.replica_id = rep->replica_id;
                hooks.coupled_ep = coupled_ep;
                if (!instance_.context_capacities.empty()) {
                    std::vector<std::uint32_t> replica_ranks;
                    for (const auto& rd : rep->executor->rank_descriptions())
                        replica_ranks.push_back(rd.rank);
                    if (!replica_ranks.empty() &&
                        std::all_of(replica_ranks.begin(), replica_ranks.end(), [&](auto r) {
                            return r < instance_.context_capacities.size();
                        })) {
                        hooks.device_token_capacity = estimate_replica_context_token_capacity(
                            instance_.context_capacities, replica_ranks);
                    }
                }
                hooks.on_bound = [this](std::uint32_t, std::uint64_t req_id) {
                    {
                        std::lock_guard lock(state_mutex_);
                        unbound_requests_.erase(req_id);
                    }
                    router_->mark_bound(req_id);
                };
                hooks.on_freed = [this](std::uint32_t rep_id, std::uint64_t req_id,
                                        bool release_outstanding) {
                    on_replica_slot_freed(rep_id, req_id, release_outstanding);
                };
                hooks.on_restore_waiting = [this](std::uint32_t rep_id, std::uint32_t count) {
                    router_->set_local_restore_waiting(rep_id, count);
                    if (router_->stats().central_queued > 0) try_dispatch_central_queue();
                };
                hooks.on_telemetry =
                    [this](std::uint32_t rep_id, const ReplicaLoadTelemetry& load,
                           const std::optional<context_plane::ReplicaPrefixSummary>& summary) {
                        router_->update_load_telemetry(rep_id, load);
                        if (summary) router_->update_prefix_summary(*summary);
                        if (router_->stats().central_queued > 0) try_dispatch_central_queue();
                    };
                hooks.on_wake_domain = [this, domain_id]() {
                    if (!domains_alive_.load(std::memory_order_acquire)) return;
                    auto it = domains_.find(domain_id);
                    if (it != domains_.end()) it->second->wake();
                };
                hooks.wall_tracker = wall_tracker_;
                auto core = std::make_unique<ReplicaCore>(
                    *rep, options, context_cost, typename ReplicaCore::HostedModeTag{},
                    std::move(hooks));
                replica_cores_[rep->replica_id] = core.get();
                domain_replicas.push_back(std::move(core));
            }

            typename Domain::Config cfg;
            cfg.domain_id              = domain_id;
            cfg.failure_domain_id      = failure_domain_id;
            cfg.planner.replica_count  = static_cast<std::uint32_t>(reps.size());
            cfg.planner.pp_size        = pp_size;
            cfg.planner.coupled_ep     = coupled_ep;
            cfg.planner.coupled_mtp_ep = coupled_mtp_ep;
            cfg.planner.coupled_vocab  = coupled_vocab;
            if (options.deployment) {
                const auto& sc = options.deployment->scheduler;
                cfg.planner.graph_pad_skew_threshold      = sc.graph_pad_skew_threshold;
                cfg.planner.cross_replica_prefill_budget  = sc.cross_replica_prefill_budget;
                cfg.planner.max_consecutive_prefill_steps = sc.max_consecutive_prefill_steps;
                cfg.planner.max_prefill_wait_steps         = sc.max_prefill_wait_steps;
                cfg.planner.allow_cross_replica_hybrid_moe = sc.allow_cross_replica_hybrid_moe;
                cfg.planner.enable_decode_lookahead        = sc.enable_decode_lookahead;
            } else {
                cfg.planner.max_prefill_wait_steps = 4;
            }
            cfg.fallback_poll_interval = std::chrono::milliseconds(1);
            cfg.on_isolated = [this](const FailureDomainIsolationResult& res) {
                on_failure_domain_isolated(res);
            };
            cfg.on_drop_dispatch = [this](std::shared_ptr<Request>& req) {
                if (!req) return;
                {
                    std::lock_guard lock(state_mutex_);
                    unbound_requests_.erase(req->id);
                    request_location_.erase(req->id);
                }
                fail_queued_request(
                    req, std::make_exception_ptr(RequestError(
                             RequestErrorKind::Unavailable, "inference engine is shutting down")));
            };
            cfg.on_stop = [](std::span<std::unique_ptr<ReplicaCore>> rs) {
                for (auto& r : rs) r->on_domain_failed("inference engine is shutting down");
            };
            if (domains_.empty()) {
                cfg.next_external_deadline = [this]() {
                    return router_->earliest_queued_deadline();
                };
                cfg.on_external_tick = [this]() { expire_central_queue(); };
            }

            auto dom = std::make_unique<Domain>(cfg, std::move(domain_replicas), router_.get());
            dom->run_on_reactor([](std::span<std::unique_ptr<ReplicaCore>> rs,
                                   const domain::DomainPlannerStats&) {
                for (auto& r : rs) r->bind_on_domain_thread();
            });
            domains_.emplace(domain_id, std::move(dom));
        }
        primary_prefix_domain_ = replica_cores_.begin()->second->prefix_domain();
    }

    ~ClusterEngineCore() noexcept {
        request_stop();
        for (auto& [id, dom] : domains_) dom->stop_and_join();
        domains_alive_.store(false, std::memory_order_release);
        domains_.clear();
    }

    ClusterEngineCore(const ClusterEngineCore&)            = delete;
    ClusterEngineCore& operator=(const ClusterEngineCore&) = delete;

    [[nodiscard]] std::optional<SpeculativeStartupSummary> take_speculative_startup() noexcept {
        return std::nullopt;
    }

    void request_stop() noexcept {
        {
            std::lock_guard slock(state_mutex_);
            std::lock_guard clock(cut_mutex_);
            stopping_.store(true, std::memory_order_release);
        }
        router_->request_stop();
        cut_cv_.notify_all();
        for (auto& [id, dom] : domains_) dom->request_stop();
        // Fail any still-centrally-queued or unbound requests immediately.
        std::unordered_map<std::uint64_t, std::shared_ptr<Request>> queued, unbound;
        {
            std::lock_guard lock(state_mutex_);
            queued.swap(queued_requests_);
            unbound.swap(unbound_requests_);
        }
        const auto err = std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "inference engine is shutting down"));
        for (auto& [req_id, req] : queued) fail_queued_request(req, err);
        for (auto& [req_id, req] : unbound) fail_queued_request(req, err);
    }

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        // Compute authoritative model prefix keys OFF-LOCK using lock-free frontier snapshot.
        PrecomputedPrefixKeys prefix_keys;
        if (options.execution.allow_prefix_reuse) {
            const auto frontier = router_->frontier_snapshot();
            prefix_keys         = compute_prefix_keys_off_lock(
                *frontier, prompt_summary.prompt_tokens, [&](std::uint32_t f) {
                    return prompt.prefix_key(f, primary_prefix_domain_);
                });
        }

        const std::uint64_t request_id        = next_request_id_.fetch_add(1, std::memory_order_relaxed);
        const std::uint64_t publication_order = next_pub_order_.fetch_add(1, std::memory_order_relaxed);

        // Prepare OutputSession & validate capacity OFF-LOCK on replica 0's shared frontend.
        auto* primary_core = replica_cores_.begin()->second;
        auto request       = primary_core->prepare_external_request(
            request_id, publication_order, std::move(prompt), prompt_summary, prepare_seconds,
            std::move(options), consumer_mode, std::move(observation), submitted, pending_deadline);

        RouteRequestDescriptor desc;
        desc.request_id              = request_id;
        desc.prompt_tokens           = prompt_summary.prompt_tokens;
        desc.estimated_output_tokens = request->options.execution.requested_output_tokens;
        desc.allow_prefix_reuse      = request->options.execution.allow_prefix_reuse;
        desc.prefix_keys             = std::move(prefix_keys);
        desc.deadline                = pending_deadline;

        for (;;) {
            if (Clock::now() >= pending_deadline) {
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired while waiting at measurement cut");
            }
            expire_central_queue();
            RouteDecision decision;
            {
                std::lock_guard lock(state_mutex_);
                if (stopping_.load(std::memory_order_acquire)) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "inference engine is unavailable");
                }
                decision = router_->admit_and_route(desc);
                if (decision.kind == RouteOutcomeKind::Queued) {
                    queued_requests_.emplace(request_id, request);
                } else if (decision.kind == RouteOutcomeKind::Assigned) {
                    request_location_[request_id] = {decision.domain_id, decision.replica_id};
                    unbound_requests_.emplace(request_id, request);
                }
            }
            if (decision.kind == RouteOutcomeKind::CutBlocked) {
                std::unique_lock lock(cut_mutex_);
                if (!cut_cv_.wait_until(lock, pending_deadline, [&] {
                        return stopping_.load(std::memory_order_acquire) ||
                               !cut_active_.load(std::memory_order_acquire);
                    })) {
                    throw RequestError(RequestErrorKind::QueueTimeout,
                                       "inference request expired at a measurement boundary");
                }
                if (stopping_.load(std::memory_order_acquire)) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "inference engine is unavailable");
                }
                continue;
            }
            if (decision.kind == RouteOutcomeKind::Overloaded) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            if (decision.kind == RouteOutcomeKind::Unavailable) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (decision.kind == RouteOutcomeKind::Assigned) {
                domains_.at(decision.domain_id)->dispatch(decision.replica_id, request);
            } else if (decision.kind == RouteOutcomeKind::Queued && !domains_.empty()) {
                domains_.begin()->second->wake();
            }
            return Submission(*this, std::move(request));
        }
    }

    [[nodiscard]] EngineSnapshot snapshot(SnapshotOptions options = {}) const {
        EngineSnapshot agg;
        agg.stamp = {snapshot_seq_.fetch_add(1, std::memory_order_relaxed) + 1,
                     observation_time_ns()};
        const auto rstats = router_->stats();
        {
            std::lock_guard lock(state_mutex_);
            agg.status = stopping_                       ? EngineStatus::Stopping
                         : rstats.healthy_replicas == 0 ? EngineStatus::Failed
                                                        : EngineStatus::Ready;
        }
        agg.runtime.waiting_requests = static_cast<std::uint32_t>(rstats.central_queued);
        const auto add_transfer      = [](ContextTransferSeries& dst,
                                     const ContextTransferSeries& src) {
            for (std::size_t d = 0; d < dst.size(); ++d) {
                dst[d].bytes += src[d].bytes;
                dst[d].seconds += src[d].seconds;
                dst[d].images += src[d].images;
                dst[d].page_groups += src[d].page_groups;
                dst[d].copy_operations += src[d].copy_operations;
            }
        };
        const auto add_prefix = [](PrefixCacheCounters& dst, const PrefixCacheCounters& src) {
            dst.retained += src.retained;
            dst.published += src.published;
            dst.released += src.released;
            dst.reclaimed += src.reclaimed;
            dst.adopted += src.adopted;
            dst.reused_tokens += src.reused_tokens;
        };
        const auto merge_dur = [](DurationCounter& dst, const DurationCounter& src) {
            dst.count += src.count;
            dst.total_ns += src.total_ns;
            dst.maximum_ns = std::max(dst.maximum_ns, src.maximum_ns);
        };
        const auto merge_counters = [&](ExecutionCounters& dst, const ExecutionCounters& src) {
            dst.units += src.units;
            dst.rows += src.rows;
            dst.input_tokens += src.input_tokens;
            dst.scheduled_positions += src.scheduled_positions;
            dst.active_wall_ns += src.active_wall_ns;
            merge_dur(dst.exposure.result, src.exposure.result);
            merge_dur(dst.exposure.resolution, src.exposure.resolution);
            merge_dur(dst.exposure.retirement, src.exposure.retirement);
            merge_dur(dst.exposure.total, src.exposure.total);
            for (std::size_t b = 0; b < dst.latency.bins.size(); ++b)
                dst.latency.bins[b] += src.latency.bins[b];
        };
        bool first = true;
        for (const auto& [rep_id, core] : replica_cores_) {
            auto s = core->snapshot(options);
            if (first) {
                agg.runtime.kv_pools = s.runtime.kv_pools;
                agg.runtime.context_transfers.kv.resize(s.runtime.context_transfers.kv.size());
                agg.decode_by_batch.resize(s.decode_by_batch.size());
                first = false;
            } else {
                for (std::size_t i = 0;
                     i < std::min(agg.runtime.kv_pools.size(), s.runtime.kv_pools.size()); ++i)
                    agg.runtime.kv_pools[i].occupied_page_groups +=
                        s.runtime.kv_pools[i].occupied_page_groups;
            }
            agg.runtime.waiting_requests += s.runtime.waiting_requests;
            agg.runtime.running_requests += s.runtime.running_requests;
            agg.runtime.prefilling_requests += s.runtime.prefilling_requests;
            agg.runtime.paused_requests += s.runtime.paused_requests;
            agg.runtime.replaying_requests += s.runtime.replaying_requests;
            agg.runtime.materializing_requests += s.runtime.materializing_requests;
            agg.runtime.decode_ready_requests += s.runtime.decode_ready_requests;
            agg.runtime.capture_pending_requests += s.runtime.capture_pending_requests;
            agg.runtime.terminal_pending_requests += s.runtime.terminal_pending_requests;
            agg.runtime.requests.submitted += s.runtime.requests.submitted;
            agg.runtime.requests.completed += s.runtime.requests.completed;
            agg.runtime.requests.cancelled += s.runtime.requests.cancelled;
            agg.runtime.requests.failed += s.runtime.requests.failed;
            agg.runtime.generated_tokens += s.runtime.generated_tokens;
            agg.runtime.injected_control_tokens += s.runtime.injected_control_tokens;
            agg.runtime.speculative_rounds += s.runtime.speculative_rounds;
            agg.runtime.speculative_proposed_tokens += s.runtime.speculative_proposed_tokens;
            agg.runtime.speculative_draft_tokens += s.runtime.speculative_draft_tokens;
            agg.runtime.speculative_accepted_tokens += s.runtime.speculative_accepted_tokens;
            agg.runtime.speculative_bypass_steps += s.runtime.speculative_bypass_steps;
            agg.runtime.speculative_fallback_steps += s.runtime.speculative_fallback_steps;
            agg.runtime.speculative_committed_draft_tokens +=
                s.runtime.speculative_committed_draft_tokens;
            if (agg.runtime.speculative_attempted_per_position.size() <
                s.runtime.speculative_attempted_per_position.size()) {
                agg.runtime.speculative_attempted_per_position.resize(
                    s.runtime.speculative_attempted_per_position.size());
            }
            for (std::size_t i = 0; i < s.runtime.speculative_attempted_per_position.size(); ++i)
                agg.runtime.speculative_attempted_per_position[i] +=
                    s.runtime.speculative_attempted_per_position[i];
            if (agg.runtime.speculative_accepted_per_position.size() <
                s.runtime.speculative_accepted_per_position.size()) {
                agg.runtime.speculative_accepted_per_position.resize(
                    s.runtime.speculative_accepted_per_position.size());
            }
            for (std::size_t i = 0; i < s.runtime.speculative_accepted_per_position.size(); ++i)
                agg.runtime.speculative_accepted_per_position[i] +=
                    s.runtime.speculative_accepted_per_position[i];
            agg.runtime.computed_prefill_tokens += s.runtime.computed_prefill_tokens;
            agg.runtime.committed_decode_tokens += s.runtime.committed_decode_tokens;
            agg.runtime.prompt_tokens += s.runtime.prompt_tokens;
            agg.runtime.reused_prompt_tokens += s.runtime.reused_prompt_tokens;
            agg.runtime.decode_rounds += s.runtime.decode_rounds;
            agg.runtime.decode_row_rounds += s.runtime.decode_row_rounds;
            agg.runtime.active_captures_completed += s.runtime.active_captures_completed;
            agg.runtime.active_captures_aborted += s.runtime.active_captures_aborted;
            agg.runtime.preemptions += s.runtime.preemptions;
            agg.runtime.snapshot_restores += s.runtime.snapshot_restores;
            agg.runtime.direct_restores += s.runtime.direct_restores;
            agg.runtime.replay_restores += s.runtime.replay_restores;
            agg.runtime.replayed_tokens += s.runtime.replayed_tokens;
            agg.runtime.root_selections += s.runtime.root_selections;
            agg.runtime.checkpoint_selections += s.runtime.checkpoint_selections;
            agg.runtime.last_selected_frontier_tokens = std::max(
                agg.runtime.last_selected_frontier_tokens, s.runtime.last_selected_frontier_tokens);
            agg.runtime.state_moves += s.runtime.state_moves;
            agg.runtime.state_forks += s.runtime.state_forks;
            agg.runtime.materialization_state_forks += s.runtime.materialization_state_forks;
            agg.runtime.state_restores += s.runtime.state_restores;
            agg.runtime.pressure_spill_pages += s.runtime.pressure_spill_pages;
            agg.runtime.partial_tail_cow_pages += s.runtime.partial_tail_cow_pages;
            agg.runtime.state_objects += s.runtime.state_objects;
            agg.runtime.history_objects += s.runtime.history_objects;
            agg.runtime.actual_context_transfer_seconds +=
                s.runtime.actual_context_transfer_seconds;
            add_transfer(agg.runtime.context_transfers.state, s.runtime.context_transfers.state);
            if (agg.runtime.context_transfers.kv.size() < s.runtime.context_transfers.kv.size())
                agg.runtime.context_transfers.kv.resize(s.runtime.context_transfers.kv.size());
            for (std::size_t i = 0; i < s.runtime.context_transfers.kv.size(); ++i)
                add_transfer(agg.runtime.context_transfers.kv[i],
                             s.runtime.context_transfers.kv[i]);
            add_prefix(agg.runtime.prefix_cache.input_replay, s.runtime.prefix_cache.input_replay);
            add_prefix(agg.runtime.prefix_cache.long_anchor, s.runtime.prefix_cache.long_anchor);
            add_prefix(agg.runtime.prefix_cache.shared_prefix,
                       s.runtime.prefix_cache.shared_prefix);
            add_prefix(agg.runtime.prefix_cache.continuation, s.runtime.prefix_cache.continuation);
            agg.runtime.context_metadata.budget_bytes += s.runtime.context_metadata.budget_bytes;
            agg.runtime.context_metadata.allocated_bytes +=
                s.runtime.context_metadata.allocated_bytes;
            agg.runtime.context_metadata.reserved_bytes +=
                s.runtime.context_metadata.reserved_bytes;
            agg.runtime.host_work.engine_boundary_ns += s.runtime.host_work.engine_boundary_ns;
            agg.runtime.host_work.session_call_ns += s.runtime.host_work.session_call_ns;
            agg.runtime.host_work.executor_poll_ns += s.runtime.host_work.executor_poll_ns;
            agg.runtime.host_work.engine_commit_output_ns +=
                s.runtime.host_work.engine_commit_output_ns;
            agg.runtime.host_work.engine_maintenance_ns +=
                s.runtime.host_work.engine_maintenance_ns;
            agg.runtime.host_work.scheduler_yield_ns += s.runtime.host_work.scheduler_yield_ns;
            agg.runtime.host_work.executor_flush_ns += s.runtime.host_work.executor_flush_ns;
            agg.runtime.host_work.decode_host_ns += s.runtime.host_work.decode_host_ns;
            agg.runtime.host_work.decode_scheduler_yield_ns +=
                s.runtime.host_work.decode_scheduler_yield_ns;
            agg.runtime.host_work.prefill_host_ns += s.runtime.host_work.prefill_host_ns;
            agg.runtime.host_work.prefill_scheduler_yield_ns +=
                s.runtime.host_work.prefill_scheduler_yield_ns;
            agg.runtime.host_work.control_host_ns += s.runtime.host_work.control_host_ns;
            agg.runtime.host_work.control_scheduler_yield_ns +=
                s.runtime.host_work.control_scheduler_yield_ns;
            agg.runtime.host_work.prefill_units += s.runtime.host_work.prefill_units;
            agg.runtime.host_work.control_units += s.runtime.host_work.control_units;
            agg.runtime.host_work.stats_publication_ns += s.runtime.host_work.stats_publication_ns;
            agg.runtime.host_work.stats_publication_invocations +=
                s.runtime.host_work.stats_publication_invocations;
            for (std::size_t k = 0; k < agg.executions.size(); ++k)
                merge_counters(agg.executions[k], s.executions[k]);
            for (std::size_t b = 0;
                 b < std::min(agg.decode_by_batch.size(), s.decode_by_batch.size()); ++b)
                merge_counters(agg.decode_by_batch[b], s.decode_by_batch[b]);
            const auto map_rank = [&](std::uint32_t rank) {
                for (const auto& r : s.ranks)
                    if (r.rank == rank) return rank;
                return rank < s.ranks.size() ? s.ranks[rank].rank : rank;
            };
            for (auto pool : s.runtime.context_pools) {
                pool.rank = map_rank(pool.rank);
                agg.runtime.context_pools.push_back(std::move(pool));
            }
            for (auto res : s.runtime.context_resources) {
                res.rank = map_rank(res.rank);
                agg.runtime.context_resources.push_back(std::move(res));
            }
            const auto placement_offset = static_cast<std::uint32_t>(agg.runtime.placements.size());
            for (auto p : s.runtime.placements) {
                p.id += placement_offset;
                agg.runtime.placements.push_back(std::move(p));
            }
            agg.ranks.insert(agg.ranks.end(), s.ranks.begin(), s.ranks.end());
            agg.in_flight.insert(agg.in_flight.end(), s.in_flight.begin(), s.in_flight.end());
            if (options.include_requests && s.requests) {
                if (!agg.requests) agg.requests.emplace();
                agg.requests->insert(agg.requests->end(), s.requests->begin(), s.requests->end());
            }
        }
        // Replace replica-summed active_wall_ns with exact cluster union-of-intervals wall time for
        // compute kinds tracked across parallel DP replicas.
        const auto wall_now = observation_time_ns();
        for (const auto kind : {ExecutionKind::Prefill, ExecutionKind::Decode,
                                ExecutionKind::Replay, ExecutionKind::Control}) {
            agg.executions[static_cast<std::size_t>(kind)].active_wall_ns =
                wall_tracker_->elapsed_ns(kind, wall_now);
        }
        if (agg.requests) {
            std::sort(agg.requests->begin(), agg.requests->end(),
                      [](const auto& a, const auto& b) { return a.id < b.id; });
        }
        return agg;
    }

    [[nodiscard]] bool is_available() const {
        return !stopping_.load(std::memory_order_acquire) && router_->stats().healthy_replicas > 0;
    }

    [[nodiscard]] EngineSnapshot measure(MeasurementCommand command) {
        std::scoped_lock mlock(measure_mutex_);
        if (!is_available()) throw std::runtime_error("inference engine is unavailable");

        // SubmissionCutFence: block new admissions cleanly while pre-cut work drains.
        {
            std::lock_guard lock(cut_mutex_);
            cut_active_.store(true, std::memory_order_release);
        }
        (void)router_->begin_submission_cut();
        struct CutGuard {
            ClusterEngineCore* self;
            ~CutGuard() {
                self->router_->end_submission_cut();
                {
                    std::lock_guard lock(self->cut_mutex_);
                    self->cut_active_.store(false, std::memory_order_release);
                }
                self->cut_cv_.notify_all();
            }
        } guard{this};

        // Wait until all pre-cut requests release outstanding permits and domains are idle.
        for (;;) {
            if (!is_available()) throw std::runtime_error("inference engine is unavailable");
            expire_central_queue();
            if (router_->is_pre_cut_drained()) {
                bool all_idle = true;
                for (auto& [dom_id, dom] : domains_) {
                    if (dom->failed()) continue;
                    dom->run_on_reactor([&](std::span<std::unique_ptr<ReplicaCore>> rs,
                                            const domain::DomainPlannerStats&) {
                        for (auto& r : rs)
                            if (!r->is_idle_for_measurement()) all_idle = false;
                    });
                }
                if (all_idle) break;
            }
            std::unique_lock lock(cut_mutex_);
            cut_cv_.wait_for(lock, std::chrono::milliseconds(2), [&] {
                return stopping_.load(std::memory_order_acquire) || router_->is_pre_cut_drained();
            });
        }

        if (command.action == MeasurementAction::ResetStartup) wall_tracker_->reset();
        std::vector<Domain*> opened;
        try {
            for (auto& [dom_id, dom] : domains_) {
                if (dom->failed()) continue;
                dom->run_on_reactor([&](std::span<std::unique_ptr<ReplicaCore>> rs,
                                        const domain::DomainPlannerStats&) {
                    for (auto& r : rs) (void)r->measure_on_reactor(command);
                });
                if (command.action == MeasurementAction::Begin) opened.push_back(dom.get());
            }
        } catch (...) {
            if (command.action == MeasurementAction::Begin) {
                for (auto* dom : opened) {
                    if (dom->failed()) continue;
                    try {
                        dom->run_on_reactor([](std::span<std::unique_ptr<ReplicaCore>> rs,
                                               const domain::DomainPlannerStats&) {
                            for (auto& r : rs)
                                (void)r->measure_on_reactor({MeasurementAction::Cancel});
                        });
                    } catch (...) {}
                }
            }
            throw;
        }
        return snapshot();
    }

private:
    using Domain = domain::ExecutionDomain<ReplicaCore, std::shared_ptr<Request>>;

    void fail_queued_request(const std::shared_ptr<Request>& req, std::exception_ptr err) noexcept {
        {
            std::lock_guard lock(req->mutex);
            if (req->response_done) return;
            req->error         = std::move(err);
            req->response_done = true;
        }
        req->cv.notify_all();
    }

    void complete_queued_cancelled(const std::shared_ptr<Request>& req) noexcept {
        GenerationResult result;
        result.prompt        = req->prompt_summary;
        result.finish_reason = FinishReason::Cancelled;
        {
            std::lock_guard lock(req->mutex);
            if (req->response_done) return;
            req->result        = std::move(result);
            req->response_done = true;
        }
        req->cv.notify_all();
    }

    void notify_cut_if_drained() noexcept {
        if (cut_active_.load(std::memory_order_acquire) && router_->is_pre_cut_drained()) {
            std::lock_guard lock(cut_mutex_);
            cut_cv_.notify_all();
        }
    }

    void expire_central_queue() {
        const auto expired_ids = router_->expire_queued(Clock::now());
        if (expired_ids.empty()) return;
        std::vector<std::shared_ptr<Request>> expired;
        {
            std::lock_guard lock(state_mutex_);
            for (auto id : expired_ids) {
                auto it = queued_requests_.find(id);
                if (it != queued_requests_.end()) {
                    expired.push_back(std::move(it->second));
                    queued_requests_.erase(it);
                }
            }
        }
        const auto err = std::make_exception_ptr(RequestError(
            RequestErrorKind::QueueTimeout, "inference request expired while waiting in queue"));
        for (auto& req : expired) fail_queued_request(req, err);
        notify_cut_if_drained();
    }

    void try_dispatch_central_queue() {
        expire_central_queue();
        std::vector<std::tuple<std::uint32_t, std::uint32_t, std::shared_ptr<Request>>> dispatches;
        {
            std::lock_guard lock(state_mutex_);
            const auto ready = router_->dispatch_ready_queued();
            for (const auto& res : ready) {
                if (res.action != SlotReleaseAction::DispatchQueued) continue;
                auto it = queued_requests_.find(res.request_id);
                if (it != queued_requests_.end()) {
                    auto req = std::move(it->second);
                    queued_requests_.erase(it);
                    request_location_[res.request_id] = {res.domain_id, res.replica_id};
                    unbound_requests_[res.request_id] = req;
                    dispatches.emplace_back(res.domain_id, res.replica_id, std::move(req));
                }
            }
        }
        for (auto& [dom_id, rep_id, req] : dispatches) {
            auto dom = domains_.find(dom_id);
            if (dom != domains_.end()) dom->second->dispatch(rep_id, std::move(req));
        }
    }

    void on_failure_domain_isolated(const FailureDomainIsolationResult& isolated) {
        std::vector<std::tuple<std::uint32_t, std::uint32_t, std::shared_ptr<Request>>> dispatches;
        {
            std::lock_guard lock(state_mutex_);
            for (auto id : isolated.failed_bound_requests) {
                request_location_.erase(id);
                unbound_requests_.erase(id);
            }
            for (auto id : isolated.requeued_unbound_requests) {
                request_location_.erase(id);
                auto uit = unbound_requests_.find(id);
                if (uit != unbound_requests_.end()) {
                    queued_requests_.emplace(id, std::move(uit->second));
                    unbound_requests_.erase(uit);
                }
            }
            for (const auto& rebal : isolated.rebalanced_dispatches) {
                if (rebal.action != SlotReleaseAction::DispatchQueued) continue;
                std::shared_ptr<Request> req;
                if (auto qit = queued_requests_.find(rebal.request_id);
                    qit != queued_requests_.end()) {
                    req = std::move(qit->second);
                    queued_requests_.erase(qit);
                } else if (auto uit = unbound_requests_.find(rebal.request_id);
                           uit != unbound_requests_.end()) {
                    req = std::move(uit->second);
                    unbound_requests_.erase(uit);
                }
                if (req) {
                    request_location_[rebal.request_id] = {rebal.domain_id, rebal.replica_id};
                    unbound_requests_[rebal.request_id] = req;
                    dispatches.emplace_back(rebal.domain_id, rebal.replica_id, std::move(req));
                }
            }
        }
        for (auto& [dom_id, rep_id, req] : dispatches) {
            auto dom = domains_.find(dom_id);
            if (dom != domains_.end()) dom->second->dispatch(rep_id, std::move(req));
        }
        if (isolated.cluster_unavailable) {
            std::unordered_map<std::uint64_t, std::shared_ptr<Request>> queued;
            {
                std::lock_guard lock(state_mutex_);
                queued.swap(queued_requests_);
            }
            const auto err = std::make_exception_ptr(RequestError(
                RequestErrorKind::Unavailable, "all inference replicas are unavailable"));
            for (auto& [id, req] : queued) fail_queued_request(req, err);
        }
        notify_cut_if_drained();
    }

    void on_replica_slot_freed(std::uint32_t replica_id, std::uint64_t request_id,
                               bool release_outstanding) {
        std::shared_ptr<Request> next_req;
        std::uint32_t target_domain  = 0;
        std::uint32_t target_replica = 0;
        {
            std::lock_guard lock(state_mutex_);
            if (release_outstanding) {
                auto loc = request_location_.find(request_id);
                if (loc != request_location_.end() && loc->second.second == replica_id) {
                    request_location_.erase(loc);
                    unbound_requests_.erase(request_id);
                }
            }
            const auto res =
                router_->on_resident_freed(replica_id, request_id, release_outstanding);
            if (res.action == SlotReleaseAction::DispatchQueued) {
                auto it = queued_requests_.find(res.request_id);
                if (it != queued_requests_.end()) {
                    next_req = std::move(it->second);
                    queued_requests_.erase(it);
                    target_domain                      = res.domain_id;
                    target_replica                     = res.replica_id;
                    request_location_[res.request_id]  = {target_domain, target_replica};
                    unbound_requests_[res.request_id]  = next_req;
                }
            }
        }
        if (next_req) {
            auto dom = domains_.find(target_domain);
            if (dom != domains_.end()) dom->second->dispatch(target_replica, std::move(next_req));
        }
        notify_cut_if_drained();
    }

    void cancel_or_abandon(const std::shared_ptr<Request>& request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        std::shared_ptr<Request> cancelled_queued;
        std::optional<std::pair<std::uint32_t, std::uint32_t>> loc;
        {
            std::lock_guard lock(state_mutex_);
            if (router_->cancel_queued(request->id)) {
                auto it = queued_requests_.find(request->id);
                if (it != queued_requests_.end()) {
                    cancelled_queued = std::move(it->second);
                    queued_requests_.erase(it);
                }
            } else if (auto it = request_location_.find(request->id);
                       it != request_location_.end()) {
                loc = it->second;
            }
        }
        if (cancelled_queued) {
            complete_queued_cancelled(cancelled_queued);
            notify_cut_if_drained();
            return;
        }
        if (loc) {
            auto dom = domains_.find(loc->first);
            if (dom != domains_.end()) dom->second->cancel(loc->second, request->id);
        }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        std::lock_guard lock(request->mutex);
        request->consumer_released = true;
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        cancel_or_abandon(request);
        release_consumer(request);
    }

    void wait_for_admission(const std::shared_ptr<Request>& request,
                            const CancellationView& cancellation) {
        RequestWaiter::wait_for_admission(
            request, cancellation,
            [this](const std::shared_ptr<Request>& req) { cancel_or_abandon(req); });
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        return RequestWaiter::wait_for_request(
            std::move(request), sink, cancellation,
            [this](const std::shared_ptr<Request>& req) { cancel_or_abandon(req); },
            [this](const std::shared_ptr<Request>& req) { release_consumer(req); });
    }

    Instance& instance_;
    const std::chrono::milliseconds pending_timeout_;
    std::uint32_t primary_prefix_domain_ = 0;

    std::unique_ptr<ClusterRouter> router_;
    std::shared_ptr<ExecutionWallTracker> wall_tracker_ = std::make_shared<ExecutionWallTracker>();
    std::map<std::uint32_t, ReplicaCore*> replica_cores_;
    std::map<std::uint32_t, std::unique_ptr<Domain>> domains_;

    std::atomic<std::uint64_t> next_request_id_{1};
    std::atomic<std::uint64_t> next_pub_order_{1};
    mutable std::atomic<std::uint64_t> snapshot_seq_{0};

    mutable std::mutex state_mutex_;
    std::unordered_map<std::uint64_t, std::shared_ptr<Request>> queued_requests_;
    std::unordered_map<std::uint64_t, std::shared_ptr<Request>> unbound_requests_;
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>> request_location_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> domains_alive_{true};

    std::mutex measure_mutex_;
    std::mutex cut_mutex_;
    std::condition_variable cut_cv_;
    std::atomic<bool> cut_active_{false};
};

// Multi-replica cluster CausalScoring core:
// Runs serial scoring on replica 0 while dispatching matching lightweight auto_retire ZeroSource
// steps on coupled EP peers (indices 1..M-1 within replica 0's domain).
template <class Instance>
class ClusterScoringCore {
public:
    static constexpr EnginePurpose purpose = EnginePurpose::CausalScoring;

    using ModelContract  = typename Instance::ModelContract;
    using ReplicaInst    = ReplicaInstance<ModelContract>;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;

    explicit ClusterScoringCore(Instance& instance)
        : primary_(*instance.replicas.front(), collect_coupled_peers(instance)) {}

    ~ClusterScoringCore() noexcept { request_stop(); }

    ClusterScoringCore(const ClusterScoringCore&)            = delete;
    ClusterScoringCore& operator=(const ClusterScoringCore&) = delete;

    void request_stop() noexcept { primary_.request_stop(); }

    [[nodiscard]] std::vector<float> score(PreparedPrompt prompt, std::uint32_t first_target) {
        return primary_.score(std::move(prompt), first_target);
    }

    [[nodiscard]] EngineSnapshot snapshot(SnapshotOptions options = {}) const {
        return primary_.snapshot(options);
    }

    [[nodiscard]] bool is_available() const { return primary_.is_available(); }

    [[nodiscard]] EngineSnapshot measure(MeasurementCommand command) {
        return primary_.measure(command);
    }

private:
    static std::vector<ReplicaInst*> collect_coupled_peers(Instance& instance) {
        std::vector<ReplicaInst*> peers;
        if (instance.replicas.size() < 2) return peers;
        const auto& primary = *instance.replicas.front();
        if (!primary.coupled_ep) return peers;
        for (std::size_t i = 1; i < instance.replicas.size(); ++i) {
            if (instance.replicas[i]->domain_id == primary.domain_id)
                peers.push_back(instance.replicas[i].get());
        }
        return peers;
    }

    CausalScoreCore<ReplicaInst> primary_;
};

} // namespace ninfer::runtime
