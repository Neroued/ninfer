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
public:
    static constexpr EnginePurpose purpose = EnginePurpose::Generation;

    using ModelContract  = typename Instance::ModelContract;
    using ReplicaInst    = ReplicaInstance<ModelContract>;
    using ReplicaCore    = EngineCore<ReplicaInst>;
    using Request        = typename ReplicaCore::Request;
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
        router_ = std::make_unique<ClusterRouter>(descriptors, options.max_pending_requests);

        for (auto& [domain_id, reps] : by_domain) {
            const auto failure_domain_id = reps.front()->failure_domain_id;
            const bool coupled_ep        = reps.size() > 1 && reps.front()->coupled_ep;
            const auto pp_size           = reps.front()->pp_size;

            std::vector<std::unique_ptr<HostedReplica>> hosted;
            hosted.reserve(reps.size());
            for (auto* rep : reps) {
                typename ReplicaCore::ReplicaHostHooks hooks;
                hooks.replica_id = rep->replica_id;
                hooks.on_bound   = [this](std::uint32_t, std::uint64_t req_id) {
                    router_->mark_bound(req_id);
                };
                hooks.on_freed = [this](std::uint32_t rep_id, std::uint64_t req_id,
                                        bool release_outstanding) {
                    on_replica_slot_freed(rep_id, req_id, release_outstanding);
                };
                hooks.on_restore_waiting = [this](std::uint32_t rep_id, std::uint32_t count) {
                    router_->set_local_restore_waiting(rep_id, count);
                };
                hooks.on_telemetry = [this](std::uint32_t rep_id, const ReplicaLoadTelemetry& load,
                                            const context_plane::ReplicaPrefixSummary& summary) {
                    router_->update_load_telemetry(rep_id, load);
                    if (!summary.entries.empty()) router_->update_prefix_summary(summary);
                };
                hooks.on_wake_domain = [this, domain_id]() {
                    auto it = domains_.find(domain_id);
                    if (it != domains_.end()) it->second->cancel(UINT32_MAX, 0);
                };
                hooks.wall_tracker = wall_tracker_;
                auto core = std::make_unique<ReplicaCore>(
                    *rep, options, context_cost, typename ReplicaCore::HostedModeTag{},
                    std::move(hooks));
                replica_cores_[rep->replica_id] = core.get();
                hosted.push_back(std::make_unique<HostedReplica>(std::move(core)));
            }

            typename Domain::Config cfg;
            cfg.domain_id                      = domain_id;
            cfg.failure_domain_id              = failure_domain_id;
            cfg.planner.replica_count          = static_cast<std::uint32_t>(reps.size());
            cfg.planner.pp_size                = pp_size;
            cfg.planner.coupled_ep             = coupled_ep;
            cfg.planner.max_prefill_wait_steps = 4;
            cfg.fallback_poll_interval         = std::chrono::milliseconds(1);
            cfg.on_isolated = [this](const FailureDomainIsolationResult& res) {
                on_failure_domain_isolated(res);
            };

            auto dom = std::make_unique<Domain>(cfg, std::move(hosted), router_.get());
            dom->run_on_reactor([](std::span<std::unique_ptr<HostedReplica>> rs,
                                   const domain::DomainPlannerStats&) {
                for (auto& r : rs) r->bind_if_needed();
            });
            domains_.emplace(domain_id, std::move(dom));
        }
    }

    ~ClusterEngineCore() noexcept {
        request_stop();
        domains_.clear();
    }

    ClusterEngineCore(const ClusterEngineCore&)            = delete;
    ClusterEngineCore& operator=(const ClusterEngineCore&) = delete;

    [[nodiscard]] std::optional<SpeculativeStartupSummary> take_speculative_startup() noexcept {
        return std::nullopt;
    }

    void request_stop() noexcept {
        {
            std::lock_guard lock(state_mutex_);
            stopping_ = true;
        }
        router_->request_stop();
        cut_cv_.notify_all();
        for (auto& [id, dom] : domains_) dom->request_stop();
        // Fail any still-centrally-queued requests immediately.
        std::unordered_map<std::uint64_t, std::shared_ptr<Request>> queued;
        {
            std::lock_guard lock(state_mutex_);
            queued.swap(queued_requests_);
        }
        const auto err = std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "inference engine is shutting down"));
        for (auto& [req_id, req] : queued) fail_queued_request(req, err);
    }

    class Submission {
    public:
        Submission() noexcept = default;
        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        [[nodiscard]] std::uint64_t request_id() const noexcept {
            return request_ ? request_->id : 0;
        }

        void wait_for_admission(const CancellationView& cancellation) {
            if (!owner_ || !request_) throw std::logic_error("concurrent submission is empty");
            owner_->wait_for_admission(request_, cancellation);
        }

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (!owner_ || !request_) throw std::logic_error("concurrent submission is empty");
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            ClusterEngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(ClusterEngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ && request_) owner_->abandon_request(std::move(request_));
            owner_ = nullptr;
        }

        ClusterEngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;
        friend class ClusterEngineCore;
    };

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

        // Compute prefix keys OFF-LOCK using lock-free versioned frontier snapshot.
        PrecomputedPrefixKeys prefix_keys;
        if (options.execution.allow_prefix_reuse) {
            const auto frontier = router_->frontier_snapshot();
            const auto toks     = prompt.token_ids();
            prefix_keys         = compute_prefix_keys_off_lock(
                *frontier, prompt_summary.prompt_tokens, [&](std::uint32_t f) {
                    std::uint64_t h0 = 14695981039346656037ULL;
                    std::uint64_t h1 = 0x9e3779b97f4a7c15ULL;
                    const auto n     = std::min<std::size_t>(f, toks.size());
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto v =
                            static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i]));
                        h0 ^= v;
                        h0 *= 1099511628211ULL;
                        h1 ^= v + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
                    }
                    return PrefixKey{.digests = {h0, h1}, .frontier = f, .domain = 0};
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
            RouteDecision decision;
            {
                std::lock_guard lock(state_mutex_);
                if (stopping_) {
                    throw RequestError(RequestErrorKind::Unavailable,
                                       "inference engine is unavailable");
                }
                decision = router_->admit_and_route(desc);
                if (decision.kind == RouteOutcomeKind::Queued) {
                    queued_requests_.emplace(request_id, request);
                } else if (decision.kind == RouteOutcomeKind::Assigned) {
                    request_location_[request_id] = {decision.domain_id, decision.replica_id};
                }
            }
            if (decision.kind == RouteOutcomeKind::CutBlocked) {
                std::unique_lock lock(cut_mutex_);
                if (!cut_cv_.wait_until(lock, pending_deadline, [&] {
                        return stopping_ || !cut_active_.load(std::memory_order_acquire);
                    })) {
                    throw RequestError(RequestErrorKind::QueueTimeout,
                                       "inference request expired at a measurement boundary");
                }
                if (stopping_) {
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
            agg.runtime.context_pools.insert(agg.runtime.context_pools.end(),
                                             s.runtime.context_pools.begin(),
                                             s.runtime.context_pools.end());
            agg.runtime.context_resources.insert(agg.runtime.context_resources.end(),
                                                 s.runtime.context_resources.begin(),
                                                 s.runtime.context_resources.end());
            agg.runtime.placements.insert(agg.runtime.placements.end(), s.runtime.placements.begin(),
                                          s.runtime.placements.end());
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
        std::lock_guard lock(state_mutex_);
        return !stopping_ && router_->stats().healthy_replicas > 0;
    }

    [[nodiscard]] EngineSnapshot measure(MeasurementCommand command) {
        std::scoped_lock mlock(measure_mutex_);
        if (!is_available()) throw std::runtime_error("inference engine is unavailable");

        // SubmissionCutFence: block new admissions cleanly while pre-cut work drains.
        cut_active_.store(true, std::memory_order_release);
        (void)router_->begin_submission_cut();
        struct CutGuard {
            ClusterEngineCore* self;
            ~CutGuard() {
                self->router_->end_submission_cut();
                self->cut_active_.store(false, std::memory_order_release);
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
                    dom->run_on_reactor([&](std::span<std::unique_ptr<HostedReplica>> rs,
                                            const domain::DomainPlannerStats&) {
                        for (auto& r : rs)
                            if (!r->core().is_idle_for_measurement()) all_idle = false;
                    });
                }
                if (all_idle) break;
            }
            std::unique_lock lock(cut_mutex_);
            cut_cv_.wait_for(lock, std::chrono::milliseconds(2));
        }

        if (command.action == MeasurementAction::ResetStartup) wall_tracker_->reset();
        for (auto& [dom_id, dom] : domains_) {
            if (dom->failed()) continue;
            dom->run_on_reactor([&](std::span<std::unique_ptr<HostedReplica>> rs,
                                    const domain::DomainPlannerStats&) {
                for (auto& r : rs) (void)r->core().measure_on_reactor(command);
            });
        }
        return snapshot();
    }

private:
    class HostedReplica {
    public:
        explicit HostedReplica(std::unique_ptr<ReplicaCore> core) : core_(std::move(core)) {}

        void bind_if_needed() {
            if (!bound_) {
                core_->bind_on_domain_thread();
                bound_ = true;
            }
        }

        [[nodiscard]] std::uint32_t replica_id() const noexcept { return core_->replica_id(); }
        [[nodiscard]] int poll_fd() const noexcept { return core_->poll_fd(); }
        [[nodiscard]] bool poll_and_process() {
            bind_if_needed();
            return core_->poll_and_prepare();
        }
        [[nodiscard]] bool failed() const noexcept { return core_->failed(); }
        [[nodiscard]] std::string failure_reason() const { return core_->failure_reason(); }
        [[nodiscard]] domain::ReplicaStepOffer collect_step_offer() const {
            return core_->collect_step_offer();
        }
        void materialize_and_submit(const domain::ReplicaStepDecision& decision) {
            core_->materialize_and_submit(decision);
        }
        void on_dispatch(std::shared_ptr<Request> req) {
            core_->accept_dispatched(std::move(req));
        }
        void on_cancel(std::uint64_t req_id) {
            if (req_id != 0) core_->cancel_request(req_id);
        }
        void on_domain_failed(std::string_view reason) { core_->on_domain_failed(reason); }
        [[nodiscard]] std::optional<Clock::time_point> next_deadline() const {
            return core_->next_deadline();
        }

        [[nodiscard]] ReplicaCore& core() noexcept { return *core_; }

    private:
        std::unique_ptr<ReplicaCore> core_;
        bool bound_ = false;
    };

    using Domain = domain::ExecutionDomain<HostedReplica, std::shared_ptr<Request>>;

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
    }

    void on_failure_domain_isolated(const FailureDomainIsolationResult& isolated) {
        std::vector<std::tuple<std::uint32_t, std::uint32_t, std::shared_ptr<Request>>> dispatches;
        {
            std::lock_guard lock(state_mutex_);
            for (auto id : isolated.failed_bound_requests) request_location_.erase(id);
            for (const auto& rebal : isolated.rebalanced_dispatches) {
                if (rebal.action != SlotReleaseAction::DispatchQueued) continue;
                auto it = queued_requests_.find(rebal.request_id);
                if (it != queued_requests_.end()) {
                    request_location_[rebal.request_id] = {rebal.domain_id, rebal.replica_id};
                    dispatches.emplace_back(rebal.domain_id, rebal.replica_id,
                                            std::move(it->second));
                    queued_requests_.erase(it);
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
        if (cut_active_.load(std::memory_order_acquire) && router_->is_pre_cut_drained()) {
            cut_cv_.notify_all();
        }
    }

    void on_replica_slot_freed(std::uint32_t replica_id, std::uint64_t request_id,
                               bool release_outstanding) {
        std::shared_ptr<Request> next_req;
        std::uint32_t target_domain  = 0;
        std::uint32_t target_replica = 0;
        {
            std::lock_guard lock(state_mutex_);
            if (release_outstanding) request_location_.erase(request_id);
            const auto res =
                router_->on_resident_freed(replica_id, request_id, release_outstanding);
            if (res.action == SlotReleaseAction::DispatchQueued) {
                auto it = queued_requests_.find(res.request_id);
                if (it != queued_requests_.end()) {
                    next_req = std::move(it->second);
                    queued_requests_.erase(it);
                    target_domain                      = res.domain_id;
                    target_replica                     = res.replica_id;
                    request_location_[res.request_id] = {target_domain, target_replica};
                }
            }
        }
        if (next_req) {
            auto dom = domains_.find(target_domain);
            if (dom != domains_.end()) dom->second->dispatch(target_replica, std::move(next_req));
        }
        if (cut_active_.load(std::memory_order_acquire) && router_->is_pre_cut_drained()) {
            cut_cv_.notify_all();
        }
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
            if (cut_active_.load(std::memory_order_acquire) && router_->is_pre_cut_drained())
                cut_cv_.notify_all();
            return;
        }
        if (loc) {
            auto dom = domains_.find(loc->first);
            if (dom != domains_.end()) dom->second->cancel(loc->second, request->id);
        }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        cancel_or_abandon(request);
    }

    void wait_for_admission(const std::shared_ptr<Request>& request,
                            const CancellationView& cancellation) {
        try {
            for (;;) {
                const bool cancelled = cancellation.requested();
                std::unique_lock lock(request->mutex);
                if (request->error) std::rethrow_exception(request->error);
                if (cancelled || request->cancelled.load(std::memory_order_acquire) ||
                    (request->response_done &&
                     request->result.finish_reason == FinishReason::Cancelled)) {
                    throw RequestError(RequestErrorKind::Cancelled,
                                       "inference request cancelled while waiting for admission");
                }
                if (request->generation_start || request->response_done) return;
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->generation_start.has_value() || request->response_done;
                });
            }
        } catch (...) {
            cancel_or_abandon(request);
            throw;
        }
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        std::exception_ptr caller_error;
        bool scheduling_failed   = false;
        const auto fail_consumer = [&] {
            if (!caller_error) caller_error = std::current_exception();
            cancel_or_abandon(request);
        };
        std::optional<GenerationStart> start;
        bool start_delivered = false;
        std::optional<PromptProgress> progress;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done ||
                           (!start_delivered && request->generation_start) ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                if (!start_delivered && request->generation_start) {
                    start           = request->generation_start;
                    start_delivered = true;
                }
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }
            if (!caller_error && sink != nullptr) {
                try {
                    if (start) sink->start(std::move(*start));
                    if (progress) sink->progress(std::move(*progress));
                } catch (...) { fail_consumer(); }
            }
            for (auto& event : events) {
                if (const auto* scheduling =
                        std::get_if<std::unique_ptr<GenerationSchedulingObservation>>(&event)) {
                    if (scheduling_failed) continue;
                    try {
                        request->observation.scheduling(**scheduling);
                    } catch (...) {
                        scheduling_failed = true;
                        fail_consumer();
                    }
                } else if (const auto* first_token =
                               std::get_if<GenerationFirstTokenObservation>(&event)) {
                    if (!caller_error) {
                        try {
                            request->observation.first_token(*first_token);
                        } catch (...) { fail_consumer(); }
                    }
                } else if (!caller_error && sink != nullptr) {
                    try {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event))
                            sink->timing(std::move(*timing));
                        else
                            sink->publish(std::move(std::get<OutputEvent>(event)));
                    } catch (...) { fail_consumer(); }
                }
            }
            if (!caller_error) {
                try {
                    if (cancellation.requested()) cancel_or_abandon(request);
                } catch (...) { fail_consumer(); }
            }
            if (!done) continue;
            if (caller_error) std::rethrow_exception(caller_error);
            std::lock_guard lock(request->mutex);
            if (request->error) std::rethrow_exception(request->error);
            return std::move(request->result);
        }
    }

    Instance& instance_;
    const std::chrono::milliseconds pending_timeout_;

    std::unique_ptr<ClusterRouter> router_;
    std::shared_ptr<ExecutionWallTracker> wall_tracker_ = std::make_shared<ExecutionWallTracker>();
    std::map<std::uint32_t, ReplicaCore*> replica_cores_;
    std::map<std::uint32_t, std::unique_ptr<Domain>> domains_;

    std::atomic<std::uint64_t> next_request_id_{1};
    std::atomic<std::uint64_t> next_pub_order_{1};
    mutable std::atomic<std::uint64_t> snapshot_seq_{0};

    mutable std::mutex state_mutex_;
    std::unordered_map<std::uint64_t, std::shared_ptr<Request>> queued_requests_;
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>> request_location_;
    bool stopping_ = false;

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
