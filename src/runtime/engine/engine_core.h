#pragma once

#include "core/nvtx.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/domain/step_planner.h"
#include "runtime/engine/admission_reclaim.h"
#include "runtime/engine/completion_batcher.h"
#include "runtime/engine/flight_tracker.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/host_exposure.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/request_waiter.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/speculative_calibration.h"
#include "runtime/executor/contract.h"
#include "runtime/executor/measurement.h"
#include "runtime/observability/snapshot.h"
#include "runtime/router/cluster_router.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime {

// Single-replica generation engine core. Thin coordinator shell value-composing:
//   - HostExposureTracker        (non-template host timing & exposure accounting)
//   - CompletionBatcher          (batched terminal staging & GenerationResult assembly)
//   - FlightTracker              (in-flight/retiring compute slots & decision supply)
//   - AdmissionReclaimController (context cache, binding, capture, reclaim, pause, prefill packing)
// Satisfies ExecutionDomain's ReplicaOwner concept directly when hosted inside ClusterEngineCore.
template <class Instance>
class EngineCore {
    friend class RequestSubmission<EngineCore, RequestRecord<typename Instance::ModelContract>>;
    friend class AdmissionReclaimController<typename Instance::ModelContract>;

public:
    static constexpr EnginePurpose purpose = EnginePurpose::Generation;

    using ModelContract      = typename Instance::ModelContract;
    using ExecutionUnit      = typename ModelContract::ExecutionUnit;
    using UnitKind           = typename ModelContract::ExecutionUnitKind;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Submission         = RequestSubmission<EngineCore, Request>;
    using Scheduling         = Scheduler<Request>;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using PrefillMembership  = typename Scheduling::PrefillMembership;
    using Flights            = FlightTracker<ModelContract>;
    using ComputeFlight      = typename Flights::ComputeFlight;
    using CommitPreview      = typename Flights::CommitPreview;
    using AdmissionControl   = AdmissionReclaimController<ModelContract>;
    using CompletionScope    = typename CompletionBatcher<Request>::Scope;
    using Clock              = std::chrono::steady_clock;

    struct HostedModeTag {};

    struct ReplicaHostHooks {
        std::uint32_t replica_id             = 0;
        bool coupled_ep                      = false;
        std::uint64_t device_token_capacity  = 0;
        std::function<void(std::uint32_t, std::uint64_t)> on_bound;
        std::function<void(std::uint32_t, std::uint64_t, bool)> on_freed;
        std::function<void(std::uint32_t, std::uint32_t)> on_restore_waiting;
        std::function<void(std::uint32_t, const ReplicaLoadTelemetry&,
                           const std::optional<context_plane::ReplicaPrefixSummary>&)>
            on_telemetry;
        std::function<void()> on_wake_domain;
        std::shared_ptr<ExecutionWallTracker> wall_tracker;
    };

    EngineCore(Instance& instance, const EngineOptions& options,
               ContextMachineCostModel context_cost)
        : EngineCore(instance, options, std::move(context_cost), HostedModeTag{}, {}, true) {}

    EngineCore(Instance& instance, const EngineOptions& options,
               ContextMachineCostModel context_cost, HostedModeTag, ReplicaHostHooks hooks)
        : EngineCore(instance, options, std::move(context_cost), HostedModeTag{}, std::move(hooks),
                     false) {}

    [[nodiscard]] std::optional<SpeculativeStartupSummary> take_speculative_startup() noexcept {
        return std::exchange(speculative_startup_, std::nullopt);
    }

    ~EngineCore() noexcept {
        request_stop();
        if (worker_.joinable()) { worker_.join(); }
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    // May be called while consumers are waiting; only the worker releases model resources.
    void request_stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (host_hooks_.on_wake_domain) host_hooks_.on_wake_domain();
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

        std::uint64_t request_id        = 0;
        std::uint64_t publication_order = 0;
        {
            std::unique_lock lock(queue_mutex_);
            if (!queue_cv_.wait_until(lock, pending_deadline,
                                      [&] { return stopping_ || failed_ || !measurement_; }))
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired at a measurement boundary");
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ >= max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            if (next_request_id_ == 0 || next_publication_order_ == 0) {
                throw std::overflow_error("request identity space exhausted");
            }
            ++outstanding_;
            ++preparing_requests_;
            request_id        = next_request_id_++;
            publication_order = next_publication_order_++;
        }

        std::shared_ptr<Request> request;
        try {
            request = prepare_request_record<ModelContract>(
                instance_.frontend, instance_.session->kv_pools().size(), max_context_,
                speculative_positions_, request_id, publication_order, std::move(prompt),
                std::move(prompt_summary), prepare_seconds, std::move(options), consumer_mode,
                std::move(observation), submitted, pending_deadline);
        } catch (...) {
            {
                std::lock_guard lock(queue_mutex_);
                --preparing_requests_;
                --outstanding_;
            }
            queue_cv_.notify_all();
            throw;
        }

        {
            std::lock_guard lock(queue_mutex_);
            --preparing_requests_;
            if (stopping_ || failed_) {
                --outstanding_;
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            pending_.push_back(request);
            pending_scan_requested_.store(true, std::memory_order_release);
            ++submitted_requests_;
        }
        request_admission_check();
        queue_cv_.notify_one();
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] EngineSnapshot snapshot(SnapshotOptions options = {}) const {
        std::lock_guard lock(stats_mutex_);
        auto result = published_snapshot_;
        if (options.include_requests) result.requests = published_requests_;
        return result;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    [[nodiscard]] EngineSnapshot measure(MeasurementCommand command) {
        auto request     = std::make_unique<MeasurementRequest>();
        request->command = command;
        auto result      = request->completion.get_future();
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) throw std::runtime_error("inference engine is unavailable");
            if (measurement_) throw std::logic_error("a measurement boundary is already pending");
            measurement_ = std::move(request);
        }
        queue_cv_.notify_all();
        return result.get();
    }

    // --- Domain-hosted ReplicaOwner API (invoked by ClusterEngineCore / ExecutionDomain) ---
    [[nodiscard]] std::uint32_t prefix_domain() const noexcept {
        return instance_.session->prefix_domain();
    }

    [[nodiscard]] std::shared_ptr<Request>
    prepare_external_request(std::uint64_t request_id, std::uint64_t publication_order,
                             PreparedPrompt prompt, PromptSummary prompt_summary,
                             double prepare_seconds, ResolvedRequestOptions options,
                             OutputConsumerMode consumer_mode,
                             GenerationObservationOptions observation,
                             Clock::time_point submitted, Clock::time_point pending_deadline) {
        return prepare_request_record<ModelContract>(
            instance_.frontend, instance_.session->kv_pools().size(), max_context_,
            speculative_positions_, request_id, publication_order, std::move(prompt),
            std::move(prompt_summary), prepare_seconds, std::move(options), consumer_mode,
            std::move(observation), submitted, pending_deadline);
    }

    void bind_on_domain_thread() {
        if (bound_on_domain_) return;
        instance_.executor->bind_to_current_thread();
        publish_runtime_stats();
        emit_host_telemetry();
        bound_on_domain_ = true;
    }

    [[nodiscard]] std::uint32_t replica_id() const noexcept { return host_hooks_.replica_id; }

    [[nodiscard]] int poll_fd() const noexcept { return instance_.executor->poll_fd(); }

    [[nodiscard]] bool poll_and_process() {
        bind_on_domain_thread();
        return poll_and_prepare();
    }

    [[nodiscard]] bool failed() const noexcept {
        std::lock_guard lock(queue_mutex_);
        return failed_ || instance_.executor->failed();
    }

    [[nodiscard]] std::string failure_reason() const {
        std::lock_guard lock(queue_mutex_);
        return failure_reason_.empty() ? "replica execution failed" : failure_reason_;
    }

    void on_dispatch(std::shared_ptr<Request> request) { accept_dispatched(std::move(request)); }

    void on_cancel(std::uint64_t request_id) {
        if (request_id != 0) cancel_request(request_id);
    }

    void accept_dispatched(std::shared_ptr<Request> request) {
        {
            std::unique_lock lock(queue_mutex_);
            if (stopping_ || failed_) {
                lock.unlock();
                complete_error(request, std::make_exception_ptr(RequestError(
                                            RequestErrorKind::Unavailable,
                                            "inference replica is unavailable")));
                return;
            }
            ++submitted_requests_;
            pending_.push_back(std::move(request));
            pending_scan_requested_.store(true, std::memory_order_release);
        }
        request_admission_check();
    }

    void cancel_request(std::uint64_t request_id) {
        {
            std::lock_guard lock(queue_mutex_);
            for (auto& req : pending_)
                if (req && req->id == request_id)
                    req->cancelled.store(true, std::memory_order_release);
        }
        for (auto& req : slots_)
            if (req && req->id == request_id) req->cancelled.store(true, std::memory_order_release);
        for (auto& req : admission_.paused())
            if (req && req->id == request_id) req->cancelled.store(true, std::memory_order_release);
        if (const auto& mat = admission_.materializing();
            mat && mat->request && mat->request->id == request_id)
            mat->request->cancelled.store(true, std::memory_order_release);
        pending_scan_requested_.store(true, std::memory_order_release);
        request_admission_check();
    }

    [[nodiscard]] bool poll_and_prepare() {
        if (failed()) return false;
        bool progressed = false;
        try {
            {
                ExecutionCallScope call(exposure_, CoordinatorCall::Flush);
                instance_.executor->flush();
                call.finish();
            }
            progressed = prepare_step(/*require_boundary_step=*/false, /*hosted_publish=*/true,
                                      hosted_scheduled_revision_);
            if (progressed) {
                ExecutionCallScope call(exposure_, CoordinatorCall::Flush);
                instance_.executor->flush();
                call.finish();
            }
        } catch (...) {
            log_worker_failure(std::current_exception());
            fail_all(std::current_exception());
            return false;
        }
        return progressed;
    }

    [[nodiscard]] domain::ReplicaStepOffer collect_step_offer() const {
        domain::ReplicaStepOffer offer;
        offer.replica_id                      = host_hooks_.replica_id;
        offer.free_compute_slots              = flights_.free_slots();
        offer.has_context_op_blocking_compute = instance_.session->has_context_operation();
        offer.stream_order_ready              = offer.free_compute_slots > 0;
        if (offer.free_compute_slots == 0) return offer;

        domain::ControlOffer ctrl;
        domain::DecodeOffer dec;
        domain::PrefillOffer pref;
        domain::ReplayOffer rep;
        const auto prefill_policy = instance_.session->prefill_budget_policy();
        pref.max_chunk_tokens     = prefill_policy.max_tokens_global;
        pref.chunk_alignment      = prefill_policy.chunk_alignment;

        bool has_ready_prefill        = false;
        std::uint32_t ctrl_row_stride = 0;
        const auto ctrl_chunk         = std::max<std::uint32_t>(1U, prefill_policy.max_tokens_global);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!unit_runnable(lane)) continue;
            const auto& req = slots_[lane];
            if (!req || !req->sequence) continue;
            if (req->is_control_ready()) {
                if (!req->capture_pending && req->budget) {
                    const auto span = req->output.pending_control_tokens();
                    if (!span.empty()) {
                        const auto stride = static_cast<std::uint32_t>(span.size());
                        if (!ctrl_row_stride) {
                            ctrl_row_stride = stride;
                            ctrl.traversals =
                                stride > 1U ? (stride + ctrl_chunk - 1U) / ctrl_chunk : 1U;
                        }
                        if (stride == ctrl_row_stride &&
                            !(host_hooks_.coupled_ep && ctrl_row_stride > 1U &&
                              ctrl.runnable_rows > 0U)) {
                            ++ctrl.runnable_rows;
                            ctrl.sequence_ids.push_back(req->id);
                        }
                    }
                }
            } else if (req->is_decode_ready() && !req->capture_pending &&
                       !admission_.control_executed()[lane]) {
                ++dec.runnable_rows;
                dec.sequence_ids.push_back(req->id);
                const std::uint32_t rem =
                    req->recovery_pending
                        ? 1U
                        : (req->budget
                               ? req->output.model_token_budget_remaining(req->budget->remaining())
                               : 1U);
                const std::uint32_t row_drafts =
                    (speculative_positions_ > 0 && rem > 1U)
                        ? std::min(speculative_positions_, rem - 1U)
                        : 0U;
                dec.max_draft_tokens = std::max(dec.max_draft_tokens, row_drafts);
                dec.wants_top1_probabilities |= (speculative_positions_ > 0);
                dec.graph_verify_width =
                    std::max(dec.graph_verify_width,
                             speculative_positions_ > 0 ? (speculative_positions_ + 1U) : 1U);
                dec.needs_full_logits |=
                    req->output.constrained() ||
                    req->options.execution.sampling.presence_penalty != 0.0f ||
                    req->options.execution.sampling.frequency_penalty != 0.0f;
            } else if (req->is_replaying()) {
                ++rep.runnable_rows;
                rep.sequence_ids.push_back(req->id);
            } else if (req->is_prefilling()) {
                const auto info   = instance_.session->prefill_candidate(*req->sequence);
                has_ready_prefill = true;
                ++pref.runnable_sequences;
                pref.total_remaining_tokens += info.remaining_tokens;
                pref.exclusive_phase |= info.exclusive;
                pref.needs_full_logits |=
                    req->output.constrained() ||
                    req->options.execution.sampling.presence_penalty != 0.0f ||
                    req->options.execution.sampling.frequency_penalty != 0.0f;
                pref.sequence_ids.push_back(req->id);
                pref.sequence_remaining_tokens.push_back(info.remaining_tokens);
            }
        }
        if (has_ready_prefill && !pref.exclusive_phase &&
            prefill_policy.max_sequences_per_step > 1) {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (unit_runnable(lane) || !resident_runnable(lane)) continue;
                const auto& req = slots_[lane];
                if (!req || !req->sequence || !req->is_prefilling()) continue;
                const auto info = instance_.session->prefill_candidate(*req->sequence);
                if (info.exclusive) continue;
                ++pref.runnable_sequences;
                pref.total_remaining_tokens += info.remaining_tokens;
                pref.needs_full_logits |=
                    req->output.constrained() ||
                    req->options.execution.sampling.presence_penalty != 0.0f ||
                    req->options.execution.sampling.frequency_penalty != 0.0f;
                pref.sequence_ids.push_back(req->id);
                pref.sequence_remaining_tokens.push_back(info.remaining_tokens);
            }
        }
        if (ctrl.runnable_rows > 0) offer.control = std::move(ctrl);
        if (dec.runnable_rows > 0) {
            const auto rows = instance_.session->decode_graph_rows();
            dec.graph_buckets.assign(rows.begin(), rows.end());
            offer.decode = std::move(dec);
        }
        if (pref.runnable_sequences > 0) offer.prefill = std::move(pref);
        if (rep.runnable_rows > 0) offer.replay = std::move(rep);
        return offer;
    }

    void materialize_and_submit(const domain::ReplicaStepDecision& decision) {
        if (failed() || decision.mode == domain::StepMode::Idle) return;
        try {
            bool submitted = false;
            switch (decision.mode) {
            case domain::StepMode::Control:
                submitted = (submit_control_step(decision.coupled_ep) == StepSubmit::Submitted);
                break;
            case domain::StepMode::Decode: {
                const DecodeStepHints hints{
                    .force_eager       = decision.coupled_ep && !decision.use_cuda_graph,
                    .bucket_rows       = decision.use_cuda_graph ? decision.graph_bucket_rows : 0,
                    .domain_max_tokens = decision.domain_max_tokens,
                    .mtp_rounds        = decision.mtp_rounds,
                    .mtp_max_tokens    = decision.mtp_max_tokens,
                    .vocab_slot_cols   = decision.vocab_slot_cols,
                    .vocab_mode        = decision.vocab_mode,
                    .max_draft_tokens  = decision.draft_tokens,
                };
                if (!decision.micro_batches.empty()) {
                    for (const auto& mb : decision.micro_batches) {
                        if (flights_.free_slots() == 0) break;
                        const auto* filter = mb.sequence_ids.empty() ? nullptr : &mb.sequence_ids;
                        submitted |= (submit_decode_step(hints, filter) == StepSubmit::Submitted);
                    }
                } else {
                    submitted = (submit_decode_step(hints) == StepSubmit::Submitted);
                }
                break;
            }
            case domain::StepMode::Prefill:
            case domain::StepMode::Replay: {
                const PrefillStepHints prefill_hints{
                    .domain_max_tokens = decision.domain_max_tokens,
                    .mtp_rounds        = decision.mtp_rounds,
                    .mtp_max_tokens    = decision.mtp_max_tokens,
                    .vocab_slot_cols   = decision.vocab_slot_cols,
                    .vocab_mode        = decision.vocab_mode,
                };
                if (!decision.micro_batches.empty()) {
                    for (const auto& mb : decision.micro_batches) {
                        if (flights_.free_slots() == 0) break;
                        const auto budget =
                            mb.token_budget ? mb.token_budget : decision.prefill_token_budget;
                        const auto* filter = mb.sequence_ids.empty() ? nullptr : &mb.sequence_ids;
                        submitted |= submit_prefill_step(budget, prefill_hints, filter);
                    }
                } else {
                    submitted = submit_prefill_step(decision.prefill_token_budget, prefill_hints);
                }
                break;
            }
            case domain::StepMode::ZeroSource:
                submitted = submit_zero_source_step(decision.auto_retire, decision.domain_max_tokens,
                                                    decision.control_rounds, decision.mtp_rounds,
                                                    decision.mtp_max_tokens,
                                                    decision.vocab_slot_cols, decision.vocab_mode);
                break;
            case domain::StepMode::Idle:
                break;
            }
            // Coupled-EP liveness invariant: if local materialization deferred (e.g. a semantic
            // capture started a context op), fall back to auto-retire ZeroSource so coupled EP
            // peers never deadlock waiting at the MoE/vocab collective.
            if (!submitted && decision.coupled_ep && decision.mode != domain::StepMode::Idle) {
                submitted = submit_zero_source_step(true, decision.domain_max_tokens,
                                                    decision.control_rounds, decision.mtp_rounds,
                                                    decision.mtp_max_tokens,
                                                    decision.vocab_slot_cols, decision.vocab_mode);
            }
            if (submitted) {
                publish_runtime_stats();
                emit_host_telemetry();
            }
            ExecutionCallScope call(exposure_, CoordinatorCall::Flush);
            instance_.executor->flush();
            call.finish();
        } catch (...) {
            log_worker_failure(std::current_exception());
            fail_all(std::current_exception());
        }
    }

    void on_domain_failed(std::string_view reason) noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            if (failure_reason_.empty()) failure_reason_ = std::string(reason);
        }
        // Mark the executor failed before fail_all() so SessionCore::cleanup() -> executor->drain()
        // aborts immediately instead of waiting for a coupled peer in a dead failure domain.
        if (!instance_.executor->failed()) instance_.executor->fail(std::string(reason));
        fail_all(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, std::string(reason))));
    }

    void on_domain_stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            if (failure_reason_.empty()) failure_reason_ = "inference engine is shutting down";
        }
        fail_all(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "inference engine is shutting down")));
    }

    [[nodiscard]] std::optional<Clock::time_point> next_deadline() const noexcept {
        std::lock_guard lock(queue_mutex_);
        if (pending_deadline_ == Clock::time_point::max()) return std::nullopt;
        return pending_deadline_;
    }

    [[nodiscard]] bool is_idle_for_measurement() const noexcept {
        std::lock_guard lock(queue_mutex_);
        return admission_.resident_empty(slots_) && admission_.paused().empty() &&
               !admission_.materializing() && !admission_.context_owner() &&
               !admission_.admission_decision() && !execution_outstanding() && pending_.empty() &&
               preparing_requests_ == 0;
    }

    [[nodiscard]] EngineSnapshot measure_on_reactor(MeasurementCommand command) {
        instance_.executor->measure(command);
        publish_runtime_stats();
        return snapshot();
    }

private:
    struct MeasurementRequest {
        MeasurementCommand command{};
        std::promise<EngineSnapshot> completion;
    };

    enum class CycleStep : std::uint8_t { Boundary, Control, Decode, Prefill, Complete };
    enum class StepSubmit : std::uint8_t { Empty, Deferred, Submitted };

    EngineCore(Instance& instance, const EngineOptions& options,
               ContextMachineCostModel context_cost, HostedModeTag, ReplicaHostHooks hooks,
               bool start_worker)
        : instance_(instance), max_context_(options.max_context),
          max_concurrency_(options.max_concurrency),
          max_compute_flights_(
              std::max<std::uint32_t>(1U, instance.executor->capacity().compute_frames)),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          speculative_positions_(options.speculative.backend == SpeculativeBackend::None
                                     ? 0
                                     : options.speculative.draft_tokens),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          host_hooks_(std::move(hooks)), slots_(max_concurrency_),
          cancellation_snapshot_(max_concurrency_),
          exposure_(cumulative_stats_.host_work, max_concurrency_),
          flights_(max_concurrency_, max_compute_flights_),
          admission_(max_concurrency_, max_outstanding_, options.context_cache.enabled,
                     std::move(context_cost)) {
        if (max_concurrency_ == 0 || options.max_pending_requests == 0 ||
            pending_timeout_.count() <= 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        cumulative_stats_.context_transfers.kv.resize(instance_.session->kv_pools().size());
        for (const auto& pool : instance_.session->kv_pools()) {
            cumulative_stats_.kv_pools.push_back({pool.id.index, std::string(pool.label), 0});
        }
        cumulative_stats_.speculative_attempted_per_position.resize(speculative_positions_);
        cumulative_stats_.speculative_accepted_per_position.resize(speculative_positions_);
        for (const auto& placement : instance_.session->placement_descriptions())
            cumulative_stats_.placements.push_back({.id = placement.id});
        stats_snapshot_             = cumulative_stats_;
        published_snapshot_.runtime = cumulative_stats_;
        published_snapshot_.ranks.assign(instance_.executor->observations().begin(),
                                         instance_.executor->observations().end());
        request_observations_.reserve(max_outstanding_ + 1);
        published_requests_.reserve(max_outstanding_);
        published_snapshot_.decode_by_batch.resize(max_concurrency_);
        const auto frames = instance_.executor->capacity();
        execution_observations_.reserve(frames.compute_frames + frames.context_frames);
        published_snapshot_.in_flight.reserve(frames.compute_frames + frames.context_frames);
        if (!start_worker) return;

        std::promise<std::optional<SpeculativeStartupSummary>> startup;
        auto started = startup.get_future();
        worker_ =
            std::thread([this, spec = options.speculative, &observer = options.startup_observer,
                         startup = std::move(startup)]() mutable {
                try {
                    instance_.executor->bind_to_current_thread();
                    auto summary = prepare_speculative_startup(spec, observer);
                    StartupPhaseScope phase(observer, StartupPhase::EngineFinalize);
                    publish_runtime_stats();
                    phase.complete();
                    startup.set_value(std::move(summary));
                } catch (...) {
                    startup.set_exception(std::current_exception());
                    return;
                }
                worker_loop();
            });
        try {
            speculative_startup_ = started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    // --- Collaborator host interface (called by AdmissionReclaimController) ---
    [[nodiscard]] auto& session() noexcept { return *instance_.session; }
    [[nodiscard]] std::span<const std::shared_ptr<Request>> slots() const noexcept {
        return slots_;
    }
    [[nodiscard]] Scheduling& scheduler() noexcept { return scheduler_; }
    [[nodiscard]] HostExposureTracker& exposure() noexcept { return exposure_; }
    [[nodiscard]] RuntimeStats& cumulative_stats() noexcept { return cumulative_stats_; }

    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
        schedule_revision_.fetch_add(1, std::memory_order_release);
    }

    [[nodiscard]] bool admission_check_pending() const noexcept {
        return admission_check_pending_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    void set_resident(std::uint32_t lane, std::shared_ptr<Request> request) noexcept {
        slots_[lane] = std::move(request);
        if (const auto& slot = slots_[lane]) {
            exposure_.set_resident(lane,
                                   std::shared_ptr<RequestHostTiming>(slot, &slot->host_timing),
                                   slot->id, &slot->completion_exposure_row,
                                   &slot->completion_index);
        } else {
            exposure_.clear_resident(lane);
        }
    }

    void retain_and_complete_cancelled(const std::shared_ptr<Request>& request) {
        (void)completions_.retain(request, exposure_);
        complete_cancelled(request);
    }

    void fail_pending_request(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        (void)completions_.retain(request, exposure_);
        {
            std::lock_guard lock(queue_mutex_);
            std::erase(pending_, request);
        }
        complete_error(request, std::move(error));
        request_admission_check();
    }

    [[nodiscard]] std::vector<std::shared_ptr<Request>> fresh_admission_candidates() {
        std::lock_guard lock(queue_mutex_);
        return scheduler_.fresh_candidates(pending_, max_concurrency_);
    }

    void on_fresh_admitted(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        scheduler_.admitted(pending_, *request, max_concurrency_);
        std::erase(pending_, request);
        if (host_hooks_.on_bound) host_hooks_.on_bound(host_hooks_.replica_id, request->id);
    }

    void notify_restore_waiting(std::uint32_t count) {
        if (host_hooks_.on_restore_waiting)
            host_hooks_.on_restore_waiting(host_hooks_.replica_id, count);
    }

    void notify_paused_freed(std::uint64_t request_id) {
        if (host_hooks_.on_freed) host_hooks_.on_freed(host_hooks_.replica_id, request_id, false);
    }

    [[nodiscard]] bool start_prefill_flight(const PrefillMembership& membership,
                                            PrefillStepHints hints = {}) {
        return start_prefill(membership, hints);
    }

    [[nodiscard]] bool resident_runnable(std::uint32_t lane) const {
        return AdmissionControl::resident_runnable(*instance_.session, slots_, lane);
    }

    [[nodiscard]] bool unit_runnable(std::uint32_t lane) const {
        return admission_.unit_runnable(*instance_.session, slots_, lane);
    }

    void set_flight_work_class(const ComputeFlight& flight) {
        exposure_.set_work_class(
            flight.kind == UnitKind::Decode    ? HostWorkClass::Decode
            : flight.kind == UnitKind::Control ? HostWorkClass::Control
                                               : HostWorkClass::Prefill,
            flight.kind == UnitKind::Decode ? std::span<const std::uint32_t>(flight.lanes)
                                            : std::span<const std::uint32_t>{});
    }

    // --- Consumer wait / cancellation delegation ---
    void mark_cancelled_and_wake(const std::shared_ptr<Request>& request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        pending_scan_requested_.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
        if (host_hooks_.on_wake_domain) host_hooks_.on_wake_domain();
    }

    void wait_for_admission(const std::shared_ptr<Request>& request,
                            const CancellationView& cancellation) {
        RequestWaiter::wait_for_admission(
            request, cancellation,
            [this](const std::shared_ptr<Request>& req) { mark_cancelled_and_wake(req); });
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        return RequestWaiter::wait_for_request(
            std::move(request), sink, cancellation,
            [this](const std::shared_ptr<Request>& req) { mark_cancelled_and_wake(req); },
            [this](const std::shared_ptr<Request>& req) { release_consumer(req); });
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        mark_cancelled_and_wake(request);
        release_consumer(request);
    }

    // --- Observability & stats publication ---
    [[nodiscard]] RequestSnapshot observe_request(const Request& request) const {
        RequestSnapshot out;
        out.id = request.id;
        switch (request.model_state) {
        case EngineRequestState::Waiting:
            out.phase = RequestPhase::Waiting;
            break;
        case EngineRequestState::Materializing:
            out.phase = RequestPhase::Materializing;
            break;
        case EngineRequestState::Prefill:
            out.phase = RequestPhase::Prefill;
            break;
        case EngineRequestState::DecodeReady:
            out.phase = RequestPhase::Decode;
            break;
        case EngineRequestState::ControlReady:
            out.phase = RequestPhase::Control;
            break;
        case EngineRequestState::Replay:
            out.phase = RequestPhase::Replay;
            break;
        case EngineRequestState::Pausing:
            out.phase = RequestPhase::Pausing;
            break;
        case EngineRequestState::Paused:
            out.phase = RequestPhase::Paused;
            break;
        case EngineRequestState::ModelFinished:
            out.phase = RequestPhase::Finishing;
            break;
        }
        if (request.terminal_reason || request.terminal_error) out.phase = RequestPhase::Finishing;
        if (request.placement) out.placement = request.placement->value;
        out.submitted_ns = HostExposureTracker::elapsed_ns({}, request.submitted);
        if (request.admitted_at)
            out.admitted_ns = HostExposureTracker::elapsed_ns({}, *request.admitted_at);
        if (request.first_token)
            out.first_token_ns = HostExposureTracker::elapsed_ns({}, *request.first_token);
        out.prompt_tokens = request.prompt_summary.prompt_tokens;
        if (request.admitted_begin)
            out.reused_prompt_tokens = request.admitted_begin->reused_prompt_tokens;
        out.processed_prompt_tokens = out.reused_prompt_tokens + request.computed_prompt_tokens;
        out.generated_tokens        = static_cast<std::uint32_t>(request.generated.size());
        out.injected_control_tokens = request.injected_control_tokens;
        out.logical_context_tokens  = out.processed_prompt_tokens + out.generated_tokens;
        if (request.budget)
            out.output_token_limit = out.generated_tokens + request.budget->remaining();
        out.capture_pending  = request.capture_pending;
        out.resident         = request.lane && slots_[request.lane->value].get() == &request;
        out.preemptions      = request.preemption_count;
        out.replayed_tokens  = request.replayed_tokens;
        out.recovery         = request.recovery;
        out.recovery_pending = request.recovery_pending;
        if (request.last_progress)
            out.last_progress_ns = HostExposureTracker::elapsed_ns({}, *request.last_progress);
        out.execution_in_flight = request.execution_in_flight;
        return out;
    }

    void observe_scheduling(const std::shared_ptr<Request>& request,
                            GenerationSchedulingTransition transition, Clock::time_point now = {}) {
        if (!request->observation.scheduling) { return; }
        if (now == Clock::time_point{}) { now = Clock::now(); }
        const GenerationSchedulingObservation observation{
            .transition = transition,
            .route = request->recovery ? request->recovery->route : GenerationRecoveryRoute::None,
            .phase = observe_request(*request).phase,
            .engine_request_id       = request->id,
            .steady_ns               = HostExposureTracker::elapsed_ns(Clock::time_point{}, now),
            .elapsed_ns              = HostExposureTracker::elapsed_ns(request->submitted, now),
            .preemption_index        = request->preemption_count,
            .global_prefill_tokens   = cumulative_stats_.computed_prefill_tokens,
            .global_decode_tokens    = cumulative_stats_.committed_decode_tokens,
            .global_replayed_tokens  = cumulative_stats_.replayed_tokens,
            .request_prefill_tokens  = request->computed_prompt_tokens,
            .request_decode_tokens   = request->committed_decode_tokens,
            .request_replayed_tokens = request->replayed_tokens,
        };
        {
            std::lock_guard lock(request->mutex);
            request->events.emplace_back(
                std::make_unique<GenerationSchedulingObservation>(observation));
        }
        request->cv.notify_one();
    }

    void update_recovery(const std::shared_ptr<Request>& request, bool released = false) {
        if (!request->recovery_pending) { return; }
        request->recovery_pending =
            !released && request->sequence && instance_.session->recovery_pending(*request->sequence);
        if (!request->recovery_pending) {
            if (!released) {
                observe_scheduling(request, GenerationSchedulingTransition::RecoveryComplete);
            }
            request_admission_check();
        }
    }

    void record_completion(const std::shared_ptr<Request>& request, FinishReason reason,
                           bool failed) {
        if (request->completion_observed) return;
        request->completion_observed = true;
        auto& counters               = cumulative_stats_.requests;
        if (failed)
            ++counters.failed;
        else if (reason == FinishReason::Cancelled)
            ++counters.cancelled;
        else
            ++counters.completed;
    }

    void record_context_work(const typename ModelContract::ContextProgress& progress,
                             const std::shared_ptr<Request>& owner) {
        const auto& op = progress.operations;
        cumulative_stats_.state_moves += op.state_moves;
        cumulative_stats_.state_forks += op.state_forks;
        if (progress.kind == decltype(progress.kind)::Bind) {
            cumulative_stats_.materialization_state_forks += op.state_forks;
        }
        cumulative_stats_.state_restores += op.state_restores;
        cumulative_stats_.pressure_spill_pages += op.pressure_spill_pages;
        cumulative_stats_.partial_tail_cow_pages += op.partial_tail_cow_pages;
        for (const auto& transfer : progress.transfers) {
            const auto direction = static_cast<std::size_t>(transfer.direction);
            auto& series =
                transfer.resource.is_state()
                    ? cumulative_stats_.context_transfers.state
                    : cumulative_stats_.context_transfers.kv.at(transfer.resource.pool->index);
            accumulate_context_transfer(series.at(direction), transfer);
            if (owner) {
                if (!owner->first_output_timing) {
                    auto& observed =
                        owner->context_transfers.at(transfer.resource.index()).at(direction);
                    accumulate_context_transfer(observed, transfer);
                }
                if (transfer.direction == ContextTransferDirection::DeviceToHost) {
                    owner->device_to_host_bytes += transfer.work.payload_bytes;
                }
                if (transfer.direction == ContextTransferDirection::HostToDevice) {
                    owner->host_to_device_bytes += transfer.work.payload_bytes;
                }
            }
        }
        std::uint64_t longest_rank_ns = 0;
        for (std::size_t first = 0; first < progress.transfers.size(); ++first) {
            const auto rank = progress.transfers[first].rank;
            if (std::any_of(progress.transfers.begin(), progress.transfers.begin() + first,
                            [=](const auto& transfer) { return transfer.rank == rank; }))
                continue;
            std::uint64_t rank_ns = 0;
            for (const auto& transfer : progress.transfers) {
                if (transfer.rank != rank) continue;
                rank_ns = transfer.elapsed_ns > UINT64_MAX - rank_ns ? UINT64_MAX
                                                                     : rank_ns + transfer.elapsed_ns;
            }
            longest_rank_ns = std::max(longest_rank_ns, rank_ns);
        }
        if (owner && admission_.materializing() && admission_.materializing()->resumed &&
            progress.kind == decltype(progress.kind)::Bind)
            scheduler_.recovery_work(owner->id, longest_rank_ns);

        cumulative_stats_.actual_context_transfer_seconds += longest_rank_ns * 1.0e-9;
    }

    void record_first_output(const std::shared_ptr<Request>& request) {
        const auto now                   = Clock::now();
        auto& snapshot                   = request->first_output_timing.emplace();
        snapshot.elapsed_seconds         = HostExposureTracker::elapsed_ns(request->submitted, now) * 1.0e-9;
        snapshot.initial_binding_seconds = request->initial_binding_ns * 1.0e-9;
        snapshot.engine =
            exposure_.request_timing(request->host_timing, request->completion_exposure_row)
                .public_snapshot();
        snapshot.prefill = request->executions[static_cast<std::size_t>(ExecutionKind::Prefill)];
        snapshot.replay  = request->executions[static_cast<std::size_t>(ExecutionKind::Replay)];
        snapshot.pending_execution = request->pending_execution;
        snapshot.scheduling        = {
                   .preemptions       = request->preemption_count,
                   .snapshot_restores = request->snapshot_restores,
                   .direct_restores   = request->direct_restores,
                   .replay_restores   = request->replay_restores,
                   .replayed_tokens   = request->replayed_tokens,
                   .paused_ns         = request->paused_ns +
                                (request->paused_at
                                     ? HostExposureTracker::elapsed_ns(*request->paused_at, now)
                                     : 0),
                   .device_to_host_bytes = request->device_to_host_bytes,
                   .host_to_device_bytes = request->host_to_device_bytes,
        };
        snapshot.computed_prefill_tokens = request->computed_prompt_tokens;
        snapshot.context_transfers.state = request->context_transfers[0];
        snapshot.context_transfers.kv.assign(request->context_transfers.begin() + 1,
                                             request->context_transfers.begin() + 1 +
                                                 instance_.session->kv_pools().size());
    }

    void publish_runtime_stats() {
        const auto published_revision    = schedule_revision_.load(std::memory_order_acquire);
        HostPhaseMeasurement measurement = exposure_.begin_phase();
        std::optional<nvtx::ScopedRange> phase_range;
        phase_range.emplace(nvtx::Name::EngineMaintenance, nvtx::Category::Runtime);
        const Clock::time_point detail_started = Clock::now();
        std::optional<nvtx::ScopedRange> detail_range;
        detail_range.emplace(nvtx::Name::StatsPublication, nvtx::Category::Control);
        auto& snapshot             = stats_snapshot_;
        snapshot                   = cumulative_stats_;
        const auto& executions     = instance_.executor->execution_statistics();
        snapshot.decode_rounds     = executions[static_cast<std::size_t>(ExecutionKind::Decode)].units;
        snapshot.decode_row_rounds = executions[static_cast<std::size_t>(ExecutionKind::Decode)].rows;
        const auto physical        = instance_.session->physical_usage();
        snapshot.context_pools     = physical.pools;
        snapshot.context_resources = physical.resources;
        snapshot.prefix_cache      = admission_.resources().statistics();
        snapshot.context_metadata  = physical.metadata;
        snapshot.state_objects     = physical.state_objects;
        snapshot.history_objects   = physical.history_objects;
        for (auto& pool : snapshot.kv_pools) {
            pool.occupied_page_groups = physical.kv_page_groups.at(pool.id);
        }

        request_observations_.clear();
        execution_observations_.clear();
        instance_.executor->observe_in_flight(execution_observations_);
        EngineStatus status;
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests   = static_cast<std::uint32_t>(pending_.size());
            snapshot.requests.submitted = submitted_requests_;
            status                      = stopping_ ? EngineStatus::Stopping
                                          : failed_ ? EngineStatus::Failed
                                                    : EngineStatus::Ready;
            for (const auto& request : pending_)
                request_observations_.push_back(observe_request(*request));
        }
        snapshot.prefilling_requests    = 0;
        snapshot.paused_requests        = static_cast<std::uint32_t>(admission_.paused().size());
        snapshot.replaying_requests     = 0;
        snapshot.materializing_requests = admission_.materializing().has_value() ? 1U : 0U;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) continue;
            request_observations_.push_back(observe_request(*slots_[lane]));
            ++snapshot.running_requests;
            if (slots_[lane]->is_prefilling()) ++snapshot.prefilling_requests;
            if (slots_[lane]->is_replaying()) ++snapshot.replaying_requests;
            if (slots_[lane]->is_decode_ready()) ++snapshot.decode_ready_requests;
            if (slots_[lane]->capture_pending) ++snapshot.capture_pending_requests;
            if (slots_[lane]->terminal_reason) ++snapshot.terminal_pending_requests;
        }
        for (const auto& request : admission_.paused())
            request_observations_.push_back(observe_request(*request));
        if (const auto& mat = admission_.materializing())
            request_observations_.push_back(observe_request(*mat->request));
        std::sort(request_observations_.begin(), request_observations_.end(),
                  [](const auto& a, const auto& b) { return a.id < b.id; });
        request_observations_.erase(
            std::unique(request_observations_.begin(), request_observations_.end(),
                        [](const auto& a, const auto& b) { return a.id == b.id; }),
            request_observations_.end());
        for (auto& placement : snapshot.placements) {
            const auto id = placement.id;
            placement     = {.id = id};
        }
        for (const auto& request : request_observations_) {
            if (!request.placement) continue;
            auto found =
                std::find_if(snapshot.placements.begin(), snapshot.placements.end(),
                             [&](const auto& item) { return item.id == *request.placement; });
            if (found == snapshot.placements.end()) continue;
            found->resident += request.resident;
            found->prefilling += request.phase == RequestPhase::Prefill;
            found->decoding += request.phase == RequestPhase::Decode;
            found->replaying += request.phase == RequestPhase::Replay;
            found->paused += request.phase == RequestPhase::Paused;
            found->context_tokens += request.logical_context_tokens;
        }
        detail_range.reset();
        exposure_.record_detail(&RuntimeHostWorkStats::stats_publication_ns,
                                &RuntimeHostWorkStats::stats_publication_invocations,
                                detail_started);
        phase_range.reset();
        exposure_.finish_phase(measurement, EngineHostPhase::Maintenance);
        snapshot.host_work = cumulative_stats_.host_work;
        snapshot.host_work.prefill_units =
            executions[static_cast<std::size_t>(ExecutionKind::Prefill)].units;
        snapshot.host_work.control_units =
            executions[static_cast<std::size_t>(ExecutionKind::Control)].units;
        std::lock_guard lock(stats_mutex_);
        published_snapshot_.stamp      = {published_snapshot_.stamp.sequence + 1,
                                          observation_time_ns()};
        published_snapshot_.runtime    = snapshot;
        published_snapshot_.executions = instance_.executor->execution_statistics();
        const auto batches = instance_.executor->decode_statistics().first(max_concurrency_);
        published_snapshot_.decode_by_batch.assign(batches.begin(), batches.end());
        published_snapshot_.in_flight      = execution_observations_;
        published_snapshot_.status         = status;
        published_snapshot_.progress_owner = scheduler_.progress_owner();
        published_requests_                = request_observations_;
        published_revision_                = published_revision;
        const auto ranks                   = instance_.executor->observations();
        published_snapshot_.ranks.assign(ranks.begin(), ranks.end());
    }

    void emit_host_telemetry() {
        if (!host_hooks_.on_telemetry) return;
        ReplicaLoadTelemetry load;
        for (const auto& req : slots_) {
            if (!req) continue;
            ++load.active_requests;
            if (req->is_prefilling() && req->admitted_begin) {
                const auto suffix = req->admitted_begin->prompt_tokens -
                                    req->admitted_begin->reused_prompt_tokens;
                if (suffix > req->computed_prompt_tokens)
                    load.queued_prefill_tokens += suffix - req->computed_prompt_tokens;
            }
        }
        load.paused_waiting_restore = static_cast<std::uint32_t>(admission_.paused().size());
        const auto usage            = instance_.session->physical_usage();
        std::uint64_t dev_cap = 0, dev_occ = 0, dev_pin = 0, dev_cached = 0;
        std::uint64_t host_cap = 0, host_occ = 0, host_pin = 0, host_cached = 0;
        for (const auto& pool : usage.pools) {
            if (pool.domain == ContextMemoryDomain::Device) {
                dev_cap += pool.capacity_bytes;
                dev_occ += pool.live_bytes;
                dev_pin += pool.in_use_bytes;
                dev_cached += pool.cached_bytes;
            } else {
                host_cap += pool.capacity_bytes;
                host_occ += pool.live_bytes;
                host_pin += pool.in_use_bytes;
                host_cached += pool.cached_bytes;
            }
        }
        load.backing.device.capacity_bytes = dev_cap;
        load.backing.device.used_bytes     = dev_occ;
        load.backing.device.pinned_bytes   = dev_pin;
        load.backing.host.capacity_bytes   = host_cap;
        load.backing.host.used_bytes       = host_occ;
        load.backing.host.pinned_bytes     = host_pin;

        const auto scale_tokens = [](std::uint64_t bytes, std::uint64_t ref_bytes,
                                     std::uint64_t ref_tokens) -> std::uint64_t {
            if (!bytes || !ref_bytes || !ref_tokens) return 0;
            const double ratio = static_cast<double>(bytes) / static_cast<double>(ref_bytes);
            return static_cast<std::uint64_t>(ratio * static_cast<double>(ref_tokens));
        };
        if (dev_cap > 0 && host_hooks_.device_token_capacity > 0) {
            const auto dev_cap_tok = host_hooks_.device_token_capacity;
            const auto dev_used_tok =
                std::min(dev_cap_tok, scale_tokens(dev_occ, dev_cap, dev_cap_tok));
            const auto dev_evict_tok =
                std::min(dev_used_tok, scale_tokens(dev_cached, dev_cap, dev_cap_tok));
            load.backing.device.capacity_tokens  = dev_cap_tok;
            load.backing.device.used_tokens      = dev_used_tok;
            load.backing.device.evictable_tokens = dev_evict_tok;
            if (host_cap > 0) {
                const auto host_cap_tok = scale_tokens(host_cap, dev_cap, dev_cap_tok);
                const auto host_used_tok =
                    std::min(host_cap_tok, scale_tokens(host_occ, host_cap, host_cap_tok));
                const auto host_evict_tok =
                    std::min(host_used_tok, scale_tokens(host_cached, host_cap, host_cap_tok));
                load.backing.host.capacity_tokens  = host_cap_tok;
                load.backing.host.used_tokens      = host_used_tok;
                load.backing.host.evictable_tokens = host_evict_tok;
            }
        }

        const auto summary =
            admission_.export_prefix_summary(*instance_.session, host_hooks_.replica_id);
        host_hooks_.on_telemetry(host_hooks_.replica_id, load, summary);
    }

    // --- Streaming output & completion staging ---
    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request,
                            std::uint32_t accepted_tokens) {
        if (accepted_tokens == 0) { return std::nullopt; }
        cumulative_stats_.generated_tokens += accepted_tokens;
        const Clock::time_point now = Clock::now();
        request->last_progress      = now;
        if (!request->first_token) {
            request->first_token = now;
            if (request->observation.first_token) {
                GenerationFirstTokenObservation observation{
                    .prepare_seconds = request->prepare_seconds,
                    .elapsed_since_submit_seconds =
                        std::chrono::duration<double>(now - request->submitted).count(),
                    .queue_wait_seconds =
                        request->admitted_at
                            ? std::chrono::duration<double>(*request->admitted_at -
                                                            request->submitted)
                                  .count()
                            : 0.0,
                };
                {
                    std::lock_guard lock(request->mutex);
                    request->events.emplace_back(observation);
                }
                request->cv.notify_one();
            }
        }
        if (!request->admitted_at || !request->first_token) {
            throw std::logic_error("committed output has no observed admission boundary");
        }
        request->last_token = now;
        if (!request->observation.live_timings) { return std::nullopt; }
        if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("generated token count exceeds observation domain");
        }
        return GenerationTimingObservation{
            .generated_tokens = static_cast<std::uint32_t>(request->generated.size()),
            .prompt_elapsed_ns =
                HostExposureTracker::elapsed_ns(*request->admitted_at, *request->first_token),
            .generation_elapsed_ns =
                HostExposureTracker::elapsed_ns(*request->first_token, *request->last_token),
        };
    }

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt,
                       EnginePhaseScope* phase                           = nullptr) {
        if (output.empty() && !timing) { return; }
        if (!request->first_output_timing &&
            std::any_of(output.begin(), output.end(), [](const OutputEvent& event) {
                if (const auto* text = std::get_if<OutputDelta>(&event)) return !text->text.empty();
                if (const auto* arguments = std::get_if<ToolArgumentsDelta>(&event))
                    return !arguments->text.empty();
                return false;
            })) {
            if (phase) { phase->checkpoint(); }
            record_first_output(request);
        }
        const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
        {
            std::lock_guard lock(request->mutex);
            if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
            for (OutputEvent& event : output) {
                if (const auto* delta = std::get_if<OutputDelta>(&event)) {
                    auto& full = delta->channel == OutputChannel::Reasoning ? request->reasoning
                                                                            : request->content;
                    full += delta->text;
                }
                if (streaming) { request->events.emplace_back(std::move(event)); }
            }
        }
        if (streaming) { request->cv.notify_one(); }
    }

    bool fail_output(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        const auto error = request->output.output_error();
        if (!error) return false;
        if (slots_[lane] != request) {
            throw std::logic_error("invalid tool output lost its request binding");
        }
        request->terminal_error = error->exception();
        request->model_state    = EngineRequestState::ModelFinished;
        return true;
    }

    void publish_prompt_progress(const std::shared_ptr<Request>& request) {
        if (!request->observation.prompt_progress) { return; }
        if (!request->admitted_begin || !request->admitted_at) {
            throw std::logic_error("prompt progress has no admitted request boundary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens ||
            request->computed_prompt_tokens > begin.prompt_tokens - begin.reused_prompt_tokens) {
            throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
        }
        const PromptProgress progress{
            .total_prompt_tokens     = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = begin.reused_prompt_tokens + request->computed_prompt_tokens,
            .elapsed_ns = HostExposureTracker::elapsed_ns(*request->admitted_at, Clock::now()),
        };
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->stream_progress = progress;
        }
        request->cv.notify_one();
    }

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin) {
        if (request->admitted_begin) {
            throw std::logic_error("request admission published generation start twice");
        }
        request->admitted_begin = begin;
        if (request->observation.constraint_timings || request->observation.live_timings ||
            request->observation.prompt_progress) {
            if (!request->admitted_at) {
                throw std::logic_error("generation start has no binding timestamp");
            }
        }
        {
            std::lock_guard lock(request->mutex);
            if (request->generation_start || request->response_done) {
                throw std::logic_error("request has an invalid generation-start state");
            }
            request->generation_start = GenerationStart{
                .prompt               = request->prompt_summary,
                .reused_prompt_tokens = begin.reused_prompt_tokens,
            };
        }
        request->cv.notify_one();
    }

    bool prepare_completion(const std::shared_ptr<Request>& request) {
        if (completions_.is_prepared(request)) return false;
        if (request->preemption_count) {
            observe_scheduling(request, GenerationSchedulingTransition::Terminal);
        }
        if (admission_.admission_decision() && admission_.admission_decision()->request == request) {
            admission_.admission_decision().reset();
        }
        if (!request->admitted_at) {
            request->admission.revoked_checkpoints =
                admission_.resources().source_revocations(request->id);
            AdmissionControl::finish_source_wait(request, Clock::now());
        }
        admission_.resources().release_source(*instance_.session, request->id);
        if (request->continuation_owner) {
            admission_.resources().abandon(*instance_.session, request->continuation_owner);
            request->continuation_owner = 0;
        }
        request->suspended.reset();
        request->base_plan.reset();
        admission_.set_placement_load(*request, {}, 0);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        return true;
    }

    void release_request(const std::shared_ptr<Request>& request) noexcept {
        if (request->lane) {
            const auto lane = request->lane->value;
            admission_.clear_lane_state(lane);
            set_resident(lane, {});
        }
        request->sequence.reset();
        request->lane.reset();
        request->residency.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        request->terminal_error = {};
    }

    void publish_completion(const std::shared_ptr<Request>& request, GenerationResult result,
                            std::exception_ptr error = {}) {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->result        = std::move(result);
            request->error         = std::move(error);
            request->response_done = true;
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
        request->cv.notify_one();
        if (host_hooks_.on_freed) host_hooks_.on_freed(host_hooks_.replica_id, request->id, true);
    }

    void publish_completions() {
        completions_.publish_all(
            [this](std::span<const std::uint64_t> finished) {
                scheduler_.finished(finished);
                request_admission_check();
                publish_runtime_stats();
            },
            [this](const std::shared_ptr<Request>& req, GenerationResult result,
                   std::exception_ptr error) {
                publish_completion(req, std::move(result), std::move(error));
            });
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        if (completions_.is_prepared(request)) return;
        CompletionScope batch(completions_, exposure_);
        auto& completed = completions_.retain(request, exposure_);
        if (!prepare_completion(request)) {
            batch.publish([this] { publish_completions(); });
            return;
        }
        const auto measurement = exposure_.begin_phase();
        record_completion(request, FinishReason::None, true);
        release_request(request);
        exposure_.finish_phase(measurement, EngineHostPhase::CommitOutput);
        completed.error        = std::move(error);
        completed.exposure_end = exposure_.exposure_clock();
        completed.ready        = true;
        batch.publish([this] { publish_completions(); });
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        if (completions_.is_prepared(request)) return;
        CompletionScope batch(completions_, exposure_);
        auto& completed                 = completions_.retain(request, exposure_);
        HostPhaseMeasurement completion = exposure_.begin_phase();
        if (!prepare_completion(request)) {
            batch.publish([this] { publish_completions(); });
            return;
        }
        auto result = CompletionBatcher<Request>::build_success_result(request, reason, Clock::now());
        release_request(request);
        exposure_.finish_phase(completion, EngineHostPhase::CommitOutput);
        result.stats.engine_timing       = request->host_timing.public_snapshot();
        result.stats.first_output_timing = request->first_output_timing;
        record_completion(request, reason, false);
        completed.result       = std::move(result);
        completed.exposure_end = exposure_.exposure_clock();
        completed.ready        = true;
        batch.publish([this] { publish_completions(); });
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        if (completions_.is_prepared(request)) return;
        CompletionScope batch(completions_, exposure_);
        (void)completions_.retain(request, exposure_);
        try {
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            append_output(request, request->output.commit_preview());
            complete_success(request, FinishReason::Cancelled);
            batch.publish([this] { publish_completions(); });
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            complete_error(request, error);
            throw;
        }
    }

    [[nodiscard]] std::span<const std::uint64_t> snapshot_cancellations() noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            cancellation_snapshot_[lane] =
                request && request->cancelled.load(std::memory_order_acquire) ? request->id : 0;
        }
        return cancellation_snapshot_;
    }

    bool settle_terminal_requests(HostPhaseMeasurement& boundary) {
        if (instance_.session->has_context_operation()) { return false; }

        std::vector<std::uint32_t> terminal;
        for (std::uint32_t lane = 0; lane < slots_.size(); ++lane) {
            const auto& request = slots_[lane];
            if (request && (request->terminal_reason || request->terminal_error) &&
                !request->execution_in_flight &&
                (!request->sequence || !instance_.session->execution_pending(*request->sequence)))
                terminal.push_back(lane);
        }
        std::sort(terminal.begin(), terminal.end(), [&](auto a, auto b) {
            return slots_[a]->publication_order < slots_[b]->publication_order;
        });
        bool changed = false;
        for (const auto lane : terminal) {
            const auto request = slots_[lane];
            if (!request->is_model_finished() || request->capture_pending || !request->sequence ||
                !request->lane || request->lane->value != lane) {
                throw std::logic_error("terminal-pending request has invalid ownership");
            }
            if (request->consumed_by_commit) {
                exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
                if (request->terminal_error) {
                    complete_error(request, std::exchange(request->terminal_error, {}));
                } else {
                    complete_success(request, *request->terminal_reason);
                }
                boundary = exposure_.begin_phase();
                changed  = true;
                continue;
            }
            if (request->terminal_error) {
                auto aborted = instance_.session->abort(*request->sequence);
                if (aborted.status != ConsumeStatus::Consumed) {
                    throw std::logic_error("invalid output sequence could not be aborted");
                }
                request->speculative_stats = std::move(aborted.speculative);
                const auto error           = std::exchange(request->terminal_error, {});
                exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
                complete_error(request, error);
                boundary = exposure_.begin_phase();
                changed  = true;
                continue;
            }
            const FinishReason reason = *request->terminal_reason;
            auto finished             = instance_.session->finish(*request->sequence);
            if (finished.status != ConsumeStatus::Consumed) {
                throw std::logic_error("terminal native sequence could not finish");
            }
            if (finished.checkpoint) {
                admission_.resources().publish(*instance_.session, request->continuation_owner,
                                               *finished.checkpoint);
            }
            admission_.resources().finish(*instance_.session, request->continuation_owner,
                                          *request->base_plan, request->publication_order);
            request->continuation_owner = 0;
            request->speculative_stats  = std::move(finished.speculative);
            request->terminal_reason.reset();

            exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
            complete_success(request, reason);
            boundary = exposure_.begin_phase();
            changed  = true;
        }
        return changed;
    }

    void cancel_active_requests(std::span<const std::uint64_t> cancelled_at_boundary,
                                HostPhaseMeasurement& boundary) {
        if (instance_.session->has_context_operation()) { return; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto request = slots_[lane];
            if (request == nullptr || cancelled_at_boundary[lane] != request->id) { continue; }
            if (request->capture_pending || request->execution_in_flight ||
                (request->sequence && instance_.session->execution_pending(*request->sequence))) {
                continue;
            }
            if (!request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("active cancellation has no sequence binding");
            }
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            auto aborted = instance_.session->abort(*request->sequence);
            if (aborted.status != ConsumeStatus::Consumed) {
                throw std::logic_error("cancelled sequence could not be aborted");
            }
            request->speculative_stats = std::move(aborted.speculative);
            exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
            append_output(request, request->output.commit_preview());
            complete_success(request, FinishReason::Cancelled);
            boundary = exposure_.begin_phase();
        }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            if (!pending_scan_requested_.exchange(false, std::memory_order_acq_rel) &&
                now < pending_deadline_)
                return !pending_.empty();
            pending_deadline_ = Clock::time_point::max();
            std::erase_if(pending_, [&](const auto& request) {
                if (request->cancelled.load(std::memory_order_acquire)) {
                    (void)completions_.retain(request, exposure_);
                    cancelled.push_back(request);
                    return true;
                } else if (now >= request->deadline) {
                    (void)completions_.retain(request, exposure_);
                    expired.push_back(request);
                    return true;
                } else {
                    pending_deadline_ = std::min(pending_deadline_, request->deadline);
                    return false;
                }
            });
            have_pending = !pending_.empty();
        }
        try {
            for (const auto& request : cancelled) { complete_cancelled(request); }
            for (const auto& request : expired) {
                complete_error(
                    request,
                    std::make_exception_ptr(RequestError(
                        RequestErrorKind::QueueTimeout,
                        "inference request expired while waiting for admission")));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (const auto& request : cancelled) { complete_error(request, error); }
            for (const auto& request : expired) { complete_error(request, error); }
            throw;
        }
        if (!cancelled.empty() || !expired.empty()) { request_admission_check(); }
        return have_pending;
    }

    // --- Execution resolution & commit ---
    void commit_pending(PendingBatch&& pending, ComputeFlight flight) {
        if (flights_.retiring_slot_busy(flight.ticket))
            throw std::logic_error("another model commit is still retiring");
        EnginePhaseScope phase(exposure_, EngineHostPhase::CommitOutput);
        const auto lane_indices     = std::span<const std::uint32_t>(flight.lanes);
        const bool decode_round     = flight.kind == UnitKind::Decode;
        const std::size_t row_count = flight.requests.size();
        for (const auto& request : flight.requests)
            request->pending_execution = pending.execution_sample();
        if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
            (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
            pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
            (void)instance_.session->discard(std::move(pending));
            throw std::logic_error("pending batch returned an invalid ragged layout");
        }

        auto decisions = flights_.commit_decisions(row_count);
        auto preview   = flights_.commit_preview(row_count);
        auto sampled   = flights_.row_flags(row_count);
        std::fill(decisions.begin(), decisions.end(), CommitDecision{});
        std::fill(preview.begin(), preview.end(), CommitPreview{});
        bool generated_staged         = false;
        const auto rollback_generated = [&]() {
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& request = flight.requests[row];
                if (request != nullptr) { request->output.discard_preview(); }
                if (generated_staged && request != nullptr &&
                    request->generated.size() >= preview[row].generated_size) {
                    request->generated.resize(preview[row].generated_size);
                }
            }
            generated_staged = false;
        };
        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane = lane_indices[row];
                const auto& request      = flight.requests[row];
                if (request == nullptr || !request->sequence || !request->lane ||
                    request->lane->value != lane || !request->budget ||
                    request->sequence != flight.sequences[row] ||
                    request->residency != flight.residencies[row]) {
                    throw std::logic_error("pending row has no active Engine request");
                }
                if (decode_round) { ++request->host_timing.decode_rounds; }
                sampled[row] = pending.row_sampled(row);
                preview[row].cancelled =
                    flight.cancelled[row] ||
                    (!decode_round && request->cancelled.load(std::memory_order_acquire));
                preview[row].failed =
                    sampled[row] && !preview[row].cancelled && pending.constraint_failed(row);
                const std::int32_t raw_count =
                    pending.row_counts().empty() ? 1 : pending.row_counts()[row];
                if (raw_count < 0 || raw_count > static_cast<std::int32_t>(pending.row_stride()) ||
                    sampled[row] != (raw_count != 0) || (decode_round && !sampled[row])) {
                    throw std::logic_error("pending row has an invalid licensed extent");
                }
                const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
                const auto row_tokens     = pending.tokens().subspan(row * pending.row_stride(),
                                                                     static_cast<std::size_t>(count));
                preview[row].generated_size = request->generated.size();
                if (preview[row].failed) {
                    decisions[row] = CommitDecision{.terminal = true, .failed = true};
                    continue;
                }
                if (preview[row].cancelled) {
                    (void)request->output.preview_terminal(FinishReason::Cancelled);
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    preview[row].reason = FinishReason::Cancelled;
                    continue;
                }
                if (!sampled[row]) continue;
                const OutputDecision decision = request->output.preview_model(
                    row_tokens, request->budget->remaining(), request->budget->limit_reason());
                if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                    (!decision.finished() && decision.accepted_tokens != count) ||
                    (decision.finished() && decision.continuation != ContinuationAction::Decode)) {
                    throw std::logic_error("output policy returned an invalid licensed prefix");
                }
                decisions[row] = CommitDecision{
                    .accepted_tokens = decision.accepted_tokens,
                    .terminal        = decision.finished(),
                    .cancelled       = false,
                };
                preview[row].reason       = decision.finish_reason;
                preview[row].continuation = decision.continuation;
            }
            generated_staged = true;
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (accepted == 0) { continue; }
                const auto& request = flight.requests[row];
                if (request->generated.size() > request->generated.capacity() ||
                    accepted > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve generated-token capacity");
                }
                const auto first = pending.tokens().begin() +
                                   static_cast<std::ptrdiff_t>(row * pending.row_stride());
                request->generated.insert(request->generated.end(), first,
                                          first + static_cast<std::ptrdiff_t>(accepted));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            rollback_generated();
            const auto discarded = instance_.session->discard(std::move(pending));
            if (discarded.status != ConsumeStatus::Consumed) {
                throw std::logic_error("failed pending batch could not be discarded");
            }
            std::rethrow_exception(error);
        }

        std::optional<typename ModelContract::CommitResult> committed_storage;
        try {
            phase.pause_range();
            ExecutionCallScope program_call(exposure_);
            auto committed = instance_.session->commit(std::move(pending), decisions);
            program_call.finish();
            committed_storage.emplace(std::move(committed));
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;
        auto& committed  = *committed_storage;
        if (committed.rows.size() != row_count) {
            throw std::logic_error("Runtime commit result is not row aligned");
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const CommitDisposition expected = preview[row].failed ? CommitDisposition::FailedReleased
                                               : preview[row].cancelled
                                                   ? CommitDisposition::CancelledReleased
                                               : decisions[row].terminal ? CommitDisposition::Finishable
                                                                         : CommitDisposition::Active;
            if (committed.rows[row].disposition != expected) {
                throw std::logic_error("Runtime commit row disposition is invalid");
            }
            if (committed.rows[row].capture_ready &&
                (decode_round || expected != CommitDisposition::Active)) {
                throw std::logic_error("Runtime exposed a capture outside a committed Begin row");
            }
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request  = flight.requests[row];
            auto& observed       = request->speculative_stats;
            const auto& counters = committed.rows[row].speculative;
            cumulative_stats_.speculative_rounds += counters.rounds - observed.rounds;
            cumulative_stats_.speculative_proposed_tokens +=
                counters.proposed_tokens - observed.proposed_tokens;
            cumulative_stats_.speculative_draft_tokens +=
                counters.drafted_tokens - observed.drafted_tokens;
            cumulative_stats_.speculative_accepted_tokens +=
                counters.accepted_tokens - observed.accepted_tokens;
            cumulative_stats_.speculative_bypass_steps +=
                counters.bypass_steps - observed.bypass_steps;
            cumulative_stats_.speculative_fallback_steps +=
                counters.fallback_steps - observed.fallback_steps;
            cumulative_stats_.speculative_committed_draft_tokens +=
                counters.committed_draft_tokens - observed.committed_draft_tokens;
            for (std::size_t i = 0; i < counters.attempted_per_position.size(); ++i) {
                cumulative_stats_.speculative_attempted_per_position.at(i) +=
                    counters.attempted_per_position[i] - observed.attempted_per_position.at(i);
                cumulative_stats_.speculative_accepted_per_position.at(i) +=
                    counters.accepted_per_position[i] - observed.accepted_per_position.at(i);
                observed.attempted_per_position[i] = counters.attempted_per_position[i];
                observed.accepted_per_position[i]  = counters.accepted_per_position[i];
            }
            observed.rounds                 = counters.rounds;
            observed.proposed_tokens        = counters.proposed_tokens;
            observed.drafted_tokens         = counters.drafted_tokens;
            observed.accepted_tokens        = counters.accepted_tokens;
            observed.bypass_steps           = counters.bypass_steps;
            observed.fallback_steps         = counters.fallback_steps;
            observed.committed_draft_tokens = counters.committed_draft_tokens;
            if (preview[row].cancelled || preview[row].failed) {
                request->speculative_stats = std::move(committed.rows[row].speculative);
            }
        }

        if (decode_round) {
            for (std::size_t row = 0; row < row_count; ++row) {
                if (!preview[row].cancelled) {
                    cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                    flight.requests[row]->committed_decode_tokens += decisions[row].accepted_tokens;
                }
            }
        }

        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t lane     = lane_indices[row];
            const auto& request          = flight.requests[row];
            const std::uint32_t accepted = decisions[row].accepted_tokens;
            if (!decode_round && flight.progressed[row] && !preview[row].cancelled)
                publish_prompt_progress(request);
            if (preview[row].failed) {
                request->terminal_error = std::make_exception_ptr(RequestError(
                    RequestErrorKind::ConstraintDeadEnd, "grammar has no valid next token"));
                request->consumed_by_commit = true;
                request->model_state        = EngineRequestState::ModelFinished;
                continue;
            }
            if (!preview[row].cancelled) {
                if (sampled[row]) {
                    flight.progressed[row] |= accepted != 0;
                    request->budget->commit(accepted);
                }
                admission_.set_placement_load(*request, request->placement,
                                              instance_.session->load_tokens(*request->sequence));
            }
            request->consumed_by_commit = preview[row].cancelled;
            update_recovery(request, preview[row].cancelled);
            if (!sampled[row] && !preview[row].cancelled) {
                if (committed.rows[row].capture_ready ||
                    (!request->cancelled.load(std::memory_order_acquire) &&
                     instance_.session->retry_capture(*request->sequence))) {
                    admission_.reserve_active_capture(*this, request, EngineRequestState::Prefill);
                }
                if (!request->capture_pending) request->model_state = EngineRequestState::Prefill;
                continue;
            }
            auto published = request->output.commit_preview();
            auto timing    = record_committed_output(request, accepted);
            append_output(request, std::move(published), std::move(timing), &phase);
            if (request->output.output_error()) {
                if (committed.rows[row].capture_ready) {
                    instance_.session->skip_capture(*request->sequence);
                    committed.rows[row].capture_ready = false;
                }
                if (fail_output(request, lane)) continue;
            }
            if (!decode_round && !decisions[row].terminal && !committed.rows[row].capture_ready &&
                instance_.session->retry_capture(*request->sequence)) {
                committed.rows[row].capture_ready = true;
            }
            if (decisions[row].terminal) {
                request->model_state     = EngineRequestState::ModelFinished;
                request->terminal_reason = preview[row].reason;
            } else if (committed.rows[row].capture_ready) {
                if (!request->is_prefilling()) {
                    throw std::logic_error("prompt-frontier capture lost its prefill owner");
                }
                const EngineRequestState post_capture_state =
                    preview[row].continuation == ContinuationAction::ApplyTargetControl
                        ? EngineRequestState::ControlReady
                        : EngineRequestState::DecodeReady;
                admission_.reserve_active_capture(*this, request, post_capture_state);
                committed.rows[row].capture_ready = false;
                if (!request->capture_pending) request->model_state = post_capture_state;
            } else {
                request->model_state =
                    preview[row].continuation == ContinuationAction::ApplyTargetControl
                        ? EngineRequestState::ControlReady
                        : EngineRequestState::DecodeReady;
            }
        }
        phase.finish();
        Flights::record_service(flight, scheduler_);
        flights_.emplace_retiring(std::move(flight));
    }

    void resolve_prefill_progress(typename ModelContract::PrefillProgress&& progress,
                                  ComputeFlight flight) {
        EnginePhaseScope phase(exposure_, EngineHostPhase::CommitOutput);
        if (progress.rows.size() != flight.requests.size() ||
            (progress.pending && progress.pending->row_count() != progress.rows.size())) {
            throw std::logic_error("prefill progress changed its frozen membership");
        }
        for (std::size_t row = 0; row < flight.requests.size(); ++row) {
            const auto& request = flight.requests[row];
            const auto& step    = progress.rows[row];
            ++request->host_timing.prefill_units;
            cumulative_stats_.computed_prefill_tokens += step.processed_prompt_tokens;
            if (!request->admitted_begin) {
                throw std::logic_error("prefill progress has no committed admission summary");
            }
            const auto& begin = *request->admitted_begin;
            if (begin.reused_prompt_tokens > begin.prompt_tokens) {
                throw std::logic_error("admitted prefix exceeds its prompt");
            }
            const auto suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
            if (request->computed_prompt_tokens > suffix_tokens ||
                step.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
                throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
            }
            const auto computed_begin = begin.reused_prompt_tokens + request->computed_prompt_tokens;
            const auto computed_end   = computed_begin + step.processed_prompt_tokens;
            request->computed_prompt_tokens += step.processed_prompt_tokens;
            flight.progressed[row] = step.processed_prompt_tokens != 0;
            const bool cancelled   = request->cancelled.load(std::memory_order_acquire);
            if (!cancelled) {
                admission_.resources().observe_committed(
                    *request->base_plan, request->id, computed_begin, computed_end,
                    instance_.session->capture_frontiers(*request->sequence, computed_begin,
                                                         computed_end),
                    request->continuation_owner);
            }
            if (flight.progressed[row]) {
                request->last_progress = Clock::now();
                if (!progress.pending) publish_prompt_progress(request);
            }
            if (step.complete != (progress.pending && progress.pending->row_sampled(row))) {
                throw std::logic_error("prefill completion differs from its sampled rows");
            }
            if (step.complete) {
                if (request->computed_prompt_tokens != suffix_tokens || step.summary != begin) {
                    throw std::logic_error("completed prefill differs from committed admission");
                }
            } else if (!progress.pending) {
                if (step.capture_ready ||
                    (!cancelled && instance_.session->retry_capture(*request->sequence))) {
                    admission_.reserve_active_capture(*this, request, EngineRequestState::Prefill);
                }
                update_recovery(request);
            }
        }
        if (progress.pending) {
            phase.finish();
            commit_pending(std::move(*progress.pending), std::move(flight));
        } else {
            Flights::record_service(flight, scheduler_);
        }
    }

    void resolve_control(ComputeFlight& flight) {
        EnginePhaseScope phase(exposure_, EngineHostPhase::CommitOutput);
        cumulative_stats_.committed_decode_tokens += flight.requests.size() * flight.control_stride;
        cumulative_stats_.injected_control_tokens += flight.requests.size() * flight.control_stride;
        for (std::size_t row = 0; row < flight.requests.size(); ++row) {
            const auto& request = flight.requests[row];
            ++request->host_timing.control_units;
            request->committed_decode_tokens += flight.control_stride;
            request->injected_control_tokens += flight.control_stride;
            request->budget->commit(flight.control_stride);
            flight.progressed[row] = flight.control_stride != 0;
            admission_.set_placement_load(*request, request->placement,
                                          instance_.session->load_tokens(*request->sequence));
            auto timing = record_committed_output(request, flight.control_stride);
            append_output(request, request->output.commit_preview(), std::move(timing), &phase);
            if (fail_output(request, flight.lanes[row])) continue;
            update_recovery(request);
            request->model_state = EngineRequestState::DecodeReady;
        }
        Flights::record_service(flight, scheduler_);
    }

    // --- Flight submission primitives ---
    [[nodiscard]] bool start_prefill(const PrefillMembership& membership,
                                     PrefillStepHints hints = {}) {
        auto flight = flights_.freeze_members(
            slots_, membership.lanes,
            membership.is_replay ? UnitKind::Replay : UnitKind::Prefill);
        ExecutionCallScope call(exposure_);
        const auto ticket =
            membership.is_replay
                ? instance_.session->start_replay(flight.sequences.front())
                : instance_.session->start_prefill(flight.sequences, membership.grants, hints);
        call.finish();
        if (!ticket) return false;
        flight.ticket = *ticket;
        for (const auto& member : flight.requests) member->execution_in_flight = true;
        for (const auto lane : flight.lanes) admission_.reserved_units()[lane].reset();
        scheduler_.prefill_executed(flight.lanes.front(), max_concurrency_);
        admission_.reset_prefill_coalescing();
        if (host_hooks_.wall_tracker) {
            flight.wall_guard = ExecutionWallGuard(
                host_hooks_.wall_tracker,
                membership.is_replay ? ExecutionKind::Replay : ExecutionKind::Prefill);
        }
        flights_.emplace_active(std::move(flight));
        return true;
    }

    [[nodiscard]] bool start_decode(const RoundMembership& membership, DecodeStepHints hints = {}) {
        auto flight      = flights_.freeze_members(slots_, membership.lane_span(), UnitKind::Decode);
        auto constrained = flights_.row_flags(flight.requests.size());
        for (std::size_t row = 0; row < flight.requests.size(); ++row) {
            constrained[row] = flight.requests[row]->output.constrained();
        }
        ExecutionCallScope call(exposure_);
        const auto ticket = instance_.session->start_decode(
            flight.sequences, membership.budget_span(), constrained, hints);
        call.finish();
        if (!ticket) return false;
        flight.ticket = *ticket;
        for (const auto lane : flight.lanes) admission_.reserved_units()[lane].reset();
        for (const auto& member : flight.requests) member->execution_in_flight = true;
        if (host_hooks_.wall_tracker) {
            flight.wall_guard = ExecutionWallGuard(host_hooks_.wall_tracker, ExecutionKind::Decode);
        }
        flights_.emplace_active(std::move(flight));
        return true;
    }

    [[nodiscard]] bool start_control(const ControlMembership& membership) {
        if (membership.empty() || membership.row_stride == 0 ||
            membership.tokens.size() != membership.size() * membership.row_stride) {
            throw std::logic_error("thinking control membership is invalid");
        }
        auto flight           = flights_.freeze_members(slots_, membership.lane_span(), UnitKind::Control);
        flight.control_tokens = membership.tokens;
        flight.control_stride = membership.row_stride;
        flight.generated_sizes.reserve(flight.requests.size());
        for (const auto& request : flight.requests) {
            flight.generated_sizes.push_back(request->generated.size());
        }
        try {
            EnginePhaseScope phase(exposure_, EngineHostPhase::CommitOutput);
            for (std::size_t row = 0; row < flight.requests.size(); ++row) {
                const auto& request = flight.requests[row];
                const auto tokens   = std::span<const TokenId>(flight.control_tokens)
                                        .subspan(row * flight.control_stride, flight.control_stride);
                const auto decision =
                    request->output.preview_control(tokens, request->budget->remaining());
                if (decision.accepted_tokens != flight.control_stride || decision.finished() ||
                    decision.continuation != ContinuationAction::Decode) {
                    throw std::logic_error("target control preview returned an invalid decision");
                }
                if (tokens.size() > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve control token capacity");
                }
                request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
            }
            phase.finish();
            ExecutionCallScope call(exposure_);
            const auto ticket = instance_.session->start_control(
                flight.sequences, flight.control_tokens, flight.control_stride);
            call.finish();
            if (!ticket) {
                Flights::discard_control_preview(flight);
                return false;
            }
            flight.ticket = *ticket;
        } catch (...) {
            Flights::discard_control_preview(flight);
            throw;
        }
        for (const auto lane : flight.lanes) {
            admission_.reserved_units()[lane].reset();
            admission_.control_executed()[lane] = true;
        }
        for (const auto& member : flight.requests) member->execution_in_flight = true;
        if (host_hooks_.wall_tracker) {
            flight.wall_guard = ExecutionWallGuard(host_hooks_.wall_tracker, ExecutionKind::Control);
        }
        flights_.emplace_active(std::move(flight));
        return true;
    }

    // --- Shared step preparation & submission helpers ---
    [[nodiscard]] StepSubmit submit_control_step(bool single_row_multi_token = false) {
        auto& selected = admission_.control_membership();
        scheduler_.build_control_membership(
            slots_, [&](std::uint32_t lane) { return unit_runnable(lane); }, selected,
            single_row_multi_token);
        if (selected.empty()) return StepSubmit::Empty;
        exposure_.set_work_class(HostWorkClass::Control);
        return start_control(selected) ? StepSubmit::Submitted : StepSubmit::Deferred;
    }

    [[nodiscard]] StepSubmit
    submit_decode_step(DecodeStepHints hints = {},
                       const std::vector<std::uint64_t>* filter = nullptr,
                       bool pp_slice = false, bool* more_decode = nullptr) {
        auto& selected = admission_.round_membership();
        scheduler_.build_round_membership(
            slots_,
            [&](std::uint32_t lane) {
                if (!unit_runnable(lane) || admission_.control_executed()[lane]) return false;
                if (!filter) return true;
                const auto id = slots_[lane]->id;
                return std::find(filter->begin(), filter->end(), id) != filter->end();
            },
            selected);
        if (selected.empty()) return StepSubmit::Empty;
        if (pp_slice) {
            const auto slots_free = flights_.free_slots();
            if (max_compute_flights_ > 1 && slots_free > 1 && selected.size() > 1) {
                const auto slice_size =
                    (selected.size() + static_cast<std::size_t>(slots_free) - 1) / slots_free;
                if (slice_size < selected.size()) {
                    selected.lanes.resize(slice_size);
                    selected.sequences.resize(slice_size);
                    selected.budgets.resize(slice_size);
                    if (more_decode) *more_decode = true;
                }
            }
        }
        exposure_.set_work_class(HostWorkClass::Decode, selected.lane_span());
        return start_decode(selected, hints) ? StepSubmit::Submitted : StepSubmit::Deferred;
    }

    [[nodiscard]] bool submit_prefill_step(std::uint32_t token_budget_cap = 0,
                                           PrefillStepHints hints         = {},
                                           const std::vector<std::uint64_t>* filter = nullptr) {
        if (instance_.session->has_context_operation()) {
            auto boundary = exposure_.begin_phase();
            (void)poll_execution(boundary);
            exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
        }
        exposure_.set_work_class(HostWorkClass::Prefill);
        return admission_.schedule_prefill(*this, token_budget_cap, hints, filter);
    }

    [[nodiscard]] bool submit_zero_source_step(bool auto_retire, std::uint32_t domain_max_tokens,
                                               std::uint32_t rounds = 1,
                                               std::uint32_t mtp_rounds = 0,
                                               std::uint32_t mtp_max_tokens = 0,
                                               std::uint32_t vocab_slot_cols = 0,
                                               std::uint8_t vocab_mode = 0) {
        ExecutionCallScope call(exposure_);
        const auto ticket = [&]() {
            if constexpr (requires {
                              instance_.session->start_zero_source(
                                  auto_retire, domain_max_tokens, rounds, mtp_rounds,
                                  mtp_max_tokens, vocab_slot_cols, vocab_mode);
                          }) {
                return instance_.session->start_zero_source(auto_retire, domain_max_tokens, rounds,
                                                            mtp_rounds, mtp_max_tokens,
                                                            vocab_slot_cols, vocab_mode);
            } else if constexpr (requires {
                                     instance_.session->start_zero_source(
                                         auto_retire, domain_max_tokens, rounds, mtp_rounds,
                                         mtp_max_tokens);
                                 }) {
                (void)vocab_slot_cols;
                (void)vocab_mode;
                return instance_.session->start_zero_source(auto_retire, domain_max_tokens, rounds,
                                                            mtp_rounds, mtp_max_tokens);
            } else {
                (void)mtp_rounds;
                (void)mtp_max_tokens;
                (void)vocab_slot_cols;
                (void)vocab_mode;
                return instance_.session->start_zero_source(auto_retire, domain_max_tokens, rounds);
            }
        }();
        call.finish();
        if (!ticket) return false;
        ComputeFlight zf;
        zf.ticket = *ticket;
        zf.kind   = UnitKind::Decode;
        if (auto_retire) {
            flights_.emplace_retiring(std::move(zf));
        } else {
            flights_.emplace_active(std::move(zf));
        }
        return true;
    }

    [[nodiscard]] bool poll_execution(HostPhaseMeasurement& boundary) {
        const bool context_was_pending = instance_.session->has_context_operation();
        const auto owner               = admission_.active_context_owner();
        if (owner && owner->cancelled.load(std::memory_order_acquire) &&
            instance_.session->has_context_operation()) {
            instance_.session->cancel_context();
        }
        bool progressed = false;
        for (;;) {
            ExecutionCallScope call(exposure_, CoordinatorCall::Poll);
            auto event = instance_.session->poll();
            call.finish();
            if (!event) break;
            progressed = true;
            if (auto* decision = std::get_if<DecisionRequest>(&event->result)) {
                flights_.supply_decision(event->ticket, *decision, *instance_.session, exposure_);
                continue;
            }
            if (const auto* consumed = std::get_if<DecisionConsumed>(&event->result)) {
                flights_.record_decision_upload(*consumed);
                continue;
            }
            if (auto* context = std::get_if<typename ModelContract::ContextProgress>(&event->result)) {
                exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
                const auto previous_work = exposure_.active_exposure_set();
                exposure_.set_work_class(HostWorkClass::Control);
                boundary = exposure_.begin_phase();
                admission_.resolve_context_progress(*this, std::move(*context), boundary);
                exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
                exposure_.restore_work_class(*previous_work);
                boundary = exposure_.begin_phase();
                continue;
            }
            if (const auto* complete = std::get_if<ExecutionComplete>(&event->result)) {
                flights_.complete_retirement(event->ticket, event->members, *complete, scheduler_);
                continue;
            }
            auto flight = flights_.take_active(event->ticket, event->members);
            set_flight_work_class(flight);
            if (auto* pending = std::get_if<PendingBatch>(&event->result)) {
                commit_pending(std::move(*pending), std::move(flight));
            } else if (auto* prefill =
                           std::get_if<typename ModelContract::PrefillProgress>(&event->result)) {
                resolve_prefill_progress(std::move(*prefill), std::move(flight));
            } else if (auto* replay =
                           std::get_if<typename ModelContract::ReplayProgress>(&event->result)) {
                const auto& request = flight.requests.front();
                if (!request->recovery) throw std::logic_error("replay progress has no restoration");
                request->recovery->frontier = replay->frontier;
                if (replay->processed_tokens) request->last_progress = Clock::now();
                request->replayed_tokens += replay->processed_tokens;
                cumulative_stats_.replayed_tokens += replay->processed_tokens;
                if (replay->capture_ready)
                    admission_.reserve_active_capture(*this, request, EngineRequestState::Replay);
                if (replay->complete) {
                    ++cumulative_stats_.replay_restores;
                    ++request->replay_restores;
                    request->model_state = request->resume_phase;
                    observe_scheduling(request, GenerationSchedulingTransition::ReplayComplete);
                }
                update_recovery(request);
            } else if (std::holds_alternative<typename ModelContract::ControlComplete>(
                           event->result)) {
                resolve_control(flight);
            } else {
                throw std::logic_error("generation Session emitted a scoring result");
            }
        }
        if (context_was_pending && !instance_.session->has_context_operation()) {
            request_admission_check();
            progressed = true;
        }
        return progressed;
    }

    [[nodiscard]] bool execution_outstanding() const noexcept {
        return flights_.has_outstanding() || instance_.session->has_context_operation() ||
               instance_.executor->has_pending_work();
    }

    [[nodiscard]] bool compute_pending() const noexcept {
        if (flights_.has_outstanding()) return true;
        return std::any_of(slots_.begin(), slots_.end(), [&](const auto& request) {
            return request && request->sequence &&
                   instance_.session->execution_pending(*request->sequence);
        });
    }

    void begin_cycle(HostPhaseMeasurement& boundary) {
        admission_.clear_control_executed();
        CompletionScope completions(completions_, exposure_);
        (void)expire_pending_requests();
        (void)settle_terminal_requests(boundary);
        cancel_active_requests(snapshot_cancellations(), boundary);
        if (!instance_.session->has_context_operation()) {
            for (const auto& request : slots_) {
                if (request && request->capture_pending &&
                    !instance_.session->execution_pending(*request->sequence)) {
                    admission_.reserve_active_capture(*this, request, request->post_capture_state);
                    break;
                }
            }
        }
        if (!instance_.session->has_context_operation()) {
            std::vector<std::shared_ptr<Request>> cancelled;
            std::erase_if(admission_.paused(), [&](const auto& request) {
                if (!request->cancelled.load(std::memory_order_acquire)) return false;
                (void)completions_.retain(request, exposure_);
                cancelled.push_back(request);
                return true;
            });
            for (const auto& request : cancelled) complete_cancelled(request);
        }
        if (!completions_.empty()) {
            exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
            completions.publish([this] { publish_completions(); });
            boundary = exposure_.begin_phase();
        } else {
            completions.publish([this] { publish_completions(); });
        }
        const bool recovering = admission_.has_recovering_resident(slots_);
        if (!instance_.session->has_context_operation() && flights_.active_count() == 0 &&
            scheduler_.advance_service(!admission_.paused().empty(), recovering)) {
            admission_.release_all_permits(*instance_.session, slots_);
            request_admission_check();
        }
        if (!recovering && scheduler_.progress_owner()) {
            (void)admission_.try_admit_one(*this, true);
            if (instance_.session->has_context_operation()) (void)poll_execution(boundary);
        }
        admission_.reserve_resident_units(*this);
        if (!scheduler_.progress_owner() && admission_.paused().empty() &&
            !admission_.context_owner() && !recovering) {
            if (!admission_.admission_decision() && consume_admission_check()) {
                admission_.bump_admission_generation();
                scheduler_.begin_admission_scan();
            }
            for (std::uint32_t attempts = 0;
                 attempts < max_concurrency_ && !instance_.session->has_context_operation();
                 ++attempts) {
                if (scheduler_.progress_owner() || admission_.context_owner()) break;
                if (!admission_.admission_decision() && !scheduler_.admission_scan_pending()) break;
                const bool changed = admission_.try_admit_one(*this, false);
                if (instance_.session->has_context_operation()) (void)poll_execution(boundary);
                if (instance_.session->has_context_operation()) break;
                if (!changed) break;
                admission_.reserve_resident_units(*this);
            }
        }
        if (instance_.session->has_context_operation()) {
            (void)poll_execution(boundary);
            if (!instance_.session->has_context_operation())
                admission_.reserve_resident_units(*this);
        }
        cycle_step_ = CycleStep::Control;
    }

    [[nodiscard]] bool prepare_step(bool require_boundary_step, bool hosted_publish,
                                    std::uint64_t& scheduled_revision) {
        if (const auto* active = flights_.first_active()) set_flight_work_class(*active);
        auto boundary   = exposure_.begin_phase();
        bool progressed = poll_execution(boundary);
        exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
        const auto revision = schedule_revision_.load(std::memory_order_acquire);
        if (revision != published_revision_) {
            publish_runtime_stats();
            if (hosted_publish) emit_host_telemetry();
        }
        const bool schedule = progressed || revision != scheduled_revision ||
                              !execution_outstanding() || Clock::now() >= pending_deadline_ ||
                              (admission_.prefill_coalesce_waits() && !admission_.materializing());
        const bool can_begin =
            max_compute_flights_ == 1 ? !compute_pending() : (flights_.free_slots() > 0);
        if ((!require_boundary_step || cycle_step_ == CycleStep::Boundary) && can_begin &&
            schedule) {
            scheduled_revision = revision;
            exposure_.set_work_class(HostWorkClass::Control);
            boundary = exposure_.begin_phase();
            begin_cycle(boundary);
            exposure_.finish_phase(boundary, EngineHostPhase::Boundary);
            if (hosted_publish) {
                publish_runtime_stats();
                emit_host_telemetry();
            }
        }
        return progressed;
    }

    [[nodiscard]] bool advance_cycle() {
        if (max_compute_flights_ == 1) {
            if (compute_pending()) return false;
        } else {
            if (flights_.free_slots() == 0) return false;
        }
        exposure_.set_work_class(HostWorkClass::Control);
        bool submitted       = false;
        const auto can_launch = [&] {
            return max_compute_flights_ == 1 ? (flights_.active_count() == 0)
                                             : (flights_.free_slots() > 0);
        };
        while (can_launch() && cycle_step_ != CycleStep::Boundary) {
            switch (cycle_step_) {
            case CycleStep::Control: {
                const auto res = submit_control_step();
                if (res == StepSubmit::Deferred) return submitted;
                if (res == StepSubmit::Submitted) submitted = true;
                cycle_step_ = CycleStep::Decode;
                break;
            }
            case CycleStep::Decode: {
                bool more_decode = false;
                const auto res   = submit_decode_step({}, nullptr, /*pp_slice=*/true, &more_decode);
                if (res == StepSubmit::Deferred) return submitted;
                if (res == StepSubmit::Submitted) {
                    submitted = true;
                    if (more_decode && flights_.free_slots() > 0) break;
                }
                cycle_step_ = CycleStep::Prefill;
                break;
            }
            case CycleStep::Prefill: {
                if (submit_prefill_step()) {
                    submitted = true;
                    if (max_compute_flights_ > 1 && flights_.free_slots() > 0) {
                        admission_.reserve_resident_units(*this);
                        admission_.build_prefill_membership(
                            *instance_.session, slots_, scheduler_,
                            instance_.session->prefill_budget_policy());
                        if (!admission_.prefill_membership().empty()) break;
                    }
                }
                cycle_step_ = CycleStep::Complete;
                break;
            }
            case CycleStep::Complete:
                publish_runtime_stats();
                cycle_step_ = CycleStep::Boundary;
                break;
            case CycleStep::Boundary:
                break;
            }
        }
        if (max_compute_flights_ > 1 && flights_.free_slots() == 0) {
            cycle_step_ = CycleStep::Boundary;
        }
        return submitted;
    }

    bool process_measurement() {
        if (!admission_.resident_empty(slots_) || !admission_.paused().empty() ||
            admission_.materializing() || admission_.context_owner() ||
            admission_.admission_decision() || execution_outstanding())
            return false;
        MeasurementCommand command;
        {
            std::lock_guard lock(queue_mutex_);
            if (!measurement_ || !pending_.empty() || preparing_requests_) return false;
            command = measurement_->command;
        }
        EngineSnapshot result;
        std::exception_ptr error;
        try {
            instance_.executor->measure(command);
            publish_runtime_stats();
            result = snapshot();
        } catch (...) {
            error = std::current_exception();
            if (!instance_.executor->failed()) {
                try {
                    instance_.executor->measure({MeasurementAction::Cancel});
                } catch (...) {
                    instance_.executor->fail("failed to close measurement after a boundary error");
                }
            }
            if (instance_.executor->failed()) std::rethrow_exception(error);
        }
        std::unique_ptr<MeasurementRequest> completed;
        {
            std::lock_guard lock(queue_mutex_);
            completed = std::move(measurement_);
        }
        if (error)
            completed->completion.set_exception(error);
        else
            completed->completion.set_value(std::move(result));
        queue_cv_.notify_all();
        return true;
    }

    void worker_loop() noexcept {
        std::uint64_t scheduled_revision = 0;
        for (;;) {
            {
                std::unique_lock lock(queue_mutex_);
                if (!stopping_ && pending_.empty() && admission_.resident_empty(slots_) &&
                    admission_.paused().empty() && !execution_outstanding()) {
                    queue_cv_.wait(lock,
                                   [&] { return stopping_ || !pending_.empty() || measurement_; });
                }
                if (stopping_) {
                    lock.unlock();
                    fail_all(std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down")));
                    return;
                }
            }
            bool progressed  = false;
            bool outstanding = false;
            try {
                progressed = prepare_step(/*require_boundary_step=*/true, /*hosted_publish=*/false,
                                          scheduled_revision);
                if (advance_cycle()) {
                    progressed = true;
                    publish_runtime_stats();
                }
                {
                    ExecutionCallScope call(exposure_, CoordinatorCall::Flush);
                    instance_.executor->flush();
                    call.finish();
                }
                outstanding = execution_outstanding();
                if (!outstanding) progressed |= process_measurement();
                if (outstanding) {
                    const auto exposed = exposure_.active_exposure_set();
                    const auto started = Clock::now();
                    if (instance_.executor->poll_fd() >= 0) {
                        instance_.executor->wait_for_activity(std::chrono::milliseconds(1));
                    } else {
                        std::this_thread::yield();
                    }
                    exposure_.record_call(CoordinatorCall::Yield,
                                          HostExposureTracker::elapsed_ns(started, Clock::now()),
                                          *exposed);
                }
            } catch (...) {
                log_worker_failure(std::current_exception());
                fail_all(std::current_exception());
                return;
            }
            if (!outstanding && !progressed) {
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
        }
    }

    void log_worker_failure(std::exception_ptr error) const noexcept {
        const auto report = [&](const char* reason) {
            std::fprintf(stderr,
                         "NInfer worker failed: %s | cycle=%u progress_owner=%llu paused=%zu "
                         "context=%d compute=%u retiring=%u\n",
                         reason, static_cast<unsigned>(cycle_step_),
                         static_cast<unsigned long long>(scheduler_.progress_owner().value_or(0)),
                         admission_.paused().size(), instance_.session->has_context_operation(),
                         flights_.active_count(), flights_.retiring_count());
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request)
                    std::fprintf(stderr, "  request=%llu lane=%u state=%u recovery=%d\n",
                                 static_cast<unsigned long long>(request->id), lane,
                                 static_cast<unsigned>(request->model_state),
                                 request->recovery_pending);
            }
        };
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& cause) { report(cause.what()); } catch (...) {
            report("non-standard exception");
        }
    }

    void fail_all(std::exception_ptr error) noexcept {
        std::deque<std::shared_ptr<Request>> pending;
        std::unique_ptr<MeasurementRequest> measurement;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            try {
                if (error) std::rethrow_exception(error);
            } catch (const std::exception& cause) {
                if (failure_reason_.empty()) failure_reason_ = cause.what();
            } catch (...) {
                if (failure_reason_.empty()) failure_reason_ = "non-standard exception";
            }
            pending.swap(pending_);
            measurement = std::move(measurement_);
        }
        completions_.finish_exposure(exposure_);
        scheduler_ = Scheduling{};
        instance_.session->fail_all_cleanup();
        flights_.clear_on_fail();
        cycle_step_ = CycleStep::Boundary;
        std::shared_ptr<Request> materializing_request;
        std::vector<std::shared_ptr<Request>> paused;
        admission_.reset_on_fail(materializing_request, paused);
        const auto residents = slots_;
        const auto release   = [&](const std::shared_ptr<Request>& request) {
            if (!request) return;
            auto& completed = completions_.retain(request, exposure_);
            if (completed.ready) return;
            if (prepare_completion(request)) {
                record_completion(request, FinishReason::None, true);
                release_request(request);
            }
            completed.error = error;
            completed.ready = true;
        };
        for (const auto& request : paused) { release(request); }
        for (const auto& request : residents) { release(request); }
        release(materializing_request);
        if (!host_hooks_.on_bound) {
            for (const auto& request : pending) { release(request); }
        }
        for (std::size_t i = 0; i < completions_.size(); ++i)
            release(completions_.at(i).request);
        admission_.resources().release_all(*instance_.session);
        publish_runtime_stats();
        completions_.drain_on_fail([this](const std::shared_ptr<Request>& req,
                                          GenerationResult result, std::exception_ptr err) {
            publish_completion(req, std::move(result), std::move(err));
        });
        if (measurement) measurement->completion.set_exception(error);
        queue_cv_.notify_all();
    }

    std::optional<SpeculativeStartupSummary>
    prepare_speculative_startup(const SpeculativeOptions& options,
                                const StartupObserver& observer) {
        if (options.backend == SpeculativeBackend::None) return {};
        SpeculativeStartupSummary summary{.backend       = options.backend,
                                          .length_policy = options.length_policy,
                                          .draft_window  = options.draft_tokens,
                                          .target_widths =
                                              instance_.session->decode_target_widths()};
        if (options.length_policy == SpeculativeLengthPolicy::Adaptive) {
            if (const auto calibration = calibrate_speculative(instance_, observer)) {
                summary.calibrated           = true;
                summary.calibration_anchors  = calibration->anchors;
                summary.calibration_contexts = calibration->contexts;
                summary.calibration_seconds  = calibration->seconds;
            }
        }
        return summary;
    }

    Instance& instance_;
    const std::uint32_t max_context_;
    const std::uint32_t max_concurrency_;
    const std::uint32_t max_compute_flights_;
    const std::size_t max_outstanding_;
    const std::uint32_t speculative_positions_;
    std::optional<SpeculativeStartupSummary> speculative_startup_;
    const std::chrono::milliseconds pending_timeout_;
    ReplicaHostHooks host_hooks_;

    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::unique_ptr<MeasurementRequest> measurement_;
    std::size_t preparing_requests_       = 0;
    std::size_t outstanding_              = 0;
    std::uint64_t next_request_id_        = 1;
    std::uint64_t submitted_requests_     = 0;
    std::uint64_t next_publication_order_ = 1;

    std::vector<std::shared_ptr<Request>> slots_;
    std::vector<std::uint64_t> cancellation_snapshot_;
    Scheduling scheduler_;

    // Declared before `exposure_` so `cumulative_stats_.host_work` is initialized first.
    RuntimeStats cumulative_stats_;
    RuntimeStats stats_snapshot_;
    EngineSnapshot published_snapshot_;
    std::vector<RequestSnapshot> request_observations_, published_requests_;
    std::vector<ExecutionProgress> execution_observations_;

    HostExposureTracker exposure_;
    CompletionBatcher<Request> completions_;
    Flights flights_;
    AdmissionControl admission_;

    std::uint64_t hosted_scheduled_revision_ = 0;
    std::string failure_reason_;
    CycleStep cycle_step_ = CycleStep::Boundary;
    std::atomic<bool> admission_check_pending_{false};
    std::atomic<std::uint64_t> schedule_revision_{0};
    std::uint64_t published_revision_   = 0;
    Clock::time_point pending_deadline_ = Clock::time_point::max();
    std::atomic<bool> pending_scan_requested_{true};
    bool bound_on_domain_ = false;
    bool stopping_        = false;
    bool failed_          = false;
    std::thread worker_;
};

} // namespace ninfer::runtime
