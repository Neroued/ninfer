#pragma once

#include "core/nvtx.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/domain/step_planner.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/context_cache/resource_manager.h"
#include "runtime/engine/context_cache/placement_policy.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/speculative_calibration.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/executor/contract.h"
#include "runtime/executor/measurement.h"
#include "runtime/observability/snapshot.h"
#include "runtime/router/cluster_router.h"

#include <algorithm>
#include <array>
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
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime {

template <class Instance>
class EngineCore {

public:
    static constexpr EnginePurpose purpose = EnginePurpose::Generation;

    using ModelContract      = typename Instance::ModelContract;
    using ContextAssessment  = typename ModelContract::Session::ContextAssessment;
    using ExecutionUnit      = typename ModelContract::ExecutionUnit;
    using UnitKind           = typename ModelContract::ExecutionUnitKind;
    using Checkpoint         = typename ModelContract::CheckpointHandle;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using PrefillMembership  = typename Scheduling::PrefillMembership;
    using ResourceManagement = ResourceManager<ModelContract>;
    using Clock              = std::chrono::steady_clock;

    struct HostedModeTag {};

    struct ReplicaHostHooks {
        std::uint32_t replica_id = 0;
        std::function<void(std::uint32_t, std::uint64_t)> on_bound;
        std::function<void(std::uint32_t, std::uint64_t, bool)> on_freed;
        std::function<void(std::uint32_t, std::uint32_t)> on_restore_waiting;
        std::function<void(std::uint32_t, const ReplicaLoadTelemetry&,
                           const context_plane::ReplicaPrefixSummary&)>
            on_telemetry;
        std::function<void()> on_wake_domain;
    };

    EngineCore(Instance& instance, const EngineOptions& options,
               ContextMachineCostModel context_cost)
        : EngineCore(instance, options, std::move(context_cost), HostedModeTag{}, {}, true) {}

    EngineCore(Instance& instance, const EngineOptions& options,
               ContextMachineCostModel context_cost, HostedModeTag, ReplicaHostHooks hooks)
        : EngineCore(instance, options, std::move(context_cost), HostedModeTag{}, std::move(hooks),
                     false) {}

private:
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
          resources_(options.context_cache.enabled, std::move(context_cost)),
          hosted_(!start_worker), host_hooks_(std::move(hooks)),
          slots_(max_concurrency_), capture_decisions_(max_concurrency_),
          execution_decisions_(max_concurrency_), active_flights_(max_compute_flights_),
          retiring_flights_(max_compute_flights_), control_executed_(max_concurrency_),
          reserved_units_(max_concurrency_), current_decode_requests_(max_concurrency_),
          round_membership_(max_concurrency_), control_membership_(max_concurrency_),
          prefill_membership_(max_concurrency_), prefill_excluded_(max_concurrency_),
          cancellation_snapshot_(max_concurrency_), row_flags_(max_concurrency_),
          commit_decisions_(max_concurrency_), commit_preview_(max_concurrency_) {
        if (max_concurrency_ == 0 || options.max_pending_requests == 0 ||
            pending_timeout_.count() <= 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        current_decode_lanes_.reserve(max_concurrency_);
        reservation_candidates_.reserve(max_concurrency_);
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
        paused_.reserve(max_outstanding_);
        request_observations_.reserve(max_outstanding_ + 1);
        published_requests_.reserve(max_outstanding_);
        published_snapshot_.decode_by_batch.resize(max_concurrency_);
        const auto frames = instance_.executor->capacity();
        execution_observations_.reserve(frames.compute_frames + frames.context_frames);
        published_snapshot_.in_flight.reserve(frames.compute_frames + frames.context_frames);
        if (!start_worker) {
            // Hosted inside an ExecutionDomain Reactor thread; caller invokes
            // `bind_on_domain_thread()` on that Reactor thread.
            return;
        }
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

public:

    [[nodiscard]] std::optional<SpeculativeStartupSummary> take_speculative_startup() noexcept {
        return std::exchange(speculative_startup_, std::nullopt);
    }

    ~EngineCore() noexcept {
        request_stop();
        if (worker_.joinable()) { worker_.join(); }
    }

    // May be called while consumers are waiting; only the worker releases model resources.
    void request_stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (host_hooks_.on_wake_domain) host_hooks_.on_wake_domain();
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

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
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            owner_->wait_for_admission(request_, cancellation);
        }

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class EngineCore;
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
            const auto constraint_started =
                observation.constraint_timings ? Clock::now() : submitted;
            auto output = instance_.frontend.make_output_session(
                prompt, options.stop, options.output, options.execution.thinking,
                options.constraint, options.tool_choice);
            if (Clock::now() >= pending_deadline) {
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired during grammar preparation");
            }
            const std::uint32_t capacity_output =
                max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
            try {
                output.validate_generation_capacity(
                    std::min(options.execution.requested_output_tokens, capacity_output));
            } catch (const std::invalid_argument& error) {
                throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                   error.what());
            }
            const auto ready = Clock::now();
            output.observe_constraint(
                observation.constraint_timings,
                std::chrono::duration<double>(ready - constraint_started).count());
            prepare_seconds += std::chrono::duration<double>(ready - submitted).count();
            request = std::make_shared<Request>(request_id, publication_order, std::move(prompt),
                                                std::move(output), prompt_summary, prepare_seconds,
                                                std::move(options), consumer_mode,
                                                std::move(observation), pending_deadline, ready);
            request->speculative_stats.attempted_per_position.resize(speculative_positions_);
            request->speculative_stats.accepted_per_position.resize(speculative_positions_);
            request->context_transfers.resize(instance_.session->kv_pools().size() + 1);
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

    // --- Domain-hosted replica API (invoked by ClusterEngineCore / ExecutionDomain) ---
    [[nodiscard]] std::shared_ptr<Request>
    prepare_external_request(std::uint64_t request_id, std::uint64_t publication_order,
                             PreparedPrompt prompt, PromptSummary prompt_summary,
                             double prepare_seconds, ResolvedRequestOptions options,
                             OutputConsumerMode consumer_mode,
                             GenerationObservationOptions observation,
                             Clock::time_point submitted, Clock::time_point pending_deadline) {
        const auto constraint_started =
            observation.constraint_timings ? Clock::now() : submitted;
        auto output = instance_.frontend.make_output_session(
            prompt, options.stop, options.output, options.execution.thinking, options.constraint,
            options.tool_choice);
        if (Clock::now() >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired during grammar preparation");
        }
        const std::uint32_t capacity_output =
            max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
        try {
            output.validate_generation_capacity(
                std::min(options.execution.requested_output_tokens, capacity_output));
        } catch (const std::invalid_argument& error) {
            throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
        }
        const auto ready = Clock::now();
        output.observe_constraint(
            observation.constraint_timings,
            std::chrono::duration<double>(ready - constraint_started).count());
        prepare_seconds += std::chrono::duration<double>(ready - submitted).count();
        auto request = std::make_shared<Request>(
            request_id, publication_order, std::move(prompt), std::move(output), prompt_summary,
            prepare_seconds, std::move(options), consumer_mode, std::move(observation),
            pending_deadline, ready);
        request->speculative_stats.attempted_per_position.resize(speculative_positions_);
        request->speculative_stats.accepted_per_position.resize(speculative_positions_);
        request->context_transfers.resize(instance_.session->kv_pools().size() + 1);
        return request;
    }

    [[nodiscard]] Submission make_external_submission(std::shared_ptr<Request> request) noexcept {
        return Submission(*this, std::move(request));
    }

    void bind_on_domain_thread() {
        instance_.executor->bind_to_current_thread();
        publish_runtime_stats();
    }

    [[nodiscard]] std::uint32_t replica_id() const noexcept { return host_hooks_.replica_id; }

    [[nodiscard]] int poll_fd() const noexcept { return instance_.executor->poll_fd(); }

    [[nodiscard]] bool failed() const noexcept {
        std::lock_guard lock(queue_mutex_);
        return failed_ || instance_.executor->failed();
    }

    [[nodiscard]] std::string failure_reason() const {
        std::lock_guard lock(queue_mutex_);
        return failure_reason_.empty() ? "replica execution failed" : failure_reason_;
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
            ++outstanding_;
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
                if (req && req->id == request_id) req->cancelled.store(true, std::memory_order_release);
        }
        for (auto& req : slots_)
            if (req && req->id == request_id) req->cancelled.store(true, std::memory_order_release);
        for (auto& req : paused_)
            if (req && req->id == request_id) req->cancelled.store(true, std::memory_order_release);
        if (materializing_ && materializing_->request && materializing_->request->id == request_id)
            materializing_->request->cancelled.store(true, std::memory_order_release);
        pending_scan_requested_.store(true, std::memory_order_release);
        request_admission_check();
    }

    [[nodiscard]] bool poll_and_prepare();
    [[nodiscard]] domain::ReplicaStepOffer collect_step_offer() const;
    void materialize_and_submit(const domain::ReplicaStepDecision& decision);
    void on_domain_failed(std::string_view reason) noexcept;

    [[nodiscard]] std::optional<Clock::time_point> next_deadline() const noexcept {
        std::lock_guard lock(queue_mutex_);
        if (pending_deadline_ == Clock::time_point::max()) return std::nullopt;
        return pending_deadline_;
    }

    [[nodiscard]] bool is_idle_for_measurement() const noexcept {
        std::lock_guard lock(queue_mutex_);
        return resident_empty() && paused_.empty() && !materializing_ && !context_owner_ &&
               !admission_decision_ && !execution_outstanding() && pending_.empty() &&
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

    bool process_measurement();

    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    enum class CycleStep : std::uint8_t { Boundary, Control, Decode, Prefill, Complete };

    struct UnitPermit {
        ExecutionUnit unit;
        ResidencyId residency;
    };

    struct ComputeFlight {
        ExecutionTicket ticket;
        UnitKind kind = UnitKind::Decode;
        std::vector<std::shared_ptr<Request>> requests;
        std::vector<SequenceHandle> sequences;
        std::vector<ResidencyId> residencies;
        std::vector<std::uint32_t> lanes;
        std::vector<std::uint8_t> cancelled;
        std::vector<std::uint8_t> progressed;
        std::optional<std::uint64_t> retired_ns;
        bool service_accounted = false;
        std::vector<TokenId> control_tokens;
        std::uint32_t control_stride = 0;
        std::vector<std::size_t> generated_sizes;
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept;

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
        bool decode        = false;
    };

    struct ActiveExposureSet {
        HostWorkClass work_class;
        std::vector<ActiveExposure> entries;
    };

    using ExposureSnapshot = std::shared_ptr<const ActiveExposureSet>;

    struct PendingCompletion {
        std::shared_ptr<Request> request;
        GenerationResult result;
        std::exception_ptr error;
        HostExposureClock exposure_end;
        bool ready = false;
    };

    struct CompletionExposure {
        ExposureSnapshot exposed;
        HostExposureClock first;
    };

    [[nodiscard]] HostExposureClock exposure_clock() const noexcept;
    [[nodiscard]] RequestHostTiming request_host_timing(const Request&) const noexcept;
    bool completion_prepared(const std::shared_ptr<Request>&) const;
    PendingCompletion& retain_completion(const std::shared_ptr<Request>&);
    void finish_completion_exposure() noexcept;
    void publish_completions();

    class CompletionScope {
    public:
        explicit CompletionScope(EngineCore& owner)
            : owner_(owner), owns_(owner.completion_scope_depth_++ == 0) {}

        ~CompletionScope() {
            if (!active_) return;
            --owner_.completion_scope_depth_;
            if (owns_) owner_.finish_completion_exposure();
        }

        CompletionScope(const CompletionScope&)            = delete;
        CompletionScope& operator=(const CompletionScope&) = delete;

        void publish() {
            if (!owns_) return;
            owner_.finish_completion_exposure();
            owner_.publish_completions();
            --owner_.completion_scope_depth_;
            active_ = false;
        }
    private:
        EngineCore& owner_;
        bool owns_, active_ = true;
    };

    struct CommitPreview {
        FinishReason reason{};
        ContinuationAction continuation{};
        std::size_t generated_size = 0;
        bool cancelled             = false;
        bool failed                = false;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ExposureSnapshot exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept;

    [[nodiscard]] ExposureSnapshot active_exposure_set() const;

    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const;

    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {});

    void restore_host_work_class(const ActiveExposureSet&) noexcept;
    void set_resident(std::uint32_t lane, std::shared_ptr<Request>) noexcept;
    void set_placement_load(Request&, std::optional<PlacementId>, std::uint64_t tokens);

    void add_class_host_time(HostWorkClass, std::uint64_t host_ns,
                             std::uint64_t scheduler_yield_ns) noexcept;

    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept;

    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept;

    void record_coordinator_call(CoordinatorCall call, std::uint64_t elapsed,
                                 const ActiveExposureSet& exposed) noexcept;

    void finish_execution_call(const HostPhaseMeasurement& measurement,
                               CoordinatorCall call) noexcept;

    void record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::*invocation_member,
                       Clock::time_point started) noexcept;

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void checkpoint() {
            if (!active_) { return; }
            owner_.finish_engine_phase(measurement_, phase_);
            active_      = false;
            measurement_ = owner_.begin_host_phase();
            active_      = true;
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ExecutionCallScope {
    public:
        explicit ExecutionCallScope(EngineCore& owner,
                                    CoordinatorCall call = CoordinatorCall::Session)
            : owner_(owner), call_(call), measurement_(owner.begin_host_phase()) {}

        ~ExecutionCallScope() noexcept { finish(); }

        ExecutionCallScope(const ExecutionCallScope&)            = delete;
        ExecutionCallScope& operator=(const ExecutionCallScope&) = delete;

        void finish() noexcept {
            if (!active_) { return; }
            owner_.finish_execution_call(measurement_, call_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        CoordinatorCall call_;
        HostPhaseMeasurement measurement_;
        bool active_ = true;
    };

    void publish_runtime_stats();
    [[nodiscard]] RequestSnapshot observe_request(const Request&) const;
    void record_completion(const std::shared_ptr<Request>&, FinishReason, bool failed);

    void wait_for_admission(const std::shared_ptr<Request>& request,
                            const CancellationView& cancellation);

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation);

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection.
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
        schedule_revision_.fetch_add(1, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        BeginSummary summary;
        bool resumed = false;
        typename ResourceManagement::SourceChoice source;
    };

    struct AdmissionDecision {
        std::shared_ptr<Request> request;
        bool restoring = false;
        std::vector<typename ResourceManagement::SourceChoice> sources;
        std::size_t current = 0;
        std::optional<typename ResourceManagement::ReclaimCursor> reclaim;
    };

    struct ExecutionDecision {
        ExecutionUnit unit;
        typename ResourceManagement::ReclaimCursor reclaim;
    };

    struct CaptureDecision {
        SequenceHandle sequence;
        std::uint32_t frontier = 0;
        typename ResourceManagement::ReclaimCursor reclaim;
        std::optional<typename ResourceManagement::ReclaimActionQuote> pending;
    };

    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request, std::uint32_t accepted_tokens);

    void record_first_output(const std::shared_ptr<Request>& request);

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt,
                       EnginePhaseScope* phase                           = nullptr);

    // Model-format failures settle only this already-committed row. Native abort still owns the
    // sequence cleanup; decoder errors must not escape to the Engine-wide invariant handler.
    bool fail_output(const std::shared_ptr<Request>& request, std::uint32_t lane);

    void publish_prompt_progress(const std::shared_ptr<Request>& request);

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin);

    void release_reserved_capacity() noexcept;

    void release_consumer(const std::shared_ptr<Request>& request) noexcept;

    void abandon_request(std::shared_ptr<Request> request) noexcept;

    bool prepare_completion(const std::shared_ptr<Request>& request);

    void release_request(const std::shared_ptr<Request>& request) noexcept;

    // The worker publishes the matching scheduling snapshot before making the response visible.
    void publish_completion(const std::shared_ptr<Request>& request, GenerationResult result,
                            std::exception_ptr error = {});

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error);

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason);

    void complete_cancelled(const std::shared_ptr<Request>& request);

    [[nodiscard]] std::span<const std::uint64_t> snapshot_cancellations() noexcept;

    bool settle_terminal_requests(HostPhaseMeasurement& boundary);

    void cancel_active_requests(std::span<const std::uint64_t> cancelled_at_boundary,
                                HostPhaseMeasurement& boundary);

    [[nodiscard]] bool expire_pending_requests();

    void commit_pending(PendingBatch&& pending, ComputeFlight flight);

    void reserve_active_capture(const std::shared_ptr<Request>& request, EngineRequestState next);

    bool prepare_semantic_capture(const std::shared_ptr<Request>& request,
                                  bool allow_reclaim = true);

    void resolve_prefill_progress(typename ModelContract::PrefillProgress&& progress,
                                  ComputeFlight flight);

    void ensure_base_plan(const std::shared_ptr<Request>& request);

    [[nodiscard]] std::optional<std::uint32_t> free_lane() const noexcept;

    [[nodiscard]] bool resident_empty() const noexcept;

    void record_context_work(const typename ModelContract::ContextProgress& progress,
                             const std::shared_ptr<Request>& owner);

    void resolve_context_progress(typename ModelContract::ContextProgress&& progress,
                                  HostPhaseMeasurement& boundary);

    ReclaimProgress reclaim(const ContextAssessment& assessment, bool allow_pause,
                            std::span<const Checkpoint> excluded               = {},
                            typename ResourceManagement::ReclaimCursor* cursor = nullptr);

    bool pause_reclaim_victim(const ContextAssessment&,
                              typename ResourceManagement::ReclaimCursor* = nullptr);

    enum class PauseGoal { YieldLane, ReleaseCapacity, RelocateOnly };
    bool pause_resident(std::uint32_t lane, PauseGoal goal = PauseGoal::YieldLane,
                        const ContextAssessment* pressure           = nullptr,
                        typename ResourceManagement::ReclaimCursor* = nullptr);

    void order_binding_sources(const std::shared_ptr<Request>&, LaneId,
                               std::vector<typename ResourceManagement::SourceChoice>&);

    void finish_source_wait(const std::shared_ptr<Request>& request,
                            Clock::time_point now) noexcept;

    void retain_admission_source(const std::shared_ptr<Request>& request,
                                 const typename ResourceManagement::SourceChoice& choice,
                                 bool restoring);

    bool try_admit_one(bool restoring);

    void observe_scheduling(const std::shared_ptr<Request>& request,
                            GenerationSchedulingTransition transition, Clock::time_point now = {});

    void update_recovery(const std::shared_ptr<Request>& request, bool released = false);

    enum class ResidentReservation { Ready, Unavailable, Pending };

    [[nodiscard]] ExecutionUnit execution_unit(const Request& request) const;

    [[nodiscard]] ResidentReservation reserve_resident_unit(std::uint32_t lane, ExecutionUnit unit,
                                                            bool allow_reclaim = true);
    void reserve_resident_units();
    void build_prefill_membership(const PrefillBudgetPolicy& policy,
                                  std::optional<SequenceHandle> primary    = {},
                                  std::optional<std::uint32_t> primary_cap = {});
    void release_unused_prefill_units(std::optional<std::uint32_t> primary = {});
    [[nodiscard]] bool resident_runnable(std::uint32_t lane) const;
    [[nodiscard]] bool schedule_prefill(std::uint32_t token_budget_cap = 0,
                                        std::uint32_t domain_max_tokens = 0);

    // Admission can pin an existing writer's tail after its reservation. Membership must
    // observe current context dependencies, including pauses selected during reclamation.
    [[nodiscard]] bool unit_runnable(std::uint32_t lane) const;

    [[nodiscard]] ComputeFlight freeze_members(std::span<const std::uint32_t> lanes,
                                               UnitKind kind) const;

    [[nodiscard]] bool start_prefill(const PrefillMembership& membership,
                                     std::uint32_t domain_max_tokens = 0);

    [[nodiscard]] bool start_decode(const RoundMembership& membership, bool force_eager = false,
                                    std::uint32_t bucket_rows = 0,
                                    std::uint32_t domain_max_tokens = 0);

    void discard_control_preview(const ComputeFlight& flight) noexcept;

    [[nodiscard]] bool start_control(const ControlMembership& membership);

    void resolve_control(ComputeFlight& flight);

    void supply_decision(ExecutionTicket ticket, const DecisionRequest& decision);

    void record_decision_upload(const DecisionConsumed& consumed);

    [[nodiscard]] bool poll_execution(HostPhaseMeasurement& boundary);

    [[nodiscard]] bool execution_outstanding() const noexcept;

    [[nodiscard]] bool compute_pending() const noexcept;

    [[nodiscard]] std::uint32_t active_flight_count() const noexcept {
        std::uint32_t count = 0;
        for (const auto& f : active_flights_)
            if (f) ++count;
        return count;
    }

    [[nodiscard]] std::uint32_t retiring_flight_count() const noexcept {
        std::uint32_t count = 0;
        for (const auto& f : retiring_flights_)
            if (f) ++count;
        return count;
    }

    [[nodiscard]] std::uint32_t free_compute_slots() const noexcept {
        std::uint32_t count = 0;
        for (std::uint32_t i = 0; i < max_compute_flights_; ++i)
            if (!active_flights_[i] && !retiring_flights_[i]) ++count;
        return count;
    }

    [[nodiscard]] ComputeFlight* find_active_flight(ExecutionTicket ticket) noexcept {
        const auto slot = ticket.frame.index;
        if (slot < active_flights_.size() && active_flights_[slot] &&
            active_flights_[slot]->ticket == ticket)
            return &*active_flights_[slot];
        return nullptr;
    }

    [[nodiscard]] ComputeFlight* find_retiring_flight(ExecutionTicket ticket) noexcept {
        const auto slot = ticket.frame.index;
        if (slot < retiring_flights_.size() && retiring_flights_[slot] &&
            retiring_flights_[slot]->ticket == ticket)
            return &*retiring_flights_[slot];
        return nullptr;
    }

    [[nodiscard]] const ComputeFlight* first_active_flight() const noexcept {
        for (const auto& f : active_flights_)
            if (f) return &*f;
        return nullptr;
    }

    void emit_host_telemetry();

    void record_service(ComputeFlight& flight) noexcept;
    void log_worker_failure(std::exception_ptr error) const noexcept;
    void fail_all(std::exception_ptr error) noexcept;

    void begin_cycle(HostPhaseMeasurement& boundary);

    [[nodiscard]] bool advance_cycle();

    void worker_loop() noexcept;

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
    ResourceManagement resources_;
    bool hosted_ = false;
    ReplicaHostHooks host_hooks_;
    PlacementId next_placement_tie_;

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
    std::optional<MaterializingRequest> materializing_;
    std::optional<AdmissionDecision> admission_decision_;
    std::map<std::uint32_t, PlacementLoad> placement_loads_;
    std::uint64_t admission_generation_ = 1;
    std::vector<std::optional<CaptureDecision>> capture_decisions_;
    std::vector<std::optional<ExecutionDecision>> execution_decisions_;
    std::shared_ptr<Request> context_owner_;
    std::vector<std::shared_ptr<Request>> paused_;
    Scheduling scheduler_;
    std::vector<std::optional<ComputeFlight>> active_flights_;
    std::vector<std::optional<ComputeFlight>> retiring_flights_;
    std::uint64_t hosted_scheduled_revision_ = 0;
    std::string failure_reason_;
    CycleStep cycle_step_                 = CycleStep::Boundary;
    std::uint32_t prefill_coalesce_waits_ = 0;
    std::uint64_t last_coalesced_request_ = 0;
    std::vector<std::uint8_t> control_executed_;
    std::vector<std::optional<UnitPermit>> reserved_units_;
    std::atomic<bool> admission_check_pending_{false};
    std::atomic<std::uint64_t> schedule_revision_{0};
    std::uint64_t published_revision_   = 0;
    Clock::time_point pending_deadline_ = Clock::time_point::max();
    std::atomic<bool> pending_scan_requested_{true};
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::vector<std::uint32_t> current_decode_lanes_;
    std::vector<std::uint64_t> current_decode_requests_;
    mutable ExposureSnapshot active_exposure_;
    std::optional<CompletionExposure> completion_exposure_;
    std::uint32_t completion_scope_depth_ = 0;
    std::vector<PendingCompletion> pending_completions_;
    RoundMembership round_membership_;
    ControlMembership control_membership_;
    PrefillMembership prefill_membership_;
    std::vector<std::uint8_t> prefill_excluded_;
    std::vector<std::uint32_t> reservation_candidates_;
    std::vector<std::uint64_t> cancellation_snapshot_;
    std::vector<std::uint8_t> row_flags_;
    std::vector<CommitDecision> commit_decisions_;
    std::vector<CommitPreview> commit_preview_;
    RuntimeStats cumulative_stats_;
    RuntimeStats stats_snapshot_;
    EngineSnapshot published_snapshot_;
    std::vector<RequestSnapshot> request_observations_, published_requests_;
    std::vector<ExecutionProgress> execution_observations_;
    bool stopping_ = false;
    bool failed_   = false;
    std::thread worker_;
};

} // namespace ninfer::runtime

#include "runtime/engine/engine_metrics.inl"

#include "runtime/engine/engine_requests.inl"
#include "runtime/engine/engine_schedule.inl"
#include "runtime/engine/engine_execution.inl"
