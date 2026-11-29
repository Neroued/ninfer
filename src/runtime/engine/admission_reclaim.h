#pragma once

#include "ninfer/types.h"
#include "runtime/context/plane.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/placement.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/placement_policy.h"
#include "runtime/engine/context_cache/resource_manager.h"
#include "runtime/engine/host_exposure.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Owns context-cache admission, binding/materialization, semantic capture, capacity reclamation,
// preemption/pause, resident execution unit permits, placement loads, and prefix catalog export.
template <class ModelContract>
class AdmissionReclaimController {
public:
    using Session            = typename ModelContract::Session;
    using ContextAssessment  = typename Session::ContextAssessment;
    using ExecutionUnit      = typename ModelContract::ExecutionUnit;
    using UnitKind           = typename ModelContract::ExecutionUnitKind;
    using Checkpoint         = typename ModelContract::CheckpointHandle;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using PrefillMembership  = typename Scheduling::PrefillMembership;
    using ResourceManagement = ResourceManager<ModelContract>;
    using Clock              = std::chrono::steady_clock;

    enum class PauseGoal : std::uint8_t { YieldLane, ReleaseCapacity, RelocateOnly };
    enum class ResidentReservation : std::uint8_t { Ready, Unavailable, Pending };

    struct UnitPermit {
        ExecutionUnit unit;
        ResidencyId residency;
    };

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

    AdmissionReclaimController(std::uint32_t max_concurrency, std::size_t max_outstanding,
                               bool context_cache_enabled, ContextMachineCostModel context_cost)
        : max_concurrency_(max_concurrency),
          resources_(context_cache_enabled, std::move(context_cost)),
          capture_decisions_(max_concurrency), execution_decisions_(max_concurrency),
          control_executed_(max_concurrency), reserved_units_(max_concurrency),
          round_membership_(max_concurrency), control_membership_(max_concurrency),
          prefill_membership_(max_concurrency), prefill_excluded_(max_concurrency) {
        paused_.reserve(max_outstanding);
        reservation_candidates_.reserve(max_concurrency);
    }

    [[nodiscard]] ResourceManagement& resources() noexcept { return resources_; }
    [[nodiscard]] const ResourceManagement& resources() const noexcept { return resources_; }
    [[nodiscard]] std::optional<MaterializingRequest>& materializing() noexcept {
        return materializing_;
    }
    [[nodiscard]] const std::optional<MaterializingRequest>& materializing() const noexcept {
        return materializing_;
    }
    [[nodiscard]] std::optional<AdmissionDecision>& admission_decision() noexcept {
        return admission_decision_;
    }
    [[nodiscard]] const std::optional<AdmissionDecision>& admission_decision() const noexcept {
        return admission_decision_;
    }
    [[nodiscard]] std::shared_ptr<Request>& context_owner() noexcept { return context_owner_; }
    [[nodiscard]] const std::shared_ptr<Request>& context_owner() const noexcept {
        return context_owner_;
    }
    [[nodiscard]] std::vector<std::shared_ptr<Request>>& paused() noexcept { return paused_; }
    [[nodiscard]] const std::vector<std::shared_ptr<Request>>& paused() const noexcept {
        return paused_;
    }
    [[nodiscard]] std::vector<std::uint8_t>& control_executed() noexcept {
        return control_executed_;
    }
    [[nodiscard]] const std::vector<std::uint8_t>& control_executed() const noexcept {
        return control_executed_;
    }
    [[nodiscard]] std::vector<std::optional<UnitPermit>>& reserved_units() noexcept {
        return reserved_units_;
    }
    [[nodiscard]] RoundMembership& round_membership() noexcept { return round_membership_; }
    [[nodiscard]] ControlMembership& control_membership() noexcept { return control_membership_; }
    [[nodiscard]] PrefillMembership& prefill_membership() noexcept { return prefill_membership_; }
    [[nodiscard]] std::uint32_t prefill_coalesce_waits() const noexcept {
        return prefill_coalesce_waits_;
    }

    void reset_prefill_coalescing() noexcept {
        prefill_coalesce_waits_ = 0;
        last_coalesced_request_ = 0;
    }

    void clear_lane_state(std::uint32_t lane) noexcept {
        capture_decisions_[lane].reset();
        execution_decisions_[lane].reset();
        reserved_units_[lane].reset();
    }

    void clear_control_executed() noexcept {
        std::fill(control_executed_.begin(), control_executed_.end(), 0);
    }

    void bump_admission_generation() noexcept { ++admission_generation_; }

    void release_all_permits(Session& session, std::span<const std::shared_ptr<Request>> slots) {
        for (const auto& request : slots)
            if (request && request->sequence) session.release_units({&*request->sequence, 1});
        std::fill(reserved_units_.begin(), reserved_units_.end(), std::nullopt);
        admission_decision_.reset();
    }

    void reset_on_fail(std::shared_ptr<Request>& out_materializing,
                       std::vector<std::shared_ptr<Request>>& out_paused) noexcept {
        out_materializing = materializing_ ? materializing_->request : nullptr;
        materializing_.reset();
        admission_decision_.reset();
        for (auto& d : capture_decisions_) d.reset();
        for (auto& d : execution_decisions_) d.reset();
        for (auto& u : reserved_units_) u.reset();
        context_owner_.reset();
        out_paused.swap(paused_);
    }

    [[nodiscard]] std::shared_ptr<Request> active_context_owner() const noexcept {
        return materializing_ ? materializing_->request : context_owner_;
    }

    [[nodiscard]] bool has_recovering_resident(
        std::span<const std::shared_ptr<Request>> slots) const noexcept {
        return std::any_of(slots.begin(), slots.end(),
                           [](const auto& r) { return r && r->recovery_pending; }) ||
               (materializing_ && materializing_->resumed);
    }

    [[nodiscard]] std::optional<std::uint32_t>
    free_lane(std::span<const std::shared_ptr<Request>> slots) const noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!slots[lane] && (!materializing_ || materializing_->destination.value != lane)) {
                return lane;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] bool
    resident_empty(std::span<const std::shared_ptr<Request>> slots) const noexcept {
        return !materializing_ &&
               std::all_of(slots.begin(), slots.end(), [](const auto& p) { return !p; });
    }

    [[nodiscard]] std::optional<context_plane::ReplicaPrefixSummary>
    export_prefix_summary(Session& session, std::uint32_t replica_id) {
        return resources_.export_prefix_summary(session, replica_id, last_prefix_index_version_,
                                                last_prefix_session_rev_, exported_prefix_revision_);
    }

    void set_placement_load(Request& request, std::optional<PlacementId> placement,
                            std::uint64_t tokens) {
        if (placement) placement_loads_.try_emplace(placement->value, PlacementLoad{*placement});
        if (request.placement) {
            auto& previous = placement_loads_.at(request.placement->value);
            previous.tokens -= request.placement_tokens;
            --previous.requests;
        }
        request.placement        = placement;
        request.placement_tokens = tokens;
        if (placement) {
            auto& load = placement_loads_.at(placement->value);
            if (tokens > UINT64_MAX - load.tokens)
                throw std::overflow_error("placement token load overflow");
            load.tokens += tokens;
            ++load.requests;
        }
    }

    static void ensure_base_plan(Session& session, const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            request->base_plan.emplace(
                session.plan_request(std::move(request->prompt), request->options.execution));
            const auto& summary = request->base_plan->summary();
            request->budget.emplace(summary.effective_output_tokens,
                                    summary.effective_limit_reason);
            request->generated.reserve(summary.effective_output_tokens);
        }
    }

    static void finish_source_wait(const std::shared_ptr<Request>& request,
                                   Clock::time_point now) noexcept {
        if (!request->source_wait_started) { return; }
        request->admission.source_wait_seconds +=
            static_cast<double>(HostExposureTracker::elapsed_ns(*request->source_wait_started, now)) *
            1.0e-9;
        request->source_wait_started.reset();
    }

    void retain_admission_source(Session& session, const std::shared_ptr<Request>& request,
                                 const typename ResourceManagement::SourceChoice& choice,
                                 bool restoring) {
        resources_.retain_source(session, request->id, choice);
        if (!restoring && choice.source.reused_tokens && !request->source_wait_started) {
            request->source_wait_started = Clock::now();
        } else if (!restoring && !choice.source.reused_tokens) {
            finish_source_wait(request, Clock::now());
        }
    }

    [[nodiscard]] static ExecutionUnit execution_unit(const Request& request) {
        return {*request.sequence,
                request.is_control_ready()  ? UnitKind::Control
                : request.is_decode_ready() ? UnitKind::Decode
                : request.is_replaying()    ? UnitKind::Replay
                                            : UnitKind::Prefill,
                request.is_control_ready()
                    ? static_cast<std::uint32_t>(request.output.pending_control_tokens().size())
                : request.is_decode_ready() ? 1U
                                            : 0U};
    }

    [[nodiscard]] static bool resident_runnable(const Session& session,
                                                std::span<const std::shared_ptr<Request>> slots,
                                                std::uint32_t lane) {
        const auto& request = slots[lane];
        return request && request->sequence && request->residency && !request->capture_pending &&
               !request->execution_in_flight &&
               !request->cancelled.load(std::memory_order_acquire) &&
               !session.context_blocks(*request->sequence) &&
               !session.execution_pending(*request->sequence) &&
               (request->is_control_ready() || request->is_decode_ready() ||
                request->is_prefilling() || request->is_replaying());
    }

    [[nodiscard]] bool unit_runnable(const Session& session,
                                     std::span<const std::shared_ptr<Request>> slots,
                                     std::uint32_t lane) const {
        const auto& permit = reserved_units_[lane];
        if (!permit || !resident_runnable(session, slots, lane)) return false;
        const auto& request = slots[lane];
        const auto current  = execution_unit(*request);
        return permit->residency == *request->residency &&
               permit->unit.sequence == current.sequence && permit->unit.kind == current.kind &&
               (current.kind == UnitKind::Prefill || permit->unit.tokens == current.tokens);
    }

    template <class Host>
    void reserve_active_capture(Host& host, const std::shared_ptr<Request>& request,
                                EngineRequestState next) {
        auto& session               = host.session();
        request->model_state        = next;
        request->capture_pending    = true;
        request->post_capture_state = next;
        if (session.has_context_operation() || session.execution_pending(*request->sequence)) {
            return;
        }
        if (host.scheduler().progress_owner()) {
            session.skip_capture(*request->sequence);
            request->capture_pending = false;
            capture_decisions_[request->lane->value].reset();
            return;
        }
        if (!prepare_semantic_capture(host, request)) return;
        const auto started = session.start_capture(*request->sequence);
        if (started == ContextStart::Deferred) return;
        auto& decision = capture_decisions_[request->lane->value];
        if (started == ContextStart::Stale) {
            decision.reset();
            request->capture_pending = false;
            return;
        }
        if (decision && decision->pending)
            resources_.accept_action(decision->reclaim, *decision->pending);
        decision.reset();
        context_owner_ = request;
    }

    template <class Host>
    bool prepare_semantic_capture(Host& host, const std::shared_ptr<Request>& request,
                                  bool allow_reclaim = true) {
        auto& session  = host.session();
        auto& decision = capture_decisions_[request->lane->value];
        if (decision && decision->sequence != *request->sequence) { decision.reset(); }
        while (const auto capture = session.prepare_capture(*request->sequence)) {
            if (host.scheduler().progress_owner()) {
                session.skip_capture(*request->sequence);
                decision.reset();
                continue;
            }
            const auto cost = session.capture_cost(*request->sequence, capture->frontier);
            if (session.capture_is_shared(*request->sequence) &&
                resources_.retain_shared_checkpoint(session, *request->base_plan, capture->frontier,
                                                    session.placement(*request->sequence),
                                                    capture->evidence, &cost)) {
                session.skip_capture(*request->sequence, CaptureSkip::Retained);
                decision.reset();
                continue;
            }
            if (const auto source = resources_.capture_source(
                    session, *request->base_plan, capture->frontier,
                    session.placement(*request->sequence), &cost)) {
                const auto shared = session.share_capture(*request->sequence, *source);
                if (!shared.empty()) {
                    for (const auto checkpoint : shared)
                        resources_.publish(session, request->continuation_owner, checkpoint);
                    decision.reset();
                    host.request_admission_check();
                    continue;
                }
            }
            // Native zero-copy capture with available storage needs no catalog evaluation.
            if (capture->reserved && !decision && !resources_.action_cost(cost.work)) return true;
            if (!capture->reserved && !allow_reclaim) {
                // A piggyback capture can use an in-place reservation without starting
                // maintenance or transfers to acquire one.
                session.skip_capture(*request->sequence);
                decision.reset();
                continue;
            }
            const auto admission = resources_.capture_admission(
                session, request->continuation_owner, *request->base_plan, capture->frontier,
                session.capture_is_input(*request->sequence) ? CheckpointRole::InputReplay
                                                             : CheckpointRole::SharedPrefix,
                session.placement(*request->sequence), &cost);
            if (!decision || decision->frontier != capture->frontier) {
                decision.emplace(CaptureDecision{*request->sequence,
                                                 capture->frontier,
                                                 resources_.begin_reclaim(session, admission),
                                                 {}});
            }
            decision->reclaim.admission = admission;
            if (capture->reserved) {
                decision->pending = resources_.quote_capture(session, cost, decision->reclaim);
                if (decision->pending) return true;
                session.skip_capture(*request->sequence);
                decision.reset();
                continue;
            }
            if (session.has_context_operation()) return false;
            if (!capture->host.empty()) {
                const auto host_cost =
                    session.capture_cost(*request->sequence, capture->frontier, CaptureStorage::Host);
                decision->reclaim.admission->target         = host_cost.retained;
                decision->reclaim.admission->pending_action = resources_.action_cost(host_cost.work);
                if (resources_.quote_capture(session, host_cost, decision->reclaim)) {
                    if (!session.can_place_host(capture->host))
                        (void)session.release_redundant_host({}, request->sequence);
                    if (const auto victims = resources_.host_victims(
                            session, capture->host, std::nullopt, {}, {},
                            decision->reclaim.admission, &decision->reclaim);
                        victims &&
                        resources_.quote_capture(session, host_cost, decision->reclaim, *victims)) {
                        auto quote =
                            resources_.quote_release(session, *victims, decision->reclaim);
                        const auto retry = session.prepare_capture(*request->sequence, *victims,
                                                                   CaptureStorage::Host);
                        if (retry && !retry->retired_points.empty()) {
                            resources_.adopt_release(session, retry->retired_points,
                                                     decision->reclaim, std::move(quote));
                            host.request_admission_check();
                        }
                        if (retry && retry->reserved) continue;
                    }
                }
                decision->reclaim.admission = admission;
                const auto preserved =
                    resources_.preserve_capture(session, capture->assessment, decision->reclaim);
                if (preserved == ReclaimProgress::Transferring ||
                    preserved == ReclaimProgress::Deferred)
                    return false;
                if (preserved == ReclaimProgress::Changed || preserved == ReclaimProgress::Retry)
                    continue;
            }
            if (capture->assessment.requires_maintenance()) {
                const auto progress =
                    resources_.maintain(session, capture->assessment, decision->reclaim);
                if (progress == ReclaimProgress::Transferring ||
                    progress == ReclaimProgress::Deferred)
                    return false;
                if (progress == ReclaimProgress::Changed || progress == ReclaimProgress::Retry)
                    continue;
            }
            if (capture->assessment.waiting()) return false;
            if (const auto victims =
                    resources_.capture_victims(session, capture->assessment, decision->reclaim);
                victims && resources_.quote_capture(session, cost, decision->reclaim, *victims)) {
                auto quote = resources_.quote_release(session, *victims, decision->reclaim);
                const auto retry =
                    session.prepare_capture(*request->sequence, *victims, CaptureStorage::Device);
                if (retry && !retry->retired_points.empty()) {
                    resources_.adopt_release(session, retry->retired_points, decision->reclaim,
                                             std::move(quote));
                    host.request_admission_check();
                }
                if (retry && retry->reserved) continue;
            }
            session.skip_capture(*request->sequence);
            decision.reset();
        }
        decision.reset();
        return true;
    }

    template <class Host>
    void resolve_context_progress(Host& host, typename ModelContract::ContextProgress&& progress,
                                  HostPhaseMeasurement& boundary) {
        if (!progress.complete) {
            throw std::logic_error("Session emitted an incomplete context result");
        }
        auto& session    = host.session();
        const auto owner = materializing_ ? materializing_->request : context_owner_;
        host.record_context_work(progress, owner);
        if (progress.kind == decltype(progress.kind)::Maintenance) {
            host.request_admission_check();
            return;
        }
        if (owner && progress.kind == decltype(progress.kind)::Pause) {
            owner->speculative_stats = std::move(progress.request_speculative);
        }
        if (materializing_) {
            const auto request  = materializing_->request;
            const auto& control = *materializing_;
            if (!progress.published) {
                materializing_.reset();
                host.retain_and_complete_cancelled(request);
                host.request_admission_check();
                return;
            }
            auto carried = progress.private_points;
            if (control.resumed) {
                for (const auto point : resources_.points(request->continuation_owner)) {
                    if (session.valid_checkpoint(point) &&
                        std::find(carried.begin(), carried.end(), point) == carried.end()) {
                        carried.push_back(point);
                    }
                }
            }
            request->continuation_owner = resources_.adopt(
                session, control.source, *request->base_plan, request->publication_order,
                control.resumed, carried, progress.retired_checkpoints);
            resources_.release_source(session, request->id);
            request->lane      = control.destination;
            request->sequence  = progress.sequence;
            request->residency = progress.residency;
            if (!request->residency || request->residency->lane != control.destination) {
                throw std::logic_error("binding completed without the expected residency");
            }
            if (!request->sequence) {
                throw std::logic_error("binding completed without a native sequence");
            }
            set_placement_load(*request, session.placement(*request->sequence),
                               std::max(request->placement_tokens,
                                        session.load_tokens(*request->sequence)));
            request->model_state = progress.recovery.route == GenerationRecoveryRoute::Replay
                                       ? EngineRequestState::Replay
                                   : control.resumed ? request->resume_phase
                                                     : EngineRequestState::Prefill;
            if (control.resumed) {
                request->recovery = progress.recovery;
                if (progress.recovery.route == GenerationRecoveryRoute::Snapshot) {
                    ++host.cumulative_stats().snapshot_restores;
                    ++request->snapshot_restores;
                } else if (progress.recovery.route == GenerationRecoveryRoute::Direct) {
                    ++host.cumulative_stats().direct_restores;
                    ++request->direct_restores;
                }
                request->suspended.reset();
                request->recovery_pending = session.recovery_pending(*request->sequence);
                if (request->paused_at) {
                    request->paused_ns +=
                        HostExposureTracker::elapsed_ns(*request->paused_at, Clock::now());
                }
                request->paused_at.reset();
                host.observe_scheduling(request, GenerationSchedulingTransition::Restored);
            } else {
                request->initial_binding_ns =
                    HostExposureTracker::elapsed_ns(*request->admitted_at, Clock::now());
                if (control.summary.reused_prompt_tokens) {
                    ++host.cumulative_stats().checkpoint_selections;
                } else {
                    ++host.cumulative_stats().root_selections;
                }
                host.cumulative_stats().reused_prompt_tokens +=
                    control.summary.reused_prompt_tokens;
                host.cumulative_stats().prompt_tokens += control.summary.prompt_tokens;
                host.cumulative_stats().last_selected_frontier_tokens =
                    control.summary.reused_prompt_tokens;
            }
            host.exposure().finish_phase(boundary, EngineHostPhase::Boundary);
            host.set_resident(control.destination.value, request);
            materializing_.reset();
            boundary = host.exposure().begin_phase();
        } else if (context_owner_) {
            const auto request = context_owner_;
            if (request->model_state == EngineRequestState::Pausing) {
                const auto lane = request->lane->value;
                if (!progress.published) {
                    host.exposure().finish_phase(boundary, EngineHostPhase::Boundary);
                    context_owner_.reset();
                    host.complete_cancelled(request);
                    boundary = host.exposure().begin_phase();
                    return;
                }
                set_placement_load(*request, {}, 0);
                request->suspended   = std::move(progress.paused);
                request->model_state = EngineRequestState::Paused;
                host.observe_scheduling(request, GenerationSchedulingTransition::Paused);
                paused_.push_back(request);
                std::sort(paused_.begin(), paused_.end(),
                          [](const auto& a, const auto& b) { return a->id < b->id; });
                host.notify_restore_waiting(static_cast<std::uint32_t>(paused_.size()));
                host.notify_paused_freed(request->id);
                host.exposure().finish_phase(boundary, EngineHostPhase::Boundary);
                host.set_resident(lane, {});
                request->lane.reset();
                request->residency.reset();
                request->sequence.reset();
                host.request_admission_check();
                boundary = host.exposure().begin_phase();
            } else {
                if (progress.published) {
                    ++host.cumulative_stats().active_captures_completed;
                } else {
                    ++host.cumulative_stats().active_captures_aborted;
                }
                request->capture_pending = false;
                request->model_state     = request->post_capture_state;
                for (const auto point : progress.captured_checkpoints) {
                    resources_.publish(session, request->continuation_owner, point);
                }
            }
            context_owner_.reset();
        }
        host.request_admission_check();
    }

    template <class Host>
    ReclaimProgress reclaim(Host& host, const ContextAssessment& assessment, bool allow_pause,
                            std::span<const Checkpoint> excluded               = {},
                            typename ResourceManagement::ReclaimCursor* cursor = nullptr) {
        auto& session = host.session();
        if (assessment.ready()) return ReclaimProgress::Retry;
        if (assessment.waiting()) return ReclaimProgress::Deferred;
        if (assessment.impossible()) return ReclaimProgress::Blocked;
        if (session.reclaim_capture_reservation(assessment)) {
            host.request_admission_check();
            return ReclaimProgress::Changed;
        }
        const auto progress = cursor ? resources_.reclaim(session, assessment, excluded, *cursor)
                                     : resources_.reclaim(session, assessment, excluded);
        if (progress != ReclaimProgress::Blocked) {
            if (progress == ReclaimProgress::Changed) { host.request_admission_check(); }
            return progress;
        }
        if (cursor && cursor->rights.purpose != ReclaimPurpose::Execution)
            return ReclaimProgress::Blocked;
        std::vector<Checkpoint> paused_sources;
        for (auto it = paused_.rbegin(); it != paused_.rend(); ++it) {
            const auto& request = **it;
            if (!request.suspended || !request.suspended->has_snapshot()) { continue; }
            const auto handle = *request.suspended->snapshot_handle();
            if (std::find(excluded.begin(), excluded.end(), handle) == excluded.end()) {
                paused_sources.push_back(handle);
            }
        }
        const auto releases = session.plan_releases(paused_sources, excluded, assessment.demand);
        for (const auto& release : releases.releases) {
            if (session.useful_release_bytes(release.released, assessment) == 0 &&
                !session.releases_metadata(release.released, assessment)) {
                continue;
            }
            bool changed = false;
            for (const auto handle : release.sources) {
                const auto owner =
                    std::find_if(paused_.begin(), paused_.end(), [&](const auto& request) {
                        return request->suspended &&
                               request->suspended->snapshot_handle() == handle;
                    });
                if (owner == paused_.end()) continue;
                const auto quote =
                    cursor ? std::optional{resources_.quote_release(session, {&handle, 1}, *cursor)}
                           : std::nullopt;
                if (!session.revoke_snapshot(*(*owner)->suspended)) continue;
                if (quote) resources_.adopt_release(session, {&handle, 1}, *cursor, *quote);
                (*owner)->recovery.reset();
                host.observe_scheduling(*owner, GenerationSchedulingTransition::SnapshotRevoked);
                changed = true;
            }
            if (changed) {
                host.request_admission_check();
                return ReclaimProgress::Changed;
            }
        }
        if (allow_pause && pause_reclaim_victim(host, assessment, cursor))
            return session.has_context_operation() ? ReclaimProgress::Transferring
                                                   : ReclaimProgress::Changed;
        return ReclaimProgress::Blocked;
    }

    template <class Host>
    bool pause_reclaim_victim(Host& host, const ContextAssessment& pressure,
                              typename ResourceManagement::ReclaimCursor* cursor = nullptr) {
        for (const auto victim : host.scheduler().preemption_candidates(host.slots()))
            if (pause_resident(host, victim, PauseGoal::ReleaseCapacity, &pressure, cursor))
                return true;
        return false;
    }

    template <class Host>
    bool pause_resident(Host& host, std::uint32_t lane, PauseGoal goal = PauseGoal::YieldLane,
                        const ContextAssessment* pressure                  = nullptr,
                        typename ResourceManagement::ReclaimCursor* parent = nullptr) {
        auto& session = host.session();
        if (session.has_context_operation()) { return false; }
        auto request = host.slots()[lane];
        if (!request || !request->sequence || session.execution_pending(*request->sequence))
            return false;
        std::optional<PauseAction> selected;
        std::optional<typename ResourceManagement::ReclaimCursor> local_reclaim;
        auto* active_reclaim = parent;
        std::optional<typename ResourceManagement::ReclaimActionQuote> accepted;
        std::vector<PauseAction> unavailable;
        const auto sources = resources_.pause_sources(session);
        for (;;) {
            auto options = session.pause_options(*request->sequence);
            if (std::any_of(options.begin(), options.end(),
                            [&](const auto& option) {
                                return option.host_write &&
                                       !session.can_place_host(*option.host_write);
                            }) &&
                session.release_redundant_host({}, request->sequence))
                options = session.pause_options(*request->sequence);

            struct Candidate {
                std::size_t index;
                std::vector<Checkpoint> victims;
                std::uint64_t cost;
            };

            std::optional<Candidate> best;
            for (std::size_t i = 0; i < options.size(); ++i) {
                const auto& option = options[i];
                if (std::find(unavailable.begin(), unavailable.end(), option.action) !=
                    unavailable.end())
                    continue;
                if (goal == PauseGoal::RelocateOnly && option.action.kind != PauseKind::Relocate)
                    continue;
                if (pressure &&
                    !(goal == PauseGoal::RelocateOnly &&
                      option.action.kind == PauseKind::Relocate) &&
                    !session.pause_contributes(*request->sequence, option, *pressure))
                    continue;
                std::vector<Checkpoint> victims;
                if (!session.assess(option.demand).feasible()) {
                    if (!active_reclaim) {
                        local_reclaim.emplace(resources_.begin_reclaim(
                            session, std::nullopt,
                            ReclaimRights{ReclaimPurpose::Execution, request->id}));
                        active_reclaim = &*local_reclaim;
                    }
                    std::vector<Checkpoint> later;
                    if (option.host_write)
                        for (auto it = paused_.rbegin(); it != paused_.rend(); ++it)
                            if ((*it)->id > request->id && (*it)->suspended &&
                                (*it)->suspended->has_snapshot())
                                later.push_back(*(*it)->suspended->snapshot_handle());
                    auto candidate = resources_.pause_victims(
                        session, option.demand, *active_reclaim, option.sources, later);
                    if (!candidate) continue;
                    victims = std::move(*candidate);
                }
                const auto quote =
                    session.pause_cost(*request->sequence, option, sources, victims);
                const auto cost =
                    resources_.pause_cost(session, quote, option, victims, active_reclaim);
                if (!best || cost < best->cost) best = Candidate{i, std::move(victims), cost};
            }
            if (!best) return false;
            const auto& option  = options[best->index];
            const auto& victims = best->victims;
            const auto native_quote =
                session.pause_cost(*request->sequence, option, sources, victims);
            const auto receipt =
                active_reclaim ? std::optional{resources_.quote_pause_action(
                                     session, native_quote, option, victims, *active_reclaim)}
                               : std::nullopt;
            if (!session.prepare_pause(*request->sequence, option.action, victims)) {
                unavailable.push_back(option.action);
                continue;
            }
            for (auto handle : victims) {
                if (resources_.erase(session, handle, active_reclaim->rights)) continue;
                const auto owner =
                    std::find_if(paused_.begin(), paused_.end(), [&](const auto& other) {
                        return other->suspended && other->suspended->snapshot_handle() == handle;
                    });
                if (owner == paused_.end() || !session.revoke_snapshot(*(*owner)->suspended))
                    throw std::logic_error("pause victim changed after preflight");
                (*owner)->recovery.reset();
                host.observe_scheduling(*owner, GenerationSchedulingTransition::SnapshotRevoked);
            }
            accepted = receipt;
            selected = option.action;
            break;
        }
        ExecutionCallScope call(host.exposure());
        const auto pause_started = Clock::now();
        if (!session.start_pause(*request->sequence, *selected))
            throw std::logic_error("prepared pause did not start");
        if (accepted) resources_.accept_pause(session, *active_reclaim, *accepted);
        call.finish();
        if (!request->is_replaying()) { request->resume_phase = request->model_state; }
        request->model_state = EngineRequestState::Pausing;
        request->paused_at   = pause_started;
        ++request->preemption_count;
        ++host.cumulative_stats().preemptions;
        request->recovery.reset();
        host.observe_scheduling(request, GenerationSchedulingTransition::PauseStarted,
                                pause_started);
        context_owner_ = request;
        capture_decisions_[lane].reset();
        execution_decisions_[lane].reset();
        return true;
    }

    void order_binding_sources(Session& session, const std::shared_ptr<Request>& request,
                               LaneId lane,
                               std::vector<typename ResourceManagement::SourceChoice>& sources) {
        const auto placements = session.placements(*request->base_plan);
        if (placements.size() <= 1) { return; }
        std::vector<PlacementLoad> loads;
        std::vector<PlacementCandidate> targets;
        for (const auto placement : placements)
            placement_loads_.try_emplace(placement.value, PlacementLoad{placement});
        for (const auto& [id, load] : placement_loads_) loads.push_back(load);
        for (const auto placement : placements) targets.push_back({placement});
        const auto* resume = request->suspended ? &*request->suspended : nullptr;
        const auto kind = request->resume_phase == EngineRequestState::Prefill      ? UnitKind::Prefill
                          : request->resume_phase == EngineRequestState::ControlReady ? UnitKind::Control
                                                                                      : UnitKind::Decode;
        const auto tokens =
            kind == UnitKind::Prefill ? 0U
            : kind == UnitKind::Control
                ? static_cast<std::uint32_t>(request->output.pending_control_tokens().size())
                : 1U;
        std::vector<typename ResourceManagement::SourceChoice> waiting;
        std::erase_if(sources, [&](const auto& choice) {
            auto assessment = session.assess_binding(*request->base_plan, lane, choice.source,
                                                     resume, kind, tokens);
            if (!assessment.source_valid) { return true; }
            if (!assessment.capacity_possible) {
                auto transferable = choice;
                const ReclaimRights rights{
                    resume ? ReclaimPurpose::Execution : ReclaimPurpose::FreshAdmission,
                    request->id};
                if (resources_.prepare_source(session, *request->base_plan, transferable,
                                              request->id, rights, resume)) {
                    assessment = session.assess_binding(
                        *request->base_plan, lane, transferable.source, resume, kind, tokens);
                }
            }
            if (!assessment.source_valid || !assessment.capacity_possible) { return true; }
            if (assessment.assessment.waiting()) {
                waiting.push_back(choice);
                return true;
            }
            auto target = std::find_if(targets.begin(), targets.end(), [&](const auto& t) {
                return t.placement == choice.source.placement;
            });
            if (target == targets.end()) {
                throw std::logic_error("binding candidate placement is absent from the model plan");
            }
            target->feasible = true;
            if (choice.source.local_device) {
                target->local_prefix_tokens =
                    std::max<std::uint64_t>(target->local_prefix_tokens,
                                            choice.source.reused_tokens);
            }
            return false;
        });
        const auto weight  = std::max<std::uint64_t>(request->base_plan->summary().prompt_tokens,
                                                     resume ? resume->frontier() : 0);
        const auto ordered = order_placements(loads, targets, weight, next_placement_tie_);
        std::vector<typename ResourceManagement::SourceChoice> result;
        result.reserve(sources.size() + waiting.size());
        for (const auto index : ordered) {
            for (auto& source : sources) {
                if (source.source.placement == targets[index].placement) {
                    result.push_back(std::move(source));
                }
            }
        }
        result.insert(result.end(), std::make_move_iterator(waiting.begin()),
                      std::make_move_iterator(waiting.end()));
        sources = std::move(result);
    }

    template <class Host>
    bool try_admit_one(Host& host, bool restoring) {
        auto& session = host.session();
        if (session.has_context_operation()) { return false; }
        const auto lane      = free_lane(host.slots());
        const auto owner     = host.scheduler().progress_owner();
        const auto suspended = restoring
                                   ? std::find_if(paused_.begin(), paused_.end(),
                                                  [&](const auto& r) { return r->id == owner; })
                                   : paused_.end();
        if (restoring && suspended == paused_.end()) return false;
        if (!lane && restoring) {
            const auto victims = host.scheduler().preemption_candidates(host.slots());
            if (!victims.empty()) return pause_resident(host, victims.front());
            return false;
        }
        if (admission_decision_ && (admission_decision_->restoring != restoring ||
                                    (restoring && *suspended != admission_decision_->request))) {
            admission_decision_.reset();
        }
        std::vector<std::shared_ptr<Request>> candidates;
        if (admission_decision_) {
            candidates.push_back(admission_decision_->request);
        } else if (restoring) {
            candidates.push_back(*suspended);
        } else {
            candidates = host.fresh_admission_candidates();
        }
        for (const auto& request : candidates) {
            const ReclaimRights rights{
                restoring ? ReclaimPurpose::Execution : ReclaimPurpose::FreshAdmission,
                request->id};
            if (!admission_decision_) {
                if (!restoring) {
                    host.scheduler().admission_candidate_checked(request->id);
                    if (request->admission_generation == admission_generation_) { continue; }
                    request->admission_generation = admission_generation_;
                }
                try {
                    ensure_base_plan(session, request);
                } catch (const RequestError&) {
                    if (restoring) throw;
                    host.fail_pending_request(request, std::current_exception());
                    return true;
                }
                const auto retained = resources_.retained_source(request->id);
                const auto revoked  = resources_.source_revocations(request->id);
                if (!restoring && revoked > request->admission.revoked_checkpoints) {
                    request->admission.revoked_checkpoints = revoked;
                    if (!retained) {
                        request->admission.fallback_reason =
                            AdmissionFallbackReason::SourceRevoked;
                    }
                }
                auto sources = resources_.candidates(
                    session, *request->base_plan,
                    restoring ? request->suspended->frontier() : UINT32_MAX,
                    restoring && request->continuation_owner
                        ? std::optional(request->continuation_owner)
                        : std::nullopt,
                    request->id, request->publication_order,
                    restoring ? &*request->suspended : nullptr);
                if (lane) { order_binding_sources(session, request, LaneId{*lane}, sources); }
                if (!restoring && !sources.empty()) {
                    const auto preferred = sources.front().source.reused_tokens;
                    if (!request->admission_observed) {
                        request->admission.preferred_reused_tokens = preferred;
                        request->admission_observed                = true;
                    } else if (retained && preferred < retained->source.reused_tokens) {
                        request->admission.fallback_reason = AdmissionFallbackReason::CostChanged;
                    }
                }
                admission_decision_.emplace(
                    AdmissionDecision{request, restoring, std::move(sources)});
            }
            auto& decision = *admission_decision_;
            ContextAssessment assessment;
            bool deferred = false;
            std::optional<typename ResourceManagement::SourceChoice> waiting_choice;
            while (decision.current < decision.sources.size()) {
                auto& choice = decision.sources[decision.current];
                if (!resources_.prepare_source(session, *request->base_plan, choice, request->id,
                                               std::nullopt,
                                               restoring ? &*request->suspended : nullptr)) {
                    if (!restoring) {
                        request->admission.fallback_reason =
                            resources_.source_revocations(request->id) &&
                                    !resources_.retained_source(request->id)
                                ? AdmissionFallbackReason::SourceRevoked
                                : AdmissionFallbackReason::SourceInvalid;
                    }
                    ++decision.current;
                    continue;
                }
                if (!lane) {
                    retain_admission_source(session, request, choice, restoring);
                    deferred = true;
                    break;
                }
                if (resources_.has_source_record(request->id)) {
                    retain_admission_source(session, request, choice, restoring);
                }
                auto binding_started = Clock::now();
                const auto bind      = [&](const auto& source) {
                    return session.start_binding(
                        *request->base_plan, LaneId{*lane}, source,
                        restoring ? &*request->suspended : nullptr,
                        request->resume_phase == EngineRequestState::Prefill ? UnitKind::Prefill
                             : request->resume_phase == EngineRequestState::ControlReady
                                 ? UnitKind::Control
                                 : UnitKind::Decode,
                        request->resume_phase == EngineRequestState::Prefill ? 0U
                             : request->resume_phase == EngineRequestState::ControlReady
                                 ? static_cast<std::uint32_t>(
                                       request->output.pending_control_tokens().size())
                                 : 1U);
                };
                auto reservation = bind(choice.source);
                if (!reservation && !reservation.source_valid) {
                    if (!restoring) {
                        request->admission.fallback_reason =
                            resources_.source_revocations(request->id) &&
                                    !resources_.retained_source(request->id)
                                ? AdmissionFallbackReason::SourceRevoked
                                : AdmissionFallbackReason::SourceInvalid;
                    }
                    ++decision.current;
                    continue;
                }
                if (!reservation) {
                    assessment = reservation.assessment;
                    retain_admission_source(session, request, choice, restoring);
                    const auto protected_source = choice.source.checkpoint;
                    const auto excluded =
                        protected_source ? std::span<const Checkpoint>(&*protected_source, 1)
                                         : std::span<const Checkpoint>{};
                    if (!decision.reclaim)
                        decision.reclaim.emplace(
                            resources_.begin_reclaim(session, std::nullopt, rights));
                    const auto reclaimed =
                        reclaim(host, assessment, restoring, excluded, &*decision.reclaim);
                    if (reclaimed == ReclaimProgress::Transferring) return true;
                    if (reclaimed == ReclaimProgress::Deferred) {
                        if (!waiting_choice) { waiting_choice = choice; }
                        deferred = true;
                        ++decision.current;
                        continue;
                    }
                    if (reclaimed == ReclaimProgress::Changed ||
                        reclaimed == ReclaimProgress::Retry)
                        continue;
                    {
                        auto transferable = choice;
                        if (resources_.prepare_source(session, *request->base_plan, transferable,
                                                      request->id, rights,
                                                      restoring ? &*request->suspended : nullptr) &&
                            (transferable.source.consume_source != choice.source.consume_source ||
                             transferable.source.retired_points != choice.source.retired_points)) {
                            const auto transfer_started = Clock::now();
                            auto attempt                = bind(transferable.source);
                            if (attempt.source_valid) {
                                reservation.capacity_possible |= attempt.capacity_possible;
                            }
                            if (attempt) {
                                binding_started = transfer_started;
                                reservation     = std::move(attempt);
                                choice          = std::move(transferable);
                            }
                        }
                    }
                    if (!reservation) {
                        if (reservation.capacity_possible &&
                            (!resident_empty(host.slots()) || (!restoring && !paused_.empty()))) {
                            if (!waiting_choice) { waiting_choice = choice; }
                            deferred = true;
                            ++decision.current;
                            continue;
                        }
                        if (!restoring) {
                            request->admission.fallback_reason =
                                reservation.capacity_possible
                                    ? AdmissionFallbackReason::IsolatedCapacity
                                    : AdmissionFallbackReason::CapacityLimit;
                        }
                        ++decision.current;
                        continue;
                    }
                }
                set_placement_load(
                    *request, choice.source.placement,
                    std::max<std::uint64_t>(request->base_plan->summary().prompt_tokens,
                                            restoring ? request->suspended->frontier() : 0));
                next_placement_tie_.value = choice.source.placement.value + 1;
                resources_.binding_started(request->id, reservation.retired_points,
                                           reservation.consumed_source);
                const auto& source = choice.source;
                const BeginSummary begin{.prompt_tokens = request->base_plan->summary().prompt_tokens,
                                         .reused_prompt_tokens = source.reused_tokens,
                                         .prefix_reuse_path    = source.reused_tokens
                                                                     ? PrefixReusePath::Checkpoint
                                                                     : PrefixReusePath::Root};
                if (restoring) {
                    std::erase(paused_, request);
                    host.notify_restore_waiting(static_cast<std::uint32_t>(paused_.size()));
                    host.observe_scheduling(request, GenerationSchedulingTransition::RestoreStarted,
                                            binding_started);
                } else {
                    host.on_fresh_admitted(request);
                }
                request->model_state = EngineRequestState::Materializing;
                materializing_.emplace(
                    MaterializingRequest{request, LaneId{*lane}, begin, restoring, choice});
                admission_decision_.reset();
                if (!restoring) {
                    finish_source_wait(request, binding_started);
                    request->admission.revoked_checkpoints =
                        resources_.source_revocations(request->id);
                    request->admitted_at = binding_started;
                    request->host_timing.queue_wait_ns =
                        HostExposureTracker::elapsed_ns(request->submitted, *request->admitted_at);
                    request->queue_wait_recorded = true;
                    host.publish_generation_start(request, begin);
                }
                return true;
            }
            if (waiting_choice &&
                resources_.prepare_source(session, *request->base_plan, *waiting_choice,
                                          request->id, std::nullopt,
                                          restoring ? &*request->suspended : nullptr)) {
                retain_admission_source(session, request, *waiting_choice, restoring);
            }
            admission_decision_.reset();
            if (deferred) {
                if (restoring) { return false; }
                continue;
            }
            if (host.admission_check_pending()) { return true; }
            if (resident_empty(host.slots())) {
                throw std::logic_error("isolated request cannot reserve its first legal unit after "
                                       "context reclamation");
            }
            if (restoring) { return false; }
        }
        return false;
    }

    template <class Host>
    ResidentReservation reserve_resident_unit(Host& host, std::uint32_t lane, ExecutionUnit unit,
                                              bool allow_reclaim = true) {
        auto& session = host.session();
        if (!resident_runnable(session, host.slots(), lane))
            return ResidentReservation::Unavailable;
        const auto& request = host.slots()[lane];
        auto& permit        = reserved_units_[lane];
        if ((unit.kind == UnitKind::Prefill || unit.kind == UnitKind::Replay) &&
            unit_runnable(session, host.slots(), lane) && permit->unit.tokens >= unit.tokens)
            return ResidentReservation::Ready;
        if (!allow_reclaim) {
            if (!session.reserve_units({&unit, 1})) return ResidentReservation::Unavailable;
            permit = UnitPermit{unit, *request->residency};
            execution_decisions_[lane].reset();
            return ResidentReservation::Ready;
        }
        auto& decision = execution_decisions_[lane];
        if (decision && (decision->unit.sequence != unit.sequence ||
                         decision->unit.kind != unit.kind || decision->unit.tokens != unit.tokens))
            decision.reset();
        for (;;) {
            const auto result = session.reserve_units({&unit, 1});
            if (result) {
                reserved_units_[lane] = UnitPermit{unit, *request->residency};
                decision.reset();
                return ResidentReservation::Ready;
            }
            if (result.status == UnitReservationStatus::ExecutionUnavailable ||
                session.has_context_operation())
                return ResidentReservation::Unavailable;
            if (host.scheduler().progress_owner() &&
                host.scheduler().progress_owner() != request->id) {
                host.scheduler().require_progress(request->id);
                return ResidentReservation::Unavailable;
            }
            if (!decision)
                decision.emplace(ExecutionDecision{
                    unit, resources_.begin_reclaim(
                              session, std::nullopt,
                              ReclaimRights{ReclaimPurpose::Execution, request->id})});
            const auto reclaimed =
                reclaim(host, result.assessment, false, {}, &decision->reclaim);
            if (reclaimed == ReclaimProgress::Transferring ||
                reclaimed == ReclaimProgress::Deferred)
                return ResidentReservation::Pending;
            if (reclaimed == ReclaimProgress::Changed || reclaimed == ReclaimProgress::Retry)
                continue;
            if (request->recovery_pending)
                throw std::logic_error("protected recovery exceeded its Native reservation");
            host.scheduler().require_progress(request->id);
            if (pause_resident(host, lane, PauseGoal::RelocateOnly, &result.assessment,
                               &decision->reclaim) ||
                pause_reclaim_victim(host, result.assessment, &decision->reclaim))
                return ResidentReservation::Pending;
            throw std::logic_error("progress owner cannot obtain its legal unit");
        }
    }

    void build_prefill_membership(Session& session, std::span<const std::shared_ptr<Request>> slots,
                                  Scheduling& scheduler, const PrefillBudgetPolicy& policy,
                                  std::optional<SequenceHandle> primary    = {},
                                  std::optional<std::uint32_t> primary_cap = {},
                                  const std::vector<std::uint64_t>* filter = nullptr) {
        scheduler.build_prefill_membership(
            slots, policy, primary ? primary : session.prefill_continuation(),
            [&](std::uint32_t lane) {
                if (prefill_excluded_[lane] || !resident_runnable(session, slots, lane))
                    return false;
                if (!filter) return true;
                const auto id = slots[lane]->id;
                return std::find(filter->begin(), filter->end(), id) != filter->end();
            },
            [&](SequenceHandle sequence) {
                auto info = session.prefill_candidate(sequence);
                if (sequence == primary && primary_cap)
                    info.unit_max_tokens = std::min(info.unit_max_tokens, *primary_cap);
                return info;
            },
            prefill_membership_);
    }

    void release_unused_prefill_units(Session& session,
                                      std::span<const std::shared_ptr<Request>> slots,
                                      std::optional<std::uint32_t> primary = {}) {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            auto& permit = reserved_units_[lane];
            if (!permit ||
                (permit->unit.kind != UnitKind::Prefill && permit->unit.kind != UnitKind::Replay))
                continue;
            const auto& request = slots[lane];
            if (!request || request->sequence != permit->unit.sequence ||
                request->residency != permit->residency) {
                permit.reset();
            } else if (lane != primary && !request->execution_in_flight &&
                       !session.context_blocks(*request->sequence) &&
                       !session.execution_pending(*request->sequence)) {
                session.release_units({&*request->sequence, 1});
                permit.reset();
            }
        }
    }

    template <class Host>
    void reserve_resident_units(Host& host) {
        auto& session    = host.session();
        auto& scheduler  = host.scheduler();
        const auto slots = host.slots();
        const auto owner = scheduler.progress_owner();
        std::optional<std::uint32_t> priority;
        auto& candidates = reservation_candidates_;
        candidates.clear();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            auto& permit = reserved_units_[lane];
            if (permit && permit->unit.kind != UnitKind::Prefill &&
                permit->unit.kind != UnitKind::Replay)
                permit.reset();
            const auto& request = slots[lane];
            if (!request || !request->sequence || request->execution_in_flight) continue;
            if (request->id == owner) priority = lane;
            if (request->is_control_ready() || request->is_decode_ready())
                candidates.push_back(lane);
        }
        if (owner && !priority) return;
        if (priority && (slots[*priority]->is_prefilling() || slots[*priority]->is_replaying())) {
            const auto continuation = session.prefill_continuation();
            if (continuation && slots[*priority]->sequence != continuation)
                session.yield_prefill(*continuation);
        }

        const auto policy = session.prefill_budget_policy();
        std::fill(prefill_excluded_.begin(), prefill_excluded_.end(), 0);
        build_prefill_membership(session, slots, scheduler, policy);
        const auto& selected = prefill_membership_;
        const auto primary   = selected.empty() ? std::nullopt : std::optional(selected.lanes.front());
        if (primary) candidates.push_back(*primary);
        release_unused_prefill_units(session, slots, primary);
        std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) {
            if (a == b) return false;
            if (priority == a || priority == b) return priority == a;
            return slots[a]->id < slots[b]->id;
        });
        for (const auto lane : candidates) {
            auto unit = execution_unit(*slots[lane]);
            if (lane == primary) unit.tokens = selected.grants.front().max_tokens;
            const auto result = reserve_resident_unit(host, lane, unit);
            if (result == ResidentReservation::Pending ||
                (priority == lane && result != ResidentReservation::Ready))
                return;
            if (lane == primary && result == ResidentReservation::Unavailable)
                prefill_excluded_[lane] = true;
        }
        if (!primary || !prefill_excluded_[*primary]) return;
        while (true) {
            build_prefill_membership(session, slots, scheduler, policy);
            if (selected.empty()) return;
            const auto lane   = selected.lanes.front();
            const auto kind   = selected.is_replay ? UnitKind::Replay : UnitKind::Prefill;
            const auto result = reserve_resident_unit(
                host, lane, {selected.sequences.front(), kind, selected.grants.front().max_tokens});
            if (result != ResidentReservation::Unavailable) return;
            prefill_excluded_[lane] = true;
        }
    }

    template <class Host>
    [[nodiscard]] bool schedule_prefill(Host& host, std::uint32_t token_budget_cap = 0,
                                        std::uint32_t domain_max_tokens            = 0,
                                        const std::vector<std::uint64_t>* filter   = nullptr) {
        auto& session    = host.session();
        auto& scheduler  = host.scheduler();
        const auto slots = host.slots();
        auto policy      = session.prefill_budget_policy();
        if (token_budget_cap && token_budget_cap < policy.max_tokens_global)
            policy.max_tokens_global = token_budget_cap;
        auto& selected = prefill_membership_;
        std::fill(prefill_excluded_.begin(), prefill_excluded_.end(), 0);
        build_prefill_membership(session, slots, scheduler, policy, {}, {}, filter);
        if (selected.empty()) {
            reset_prefill_coalescing();
            if (!filter) release_unused_prefill_units(session, slots);
            return false;
        }
        if (!filter && policy.max_sequences_per_step > 1 && !scheduler.progress_owner() &&
            materializing_ && !materializing_->resumed &&
            materializing_->source.source.transfers.empty() && !selected.is_replay &&
            selected.size() < policy.max_sequences_per_step) {
            std::uint64_t tokens = 0;
            for (const auto& grant : selected.grants) tokens += grant.max_tokens;
            if (tokens < policy.max_tokens_global) {
                const auto id = materializing_->request->id;
                if (id == last_coalesced_request_) return false;
                if (prefill_coalesce_waits_ < max_concurrency_) {
                    last_coalesced_request_ = id;
                    ++prefill_coalesce_waits_;
                    return false;
                }
            }
        }

        while (!selected.empty()) {
            const auto lane     = selected.lanes.front();
            const auto sequence = selected.sequences.front();
            const auto kind     = selected.is_replay ? UnitKind::Replay : UnitKind::Prefill;
            if (!filter) release_unused_prefill_units(session, slots, lane);
            const auto result = reserve_resident_unit(
                host, lane, {sequence, kind, selected.grants.front().max_tokens});
            if (result == ResidentReservation::Pending) return false;
            if (result == ResidentReservation::Ready &&
                prepare_semantic_capture(host, slots[lane])) {
                if (selected.is_replay) return host.start_prefill_flight(selected, {});

                build_prefill_membership(session, slots, scheduler, policy, sequence,
                                         reserved_units_[lane]->unit.tokens, filter);
                if (selected.empty() || selected.lanes.front() != lane) {
                    prefill_excluded_[lane] = true;
                    continue;
                }
                std::size_t accepted = 1;
                for (std::size_t row = 1; row < selected.size(); ++row) {
                    const auto other  = selected.lanes[row];
                    const auto member = selected.sequences[row];
                    auto grant        = selected.grants[row];
                    if (reserve_resident_unit(host, other, {member, UnitKind::Prefill, grant.max_tokens},
                                              false) != ResidentReservation::Ready)
                        continue;
                    (void)prepare_semantic_capture(host, slots[other], false);
                    grant.max_tokens = std::min(grant.max_tokens,
                                                session.prefill_candidate(member).unit_max_tokens);
                    selected.lanes[accepted]     = other;
                    selected.sequences[accepted] = member;
                    selected.grants[accepted++]  = grant;
                }
                selected.lanes.resize(accepted);
                selected.sequences.resize(accepted);
                selected.grants.resize(accepted);
                for (std::size_t row = 0; row < selected.size(); ++row)
                    selected.grants[row].constrained =
                        slots[selected.lanes[row]]->output.constrained();
                return host.start_prefill_flight(
                    selected, PrefillStepHints{.domain_max_tokens = domain_max_tokens});
            }
            if (session.has_context_operation()) return false;
            prefill_excluded_[lane] = true;
            build_prefill_membership(session, slots, scheduler, policy, {}, {}, filter);
        }
        if (!filter) release_unused_prefill_units(session, slots);
        return false;
    }

private:
    std::uint32_t max_concurrency_ = 1;
    ResourceManagement resources_;
    std::optional<MaterializingRequest> materializing_;
    std::optional<AdmissionDecision> admission_decision_;
    std::map<std::uint32_t, PlacementLoad> placement_loads_;
    PlacementId next_placement_tie_;
    std::uint64_t admission_generation_ = 1;
    std::vector<std::optional<CaptureDecision>> capture_decisions_;
    std::vector<std::optional<ExecutionDecision>> execution_decisions_;
    std::shared_ptr<Request> context_owner_;
    std::vector<std::shared_ptr<Request>> paused_;
    std::vector<std::uint8_t> control_executed_;
    std::vector<std::optional<UnitPermit>> reserved_units_;
    RoundMembership round_membership_;
    ControlMembership control_membership_;
    PrefillMembership prefill_membership_;
    std::vector<std::uint8_t> prefill_excluded_;
    std::vector<std::uint32_t> reservation_candidates_;
    std::uint32_t prefill_coalesce_waits_  = 0;
    std::uint64_t last_coalesced_request_  = 0;
    std::uint64_t last_prefix_index_version_ = 0;
    std::uint64_t last_prefix_session_rev_   = 0;
    std::uint64_t exported_prefix_revision_  = 0;
};

} // namespace ninfer::runtime
