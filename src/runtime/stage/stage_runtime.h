#pragma once

#include "runtime/executor/contract.h"
#include "runtime/observability/snapshot.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::runtime::stage {

// Describes this rank's pipeline stage position cleanly without any model-specific knowledge.
struct StageRole {
    std::uint32_t pp_stage = 0;
    std::uint32_t pp_size  = 1;

    [[nodiscard]] constexpr bool is_first() const noexcept { return pp_stage == 0; }
    [[nodiscard]] constexpr bool is_last() const noexcept { return pp_stage + 1 == pp_size; }
    [[nodiscard]] constexpr bool is_pipeline() const noexcept { return pp_size > 1; }
    [[nodiscard]] constexpr bool receives_from_prev() const noexcept { return pp_stage > 0; }
    [[nodiscard]] constexpr bool sends_to_next() const noexcept { return pp_stage + 1 < pp_size; }
};

enum class FlightPhase : std::uint8_t {
    Empty = 0,
    // Waiting for the shared forward workspace / GPU compute stream slot to become available
    // (strictly in submit order so collective & PP sequence ordering never diverge).
    QueuedForward,
    // Actively executing stage forward on GPU compute stream (and optional PpStageLink recv/send).
    RunningForward,
    // Final stage awaiting Host DecisionInput (e.g., XGrammar mask supply).
    Decision,
    // Final stage awaiting async D2H sampling/scoring result completion event.
    AwaitResult,
    // Non-final stage: forward + PpStageLink send ALREADY enqueued on GPU (workspace ALREADY
    // released so subsequent micro-batches run with ZERO Host AwaitForward bubble!).
    // Final stage: ResultReady emitted, awaiting coordinator Commit/Discard.
    PendingCommit,
    // Commit or auto_retire retirement submitted on GPU; waiting for this slot's independent
    // retirement completion event + any PpStageLink send transfer retirement.
    Retiring,
    // Collective-safe Discard submitted; waiting for this slot's independent retirement event.
    Discarding,
};

// Result returned by `Kernel::step_forward(slot_state)` indicating how the flight advances.
enum class ForwardStepOutcome : std::uint8_t {
    InProgress,   // Still waiting on async prerequisite (e.g., Disk PLE or PpStageLink slot)
    NeedDecision, // Final stage emitted DecisionNeeded and pauses for Supply
    AwaitResult,  // Final stage enqueued sampling D2H; poll `kernel.result_ready(slot)` next
    SentToNext,   // Non-final stage enqueued PpStageLink::try_send on GPU -> IMMEDIATELY releases
                  // forward workspace for the next micro-batch (ZERO Host AwaitForward bubble!)
    AutoRetire,   // Lightweight ZeroSource / auto_retire service step -> directly enters Retiring
};

struct StageRuntimeStats {
    std::uint64_t started_compute_flights  = 0;
    std::uint64_t started_context_flights  = 0;
    std::uint64_t completed_flights        = 0;
    std::uint64_t discarded_flights        = 0;
    std::uint64_t auto_retired_flights     = 0;
    // Count of times a non-final stage released the forward workspace for flight k+1 while
    // flight k was still in PendingCommit / Retiring (proves true bubble-free PP overlap!).
    std::uint64_t overlapped_forward_handoffs = 0;
    std::uint32_t peak_concurrent_flights     = 0;
};

// Model-agnostic unified rank execution runtime (R4.3, R6):
//  - Owns the multi-flight `FlightSlot[]` pool, single `ContextSlot`, strict submit-order
//    forward-workspace scheduling, bubble-free GPU Stream/Event PP relay, lightweight
//    `auto_retire` ZeroSource fast path, and `BeforeSupply/AfterSupply` cancel FSM.
//  - Contains ZERO model math, weights, or operator calls; models implement only the lean
//    `StageKernel` concept.
//
// Required `Kernel` interface:
//   - `using SlotState = ...;` (per-flight lightweight state owned inside FlightSlot)
//   - `using ContextState = ...;`
//   - `void validate_work(const Work&, FrameKind) const;`
//   - `bool is_auto_retire(const Work&) const noexcept;`
//   - `SlotState begin_compute(const ExecutionRequest<Types>&);`
//   - `ForwardStepOutcome advance_forward(SlotState&, std::deque<ExecutionEvent<Types>>& out);`
//   - `void validate_decision(const SlotState&, const DecisionInput&) const;`
//   - `void supply_decision(SlotState&, CommandSequence, DecisionInput&&,
//                           std::deque<ExecutionEvent<Types>>& out);`
//   - `bool result_ready(const SlotState&) const;`
//   - `Result collect_result(SlotState&);`
//   - `void prepare_commit(const SlotState&, const Commit&) const;`
//   - `void begin_commit(SlotState&, CommandSequence, Commit&&);`
//   - `bool can_discard(const SlotState&, FlightPhase) const;`
//   - `void begin_discard(SlotState&, CommandSequence);`
//   - `bool retire_ready(const SlotState&) const;`
//   - `RankExecutionObservation finish_retire(SlotState&);`
//   - `ContextState begin_context(const ExecutionRequest<Types>&);`
//   - `bool context_ready(const ContextState&) const;`
//   - `std::pair<Result, RankExecutionObservation> finish_context(ContextState&);`
//   - `void drain_device();`
//   - `RankMemoryUsage observe_resources() const;`
//   - `void reset_measurement_peaks() noexcept;`
template <class Types, class Kernel>
class StageProgramRuntime {
public:
    using Work         = typename Types::Work;
    using Result       = typename Types::Result;
    using Commit       = typename Types::Commit;
    using Event        = ExecutionEvent<Types>;
    using SlotState    = typename Kernel::SlotState;
    using ContextState = typename Kernel::ContextState;

    StageProgramRuntime(StageRole role, ExecutionCapacity capacity, Kernel kernel)
        : role_(role), capacity_(capacity), kernel_(std::move(kernel)),
          compute_slots_(capacity.compute_frames) {
        if (!capacity_.compute_frames || !capacity_.context_frames)
            throw std::invalid_argument("StageProgramRuntime requires positive frame capacities");
        if (capacity_.context_frames > 1)
            throw std::invalid_argument(
                "StageProgramRuntime supports at most one concurrent context frame");
        if (role_.pp_size == 0 || role_.pp_stage >= role_.pp_size)
            throw std::invalid_argument("StageProgramRuntime received invalid StageRole");
    }

    ~StageProgramRuntime() {
        try {
            drain();
        } catch (...) {}
    }

    StageProgramRuntime(const StageProgramRuntime&)            = delete;
    StageProgramRuntime& operator=(const StageProgramRuntime&) = delete;

    [[nodiscard]] ExecutionCapacity capacity() const noexcept { return capacity_; }
    [[nodiscard]] StageRole role() const noexcept { return role_; }
    [[nodiscard]] const StageRuntimeStats& stats() const noexcept { return stats_; }
    [[nodiscard]] Kernel& kernel() noexcept { return kernel_; }
    [[nodiscard]] const Kernel& kernel() const noexcept { return kernel_; }

    void validate_work(const Work& work, FrameKind kind) const {
        kernel_.validate_work(work, kind);
    }

    void start(ExecutionRequest<Types>&& request) {
        if (drained_) throw std::logic_error("StageProgramRuntime cannot start work after drain");
        if (request.ticket.frame.kind == FrameKind::Context) {
            if (context_slot_)
                throw std::logic_error("StageProgramRuntime context slot is already occupied");
            ContextSlot pending;
            pending.request = std::move(request);
            pending.state.emplace(kernel_.begin_context(pending.request));
            context_slot_.emplace(std::move(pending));
            ++stats_.started_context_flights;
            advance_context();
            return;
        }

        const auto idx = request.ticket.frame.index;
        if (idx >= compute_slots_.size())
            throw std::logic_error("StageProgramRuntime compute frame index out of range");
        auto& slot = compute_slots_[idx];
        if (slot.phase != FlightPhase::Empty)
            throw std::logic_error("StageProgramRuntime compute slot is already occupied");

        FlightSlot pending;
        pending.request      = std::move(request);
        pending.last_command = pending.request.command;
        pending.auto_retire  = kernel_.is_auto_retire(pending.request.work);
        pending.phase        = FlightPhase::QueuedForward;
        pending.state.emplace(kernel_.begin_compute(pending.request));
        slot = std::move(pending);
        forward_queue_.push_back(idx);

        ++stats_.started_compute_flights;
        ++active_compute_count_;
        stats_.peak_concurrent_flights =
            std::max(stats_.peak_concurrent_flights, active_compute_count_);

        advance_all();
    }

    void validate_decision(ExecutionTicket ticket, const DecisionInput& input) const {
        const auto& slot = find_slot(ticket);
        // Models may emit DecisionNeeded early during RunningForward so Host grammar mask
        // generation overlaps with GPU forward; kernel_.validate_decision enforces whether
        // a decision has actually been requested and not yet supplied.
        if (slot.phase != FlightPhase::Decision && slot.phase != FlightPhase::RunningForward)
            throw std::logic_error(
                "StageProgramRuntime decision arrived outside RunningForward/Decision phase");
        kernel_.validate_decision(*slot.state, input);
    }

    void supply(ExecutionTicket ticket, CommandSequence command, DecisionInput&& input) {
        auto& slot = find_slot(ticket);
        if (slot.phase != FlightPhase::Decision && slot.phase != FlightPhase::RunningForward)
            throw std::logic_error(
                "StageProgramRuntime supply arrived outside RunningForward/Decision phase");
        slot.last_command = command;
        if (slot.phase == FlightPhase::Decision) { slot.phase = FlightPhase::RunningForward; }
        kernel_.supply_decision(*slot.state, command, std::move(input), events_);
        advance_all();
    }

    [[nodiscard]] bool can_commit(ExecutionTicket ticket) const noexcept {
        const auto* slot = try_find_slot(ticket);
        return slot && slot->phase == FlightPhase::PendingCommit;
    }

    void prepare_commit(ExecutionTicket ticket, Commit& commit) const {
        const auto& slot = find_slot(ticket);
        if (slot.phase != FlightPhase::PendingCommit)
            throw std::logic_error("StageProgramRuntime commit arrived before PendingCommit");
        kernel_.prepare_commit(*slot.state, commit);
    }

    void commit(ExecutionTicket ticket, CommandSequence command, Commit&& commit) {
        auto& slot = find_slot(ticket);
        if (slot.phase != FlightPhase::PendingCommit)
            throw std::logic_error("StageProgramRuntime commit arrived before PendingCommit");
        slot.last_command = command;
        slot.phase        = FlightPhase::Retiring;
        kernel_.begin_commit(*slot.state, command, std::move(commit));
        advance_all();
    }

    [[nodiscard]] bool can_discard(ExecutionTicket ticket) const {
        const auto* slot = try_find_slot(ticket);
        if (!slot) return false;
        // Collective-safe: on single-stage ranks queued flights have not entered collectives yet;
        // on multi-stage PP ranks, upstream/downstream stages must stay in lockstep on every
        // queued flight so neither side strands an in-flight PP send/recv.
        if (slot->phase == FlightPhase::QueuedForward) return role_.pp_size == 1;
        return kernel_.can_discard(*slot->state, slot->phase);
    }

    void discard(ExecutionTicket ticket, CommandSequence command) {
        auto& slot = find_slot(ticket);
        if (!can_discard(ticket))
            throw std::logic_error("StageProgramRuntime discard called at unsafe collective stage");

        // Purge any undelivered DecisionNeeded or ResultReady events for this ticket.
        std::erase_if(events_, [&](const Event& ev) {
            return std::visit(
                [&](const auto& value) {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, DecisionNeeded> ||
                                  std::is_same_v<T, ResultReady<Types>>)
                        return value.ticket == ticket;
                    return false;
                },
                ev);
        });

        const auto idx = ticket.frame.index;
        if (slot.phase == FlightPhase::QueuedForward) {
            std::erase(forward_queue_, idx);
        }
        if (forward_owner_ == idx) forward_owner_.reset();

        slot.last_command = command;
        slot.phase        = FlightPhase::Discarding;
        ++stats_.discarded_flights;
        kernel_.begin_discard(*slot.state, command);
        advance_all();
    }

    [[nodiscard]] std::optional<Event> poll() {
        advance_all();
        if (events_.empty()) return std::nullopt;
        auto ev = std::move(events_.front());
        events_.pop_front();
        return ev;
    }

    void drain() {
        if (drained_) return;
        kernel_.drain_device();
        forward_queue_.clear();
        forward_owner_.reset();
        for (auto& slot : compute_slots_) slot = {};
        active_compute_count_ = 0;
        context_slot_.reset();
        events_.clear();
        drained_ = true;
    }

    [[nodiscard]] RankMemoryUsage observe_resources() const { return kernel_.observe_resources(); }
    void reset_measurement_peaks() noexcept { kernel_.reset_measurement_peaks(); }

    [[nodiscard]] MemorySpan input_storage() {
        if constexpr (requires { kernel_.input_storage(); })
            return kernel_.input_storage();
        else
            return {};
    }

    [[nodiscard]] std::uint32_t active_compute_flights() const noexcept {
        return active_compute_count_;
    }

    [[nodiscard]] bool has_active_context() const noexcept { return context_slot_.has_value(); }

    [[nodiscard]] bool has_active_work() const noexcept {
        return active_compute_count_ != 0 || context_slot_.has_value();
    }

private:
    struct FlightSlot {
        ExecutionRequest<Types> request;
        CommandSequence last_command;
        FlightPhase phase = FlightPhase::Empty;
        bool auto_retire  = false;
        std::optional<SlotState> state;
    };

    struct ContextSlot {
        ExecutionRequest<Types> request;
        std::optional<ContextState> state;
    };

    [[nodiscard]] const FlightSlot* try_find_slot(ExecutionTicket ticket) const noexcept {
        if (ticket.frame.kind != FrameKind::Compute || ticket.frame.index >= compute_slots_.size())
            return nullptr;
        const auto& slot = compute_slots_[ticket.frame.index];
        if (slot.phase == FlightPhase::Empty || slot.request.ticket != ticket) return nullptr;
        return &slot;
    }

    [[nodiscard]] FlightSlot& find_slot(ExecutionTicket ticket) {
        if (ticket.frame.kind != FrameKind::Compute || ticket.frame.index >= compute_slots_.size())
            throw std::logic_error("StageProgramRuntime ticket refers to invalid compute frame");
        auto& slot = compute_slots_[ticket.frame.index];
        if (slot.phase == FlightPhase::Empty || slot.request.ticket != ticket)
            throw std::logic_error("StageProgramRuntime stale ticket");
        return slot;
    }

    [[nodiscard]] const FlightSlot& find_slot(ExecutionTicket ticket) const {
        const auto* slot = try_find_slot(ticket);
        if (!slot) throw std::logic_error("StageProgramRuntime stale ticket");
        return *slot;
    }

    void advance_context() {
        if (!context_slot_) return;
        if (!kernel_.context_ready(*context_slot_->state)) return;
        const auto ticket  = context_slot_->request.ticket;
        const auto command = context_slot_->request.command;
        auto [result, obs] = kernel_.finish_context(*context_slot_->state);
        context_slot_.reset();
        events_.emplace_back(ResultReady<Types>{ticket, std::move(result)});
        events_.emplace_back(DeviceRetired{ticket, command, std::move(obs)});
    }

    void advance_all() {
        advance_context();

        for (;;) {
            // 1. Advance the active forward-workspace owner (non-final PP stages hand off
            //    immediately on SentToNext; final stages keep ownership across AwaitResult so
            //    cooperative RDMA receive kernels for flight k+1 never steal GPU SMs while
            //    flight k is still computing).
            for (;;) {
                if (!forward_owner_) {
                    if (forward_queue_.empty()) break;
                    const auto next_idx = forward_queue_.front();
                    forward_queue_.pop_front();
                    forward_owner_                 = next_idx;
                    compute_slots_[next_idx].phase = FlightPhase::RunningForward;
                    if (active_compute_count_ > 1 && role_.sends_to_next())
                        ++stats_.overlapped_forward_handoffs;
                }
                const auto owner_idx = *forward_owner_;
                auto& slot           = compute_slots_[owner_idx];
                if (slot.phase != FlightPhase::RunningForward) break;

                const auto outcome = kernel_.advance_forward(*slot.state, events_);
                if (outcome == ForwardStepOutcome::InProgress) break;

                if (outcome == ForwardStepOutcome::NeedDecision) {
                    slot.phase = FlightPhase::Decision;
                    break;
                }
                if (outcome == ForwardStepOutcome::AwaitResult) {
                    slot.phase = FlightPhase::AwaitResult;
                    break;
                }
                if (outcome == ForwardStepOutcome::SentToNext) {
                    slot.phase = FlightPhase::PendingCommit;
                    forward_owner_.reset();
                    continue;
                }
                if (outcome == ForwardStepOutcome::AutoRetire) {
                    slot.phase = FlightPhase::Retiring;
                    ++stats_.auto_retired_flights;
                    forward_owner_.reset();
                    continue;
                }
            }

            // 2. Poll ALL flights independently for D2H ResultReady and DeviceRetired (HOL-free!).
            bool released_owner = false;
            for (std::size_t idx = 0; idx < compute_slots_.size(); ++idx) {
                auto& slot = compute_slots_[idx];
                if (slot.phase == FlightPhase::AwaitResult) {
                    if (kernel_.result_ready(*slot.state)) {
                        auto result = kernel_.collect_result(*slot.state);
                        slot.phase  = FlightPhase::PendingCommit;
                        if (forward_owner_ == idx) {
                            forward_owner_.reset();
                            released_owner = true;
                        }
                        events_.emplace_back(
                            ResultReady<Types>{slot.request.ticket, std::move(result)});
                    }
                }
                if (slot.phase == FlightPhase::Retiring || slot.phase == FlightPhase::Discarding) {
                    if (kernel_.retire_ready(*slot.state)) {
                        const auto ticket  = slot.request.ticket;
                        const auto command = slot.last_command;
                        auto obs           = kernel_.finish_retire(*slot.state);
                        slot               = {};
                        if (active_compute_count_ > 0) --active_compute_count_;
                        ++stats_.completed_flights;
                        events_.emplace_back(DeviceRetired{ticket, command, std::move(obs)});
                    }
                }
            }
            if (!released_owner || forward_queue_.empty()) break;
        }
    }

    StageRole role_;
    ExecutionCapacity capacity_;
    Kernel kernel_;
    std::vector<FlightSlot> compute_slots_;
    std::deque<std::uint32_t> forward_queue_;
    std::optional<std::uint32_t> forward_owner_;
    std::uint32_t active_compute_count_ = 0;
    std::optional<ContextSlot> context_slot_;
    std::deque<Event> events_;
    StageRuntimeStats stats_;
    bool drained_ = false;
};

// Lightweight value-stored adapter forwarding StageProgramRuntime calls to a model RankProgramImpl
// by reference while unwrapping SlotState (`std::unique_ptr<ComputeFrame>`) to `ComputeFrame&`.
template <class Owner>
class StageKernelRef {
public:
    using ExecutionTypes = typename Owner::ExecutionTypes;
    using Work           = typename ExecutionTypes::Work;
    using Result         = typename ExecutionTypes::Result;
    using Commit         = typename ExecutionTypes::Commit;
    using EventQueue     = std::deque<ExecutionEvent<ExecutionTypes>>;
    using SlotState      = typename Owner::SlotState;
    using ContextState   = typename Owner::ContextState;

    explicit StageKernelRef(Owner& owner) noexcept : owner_(owner) {}

    void validate_work(const Work& work, FrameKind kind) const {
        owner_.validate_work_impl(work, kind);
    }

    [[nodiscard]] bool is_auto_retire(const Work& work) const noexcept {
        if constexpr (requires { owner_.is_auto_retire(work); })
            return owner_.is_auto_retire(work);
        else
            return false;
    }

    [[nodiscard]] SlotState begin_compute(const ExecutionRequest<ExecutionTypes>& req) {
        return owner_.begin_compute_frame(req);
    }

    [[nodiscard]] ForwardStepOutcome advance_forward(SlotState& slot, EventQueue& out) {
        return owner_.advance_compute_frame(*slot, out);
    }

    void validate_decision(const SlotState& slot, const DecisionInput& input) const {
        owner_.validate_decision_frame(*slot, input);
    }

    void supply_decision(SlotState& slot, CommandSequence command, DecisionInput&& input,
                         EventQueue& out) {
        owner_.supply_frame_decision(*slot, command, std::move(input), out);
    }

    [[nodiscard]] bool result_ready(const SlotState& slot) const {
        return owner_.frame_result_ready(*slot);
    }

    [[nodiscard]] Result collect_result(SlotState& slot) {
        return owner_.collect_frame_result(*slot);
    }

    void prepare_commit(const SlotState& slot, const Commit& commit) const {
        owner_.prepare_commit_frame(*slot, commit);
    }

    void begin_commit(SlotState& slot, CommandSequence command, Commit&& commit) {
        owner_.begin_commit_frame(*slot, command, std::move(commit));
    }

    [[nodiscard]] bool can_discard(const SlotState& slot, FlightPhase phase) const {
        return owner_.can_discard_frame(*slot, phase);
    }

    void begin_discard(SlotState& slot, CommandSequence command) {
        owner_.begin_discard_frame(*slot, command);
    }

    [[nodiscard]] bool retire_ready(const SlotState& slot) const {
        return owner_.frame_retire_ready(*slot);
    }

    [[nodiscard]] RankExecutionObservation finish_retire(SlotState& slot) {
        return owner_.finish_retire_frame(*slot);
    }

    [[nodiscard]] ContextState begin_context(const ExecutionRequest<ExecutionTypes>& req) {
        return owner_.begin_context_frame(req);
    }

    [[nodiscard]] bool context_ready(const ContextState& state) const {
        return owner_.context_frame_ready(state);
    }

    [[nodiscard]] std::pair<Result, RankExecutionObservation> finish_context(ContextState& state) {
        return owner_.finish_context_frame(state);
    }

    void drain_device() { owner_.drain_device_impl(); }
    [[nodiscard]] RankMemoryUsage observe_resources() const { return owner_.observe_resources(); }
    void reset_measurement_peaks() noexcept { owner_.reset_measurement_peaks(); }

    [[nodiscard]] MemorySpan input_storage() {
        if constexpr (requires { owner_.input_storage(); })
            return owner_.input_storage();
        else
            return {};
    }

private:
    Owner& owner_;
};

} // namespace ninfer::runtime::stage
