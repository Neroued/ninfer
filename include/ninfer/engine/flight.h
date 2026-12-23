#pragma once

#include "ninfer/model/contract.h"

#include <atomic>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::engine {

enum class FlightMode : std::uint8_t {
    OverlapDepth1,
    SpeculativeFourStage,
    PipelineMicroBatch,
};

enum class SpeculativeStage : std::uint8_t {
    Idle,
    Proposal,
    TargetVerify,
    Decision,
    Commit,
};

[[nodiscard]] FlightMode select_flight_mode(std::uint32_t pp_size, bool speculative_enabled,
                                            bool enable_decode_overlap) noexcept;

[[nodiscard]] std::uint32_t max_flights_for_mode(FlightMode mode, std::uint32_t pp_size,
                                                 bool enable_decode_overlap) noexcept;

struct InFlightStep {
    model::StepId step_id      = 0;
    std::uint32_t flight_slot  = 0;
    std::uint64_t submitted_ns = 0;
    model::CollectiveEnvelope envelope{};
    std::uint32_t pending_replicas    = 0;
    std::uint32_t pending_retirements = 0;
    bool optimistic                   = false;
    bool discard_on_complete          = false;
    bool tokens_committed             = false;
    std::uint32_t pending_decisions   = 0;
    SpeculativeStage spec_stage       = SpeculativeStage::Idle;
    std::uint64_t schedule_prep_ns    = 0;
    std::uint64_t poll_commit_ns      = 0;
    std::vector<model::StepOutcome> collected_outcomes{};
};

class FlightWindow {
public:
    FlightWindow(std::uint32_t pp_size, bool speculative_enabled,
                 bool enable_decode_overlap) noexcept;

    [[nodiscard]] FlightMode mode() const noexcept { return mode_; }

    // One logical transaction at a time, plus one retiring device flight.
    // Keep the old flight visible to allocation, drain, watchdog and epoch fences.
    void enable_speculative_retirement_overlap() noexcept {
        if (mode_ == FlightMode::SpeculativeFourStage) max_flights_ = 2;
    }

    // In this window the only device reader still live at the next scheduling
    // opportunity is the preceding, logically committed verification.
    [[nodiscard]] bool has_retiring_verification() const noexcept {
        return mode_ == FlightMode::SpeculativeFourStage && flights_.size() == 1 &&
               flights_.front().tokens_committed;
    }

    [[nodiscard]] InFlightStep* speculative_commit_candidate() noexcept {
        if (mode_ != FlightMode::SpeculativeFourStage || max_flights_ != 2 ||
            flights_.size() != 1) return nullptr;
        auto& f = flights_.front();
        if (f.tokens_committed || f.pending_replicas || f.pending_decisions ||
            f.discard_on_complete) return nullptr;
        return &f;
    }

    [[nodiscard]] std::uint32_t max_flights() const noexcept { return max_flights_; }

    [[nodiscard]] std::uint32_t in_flight_count() const noexcept {
        return static_cast<std::uint32_t>(flights_.size());
    }

    [[nodiscard]] std::uint32_t free_slots() const noexcept {
        if (mode_ == FlightMode::SpeculativeFourStage && !flights_.empty() &&
            !flights_.back().tokens_committed) return 0;
        return max_flights_ > in_flight_count() ? max_flights_ - in_flight_count() : 0;
    }

    [[nodiscard]] bool has_free_slot() const noexcept { return free_slots() > 0; }

    [[nodiscard]] bool empty() const noexcept { return flights_.empty(); }
    void clear() noexcept { flights_.clear(); }

    [[nodiscard]] std::uint32_t allocate_slot() const;

    void register_submit(model::CollectiveEnvelope envelope, std::uint64_t submitted_ns,
                         bool optimistic                 = false,
                         SpeculativeStage spec_stage     = SpeculativeStage::Idle,
                         std::uint32_t pending_decisions = 0,
                         std::uint64_t schedule_prep_ns  = 0);

    void add_poll_commit_ns(model::StepId step_id, std::uint64_t delta_ns) noexcept;

    void complete_pending_decision(model::StepId step_id) noexcept;
    [[nodiscard]] bool has_pending_decision() const noexcept;

    // Returns the highest in-flight step_id touching replica_id, REGARDLESS of discard_on_complete.
    // Must be used as the minimum retirement fence whenever releasing/truncating GPU state.
    [[nodiscard]] model::StepId highest_in_flight_step(std::uint32_t replica_id) const noexcept;

    // Marks all optimistic in-flight steps across the entire domain for discard on completion.
    [[nodiscard]] std::pair<model::StepId, std::uint32_t>
    mark_optimistic_discard_for_domain() noexcept;

    // Promotes the oldest optimistic flight in the domain to authoritative once ALL peers succeed.
    void promote_oldest_optimistic_domain() noexcept;

    // Records one replica's completion (supporting split tokens_ready vs device_retired).
    // Returns the completed InFlightStep once all replicas have fully retired on device.
    [[nodiscard]] std::optional<InFlightStep> record_outcome(model::StepOutcome outcome);

    [[nodiscard]] const InFlightStep* find(model::StepId step_id) const noexcept;

    [[nodiscard]] std::span<const InFlightStep> active_flights() const noexcept { return flights_; }

    [[nodiscard]] std::optional<std::pair<model::StepId, std::uint64_t>>
    oldest_submitted() const noexcept;

    // Partitions a sequence batch into at most max_slices disjoint micro-batches for PP P+2.
    [[nodiscard]] static std::vector<std::vector<model::SequenceStepWork>>
    split_micro_batches(std::span<const model::SequenceStepWork> work, std::uint32_t max_slices);

private:
    FlightMode mode_           = FlightMode::OverlapDepth1;
    std::uint32_t max_flights_ = 1;
    std::vector<InFlightStep> flights_;
};

struct StallEvent {
    model::StepId oldest_step_id = 0;
    std::uint64_t elapsed_ns     = 0;
};

class StallWatchdog {
public:
    explicit StallWatchdog(std::uint64_t timeout_ns) noexcept : timeout_ns_(timeout_ns) {}

    [[nodiscard]] std::optional<StallEvent> check(const FlightWindow& window,
                                                  std::uint64_t now_ns) noexcept;

    [[nodiscard]] bool healthy() const noexcept { return healthy_.load(std::memory_order_acquire); }

    void reset() noexcept {
        healthy_.store(true, std::memory_order_release);
        reported_step_ = 0;
    }

private:
    std::uint64_t timeout_ns_    = 0;
    model::StepId reported_step_ = 0;
    std::atomic<bool> healthy_{true};
};

} // namespace ninfer::engine
