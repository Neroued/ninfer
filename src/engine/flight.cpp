#include "ninfer/engine/flight.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::engine {

FlightMode select_flight_mode(std::uint32_t pp_size, bool speculative_enabled,
                              bool /*decode_overlap_supported*/) noexcept {
    if (pp_size > 1) return FlightMode::PipelineMicroBatch;
    if (speculative_enabled) return FlightMode::SpeculativeFourStage;
    return FlightMode::OverlapDepth1;
}

std::uint32_t max_flights_for_mode(FlightMode mode, std::uint32_t pp_size,
                                   bool decode_overlap_supported) noexcept {
    switch (mode) {
    case FlightMode::PipelineMicroBatch:
        return pp_size + 2; // P + 2 dual-frontier pipeline
    case FlightMode::SpeculativeFourStage:
        return 1; // Variable-length 4-stage transaction
    case FlightMode::OverlapDepth1:
        return decode_overlap_supported ? 2U : 1U;
    }
    return 1;
}

FlightWindow::FlightWindow(std::uint32_t pp_size, bool speculative_enabled,
                           bool decode_overlap_supported) noexcept
    : mode_(select_flight_mode(pp_size, speculative_enabled, decode_overlap_supported)),
      max_flights_(max_flights_for_mode(mode_, pp_size, decode_overlap_supported)) {}

std::uint32_t FlightWindow::allocate_slot() const {
    for (std::uint32_t slot = 0; slot < max_flights_; ++slot) {
        const bool in_use = std::ranges::any_of(
            flights_, [&](const InFlightStep& f) { return f.flight_slot == slot; });
        if (!in_use) return slot;
    }
    throw std::runtime_error("FlightWindow::allocate_slot no free flight slot");
}

void FlightWindow::register_submit(model::CollectiveEnvelope envelope, std::uint64_t submitted_ns,
                                   bool optimistic, SpeculativeStage spec_stage) {
    if (!has_free_slot()) {
        throw std::runtime_error("FlightWindow::register_submit exceeds max_flights");
    }
    InFlightStep step;
    step.step_id          = envelope.step_id;
    step.flight_slot      = envelope.flight_slot;
    step.submitted_ns     = submitted_ns;
    step.pending_replicas = static_cast<std::uint32_t>(envelope.replica_commands.size());
    step.optimistic       = optimistic;
    step.spec_stage       = spec_stage;
    step.envelope         = std::move(envelope);
    flights_.push_back(std::move(step));
}

std::pair<model::StepId, std::uint32_t>
FlightWindow::mark_optimistic_discard_for_replica(std::uint32_t replica_id) noexcept {
    model::StepId highest = 0;
    std::uint32_t count   = 0;
    for (auto& f : flights_) {
        if (!f.optimistic || f.discard_on_complete) continue;
        const bool touches_replica =
            std::ranges::any_of(f.envelope.replica_commands, [&](const model::StepCommand& cmd) {
                return cmd.replica_id == replica_id;
            });
        if (touches_replica) {
            f.discard_on_complete = true;
            highest               = std::max(highest, f.step_id);
            ++count;
        }
    }
    return {highest, count};
}

void FlightWindow::promote_oldest_optimistic(std::uint32_t replica_id) noexcept {
    for (auto& f : flights_) {
        if (!f.optimistic || f.discard_on_complete) continue;
        const bool touches_replica =
            std::ranges::any_of(f.envelope.replica_commands, [&](const model::StepCommand& cmd) {
                return cmd.replica_id == replica_id;
            });
        if (touches_replica) {
            f.optimistic = false;
            return;
        }
    }
}

std::optional<InFlightStep> FlightWindow::record_outcome(model::StepOutcome outcome) {
    for (auto it = flights_.begin(); it != flights_.end(); ++it) {
        if (it->step_id != outcome.step_id) continue;
        it->collected_outcomes.push_back(std::move(outcome));
        if (it->pending_replicas > 0) --it->pending_replicas;
        if (it->pending_replicas == 0) {
            InFlightStep done = std::move(*it);
            flights_.erase(it);
            return done;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

const InFlightStep* FlightWindow::find(model::StepId step_id) const noexcept {
    for (const auto& f : flights_) {
        if (f.step_id == step_id) return &f;
    }
    return nullptr;
}

std::optional<std::pair<model::StepId, std::uint64_t>>
FlightWindow::oldest_submitted() const noexcept {
    if (flights_.empty()) return std::nullopt;
    const InFlightStep* oldest = &flights_.front();
    for (const auto& f : flights_) {
        if (f.submitted_ns < oldest->submitted_ns) oldest = &f;
    }
    return std::pair{oldest->step_id, oldest->submitted_ns};
}

std::vector<std::vector<model::SequenceStepWork>>
FlightWindow::split_micro_batches(std::span<const model::SequenceStepWork> work,
                                  std::uint32_t max_slices) {
    std::vector<std::vector<model::SequenceStepWork>> out;
    if (work.empty() || max_slices == 0) return out;
    const std::uint32_t slices =
        std::min<std::uint32_t>(max_slices, static_cast<std::uint32_t>(work.size()));
    out.resize(slices);
    for (std::size_t i = 0; i < work.size(); ++i) { out[i % slices].push_back(work[i]); }
    return out;
}

std::optional<StallEvent> StallWatchdog::check(const FlightWindow& window,
                                               std::uint64_t now_ns) noexcept {
    if (timeout_ns_ == 0) return std::nullopt;
    const auto oldest = window.oldest_submitted();
    if (!oldest) return std::nullopt;
    if (now_ns <= oldest->second) return std::nullopt;
    const std::uint64_t elapsed = now_ns - oldest->second;
    if (elapsed > timeout_ns_) {
        healthy_.store(false, std::memory_order_release);
        if (reported_step_ != oldest->first) {
            reported_step_ = oldest->first;
            return StallEvent{oldest->first, elapsed};
        }
    }
    return std::nullopt;
}

} // namespace ninfer::engine
