#include "ninfer/engine/flight.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::engine {

FlightMode select_flight_mode(std::uint32_t pp_size, bool speculative_enabled,
                              bool /*enable_decode_overlap*/) noexcept {
    if (pp_size > 1) return FlightMode::PipelineMicroBatch;
    if (speculative_enabled) return FlightMode::SpeculativeFourStage;
    return FlightMode::OverlapDepth1;
}

std::uint32_t max_flights_for_mode(FlightMode mode, std::uint32_t pp_size,
                                   bool enable_decode_overlap) noexcept {
    switch (mode) {
    case FlightMode::PipelineMicroBatch:
        return pp_size + 2; // P + 2 dual-frontier pipeline
    case FlightMode::SpeculativeFourStage:
        return 1; // Variable-length 4-stage transaction
    case FlightMode::OverlapDepth1:
        return enable_decode_overlap ? 2U : 1U;
    }
    return 1;
}

FlightWindow::FlightWindow(std::uint32_t pp_size, bool speculative_enabled,
                           bool enable_decode_overlap) noexcept
    : mode_(select_flight_mode(pp_size, speculative_enabled, enable_decode_overlap)),
      max_flights_(max_flights_for_mode(mode_, pp_size, enable_decode_overlap)) {}

std::uint32_t FlightWindow::allocate_slot() const {
    for (std::uint32_t slot = 0; slot < max_flights_; ++slot) {
        const bool in_use = std::ranges::any_of(
            flights_, [&](const InFlightStep& f) { return f.flight_slot == slot; });
        if (!in_use) return slot;
    }
    throw std::runtime_error("FlightWindow::allocate_slot no free flight slot");
}

void FlightWindow::register_submit(model::CollectiveEnvelope envelope, std::uint64_t submitted_ns,
                                   bool optimistic, SpeculativeStage spec_stage,
                                   std::uint32_t pending_decisions,
                                   std::uint64_t schedule_prep_ns) {
    if (!has_free_slot()) {
        throw std::runtime_error("FlightWindow::register_submit exceeds max_flights");
    }
    InFlightStep step;
    step.step_id             = envelope.step_id;
    step.flight_slot         = envelope.flight_slot;
    step.submitted_ns        = submitted_ns;
    step.pending_replicas    = static_cast<std::uint32_t>(envelope.replica_commands.size());
    step.pending_retirements = step.pending_replicas;
    step.optimistic          = optimistic;
    step.pending_decisions   = pending_decisions;
    step.spec_stage          = spec_stage;
    step.schedule_prep_ns    = schedule_prep_ns;
    step.envelope            = std::move(envelope);
    flights_.push_back(std::move(step));
}

void FlightWindow::add_poll_commit_ns(model::StepId step_id, std::uint64_t delta_ns) noexcept {
    if (delta_ns == 0ULL) { return; }
    for (auto& f : flights_) {
        if (f.step_id == step_id) {
            f.poll_commit_ns += delta_ns;
            return;
        }
    }
}

void FlightWindow::complete_pending_decision(model::StepId step_id) noexcept {
    for (auto& f : flights_) {
        if (f.step_id == step_id) {
            if (f.pending_decisions > 0U) { --f.pending_decisions; }
            return;
        }
    }
}

bool FlightWindow::has_pending_decision() const noexcept {
    return std::ranges::any_of(
        flights_, [](const InFlightStep& f) { return f.pending_decisions > 0U; });
}

model::StepId FlightWindow::highest_in_flight_step(std::uint32_t replica_id) const noexcept {
    model::StepId highest = 0;
    for (const auto& f : flights_) {
        const bool touches_replica =
            std::ranges::any_of(f.envelope.replica_commands, [&](const model::StepCommand& cmd) {
                return cmd.replica_id == replica_id;
            });
        if (touches_replica) highest = std::max(highest, f.step_id);
    }
    return highest;
}

std::pair<model::StepId, std::uint32_t> FlightWindow::mark_optimistic_discard_for_domain() noexcept {
    model::StepId highest = 0;
    std::uint32_t count   = 0;
    for (auto& f : flights_) {
        if (!f.optimistic) continue;
        highest = std::max(highest, f.step_id);
        if (!f.discard_on_complete) {
            f.discard_on_complete = true;
            ++count;
        }
    }
    return {highest, count};
}

void FlightWindow::promote_oldest_optimistic_domain() noexcept {
    for (auto& f : flights_) {
        if (!f.optimistic || f.discard_on_complete) continue;
        f.optimistic = false;
        return;
    }
}

std::optional<InFlightStep> FlightWindow::record_outcome(model::StepOutcome outcome) {
    for (auto it = flights_.begin(); it != flights_.end(); ++it) {
        if (it->step_id != outcome.step_id) continue;

        const bool has_tokens = outcome.tokens_ready;
        const bool retired    = outcome.device_retired;

        // Merge with existing replica outcome if split into tokens_ready then device_retired.
        bool merged = false;
        for (auto& existing : it->collected_outcomes) {
            if (existing.replica_id == outcome.replica_id) {
                if (has_tokens && !existing.tokens_ready) {
                    existing.tokens_ready = true;
                    existing.outputs      = std::move(outcome.outputs);
                    if (it->pending_replicas > 0) --it->pending_replicas;
                }
                if (retired && !existing.device_retired) {
                    existing.device_retired = true;
                    existing.completed_epochs.compute_epoch =
                        std::max(existing.completed_epochs.compute_epoch,
                                 outcome.completed_epochs.compute_epoch);
                    existing.completed_epochs.pipeline_epoch =
                        std::max(existing.completed_epochs.pipeline_epoch,
                                 outcome.completed_epochs.pipeline_epoch);
                    existing.completed_epochs.transfer_epoch =
                        std::max(existing.completed_epochs.transfer_epoch,
                                 outcome.completed_epochs.transfer_epoch);
                    if (it->pending_retirements > 0) --it->pending_retirements;
                }
                if (!outcome.ok() && existing.ok()) existing.error = std::move(outcome.error);
                if (outcome.timing.present) {
                    if (!existing.timing.present) {
                        existing.timing = outcome.timing;
                    } else {
                        existing.timing.poll_commit_ns =
                            std::max(existing.timing.poll_commit_ns, outcome.timing.poll_commit_ns);
                        existing.timing.schedule_prep_ns = std::max(
                            existing.timing.schedule_prep_ns, outcome.timing.schedule_prep_ns);
                        existing.timing.control_wire_ns = std::max(existing.timing.control_wire_ns,
                                                                   outcome.timing.control_wire_ns);
                        existing.timing.stage_launch_ns = std::max(existing.timing.stage_launch_ns,
                                                                   outcome.timing.stage_launch_ns);
                        existing.timing.gpu_active_ns =
                            std::max(existing.timing.gpu_active_ns, outcome.timing.gpu_active_ns);
                    }
                }
                merged = true;
                break;
            }
        }
        if (!merged) {
            if (has_tokens && it->pending_replicas > 0) --it->pending_replicas;
            if (retired && it->pending_retirements > 0) --it->pending_retirements;
            it->collected_outcomes.push_back(std::move(outcome));
        }

        if (it->pending_replicas == 0 && it->pending_retirements == 0) {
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
    const std::size_t slices = std::min<std::size_t>(work.size(), max_slices);
    out.resize(slices);
    for (std::size_t i = 0; i < work.size(); ++i) { out[i % slices].push_back(work[i]); }
    return out;
}

std::optional<StallEvent> StallWatchdog::check(const FlightWindow& window,
                                               std::uint64_t now_ns) noexcept {
    if (timeout_ns_ == 0) return std::nullopt;
    const auto oldest = window.oldest_submitted();
    if (!oldest.has_value()) {
        if (!healthy_.load(std::memory_order_acquire)) reset();
        return std::nullopt;
    }
    const auto [step_id, submitted_ns] = *oldest;
    if (now_ns <= submitted_ns) return std::nullopt;
    const std::uint64_t elapsed = now_ns - submitted_ns;
    if (elapsed >= timeout_ns_) {
        healthy_.store(false, std::memory_order_release);
        if (reported_step_ != step_id) {
            reported_step_ = step_id;
            return StallEvent{step_id, elapsed};
        }
    } else if (!healthy_.load(std::memory_order_acquire)) {
        reset();
    }
    return std::nullopt;
}

} // namespace ninfer::engine
