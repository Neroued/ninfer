#pragma once

#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/engine/host_exposure.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/scheduler.h"
#include "runtime/executor/contract.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Owns in-flight and retiring compute slots, decision supply/upload, control preview rollback,
// and execution completion/service accounting for one replica EngineCore.
template <class ModelContract>
class FlightTracker {
public:
    using UnitKind       = typename ModelContract::ExecutionUnitKind;
    using SequenceHandle = typename ModelContract::SequenceHandle;
    using Request        = RequestRecord<ModelContract>;
    using Scheduling     = Scheduler<Request>;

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
        ExecutionWallGuard wall_guard;
    };

    struct CommitPreview {
        FinishReason reason{};
        ContinuationAction continuation{};
        std::size_t generated_size = 0;
        bool cancelled             = false;
        bool failed                = false;
    };

    FlightTracker(std::uint32_t max_concurrency, std::uint32_t max_compute_flights)
        : max_compute_flights_(std::max<std::uint32_t>(1U, max_compute_flights)),
          active_(max_compute_flights_), retiring_(max_compute_flights_),
          row_flags_(max_concurrency), commit_decisions_(max_concurrency),
          commit_preview_(max_concurrency) {}

    [[nodiscard]] std::uint32_t max_flights() const noexcept { return max_compute_flights_; }

    [[nodiscard]] std::uint32_t active_count() const noexcept {
        std::uint32_t count = 0;
        for (const auto& f : active_)
            if (f) ++count;
        return count;
    }

    [[nodiscard]] std::uint32_t retiring_count() const noexcept {
        std::uint32_t count = 0;
        for (const auto& f : retiring_)
            if (f) ++count;
        return count;
    }

    [[nodiscard]] std::uint32_t free_slots() const noexcept {
        std::uint32_t count = 0;
        for (std::uint32_t i = 0; i < max_compute_flights_; ++i)
            if (!active_[i] && !retiring_[i]) ++count;
        return count;
    }

    [[nodiscard]] bool has_outstanding() const noexcept {
        return active_count() != 0 || retiring_count() != 0;
    }

    [[nodiscard]] ComputeFlight* find_active(ExecutionTicket ticket) noexcept {
        const auto slot = ticket.frame.index;
        if (slot < active_.size() && active_[slot] && active_[slot]->ticket == ticket)
            return &*active_[slot];
        return nullptr;
    }

    [[nodiscard]] ComputeFlight* find_retiring(ExecutionTicket ticket) noexcept {
        const auto slot = ticket.frame.index;
        if (slot < retiring_.size() && retiring_[slot] && retiring_[slot]->ticket == ticket)
            return &*retiring_[slot];
        return nullptr;
    }

    [[nodiscard]] bool retiring_slot_busy(ExecutionTicket ticket) const noexcept {
        const auto slot = ticket.frame.index;
        return slot >= retiring_.size() || retiring_[slot].has_value();
    }

    [[nodiscard]] const ComputeFlight* first_active() const noexcept {
        for (const auto& f : active_)
            if (f) return &*f;
        return nullptr;
    }

    void emplace_active(ComputeFlight&& flight) {
        active_.at(flight.ticket.frame.index).emplace(std::move(flight));
    }

    void emplace_retiring(ComputeFlight&& flight) {
        const auto slot = flight.ticket.frame.index;
        if (slot >= retiring_.size() || retiring_[slot])
            throw std::logic_error("another model commit is still retiring");
        retiring_.at(slot).emplace(std::move(flight));
    }

    [[nodiscard]] ComputeFlight take_active(ExecutionTicket ticket,
                                            std::span<const SequenceHandle> members) {
        const auto slot = ticket.frame.index;
        if (slot >= active_.size() || !active_[slot] || active_[slot]->ticket != ticket ||
            !std::equal(active_[slot]->sequences.begin(), active_[slot]->sequences.end(),
                        members.begin(), members.end())) {
            throw std::logic_error("execution result changed its frozen membership");
        }
        auto flight = std::move(*active_[slot]);
        active_[slot].reset();
        return flight;
    }

    [[nodiscard]] ComputeFlight freeze_members(std::span<const std::shared_ptr<Request>> slots,
                                               std::span<const std::uint32_t> lanes,
                                               UnitKind kind) const {
        ComputeFlight flight;
        flight.kind = kind;
        flight.requests.reserve(lanes.size());
        flight.sequences.reserve(lanes.size());
        flight.residencies.reserve(lanes.size());
        flight.lanes.assign(lanes.begin(), lanes.end());
        flight.cancelled.reserve(lanes.size());
        flight.progressed.resize(lanes.size());
        for (const auto lane : lanes) {
            const auto& request = slots[lane];
            if (!request || !request->sequence || !request->residency || !request->lane ||
                request->lane->value != lane) {
                throw std::logic_error("execution membership has no resident request");
            }
            flight.requests.push_back(request);
            flight.sequences.push_back(*request->sequence);
            flight.residencies.push_back(*request->residency);
            flight.cancelled.push_back(request->cancelled.load(std::memory_order_acquire));
        }
        return flight;
    }

    static void discard_control_preview(const ComputeFlight& flight) noexcept {
        for (std::size_t row = 0; row < flight.requests.size(); ++row) {
            const auto& request = flight.requests[row];
            request->output.discard_preview();
            if (row < flight.generated_sizes.size()) {
                request->generated.resize(flight.generated_sizes[row]);
            }
        }
    }

    static void record_service(ComputeFlight& flight, Scheduling& scheduler) noexcept {
        if (!flight.retired_ns || flight.service_accounted) return;
        if (flight.kind == UnitKind::Replay) {
            for (const auto& request : flight.requests)
                scheduler.recovery_work(request->id, *flight.retired_ns);
            flight.service_accounted = true;
            return;
        }
        bool progressed = false;
        for (std::size_t row = 0; row < flight.requests.size(); ++row) {
            if (!flight.progressed[row]) continue;
            scheduler.served(flight.requests[row]->id, *flight.retired_ns);
            progressed = true;
        }
        flight.service_accounted = progressed;
    }

    template <class Session>
    void supply_decision(ExecutionTicket ticket, const DecisionRequest& decision, Session& session,
                         HostExposureTracker& exposure) {
        auto* active = find_active(ticket);
        if (!active || decision.vocabulary == 0) {
            throw std::logic_error("decision input does not belong to an active execution");
        }
        DecisionInput input;
        input.stage = decision.stage;
        input.rows.reserve(decision.rows.size());
        auto seen = std::span(row_flags_).first(active->requests.size());
        std::fill(seen.begin(), seen.end(), 0);
        const std::size_t words_per_position = (std::size_t(decision.vocabulary) + 31) / 32;
        for (const auto& row : decision.rows) {
            if (row.member >= active->requests.size() || seen[row.member]) {
                throw std::logic_error("decision request has invalid compact membership");
            }
            seen[row.member]    = true;
            const auto& request = active->requests[row.member];
            if (!request->output.constrained()) {
                throw std::logic_error("decision requested a mask for an unconstrained row");
            }
            auto& result     = input.rows.emplace_back();
            result.member    = row.member;
            result.positions = static_cast<std::uint32_t>(row.drafts.size() + 1);
            result.words.resize(words_per_position * result.positions);
            result.dead_positions = request->output.grammar_masks(row.drafts, result.words);
        }
        ExecutionCallScope call(exposure);
        session.supply(ticket, std::move(input));
        call.finish();
    }

    void record_decision_upload(const DecisionConsumed& consumed) {
        auto* active = find_active(consumed.ticket);
        if (!active) {
            throw std::logic_error("decision upload does not belong to an active execution");
        }
        for (const auto& row : consumed.rows) {
            if (row.member >= active->requests.size()) {
                throw std::logic_error("decision upload has invalid compact membership");
            }
            active->requests[row.member]->output.constraint_uploaded(row.bytes);
        }
    }

    void complete_retirement(ExecutionTicket ticket, std::span<const SequenceHandle> members,
                             const ExecutionComplete& complete, Scheduling& scheduler) {
        const auto slot     = ticket.frame.index;
        auto* retiring_slot = find_retiring(ticket);
        auto* flight        = retiring_slot ? retiring_slot : find_active(ticket);
        if (!flight) {
            // Lightweight auto-retire ZeroSource service steps have no ComputeFlight rows.
            if (complete.row_count == 0 && members.empty()) return;
            throw std::logic_error("execution completion has no matching flight");
        }
        if (!std::equal(flight->sequences.begin(), flight->sequences.end(), members.begin(),
                        members.end()) ||
            complete.row_count != flight->requests.size()) {
            throw std::logic_error("execution completion changed its frozen membership");
        }
        if (flight->requests.empty()) {
            if (retiring_slot)
                retiring_.at(slot).reset();
            else
                active_.at(slot).reset();
            return;
        }
        const auto kind = static_cast<std::size_t>(complete.sample.work.kind);
        for (const auto& request : flight->requests) {
            request->executions[kind].observe(complete.sample.latency);
            if (complete.sample.work.kind == ExecutionKind::Decode)
                request->decode_by_batch[flight->requests.size()].observe(complete.sample.latency);
            accumulate_gpu(request->max_rank_gpu, complete.sample.max_rank_gpu);
            request->pending_execution.reset();
            request->execution_in_flight = false;
        }
        flight->retired_ns = complete.sample.latency.total_ns;
        record_service(*flight, scheduler);
        if (retiring_slot) retiring_.at(slot).reset();
    }

    void clear_on_fail() noexcept {
        for (auto& flight : active_) {
            if (!flight) continue;
            if (flight->kind == UnitKind::Control) discard_control_preview(*flight);
            for (const auto& request : flight->requests) request->execution_in_flight = false;
            flight.reset();
        }
        for (auto& flight : retiring_) {
            if (!flight) continue;
            for (const auto& request : flight->requests) request->execution_in_flight = false;
            flight.reset();
        }
    }

    [[nodiscard]] std::span<std::uint8_t> row_flags(std::size_t n) noexcept {
        return std::span(row_flags_).first(n);
    }

    [[nodiscard]] std::span<CommitDecision> commit_decisions(std::size_t n) noexcept {
        return std::span(commit_decisions_).first(n);
    }

    [[nodiscard]] std::span<CommitPreview> commit_preview(std::size_t n) noexcept {
        return std::span(commit_preview_).first(n);
    }

private:
    std::uint32_t max_compute_flights_ = 1;
    std::vector<std::optional<ComputeFlight>> active_;
    std::vector<std::optional<ComputeFlight>> retiring_;
    std::vector<std::uint8_t> row_flags_;
    std::vector<CommitDecision> commit_decisions_;
    std::vector<CommitPreview> commit_preview_;
};

} // namespace ninfer::runtime
