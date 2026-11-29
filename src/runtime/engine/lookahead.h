#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime {

// Authoritative recurrent-state double-slot tag per live row (GDN / KDA).
// While step k (slot 0 -> writes SlotB) completes and optimistic step k+1 (slot 1 -> reads SlotB,
// writes SlotA) runs on GPU, step k's finalized recurrent state in SlotB remains 100% read-only
// and intact so EOS rollback / checkpoint capture never sees corrupted step-(k+1) state!
enum class RecurrentStateSlot : std::uint8_t {
    SlotA = 0,
    SlotB = 1,
};

struct LookaheadRowState {
    std::uint64_t request_id    = 0;
    std::uint32_t kv_frontier   = 0; // Committed KV token length
    std::uint32_t kv_capacity   = 0; // Preallocated KV token capacity (need >= kv_frontier + 2)
    RecurrentStateSlot authoritative_state = RecurrentStateSlot::SlotA;
    bool stopped                = false;
};

struct LookaheadFlight {
    std::uint64_t step_id   = 0;
    std::uint8_t slot       = 0; // Ping-pong egress/cursor slot in {0, 1}
    bool optimistic         = false;
    bool discard_on_complete = false;
    std::uint64_t batch_signature = 0;
};

struct LookaheadCommitOutcome {
    std::uint64_t step_id = 0;
    std::uint8_t slot     = 0;
    bool discarded        = false; // True when this was a rolled-back optimistic step k+1
    bool triggered_rollback = false; // True when EOS/stop/budget on step k invalidated in-flight k+1
    std::vector<std::uint64_t> committed_requests;
    std::vector<std::uint64_t> finished_requests; // Hit EOS/stop/budget on this committed step
};

// Host controller for Single-Graph Double-Slot Async Lookahead (Depth = 1).
// Guarantees:
//  - At most 2 flights in-flight simultaneously (step k in slot s, optimistic step k+1 in slot s^1),
//    using STRICTLY 1 `cudaGraphExec_t` per bucket (slot selected via device `LookaheadDeviceControl`).
//  - Safe transitions across Prefill->Decode, EOS early stop (1-token discard + KV rollback +
//    untouched recurrent state slot), cancel, preemption, dynamic batch insert, KV headroom exhaustion,
//    and variable-length speculative acceptance (falls back cleanly to depth-0 host-control overlap).
class LookaheadPipeline {
public:
    enum class State : std::uint8_t {
        Idle      = 0, // 0 flights in flight
        Primed    = 1, // 1 flight in flight (slot s)
        Pipelined = 2, // 2 flights in flight (slot s and optimistic slot s^1)
        Draining  = 3, // Mutation/EOS/cancel/preempt requested; waiting for in-flight flights to retire
    };

    LookaheadPipeline() = default;

    // Resets pipeline with a freshly bound Decode batch (call only when Idle / after drain).
    void bind_batch(std::uint64_t batch_signature, std::span<const LookaheadRowState> rows) {
        if (!in_flight_.empty())
            throw std::logic_error("LookaheadPipeline::bind_batch requires drained pipeline");
        batch_signature_ = batch_signature;
        rows_.assign(rows.begin(), rows.end());
        next_slot_       = 0;
        draining_        = false;
    }

    // Updates preallocated KV capacity after host page-table growth (safe anytime).
    void update_kv_capacity(std::size_t row_index, std::uint32_t new_capacity) {
        rows_.at(row_index).kv_capacity = new_capacity;
    }

    // Signals any batch membership change (Prefill->Decode handoff, dynamic insert, cancel,
    // preemption). Prevents any new optimistic lookahead launch until in-flight step(s) drain.
    // If `discard_optimistic` is true (e.g. hard cancel/preempt), any in-flight optimistic k+1
    // flight is also marked discard-on-complete immediately.
    void request_drain(bool discard_optimistic = false) noexcept {
        if (in_flight_.empty()) {
            draining_ = false;
            return;
        }
        draining_ = true;
        if (discard_optimistic) {
            for (auto& f : in_flight_) {
                if (f.optimistic) f.discard_on_complete = true;
            }
        }
    }

    [[nodiscard]] State state() const noexcept {
        if (in_flight_.empty()) return State::Idle;
        if (draining_) return State::Draining;
        return in_flight_.size() >= 2U ? State::Pipelined : State::Primed;
    }

    [[nodiscard]] std::size_t in_flight_count() const noexcept { return in_flight_.size(); }
    [[nodiscard]] bool is_drained() const noexcept { return in_flight_.empty(); }
    [[nodiscard]] std::span<const LookaheadRowState> rows() const noexcept { return rows_; }

    // True iff the host may immediately launch the next step into the SINGLE captured Graph.
    //  - `fixed_width_decode`: false for variable-length speculative verification (forces depth-0).
    //  - `batch_signature`: must match bound batch; mismatch requires drain + re-bind first.
    [[nodiscard]] bool can_launch_next(std::uint64_t batch_signature,
                                       bool fixed_width_decode = true) const noexcept {
        if (draining_ || rows_.empty() || batch_signature != batch_signature_) return false;
        const std::size_t max_depth = fixed_width_decode ? 2U : 1U;
        if (in_flight_.size() >= max_depth) return false;

        // Launching depth-1 optimistic step requires >= 2 preallocated KV tokens ahead of the
        // current committed frontier on every active row (1 for in-flight step k, 1 for k+1).
        const std::uint32_t required_ahead = static_cast<std::uint32_t>(in_flight_.size() + 1U);
        bool any_active                    = false;
        for (const auto& r : rows_) {
            if (r.stopped) continue;
            any_active = true;
            if (r.kv_capacity < r.kv_frontier + required_ahead) return false;
        }
        return any_active;
    }

    // Records a GPU Graph launch (depth 0 -> Primed; depth 1 -> Pipelined optimistic).
    [[nodiscard]] LookaheadFlight record_launch(std::uint64_t step_id,
                                                std::uint64_t batch_signature,
                                                bool fixed_width_decode = true) {
        if (!can_launch_next(batch_signature, fixed_width_decode))
            throw std::logic_error("LookaheadPipeline::record_launch precondition violated");
        LookaheadFlight f;
        f.step_id         = step_id;
        f.slot            = next_slot_;
        f.optimistic      = !in_flight_.empty();
        f.batch_signature = batch_signature;
        next_slot_ ^= 1U;
        in_flight_.push_back(f);
        return f;
    }

    // Completes the oldest in-flight step in FIFO stream order.
    // `row_finished[r]` is true if row r hit EOS, stop string, or max_tokens on this step.
    // If ANY row finishes while optimistic step k+1 is already in flight:
    //  - Marks step k+1 as `discard_on_complete = true` and enters `Draining`.
    //  - Preserves each row's step-k authoritative recurrent slot (SlotB for slot 0, SlotA for
    //    slot 1) untouched even after step k+1 finishes writing the opposite slot!
    [[nodiscard]] LookaheadCommitOutcome
    complete_oldest(std::span<const bool> row_finished) {
        if (in_flight_.empty())
            throw std::logic_error("LookaheadPipeline::complete_oldest with empty queue");
        if (row_finished.size() != rows_.size())
            throw std::invalid_argument("LookaheadPipeline::complete_oldest row count mismatch");

        const LookaheadFlight f = in_flight_.front();
        in_flight_.pop_front();

        LookaheadCommitOutcome out;
        out.step_id = f.step_id;
        out.slot    = f.slot;

        if (f.discard_on_complete) {
            // Rolled-back optimistic step k+1: do NOT advance kv_frontier or authoritative_state!
            // Step k's recurrent state slot was read-only during k+1 and remains 100% intact.
            out.discarded = true;
            ++total_rollbacks_;
            if (in_flight_.empty()) draining_ = false;
            return out;
        }

        // Commit step k: advance kv_frontier by 1 and flip authoritative recurrent slot.
        // Slot 0 step reads SlotA -> writes SlotB; Slot 1 step reads SlotB -> writes SlotA.
        const RecurrentStateSlot written_slot =
            (f.slot == 0U) ? RecurrentStateSlot::SlotB : RecurrentStateSlot::SlotA;
        bool any_finished = false;
        for (std::size_t i = 0; i < rows_.size(); ++i) {
            auto& r = rows_[i];
            if (r.stopped) continue;
            r.kv_frontier += 1U;
            r.authoritative_state = written_slot;
            out.committed_requests.push_back(r.request_id);
            if (row_finished[i]) {
                r.stopped    = true;
                any_finished = true;
                out.finished_requests.push_back(r.request_id);
            }
        }
        ++total_committed_steps_;

        if (any_finished && !in_flight_.empty()) {
            // Invalidate already-queued optimistic step k+1 so its tentative token is discarded
            // and kv_frontier / authoritative_state stay cleanly at step k!
            for (auto& pending : in_flight_) pending.discard_on_complete = true;
            draining_              = true;
            out.triggered_rollback = true;
        }
        if (in_flight_.empty()) draining_ = false;
        return out;
    }

    [[nodiscard]] std::uint64_t total_committed_steps() const noexcept {
        return total_committed_steps_;
    }
    [[nodiscard]] std::uint64_t total_rollbacks() const noexcept { return total_rollbacks_; }

private:
    std::uint64_t batch_signature_ = 0;
    std::vector<LookaheadRowState> rows_;
    std::deque<LookaheadFlight> in_flight_;
    std::uint8_t next_slot_              = 0;
    bool draining_                       = false;
    std::uint64_t total_committed_steps_ = 0;
    std::uint64_t total_rollbacks_       = 0;
};

} // namespace ninfer::runtime
