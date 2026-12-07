#include "retirement.h"

#include <utility>

namespace ninfer::context {

RetirementQueue::RetirementQueue(std::uint32_t track_count) {
    track_slots_[0].assign(track_count, 0);
    track_slots_[1].assign(track_count, 0);
}

void RetirementQueue::account(const SlotRef& slot, std::ptrdiff_t delta) noexcept {
    const std::size_t ti = tier_idx(slot.tier);
    if (delta > 0) {
        tier_bytes_[ti] += slot.bytes;
        if (slot.track_id == kStateTrackId) {
            ++state_slots_[ti];
        } else if (slot.track_id < track_slots_[ti].size()) {
            ++track_slots_[ti][slot.track_id];
        }
    } else {
        tier_bytes_[ti] = tier_bytes_[ti] >= slot.bytes ? (tier_bytes_[ti] - slot.bytes) : 0;
        if (slot.track_id == kStateTrackId) {
            if (state_slots_[ti] > 0) --state_slots_[ti];
        } else if (slot.track_id < track_slots_[ti].size() && track_slots_[ti][slot.track_id] > 0) {
            --track_slots_[ti][slot.track_id];
        }
    }
}

void RetirementQueue::enqueue(SlotRef slot, RetirementFence fence) {
    if (!slot.valid()) return;
    account(slot, +1);
    pending_.push_back(RetiringSlot{slot, fence});
}

void RetirementQueue::enqueue_row(TableRow row, RetirementFence fence) {
    if (row == kInvalidIndex) return;
    pending_rows_.push_back(RetiringRow{row, fence});
}

void RetirementQueue::enqueue_node_ref(NodeId node_id, DeferredRefKind kind, std::uint32_t index,
                                       RetirementFence fence) {
    if (node_id == kInvalidId) return;
    pending_refs_.push_back(RetiringNodeRef{node_id, kind, index, fence});
}

std::size_t RetirementQueue::drain_ready(CompletedEpochs completed,
                                         std::vector<SlotRef>& ready_slots,
                                         std::vector<TableRow>& ready_rows,
                                         std::vector<RetiringNodeRef>& ready_refs) {
    std::size_t released = 0;

    std::size_t write = 0;
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        if (completed.satisfies(pending_[i].fence)) {
            const SlotRef slot = pending_[i].slot;
            account(slot, -1);
            ready_slots.push_back(slot);
            ++released;
        } else {
            if (write != i) pending_[write] = pending_[i];
            ++write;
        }
    }
    pending_.resize(write);

    write = 0;
    for (std::size_t i = 0; i < pending_rows_.size(); ++i) {
        if (completed.satisfies(pending_rows_[i].fence)) {
            ready_rows.push_back(pending_rows_[i].row);
        } else {
            if (write != i) pending_rows_[write] = pending_rows_[i];
            ++write;
        }
    }
    pending_rows_.resize(write);

    write = 0;
    for (std::size_t i = 0; i < pending_refs_.size(); ++i) {
        if (completed.satisfies(pending_refs_[i].fence)) {
            ready_refs.push_back(pending_refs_[i]);
        } else {
            if (write != i) pending_refs_[write] = pending_refs_[i];
            ++write;
        }
    }
    pending_refs_.resize(write);

    return released;
}

} // namespace ninfer::context
