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

std::size_t RetirementQueue::drain_ready(CompletedEpochs completed,
                                         std::vector<SlotRef>& ready_out) {
    std::size_t released = 0;
    std::size_t write    = 0;
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        if (completed.satisfies(pending_[i].fence)) {
            const SlotRef slot = pending_[i].slot;
            account(slot, -1);
            ready_out.push_back(slot);
            ++released;
        } else {
            if (write != i) pending_[write] = pending_[i];
            ++write;
        }
    }
    pending_.resize(write);
    return released;
}

} // namespace ninfer::context
