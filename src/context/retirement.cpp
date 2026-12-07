#include "retirement.h"

#include <stdexcept>
#include <utility>

namespace ninfer::context::detail {

RetirementTracker::RetirementTracker(ReleaseFn release_fn) : release_fn_(std::move(release_fn)) {}

std::size_t RetirementTracker::sum_bytes(const std::vector<SlotRef>& slots) noexcept {
    std::size_t total = 0;
    for (const auto& slot : slots) {
        if (slot.valid()) total += slot.bytes;
    }
    return total;
}

void RetirementTracker::release_slots(StorageTier tier, const std::vector<SlotRef>& slots) {
    for (const auto& slot : slots) {
        if (slot.valid()) release_fn_(tier, slot);
    }
}

void RetirementTracker::defer(StorageTier tier, std::vector<SlotRef> slots, RetirementFence fence) {
    const std::size_t bytes = sum_bytes(slots);
    if (bytes == 0) return;

    if (completed_.satisfies(fence)) {
        release_slots(tier, slots);
        return;
    }

    retiring_bytes_[tier_index(tier)] += bytes;
    pending_.push_back(PendingEntry{tier, std::move(slots), fence, bytes});
}

std::size_t RetirementTracker::advance(CompletedEpochs completed) {
    if (completed.compute_epoch < completed_.compute_epoch ||
        completed.pipeline_epoch < completed_.pipeline_epoch ||
        completed.transfer_epoch < completed_.transfer_epoch) {
        throw std::invalid_argument("CompletedEpochs must advance monotonically");
    }
    completed_ = completed;

    std::size_t freed_slots = 0;
    std::size_t i           = 0;
    while (i < pending_.size()) {
        if (completed_.satisfies(pending_[i].fence)) {
            auto entry  = std::move(pending_[i]);
            pending_[i] = std::move(pending_.back());
            pending_.pop_back();
            retiring_bytes_[tier_index(entry.tier)] -= entry.bytes;
            for (const auto& slot : entry.slots) {
                if (slot.valid()) {
                    release_fn_(entry.tier, slot);
                    ++freed_slots;
                }
            }
        } else {
            ++i;
        }
    }
    return freed_slots;
}

void RetirementTracker::quarantine(PeerId peer, StorageTier tier, std::vector<SlotRef> slots) {
    const std::size_t bytes = sum_bytes(slots);
    if (bytes == 0) return;
    quarantined_bytes_[tier_index(tier)] += bytes;
    quarantined_[peer].push_back(QuarantinedEntry{tier, std::move(slots), bytes});
}

std::size_t RetirementTracker::release_quarantined_peer(PeerId peer, RetirementFence fence) {
    const auto it = quarantined_.find(peer);
    if (it == quarantined_.end()) return 0;

    auto entries = std::move(it->second);
    quarantined_.erase(it);

    std::size_t released_entries = entries.size();
    for (auto& entry : entries) {
        quarantined_bytes_[tier_index(entry.tier)] -= entry.bytes;
        defer(entry.tier, std::move(entry.slots), fence);
    }
    return released_entries;
}

} // namespace ninfer::context::detail
