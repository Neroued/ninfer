#pragma once

#include "ninfer/context/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace ninfer::context::detail {

[[nodiscard]] constexpr RetirementFence merge_fence(RetirementFence a, RetirementFence b) noexcept {
    return {
        a.compute_epoch > b.compute_epoch ? a.compute_epoch : b.compute_epoch,
        a.pipeline_epoch > b.pipeline_epoch ? a.pipeline_epoch : b.pipeline_epoch,
        a.transfer_epoch > b.transfer_epoch ? a.transfer_epoch : b.transfer_epoch,
    };
}

class RetirementTracker {
public:
    using ReleaseFn = std::function<void(StorageTier, SlotRef)>;

    explicit RetirementTracker(ReleaseFn release_fn);

    void defer(StorageTier tier, std::vector<SlotRef> slots, RetirementFence fence);
    std::size_t advance(CompletedEpochs completed);

    void quarantine(PeerId peer, StorageTier tier, std::vector<SlotRef> slots);
    std::size_t release_quarantined_peer(PeerId peer, RetirementFence fence);

    [[nodiscard]] CompletedEpochs completed() const noexcept { return completed_; }

    [[nodiscard]] std::size_t retiring_bytes(StorageTier tier) const noexcept {
        return retiring_bytes_[tier_index(tier)];
    }

    [[nodiscard]] std::size_t quarantined_bytes(StorageTier tier) const noexcept {
        return quarantined_bytes_[tier_index(tier)];
    }

    [[nodiscard]] std::size_t pending_entry_count() const noexcept { return pending_.size(); }

private:
    struct PendingEntry {
        StorageTier tier = StorageTier::Device;
        std::vector<SlotRef> slots;
        RetirementFence fence;
        std::size_t bytes = 0;
    };

    struct QuarantinedEntry {
        StorageTier tier = StorageTier::Device;
        std::vector<SlotRef> slots;
        std::size_t bytes = 0;
    };

    static constexpr std::size_t tier_index(StorageTier tier) noexcept {
        return tier == StorageTier::Device ? 0 : 1;
    }

    static std::size_t sum_bytes(const std::vector<SlotRef>& slots) noexcept;
    void release_slots(StorageTier tier, const std::vector<SlotRef>& slots);

    ReleaseFn release_fn_;
    CompletedEpochs completed_{};
    std::vector<PendingEntry> pending_;
    std::map<PeerId, std::vector<QuarantinedEntry>> quarantined_;
    std::array<std::size_t, 2> retiring_bytes_{0, 0};
    std::array<std::size_t, 2> quarantined_bytes_{0, 0};
};

} // namespace ninfer::context::detail
