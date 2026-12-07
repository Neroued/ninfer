#pragma once

#include "ninfer/context/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::context {

struct RetiringSlot {
    SlotRef slot;
    RetirementFence fence{};
};

struct RetiringRow {
    TableRow row = kInvalidIndex;
    RetirementFence fence{};
};

enum class DeferredRefKind : std::uint8_t {
    TrackActive,
    StateActive,
    RemoteReader,
    QuarantinedReader,
};

struct RetiringNodeRef {
    NodeId node_id       = kInvalidId;
    DeferredRefKind kind = DeferredRefKind::TrackActive;
    std::uint32_t index  = 0;
    RetirementFence fence{};
};

class RetirementQueue {
public:
    explicit RetirementQueue(std::uint32_t track_count);

    void enqueue(SlotRef slot, RetirementFence fence);
    void enqueue_row(TableRow row, RetirementFence fence);
    void enqueue_node_ref(NodeId node_id, DeferredRefKind kind, std::uint32_t index,
                          RetirementFence fence);

    std::size_t drain_ready(CompletedEpochs completed, std::vector<SlotRef>& ready_slots,
                            std::vector<TableRow>& ready_rows,
                            std::vector<RetiringNodeRef>& ready_refs);

    [[nodiscard]] std::size_t pending_count() const noexcept { return pending_.size(); }
    [[nodiscard]] std::size_t pending_bytes(StorageTier tier) const noexcept {
        return tier_bytes_[tier_idx(tier)];
    }
    [[nodiscard]] std::size_t pending_track_slots(StorageTier tier,
                                                  std::uint32_t track_id) const noexcept {
        const auto& v = track_slots_[tier_idx(tier)];
        return track_id < v.size() ? v[track_id] : 0;
    }
    [[nodiscard]] std::size_t pending_state_slots(StorageTier tier) const noexcept {
        return state_slots_[tier_idx(tier)];
    }

private:
    static constexpr std::size_t tier_idx(StorageTier t) noexcept {
        return t == StorageTier::Device ? 0U : 1U;
    }

    void account(const SlotRef& slot, std::ptrdiff_t delta) noexcept;

    std::vector<RetiringSlot> pending_;
    std::vector<RetiringRow> pending_rows_;
    std::vector<RetiringNodeRef> pending_refs_;
    std::size_t tier_bytes_[2]{0, 0};
    std::vector<std::size_t> track_slots_[2];
    std::size_t state_slots_[2]{0, 0};
};

} // namespace ninfer::context
