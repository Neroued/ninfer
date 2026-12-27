#pragma once

#include "flat_map.h"
#include "ninfer/context/types.h"
#include "ninfer/core/small_vector.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::context {

// 14 logical intrusive LRU buckets mapped onto 5 mutually exclusive per-node link slots
// (0 extra link bytes per PrefixNode!):
//   Slot 0: DeviceKv | DeadTailKvDev | AnchorKvDev
//   Slot 1: HostKv   | DeadTailKvHost | AnchorKvHost
//   Slot 2: DevStateBacked | DevStateCold | DevStateWarm | DevStateAnchor
//   Slot 3: HostStateCold  | HostStateWarm | HostStateAnchor
//   Slot 4: DeviceAux (expired SWA and unneeded frontier templates)
enum class LruKind : std::uint8_t {
    DeviceKv        = 0,
    DeadTailKvDev   = 1,
    AnchorKvDev     = 2,
    HostKv          = 3,
    DeadTailKvHost  = 4,
    AnchorKvHost    = 5,
    DevStateBacked  = 6,
    DevStateCold    = 7,
    DevStateWarm    = 8,
    DevStateAnchor  = 9,
    HostStateCold   = 10,
    HostStateWarm   = 11,
    HostStateAnchor = 12,
    DeviceAux       = 13,
    Count           = 14,
};

inline constexpr std::size_t kLruSlotCount = 5;
inline constexpr std::uint8_t kNoLruKind   = 0xFFu;

[[nodiscard]] constexpr std::size_t lru_slot_of(LruKind kind) noexcept {
    switch (kind) {
    case LruKind::DeviceKv:
    case LruKind::DeadTailKvDev:
    case LruKind::AnchorKvDev: return 0;
    case LruKind::HostKv:
    case LruKind::DeadTailKvHost:
    case LruKind::AnchorKvHost: return 1;
    case LruKind::DevStateBacked:
    case LruKind::DevStateCold:
    case LruKind::DevStateWarm:
    case LruKind::DevStateAnchor: return 2;
    case LruKind::HostStateCold:
    case LruKind::HostStateWarm:
    case LruKind::HostStateAnchor: return 3;
    case LruKind::DeviceAux: return 4;
    default: return 0;
    }
}

struct IntrusiveLruLinks {
    NodeId prev  = kInvalidId;
    NodeId next  = kInvalidId;
    bool in_list = false;
};

struct PrefixNode {
    NodeId id                 = kInvalidId;
    NodeId parent_id          = kInvalidId;
    PrefixKey key{};
    KvProvenance provenance   = KvProvenance::Exact;
    std::uint32_t depth       = 0; // 0-indexed logical block index
    std::uint32_t child_count = 0;

    // First one sealed page per track (depth - 1 for shifted tracks, depth otherwise),
    // then one immutable depth-page template per shifted track. Never map templates directly.
    // Both tiers use the same slot ordering, including holes for nonlocal CP pages.
    SmallVector<SlotRef, 4> device_blocks;
    SmallVector<SlotRef, 4> host_blocks;

    // Decoupled StateImage checkpoint slots.
    SlotRef device_checkpoint{};
    SlotRef host_checkpoint{};
    CheckpointScope device_ckpt_scope = CheckpointScope::None;
    CheckpointScope host_ckpt_scope   = CheckpointScope::None;

    [[nodiscard]] bool can_publish(CheckpointScope scope) const noexcept {
        return scope != CheckpointScope::None &&
               (provenance == KvProvenance::Exact || scope != CheckpointScope::FullExact) &&
               scope >= device_ckpt_scope && scope >= host_ckpt_scope && !migrating_state_to_host &&
               !migrating_state_to_dev;
    }

    [[nodiscard]] bool device_checkpoint_pinned() const noexcept {
        return state_active_refs || remote_readers[0] || quarantined_readers[0];
    }

    // Checkpoint retention metadata (O(1) tiered LRU classification, zero solver).
    CheckpointTier ckpt_tier          = CheckpointTier::SparseStride;
    std::uint16_t ckpt_hit_count      = 0;
    std::uint64_t last_access_tick    = 0;
    // Highest compute epoch that wrote or held a reference to this node's device slots.
    std::uint64_t last_compute_epoch  = 0;

    // Per-track active sequence pins (allows unpinning expired Paged SWA while Full KV stays live).
    SmallVector<std::uint32_t, 4> track_active_refs;
    std::uint32_t total_track_active_refs = 0;
    std::uint32_t state_active_refs       = 0;

    // Remote PD reader pins and disconnected-peer quarantine counts per tier [0=Device, 1=Host].
    std::uint32_t remote_readers[2]{0, 0};
    std::uint32_t quarantined_readers[2]{0, 0};

    // In-flight migration guards (independent for KV blocks vs State checkpoint).
    bool migrating_kv_to_host    = false;
    bool migrating_kv_to_device  = false;
    bool migrating_state_to_host = false;
    bool migrating_state_to_dev  = false;

    // Amortized O(1) per-tier KV subtree & pin propagation for exact leaf-to-root eviction.
    std::uint32_t tier_kv_children[2]{0, 0};
    bool has_tier_subtree[2]{false, false};
    std::uint32_t pinned_children[2]{0, 0};
    bool subtree_blocked[2]{false, false};

    // Set automatically when child_count reaches fork_checkpoint_threshold.
    bool wants_checkpoint = false;

    // Intrusive O(1) links across 5 mutually exclusive slots covering all 14 LRU buckets.
    IntrusiveLruLinks lru[kLruSlotCount]{};
    std::uint8_t lru_kind[kLruSlotCount]{kNoLruKind, kNoLruKind, kNoLruKind, kNoLruKind,
                                         kNoLruKind};

    [[nodiscard]] bool has_any_device_block() const noexcept {
        for (const auto& s : device_blocks) {
            if (s.valid()) return true;
        }
        return false;
    }

    [[nodiscard]] bool has_any_host_block() const noexcept {
        for (const auto& s : host_blocks) {
            if (s.valid()) return true;
        }
        return false;
    }

    [[nodiscard]] bool has_any_storage() const noexcept {
        return has_any_device_block() || has_any_host_block() || device_checkpoint.valid() ||
               host_checkpoint.valid();
    }
};

struct ParentChildKey {
    NodeId parent = kInvalidId;
    PrefixKey key{};
    KvProvenance provenance = KvProvenance::Exact;

    friend constexpr bool operator==(const ParentChildKey&, const ParentChildKey&) noexcept = default;
};

struct ParentChildHasher {
    using is_avalanching = void;

    std::size_t operator()(const ParentChildKey& k) const noexcept {
        std::uint64_t x = k.key.lo ^ (k.key.hi * 0x9E3779B97F4A7C15ULL) ^
                          (k.parent * 0xBF58476D1CE4E5B9ULL) ^
                          static_cast<std::uint64_t>(k.provenance);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<std::size_t>(x ^ (x >> 31));
    }
};

// Pure O(1) intrusive doubly-linked LRU list over PrefixNode storage.
class NodeLruList {
public:
    NodeLruList() = default;

    void push_back(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind);
    void remove(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind);
    void touch(FlatMap<NodeId, PrefixNode>& nodes, NodeId id, LruKind kind);

    [[nodiscard]] NodeId head() const noexcept { return head_; }
    [[nodiscard]] NodeId tail() const noexcept { return tail_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

private:
    NodeId head_      = kInvalidId;
    NodeId tail_      = kInvalidId;
    std::size_t size_ = 0;
};

} // namespace ninfer::context
