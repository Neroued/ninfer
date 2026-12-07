#pragma once

#include "flat_map.h"
#include "ninfer/context/types.h"
#include "ninfer/core/small_vector.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::context {

enum class LruKind : std::uint8_t {
    DeviceKv    = 0, // Evictable Device leaves (full tracks & any remaining windowed tracks)
    HostKv      = 1, // Evictable Host leaves (demoted KV or HostDirect tracks)
    DeviceState = 2, // Evictable Device StateImage checkpoints (decoupled from KV tree)
    HostState   = 3, // Evictable Host StateImage checkpoints
    DeviceSwa   = 4, // Unpinned Device windowed-SWA blocks (even on interior/active-full nodes)
    Count       = 5,
};

struct IntrusiveLruLinks {
    NodeId prev  = kInvalidId;
    NodeId next  = kInvalidId;
    bool in_list = false;
};

struct PrefixNode {
    NodeId id           = kInvalidId;
    NodeId parent_id    = kInvalidId;
    PrefixKey key{};
    std::uint32_t depth = 0; // 0-indexed logical block index
    std::uint32_t child_count = 0;

    // Per-track resident slots (size == track_count; invalid SlotRef means absent on that tier).
    SmallVector<SlotRef, 4> device_blocks;
    SmallVector<SlotRef, 4> host_blocks;

    // Decoupled StateImage checkpoint slots (strictly independent of KV block demotion!).
    SlotRef device_checkpoint{};
    SlotRef host_checkpoint{};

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

    // Amortized O(1) per-tier KV subtree & pin propagation for exact leaf-to-root eviction
    // decoupled across tiers (e.g. Device KV eviction independent of HostDirect/Host children)
    // and exact O(1) interior-node evictable_bytes accounting.
    std::uint32_t tier_kv_children[2]{0, 0};
    bool has_tier_subtree[2]{false, false};
    std::uint32_t pinned_children[2]{0, 0};
    bool subtree_blocked[2]{false, false};

    // Set automatically when child_count reaches fork_checkpoint_threshold.
    bool wants_checkpoint = false;

    // Intrusive O(1) links for all 5 decoupled LRU lists.
    IntrusiveLruLinks lru[static_cast<std::size_t>(LruKind::Count)]{};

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

    friend constexpr bool operator==(const ParentChildKey&, const ParentChildKey&) noexcept = default;
};

struct ParentChildHasher {
    using is_avalanching = void;

    std::size_t operator()(const ParentChildKey& k) const noexcept {
        std::uint64_t x = k.key.lo ^ (k.key.hi * 0x9E3779B97F4A7C15ULL) ^
                          (k.parent * 0xBF58476D1CE4E5B9ULL);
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
