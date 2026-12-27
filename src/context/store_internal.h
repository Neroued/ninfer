#pragma once

#include "flat_map.h"
#include "ninfer/context/store.h"
#include "radix_tree.h"
#include "retirement.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::context {

inline constexpr std::size_t tier_idx(StorageTier t) noexcept {
    return t == StorageTier::Device ? 0U : 1U;
}

inline constexpr std::uint64_t slot_loc_key(std::uint32_t slab_id,
                                            std::uint32_t slot_index) noexcept {
    return (static_cast<std::uint64_t>(slab_id) << 32) | static_cast<std::uint64_t>(slot_index);
}

struct SlotOwner {
    enum class Kind : std::uint8_t { NodeBlock, SeqTail, PinnedExternal };
    Kind kind                   = Kind::NodeBlock;
    std::uint64_t id            = kInvalidId; // NodeId or SequenceId
    std::uint32_t index         = 0;          // Node slot index or sequence logical block
    std::uint64_t copy_epoch    = 0;          // Pending snapshot must finish before reuse or D2H
};

struct NodeAccounted {
    std::size_t evictable_bytes[2]{0, 0};
    std::size_t quarantined_bytes[2]{0, 0};
    SmallVector<std::uint8_t, 4> track_cat[2]; // 0=none/pinned, 1=evictable, 2=quarantined
    std::uint32_t evictable_slab[2]{kInvalidIndex, kInvalidIndex};
    std::uint8_t state_cat[2]{0, 0};           // 0=none/pinned, 1=evictable, 2=quarantined
};

struct TierAccounting {
    std::size_t evictable_bytes   = 0;
    std::size_t quarantined_bytes = 0;
    std::vector<std::size_t> evictable_track_pages;
    std::vector<std::size_t> quarantined_track_pages;
    std::size_t evictable_state_slots   = 0;
    std::size_t quarantined_state_slots = 0;
};

struct RemoteLease {
    ReaderLeaseId id = kInvalidId;
    PeerId peer{};
    StorageTier tier    = StorageTier::Device;
    bool pin_host_tier  = false;
    std::vector<NodeId> node_ids;
    // Zero-copy transferred tail KV blocks + private terminal StateImage (non-relocatable).
    std::vector<SlotRef> ephemeral_slots;
    std::size_t ephemeral_bytes = 0;
    bool quarantined            = false;
};

struct ActiveMigration {
    MigrationId id       = kInvalidId;
    NodeId node_id       = kInvalidId;
    MigrationTarget kind = MigrationTarget::PagedBlock;
    bool to_host         = true;
    SmallVector<SlotRef, 4> staged_blocks;
    SlotRef staged_state{};
};

struct TailQueue {
    std::vector<SlotRef> data;
    std::size_t head = 0;

    [[nodiscard]] std::size_t size() const noexcept { return data.size() - head; }
    [[nodiscard]] bool empty() const noexcept { return head >= data.size(); }
    SlotRef& operator[](std::size_t i) noexcept { return data[head + i]; }
    const SlotRef& operator[](std::size_t i) const noexcept { return data[head + i]; }
    SlotRef& front() noexcept { return data[head]; }
    SlotRef& back() noexcept { return data.back(); }

    void push_back(SlotRef s) { data.push_back(s); }
    void pop_back() noexcept {
        if (data.size() > head) data.pop_back();
        if (head == data.size()) {
            data.clear();
            head = 0;
        }
    }
    SlotRef pop_front() noexcept {
        const SlotRef s = data[head++];
        if (head == data.size()) {
            data.clear();
            head = 0;
        } else if (head >= 64U && head * 2U >= data.size()) {
            data.erase(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(head));
            head = 0;
        }
        return s;
    }
};

struct SequenceRecord {
    SequenceId id  = kInvalidId;
    TableRow row   = kInvalidIndex;
    bool importing = false; // Blocks retract_waterline Level-3 relocation during PD import I/O

    std::vector<NodeId> pinned_nodes;
    // Sealed page count. For shifted tracks the current frontier stays at tail_blocks.front().
    SmallVector<std::uint32_t, 4> published_track_blocks;
    SmallVector<std::uint32_t, 4> track_window_begin;
    SmallVector<TailQueue, 4> tail_blocks;

    SlotRef state_slot{};
    NodeId borrowed_checkpoint_node = kInvalidId;
    bool state_shared_immutable     = false;

    NodeId host_promote_pin = kInvalidId;

    enum class StateDemand { InPlace, OptionalFreeze, Required };

    [[nodiscard]] StateDemand state_demand(StateStepAction action,
                                           bool speculative) const noexcept {
        if (!state_slot.valid() || state_shared_immutable || speculative)
            return StateDemand::Required;
        return action == StateStepAction::CowFreezeSource ? StateDemand::OptionalFreeze
                                                          : StateDemand::InPlace;
    }

    struct StepBorrowPin {
        std::uint64_t step_id         = 0;
        NodeId primary                = kInvalidId;
        NodeId secondary              = kInvalidId;
        SlotRef rollback_src{};
        SlotRef rollback_dst{};
        bool restore_shared_immutable = false;
        bool froze_source             = false;
    };
    SmallVector<StepBorrowPin, 4> pending_step_borrows;

    struct StagedCaptureSlot {
        std::uint64_t step_id = 0;
        SlotRef slot{};
    };
    SmallVector<StagedCaptureSlot, 4> pending_frozen_captures;
    SmallVector<StagedCaptureSlot, 4> pending_spec_captures;
};

struct TierPools {
    ChunkArena arena;
    std::vector<std::unique_ptr<PagedSlabPool>> track_pools;
    std::unique_ptr<StatePool> state_pool;
    // Reverse ownership map per track_id for O(1) bounded waterline tail relocation.
    std::vector<FlatMap<std::uint64_t, SlotOwner>> slot_owners;

    TierPools(std::size_t arena_bytes, std::uint32_t track_count)
        : arena(arena_bytes), track_pools(track_count), slot_owners(track_count) {}
};

struct ContextStore::Impl {
    CompiledContextSchema schema;
    ContextStoreConfig config;

    std::size_t effective_device_bytes = 0;
    std::size_t effective_host_bytes   = 0;

    std::unique_ptr<TierPools> device_tier;
    std::unique_ptr<TierPools> host_tier;

    // Physical slot layout shared by all radix nodes and both tiers.
    SmallVector<std::uint32_t, 4> node_slot_tracks;
    SmallVector<std::uint32_t, 4> template_slot;

    [[nodiscard]] std::uint32_t seal_delay(std::uint32_t track) const noexcept {
        return template_slot[track] != kInvalidIndex ? 1U : 0U;
    }

    FlatMap<NodeId, PrefixNode> nodes;
    FlatMap<ParentChildKey, NodeId, ParentChildHasher> children_index;
    FlatMap<NodeId, NodeAccounted> accounted;
    NodeLruList lrus[static_cast<std::size_t>(LruKind::Count)];
    TierAccounting stats[2];

    FlatMap<SequenceId, SequenceRecord> sequences;
    std::vector<TableRow> free_table_rows;

    FlatMap<ReaderLeaseId, RemoteLease> leases;
    FlatMap<MigrationId, ActiveMigration> migrations;
    // A KV migration stages all missing tracks of one node together. State is independent.
    std::array<std::unordered_map<NodeId, MigrationId>, 2> promotions;

    auto& promotion_index(MigrationTarget target) noexcept {
        return promotions[static_cast<std::size_t>(target)];
    }

    // A missing cursor starts at the LRU head. An invalid leaf marks an exhausted list.
    struct DemoteCursor {
        NodeId leaf;
        NodeId next;
    };

    std::array<std::optional<DemoteCursor>, 2> demote_cursors;

    auto& demote_cursor(LruKind kind) noexcept {
        return demote_cursors[kind == LruKind::AnchorKvDev ? 1 : 0];
    }

    RetirementQueue retirement;
    CompletedEpochs completed_epochs{};
    std::uint64_t allocation_epoch = 0;

    std::vector<PrefixDelta> delta_ring;
    std::uint64_t next_delta_seq   = 1;
    std::uint64_t oldest_delta_seq = 1;

    std::uint64_t access_clock      = 0;
    NodeId next_node_id             = 1;
    SequenceId next_seq_id          = 1;
    ReaderLeaseId next_lease_id     = 1;
    std::size_t ephemeral_export_bytes[2]{0, 0};
    MigrationId next_migration_id   = 1;

    Impl(CompiledContextSchema s, ContextStoreConfig cfg);

    [[nodiscard]] TierPools& tier_pools(StorageTier tier) noexcept {
        return tier == StorageTier::Device ? *device_tier : *host_tier;
    }

    [[nodiscard]] const TierPools& tier_pools(StorageTier tier) const noexcept {
        return tier == StorageTier::Device ? *device_tier : *host_tier;
    }

    [[nodiscard]] bool owns_block(std::uint32_t logical_block_index) const noexcept {
        return (logical_block_index % config.cp_size) == config.cp_rank;
    }

    [[nodiscard]] StorageTier native_tier_for_track(std::uint32_t track_id) const noexcept {
        return schema.paged_tracks[track_id].spec.residency == TrackResidency::HostDirect
                   ? StorageTier::Host
                   : StorageTier::Device;
    }

    [[nodiscard]] bool is_windowed_track(std::uint32_t track_id) const noexcept {
        return schema.paged_tracks[track_id].spec.sliding_window_blocks > 0;
    }

    // A durable fork requires a checkpoint. Discarding an unreachable template
    // cannot invalidate deeper hits, which use the successor's sealed page.
    [[nodiscard]] bool reclaimable_aux(const PrefixNode& n, std::size_t slot) const noexcept {
        if (slot >= schema.track_count()) {
            return schema.has_durable_state && !n.device_checkpoint.valid() &&
                   !n.host_checkpoint.valid() && !n.migrating_state_to_dev &&
                   !n.migrating_state_to_host;
        }
        return is_windowed_track(static_cast<std::uint32_t>(slot)) && !n.track_active_refs[slot];
    }

    void record_delta(PrefixDeltaKind kind, StorageTier tier, const PrefixNode& node);
    void register_slot_owner(SlotRef slot, SlotOwner owner);
    std::uint64_t unregister_slot_owner(SlotRef slot);
    void free_unowned_slot(SlotRef slot);
    void free_slot_immediately(SlotRef slot);
    void retire_slot(SlotRef slot, RetirementFence fence);
    void retire_table_row(TableRow row, RetirementFence fence);
    void apply_node_ref_release(NodeId nid, DeferredRefKind kind, std::uint32_t index);
    void retire_node_ref(NodeId nid, DeferredRefKind kind, std::uint32_t index,
                         RetirementFence fence);
    std::optional<SlotRef> alloc_track_slot_raw(StorageTier tier, std::uint32_t track_id);
    std::optional<SlotRef> alloc_state_slot_raw(StorageTier tier);
    void emit_page_write(ContextStepPatch* patch, TableRow row, std::uint32_t track_id,
                         std::uint32_t logical_page, SlotRef slot) const;
    void refresh_node(NodeId id);
    void maybe_prune_empty_node(NodeId id);
    void touch_node_lrus(NodeId id, bool update_clock = true);
    TableRow ensure_table_row(SequenceRecord& seq);
    BlockPublishResult publish_block(SequenceRecord& seq, std::uint32_t depth, PrefixKey key,
                                     RetirementFence fence, ContextStepPatch* patch,
                                     KvProvenance provenance,
                                     std::span<const std::uint32_t> import_limits = {});
    [[nodiscard]] bool tip_intact(const std::vector<NodeId>& path, std::uint32_t length,
                                  bool allow_host_hit) const;
    [[nodiscard]] TierCapacity build_tier_capacity(StorageTier tier) const;
    void account_ephemeral_quarantine(const RemoteLease& lease, bool add) noexcept;

    // Implemented in store_eviction.cpp:
    std::size_t drop_node_kv_tier(NodeId id, StorageTier tier, RetirementFence fence,
                                  bool emit_delta, bool use_node_fence = false);
    std::size_t drop_node_state_tier(NodeId id, StorageTier tier, RetirementFence fence,
                                     bool use_node_fence = false);
    std::size_t drop_node_aux(NodeId id, RetirementFence fence, bool use_node_fence = false);
    std::size_t evict_impl(StorageTier tier, std::size_t target_bytes,
                           std::span<const NodeId> excluded_nodes, RetirementFence fence,
                           bool for_allocation = false, bool prefer_state_slot = false);
    void notify_sequences_of_relocation(NodeId node_id, std::uint32_t track_id, std::uint32_t depth,
                                        SlotRef new_slot, ContextStepPatch& patch) const;
    std::size_t retract_waterline_impl(StorageTier tier, std::size_t min_gap_bytes,
                                       ContextStepPatch& patch, RetirementFence fence,
                                       std::optional<RetirementFence> evict_fence = std::nullopt);

    // Implemented in store_migration.cpp:
    [[nodiscard]] std::vector<DemoteCandidate>
    pick_demote_candidates_impl(std::size_t max_bytes, std::size_t max_kv_batch_blocks,
                                bool allow_cold_sparse_state);
};

inline void append_patch(ContextStepPatch& dst, const ContextStepPatch& src) {
    dst.device_page_writes.insert(dst.device_page_writes.end(), src.device_page_writes.begin(),
                                  src.device_page_writes.end());
    dst.host_page_writes.insert(dst.host_page_writes.end(), src.host_page_writes.begin(),
                                src.host_page_writes.end());
    dst.state_bindings.insert(dst.state_bindings.end(), src.state_bindings.begin(),
                              src.state_bindings.end());
    dst.record_ops.insert(dst.record_ops.end(), src.record_ops.begin(), src.record_ops.end());
}

inline CheckpointTier max_ckpt_tier(CheckpointTier a, CheckpointTier b) noexcept {
    return static_cast<std::uint8_t>(a) >= static_cast<std::uint8_t>(b) ? a : b;
}

} // namespace ninfer::context
