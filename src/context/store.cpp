#include "ninfer/context/store.h"

#include "flat_map.h"
#include "radix_tree.h"
#include "retirement.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::context {
namespace {

constexpr std::size_t tier_idx(StorageTier t) noexcept { return t == StorageTier::Device ? 0U : 1U; }

constexpr std::uint64_t slot_loc_key(std::uint32_t slab_id, std::uint32_t slot_index) noexcept {
    return (static_cast<std::uint64_t>(slab_id) << 32) | static_cast<std::uint64_t>(slot_index);
}

struct SlotOwner {
    enum class Kind : std::uint8_t { NodeBlock, SeqTail };
    Kind kind                   = Kind::NodeBlock;
    std::uint64_t id            = kInvalidId; // NodeId or SequenceId
    std::uint32_t logical_block = 0;
};

struct NodeAccounted {
    std::size_t evictable_bytes[2]{0, 0};
    std::size_t quarantined_bytes[2]{0, 0};
    SmallVector<std::uint8_t, 4> track_cat[2]; // 0=none/pinned, 1=evictable, 2=quarantined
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
    StorageTier tier = StorageTier::Device;
    std::vector<NodeId> node_ids;
    bool quarantined = false;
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
    SequenceId id = kInvalidId;
    TableRow row  = kInvalidIndex;

    std::vector<NodeId> pinned_nodes;
    SmallVector<std::uint32_t, 4> published_track_blocks;
    SmallVector<std::uint32_t, 4> track_window_begin;
    SmallVector<TailQueue, 4> tail_blocks;

    SlotRef state_slot{};
    NodeId borrowed_checkpoint_node = kInvalidId;
    bool state_shared_immutable     = false;

    NodeId host_promote_pin = kInvalidId;

    struct StepBorrowPin {
        std::uint64_t step_id  = 0;
        NodeId primary         = kInvalidId;
        NodeId secondary       = kInvalidId;
        SlotRef rollback_src{};
        SlotRef rollback_dst{};
        bool restore_shared_immutable = false;
    };
    SmallVector<StepBorrowPin, 4> pending_step_borrows;
};

struct TierPools {
    ChunkArena arena;
    std::vector<std::unique_ptr<PagedSlabPool>> track_pools;
    std::unique_ptr<StatePool> state_pool;
    // Reverse ownership map per track_id for O(1) bounded waterline tail relocation.
    std::vector<FlatMap<std::uint64_t, SlotOwner>> slot_owners;

    explicit TierPools(std::size_t bytes, std::uint32_t track_count)
        : arena(bytes), track_pools(track_count), slot_owners(track_count) {}
};

} // namespace

struct ContextStore::Impl {
    CompiledContextSchema schema;
    ContextStoreConfig config;
    std::size_t effective_device_bytes = 0;
    std::size_t effective_host_bytes   = 0;
    std::size_t cpu_reserved_bytes     = 0;
    std::size_t waterline_cushion      = 0;

    std::unique_ptr<TierPools> device_tier;
    std::unique_ptr<TierPools> host_tier;

    RetirementQueue retirement;
    CompletedEpochs completed_epochs{};

    FlatMap<NodeId, PrefixNode> nodes;
    FlatMap<NodeId, NodeAccounted> accounted;
    FlatMap<ParentChildKey, NodeId, ParentChildHasher> children_index;
    NodeLruList lrus[static_cast<std::size_t>(LruKind::Count)];
    TierAccounting stats[2];

    FlatMap<SequenceId, SequenceRecord> sequences;
    std::vector<TableRow> free_table_rows;

    FlatMap<ReaderLeaseId, RemoteLease> leases;
    FlatMap<MigrationId, ActiveMigration> migrations;

    // Delta ring buffer for incremental prefix sync to Router.
    std::vector<PrefixDelta> delta_ring;
    std::uint64_t next_delta_seq = 1;
    std::uint64_t oldest_delta_seq = 1;

    NodeId next_node_id           = 1;
    SequenceId next_seq_id        = 1;
    ReaderLeaseId next_lease_id   = 1;
    MigrationId next_migration_id = 1;

    Impl(CompiledContextSchema s, ContextStoreConfig cfg)
        : schema(std::move(s)), config(cfg), retirement(schema.track_count()) {
        if (config.cp_size == 0 || config.cp_rank >= config.cp_size) {
            throw std::invalid_argument("ContextStoreConfig invalid cp_rank/cp_size");
        }
        if (config.max_active_seqs == 0) {
            throw std::invalid_argument("ContextStoreConfig max_active_seqs must be positive");
        }

        if (config.shared_physical_memory) {
            cpu_reserved_bytes = std::min(config.cpu_budget_bytes, config.device_arena_bytes);
            effective_device_bytes = config.device_arena_bytes - cpu_reserved_bytes;
            // Unified memory has no separate Host copy tier unless HostDirect explicitly provided one.
            effective_host_bytes = config.host_arena_bytes;
        } else {
            effective_device_bytes = config.device_arena_bytes;
            effective_host_bytes   = config.host_arena_bytes;
        }

        if (schema.has_host_direct_tracks && effective_host_bytes == 0) {
            throw std::invalid_argument(
                "ContextSchema with HostDirect tracks requires positive host_arena_bytes");
        }

        const std::uint32_t tc = schema.track_count();
        device_tier            = std::make_unique<TierPools>(effective_device_bytes, tc);
        host_tier              = std::make_unique<TierPools>(effective_host_bytes, tc);

        for (std::uint32_t t = 0; t < tc; ++t) {
            const auto& tl = schema.paged_tracks[t];
            if (tl.spec.residency == TrackResidency::DeviceResident &&
                device_tier->arena.total_chunks() >= tl.slab_chunks) {
                device_tier->track_pools[t] =
                    std::make_unique<PagedSlabPool>(device_tier->arena, StorageTier::Device, tl);
            }
            if (host_tier->arena.total_chunks() >= tl.slab_chunks) {
                host_tier->track_pools[t] =
                    std::make_unique<PagedSlabPool>(host_tier->arena, StorageTier::Host, tl);
            }
        }

        if (schema.state_image.has_value()) {
            const auto& sl = *schema.state_image;
            if (device_tier->arena.total_chunks() >= sl.slab_chunks) {
                device_tier->state_pool =
                    std::make_unique<StatePool>(device_tier->arena, StorageTier::Device, sl);
            }
            if (schema.has_durable_state && host_tier->arena.total_chunks() >= sl.slab_chunks) {
                host_tier->state_pool =
                    std::make_unique<StatePool>(host_tier->arena, StorageTier::Host, sl);
            }
        }

        for (std::size_t ti = 0; ti < 2; ++ti) {
            stats[ti].evictable_track_pages.assign(tc, 0);
            stats[ti].quarantined_track_pages.assign(tc, 0);
        }

        free_table_rows.reserve(config.max_active_seqs);
        for (std::uint32_t r = config.max_active_seqs; r-- > 0;) { free_table_rows.push_back(r); }

        if (config.waterline_cushion_bytes > 0) {
            waterline_cushion = config.waterline_cushion_bytes;
        } else if (schema.state_image.has_value()) {
            const std::size_t two_states = schema.state_image->slab_bytes * 2;
            const std::size_t cap10      = effective_device_bytes / 10;
            waterline_cushion            = std::min(two_states, cap10);
        }
    }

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

    void record_delta(PrefixDeltaKind kind, StorageTier tier, PrefixKey key) {
        if (config.delta_ring_capacity == 0) return;
        const std::uint64_t seq = next_delta_seq++;
        if (delta_ring.size() < config.delta_ring_capacity) {
            delta_ring.push_back(PrefixDelta{seq, kind, tier, key});
        } else {
            const std::size_t idx =
                static_cast<std::size_t>((seq - 1) % config.delta_ring_capacity);
            delta_ring[idx]  = PrefixDelta{seq, kind, tier, key};
            oldest_delta_seq = seq - config.delta_ring_capacity + 1;
        }
    }

    void register_slot_owner(SlotRef slot, SlotOwner owner) {
        if (!slot.valid() || slot.track_id == kStateTrackId) return;
        auto& tp = tier_pools(slot.tier);
        tp.slot_owners[slot.track_id][slot_loc_key(slot.slab_id, slot.slot_index)] = owner;
    }

    void unregister_slot_owner(SlotRef slot) {
        if (!slot.valid() || slot.track_id == kStateTrackId) return;
        auto& tp = tier_pools(slot.tier);
        tp.slot_owners[slot.track_id].erase(slot_loc_key(slot.slab_id, slot.slot_index));
    }

    void free_slot_immediately(SlotRef slot) {
        if (!slot.valid()) return;
        unregister_slot_owner(slot);
        auto& tp = tier_pools(slot.tier);
        if (slot.track_id == kStateTrackId) {
            if (tp.state_pool) tp.state_pool->free(slot);
        } else {
            if (tp.track_pools[slot.track_id]) tp.track_pools[slot.track_id]->free(slot);
        }
    }

    void retire_slot(SlotRef slot, RetirementFence fence) {
        if (!slot.valid()) return;
        unregister_slot_owner(slot);
        if (completed_epochs.satisfies(fence)) {
            free_slot_immediately(slot);
        } else {
            retirement.enqueue(slot, fence);
        }
    }

    void retire_table_row(TableRow row, RetirementFence fence) {
        if (row == kInvalidIndex) return;
        if (completed_epochs.satisfies(fence)) {
            free_table_rows.push_back(row);
        } else {
            retirement.enqueue_row(row, fence);
        }
    }

    void apply_node_ref_release(NodeId nid, DeferredRefKind kind, std::uint32_t index) {
        auto nit = nodes.find(nid);
        if (nit == nodes.end()) return;
        PrefixNode& n = nit->second;
        switch (kind) {
        case DeferredRefKind::TrackActive:
            if (index < n.track_active_refs.size() && n.track_active_refs[index] > 0) {
                --n.track_active_refs[index];
                if (n.total_track_active_refs > 0) --n.total_track_active_refs;
            }
            break;
        case DeferredRefKind::StateActive:
            if (n.state_active_refs > 0) --n.state_active_refs;
            break;
        case DeferredRefKind::RemoteReader:
            if (index < 2U && n.remote_readers[index] > 0) --n.remote_readers[index];
            break;
        case DeferredRefKind::QuarantinedReader:
            if (index < 2U && n.quarantined_readers[index] > 0) --n.quarantined_readers[index];
            break;
        }
        maybe_prune_empty_node(nid);
    }

    void retire_node_ref(NodeId nid, DeferredRefKind kind, std::uint32_t index,
                         RetirementFence fence) {
        if (nid == kInvalidId) return;
        if (completed_epochs.satisfies(fence)) {
            apply_node_ref_release(nid, kind, index);
        } else {
            retirement.enqueue_node_ref(nid, kind, index, fence);
        }
    }

    std::optional<SlotRef> alloc_track_slot_raw(StorageTier tier, std::uint32_t track_id) {
        auto& tp = tier_pools(tier);
        if (track_id >= tp.track_pools.size() || !tp.track_pools[track_id]) return std::nullopt;
        if (auto s = tp.track_pools[track_id]->allocate()) return s;
        // Level 1 zero-copy trim: reclaim lowest-address free StatePool slots if available.
        if (tp.state_pool && tp.state_pool->free_slots() > 0) {
            const std::uint32_t need = schema.paged_tracks[track_id].slab_chunks;
            if (tp.state_pool->trim_lowest_free(need) > 0) {
                if (auto s = tp.track_pools[track_id]->allocate()) return s;
            }
        }
        return std::nullopt;
    }

    std::optional<SlotRef> alloc_state_slot_raw(StorageTier tier) {
        auto& tp = tier_pools(tier);
        if (!tp.state_pool) return std::nullopt;
        return tp.state_pool->allocate();
    }

    void emit_page_write(ContextStepPatch* patch, TableRow row, std::uint32_t track_id,
                         std::uint32_t logical_page, SlotRef slot) const {
        if (!patch || row == kInvalidIndex || !slot.valid()) return;
        if (slot.tier == StorageTier::Device) {
            patch->device_page_writes.push_back(
                PageTableWrite{track_id, row, logical_page, slot.device_page_offset()});
        } else {
            patch->host_page_writes.push_back(
                HostPageTableWrite{track_id, row, logical_page, slot.byte_offset});
        }
    }

    // Authoritative O(1) synchronization of LRU membership + amortized-O(1) subtree pin
    // propagation + exact 3-state (Pinned / Evictable / Quarantined) capacity accounting.
    void refresh_node(NodeId id) {
        while (id != kInvalidId) {
            auto it = nodes.find(id);
            if (it == nodes.end()) return;
            PrefixNode& n          = it->second;
            const std::uint32_t tc = schema.track_count();

            // 1. Recompute per-tier KV subtree presence & decoupled KV pin status.
            const bool has_dev_kv  = n.has_any_device_block();
            const bool has_host_kv = n.has_any_host_block();

            const bool new_has_tier[2] = {
                has_dev_kv || n.tier_kv_children[0] > 0,
                has_host_kv || n.tier_kv_children[1] > 0,
            };
            const bool old_has_tier[2] = {n.has_tier_subtree[0], n.has_tier_subtree[1]};
            n.has_tier_subtree[0]      = new_has_tier[0];
            n.has_tier_subtree[1]      = new_has_tier[1];

            // State checkpoints are decoupled from KV blocks, so checkpoint pins do NOT block KV.
            const bool self_pinned_kv_dev =
                n.total_track_active_refs > 0 || n.remote_readers[0] > 0 ||
                n.quarantined_readers[0] > 0 || n.migrating_kv_to_host ||
                n.migrating_kv_to_device;
            const bool self_pinned_kv_host =
                n.total_track_active_refs > 0 || n.remote_readers[1] > 0 ||
                n.quarantined_readers[1] > 0 || n.migrating_kv_to_host ||
                n.migrating_kv_to_device;

            const bool new_blocked[2] = {
                (has_dev_kv && self_pinned_kv_dev) || n.pinned_children[0] > 0,
                (has_host_kv && self_pinned_kv_host) || n.pinned_children[1] > 0,
            };
            const bool old_blocked[2] = {n.subtree_blocked[0], n.subtree_blocked[1]};
            n.subtree_blocked[0]      = new_blocked[0];
            n.subtree_blocked[1]      = new_blocked[1];

            // 2. Update all 5 intrusive LRU memberships (per-tier leaf-to-root KV + State + SWA).
            const bool dev_kv_leaf_evict =
                n.tier_kv_children[0] == 0 && !self_pinned_kv_dev && has_dev_kv;
            const bool host_kv_leaf_evict =
                n.tier_kv_children[1] == 0 && !self_pinned_kv_host && has_host_kv;
            const bool dev_state_evict = n.device_checkpoint.valid() && n.state_active_refs == 0 &&
                                         n.remote_readers[0] == 0 &&
                                         n.quarantined_readers[0] == 0 &&
                                         !n.migrating_state_to_host && !n.migrating_state_to_dev;
            const bool host_state_evict = n.host_checkpoint.valid() && n.state_active_refs == 0 &&
                                          n.remote_readers[1] == 0 &&
                                          n.quarantined_readers[1] == 0 &&
                                          !n.migrating_state_to_host && !n.migrating_state_to_dev;

            bool has_unpinned_swa = false;
            if (!dev_kv_leaf_evict && n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0 &&
                !n.migrating_kv_to_host && !n.migrating_kv_to_device) {
                for (std::uint32_t t = 0; t < tc; ++t) {
                    if (is_windowed_track(t) && n.device_blocks[t].valid() &&
                        n.track_active_refs[t] == 0) {
                        has_unpinned_swa = true;
                        break;
                    }
                }
            }

            auto sync_lru = [&](LruKind kind, bool want) {
                const bool in = n.lru[static_cast<std::size_t>(kind)].in_list;
                if (want && !in) {
                    lrus[static_cast<std::size_t>(kind)].push_back(nodes, id, kind);
                } else if (!want && in) {
                    lrus[static_cast<std::size_t>(kind)].remove(nodes, id, kind);
                }
            };
            sync_lru(LruKind::DeviceKv, dev_kv_leaf_evict);
            sync_lru(LruKind::HostKv, host_kv_leaf_evict);
            sync_lru(LruKind::DeviceState, dev_state_evict);
            sync_lru(LruKind::HostState, host_state_evict);
            sync_lru(LruKind::DeviceSwa, has_unpinned_swa);

            // 3. Reconcile exact O(1) accounting: an interior node whose entire subtree is unpinned
            //    (!subtree_blocked[ti]) IS evictable via leaf-to-root LRU!
            auto& acc = accounted[id];
            if (acc.track_cat[0].size() != tc) {
                acc.track_cat[0].assign(tc, 0);
                acc.track_cat[1].assign(tc, 0);
            }

            for (std::size_t ti = 0; ti < 2; ++ti) {
                const auto& blocks     = (ti == 0) ? n.device_blocks : n.host_blocks;
                const SlotRef& ckpt    = (ti == 0) ? n.device_checkpoint : n.host_checkpoint;
                const bool quarantined = n.quarantined_readers[ti] > 0;
                const bool kv_evictable_subtree = !new_blocked[ti];
                const bool state_evict = (ti == 0) ? dev_state_evict : host_state_evict;

                std::size_t new_evict_bytes = 0;
                std::size_t new_quar_bytes  = 0;

                for (std::uint32_t t = 0; t < tc; ++t) {
                    std::uint8_t cat = 0;
                    if (blocks[t].valid()) {
                        if (quarantined) {
                            cat = 2;
                            new_quar_bytes += blocks[t].bytes;
                        } else if (kv_evictable_subtree ||
                                   (ti == 0 && has_unpinned_swa && is_windowed_track(t) &&
                                    n.track_active_refs[t] == 0)) {
                            cat = 1;
                            new_evict_bytes += blocks[t].bytes;
                        }
                    }
                    const std::uint8_t old = acc.track_cat[ti][t];
                    if (old != cat) {
                        if (old == 1 && stats[ti].evictable_track_pages[t] > 0) {
                            --stats[ti].evictable_track_pages[t];
                        } else if (old == 2 && stats[ti].quarantined_track_pages[t] > 0) {
                            --stats[ti].quarantined_track_pages[t];
                        }
                        if (cat == 1) {
                            ++stats[ti].evictable_track_pages[t];
                        } else if (cat == 2) {
                            ++stats[ti].quarantined_track_pages[t];
                        }
                        acc.track_cat[ti][t] = cat;
                    }
                }

                std::uint8_t new_sc = 0;
                if (ckpt.valid()) {
                    if (quarantined) {
                        new_sc = 2;
                        new_quar_bytes += ckpt.bytes;
                    } else if (state_evict) {
                        new_sc = 1;
                        new_evict_bytes += ckpt.bytes;
                    }
                }
                const std::uint8_t old_sc = acc.state_cat[ti];
                if (old_sc != new_sc) {
                    if (old_sc == 1 && stats[ti].evictable_state_slots > 0) {
                        --stats[ti].evictable_state_slots;
                    } else if (old_sc == 2 && stats[ti].quarantined_state_slots > 0) {
                        --stats[ti].quarantined_state_slots;
                    }
                    if (new_sc == 1) {
                        ++stats[ti].evictable_state_slots;
                    } else if (new_sc == 2) {
                        ++stats[ti].quarantined_state_slots;
                    }
                    acc.state_cat[ti] = new_sc;
                }

                stats[ti].evictable_bytes =
                    stats[ti].evictable_bytes - acc.evictable_bytes[ti] + new_evict_bytes;
                stats[ti].quarantined_bytes =
                    stats[ti].quarantined_bytes - acc.quarantined_bytes[ti] + new_quar_bytes;
                acc.evictable_bytes[ti]   = new_evict_bytes;
                acc.quarantined_bytes[ti] = new_quar_bytes;
            }

            // 4. Propagate per-tier KV subtree & pin flips upward (amortized O(1) early-stop).
            const bool blk_chg0  = (old_blocked[0] != new_blocked[0]);
            const bool blk_chg1  = (old_blocked[1] != new_blocked[1]);
            const bool tier_chg0 = (old_has_tier[0] != new_has_tier[0]);
            const bool tier_chg1 = (old_has_tier[1] != new_has_tier[1]);
            if ((!blk_chg0 && !blk_chg1 && !tier_chg0 && !tier_chg1) ||
                n.parent_id == kInvalidId) {
                break;
            }

            auto pit = nodes.find(n.parent_id);
            if (pit == nodes.end()) break;
            if (blk_chg0) {
                if (new_blocked[0]) {
                    ++pit->second.pinned_children[0];
                } else if (pit->second.pinned_children[0] > 0) {
                    --pit->second.pinned_children[0];
                }
            }
            if (blk_chg1) {
                if (new_blocked[1]) {
                    ++pit->second.pinned_children[1];
                } else if (pit->second.pinned_children[1] > 0) {
                    --pit->second.pinned_children[1];
                }
            }
            if (tier_chg0) {
                if (new_has_tier[0]) {
                    ++pit->second.tier_kv_children[0];
                } else if (pit->second.tier_kv_children[0] > 0) {
                    --pit->second.tier_kv_children[0];
                }
            }
            if (tier_chg1) {
                if (new_has_tier[1]) {
                    ++pit->second.tier_kv_children[1];
                } else if (pit->second.tier_kv_children[1] > 0) {
                    --pit->second.tier_kv_children[1];
                }
            }
            id = n.parent_id;
        }
    }

    void maybe_prune_empty_node(NodeId id) {
        while (id != kInvalidId) {
            auto it = nodes.find(id);
            if (it == nodes.end()) break;
            PrefixNode& n = it->second;
            if (n.child_count > 0 || n.total_track_active_refs > 0 || n.state_active_refs > 0 ||
                n.remote_readers[0] > 0 || n.remote_readers[1] > 0 ||
                n.quarantined_readers[0] > 0 || n.quarantined_readers[1] > 0 ||
                n.migrating_kv_to_host || n.migrating_kv_to_device ||
                n.migrating_state_to_host || n.migrating_state_to_dev || n.has_any_storage()) {
                refresh_node(id);
                break;
            }

            const NodeId parent_id = n.parent_id;
            const PrefixKey key    = n.key;

            // Zero out accounting & remove from any LRU before erasing.
            for (std::size_t k = 0; k < static_cast<std::size_t>(LruKind::Count); ++k) {
                if (n.lru[k].in_list) { lrus[k].remove(nodes, id, static_cast<LruKind>(k)); }
            }
            refresh_node(id); // Clears all accounted contributions to 0.
            children_index.erase(ParentChildKey{parent_id, key});
            accounted.erase(id);
            nodes.erase(id);

            if (parent_id != kInvalidId) {
                auto pit = nodes.find(parent_id);
                if (pit != nodes.end() && pit->second.child_count > 0) {
                    --pit->second.child_count;
                }
            }
            id = parent_id;
        }
    }

    void touch_node_lrus(NodeId id) {
        auto it = nodes.find(id);
        if (it == nodes.end()) return;
        for (std::size_t k = 0; k < static_cast<std::size_t>(LruKind::Count); ++k) {
            if (it->second.lru[k].in_list) { lrus[k].touch(nodes, id, static_cast<LruKind>(k)); }
        }
    }

    TableRow ensure_table_row(SequenceRecord& seq) {
        if (seq.row != kInvalidIndex) return seq.row;
        if (free_table_rows.empty()) {
            throw std::runtime_error("ContextStore exhausted max_active_seqs table_row budget");
        }
        seq.row = free_table_rows.back();
        free_table_rows.pop_back();
        return seq.row;
    }

    // Checks whether all windowed Paged SWA tracks have an intact trailing window [L - W_b, L).
    [[nodiscard]] bool swa_window_intact(const std::vector<NodeId>& path, std::uint32_t length,
                                         bool allow_host_hit) const {
        if (length == 0 || !schema.has_windowed_tracks) return true;
        const std::uint32_t tc = schema.track_count();
        for (std::uint32_t t = 0; t < tc; ++t) {
            const std::uint32_t wb = schema.paged_tracks[t].spec.sliding_window_blocks;
            if (wb == 0) continue;
            const std::uint32_t win_begin = length > wb ? (length - wb) : 0;
            for (std::uint32_t b = win_begin; b < length; ++b) {
                if (!owns_block(b)) continue;
                const auto& node = nodes.at(path[b]);
                const bool ok    = node.device_blocks[t].valid() ||
                                (allow_host_hit && node.host_blocks[t].valid());
                if (!ok) return false;
            }
        }
        return true;
    }

    // Releases a node's Device or Host KV blocks cleanly (never touches checkpoints!).
    std::size_t drop_node_kv_tier(NodeId id, StorageTier tier, RetirementFence fence,
                                  bool emit_delta) {
        auto it = nodes.find(id);
        if (it == nodes.end()) return 0;
        PrefixNode& n        = it->second;
        auto& blocks         = (tier == StorageTier::Device) ? n.device_blocks : n.host_blocks;
        std::size_t freed    = 0;
        bool dropped_any     = false;
        const PrefixKey key  = n.key;

        for (std::uint32_t t = 0; t < blocks.size(); ++t) {
            if (blocks[t].valid()) {
                freed += blocks[t].bytes;
                retire_slot(blocks[t], fence);
                blocks[t]   = SlotRef{};
                dropped_any = true;
            }
        }
        if (dropped_any && emit_delta) { record_delta(PrefixDeltaKind::Remove, tier, key); }
        maybe_prune_empty_node(id);
        return freed;
    }

    // Releases a node's Device or Host StateImage checkpoint cleanly (never touches KV blocks!).
    std::size_t drop_node_state_tier(NodeId id, StorageTier tier, RetirementFence fence) {
        auto it = nodes.find(id);
        if (it == nodes.end()) return 0;
        PrefixNode& n   = it->second;
        SlotRef& ckpt   = (tier == StorageTier::Device) ? n.device_checkpoint : n.host_checkpoint;
        if (!ckpt.valid()) return 0;
        const std::size_t freed = ckpt.bytes;
        retire_slot(ckpt, fence);
        ckpt = SlotRef{};
        maybe_prune_empty_node(id);
        return freed;
    }

    // Releases unpinned windowed SWA blocks on Device for one node.
    std::size_t drop_node_unpinned_swa(NodeId id, RetirementFence fence) {
        auto it = nodes.find(id);
        if (it == nodes.end()) return 0;
        PrefixNode& n     = it->second;
        std::size_t freed = 0;
        for (std::uint32_t t = 0; t < n.device_blocks.size(); ++t) {
            if (is_windowed_track(t) && n.device_blocks[t].valid() &&
                n.track_active_refs[t] == 0) {
                freed += n.device_blocks[t].bytes;
                retire_slot(n.device_blocks[t], fence);
                n.device_blocks[t] = SlotRef{};
            }
        }
        maybe_prune_empty_node(id);
        return freed;
    }

    std::size_t evict_impl(StorageTier tier, std::size_t target_bytes,
                           std::span<const NodeId> excluded_nodes, RetirementFence fence) {
        if (target_bytes == 0) return 0;
        FlatSet<NodeId> excluded;
        excluded.reserve(excluded_nodes.size());
        for (NodeId ex : excluded_nodes) excluded.insert(ex);

        std::size_t freed = 0;

        auto evict_from_list = [&](LruKind kind, auto&& action) {
            NodeId cur = lrus[static_cast<std::size_t>(kind)].head();
            while (cur != kInvalidId && freed < target_bytes) {
                const NodeId next = nodes.at(cur).lru[static_cast<std::size_t>(kind)].next;
                if (!excluded.contains(cur)) { freed += action(cur); }
                cur = next;
            }
        };

        if (tier == StorageTier::Device) {
            // 1. Evict cold Device StateImage checkpoints first (large 60-98 MiB chunks, decoupled).
            evict_from_list(LruKind::DeviceState, [&](NodeId id) {
                return drop_node_state_tier(id, StorageTier::Device, fence);
            });
            // 2. Evict unpinned expired Paged SWA blocks (safe even while Full KV stays active).
            evict_from_list(LruKind::DeviceSwa, [&](NodeId id) {
                return drop_node_unpinned_swa(id, fence);
            });
            // 3. Leaf-to-root Device KV eviction (iteratively exposes newly-leaf parents).
            while (freed < target_bytes) {
                const std::size_t before = freed;
                evict_from_list(LruKind::DeviceKv, [&](NodeId id) {
                    return drop_node_kv_tier(id, StorageTier::Device, fence, /*emit_delta=*/true);
                });
                if (freed == before) break;
            }
        } else {
            evict_from_list(LruKind::HostState, [&](NodeId id) {
                return drop_node_state_tier(id, StorageTier::Host, fence);
            });
            while (freed < target_bytes) {
                const std::size_t before = freed;
                evict_from_list(LruKind::HostKv, [&](NodeId id) {
                    return drop_node_kv_tier(id, StorageTier::Host, fence, /*emit_delta=*/true);
                });
                if (freed == before) break;
            }
        }
        return freed;
    }

    // Updates all active sequences referencing node_id on track_id when a block is relocated.
    void notify_sequences_of_relocation(NodeId node_id, std::uint32_t track_id,
                                        std::uint32_t logical_block, SlotRef new_slot,
                                        ContextStepPatch& patch) const {
        for (const auto& [sid, seq] : sequences) {
            (void)sid;
            if (seq.row == kInvalidIndex) continue;
            if (logical_block < seq.published_track_blocks[track_id] &&
                logical_block < seq.pinned_nodes.size() &&
                seq.pinned_nodes[logical_block] == node_id &&
                logical_block >= seq.track_window_begin[track_id]) {
                emit_page_write(&patch, seq.row, track_id, logical_block, new_slot);
            }
        }
    }

    // 3-level bounded waterline retraction:
    //   L1: trim lowest-address free slots from StatePool back to ChunkArena (0 copy, O(1))
    //   L2: evict cold tail slots sitting inside the highest active Paged slab (0 copy)
    //   L3: relocate remaining non-RDMA-pinned active pages from the single highest Paged slab
    //       into lower free slots, emitting incremental RecordOp::RelocatePage + PageTableWrite.
    std::size_t retract_waterline_impl(StorageTier tier, std::size_t min_gap_bytes,
                                       ContextStepPatch& patch, RetirementFence fence) {
        auto& tp = tier_pools(tier);
        const std::size_t initial_gap = tp.arena.waterline_gap_bytes();
        if (initial_gap >= min_gap_bytes) return 0;

        // Level 1: trim retained low-tail free slots from StatePool.
        if (tp.state_pool && tp.state_pool->free_slots() > 0) {
            const std::size_t deficit = min_gap_bytes - tp.arena.waterline_gap_bytes();
            const std::uint32_t need_chunks =
                static_cast<std::uint32_t>((deficit + kChunkBytes - 1) / kChunkBytes);
            (void)tp.state_pool->trim_lowest_free(need_chunks);
            if (tp.arena.waterline_gap_bytes() >= min_gap_bytes) {
                return tp.arena.waterline_gap_bytes() - initial_gap;
            }
        }

        // Level 2 & 3: target ONLY the highest-address active Paged slab(s) touching the waterline.
        constexpr std::uint32_t kMaxSlabsPerRetract = 4;
        std::uint32_t search_below                  = std::numeric_limits<std::uint32_t>::max();
        std::size_t pending_reclaimed_bytes         = 0;
        for (std::uint32_t iter = 0; iter < kMaxSlabsPerRetract; ++iter) {
            if (tp.arena.waterline_gap_bytes() + pending_reclaimed_bytes >= min_gap_bytes) break;

            std::uint32_t best_track = kInvalidIndex;
            PagedSlabPool::HighestSlabInfo best_slab{};
            for (std::uint32_t t = 0; t < tp.track_pools.size(); ++t) {
                if (!tp.track_pools[t]) continue;
                const auto hi = tp.track_pools[t]->highest_active_slab_below(search_below);
                if (!hi.has_value()) continue;
                if (best_track == kInvalidIndex || hi->chunks.start > best_slab.chunks.start) {
                    best_track = t;
                    best_slab  = *hi;
                }
            }
            if (best_track == kInvalidIndex) break;
            search_below = best_slab.chunks.start;

            auto& pool                   = *tp.track_pools[best_track];
            const std::size_t gap_before = tp.arena.waterline_gap_bytes();
            const auto live              = pool.live_slots_in_slab(best_slab.slab_id);
            bool any_moved               = false;
            bool blocked_pin             = false;

            for (const SlotRef old_slot : live) {
                const auto oit = tp.slot_owners[best_track].find(
                    slot_loc_key(old_slot.slab_id, old_slot.slot_index));
                if (oit == tp.slot_owners[best_track].end()) {
                    // Slot is already sitting in RetirementQueue waiting for flight completion.
                    blocked_pin = true;
                    continue;
                }
                const SlotOwner owner = oit->second;

                if (owner.kind == SlotOwner::Kind::NodeBlock) {
                    auto nit = nodes.find(owner.id);
                    if (nit == nodes.end()) {
                        blocked_pin = true;
                        continue;
                    }
                    PrefixNode& n         = nit->second;
                    const std::size_t ti  = tier_idx(tier);
                    // Never relocate a page currently read by a remote RDMA/IPC peer or migrating!
                    if (n.remote_readers[ti] > 0 || n.quarantined_readers[ti] > 0 ||
                        n.migrating_kv_to_host || n.migrating_kv_to_device) {
                        blocked_pin = true;
                        continue;
                    }

                    // Level 2: if this tail node is cold & evictable, drop it directly (0 HBM copy!).
                    const LruKind kv_lru =
                        (tier == StorageTier::Device) ? LruKind::DeviceKv : LruKind::HostKv;
                    if (n.lru[static_cast<std::size_t>(kv_lru)].in_list) {
                        (void)drop_node_kv_tier(owner.id, tier, fence, /*emit_delta=*/true);
                        any_moved = true;
                        continue;
                    }
                    if (tier == StorageTier::Device && is_windowed_track(best_track) &&
                        n.track_active_refs[best_track] == 0) {
                        (void)drop_node_unpinned_swa(owner.id, fence);
                        any_moved = true;
                        continue;
                    }

                    // Level 3: relocate live page strictly below the waterline slab.
                    const auto dst = pool.allocate_below(best_slab.chunks.start);
                    if (!dst.has_value()) {
                        blocked_pin = true;
                        continue;
                    }
                    auto& blocks       = (tier == StorageTier::Device) ? n.device_blocks
                                                                       : n.host_blocks;
                    blocks[best_track] = *dst;
                    register_slot_owner(*dst, owner);
                    patch.record_ops.push_back(RecordOp{
                        RecordOp::Kind::RelocatePage,
                        tier,
                        tier,
                        best_track,
                        old_slot.byte_offset,
                        dst->byte_offset,
                        old_slot.bytes,
                    });
                    notify_sequences_of_relocation(owner.id, best_track, owner.logical_block, *dst,
                                                   patch);
                    retire_slot(old_slot, fence);
                    any_moved = true;
                } else {
                    // Active sequence mutable tail block -> relocate below waterline.
                    auto sit = sequences.find(owner.id);
                    if (sit == sequences.end()) {
                        blocked_pin = true;
                        continue;
                    }
                    auto& seq                 = sit->second;
                    const std::uint32_t pub_b = seq.published_track_blocks[best_track];
                    if (owner.logical_block < pub_b) {
                        blocked_pin = true;
                        continue;
                    }
                    const std::size_t tidx = owner.logical_block - pub_b;
                    if (tidx >= seq.tail_blocks[best_track].size()) {
                        blocked_pin = true;
                        continue;
                    }
                    const auto dst = pool.allocate_below(best_slab.chunks.start);
                    if (!dst.has_value()) {
                        blocked_pin = true;
                        continue;
                    }
                    seq.tail_blocks[best_track][tidx] = *dst;
                    register_slot_owner(*dst, owner);
                    patch.record_ops.push_back(RecordOp{
                        RecordOp::Kind::RelocatePage,
                        tier,
                        tier,
                        best_track,
                        old_slot.byte_offset,
                        dst->byte_offset,
                        old_slot.bytes,
                    });
                    emit_page_write(&patch, seq.row, best_track, owner.logical_block, *dst);
                    retire_slot(old_slot, fence);
                    any_moved = true;
                }
            }

            if (any_moved && !blocked_pin) {
                if (tp.arena.waterline_gap_bytes() == gap_before) {
                    pending_reclaimed_bytes += best_slab.chunks.bytes();
                }
            }
            if (!any_moved || blocked_pin) break;
        }

        const std::size_t after_gap = tp.arena.waterline_gap_bytes();
        return after_gap > initial_gap ? (after_gap - initial_gap) : 0;
    }

    TierCapacity build_tier_capacity(StorageTier tier) const {
        const auto& tp       = tier_pools(tier);
        const std::size_t ti = tier_idx(tier);
        const auto& st       = stats[ti];
        const std::uint32_t tc = schema.track_count();

        TierCapacity out;
        out.total_bytes             = tp.arena.total_bytes();
        out.usable_bytes            = tp.arena.usable_bytes();
        out.shared_free_chunk_bytes = tp.arena.free_bytes();
        out.waterline_gap_bytes     = tp.arena.waterline_gap_bytes();
        out.retiring_bytes          = retirement.pending_bytes(tier);
        out.evictable_bytes         = st.evictable_bytes;
        out.quarantined_bytes       = st.quarantined_bytes;
        out.tracks.resize(tc);

        std::size_t raw_live_bytes = 0;
        std::size_t paged_free_slot_bytes = 0;

        for (std::uint32_t t = 0; t < tc; ++t) {
            auto& tr          = out.tracks[t];
            tr.track_id       = t;
            tr.residency      = schema.paged_tracks[t].spec.residency;
            tr.evictable_pages   = st.evictable_track_pages[t];
            tr.quarantined_pages = st.quarantined_track_pages[t];
            tr.retiring_pages    = retirement.pending_track_slots(tier, t);
            if (tp.track_pools[t]) {
                const auto& pool        = *tp.track_pools[t];
                tr.allocated_slab_bytes = pool.allocated_slab_bytes();
                tr.free_pages           = pool.free_slots_in_slabs();
                const std::size_t raw_live = pool.live_slots();
                tr.live_pages = raw_live >= tr.retiring_pages ? (raw_live - tr.retiring_pages) : 0;

                out.allocated_slab_bytes += tr.allocated_slab_bytes;
                out.slab_free_bytes += pool.free_slot_bytes();
                paged_free_slot_bytes += pool.free_slot_bytes();
                raw_live_bytes += pool.live_bytes();
            }
        }

        out.state.evictable_slots   = st.evictable_state_slots;
        out.state.quarantined_slots = st.quarantined_state_slots;
        out.state.retiring_slots    = retirement.pending_state_slots(tier);
        if (tp.state_pool) {
            const auto& sp             = *tp.state_pool;
            out.state.allocated_bytes  = sp.allocated_bytes();
            out.state.free_slots       = sp.free_slots();
            const std::size_t raw_live = sp.live_slots();
            out.state.live_slots =
                raw_live >= out.state.retiring_slots ? (raw_live - out.state.retiring_slots) : 0;

            out.allocated_slab_bytes += out.state.allocated_bytes;
            // Retained free state slots CAN be trimmed back to ChunkArena (interchangeable!).
            out.slab_free_bytes += sp.free_slot_bytes();
            raw_live_bytes += sp.live_bytes();
        }

        out.live_bytes = raw_live_bytes >= out.retiring_bytes ? (raw_live_bytes - out.retiring_bytes)
                                                              : 0;
        const std::size_t non_pinned = out.evictable_bytes + out.quarantined_bytes;
        out.pinned_bytes = out.live_bytes >= non_pinned ? (out.live_bytes - non_pinned) : 0;

        // Interchangeable bytes available for KV allocation:
        // shared ChunkArena free bytes + trimmable StatePool free chunks + evictable bytes.
        // Note: free slots inside a specific track's slabs are NOT blindly added across other
        // tracks; only truly interchangeable capacity plus single-track headroom is reported.
        const std::size_t trimmable_state_bytes =
            tp.state_pool ? (tp.state_pool->free_slots() * tp.state_pool->layout().slab_bytes) : 0;
        const std::size_t shared_reclaimable =
            out.shared_free_chunk_bytes + trimmable_state_bytes + out.evictable_bytes;

        out.avail_bytes = shared_reclaimable + paged_free_slot_bytes;

        // Honest avail_tokens calculation per tier:
        // - Device tier: only DeviceResident tracks consume Device HBM (full tracks scale with
        //   tokens; if only windowed DeviceResident tracks exist, bounded by window capacity).
        // - Host tier: all paged tracks (including HostDirect) can reside on Host.
        if (schema.block_tokens > 0) {
            const std::size_t per_block =
                (tier == StorageTier::Device)
                    ? (schema.device_full_bytes_per_block > 0
                           ? schema.device_full_bytes_per_block
                           : schema.device_windowed_bytes_per_block)
                    : schema.host_paged_bytes_per_block;
            if (per_block > 0) {
                std::size_t usable_for_tokens = shared_reclaimable;
                std::uint32_t contributing    = 0;
                std::size_t contrib_free      = 0;
                for (std::uint32_t t = 0; t < tc; ++t) {
                    if (!tp.track_pools[t]) continue;
                    const bool counts =
                        (tier == StorageTier::Host) ||
                        (schema.paged_tracks[t].spec.residency == TrackResidency::DeviceResident &&
                         (schema.device_full_bytes_per_block == 0 ||
                          schema.paged_tracks[t].spec.sliding_window_blocks == 0));
                    if (counts) {
                        ++contributing;
                        contrib_free += tp.track_pools[t]->free_slot_bytes();
                    }
                }
                if (contributing == 1) usable_for_tokens += contrib_free;

                const std::uint64_t avail_blocks =
                    static_cast<std::uint64_t>(usable_for_tokens / per_block);
                out.avail_tokens = avail_blocks * schema.block_tokens * config.cp_size;
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// ContextStore public implementation
// ---------------------------------------------------------------------------

ContextStore::ContextStore(CompiledContextSchema schema, ContextStoreConfig config)
    : impl_(std::make_unique<Impl>(std::move(schema), config)) {}

ContextStore::~ContextStore()                            = default;
ContextStore::ContextStore(ContextStore&&) noexcept      = default;
ContextStore& ContextStore::operator=(ContextStore&&) noexcept = default;

const CompiledContextSchema& ContextStore::schema() const noexcept { return impl_->schema; }
const ContextStoreConfig& ContextStore::config() const noexcept { return impl_->config; }

std::vector<PrefixKey>
ContextStore::compute_prefix_keys(std::uint64_t namespace_id, std::span<const TokenId> tokens,
                                  std::span<const MultimodalTag> mm_tags) const {
    return ninfer::context::compute_prefix_keys(namespace_id, impl_->schema.kv_abi_fingerprint,
                                                impl_->schema.block_tokens, tokens, mm_tags);
}

bool ContextStore::owns_block(std::uint32_t logical_block_index) const noexcept {
    return impl_->owns_block(logical_block_index);
}

PrefixMatch ContextStore::match_prefix(std::span<const PrefixKey> keys, bool allow_host_hit) const {
    PrefixMatch out;
    if (keys.empty() || impl_->schema.paged_tracks.empty()) return out;

    const std::uint32_t tc = impl_->schema.track_count();
    std::vector<NodeId> path;
    path.reserve(keys.size());

    NodeId cur = kInvalidId;
    for (std::uint32_t b = 0; b < keys.size(); ++b) {
        const auto cit = impl_->children_index.find(ParentChildKey{cur, keys[b]});
        if (cit == impl_->children_index.end()) break;
        const NodeId nid      = cit->second;
        const PrefixNode& n   = impl_->nodes.at(nid);
        if (impl_->owns_block(b)) {
            bool all_required_present = true;
            for (std::uint32_t t = 0; t < tc; ++t) {
                const auto& tspec = impl_->schema.paged_tracks[t].spec;
                if (tspec.residency == TrackResidency::HostDirect) {
                    if (!n.host_blocks[t].valid()) {
                        all_required_present = false;
                        break;
                    }
                } else if (tspec.sliding_window_blocks == 0) {
                    // Full DeviceResident track must exist on Device or (if allowed) Host.
                    const bool ok = n.device_blocks[t].valid() ||
                                    (allow_host_hit && n.host_blocks[t].valid());
                    if (!ok) {
                        all_required_present = false;
                        break;
                    }
                }
                // Windowed SWA tracks are validated over the trailing window [L - W_b, L) below.
            }
            if (!all_required_present) break;
        }
        path.push_back(nid);
        cur = nid;
    }

    out.raw_kv_blocks = static_cast<std::uint32_t>(path.size());
    if (out.raw_kv_blocks == 0) return out;

    std::uint32_t effective_blocks = 0;
    if (impl_->schema.has_durable_state) {
        for (std::uint32_t len = out.raw_kv_blocks; len > 0; --len) {
            const PrefixNode& n = impl_->nodes.at(path[len - 1]);
            const bool has_dev  = n.device_checkpoint.valid();
            const bool has_host = allow_host_hit && n.host_checkpoint.valid();
            if (!has_dev && !has_host) continue;
            if (!impl_->swa_window_intact(path, len, allow_host_hit)) continue;
            effective_blocks    = len;
            out.checkpoint_node = path[len - 1];
            out.checkpoint_tier = has_dev ? StorageTier::Device : StorageTier::Host;
            break;
        }
    } else {
        for (std::uint32_t len = out.raw_kv_blocks; len > 0; --len) {
            if (!impl_->swa_window_intact(path, len, allow_host_hit)) continue;
            effective_blocks = len;
            break;
        }
        if (effective_blocks > 0 && impl_->schema.has_state_image()) {
            const PrefixNode& tip = impl_->nodes.at(path[effective_blocks - 1]);
            if (tip.device_checkpoint.valid()) {
                out.checkpoint_node     = path[effective_blocks - 1];
                out.checkpoint_tier     = StorageTier::Device;
                out.exact_replay_tokens = 0;
            } else {
                const std::uint32_t matched_toks = effective_blocks * impl_->schema.block_tokens;
                out.exact_replay_tokens =
                    std::min(matched_toks, impl_->schema.exact_replay_tokens);
            }
        }
    }

    out.matched_blocks = effective_blocks;
    if (effective_blocks == 0) return out;

    out.node_ids.assign(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(effective_blocks));

    for (std::uint32_t b = 0; b < effective_blocks; ++b) {
        const PrefixNode& n = impl_->nodes.at(out.node_ids[b]);
        if (n.wants_checkpoint) out.wants_checkpoint_hint = true;
        if (!impl_->owns_block(b)) continue;
        bool block_needs_promote = false;
        for (std::uint32_t t = 0; t < tc; ++t) {
            const auto& tspec = impl_->schema.paged_tracks[t].spec;
            if (tspec.residency != TrackResidency::DeviceResident) continue;
            if (tspec.sliding_window_blocks > 0 &&
                b + tspec.sliding_window_blocks < effective_blocks) {
                continue;
            }
            if (!n.device_blocks[t].valid() && n.host_blocks[t].valid()) {
                block_needs_promote = true;
                break;
            }
        }
        if (block_needs_promote) ++out.host_only_blocks;
    }
    return out;
}

SequenceId ContextStore::create_sequence() {
    const SequenceId id = impl_->next_seq_id++;
    SequenceRecord rec;
    rec.id = id;
    const std::uint32_t tc = impl_->schema.track_count();
    rec.published_track_blocks.assign(tc, 0);
    rec.track_window_begin.assign(tc, 0);
    rec.tail_blocks.resize(tc);
    impl_->sequences.emplace(id, std::move(rec));
    return id;
}

std::optional<AttachResult> ContextStore::attach_prefix(SequenceId seq_id, const PrefixMatch& match,
                                                        ContextStepPatch* patch) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::attach_prefix unknown sequence");
    }
    auto& seq = sit->second;
    if (!seq.pinned_nodes.empty() || seq.state_slot.valid()) {
        throw std::logic_error("ContextStore::attach_prefix already attached");
    }
    if (match.node_ids.size() != match.matched_blocks) {
        throw std::invalid_argument("ContextStore::attach_prefix match.node_ids size mismatch");
    }

    if (seq.row == kInvalidIndex && impl_->free_table_rows.empty()) { return std::nullopt; }
    const TableRow row     = impl_->ensure_table_row(seq);
    const std::uint32_t tc = impl_->schema.track_count();

    AttachResult res;
    res.table_row = row;

    // Validate all matched nodes exist before mutating.
    for (NodeId nid : match.node_ids) {
        if (!impl_->nodes.contains(nid)) return std::nullopt;
    }

    // Set initial SWA window_begin so expired SWA prefix blocks are NOT pinned unnecessarily.
    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::uint32_t wb = impl_->schema.paged_tracks[t].spec.sliding_window_blocks;
        seq.track_window_begin[t] =
            (wb > 0 && match.matched_blocks > wb) ? (match.matched_blocks - wb) : 0;
    }

    // Attach StateImage: borrow immutable Device checkpoint zero-copy, or allocate fresh writable.
    if (impl_->schema.has_state_image()) {
        if (match.checkpoint_node.has_value()) {
            auto cit = impl_->nodes.find(*match.checkpoint_node);
            if (cit == impl_->nodes.end()) return std::nullopt;
            PrefixNode& cn = cit->second;
            if (cn.device_checkpoint.valid()) {
                seq.state_slot               = cn.device_checkpoint;
                seq.borrowed_checkpoint_node = *match.checkpoint_node;
                seq.state_shared_immutable   = true;
                ++cn.state_active_refs;
                impl_->refresh_node(*match.checkpoint_node);
            } else if (cn.host_checkpoint.valid()) {
                res.needs_state_promote = true;
                auto fresh              = impl_->alloc_state_slot_raw(StorageTier::Device);
                if (!fresh.has_value()) return std::nullopt;
                seq.state_slot             = *fresh;
                seq.state_shared_immutable = false;
                if (patch) {
                    ++cn.state_active_refs;
                    seq.host_promote_pin = *match.checkpoint_node;
                    impl_->refresh_node(*match.checkpoint_node);
                    patch->record_ops.push_back(RecordOp{
                        RecordOp::Kind::PromoteH2D,
                        StorageTier::Host,
                        StorageTier::Device,
                        kStateTrackId,
                        cn.host_checkpoint.byte_offset,
                        fresh->byte_offset,
                        fresh->bytes,
                    });
                }
            } else {
                return std::nullopt;
            }
        } else {
            auto fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (!fresh.has_value()) return std::nullopt;
            seq.state_slot             = *fresh;
            seq.state_shared_immutable = false;
            if (patch) {
                patch->record_ops.push_back(RecordOp{
                    RecordOp::Kind::ClearState,
                    StorageTier::Device,
                    StorageTier::Device,
                    kStateTrackId,
                    0,
                    fresh->byte_offset,
                    fresh->bytes,
                });
            }
        }
    }

    // Pin matched prefix nodes per active track window and emit initial GPU page table writes.
    seq.pinned_nodes = match.node_ids;
    seq.published_track_blocks.assign(tc, match.matched_blocks);
    for (std::uint32_t b = 0; b < match.matched_blocks; ++b) {
        const NodeId nid = match.node_ids[b];
        PrefixNode& n    = impl_->nodes.at(nid);
        bool needs_prom  = false;
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (b < seq.track_window_begin[t]) continue;
            ++n.track_active_refs[t];
            ++n.total_track_active_refs;
            if (!impl_->owns_block(b)) continue;
            if (impl_->native_tier_for_track(t) == StorageTier::Device) {
                if (n.device_blocks[t].valid()) {
                    impl_->emit_page_write(patch, row, t, b, n.device_blocks[t]);
                } else if (n.host_blocks[t].valid()) {
                    needs_prom = true;
                }
            } else if (n.host_blocks[t].valid()) {
                impl_->emit_page_write(patch, row, t, b, n.host_blocks[t]);
            }
        }
        if (needs_prom) res.blocks_needing_promote.push_back(nid);
        impl_->refresh_node(nid);
        impl_->touch_node_lrus(nid);
    }

    return res;
}

std::optional<SlotRef> ContextStore::allocate_tail_block(SequenceId seq_id, std::uint32_t track_id,
                                                         ContextStepPatch* patch) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::allocate_tail_block unknown sequence");
    }
    if (track_id >= impl_->schema.track_count()) {
        throw std::out_of_range("ContextStore::allocate_tail_block invalid track_id");
    }
    auto& seq              = sit->second;
    const TableRow row     = impl_->ensure_table_row(seq);
    const std::uint32_t lb = static_cast<std::uint32_t>(seq.published_track_blocks[track_id] +
                                                        seq.tail_blocks[track_id].size());

    if (!impl_->owns_block(lb)) {
        seq.tail_blocks[track_id].push_back(SlotRef{});
        return SlotRef{};
    }

    const StorageTier tier = impl_->native_tier_for_track(track_id);
    auto slot              = impl_->alloc_track_slot_raw(tier, track_id);
    if (!slot.has_value()) return std::nullopt;

    seq.tail_blocks[track_id].push_back(*slot);
    impl_->register_slot_owner(*slot, SlotOwner{SlotOwner::Kind::SeqTail, seq_id, lb});
    impl_->emit_page_write(patch, row, track_id, lb, *slot);
    return slot;
}

bool ContextStore::prepare_step(SequenceId seq_id,
                                std::span<const std::uint32_t> target_track_blocks,
                                bool checkpoint_this_step, ContextStepPatch& patch,
                                RetirementFence relocate_fence, std::uint64_t step_id,
                                bool speculative_state_cow) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::prepare_step unknown sequence");
    }
    const std::uint32_t tc = impl_->schema.track_count();
    if (target_track_blocks.size() != tc) {
        throw std::invalid_argument("ContextStore::prepare_step target_track_blocks size mismatch");
    }
    auto& seq = sit->second;
    if (seq.row == kInvalidIndex && impl_->free_table_rows.empty()) { return false; }
    const TableRow row = impl_->ensure_table_row(seq);

    ContextStepPatch reloc_patch;
    ContextStepPatch seq_patch;
    SmallVector<std::size_t, 4> prev_tail_sizes;
    prev_tail_sizes.reserve(tc);
    for (std::uint32_t t = 0; t < tc; ++t) prev_tail_sizes.push_back(seq.tail_blocks[t].size());

    auto append_patch = [](ContextStepPatch& dst, ContextStepPatch& src_p) {
        dst.device_page_writes.insert(dst.device_page_writes.end(),
                                      src_p.device_page_writes.begin(),
                                      src_p.device_page_writes.end());
        dst.host_page_writes.insert(dst.host_page_writes.end(), src_p.host_page_writes.begin(),
                                    src_p.host_page_writes.end());
        dst.state_bindings.insert(dst.state_bindings.end(), src_p.state_bindings.begin(),
                                  src_p.state_bindings.end());
        dst.record_ops.insert(dst.record_ops.end(), src_p.record_ops.begin(),
                              src_p.record_ops.end());
    };

    auto rollback = [&]() {
        for (std::uint32_t t = 0; t < tc; ++t) {
            while (seq.tail_blocks[t].size() > prev_tail_sizes[t]) {
                impl_->free_slot_immediately(seq.tail_blocks[t].back());
                seq.tail_blocks[t].pop_back();
            }
        }
        append_patch(patch, reloc_patch);
    };

    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::uint32_t have = static_cast<std::uint32_t>(seq.published_track_blocks[t] +
                                                              seq.tail_blocks[t].size());
        for (std::uint32_t lb = have; lb < target_track_blocks[t]; ++lb) {
            auto s = allocate_tail_block(seq_id, t, &seq_patch);
            if (!s.has_value()) {
                const StorageTier tier = impl_->native_tier_for_track(t);
                (void)impl_->retract_waterline_impl(
                    tier, impl_->schema.paged_tracks[t].slab_bytes, reloc_patch, relocate_fence);
                s = allocate_tail_block(seq_id, t, &seq_patch);
                if (!s.has_value()) {
                    rollback();
                    return false;
                }
            }
        }
    }

    if (impl_->schema.has_state_image()) {
        StateBinding binding;
        binding.seq_id    = seq_id;
        binding.table_row = row;

        if (!seq.state_slot.valid()) {
            auto fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (!fresh.has_value()) {
                (void)impl_->retract_waterline_impl(
                    StorageTier::Device, impl_->schema.state_image->slab_bytes, reloc_patch,
                    relocate_fence);
                fresh = impl_->alloc_state_slot_raw(StorageTier::Device);
                if (!fresh.has_value()) {
                    rollback();
                    return false;
                }
            }
            seq.state_slot             = *fresh;
            seq.state_shared_immutable = false;
            binding.src_byte_offset    = kInvalidByteOffset;
            binding.dst_byte_offset    = fresh->byte_offset;
            binding.zero_init_src      = true;
            seq_patch.record_ops.push_back(RecordOp{
                RecordOp::Kind::ClearState,
                StorageTier::Device,
                StorageTier::Device,
                kStateTrackId,
                0,
                fresh->byte_offset,
                fresh->bytes,
            });
            SequenceRecord::StepBorrowPin step_pin{};
            step_pin.step_id = step_id;
            if (seq.host_promote_pin != kInvalidId) {
                step_pin.primary     = seq.host_promote_pin;
                seq.host_promote_pin = kInvalidId;
            }
            seq.pending_step_borrows.push_back(step_pin);
        } else if (seq.state_shared_immutable || checkpoint_this_step || speculative_state_cow) {
            auto dst = impl_->alloc_state_slot_raw(StorageTier::Device);
            if (!dst.has_value()) {
                (void)impl_->retract_waterline_impl(
                    StorageTier::Device, impl_->schema.state_image->slab_bytes, reloc_patch,
                    relocate_fence);
                dst = impl_->alloc_state_slot_raw(StorageTier::Device);
                if (!dst.has_value()) {
                    rollback();
                    return false;
                }
            }
            binding.src_byte_offset = seq.state_slot.byte_offset;
            binding.dst_byte_offset = dst->byte_offset;
            binding.zero_init_src   = false;
            SequenceRecord::StepBorrowPin step_pin{};
            step_pin.step_id = step_id;
            if (seq.host_promote_pin != kInvalidId) {
                step_pin.secondary   = seq.host_promote_pin;
                seq.host_promote_pin = kInvalidId;
            }
            if (seq.state_shared_immutable) {
                if (seq.borrowed_checkpoint_node != kInvalidId) {
                    step_pin.primary = seq.borrowed_checkpoint_node;
                }
                if (speculative_state_cow) {
                    step_pin.rollback_src             = seq.state_slot;
                    step_pin.rollback_dst             = *dst;
                    step_pin.restore_shared_immutable = true;
                }
            } else if (speculative_state_cow) {
                // Keep private pre-step StateImage alive until commit_step / rollback_step!
                step_pin.rollback_src = seq.state_slot;
                step_pin.rollback_dst = *dst;
            } else {
                impl_->retire_slot(seq.state_slot, relocate_fence);
            }
            seq.pending_step_borrows.push_back(step_pin);
            seq.state_slot               = *dst;
            seq.borrowed_checkpoint_node = kInvalidId;
            seq.state_shared_immutable   = false;
        } else {
            binding.src_byte_offset = seq.state_slot.byte_offset;
            binding.dst_byte_offset = seq.state_slot.byte_offset;
            binding.zero_init_src   = false;
            SequenceRecord::StepBorrowPin step_pin{};
            step_pin.step_id = step_id;
            if (seq.host_promote_pin != kInvalidId) {
                step_pin.primary     = seq.host_promote_pin;
                seq.host_promote_pin = kInvalidId;
            }
            seq.pending_step_borrows.push_back(step_pin);
        }
        seq_patch.state_bindings.push_back(binding);
    }

    append_patch(patch, reloc_patch);
    append_patch(patch, seq_patch);
    return true;
}

void ContextStore::commit_step(SequenceId seq_id, RetirementFence cow_retire_fence,
                               std::uint64_t step_id) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return;
    auto& seq = sit->second;
    if (seq.pending_step_borrows.empty()) return;

    std::size_t idx = 0;
    if (step_id != 0) {
        bool found = false;
        for (std::size_t i = 0; i < seq.pending_step_borrows.size(); ++i) {
            if (seq.pending_step_borrows[i].step_id == step_id) {
                idx   = i;
                found = true;
                break;
            }
        }
        if (!found) return;
    }

    const auto pin = seq.pending_step_borrows[idx];
    seq.pending_step_borrows.erase(seq.pending_step_borrows.begin() +
                                   static_cast<std::ptrdiff_t>(idx));
    if (pin.primary != kInvalidId) {
        impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, cow_retire_fence);
    }
    if (pin.secondary != kInvalidId) {
        impl_->retire_node_ref(pin.secondary, DeferredRefKind::StateActive, 0, cow_retire_fence);
    }
    if (pin.rollback_src.valid() && !pin.restore_shared_immutable) {
        impl_->retire_slot(pin.rollback_src, cow_retire_fence);
    }
}

bool ContextStore::rollback_step(SequenceId seq_id, RetirementFence discard_fence,
                                 std::uint64_t step_id) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return false;
    auto& seq = sit->second;
    if (seq.pending_step_borrows.empty()) return false;

    std::size_t idx = seq.pending_step_borrows.size() - 1U;
    if (step_id != 0) {
        bool found = false;
        for (std::size_t i = seq.pending_step_borrows.size(); i-- > 0;) {
            if (seq.pending_step_borrows[i].step_id == step_id) {
                idx   = i;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }

    const auto pin = seq.pending_step_borrows[idx];
    seq.pending_step_borrows.erase(seq.pending_step_borrows.begin() +
                                   static_cast<std::ptrdiff_t>(idx));

    if (pin.secondary != kInvalidId) {
        impl_->retire_node_ref(pin.secondary, DeferredRefKind::StateActive, 0, discard_fence);
    }

    if (pin.rollback_src.valid() && pin.rollback_dst.valid()) {
        // Retire discarded tentative destination and restore pre-step state slot/borrow.
        impl_->retire_slot(pin.rollback_dst, discard_fence);
        seq.state_slot = pin.rollback_src;
        if (pin.restore_shared_immutable) {
            seq.state_shared_immutable   = true;
            seq.borrowed_checkpoint_node = pin.primary;
            // Keep pin.primary pinned because sequence is borrowing it again!
        } else {
            seq.state_shared_immutable   = false;
            seq.borrowed_checkpoint_node = kInvalidId;
            if (pin.primary != kInvalidId) {
                impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, discard_fence);
            }
        }
        return true;
    }

    if (pin.primary != kInvalidId) {
        impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, discard_fence);
    }
    return false;
}

BlockPublishResult ContextStore::publish_full_block(SequenceId seq_id, std::uint32_t block_index,
                                                    PrefixKey key, RetirementFence dedup_fence,
                                                    ContextStepPatch* patch) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::publish_full_block unknown sequence");
    }
    auto& seq              = sit->second;
    const std::uint32_t tc = impl_->schema.track_count();

    if (block_index < seq.pinned_nodes.size()) {
        const NodeId nid = seq.pinned_nodes[block_index];
        PrefixNode& n    = impl_->nodes.at(nid);
        BlockPublishResult res;
        res.node_id          = nid;
        res.deduplicated     = true;
        res.wants_checkpoint = n.wants_checkpoint;
        bool any_backfilled  = false;
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (seq.published_track_blocks[t] != block_index) continue;
            if (seq.tail_blocks[t].empty()) continue;
            const SlotRef slot            = seq.tail_blocks[t].pop_front();
            seq.published_track_blocks[t] = block_index + 1U;
            ++n.track_active_refs[t];
            ++n.total_track_active_refs;
            any_backfilled = true;
            if (!slot.valid()) continue;
            const StorageTier native = impl_->native_tier_for_track(t);
            auto& dst_slots =
                (native == StorageTier::Device) ? n.device_blocks : n.host_blocks;
            if (dst_slots[t].valid()) {
                impl_->retire_slot(slot, dedup_fence);
                impl_->emit_page_write(patch, seq.row, t, block_index, dst_slots[t]);
            } else {
                dst_slots[t] = slot;
                impl_->register_slot_owner(slot,
                                           SlotOwner{SlotOwner::Kind::NodeBlock, nid, block_index});
            }
        }
        if (any_backfilled) {
            impl_->refresh_node(nid);
            impl_->touch_node_lrus(nid);
        }
        return res;
    }

    if (block_index != seq.pinned_nodes.size()) {
        throw std::invalid_argument(
            "ContextStore::publish_full_block must publish the oldest unpublished block in order");
    }

    SmallVector<SlotRef, 4> pulled;
    SmallVector<std::uint8_t, 4> track_advancing;
    pulled.resize(tc);
    track_advancing.assign(tc, 0);
    for (std::uint32_t t = 0; t < tc; ++t) {
        if (seq.published_track_blocks[t] == block_index && !seq.tail_blocks[t].empty()) {
            pulled[t]          = seq.tail_blocks[t].pop_front();
            track_advancing[t] = 1;
        } else if (seq.published_track_blocks[t] == block_index && !impl_->owns_block(block_index)) {
            track_advancing[t] = 1;
        }
    }

    const NodeId parent_id = seq.pinned_nodes.empty() ? kInvalidId : seq.pinned_nodes.back();
    const auto existing    = impl_->children_index.find(ParentChildKey{parent_id, key});

    BlockPublishResult res;
    if (existing != impl_->children_index.end()) {
        const NodeId nid = existing->second;
        PrefixNode& n    = impl_->nodes.at(nid);
        res.node_id      = nid;
        res.deduplicated = true;

        for (std::uint32_t t = 0; t < tc; ++t) {
            if (!track_advancing[t]) continue;
            seq.published_track_blocks[t] = block_index + 1U;
            ++n.track_active_refs[t];
            ++n.total_track_active_refs;
            if (!pulled[t].valid()) continue;

            const StorageTier native = impl_->native_tier_for_track(t);
            auto& dst_slots          = (native == StorageTier::Device) ? n.device_blocks
                                                                       : n.host_blocks;
            if (dst_slots[t].valid()) {
                impl_->retire_slot(pulled[t], dedup_fence);
                impl_->emit_page_write(patch, seq.row, t, block_index, dst_slots[t]);
            } else {
                dst_slots[t] = pulled[t];
                impl_->register_slot_owner(pulled[t],
                                           SlotOwner{SlotOwner::Kind::NodeBlock, nid, block_index});
            }
        }
        seq.pinned_nodes.push_back(nid);
        res.wants_checkpoint = n.wants_checkpoint;
        impl_->refresh_node(nid);
        impl_->touch_node_lrus(nid);
        return res;
    }

    const NodeId nid = impl_->next_node_id++;
    PrefixNode node;
    node.id        = nid;
    node.parent_id = parent_id;
    node.key       = key;
    node.depth     = block_index;
    node.device_blocks.resize(tc);
    node.host_blocks.resize(tc);
    node.track_active_refs.assign(tc, 0);
    node.total_track_active_refs = 0;

    bool has_dev_block  = false;
    bool has_host_block = false;
    for (std::uint32_t t = 0; t < tc; ++t) {
        if (!track_advancing[t]) continue;
        seq.published_track_blocks[t] = block_index + 1U;
        node.track_active_refs[t]     = 1;
        ++node.total_track_active_refs;
        if (!pulled[t].valid()) continue;
        if (pulled[t].tier == StorageTier::Device) {
            node.device_blocks[t] = pulled[t];
            has_dev_block         = true;
        } else {
            node.host_blocks[t] = pulled[t];
            has_host_block      = true;
        }
        impl_->register_slot_owner(pulled[t],
                                   SlotOwner{SlotOwner::Kind::NodeBlock, nid, block_index});
    }

    impl_->nodes.emplace(nid, std::move(node));
    impl_->children_index.emplace(ParentChildKey{parent_id, key}, nid);

    bool parent_forked = false;
    if (parent_id != kInvalidId) {
        auto pit = impl_->nodes.find(parent_id);
        if (pit != impl_->nodes.end()) {
            ++pit->second.child_count;
            if (impl_->config.fork_checkpoint_threshold > 0 &&
                pit->second.child_count >= impl_->config.fork_checkpoint_threshold) {
                pit->second.wants_checkpoint = true;
                parent_forked                = true;
            }
            impl_->refresh_node(parent_id);
        }
    }

    seq.pinned_nodes.push_back(nid);
    impl_->refresh_node(nid);
    if (has_dev_block) impl_->record_delta(PrefixDeltaKind::Add, StorageTier::Device, key);
    if (has_host_block) impl_->record_delta(PrefixDeltaKind::Add, StorageTier::Host, key);

    res.node_id          = nid;
    res.deduplicated     = false;
    res.wants_checkpoint = parent_forked;
    return res;
}

bool ContextStore::publish_state_checkpoint(SequenceId seq_id, NodeId node_id,
                                            RetirementFence replace_fence) {
    if (!impl_->schema.has_state_image()) return false;
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) {
        throw std::invalid_argument("ContextStore::publish_state_checkpoint unknown sequence");
    }
    auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) {
        throw std::invalid_argument("ContextStore::publish_state_checkpoint unknown node");
    }
    auto& seq     = sit->second;
    PrefixNode& n = nit->second;
    if (!seq.state_slot.valid()) return false;

    // If this sequence is ALREADY borrowing this exact node's checkpoint, nothing to do!
    if (seq.state_shared_immutable && seq.borrowed_checkpoint_node == node_id) return true;

    // If the node already holds a Device checkpoint, nothing to duplicate unless replacing.
    if (n.device_checkpoint.valid()) {
        if (n.state_active_refs > 0 || n.remote_readers[0] > 0 || n.quarantined_readers[0] > 0 ||
            n.migrating_state_to_host || n.migrating_state_to_dev) {
            return true; // Already has a live checkpoint; reuse it safely.
        }
        impl_->retire_slot(n.device_checkpoint, replace_fence);
        n.device_checkpoint = SlotRef{};
    }

    // Zero-copy handoff: seq.state_slot becomes node's immutable Device checkpoint!
    // Mark sequence as borrowing it so the VERY NEXT prepare_step() automatically CoWs (src != dst).
    if (seq.state_shared_immutable) {
        // Cannot transfer ownership of a slot owned by ANOTHER Radix node without a copy.
        return false;
    }

    n.device_checkpoint = seq.state_slot;
    n.wants_checkpoint  = false;
    ++n.state_active_refs;
    seq.borrowed_checkpoint_node = node_id;
    seq.state_shared_immutable   = true;
    impl_->refresh_node(node_id);
    return true;
}

std::size_t ContextStore::release_prefix_window(SequenceId seq_id, std::uint32_t track_id,
                                                std::uint32_t current_frontier_tokens,
                                                RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return 0;
    if (track_id >= impl_->schema.track_count()) {
        throw std::out_of_range("ContextStore::release_prefix_window invalid track_id");
    }
    const std::uint32_t wb = impl_->schema.paged_tracks[track_id].spec.sliding_window_blocks;
    if (wb == 0 || impl_->schema.block_tokens == 0) return 0;

    auto& seq                           = sit->second;
    const std::uint32_t frontier_blocks = current_frontier_tokens / impl_->schema.block_tokens;
    if (frontier_blocks <= wb) return 0;

    const std::uint32_t pub_limit = seq.published_track_blocks[track_id];
    const std::uint32_t new_begin = std::min<std::uint32_t>(frontier_blocks - wb, pub_limit);
    std::uint32_t& cur_begin      = seq.track_window_begin[track_id];
    if (new_begin <= cur_begin) return 0;

    std::size_t unbound = 0;
    for (std::uint32_t b = cur_begin; b < new_begin; ++b) {
        const NodeId nid = seq.pinned_nodes[b];
        if (impl_->nodes.contains(nid)) {
            impl_->retire_node_ref(nid, DeferredRefKind::TrackActive, track_id, fence);
            ++unbound;
        }
    }
    cur_begin = new_begin;
    return unbound;
}

std::size_t ContextStore::truncate_sequence(SequenceId seq_id,
                                            std::span<const std::uint32_t> keep_track_blocks,
                                            RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return 0;
    const std::uint32_t tc = impl_->schema.track_count();
    if (keep_track_blocks.size() != tc) {
        throw std::invalid_argument("ContextStore::truncate_sequence track count mismatch");
    }
    auto& seq           = sit->second;
    std::size_t dropped = 0;
    for (std::uint32_t t = 0; t < tc; ++t) {
        const std::size_t pub       = seq.published_track_blocks[t];
        const std::size_t keep_tail = keep_track_blocks[t] > pub ? (keep_track_blocks[t] - pub) : 0;
        while (seq.tail_blocks[t].size() > keep_tail) {
            impl_->retire_slot(seq.tail_blocks[t].back(), fence);
            seq.tail_blocks[t].pop_back();
            ++dropped;
        }
    }
    return dropped;
}

std::size_t ContextStore::truncate_sequence(SequenceId seq_id, std::uint32_t keep_blocks,
                                            RetirementFence fence) {
    SmallVector<std::uint32_t, 4> per_track(impl_->schema.track_count(), keep_blocks);
    return truncate_sequence(
        seq_id, std::span<const std::uint32_t>(per_track.data(), per_track.size()), fence);
}

void ContextStore::release_sequence(SequenceId seq_id, RetirementFence fence) {
    auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return;
    auto seq               = std::move(sit->second);
    impl_->sequences.erase(sit);

    const std::uint32_t tc = impl_->schema.track_count();

    if (seq.host_promote_pin != kInvalidId) {
        impl_->retire_node_ref(seq.host_promote_pin, DeferredRefKind::StateActive, 0, fence);
    }
    for (const auto& pin : seq.pending_step_borrows) {
        if (pin.primary != kInvalidId) {
            impl_->retire_node_ref(pin.primary, DeferredRefKind::StateActive, 0, fence);
        }
        if (pin.secondary != kInvalidId) {
            impl_->retire_node_ref(pin.secondary, DeferredRefKind::StateActive, 0, fence);
        }
        if (pin.rollback_src.valid() && !pin.restore_shared_immutable) {
            impl_->retire_slot(pin.rollback_src, fence);
        }
    }

    if (seq.state_shared_immutable) {
        if (seq.borrowed_checkpoint_node != kInvalidId) {
            impl_->retire_node_ref(seq.borrowed_checkpoint_node, DeferredRefKind::StateActive, 0,
                                   fence);
        }
    } else if (seq.state_slot.valid()) {
        impl_->retire_slot(seq.state_slot, fence);
    }

    for (std::uint32_t t = 0; t < tc; ++t) {
        for (std::size_t i = 0; i < seq.tail_blocks[t].size(); ++i) {
            impl_->retire_slot(seq.tail_blocks[t][i], fence);
        }
    }

    for (std::size_t b = seq.pinned_nodes.size(); b-- > 0;) {
        const NodeId nid = seq.pinned_nodes[b];
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (b < seq.track_window_begin[t] || b >= seq.published_track_blocks[t]) continue;
            impl_->retire_node_ref(nid, DeferredRefKind::TrackActive, t, fence);
        }
    }

    impl_->retire_table_row(seq.row, fence);
}

TableRow ContextStore::table_row(SequenceId seq_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end()) return kInvalidIndex;
    return sit->second.row;
}

std::uint32_t ContextStore::sequence_total_blocks(SequenceId seq_id,
                                                  std::uint32_t track_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || track_id >= impl_->schema.track_count()) return 0;
    return static_cast<std::uint32_t>(sit->second.published_track_blocks[track_id] +
                                      sit->second.tail_blocks[track_id].size());
}

std::optional<SlotRef> ContextStore::sequence_block(SequenceId seq_id, std::uint32_t track_id,
                                                    std::uint32_t block_index) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || track_id >= impl_->schema.track_count()) {
        return std::nullopt;
    }
    const auto& seq           = sit->second;
    const std::uint32_t pub_b = seq.published_track_blocks[track_id];
    if (block_index < pub_b) {
        if (block_index < seq.track_window_begin[track_id]) return std::nullopt;
        const auto nit = impl_->nodes.find(seq.pinned_nodes[block_index]);
        if (nit == impl_->nodes.end()) return std::nullopt;
        const StorageTier tier = impl_->native_tier_for_track(track_id);
        const SlotRef s = (tier == StorageTier::Device) ? nit->second.device_blocks[track_id]
                                                        : nit->second.host_blocks[track_id];
        return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
    }
    const std::size_t tidx = block_index - pub_b;
    if (tidx >= seq.tail_blocks[track_id].size()) return std::nullopt;
    const SlotRef s = seq.tail_blocks[track_id][tidx];
    return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
}

std::optional<SlotRef> ContextStore::active_state(SequenceId seq_id) const {
    const auto sit = impl_->sequences.find(seq_id);
    if (sit == impl_->sequences.end() || !sit->second.state_slot.valid()) return std::nullopt;
    return sit->second.state_slot;
}

std::size_t ContextStore::retract_waterline(StorageTier tier, std::size_t min_gap_bytes,
                                            ContextStepPatch& patch, RetirementFence fence) {
    return impl_->retract_waterline_impl(tier, min_gap_bytes, patch, fence);
}

ReaderLeaseId ContextStore::acquire_remote_reader(PeerId peer, StorageTier tier,
                                                  std::span<const NodeId> node_ids) {
    for (NodeId nid : node_ids) {
        if (!impl_->nodes.contains(nid)) {
            throw std::invalid_argument("ContextStore::acquire_remote_reader unknown node_id");
        }
    }
    const ReaderLeaseId lid = impl_->next_lease_id++;
    const std::size_t ti    = tier_idx(tier);
    RemoteLease lease;
    lease.id       = lid;
    lease.peer     = peer;
    lease.tier     = tier;
    lease.node_ids.assign(node_ids.begin(), node_ids.end());

    for (NodeId nid : node_ids) {
        ++impl_->nodes.at(nid).remote_readers[ti];
        impl_->refresh_node(nid);
    }
    impl_->leases.emplace(lid, std::move(lease));
    return lid;
}

void ContextStore::release_remote_reader(ReaderLeaseId lease_id, RetirementFence fence) {
    const auto lit = impl_->leases.find(lease_id);
    if (lit == impl_->leases.end() || lit->second.quarantined) return;
    const RemoteLease lease = std::move(lit->second);
    impl_->leases.erase(lit);

    const std::uint32_t ti = static_cast<std::uint32_t>(tier_idx(lease.tier));
    for (NodeId nid : lease.node_ids) {
        impl_->retire_node_ref(nid, DeferredRefKind::RemoteReader, ti, fence);
    }
}

std::size_t ContextStore::quarantine_peer(PeerId peer) {
    std::size_t affected = 0;
    for (auto& [lid, lease] : impl_->leases) {
        (void)lid;
        if (lease.peer != peer || lease.quarantined) continue;
        lease.quarantined    = true;
        const std::size_t ti = tier_idx(lease.tier);
        for (NodeId nid : lease.node_ids) {
            auto nit = impl_->nodes.find(nid);
            if (nit == impl_->nodes.end()) continue;
            if (nit->second.remote_readers[ti] > 0) --nit->second.remote_readers[ti];
            ++nit->second.quarantined_readers[ti];
            impl_->refresh_node(nid);
            ++affected;
        }
    }
    return affected;
}

std::size_t ContextStore::release_quarantined_peer(PeerId peer, RetirementFence fence) {
    std::vector<ReaderLeaseId> to_erase;
    std::size_t released = 0;
    for (const auto& [lid, lease] : impl_->leases) {
        if (lease.peer == peer && lease.quarantined) to_erase.push_back(lid);
    }
    for (ReaderLeaseId lid : to_erase) {
        const auto lit          = impl_->leases.find(lid);
        const RemoteLease lease = std::move(lit->second);
        impl_->leases.erase(lit);
        const std::uint32_t ti = static_cast<std::uint32_t>(tier_idx(lease.tier));
        for (NodeId nid : lease.node_ids) {
            if (impl_->nodes.contains(nid)) {
                impl_->retire_node_ref(nid, DeferredRefKind::QuarantinedReader, ti, fence);
                ++released;
            }
        }
    }
    return released;
}

std::size_t ContextStore::advance_completed_epochs(CompletedEpochs completed) {
    impl_->completed_epochs.compute_epoch =
        std::max(impl_->completed_epochs.compute_epoch, completed.compute_epoch);
    impl_->completed_epochs.pipeline_epoch =
        std::max(impl_->completed_epochs.pipeline_epoch, completed.pipeline_epoch);
    impl_->completed_epochs.transfer_epoch =
        std::max(impl_->completed_epochs.transfer_epoch, completed.transfer_epoch);

    std::vector<SlotRef> ready_slots;
    std::vector<TableRow> ready_rows;
    std::vector<RetiringNodeRef> ready_refs;
    const std::size_t n =
        impl_->retirement.drain_ready(impl_->completed_epochs, ready_slots, ready_rows, ready_refs);
    for (const SlotRef s : ready_slots) impl_->free_slot_immediately(s);
    for (const TableRow r : ready_rows) impl_->free_table_rows.push_back(r);
    for (const auto& rr : ready_refs) {
        impl_->apply_node_ref_release(rr.node_id, rr.kind, rr.index);
    }
    return n;
}

std::size_t ContextStore::evict_to_free(StorageTier tier, std::size_t target_bytes,
                                        std::span<const NodeId> excluded_nodes,
                                        RetirementFence fence) {
    return impl_->evict_impl(tier, target_bytes, excluded_nodes, fence);
}

std::optional<MigrationPlan> ContextStore::begin_demote_to_host(NodeId node_id,
                                                                MigrationTarget target) {
    if (impl_->effective_host_bytes == 0) return std::nullopt;
    auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) return std::nullopt;
    PrefixNode& n          = nit->second;
    const std::uint32_t tc = impl_->schema.track_count();

    MigrationPlan plan;
    ActiveMigration mig;
    mig.node_id = node_id;
    mig.kind    = target;
    mig.to_host = true;

    if (target == MigrationTarget::PagedBlock) {
        if (n.migrating_kv_to_host || n.migrating_kv_to_device || !n.has_any_device_block()) {
            return std::nullopt;
        }
        mig.staged_blocks.resize(tc);
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (!n.device_blocks[t].valid() || n.host_blocks[t].valid()) continue;
            auto hs = impl_->alloc_track_slot_raw(StorageTier::Host, t);
            if (!hs.has_value()) {
                for (std::uint32_t k = 0; k < t; ++k) impl_->free_slot_immediately(mig.staged_blocks[k]);
                return std::nullopt;
            }
            mig.staged_blocks[t] = *hs;
            plan.copies.push_back(TransferCopy{
                StorageTier::Device,
                StorageTier::Host,
                t,
                n.device_blocks[t].byte_offset,
                hs->byte_offset,
                hs->bytes,
            });
        }
        if (plan.copies.empty()) return std::nullopt;
        n.migrating_kv_to_host = true;
    } else {
        if (!impl_->schema.has_durable_state || n.migrating_state_to_host ||
            n.migrating_state_to_dev || !n.device_checkpoint.valid() ||
            n.host_checkpoint.valid()) {
            return std::nullopt;
        }
        auto hs = impl_->alloc_state_slot_raw(StorageTier::Host);
        if (!hs.has_value()) return std::nullopt;
        mig.staged_state = *hs;
        plan.copies.push_back(TransferCopy{
            StorageTier::Device,
            StorageTier::Host,
            kStateTrackId,
            n.device_checkpoint.byte_offset,
            hs->byte_offset,
            hs->bytes,
        });
        n.migrating_state_to_host = true;
    }

    mig.id  = impl_->next_migration_id++;
    plan.id = mig.id;
    impl_->migrations.emplace(mig.id, std::move(mig));
    impl_->refresh_node(node_id);
    return plan;
}

void ContextStore::complete_demote_to_host(MigrationId id, RetirementFence transfer_fence,
                                           bool drop_device) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || !mit->second.to_host) {
        throw std::invalid_argument("ContextStore::complete_demote_to_host invalid migration id");
    }
    ActiveMigration mig = std::move(mit->second);
    impl_->migrations.erase(mit);

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    PrefixNode& n = nit->second;

    if (mig.kind == MigrationTarget::PagedBlock) {
        n.migrating_kv_to_host = false;
        for (std::uint32_t t = 0; t < mig.staged_blocks.size(); ++t) {
            if (!mig.staged_blocks[t].valid()) continue;
            if (n.host_blocks[t].valid()) {
                // Concurrent publish populated this Host track while demotion was in flight.
                impl_->retire_slot(mig.staged_blocks[t], transfer_fence);
            } else {
                n.host_blocks[t] = mig.staged_blocks[t];
                impl_->register_slot_owner(
                    mig.staged_blocks[t],
                    SlotOwner{SlotOwner::Kind::NodeBlock, mig.node_id, n.depth});
            }
        }
        const bool can_drop = drop_device && n.total_track_active_refs == 0 &&
                              n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0 &&
                              n.tier_kv_children[0] == 0;
        if (can_drop) {
            // Strictly drop ONLY Device KV blocks 鈥?NEVER touch device_checkpoint!
            (void)impl_->drop_node_kv_tier(mig.node_id, StorageTier::Device, transfer_fence,
                                           /*emit_delta=*/false);
            impl_->record_delta(PrefixDeltaKind::DemoteToHost, StorageTier::Host, n.key);
        } else {
            impl_->record_delta(PrefixDeltaKind::Add, StorageTier::Host, n.key);
            impl_->refresh_node(mig.node_id);
        }
    } else {
        n.migrating_state_to_host = false;
        if (mig.staged_state.valid()) {
            if (n.host_checkpoint.valid()) {
                impl_->retire_slot(mig.staged_state, transfer_fence);
            } else {
                n.host_checkpoint = mig.staged_state;
            }
        }
        const bool can_drop = drop_device && n.state_active_refs == 0 &&
                              n.remote_readers[0] == 0 && n.quarantined_readers[0] == 0;
        if (can_drop) {
            // Strictly drop ONLY Device checkpoint 鈥?NEVER touch device_blocks!
            (void)impl_->drop_node_state_tier(mig.node_id, StorageTier::Device, transfer_fence);
        } else {
            impl_->refresh_node(mig.node_id);
        }
    }
}

void ContextStore::abort_demote_to_host(MigrationId id) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || !mit->second.to_host) return;
    ActiveMigration mig = std::move(mit->second);
    impl_->migrations.erase(mit);

    for (const SlotRef s : mig.staged_blocks) impl_->free_slot_immediately(s);
    impl_->free_slot_immediately(mig.staged_state);

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    if (mig.kind == MigrationTarget::PagedBlock) {
        nit->second.migrating_kv_to_host = false;
    } else {
        nit->second.migrating_state_to_host = false;
    }
    impl_->refresh_node(mig.node_id);
}

std::optional<MigrationPlan> ContextStore::begin_promote_to_device(NodeId node_id,
                                                                   MigrationTarget target) {
    auto nit = impl_->nodes.find(node_id);
    if (nit == impl_->nodes.end()) return std::nullopt;
    PrefixNode& n          = nit->second;
    const std::uint32_t tc = impl_->schema.track_count();

    MigrationPlan plan;
    ActiveMigration mig;
    mig.node_id = node_id;
    mig.kind    = target;
    mig.to_host = false;

    if (target == MigrationTarget::PagedBlock) {
        if (n.migrating_kv_to_device || n.migrating_kv_to_host || !n.has_any_host_block()) {
            return std::nullopt;
        }
        mig.staged_blocks.resize(tc);
        for (std::uint32_t t = 0; t < tc; ++t) {
            if (impl_->schema.paged_tracks[t].spec.residency != TrackResidency::DeviceResident) {
                continue; // HostDirect tracks stay on Host!
            }
            if (!n.host_blocks[t].valid() || n.device_blocks[t].valid()) continue;
            auto ds = impl_->alloc_track_slot_raw(StorageTier::Device, t);
            if (!ds.has_value()) {
                for (std::uint32_t k = 0; k < t; ++k) impl_->free_slot_immediately(mig.staged_blocks[k]);
                return std::nullopt;
            }
            mig.staged_blocks[t] = *ds;
            plan.copies.push_back(TransferCopy{
                StorageTier::Host,
                StorageTier::Device,
                t,
                n.host_blocks[t].byte_offset,
                ds->byte_offset,
                ds->bytes,
            });
        }
        if (plan.copies.empty()) return std::nullopt;
        n.migrating_kv_to_device = true;
    } else {
        if (n.migrating_state_to_dev || n.migrating_state_to_host || !n.host_checkpoint.valid() ||
            n.device_checkpoint.valid()) {
            return std::nullopt;
        }
        auto ds = impl_->alloc_state_slot_raw(StorageTier::Device);
        if (!ds.has_value()) return std::nullopt;
        mig.staged_state = *ds;
        plan.copies.push_back(TransferCopy{
            StorageTier::Host,
            StorageTier::Device,
            kStateTrackId,
            n.host_checkpoint.byte_offset,
            ds->byte_offset,
            ds->bytes,
        });
        n.migrating_state_to_dev = true;
    }

    mig.id  = impl_->next_migration_id++;
    plan.id = mig.id;
    impl_->migrations.emplace(mig.id, std::move(mig));
    impl_->refresh_node(node_id);
    return plan;
}

void ContextStore::complete_promote_to_device(MigrationId id, RetirementFence transfer_fence,
                                              ContextStepPatch* patch) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || mit->second.to_host) {
        throw std::invalid_argument("ContextStore::complete_promote_to_device invalid migration id");
    }
    ActiveMigration mig = std::move(mit->second);
    impl_->migrations.erase(mit);

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    PrefixNode& n = nit->second;

    if (mig.kind == MigrationTarget::PagedBlock) {
        n.migrating_kv_to_device = false;
        for (std::uint32_t t = 0; t < mig.staged_blocks.size(); ++t) {
            if (!mig.staged_blocks[t].valid()) continue;
            if (n.device_blocks[t].valid()) {
                impl_->retire_slot(mig.staged_blocks[t], transfer_fence);
            } else {
                n.device_blocks[t] = mig.staged_blocks[t];
                impl_->register_slot_owner(
                    mig.staged_blocks[t],
                    SlotOwner{SlotOwner::Kind::NodeBlock, mig.node_id, n.depth});
                if (patch) {
                    impl_->notify_sequences_of_relocation(mig.node_id, t, n.depth,
                                                          mig.staged_blocks[t], *patch);
                }
            }
        }
        impl_->record_delta(PrefixDeltaKind::PromoteToDevice, StorageTier::Device, n.key);
    } else {
        n.migrating_state_to_dev = false;
        if (mig.staged_state.valid()) {
            if (n.device_checkpoint.valid()) {
                impl_->retire_slot(mig.staged_state, transfer_fence);
            } else {
                n.device_checkpoint = mig.staged_state;
            }
        }
    }
    impl_->refresh_node(mig.node_id);
}

void ContextStore::abort_promote_to_device(MigrationId id) {
    const auto mit = impl_->migrations.find(id);
    if (mit == impl_->migrations.end() || mit->second.to_host) return;
    ActiveMigration mig = std::move(mit->second);
    impl_->migrations.erase(mit);

    for (const SlotRef s : mig.staged_blocks) impl_->free_slot_immediately(s);
    impl_->free_slot_immediately(mig.staged_state);

    auto nit = impl_->nodes.find(mig.node_id);
    if (nit == impl_->nodes.end()) return;
    if (mig.kind == MigrationTarget::PagedBlock) {
        nit->second.migrating_kv_to_device = false;
    } else {
        nit->second.migrating_state_to_dev = false;
    }
    impl_->refresh_node(mig.node_id);
}

TieredCapacity ContextStore::capacity() const {
    TieredCapacity out;
    out.device                 = impl_->build_tier_capacity(StorageTier::Device);
    out.host                   = impl_->build_tier_capacity(StorageTier::Host);
    out.cpu_reserved_bytes     = impl_->cpu_reserved_bytes;
    out.shared_physical_memory = impl_->config.shared_physical_memory;
    return out;
}

bool ContextStore::can_admit(const AdmissionDemand& demand) const noexcept {
    if (impl_->free_table_rows.empty()) return false;
    const std::uint32_t tc = impl_->schema.track_count();

    auto check_tier = [&](StorageTier tier) -> bool {
        const auto& tp       = impl_->tier_pools(tier);
        const std::size_t ti = tier_idx(tier);
        const std::size_t trimmable_state =
            tp.state_pool ? (tp.state_pool->free_slots() * tp.state_pool->layout().slab_bytes) : 0;
        const std::size_t shared_budget =
            tp.arena.free_bytes() + trimmable_state + impl_->stats[ti].evictable_bytes;

        std::size_t needed_shared_bytes = 0;

        for (std::uint32_t t = 0; t < tc; ++t) {
            const auto& tl = impl_->schema.paged_tracks[t];
            const bool belongs =
                (tier == StorageTier::Device && tl.spec.residency == TrackResidency::DeviceResident) ||
                (tier == StorageTier::Host && tl.spec.residency == TrackResidency::HostDirect);
            if (!belongs) continue;

            std::uint32_t req_blocks =
                t < demand.track_new_blocks.size() ? demand.track_new_blocks[t]
                                                   : demand.total_sequence_blocks;
            if (tl.spec.sliding_window_blocks > 0) {
                req_blocks = std::min(req_blocks, tl.spec.sliding_window_blocks);
            }
            const std::uint32_t local_blocks =
                (req_blocks + impl_->config.cp_size - 1) / impl_->config.cp_size;
            if (local_blocks == 0) continue;

            const std::size_t free_in_slabs =
                tp.track_pools[t] ? tp.track_pools[t]->free_slots_in_slabs() : 0;
            if (local_blocks > free_in_slabs) {
                const std::size_t extra = local_blocks - free_in_slabs;
                const std::size_t slabs =
                    (extra + tl.slots_per_slab - 1) / tl.slots_per_slab;
                needed_shared_bytes += slabs * tl.slab_bytes;
            }
        }

        if (tier == StorageTier::Device && demand.need_state_slot &&
            impl_->schema.state_image.has_value()) {
            // Consuming 1 state slot draws 1 slab_bytes from shared_budget (arena free or trimmable).
            needed_shared_bytes += impl_->schema.state_image->slab_bytes;
        }
        return needed_shared_bytes <= shared_budget;
    };

    return check_tier(StorageTier::Device) && check_tier(StorageTier::Host);
}

DeltaPollResult ContextStore::poll_prefix_deltas(std::uint64_t after_seq) const {
    DeltaPollResult res;
    res.next_seq_no = impl_->next_delta_seq - 1;
    if (impl_->config.delta_ring_capacity == 0 || after_seq >= res.next_seq_no) return res;
    if (after_seq + 1 < impl_->oldest_delta_seq) {
        res.overflowed = true;
        return res;
    }
    const std::uint64_t first = after_seq + 1;
    const std::uint64_t count = res.next_seq_no - after_seq;
    res.deltas.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t s = first; s <= res.next_seq_no; ++s) {
        const std::size_t idx =
            static_cast<std::size_t>((s - 1) % impl_->config.delta_ring_capacity);
        res.deltas.push_back(impl_->delta_ring[idx]);
    }
    return res;
}

std::vector<PrefixKey> ContextStore::snapshot_prefix_keys(StorageTier tier) const {
    std::vector<PrefixKey> keys;
    keys.reserve(impl_->nodes.size());
    for (const auto& [nid, n] : impl_->nodes) {
        (void)nid;
        const bool present = (tier == StorageTier::Device) ? n.has_any_device_block()
                                                           : n.has_any_host_block();
        if (present) keys.push_back(n.key);
    }
    return keys;
}

std::size_t ContextStore::node_count() const noexcept { return impl_->nodes.size(); }
std::size_t ContextStore::sequence_count() const noexcept { return impl_->sequences.size(); }

std::optional<SlotRef> ContextStore::node_block(NodeId node_id, std::uint32_t track_id,
                                                StorageTier tier) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end() || track_id >= impl_->schema.track_count()) return std::nullopt;
    const SlotRef s = (tier == StorageTier::Device) ? it->second.device_blocks[track_id]
                                                    : it->second.host_blocks[track_id];
    return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
}

std::optional<SlotRef> ContextStore::node_checkpoint(NodeId node_id, StorageTier tier) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end()) return std::nullopt;
    const SlotRef s =
        (tier == StorageTier::Device) ? it->second.device_checkpoint : it->second.host_checkpoint;
    return s.valid() ? std::optional<SlotRef>(s) : std::nullopt;
}

bool ContextStore::node_wants_checkpoint(NodeId node_id) const noexcept {
    const auto it = impl_->nodes.find(node_id);
    return it != impl_->nodes.end() && it->second.wants_checkpoint;
}

} // namespace ninfer::context
