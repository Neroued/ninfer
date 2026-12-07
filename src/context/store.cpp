#include "ninfer/context/store.h"

#include "retirement.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::context {
namespace {

enum class LruKind : std::uint8_t {
    DeviceWarmHint   = 0,
    DeviceCheckpoint = 1,
    DeviceLeaf       = 2,
    HostCheckpoint   = 3,
    HostLeaf         = 4,
    Count            = 5,
};

constexpr std::size_t lru_idx(LruKind kind) noexcept { return static_cast<std::size_t>(kind); }

struct LruLink {
    NodeId prev       = kInvalidId;
    NodeId next       = kInvalidId;
    bool linked       = false;
    std::size_t bytes = 0;
};

struct LruList {
    NodeId head       = kInvalidId; // Least recently used (evict first)
    NodeId tail       = kInvalidId; // Most recently used
    std::size_t count = 0;
    std::size_t bytes = 0;
};

struct TierStorage {
    std::unique_ptr<ChunkArena> arena;
    std::vector<std::unique_ptr<SlabPool>> pools; // Indexed by stream_id; null if stream absent

    [[nodiscard]] bool enabled() const noexcept { return arena != nullptr; }
};

struct PrefixNode {
    NodeId id = kInvalidId;
    PrefixKey key{};
    NodeId parent           = kInvalidId;
    std::uint32_t block_idx = 0;

    std::uint32_t total_child_count  = 0;
    std::uint32_t device_child_count = 0;
    std::uint32_t host_child_count   = 0;

    std::uint32_t pin_count                  = 0;
    std::uint32_t device_remote_readers      = 0;
    std::uint32_t host_remote_readers        = 0;
    std::uint32_t device_quarantined_readers = 0;
    std::uint32_t host_quarantined_readers   = 0;

    bool device_block_present   = false;
    bool host_block_present     = false;
    bool device_block_migrating = false;
    bool host_block_migrating   = false;
    bool device_ckpt_migrating  = false;
    bool host_ckpt_migrating    = false;

    BlockHandle device_block;
    BlockHandle host_block;
    std::optional<StateHandle> device_checkpoint;
    std::optional<StateHandle> host_checkpoint;
    std::optional<WarmHintHandle> device_warm_hint;

    RetirementFence device_retire_fence{};
    RetirementFence host_retire_fence{};

    std::array<LruLink, lru_idx(LruKind::Count)> lru{};
};

struct TailBlock {
    std::uint32_t block_index = 0;
    bool has_physical         = false;
    BlockHandle handle;
};

struct SequenceState {
    SequenceId id             = kInvalidId;
    bool active_double_slot   = false;
    std::uint32_t active_slot = 0;
    std::vector<NodeId> prefix_nodes;
    std::vector<TailBlock> tail_blocks;
    std::array<std::optional<StateHandle>, 2> state_slots;
    std::optional<WarmHintHandle> warm_hint;
};

struct ReaderLease {
    ReaderLeaseId id = kInvalidId;
    PeerId peer{};
    StorageTier tier = StorageTier::Device;
    bool quarantined = false;
    std::vector<NodeId> nodes;
};

struct InFlightMigration {
    MigrationId id         = kInvalidId;
    NodeId node_id         = kInvalidId;
    MigrationTarget target = MigrationTarget::PagedBlock;
    bool demote_to_host    = true; // false => promote_to_device
    std::optional<BlockHandle> dest_block;
    std::optional<StateHandle> dest_state;
};

void hash_u64(Hasher128& hasher, std::uint64_t v) noexcept {
    hasher.update(std::as_bytes(std::span(&v, 1)));
}

void hash_h128(Hasher128& hasher, Hash128 h) noexcept {
    hash_u64(hasher, h.lo);
    hash_u64(hasher, h.hi);
}

} // namespace

struct ContextStore::Impl {
    CompiledContextSchema schema;
    ContextStoreConfig config;
    std::size_t cpu_reserved_bytes = 0;

    TierStorage device;
    TierStorage host;
    detail::RetirementTracker retirement;

    std::unordered_map<NodeId, PrefixNode> nodes;
    std::unordered_map<PrefixKey, NodeId> key_to_node;
    std::unordered_map<SequenceId, SequenceState> sequences;
    std::unordered_map<ReaderLeaseId, ReaderLease> leases;
    std::unordered_map<MigrationId, InFlightMigration> migrations;

    std::array<LruList, lru_idx(LruKind::Count)> lrus{};

    // Bounded ring buffer of PrefixDelta events.
    std::vector<PrefixDelta> delta_ring;
    std::uint64_t next_delta_seq = 1;
    std::uint64_t delta_count    = 0;

    NodeId next_node_id           = 1;
    SequenceId next_seq_id        = 1;
    ReaderLeaseId next_lease_id   = 1;
    MigrationId next_migration_id = 1;

    Impl(CompiledContextSchema s, ContextStoreConfig c)
        : schema(std::move(s)), config(c),
          retirement([this](StorageTier tier, SlotRef slot) { free_slot(tier, slot); }) {
        if (config.cp_size == 0 || config.cp_rank >= config.cp_size) {
            throw std::invalid_argument("ContextStoreConfig invalid cp_rank / cp_size");
        }
        if (config.delta_ring_capacity == 0) {
            throw std::invalid_argument("ContextStoreConfig delta_ring_capacity must be positive");
        }

        std::size_t effective_device_bytes = config.device_arena_bytes;
        std::size_t effective_host_bytes   = config.host_arena_bytes;
        if (config.shared_physical_memory) {
            if (config.host_cpu_reserve_bytes >= effective_device_bytes) {
                throw std::invalid_argument(
                    "ContextStoreConfig host_cpu_reserve_bytes leaves no device arena");
            }
            cpu_reserved_bytes = config.host_cpu_reserve_bytes;
            effective_device_bytes -= config.host_cpu_reserve_bytes;
            effective_host_bytes = 0;
        }
        if (effective_device_bytes < kChunkBytes) {
            throw std::invalid_argument(
                "ContextStoreConfig device arena must provide at least one 2 MiB chunk");
        }

        device.arena = std::make_unique<ChunkArena>(effective_device_bytes);
        device.pools.resize(schema.streams.size());
        for (const auto& stream : schema.streams) {
            if (stream.spec.kind == StreamKind::PagedHistory &&
                stream.spec.residency == Residency::SparseDemand) {
                continue;
            }
            const bool prefer_high = stream.spec.kind != StreamKind::PagedHistory;
            device.pools[stream.stream_id] =
                std::make_unique<SlabPool>(*device.arena, stream, prefer_high);
        }

        if (effective_host_bytes >= kChunkBytes) {
            host.arena = std::make_unique<ChunkArena>(effective_host_bytes);
            host.pools.resize(schema.streams.size());
            for (const auto& stream : schema.streams) {
                if (stream.spec.persistence != Persistence::DurableCheckpoint) continue;
                const bool prefer_high = stream.spec.kind != StreamKind::PagedHistory;
                host.pools[stream.stream_id] =
                    std::make_unique<SlabPool>(*host.arena, stream, prefer_high);
            }
        }

        delta_ring.resize(config.delta_ring_capacity);
    }

    TierStorage& tier_storage(StorageTier tier) noexcept {
        return tier == StorageTier::Device ? device : host;
    }

    const TierStorage& tier_storage(StorageTier tier) const noexcept {
        return tier == StorageTier::Device ? device : host;
    }

    void free_slot(StorageTier tier, SlotRef slot) {
        if (!slot.valid()) return;
        auto& ts = tier_storage(tier);
        if (slot.stream_id >= ts.pools.size() || !ts.pools[slot.stream_id]) {
            throw std::logic_error("ContextStore::free_slot missing SlabPool");
        }
        ts.pools[slot.stream_id]->free(slot);
    }

    void free_slots_now(StorageTier tier, const std::vector<SlotRef>& slots) {
        for (const auto& slot : slots) {
            if (slot.valid()) free_slot(tier, slot);
        }
    }

    [[nodiscard]] bool owns_block(std::uint32_t block_idx) const noexcept {
        return (block_idx % config.cp_size) == config.cp_rank;
    }

    // Allocates all slots belonging to one logical PagedHistory block on `tier`.
    [[nodiscard]] std::optional<BlockHandle> alloc_block_handle(StorageTier tier) {
        auto& ts = tier_storage(tier);
        if (!ts.enabled()) return std::nullopt;

        BlockHandle handle;
        handle.tier = tier;
        handle.slots.resize(schema.paged_total_slots);

        for (std::uint32_t sid : schema.paged_stream_ids) {
            auto& pool = ts.pools[sid];
            if (!pool) continue;
            const auto& layout = schema.streams[sid];
            for (std::uint32_t g = 0; g < layout.spec.slot_groups; ++g) {
                auto slot = pool->allocate();
                if (!slot) {
                    free_slots_now(tier, handle.slots);
                    return std::nullopt;
                }
                handle.slots[layout.category_slot_offset + g] = *slot;
            }
        }
        return handle;
    }

    // Allocates all slots belonging to one logical FixedSlot state on `tier`.
    [[nodiscard]] std::optional<StateHandle> alloc_state_handle(StorageTier tier, bool immutable) {
        auto& ts = tier_storage(tier);
        if (!ts.enabled()) return std::nullopt;

        StateHandle handle;
        handle.tier      = tier;
        handle.immutable = immutable;
        handle.slots.resize(schema.fixed_total_slots);

        for (std::uint32_t sid : schema.fixed_stream_ids) {
            auto& pool = ts.pools[sid];
            if (!pool) continue;
            const auto& layout = schema.streams[sid];
            for (std::uint32_t g = 0; g < layout.spec.slot_groups; ++g) {
                auto slot = pool->allocate();
                if (!slot) {
                    free_slots_now(tier, handle.slots);
                    return std::nullopt;
                }
                handle.slots[layout.category_slot_offset + g] = *slot;
            }
        }
        return handle;
    }

    [[nodiscard]] std::optional<WarmHintHandle> alloc_warm_hint_handle() {
        WarmHintHandle handle;
        handle.slots.resize(schema.warm_hint_total_slots);
        for (std::uint32_t sid : schema.warm_hint_stream_ids) {
            auto& pool = device.pools[sid];
            if (!pool) continue;
            const auto& layout = schema.streams[sid];
            for (std::uint32_t g = 0; g < layout.spec.slot_groups; ++g) {
                auto slot = pool->allocate();
                if (!slot) {
                    free_slots_now(StorageTier::Device, handle.slots);
                    return std::nullopt;
                }
                handle.slots[layout.category_slot_offset + g] = *slot;
            }
        }
        return handle;
    }

    std::vector<TransferCopy> build_copies(StorageTier src_tier, const std::vector<SlotRef>& src,
                                           StorageTier dst_tier,
                                           const std::vector<SlotRef>& dst) const {
        std::vector<TransferCopy> copies;
        const std::size_t n = std::min(src.size(), dst.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (!src[i].valid() || !dst[i].valid()) continue;
            const auto& layout        = schema.streams[src[i].stream_id];
            const std::uint32_t group = static_cast<std::uint32_t>(i) - layout.category_slot_offset;
            copies.push_back(TransferCopy{
                src_tier,
                dst_tier,
                src[i].stream_id,
                group,
                src[i].byte_offset,
                dst[i].byte_offset,
                layout.spec.record_bytes,
            });
        }
        return copies;
    }

    void emit_delta(PrefixKey key, StorageTier tier, PrefixDeltaOp op) {
        const std::uint64_t seq                   = next_delta_seq++;
        delta_ring[(seq - 1) % delta_ring.size()] = PrefixDelta{seq, key, tier, op};
        ++delta_count;
    }

    // Intrusive O(1) LRU manipulation.
    void lru_detach(PrefixNode& node, LruKind kind) noexcept {
        auto& link = node.lru[lru_idx(kind)];
        if (!link.linked) return;
        auto& list = lrus[lru_idx(kind)];

        if (link.prev != kInvalidId) {
            nodes.at(link.prev).lru[lru_idx(kind)].next = link.next;
        } else {
            list.head = link.next;
        }
        if (link.next != kInvalidId) {
            nodes.at(link.next).lru[lru_idx(kind)].prev = link.prev;
        } else {
            list.tail = link.prev;
        }
        list.bytes -= link.bytes;
        --list.count;
        link = {};
    }

    void lru_attach_tail(PrefixNode& node, LruKind kind, std::size_t bytes) noexcept {
        auto& link = node.lru[lru_idx(kind)];
        auto& list = lrus[lru_idx(kind)];
        if (link.linked) {
            if (link.bytes != bytes) {
                list.bytes -= link.bytes;
                link.bytes = bytes;
                list.bytes += bytes;
            }
            return;
        }
        link.prev   = list.tail;
        link.next   = kInvalidId;
        link.linked = true;
        link.bytes  = bytes;
        if (list.tail != kInvalidId) {
            nodes.at(list.tail).lru[lru_idx(kind)].next = node.id;
        } else {
            list.head = node.id;
        }
        list.tail = node.id;
        list.bytes += bytes;
        ++list.count;
    }

    void lru_touch(PrefixNode& node, LruKind kind) noexcept {
        auto& link = node.lru[lru_idx(kind)];
        if (!link.linked) return;
        const std::size_t bytes = link.bytes;
        lru_detach(node, kind);
        lru_attach_tail(node, kind, bytes);
    }

    // Single source of truth for LRU membership across all 5 decoupled queues.
    void refresh_node_lrus(NodeId id) {
        const auto it = nodes.find(id);
        if (it == nodes.end()) return;
        auto& n = it->second;

        // 1. Device WarmHint LRU
        if (n.device_warm_hint.has_value() && n.pin_count == 0) {
            lru_attach_tail(n, LruKind::DeviceWarmHint, n.device_warm_hint->total_bytes());
        } else {
            lru_detach(n, LruKind::DeviceWarmHint);
        }

        // 2. Device StateCheckpoint LRU (independent of child_count!)
        if (n.device_checkpoint.has_value() && n.pin_count == 0 && n.device_remote_readers == 0 &&
            n.device_quarantined_readers == 0 && !n.device_ckpt_migrating) {
            lru_attach_tail(n, LruKind::DeviceCheckpoint, n.device_checkpoint->total_bytes());
        } else {
            lru_detach(n, LruKind::DeviceCheckpoint);
        }

        // 3. Device PagedHistory Leaf LRU (strict leaf-to-root on Device!)
        if (n.device_block_present && n.device_child_count == 0 && n.pin_count == 0 &&
            n.device_remote_readers == 0 && n.device_quarantined_readers == 0 &&
            !n.device_block_migrating && !n.device_ckpt_migrating) {
            lru_attach_tail(n, LruKind::DeviceLeaf, n.device_block.total_bytes());
        } else {
            lru_detach(n, LruKind::DeviceLeaf);
        }

        // 4. Host StateCheckpoint LRU (independent of child_count!)
        const bool host_ckpt_needed_by_pin = n.pin_count > 0 && !n.device_checkpoint.has_value();
        if (n.host_checkpoint.has_value() && !host_ckpt_needed_by_pin &&
            n.host_remote_readers == 0 && n.host_quarantined_readers == 0 &&
            !n.host_ckpt_migrating) {
            lru_attach_tail(n, LruKind::HostCheckpoint, n.host_checkpoint->total_bytes());
        } else {
            lru_detach(n, LruKind::HostCheckpoint);
        }

        // 5. Host PagedHistory Leaf LRU (strict leaf-to-root on Host!)
        const bool host_block_needed_by_pin = n.pin_count > 0 && !n.device_block_present;
        if (n.host_block_present && n.host_child_count == 0 && !host_block_needed_by_pin &&
            n.host_remote_readers == 0 && n.host_quarantined_readers == 0 &&
            !n.host_block_migrating && !n.host_ckpt_migrating) {
            lru_attach_tail(n, LruKind::HostLeaf, n.host_block.total_bytes());
        } else {
            lru_detach(n, LruKind::HostLeaf);
        }
    }

    // Erases a PrefixNode once neither Device nor Host holds any data/presence or children.
    void maybe_erase_node(NodeId id) {
        const auto it = nodes.find(id);
        if (it == nodes.end()) return;
        auto& n = it->second;
        if (n.device_block_present || n.host_block_present || n.device_checkpoint.has_value() ||
            n.host_checkpoint.has_value() || n.device_warm_hint.has_value() ||
            n.total_child_count > 0 || n.pin_count > 0 || n.device_remote_readers > 0 ||
            n.host_remote_readers > 0 || n.device_quarantined_readers > 0 ||
            n.host_quarantined_readers > 0 || n.device_block_migrating || n.host_block_migrating ||
            n.device_ckpt_migrating || n.host_ckpt_migrating) {
            return;
        }

        for (std::uint8_t k = 0; k < lru_idx(LruKind::Count); ++k) {
            lru_detach(n, static_cast<LruKind>(k));
        }
        const NodeId parent_id = n.parent;
        const PrefixKey key    = n.key;
        nodes.erase(it);
        key_to_node.erase(key);

        if (parent_id != kInvalidId) {
            const auto pit = nodes.find(parent_id);
            if (pit != nodes.end()) {
                --pit->second.total_child_count;
                refresh_node_lrus(parent_id);
                maybe_erase_node(parent_id);
            }
        }
    }

    // Drops Device block (and any remaining Device checkpoint/warm hint) on an eligible Device
    // leaf.
    std::size_t drop_device_leaf(NodeId id, RetirementFence fence) {
        auto& n                    = nodes.at(id);
        std::size_t freed          = 0;
        const auto effective_fence = detail::merge_fence(fence, n.device_retire_fence);

        if (n.device_warm_hint.has_value()) {
            freed += n.device_warm_hint->total_bytes();
            retirement.defer(StorageTier::Device, std::move(n.device_warm_hint->slots),
                             effective_fence);
            n.device_warm_hint.reset();
        }
        if (n.device_checkpoint.has_value()) {
            freed += n.device_checkpoint->total_bytes();
            retirement.defer(StorageTier::Device, std::move(n.device_checkpoint->slots),
                             effective_fence);
            n.device_checkpoint.reset();
        }
        if (n.device_block_present) {
            freed += n.device_block.total_bytes();
            retirement.defer(StorageTier::Device, std::move(n.device_block.slots), effective_fence);
            n.device_block         = {};
            n.device_block_present = false;
            emit_delta(n.key, StorageTier::Device, PrefixDeltaOp::Removed);

            if (n.parent != kInvalidId) {
                auto& parent = nodes.at(n.parent);
                --parent.device_child_count;
                refresh_node_lrus(n.parent);
            }
        }

        refresh_node_lrus(id);
        maybe_erase_node(id);
        return freed;
    }

    std::size_t drop_host_leaf(NodeId id, RetirementFence fence) {
        auto& n                    = nodes.at(id);
        std::size_t freed          = 0;
        const auto effective_fence = detail::merge_fence(fence, n.host_retire_fence);

        if (n.host_checkpoint.has_value()) {
            freed += n.host_checkpoint->total_bytes();
            retirement.defer(StorageTier::Host, std::move(n.host_checkpoint->slots),
                             effective_fence);
            n.host_checkpoint.reset();
        }
        if (n.host_block_present) {
            freed += n.host_block.total_bytes();
            retirement.defer(StorageTier::Host, std::move(n.host_block.slots), effective_fence);
            n.host_block         = {};
            n.host_block_present = false;
            emit_delta(n.key, StorageTier::Host, PrefixDeltaOp::Removed);

            if (n.parent != kInvalidId) {
                auto& parent = nodes.at(n.parent);
                --parent.host_child_count;
                refresh_node_lrus(n.parent);
            }
        }

        refresh_node_lrus(id);
        maybe_erase_node(id);
        return freed;
    }

    SequenceState& require_sequence(SequenceId seq) {
        const auto it = sequences.find(seq);
        if (it == sequences.end()) { throw std::out_of_range("ContextStore unknown SequenceId"); }
        return it->second;
    }

    const SequenceState& require_sequence(SequenceId seq) const {
        const auto it = sequences.find(seq);
        if (it == sequences.end()) { throw std::out_of_range("ContextStore unknown SequenceId"); }
        return it->second;
    }

    PrefixNode& require_node(NodeId id) {
        const auto it = nodes.find(id);
        if (it == nodes.end()) { throw std::out_of_range("ContextStore unknown NodeId"); }
        return it->second;
    }

    const PrefixNode& require_node(NodeId id) const {
        const auto it = nodes.find(id);
        if (it == nodes.end()) { throw std::out_of_range("ContextStore unknown NodeId"); }
        return it->second;
    }

    TierCapacity compute_tier_capacity(StorageTier tier) const {
        TierCapacity cap;
        const auto& ts = tier_storage(tier);
        if (!ts.enabled()) return cap;

        cap.total_bytes      = ts.arena->total_bytes();
        cap.usable_bytes     = ts.arena->usable_bytes();
        cap.free_chunk_bytes = ts.arena->free_bytes();

        std::size_t total_pool_live_bytes = 0;
        for (const auto& pool : ts.pools) {
            if (!pool) continue;
            cap.allocated_slab_bytes += pool->allocated_slab_bytes();
            cap.slab_free_bytes += pool->free_slot_bytes();
            total_pool_live_bytes += pool->live_bytes();
        }

        cap.retiring_bytes    = retirement.retiring_bytes(tier);
        cap.quarantined_bytes = retirement.quarantined_bytes(tier);

        // Compute exact recursively-evictable bytes (cold internal Radix blocks become evictable
        // as their cold descendants are dropped, matching what evict_to_free(max) reclaims).
        std::unordered_set<NodeId> locked_block_ancestors;
        const auto mark_ancestors_locked = [&](NodeId start) {
            NodeId cur = start;
            while (cur != kInvalidId && locked_block_ancestors.insert(cur).second) {
                const auto it = nodes.find(cur);
                if (it == nodes.end()) break;
                cur = it->second.parent;
            }
        };

        for (const auto& [nid, n] : nodes) {
            if (tier == StorageTier::Device) {
                if (n.device_block_present &&
                    (n.pin_count > 0 || n.device_remote_readers > 0 ||
                     n.device_quarantined_readers > 0 || n.device_block_migrating ||
                     n.device_ckpt_migrating)) {
                    mark_ancestors_locked(nid);
                }
            } else {
                const bool host_block_pin = n.pin_count > 0 && !n.device_block_present;
                if (n.host_block_present && (host_block_pin || n.host_remote_readers > 0 ||
                                             n.host_quarantined_readers > 0 ||
                                             n.host_block_migrating || n.host_ckpt_migrating)) {
                    mark_ancestors_locked(nid);
                }
            }
        }

        if (tier == StorageTier::Device) {
            cap.evictable_bytes = lrus[lru_idx(LruKind::DeviceWarmHint)].bytes +
                                  lrus[lru_idx(LruKind::DeviceCheckpoint)].bytes;
            for (const auto& [nid, n] : nodes) {
                if (n.device_block_present && !locked_block_ancestors.contains(nid)) {
                    cap.evictable_bytes += n.device_block.total_bytes();
                }
            }
        } else {
            cap.evictable_bytes = lrus[lru_idx(LruKind::HostCheckpoint)].bytes;
            for (const auto& [nid, n] : nodes) {
                if (n.host_block_present && !locked_block_ancestors.contains(nid)) {
                    cap.evictable_bytes += n.host_block.total_bytes();
                }
            }
        }

        // Count node-held bytes locked solely by quarantined remote peers.
        for (const auto& [nid, n] : nodes) {
            (void)nid;
            if (tier == StorageTier::Device) {
                if (n.device_quarantined_readers > 0 && n.pin_count == 0 &&
                    n.device_remote_readers == 0) {
                    if (n.device_block_present && n.device_child_count == 0 &&
                        !n.device_block_migrating && !n.device_ckpt_migrating) {
                        cap.quarantined_bytes += n.device_block.total_bytes();
                    }
                    if (n.device_checkpoint.has_value() && !n.device_ckpt_migrating) {
                        cap.quarantined_bytes += n.device_checkpoint->total_bytes();
                    }
                }
            } else {
                if (n.host_quarantined_readers > 0 && n.host_remote_readers == 0) {
                    const bool block_pin = n.pin_count > 0 && !n.device_block_present;
                    if (n.host_block_present && n.host_child_count == 0 && !block_pin &&
                        !n.host_block_migrating && !n.host_ckpt_migrating) {
                        cap.quarantined_bytes += n.host_block.total_bytes();
                    }
                    const bool ckpt_pin = n.pin_count > 0 && !n.device_checkpoint.has_value();
                    if (n.host_checkpoint.has_value() && !ckpt_pin && !n.host_ckpt_migrating) {
                        cap.quarantined_bytes += n.host_checkpoint->total_bytes();
                    }
                }
            }
        }

        cap.live_bytes   = total_pool_live_bytes - cap.retiring_bytes - cap.quarantined_bytes;
        cap.pinned_bytes = cap.live_bytes - cap.evictable_bytes;
        cap.avail_bytes  = cap.free_chunk_bytes + cap.slab_free_bytes + cap.evictable_bytes;

        const std::size_t per_block = tier == StorageTier::Device
                                          ? schema.device_paged_bytes_per_block
                                          : schema.host_paged_bytes_per_block;
        if (per_block > 0 && schema.block_tokens > 0) {
            const std::uint64_t blocks = cap.avail_bytes / per_block;
            cap.avail_tokens           = blocks * schema.block_tokens * config.cp_size;
        }
        return cap;
    }
};

ContextStore::ContextStore(CompiledContextSchema schema, ContextStoreConfig config)
    : impl_(std::make_unique<Impl>(std::move(schema), config)) {}

ContextStore::~ContextStore() = default;

ContextStore::ContextStore(ContextStore&&) noexcept            = default;
ContextStore& ContextStore::operator=(ContextStore&&) noexcept = default;

const CompiledContextSchema& ContextStore::schema() const noexcept { return impl_->schema; }

const ContextStoreConfig& ContextStore::config() const noexcept { return impl_->config; }

bool ContextStore::owns_block(std::uint32_t logical_block_index) const noexcept {
    return impl_->owns_block(logical_block_index);
}

std::vector<PrefixKey>
ContextStore::compute_prefix_keys(std::uint64_t namespace_id, std::span<const TokenId> tokens,
                                  std::span<const MultimodalTag> mm_tags) const {
    const std::uint32_t bt = impl_->schema.block_tokens;
    if (bt == 0 || tokens.size() < bt) return {};

    const std::size_t num_blocks = tokens.size() / bt;
    std::vector<PrefixKey> keys;
    keys.reserve(num_blocks);

    Hasher128 hasher(namespace_id);
    hash_u64(hasher, namespace_id);
    hash_h128(hasher, impl_->schema.kv_abi_fingerprint);
    hash_u64(hasher, bt);
    PrefixKey chain = hasher.finish();

    for (std::size_t b = 0; b < num_blocks; ++b) {
        hasher.reset(namespace_id);
        hash_h128(hasher, chain);
        hash_u64(hasher, b);
        const auto block_tokens = tokens.subspan(b * bt, bt);
        hasher.update(std::as_bytes(block_tokens));
        for (const auto& tag : mm_tags) {
            if (tag.block_index == b) {
                hash_u64(hasher, 0x4d4d544147ULL);
                hash_h128(hasher, tag.mm_hash);
            }
        }
        chain = hasher.finish();
        keys.push_back(chain);
    }
    return keys;
}

PrefixMatch ContextStore::match_prefix(std::span<const PrefixKey> keys, bool allow_host_hit) const {
    PrefixMatch result;
    result.exact_replay_tokens = impl_->schema.max_exact_replay_tokens;
    if (keys.empty()) return result;

    std::vector<NodeId> chain;
    chain.reserve(keys.size());

    NodeId expected_parent = kInvalidId;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto it = impl_->key_to_node.find(keys[i]);
        if (it == impl_->key_to_node.end()) break;
        const auto& node = impl_->nodes.at(it->second);
        if (node.parent != expected_parent || node.block_idx != i) break;

        const bool usable_here =
            node.device_block_present || (allow_host_hit && node.host_block_present);
        if (!usable_here) break;

        chain.push_back(node.id);
        expected_parent = node.id;
    }

    result.raw_kv_blocks = static_cast<std::uint32_t>(chain.size());
    if (chain.empty()) return result;

    std::uint32_t usable_blocks = result.raw_kv_blocks;
    if (impl_->schema.has_durable_fixed_state) {
        // Hybrid models with durable recurrent state cannot reuse KV past the last valid
        // checkpoint.
        usable_blocks = 0;
        for (std::size_t i = chain.size(); i-- > 0;) {
            const auto& node = impl_->nodes.at(chain[i]);
            if (node.device_checkpoint.has_value()) {
                usable_blocks          = static_cast<std::uint32_t>(i + 1);
                result.checkpoint_node = node.id;
                result.checkpoint_tier = StorageTier::Device;
                break;
            }
            if (allow_host_hit && node.host_checkpoint.has_value()) {
                usable_blocks          = static_cast<std::uint32_t>(i + 1);
                result.checkpoint_node = node.id;
                result.checkpoint_tier = StorageTier::Host;
                break;
            }
        }
    }

    result.matched_blocks = usable_blocks;
    result.node_ids.assign(chain.begin(), chain.begin() + usable_blocks);
    for (NodeId nid : result.node_ids) {
        const auto& node = impl_->nodes.at(nid);
        if (!node.device_block_present && node.host_block_present) { ++result.host_only_blocks; }
    }
    return result;
}

SequenceId ContextStore::create_sequence(bool active_double_state_slot) {
    const SequenceId id = impl_->next_seq_id++;
    SequenceState st;
    st.id                 = id;
    st.active_double_slot = active_double_state_slot;
    impl_->sequences.emplace(id, std::move(st));
    return id;
}

std::optional<AttachResult> ContextStore::attach_prefix(SequenceId seq_id, const PrefixMatch& match,
                                                        bool allocate_warm_hint) {
    auto& seq = impl_->require_sequence(seq_id);
    if (!seq.prefix_nodes.empty() || !seq.tail_blocks.empty() || seq.state_slots[0].has_value()) {
        throw std::logic_error("ContextStore::attach_prefix sequence is already initialized");
    }

    // Validate all matched nodes still exist before mutating.
    for (NodeId nid : match.node_ids) {
        const auto& n = impl_->require_node(nid);
        if (!n.device_block_present && !n.host_block_present) {
            throw std::invalid_argument(
                "ContextStore::attach_prefix matched node has no live tier");
        }
    }
    if (match.checkpoint_node) {
        const auto& ckpt_node = impl_->require_node(*match.checkpoint_node);
        const bool ok         = match.checkpoint_tier == StorageTier::Device
                                    ? ckpt_node.device_checkpoint.has_value()
                                    : ckpt_node.host_checkpoint.has_value();
        if (!ok) {
            throw std::invalid_argument("ContextStore::attach_prefix checkpoint no longer present");
        }
    }

    // Step 1: Allocate exclusive writable FixedSlot state slot(s) if schema has FixedSlot streams.
    std::array<std::optional<StateHandle>, 2> new_states;
    if (!impl_->schema.fixed_stream_ids.empty()) {
        const std::size_t count = seq.active_double_slot ? 2 : 1;
        for (std::size_t i = 0; i < count; ++i) {
            auto allocated = impl_->alloc_state_handle(StorageTier::Device, /*immutable=*/false);
            if (!allocated) {
                for (std::size_t j = 0; j < i; ++j) {
                    impl_->free_slots_now(StorageTier::Device, new_states[j]->slots);
                }
                return std::nullopt;
            }
            new_states[i] = std::move(*allocated);
        }
    }

    // Step 2: Best-effort warm hint allocation if requested and schema has WarmHint streams.
    std::optional<WarmHintHandle> new_warm_hint;
    if (allocate_warm_hint && !impl_->schema.warm_hint_stream_ids.empty()) {
        new_warm_hint = impl_->alloc_warm_hint_handle();
    }

    // Step 3: Commit pins and build CoW / promote lists.
    AttachResult res;
    seq.prefix_nodes = match.node_ids;
    seq.state_slots  = std::move(new_states);
    seq.warm_hint    = std::move(new_warm_hint);
    seq.active_slot  = 0;

    for (NodeId nid : seq.prefix_nodes) {
        auto& node = impl_->nodes.at(nid);
        ++node.pin_count;
        if (!node.device_block_present && node.host_block_present) {
            res.blocks_needing_promote.push_back(nid);
        }
        impl_->refresh_node_lrus(nid);
    }

    if (match.checkpoint_node && seq.state_slots[0].has_value()) {
        const auto& ckpt_node = impl_->nodes.at(*match.checkpoint_node);
        const auto& src_state = match.checkpoint_tier == StorageTier::Device
                                    ? *ckpt_node.device_checkpoint
                                    : *ckpt_node.host_checkpoint;
        res.state_copies      = impl_->build_copies(match.checkpoint_tier, src_state.slots,
                                                    StorageTier::Device, seq.state_slots[0]->slots);
    }

    return res;
}

std::optional<BlockHandle> ContextStore::allocate_tail_block(SequenceId seq_id) {
    auto& seq = impl_->require_sequence(seq_id);
    const std::uint32_t next_idx =
        static_cast<std::uint32_t>(seq.prefix_nodes.size() + seq.tail_blocks.size());

    if (!impl_->owns_block(next_idx)) {
        BlockHandle empty{StorageTier::Device, {}};
        seq.tail_blocks.push_back(TailBlock{next_idx, false, empty});
        return empty;
    }

    auto allocated = impl_->alloc_block_handle(StorageTier::Device);
    if (!allocated) return std::nullopt;
    seq.tail_blocks.push_back(TailBlock{next_idx, true, *allocated});
    return allocated;
}

BlockPublishResult ContextStore::publish_full_block(SequenceId seq_id, std::uint32_t block_index,
                                                    PrefixKey key, RetirementFence dedup_fence) {
    auto& seq                        = impl_->require_sequence(seq_id);
    const std::uint32_t expected_idx = static_cast<std::uint32_t>(seq.prefix_nodes.size());
    if (block_index != expected_idx || seq.tail_blocks.empty() ||
        seq.tail_blocks.front().block_index != block_index) {
        throw std::invalid_argument(
            "ContextStore::publish_full_block must publish the oldest tail block in order");
    }

    auto tail = std::move(seq.tail_blocks.front());
    seq.tail_blocks.erase(seq.tail_blocks.begin());

    const NodeId parent_id = seq.prefix_nodes.empty() ? kInvalidId : seq.prefix_nodes.back();

    // Check if an identical key already exists under the same parent.
    const auto existing = impl_->key_to_node.find(key);
    if (existing != impl_->key_to_node.end()) {
        auto& node = impl_->nodes.at(existing->second);
        if (node.parent != parent_id || node.block_idx != block_index) {
            throw std::logic_error("ContextStore::publish_full_block key collision across depths");
        }
        ++node.pin_count;
        const bool had_device = node.device_block_present;
        if (had_device) {
            // Existing Device block wins: retire the duplicate tail block.
            if (tail.has_physical) {
                impl_->retirement.defer(StorageTier::Device, std::move(tail.handle.slots),
                                        dedup_fence);
            }
        } else {
            // Node existed only on Host: attach our freshly computed Device block.
            node.device_block_present = true;
            node.device_block         = std::move(tail.handle);
            if (parent_id != kInvalidId) {
                ++impl_->nodes.at(parent_id).device_child_count;
                impl_->refresh_node_lrus(parent_id);
            }
            impl_->emit_delta(key, StorageTier::Device, PrefixDeltaOp::Added);
        }
        impl_->refresh_node_lrus(node.id);
        seq.prefix_nodes.push_back(node.id);
        return BlockPublishResult{node.id, had_device};
    }

    // Insert brand-new PrefixNode.
    const NodeId id = impl_->next_node_id++;
    PrefixNode node;
    node.id                   = id;
    node.key                  = key;
    node.parent               = parent_id;
    node.block_idx            = block_index;
    node.pin_count            = 1;
    node.device_block_present = true;
    node.device_block         = std::move(tail.handle);

    impl_->nodes.emplace(id, std::move(node));
    impl_->key_to_node.emplace(key, id);

    if (parent_id != kInvalidId) {
        auto& parent = impl_->nodes.at(parent_id);
        ++parent.total_child_count;
        ++parent.device_child_count;
        impl_->refresh_node_lrus(parent_id);
    }

    impl_->refresh_node_lrus(id);
    impl_->emit_delta(key, StorageTier::Device, PrefixDeltaOp::Added);
    seq.prefix_nodes.push_back(id);
    return BlockPublishResult{id, /*deduplicated=*/false};
}

std::optional<std::vector<TransferCopy>>
ContextStore::publish_state_checkpoint(SequenceId seq_id, NodeId node_id, bool copy_mode) {
    auto& seq  = impl_->require_sequence(seq_id);
    auto& node = impl_->require_node(node_id);

    if (!node.device_block_present) {
        throw std::invalid_argument(
            "ContextStore::publish_state_checkpoint requires node present on Device");
    }
    if (impl_->schema.fixed_stream_ids.empty()) return std::vector<TransferCopy>{};
    if (!seq.state_slots[seq.active_slot].has_value()) {
        throw std::logic_error("ContextStore::publish_state_checkpoint sequence has no state");
    }

    // If node already carries a Device checkpoint, no duplicate allocation needed.
    if (node.device_checkpoint.has_value()) { return std::vector<TransferCopy>{}; }

    if (copy_mode) {
        auto dst = impl_->alloc_state_handle(StorageTier::Device, /*immutable=*/true);
        if (!dst) return std::nullopt;
        auto copies =
            impl_->build_copies(StorageTier::Device, seq.state_slots[seq.active_slot]->slots,
                                StorageTier::Device, dst->slots);
        node.device_checkpoint = std::move(*dst);
        impl_->refresh_node_lrus(node_id);
        return copies;
    }

    // Zero-copy handoff: allocate fresh replacement writable slot first so failure is atomic.
    auto replacement = impl_->alloc_state_handle(StorageTier::Device, /*immutable=*/false);
    if (!replacement) return std::nullopt;

    auto handoff                     = std::move(*seq.state_slots[seq.active_slot]);
    handoff.immutable                = true;
    node.device_checkpoint           = std::move(handoff);
    seq.state_slots[seq.active_slot] = std::move(*replacement);
    impl_->refresh_node_lrus(node_id);
    return std::vector<TransferCopy>{};
}

bool ContextStore::attach_warm_hint_to_node(SequenceId seq_id, NodeId node_id,
                                            RetirementFence replace_fence) {
    auto& seq  = impl_->require_sequence(seq_id);
    auto& node = impl_->require_node(node_id);
    if (!seq.warm_hint.has_value()) return false;

    if (node.device_warm_hint.has_value()) {
        impl_->retirement.defer(StorageTier::Device, std::move(node.device_warm_hint->slots),
                                detail::merge_fence(replace_fence, node.device_retire_fence));
        node.device_warm_hint.reset();
    }
    node.device_warm_hint = std::move(*seq.warm_hint);
    seq.warm_hint.reset();
    impl_->refresh_node_lrus(node_id);
    return true;
}

void ContextStore::swap_active_state_slot(SequenceId seq_id) {
    auto& seq = impl_->require_sequence(seq_id);
    if (!seq.active_double_slot) {
        throw std::logic_error("ContextStore::swap_active_state_slot requires double-slot mode");
    }
    seq.active_slot ^= 1U;
}

const StateHandle* ContextStore::active_state(SequenceId seq_id) const {
    const auto& seq = impl_->require_sequence(seq_id);
    const auto& st  = seq.state_slots[seq.active_slot];
    return st ? &*st : nullptr;
}

const StateHandle* ContextStore::previous_state(SequenceId seq_id) const {
    const auto& seq = impl_->require_sequence(seq_id);
    if (!seq.active_double_slot) return nullptr;
    const auto& st = seq.state_slots[seq.active_slot ^ 1U];
    return st ? &*st : nullptr;
}

const WarmHintHandle* ContextStore::active_warm_hint(SequenceId seq_id) const {
    const auto& seq = impl_->require_sequence(seq_id);
    return seq.warm_hint ? &*seq.warm_hint : nullptr;
}

const BlockHandle* ContextStore::sequence_block(SequenceId seq_id,
                                                std::uint32_t block_index) const {
    const auto& seq = impl_->require_sequence(seq_id);
    if (block_index < seq.prefix_nodes.size()) {
        const auto& node = impl_->nodes.at(seq.prefix_nodes[block_index]);
        return node.device_block_present ? &node.device_block : nullptr;
    }
    const std::size_t tail_pos = block_index - seq.prefix_nodes.size();
    if (tail_pos < seq.tail_blocks.size()) { return &seq.tail_blocks[tail_pos].handle; }
    return nullptr;
}

std::uint32_t ContextStore::sequence_total_blocks(SequenceId seq_id) const {
    const auto& seq = impl_->require_sequence(seq_id);
    return static_cast<std::uint32_t>(seq.prefix_nodes.size() + seq.tail_blocks.size());
}

std::uint32_t ContextStore::sequence_published_blocks(SequenceId seq_id) const {
    return static_cast<std::uint32_t>(impl_->require_sequence(seq_id).prefix_nodes.size());
}

std::uint32_t ContextStore::truncate_sequence(SequenceId seq_id, std::uint32_t keep_total_blocks,
                                              RetirementFence fence) {
    auto& seq = impl_->require_sequence(seq_id);
    if (keep_total_blocks < seq.prefix_nodes.size()) {
        throw std::invalid_argument(
            "ContextStore::truncate_sequence cannot truncate published prefix blocks");
    }
    const std::size_t keep_tails = keep_total_blocks - seq.prefix_nodes.size();
    if (keep_tails >= seq.tail_blocks.size()) return 0;

    std::uint32_t dropped = 0;
    while (seq.tail_blocks.size() > keep_tails) {
        auto tail = std::move(seq.tail_blocks.back());
        seq.tail_blocks.pop_back();
        if (tail.has_physical) {
            impl_->retirement.defer(StorageTier::Device, std::move(tail.handle.slots), fence);
        }
        ++dropped;
    }
    return dropped;
}

void ContextStore::release_sequence(SequenceId seq_id, RetirementFence fence) {
    const auto it = impl_->sequences.find(seq_id);
    if (it == impl_->sequences.end()) {
        throw std::out_of_range("ContextStore::release_sequence unknown SequenceId");
    }
    auto seq = std::move(it->second);
    impl_->sequences.erase(it);

    for (auto& tail : seq.tail_blocks) {
        if (tail.has_physical) {
            impl_->retirement.defer(StorageTier::Device, std::move(tail.handle.slots), fence);
        }
    }
    for (auto& st : seq.state_slots) {
        if (st.has_value()) {
            impl_->retirement.defer(StorageTier::Device, std::move(st->slots), fence);
        }
    }
    if (seq.warm_hint.has_value()) {
        impl_->retirement.defer(StorageTier::Device, std::move(seq.warm_hint->slots), fence);
    }

    // Unpin leaf-to-root so parents become eligible only after children are touched/updated.
    for (std::size_t i = seq.prefix_nodes.size(); i-- > 0;) {
        const NodeId nid = seq.prefix_nodes[i];
        auto& node       = impl_->nodes.at(nid);
        --node.pin_count;
        node.device_retire_fence = detail::merge_fence(node.device_retire_fence, fence);
        impl_->refresh_node_lrus(nid);
        // Move recently released nodes to MRU tail so older cold entries evict first.
        impl_->lru_touch(node, LruKind::DeviceWarmHint);
        impl_->lru_touch(node, LruKind::DeviceCheckpoint);
        impl_->lru_touch(node, LruKind::DeviceLeaf);
    }
}

std::size_t ContextStore::evict_to_free(StorageTier tier, std::size_t target_bytes,
                                        RetirementFence fence,
                                        std::span<const NodeId> excluded_nodes) {
    if (target_bytes == 0) return 0;
    std::size_t freed = 0;

    const auto is_excluded = [&](NodeId nid) noexcept -> bool {
        for (NodeId ex : excluded_nodes) {
            if (ex == nid) return true;
        }
        return false;
    };

    const auto next_victim = [&](LruKind kind) noexcept -> NodeId {
        NodeId cur = impl_->lrus[lru_idx(kind)].head;
        while (cur != kInvalidId) {
            if (!is_excluded(cur)) return cur;
            cur = impl_->nodes.at(cur).lru[lru_idx(kind)].next;
        }
        return kInvalidId;
    };

    if (tier == StorageTier::Device) {
        // Priority 1: BestEffortWarmHint (zero accuracy impact).
        while (freed < target_bytes) {
            const NodeId nid = next_victim(LruKind::DeviceWarmHint);
            if (nid == kInvalidId) break;
            auto& node              = impl_->nodes.at(nid);
            const std::size_t bytes = node.device_warm_hint->total_bytes();
            impl_->retirement.defer(StorageTier::Device, std::move(node.device_warm_hint->slots),
                                    detail::merge_fence(fence, node.device_retire_fence));
            node.device_warm_hint.reset();
            freed += bytes;
            impl_->refresh_node_lrus(nid);
            impl_->maybe_erase_node(nid);
        }

        // Priority 2: Cold StateCheckpoints (decoupled from tree topology — internal nodes
        // allowed).
        while (freed < target_bytes) {
            const NodeId nid = next_victim(LruKind::DeviceCheckpoint);
            if (nid == kInvalidId) break;
            auto& node              = impl_->nodes.at(nid);
            const std::size_t bytes = node.device_checkpoint->total_bytes();
            impl_->retirement.defer(StorageTier::Device, std::move(node.device_checkpoint->slots),
                                    detail::merge_fence(fence, node.device_retire_fence));
            node.device_checkpoint.reset();
            freed += bytes;
            impl_->refresh_node_lrus(nid);
            impl_->maybe_erase_node(nid);
        }

        // Priority 3: PagedHistory leaves (strict leaf-to-root).
        while (freed < target_bytes) {
            const NodeId nid = next_victim(LruKind::DeviceLeaf);
            if (nid == kInvalidId) break;
            freed += impl_->drop_device_leaf(nid, fence);
        }
        return freed;
    }

    // Host tier: StateCheckpoints first, then Host PagedHistory leaves.
    while (freed < target_bytes) {
        const NodeId nid = next_victim(LruKind::HostCheckpoint);
        if (nid == kInvalidId) break;
        auto& node              = impl_->nodes.at(nid);
        const std::size_t bytes = node.host_checkpoint->total_bytes();
        impl_->retirement.defer(StorageTier::Host, std::move(node.host_checkpoint->slots),
                                detail::merge_fence(fence, node.host_retire_fence));
        node.host_checkpoint.reset();
        freed += bytes;
        impl_->refresh_node_lrus(nid);
        impl_->maybe_erase_node(nid);
    }

    while (freed < target_bytes) {
        const NodeId nid = next_victim(LruKind::HostLeaf);
        if (nid == kInvalidId) break;
        freed += impl_->drop_host_leaf(nid, fence);
    }
    return freed;
}

std::size_t ContextStore::advance_completed_epochs(CompletedEpochs completed) {
    return impl_->retirement.advance(completed);
}

ReaderLeaseId ContextStore::acquire_remote_reader(PeerId peer, StorageTier tier,
                                                  std::span<const NodeId> node_ids) {
    if (node_ids.empty()) {
        throw std::invalid_argument("ContextStore::acquire_remote_reader requires non-empty nodes");
    }
    for (NodeId nid : node_ids) {
        const auto& node = impl_->require_node(nid);
        const bool present =
            tier == StorageTier::Device ? node.device_block_present : node.host_block_present;
        if (!present) {
            throw std::invalid_argument("ContextStore::acquire_remote_reader node absent on tier");
        }
    }

    const ReaderLeaseId id = impl_->next_lease_id++;
    ReaderLease lease;
    lease.id   = id;
    lease.peer = peer;
    lease.tier = tier;
    lease.nodes.assign(node_ids.begin(), node_ids.end());

    for (NodeId nid : lease.nodes) {
        auto& node = impl_->nodes.at(nid);
        if (tier == StorageTier::Device) {
            ++node.device_remote_readers;
        } else {
            ++node.host_remote_readers;
        }
        impl_->refresh_node_lrus(nid);
    }

    impl_->leases.emplace(id, std::move(lease));
    return id;
}

void ContextStore::release_remote_reader(ReaderLeaseId lease_id, RetirementFence fence) {
    const auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) {
        throw std::out_of_range("ContextStore::release_remote_reader unknown ReaderLeaseId");
    }
    if (it->second.quarantined) {
        throw std::logic_error(
            "ContextStore::release_remote_reader cannot normally release a quarantined lease");
    }
    auto lease = std::move(it->second);
    impl_->leases.erase(it);

    for (NodeId nid : lease.nodes) {
        auto& node = impl_->nodes.at(nid);
        if (lease.tier == StorageTier::Device) {
            --node.device_remote_readers;
            node.device_retire_fence = detail::merge_fence(node.device_retire_fence, fence);
        } else {
            --node.host_remote_readers;
            node.host_retire_fence = detail::merge_fence(node.host_retire_fence, fence);
        }
        impl_->refresh_node_lrus(nid);
    }
}

std::size_t ContextStore::quarantine_peer(PeerId peer) {
    std::size_t count = 0;
    for (auto& [lid, lease] : impl_->leases) {
        (void)lid;
        if (lease.peer != peer || lease.quarantined) continue;
        lease.quarantined = true;
        ++count;
        for (NodeId nid : lease.nodes) {
            auto& node = impl_->nodes.at(nid);
            if (lease.tier == StorageTier::Device) {
                --node.device_remote_readers;
                ++node.device_quarantined_readers;
            } else {
                --node.host_remote_readers;
                ++node.host_quarantined_readers;
            }
            impl_->refresh_node_lrus(nid);
        }
    }
    return count;
}

std::size_t ContextStore::release_quarantined_peer(PeerId peer, RetirementFence fence) {
    std::vector<ReaderLeaseId> to_remove;
    for (const auto& [lid, lease] : impl_->leases) {
        if (lease.peer == peer && lease.quarantined) { to_remove.push_back(lid); }
    }

    for (ReaderLeaseId lid : to_remove) {
        auto lease = std::move(impl_->leases.at(lid));
        impl_->leases.erase(lid);
        for (NodeId nid : lease.nodes) {
            auto& node = impl_->nodes.at(nid);
            if (lease.tier == StorageTier::Device) {
                --node.device_quarantined_readers;
                node.device_retire_fence = detail::merge_fence(node.device_retire_fence, fence);
            } else {
                --node.host_quarantined_readers;
                node.host_retire_fence = detail::merge_fence(node.host_retire_fence, fence);
            }
            impl_->refresh_node_lrus(nid);
        }
    }

    return to_remove.size() + impl_->retirement.release_quarantined_peer(peer, fence);
}

std::optional<MigrationPlan> ContextStore::begin_demote_to_host(NodeId node_id,
                                                                MigrationTarget target) {
    if (!impl_->host.enabled()) return std::nullopt;
    auto& node = impl_->require_node(node_id);

    InFlightMigration mig;
    mig.id             = impl_->next_migration_id++;
    mig.node_id        = node_id;
    mig.target         = target;
    mig.demote_to_host = true;

    MigrationPlan plan;
    plan.id = mig.id;

    if (target == MigrationTarget::PagedBlock) {
        if (!node.device_block_present || node.host_block_present || node.device_block_migrating ||
            node.host_block_migrating) {
            return std::nullopt;
        }
        if (impl_->owns_block(node.block_idx)) {
            auto dst = impl_->alloc_block_handle(StorageTier::Host);
            if (!dst) return std::nullopt;
            plan.copies    = impl_->build_copies(StorageTier::Device, node.device_block.slots,
                                                 StorageTier::Host, dst->slots);
            mig.dest_block = std::move(*dst);
        } else {
            mig.dest_block = BlockHandle{StorageTier::Host, {}};
        }
        node.device_block_migrating = true;
    } else {
        if (!node.device_checkpoint.has_value() || node.host_checkpoint.has_value() ||
            node.device_ckpt_migrating || node.host_ckpt_migrating ||
            !impl_->schema.has_durable_fixed_state) {
            return std::nullopt;
        }
        auto dst = impl_->alloc_state_handle(StorageTier::Host, /*immutable=*/true);
        if (!dst) return std::nullopt;
        plan.copies    = impl_->build_copies(StorageTier::Device, node.device_checkpoint->slots,
                                             StorageTier::Host, dst->slots);
        mig.dest_state = std::move(*dst);
        node.device_ckpt_migrating = true;
    }

    impl_->refresh_node_lrus(node_id);
    impl_->migrations.emplace(mig.id, std::move(mig));
    return plan;
}

void ContextStore::complete_demote_to_host(MigrationId id, RetirementFence source_fence,
                                           bool drop_device) {
    const auto it = impl_->migrations.find(id);
    if (it == impl_->migrations.end() || !it->second.demote_to_host) {
        throw std::out_of_range("ContextStore::complete_demote_to_host unknown MigrationId");
    }
    auto mig = std::move(it->second);
    impl_->migrations.erase(it);

    auto& node = impl_->nodes.at(mig.node_id);
    if (mig.target == MigrationTarget::PagedBlock) {
        node.device_block_migrating = false;
        node.host_block_present     = true;
        node.host_block             = std::move(*mig.dest_block);
        if (node.parent != kInvalidId) {
            ++impl_->nodes.at(node.parent).host_child_count;
            impl_->refresh_node_lrus(node.parent);
        }
        impl_->emit_delta(node.key, StorageTier::Host, PrefixDeltaOp::Added);

        const bool can_drop_device = drop_device && node.device_child_count == 0 &&
                                     node.pin_count == 0 && node.device_remote_readers == 0 &&
                                     node.device_quarantined_readers == 0 &&
                                     !node.device_ckpt_migrating;
        if (can_drop_device) {
            (void)impl_->drop_device_leaf(mig.node_id, source_fence);
            return;
        }
    } else {
        node.device_ckpt_migrating = false;
        node.host_checkpoint       = std::move(*mig.dest_state);
        const bool can_drop_device = drop_device && node.pin_count == 0 &&
                                     node.device_remote_readers == 0 &&
                                     node.device_quarantined_readers == 0;
        if (can_drop_device && node.device_checkpoint.has_value()) {
            impl_->retirement.defer(StorageTier::Device, std::move(node.device_checkpoint->slots),
                                    detail::merge_fence(source_fence, node.device_retire_fence));
            node.device_checkpoint.reset();
        }
    }
    impl_->refresh_node_lrus(mig.node_id);
}

void ContextStore::abort_demote_to_host(MigrationId id) {
    const auto it = impl_->migrations.find(id);
    if (it == impl_->migrations.end() || !it->second.demote_to_host) {
        throw std::out_of_range("ContextStore::abort_demote_to_host unknown MigrationId");
    }
    auto mig = std::move(it->second);
    impl_->migrations.erase(it);

    auto& node = impl_->nodes.at(mig.node_id);
    if (mig.target == MigrationTarget::PagedBlock) {
        node.device_block_migrating = false;
        if (mig.dest_block) impl_->free_slots_now(StorageTier::Host, mig.dest_block->slots);
    } else {
        node.device_ckpt_migrating = false;
        if (mig.dest_state) impl_->free_slots_now(StorageTier::Host, mig.dest_state->slots);
    }
    impl_->refresh_node_lrus(mig.node_id);
}

std::optional<MigrationPlan> ContextStore::begin_promote_to_device(NodeId node_id,
                                                                   MigrationTarget target) {
    auto& node = impl_->require_node(node_id);

    InFlightMigration mig;
    mig.id             = impl_->next_migration_id++;
    mig.node_id        = node_id;
    mig.target         = target;
    mig.demote_to_host = false;

    MigrationPlan plan;
    plan.id = mig.id;

    if (target == MigrationTarget::PagedBlock) {
        if (!node.host_block_present || node.device_block_present || node.host_block_migrating ||
            node.device_block_migrating) {
            return std::nullopt;
        }
        if (impl_->owns_block(node.block_idx)) {
            auto dst = impl_->alloc_block_handle(StorageTier::Device);
            if (!dst) return std::nullopt;
            plan.copies    = impl_->build_copies(StorageTier::Host, node.host_block.slots,
                                                 StorageTier::Device, dst->slots);
            mig.dest_block = std::move(*dst);
        } else {
            mig.dest_block = BlockHandle{StorageTier::Device, {}};
        }
        node.host_block_migrating = true;
    } else {
        if (!node.host_checkpoint.has_value() || node.device_checkpoint.has_value() ||
            node.host_ckpt_migrating || node.device_ckpt_migrating) {
            return std::nullopt;
        }
        auto dst = impl_->alloc_state_handle(StorageTier::Device, /*immutable=*/true);
        if (!dst) return std::nullopt;
        plan.copies    = impl_->build_copies(StorageTier::Host, node.host_checkpoint->slots,
                                             StorageTier::Device, dst->slots);
        mig.dest_state = std::move(*dst);
        node.host_ckpt_migrating = true;
    }

    impl_->refresh_node_lrus(node_id);
    impl_->migrations.emplace(mig.id, std::move(mig));
    return plan;
}

void ContextStore::complete_promote_to_device(MigrationId id, RetirementFence transfer_fence) {
    const auto it = impl_->migrations.find(id);
    if (it == impl_->migrations.end() || it->second.demote_to_host) {
        throw std::out_of_range("ContextStore::complete_promote_to_device unknown MigrationId");
    }
    auto mig = std::move(it->second);
    impl_->migrations.erase(it);

    auto& node = impl_->nodes.at(mig.node_id);
    if (mig.target == MigrationTarget::PagedBlock) {
        node.host_block_migrating = false;
        node.host_retire_fence    = detail::merge_fence(node.host_retire_fence, transfer_fence);
        node.device_block_present = true;
        node.device_block         = std::move(*mig.dest_block);
        if (node.parent != kInvalidId) {
            ++impl_->nodes.at(node.parent).device_child_count;
            impl_->refresh_node_lrus(node.parent);
        }
        impl_->emit_delta(node.key, StorageTier::Device, PrefixDeltaOp::Added);
    } else {
        node.host_ckpt_migrating = false;
        node.host_retire_fence   = detail::merge_fence(node.host_retire_fence, transfer_fence);
        node.device_checkpoint   = std::move(*mig.dest_state);
    }
    impl_->refresh_node_lrus(mig.node_id);
}

void ContextStore::abort_promote_to_device(MigrationId id) {
    const auto it = impl_->migrations.find(id);
    if (it == impl_->migrations.end() || it->second.demote_to_host) {
        throw std::out_of_range("ContextStore::abort_promote_to_device unknown MigrationId");
    }
    auto mig = std::move(it->second);
    impl_->migrations.erase(it);

    auto& node = impl_->nodes.at(mig.node_id);
    if (mig.target == MigrationTarget::PagedBlock) {
        node.host_block_migrating = false;
        if (mig.dest_block) impl_->free_slots_now(StorageTier::Device, mig.dest_block->slots);
    } else {
        node.host_ckpt_migrating = false;
        if (mig.dest_state) impl_->free_slots_now(StorageTier::Device, mig.dest_state->slots);
    }
    impl_->refresh_node_lrus(mig.node_id);
}

TieredCapacity ContextStore::capacity() const {
    TieredCapacity out;
    out.device                 = impl_->compute_tier_capacity(StorageTier::Device);
    out.host                   = impl_->compute_tier_capacity(StorageTier::Host);
    out.cpu_reserved_bytes     = impl_->cpu_reserved_bytes;
    out.shared_physical_memory = impl_->config.shared_physical_memory;
    return out;
}

DeltaPollResult ContextStore::poll_prefix_deltas(std::uint64_t after_seq) const {
    DeltaPollResult res;
    res.next_seq_no = impl_->next_delta_seq - 1;
    if (after_seq >= res.next_seq_no) return res;

    const std::uint64_t oldest_seq = impl_->delta_count > impl_->delta_ring.size()
                                         ? (impl_->next_delta_seq - impl_->delta_ring.size())
                                         : 1;
    if (after_seq + 1 < oldest_seq) {
        res.overflowed = true;
        return res;
    }

    const std::uint64_t first = after_seq + 1;
    res.deltas.reserve(static_cast<std::size_t>(res.next_seq_no - after_seq));
    for (std::uint64_t seq = first; seq <= res.next_seq_no; ++seq) {
        res.deltas.push_back(impl_->delta_ring[(seq - 1) % impl_->delta_ring.size()]);
    }
    return res;
}

std::vector<PrefixKey> ContextStore::snapshot_prefix_keys(StorageTier tier) const {
    std::vector<PrefixKey> keys;
    keys.reserve(impl_->nodes.size());
    for (const auto& [nid, n] : impl_->nodes) {
        (void)nid;
        const bool present =
            tier == StorageTier::Device ? n.device_block_present : n.host_block_present;
        if (present) keys.push_back(n.key);
    }
    return keys;
}

std::size_t ContextStore::node_count() const noexcept { return impl_->nodes.size(); }

std::size_t ContextStore::sequence_count() const noexcept { return impl_->sequences.size(); }

const BlockHandle* ContextStore::node_block(NodeId node_id, StorageTier tier) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end()) return nullptr;
    const auto& n = it->second;
    if (tier == StorageTier::Device) { return n.device_block_present ? &n.device_block : nullptr; }
    return n.host_block_present ? &n.host_block : nullptr;
}

const StateHandle* ContextStore::node_checkpoint(NodeId node_id, StorageTier tier) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end()) return nullptr;
    const auto& n = it->second;
    if (tier == StorageTier::Device) {
        return n.device_checkpoint ? &*n.device_checkpoint : nullptr;
    }
    return n.host_checkpoint ? &*n.host_checkpoint : nullptr;
}

const WarmHintHandle* ContextStore::node_warm_hint(NodeId node_id) const {
    const auto it = impl_->nodes.find(node_id);
    if (it == impl_->nodes.end()) return nullptr;
    return it->second.device_warm_hint ? &*it->second.device_warm_hint : nullptr;
}

} // namespace ninfer::context
