#pragma once

#include "ninfer/context/arena.h"
#include "ninfer/context/schema.h"
#include "ninfer/context/types.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::context {

struct MultimodalTag {
    std::uint32_t block_index = 0;
    Hash128 mm_hash{};
};

struct PrefixMatch {
    std::uint32_t matched_blocks = 0;
    std::uint32_t raw_kv_blocks  = 0;
    std::vector<NodeId> node_ids;
    std::optional<NodeId> checkpoint_node;
    StorageTier checkpoint_tier       = StorageTier::Device;
    std::uint32_t host_only_blocks    = 0;
    std::uint32_t exact_replay_tokens = 0;
};

struct AttachResult {
    std::vector<TransferCopy> state_copies;
    std::vector<NodeId> blocks_needing_promote;
};

struct BlockPublishResult {
    NodeId node_id    = kInvalidId;
    bool deduplicated = false;
};

enum class MigrationTarget : std::uint8_t {
    PagedBlock,
    StateCheckpoint,
};

struct MigrationPlan {
    MigrationId id = kInvalidId;
    std::vector<TransferCopy> copies;
};

struct DeltaPollResult {
    std::vector<PrefixDelta> deltas;
    std::uint64_t next_seq_no = 0;
    bool overflowed           = false;
};

// Pure-CPU L3 Unified Polymorphic Context Store.
// Owns byte-offset arenas, slab pools, prefix Radix tree, decoupled 3-tier O(1) LRUs,
// full-reader union retirement with peer quarantine, Host tier migrations, and delta logs.
class ContextStore {
public:
    ContextStore(CompiledContextSchema schema, ContextStoreConfig config);
    ~ContextStore();

    ContextStore(const ContextStore&)            = delete;
    ContextStore& operator=(const ContextStore&) = delete;
    ContextStore(ContextStore&&) noexcept;
    ContextStore& operator=(ContextStore&&) noexcept;

    [[nodiscard]] const CompiledContextSchema& schema() const noexcept;
    [[nodiscard]] const ContextStoreConfig& config() const noexcept;

    // Prefix hashing and CP length-independent block rotation.
    [[nodiscard]] std::vector<PrefixKey>
    compute_prefix_keys(std::uint64_t namespace_id, std::span<const TokenId> tokens,
                        std::span<const MultimodalTag> mm_tags = {}) const;

    [[nodiscard]] bool owns_block(std::uint32_t logical_block_index) const noexcept;

    // Matches the longest reusable prefix. For hybrid models with DurableCheckpoint fixed state,
    // automatically truncates matched_blocks to the latest block that carries a valid checkpoint.
    [[nodiscard]] PrefixMatch match_prefix(std::span<const PrefixKey> keys,
                                           bool allow_host_hit = true) const;

    // Active sequence lifecycle.
    [[nodiscard]] SequenceId create_sequence(bool active_double_state_slot = false);

    // Atomically pins matched prefix nodes, allocates writable state slot(s), and builds CoW copy
    // descriptors. On allocation failure rolls back all partial state and returns std::nullopt.
    [[nodiscard]] std::optional<AttachResult>
    attach_prefix(SequenceId seq, const PrefixMatch& match, bool allocate_warm_hint = false);

    // Allocates an unpublished mutable tail block at the sequence's next logical block index.
    [[nodiscard]] std::optional<BlockHandle> allocate_tail_block(SequenceId seq);

    // Publishes the oldest unpublished tail block into the Prefix tree (deduplicating if the
    // exact key already exists under the same parent).
    [[nodiscard]] BlockPublishResult publish_full_block(SequenceId seq, std::uint32_t block_index,
                                                        PrefixKey key,
                                                        RetirementFence dedup_fence = {});

    // Publishes a sequence's current writable fixed state as an immutable checkpoint on node_id.
    // copy_mode=true allocates a separate immutable slot and returns copies;
    // copy_mode=false hands off the active slot zero-copy and allocates a fresh writable slot.
    [[nodiscard]] std::optional<std::vector<TransferCopy>>
    publish_state_checkpoint(SequenceId seq, NodeId node_id, bool copy_mode = true);

    // Attaches (moves) the sequence's warm hint onto a published prefix node for multi-turn reuse.
    [[nodiscard]] bool attach_warm_hint_to_node(SequenceId seq, NodeId node_id,
                                                RetirementFence replace_fence = {});

    // Ping-pong active state slot swap for Overlap Depth=1 non-speculative decoding.
    void swap_active_state_slot(SequenceId seq);

    [[nodiscard]] const StateHandle* active_state(SequenceId seq) const;
    [[nodiscard]] const StateHandle* previous_state(SequenceId seq) const;
    [[nodiscard]] const WarmHintHandle* active_warm_hint(SequenceId seq) const;
    [[nodiscard]] const BlockHandle* sequence_block(SequenceId seq,
                                                    std::uint32_t block_index) const;
    [[nodiscard]] std::uint32_t sequence_total_blocks(SequenceId seq) const;
    [[nodiscard]] std::uint32_t sequence_published_blocks(SequenceId seq) const;

    // Speculative rollback: drops unpublished tail blocks with index >= keep_total_blocks.
    std::uint32_t truncate_sequence(SequenceId seq, std::uint32_t keep_total_blocks,
                                    RetirementFence fence = {});

    // Releases sequence pins and retires all exclusive tail blocks, state slots, and warm hints.
    // Used for both normal completion and Recompute preemption.
    void release_sequence(SequenceId seq, RetirementFence fence = {});

    // Evicts cold unpinned entries in priority order: WarmHint -> StateCheckpoint -> Paged Leaf.
    std::size_t evict_to_free(StorageTier tier, std::size_t target_bytes,
                              RetirementFence fence                  = {},
                              std::span<const NodeId> excluded_nodes = {});

    // Advances completed local epochs and frees all retired slots whose fences are satisfied.
    std::size_t advance_completed_epochs(CompletedEpochs completed);

    // Remote PD reader leases and disconnect quarantine.
    [[nodiscard]] ReaderLeaseId acquire_remote_reader(PeerId peer, StorageTier tier,
                                                      std::span<const NodeId> node_ids);
    void release_remote_reader(ReaderLeaseId lease_id, RetirementFence fence = {});
    std::size_t quarantine_peer(PeerId peer);
    std::size_t release_quarantined_peer(PeerId peer, RetirementFence fence = {});

    // Host tier 3-phase asynchronous migrations (Device <-> Host).
    [[nodiscard]] std::optional<MigrationPlan> begin_demote_to_host(NodeId node_id,
                                                                    MigrationTarget target);
    void complete_demote_to_host(MigrationId id, RetirementFence source_fence = {},
                                 bool drop_device = true);
    void abort_demote_to_host(MigrationId id);

    [[nodiscard]] std::optional<MigrationPlan> begin_promote_to_device(NodeId node_id,
                                                                       MigrationTarget target);
    void complete_promote_to_device(MigrationId id, RetirementFence transfer_fence = {});
    void abort_promote_to_device(MigrationId id);

    // Capacity telemetry and incremental PrefixDelta sync for routing.
    [[nodiscard]] TieredCapacity capacity() const;
    [[nodiscard]] DeltaPollResult poll_prefix_deltas(std::uint64_t after_seq) const;
    [[nodiscard]] std::vector<PrefixKey> snapshot_prefix_keys(StorageTier tier) const;

    [[nodiscard]] std::size_t node_count() const noexcept;
    [[nodiscard]] std::size_t sequence_count() const noexcept;
    [[nodiscard]] const BlockHandle* node_block(NodeId node_id, StorageTier tier) const;
    [[nodiscard]] const StateHandle* node_checkpoint(NodeId node_id, StorageTier tier) const;
    [[nodiscard]] const WarmHintHandle* node_warm_hint(NodeId node_id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::context
