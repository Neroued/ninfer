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

struct PrefixMatch {
    std::uint32_t matched_blocks      = 0; // Effective reusable blocks (state + SWA tail verified)
    std::uint32_t raw_kv_blocks       = 0; // Longest KV chain before state/SWA constraint
    std::vector<NodeId> node_ids;          // Length == matched_blocks
    std::optional<NodeId> checkpoint_node;
    StorageTier checkpoint_tier       = StorageTier::Device;
    std::uint32_t host_only_blocks    = 0; // DeviceResident track blocks needing H2D promote
    std::uint32_t exact_replay_tokens = 0; // Non-zero only when matched_blocks > 0 & replay state
    bool wants_checkpoint_hint        = false;
};

struct AttachResult {
    TableRow table_row = kInvalidIndex;
    std::vector<NodeId> blocks_needing_promote;
    bool needs_state_promote = false;
};

struct BlockPublishResult {
    NodeId node_id        = kInvalidId;
    bool deduplicated     = false;
    bool wants_checkpoint = false;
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
// Single contiguous VA dual-zone physical allocator (Low-end PagedTrack[] slabs + High-end uniform
// StateImage pool), Radix prefix tree with decoupled 5-list O(1) LRUs, Paged SWA trailing-window
// verification, HostDirect tracks, zero-copy CoW state checkpoints, incremental GPU step patches,
// full-reader union delayed retirement with peer quarantine, and O(1) exact capacity accounting.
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

    [[nodiscard]] std::vector<PrefixKey>
    compute_prefix_keys(std::uint64_t namespace_id, std::span<const TokenId> tokens,
                        std::span<const MultimodalTag> mm_tags = {}) const;

    [[nodiscard]] bool owns_block(std::uint32_t logical_block_index) const noexcept;

    [[nodiscard]] PrefixMatch match_prefix(std::span<const PrefixKey> keys,
                                           bool allow_host_hit = true) const;

    // Active sequence lifecycle (single active StateImage slot + stable table_row).
    [[nodiscard]] SequenceId create_sequence();

    [[nodiscard]] std::optional<AttachResult>
    attach_prefix(SequenceId seq, const PrefixMatch& match, ContextStepPatch* patch = nullptr);

    // Allocates any needed tail pages across all tracks and produces the sequence's StateBinding
    // (src == dst for in-place decode; src != dst for zero-copy CoW from shared/published state).
    [[nodiscard]] bool prepare_step(SequenceId seq,
                                    std::span<const std::uint32_t> target_track_blocks,
                                    bool checkpoint_this_step, ContextStepPatch& patch,
                                    RetirementFence relocate_fence = {},
                                    std::uint64_t step_id          = 0,
                                    bool speculative_state_cow     = false);

    // Commits a prepared step: releases its borrowed checkpoint / PromoteH2D pin and retires
    // any saved speculative CoW source slot (matched by step_id when non-zero, or FIFO when 0).
    void commit_step(SequenceId seq, RetirementFence cow_retire_fence = {},
                     std::uint64_t step_id = 0);

    // Rolls back a discarded optimistic step (e.g., Overlap=1 discard): retires the tentative
    // destination StateImage slot and restores the pre-step StateImage slot/borrow cleanly!
    bool rollback_step(SequenceId seq, RetirementFence discard_fence = {},
                       std::uint64_t step_id = 0);

    // Single-track tail allocation helper (defaults to track 0).
    [[nodiscard]] std::optional<SlotRef> allocate_tail_block(SequenceId seq,
                                                             std::uint32_t track_id  = 0,
                                                             ContextStepPatch* patch = nullptr);

    // Publishes all tail tracks present at block_index into the Prefix tree.
    [[nodiscard]] BlockPublishResult publish_full_block(SequenceId seq, std::uint32_t block_index,
                                                        PrefixKey key,
                                                        RetirementFence dedup_fence = {},
                                                        ContextStepPatch* patch     = nullptr);

    // Zero-copy publishes the sequence's current state as an immutable checkpoint on node_id.
    // Marks the active slot shared-immutable so subsequent steps automatically CoW (src != dst).
    [[nodiscard]] bool publish_state_checkpoint(SequenceId seq, NodeId node_id,
                                                RetirementFence replace_fence = {});

    // Releases expired sliding-window prefix blocks (< floor(frontier/block_tokens) - W_b) for
    // a Paged SWA track, returning the number of blocks unbound from the sequence.
    std::size_t release_prefix_window(SequenceId seq, std::uint32_t track_id,
                                      std::uint32_t current_frontier_tokens,
                                      RetirementFence fence = {});

    // Speculative tail rollback: drops unpublished tail blocks >= keep_blocks (per-track or all).
    std::size_t truncate_sequence(SequenceId seq, std::span<const std::uint32_t> keep_track_blocks,
                                  RetirementFence fence = {});
    std::size_t truncate_sequence(SequenceId seq, std::uint32_t keep_blocks,
                                  RetirementFence fence = {});

    void release_sequence(SequenceId seq, RetirementFence fence = {});

    // Inspection helpers.
    [[nodiscard]] TableRow table_row(SequenceId seq) const;
    [[nodiscard]] std::uint32_t sequence_total_blocks(SequenceId seq,
                                                      std::uint32_t track_id = 0) const;
    [[nodiscard]] std::optional<SlotRef> sequence_block(SequenceId seq, std::uint32_t track_id,
                                                        std::uint32_t block_index) const;
    [[nodiscard]] std::optional<SlotRef> active_state(SequenceId seq) const;

    // 3-level waterline retraction (trim high free -> evict tail cold -> bounded tail relocation).
    // Returns total bytes reclaimed into the shared waterline gap.
    std::size_t retract_waterline(StorageTier tier, std::size_t min_gap_bytes,
                                  ContextStepPatch& patch, RetirementFence fence = {});

    // Remote reader leases (PD export / RDMA / IPC) and full-reader union delayed retirement.
    [[nodiscard]] ReaderLeaseId acquire_remote_reader(PeerId peer, StorageTier tier,
                                                      std::span<const NodeId> node_ids);
    void release_remote_reader(ReaderLeaseId lease_id, RetirementFence fence = {});
    std::size_t quarantine_peer(PeerId peer);
    std::size_t release_quarantined_peer(PeerId peer, RetirementFence fence = {});
    std::size_t advance_completed_epochs(CompletedEpochs completed);

    // Decoupled O(1) LRU eviction (StateImage first, then leaf-to-root KV respecting SWA tails).
    std::size_t evict_to_free(StorageTier tier, std::size_t target_bytes,
                              std::span<const NodeId> excluded_nodes = {},
                              RetirementFence fence                  = {});

    // Asynchronous Host <-> Device tier migration (KV blocks and State checkpoints stay decoupled).
    [[nodiscard]] std::optional<MigrationPlan> begin_demote_to_host(NodeId node_id,
                                                                    MigrationTarget target);
    void complete_demote_to_host(MigrationId id, RetirementFence transfer_fence = {},
                                 bool drop_device = true);
    void abort_demote_to_host(MigrationId id);

    [[nodiscard]] std::optional<MigrationPlan> begin_promote_to_device(NodeId node_id,
                                                                       MigrationTarget target);
    void complete_promote_to_device(MigrationId id, RetirementFence transfer_fence = {},
                                    ContextStepPatch* patch = nullptr);
    void abort_promote_to_device(MigrationId id);

    // O(1) exact capacity telemetry, admission check, and incremental PrefixDelta sync.
    [[nodiscard]] TieredCapacity capacity() const;
    [[nodiscard]] bool can_admit(const AdmissionDemand& demand) const noexcept;
    [[nodiscard]] DeltaPollResult poll_prefix_deltas(std::uint64_t after_seq) const;
    [[nodiscard]] std::vector<PrefixKey> snapshot_prefix_keys(StorageTier tier) const;

    [[nodiscard]] std::size_t node_count() const noexcept;
    [[nodiscard]] std::size_t sequence_count() const noexcept;
    [[nodiscard]] std::optional<SlotRef> node_block(NodeId node_id, std::uint32_t track_id,
                                                    StorageTier tier) const;
    [[nodiscard]] std::optional<SlotRef> node_checkpoint(NodeId node_id, StorageTier tier) const;
    [[nodiscard]] bool node_wants_checkpoint(NodeId node_id) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::context
