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

struct PrefixMatchOptions {
    bool allow_host_hit             = true;
    bool require_exact              = false;
    bool require_checkpoint         = false; // Require Exact provenance + >= EncoderRegion1Only checkpoint (no cold replay)
    std::uint32_t prompt_tokens     = 0; // Total prompt length (used for cold tail-window cap)
    std::uint32_t min_uncached_tail = 0; // Minimum uncached tail required when tip lacks FullYoCo/FullExact
};

struct PrefixMatch {
    std::uint32_t matched_blocks                 = 0; // Effective reusable blocks (state + SWA tail verified)
    std::uint32_t raw_kv_blocks                  = 0; // Longest KV chain before state/SWA constraint
    std::vector<NodeId> node_ids;                     // Length == matched_blocks
    std::optional<NodeId> checkpoint_node;
    StorageTier checkpoint_tier                  = StorageTier::Device;
    CheckpointScope checkpoint_scope             = CheckpointScope::None;
    KvProvenance provenance                      = KvProvenance::Exact;
    std::uint32_t host_only_blocks               = 0; // DeviceResident track blocks needing H2D promote
    std::uint32_t exact_replay_tokens            = 0; // Non-zero only when matched_blocks > 0 & replay state
    bool wants_checkpoint_hint                   = false;

    // Cost-aware Host vs Device match breakdown:
    //   device_only_blocks: deepest reusable match requiring 0 bytes of H2D promotion.
    //   host_promote_bytes: exact total H2D bytes (Host KV blocks + Host StateImage) required for
    //                       matched_blocks beyond what is already resident on Device.
    //   fork_hint_blocks:   exact logical block indices along raw_kv_blocks needing a checkpoint.
    std::uint32_t device_only_blocks             = 0;
    std::optional<NodeId> device_only_checkpoint_node;
    CheckpointScope device_only_checkpoint_scope = CheckpointScope::None;
    std::size_t host_promote_bytes               = 0;
    std::vector<std::uint32_t> fork_hint_blocks;
    std::vector<NodeId> promote_kv_nodes;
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

struct DemoteCandidate {
    NodeId node_id         = kInvalidId;
    MigrationTarget target = MigrationTarget::StateCheckpoint;
    CheckpointTier tier    = CheckpointTier::SparseStride;
    std::size_t bytes      = 0;
};

enum class ReclaimResult {
    Retry, // Storage released immediately. The allocator still decides physical fit.
    PendingRetirement,
    Exhausted,
};

struct DeviceStepCapacity {
    bool state_slot_available = false; // Reusable or allocatable without relocation or eviction.
    std::size_t evictable_bytes = 0;
    std::size_t retiring_bytes  = 0;
};

struct DeltaPollResult {
    std::vector<PrefixDelta> deltas;
    std::uint64_t next_seq_no = 0;
    bool overflowed           = false;
};

struct ExportedTrackBlocks {
    std::uint32_t track_id         = 0;
    std::uint32_t published_blocks = 0;
    // Physical slots for logical blocks [0..blocks.size()); invalid SlotRef for unowned CP/SWA holes.
    std::vector<SlotRef> blocks;
};

struct ExportedSequenceContext {
    ReaderLeaseId lease_id = kInvalidId;
    std::vector<NodeId> pinned_nodes;
    std::vector<ExportedTrackBlocks> tracks;
    std::optional<SlotRef> state_slot;
    std::size_t ephemeral_bytes = 0;
};

struct ImportKvMatch {
    std::uint32_t matched_blocks = 0;
    std::vector<NodeId> node_ids;
};

struct PdImportShortfall {
    StorageTier tier = StorageTier::Device;
    std::size_t slab_bytes = 0; // Zero for non-arena failures such as exhausted table rows.
};

struct PdImportAllocation {
    SequenceId seq_id            = kInvalidId;
    TableRow table_row           = kInvalidIndex;
    std::uint32_t matched_blocks = 0;
    // Per track: published_blocks == locally skipped prefix blocks; blocks[published_blocks..) are
    // newly allocated Delta + tail slots that must be filled by PD transfer.
    std::vector<ExportedTrackBlocks> tracks;
    std::optional<SlotRef> state_slot;
};

// Pure-CPU L3 Unified Polymorphic Context Store.
// Single contiguous VA dual-zone physical allocator (Low-end PagedTrack[] slabs + High-end uniform
// StateImage pool), Radix prefix tree with topology-consistent 5-Pass O(1) tiered LRU eviction
// (DeadTailKv + Host-backed priority + soft State guardrail + age-balanced competition), Paged SWA
// trailing-window verification, HostDirect tracks, zero-copy CoW state checkpoints (including
// Overlap=1 CowFreezeSource and ReplaySSM spec checkpoint slots), incremental GPU step patches,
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
                                           PrefixMatchOptions options) const;
    [[nodiscard]] PrefixMatch match_prefix(std::span<const PrefixKey> keys,
                                           bool allow_host_hit = true) const;

    // Active sequence lifecycle (single active StateImage slot + stable table_row).
    [[nodiscard]] SequenceId create_sequence();

    // A local shifted frontier needs a patch to copy its immutable template into a
    // writable tail. Allocation failure leaves the sequence available for retry.
    [[nodiscard]] std::optional<AttachResult>
    attach_prefix(SequenceId seq, const PrefixMatch& match, ContextStepPatch* patch = nullptr);

    // Allocates any needed tail pages across all tracks and produces the sequence's StateBinding
    // (src == dst for in-place decode; src != dst for zero-copy CoW from shared/published state or
    // Overlap=1 CowFreezeSource). If CowFreezeSource cannot allocate a fresh slot without
    // preemption, gracefully falls back to in-place Normal and sets *out_froze_source = false.
    [[nodiscard]] bool prepare_step(SequenceId seq,
                                    std::span<const std::uint32_t> target_track_blocks,
                                    StateStepAction state_action, ContextStepPatch& patch,
                                    RetirementFence relocate_fence             = {},
                                    std::uint64_t step_id                      = 0,
                                    bool speculative_state_cow                 = false,
                                    bool* out_froze_source                     = nullptr,
                                    std::optional<RetirementFence> evict_fence = std::nullopt);

    // Commits a prepared step: releases its borrowed checkpoint / PromoteH2D pin and retires
    // any saved speculative CoW source slot (matched by step_id when non-zero, or FIFO when 0).
    void commit_step(SequenceId seq, RetirementFence cow_retire_fence = {},
                     std::uint64_t step_id = 0);

    // Rolls back a previously prepared speculative/optimistic step (matched by step_id when
    // non-zero, or LIFO when 0), restoring the pre-step StateImage slot/borrow and retiring the
    // tentative destination slot. Handles Overlap=1 CowFreezeSource rollback cleanly whether or
    // not publish_frozen_checkpoint already committed the frozen source to a Radix node.
    bool rollback_step(SequenceId seq, RetirementFence discard_fence = {},
                       std::uint64_t step_id = 0);

    // Single-track tail allocation helper (used for PD import staging or direct track growth).
    [[nodiscard]] std::optional<SlotRef>
    allocate_tail_block(SequenceId seq, std::uint32_t track_id = 0,
                        ContextStepPatch* patch = nullptr);

    // Publishes one completed main block. Shifted tracks seal the preceding page and
    // keep this page private. With a patch, snapshot it for future forks when space
    // permits. A nonzero compute fence covers already issued flights; submit the
    // resulting copy in the next compute patch, before any dependent page-table use.
    [[nodiscard]] BlockPublishResult
    publish_full_block(SequenceId seq, std::uint32_t block_index, PrefixKey key,
                       RetirementFence dedup_fence = {}, ContextStepPatch* patch = nullptr,
                       KvProvenance provenance = KvProvenance::Exact);

    // Zero-copy publishes seq's current active StateImage as an immutable Device checkpoint on
    // node_id (seq transitions to borrowing it and auto-CoWs on next prepare_step).
    bool publish_state_checkpoint(SequenceId seq, NodeId node_id,
                                  RetirementFence replace_fence = {},
                                  CheckpointTier tier           = CheckpointTier::TurnAnchor,
                                  CheckpointScope scope         = CheckpointScope::FullExact);

    // Zero-copy publishes the source slot frozen by prepare_step(CowFreezeSource, freeze_step_id)
    // as an immutable Device checkpoint on node_id (used under Overlap=1 when step k commits
    // while step k+1 is still in flight reading that frozen slot).
    bool publish_frozen_checkpoint(SequenceId seq, std::uint64_t freeze_step_id, NodeId node_id,
                                   RetirementFence replace_fence = {},
                                   CheckpointTier tier           = CheckpointTier::TurnAnchor,
                                   CheckpointScope scope         = CheckpointScope::FullExact);

    void discard_frozen_checkpoint(SequenceId seq, std::uint64_t freeze_step_id,
                                   RetirementFence fence = {});

    // Allocates an optional scratch StateImage slot for ReplaySSM cross-boundary fold capture.
    // Returns nullopt silently when HBM cannot supply a slot (never triggers preemption).
    [[nodiscard]] std::optional<std::uint64_t>
    allocate_spec_checkpoint_slot(SequenceId seq, std::uint64_t step_id, ContextStepPatch& patch,
                                  RetirementFence relocate_fence             = {},
                                  std::optional<RetirementFence> evict_fence = std::nullopt);

    bool commit_spec_checkpoint_slot(SequenceId seq, std::uint64_t step_id, NodeId node_id,
                                     RetirementFence replace_fence = {},
                                     CheckpointTier tier           = CheckpointTier::TurnAnchor,
                                     CheckpointScope scope         = CheckpointScope::FullExact);

    void release_spec_checkpoint_slot(SequenceId seq, std::uint64_t step_id,
                                      RetirementFence fence = {});

    // Explicitly drops one unpinned checkpoint on a node (used by Rolling Turn-Tail replacement).
    bool evict_node_checkpoint(NodeId node_id, StorageTier tier, RetirementFence fence = {});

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
    [[nodiscard]] NodeId sequence_node_at(SequenceId seq, std::uint32_t block_index) const noexcept;

    // 3-level waterline retraction (trim high free -> evict tail cold -> bounded tail relocation).
    // Returns total bytes reclaimed into the shared waterline gap.
    std::size_t retract_waterline(StorageTier tier, std::size_t min_gap_bytes,
                                  ContextStepPatch& patch, RetirementFence fence = {},
                                  std::optional<RetirementFence> evict_fence = std::nullopt);

    [[nodiscard]] std::uint32_t sequence_published_blocks(SequenceId seq,
                                                          std::uint32_t track_id = 0) const;
    void set_sequence_importing(SequenceId seq, bool importing);

    // Remote reader leases (PD export / RDMA / IPC) and full-reader union delayed retirement.
    [[nodiscard]] ReaderLeaseId acquire_remote_reader(PeerId peer, StorageTier tier,
                                                      std::span<const NodeId> node_ids,
                                                      bool pin_host_tier = false);
    [[nodiscard]] std::vector<PrefixKey> prefix_path_keys(std::span<const NodeId> path) const;
    // Zero-copy atomic export of a completed sequence BEFORE release_sequence():
    // pins all published Radix blocks and transfers ownership of unpublished tail pages + private
    // terminal StateImage directly into a non-relocatable (PinnedExternal) RemoteLease.
    [[nodiscard]] ExportedSequenceContext export_sequence_context(SequenceId seq,
                                                                  PeerId peer = {});
    bool bind_remote_reader_peer(ReaderLeaseId lease_id, PeerId peer);
    std::size_t quarantine_lease(ReaderLeaseId lease_id, PeerId peer);
    void release_remote_reader(ReaderLeaseId lease_id, RetirementFence fence = {});
    std::size_t quarantine_peer(PeerId peer);
    std::size_t release_quarantined_peer(PeerId peer, RetirementFence fence = {});
    [[nodiscard]] std::size_t
    export_ephemeral_bytes(StorageTier tier = StorageTier::Device) const noexcept;
    std::size_t advance_completed_epochs(CompletedEpochs completed);

    // Decode-side Prefix-Delta PD import helpers (pins matched KV first to prevent self-eviction,
    // marks seq.importing=true to block waterline relocation during in-flight RDMA/IPC writes).
    [[nodiscard]] ImportKvMatch
    match_kv_prefix_for_import(std::span<const PrefixKey> keys,
                               std::span<const std::uint32_t> required_tracks = {}) const;
    [[nodiscard]] std::optional<PdImportAllocation>
    begin_pd_import_sequence(const ImportKvMatch& match,
                             std::span<const std::uint32_t> target_track_blocks,
                             bool allocate_private_state, ContextStepPatch* patch = nullptr,
                             RetirementFence evict_fence = {},
                             PdImportShortfall* shortfall = nullptr);
    void finalize_pd_import_sequence(SequenceId seq, std::span<const PrefixKey> full_block_keys,
                                     std::span<const std::uint32_t> publish_blocks_per_track,
                                     RetirementFence dedup_fence = {},
                                     ContextStepPatch* patch     = nullptr);

    // Evict for an allocation miss only when no prior reclaim is waiting on readers.
    // protected_path is an ordered root-to-tip PrefixMatch::node_ids or empty.
    [[nodiscard]] ReclaimResult reclaim_for_allocation(StorageTier tier, std::size_t target_bytes,
                                                       std::span<const NodeId> protected_path,
                                                       RetirementFence fence,
                                                       bool prefer_state_slot = false);
    // Changes when retirement, resource release or migration can unblock admission.
    [[nodiscard]] std::uint64_t allocation_epoch() const noexcept;

    // Logical bytes removed from cache, including slots parked behind the fence.
    std::size_t evict_to_free(StorageTier tier, std::size_t target_bytes,
                              std::span<const NodeId> excluded_nodes = {},
                              RetirementFence fence                  = {});

    // Bounded, incremental cold scan: unbacked checkpoints first, then live KV.
    // A scan may yield an empty batch while traversing an already-backed suffix.
    [[nodiscard]] std::vector<DemoteCandidate>
    pick_demote_candidates(std::size_t max_bytes, std::size_t max_kv_batch_blocks = 32,
                           bool allow_cold_sparse_state = true) const;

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

    // Coalescing query for concurrent Promoting requests hitting the same Host node.
    [[nodiscard]] std::optional<MigrationId>
    active_promote_migration(NodeId node_id, MigrationTarget target) const noexcept;
    [[nodiscard]] bool node_has_device_data(NodeId node_id, MigrationTarget target) const noexcept;

    // Allocation-free O(1) device pressure for per-sequence step preparation.
    // Mandatory new state storage, net of reusable slots and unallocated arena space.
    // Optional source freezes may fall back to an in-place step under pressure.
    [[nodiscard]] std::size_t step_state_reclaim_bytes(SequenceId seq, StateStepAction action,
                                                       bool speculative_state_cow) const;
    [[nodiscard]] DeviceStepCapacity device_step_capacity() const noexcept;

    // Full per-track capacity telemetry, admission check, and incremental PrefixDelta sync.
    [[nodiscard]] TieredCapacity capacity() const;
    [[nodiscard]] bool can_admit(const AdmissionDemand& demand) const noexcept;
    [[nodiscard]] DeltaPollResult poll_prefix_deltas(std::uint64_t after_seq) const;
    [[nodiscard]] std::vector<PrefixKey> snapshot_prefix_keys(StorageTier tier,
                                                              bool exact_only = false) const;

    [[nodiscard]] std::size_t node_count() const noexcept;
    [[nodiscard]] std::size_t sequence_count() const noexcept;
    [[nodiscard]] std::optional<SlotRef> node_block(NodeId node_id, std::uint32_t track_id,
                                                    StorageTier tier) const;
    [[nodiscard]] std::optional<SlotRef> node_checkpoint(NodeId node_id, StorageTier tier) const;
    [[nodiscard]] bool node_wants_checkpoint(NodeId node_id) const noexcept;
    [[nodiscard]] CheckpointTier node_checkpoint_tier(NodeId node_id) const noexcept;
    [[nodiscard]] CheckpointScope node_checkpoint_scope(NodeId node_id,
                                                        StorageTier tier) const noexcept;
    [[nodiscard]] KvProvenance node_provenance(NodeId node_id) const noexcept;
    [[nodiscard]] std::uint16_t node_checkpoint_hits(NodeId node_id) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::context
