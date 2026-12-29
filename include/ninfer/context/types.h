#pragma once

#include "ninfer/core/small_vector.h"
#include "ninfer/hash.h"
#include "ninfer/types.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::context {

inline constexpr std::size_t kChunkBytes                = std::size_t{2} * 1024 * 1024;
inline constexpr std::uint32_t kMinPreferredSlabChunks  = 4;
inline constexpr std::uint32_t kMaxPreferredSlabChunks  = 16;
inline constexpr std::uint32_t kInvalidIndex            = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint32_t kStateTrackId            = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint64_t kInvalidId               = 0;
inline constexpr std::uint64_t kInvalidByteOffset       = std::numeric_limits<std::uint64_t>::max();

using PrefixKey     = Hash128;
using SequenceId    = std::uint64_t;
using NodeId        = std::uint64_t;
using ReaderLeaseId = std::uint64_t;
using MigrationId   = std::uint64_t;
using TableRow      = std::uint32_t;

// Strongly typed 256-byte-aligned device page offset (covers 1 TiB Device Arena in 4 bytes).
// Wrapping prevents accidental 32-bit left-shift overflow beyond 4 GiB.
struct PageOffset256 {
    static constexpr std::uint32_t kInvalidRaw = 0xFFFFFFFFu;
    std::uint32_t raw                          = kInvalidRaw;

    [[nodiscard]] constexpr bool valid() const noexcept { return raw != kInvalidRaw; }

    [[nodiscard]] constexpr std::uint64_t bytes() const noexcept {
        return static_cast<std::uint64_t>(raw) << 8;
    }

    [[nodiscard]] static constexpr PageOffset256 from_bytes(std::uint64_t byte_offset) noexcept {
        return PageOffset256{static_cast<std::uint32_t>(byte_offset >> 8)};
    }

    [[nodiscard]] static PageOffset256 from_bytes_checked(std::uint64_t byte_offset) {
        if ((byte_offset & 0xFFULL) != 0ULL) {
            throw std::invalid_argument("PageOffset256 requires 256-byte alignment");
        }
        const std::uint64_t shifted = byte_offset >> 8;
        if (shifted >= kInvalidRaw) {
            throw std::overflow_error("PageOffset256 exceeds 1 TiB addressable Device Arena limit");
        }
        return PageOffset256{static_cast<std::uint32_t>(shifted)};
    }

    friend constexpr bool operator==(PageOffset256, PageOffset256) noexcept = default;
};

enum class StorageTier : std::uint8_t {
    Device,
    Host,
};

enum class TrackResidency : std::uint8_t {
    DeviceResident, // Allocated in Device Arena; cold pages may demote to Host Arena.
    HostDirect,     // Allocated directly in Host Pinned Arena (0 B Device HBM; sparse prefetch).
};

enum class KvQuantFormat : std::uint8_t {
    None,
    Int8Group64F16,
    Fp8Group128Ue8m0,
    Nvfp4Group16Ue4m3,
    Custom,
    Mxfp4Group32Ue8m0, // FP4 E2M1 + 1x32 UE8M0 power-of-two scale
    Fp8Group32Ue8m0,   // FP8 E4M3FN + 1x32 UE8M0 power-of-two scale
    Fp8PerTokenFp32,   // FP8 E4M3FN + 1 FP32 scale per token/row (Planar in SWA ring/temp)
    Fp8Static,         // FP8 E4M3FN + static per-layer power-of-two scale (0 scale bytes)
};

enum class StatePersistence : std::uint8_t {
    Durable,             // Infinite/deep receptive field; checkpoint must be preserved (GDN/KDA/deep SWA).
    ExactBoundedReplay,  // Small exact receptive field; may skip cold persistence and replay tail tokens.
    HybridBoundedReplay, // Hybrid long-range paged KV + bounded SWA state; keeps warm checkpoints without DeadTailKv.
};

enum class KvProvenance : std::uint8_t {
    Exact               = 0, // Produced from exact history or FullExact checkpoint (safe for Exact & PD import).
    ApproxEncoderReplay = 1, // Produced after cold empty-ring SWA replay (Bounded Replay only, never Exact).
};

enum class CheckpointScope : std::uint8_t {
    None               = 0, // No StateImage checkpoint stored on this node.
    EncoderRegion1Only = 1, // Only Region 1 (encoder SWA + compressor state) is valid.
    FullYoCo           = 2, // Full Region 1 + Region 2 state from YoCo Bounded Replay (warm multi-turn, non-Exact).
    FullExact          = 3, // Full Region 1 + Region 2 state from exact execution (strictly monotonic top tier).
};

enum class CheckpointTier : std::uint8_t {
    SparseStride = 0, // Periodic long-context anchor (lowest retention priority)
    TurnAnchor   = 1, // Turn tail / multi-turn boundary (promotes to warm on hit)
    SharedAnchor = 2, // System/Tools boundary or confirmed Radix fork/reuse hotspot (highest)
};

enum class StateStepAction : std::uint8_t {
    Normal          = 0, // In-place private update (or auto-CoW from shared immutable borrow)
    CowFreezeSource = 1, // Allocate fresh dst and freeze pre-step private src for step-k publish
};

struct ChunkRange {
    std::uint32_t start = kInvalidIndex;
    std::uint32_t count = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return start != kInvalidIndex && count > 0;
    }

    [[nodiscard]] constexpr std::uint64_t byte_offset() const noexcept {
        return static_cast<std::uint64_t>(start) * kChunkBytes;
    }

    [[nodiscard]] constexpr std::size_t bytes() const noexcept {
        return static_cast<std::size_t>(count) * kChunkBytes;
    }

    friend constexpr bool operator==(ChunkRange, ChunkRange) noexcept = default;
};

struct SlotRef {
    StorageTier tier          = StorageTier::Device;
    std::uint32_t track_id    = kInvalidIndex; // kStateTrackId for StateImage
    std::uint32_t slab_id     = kInvalidIndex;
    std::uint32_t slot_index  = kInvalidIndex;
    std::uint64_t byte_offset = 0;
    std::size_t bytes         = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return slab_id != kInvalidIndex && slot_index != kInvalidIndex && bytes > 0;
    }

    [[nodiscard]] PageOffset256 device_page_offset() const {
        return PageOffset256::from_bytes_checked(byte_offset);
    }

    friend constexpr bool operator==(SlotRef, SlotRef) noexcept = default;
};

struct RetirementFence {
    std::uint64_t compute_epoch  = 0;
    std::uint64_t pipeline_epoch = 0;
    std::uint64_t transfer_epoch = 0;

    friend constexpr bool operator==(RetirementFence, RetirementFence) noexcept = default;
};

struct CompletedEpochs {
    std::uint64_t compute_epoch  = 0;
    std::uint64_t pipeline_epoch = 0;
    std::uint64_t transfer_epoch = 0;

    [[nodiscard]] constexpr bool satisfies(RetirementFence fence) const noexcept {
        return compute_epoch >= fence.compute_epoch && pipeline_epoch >= fence.pipeline_epoch &&
               transfer_epoch >= fence.transfer_epoch;
    }
};

struct PeerId {
    std::uint64_t instance_id       = 0;
    std::uint64_t incarnation_epoch = 0;

    auto operator<=>(const PeerId&) const = default;
};

struct MultimodalTag {
    std::uint32_t block_index = 0;
    Hash128 mm_hash{};

    friend constexpr bool operator==(MultimodalTag, MultimodalTag) noexcept = default;
};

struct TransferCopy {
    StorageTier src_tier     = StorageTier::Device;
    StorageTier dst_tier     = StorageTier::Host;
    std::uint32_t track_id   = 0; // kStateTrackId for StateImage
    std::uint64_t src_offset = 0;
    std::uint64_t dst_offset = 0;
    std::size_t bytes        = 0;

    friend constexpr bool operator==(TransferCopy, TransferCopy) noexcept = default;
};

// Incremental GPU execution bridge patches (reusable caller scratch, zero hot-path heap alloc).
struct PageTableWrite {
    std::uint32_t track_id     = 0;
    TableRow table_row         = kInvalidIndex;
    std::uint32_t logical_page = 0;
    PageOffset256 offset{};

    friend constexpr bool operator==(PageTableWrite, PageTableWrite) noexcept = default;
};

struct HostPageTableWrite {
    std::uint32_t track_id         = 0;
    TableRow table_row             = kInvalidIndex;
    std::uint32_t logical_page     = 0;
    std::uint64_t host_byte_offset = kInvalidByteOffset;

    friend constexpr bool operator==(HostPageTableWrite, HostPageTableWrite) noexcept = default;
};

struct StateBinding {
    SequenceId seq_id             = kInvalidId;
    TableRow table_row            = kInvalidIndex;
    std::uint64_t src_byte_offset = kInvalidByteOffset;
    std::uint64_t dst_byte_offset = kInvalidByteOffset;
    bool zero_init_src            = false;

    friend constexpr bool operator==(StateBinding, StateBinding) noexcept = default;
};

struct RecordOp {
    enum class Kind : std::uint8_t {
        ClearState,
        CopyState,
        RelocatePage,
        DemoteD2H,
        PromoteH2D,
    };

    Kind kind                     = Kind::ClearState;
    StorageTier src_tier          = StorageTier::Device;
    StorageTier dst_tier          = StorageTier::Device;
    std::uint32_t track_id        = kStateTrackId;
    std::uint64_t src_byte_offset = 0;
    std::uint64_t dst_byte_offset = 0;
    std::size_t bytes             = 0;

    friend constexpr bool operator==(RecordOp, RecordOp) noexcept = default;
};

struct ContextStepPatch {
    std::vector<PageTableWrite> device_page_writes;
    std::vector<HostPageTableWrite> host_page_writes;
    std::vector<StateBinding> state_bindings;
    std::vector<RecordOp> record_ops;

    void clear() noexcept {
        device_page_writes.clear();
        host_page_writes.clear();
        state_bindings.clear();
        record_ops.clear();
    }

    [[nodiscard]] bool empty() const noexcept {
        return device_page_writes.empty() && host_page_writes.empty() && state_bindings.empty() &&
               record_ops.empty();
    }
};

struct TrackPoolCapacity {
    std::uint32_t track_id           = 0;
    TrackResidency residency         = TrackResidency::DeviceResident;
    std::size_t live_pages           = 0;
    std::size_t free_pages           = 0; // Free slots inside already-allocated slabs of this track
    std::size_t evictable_pages      = 0;
    std::size_t retiring_pages       = 0;
    std::size_t quarantined_pages    = 0;
    std::size_t allocated_slab_bytes = 0;
};

struct StatePoolCapacity {
    std::size_t live_slots        = 0;
    std::size_t free_slots        = 0; // High-end free slots retained in StatePool
    std::size_t evictable_slots   = 0;
    std::size_t retiring_slots    = 0;
    std::size_t quarantined_slots = 0;
    std::size_t allocated_bytes   = 0;
};

struct TierCapacity {
    std::size_t total_bytes             = 0;
    std::size_t usable_bytes            = 0;
    std::size_t shared_free_chunk_bytes = 0;
    std::size_t allocated_slab_bytes    = 0;
    std::size_t slab_free_bytes         = 0;
    std::size_t live_bytes              = 0;
    std::size_t pinned_bytes            = 0;
    std::size_t evictable_bytes         = 0;
    std::size_t retiring_bytes          = 0;
    std::size_t quarantined_bytes       = 0;
    std::size_t avail_bytes             = 0;
    std::uint64_t avail_tokens          = 0;
    std::size_t waterline_gap_bytes     = 0;
    SmallVector<TrackPoolCapacity, 8> tracks;
    StatePoolCapacity state;
};

struct TieredCapacity {
    TierCapacity device;
    TierCapacity host;
    bool shared_physical_memory    = false;
};

struct AdmissionDemand {
    std::uint32_t total_sequence_blocks = 0;
    SmallVector<std::uint32_t, 4> track_new_blocks{};
    bool need_state_slot = false;
};

enum class PrefixDeltaKind : std::uint8_t {
    Add,
    Remove,
    PromoteToDevice,
    DemoteToHost,
};

struct PrefixDelta {
    std::uint64_t seq_no    = 0;
    PrefixDeltaKind kind    = PrefixDeltaKind::Add;
    StorageTier tier        = StorageTier::Device;
    PrefixKey key{};
    KvProvenance provenance = KvProvenance::Exact;
};

struct ContextStoreConfig {
    std::size_t device_arena_bytes          = 0;
    std::size_t host_arena_bytes            = 0;
    bool shared_physical_memory             = false;
    std::uint32_t max_active_seqs           = 1024;
    std::uint32_t cp_rank                   = 0;
    std::uint32_t cp_size                   = 1;
    std::size_t delta_ring_capacity         = 4096;
    std::uint32_t fork_checkpoint_threshold = 2;
    // Soft guardrail limiting *evictable cached* Device StateImage bytes vs effective Device Arena.
    // Never caps active running sequences.
    double state_cache_soft_ratio            = 0.40;
    // Logical-clock age bonus protecting hit-confirmed TurnAnchor checkpoints in Pass 3 eviction.
    std::uint64_t warm_state_age_bonus_ticks = 64;
};

// Stateless incremental prefix key computation (single source of truth shared by L3, L4, L5).
// Block 0 passes prev = PrefixKey{}; subsequent blocks pass the previous block's key.
[[nodiscard]] PrefixKey
compute_next_prefix_key(PrefixKey prev, std::uint32_t block_index,
                        std::span<const TokenId> block_tokens,
                        std::span<const MultimodalTag> block_mm_tags, std::uint64_t namespace_id,
                        Hash128 kv_abi_fingerprint);

// Linear O(L + M) full-sequence prefix key derivation over complete blocks.
[[nodiscard]] std::vector<PrefixKey>
compute_prefix_keys(std::uint64_t namespace_id, Hash128 kv_abi_fingerprint,
                    std::uint32_t block_tokens, std::span<const TokenId> tokens,
                    std::span<const MultimodalTag> mm_tags = {});

} // namespace ninfer::context
