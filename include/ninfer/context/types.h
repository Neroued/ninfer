#pragma once

#include "ninfer/hash.h"
#include "ninfer/target_traits.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ninfer::context {

inline constexpr std::size_t kChunkBytes               = std::size_t{2} * 1024 * 1024;
inline constexpr std::uint32_t kMaxPreferredSlabChunks = 8;
inline constexpr std::uint32_t kInvalidIndex           = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint64_t kInvalidId              = 0;

using PrefixKey     = Hash128;
using SequenceId    = std::uint64_t;
using NodeId        = std::uint64_t;
using ReaderLeaseId = std::uint64_t;
using MigrationId   = std::uint64_t;

enum class StorageTier : std::uint8_t {
    Device,
    Host,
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

    friend constexpr bool operator==(ChunkRange, ChunkRange) = default;
};

struct SlotRef {
    std::uint32_t stream_id   = kInvalidIndex;
    std::uint32_t slab_id     = kInvalidIndex;
    std::uint32_t slot_index  = kInvalidIndex;
    std::uint64_t byte_offset = 0;
    std::size_t bytes         = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return stream_id != kInvalidIndex && slab_id != kInvalidIndex &&
               slot_index != kInvalidIndex && bytes > 0;
    }

    friend constexpr bool operator==(SlotRef, SlotRef) = default;
};

struct BlockHandle {
    StorageTier tier = StorageTier::Device;
    std::vector<SlotRef> slots;

    [[nodiscard]] bool empty() const noexcept { return slots.empty(); }

    [[nodiscard]] std::size_t total_bytes() const noexcept {
        std::size_t sum = 0;
        for (const auto& s : slots) {
            if (s.valid()) sum += s.bytes;
        }
        return sum;
    }
};

struct StateHandle {
    StorageTier tier = StorageTier::Device;
    std::vector<SlotRef> slots;
    bool immutable = false;

    [[nodiscard]] bool empty() const noexcept { return slots.empty(); }

    [[nodiscard]] std::size_t total_bytes() const noexcept {
        std::size_t sum = 0;
        for (const auto& s : slots) {
            if (s.valid()) sum += s.bytes;
        }
        return sum;
    }
};

struct WarmHintHandle {
    std::vector<SlotRef> slots;

    [[nodiscard]] bool empty() const noexcept { return slots.empty(); }

    [[nodiscard]] std::size_t total_bytes() const noexcept {
        std::size_t sum = 0;
        for (const auto& s : slots) {
            if (s.valid()) sum += s.bytes;
        }
        return sum;
    }
};

struct RetirementFence {
    std::uint64_t compute_epoch  = 0;
    std::uint64_t pipeline_epoch = 0;
    std::uint64_t transfer_epoch = 0;

    friend constexpr bool operator==(RetirementFence, RetirementFence) = default;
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

struct TransferCopy {
    StorageTier src_tier      = StorageTier::Device;
    StorageTier dst_tier      = StorageTier::Host;
    std::uint32_t stream_id   = 0;
    std::uint32_t group_index = 0;
    std::uint64_t src_offset  = 0;
    std::uint64_t dst_offset  = 0;
    std::size_t bytes         = 0;

    friend constexpr bool operator==(TransferCopy, TransferCopy) = default;
};

struct TierCapacity {
    std::size_t total_bytes          = 0;
    std::size_t usable_bytes         = 0;
    std::size_t free_chunk_bytes     = 0;
    std::size_t allocated_slab_bytes = 0;
    std::size_t slab_free_bytes      = 0;
    std::size_t live_bytes           = 0;
    std::size_t pinned_bytes         = 0;
    std::size_t evictable_bytes      = 0;
    std::size_t retiring_bytes       = 0;
    std::size_t quarantined_bytes    = 0;
    std::size_t avail_bytes          = 0;
    std::uint64_t avail_tokens       = 0;
};

struct TieredCapacity {
    TierCapacity device;
    TierCapacity host;
    std::size_t cpu_reserved_bytes = 0;
    bool shared_physical_memory    = false;
};

enum class PrefixDeltaOp : std::uint8_t {
    Added,
    Removed,
};

struct PrefixDelta {
    std::uint64_t seq_no = 0;
    PrefixKey key{};
    StorageTier tier = StorageTier::Device;
    PrefixDeltaOp op = PrefixDeltaOp::Added;

    friend constexpr bool operator==(PrefixDelta, PrefixDelta) = default;
};

struct ContextStoreConfig {
    std::size_t device_arena_bytes     = 0;
    std::size_t host_arena_bytes       = 0;
    bool shared_physical_memory        = TargetTraits::kSharedPhysicalMemory;
    std::size_t host_cpu_reserve_bytes = 0;
    std::uint32_t cp_rank              = 0;
    std::uint32_t cp_size              = 1;
    std::size_t delta_ring_capacity    = 65536;
};

} // namespace ninfer::context
