#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::context {

// Manages a contiguous virtual address space in 2 MiB chunks using a compact 64-bit word bitmap.
// Paged tracks allocate upward from low chunks; StateImage allocates downward from high chunks.
class ChunkArena {
public:
    explicit ChunkArena(std::size_t total_bytes);

    [[nodiscard]] std::optional<ChunkRange> alloc_low(std::uint32_t count) noexcept;
    [[nodiscard]] std::optional<ChunkRange> alloc_high(std::uint32_t count) noexcept;
    void free(ChunkRange range);

    [[nodiscard]] std::uint32_t total_chunks() const noexcept { return total_chunks_; }
    [[nodiscard]] std::uint32_t free_chunks() const noexcept { return free_chunks_; }
    [[nodiscard]] std::uint32_t used_chunks() const noexcept {
        return total_chunks_ - free_chunks_;
    }
    [[nodiscard]] std::uint32_t peak_used_chunks() const noexcept { return peak_used_chunks_; }

    [[nodiscard]] std::size_t total_bytes() const noexcept { return total_bytes_; }
    [[nodiscard]] std::size_t usable_bytes() const noexcept {
        return static_cast<std::size_t>(total_chunks_) * kChunkBytes;
    }
    [[nodiscard]] std::size_t free_bytes() const noexcept {
        return static_cast<std::size_t>(free_chunks_) * kChunkBytes;
    }
    [[nodiscard]] std::size_t used_bytes() const noexcept {
        return static_cast<std::size_t>(used_chunks()) * kChunkBytes;
    }

    // Dual-zone waterlines: highest low-end chunk + 1, and lowest high-end chunk.
    [[nodiscard]] std::uint32_t low_water_chunk() const noexcept { return low_water_; }
    [[nodiscard]] std::uint32_t high_water_chunk() const noexcept { return high_water_; }
    [[nodiscard]] std::uint32_t waterline_gap_chunks() const noexcept;
    [[nodiscard]] std::size_t waterline_gap_bytes() const noexcept {
        return static_cast<std::size_t>(waterline_gap_chunks()) * kChunkBytes;
    }

    [[nodiscard]] std::uint32_t largest_contiguous_chunks() const noexcept;

private:
    ChunkRange claim(ChunkRange range, bool high) noexcept;

    std::size_t total_bytes_        = 0;
    std::uint32_t total_chunks_     = 0;
    std::uint32_t free_chunks_      = 0;
    std::uint32_t peak_used_chunks_ = 0;
    std::uint32_t low_water_        = 0;
    std::uint32_t high_water_       = 0;
    std::vector<std::uint64_t> free_bits_;
    std::vector<std::uint64_t> low_zone_bits_;
    std::vector<std::uint64_t> high_zone_bits_;
};

// Low-end slab pool for one CompiledPagedTrackLayout.
// Uses compact 64-bit bitmaps per slab and always allocates from the lowest-address partial slab
// so active KV pages naturally hug offset 0 and stay away from the high-end State zone.
class PagedSlabPool {
public:
    struct HighestSlabInfo {
        std::uint32_t slab_id    = kInvalidIndex;
        ChunkRange chunks{};
        std::uint32_t live_count = 0;
    };

    PagedSlabPool(ChunkArena& arena, StorageTier tier, const CompiledPagedTrackLayout& layout);

    [[nodiscard]] std::optional<SlotRef> allocate();
    // Allocates strictly into a slab whose start chunk is < max_chunk_start (for tail relocation).
    [[nodiscard]] std::optional<SlotRef> allocate_below(std::uint32_t max_chunk_start);
    void free(SlotRef slot);

    [[nodiscard]] std::optional<HighestSlabInfo> highest_active_slab() const noexcept;
    [[nodiscard]] std::optional<HighestSlabInfo>
    highest_active_slab_below(std::uint32_t max_chunk_start) const noexcept;
    [[nodiscard]] std::vector<SlotRef> live_slots_in_slab(std::uint32_t slab_id) const;

    [[nodiscard]] std::uint32_t track_id() const noexcept { return layout_.track_id; }
    [[nodiscard]] StorageTier tier() const noexcept { return tier_; }
    [[nodiscard]] const CompiledPagedTrackLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] std::size_t active_slabs() const noexcept { return active_slabs_; }
    [[nodiscard]] std::size_t allocated_slab_bytes() const noexcept {
        return active_slabs_ * layout_.slab_bytes;
    }
    [[nodiscard]] std::size_t live_slots() const noexcept { return live_slots_; }
    [[nodiscard]] std::size_t live_bytes() const noexcept {
        return live_slots_ * layout_.stride_bytes;
    }
    [[nodiscard]] std::size_t free_slots_in_slabs() const noexcept {
        return active_slabs_ * layout_.slots_per_slab - live_slots_;
    }
    [[nodiscard]] std::size_t free_slot_bytes() const noexcept {
        return free_slots_in_slabs() * layout_.stride_bytes;
    }

private:
    struct Slab {
        ChunkRange chunks;
        std::uint32_t live_count = 0;
        std::uint32_t heap_pos   = kInvalidIndex;
        std::vector<std::uint64_t> free_words;
        bool active              = false;
    };

    void heap_push(std::uint32_t slab_id);
    void heap_remove(std::uint32_t slab_id);
    void heap_sift_up(std::uint32_t pos);
    void heap_sift_down(std::uint32_t pos);
    [[nodiscard]] SlotRef take_from_slab(std::uint32_t slab_id);
    [[nodiscard]] std::optional<std::uint32_t> grow_slab();

    ChunkArena* arena_;
    StorageTier tier_;
    CompiledPagedTrackLayout layout_;
    std::size_t active_slabs_ = 0;
    std::size_t live_slots_   = 0;
    std::vector<Slab> slabs_;
    std::vector<std::uint32_t> free_slab_ids_;
    // Min-heap of non-full active slabs ordered by chunks.start ascending.
    std::vector<std::uint32_t> partial_heap_;
};

// High-end uniform slot pool for one contiguous StateImage class.
// Refill high partial slabs first. Only whole empty slabs can rejoin the shared arena.
class StatePool {
public:
    StatePool(ChunkArena& arena, StorageTier tier, const CompiledStateImageLayout& layout);

    [[nodiscard]] std::optional<SlotRef> allocate();
    void free(SlotRef slot);
    // Release whole empty slabs from low to high. Zero requests all empty slabs.
    std::uint32_t trim_lowest_free(std::uint32_t min_chunks);

    [[nodiscard]] StorageTier tier() const noexcept { return tier_; }
    [[nodiscard]] const CompiledStateImageLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] std::size_t live_slots() const noexcept { return live_slots_; }

    [[nodiscard]] std::size_t free_slots() const noexcept { return total_slots() - live_slots_; }
    [[nodiscard]] std::size_t total_slots() const noexcept {
        return active_slabs_ * layout_.slots_per_slab;
    }
    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
        return active_slabs_ * layout_.slab_bytes;
    }
    [[nodiscard]] std::size_t live_bytes() const noexcept {
        return live_slots_ * layout_.stride_bytes;
    }
    [[nodiscard]] std::size_t free_slot_bytes() const noexcept {
        return free_slots() * layout_.stride_bytes;
    }

    [[nodiscard]] std::size_t trimmable_bytes() const noexcept {
        return empty_.size() * layout_.slab_bytes;
    }

    // Admission can reclaim slabs containing only free or evictable slots.
    void update_evictable(std::uint32_t slab_id, bool add) noexcept;

    [[nodiscard]] std::size_t reclaimable_slabs() const noexcept { return reclaimable_slabs_; }
    [[nodiscard]] std::uint32_t lowest_live_chunk() const noexcept;

private:
    struct Slab {
        ChunkRange chunks;
        std::uint32_t live      = 0;
        std::uint32_t evictable = 0;
        std::uint32_t heap_pos  = kInvalidIndex;
        std::vector<std::uint64_t> free_words;
    };

    void sift_up(std::uint32_t pos);
    void remove_partial(std::uint32_t id);
    void update_counts(Slab& slab, std::uint32_t live, std::uint32_t evictable) noexcept;

    ChunkArena* arena_;
    StorageTier tier_;
    CompiledStateImageLayout layout_;
    std::size_t live_slots_ = 0;
    std::size_t active_slabs_      = 0;
    std::size_t reclaimable_slabs_ = 0;
    std::vector<Slab> slabs_;
    std::vector<std::uint32_t> recycled_;
    std::vector<std::uint32_t> partial_; // Indexed max heap by start chunk
    std::vector<std::uint32_t> empty_;   // Ascending by start chunk
};

} // namespace ninfer::context
