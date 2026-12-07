#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::context {

// Manages a contiguous virtual address space in 2 MiB chunks using an L1-resident bitmap.
// PagedHistory allocates upward from low chunks; FixedSlot and WarmHint allocate downward
// from high chunks, seamlessly sharing space when full.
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

    [[nodiscard]] std::uint32_t largest_contiguous_chunks() const noexcept;

private:
    void clear_range(std::uint32_t start, std::uint32_t count) noexcept;

    std::size_t total_bytes_        = 0;
    std::uint32_t total_chunks_     = 0;
    std::uint32_t free_chunks_      = 0;
    std::uint32_t peak_used_chunks_ = 0;
    std::vector<std::uint64_t> free_bits_;
};

// Fixed-size slot allocator for one StateStream backed by k*2 MiB slabs from ChunkArena.
// Empty slabs are immediately returned to ChunkArena.
class SlabPool {
public:
    SlabPool(ChunkArena& arena, const CompiledStreamLayout& layout, bool prefer_high);

    [[nodiscard]] std::optional<SlotRef> allocate();
    void free(SlotRef slot);

    [[nodiscard]] std::uint32_t stream_id() const noexcept { return layout_.stream_id; }

    [[nodiscard]] const CompiledStreamLayout& layout() const noexcept { return layout_; }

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
        std::uint32_t live_count  = 0;
        std::uint32_t partial_pos = kInvalidIndex;
        std::vector<std::uint32_t> free_stack;
        std::vector<std::uint8_t> occupied;
        bool active = false;
    };

    void attach_partial(std::uint32_t slab_id);
    void detach_partial(std::uint32_t slab_id);
    [[nodiscard]] std::optional<std::uint32_t> grow_slab();

    ChunkArena* arena_;
    CompiledStreamLayout layout_;
    bool prefer_high_         = false;
    std::size_t active_slabs_ = 0;
    std::size_t live_slots_   = 0;
    std::vector<Slab> slabs_;
    std::vector<std::uint32_t> free_slab_ids_;
    std::vector<std::uint32_t> partial_slabs_;
};

} // namespace ninfer::context
