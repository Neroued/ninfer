#include "ninfer/context/arena.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace ninfer::context {

ChunkArena::ChunkArena(std::size_t total_bytes) : total_bytes_(total_bytes) {
    const std::size_t chunks = total_bytes / kChunkBytes;
    if (chunks > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("ChunkArena size exceeds addressable chunk count");
    }
    total_chunks_           = static_cast<std::uint32_t>(chunks);
    free_chunks_            = total_chunks_;
    const std::size_t words = (chunks + 63) / 64;
    free_bits_.assign(words, ~std::uint64_t{0});
    const std::uint32_t rem = total_chunks_ % 64;
    if (rem != 0 && !free_bits_.empty()) { free_bits_.back() = (std::uint64_t{1} << rem) - 1; }
}

void ChunkArena::clear_range(std::uint32_t start, std::uint32_t count) noexcept {
    std::uint32_t pos = start;
    std::uint32_t rem = count;
    while (rem > 0) {
        const std::uint32_t word_idx = pos / 64;
        const std::uint32_t bit_idx  = pos % 64;
        const std::uint32_t take     = std::min<std::uint32_t>(rem, 64 - bit_idx);
        const std::uint64_t mask =
            take == 64 ? ~std::uint64_t{0} : (((std::uint64_t{1} << take) - 1) << bit_idx);
        free_bits_[word_idx] &= ~mask;
        pos += take;
        rem -= take;
    }
    free_chunks_ -= count;
    const std::uint32_t used = total_chunks_ - free_chunks_;
    if (used > peak_used_chunks_) peak_used_chunks_ = used;
}

std::optional<ChunkRange> ChunkArena::alloc_low(std::uint32_t count) noexcept {
    if (count == 0 || count > free_chunks_) return std::nullopt;

    if (count == 1) {
        for (std::size_t w = 0; w < free_bits_.size(); ++w) {
            const std::uint64_t bits = free_bits_[w];
            if (bits == 0) continue;
            const std::uint32_t bit   = static_cast<std::uint32_t>(std::countr_zero(bits));
            const std::uint32_t index = static_cast<std::uint32_t>(w) * 64 + bit;
            free_bits_[w] &= ~(std::uint64_t{1} << bit);
            --free_chunks_;
            const std::uint32_t used = total_chunks_ - free_chunks_;
            if (used > peak_used_chunks_) peak_used_chunks_ = used;
            return ChunkRange{index, 1};
        }
        return std::nullopt;
    }

    std::uint32_t run_start = 0;
    std::uint32_t run_len   = 0;

    for (std::size_t w = 0; w < free_bits_.size(); ++w) {
        const std::uint64_t bits = free_bits_[w];
        if (bits == 0) {
            run_len = 0;
            continue;
        }
        if (bits == ~std::uint64_t{0}) {
            if (run_len == 0) run_start = static_cast<std::uint32_t>(w) * 64;
            run_len += 64;
            if (run_len >= count) {
                clear_range(run_start, count);
                return ChunkRange{run_start, count};
            }
            continue;
        }

        const std::uint32_t base = static_cast<std::uint32_t>(w) * 64;
        std::uint32_t bit        = 0;
        while (bit < 64) {
            const std::uint64_t shifted = bits >> bit;
            if (shifted == 0) {
                run_len = 0;
                break;
            }
            const std::uint32_t zeros = static_cast<std::uint32_t>(std::countr_zero(shifted));
            if (zeros > 0) {
                run_len = 0;
                bit += zeros;
                if (bit >= 64) break;
            }
            const std::uint32_t ones = static_cast<std::uint32_t>(std::countr_one(bits >> bit));
            if (run_len == 0) run_start = base + bit;
            run_len += ones;
            if (run_len >= count) {
                clear_range(run_start, count);
                return ChunkRange{run_start, count};
            }
            bit += ones;
        }
    }

    return std::nullopt;
}

std::optional<ChunkRange> ChunkArena::alloc_high(std::uint32_t count) noexcept {
    if (count == 0 || count > free_chunks_) return std::nullopt;

    if (count == 1) {
        for (std::size_t w = free_bits_.size(); w-- > 0;) {
            const std::uint64_t bits = free_bits_[w];
            if (bits == 0) continue;
            const std::uint32_t bit   = 63 - static_cast<std::uint32_t>(std::countl_zero(bits));
            const std::uint32_t index = static_cast<std::uint32_t>(w) * 64 + bit;
            free_bits_[w] &= ~(std::uint64_t{1} << bit);
            --free_chunks_;
            const std::uint32_t used = total_chunks_ - free_chunks_;
            if (used > peak_used_chunks_) peak_used_chunks_ = used;
            return ChunkRange{index, 1};
        }
        return std::nullopt;
    }

    std::uint32_t run_hi  = 0;
    std::uint32_t run_len = 0;

    for (std::size_t w = free_bits_.size(); w-- > 0;) {
        const std::uint64_t bits = free_bits_[w];
        const std::uint32_t base = static_cast<std::uint32_t>(w) * 64;
        if (bits == 0) {
            run_len = 0;
            continue;
        }
        if (bits == ~std::uint64_t{0}) {
            if (run_len == 0) run_hi = base + 63;
            run_len += 64;
            if (run_len >= count) {
                const std::uint32_t start = run_hi + 1 - count;
                clear_range(start, count);
                return ChunkRange{start, count};
            }
            continue;
        }

        // Scan from highest valid bit (63, or total_chunks_-base-1 in last word) down to 0.
        std::uint32_t valid_bits = 64;
        if (base + 64 > total_chunks_) { valid_bits = total_chunks_ - base; }
        std::uint32_t rem = valid_bits;
        while (rem > 0) {
            const std::uint64_t aligned = bits << (64 - rem);
            if (aligned == 0) {
                run_len = 0;
                break;
            }
            const std::uint32_t zeros = static_cast<std::uint32_t>(std::countl_zero(aligned));
            if (zeros > 0) {
                run_len = 0;
                if (zeros >= rem) break;
                rem -= zeros;
            }
            const std::uint64_t ones_aligned = bits << (64 - rem);
            const std::uint32_t ones         = std::min<std::uint32_t>(
                rem, static_cast<std::uint32_t>(std::countl_one(ones_aligned)));
            if (run_len == 0) run_hi = base + rem - 1;
            run_len += ones;
            if (run_len >= count) {
                const std::uint32_t start = run_hi + 1 - count;
                clear_range(start, count);
                return ChunkRange{start, count};
            }
            rem -= ones;
        }
    }

    return std::nullopt;
}

void ChunkArena::free(ChunkRange range) {
    if (!range.valid()) {
        throw std::invalid_argument("ChunkArena::free received invalid ChunkRange");
    }
    if (static_cast<std::uint64_t>(range.start) + range.count > total_chunks_) {
        throw std::out_of_range("ChunkArena::free range exceeds arena bounds");
    }

    std::uint32_t pos = range.start;
    std::uint32_t rem = range.count;
    while (rem > 0) {
        const std::uint32_t word_idx = pos / 64;
        const std::uint32_t bit_idx  = pos % 64;
        const std::uint32_t take     = std::min<std::uint32_t>(rem, 64 - bit_idx);
        const std::uint64_t mask =
            take == 64 ? ~std::uint64_t{0} : (((std::uint64_t{1} << take) - 1) << bit_idx);
        if ((free_bits_[word_idx] & mask) != 0) {
            throw std::logic_error("ChunkArena::free detected double free");
        }
        free_bits_[word_idx] |= mask;
        pos += take;
        rem -= take;
    }
    free_chunks_ += range.count;
}

std::uint32_t ChunkArena::largest_contiguous_chunks() const noexcept {
    std::uint32_t best    = 0;
    std::uint32_t run_len = 0;

    for (std::size_t w = 0; w < free_bits_.size(); ++w) {
        const std::uint64_t bits = free_bits_[w];
        if (bits == 0) {
            run_len = 0;
            continue;
        }
        if (bits == ~std::uint64_t{0}) {
            run_len += 64;
            if (run_len > best) best = run_len;
            continue;
        }
        std::uint32_t bit = 0;
        while (bit < 64) {
            const std::uint64_t shifted = bits >> bit;
            if (shifted == 0) {
                run_len = 0;
                break;
            }
            const std::uint32_t zeros = static_cast<std::uint32_t>(std::countr_zero(shifted));
            if (zeros > 0) {
                run_len = 0;
                bit += zeros;
                if (bit >= 64) break;
            }
            const std::uint32_t ones = static_cast<std::uint32_t>(std::countr_one(bits >> bit));
            run_len += ones;
            if (run_len > best) best = run_len;
            bit += ones;
        }
    }

    return best;
}

SlabPool::SlabPool(ChunkArena& arena, const CompiledStreamLayout& layout, bool prefer_high)
    : arena_(&arena), layout_(layout), prefer_high_(prefer_high) {}

void SlabPool::attach_partial(std::uint32_t slab_id) {
    auto& slab = slabs_[slab_id];
    if (slab.partial_pos != kInvalidIndex) return;
    slab.partial_pos = static_cast<std::uint32_t>(partial_slabs_.size());
    partial_slabs_.push_back(slab_id);
}

void SlabPool::detach_partial(std::uint32_t slab_id) {
    auto& slab              = slabs_[slab_id];
    const std::uint32_t pos = slab.partial_pos;
    if (pos == kInvalidIndex) return;
    const std::uint32_t last_id = partial_slabs_.back();
    partial_slabs_[pos]         = last_id;
    slabs_[last_id].partial_pos = pos;
    partial_slabs_.pop_back();
    slab.partial_pos = kInvalidIndex;
}

std::optional<std::uint32_t> SlabPool::grow_slab() {
    const auto range = prefer_high_ ? arena_->alloc_high(layout_.slab_chunks)
                                    : arena_->alloc_low(layout_.slab_chunks);
    if (!range) return std::nullopt;

    std::uint32_t slab_id = 0;
    if (!free_slab_ids_.empty()) {
        slab_id = free_slab_ids_.back();
        free_slab_ids_.pop_back();
    } else {
        slab_id = static_cast<std::uint32_t>(slabs_.size());
        slabs_.emplace_back();
    }

    auto& slab       = slabs_[slab_id];
    slab.chunks      = *range;
    slab.live_count  = 0;
    slab.partial_pos = kInvalidIndex;
    slab.active      = true;
    slab.occupied.assign(layout_.slots_per_slab, 0);
    slab.free_stack.resize(layout_.slots_per_slab);
    for (std::uint32_t i = 0; i < layout_.slots_per_slab; ++i) {
        slab.free_stack[i] = layout_.slots_per_slab - 1 - i;
    }

    ++active_slabs_;
    attach_partial(slab_id);
    return slab_id;
}

std::optional<SlotRef> SlabPool::allocate() {
    std::uint32_t slab_id = kInvalidIndex;
    if (!partial_slabs_.empty()) {
        const std::uint32_t back_id  = partial_slabs_.back();
        const std::uint32_t front_id = partial_slabs_.front();
        slab_id = slabs_[back_id].free_stack.size() <= slabs_[front_id].free_stack.size()
                      ? back_id
                      : front_id;
    } else {
        const auto created = grow_slab();
        if (!created) return std::nullopt;
        slab_id = *created;
    }

    auto& slab                     = slabs_[slab_id];
    const std::uint32_t slot_index = slab.free_stack.back();
    slab.free_stack.pop_back();
    slab.occupied[slot_index] = 1;
    ++slab.live_count;
    ++live_slots_;
    if (slab.free_stack.empty()) { detach_partial(slab_id); }

    const std::uint64_t offset =
        slab.chunks.byte_offset() + static_cast<std::uint64_t>(slot_index) * layout_.stride_bytes;
    return SlotRef{layout_.stream_id, slab_id, slot_index, offset, layout_.stride_bytes};
}

void SlabPool::free(SlotRef slot) {
    if (!slot.valid() || slot.stream_id != layout_.stream_id) {
        throw std::invalid_argument("SlabPool::free stream mismatch or invalid slot");
    }
    if (slot.slab_id >= slabs_.size()) {
        throw std::out_of_range("SlabPool::free slab_id out of range");
    }
    auto& slab = slabs_[slot.slab_id];
    if (!slab.active || slot.slot_index >= layout_.slots_per_slab) {
        throw std::out_of_range("SlabPool::free inactive slab or slot out of range");
    }
    const std::uint64_t expected_offset =
        slab.chunks.byte_offset() +
        static_cast<std::uint64_t>(slot.slot_index) * layout_.stride_bytes;
    if (slot.byte_offset != expected_offset || slot.bytes != layout_.stride_bytes) {
        throw std::invalid_argument("SlabPool::free corrupted slot offset or size");
    }
    if (slab.occupied[slot.slot_index] == 0) {
        throw std::logic_error("SlabPool::free detected double free");
    }

    slab.occupied[slot.slot_index] = 0;
    slab.free_stack.push_back(slot.slot_index);
    --slab.live_count;
    --live_slots_;

    if (slab.live_count == 0) {
        detach_partial(slot.slab_id);
        arena_->free(slab.chunks);
        slab.chunks = {};
        slab.active = false;
        slab.free_stack.clear();
        slab.occupied.clear();
        free_slab_ids_.push_back(slot.slab_id);
        --active_slabs_;
    } else if (slab.free_stack.size() == 1) {
        attach_partial(slot.slab_id);
    }
}

} // namespace ninfer::context
