#include "ninfer/context/arena.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::context {
namespace {

constexpr std::uint64_t word_valid_mask(std::uint32_t total_bits, std::size_t word_idx) noexcept {
    const std::size_t bit_base = word_idx * 64;
    if (bit_base >= total_bits) return 0ULL;
    const std::size_t rem = total_bits - bit_base;
    if (rem >= 64) return ~0ULL;
    return (std::uint64_t{1} << rem) - 1ULL;
}

void set_bit(std::vector<std::uint64_t>& bits, std::uint32_t idx) noexcept {
    bits[idx >> 6] |= (std::uint64_t{1} << (idx & 63U));
}

void clear_bit(std::vector<std::uint64_t>& bits, std::uint32_t idx) noexcept {
    bits[idx >> 6] &= ~(std::uint64_t{1} << (idx & 63U));
}

bool test_bit(const std::vector<std::uint64_t>& bits, std::uint32_t idx) noexcept {
    return ((bits[idx >> 6] >> (idx & 63U)) & 1ULL) != 0ULL;
}

} // namespace

ChunkArena::ChunkArena(std::size_t total_bytes) : total_bytes_(total_bytes) {
    const std::size_t chunks = total_bytes / kChunkBytes;
    if (chunks > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("ChunkArena exceeds uint32 chunk index capacity");
    }
    total_chunks_ = static_cast<std::uint32_t>(chunks);
    free_chunks_  = total_chunks_;
    high_water_   = total_chunks_;

    const std::size_t words = (static_cast<std::size_t>(total_chunks_) + 63) / 64;
    free_bits_.assign(words, 0ULL);
    low_zone_bits_.assign(words, 0ULL);
    high_zone_bits_.assign(words, 0ULL);
    for (std::size_t w = 0; w < words; ++w) {
        free_bits_[w] = word_valid_mask(total_chunks_, w);
    }
}

ChunkRange ChunkArena::claim(ChunkRange range, bool high) noexcept {
    auto& zone = high ? high_zone_bits_ : low_zone_bits_;
    for (std::uint32_t i = 0; i < range.count; ++i) {
        clear_bit(free_bits_, range.start + i);
        set_bit(zone, range.start + i);
    }
    if (high) {
        high_water_ = std::min(high_water_, range.start);
    } else {
        low_water_ = std::max(low_water_, range.start + range.count);
    }
    free_chunks_ -= range.count;
    peak_used_chunks_ = std::max(peak_used_chunks_, used_chunks());
    return range;
}

std::optional<ChunkRange> ChunkArena::alloc_low(std::uint32_t count) noexcept {
    if (count == 0 || count > free_chunks_) return std::nullopt;

    if (count == 1) {
        for (std::size_t w = 0; w < free_bits_.size(); ++w) {
            const std::uint64_t word = free_bits_[w];
            if (word != 0ULL) {
                const std::uint32_t idx =
                    static_cast<std::uint32_t>(w * 64 + static_cast<std::size_t>(std::countr_zero(word)));
                return claim({idx, 1}, false);
            }
        }
        return std::nullopt;
    }

    std::uint32_t run_start = 0;
    std::uint32_t run_len   = 0;
    for (std::size_t w = 0; w < free_bits_.size(); ++w) {
        const std::uint64_t word = free_bits_[w];
        const std::uint32_t base = static_cast<std::uint32_t>(w * 64);
        if (word == 0ULL) {
            run_len = 0;
            continue;
        }
        if (word == ~0ULL && base + 64 <= total_chunks_) {
            if (run_len == 0) run_start = base;
            run_len += 64;
            if (run_len >= count) {
                return claim({run_start, count}, false);
            }
            continue;
        }
        const std::uint32_t limit = std::min<std::uint32_t>(64, total_chunks_ - base);
        for (std::uint32_t b = 0; b < limit; ++b) {
            if (((word >> b) & 1ULL) != 0ULL) {
                if (run_len == 0) run_start = base + b;
                ++run_len;
                if (run_len == count) {
                    return claim({run_start, count}, false);
                }
            } else {
                run_len = 0;
            }
        }
    }
    return std::nullopt;
}

std::optional<ChunkRange> ChunkArena::alloc_high(std::uint32_t count) noexcept {
    if (count == 0 || count > free_chunks_) return std::nullopt;

    if (count == 1) {
        for (std::size_t w = free_bits_.size(); w-- > 0;) {
            const std::uint64_t word = free_bits_[w];
            if (word != 0ULL) {
                const std::uint32_t bit = 63U - static_cast<std::uint32_t>(std::countl_zero(word));
                const std::uint32_t idx = static_cast<std::uint32_t>(w * 64 + bit);
                return claim({idx, 1}, true);
            }
        }
        return std::nullopt;
    }

    std::uint32_t run_len = 0;
    for (std::size_t w = free_bits_.size(); w-- > 0;) {
        const std::uint64_t word = free_bits_[w];
        const std::uint32_t base = static_cast<std::uint32_t>(w * 64);
        if (word == 0ULL) {
            run_len = 0;
            continue;
        }
        const std::uint32_t limit = std::min<std::uint32_t>(64, total_chunks_ - base);
        if (limit == 64 && word == ~0ULL) {
            run_len += 64;
            if (run_len >= count) {
                const std::uint32_t run_end   = base + run_len;
                const std::uint32_t run_start = run_end - count;
                return claim({run_start, count}, true);
            }
            continue;
        }
        for (std::uint32_t b = limit; b-- > 0;) {
            if (((word >> b) & 1ULL) != 0ULL) {
                ++run_len;
                if (run_len == count) {
                    const std::uint32_t run_start = base + b;
                    return claim({run_start, count}, true);
                }
            } else {
                run_len = 0;
            }
        }
    }
    return std::nullopt;
}

void ChunkArena::free(ChunkRange range) {
    if (!range.valid() || range.start >= total_chunks_ || range.count > total_chunks_ - range.start) {
        throw std::out_of_range("ChunkArena::free range out of bounds");
    }
    for (std::uint32_t i = 0; i < range.count; ++i) {
        if (test_bit(free_bits_, range.start + i)) {
            throw std::logic_error("ChunkArena::free double-free detected");
        }
    }
    for (std::uint32_t i = 0; i < range.count; ++i) {
        const std::uint32_t idx = range.start + i;
        set_bit(free_bits_, idx);
        clear_bit(low_zone_bits_, idx);
        clear_bit(high_zone_bits_, idx);
    }
    free_chunks_ += range.count;

    // Only releasing an extreme chunk can move a waterline. Scan from the new
    // boundary across any holes, keeping every admission query constant-time.
    const auto end = range.start + range.count;
    if (range.start < low_water_ && low_water_ <= end) {
        low_water_ = 0;
        for (std::size_t w = (static_cast<std::size_t>(range.start) + 63) / 64; w-- > 0;) {
            if (const auto word = low_zone_bits_[w]) {
                low_water_ = static_cast<std::uint32_t>(w * 64) +
                             static_cast<std::uint32_t>(64 - std::countl_zero(word));
                break;
            }
        }
    }
    if (range.start <= high_water_ && high_water_ < end) {
        high_water_ = total_chunks_;
        for (std::size_t w = end / 64; w < high_zone_bits_.size(); ++w) {
            if (const auto word = high_zone_bits_[w]) {
                high_water_ = static_cast<std::uint32_t>(w * 64) +
                              static_cast<std::uint32_t>(std::countr_zero(word));
                break;
            }
        }
    }
}

std::uint32_t ChunkArena::waterline_gap_chunks() const noexcept {
    const std::uint32_t low  = low_water_chunk();
    const std::uint32_t high = high_water_chunk();
    return high > low ? (high - low) : 0;
}

std::uint32_t ChunkArena::largest_contiguous_chunks() const noexcept {
    std::uint32_t best = 0;
    std::uint32_t cur  = 0;
    for (std::size_t w = 0; w < free_bits_.size(); ++w) {
        const std::uint64_t word  = free_bits_[w];
        const std::uint32_t base  = static_cast<std::uint32_t>(w * 64);
        const std::uint32_t limit = std::min<std::uint32_t>(64, total_chunks_ - base);
        if (word == 0ULL) {
            cur = 0;
            continue;
        }
        if (limit == 64 && word == ~0ULL) {
            cur += 64;
            if (cur > best) best = cur;
            continue;
        }
        for (std::uint32_t b = 0; b < limit; ++b) {
            if (((word >> b) & 1ULL) != 0ULL) {
                ++cur;
                if (cur > best) best = cur;
            } else {
                cur = 0;
            }
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// PagedSlabPool
// ---------------------------------------------------------------------------

PagedSlabPool::PagedSlabPool(ChunkArena& arena, StorageTier tier,
                             const CompiledPagedTrackLayout& layout)
    : arena_(&arena), tier_(tier), layout_(layout) {
    if (layout_.slots_per_slab == 0 || layout_.slab_chunks == 0 || layout_.stride_bytes == 0) {
        throw std::invalid_argument("PagedSlabPool requires valid CompiledPagedTrackLayout");
    }
}

void PagedSlabPool::heap_sift_up(std::uint32_t pos) {
    while (pos > 0) {
        const std::uint32_t parent = (pos - 1) / 2;
        if (slabs_[partial_heap_[pos]].chunks.start >= slabs_[partial_heap_[parent]].chunks.start) {
            break;
        }
        std::swap(partial_heap_[pos], partial_heap_[parent]);
        slabs_[partial_heap_[pos]].heap_pos    = pos;
        slabs_[partial_heap_[parent]].heap_pos = parent;
        pos                                    = parent;
    }
}

void PagedSlabPool::heap_sift_down(std::uint32_t pos) {
    const std::uint32_t n = static_cast<std::uint32_t>(partial_heap_.size());
    while (true) {
        const std::uint32_t left  = pos * 2 + 1;
        const std::uint32_t right = left + 1;
        std::uint32_t smallest    = pos;
        if (left < n &&
            slabs_[partial_heap_[left]].chunks.start < slabs_[partial_heap_[smallest]].chunks.start) {
            smallest = left;
        }
        if (right < n && slabs_[partial_heap_[right]].chunks.start <
                             slabs_[partial_heap_[smallest]].chunks.start) {
            smallest = right;
        }
        if (smallest == pos) break;
        std::swap(partial_heap_[pos], partial_heap_[smallest]);
        slabs_[partial_heap_[pos]].heap_pos      = pos;
        slabs_[partial_heap_[smallest]].heap_pos = smallest;
        pos                                      = smallest;
    }
}

void PagedSlabPool::heap_push(std::uint32_t slab_id) {
    auto& slab = slabs_[slab_id];
    if (slab.heap_pos != kInvalidIndex) return;
    slab.heap_pos = static_cast<std::uint32_t>(partial_heap_.size());
    partial_heap_.push_back(slab_id);
    heap_sift_up(slab.heap_pos);
}

void PagedSlabPool::heap_remove(std::uint32_t slab_id) {
    auto& slab = slabs_[slab_id];
    if (slab.heap_pos == kInvalidIndex) return;
    const std::uint32_t pos  = slab.heap_pos;
    const std::uint32_t last = partial_heap_.back();
    partial_heap_.pop_back();
    slab.heap_pos = kInvalidIndex;
    if (pos < partial_heap_.size()) {
        partial_heap_[pos]     = last;
        slabs_[last].heap_pos  = pos;
        heap_sift_up(pos);
        heap_sift_down(slabs_[last].heap_pos);
    }
}

std::optional<std::uint32_t> PagedSlabPool::grow_slab() {
    const auto range = arena_->alloc_low(layout_.slab_chunks);
    if (!range.has_value()) return std::nullopt;

    std::uint32_t slab_id = 0;
    if (!free_slab_ids_.empty()) {
        slab_id = free_slab_ids_.back();
        free_slab_ids_.pop_back();
    } else {
        slab_id = static_cast<std::uint32_t>(slabs_.size());
        slabs_.emplace_back();
    }

    auto& slab      = slabs_[slab_id];
    slab.chunks     = *range;
    slab.live_count = 0;
    slab.heap_pos   = kInvalidIndex;
    slab.active     = true;

    const std::size_t words = (static_cast<std::size_t>(layout_.slots_per_slab) + 63) / 64;
    slab.free_words.assign(words, 0ULL);
    for (std::size_t w = 0; w < words; ++w) {
        slab.free_words[w] = word_valid_mask(layout_.slots_per_slab, w);
    }

    ++active_slabs_;
    heap_push(slab_id);
    return slab_id;
}

SlotRef PagedSlabPool::take_from_slab(std::uint32_t slab_id) {
    auto& slab = slabs_[slab_id];
    std::uint32_t slot_idx = kInvalidIndex;
    for (std::size_t w = 0; w < slab.free_words.size(); ++w) {
        const std::uint64_t word = slab.free_words[w];
        if (word != 0ULL) {
            const std::uint32_t bit = static_cast<std::uint32_t>(std::countr_zero(word));
            slot_idx                = static_cast<std::uint32_t>(w * 64 + bit);
            slab.free_words[w] &= ~(std::uint64_t{1} << bit);
            break;
        }
    }
    ++slab.live_count;
    ++live_slots_;
    if (slab.live_count == layout_.slots_per_slab) { heap_remove(slab_id); }

    const std::uint64_t byte_offset =
        slab.chunks.byte_offset() + static_cast<std::uint64_t>(slot_idx) * layout_.stride_bytes;
    return SlotRef{tier_, layout_.track_id, slab_id, slot_idx, byte_offset, layout_.stride_bytes};
}

std::optional<SlotRef> PagedSlabPool::allocate() {
    std::uint32_t slab_id = kInvalidIndex;
    if (!partial_heap_.empty()) {
        slab_id = partial_heap_.front();
    } else {
        const auto grown = grow_slab();
        if (!grown.has_value()) return std::nullopt;
        slab_id = *grown;
    }
    return take_from_slab(slab_id);
}

std::optional<SlotRef> PagedSlabPool::allocate_below(std::uint32_t max_chunk_start) {
    if (!partial_heap_.empty()) {
        const std::uint32_t lowest = partial_heap_.front();
        if (slabs_[lowest].chunks.start < max_chunk_start) { return take_from_slab(lowest); }
    }
    const auto range = arena_->alloc_low(layout_.slab_chunks);
    if (!range.has_value()) return std::nullopt;
    if (range->start >= max_chunk_start) {
        arena_->free(*range);
        return std::nullopt;
    }

    std::uint32_t slab_id = 0;
    if (!free_slab_ids_.empty()) {
        slab_id = free_slab_ids_.back();
        free_slab_ids_.pop_back();
    } else {
        slab_id = static_cast<std::uint32_t>(slabs_.size());
        slabs_.emplace_back();
    }
    auto& slab      = slabs_[slab_id];
    slab.chunks     = *range;
    slab.live_count = 0;
    slab.heap_pos   = kInvalidIndex;
    slab.active     = true;
    const std::size_t words = (static_cast<std::size_t>(layout_.slots_per_slab) + 63) / 64;
    slab.free_words.assign(words, 0ULL);
    for (std::size_t w = 0; w < words; ++w) {
        slab.free_words[w] = word_valid_mask(layout_.slots_per_slab, w);
    }
    ++active_slabs_;
    heap_push(slab_id);
    return take_from_slab(slab_id);
}

void PagedSlabPool::free(SlotRef slot) {
    if (slot.tier != tier_ || slot.track_id != layout_.track_id || slot.slab_id >= slabs_.size()) {
        throw std::invalid_argument("PagedSlabPool::free invalid slot reference");
    }
    auto& slab = slabs_[slot.slab_id];
    if (!slab.active || slot.slot_index >= layout_.slots_per_slab) {
        throw std::invalid_argument("PagedSlabPool::free inactive slab or bad slot index");
    }
    if (test_bit(slab.free_words, slot.slot_index)) {
        throw std::logic_error("PagedSlabPool::free double-free detected");
    }
    const std::uint64_t expected_offset =
        slab.chunks.byte_offset() +
        static_cast<std::uint64_t>(slot.slot_index) * layout_.stride_bytes;
    if (slot.byte_offset != expected_offset) {
        throw std::invalid_argument("PagedSlabPool::free byte offset mismatch");
    }

    set_bit(slab.free_words, slot.slot_index);
    --slab.live_count;
    --live_slots_;

    if (slab.live_count == 0) {
        heap_remove(slot.slab_id);
        arena_->free(slab.chunks);
        slab.chunks = ChunkRange{};
        slab.active = false;
        slab.free_words.clear();
        free_slab_ids_.push_back(slot.slab_id);
        --active_slabs_;
    } else if (slab.heap_pos == kInvalidIndex) {
        heap_push(slot.slab_id);
    }
}

std::optional<PagedSlabPool::HighestSlabInfo> PagedSlabPool::highest_active_slab() const noexcept {
    return highest_active_slab_below(std::numeric_limits<std::uint32_t>::max());
}

std::optional<PagedSlabPool::HighestSlabInfo>
PagedSlabPool::highest_active_slab_below(std::uint32_t max_chunk_start) const noexcept {
    std::optional<HighestSlabInfo> best;
    for (std::uint32_t id = 0; id < slabs_.size(); ++id) {
        const auto& s = slabs_[id];
        if (!s.active || s.chunks.start >= max_chunk_start) continue;
        if (!best.has_value() || s.chunks.start > best->chunks.start) {
            best = HighestSlabInfo{id, s.chunks, s.live_count};
        }
    }
    return best;
}

std::vector<SlotRef> PagedSlabPool::live_slots_in_slab(std::uint32_t slab_id) const {
    if (slab_id >= slabs_.size() || !slabs_[slab_id].active) return {};
    const auto& slab = slabs_[slab_id];
    std::vector<SlotRef> out;
    out.reserve(slab.live_count);
    for (std::size_t w = 0; w < slab.free_words.size(); ++w) {
        const std::uint64_t valid = word_valid_mask(layout_.slots_per_slab, w);
        std::uint64_t occ         = (~slab.free_words[w]) & valid;
        while (occ != 0ULL) {
            const std::uint32_t bit = static_cast<std::uint32_t>(std::countr_zero(occ));
            occ &= (occ - 1ULL);
            const std::uint32_t idx = static_cast<std::uint32_t>(w * 64 + bit);
            const std::uint64_t off =
                slab.chunks.byte_offset() + static_cast<std::uint64_t>(idx) * layout_.stride_bytes;
            out.push_back(SlotRef{tier_, layout_.track_id, slab_id, idx, off, layout_.stride_bytes});
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// StatePool
// ---------------------------------------------------------------------------

StatePool::StatePool(ChunkArena& arena, StorageTier tier, const CompiledStateImageLayout& layout)
    : arena_(&arena), tier_(tier), layout_(layout) {
    if (!layout_.slab_chunks || !layout_.slots_per_slab || !layout_.stride_bytes ||
        layout_.stride_bytes > layout_.slab_bytes / layout_.slots_per_slab) {
        throw std::invalid_argument("StatePool requires valid CompiledStateImageLayout");
    }
}

void StatePool::sift_up(std::uint32_t pos) {
    const auto id = partial_[pos];
    while (pos) {
        const auto parent = (pos - 1) / 2;
        if (slabs_[partial_[parent]].chunks.start >= slabs_[id].chunks.start) break;
        partial_[pos]                  = partial_[parent];
        slabs_[partial_[pos]].heap_pos = pos;
        pos                            = parent;
    }
    partial_[pos]       = id;
    slabs_[id].heap_pos = pos;
}

void StatePool::remove_partial(std::uint32_t id) {
    auto pos = slabs_[id].heap_pos;
    if (pos == kInvalidIndex) return;
    slabs_[id].heap_pos = kInvalidIndex;
    const auto last     = partial_.back();
    partial_.pop_back();
    if (pos == partial_.size()) return;
    while (2 * pos + 1 < partial_.size()) {
        auto child = 2 * pos + 1;
        if (child + 1 < partial_.size() &&
            slabs_[partial_[child + 1]].chunks.start > slabs_[partial_[child]].chunks.start)
            ++child;
        if (slabs_[last].chunks.start >= slabs_[partial_[child]].chunks.start) break;
        partial_[pos]                  = partial_[child];
        slabs_[partial_[pos]].heap_pos = pos;
        pos                            = child;
    }
    partial_[pos] = last;
    sift_up(pos);
}

void StatePool::update_counts(Slab& slab, std::uint32_t live, std::uint32_t evictable) noexcept {
    if (slab.live == slab.evictable) --reclaimable_slabs_;
    slab.live      = live;
    slab.evictable = evictable;
    if (live == evictable) ++reclaimable_slabs_;
}

void StatePool::update_evictable(std::uint32_t id, bool add) noexcept {
    auto& slab = slabs_[id];
    update_counts(slab, slab.live, add ? slab.evictable + 1 : slab.evictable - 1);
}

std::optional<SlotRef> StatePool::allocate() {
    std::uint32_t id;
    if (!partial_.empty()) {
        id = partial_.front();
    } else if (!empty_.empty()) {
        id = empty_.back();
        empty_.pop_back();
    } else {
        const auto range = arena_->alloc_high(layout_.slab_chunks);
        if (!range) return std::nullopt;
        if (recycled_.empty()) {
            id = static_cast<std::uint32_t>(slabs_.size());
            slabs_.emplace_back();
        } else {
            id = recycled_.back();
            recycled_.pop_back();
        }
        auto& slab  = slabs_[id];
        slab.chunks = *range;
        slab.free_words.resize((layout_.slots_per_slab + 63U) / 64U);
        for (std::size_t w = 0; w < slab.free_words.size(); ++w)
            slab.free_words[w] = word_valid_mask(layout_.slots_per_slab, w);
        ++active_slabs_;
        ++reclaimable_slabs_;
    }
    auto& slab = slabs_[id];
    auto w     = slab.free_words.size() - 1;
    while (!slab.free_words[w]) --w;
    const auto slot = static_cast<std::uint32_t>(w * 64 + std::bit_width(slab.free_words[w]) - 1);
    clear_bit(slab.free_words, slot);
    update_counts(slab, slab.live + 1, slab.evictable);
    ++live_slots_;
    if (slab.live == layout_.slots_per_slab) {
        remove_partial(id);
    } else if (slab.live == 1) {
        partial_.push_back(id);
        slab.heap_pos = 0; // Heap was empty.
    }
    return SlotRef{tier_,
                   kStateTrackId,
                   id,
                   slot,
                   slab.chunks.byte_offset() + slot * layout_.stride_bytes,
                   layout_.stride_bytes};
}

void StatePool::free(SlotRef slot) {
    if (slot.tier != tier_ || slot.track_id != kStateTrackId || slot.slab_id >= slabs_.size() ||
        slot.slot_index >= layout_.slots_per_slab) {
        throw std::invalid_argument("StatePool::free invalid slot reference");
    }
    auto& slab = slabs_[slot.slab_id];
    if (!slab.chunks.valid() || test_bit(slab.free_words, slot.slot_index))
        throw std::logic_error("StatePool::free double-free detected");
    if (slot.byte_offset != slab.chunks.byte_offset() + slot.slot_index * layout_.stride_bytes)
        throw std::invalid_argument("StatePool::free byte offset mismatch");

    set_bit(slab.free_words, slot.slot_index);
    update_counts(slab, slab.live - 1, slab.evictable);
    --live_slots_;
    if (!slab.live) {
        remove_partial(slot.slab_id);
        const auto it = std::lower_bound(
            empty_.begin(), empty_.end(), slab.chunks.start,
            [this](auto id, auto start) { return slabs_[id].chunks.start < start; });
        empty_.insert(it, slot.slab_id);
    } else if (slab.heap_pos == kInvalidIndex) {
        partial_.push_back(slot.slab_id);
        sift_up(static_cast<std::uint32_t>(partial_.size() - 1));
    }
}

std::uint32_t StatePool::trim_lowest_free(std::uint32_t min_chunks) {
    std::uint32_t released = 0;
    auto it                = empty_.begin();
    while (it != empty_.end() && (!min_chunks || released < min_chunks)) {
        auto& slab = slabs_[*it];
        released += slab.chunks.count;
        arena_->free(slab.chunks);
        slab.chunks = {};
        recycled_.push_back(*it++);
        --active_slabs_;
        --reclaimable_slabs_;
    }
    empty_.erase(empty_.begin(), it);
    return released;
}

std::uint32_t StatePool::lowest_live_chunk() const noexcept {
    auto best = arena_->total_chunks();
    for (const auto& slab : slabs_) {
        if (slab.live) best = std::min(best, slab.chunks.start);
    }
    return best;
}

} // namespace ninfer::context
