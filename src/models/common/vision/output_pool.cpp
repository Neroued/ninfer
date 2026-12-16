#include "common/vision/output_pool.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::vision {
namespace {

std::size_t align_up_256(std::size_t n) noexcept { return (n + 255U) & ~std::size_t{255U}; }

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) noexcept {
    return (a == 0U || b == 0U) ? 0U : ((a + b - 1U) / b);
}

} // namespace

VisionPoolPlan
plan_vision_pool_capacity(const VisionPoolPlanInputs& in,
                          const std::function<std::size_t(std::uint32_t)>& query_workspace_bytes) {
    if (in.bytes_per_feature == 0U || in.block_features == 0U || in.max_context_tokens == 0U ||
        !query_workspace_bytes) {
        throw std::invalid_argument("plan_vision_pool_capacity: invalid inputs");
    }

    const std::size_t blk_bytes = align_up_256(in.bytes_per_feature * in.block_features);
    const std::uint32_t f_ceiling =
        (in.model_max_unit_features > 0U)
            ? std::min(in.model_max_unit_features, in.max_context_tokens)
            : in.max_context_tokens;
    if (f_ceiling == 0U) {
        throw std::invalid_argument("plan_vision_pool_capacity: zero feature ceiling");
    }

    VisionPoolPlan out{};
    out.block_features = in.block_features;
    out.block_bytes    = blk_bytes;

    const bool manual = in.explicit_budget_bytes != 0;
    const auto limit  = manual ? in.explicit_budget_bytes : in.llm_workspace_bytes;
    std::uint32_t lo = 0, hi = f_ceiling;
    while (lo < hi) {
        const auto mid = lo + (hi - lo + 1) / 2;
        if (query_workspace_bytes(mid) <= limit)
            lo = mid;
        else
            hi = mid - 1;
    }
    if (!lo) {
        if (manual) throw std::invalid_argument("vision memory budget cannot fit one unit");
        // Small text trunks can require a dedicated minimum encoder workspace.
        lo = std::min(f_ceiling, std::max(in.block_features, in.max_prefill_tokens));
    }
    out.max_unit_features = lo;
    out.workspace_bytes   = query_workspace_bytes(lo);
    std::size_t blocks =
        manual ? std::min<std::size_t>((limit - out.workspace_bytes) / blk_bytes,
                                       ceil_div(in.max_context_tokens, in.block_features))
               : ceil_div(std::min(lo, std::max(in.max_prefill_tokens, 3072U)), in.block_features);
    if (in.constrain_to_available) {
        const auto extra =
            std::max(out.workspace_bytes, in.llm_workspace_bytes) - in.llm_workspace_bytes;
        const auto room = in.available_output_bytes - std::min(extra, in.available_output_bytes);
        blocks          = std::min(blocks, room / blk_bytes);
    }
    out.pool_blocks  = static_cast<std::uint32_t>(blocks);
    out.pool_tokens  = out.pool_blocks * in.block_features;
    out.output_bytes = blocks * blk_bytes;
    return out;
}

VisionOutputPool::VisionOutputPool(VisionOutputPoolConfig cfg, MemorySpan backing)
    : cfg_(cfg), block_bytes_(align_up_256(cfg.bytes_per_feature * cfg.block_features)),
      backing_(backing) {
    if (cfg_.bytes_per_feature == 0U || cfg_.block_features == 0U) {
        throw std::invalid_argument("VisionOutputPool requires positive geometry");
    }
    const std::size_t required = static_cast<std::size_t>(cfg_.total_blocks) * block_bytes_;
    if (backing_.bytes < required || (required && !backing_.data)) {
        throw std::invalid_argument("VisionOutputPool backing is smaller than planned capacity");
    }
    free_blocks_.reserve(cfg_.total_blocks);
    for (std::uint32_t b = cfg_.total_blocks; b-- > 0U;) { free_blocks_.push_back(b); }
}

bool VisionOutputPool::has_fragment(Hash128 key, std::uint32_t start, std::uint32_t count) const {
    std::lock_guard lock(mutex_);
    const auto it = entries_.find(key);
    return it != entries_.end() && it->second.covers(start, count);
}

VisionFragment VisionOutputPool::lookup(Hash128 key, std::uint32_t start, std::uint32_t count) {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(key);
    if (it == entries_.end() || !it->second.covers(start, count)) {
        ++misses_;
        return {};
    }
    ++hits_;
    auto& entry = it->second;
    auto& from  = entry.suffix ? suffix_lru_ : cold_lru_;
    if (entry.suffix) suffix_blocks_ -= entry.blocks.size();
    entry.suffix = start + count < entry.start + entry.count;
    if (entry.suffix) suffix_blocks_ += entry.blocks.size();
    auto& to = entry.suffix ? suffix_lru_ : cold_lru_;
    to.splice(to.end(), from, entry.lru_it);
    return {entry.blocks, entry.start};
}

void VisionOutputPool::evict(Hash128 key) {
    const auto it = entries_.find(key);
    auto& entry   = it->second;
    if (entry.suffix) suffix_blocks_ -= entry.blocks.size();
    (entry.suffix ? suffix_lru_ : cold_lru_).erase(entry.lru_it);
    free_blocks_.insert(free_blocks_.end(), entry.blocks.begin(), entry.blocks.end());
    entries_.erase(it);
    ++evictions_;
}

bool VisionOutputPool::store(Hash128 key, std::uint32_t count, std::uint32_t consumed,
                             const Writer& write) {
    const bool suffix = consumed < count;
    std::unique_lock lock(mutex_);
    const auto existing = entries_.find(key);
    const auto protected_blocks =
        suffix_blocks_ - (existing != entries_.end() && existing->second.suffix
                              ? existing->second.blocks.size()
                              : 0);
    const bool full = ceil_div(count, cfg_.block_features) <= cfg_.total_blocks - protected_blocks;
    if (!full && !suffix) return false;
    const auto start = full ? 0 : consumed;
    const auto need  = ceil_div(count - start, cfg_.block_features);
    if (need > cfg_.total_blocks) return false;
    if (existing != entries_.end()) evict(key);
    while (free_blocks_.size() < need)
        evict(!cold_lru_.empty() ? cold_lru_.front() : suffix_lru_.front());
    Entry entry{
        {free_blocks_.rbegin(), free_blocks_.rbegin() + need}, start, count - start, suffix};
    // Only the producer mutates blocks. Don't hold the host lookup lock over driver calls.
    lock.unlock();
    auto offset = start;
    for (auto block : entry.blocks) {
        const auto n = std::min(count - offset, cfg_.block_features);
        write(block_span(block).subspan(0, n * cfg_.bytes_per_feature), offset, n);
        offset += n;
    }
    lock.lock();
    if (suffix) suffix_blocks_ += need;
    auto& queue  = suffix ? suffix_lru_ : cold_lru_;
    entry.lru_it = queue.insert(queue.end(), key);
    entries_.emplace(key, std::move(entry));
    free_blocks_.resize(free_blocks_.size() - need);
    return true;
}

void VisionOutputPool::reset_all() noexcept {
    std::lock_guard lock(mutex_);
    suffix_blocks_ = 0;
    entries_.clear();
    cold_lru_.clear();
    suffix_lru_.clear();
    free_blocks_.clear();
    free_blocks_.reserve(cfg_.total_blocks);
    for (std::uint32_t b = cfg_.total_blocks; b-- > 0U;) { free_blocks_.push_back(b); }
    hits_      = 0;
    misses_    = 0;
    evictions_ = 0;
}

MemorySpan VisionOutputPool::block_span(std::uint32_t block_id) const {
    if (block_id >= cfg_.total_blocks) {
        throw std::out_of_range("VisionOutputPool::block_span out of range");
    }
    return backing_.subspan(static_cast<std::size_t>(block_id) * block_bytes_, block_bytes_);
}

ConstMemorySpan VisionOutputPool::const_block_span(std::uint32_t block_id) const {
    const auto sp = block_span(block_id);
    return ConstMemorySpan{sp.data, sp.bytes, sp.kind, sp.device_id};
}

VisionOutputPoolStats VisionOutputPool::stats() const noexcept {
    std::lock_guard lock(mutex_);
    VisionOutputPoolStats s{};
    s.total_blocks   = cfg_.total_blocks;
    s.free_blocks    = static_cast<std::uint32_t>(free_blocks_.size());
    s.cold_entries   = static_cast<std::uint32_t>(cold_lru_.size());
    s.suffix_entries = static_cast<std::uint32_t>(entries_.size()) - s.cold_entries;
    s.hits           = hits_;
    s.misses         = misses_;
    s.evictions      = evictions_;
    return s;
}

} // namespace ninfer::models::vision
