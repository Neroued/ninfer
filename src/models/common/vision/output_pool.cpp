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

    if (in.explicit_budget_bytes > 0U) {
        // Explicit user budget (same contract as v1 --vision-memory-budget):
        // binary-search max F <= f_ceiling such that ws(F) + output(F) <= explicit_budget_bytes.
        const auto fits = [&](std::uint32_t f) -> bool {
            const std::uint32_t blks = std::max<std::uint32_t>(1U, ceil_div(f, in.block_features));
            const std::size_t out_b  = static_cast<std::size_t>(blks) * blk_bytes;
            if (out_b > in.explicit_budget_bytes) return false;
            return query_workspace_bytes(f) <= (in.explicit_budget_bytes - out_b);
        };
        if (!fits(1U)) {
            throw std::invalid_argument(
                "vision_memory_budget_bytes is too small to hold even one vision unit and its workspace");
        }
        std::uint32_t lo = 1U;
        std::uint32_t hi = f_ceiling;
        while (lo < hi) {
            const std::uint32_t mid = lo + (hi - lo + 1U) / 2U;
            if (fits(mid)) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        out.max_unit_features = lo;
        out.workspace_bytes   = query_workspace_bytes(lo);
        const std::size_t out_room =
            in.explicit_budget_bytes > out.workspace_bytes
                ? (in.explicit_budget_bytes - out.workspace_bytes)
                : blk_bytes;
        const std::uint32_t unit_blks =
            std::max<std::uint32_t>(1U, ceil_div(lo, in.block_features));
        const std::uint32_t budget_blks =
            std::max<std::uint32_t>(unit_blks, static_cast<std::uint32_t>(out_room / blk_bytes));
        const std::uint32_t max_ctx_blks =
            std::max<std::uint32_t>(unit_blks, ceil_div(in.max_context_tokens, in.block_features));
        out.pool_blocks  = std::min(budget_blks, max_ctx_blks);
        out.pool_tokens  = out.pool_blocks * in.block_features;
        out.output_bytes = static_cast<std::size_t>(out.pool_blocks) * blk_bytes;
        return out;
    }

    // Physical auto-sizing (zero magic percentages or fixed VRAM thresholds):
    // 1. Find F_free: largest single-unit feature count fitting inside existing LLM Zone 2 workspace
    //    at 0 extra activation VRAM.
    std::uint32_t f_free = 0U;
    if (query_workspace_bytes(1U) <= in.llm_workspace_bytes) {
        std::uint32_t lo = 1U;
        std::uint32_t hi = f_ceiling;
        while (lo < hi) {
            const std::uint32_t mid = lo + (hi - lo + 1U) / 2U;
            if (query_workspace_bytes(mid) <= in.llm_workspace_bytes) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        f_free = lo;
    } else {
        // Fallback when LLM workspace is smaller than 1 vision unit (e.g., tiny synthetic models).
        f_free = std::min<std::uint32_t>(f_ceiling,
                                         std::max<std::uint32_t>(in.block_features, in.max_prefill_tokens));
    }

    // 2. Target output window = min(f_ceiling, max(max_prefill_tokens, f_free)), aligned to block_features.
    const std::uint32_t desired_f =
        std::min(f_ceiling, std::max(in.max_prefill_tokens, f_free));
    std::uint32_t target_blks =
        std::max<std::uint32_t>(1U, ceil_div(desired_f, in.block_features));

    // 3. Under tight VRAM, shrink output blocks strictly to what fits inside available_output_bytes.
    if (in.available_output_bytes > 0U) {
        const std::uint32_t avail_blks =
            static_cast<std::uint32_t>(in.available_output_bytes / blk_bytes);
        if (avail_blks == 0U) {
            throw std::runtime_error(
                "insufficient GPU memory for minimum vision output window; use --vision 0 or reduce --max-context");
        }
        target_blks = std::min(target_blks, avail_blks);
    }

    out.pool_blocks       = target_blks;
    out.pool_tokens       = target_blks * in.block_features;
    out.output_bytes      = static_cast<std::size_t>(target_blks) * blk_bytes;
    out.max_unit_features = std::min(f_free, out.pool_tokens);
    out.workspace_bytes   = query_workspace_bytes(out.max_unit_features);
    return out;
}

VisionOutputPool::VisionOutputPool(VisionOutputPoolConfig cfg, MemorySpan backing)
    : cfg_(cfg),
      block_bytes_(align_up_256(cfg.bytes_per_feature * cfg.block_features)),
      backing_(backing) {
    if (cfg_.bytes_per_feature == 0U || cfg_.block_features == 0U || cfg_.total_blocks == 0U) {
        throw std::invalid_argument("VisionOutputPool requires positive geometry and block count");
    }
    const std::size_t required = static_cast<std::size_t>(cfg_.total_blocks) * block_bytes_;
    if (backing_.bytes < required || backing_.data == nullptr) {
        throw std::invalid_argument("VisionOutputPool backing is smaller than planned capacity");
    }
    free_blocks_.reserve(cfg_.total_blocks);
    for (std::uint32_t b = cfg_.total_blocks; b-- > 0U;) {
        free_blocks_.push_back(b);
    }
}

VisionOutputPool::Batch::~Batch() {
    while (!repinned_.empty()) {
        auto node = repinned_.begin();
        auto it   = pool_.entries_.find(*node);
        if (it == pool_.entries_.end() || !it->second.pinned || it->second.producer) {
            repinned_.erase(node);
            continue;
        }
        pool_.cold_lru_.splice(pool_.cold_lru_.end(), repinned_, node);
        it->second.lru_it = node;
        it->second.pinned = false;
    }
    for (auto key : pending_) {
        auto it = pool_.entries_.find(key);
        if (it == pool_.entries_.end() || it->second.producer != this) continue;
        for (auto block : it->second.blocks) pool_.free_blocks_.push_back(block);
        pool_.entries_.erase(it);
    }
    if (pool_.active_batch_ == this) { pool_.active_batch_ = nullptr; }
}

void VisionOutputPool::Batch::commit() noexcept {
    for (auto key : pending_) {
        auto it = pool_.entries_.find(key);
        if (it != pool_.entries_.end() && it->second.producer == this)
            it->second.producer = nullptr;
    }
    pending_.clear();
    repinned_.clear();
    if (pool_.active_batch_ == this) { pool_.active_batch_ = nullptr; }
}

VisionAcquireResult VisionOutputPool::Batch::acquire_or_lookup(Hash128 key,
                                                               std::uint32_t feature_count) {
    if (feature_count == 0U) {
        throw std::invalid_argument("VisionOutputPool::acquire_or_lookup: zero feature_count");
    }
    if (pool_.active_batch_ != nullptr && pool_.active_batch_ != this) {
        throw std::logic_error("VisionOutputPool: overlapping uncommitted batch on same pool");
    }
    if (auto it = pool_.entries_.find(key); it != pool_.entries_.end()) {
        Entry& ent = it->second;
        if (ent.feature_count == feature_count) {
            if (ent.producer) {
                if (ent.producer != this)
                    throw std::logic_error("VisionOutputPool: key reserved by another batch");
                return {.blocks = ent.blocks};
            }
            if (!ent.pinned) {
                repinned_.splice(repinned_.end(), pool_.cold_lru_, ent.lru_it);
                ent.pinned         = true;
                pool_.active_batch_ = this;
            }
            ++pool_.hits_;
            return VisionAcquireResult{.cache_hit = true, .blocks = ent.blocks};
        }
        // Defensive: same key with different feature count (should not happen if options_hash included).
        if (!ent.pinned) {
            pool_.cold_lru_.erase(ent.lru_it);
            for (std::uint32_t b : ent.blocks) { pool_.free_blocks_.push_back(b); }
            pool_.entries_.erase(it);
        } else {
            throw std::logic_error("VisionOutputPool: pinned key feature_count mismatch");
        }
    }

    const std::uint32_t need_blocks = ceil_div(feature_count, pool_.cfg_.block_features);
    if (need_blocks > pool_.cfg_.total_blocks) {
        throw std::invalid_argument("VisionOutputPool: unit exceeds total pool block capacity");
    }
    while (pool_.free_blocks_.size() < need_blocks) {
        if (pool_.cold_lru_.empty()) {
            throw std::runtime_error(
                "VisionOutputPool exhausted: active pinned entries exceed total_blocks");
        }
        const Hash128 victim_key = pool_.cold_lru_.front();
        pool_.cold_lru_.pop_front();
        auto vit = pool_.entries_.find(victim_key);
        if (vit != pool_.entries_.end()) {
            for (std::uint32_t b : vit->second.blocks) { pool_.free_blocks_.push_back(b); }
            pool_.entries_.erase(vit);
            ++pool_.evictions_;
        }
    }

    auto& free = pool_.free_blocks_;
    std::vector<std::uint32_t> blocks(free.rbegin(), free.rbegin() + need_blocks);
    Entry ent{};
    ent.blocks        = blocks;
    ent.feature_count = feature_count;
    ent.pinned        = true;
    ent.producer      = this;
    pending_.push_back(key);
    pool_.entries_.emplace(key, std::move(ent));
    free.resize(free.size() - need_blocks);
    pool_.active_batch_ = this;
    ++pool_.misses_;
    return VisionAcquireResult{.needs_encode = true, .blocks = std::move(blocks)};
}

void VisionOutputPool::release_pin(Hash128 key) noexcept {
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.producer || !it->second.pinned) return;
    it->second.pinned = false;
    cold_lru_.push_back(key);
    it->second.lru_it = std::prev(cold_lru_.end());
}

void VisionOutputPool::reset_all() noexcept {
    entries_.clear();
    cold_lru_.clear();
    active_batch_ = nullptr;
    free_blocks_.clear();
    free_blocks_.reserve(cfg_.total_blocks);
    for (std::uint32_t b = cfg_.total_blocks; b-- > 0U;) {
        free_blocks_.push_back(b);
    }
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
    VisionOutputPoolStats s{};
    s.total_blocks   = cfg_.total_blocks;
    s.free_blocks    = static_cast<std::uint32_t>(free_blocks_.size());
    s.cold_entries   = static_cast<std::uint32_t>(cold_lru_.size());
    s.pinned_entries = static_cast<std::uint32_t>(entries_.size()) - s.cold_entries;
    s.hits           = hits_;
    s.misses         = misses_;
    s.evictions      = evictions_;
    return s;
}

} // namespace ninfer::models::vision
