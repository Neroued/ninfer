#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/hash.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace ninfer::models::vision {

// Model-agnostic Stage-0 paged GPU output pool for multimodal encoder features.
// - Fixed-size blocks (`block_features`, default 64) eliminate external fragmentation.
// - Parameterized by `bytes_per_feature` to support single-layer BF16, DeepStack multi-layer,
//   and audio/omni modalities with zero L3 ContextStore coupling.
// Cold entries yield to unread suffixes, which can themselves be evicted.
struct VisionOutputPoolConfig {
    std::size_t bytes_per_feature = 0;  // e.g., hidden_size * sizeof(bf16)
    std::uint32_t block_features  = 64; // Fixed feature count per paged block
    std::uint32_t total_blocks    = 0;  // Total paged blocks backed by `backing`
};

struct VisionPoolPlanInputs {
    std::size_t llm_workspace_bytes    = 0; // Existing Zone 2 LLM workspace (shared with ViT)
    bool constrain_to_available        = false;
    std::size_t available_output_bytes = 0; // Remaining VRAM after weights + LLM Zone 2 + min KV
    std::size_t explicit_budget_bytes  = 0; // 0 = physical auto-sizing; >0 = explicit user budget
    std::size_t bytes_per_feature      = 0;
    std::uint32_t block_features       = 64;
    std::uint32_t model_max_unit_features = 0; // Single-unit ceiling from model preprocessor config
    std::uint32_t max_context_tokens      = 0;
    std::uint32_t max_prefill_tokens      = 0;
};

struct VisionPoolPlan {
    std::uint32_t max_unit_features = 0; // Max features allowed in a single atomic media unit
    std::uint32_t pool_blocks       = 0; // Total paged blocks in Stage-0 VisionOutputPool
    std::uint32_t pool_tokens       = 0; // pool_blocks * block_features
    std::uint32_t block_features    = 64;
    std::size_t block_bytes         = 0; // 256B-aligned byte size per paged block
    std::size_t workspace_bytes = 0; // Required encoder activation workspace for max_unit_features
    std::size_t output_bytes    = 0; // pool_blocks * block_bytes
};

// Pure physics-derived capacity planner (zero magic percentages or hardcoded VRAM thresholds).
[[nodiscard]] VisionPoolPlan
plan_vision_pool_capacity(const VisionPoolPlanInputs& in,
                          const std::function<std::size_t(std::uint32_t)>& query_workspace_bytes);

struct VisionFragment {
    std::span<const std::uint32_t> blocks;
    std::uint32_t start_offset;
};

struct VisionOutputPoolStats {
    std::uint32_t total_blocks   = 0;
    std::uint32_t free_blocks    = 0;
    std::uint32_t suffix_entries = 0;
    std::uint32_t cold_entries   = 0;
    std::uint64_t hits           = 0;
    std::uint64_t misses         = 0;
    std::uint64_t evictions      = 0;
};

class VisionOutputPool {
public:
    VisionOutputPool(VisionOutputPoolConfig cfg, MemorySpan backing);

    // Reads, writes and reuse are ordered on one producer stream. The returned
    // view is borrowed until the next mutation. A miss returns an empty span.
    [[nodiscard]] VisionFragment lookup(Hash128 key, std::uint32_t start, std::uint32_t count);
    using Writer = std::function<void(MemorySpan, std::uint32_t, std::uint32_t)>;
    // Keep the whole unit when possible. Only the unread suffix may displace
    // another active suffix. Publication follows the final enqueued write.
    bool store(Hash128 key, std::uint32_t count, std::uint32_t consumed, const Writer& write);

    // Advisory for concurrent host preparation. No block ownership is transferred.
    [[nodiscard]] bool has_fragment(Hash128 key, std::uint32_t start, std::uint32_t count) const;

    // Resets all entries/LRU and returns all blocks to the free list (used after startup warmup).
    void reset_all() noexcept;

    [[nodiscard]] MemorySpan block_span(std::uint32_t block_id) const;
    [[nodiscard]] ConstMemorySpan const_block_span(std::uint32_t block_id) const;

    [[nodiscard]] std::size_t bytes_per_feature() const noexcept { return cfg_.bytes_per_feature; }

    [[nodiscard]] std::uint32_t block_features() const noexcept { return cfg_.block_features; }

    [[nodiscard]] std::uint32_t total_blocks() const noexcept { return cfg_.total_blocks; }

    [[nodiscard]] std::uint32_t capacity_tokens() const noexcept {
        return cfg_.total_blocks * cfg_.block_features;
    }

    [[nodiscard]] std::size_t block_bytes() const noexcept { return block_bytes_; }

    [[nodiscard]] VisionOutputPoolStats stats() const noexcept;

private:
    struct Entry {
        std::vector<std::uint32_t> blocks;
        std::uint32_t start, count;
        bool suffix;

        bool covers(std::uint32_t offset, std::uint32_t length) const noexcept {
            return offset >= start && offset + length <= start + count;
        }

        std::list<Hash128>::iterator lru_it{};
    };

    mutable std::mutex mutex_;
    std::size_t suffix_blocks_ = 0;
    void evict(Hash128 key);
    std::list<Hash128> suffix_lru_;
    VisionOutputPoolConfig cfg_{};
    std::size_t block_bytes_ = 0;
    MemorySpan backing_{};
    std::vector<std::uint32_t> free_blocks_;
    std::unordered_map<Hash128, Entry> entries_;
    std::list<Hash128> cold_lru_;
    std::uint64_t hits_      = 0;
    std::uint64_t misses_    = 0;
    std::uint64_t evictions_ = 0;
};

} // namespace ninfer::models::vision
