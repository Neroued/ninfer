#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/hash.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <unordered_map>
#include <vector>

namespace ninfer::models::vision {

// Model-agnostic Stage-0 paged GPU output pool for multimodal encoder features.
// - Fixed-size blocks (`block_features`, default 64) eliminate external fragmentation.
// - Parameterized by `bytes_per_feature` to support single-layer BF16, DeepStack multi-layer,
//   and audio/omni modalities with zero L3 ContextStore coupling.
// - Unpinned (`pinned == false`) entries stay warm in a bounded LRU inside the same buffer
//   for zero-extra-VRAM opportunistic cross-request reuse and immediate eviction under demand.
struct VisionOutputPoolConfig {
    std::size_t bytes_per_feature = 0;  // e.g., hidden_size * sizeof(bf16)
    std::uint32_t block_features  = 64; // Fixed feature count per paged block
    std::uint32_t total_blocks    = 0;  // Total paged blocks backed by `backing`
};

struct VisionPoolPlanInputs {
    std::size_t llm_workspace_bytes        = 0; // Existing Zone 2 LLM workspace (shared with ViT)
    std::size_t available_output_bytes     = 0; // Remaining VRAM after weights + LLM Zone 2 + min KV
    std::size_t explicit_budget_bytes      = 0; // 0 = physical auto-sizing; >0 = explicit user budget
    std::size_t bytes_per_feature          = 0;
    std::uint32_t block_features           = 64;
    std::uint32_t model_max_unit_features  = 0; // Single-unit ceiling from model preprocessor config
    std::uint32_t max_context_tokens       = 0;
    std::uint32_t max_prefill_tokens       = 0;
};

struct VisionPoolPlan {
    std::uint32_t max_unit_features = 0; // Max features allowed in a single atomic media unit
    std::uint32_t pool_blocks       = 0; // Total paged blocks in Stage-0 VisionOutputPool
    std::uint32_t pool_tokens       = 0; // pool_blocks * block_features
    std::uint32_t block_features    = 64;
    std::size_t block_bytes         = 0; // 256B-aligned byte size per paged block
    std::size_t workspace_bytes     = 0; // Required encoder activation workspace for max_unit_features
    std::size_t output_bytes        = 0; // pool_blocks * block_bytes
};

// Pure physics-derived capacity planner (zero magic percentages or hardcoded VRAM thresholds).
[[nodiscard]] VisionPoolPlan
plan_vision_pool_capacity(const VisionPoolPlanInputs& in,
                          const std::function<std::size_t(std::uint32_t)>& query_workspace_bytes);

struct VisionAcquireResult {
    bool cache_hit    = false;
    bool needs_encode = false;         // false for another use of a pending key in the same batch
    std::vector<std::uint32_t> blocks; // Ordered block indices covering [0, feature_count)
};

struct VisionOutputPoolStats {
    std::uint32_t total_blocks = 0;
    std::uint32_t free_blocks  = 0;
    std::uint32_t pinned_entries = 0;
    std::uint32_t cold_entries   = 0;
    std::uint64_t hits           = 0;
    std::uint64_t misses         = 0;
    std::uint64_t evictions      = 0;
};

class VisionOutputPool {
public:
    VisionOutputPool(VisionOutputPoolConfig cfg, MemorySpan backing);

    // All block writes, reads and reuse must be ordered on the producer stream.
    // Publish after enqueueing every write. Destruction aborts outstanding reservations.
    // Uncommitted batches on the same pool must not overlap.
    class Batch {
    public:
        explicit Batch(VisionOutputPool& pool) : pool_(pool) {}

        Batch(const Batch&)            = delete;
        Batch& operator=(const Batch&) = delete;
        ~Batch();
        [[nodiscard]] VisionAcquireResult acquire_or_lookup(Hash128 key,
                                                            std::uint32_t feature_count);
        void commit() noexcept;

    private:
        VisionOutputPool& pool_;
        std::vector<Hash128> pending_;
        std::list<Hash128> repinned_; // Retain LRU nodes until the batch succeeds.
    };

    // Idempotently unpins `key` (transitions pinned -> cold LRU for opportunistic reuse/eviction).
    void release_pin(Hash128 key) noexcept;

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
        std::uint32_t feature_count = 0;
        bool pinned                 = false;
        const Batch* producer       = nullptr;
        std::list<Hash128>::iterator lru_it{};
    };

    VisionOutputPoolConfig cfg_{};
    std::size_t block_bytes_ = 0;
    MemorySpan backing_{};
    std::vector<std::uint32_t> free_blocks_;
    std::unordered_map<Hash128, Entry> entries_;
    std::list<Hash128> cold_lru_;
    const Batch* active_batch_ = nullptr;
    std::uint64_t hits_        = 0;
    std::uint64_t misses_      = 0;
    std::uint64_t evictions_   = 0;
};

} // namespace ninfer::models::vision
