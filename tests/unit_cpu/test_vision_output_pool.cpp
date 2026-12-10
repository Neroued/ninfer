#include "common/vision/output_pool.h"
#include "ninfer/core/execution_arena.h"

#include "doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::vision;

TEST_CASE("ThreeZoneMemoryBudget accounts for zone2_vision_output_bytes and graph_driver_reserve_bytes") {
    MemoryBudgetInputs in{};
    in.total_usable_bytes         = std::size_t{32} << 30;
    in.zone1_weight_bytes         = std::size_t{16} << 30;
    in.zone2_workspace_bytes      = std::size_t{256} << 20;
    in.zone2_fixed_aux_bytes      = std::size_t{16} << 20;
    in.zone2_vision_output_bytes  = std::size_t{64} << 20;
    in.safety_margin_bytes        = std::size_t{1536} << 20;
    in.graph_driver_reserve_bytes = std::size_t{128} << 20;

    const auto b = plan_three_zone_memory(in);
    CHECK(b.zone2_vision_output_bytes == (std::size_t{64} << 20));
    CHECK(b.graph_driver_reserve_bytes == (std::size_t{128} << 20));
    CHECK(b.zone2_total_bytes == ((std::size_t{256 + 16 + 64}) << 20));
    const std::size_t expected_raw =
        in.total_usable_bytes - in.zone1_weight_bytes - b.zone2_total_bytes -
        in.safety_margin_bytes - in.graph_driver_reserve_bytes;
    CHECK(b.zone3_device_bytes == (expected_raw / context::kChunkBytes) * context::kChunkBytes);
}

TEST_CASE("plan_vision_pool_capacity physical auto-sizing, tight VRAM shrink, and explicit budget") {
    // Synthetic linear encoder workspace: 64 KiB per feature
    auto query_ws = [](std::uint32_t f) -> std::size_t {
        return static_cast<std::size_t>(f) * 65536ULL;
    };
    const std::size_t bpf = 5120ULL * 2ULL; // 10 KiB/feature (Qwen3.8-27B BF16)

    // 1. Auto-sizing: LLM ws = 256 MiB => F_free = 4096 features => pool = 4096 tokens (64 blocks)
    VisionPoolPlanInputs in{};
    in.llm_workspace_bytes     = std::size_t{256} << 20;
    in.available_output_bytes  = std::size_t{8} << 30;
    in.explicit_budget_bytes   = 0U;
    in.bytes_per_feature       = bpf;
    in.block_features          = 64U;
    in.model_max_unit_features = 16384U;
    in.max_context_tokens      = 131072U;
    in.max_prefill_tokens      = 1024U;

    const auto auto_plan = plan_vision_pool_capacity(in, query_ws);
    CHECK(auto_plan.max_unit_features == 4096U);
    CHECK(auto_plan.pool_tokens == 4096U);
    CHECK(auto_plan.pool_blocks == 64U);
    CHECK(auto_plan.output_bytes == 64U * auto_plan.block_bytes);
    CHECK(auto_plan.workspace_bytes == query_ws(4096U));

    // 2. Tight VRAM shrink: only 10 MiB available for output => shrinks pool & max_unit cleanly
    VisionPoolPlanInputs tight = in;
    tight.available_output_bytes = std::size_t{10} << 20;
    const auto tight_plan = plan_vision_pool_capacity(tight, query_ws);
    CHECK(tight_plan.output_bytes <= tight.available_output_bytes);
    CHECK(tight_plan.pool_tokens > 0U);
    CHECK(tight_plan.max_unit_features <= tight_plan.pool_tokens);

    // 3. Explicit budget expansion: 1 GiB allows >4096 features
    VisionPoolPlanInputs expanded = in;
    expanded.explicit_budget_bytes = std::size_t{1} << 30;
    const auto exp_plan = plan_vision_pool_capacity(expanded, query_ws);
    CHECK(exp_plan.max_unit_features > 4096U);
    CHECK(exp_plan.workspace_bytes + exp_plan.output_bytes <= expanded.explicit_budget_bytes);

    // 4. Explicit tiny budget (<1 unit) throws clearly
    VisionPoolPlanInputs too_small = in;
    too_small.explicit_budget_bytes = 4096U;
    CHECK_THROWS_AS((void)plan_vision_pool_capacity(too_small, query_ws), std::invalid_argument);
}

TEST_CASE("VisionOutputPool paged allocation, pin/unpin idempotency, cold LRU reuse & eviction") {
    constexpr std::size_t kBpf        = 256U;
    constexpr std::uint32_t kBlkFeats = 64U;
    constexpr std::uint32_t kTotalBlk = 4U; // 256 tokens capacity
    const std::size_t blk_bytes       = kBpf * kBlkFeats; // 16384B (256B aligned)
    std::vector<std::byte> storage(kTotalBlk * blk_bytes, std::byte{0});
    MemorySpan backing{storage.data(), storage.size(), MemoryKind::Cpu, -1};

    VisionOutputPool pool(VisionOutputPoolConfig{kBpf, kBlkFeats, kTotalBlk}, backing);
    CHECK(pool.capacity_tokens() == 256U);
    CHECK(pool.stats().free_blocks == 4U);

    const Hash128 kA{1, 10};
    const Hash128 kB{2, 20};
    const Hash128 kC{3, 30};

    // Acquire A (100 features -> 2 blocks): miss
    const auto rA1 = pool.acquire_or_lookup(kA, 100U);
    CHECK(!rA1.cache_hit);
    CHECK(rA1.blocks.size() == 2U);
    CHECK(pool.stats().free_blocks == 2U);
    CHECK(pool.stats().pinned_entries == 1U);

    // Re-acquire A while pinned: hit returning exact same blocks
    const auto rA2 = pool.acquire_or_lookup(kA, 100U);
    CHECK(rA2.cache_hit);
    CHECK(rA2.blocks == rA1.blocks);

    // Acquire B (128 features -> 2 blocks): miss, pool now full (0 free blocks)
    const auto rB1 = pool.acquire_or_lookup(kB, 128U);
    CHECK(!rB1.cache_hit);
    CHECK(rB1.blocks.size() == 2U);
    CHECK(pool.stats().free_blocks == 0U);

    // While both A & B are pinned, acquiring C (64 features) MUST fail (pinned entries never evicted!)
    CHECK_THROWS_AS((void)pool.acquire_or_lookup(kC, 64U), std::runtime_error);

    // Unpin A (idempotent double release) -> A stays warm in cold LRU
    pool.release_pin(kA);
    pool.release_pin(kA);
    CHECK(pool.stats().pinned_entries == 1U);
    CHECK(pool.stats().cold_entries == 1U);

    // Opportunistic hit on cold LRU entry A re-pins it with zero eviction!
    const auto rA3 = pool.acquire_or_lookup(kA, 100U);
    CHECK(rA3.cache_hit);
    CHECK(rA3.blocks == rA1.blocks);
    CHECK(pool.stats().cold_entries == 0U);
    CHECK(pool.stats().pinned_entries == 2U);

    // Unpin B then A (LRU order: B oldest, A newest)
    pool.release_pin(kB);
    pool.release_pin(kA);
    CHECK(pool.stats().cold_entries == 2U);

    // Acquire C (128 features -> 2 blocks): MUST evict oldest cold entry B, keeping A resident!
    const auto rC = pool.acquire_or_lookup(kC, 128U);
    CHECK(!rC.cache_hit);
    CHECK(rC.blocks.size() == 2U);
    CHECK(pool.stats().evictions == 1U);

    // A is still warm in cold LRU -> cache hit!
    const auto rA4 = pool.acquire_or_lookup(kA, 100U);
    CHECK(rA4.cache_hit);
    CHECK(rA4.blocks == rA1.blocks);

    // reset_all returns all blocks and resets counters
    pool.reset_all();
    const auto st = pool.stats();
    CHECK(st.free_blocks == kTotalBlk);
    CHECK(st.pinned_entries == 0U);
    CHECK(st.cold_entries == 0U);
    CHECK(st.hits == 0U);
    CHECK(st.misses == 0U);
}

} // namespace
