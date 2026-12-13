#include "common/qwen/vision/media_cache.h"
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include "common/vision/output_pool.h"
#include "ninfer/context/types.h"
#include "ninfer/core/memory_planner.h"

#include "doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::vision;

TEST_CASE("StartupMemoryPlanner constrains VisionOutputPool within GPU ceiling and tracks graph reserve") {
    DeviceMemorySnapshot init{};
    init.total_bytes            = std::size_t{32} << 30;
    init.cuda_free_bytes        = std::size_t{31} << 30;
    init.system_total_bytes     = std::size_t{64} << 30;
    init.system_available_bytes = std::size_t{56} << 30;
    init.shared_physical_memory = false;

    MemoryPolicyConfig pol{};
    pol.gpu_memory_utilization = 0.75; // 24 GiB process GPU ceiling
    StartupMemoryPlanner planner(init, pol, 1U, true);
    CHECK(planner.report().device_ceiling_bytes == (std::size_t{24} << 30));

    // Weights (16 GiB) + Aux (256 MiB) allocated; snapshot reflects 16.5 GiB growth (256 MiB retained).
    planner.record_device_alloc(MemoryAllocCategory::Zone1Weights, std::size_t{16} << 30);
    planner.record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta, std::size_t{256} << 20);
    DeviceMemorySnapshot mid = init;
    mid.cuda_free_bytes      = init.cuda_free_bytes - ((std::size_t{16} << 30) + (std::size_t{512} << 20));

    GraphCaptureMemorySpec gspec{};
    gspec.enabled           = true;
    gspec.local_layers      = 40U;
    gspec.full_trunk_graphs = 20U;
    const std::size_t graph_res = estimate_graph_driver_reserve(gspec);
    CHECK(graph_res > 0U);

    const std::size_t avail_vis = planner.available_device_for_optional(
        mid, std::size_t{256} << 20, gspec, std::size_t{1} << 30);
    // Remaining inside 24 GiB ceiling = 7.5 GiB; minus 256M ws + graph_res + 512M safety + 1G min_z3.
    const std::size_t expected_vis_room =
        (std::size_t{24} << 30) - ((std::size_t{16} << 30) + (std::size_t{512} << 20)) -
        (std::size_t{256} << 20) - graph_res - auto_device_safety_margin(init.total_bytes) -
        (std::size_t{1} << 30);
    CHECK(avail_vis == expected_vis_room);

    planner.record_device_alloc(MemoryAllocCategory::Zone2VisionOutput, std::size_t{64} << 20);
    planner.record_device_alloc(MemoryAllocCategory::Zone2Workspace, std::size_t{256} << 20);
    DeviceMemorySnapshot pre_z3 = mid;
    pre_z3.cuda_free_bytes -= ((std::size_t{64} << 20) + (std::size_t{256} << 20));

    Zone3PlanRequest req{};
    req.graph_spec             = gspec;
    req.min_zone3_device_bytes = std::size_t{1} << 30;
    const auto z3 = planner.plan_zone3(pre_z3, req);
    CHECK(z3.comm_and_retained_device == (std::size_t{256} << 20));
    CHECK(z3.graph_driver_reserve_bytes == graph_res);
    CHECK((z3.device_bytes % context::kChunkBytes) == 0U);
    CHECK(planner.report().zone2_vision_output_device == (std::size_t{64} << 20));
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

    {
        VisionOutputPool::Batch abandoned(pool);
        const auto first = abandoned.acquire_or_lookup(kA, 100U);
        REQUIRE(first.needs_encode);
        const auto duplicate = abandoned.acquire_or_lookup(kA, 100U);
        CHECK_FALSE(duplicate.cache_hit);
        CHECK_FALSE(duplicate.needs_encode);
        CHECK(duplicate.blocks == first.blocks);
        CHECK(abandoned.acquire_or_lookup(kB, 128U).needs_encode);
        CHECK_THROWS_AS((void)abandoned.acquire_or_lookup(kC, 64U), std::runtime_error);
    }
    CHECK(pool.stats().free_blocks == 4U);
    CHECK(pool.stats().hits == 0);
    VisionOutputPool::Batch batch(pool);
    // Acquire A (100 features -> 2 blocks): miss
    const auto rA1 = batch.acquire_or_lookup(kA, 100U);
    CHECK(!rA1.cache_hit);
    REQUIRE(rA1.needs_encode);
    batch.commit();
    CHECK(rA1.blocks.size() == 2U);
    CHECK(pool.stats().free_blocks == 2U);
    CHECK(pool.stats().pinned_entries == 1U);

    // Re-acquire A while pinned: hit returning exact same blocks
    const auto rA2 = batch.acquire_or_lookup(kA, 100U);
    CHECK(rA2.cache_hit);
    CHECK(rA2.blocks == rA1.blocks);

    // Acquire B (128 features -> 2 blocks): miss, pool now full (0 free blocks)
    const auto rB1 = batch.acquire_or_lookup(kB, 128U);
    CHECK(!rB1.cache_hit);
    REQUIRE(rB1.needs_encode);
    batch.commit();
    CHECK(rB1.blocks.size() == 2U);
    CHECK(pool.stats().free_blocks == 0U);

    // While both A & B are pinned, acquiring C (64 features) MUST fail (pinned entries never evicted!)
    CHECK_THROWS_AS((void)batch.acquire_or_lookup(kC, 64U), std::runtime_error);

    // Unpin A (idempotent double release) -> A stays warm in cold LRU
    pool.release_pin(kA);
    pool.release_pin(kA);
    CHECK(pool.stats().pinned_entries == 1U);
    CHECK(pool.stats().cold_entries == 1U);

    // Opportunistic hit on cold LRU entry A re-pins it with zero eviction!
    {
        VisionOutputPool::Batch retry(pool);
        CHECK(retry.acquire_or_lookup(kA, 100U).cache_hit);
        CHECK_THROWS_AS((void)retry.acquire_or_lookup(kC, 64U), std::runtime_error);
    }
    CHECK(pool.stats().cold_entries == 1);
    const auto rA3 = batch.acquire_or_lookup(kA, 100U);
    batch.commit();
    CHECK(rA3.cache_hit);
    CHECK(rA3.blocks == rA1.blocks);
    CHECK(pool.stats().cold_entries == 0U);
    CHECK(pool.stats().pinned_entries == 2U);

    // Unpin B then A (LRU order: B oldest, A newest)
    pool.release_pin(kB);
    pool.release_pin(kA);
    CHECK(pool.stats().cold_entries == 2U);

    // Acquire C (128 features -> 2 blocks): MUST evict oldest cold entry B, keeping A resident!
    const auto rC = batch.acquire_or_lookup(kC, 128U);
    CHECK(!rC.cache_hit);
    batch.commit();
    CHECK(rC.blocks.size() == 2U);
    CHECK(pool.stats().evictions == 1U);

    // A is still warm in cold LRU -> cache hit!
    const auto rA4 = batch.acquire_or_lookup(kA, 100U);
    batch.commit();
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

TEST_CASE("Video sampling pads short tails and expands time, frame guards and byte origins") {
    using namespace ninfer::models::qwen::vision;
    const VisionConfig cfg;
    VisionPreprocessorOptions opts;
    std::size_t frame_count = 0;
    const std::string first = "<0.5 seconds><|vision_start|><|video_pad|><|vision_end|>";
    const std::array<std::string, 4> expected{
        "<0.0 seconds><|vision_start|><|video_pad|><|vision_end|>", first,
        first + "<2.0 seconds><|vision_start|><|video_pad|><|vision_end|>",
        first + "<2.5 seconds><|vision_start|><|video_pad|><|vision_end|>"};
    std::string y4m = "YUV4MPEG2 W64 H64 F1:1 Ip A1:1 C420jpeg\n";
    for (const auto& frames : expected) {
        CAPTURE(frames);
        y4m += "FRAME\n";
        y4m.append(64 * 64 * 3 / 2, '\x80');
        const auto bytes = std::span(reinterpret_cast<const std::uint8_t*>(y4m.data()), y4m.size());
        ++frame_count;
        const auto item = preprocess_video_bytes(bytes, cfg, opts);
        const std::array<int, 4> sides{256, 192, 160, 128};
        const auto side      = sides.at(frame_count - 1);
        const auto grid      = static_cast<std::uint32_t>(side / 32);
        const auto per_frame = grid * grid;
        REQUIRE(item.grid.height * cfg.patch_size == side);
        REQUIRE(item.grid.width * cfg.patch_size == side);
        REQUIRE(item.feature_count == per_frame * ((frame_count + 1) / 2));
        constexpr std::string_view source = "a<|video_pad|>xy";
        const auto end                    = source.size() - 2;
        const std::array pads{model::MediaPlaceholder{1, end, 0, true}};
        const std::array spans{text::ByteSpan{end, end + 2}};
        const std::array<std::size_t, 3> marks{1, end, end + 2};
        const std::array cuts{end + 1};
        const model::MultimodalExpandInput input{source, {}, spans, pads, marks, cuts};
        const auto prompt = expand_vision_prompt(input, pads, std::span(&item, 1));
        CHECK(prompt.text == "a" + frames + "xy");
        CHECK(prompt.markers == std::vector<std::size_t>{1, frames.size() + 1, frames.size() + 3});
        CHECK(prompt.cuts == std::vector<std::size_t>{frames.size() + 2});
        REQUIRE(prompt.literals.size() == 1);
        CHECK(prompt.literals.front().begin == frames.size() + 1);
        CHECK(prompt.literals.front().end == frames.size() + 3);
        REQUIRE(prompt.units.size() == item.timestamps.size());
        std::vector<MediaTokenRun> runs;
        std::uint32_t tokens = 0;
        std::size_t cursor   = 0;
        for (const auto& pad : prompt.units) {
            CHECK(prompt.text.substr(pad.byte_begin, pad.byte_end - pad.byte_begin) ==
                  "<|video_pad|>");
            tokens += static_cast<std::uint32_t>(pad.byte_begin - cursor);
            runs.push_back({tokens, per_frame, 0, static_cast<std::uint32_t>(runs.size())});
            tokens += per_frame;
            cursor = pad.byte_end;
        }
        tokens += static_cast<std::uint32_t>(prompt.text.size() - cursor);
        const auto rope = compute_mrope_positions(tokens, std::span(&item, 1), runs, cfg);
        const auto shrink = static_cast<std::int32_t>(per_frame - grid);
        CHECK(rope.rope_delta == -shrink * item.grid.temporal);
        for (const auto& run : runs) {
            const auto i = run.token_begin;
            const auto base =
                static_cast<std::int32_t>(i) - shrink * static_cast<std::int32_t>(run.frame_index);
            for (std::uint32_t j = 0; j < per_frame; ++j) {
                CHECK(rope.positions.at(i + j) == base);
                CHECK(rope.positions.at(tokens + i + j) == base + static_cast<int>(j / grid));
                CHECK(rope.positions.at(2 * tokens + i + j) == base + static_cast<int>(j % grid));
            }
            CHECK(rope.positions.at(i + per_frame) == base + static_cast<int>(grid));
        }
    }
}

TEST_CASE("Vision cache identity follows file bytes and preprocessing options") {
    using namespace ninfer::models::qwen::vision;
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer-test-media-" + std::to_string(::getpid()));
    std::ofstream(path) << "abc";
    const auto file = read_media_snapshot(path.string());
    std::ofstream(path) << "xyz";
    const auto changed = read_media_snapshot(path.string());
    std::filesystem::remove(path);
    const auto alias = read_media_snapshot("data:;base64,YWJj");
    CHECK(file.content_hash == alias.content_hash);
    CHECK(changed.content_hash != file.content_hash);
    MediaPreprocessCache cache;
    const auto get = [&](const MediaSnapshot& snapshot, VisionPreprocessorOptions opts = {}) {
        return cache.get_or_build({snapshot.content_hash, MediaModality::Image,
                                   hash_vision_options(VisionConfig{}, opts)},
                                  [] { return PreparedVisionItem{}; });
    };
    const auto original = get(file);
    CHECK(get(alias) == original);
    CHECK(get(changed) != original);
    VisionPreprocessorOptions opts;
    opts.image_max_pixels /= 2;
    CHECK(get(file, opts) != original);
    CHECK(cache.stats().hits == 1);
    CHECK(cache.stats().misses == 3);
}

TEST_CASE("VisionOutputPool rejects overlapping uncommitted batches on same pool") {
    constexpr std::size_t kBpf        = 256U;
    constexpr std::uint32_t kBlkFeats = 64U;
    constexpr std::uint32_t kTotalBlk = 1U;
    const std::size_t blk_bytes       = kBpf * kBlkFeats;
    std::vector<std::byte> storage(kTotalBlk * blk_bytes, std::byte{0});
    MemorySpan backing{storage.data(), storage.size(), MemoryKind::Cpu, -1};
    VisionOutputPool pool(VisionOutputPoolConfig{kBpf, kBlkFeats, kTotalBlk}, backing);

    const Hash128 kX{11, 22};
    const Hash128 kY{33, 44};
    {
        VisionOutputPool::Batch seed(pool);
        REQUIRE(seed.acquire_or_lookup(kX, 64U).needs_encode);
        seed.commit();
    }
    pool.release_pin(kX);
    REQUIRE(pool.stats().cold_entries == 1U);
    REQUIRE(pool.stats().pinned_entries == 0U);

    // Uncommitted Batch A re-pins cold key X; overlapping Batch B must be rejected
    // so A's rollback cannot later undo B's committed pin.
    {
        VisionOutputPool::Batch batch_a(pool);
        REQUIRE(batch_a.acquire_or_lookup(kX, 64U).cache_hit);
        VisionOutputPool::Batch batch_b(pool);
        CHECK_THROWS_AS((void)batch_b.acquire_or_lookup(kX, 64U), std::logic_error);
        CHECK_THROWS_AS((void)batch_b.acquire_or_lookup(kY, 64U), std::logic_error);
    }
    // Batch A rolled back cleanly -> X returned to cold LRU and sequential Batch C succeeds.
    CHECK(pool.stats().cold_entries == 1U);
    CHECK(pool.stats().pinned_entries == 0U);
    {
        VisionOutputPool::Batch batch_c(pool);
        REQUIRE(batch_c.acquire_or_lookup(kX, 64U).cache_hit);
        batch_c.commit();
    }
    CHECK(pool.stats().cold_entries == 0U);
    CHECK(pool.stats().pinned_entries == 1U);
    {
        VisionOutputPool::Batch batch_d(pool);
        CHECK_THROWS_AS((void)batch_d.acquire_or_lookup(kY, 64U), std::runtime_error);
    }
}

} // namespace
