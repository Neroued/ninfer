#include "common/qwen/vision/media_cache.h"
#include <filesystem>
#include <future>
#include <thread>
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
    pol.device_memory_budget = std::size_t{24} << 30;
    StartupMemoryPlanner planner(init, pol);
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
    // Optional pools charge the tracked 16.25 GiB against the process ceiling.
    const std::size_t expected_vis_room =
        (std::size_t{24} << 30) - ((std::size_t{16} << 30) + (std::size_t{256} << 20)) -
        (std::size_t{256} << 20) - graph_res -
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

TEST_CASE("Optional pools on unified memory preserve runtime initialization and page tables") {
    constexpr std::size_t MiB = std::size_t{1} << 20;
    const DeviceMemorySnapshot snapshot{0, 16384 * MiB, 8192 * MiB, 16384 * MiB, true};
    MemoryPolicyConfig policy{};
    policy.kv_cache_budget = 1000 * MiB;
    StartupMemoryPlanner planner(snapshot, policy, DeviceMemoryProfile::unified_soc());
    const GraphCaptureMemorySpec graphs{true, 32, 4};
    // 8192 MiB less 2048 headroom, 512 runtime, 128 fixed, 32 graphs and 1011 for KV.
    const auto available = planner.available_device_for_optional(snapshot, 128 * MiB, graphs, 1000 * MiB);
    CHECK(available == 4461 * MiB);
    CHECK(planner.plan_auto_expert_cache(snapshot, 8192 * MiB, 128 * MiB, graphs, 4 * MiB) == available);
}

TEST_CASE(
    "plan_vision_pool_capacity physical auto-sizing, tight VRAM shrink, and explicit budget") {
    // Synthetic linear encoder workspace: 64 KiB per feature
    auto query_ws = [](std::uint32_t f) -> std::size_t {
        return static_cast<std::size_t>(f) * 65536ULL;
    };
    const std::size_t bpf = 5120ULL * 2ULL; // 10 KiB/feature (Qwen3.8-27B BF16)

    // 1. Auto-sizing: LLM ws = 256 MiB => F_free = 4096 features => pool covers the checkpoint tail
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
    CHECK(auto_plan.pool_tokens == 3072U);
    CHECK(auto_plan.pool_blocks == 48U);
    CHECK(auto_plan.output_bytes == 48U * auto_plan.block_bytes);
    CHECK(auto_plan.workspace_bytes == query_ws(4096U));

    in.constrain_to_available = true;
    for (const auto blocks : {0U, 1U, 8U}) {
        auto tight                   = in;
        tight.available_output_bytes = auto_plan.block_bytes * blocks;
        const auto plan              = plan_vision_pool_capacity(tight, query_ws);
        CHECK(plan.output_bytes == tight.available_output_bytes);
        CHECK(plan.pool_blocks == blocks);
        CHECK(plan.max_unit_features == 4096);
    }

    // 3. Explicit budget expansion: 1 GiB allows >4096 features
    VisionPoolPlanInputs expanded  = in;
    expanded.explicit_budget_bytes = std::size_t{1} << 30;
    const auto exp_plan            = plan_vision_pool_capacity(expanded, query_ws);
    CHECK(exp_plan.max_unit_features > 4096U);
    CHECK(exp_plan.workspace_bytes + exp_plan.output_bytes <= expanded.explicit_budget_bytes);

    expanded.available_output_bytes = 0;
    const auto direct = plan_vision_pool_capacity(expanded, query_ws);
    CHECK(direct.output_bytes == 0U);
    CHECK(direct.max_unit_features == exp_plan.max_unit_features);

    // 4. Explicit tiny budget (<1 unit) throws clearly
    VisionPoolPlanInputs too_small  = in;
    too_small.explicit_budget_bytes = 4096U;
    CHECK_THROWS_AS((void)plan_vision_pool_capacity(too_small, query_ws), std::invalid_argument);
}

TEST_CASE("Vision output cache stores compact suffixes and prefers unread blocks") {
    std::array<std::byte, 768> memory{};
    MemorySpan backing{memory.data(), memory.size(), MemoryKind::Cpu, -1};
    VisionOutputPool pool({4, 64, 3}, backing);
    const Hash128 a{1, 0}, b{2, 0}, c{3, 0}, d{4, 0};
    auto write = [](MemorySpan dst, std::uint32_t start, std::uint32_t n) {
        CHECK(dst.bytes == n * 4);
        dst.data[0] = static_cast<std::byte>(start);
    };
    CHECK(pool.store(c, 36, 19, write));
    CHECK(pool.has_fragment(c, 0, 36));
    CHECK(pool.store(a, 158, 91, write));
    CHECK_FALSE(pool.has_fragment(a, 90, 1));
    auto hit = pool.lookup(a, 93, 3);
    REQUIRE(hit.blocks.size() == 2);
    CHECK(hit.start_offset == 91);
    CHECK(pool.block_span(hit.blocks[1]).data[0] == std::byte{155});
    CHECK_FALSE(pool.store(b, 64, 64, write));
    CHECK(pool.lookup(a, 155, 3).blocks.size() == 2);
    CHECK(pool.store(d, 128, 128, write));
    CHECK_FALSE(pool.has_fragment(a, 155, 3));
    CHECK(pool.has_fragment(c, 0, 36));
    CHECK(pool.store(a, 193, 1, write));
    CHECK_FALSE(pool.has_fragment(c, 19, 1));
    CHECK_FALSE(pool.store(b, 194, 1, write));
    pool.reset_all();
    CHECK(pool.stats().free_blocks == 3);
    VisionOutputPool empty({4, 64, 0}, {});
    CHECK_FALSE(empty.store(a, 2, 1, write));
}

TEST_CASE("A disabled patch LRU coalesces overlapping builds without retaining results") {
    using namespace models::qwen::vision;
    MediaPreprocessCache cache(0);
    std::promise<void> release;
    auto start = release.get_future().share();
    auto load  = [&] {
        return cache.get_or_build({}, [&] {
            start.wait();
            return PreparedVisionItem{};
        });
    };
    auto a              = std::async(std::launch::async, load);
    auto b              = std::async(std::launch::async, load);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!cache.stats().singleflight_waits && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    release.set_value();
    const auto item = a.get();
    CHECK(item == b.get());
    CHECK(cache.stats().misses == 1);
    CHECK(cache.stats().entries == 0);
    CHECK(load() != item);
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
        y4m.append(64 * 64, static_cast<char>(frame_count % 2 ? 235 : 16));
        y4m.append(64 * 64 / 2, '\x80');
        const auto bytes = std::span(reinterpret_cast<const std::uint8_t*>(y4m.data()), y4m.size());
        ++frame_count;
        const auto item = preprocess_video_bytes(bytes, cfg, opts);
        const auto meta = inspect_video_meta(bytes, cfg, opts);
        CHECK(meta.layout.patches_bf16.empty());
        CHECK(meta.layout.timestamps == item.timestamps);
        for (std::size_t t = 0; t < item.timestamps.size(); ++t) {
            std::size_t emitted = 0;
            stream_video_units(bytes, cfg, meta, t, t + 1, {}, [&](PreparedVisionItem unit) {
                ++emitted;
                const auto n = unit.patches_bf16.size();
                REQUIRE(n * item.timestamps.size() == item.patches_bf16.size());
                CHECK(std::ranges::equal(unit.patches_bf16,
                                         std::span(item.patches_bf16).subspan(t * n, n)));
                REQUIRE(n >= 512);
                // Limited-range black and white. An odd tail repeats black.
                CHECK(unit.patches_bf16.front() == 0xbf80);
                CHECK(unit.patches_bf16[256] == (2 * t + 1 < frame_count ? 0x3f80 : 0xbf80));
            });
            CHECK(emitted == 1);
        }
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
    CHECK(file == alias);
    CHECK(changed->content_hash != file->content_hash);
    MediaPreprocessCache cache;
    const auto get = [&](const auto& snapshot, VisionPreprocessorOptions opts = {}) {
        return cache.get_or_build({snapshot->content_hash, MediaModality::Image,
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

} // namespace
