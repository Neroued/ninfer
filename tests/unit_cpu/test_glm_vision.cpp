#include "doctest.h"

#include "common/vision/output_pool.h"
#include "glm5next/vision/media_cache.h"
#include "glm5next/vision/preprocessor.h"
#include "glm5next/vision/preprocessor_config.h"
#include "ninfer/artifact/schema.h"
#include "ninfer/distributed/media_transfer.h"
#include "ninfer/error.h"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::glm5next::vision;

namespace {

constexpr std::string_view kRealProcessorConfigJson = R"json({
  "image_processor": {
    "do_convert_rgb": true,
    "do_normalize": true,
    "do_rescale": true,
    "do_resize": true,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "max_image_tokens": 8000,
    "merge_size": 2,
    "min_image_tokens": 16,
    "patch_expand_factor": 1,
    "patch_size": 14,
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
    "resize_mode": "pad",
    "temporal_patch_size": 2
  },
  "video_processor": {
    "do_convert_rgb": true,
    "do_normalize": true,
    "do_rescale": true,
    "do_resize": true,
    "fps": 2,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "max_frame_count_dynamic": 2048,
    "max_image_tokens": 240000,
    "merge_size": 2,
    "min_image_tokens": 16,
    "patch_expand_factor": 1,
    "patch_size": 14,
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
    "resize_mode": "pad",
    "temporal_patch_size": 2
  }
})json";

// 1x1 white PNG
constexpr std::string_view kPng1x1 =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+"
    "A8AAQUBAScY42YAAAAASUVORK5CYII=";
// 28x56 portrait PNG
constexpr std::string_view kPng28x56 =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAA4CAIAAABhUg/jAAAAMUlEQVR4nO3MMQ0"
    "AAAgDsIlABP5VIAsHXJxNejfT9S5SqVQqlUqlUqlUKpVKpVLpbQELCzjbg/qKGAAAAABJRU5ErkJggg==";
// 56x28 landscape PNG
constexpr std::string_view kPng56x28 =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADgAAAAcCAIAAAC72etpAAAANklEQVR4nO3OAQk"
    "AMAgAMEMYzP48zEsIKgwWYJH1TojxgaioqKioqKioqOgBoqLbiYpuJ9rtAx7aqGo3N4clAAAAAElFTkSuQmCC";

std::shared_ptr<text::Tokenizer> make_glm_test_tokenizer() {
    return std::make_shared<text::Tokenizer>(text::TokenizerResources{
        R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},
        "decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated"},
            {"type":"Split","pattern":{"Regex":"b"},"behavior":"Isolated"},
            {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
        "added_tokens":[
            {"id":20,"content":"<|begin_of_image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":21,"content":"<|image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":22,"content":"<|end_of_image|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":23,"content":"<|begin_of_video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":24,"content":"<|video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false},
            {"id":25,"content":"<|end_of_video|>","special":false,"single_word":false,"normalized":false,"lstrip":false,"rstrip":false}
        ]})",
        "{}"});
}

std::uint16_t float_to_bf16_rne(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

} // namespace

TEST_CASE("GLM vision processor_config.json parses real artifact schema and rejects invalid fields") {
    const auto cfg = parse_glm_processor_config(kRealProcessorConfigJson);
    CHECK(cfg.image.patch_size == 14U);
    CHECK(cfg.image.temporal_patch_size == 2U);
    CHECK(cfg.image.merge_size == 2U);
    CHECK(cfg.image.patch_expand_factor == 1U);
    CHECK(cfg.image.min_tokens == 16U);
    CHECK(cfg.image.max_tokens == 8000U);
    CHECK(cfg.image.features_per_patch() == 1176U);
    CHECK(cfg.video.max_tokens == 240000U);
    CHECK(cfg.video_fps == doctest::Approx(2.0));
    CHECK(cfg.max_video_frames == 2048U);

    // Invalid schema cases must throw ArtifactError.
    CHECK_THROWS_AS(static_cast<void>(parse_glm_processor_config("[]")), artifact::ArtifactError);
    CHECK_THROWS_AS(static_cast<void>(parse_glm_processor_config(R"({"image_processor":{}})")),
                    artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"temporal_patch_size":1},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"min_image_tokens":100,"max_image_tokens":16},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"resize_mode":"stretch"},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"resample":2},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"rescale_factor":0.5},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"do_normalize":false},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"image_std":[0.2,0.0,0.2]},"video_processor":{}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{"patch_size":14},"video_processor":{"patch_size":16}})")),
        artifact::ArtifactError);
    CHECK_THROWS_AS(
        static_cast<void>(parse_glm_processor_config(
            R"({"image_processor":{},"video_processor":{"fps":0}})")),
        artifact::ArtifactError);
}

TEST_CASE("GLM vision geometry, BF16 zero-pad preprocessing and 2D merge-block encoder batch") {
    GlmProcessorConfig cfg{};

    // Small 28x28 image upscales to meet min_tokens=16 -> 112x112 canvas -> grid {1, 8, 8}.
    {
        const auto [grid, content] = compute_glm_geometry(2, 28, 28, cfg.image);
        CHECK(grid.temporal == 1);
        CHECK(grid.height == 8);
        CHECK(grid.width == 8);
        CHECK(content.height == 112);
        CHECK(content.width == 112);
    }

    // Above min_tokens without exceeding max_tokens: preserves pixel size and bottom-right pads.
    {
        const auto [grid, content] = compute_glm_geometry(2, 120, 125, cfg.image);
        CHECK(grid.temporal == 1);
        CHECK(grid.height == 10); // ceil(120/28)*28 = 140 -> 140/14 = 10 patches
        CHECK(grid.width == 10);  // ceil(125/28)*28 = 140 -> 140/14 = 10 patches
        CHECK(content.height == 120);
        CHECK(content.width == 125);
    }

    // Odd video frame count pads up to temporal_patch_size=2.
    {
        const auto [grid, content] = compute_glm_geometry(3, 112, 112, cfg.video);
        CHECK(grid.temporal == 2);
        CHECK(grid.height == 8);
        CHECK(grid.width == 8);
        CHECK(content.height == 112);
        CHECK(content.width == 112);
    }

    // Downscaling when exceeding max_tokens preserves aspect ratio and fits within token cap.
    {
        GlmMediaProcessorConfig tight = cfg.image;
        tight.min_tokens              = 1U;
        tight.max_tokens              = 16U;
        const auto [grid, content]    = compute_glm_geometry(2, 400, 200, tight);
        const auto tokens             = (grid.height * grid.width) / 4;
        CHECK(tokens <= 16);
        CHECK(content.height <= grid.height * 14);
        CHECK(content.width <= grid.width * 14);
        CHECK(content.height > content.width);
    }

    // Preprocess a 28x56 PNG with min_tokens=16 -> upscales to 112x224 or 168x84 (aspect-preserved),
    // verify zero-pad pixel normalization LUT and build_glm_unit_encoder_batch layout.
    {
        const auto bytes = decode_media_uri(kPng28x56);
        const auto item  = preprocess_glm_image_bytes(bytes, cfg);
        CHECK(item.modality == MediaModality::Image);
        CHECK(item.grid.temporal == 1);
        CHECK(item.grid.height % 2 == 0);
        CHECK(item.grid.width % 2 == 0);
        CHECK(item.grid.height > item.grid.width);
        CHECK(item.patch_count == item.grid.total_patches());
        CHECK(item.feature_count == item.patch_count / 4U);
        CHECK(item.features_per_patch == 1176U);
        CHECK(item.patches_bf16.size() ==
              static_cast<std::size_t>(item.patch_count) * item.features_per_patch);

        // Build encoder batch and verify axis-major merge-block 2D positions.
        const auto batch = build_glm_unit_encoder_batch(item, 0U, cfg.image.merge_size);
        CHECK(batch.patch_spans.size() == 1U);
        CHECK(batch.patch_spans[0].bytes == item.patches_bf16.size() * sizeof(std::uint16_t));
        CHECK(batch.patches == item.patch_count);
        CHECK(batch.features == item.feature_count);
        CHECK(batch.cu_seqlens == std::vector<std::int32_t>{0, static_cast<std::int32_t>(item.patch_count)});
        REQUIRE(batch.positions.size() == static_cast<std::size_t>(item.patch_count) * 2U);
        // First 2x2 merge block covers (0,0), (0,1), (1,0), (1,1).
        const auto fp = static_cast<std::size_t>(batch.patches);
        CHECK(batch.positions[0] == 0);
        CHECK(batch.positions[fp + 0] == 0);
        CHECK(batch.positions[1] == 0);
        CHECK(batch.positions[fp + 1] == 1);
        CHECK(batch.positions[2] == 1);
        CHECK(batch.positions[fp + 2] == 0);
        CHECK(batch.positions[3] == 1);
        CHECK(batch.positions[fp + 3] == 1);
        CHECK_THROWS_AS(static_cast<void>(build_glm_unit_encoder_batch(item, 1U, cfg.image.merge_size)),
                        std::out_of_range);
    }

    // Explicit zero-pad pixel check on a non-aligned canvas (content 112x56 inside 112x84 if aspect=2:1,
    // or use min_tokens=1 on 28x56? No, 28x56 is already aligned. Use 1x1 with min_tokens=1 ->
    // canvas 28x28, content 28x28 (upscaled since < minimum). Use patch_expand_factor=2 on 28x28 with
    // min_tokens=1: 2*28*28 == minimum, so scale=1.0 -> content=28x28 inside 56x56 canvas!)
    {
        GlmProcessorConfig pad_cfg = cfg;
        pad_cfg.image.min_tokens          = 1U;
        pad_cfg.image.patch_expand_factor = 2U;
        const auto bytes                  = decode_media_uri(kPng28x56);
        const auto item                   = preprocess_glm_image_bytes(bytes, pad_cfg);
        CHECK(item.content_size.height == 56);
        CHECK(item.content_size.width == 28);
        CHECK(item.grid.height == 4); // 56 / 14
        CHECK(item.grid.width == 4);  // 56 / 14 (right half x in [28, 56) is zero-padded!)
        // Block (by=0, bx=2) is completely inside the right zero-padded region.
        // Merge-block order: (0,0)=patches 0..3, (0,2)=patches 4..7.
        const std::size_t padded_patch_off = std::size_t{4} * item.features_per_patch;
        const auto expected_zero_r =
            float_to_bf16_rne((0.0F - pad_cfg.image.mean[0] * 255.0F) / (pad_cfg.image.std[0] * 255.0F));
        const auto expected_zero_g =
            float_to_bf16_rne((0.0F - pad_cfg.image.mean[1] * 255.0F) / (pad_cfg.image.std[1] * 255.0F));
        const auto expected_zero_b =
            float_to_bf16_rne((0.0F - pad_cfg.image.mean[2] * 255.0F) / (pad_cfg.image.std[2] * 255.0F));
        const std::size_t plane_elems = 2U * 14U * 14U;
        CHECK(item.patches_bf16[padded_patch_off] == expected_zero_r);
        CHECK(item.patches_bf16[padded_patch_off + plane_elems] == expected_zero_g);
        CHECK(item.patches_bf16[padded_patch_off + 2U * plane_elems] == expected_zero_b);
    }
}

TEST_CASE("GLM locate_glm_media and expand_glm_vision_prompt honor wrappers, literals and video expansion") {
    // Rejects bare <|image|> without GLM wrapper.
    {
        const std::array media{model::MediaInput{"image", std::string(kPng1x1)}};
        const model::MultimodalExpandInput bad{"a<|image|>b", media};
        CHECK_THROWS_AS(static_cast<void>(locate_glm_media(bad)), std::invalid_argument);
    }

    // Ignores literal <|begin_of_image|><|image|><|end_of_image|> inside user content.
    {
        const std::string fake = "<|begin_of_image|><|image|><|end_of_image|>";
        const std::string prompt = fake + "a" + fake;
        const std::array<text::ByteSpan, 1> lits{text::ByteSpan{0U, fake.size()}};
        const std::array media{model::MediaInput{"image", std::string(kPng1x1)}};
        model::MultimodalExpandInput in{prompt, media};
        in.literal_spans = lits;
        const auto pads  = locate_glm_media(in);
        REQUIRE(pads.size() == 1U);
        CHECK(pads[0].byte_begin == fake.size() + 1U + std::string_view("<|begin_of_image|>").size());
        CHECK_FALSE(pads[0].is_video);
    }

    // Video expansion inserts per-temporal <|begin_of_image|><|image|><|end_of_image|>{ts}.0 seconds
    // and remaps literal spans + semantic boundaries.
    {
        const std::string prompt =
            "a<|begin_of_video|><|video|><|end_of_video|>b";
        const std::array media{model::MediaInput{"video", "unused"}};
        const std::array<text::ByteSpan, 1> lits{text::ByteSpan{prompt.size() - 1U, prompt.size()}};
        const std::array<std::size_t, 2> sem{1U, prompt.size()};
        model::MultimodalExpandInput in{prompt, media};
        in.literal_spans            = lits;
        in.semantic_byte_boundaries = sem;

        const auto pads = locate_glm_media(in);
        REQUIRE(pads.size() == 1U);
        CHECK(pads[0].is_video);

        PreparedVisionItem vid{};
        vid.modality   = MediaModality::Video;
        vid.grid       = {2, 8, 8};
        vid.timestamps = {0.0, 2.0};
        const auto expanded = expand_glm_vision_prompt(in, pads, std::span{&vid, 1});
        CHECK(expanded.text ==
              "a<|begin_of_video|>"
              "<|begin_of_image|><|image|><|end_of_image|>0.0 seconds"
              "<|begin_of_image|><|image|><|end_of_image|>2.0 seconds"
              "<|end_of_video|>b");
        REQUIRE(expanded.units.size() == 2U);
        CHECK(expanded.units[0].temporal_index == 0U);
        CHECK(expanded.units[1].temporal_index == 1U);
        CHECK(expanded.text.substr(expanded.units[0].byte_begin,
                                   expanded.units[0].byte_end - expanded.units[0].byte_begin) ==
              "<|image|>");
        CHECK(expanded.text.substr(expanded.units[1].byte_begin,
                                   expanded.units[1].byte_end - expanded.units[1].byte_begin) ==
              "<|image|>");
        REQUIRE(expanded.literals.size() == 1U);
        CHECK(expanded.literals[0].begin == expanded.text.size() - 1U);
        CHECK(expanded.literals[0].end == expanded.text.size());
        REQUIRE(expanded.markers.size() == 2U);
        CHECK(expanded.markers[0] == 1U);
        CHECK(expanded.markers[1] == expanded.text.size());
    }
}

TEST_CASE("GlmVisionPreprocessor enforces host budgets, 1D positions, pool hits and remote replay") {
    const auto tokenizer = make_glm_test_tokenizer();
    const GlmProcessorConfig config{};
    const auto ref   = preprocess_glm_image_bytes(decode_media_uri(kPng1x1), config);
    const auto bytes = decode_media_uri(kPng1x1).size();
    REQUIRE(bytes > 0U);

    GlmVisionItemStore store;
    GlmVisionPreprocessor processor(config, 16U, tokenizer, store, 0U, 0U, "glm5next.vis.unit.v1");

    const std::string single_wrap = "<|begin_of_image|><|image|><|end_of_image|>";
    std::vector<model::MediaInput> images(10U, model::MediaInput{"image", std::string(kPng1x1)});
    std::string rendered;
    for (std::size_t i = 0; i < images.size(); ++i) rendered += single_wrap;

    // ContextLengthExceeded and MediaBudgetExceeded enforcement.
    {
        const std::array two_media{model::MediaInput{"image", std::string(kPng1x1)},
                                   model::MediaInput{"image", "data:;base64,!"}};
        const std::string two_prompt = "aa" + single_wrap + single_wrap;
        model::MultimodalExpandInput req{two_prompt, two_media};
        media::VisionHostBudget budget(bytes);

        {
            media::VisionPreparation prep(budget, ref.feature_count + 3U, {});
            CHECK_THROWS_AS(static_cast<void>(processor.expand(req)), RequestError);
            try {
                (void)processor.expand(req);
            } catch (const RequestError& e) {
                CHECK(e.kind() == RequestErrorKind::ContextLengthExceeded);
            }
        }
        {
            media::VisionPreparation prep(budget, 0U, {});
            prep.lease->charge(1U);
            try {
                (void)processor.expand(req);
                FAIL("expected MediaBudgetExceeded");
            } catch (const RequestError& e) {
                CHECK(e.kind() == RequestErrorKind::MediaBudgetExceeded);
            }
        }
    }

    // max_unit enforcement.
    {
        GlmVisionItemStore tiny_store;
        GlmVisionPreprocessor tiny_proc(config, 16U, tokenizer, tiny_store, 0U,
                                        ref.feature_count - 1U, "glm5next.vis.unit.v1");
        const std::array one_media{model::MediaInput{"image", std::string(kPng1x1)}};
        model::MultimodalExpandInput one_req{single_wrap, one_media};
        try {
            (void)tiny_proc.expand(one_req);
            FAIL("expected max_vision_unit_tokens rejection");
        } catch (const RequestError& e) {
            CHECK(e.kind() == RequestErrorKind::MediaBudgetExceeded);
        }
    }

    // count_only vs full expand: 1D positions (mrope.valid == false) and zero M-RoPE budget charge.
    const std::size_t total_tokens = images.size() * (ref.feature_count + 2U); // begin + N*image + end
    media::VisionHostBudget shared(bytes);
    model::MultimodalExpandInput in{rendered, images};
    auto run_expand = [&](bool count_only) {
        media::VisionPreparation prep(shared, total_tokens, {}, count_only);
        in.count_only = count_only;
        return processor.expand(in);
    };

    const auto counted = run_expand(true);
    CHECK(counted.expanded_tokens.size() == total_tokens);
    CHECK_FALSE(counted.mrope.enabled);
    CHECK(counted.mrope.host_positions_handle == 0U);
    CHECK_FALSE(counted.host_guard);
    CHECK(store.size() == 0U);
    CHECK(shared.used_bytes() == 0U);

    auto first  = run_expand(false);
    auto second = run_expand(false);
    CHECK(first.expanded_tokens == counted.expanded_tokens);
    CHECK_FALSE(first.mrope.enabled);
    CHECK(first.mrope.host_positions_handle == 0U);
    CHECK(shared.used_bytes() == bytes); // Deduplicated snapshot, zero M-RoPE bytes
    REQUIRE(first.slices.size() == images.size());
    const auto slice = first.slices[0];
    CHECK_FALSE(processor.is_slice_ready(slice, 0U, slice.token_count));
    auto entry = store.find(slice.media_handle);
    REQUIRE(entry);

    std::weak_ptr<const PreparedVisionItem> staged;
    for (int replay = 0; replay < 2; ++replay) {
        processor.materialize_slices({&slice, 1}, [] { return false; });
        CHECK(processor.is_slice_ready(slice, 0U, slice.token_count));
        auto unit = entry->materialize_unit(0U);
        CHECK(unit->patches_bf16 == ref.patches_bf16);
        staged = unit;
        unit.reset();
        processor.release_slices({&slice, 1});
        CHECK(staged.expired());
    }
    entry.reset();
    first.host_guard.reset();
    CHECK(shared.used_bytes() == bytes);
    second.host_guard.reset();
    CHECK(shared.used_bytes() == 0U);
    CHECK(store.size() == 0U);

    // Remote replay through MediaTransferHub + MediaTransferClient + VisionOutputPool.
    using namespace std::chrono_literals;
    in.count_only      = false;
    in.export_media    = true;
    rendered += "aaaa";
    in.rendered_prompt = rendered;
    auto expanded      = processor.expand(in);
    REQUIRE(expanded.registration);
    CHECK(expanded.registration->mrope_handle == 0U);

    GlmVisionItemStore worker;
    std::array<std::byte, 256> backing{};
    models::vision::VisionOutputPool pool({2, 64, 1}, {backing.data(), backing.size()});
    GlmVisionPreprocessor remote(config, 16U, tokenizer, worker, 0U, 0U, "glm5next.vis.unit.v1",
                                 &pool);
    distributed::MediaTransferHub hub("127.0.0.1", 2U);
    distributed::MediaTransferClient client("127.0.0.1", hub.port(), 1U, remote, 0U, 3000U);
    hub.wait_connected(3s);

    auto prepare_first = [&] {
        auto ready  = std::make_shared<std::promise<std::string>>();
        auto future = ready->get_future();
        hub.prepare(1U, 7U, expanded.registration, {0U, slice.token_count + 2U, slice.token_count + 2U},
                    [ready](auto error) { ready->set_value(std::move(error)); });
        REQUIRE(future.wait_for(3s) == std::future_status::ready);
        REQUIRE(future.get().empty());
    };
    auto until = [](auto predicate) {
        const auto limit = std::chrono::steady_clock::now() + 3s;
        while (!predicate() && std::chrono::steady_clock::now() < limit) std::this_thread::yield();
        REQUIRE(predicate());
    };

    prepare_first();
    const auto handle = expanded.slices.front().media_handle;
    REQUIRE(worker.find(handle));
    CHECK(worker.find(handle)->ready(0U));
    CHECK_FALSE(store.find(handle)->ready(0U));
    CHECK_FALSE(worker.find(expanded.slices.back().media_handle)->ready(0U));
    CHECK(worker.find(handle)->materialize_unit(0U)->patches_bf16 == ref.patches_bf16);

    hub.release_decoded(1U, 7U);
    until([&] { return !worker.find(handle)->ready(0U); });
    CHECK(client.stats().referenced_blobs == 1U);

    // Resident VisionOutputPool fragment bypasses host decode on replay.
    REQUIRE(pool.store(expanded.slices.front().unit_key(), slice.token_count, slice.token_count,
                       [](auto, auto, auto) {}));
    prepare_first();
    CHECK_FALSE(worker.find(handle)->ready(0U));
    pool.reset_all();
    prepare_first();
    CHECK(worker.find(handle)->ready(0U));

    CHECK(hub.stats(1U).payload_bytes == bytes);
    CHECK(hub.stats(1U).registrations == 1U);
    hub.drop(1U, 7U);
    until([&] { return client.stats().requests == 0U; });
    CHECK(client.stats().referenced_blobs == 0U);
    CHECK(client.stats().cold_bytes == 0U);
    CHECK(worker.size() == 0U);

    // Reordered placeholders ([media 1, media 0]) + synthetic mixed [video(2), image] + negatives.
    {
        const std::array reordered_media{model::MediaInput{"image", std::string(kPng28x56)},
                                         model::MediaInput{"image", std::string(kPng56x28)}};
        const std::string reordered_prompt = "a" + single_wrap + "aa" + single_wrap + "a";
        const auto first_pad_begin         = 1U + std::string_view("<|begin_of_image|>").size();
        const auto second_pad_begin =
            1U + single_wrap.size() + 2U + std::string_view("<|begin_of_image|>").size();
        const auto pad_len = std::string_view("<|image|>").size();
        const std::array reordered_pads{
            MediaPlaceholder{first_pad_begin, first_pad_begin + pad_len, 1U, false},
            MediaPlaceholder{second_pad_begin, second_pad_begin + pad_len, 0U, false},
        };
        model::MultimodalExpandInput reordered_in{reordered_prompt, reordered_media};
        reordered_in.placeholders = reordered_pads;
        reordered_in.export_media = true;

        auto local_reordered = processor.expand(reordered_in);
        REQUIRE(local_reordered.registration);
        REQUIRE(local_reordered.registration->items.size() == 2U);
        REQUIRE(local_reordered.registration->slices.size() == 2U);
        CHECK(local_reordered.registration->slices[0].media_handle ==
              local_reordered.registration->items[1].media_handle);
        CHECK(local_reordered.registration->slices[1].media_handle ==
              local_reordered.registration->items[0].media_handle);
        CHECK(local_reordered.registration->slices[0].grid_h !=
              local_reordered.registration->slices[1].grid_h);

        auto remote_guard = remote.register_remote(*local_reordered.registration);
        REQUIRE(remote_guard);
        CHECK(worker.size() == 2U);
        remote_guard.reset();
        CHECK(worker.size() == 0U);

        // Synthetic reordered [video(2 temporal groups), image] where items = [image, video].
        model::VisionRegistration mixed = *local_reordered.registration;
        const auto img_h                = mixed.items[0].media_handle;
        const auto vid_h                = mixed.items[1].media_handle;
        media::decode::VideoInfo vinfo{};
        vinfo.width          = 112;
        vinfo.height         = 112;
        vinfo.total_frames   = 4;
        vinfo.sampled_frames = 4;
        vinfo.fps            = 2.0;
        vinfo.duration       = 2.0;
        vinfo.indices        = {0, 1, 2, 3};
        const auto [vgrid, _] = compute_glm_geometry(4, 112, 112, config.video);
        const auto gh         = static_cast<std::uint32_t>(vgrid.height);
        const auto gw         = static_cast<std::uint32_t>(vgrid.width);
        const auto unit_toks  = (gh / config.video.merge_size) * (gw / config.video.merge_size);
        mixed.items[1].video = std::make_shared<const model::RemoteMediaDescriptor::Video>(
            vinfo, std::vector<double>{0.0, 1.0});
        mixed.slices = {
            {vid_h, {}, 0U, 1U, unit_toks, 1U, gh, gw},
            {vid_h, {}, 1U, 1U + unit_toks + 3U, unit_toks, 1U, gh, gw},
            {img_h, {}, 0U, 1U + 2U * unit_toks + 6U, unit_toks, 1U, gw, gh},
        };
        mixed.seq_len    = 1U + 3U * unit_toks + 10U;
        auto mixed_guard = remote.register_remote(mixed);
        REQUIRE(mixed_guard);
        CHECK(worker.size() == 2U);
        mixed_guard.reset();
        CHECK(worker.size() == 0U);

        // Negative registration cases.
        {
            auto bad         = mixed;
            bad.mrope_handle = 42U;
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad                     = mixed;
            bad.items[0].options_hash.lo ^= 1ULL;
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad                  = mixed;
            bad.items[1].media_handle = bad.items[0].media_handle;
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.slices.erase(bad.slices.begin() + 1);
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            std::swap(bad.slices[0].temporal_index, bad.slices[1].temporal_index);
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.slices[1].grid_h += config.video.merge_size;
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        {
            auto bad = mixed;
            bad.slices.push_back({999999ULL, {}, 0U, mixed.seq_len - 1U, 1U, 1U, 2U, 2U});
            CHECK_THROWS_AS(static_cast<void>(remote.register_remote(bad)), std::invalid_argument);
        }
        CHECK(worker.size() == 0U);
    }
}
