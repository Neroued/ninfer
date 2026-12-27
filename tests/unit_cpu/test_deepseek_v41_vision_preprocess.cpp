#include "doctest.h"

#include "deepseek_v41/vision/media_cache.h"
#include "ninfer/artifact/schema.h"
#include "ninfer/error.h"

#include <jpeglib.h>
#include <png.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::deepseek_v41::vision;

namespace {

const std::string placeholder = "<｜deepseek_image｜>";
// Grayscale 1x1 (10 and 240), and 1x2 (100).
const model::MediaInput dark{
    "image",
    "data:image/"
    "png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGPgAgAADAALZzornAAAAABJRU5ErkJggg=="};
const model::MediaInput light{
    "image",
    "data:image/"
    "png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4AAAA8gDxnPEd5gAAAABJRU5ErkJggg=="};
const model::MediaInput tall{
    "image",
    "data:image/"
    "png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAACCAAAAAC86un7AAAADElEQVR4nGNIYWIAAAE0AGesDU/"
    "BAAAAAElFTkSuQmCC"};

auto tokenizer() {
    static const auto tok = std::make_shared<text::Tokenizer>(text::TokenizerResources{
        R"({"model":{"type":"BPE","vocab":{"a":0,"b":1,"<":2,">":3,"ï":4,"½":5,"ľ":6,
         "d":7,"e":8,"p":9,"s":10,"k":11,"_":12,"i":13,"m":14,"g":15,"ab":16},
         "merges":["a b"]},"decoder":{"type":"ByteLevel"},
         "pre_tokenizer":{"type":"Sequence","pretokenizers":[
          {"type":"Split","pattern":{"Regex":"a"},"behavior":"Isolated"},
          {"type":"Split","pattern":{"Regex":"b"},"behavior":"Isolated"},
          {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
         "added_tokens":[{"id":129264,"content":"<｜deepseek_image｜>","special":false,
            "single_word":false,"normalized":false,"lstrip":false,"rstrip":false}]})",
        "{}"});
    return tok;
}

std::vector<std::uint8_t> gradient_png() {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width   = 45;
    image.height  = 31;
    image.format  = PNG_FORMAT_RGBA;
    std::vector<std::uint8_t> rgba;
    for (int y = 0; y < 31; ++y) {
        for (int x = 0; x < 45; ++x) {
            for (int c = 0; c < 3; ++c) {
                rgba.push_back(
                    static_cast<std::uint8_t>(x * (7 + c) + y * (11 + c) + x * y % 23 + c * 101));
            }
            rgba.push_back(0); // convert("RGB") discards alpha, even for transparent pixels.
        }
    }
    png_alloc_size_t size = 0;
    REQUIRE(png_image_write_to_memory(&image, nullptr, &size, 0, rgba.data(), 0, nullptr));
    std::vector<std::uint8_t> bytes(size);
    REQUIRE(png_image_write_to_memory(&image, bytes.data(), &size, 0, rgba.data(), 0, nullptr));
    bytes.resize(size);
    png_image_free(&image);
    return bytes;
}

std::vector<std::uint8_t> quadrant_jpeg(std::uint8_t orientation) {
    jpeg_compress_struct enc{};
    jpeg_error_mgr errors{};
    enc.err = jpeg_std_error(&errors);
    jpeg_create_compress(&enc);
    unsigned char* mem = nullptr;
    unsigned long size = 0;
    jpeg_mem_dest(&enc, &mem, &size);
    enc.image_width      = 56;
    enc.image_height     = 28;
    enc.input_components = 1;
    enc.in_color_space   = JCS_GRAYSCALE;
    jpeg_set_defaults(&enc);
    jpeg_set_quality(&enc, 100, TRUE);
    jpeg_start_compress(&enc, TRUE);
    const std::uint8_t exif[] = {'E', 'x', 'i', 'f',         0, 0, 'M', 'M', 0, 42, 0,
                                 0,   0,   8,   0,           1, 1, 18,  0,   3, 0,  0,
                                 0,   1,   0,   orientation, 0, 0, 0,   0,   0, 0};
    jpeg_write_marker(&enc, JPEG_APP0 + 1, exif, sizeof(exif));
    while (enc.next_scanline < enc.image_height) {
        std::uint8_t pixels[56];
        const bool top = enc.next_scanline < 14;
        std::fill_n(pixels, 28, top ? 10 : 135);
        std::fill_n(pixels + 28, 28, top ? 70 : 220);
        auto* row = pixels;
        jpeg_write_scanlines(&enc, &row, 1);
    }
    jpeg_finish_compress(&enc);
    std::vector<std::uint8_t> bytes(mem, mem + size);
    jpeg_destroy_compress(&enc);
    std::free(mem);
    return bytes;
}

void check_pixel(std::uint16_t value, int expected_byte) {
    const float actual    = std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
    const double expected = (2.0 * expected_byte - 255.0) / 255.0;
    CHECK(std::abs(actual - expected) <= std::abs(expected) / 256.0);
}

} // namespace

TEST_CASE("vision config relaxed bounds and official image grid plans include separator costs") {
    const auto doc = json::Doc::parse(R"({"patch_size":14,"downsample_ratio":3,
        "max_image_tokens":1024,"min_pixels":295936,"max_wh_ratio":null})");
    auto cfg       = parse_processor_config(doc.root(), 129264);
    CHECK(hash_vision_options(cfg) == hash_vision_options({}));

    // Relaxed contract: custom image_token_id, patch_size, downsample_ratio, and max_image_tokens >= 4
    // (including values > 1024 or synthetic small configs) are accepted and hashed distinctly.
    const auto custom_doc = json::Doc::parse(R"({"patch_size":16,"downsample_ratio":2,
        "max_image_tokens":2048,"min_pixels":1024,"max_wh_ratio":null})");
    const auto custom_cfg = parse_processor_config(custom_doc.root(), 42);
    CHECK(custom_cfg.image_token_id == 42);
    CHECK(custom_cfg.patch_size == 16);
    CHECK(custom_cfg.downsample_ratio == 2);
    CHECK(custom_cfg.max_image_tokens == 2048);
    CHECK(custom_cfg.features_per_patch() == 3 * 16 * 16);
    CHECK(hash_vision_options(custom_cfg) != hash_vision_options(cfg));

    // Also accepts vision_max_n_token alias when max_image_tokens is absent.
    const auto alias_doc = json::Doc::parse(R"({"patch_size":14,"downsample_ratio":3,
        "vision_max_n_token":512,"min_pixels":196})");
    const auto alias_cfg = parse_processor_config(alias_doc.root(), 129264);
    CHECK(alias_cfg.max_image_tokens == 512);

    // Invalid bounds are still rejected.
    CHECK_THROWS_AS((void)parse_processor_config(doc.root(), -1), artifact::ArtifactError);
    for (
        const auto invalid :
        {R"({"patch_size":0,"downsample_ratio":3,"max_image_tokens":16,"min_pixels":1})",
         R"({"patch_size":14,"downsample_ratio":0,"max_image_tokens":16,"min_pixels":1})",
         R"({"patch_size":14,"downsample_ratio":3,"max_image_tokens":3,"min_pixels":1})",
         R"({"patch_size":14,"downsample_ratio":3,"max_image_tokens":1024,"min_pixels":0})",
         R"({"patch_size":14,"downsample_ratio":3,"max_image_tokens":1024,"min_pixels":1,"max_wh_ratio":0})"}) {
        CHECK_THROWS_AS((void)parse_processor_config(json::Doc::parse(invalid).root(), 129264),
                        artifact::ArtifactError);
    }

    // (source width, height) -> (LLM h, w, padded height, width, span size),
    // from inference/image_processor.py, including both one-cell fallbacks.
    struct Case {
        int width, height;
        std::uint32_t h, w;
        int padded_h, padded_w;
        std::uint32_t tokens;
    };

    constexpr Case cases[] = {
        {450, 308, 11, 16, 462, 658, 189},     {1024, 701, 17, 25, 714, 1036, 444},
        {4096, 64, 2, 104, 70, 4354, 212},     {64, 4096, 104, 2, 4354, 70, 314},
        {16, 16, 13, 13, 546, 546, 184},       {4000, 3000, 27, 36, 1134, 1512, 1001},
        {1024, 1024, 25, 25, 1036, 1036, 652}, {1344, 1344, 31, 31, 1302, 1302, 994},
        {2121, 1076, 22, 44, 924, 1820, 992},  {65000, 40, 1, 1021, 42, 42882, 1024},
        {40, 65000, 511, 1, 21462, 42, 1024}};
    for (const auto& c : cases) {
        CAPTURE(c.width);
        CAPTURE(c.height);
        const auto grid = plan_image_grid(c.width, c.height, cfg);
        CHECK(grid.grid_h() == c.h);
        CHECK(grid.grid_w() == c.w);
        CHECK(grid.height() == c.padded_h);
        CHECK(grid.width() == c.padded_w);
        CHECK(grid.token_count() == c.tokens);
        CHECK(grid.vit_h * grid.vit_w <= 9216);
    }
    CHECK_THROWS_AS((void)plan_image_grid(0, 1, cfg), std::invalid_argument);
    cfg.max_wh_ratio = 4;
    CHECK(plan_image_grid(4096, 64, cfg) == ImageGrid{20, 78});

    // Verify custom patch_size / downsample_ratio propagates into planned ImageGrid geometry.
    const auto custom_grid = plan_image_grid(64, 32, custom_cfg);
    CHECK(custom_grid.patch_size == 16);
    CHECK(custom_grid.downsample_ratio == 2);
    CHECK(custom_grid.height() == custom_grid.vit_h * 16);
    CHECK(custom_grid.width() == custom_grid.vit_w * 16);
    CHECK(custom_grid.token_count() <= static_cast<std::uint32_t>(custom_cfg.max_image_tokens));
}

TEST_CASE("Pillow RGB bicubic, centered gray pad and row-major CHW BF16 patches") {
    const auto png = gradient_png();
    ProcessorConfig cfg;
    cfg.min_pixels  = 1;
    const auto item = preprocess_image_bytes(png, cfg);
    REQUIRE(item.grid == ImageGrid{3, 4});
    REQUIRE(item.patches_bf16.size() == 12 * 588);

    // Pillow ImageOps.pad(..., (56,42), color=(127,)*3) yields 56x39 at y=2.
    // Samples straddle patch edges, both pad edges and fixed-point rounding ties.
    struct Sample {
        int patch, offset;
        int rgb[3];
    };

    constexpr Sample samples[] = {
        {0, 0, {127, 127, 127}},  {2, 14, {127, 127, 127}},  {0, 28, {0, 100, 201}},
        {0, 41, {71, 183, 38}},   {1, 28, {77, 189, 45}},    {0, 45, {25, 129, 238}},
        {1, 103, {164, 27, 148}}, {2, 194, {72, 213, 99}},   {4, 0, {103, 213, 68}},
        {7, 114, {171, 68, 220}}, {10, 75, {204, 100, 212}}, {11, 181, {136, 55, 230}},
        {8, 182, {127, 127, 127}}};
    for (const auto& s : samples) {
        CAPTURE(s.patch);
        CAPTURE(s.offset);
        for (int c = 0; c < 3; ++c) {
            check_pixel(item.patches_bf16[s.patch * 588 + c * 196 + s.offset], s.rgb[c]);
        }
    }
    cfg.max_wh_ratio     = 1;
    const auto stretched = preprocess_image_bytes(png, cfg);
    CHECK(stretched.grid == ImageGrid{3, 3});
    check_pixel(stretched.patches_bf16.front(), 0);
}

TEST_CASE("JPEG EXIF 1 through 8 preserve stored pixels by default and rotate on request") {
    // Grayscale at the top-left and top-right after Pillow exif_transpose.
    constexpr int corners[][2] = {{10, 70},  {70, 10},  {220, 135}, {135, 220},
                                  {10, 135}, {135, 10}, {220, 70},  {70, 220}};
    for (std::uint8_t tag = 1; tag <= 8; ++tag) {
        const auto jpeg = quadrant_jpeg(tag);
        ProcessorConfig cfg;
        cfg.min_pixels = 1;
        for (const bool rotate : {false, true}) {
            CAPTURE(tag);
            CAPTURE(rotate);
            cfg.apply_exif_orientation = rotate;
            const auto item            = preprocess_image_bytes(jpeg, cfg);
            REQUIRE(item.grid == inspect_image_meta(jpeg, cfg));
            const auto expected = rotate && tag >= 5 ? ImageGrid{4, 2} : ImageGrid{2, 4};
            REQUIRE(item.grid == expected);
            const auto& top = corners[rotate ? tag - 1 : 0];
            check_pixel(item.patches_bf16.front(), top[0]);
            check_pixel(item.patches_bf16[(expected.vit_w - 1) * 588 + 13], top[1]);
        }
    }
}

TEST_CASE("absolute positions expose all four masked roles and row-major feature indices") {
    const model::MultimodalSliceRef slice{
        .token_position = 9, .token_count = 10, .grid_t = 1, .grid_h = 2, .grid_w = 3};
    constexpr std::array types{-1, 0, 1, 1, 1, 2, 1, 1, 1, 2, 3, -1};
    unsigned feature = 0;
    for (std::size_t i = 0; i < types.size(); ++i) {
        const auto t = image_token_at(slice, 8 + static_cast<std::uint32_t>(i));
        CHECK(static_cast<int>(t.token_type) == types[i]);
        CHECK(t.image_mask == (types[i] >= 0));
        if (types[i] == 1) {
            CHECK(t.feature_index == feature);
            ++feature;
        }
    }
    // Raw layout math is independent of whether the default planner admits this size.
    const model::MultimodalSliceRef square{
        .token_count = 1058, .grid_t = 1, .grid_h = 32, .grid_w = 32};
    CHECK(num_image_tokens(32, 32) == 1058);
    CHECK(image_token_at(square, 1055).feature_index == 1023);
    CHECK(image_token_at(square, 1056).token_type == TokenType::ImageNewLine);
    CHECK(image_token_at(square, 1057).token_type == TokenType::ImageEnd);
}

TEST_CASE(
    "reordered image pads preserve literals, segmentation and semantic boundaries on replay") {
    VisionItemStore local;
    VisionPreprocessor processor({}, 16, tokenizer(), local, 0, 1024);
    const std::string prompt = placeholder + "ab" + placeholder + "b" + placeholder + "a";
    const auto n             = placeholder.size();
    const auto first = n + 2, second = first + n + 1;
    const std::array media{dark, tall};
    const std::array pads{MediaPlaceholder{second, second + n, 0}, MediaPlaceholder{0, n, 0},
                          MediaPlaceholder{first, first + n, 1}};
    // Even partial overlap prevents the first copy from becoming an added token.
    const std::array literals{text::ByteSpan{1, n - 1}};
    const std::array cuts{n + 1}; // Split the "ab" merge.
    const std::array markers{prompt.size(), n, first, first + n, second, second + n, n + 1};
    model::MultimodalExpandInput req{.rendered_prompt          = prompt,
                                     .media                    = media,
                                     .literal_spans            = literals,
                                     .placeholders             = pads,
                                     .semantic_byte_boundaries = markers,
                                     .segment_boundaries       = cuts,
                                     .export_media             = true};
    auto result = processor.expand(req);
    REQUIRE(result.registration);
    REQUIRE(result.slices.size() == 2);
    CHECK_FALSE(result.mrope.enabled);
    const auto& reg = *result.registration;
    REQUIRE(reg.items.size() == 2);
    CHECK(reg.slices == result.slices);
    CHECK(reg.seq_len == result.expanded_tokens.size());
    const auto& a = result.slices[0];
    const auto& b = result.slices[1];
    CHECK(a.media_handle == reg.items[1].media_handle);
    CHECK(b.media_handle == reg.items[0].media_handle);
    CHECK(a.grid_h == 19);
    CHECK(a.grid_w == 10);
    CHECK(a.token_count == 211);
    CHECK(b.grid_h == 13);
    CHECK(b.grid_w == 13);
    CHECK(b.token_count == 184);
    const auto lit   = tokenizer()->encode(placeholder, {.parse_added_tokens = false});
    const auto start = static_cast<std::uint32_t>(lit.size());
    CHECK(a.token_position == start + 2);
    CHECK(b.token_position == start + 214);
    auto expected = lit;
    expected.insert(expected.end(), {0, 1});
    expected.insert(expected.end(), 211, 129264);
    expected.push_back(1);
    expected.insert(expected.end(), 184, 129264);
    expected.push_back(0);
    CHECK(result.expanded_tokens == expected);
    CHECK(result.semantic_token_boundaries ==
          std::vector<std::uint32_t>{start + 399, start, start + 2, start + 213, start + 214,
                                     start + 398, start + 1});
    req.count_only   = true;
    const auto count = processor.expand(req);
    CHECK(count.expanded_tokens == expected);
    CHECK(count.mm_tags == result.mm_tags);
    CHECK(count.semantic_token_boundaries == result.semantic_token_boundaries);
    CHECK_FALSE(count.registration);
    CHECK_FALSE(count.host_guard);
    CHECK(local.size() == 2);

    VisionItemStore worker;
    VisionPreprocessor remote({}, 16, tokenizer(), worker, 0, 1024);
    auto guard = remote.register_remote(reg);
    REQUIRE(worker.size() == 2);
    CHECK_THROWS_AS((void)remote.register_remote(reg), std::invalid_argument);
    remote.materialize_slices(reg.slices, {});
    const auto replay = worker.materialize(a.media_handle);
    CHECK(replay->patches_bf16 == local.materialize(a.media_handle)->patches_bf16);
    // 385 content columns on a 392-wide canvas place four gray columns on the left.
    check_pixel(replay->patches_bf16[3], 127);
    check_pixel(replay->patches_bf16[4], 100);
    check_pixel(worker.materialize(b.media_handle)->patches_bf16.front(), 10);
    guard.reset();
    CHECK(worker.size() == 0);
    CHECK_THROWS_AS((void)worker.materialize(a.media_handle), std::runtime_error);
    CHECK_FALSE(replay->patches_bf16.empty());

    for (auto corrupt : std::array<void (*)(model::VisionRegistration&), 6>{
             [](auto& r) { r.items[0].options_hash.lo ^= 1; },
             [](auto& r) { r.items[0].snapshot = r.items[1].snapshot; },
             [](auto& r) { r.slices[0].grid_h++; },
             [](auto& r) { r.slices[1].media_handle = r.slices[0].media_handle; },
             [](auto& r) { r.slices[1].token_position = 0; },
             [](auto& r) { r.slices.pop_back(); }}) {
        auto bad = reg;
        corrupt(bad);
        CHECK_THROWS_AS((void)remote.register_remote(bad), std::invalid_argument);
        CHECK(worker.size() == 0);
    }

    req.placeholders = {};
    const std::array ordered{tall, dark};
    req.media = ordered;
    CHECK(processor.expand(req).expanded_tokens == expected);
    req.literal_spans = {};
    CHECK_THROWS_AS((void)processor.expand(req), std::invalid_argument);
    req.rendered_prompt          = placeholder;
    req.semantic_byte_boundaries = {};
    req.segment_boundaries       = {};
    const std::array video{model::MediaInput{"video", "unused"}};
    req.media = video;
    CHECK_THROWS_AS((void)processor.expand(req), std::invalid_argument);
}

TEST_CASE("content and processor options affect prefix keys starting at the first image block") {
    const auto prompt = std::string(17, 'a') + placeholder;
    auto expand       = [&](model::MediaInput image, ProcessorConfig cfg = {}) {
        image.content_hash = {1, 2}; // A URI-derived hint cannot identify the actual bytes.
        VisionPreprocessor processor(cfg, 16, tokenizer(), {}, 0, 0);
        return processor.expand(
            {.rendered_prompt = prompt, .media = {&image, 1}, .count_only = true});
    };
    auto prefix = [](const model::MultimodalExpandResult& r) {
        return context::compute_prefix_keys(1, {}, 16, r.expanded_tokens, r.mm_tags);
    };
    const auto a    = expand(dark);
    const auto keys = prefix(a);
    REQUIRE(a.mm_tags.size() == 1);
    CHECK(a.mm_tags[0].block_index == 1);
    REQUIRE(keys.size() > 2);
    CHECK(keys == prefix(expand(dark)));
    ProcessorConfig changed;
    changed.apply_exif_orientation = true;
    for (const auto& b : {expand(light), expand(dark, changed)}) {
        CHECK(a.expanded_tokens == b.expanded_tokens);
        CHECK(a.slices.front().unit_key() != b.slices.front().unit_key());
        const auto other = prefix(b);
        REQUIRE(other.size() == keys.size());
        CHECK(other.front() == keys.front());
        for (std::size_t i = 1; i < keys.size(); ++i) CHECK(other[i] != keys[i]);
    }
}

TEST_CASE(
    "image admission, host leases, cancellation, bounded reuse and partial output residency") {
    const auto size = media::acquire_media(dark.uri).size();
    media::VisionHostBudget budget(size);
    const std::array inputs{dark, dark};
    const auto prompt = placeholder + placeholder;
    model::MultimodalExpandInput req{
        .rendered_prompt = prompt, .media = inputs, .export_media = true};
    VisionItemStore store;
    std::array<std::byte, 256> backing{};
    models::vision::VisionOutputPool pool({2, 64, 1}, {backing.data(), backing.size()});
    VisionPreprocessor processor({}, 16, tokenizer(), store, 2U << 20, 184, &pool);
    const auto expand = [&](std::size_t limit, bool count) {
        media::VisionPreparation prep(budget, limit, {}, count);
        req.count_only = count;
        return processor.expand(req);
    };

    CHECK_THROWS_AS((void)expand(367, false), RequestError);
    CHECK(budget.used_bytes() == 0);
    CHECK(expand(368, true).expanded_tokens.size() == 368);
    CHECK(store.size() == 0);
    CHECK(budget.used_bytes() == 0);
    VisionPreprocessor tiny({}, 16, tokenizer(), {}, 0, 183);
    CHECK_THROWS_AS((void)tiny.expand(req), RequestError);
    auto first  = expand(368, false);
    auto second = expand(368, false);
    REQUIRE(first.registration);
    REQUIRE(second.registration);
    CHECK(budget.used_bytes() == size);
    CHECK(first.registration->items.front().snapshot == second.registration->items.back().snapshot);
    REQUIRE(first.slices.size() == 2);
    const auto slice = first.slices.front();
    const auto other = first.slices.back();
    CHECK(slice.unit_key() == other.unit_key());
    CHECK(slice.media_handle != other.media_handle);
    CHECK_FALSE(processor.is_slice_ready(slice, 0, 1));
    int checkpoints = 0;
    processor.materialize_slices(first.slices, [&] { return ++checkpoints > 2; });
    CHECK_FALSE(processor.is_slice_ready(slice, 0, 1));
    auto future =
        std::async(std::launch::async, [&] { return store.materialize(slice.media_handle); });
    auto unit = store.materialize(other.media_handle);
    CHECK(future.get() == unit);
    CHECK(processor.is_slice_ready(slice, 0, 184));
    processor.release_slices(first.slices);
    CHECK_FALSE(processor.is_slice_ready(slice, 0, 1));
    REQUIRE(pool.store(slice.unit_key(), 184, 128, [](auto, auto, auto) {}));
    CHECK(processor.is_slice_ready(slice, 128, 56));
    CHECK_FALSE(processor.is_slice_ready(slice, 127, 57));
    pool.reset_all();
    processor.materialize_slices(first.slices, {});
    CHECK(store.materialize(slice.media_handle) == unit);
    first.host_guard.reset();
    CHECK(budget.used_bytes() == size);
    second.host_guard.reset();
    CHECK(budget.used_bytes() == 0);
    CHECK(store.size() == 0);

    // A 2 MiB cache holds one 546 x 546 RGB BF16 image. After the next
    // image evicts it, only the encoder's borrowed unit should keep it alive.
    std::weak_ptr<const PreparedVisionItem> previous = unit;
    auto replacement = processor.expand({.rendered_prompt = placeholder, .media = {&light, 1}});
    processor.materialize_slices(replacement.slices, {});
    check_pixel(unit->patches_bf16.front(), 10);
    unit.reset();
    CHECK(previous.expired());
    replacement.host_guard.reset();

    media::VisionHostBudget small(size - 1);
    media::VisionPreparation prep(small, 0, {});
    CHECK_THROWS_AS((void)processor.expand(req), RequestError);
    CHECK(store.size() == 0);
}
