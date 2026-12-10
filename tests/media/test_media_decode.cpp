#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "ninfer/media/decode.h"
#include "ninfer/media/image_transform.h"

#include <jpeglib.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

std::vector<std::uint8_t> encode_test_jpeg(int w, int h, const std::vector<std::uint8_t>& rgb) {
    jpeg_compress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    unsigned char* mem = nullptr;
    unsigned long size = 0;
    jpeg_mem_dest(&cinfo, &mem, &size);
    cinfo.image_width      = static_cast<JDIMENSION>(w);
    cinfo.image_height     = static_cast<JDIMENSION>(h);
    cinfo.input_components = 3;
    cinfo.in_color_space   = JCS_RGB;
    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, 95, TRUE);
    jpeg_start_compress(&cinfo, TRUE);
    while (cinfo.next_scanline < cinfo.image_height) {
        auto* row = const_cast<JSAMPROW>(rgb.data() + static_cast<std::size_t>(cinfo.next_scanline) * w * 3);
        jpeg_write_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_compress(&cinfo);
    std::vector<std::uint8_t> out(mem, mem + size);
    jpeg_destroy_compress(&cinfo);
    std::free(mem);
    return out;
}

} // namespace

TEST_CASE("ninfer_media: JPEG decode, EOI repair, inspect, and bicubic resize") {
    constexpr int W = 64, H = 48;
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 3;
            rgb[idx + 0] = static_cast<std::uint8_t>((x * 4) & 255);
            rgb[idx + 1] = static_cast<std::uint8_t>((y * 5) & 255);
            rgb[idx + 2] = static_cast<std::uint8_t>(((x + y) * 2) & 255);
        }
    }
    const auto jpg = encode_test_jpeg(W, H, rgb);
    ninfer::media::decode::Policy policy{};

    const auto info = ninfer::media::decode::inspect_image(jpg, policy);
    CHECK(info.width == W);
    CHECK(info.height == H);

    auto decoded = ninfer::media::decode::decode_image(jpg, policy);
    CHECK(decoded.width == W);
    CHECK(decoded.height == H);
    CHECK(decoded.rgb.size() == rgb.size());
    double mad = 0.0;
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        mad += std::abs(static_cast<int>(decoded.rgb[i]) - static_cast<int>(rgb[i]));
    }
    CHECK(mad / static_cast<double>(rgb.size()) < 4.0);

    // Truncate EOI marker (0xFF 0xD9) and verify repair_jpeg_eoi succeeds
    auto truncated = jpg;
    REQUIRE(truncated.size() > 4);
    truncated.resize(truncated.size() - 2);
    ninfer::media::decode::ImageDecodeOptions rep_opts{};
    rep_opts.repair_jpeg_eoi = true;
    auto repaired = ninfer::media::decode::decode_image(truncated, policy, rep_opts);
    CHECK(repaired.width == W);
    CHECK(repaired.height == H);

    // Antialiased Keys bicubic resize
    ninfer::media::resize_bicubic(decoded, 32, 32);
    CHECK(decoded.width == 32);
    CHECK(decoded.height == 32);
    CHECK(decoded.rgb.size() == 32U * 32U * 3U);

    // Budget enforcement check
    ninfer::media::decode::Policy tiny_policy{};
    tiny_policy.max_decoded_pixels = 16;
    CHECK_THROWS_AS((void)ninfer::media::decode::decode_image(jpg, tiny_policy),
                    ninfer::media::decode::Error);
}

#include <png.h>
#include <chrono>

namespace {

std::vector<std::uint8_t> encode_test_png(int w, int h, int color_type, int bit_depth,
                                          int interlace_type,
                                          const std::vector<std::uint8_t>& raw,
                                          std::size_t row_bytes) {
    std::vector<std::uint8_t> out;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    REQUIRE(png != nullptr);
    png_infop info = png_create_info_struct(png);
    REQUIRE(info != nullptr);
    auto write_cb = [](png_structp p, png_bytep data, png_size_t len) {
        auto* vec = static_cast<std::vector<std::uint8_t>*>(png_get_io_ptr(p));
        vec->insert(vec->end(), data, data + len);
    };
    png_set_write_fn(png, &out, write_cb, nullptr);
    png_set_IHDR(png, info, static_cast<png_uint_32>(w), static_cast<png_uint_32>(h),
                 bit_depth, color_type, interlace_type,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    std::vector<png_bytep> rows(static_cast<std::size_t>(h));
    for (int y = 0; y < h; ++y) {
        rows[static_cast<std::size_t>(y)] =
            const_cast<png_bytep>(raw.data() + static_cast<std::size_t>(y) * row_bytes);
    }
    png_write_image(png, rows.data());
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    return out;
}

} // namespace

TEST_CASE("ninfer_media: libpng fast decode (RGB, RGBA alpha modes, grayscale, interlaced, 16-bit, errors)") {
    using namespace ninfer::media::decode;
    Policy policy{};

    // 1. RGB8 exact bit-for-bit lossless roundtrip
    {
        constexpr int W = 32, H = 24;
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(W) * H * 3U);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const std::size_t i = (static_cast<std::size_t>(y) * W + x) * 3U;
                rgb[i + 0] = static_cast<std::uint8_t>((x * 7) & 255);
                rgb[i + 1] = static_cast<std::uint8_t>((y * 11) & 255);
                rgb[i + 2] = static_cast<std::uint8_t>(((x + y) * 3) & 255);
            }
        }
        const auto png = encode_test_png(W, H, PNG_COLOR_TYPE_RGB, 8, PNG_INTERLACE_NONE, rgb, W * 3U);
        const auto info = inspect_image(png, policy);
        CHECK(info.width == W);
        CHECK(info.height == H);
        const auto img = decode_image(png, policy);
        CHECK(img.width == W);
        CHECK(img.height == H);
        CHECK(img.rgb == rgb);
    }

    // 2. RGBA8 with Drop, White, Checkerboard8x8 + Adam7 interlaced
    for (int interlace : {PNG_INTERLACE_NONE, PNG_INTERLACE_ADAM7}) {
        constexpr int W = 16, H = 16;
        std::vector<std::uint8_t> rgba(static_cast<std::size_t>(W) * H * 4U);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const std::size_t i = (static_cast<std::size_t>(y) * W + x) * 4U;
                rgba[i + 0] = 100;
                rgba[i + 1] = 20;
                rgba[i + 2] = 200;
                rgba[i + 3] = 128; // ~50% alpha
            }
        }
        const auto png = encode_test_png(W, H, PNG_COLOR_TYPE_RGBA, 8, interlace, rgba, W * 4U);

        ImageDecodeOptions opt_drop{};
        opt_drop.alpha = AlphaComposite::Drop;
        const auto drop = decode_image(png, policy, opt_drop);
        CHECK(drop.rgb[0] == 100);
        CHECK(drop.rgb[1] == 20);
        CHECK(drop.rgb[2] == 200);

        ImageDecodeOptions opt_white{};
        opt_white.alpha = AlphaComposite::White;
        const auto white = decode_image(png, policy, opt_white);
        CHECK(white.rgb[0] == static_cast<std::uint8_t>(((255 - 128) * 255 + 128 * 100 + 127) / 255));
        CHECK(white.rgb[1] == static_cast<std::uint8_t>(((255 - 128) * 255 + 128 * 20 + 127) / 255));

        ImageDecodeOptions opt_cb{};
        opt_cb.alpha = AlphaComposite::Checkerboard8x8;
        const auto cb = decode_image(png, policy, opt_cb);
        // (0,0) -> bg=204; (8,0) -> bg=153
        CHECK(cb.rgb[0] == static_cast<std::uint8_t>(((255 - 128) * 204 + 128 * 100 + 127) / 255));
        CHECK(cb.rgb[8 * 3] == static_cast<std::uint8_t>(((255 - 128) * 153 + 128 * 100 + 127) / 255));
    }

    // 3. Grayscale 8-bit & 16-bit RGB strip
    {
        constexpr int W = 8, H = 8;
        std::vector<std::uint8_t> gray(W * H, 77);
        const auto png_g = encode_test_png(W, H, PNG_COLOR_TYPE_GRAY, 8, PNG_INTERLACE_NONE, gray, W);
        const auto img_g = decode_image(png_g, policy);
        REQUIRE(img_g.rgb.size() == W * H * 3U);
        CHECK(img_g.rgb[0] == 77);
        CHECK(img_g.rgb[1] == 77);
        CHECK(img_g.rgb[2] == 77);

        // 16-bit big-endian RGB (high byte 0xAB -> stripped to ~0xAB)
        std::vector<std::uint8_t> rgb16(W * H * 6U, 0);
        for (std::size_t i = 0; i < W * H * 3U; ++i) {
            rgb16[2 * i]     = 0xAB;
            rgb16[2 * i + 1] = 0x00;
        }
        const auto png16 = encode_test_png(W, H, PNG_COLOR_TYPE_RGB, 16, PNG_INTERLACE_NONE, rgb16, W * 6U);
        const auto img16 = decode_image(png16, policy);
        REQUIRE(img16.rgb.size() == W * H * 3U);
        CHECK(img16.rgb[0] == 0xAB);
    }

    // 4. BudgetExceeded (pixel bomb) and truncated PNG InvalidInput
    {
        std::vector<std::uint8_t> rgb(64 * 64 * 3U, 42);
        const auto png = encode_test_png(64, 64, PNG_COLOR_TYPE_RGB, 8, PNG_INTERLACE_NONE, rgb, 64 * 3U);
        Policy tiny{};
        tiny.max_decoded_pixels = 100;
        try {
            (void)inspect_image(png, tiny);
            FAIL("expected BudgetExceeded");
        } catch (const Error& e) {
            CHECK(e.kind() == ErrorKind::BudgetExceeded);
        }
        auto trunc = png;
        trunc.resize(trunc.size() / 2);
        try {
            (void)decode_image(trunc, policy);
            FAIL("expected InvalidInput");
        } catch (const Error& e) {
            CHECK(e.kind() == ErrorKind::InvalidInput);
        }
    }

    // 5. 1024x1024 PNG decode smoke/latency verification
    {
        constexpr int W = 1024, H = 1024;
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(W) * H * 3U, 99);
        const auto png = encode_test_png(W, H, PNG_COLOR_TYPE_RGB, 8, PNG_INTERLACE_NONE, rgb, W * 3U);
        const auto t0  = std::chrono::steady_clock::now();
        const auto img = decode_image(png, policy);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        CHECK(img.width == W);
        CHECK(img.height == H);
        CHECK(img.rgb[0] == 99);
        MESSAGE("1024x1024 libpng decode time: " << ms << " ms");
    }
}
