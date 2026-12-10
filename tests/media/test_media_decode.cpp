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
