#include "deepseek_v41/vision/preprocessor.h"

#include "ninfer/media/image_transform.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::deepseek_v41::vision {
namespace {

// Solve h * (w + 1) + 2 <= budget with h = w * ratio. Floor the cell bounds
// before fitting the source aspect ratio, then floor to *patches*, not cells.
ImageGrid solve_resize_ratio(int height, int width, int budget, int patch, int merge) {
    const double ratio = static_cast<double>(height) / width;
    const double max_w = std::sqrt((budget - 2) / ratio + 0.25) - 0.5;
    const double max_h = max_w * ratio;
    if (max_w < 1.0) {
        return {std::max(1, (budget - 2) / 2 * merge), merge, patch, merge};
    }
    if (max_h < 1.0) {
        return {merge, std::max(1, (budget - 3) * merge), patch, merge};
    }
    const double beta = std::min(std::floor(max_w) * (patch * merge) / width,
                                 std::floor(max_h) * (patch * merge) / height);
    return {std::max(1, static_cast<int>(height * beta / patch)),
            std::max(1, static_cast<int>(width * beta / patch)), patch, merge};
}

media::decode::ImageDecodeOptions decode_options(const ProcessorConfig& config) {
    return {.alpha                  = media::decode::AlphaComposite::Drop,
            .apply_exif_orientation = config.apply_exif_orientation};
}

constexpr auto normalized_bf16 = [] {
    std::array<std::uint16_t, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        const float x   = (static_cast<float>(i) / 255.0F - 0.5F) / 0.5F;
        const auto bits = std::bit_cast<std::uint32_t>(x);
        table[i] = static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
    }
    return table;
}();

void resize_content(media::decode::Image& image, ImageGrid grid, const ProcessorConfig& config,
                    const media::decode::Policy& policy) {
    int width = grid.width(), height = grid.height();
    // At the ratio limit the reference stretches directly. Otherwise ImageOps.pad
    // uses contain() and rounds the shorter dimension and center offset to even.
    if (!config.max_wh_ratio || image.width < std::int64_t{image.height} * *config.max_wh_ratio) {
        const double src = static_cast<double>(image.width) / image.height;
        const double dst = static_cast<double>(width) / height;
        if (src > dst) {
            height = static_cast<int>(
                std::nearbyint(static_cast<double>(image.height) / image.width * width));
        } else if (src < dst) {
            width = static_cast<int>(std::nearbyint(src * height));
        }
    }
    if (width == 0 || height == 0) {
        throw media::decode::Error(media::decode::ErrorKind::InvalidInput,
                                   "image aspect ratio gives an empty resized dimension");
    }
    media::resize_bicubic_pillow(image, height, width, policy.checkpoint);
}

} // namespace

ImageGrid plan_image_grid(int width, int height, const ProcessorConfig& config) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("invalid image dimensions");
    if (config.patch_size <= 0 || config.downsample_ratio <= 0 || config.max_image_tokens < 4) {
        throw std::invalid_argument("invalid vision processor geometry");
    }
    const int patch = config.patch_size;
    const int merge = config.downsample_ratio;
    if (config.max_wh_ratio) {
        width = static_cast<int>(
            std::min<std::int64_t>(width, std::int64_t{height} * *config.max_wh_ratio));
    }
    const auto area = std::int64_t{width} * height;
    if (area < config.min_pixels) {
        const auto ratio = std::pow(static_cast<double>(config.min_pixels) / area, 0.5);
        width            = std::max(1, static_cast<int>(width * ratio));
        height           = std::max(1, static_cast<int>(height * ratio));
    }
    ImageGrid grid{1 + (height - 1) / patch, 1 + (width - 1) / patch, patch, merge};
    if (std::int64_t{grid.grid_h()} * (grid.grid_w() + 1) + 2 > config.max_image_tokens) {
        grid = solve_resize_ratio(height, width, config.max_image_tokens, patch, merge);
    }
    return grid;
}

ImageGrid inspect_image_meta(std::span<const std::uint8_t> bytes, const ProcessorConfig& config,
                             const media::decode::Policy& policy) {
    const auto info = media::decode::inspect_image(bytes, policy, decode_options(config));
    return plan_image_grid(info.width, info.height, config);
}

PreparedVisionItem preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                          const ProcessorConfig& config,
                                          const media::decode::Policy& policy) {
    auto image      = media::decode::decode_image(bytes, policy, decode_options(config));
    const auto grid = plan_image_grid(image.width, image.height, config);
    resize_content(image, grid, config, policy);
    const int top   = static_cast<int>(std::nearbyint((grid.height() - image.height) * 0.5));
    const int left  = static_cast<int>(std::nearbyint((grid.width() - image.width) * 0.5));
    const int patch = config.patch_size;

    // Fuse centered gray padding with RGB -> BF16 CHW patch packing.
    PreparedVisionItem item{grid, {}};
    item.patches_bf16.resize(static_cast<std::size_t>(grid.vit_h) * grid.vit_w *
                             static_cast<std::size_t>(config.features_per_patch()));
    auto* dst = item.patches_bf16.data();
    for (int by = 0; by < grid.vit_h; ++by) {
        if (policy.checkpoint) policy.checkpoint();
        for (int bx = 0; bx < grid.vit_w; ++bx) {
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < patch; ++py) {
                    const int y = by * patch + py - top;
                    for (int px = 0; px < patch; ++px) {
                        const int x = bx * patch + px - left;
                        const auto pixel =
                            y >= 0 && y < image.height && x >= 0 && x < image.width
                                ? image.rgb[(static_cast<std::size_t>(y) * image.width + x) * 3 + c]
                                : 127;
                        *dst++ = normalized_bf16[pixel];
                    }
                }
            }
        }
    }
    return item;
}

} // namespace ninfer::models::deepseek_v41::vision
