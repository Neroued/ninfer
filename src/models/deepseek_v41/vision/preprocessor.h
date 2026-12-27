#pragma once

#include "deepseek_v41/vision/preprocessor_config.h"
#include "ninfer/media/decode.h"
#include "ninfer/model/contract.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::deepseek_v41::vision {

[[nodiscard]] constexpr std::uint32_t num_image_tokens(std::uint32_t h, std::uint32_t w) noexcept {
    return 2U + h * (w + 1U);
}

enum class TokenType : std::int8_t {
    Text         = -1,
    ImageStart   = 0,
    Image        = 1,
    ImageNewLine = 2,
    ImageEnd     = 3
};

struct ImageToken {
    TokenType token_type        = TokenType::Text;
    bool image_mask             = false;
    std::uint32_t feature_index = 0; // Row in the aligner output, only for Image.
};

// Absolute positions allow a prefill chunk to begin anywhere in a span.
[[nodiscard]] constexpr ImageToken image_token_at(const model::MultimodalSliceRef& slice,
                                                  std::uint32_t position) noexcept {
    if (position < slice.token_position) return {};
    const auto offset = position - slice.token_position;
    const auto count  = num_image_tokens(slice.grid_h, slice.grid_w);
    if (offset >= count) return {};
    if (offset == 0) return {TokenType::ImageStart, true};
    if (offset == count - 1) return {TokenType::ImageEnd, true};
    const auto stride = slice.grid_w + 1;
    const auto col    = (offset - 1) % stride;
    if (col == slice.grid_w) return {TokenType::ImageNewLine, true};
    return {TokenType::Image, true, (offset - 1) / stride * slice.grid_w + col};
}

// Only the aligner pads to a multiple of downsample_ratio. The ViT sees this exact patch grid.
struct ImageGrid {
    int vit_h            = 0;
    int vit_w            = 0;
    int patch_size       = 14;
    int downsample_ratio = 3;

    [[nodiscard]] int height() const noexcept { return vit_h * patch_size; }

    [[nodiscard]] int width() const noexcept { return vit_w * patch_size; }

    [[nodiscard]] std::uint32_t grid_h() const noexcept { return merged(vit_h); }

    [[nodiscard]] std::uint32_t grid_w() const noexcept { return merged(vit_w); }

    [[nodiscard]] std::uint32_t token_count() const noexcept {
        return num_image_tokens(grid_h(), grid_w());
    }

    friend bool operator==(ImageGrid, ImageGrid) = default;

private:
    std::uint32_t merged(int patches) const noexcept {
        const int r = downsample_ratio > 0 ? downsample_ratio : 1;
        return static_cast<std::uint32_t>((patches + r - 1) / r);
    }
};

struct PreparedVisionItem {
    ImageGrid grid;
    // Row-major patches, each [3, patch_size, patch_size] in CHW order.
    std::vector<std::uint16_t> patches_bf16;
};

[[nodiscard]] ImageGrid plan_image_grid(int width, int height, const ProcessorConfig& config);
[[nodiscard]] ImageGrid inspect_image_meta(std::span<const std::uint8_t> bytes,
                                           const ProcessorConfig& config,
                                           const media::decode::Policy& policy = {});
[[nodiscard]] PreparedVisionItem preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                                        const ProcessorConfig& config,
                                                        const media::decode::Policy& policy = {});

} // namespace ninfer::models::deepseek_v41::vision
