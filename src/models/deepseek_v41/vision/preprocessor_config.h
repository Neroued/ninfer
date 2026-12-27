#pragma once

#include "ninfer/hash.h"
#include "ninfer/json/json.h"
#include "ninfer/types.h"

#include <optional>

namespace ninfer::models::deepseek_v41::vision {

struct ProcessorConfig {
    TokenId image_token_id = 129264;
    int patch_size         = 14;
    int downsample_ratio   = 3;
    int min_pixels         = 544 * 544;
    int max_image_tokens   = 1024; // Includes start, row separators and end.
    std::optional<int> max_wh_ratio;
    // Official load_image converts directly to RGB, without ImageOps.exif_transpose.
    bool apply_exif_orientation = false;

    [[nodiscard]] constexpr int features_per_patch() const noexcept {
        return 3 * patch_size * patch_size;
    }

    friend bool operator==(const ProcessorConfig&, const ProcessorConfig&) = default;
};

[[nodiscard]] ProcessorConfig parse_processor_config(json::Val vision_config,
                                                     TokenId image_token_id);
[[nodiscard]] Hash128 hash_vision_options(const ProcessorConfig& config) noexcept;

} // namespace ninfer::models::deepseek_v41::vision
