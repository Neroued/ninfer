#include "deepseek_v41/vision/preprocessor_config.h"

#include "ninfer/artifact/schema.h"

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace ninfer::models::deepseek_v41::vision {

ProcessorConfig parse_processor_config(json::Val vision_config, TokenId image_token_id) {
    const auto positive = [&](std::string_view key) {
        const auto value = vision_config.find(key).try_i64().value_or(0);
        if (value <= 0 || value > std::numeric_limits<int>::max()) {
            throw artifact::ArtifactError("invalid vision_config." + std::string(key));
        }
        return static_cast<int>(value);
    };
    if (image_token_id < 0) {
        throw artifact::ArtifactError("invalid image_token_id for vision processor");
    }
    ProcessorConfig config;
    config.image_token_id   = image_token_id;
    config.patch_size       = positive("patch_size");
    config.downsample_ratio = positive("downsample_ratio");
    const auto patch_area =
        static_cast<std::int64_t>(config.patch_size) * static_cast<std::int64_t>(config.patch_size);
    if (patch_area > std::numeric_limits<int>::max() / 3) {
        throw artifact::ArtifactError("vision_config.patch_size overflows patch feature count");
    }
    config.min_pixels = positive("min_pixels");
    if (const auto tok = vision_config.find("max_image_tokens"); tok && !tok.is_null()) {
        config.max_image_tokens = positive("max_image_tokens");
    } else if (const auto alt = vision_config.find("vision_max_n_token"); alt && !alt.is_null()) {
        config.max_image_tokens = positive("vision_max_n_token");
    } else {
        throw artifact::ArtifactError("missing vision_config.max_image_tokens");
    }
    if (config.max_image_tokens < 4) {
        throw artifact::ArtifactError("vision_config.max_image_tokens must be >= 4");
    }
    if (const auto ratio = vision_config.find("max_wh_ratio"); ratio && !ratio.is_null()) {
        config.max_wh_ratio = positive("max_wh_ratio");
    }
    return config;
}

Hash128 hash_vision_options(const ProcessorConfig& config) noexcept {
    Hasher128 hash;
    // Bump this domain for changes to decoding, padding, normalization or token layout.
    hash.update("deepseek_v41.image.v1");
    hash.update_value(config.image_token_id);
    hash.update_value(config.patch_size);
    hash.update_value(config.downsample_ratio);
    hash.update_value(config.min_pixels);
    hash.update_value(config.max_image_tokens);
    hash.update_value(config.max_wh_ratio.value_or(0));
    hash.update_value(static_cast<std::uint8_t>(config.apply_exif_orientation));
    return hash.finish();
}

} // namespace ninfer::models::deepseek_v41::vision
