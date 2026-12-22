#include "deepseek_v41/vision/preprocessor_config.h"

#include "ninfer/artifact/schema.h"

#include <limits>
#include <string>

namespace ninfer::models::deepseek_v41::vision {

ProcessorConfig parse_processor_config(json::Val vision_config, TokenId image_token_id) {
    const auto positive = [&](std::string_view key) {
        const auto value = vision_config.find(key).try_i64().value_or(0);
        if (value <= 0 || value > std::numeric_limits<int>::max()) {
            throw artifact::ArtifactError("invalid vision_config." + std::string(key));
        }
        return static_cast<int>(value);
    };
    ProcessorConfig config;
    if (image_token_id != config.image_token_id || positive("patch_size") != config.patch_size ||
        positive("downsample_ratio") != config.downsample_ratio) {
        throw artifact::ArtifactError("incompatible image token id or vision patch geometry");
    }
    config.min_pixels       = positive("min_pixels");
    config.max_image_tokens = positive("max_image_tokens");
    if (config.max_image_tokens < 4 || config.max_image_tokens > 1024) {
        throw artifact::ArtifactError("vision_config.max_image_tokens must be in [4, 1024]");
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
