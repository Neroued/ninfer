#pragma once

#include "glm5next/vision/preprocessor_config.h"
#include "ninfer/media/acquire.h"
#include "ninfer/media/decode.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/types.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::glm5next::vision {

enum class MediaModality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct VisionGrid {
    std::int32_t temporal = 1;
    std::int32_t height   = 0; // In patches (divisible by merge_size)
    std::int32_t width    = 0; // In patches (divisible by merge_size)

    [[nodiscard]] std::uint32_t patches_per_frame() const noexcept {
        return static_cast<std::uint32_t>(height * width);
    }

    [[nodiscard]] std::uint32_t total_patches() const noexcept {
        return static_cast<std::uint32_t>(temporal) * patches_per_frame();
    }
};

struct ContentSize {
    int height = 0;
    int width  = 0;
};

struct PreparedVisionItem {
    MediaModality modality = MediaModality::Image;
    VisionGrid grid{};
    ContentSize content_size{}; // Aspect-preserving resized pixel size before bottom-right zero pad
    std::uint32_t patch_count        = 0;
    std::uint32_t feature_count      = 0; // total_patches / (merge * merge)
    std::uint32_t features_per_patch = 0; // 3 * temporal_patch * patch * patch (1176)
    std::vector<std::uint16_t> patches_bf16;
    std::vector<double> timestamps; // Floored start timestamp (seconds) per video temporal group
};

// Compact prompt retains one atomic <|image|> per temporal unit until after BPE.
struct VisionPrompt {
    std::string text;

    struct Unit {
        std::size_t byte_begin, byte_end, media_index;
        std::uint32_t temporal_index;
    };

    std::vector<Unit> units;
    std::vector<text::ByteSpan> literals;
    std::vector<std::size_t> cuts;
    std::vector<std::size_t> markers;
};

struct InspectedMediaMeta {
    PreparedVisionItem layout; // Geometry, content_size, and timestamps only
    media::decode::VideoInfo video;
};

struct GlmVisionEncoderBatch {
    // Non-owning views into PreparedVisionItem::patches_bf16 (caller keeps items alive).
    std::vector<ConstMemorySpan> patch_spans;
    std::vector<std::int32_t> positions; // Axis-major [patches, 2]: all y then all x
    std::vector<std::int32_t> cu_seqlens;
    std::uint32_t patches  = 0;
    std::uint32_t features = 0;
};

[[nodiscard]] std::vector<std::uint8_t>
decode_media_uri(std::string_view uri, const media::MediaAcquirePolicy& policy = {});

[[nodiscard]] std::pair<VisionGrid, ContentSize>
compute_glm_geometry(int frames, int height, int width, const GlmMediaProcessorConfig& cfg);

[[nodiscard]] std::vector<MediaPlaceholder>
locate_glm_media(const model::MultimodalExpandInput& input);

[[nodiscard]] VisionPrompt expand_glm_vision_prompt(const model::MultimodalExpandInput& input,
                                                    std::span<const MediaPlaceholder> pads,
                                                    std::span<const PreparedVisionItem> items);

[[nodiscard]] InspectedMediaMeta
inspect_glm_image_meta(std::span<const std::uint8_t> bytes, const GlmProcessorConfig& cfg,
                       const media::decode::Policy& policy = {});

[[nodiscard]] PreparedVisionItem
preprocess_glm_image_bytes(std::span<const std::uint8_t> bytes, const GlmProcessorConfig& cfg,
                           const media::decode::Policy& policy = {});

[[nodiscard]] InspectedMediaMeta
inspect_glm_video_meta(std::span<const std::uint8_t> bytes, const GlmProcessorConfig& cfg,
                       const media::decode::Policy& policy = {});

void stream_glm_video_units(std::span<const std::uint8_t> bytes, const GlmProcessorConfig& cfg,
                            const InspectedMediaMeta& meta, std::size_t begin, std::size_t end,
                            const media::decode::Policy& policy,
                            const std::function<void(PreparedVisionItem)>& consume);

[[nodiscard]] PreparedVisionItem
preprocess_glm_video_bytes(std::span<const std::uint8_t> bytes, const GlmProcessorConfig& cfg,
                           const media::decode::Policy& policy = {});

[[nodiscard]] GlmVisionEncoderBatch
build_glm_unit_encoder_batch(const PreparedVisionItem& item, std::uint32_t temporal_index,
                             std::uint32_t merge_size);

} // namespace ninfer::models::glm5next::vision
