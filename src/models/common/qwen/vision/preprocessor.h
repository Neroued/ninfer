#pragma once

#include "common/qwen/vision/config.h"
#include "ninfer/media/acquire.h"
#include "ninfer/media/decode.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen::vision {

enum class MediaModality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct VisionGrid {
    std::int32_t temporal = 1;
    std::int32_t height   = 0; // In patches (divisible by spatial_merge_size)
    std::int32_t width    = 0; // In patches (divisible by spatial_merge_size)

    [[nodiscard]] std::uint32_t patches_per_frame() const noexcept {
        return static_cast<std::uint32_t>(height * width);
    }

    [[nodiscard]] std::uint32_t total_patches() const noexcept {
        return static_cast<std::uint32_t>(temporal) * patches_per_frame();
    }
};

struct PreparedVisionItem {
    MediaModality modality = MediaModality::Image;
    VisionGrid grid{};
    std::uint32_t patch_count        = 0;
    std::uint32_t feature_count      = 0; // total_patches / (merge * merge)
    std::uint32_t features_per_patch = 0; // 3 * temporal_patch * patch * patch (1536)
    std::vector<std::uint16_t> patches_bf16;
    std::vector<double> timestamps; // Seconds at the center of each video temporal patch
};

// A compact prompt keeps one atomic pad per temporal unit until after BPE.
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

// Prefer template offsets. When unavailable, scan only outside literal user text.
[[nodiscard]] std::vector<MediaPlaceholder>
locate_media(const model::MultimodalExpandInput& input);

[[nodiscard]] VisionPrompt expand_vision_prompt(const model::MultimodalExpandInput& input,
                                                std::span<const MediaPlaceholder> pads,
                                                std::span<const PreparedVisionItem> items);

struct VisionEncoderBatch {
    // Non-owning views into PreparedVisionItem::patches_bf16 (caller keeps items alive during
    // encode).
    std::vector<ConstMemorySpan> patch_spans;
    std::vector<std::int32_t> positions;        // Axis-major [patches, 2]: all y then all x
    std::vector<std::int32_t> position_indices; // [4, patches] (4 corners per patch)
    std::vector<float> position_weights;        // [4, patches]
    std::vector<std::int32_t> cu_seqlens;       // [num_frames + 1]
    std::uint32_t patches  = 0;
    std::uint32_t features = 0;
};

struct MediaTokenRun {
    std::uint32_t token_begin = 0;
    std::uint32_t token_count = 0;
    std::uint32_t item_index  = 0;
    std::uint32_t frame_index = 0;
};

struct MropePositions {
    // Axis-major [3, seq_len]: [temporal..., height..., width...].
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
};

[[nodiscard]] std::vector<std::uint8_t>
decode_media_uri(std::string_view uri, const media::MediaAcquirePolicy& policy = {});

[[nodiscard]] PreparedVisionItem preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                                        const VisionConfig& cfg,
                                                        const VisionPreprocessorOptions& opts = {},
                                                        const media::decode::Policy& policy   = {});

[[nodiscard]] PreparedVisionItem preprocess_video_bytes(std::span<const std::uint8_t> bytes,
                                                        const VisionConfig& cfg,
                                                        const VisionPreprocessorOptions& opts = {},
                                                        const media::decode::Policy& policy   = {});

struct InspectedMediaMeta {
    PreparedVisionItem layout; // Geometry and timestamps only
    media::decode::VideoInfo video;
};

[[nodiscard]] InspectedMediaMeta inspect_image_meta(std::span<const std::uint8_t> bytes,
                                                    const VisionConfig& cfg,
                                                    const VisionPreprocessorOptions& opts = {},
                                                    const media::decode::Policy& policy   = {});

[[nodiscard]] InspectedMediaMeta inspect_video_meta(std::span<const std::uint8_t> bytes,
                                                    const VisionConfig& cfg,
                                                    const VisionPreprocessorOptions& opts = {},
                                                    const media::decode::Policy& policy   = {});

void stream_video_units(std::span<const std::uint8_t> bytes, const VisionConfig& cfg,
                        const InspectedMediaMeta& meta, std::size_t begin, std::size_t end,
                        const media::decode::Policy& policy,
                        const std::function<void(PreparedVisionItem)>& consume);

// Builds a zero-copy VisionEncoderBatch for one temporal unit (frame-pair) of `item`.
[[nodiscard]] VisionEncoderBatch build_unit_encoder_batch(const PreparedVisionItem& item,
                                                          std::uint32_t temporal_index,
                                                          const VisionConfig& cfg);

// Builds one or more bounded zero-copy VisionEncoderBatches whose feature counts each fit <=
// max_features_per_batch.
[[nodiscard]] std::vector<VisionEncoderBatch>
build_encoder_batches(std::span<const PreparedVisionItem> items, const VisionConfig& cfg,
                      std::uint32_t max_features_per_batch = 16384);

// Computes exact Qwen3.5 3D M-RoPE positions [3, seq_len] and rope_delta.
[[nodiscard]] MropePositions compute_mrope_positions(std::uint32_t seq_len,
                                                     std::span<const PreparedVisionItem> items,
                                                     std::span<const MediaTokenRun> runs,
                                                     const VisionConfig& cfg);

} // namespace ninfer::models::qwen::vision
