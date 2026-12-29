#pragma once

#include "common/qwen/vision/config.h"
#include "ninfer/media/acquire.h"
#include "ninfer/media/decode.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/text/tokenizer.h"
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
    Audio = 3,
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

struct AudioSegmentLayout {
    std::uint32_t sample_offset = 0; // Start sample in 16 kHz mono PCM
    std::uint32_t sample_count  = 0; // <= 480,000 samples (30s)
    std::int32_t mel_frames     = 0;
    std::uint32_t token_count   = 0;
};

struct PreparedVisionItem {
    MediaModality modality = MediaModality::Image;
    VisionGrid grid{};
    std::uint32_t patch_count        = 0;
    std::uint32_t feature_count      = 0; // total vision + audio tokens
    std::uint32_t features_per_patch = 0; // patch_width()
    std::vector<std::uint16_t> patches_bf16;
    std::vector<double> timestamps; // Seconds at the center of each video temporal patch
    // MiniCPM-V 4.7 per-unit sub-grids (thumbnail + slices for Image, 1 per frame for Video):
    std::vector<VisionGrid> sub_grids;
    int slice_rows = 0;
    int slice_cols = 0;
    // Audio segment layouts (standalone Audio OR Video audio track) and materialized mel payload:
    std::vector<AudioSegmentLayout> audio_segments;
    std::int32_t audio_mel_frames = 0;
    std::vector<std::uint16_t> audio_mel_bf16; // [80, audio_mel_frames] on materialized audio unit

    [[nodiscard]] std::uint32_t vision_unit_count() const noexcept {
        if (modality == MediaModality::Audio) { return 0U; }
        return sub_grids.empty() ? static_cast<std::uint32_t>(grid.temporal > 0 ? grid.temporal : 0)
                                 : static_cast<std::uint32_t>(sub_grids.size());
    }

    [[nodiscard]] std::uint32_t unit_count() const noexcept {
        return vision_unit_count() + static_cast<std::uint32_t>(audio_segments.size());
    }

    [[nodiscard]] bool is_audio_unit(std::uint32_t unit_index) const noexcept {
        return unit_index >= vision_unit_count();
    }

    [[nodiscard]] VisionGrid unit_grid(std::uint32_t unit_index) const noexcept {
        return unit_index < sub_grids.size() ? sub_grids[unit_index]
                                             : VisionGrid{1, grid.height, grid.width};
    }
};

// A compact prompt keeps one atomic pad per temporal unit until after BPE.
struct VisionPrompt {
    std::string text;

    struct Unit {
        std::size_t byte_begin, byte_end, media_index;
        std::uint32_t temporal_index;
        bool is_audio              = false;
        std::uint32_t unit_offset  = 0;
        std::uint32_t unit_tokens  = 0; // Total tokens of underlying audio unit (0 => vision)
        std::uint32_t slice_tokens = 0; // Emitted tokens for this audio chunk (0 => vision)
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
                                                std::span<const PreparedVisionItem> items,
                                                const VisionConfig* cfg                = nullptr,
                                                const VisionPreprocessorOptions* opts  = nullptr);

struct VisionEncoderBatch {
    // Non-owning views into PreparedVisionItem::patches_bf16 (caller keeps items alive during
    // encode).
    std::vector<ConstMemorySpan> patch_spans;
    std::vector<std::int32_t> positions;        // Axis-major [patches, 2]: all y then all x
    std::vector<std::int32_t> position_indices; // Qwen: [4, patches]; MiniCPM: [patches]
    std::vector<float> position_weights;        // Qwen: [4, patches]; MiniCPM: empty
    std::vector<std::int32_t> cu_seqlens;       // [num_frames + 1]
    std::uint32_t patches  = 0;
    std::uint32_t features = 0;
    // MiniCPM-V 4.7 metadata (empty for Qwen3.5):
    std::vector<std::int32_t> window_index;
    std::vector<std::int32_t> downsampled_cu_seqlens;
    std::vector<std::int32_t> resampler_index;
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

// Builds individual 1-unit PreparedVisionItem entries for MiniCPM sliced images on [begin, end).
[[nodiscard]] std::vector<PreparedVisionItem>
preprocess_minicpm_image_units(std::span<const std::uint8_t> bytes, const VisionConfig& cfg,
                               const VisionPreprocessorOptions& opts, std::size_t begin,
                               std::size_t end, const media::decode::Policy& policy = {});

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

[[nodiscard]] InspectedMediaMeta inspect_audio_meta(std::span<const std::uint8_t> bytes,
                                                    const VisionPreprocessorOptions& opts = {},
                                                    const media::decode::Policy& policy   = {});

[[nodiscard]] std::vector<PreparedVisionItem>
preprocess_audio_units(std::span<const std::uint8_t> bytes, const InspectedMediaMeta& meta,
                       std::size_t seg_begin, std::size_t seg_end,
                       const media::decode::Policy& policy = {});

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

// Computes exact MiniCPM-o 5.5 Canvas 3D M-RoPE positions [3, seq_len] and rope_delta.
[[nodiscard]] MropePositions compute_canvas_mrope_positions(
    std::span<const TokenId> input_ids, std::span<const PreparedVisionItem> items,
    std::span<const MediaTokenRun> runs, const text::Tokenizer& tokenizer, const VisionConfig& cfg,
    const VisionPreprocessorOptions& opts);

// Computes Canvas 3D M-RoPE positions from slice layout (used by remote registration without tokens).
[[nodiscard]] MropePositions compute_canvas_mrope_positions_from_runs(
    std::uint32_t seq_len, std::span<const PreparedVisionItem> items,
    std::span<const MediaTokenRun> runs, const VisionConfig& cfg);

} // namespace ninfer::models::qwen::vision
