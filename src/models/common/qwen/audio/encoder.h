#pragma once

#include "common/parallel_weights.h"
#include "common/qwen/audio/config.h"
#include "common/qwen/audio/sharding.h"
#include "common/qwen/vision/encoder.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen::audio {

struct WhisperLayerWeights {
    Tensor self_attn_norm_weight;
    Tensor self_attn_norm_bias;
    Tensor final_norm_weight;
    Tensor final_norm_bias;
    Weight qkv;
    Tensor qkv_bias;
    Weight output;
    Tensor output_bias;
    Weight fc1;
    Tensor fc1_bias;
    Weight fc2;
    Tensor fc2_bias;
    ops::ActivationPolicy qkv_policy    = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy output_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy fc1_policy    = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy fc2_policy    = ops::ActivationPolicy::A16Only;
};

struct WhisperAudioWeights {
    Tensor conv1_weight;       // [3, 80, H]
    Tensor conv1_bias;         // [H]
    Tensor conv2_weight;       // [3, H, H]
    Tensor conv2_bias;         // [H]
    Tensor position_embedding; // [H, max_source_positions]
    std::vector<WhisperLayerWeights> layers;
    Tensor post_norm_weight;
    Tensor post_norm_bias;
    Weight proj_linear1;
    Tensor proj_linear1_bias;
    Weight proj_linear2;
    Tensor proj_linear2_bias;
    ops::ActivationPolicy proj1_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy proj2_policy = ops::ActivationPolicy::A16Only;
};

[[nodiscard]] WhisperAudioWeights bind_audio_weights(const artifact::Reader& reader,
                                                     const common::ParallelWeightLoader& loader,
                                                     const WhisperAudioConfig& cfg);

// Platform-agnostic Whisper Audio Encoder + ReLU MultiModalProjector + AvgPool1d.
class WhisperAudioEncoder {
public:
    WhisperAudioEncoder(WhisperAudioConfig config, WhisperAudioWeights weights);

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_mel_frames = 3000) const;
    [[nodiscard]] std::size_t staging_bytes(std::int32_t max_mel_frames = 3000) const noexcept;

    // Encodes one <= 30s BF16 mel spectrogram [num_mel_bins, mel_frames] into Device BF16
    // `output` [output_hidden_size, out_tokens], where out_tokens = (cnn_frames - pool_step)/pool_step + 1.
    void encode(std::span<const std::uint16_t> mel_bf16, std::int32_t mel_frames, Tensor& output,
                WorkspaceArena& workspace, vision::VisionStagingRing& ring,
                const ExecutionView& exec) const;

    [[nodiscard]] const WhisperAudioConfig& config() const noexcept { return config_; }

private:
    WhisperAudioConfig config_;
    WhisperAudioWeights weights_;
};

} // namespace ninfer::models::qwen::audio
