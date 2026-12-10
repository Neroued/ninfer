#pragma once

#include "common/parallel_weights.h"
#include "common/qwen/vision/config.h"
#include "common/qwen/vision/preprocessor.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::qwen::vision {

struct VisionLayerWeights {
    Tensor norm1_weight;
    Tensor norm1_bias;
    Tensor norm2_weight;
    Tensor norm2_bias;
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

struct VisionWeights {
    Weight patch_embedding;
    Tensor patch_embedding_bias;
    Tensor position_embedding; // [hidden_size, num_position_embeddings] view
    std::vector<VisionLayerWeights> layers;
    Tensor merger_norm_weight;
    Tensor merger_norm_bias;
    Weight merger_fc1;
    Tensor merger_fc1_bias;
    Weight merger_fc2;
    Tensor merger_fc2_bias;
    ops::ActivationPolicy patch_policy      = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy merger_fc1_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy merger_fc2_policy = ops::ActivationPolicy::A16Only;
};

// Appends Qwen Vision parameter specs (StageOwned on Stage 0) and composite QKV bindings.
void register_vision_weight_specs(const artifact::Reader& reader, const VisionConfig& cfg,
                                  std::vector<model::WeightParamSpec>& out_specs,
                                  artifact::CompositeBindingMap& out_composites);

// Binds loaded Qwen Vision weights from a ParallelWeightLoader (must be called only when Stage 0 owns them).
[[nodiscard]] VisionWeights bind_vision_weights(const artifact::Reader& reader,
                                                const common::ParallelWeightLoader& loader,
                                                const VisionConfig& cfg);

// 100% platform-agnostic Qwen3.5 27-layer ViT + Spatial Merger encoder using Wave 1 & Wave 2.1 ops.
class QwenVisionEncoder {
public:
    QwenVisionEncoder(VisionConfig config, VisionWeights weights);

    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_features) const;

    // Required pinned host staging bytes for zero-sync async H2D uploads in `encode()`.
    [[nodiscard]] std::size_t staging_bytes(std::uint32_t max_patches,
                                            std::uint32_t max_segments = 1) const noexcept;

    // Encodes one VisionEncoderBatch into Device BF16 `output` [output_hidden_size, batch.features].
    // Uses `workspace` (>= workspace_bytes(batch.features)) and `pinned_staging`
    // (MemoryKind::HostPinned with >= staging_bytes(batch.patches, segs)) for 100% async H2D.
    void encode(const VisionEncoderBatch& batch, Tensor& output, WorkspaceArena& workspace,
                MemorySpan pinned_staging, const ExecutionView& exec) const;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }

private:
    VisionConfig config_;
    VisionWeights weights_;
};

} // namespace ninfer::models::qwen::vision
