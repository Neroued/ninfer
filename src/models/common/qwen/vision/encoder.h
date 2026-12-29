#pragma once

#include "common/parallel_weights.h"
#include "common/qwen/vision/config.h"
#include "common/qwen/vision/preprocessor.h"
#include "common/qwen/vision/sharding.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/activation_packet.h"

#include <array>
#include <cstddef>
#include <span>
#include <utility>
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

struct VitMergerWeights {
    Tensor norm1_weight;
    Tensor norm1_bias;
    Weight qkv;
    Tensor qkv_bias;
    Weight output;
    Tensor output_bias;
    Tensor pre_norm_weight;
    Tensor pre_norm_bias;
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
    std::optional<Weight> position_embedding_table; // MiniCPM lookup table
    std::vector<VisionLayerWeights> layers;
    std::optional<VitMergerWeights> vit_merger; // MiniCPM intermediate window merger
    Tensor post_layernorm_weight;               // MiniCPM post_layernorm
    Tensor post_layernorm_bias;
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

// Binds loaded Qwen Vision weights from a ParallelWeightLoader (must be called only when Stage 0 owns them).
[[nodiscard]] VisionWeights bind_vision_weights(const artifact::Reader& reader,
                                                const common::ParallelWeightLoader& loader,
                                                const VisionConfig& cfg);

// Single producer. A slot can be reused as soon as the last DMA has read it.
class VisionStagingRing {
public:
    static constexpr std::size_t kSlots = 2;

    VisionStagingRing(const DeviceContext& ctx, std::size_t slot_bytes);
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] std::pair<std::size_t, MemorySpan> acquire_slot();
    void mark_slot_recorded(std::size_t idx, const ExecutionView& exec);
    void upload_bytes(MemorySpan dst_dev, const void* src, std::size_t bytes,
                      const ExecutionView& exec);
    void upload_spans(MemorySpan dst_dev, std::span<const ConstMemorySpan> spans,
                      const ExecutionView& exec);

private:
    std::array<PinnedHostBuffer, kSlots> slots_;
    std::array<CompletionEvent, kSlots> events_;
    std::array<bool, kSlots> in_use_{};
    std::size_t next_slot_ = 0;
    std::size_t slot_bytes_;
};

// 100% platform-agnostic Qwen3.5 27-layer ViT + Spatial Merger encoder using Wave 1 & Wave 2.1 ops.
class QwenVisionEncoder {
public:
    QwenVisionEncoder(VisionConfig config, VisionWeights weights);

    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_features) const;

    // Slot size for a single packed upload. Smaller slots stream the inputs in chunks.
    [[nodiscard]] std::size_t staging_bytes(std::uint32_t max_patches,
                                            std::uint32_t max_segments = 1) const noexcept;

    // Encodes one VisionEncoderBatch into Device BF16 `output` [output_hidden_size, batch.features].
    void encode(const VisionEncoderBatch& batch, Tensor& output, WorkspaceArena& workspace,
                VisionStagingRing& ring, const ExecutionView& exec) const;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }

private:
    void encode_minicpm(const VisionEncoderBatch& batch, Tensor& output, WorkspaceArena& workspace,
                        VisionStagingRing& ring, const ExecutionView& exec) const;

    VisionConfig config_;
    VisionWeights weights_;
};

} // namespace ninfer::models::qwen::vision
