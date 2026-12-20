#pragma once

#include "glm5next/config.h"
#include "glm5next/vision/preprocessor.h"
#include "glm5next/weights.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace ninfer::models::glm5next {

// Single-producer pinned host staging ring for async vision H2D transfers.
// A slot can be reused as soon as the recorded CompletionEvent for its last DMA finishes.
class GlmVisionStagingRing {
public:
    static constexpr std::size_t kSlots = 2;

    GlmVisionStagingRing(const DeviceContext& ctx, std::size_t slot_bytes);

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

// Platform-agnostic GLM5Next 24-layer ViT + Spatial Merge + SwiGLU Merger encoder.
class Glm5NextVisionEncoder {
public:
    Glm5NextVisionEncoder(const VisionConfig& cfg, const Glm5NextVisionWeights& weights);

    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_unit_features) const;

    // Slot size for a single packed upload. Smaller slots stream inputs in chunks with zero
    // runtime allocation.
    [[nodiscard]] std::size_t staging_bytes(std::uint32_t max_patches,
                                            std::uint32_t max_segments = 1) const noexcept;

    // Encodes one GlmVisionEncoderBatch into Device BF16 `output` [output_hidden, batch.features].
    void encode(const vision::GlmVisionEncoderBatch& batch, Tensor& output,
                WorkspaceArena& workspace, GlmVisionStagingRing& ring,
                const ExecutionView& exec) const;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }

private:
    VisionConfig config_;
    Glm5NextVisionWeights weights_;
    std::int32_t patch_width_ = 0;
    std::int32_t merge_width_ = 0;
};

} // namespace ninfer::models::glm5next
