#pragma once

#include "deepseek_v41/config.h"
#include "deepseek_v41/vision/preprocessor.h"
#include "deepseek_v41/weights.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace ninfer::models::deepseek_v41 {

class VisionStagingRing {
public:
    static constexpr std::size_t kSlots = 2;

    VisionStagingRing(const DeviceContext& ctx, std::size_t slot_bytes);

    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] std::pair<std::size_t, MemorySpan> acquire_slot();
    void mark_slot_recorded(std::size_t idx, const ExecutionView& exec);
    void upload_bytes(MemorySpan dst_dev, const void* src, std::size_t bytes,
                      const ExecutionView& exec);

private:
    std::array<PinnedHostBuffer, kSlots> slots_;
    std::array<CompletionEvent, kSlots> events_;
    std::array<bool, kSlots> in_use_{};
    std::size_t next_slot_ = 0;
    std::size_t slot_bytes_;
};

// Platform-agnostic DeepSeek-V4.1 32-layer ViT + 3x3 Unfold + Exact GELU Aligner.
class DeepSeekVisionEncoder {
public:
    DeepSeekVisionEncoder(const VisionConfig& cfg, const DeepSeekVisionWeights& weights);

    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_unit_features) const;
    [[nodiscard]] std::size_t staging_bytes(std::uint32_t max_unit_features) const noexcept;

    // Encodes one PreparedVisionItem into Device BF16 output [output_hidden, grid_h * grid_w].
    void encode(const vision::PreparedVisionItem& item, Tensor& output, WorkspaceArena& workspace,
                VisionStagingRing& ring, const ExecutionView& exec) const;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }

private:
    VisionConfig config_;
    DeepSeekVisionWeights weights_;
    std::int32_t patch_width_         = 0;
    std::int32_t aligner_input_width_ = 0;
};

} // namespace ninfer::models::deepseek_v41
