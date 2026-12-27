#pragma once

#include "common/vision/output_pool.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/vision/encoder.h"
#include "deepseek_v41/vision/media_cache.h"
#include "deepseek_v41/weights.h"
#include "ninfer/comm/collective.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::deepseek_v41 {

[[nodiscard]] std::shared_ptr<model::MultimodalPreprocessor>
make_deepseek_v41_multimodal_preprocessor(const DeepSeekV41Config& cfg,
                                          const DeepSeekV41ContextLayout& layout,
                                          std::shared_ptr<const text::Tokenizer> tokenizer,
                                          vision::VisionItemStore store,
                                          std::size_t media_cache_bytes,
                                          std::uint32_t max_vision_unit_tokens,
                                          const models::vision::VisionOutputPool* pool = nullptr);

// Prepared L0 4-type multimodal overwrite payload + dual-consumer image_mask [T].
struct DeepSeekVisionChunk {
    Tensor image_features{}; // Device BF16 [H, n_image] (from VisionOutputPool / Broadcast)
    Tensor image_cols{};     // Device I32 [n_image]
    Tensor start_cols{};     // Device I32 [n_start]
    Tensor newline_cols{};   // Device I32 [n_newline]
    Tensor end_cols{};       // Device I32 [n_end]
    Tensor image_mask_dev{}; // Device U8 [total_tokens] (1 for all token_types >= 0; empty if text-only)
    std::vector<std::uint8_t> image_mask_host; // Host U8 [total_tokens] (empty if text-only)

    [[nodiscard]] bool has_vision_tokens() const noexcept { return image_mask_dev.data != nullptr; }

    // Overwrites L0 embedding [H, T] with 4-type vectors (IMAGE_START / IMAGE / NEWLINE / END).
    void inject(Tensor& embedding, const Tensor& image_start, const Tensor& image_newline,
                const Tensor& image_end, WorkspaceArena& ws, const ExecutionView& exec) const;
};

class DeepSeekVisionRunner {
public:
    // Producer (pp=0, tp=0, pcp=0) owns the ViT+Aligner encoder and borrows pool/ring storage.
    // Non-producer Stage-0 ranks receive aligner features via TP/PCP Broadcast.
    DeepSeekVisionRunner(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                         vision::VisionItemStore store, const model::RankIdentity& rank,
                         models::vision::VisionOutputPool* pool, VisionStagingRing* ring,
                         comm::CollectiveGroup* tp = nullptr, comm::CollectiveGroup* pcp = nullptr);

    // Prepares L0 4-type overwrite payload + image_mask for a ragged step.
    // `column_staging` is pinned host staging (>= (max_tokens * 4 + max_tokens) bytes).
    [[nodiscard]] DeepSeekVisionChunk prepare(std::span<const model::SequenceStepWork> rows,
                                              MemorySpan column_staging, WorkspaceArena& workspace,
                                              const ExecutionView& exec);

    [[nodiscard]] static std::size_t staging_bytes_for(std::uint32_t max_tokens) noexcept {
        return static_cast<std::size_t>(max_tokens) * (sizeof(std::int32_t) + 1U) + 256U;
    }

    [[nodiscard]] static std::size_t workspace_bytes(std::int32_t hidden,
                                                     const DeepSeekVisionEncoder* encoder,
                                                     std::uint32_t max_unit_features,
                                                     std::uint32_t max_tokens);
    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_unit_features,
                                              std::uint32_t max_tokens) const;

private:
    std::int32_t hidden_ = 0;
    bool is_stage0_      = true;
    vision::VisionItemStore store_;
    std::optional<DeepSeekVisionEncoder> encoder_;
    models::vision::VisionOutputPool* pool_ = nullptr;
    VisionStagingRing* ring_                = nullptr;
    comm::CollectiveGroup* tp_              = nullptr;
    comm::CollectiveGroup* pcp_             = nullptr;
};

} // namespace ninfer::models::deepseek_v41
