#pragma once

#include "common/qwen/vision/media_cache.h"
#include "common/vision/output_pool.h"
#include "ninfer/comm/collective.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/text/tokenizer.h"
#include "qwen4/context_schema.h"
#include "qwen4/weights.h"

#include <memory>
#include <span>

namespace ninfer::models::qwen4 {

[[nodiscard]] std::shared_ptr<const text::Tokenizer>
make_qwen4_tokenizer(const Qwen4Config& cfg, const EmbeddedResources& resources);

using qwen::vision::VisionHostEntry;
using qwen::vision::VisionItemStore;

[[nodiscard]] std::shared_ptr<model::MultimodalPreprocessor>
make_qwen4_multimodal_preprocessor(const Qwen4Config& cfg, const Qwen4ContextLayout& layout,
                                   std::shared_ptr<const text::Tokenizer> tokenizer,
                                   VisionItemStore store, std::size_t media_cache_bytes,
                                   std::uint32_t max_vision_unit_tokens,
                                   const vision::VisionOutputPool* pool = nullptr);

struct VisionEmbeddings {
    Tensor features; // BF16 [H, count]
    Tensor columns;  // I32 [count]
    void inject(Tensor& embedding, const ExecutionView& exec) const;
};

struct Qwen4VisionChunk {
    VisionEmbeddings main;
    VisionEmbeddings history; // Same features, indices shifted by the per-sequence causal skip
};

class Qwen4VisionRunner {
public:
    // The producer owns the encoder and borrows pool storage. Other ranks receive features.
    Qwen4VisionRunner(const Qwen4Config& cfg, const Qwen4Weights& weights, VisionItemStore store,
                      const model::RankIdentity& rank, vision::VisionOutputPool* pool,
                      qwen::vision::VisionStagingRing* ring,
                      comm::CollectiveGroup* tp = nullptr, comm::CollectiveGroup* pcp = nullptr);

    // Use one ordered stream per pool. Keep the flight slot's staging and workspace alive
    // until the stream has consumed the returned views. Rows are in ragged token order.
    [[nodiscard]] Qwen4VisionChunk prepare(std::span<const model::SequenceStepWork> rows,
                                           MemorySpan column_staging, WorkspaceArena& workspace,
                                           const ExecutionView& exec);
    [[nodiscard]] static std::size_t workspace_bytes(
        std::int32_t hidden, const qwen::vision::QwenVisionEncoder* encoder,
        std::uint32_t max_unit_features, std::uint32_t max_tokens);
    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_unit_features,
                                              std::uint32_t max_tokens) const;

private:
    std::int32_t hidden_;
    VisionItemStore store_;
    std::optional<qwen::vision::QwenVisionEncoder> encoder_;
    vision::VisionOutputPool* pool_;
    qwen::vision::VisionStagingRing* ring_;
    comm::CollectiveGroup* tp_;
    comm::CollectiveGroup* pcp_;
};

} // namespace ninfer::models::qwen4
