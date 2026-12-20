#pragma once

#include "common/vision/output_pool.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/vision/encoder.h"
#include "glm5next/vision/media_cache.h"
#include "glm5next/weights.h"
#include "ninfer/comm/collective.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace ninfer::models::glm5next {

using vision::GlmVisionHostEntry;
using vision::GlmVisionItemStore;

[[nodiscard]] std::shared_ptr<model::MultimodalPreprocessor>
make_glm5next_multimodal_preprocessor(const Glm5NextConfig& cfg,
                                      const Glm5NextContextLayout& layout,
                                      std::shared_ptr<const text::Tokenizer> tokenizer,
                                      vision::GlmVisionItemStore store,
                                      std::size_t media_cache_bytes,
                                      std::uint32_t max_vision_unit_tokens,
                                      const models::vision::VisionOutputPool* pool = nullptr);

struct VisionEmbeddings {
    Tensor features; // BF16 [H, count]
    Tensor columns;  // I32 [count]
    void inject(Tensor& embedding, const ExecutionView& exec) const;
};

struct Glm5NextVisionChunk {
    VisionEmbeddings main;
    VisionEmbeddings history; // Same features, indices shifted by the per-sequence causal skip
};

class Glm5NextVisionRunner {
public:
    // The producer (pp=0, tp=0, pcp=0) owns the encoder and borrows pool/ring storage.
    // Non-producer Stage-0 ranks receive features via TP/PCP broadcast; non-Stage-0 ranks
    // build shifted history columns for PP MTP relay.
    Glm5NextVisionRunner(const Glm5NextConfig& cfg, const Glm5NextWeights& weights,
                         vision::GlmVisionItemStore store, const model::RankIdentity& rank,
                         models::vision::VisionOutputPool* pool, GlmVisionStagingRing* ring,
                         comm::CollectiveGroup* tp = nullptr, comm::CollectiveGroup* pcp = nullptr);

    // Use one ordered stream per pool. Keep the flight slot's staging and workspace alive
    // until the stream has consumed the returned views. Rows are in ragged token order.
    [[nodiscard]] Glm5NextVisionChunk prepare(std::span<const model::SequenceStepWork> rows,
                                              MemorySpan column_staging, WorkspaceArena& workspace,
                                              const ExecutionView& exec);

    [[nodiscard]] static std::size_t workspace_bytes(std::int32_t hidden,
                                                     const Glm5NextVisionEncoder* encoder,
                                                     std::uint32_t max_unit_features,
                                                     std::uint32_t max_tokens);
    [[nodiscard]] std::size_t workspace_bytes(std::uint32_t max_unit_features,
                                              std::uint32_t max_tokens) const;

private:
    std::int32_t hidden_;
    bool receives_history_;
    vision::GlmVisionItemStore store_;
    std::optional<Glm5NextVisionEncoder> encoder_;
    models::vision::VisionOutputPool* pool_;
    GlmVisionStagingRing* ring_;
    comm::CollectiveGroup* tp_;
    comm::CollectiveGroup* pcp_;
};

} // namespace ninfer::models::glm5next
