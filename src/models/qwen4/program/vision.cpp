#include "qwen4/program/vision.h"

#include "common/qwen/vision/executor.h"
#include "common/qwen/vision/media_cache.h"
#include "common/step_meta.h"
#include "ninfer/core/transfer.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"
#include "ninfer/json/json.h"
#include "ninfer/ops/indexing.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::models::qwen4 {

std::shared_ptr<const text::Tokenizer> make_qwen4_tokenizer(const Qwen4Config& cfg,
                                                            const EmbeddedResources& resources) {
    static constexpr std::array<std::string_view, 3> visible{"</think>", "<tool_call>",
                                                             "</tool_call>"};
    const auto& config = resources.tokenizer_config_json;
    const bool qwen4 =
        !cfg.text.is_exp_family ||
        (!config.empty() &&
         json::Doc::parse(config).root().find("tokenizer_class").try_string() == "Qwen4Tokenizer");
    text::TokenizerResources input{resources.tokenizer_json, config};
    if (qwen4) input.visible_added_tokens = visible;
    return std::make_shared<const text::Tokenizer>(input);
}

std::shared_ptr<model::MultimodalPreprocessor>
make_qwen4_multimodal_preprocessor(const Qwen4Config& cfg, const Qwen4ContextLayout& layout,
                                   std::shared_ptr<const text::Tokenizer> tokenizer,
                                   VisionItemStore store, std::size_t media_cache_bytes,
                                   std::uint32_t max_vision_unit_tokens,
                                   const vision::VisionOutputPool* pool) {
    return std::make_shared<qwen::vision::VisionPreprocessor>(
        cfg.vision.value(), cfg.vision_preprocessor, layout.compiled.block_tokens,
        std::move(tokenizer), std::move(store), media_cache_bytes, max_vision_unit_tokens,
        "qwen4.vis.unit.v1", pool);
}

void VisionEmbeddings::inject(Tensor& embedding, const ExecutionView& exec) const {
    if (features.data) ops::scatter(features, columns, embedding, exec);
}

Qwen4VisionRunner::Qwen4VisionRunner(const Qwen4Config& cfg, const Qwen4Weights& weights,
                                     VisionItemStore store, const model::RankIdentity& rank,
                                     vision::VisionOutputPool* pool, qwen::vision::VisionStagingRing* ring,
                                     comm::CollectiveGroup* tp,
                                     comm::CollectiveGroup* pcp)
    : hidden_(static_cast<std::int32_t>(cfg.text.hidden_size)), store_(std::move(store)),
      pool_(pool), ring_(ring), tp_(rank.pcp.rank == 0 ? tp : nullptr), pcp_(pcp) {
    if ((rank.tp.size > 1 && !tp) || (rank.pcp.size > 1 && !pcp_))
        throw std::invalid_argument("Missing Qwen4 vision broadcast group");
    if (rank.tp.rank == 0 && rank.pcp.rank == 0) {
        if (!ring_ || !pool_ || pool_->bytes_per_feature() != cfg.text.hidden_size * sizeof(std::uint16_t) ||
            !weights.vision || !cfg.vision)
            throw std::invalid_argument("Missing vision encoder weights, staging ring or output pool");
        encoder_.emplace(*cfg.vision, *weights.vision);
    }
}

std::size_t Qwen4VisionRunner::workspace_bytes(std::uint32_t max_unit_features,
                                               std::uint32_t max_tokens) const {
    return workspace_bytes(hidden_, encoder_ ? &*encoder_ : nullptr, max_unit_features, max_tokens);
}

std::size_t Qwen4VisionRunner::workspace_bytes(std::int32_t hidden_,
                                               const qwen::vision::QwenVisionEncoder* encoder_,
                                               std::uint32_t max_unit_features,
                                               std::uint32_t max_tokens) {
    SizingArena ws;
    const auto n = static_cast<std::int32_t>(max_tokens);
    (void)ws.alloc_tensor(DType::BF16, {hidden_, n});
    (void)ws.alloc_tensor(DType::I32, {2, n});
    if (encoder_) {
        auto scope = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {hidden_, static_cast<std::int32_t>(max_unit_features)});
        (void)ws.alloc_bytes(encoder_->workspace_bytes(max_unit_features));
    }
    (void)ws.alloc_tensor(DType::BF16, {hidden_, n});
    return ws.peak_bytes();
}

Qwen4VisionChunk Qwen4VisionRunner::prepare(std::span<const model::SequenceStepWork> rows,
                                            MemorySpan column_staging, WorkspaceArena& ws,
                                            const ExecutionView& exec) {
    std::vector<qwen::vision::VisionSlice> slices;
    std::vector<std::int32_t> main_cols, hist_cols;
    std::int32_t base = 0, history_base = 0;
    for (const auto& row : rows) {
        const auto n    = static_cast<std::uint32_t>(row.input_tokens.size());
        const auto skip = static_cast<std::uint32_t>(row.token_offset == 0 && n > 0);
        for (const auto& sl : row.multimodal_slices) {
            const auto begin = std::max(sl.token_position, row.token_offset);
            const auto end   = std::min(sl.token_position + sl.token_count, row.token_offset + n);
            if (begin >= end) continue;
            slices.push_back({&sl, begin - sl.token_position, end - begin, begin == 0 ? 1U : 0U});
            for (auto j = begin - row.token_offset; j < end - row.token_offset; ++j) {
                main_cols.push_back(base + j);
                if (j >= skip) hist_cols.push_back(history_base + j - skip);
            }
        }
        base += n;
        history_base += n - skip;
    }
    if (slices.empty()) return {};
    const auto n  = static_cast<std::int32_t>(main_cols.size());
    const auto nh = static_cast<std::int32_t>(hist_cols.size());
    auto features = ws.alloc_tensor(DType::BF16, {hidden_, n});
    auto cols     = ws.alloc_tensor(DType::I32, {n + nh});
    if (column_staging.bytes < cols.bytes()) {
        throw std::logic_error("Vision column indices exceed planned capacity");
    }
    auto indices = column_staging.subspan(0, cols.bytes());
    auto* ptr    = reinterpret_cast<std::int32_t*>(indices.data);
    std::copy(main_cols.begin(), main_cols.end(), ptr);
    std::copy(hist_cols.begin(), hist_cols.end(), ptr + n);

    if (encoder_) {
        qwen::vision::encode_slices(slices, features, store_, *encoder_, *pool_, *ring_, ws, exec);
    }
    copy_bytes_async(cols.memory_span(), indices, exec);
    for (auto* group : {tp_, pcp_}) {
        if (group)
            group->enqueue({comm::Collective::Broadcast, features.dtype,
                            static_cast<std::size_t>(features.numel()), comm::Reduction::Sum, 0},
                           features.const_memory_span(), features.memory_span(), &exec);
    }
    Qwen4VisionChunk out;
    out.main = {features, cols.slice(0, 0, n)};
    if (nh == 0) return out;
    out.history = {features, cols.slice(0, n, nh)};
    if (nh != n) {
        // A prompt can start directly with a pad. That first embedding has no causal pair.
        out.history.features = ws.alloc_tensor(DType::BF16, {hidden_, nh});
        int src = 0, dst = 0;
        for (const auto& slice : slices) {
            const auto len = static_cast<int>(slice.count - slice.skip);
            if (len > 0)
                copy_bytes_async(out.history.features.slice(1, dst, len).memory_span(),
                                 features.slice(1, src + slice.skip, len).const_memory_span(),
                                 exec);
            src += slice.count;
            dst += len;
        }
    }
    return out;
}
} // namespace ninfer::models::qwen4
