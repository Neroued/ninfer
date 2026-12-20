#include "glm5next/vision/runner.h"

#include "ninfer/core/transfer.h"
#include "ninfer/hash.h"
#include "ninfer/ops/indexing.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ninfer::models::glm5next {
namespace {

struct VisionSlice {
    const model::MultimodalSliceRef* ref = nullptr;
    std::uint32_t start                  = 0;
    std::uint32_t count                  = 0;
    std::uint32_t skip                   = 0;
};

// Producer-only helper ordering all feature copies, cache reuse, and encoding on one stream.
void encode_slices(std::span<const VisionSlice> slices, Tensor& features,
                   const vision::GlmVisionItemStore& store, const Glm5NextVisionEncoder& encoder,
                   models::vision::VisionOutputPool& pool, GlmVisionStagingRing& ring,
                   WorkspaceArena& ws, const ExecutionView& exec) {
    std::unordered_map<Hash128, std::uint32_t> complete;
    std::uint32_t dest = 0U;
    for (const auto& slice : slices) {
        const auto& sl      = *slice.ref;
        const auto key      = sl.unit_key();
        auto entry          = store.find(sl.media_handle);
        const bool whole    = slice.count == sl.token_count;
        const auto consumed = slice.start + slice.count;
        bool release        = consumed == sl.token_count;
        auto target = features.slice(1, static_cast<std::int32_t>(dest),
                                     static_cast<std::int32_t>(slice.count));
        if (auto it = complete.find(key); it != complete.end()) {
            copy_bytes_async(
                target.memory_span(),
                features
                    .slice(1, static_cast<std::int32_t>(it->second + slice.start),
                           static_cast<std::int32_t>(slice.count))
                    .const_memory_span(),
                exec);
        } else if (auto hit = pool.lookup(key, slice.start, slice.count); !hit.blocks.empty()) {
            release          = true;
            const auto block = pool.block_features();
            const auto bytes = pool.bytes_per_feature();
            for (std::uint32_t col = 0U; col < slice.count;) {
                const auto i = slice.start - hit.start_offset + col;
                const auto n = std::min(block - i % block, slice.count - col);
                copy_bytes_async(
                    target
                        .slice(1, static_cast<std::int32_t>(col), static_cast<std::int32_t>(n))
                        .memory_span(),
                    pool.const_block_span(hit.blocks[i / block])
                        .subspan(static_cast<std::size_t>(i % block) * bytes,
                                 static_cast<std::size_t>(n) * bytes),
                    exec);
                col += n;
            }
        } else {
            if (!entry) { throw std::runtime_error("Expired GLM5Next vision handle"); }
            auto unit = entry->materialize_unit(sl.temporal_index);
            if (!unit) { throw std::runtime_error("Missing materialized GLM5Next vision unit"); }
            const std::uint32_t local_temporal =
                (unit->grid.temporal == 1) ? 0U : sl.temporal_index;
            const auto batch = vision::build_glm_unit_encoder_batch(*unit, local_temporal,
                                                                    encoder.config().merge_size);
            if (batch.features != sl.token_count) {
                throw std::invalid_argument("GLM5Next vision feature count differs from media slice");
            }
            auto scope = ws.scope();
            auto out =
                whole ? target
                      : ws.alloc_tensor(DType::BF16,
                                        {features.ne[0], static_cast<std::int32_t>(sl.token_count)});
            encoder.encode(batch, out, ws, ring, exec);
            if (!whole) {
                copy_bytes_async(
                    target.memory_span(),
                    out.slice(1, static_cast<std::int32_t>(slice.start),
                              static_cast<std::int32_t>(slice.count))
                        .const_memory_span(),
                    exec);
            }
            if (pool.total_blocks()) {
                const bool stored = pool.store(
                    key, sl.token_count, consumed,
                    [&](MemorySpan dst, std::uint32_t start, std::uint32_t count) {
                        copy_bytes_async(
                            dst,
                            out.slice(1, static_cast<std::int32_t>(start),
                                      static_cast<std::int32_t>(count))
                                .const_memory_span(),
                            exec);
                    });
                release |= stored;
            }
        }
        if (entry && release) { entry->release_unit(sl.temporal_index); }
        if (whole) { complete.emplace(key, dest); }
        dest += slice.count;
    }
}

} // namespace

std::shared_ptr<model::MultimodalPreprocessor>
make_glm5next_multimodal_preprocessor(const Glm5NextConfig& cfg,
                                      const Glm5NextContextLayout& layout,
                                      std::shared_ptr<const text::Tokenizer> tokenizer,
                                      vision::GlmVisionItemStore store,
                                      std::size_t media_cache_bytes,
                                      std::uint32_t max_vision_unit_tokens,
                                      const models::vision::VisionOutputPool* pool) {
    if (!cfg.vision.has_value()) {
        throw std::invalid_argument("GLM5Next config has no vision component");
    }
    return std::make_shared<vision::GlmVisionPreprocessor>(
        cfg.vision_processor, layout.compiled.block_tokens, std::move(tokenizer), std::move(store),
        media_cache_bytes, max_vision_unit_tokens, "glm5next.vis.unit.v1", pool);
}

void VisionEmbeddings::inject(Tensor& embedding, const ExecutionView& exec) const {
    if (features.data) { ops::scatter(features, columns, embedding, exec); }
}

Glm5NextVisionRunner::Glm5NextVisionRunner(const Glm5NextConfig& cfg,
                                           const Glm5NextWeights& weights,
                                           vision::GlmVisionItemStore store,
                                           const model::RankIdentity& rank,
                                           models::vision::VisionOutputPool* pool,
                                           GlmVisionStagingRing* ring, comm::CollectiveGroup* tp,
                                           comm::CollectiveGroup* pcp)
    : hidden_(static_cast<std::int32_t>(cfg.text.hidden_size)),
      receives_history_(rank.pp.rank != 0U),
      store_(std::move(store)),
      pool_(pool),
      ring_(ring),
      tp_(rank.tp.size > 1U && rank.pcp.rank == 0U ? tp : nullptr),
      pcp_(rank.pcp.size > 1U ? pcp : nullptr) {
    if (receives_history_) { return; }
    if ((rank.tp.size > 1U && !tp) || (rank.pcp.size > 1U && !pcp)) {
        throw std::invalid_argument("Missing GLM5Next vision broadcast group");
    }
    if (rank.tp.rank == 0U && rank.pcp.rank == 0U) {
        if (!ring_ || !pool_ ||
            pool_->bytes_per_feature() !=
                static_cast<std::size_t>(cfg.text.hidden_size) * sizeof(std::uint16_t) ||
            !weights.vision || !cfg.vision) {
            throw std::invalid_argument(
                "Missing GLM5Next vision encoder weights, staging ring or output pool");
        }
        encoder_.emplace(*cfg.vision, *weights.vision);
    }
}

std::size_t Glm5NextVisionRunner::workspace_bytes(std::uint32_t max_unit_features,
                                                  std::uint32_t max_tokens) const {
    return workspace_bytes(hidden_, encoder_ ? &*encoder_ : nullptr, max_unit_features, max_tokens);
}

std::size_t Glm5NextVisionRunner::workspace_bytes(std::int32_t hidden,
                                                  const Glm5NextVisionEncoder* encoder,
                                                  std::uint32_t max_unit_features,
                                                  std::uint32_t max_tokens) {
    if (max_tokens == 0U && max_unit_features == 0U) { return 0U; }
    SizingArena ws;
    const auto n = static_cast<std::int32_t>(max_tokens);
    if (n > 0) {
        (void)ws.alloc_tensor(DType::BF16, {hidden, n});
        (void)ws.alloc_tensor(DType::I32, {2, n});
    }
    if (encoder && max_unit_features > 0U) {
        auto scope = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {hidden, static_cast<std::int32_t>(max_unit_features)});
        (void)ws.alloc_bytes(encoder->workspace_bytes(max_unit_features));
    }
    if (n > 0) { (void)ws.alloc_tensor(DType::BF16, {hidden, n}); }
    return ws.peak_bytes();
}

Glm5NextVisionChunk Glm5NextVisionRunner::prepare(std::span<const model::SequenceStepWork> rows,
                                                  MemorySpan column_staging, WorkspaceArena& ws,
                                                  const ExecutionView& exec) {
    std::vector<VisionSlice> slices;
    std::vector<std::int32_t> main_cols;
    std::vector<std::int32_t> hist_cols;
    std::int32_t base         = 0;
    std::int32_t history_base = 0;
    for (const auto& row : rows) {
        const auto n    = static_cast<std::uint32_t>(row.input_tokens.size());
        const auto skip = static_cast<std::uint32_t>(row.token_offset == 0U && n > 0U);
        for (const auto& sl : row.multimodal_slices) {
            const auto begin = std::max(sl.token_position, row.token_offset);
            const auto end   = std::min(sl.token_position + sl.token_count, row.token_offset + n);
            if (begin >= end) { continue; }
            slices.push_back({&sl, begin - sl.token_position, end - begin, begin == 0U ? 1U : 0U});
            for (std::uint32_t j = begin - row.token_offset; j < end - row.token_offset; ++j) {
                main_cols.push_back(base + static_cast<std::int32_t>(j));
                if (j >= skip) {
                    hist_cols.push_back(history_base + static_cast<std::int32_t>(j - skip));
                }
            }
        }
        base += static_cast<std::int32_t>(n);
        history_base += static_cast<std::int32_t>(n - skip);
    }
    if (slices.empty()) { return {}; }

    const auto n  = static_cast<std::int32_t>(main_cols.size());
    const auto nh = static_cast<std::int32_t>(hist_cols.size());
    if (receives_history_) {
        if (nh == 0) { return {}; }
        // Only shifted history crosses PP. Rebuild its shifted columns from the replicated rows.
        auto history = ws.alloc_tensor(DType::BF16, {hidden_, nh});
        auto columns = ws.alloc_tensor(DType::I32, {nh});
        if (column_staging.bytes < columns.bytes()) {
            throw std::logic_error("GLM5Next vision column indices exceed planned capacity");
        }
        auto indices = column_staging.subspan(0, columns.bytes());
        std::copy(hist_cols.begin(), hist_cols.end(),
                  reinterpret_cast<std::int32_t*>(indices.data));
        copy_bytes_async(columns.memory_span(), indices, exec);
        return {{}, {history, columns}};
    }

    auto features = ws.alloc_tensor(DType::BF16, {hidden_, n});
    auto cols     = ws.alloc_tensor(DType::I32, {n + nh});
    if (column_staging.bytes < cols.bytes()) {
        throw std::logic_error("GLM5Next vision column indices exceed planned capacity");
    }
    auto indices = column_staging.subspan(0, cols.bytes());
    auto* ptr    = reinterpret_cast<std::int32_t*>(indices.data);
    std::copy(main_cols.begin(), main_cols.end(), ptr);
    std::copy(hist_cols.begin(), hist_cols.end(), ptr + n);

    if (encoder_) { encode_slices(slices, features, store_, *encoder_, *pool_, *ring_, ws, exec); }
    copy_bytes_async(cols.memory_span(), indices, exec);
    for (auto* group : {tp_, pcp_}) {
        if (group) {
            group->enqueue({comm::Collective::Broadcast, features.dtype,
                            static_cast<std::size_t>(features.numel()), comm::Reduction::Sum, 0U},
                           features.const_memory_span(), features.memory_span(), &exec);
        }
    }

    Glm5NextVisionChunk out{};
    out.main = {features, cols.slice(0, 0, n)};
    if (nh == 0) { return out; }
    out.history = {features, cols.slice(0, n, nh)};
    if (nh != n) {
        // A prompt can start directly with a media pad. That first embedding has no causal pair.
        out.history.features = ws.alloc_tensor(DType::BF16, {hidden_, nh});
        std::int32_t src = 0;
        std::int32_t dst = 0;
        for (const auto& slice : slices) {
            const auto len = static_cast<std::int32_t>(slice.count - slice.skip);
            if (len > 0) {
                copy_bytes_async(
                    out.history.features.slice(1, dst, len).memory_span(),
                    features.slice(1, src + static_cast<std::int32_t>(slice.skip), len)
                        .const_memory_span(),
                    exec);
            }
            src += static_cast<std::int32_t>(slice.count);
            dst += len;
        }
    }
    return out;
}

} // namespace ninfer::models::glm5next
