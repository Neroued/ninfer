#include "deepseek_v41/vision/runner.h"

#include "ninfer/core/transfer.h"
#include "ninfer/hash.h"
#include "ninfer/ops/indexing.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

struct ImageFeatureSpan {
    const model::MultimodalSliceRef* ref = nullptr;
    std::uint32_t feature_begin          = 0;
    std::uint32_t feature_count          = 0;
    std::uint32_t total_features         = 0;
    std::uint32_t dst_col                = 0;
};

void encode_feature_spans(std::span<const ImageFeatureSpan> spans, Tensor& features,
                          const vision::VisionItemStore& store,
                          const DeepSeekVisionEncoder& encoder,
                          models::vision::VisionOutputPool& pool, VisionStagingRing& ring,
                          WorkspaceArena& ws, const ExecutionView& exec) {
    // Map unit_key -> already-encoded full feature tensor in this step (avoid re-encoding duplicates)
    std::unordered_map<Hash128, std::uint32_t> complete_in_dst;
    for (const auto& sp : spans) {
        const auto& sl       = *sp.ref;
        const auto key       = sl.unit_key();
        const bool whole     = (sp.feature_begin == 0U && sp.feature_count == sp.total_features);
        const auto consumed  = sp.feature_begin + sp.feature_count;
        auto target = features.slice(1, static_cast<std::int32_t>(sp.dst_col),
                                     static_cast<std::int32_t>(sp.feature_count));

        if (auto it = complete_in_dst.find(key); it != complete_in_dst.end()) {
            copy_bytes_async(
                target.memory_span(),
                features
                    .slice(1, static_cast<std::int32_t>(it->second + sp.feature_begin),
                           static_cast<std::int32_t>(sp.feature_count))
                    .const_memory_span(),
                exec);
        } else if (auto hit = pool.lookup(key, sp.feature_begin, sp.feature_count);
                   !hit.blocks.empty()) {
            const auto block = pool.block_features();
            const auto bytes = pool.bytes_per_feature();
            for (std::uint32_t col = 0U; col < sp.feature_count;) {
                const auto i = sp.feature_begin - hit.start_offset + col;
                const auto n = std::min(block - (i % block), sp.feature_count - col);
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
            auto item = store.materialize(sl.media_handle);
            if (!item) { throw std::runtime_error("Missing materialized DeepSeek-V4.1 vision item"); }
            const std::uint32_t item_features = item->grid.grid_h() * item->grid.grid_w();
            if (item_features != sp.total_features) {
                throw std::invalid_argument(
                    "DeepSeek-V4.1 vision item feature count differs from MultimodalSliceRef");
            }
            auto scope = ws.scope();
            Tensor full_out =
                whole ? target
                      : ws.alloc_tensor(DType::BF16,
                                        {features.ne[0], static_cast<std::int32_t>(item_features)});
            encoder.encode(*item, full_out, ws, ring, exec);
            if (!whole) {
                copy_bytes_async(
                    target.memory_span(),
                    full_out
                        .slice(1, static_cast<std::int32_t>(sp.feature_begin),
                               static_cast<std::int32_t>(sp.feature_count))
                        .const_memory_span(),
                    exec);
            }
            if (pool.total_blocks() > 0U) {
                (void)pool.store(key, item_features, consumed,
                                 [&](MemorySpan dst, std::uint32_t start, std::uint32_t count) {
                                     copy_bytes_async(
                                         dst,
                                         full_out
                                             .slice(1, static_cast<std::int32_t>(start),
                                                    static_cast<std::int32_t>(count))
                                             .const_memory_span(),
                                         exec);
                                 });
            }
        }
        if (whole) { complete_in_dst.emplace(key, sp.dst_col); }
    }
}

void scatter_repeated_vector(const Tensor& vec_1d, const Tensor& cols, Tensor& embedding,
                             WorkspaceArena& ws, const ExecutionView& exec) {
    if (!cols.data || cols.ne[0] <= 0) { return; }
    auto scope           = ws.scope();
    const std::int32_t H = embedding.ne[0];
    const std::int32_t C = cols.ne[0];
    Tensor zero_ids      = ws.alloc_tensor(DType::I32, {C});
    zero_device_bytes_kernel_async(zero_ids.memory_span(), exec);
    Tensor rep_3d = ws.alloc_tensor(DType::BF16, {H, 1, C});
    Tensor src_3d(vec_1d.memory_span(), DType::BF16, {H, 1, 1});
    ops::gather_batch_rows(src_3d, zero_ids, rep_3d, exec);
    Tensor rep_2d = rep_3d.view({H, C});
    ops::scatter(rep_2d, cols, embedding, exec);
}

} // namespace

std::shared_ptr<model::MultimodalPreprocessor>
make_deepseek_v41_multimodal_preprocessor(const DeepSeekV41Config& cfg,
                                          const DeepSeekV41ContextLayout& layout,
                                          std::shared_ptr<const text::Tokenizer> tokenizer,
                                          vision::VisionItemStore store,
                                          std::size_t media_cache_bytes,
                                          std::uint32_t max_vision_unit_tokens,
                                          const models::vision::VisionOutputPool* pool) {
    if (!cfg.vision.has_value()) {
        throw std::invalid_argument("DeepSeek-V4.1 config has no vision component");
    }
    return std::make_shared<vision::VisionPreprocessor>(
        cfg.vision_processor, layout.compiled.block_tokens, std::move(tokenizer), std::move(store),
        media_cache_bytes, max_vision_unit_tokens, pool);
}

void DeepSeekVisionChunk::inject(Tensor& embedding, const Tensor& image_start,
                                 const Tensor& image_newline, const Tensor& image_end,
                                 WorkspaceArena& ws, const ExecutionView& exec) const {
    if (!has_vision_tokens()) { return; }
    if (image_features.data && image_cols.data && image_cols.ne[0] > 0) {
        ops::scatter(image_features, image_cols, embedding, exec);
    }
    scatter_repeated_vector(image_start, start_cols, embedding, ws, exec);
    scatter_repeated_vector(image_newline, newline_cols, embedding, ws, exec);
    scatter_repeated_vector(image_end, end_cols, embedding, ws, exec);
}

DeepSeekVisionRunner::DeepSeekVisionRunner(const DeepSeekV41Config& cfg,
                                           const DeepSeekV41Weights& weights,
                                           vision::VisionItemStore store,
                                           const model::RankIdentity& rank,
                                           models::vision::VisionOutputPool* pool,
                                           VisionStagingRing* ring, comm::CollectiveGroup* tp,
                                           comm::CollectiveGroup* pcp)
    : hidden_(static_cast<std::int32_t>(cfg.text.hidden_size)),
      is_stage0_(rank.pp.rank == 0U),
      store_(std::move(store)),
      pool_(pool),
      ring_(ring),
      tp_(rank.tp.size > 1U && rank.pcp.rank == 0U ? tp : nullptr),
      pcp_(rank.pcp.size > 1U ? pcp : nullptr) {
    if (!is_stage0_) { return; }
    if ((rank.tp.size > 1U && !tp) || (rank.pcp.size > 1U && !pcp)) {
        throw std::invalid_argument("Missing DeepSeek-V4.1 vision broadcast group");
    }
    if (rank.tp.rank == 0U && rank.pcp.rank == 0U) {
        if (!ring_ || !pool_ || !weights.vision || !cfg.vision ||
            pool_->bytes_per_feature() !=
                static_cast<std::size_t>(cfg.text.hidden_size) * sizeof(std::uint16_t)) {
            throw std::invalid_argument(
                "Missing DeepSeek-V4.1 vision encoder weights, staging ring or output pool");
        }
        encoder_.emplace(*cfg.vision, *weights.vision);
    }
}

std::size_t DeepSeekVisionRunner::workspace_bytes(std::uint32_t max_unit_features,
                                                  std::uint32_t max_tokens) const {
    return workspace_bytes(hidden_, encoder_ ? &*encoder_ : nullptr, max_unit_features, max_tokens);
}

std::size_t DeepSeekVisionRunner::workspace_bytes(std::int32_t hidden,
                                                  const DeepSeekVisionEncoder* encoder,
                                                  std::uint32_t max_unit_features,
                                                  std::uint32_t max_tokens) {
    if (max_tokens == 0U && max_unit_features == 0U) { return 0U; }
    SizingArena ws;
    const auto n = static_cast<std::int32_t>(max_tokens);
    if (n > 0) {
        (void)ws.alloc_tensor(DType::BF16, {hidden, n}); // image_features
        (void)ws.alloc_tensor(DType::I32, {n});          // all cols packed
        (void)ws.alloc_tensor(DType::U8, {n});           // image_mask
    }
    if (encoder && max_unit_features > 0U) {
        auto sc = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {hidden, static_cast<std::int32_t>(max_unit_features)});
        (void)ws.alloc_bytes(encoder->workspace_bytes(max_unit_features));
    }
    if (n > 0) {
        auto isc = ws.scope();
        (void)ws.alloc_tensor(DType::I32, {n});
        (void)ws.alloc_tensor(DType::BF16, {hidden, 1, n});
    }
    return ws.peak_bytes();
}

DeepSeekVisionChunk DeepSeekVisionRunner::prepare(std::span<const model::SequenceStepWork> rows,
                                                  MemorySpan column_staging, WorkspaceArena& ws,
                                                  const ExecutionView& exec) {
    if (!is_stage0_) { return {}; }

    std::size_t total_tokens = 0U;
    bool any_slice           = false;
    for (const auto& row : rows) {
        total_tokens += row.input_tokens.size();
        if (!row.multimodal_slices.empty()) { any_slice = true; }
    }
    if (!any_slice || total_tokens == 0U) { return {}; }

    std::vector<ImageFeatureSpan> spans;
    std::vector<std::int32_t> image_cols;
    std::vector<std::int32_t> start_cols;
    std::vector<std::int32_t> newline_cols;
    std::vector<std::int32_t> end_cols;
    std::vector<std::uint8_t> image_mask(total_tokens, 0U);
    bool any_hit = false;

    std::size_t row_base = 0U;
    for (const auto& row : rows) {
        const auto n = static_cast<std::uint32_t>(row.input_tokens.size());
        for (const auto& sl : row.multimodal_slices) {
            const auto begin = std::max(sl.token_position, row.token_offset);
            const auto end   = std::min(sl.token_position + sl.token_count, row.token_offset + n);
            if (begin >= end) { continue; }
            any_hit = true;

            const std::uint32_t total_img_feats = sl.grid_h * sl.grid_w;
            bool in_run                         = false;
            std::uint32_t run_feat_begin        = 0U;
            std::uint32_t run_feat_count        = 0U;
            std::uint32_t run_dst_col           = 0U;

            auto flush_run = [&]() {
                if (in_run && run_feat_count > 0U) {
                    spans.push_back({&sl, run_feat_begin, run_feat_count, total_img_feats,
                                     run_dst_col});
                }
                in_run         = false;
                run_feat_count = 0U;
            };

            for (std::uint32_t pos = begin; pos < end; ++pos) {
                const auto tok = vision::image_token_at(sl, pos);
                if (!tok.image_mask) {
                    flush_run();
                    continue;
                }
                const auto col = static_cast<std::int32_t>(row_base + (pos - row.token_offset));
                image_mask[static_cast<std::size_t>(col)] = 1U;
                switch (tok.token_type) {
                case vision::TokenType::Image:
                    if (!in_run || tok.feature_index != run_feat_begin + run_feat_count) {
                        flush_run();
                        in_run         = true;
                        run_feat_begin = tok.feature_index;
                        run_feat_count = 1U;
                        run_dst_col    = static_cast<std::uint32_t>(image_cols.size());
                    } else {
                        ++run_feat_count;
                    }
                    image_cols.push_back(col);
                    break;
                case vision::TokenType::ImageStart:
                    flush_run();
                    start_cols.push_back(col);
                    break;
                case vision::TokenType::ImageNewLine:
                    flush_run();
                    newline_cols.push_back(col);
                    break;
                case vision::TokenType::ImageEnd:
                    flush_run();
                    end_cols.push_back(col);
                    break;
                case vision::TokenType::Text:
                    flush_run();
                    break;
                }
            }
            flush_run();
        }
        row_base += n;
    }

    if (!any_hit) { return {}; }

    DeepSeekVisionChunk out{};
    out.image_mask_host = std::move(image_mask);

    const auto n_img   = static_cast<std::int32_t>(image_cols.size());
    const auto n_start = static_cast<std::int32_t>(start_cols.size());
    const auto n_nl    = static_cast<std::int32_t>(newline_cols.size());
    const auto n_end   = static_cast<std::int32_t>(end_cols.size());
    const auto n_all   = n_img + n_start + n_nl + n_end;

    const std::size_t cols_bytes = static_cast<std::size_t>(n_all) * sizeof(std::int32_t);
    const std::size_t mask_off   = (cols_bytes + 63U) & ~std::size_t{63U};
    if (column_staging.bytes < mask_off + total_tokens) {
        throw std::logic_error("DeepSeekVisionRunner: staging buffer too small for vision cols/mask");
    }

    auto* col_ptr = reinterpret_cast<std::int32_t*>(column_staging.data);
    std::copy(image_cols.begin(), image_cols.end(), col_ptr);
    std::copy(start_cols.begin(), start_cols.end(), col_ptr + n_img);
    std::copy(newline_cols.begin(), newline_cols.end(), col_ptr + n_img + n_start);
    std::copy(end_cols.begin(), end_cols.end(), col_ptr + n_img + n_start + n_nl);
    std::memcpy(column_staging.data + mask_off, out.image_mask_host.data(), total_tokens);

    Tensor all_cols = ws.alloc_tensor(DType::I32, {n_all});
    copy_bytes_async(all_cols.memory_span(), column_staging.subspan(0, cols_bytes), exec);

    out.image_mask_dev = ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(total_tokens)});
    copy_bytes_async(out.image_mask_dev.memory_span(),
                     column_staging.subspan(mask_off, total_tokens), exec);

    if (n_img > 0) {
        out.image_cols     = all_cols.slice(0, 0, n_img);
        out.image_features = ws.alloc_tensor(DType::BF16, {hidden_, n_img});
        if (encoder_) {
            encode_feature_spans(spans, out.image_features, store_, *encoder_, *pool_, *ring_, ws,
                                 exec);
        }
        for (auto* group : {tp_, pcp_}) {
            if (group != nullptr) {
                group->enqueue({comm::Collective::Broadcast, out.image_features.dtype,
                                static_cast<std::size_t>(out.image_features.numel()),
                                comm::Reduction::Sum, 0U},
                               out.image_features.const_memory_span(),
                               out.image_features.memory_span(), &exec);
            }
        }
    }
    if (n_start > 0) { out.start_cols = all_cols.slice(0, n_img, n_start); }
    if (n_nl > 0) { out.newline_cols = all_cols.slice(0, n_img + n_start, n_nl); }
    if (n_end > 0) { out.end_cols = all_cols.slice(0, n_img + n_start + n_nl, n_end); }

    return out;
}

} // namespace ninfer::models::deepseek_v41
