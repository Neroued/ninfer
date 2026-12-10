#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5 {

std::uint64_t VisionItemStore::insert(VisionEncodedCacheEntry entry) {
    std::lock_guard lk(mu_);
    const std::uint64_t h = next_handle_++;
    entries_.emplace(h, std::move(entry));
    return h;
}

VisionEncodedCacheEntry* VisionItemStore::find(std::uint64_t handle) {
    std::lock_guard lk(mu_);
    auto it = entries_.find(handle);
    return it == entries_.end() ? nullptr : &it->second;
}

void VisionItemStore::associate_sequence(context::SequenceId seq_id, std::uint64_t handle) {
    std::lock_guard lk(mu_);
    seq_handles_[seq_id].push_back(handle);
}

void VisionItemStore::release_sequence(context::SequenceId seq_id) {
    std::lock_guard lk(mu_);
    auto it = seq_handles_.find(seq_id);
    if (it == seq_handles_.end()) { return; }
    for (auto h : it->second) { entries_.erase(h); }
    seq_handles_.erase(it);
}

VisionPrefillArtifacts Qwen35StepExecutor::prepare_vision_and_mrope(
    const GpuStepContext& ctx, const std::vector<std::size_t>& active_indices,
    const std::vector<std::int32_t>& h_cu, std::int32_t S, std::int32_t N, std::int32_t H,
    bool any_mrope, bool adp_zero_local, bool use_adp) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    const auto& rid  = st.topo.rank(st.config.rank);

    std::vector<std::int32_t> h_pos_3d;
    if (any_mrope && N > 0) {
        h_pos_3d.resize(static_cast<std::size_t>(N) * 3U, 0);
        for (std::int32_t s = 0; s < S; ++s) {
            const auto& w       = cmd.work[active_indices[static_cast<std::size_t>(s)]];
            const std::int32_t b0 = h_cu[static_cast<std::size_t>(s)];
            const std::int32_t n  = h_cu[static_cast<std::size_t>(s + 1)] - b0;
            const VisionEncodedCacheEntry* mrope_src = nullptr;
            if (!w.multimodal_slices.empty()) {
                for (const auto& sl : w.multimodal_slices) {
                    if (auto* ent = st.vision_store.find(sl.media_handle);
                        ent != nullptr && !ent->mrope_positions.empty()) {
                        mrope_src = ent;
                        break;
                    }
                }
            }
            for (std::int32_t i = 0; i < n; ++i) {
                const std::uint32_t lp = w.token_offset + static_cast<std::uint32_t>(i);
                const std::size_t col  = static_cast<std::size_t>(b0 + i);
                if (mrope_src != nullptr && lp < mrope_src->seq_len) {
                    const std::size_t slen = mrope_src->seq_len;
                    h_pos_3d[0 * N + col]  = mrope_src->mrope_positions[0 * slen + lp];
                    h_pos_3d[1 * N + col]  = mrope_src->mrope_positions[1 * slen + lp];
                    h_pos_3d[2 * N + col]  = mrope_src->mrope_positions[2 * slen + lp];
                } else {
                    const std::int32_t p = static_cast<std::int32_t>(lp) +
                                           (w.mrope.enabled ? w.mrope.t_delta : 0);
                    h_pos_3d[0 * N + col] = p;
                    h_pos_3d[1 * N + col] = p;
                    h_pos_3d[2 * N + col] = p;
                }
            }
        }
    }

    // Encode any Vision slices intersecting this Prefill chunk (Stage 0 only).
    // Under TP/PCP > 1, st.config.rank 0 encodes and broadcasts vis_feats_t to peer Stage-0 ranks!
    Tensor vis_feats_t{};
    Tensor vis_cols_t{};
    std::vector<std::int32_t> h_vis_cols;
    if (!adp_zero_local && st.weights.owns_embedding && st.model_cfg.vision.has_value()) {
        const bool is_vis_producer = (rid.tp.rank == 0U && rid.pcp.rank == 0U);
        struct VisCopy {
            const DeviceBuffer* src = nullptr;
            std::uint32_t src_col   = 0;
            std::uint32_t count     = 0;
        };
        std::vector<VisCopy> vcopies;
        for (std::int32_t s = 0; s < S; ++s) {
            const auto& w             = cmd.work[active_indices[static_cast<std::size_t>(s)]];
            const std::int32_t b0     = h_cu[static_cast<std::size_t>(s)];
            const std::uint32_t c_beg = w.token_offset;
            const std::uint32_t c_end =
                w.token_offset + static_cast<std::uint32_t>(w.input_tokens.size());
            for (const auto& sl : w.multimodal_slices) {
                const std::uint32_t ov_beg = std::max(c_beg, sl.token_position);
                const std::uint32_t ov_end =
                    std::min(c_end, sl.token_position + sl.token_count);
                if (ov_end <= ov_beg) { continue; }
                const std::uint32_t cnt = ov_end - ov_beg;
                for (std::uint32_t k = 0; k < cnt; ++k) {
                    h_vis_cols.push_back(b0 + static_cast<std::int32_t>((ov_beg - c_beg) + k));
                }
                if (is_vis_producer && st.vision_encoder != nullptr) {
                    auto* ent = st.vision_store.find(sl.media_handle);
                    if (ent == nullptr) { continue; }
                    st.vision_store.associate_sequence(w.seq_id, sl.media_handle);
                    if (!ent->encoded) {
                        auto batches = qwen::vision::build_encoder_batches(
                            std::span<const qwen::vision::PreparedVisionItem>(&ent->item, 1),
                            *st.model_cfg.vision);
                        ent->gpu_features = DeviceBuffer(
                            st.config.device_id,
                            static_cast<std::size_t>(H) * ent->item.feature_count * 2U);
                        std::size_t feat_off = 0;
                        for (const auto& vb : batches) {
                            auto vsc = ws.scope();
                            Tensor dst_t(
                                ent->gpu_features.span().subspan(
                                    feat_off * static_cast<std::size_t>(H) * 2U,
                                    static_cast<std::size_t>(vb.features) * H * 2U),
                                DType::BF16, {H, static_cast<std::int32_t>(vb.features)});
                            st.vision_encoder->encode(vb, dst_t, ws, exec);
                            feat_off += vb.features;
                        }
                        ent->encoded = true;
                    }
                    vcopies.push_back({&ent->gpu_features, ov_beg - sl.token_position, cnt});
                }
            }
        }
        if (!h_vis_cols.empty()) {
            const std::int32_t vf_n = static_cast<std::int32_t>(h_vis_cols.size());
            vis_feats_t = ws.alloc_tensor(DType::BF16, {H, vf_n});
            vis_cols_t  = ws.alloc_tensor(DType::I32, {vf_n});
            if (is_vis_producer) {
                std::size_t dst_col = 0;
                for (const auto& vc : vcopies) {
                    const std::size_t bytes =
                        static_cast<std::size_t>(vc.count) * static_cast<std::size_t>(H) * 2U;
                    copy_bytes_async(
                        vis_feats_t.memory_span().subspan(
                            dst_col * static_cast<std::size_t>(H) * 2U, bytes),
                        vc.src->span().subspan(
                            static_cast<std::size_t>(vc.src_col) * static_cast<std::size_t>(H) *
                                2U,
                            bytes),
                        exec);
                    dst_col += vc.count;
                }
            }
            if (st.comm_bindings.tp_group != nullptr && !use_adp) {
                group_broadcast(st.comm_bindings.tp_group, vis_feats_t, 0U, exec);
            }
            if (st.comm_bindings.pcp_group != nullptr) {
                group_broadcast(st.comm_bindings.pcp_group, vis_feats_t, 0U, exec);
            }
            copy_bytes(vis_cols_t.memory_span(),
                       ConstMemorySpan(reinterpret_cast<const std::byte*>(h_vis_cols.data()),
                                       h_vis_cols.size() * sizeof(std::int32_t),
                                       MemoryKind::Cpu),
                       exec);
        }
    }

    VisionPrefillArtifacts out{};
    out.h_pos_3d    = std::move(h_pos_3d);
    out.vis_feats_t = vis_feats_t;
    out.vis_cols_t  = vis_cols_t;
    return out;
}

namespace {

class Qwen35MultimodalPreprocessor final : public model::MultimodalPreprocessor {
public:
    Qwen35MultimodalPreprocessor(const Qwen35Config& model_cfg,
                                 const Qwen35ContextLayout& ctx_layout,
                                 std::shared_ptr<const text::Tokenizer> tok,
                                 VisionItemStore& vision_store)
        : model_cfg_(model_cfg),
          ctx_layout_(ctx_layout),
          tok_(std::move(tok)),
          vision_store_(vision_store) {
        auto resolve_tok = [&](std::string_view s, TokenId fallback) -> TokenId {
            const auto ids = tok_->encode(s);
            return ids.size() == 1U ? ids[0] : fallback;
        };
        vis_start_id_ = resolve_tok("<|vision_start|>", 248053);
        vis_end_id_   = resolve_tok("<|vision_end|>", 248054);
        img_pad_id_   = resolve_tok("<|image_pad|>", 248056);
        vid_pad_id_   = resolve_tok("<|video_pad|>", 248057);
    }

    model::MultimodalExpandResult expand(std::string_view rendered_prompt,
                                         std::span<const model::MediaInput> media) override {
        model::MultimodalExpandResult result{};
        if (!model_cfg_.vision.has_value() || media.empty()) { return result; }
        const auto& vcfg  = *model_cfg_.vision;
        const auto& vopts = model_cfg_.vision_preprocessor;

        std::vector<qwen::vision::PreparedVisionItem> items;
        items.reserve(media.size());
        for (const auto& ref : media) {
            const auto raw_bytes = qwen::vision::decode_media_uri(ref.uri);
            if (ref.kind == "video") {
                items.push_back(qwen::vision::preprocess_video_bytes(raw_bytes, vcfg, vopts));
            } else {
                items.push_back(qwen::vision::preprocess_image_bytes(raw_bytes, vcfg, vopts));
            }
        }

        std::vector<TokenId> expanded;
        std::vector<qwen::vision::MediaTokenRun> runs;
        std::vector<model::MultimodalSliceRef> slices;
        std::vector<context::MultimodalTag> tags;
        const std::uint32_t bt = ctx_layout_.compiled.block_tokens;

        std::size_t cursor = 0;
        for (std::size_t i = 0; i < items.size(); ++i) {
            const std::string marker = "<|vision_" + std::to_string(i) + "|>";
            const std::size_t pos    = rendered_prompt.find(marker, cursor);
            if (pos == std::string_view::npos) { break; }
            if (pos > cursor) {
                const auto seg = tok_->encode(rendered_prompt.substr(cursor, pos - cursor));
                expanded.insert(expanded.end(), seg.begin(), seg.end());
            }
            expanded.push_back(vis_start_id_);
            const std::uint32_t pad_begin = static_cast<std::uint32_t>(expanded.size());
            const TokenId pad_tok =
                (items[i].modality == qwen::vision::MediaModality::Video) ? vid_pad_id_
                                                                          : img_pad_id_;
            expanded.insert(expanded.end(), items[i].feature_count, pad_tok);
            expanded.push_back(vis_end_id_);

            runs.push_back({pad_begin, items[i].feature_count, static_cast<std::uint32_t>(i), 0U});
            slices.push_back(model::MultimodalSliceRef{
                .media_handle   = 0,
                .token_position = pad_begin,
                .token_count    = items[i].feature_count,
                .grid_t         = static_cast<std::uint32_t>(items[i].grid.temporal),
                .grid_h         = static_cast<std::uint32_t>(items[i].grid.height),
                .grid_w         = static_cast<std::uint32_t>(items[i].grid.width),
            });
            tags.push_back(context::MultimodalTag{pad_begin / bt, media[i].content_hash});
            cursor = pos + marker.size();
        }
        if (cursor < rendered_prompt.size()) {
            const auto seg = tok_->encode(rendered_prompt.substr(cursor));
            expanded.insert(expanded.end(), seg.begin(), seg.end());
        }

        const auto mrope = qwen::vision::compute_mrope_positions(
            static_cast<std::uint32_t>(expanded.size()), items, runs, vcfg);
        for (std::size_t i = 0; i < slices.size(); ++i) {
            VisionEncodedCacheEntry ent{};
            ent.item = std::move(items[i]);
            if (i == 0U) {
                ent.mrope_positions = mrope.positions;
                ent.seq_len         = static_cast<std::uint32_t>(expanded.size());
            }
            slices[i].media_handle = vision_store_.insert(std::move(ent));
        }

        result.expanded_tokens = std::move(expanded);
        result.mm_tags         = std::move(tags);
        result.slices          = std::move(slices);
        result.mrope = model::MRopeDelta{mrope.rope_delta, mrope.rope_delta, mrope.rope_delta, true};
        return result;
    }

private:
    const Qwen35Config& model_cfg_;
    const Qwen35ContextLayout& ctx_layout_;
    std::shared_ptr<const text::Tokenizer> tok_;
    VisionItemStore& vision_store_;
    TokenId vis_start_id_ = 248053;
    TokenId vis_end_id_   = 248054;
    TokenId img_pad_id_   = 248056;
    TokenId vid_pad_id_   = 248057;
};

} // namespace

std::unique_ptr<model::MultimodalPreprocessor>
make_qwen35_multimodal_preprocessor(const Qwen35Config& model_cfg,
                                    const Qwen35ContextLayout& ctx_layout,
                                    std::shared_ptr<const text::Tokenizer> tok,
                                    VisionItemStore& vision_store) {
    return std::make_unique<Qwen35MultimodalPreprocessor>(model_cfg, ctx_layout, std::move(tok),
                                                          vision_store);
}

} // namespace ninfer::models::qwen3_5
