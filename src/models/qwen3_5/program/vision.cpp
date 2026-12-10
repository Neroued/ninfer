#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "common/qwen/vision/media_cache.h"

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
                            std::span<const qwen::vision::PreparedVisionItem>(ent->item.get(), 1),
                            *st.model_cfg.vision);
                        ent->gpu_features = DeviceBuffer(
                            st.config.device_id,
                            static_cast<std::size_t>(H) * ent->item->feature_count * 2U);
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
                                 VisionItemStore& vision_store,
                                 std::size_t media_cache_bytes)
        : model_cfg_(model_cfg),
          ctx_layout_(ctx_layout),
          tok_(std::move(tok)),
          vision_store_(vision_store),
          media_cache_(media_cache_bytes),
          options_hash_(model_cfg.vision.has_value()
                            ? qwen::vision::hash_vision_options(*model_cfg.vision,
                                                                model_cfg.vision_preprocessor)
                            : Hash128{}) {
        auto resolve_tok = [&](std::string_view str, TokenId fallback) -> TokenId {
            const auto ids = tok_->encode(str);
            return ids.size() == 1U ? ids[0] : fallback;
        };
        img_pad_id_ = resolve_tok("<|image_pad|>", 248056);
        vid_pad_id_ = resolve_tok("<|video_pad|>", 248057);
    }

    model::MultimodalExpandResult expand(const model::MultimodalExpandInput& input) override {
        model::MultimodalExpandResult result{};
        if (!model_cfg_.vision.has_value() || input.media.empty()) { return result; }
        const auto& vcfg  = *model_cfg_.vision;
        const auto& vopts = model_cfg_.vision_preprocessor;

        // 1. Fetch or build preprocessed BF16 patches via bounded LRU + Singleflight cache.
        std::vector<std::shared_ptr<const qwen::vision::PreparedVisionItem>> items;
        items.reserve(input.media.size());
        for (const auto& ref : input.media) {
            const auto modality = (ref.kind == "video") ? qwen::vision::MediaModality::Video
                                                        : qwen::vision::MediaModality::Image;
            const qwen::vision::MediaCacheKey key{ref.content_hash, modality, options_hash_};
            auto item = media_cache_.get_or_build(key, [&]() -> qwen::vision::PreparedVisionItem {
                const auto raw_bytes = qwen::vision::decode_media_uri(ref.uri);
                if (modality == qwen::vision::MediaModality::Video) {
                    return qwen::vision::preprocess_video_bytes(raw_bytes, vcfg, vopts);
                }
                return qwen::vision::preprocess_image_bytes(raw_bytes, vcfg, vopts);
            });
            items.push_back(std::move(item));
        }

        // 2. Resolve template-level media placeholders (strictly outside literal_spans).
        std::vector<model::MediaPlaceholder> placeholders;
        if (!input.placeholders.empty()) {
            placeholders.assign(input.placeholders.begin(), input.placeholders.end());
        } else {
            // Fallback for direct L2 callers: locate template-only <|image_pad|>/<|video_pad|>.
            constexpr std::string_view kImg = "<|image_pad|>";
            constexpr std::string_view kVid = "<|video_pad|>";
            const std::string_view src      = input.rendered_prompt;
            for (std::size_t pos = 0; pos < src.size() && placeholders.size() < input.media.size();) {
                const auto p_img = src.find(kImg, pos);
                const auto p_vid = src.find(kVid, pos);
                const auto p     = std::min(p_img, p_vid);
                if (p == std::string_view::npos) break;
                const bool is_vid        = (p == p_vid && p != p_img);
                const std::size_t plen   = is_vid ? kVid.size() : kImg.size();
                if (!text::overlaps(input.literal_spans, p, p + plen)) {
                    placeholders.push_back(model::MediaPlaceholder{
                        p, p + plen, placeholders.size(), is_vid});
                }
                pos = p + plen;
            }
        }
        if (placeholders.size() != input.media.size()) {
            throw std::invalid_argument(
                "multimodal expansion placeholder count does not match media input count");
        }
        std::sort(placeholders.begin(), placeholders.end(),
                  [](const model::MediaPlaceholder& a, const model::MediaPlaceholder& b) {
                      return a.byte_begin < b.byte_begin;
                  });

        // 3. Single-pass literal_spans-protected segmented tokenization + semantic boundary mapping.
        const std::uint32_t bt = std::max(1U, ctx_layout_.compiled.block_tokens);
        std::vector<TokenId> expanded;
        std::vector<context::MultimodalTag> tags;
        std::vector<model::MultimodalSliceRef> slices;
        std::vector<qwen::vision::MediaTokenRun> runs;
        result.semantic_token_boundaries.assign(input.semantic_byte_boundaries.size(), 0U);
        std::vector<bool> sem_resolved(input.semantic_byte_boundaries.size(), false);

        auto encode_segment = [&](std::size_t seg_begin, std::size_t seg_end) {
            const std::size_t base_tok = expanded.size();
            if (seg_begin > seg_end || seg_end > input.rendered_prompt.size()) return;
            const std::string_view seg =
                input.rendered_prompt.substr(seg_begin, seg_end - seg_begin);

            // Slice & shift literal_spans into segment-local coordinates.
            std::vector<text::ByteSpan> seg_lits;
            for (const auto& sp : input.literal_spans) {
                if (sp.end <= seg_begin) continue;
                if (sp.begin >= seg_end) break;
                const std::size_t b = std::max(sp.begin, seg_begin) - seg_begin;
                const std::size_t e = std::min(sp.end, seg_end) - seg_begin;
                if (b < e) seg_lits.push_back(text::ByteSpan{b, e});
            }

            // Collect semantic byte boundaries that fall inside [seg_begin, seg_end].
            std::vector<std::size_t> seg_sem_indices;
            std::vector<std::size_t> seg_sem_offsets;
            for (std::size_t si = 0; si < input.semantic_byte_boundaries.size(); ++si) {
                if (sem_resolved[si]) continue;
                const std::size_t sb = input.semantic_byte_boundaries[si];
                if (sb >= seg_begin && sb <= seg_end) {
                    seg_sem_indices.push_back(si);
                    seg_sem_offsets.push_back(sb - seg_begin);
                }
            }

            if (!seg.empty()) {
                const auto bres =
                    tok_->encode_with_boundaries(seg, seg_sem_offsets, {}, seg_lits);
                expanded.insert(expanded.end(), bres.input_ids.begin(), bres.input_ids.end());
                for (std::size_t k = 0; k < seg_sem_indices.size(); ++k) {
                    const std::size_t rel_tok =
                        (k < bres.boundaries.size())
                            ? bres.boundaries[k].exact_frontier.value_or(
                                  bres.boundaries[k].stable_frontier)
                            : bres.input_ids.size();
                    result.semantic_token_boundaries[seg_sem_indices[k]] =
                        static_cast<std::uint32_t>(base_tok + rel_tok);
                    sem_resolved[seg_sem_indices[k]] = true;
                }
            } else {
                for (std::size_t si : seg_sem_indices) {
                    result.semantic_token_boundaries[si] = static_cast<std::uint32_t>(base_tok);
                    sem_resolved[si]                     = true;
                }
            }
        };

        std::size_t cursor = 0;
        for (const auto& ph : placeholders) {
            if (ph.byte_begin < cursor || ph.byte_end > input.rendered_prompt.size() ||
                ph.media_index >= items.size()) {
                throw std::invalid_argument("invalid multimodal placeholder byte range");
            }
            encode_segment(cursor, ph.byte_begin);

            const auto& item             = *items[ph.media_index];
            const std::uint32_t pad_beg  = static_cast<std::uint32_t>(expanded.size());
            const TokenId pad_tok =
                (item.modality == qwen::vision::MediaModality::Video) ? vid_pad_id_ : img_pad_id_;
            expanded.insert(expanded.end(), item.feature_count, pad_tok);

            runs.push_back({pad_beg, item.feature_count,
                            static_cast<std::uint32_t>(ph.media_index), 0U});
            slices.push_back(model::MultimodalSliceRef{
                .media_handle   = 0,
                .token_position = pad_beg,
                .token_count    = item.feature_count,
                .grid_t         = static_cast<std::uint32_t>(item.grid.temporal),
                .grid_h         = static_cast<std::uint32_t>(item.grid.height),
                .grid_w         = static_cast<std::uint32_t>(item.grid.width),
            });
            tags.push_back(context::MultimodalTag{pad_beg / bt,
                                                  input.media[ph.media_index].content_hash});
            cursor = ph.byte_end;
        }
        encode_segment(cursor, input.rendered_prompt.size());
        for (std::size_t si = 0; si < sem_resolved.size(); ++si) {
            if (!sem_resolved[si]) {
                result.semantic_token_boundaries[si] = static_cast<std::uint32_t>(expanded.size());
            }
        }

        // 4. Compute 3D M-RoPE positions & attach zero-copy shared_ptr items to VisionItemStore.
        std::vector<qwen::vision::PreparedVisionItem> grid_meta;
        grid_meta.reserve(items.size());
        for (const auto& sp : items) {
            qwen::vision::PreparedVisionItem meta{};
            meta.modality           = sp->modality;
            meta.grid               = sp->grid;
            meta.patch_count        = sp->patch_count;
            meta.feature_count      = sp->feature_count;
            meta.features_per_patch = sp->features_per_patch;
            grid_meta.push_back(meta);
        }
        const auto mrope = qwen::vision::compute_mrope_positions(
            static_cast<std::uint32_t>(expanded.size()), grid_meta, runs, vcfg);

        for (std::size_t i = 0; i < slices.size(); ++i) {
            const std::size_t mi = runs[i].item_index;
            VisionEncodedCacheEntry ent{};
            ent.item = items[mi];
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
    qwen::vision::MediaPreprocessCache media_cache_;
    Hash128 options_hash_{};
    TokenId img_pad_id_ = 248056;
    TokenId vid_pad_id_ = 248057;
};

} // namespace

std::unique_ptr<model::MultimodalPreprocessor>
make_qwen35_multimodal_preprocessor(const Qwen35Config& model_cfg,
                                    const Qwen35ContextLayout& ctx_layout,
                                    std::shared_ptr<const text::Tokenizer> tok,
                                    VisionItemStore& vision_store,
                                    std::size_t media_cache_bytes) {
    return std::make_unique<Qwen35MultimodalPreprocessor>(model_cfg, ctx_layout, std::move(tok),
                                                          vision_store, media_cache_bytes);
}

} // namespace ninfer::models::qwen3_5
