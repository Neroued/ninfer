#include "qwen3_5/program/internal.h"

#include "common/qwen/vision/media_cache.h"
#include "ninfer/core/transfer.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5 {

namespace {

Hash128 resolve_slice_vision_key(const model::MultimodalSliceRef& sl) noexcept {
    if (sl.cache_key.lo != 0U || sl.cache_key.hi != 0U) { return sl.cache_key; }
    return Hash128{sl.media_handle, static_cast<std::uint64_t>(sl.temporal_index)};
}

} // namespace

VisionItemStore::VisionItemStore() : state_(std::make_shared<State>()) {}

std::shared_ptr<void> VisionItemStore::insert_batch(std::vector<VisionHostEntry> entries,
                                                    std::vector<std::uint64_t>& out_handles) {
    out_handles.clear();
    if (entries.empty()) { return {}; }
    out_handles.reserve(entries.size());
    {
        std::lock_guard lk(state_->mu);
        for (auto& ent : entries) {
            const std::uint64_t h = state_->next_handle++;
            state_->entries.emplace(h, std::make_shared<const VisionHostEntry>(std::move(ent)));
            out_handles.push_back(h);
        }
    }
    struct Guard {
        std::weak_ptr<State> weak_state;
        std::vector<std::uint64_t> handles;
        Guard(std::weak_ptr<State> st, std::vector<std::uint64_t> hs)
            : weak_state(std::move(st)), handles(std::move(hs)) {}
        Guard(const Guard&)            = delete;
        Guard& operator=(const Guard&) = delete;
        ~Guard() {
            if (auto st = weak_state.lock()) {
                std::lock_guard lk(st->mu);
                for (const std::uint64_t h : handles) { st->entries.erase(h); }
            }
        }
    };
    return std::make_shared<Guard>(state_, out_handles);
}

std::shared_ptr<const VisionHostEntry> VisionItemStore::find(std::uint64_t handle) const {
    if (handle == 0U) { return {}; }
    std::lock_guard lk(state_->mu);
    auto it = state_->entries.find(handle);
    return it == state_->entries.end() ? std::shared_ptr<const VisionHostEntry>{} : it->second;
}

std::size_t VisionItemStore::size() const {
    std::lock_guard lk(state_->mu);
    return state_->entries.size();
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
            const auto& w         = cmd.work[active_indices[static_cast<std::size_t>(s)]];
            const std::int32_t b0 = h_cu[static_cast<std::size_t>(s)];
            const std::int32_t n  = h_cu[static_cast<std::size_t>(s + 1)] - b0;
            std::shared_ptr<const VisionHostEntry> mrope_src;
            if (w.mrope.host_positions_handle != 0U) {
                if (auto ent = st.vision_store.find(w.mrope.host_positions_handle);
                    ent != nullptr && !ent->mrope_positions.empty()) {
                    mrope_src = std::move(ent);
                }
            }
            if (mrope_src == nullptr && !w.multimodal_slices.empty()) {
                for (const auto& sl : w.multimodal_slices) {
                    if (auto ent = st.vision_store.find(sl.media_handle);
                        ent != nullptr && !ent->mrope_positions.empty()) {
                        mrope_src = std::move(ent);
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

    // Encode any Vision slices intersecting this Prefill chunk into Stage-0 VisionOutputPool.
    // Under TP/PCP > 1, Stage-0 producer (tp.rank==0 && pcp.rank==0) encodes/gathers and broadcasts vis_feats_t.
    Tensor vis_feats_t{};
    std::vector<std::int32_t> h_vis_cols;
    if (!adp_zero_local && st.weights.owns_embedding && st.model_cfg.vision.has_value()) {
        const bool is_vis_producer =
            (rid.tp.rank == 0U && rid.pcp.rank == 0U && st.vision_encoder != nullptr &&
             st.vision_output_pool.has_value());
        struct VisGatherCopy {
            std::vector<std::uint32_t> blocks;
            std::uint32_t src_col = 0;
            std::uint32_t count   = 0;
        };
        struct VisEncodeMiss {
            qwen::vision::VisionEncoderBatch batch;
            std::vector<std::uint32_t> blocks;
            std::uint32_t feature_count = 0;
            std::size_t staging_bytes   = 0;
        };
        std::vector<VisGatherCopy> vcopies;
        std::vector<VisEncodeMiss> misses;
        std::size_t total_staging_bytes = 0U;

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
                if (is_vis_producer) {
                    const Hash128 key = resolve_slice_vision_key(sl);
                    auto acq          = st.vision_output_pool->acquire_or_lookup(key, sl.token_count);
                    if (!acq.cache_hit) {
                        const auto ent = st.vision_store.find(sl.media_handle);
                        if (ent == nullptr || ent->item == nullptr) {
                            throw std::runtime_error(
                                "Qwen35 vision cache miss without resident host VisionHostEntry");
                        }
                        auto vb = qwen::vision::build_unit_encoder_batch(
                            *ent->item, sl.temporal_index, *st.model_cfg.vision);
                        const std::size_t req_stage =
                            align_up(st.vision_encoder->staging_bytes(vb.patches, 1U), 256U);
                        total_staging_bytes += req_stage;
                        misses.push_back(VisEncodeMiss{
                            .batch         = std::move(vb),
                            .blocks        = acq.blocks,
                            .feature_count = sl.token_count,
                            .staging_bytes = req_stage,
                        });
                    }
                    vcopies.push_back(VisGatherCopy{
                        .blocks  = std::move(acq.blocks),
                        .src_col = ov_beg - sl.token_position,
                        .count   = cnt,
                    });
                }
            }
        }

        // 1. Encode all cache misses inside a temporary ws scope using disjoint per-unit pinned staging
        //    (zero host-device sync, zero DMA aliasing), then scatter async D2D into paged pool blocks.
        if (is_vis_producer && !misses.empty()) {
            auto& slot_stage = st.slot_vision_staging_pinned[cmd.flight_slot];
            if (slot_stage.size() < total_staging_bytes) {
                slot_stage = PinnedHostBuffer(total_staging_bytes);
            }
            const std::size_t feat_bytes = static_cast<std::size_t>(H) * 2U;
            const std::uint32_t blk_f    = st.vision_output_pool->block_features();
            std::size_t stage_off        = 0U;
            auto enc_scope               = ws.scope();
            for (const auto& m : misses) {
                auto unit_scope = ws.scope();
                Tensor unit_out =
                    ws.alloc_tensor(DType::BF16, {H, static_cast<std::int32_t>(m.feature_count)});
                MemorySpan stage_sp = slot_stage.span().subspan(stage_off, m.staging_bytes);
                stage_off += m.staging_bytes;
                st.vision_encoder->encode(m.batch, unit_out, ws, stage_sp, exec);

                std::uint32_t rem   = m.feature_count;
                std::uint32_t src_f = 0U;
                for (std::uint32_t bi = 0U; bi < m.blocks.size() && rem > 0U; ++bi) {
                    const std::uint32_t take = std::min(rem, blk_f);
                    const std::size_t bytes  = static_cast<std::size_t>(take) * feat_bytes;
                    copy_bytes_async(
                        st.vision_output_pool->block_span(m.blocks[bi]).subspan(0U, bytes),
                        unit_out.const_memory_span().subspan(
                            static_cast<std::size_t>(src_f) * feat_bytes, bytes),
                        exec);
                    src_f += take;
                    rem -= take;
                }
            }
        }

        // 2. Gather overlapping features from paged VisionOutputPool blocks into vis_feats_t (async D2D).
        if (!h_vis_cols.empty()) {
            const std::int32_t vf_n = static_cast<std::int32_t>(h_vis_cols.size());
            vis_feats_t             = ws.alloc_tensor(DType::BF16, {H, vf_n});
            if (is_vis_producer) {
                const std::size_t feat_bytes = static_cast<std::size_t>(H) * 2U;
                const std::uint32_t blk_f    = st.vision_output_pool->block_features();
                std::uint32_t dst_col        = 0U;
                for (const auto& vc : vcopies) {
                    std::uint32_t cur_src = vc.src_col;
                    std::uint32_t rem     = vc.count;
                    while (rem > 0U) {
                        const std::uint32_t bi     = cur_src / blk_f;
                        const std::uint32_t in_blk = cur_src % blk_f;
                        const std::uint32_t take   = std::min(rem, blk_f - in_blk);
                        const std::size_t bytes    = static_cast<std::size_t>(take) * feat_bytes;
                        copy_bytes_async(
                            vis_feats_t.memory_span().subspan(
                                static_cast<std::size_t>(dst_col) * feat_bytes, bytes),
                            st.vision_output_pool->const_block_span(vc.blocks[bi])
                                .subspan(static_cast<std::size_t>(in_blk) * feat_bytes, bytes),
                            exec);
                        cur_src += take;
                        dst_col += take;
                        rem -= take;
                    }
                }
            }
            if (st.comm_bindings.tp_group != nullptr && !use_adp) {
                group_broadcast(st.comm_bindings.tp_group, vis_feats_t, 0U, exec);
            }
            if (st.comm_bindings.pcp_group != nullptr) {
                group_broadcast(st.comm_bindings.pcp_group, vis_feats_t, 0U, exec);
            }
        }
    }

    VisionPrefillArtifacts out{};
    out.h_pos_3d    = std::move(h_pos_3d);
    out.vis_feats_t = vis_feats_t;
    out.h_vis_cols  = std::move(h_vis_cols);
    return out;
}

namespace {

class Qwen35MultimodalPreprocessor final : public model::MultimodalPreprocessor {
public:
    Qwen35MultimodalPreprocessor(const Qwen35Config& model_cfg,
                                 const Qwen35ContextLayout& ctx_layout,
                                 std::shared_ptr<const text::Tokenizer> tok,
                                 VisionItemStore& vision_store,
                                 std::size_t media_cache_bytes,
                                 std::uint32_t max_vision_unit_tokens)
        : model_cfg_(model_cfg),
          ctx_layout_(ctx_layout),
          tok_(std::move(tok)),
          vision_store_(vision_store),
          media_cache_(media_cache_bytes),
          options_hash_(model_cfg.vision.has_value()
                            ? qwen::vision::hash_vision_options(*model_cfg.vision,
                                                                model_cfg.vision_preprocessor)
                            : Hash128{}),
          max_unit_tokens_(max_vision_unit_tokens) {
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
        const std::uint32_t m2 = vcfg.spatial_merge_size * vcfg.spatial_merge_size;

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
            const std::uint32_t frame_features = item->grid.patches_per_frame() / m2;
            if (max_unit_tokens_ > 0U && frame_features > max_unit_tokens_) {
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    "MediaBudgetExceeded: single vision unit requires " +
                        std::to_string(frame_features) +
                        " tokens, exceeding max_vision_unit_tokens=" +
                        std::to_string(max_unit_tokens_) +
                        " (use a smaller resolution or increase --vision-memory-budget)",
                    {}, RequestErrorSource::Frontend);
            }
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
                const bool is_vid      = (p == p_vid && p != p_img);
                const std::size_t plen = is_vid ? kVid.size() : kImg.size();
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

            std::vector<text::ByteSpan> seg_lits;
            for (const auto& sp : input.literal_spans) {
                if (sp.end <= seg_begin) continue;
                if (sp.begin >= seg_end) break;
                const std::size_t b = std::max(sp.begin, seg_begin) - seg_begin;
                const std::size_t e = std::min(sp.end, seg_end) - seg_begin;
                if (b < e) seg_lits.push_back(text::ByteSpan{b, e});
            }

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
                std::vector<std::size_t> seg_cuts;
                for (const auto cut : input.segment_boundaries) {
                    if (seg_begin < cut && cut < seg_end) seg_cuts.push_back(cut - seg_begin);
                }
                const auto bres = tok_->encode_segmented_with_boundaries(
                    seg, seg_sem_offsets, seg_cuts, {}, seg_lits);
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

            const auto& item            = *items[ph.media_index];
            const std::uint32_t pad_beg = static_cast<std::uint32_t>(expanded.size());
            const TokenId pad_tok =
                (item.modality == qwen::vision::MediaModality::Video) ? vid_pad_id_ : img_pad_id_;
            expanded.insert(expanded.end(), item.feature_count, pad_tok);

            const std::uint32_t num_frames =
                static_cast<std::uint32_t>(std::max<std::int32_t>(1, item.grid.temporal));
            const std::uint32_t frame_features = item.grid.patches_per_frame() / m2;
            const auto mod_u32                 = static_cast<std::uint32_t>(item.modality);
            for (std::uint32_t t = 0U; t < num_frames; ++t) {
                const std::uint32_t unit_beg = pad_beg + t * frame_features;
                Hasher128 kh;
                kh.update(std::string_view("qwen35.vis.unit.v1"));
                kh.update_value(input.media[ph.media_index].content_hash.lo);
                kh.update_value(input.media[ph.media_index].content_hash.hi);
                kh.update_value(mod_u32);
                kh.update_value(options_hash_.lo);
                kh.update_value(options_hash_.hi);
                kh.update_value(t);
                const Hash128 unit_key = kh.finish();

                runs.push_back({unit_beg, frame_features,
                                static_cast<std::uint32_t>(ph.media_index), t});
                slices.push_back(model::MultimodalSliceRef{
                    .media_handle   = 0,
                    .cache_key      = unit_key,
                    .temporal_index = t,
                    .token_position = unit_beg,
                    .token_count    = frame_features,
                    .grid_t         = 1U,
                    .grid_h         = static_cast<std::uint32_t>(item.grid.height),
                    .grid_w         = static_cast<std::uint32_t>(item.grid.width),
                });
            }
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

        std::vector<VisionHostEntry> host_entries;
        host_entries.reserve(slices.size() + 1U);
        for (std::size_t i = 0; i < slices.size(); ++i) {
            VisionHostEntry ent{};
            ent.item = items[runs[i].item_index];
            host_entries.push_back(std::move(ent));
        }
        {
            VisionHostEntry mrope_ent{};
            mrope_ent.mrope_positions = std::move(mrope.positions);
            mrope_ent.seq_len         = static_cast<std::uint32_t>(expanded.size());
            host_entries.push_back(std::move(mrope_ent));
        }
        std::vector<std::uint64_t> handles;
        result.host_guard = vision_store_.insert_batch(std::move(host_entries), handles);
        for (std::size_t i = 0; i < slices.size(); ++i) {
            slices[i].media_handle = handles[i];
        }
        const std::uint64_t mrope_handle = handles.back();

        result.expanded_tokens = std::move(expanded);
        result.mm_tags         = std::move(tags);
        result.slices          = std::move(slices);
        result.mrope           = model::MRopeDelta{
            mrope.rope_delta, mrope.rope_delta, mrope.rope_delta, true, mrope_handle};
        return result;
    }

private:
    const Qwen35Config& model_cfg_;
    const Qwen35ContextLayout& ctx_layout_;
    std::shared_ptr<const text::Tokenizer> tok_;
    VisionItemStore& vision_store_;
    qwen::vision::MediaPreprocessCache media_cache_;
    Hash128 options_hash_{};
    std::uint32_t max_unit_tokens_ = 0U;
    TokenId img_pad_id_            = 248056;
    TokenId vid_pad_id_            = 248057;
};

} // namespace

std::unique_ptr<model::MultimodalPreprocessor>
make_qwen35_multimodal_preprocessor(const Qwen35Config& model_cfg,
                                    const Qwen35ContextLayout& ctx_layout,
                                    std::shared_ptr<const text::Tokenizer> tok,
                                    VisionItemStore& vision_store,
                                    std::size_t media_cache_bytes,
                                    std::uint32_t max_vision_unit_tokens) {
    return std::make_unique<Qwen35MultimodalPreprocessor>(model_cfg, ctx_layout, std::move(tok),
                                                          vision_store, media_cache_bytes,
                                                          max_vision_unit_tokens);
}

} // namespace ninfer::models::qwen3_5
