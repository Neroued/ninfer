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

    if (!any_mrope) { return {}; }

    // Pack in lane order, retaining command order within each lane. Both the feature
    // columns and the [N,3] + [3,S] coordinate tables then have contiguous local views.
    const auto lanes = use_adp ? rid.adp.size : 1U;
    const auto local = use_adp ? rid.adp.rank : 0U;
    std::vector<std::vector<std::size_t>> rows(lanes);
    if (use_adp) {
        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
            rows[cmd.work[i].seq_id % lanes].push_back(i);
        }
    } else {
        rows[0] = active_indices;
    }
    if (rows[local].size() != static_cast<std::size_t>(S) || h_cu.back() != N ||
        (adp_zero_local && N != 0)) {
        throw std::invalid_argument("Qwen35: inconsistent ragged vision batch");
    }
    const bool producer = st.weights.owns_embedding && rid.tp.rank == 0U && rid.pcp.rank == 0U;
    std::vector<std::int32_t> h_pos_3d;
    {
        const auto length = [](const model::SequenceStepWork& w) {
            return w.kind == model::SequenceWorkKind::Prefill ? w.input_tokens.size() : 1U;
        };
        for (const auto& lane : rows) {
            std::size_t n = 0;
            for (auto idx : lane) { n += length(cmd.work[idx]); }
            const auto base = h_pos_3d.size();
            h_pos_3d.resize(base + 3 * (n + lane.size()));
            if (!producer) { continue; }
            std::size_t col = 0;
            for (std::size_t s = 0; s < lane.size(); ++s) {
                const auto& w = cmd.work[lane[s]];
                const auto& m = w.mrope;
                auto source   = st.vision_store.find(m.host_positions_handle);
                if (!source && !m.host_positions_handle) {
                    for (const auto& slice : w.multimodal_slices) {
                        auto entry = st.vision_store.find(slice.media_handle);
                        if (entry && !entry->mrope_positions.empty()) {
                            source = std::move(entry);
                            break;
                        }
                    }
                }
                if (((m.host_positions_handle || !w.multimodal_slices.empty()) && !source) ||
                    (source && (!source->seq_len ||
                                source->mrope_positions.size() != 3ULL * source->seq_len))) {
                    throw std::invalid_argument(
                        "Qwen35: missing or malformed M-RoPE prompt positions");
                }
                const std::array delta{m.t_delta, m.h_delta, m.w_delta};
                for (std::size_t a = 0; a < 3; ++a) {
                    const auto position = [&](std::size_t p) {
                        if (source && p < source->seq_len) {
                            return source->mrope_positions[a * source->seq_len + p];
                        }
                        return static_cast<std::int32_t>(p) + (m.enabled ? delta[a] : 0);
                    };
                    for (std::size_t i = 0; i < length(w); ++i) {
                        h_pos_3d[base + a * n + col + i] = position(w.token_offset + i);
                    }
                    h_pos_3d[base + 3 * (n + s) + a] =
                        w.token_offset ? position(w.token_offset - 1U) : 0;
                }
                col += length(w);
            }
        }
    }

    // Encode any Vision slices intersecting this Prefill chunk into Stage-0 VisionOutputPool.
    // Under TP/PCP > 1, Stage-0 producer (tp.rank==0 && pcp.rank==0) encodes/gathers and broadcasts vis_feats_t.
    Tensor vis_feats_t{};
    std::vector<std::int32_t> h_vis_cols;
    if (st.weights.owns_embedding && st.model_cfg.vision.has_value()) {
        std::int32_t total = 0;
        std::int32_t first = 0;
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

        std::optional<vision::VisionOutputPool::Batch> reservations;
        std::vector<VisGatherCopy> vcopies;
        std::vector<VisEncodeMiss> misses;
        std::size_t total_staging_bytes = 0U;

        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            if (lane == local) { first = total; }
            for (std::size_t s = 0; s < rows[lane].size(); ++s) {
                const auto& w             = cmd.work[rows[lane][s]];
                const std::uint32_t c_beg = w.token_offset;
                const std::uint32_t c_end =
                    w.token_offset + static_cast<std::uint32_t>(w.input_tokens.size());
                for (const auto& sl : w.multimodal_slices) {
                    const std::uint32_t ov_beg = std::max(c_beg, sl.token_position);
                    const std::uint32_t ov_end =
                        std::min(c_end, sl.token_position + sl.token_count);
                    if (ov_end <= ov_beg) { continue; }
                    const std::uint32_t cnt = ov_end - ov_beg;
                    total += static_cast<std::int32_t>(cnt);
                    if (lane == local) {
                        for (std::uint32_t k = 0; k < cnt; ++k) {
                            h_vis_cols.push_back(h_cu[s] +
                                                 static_cast<std::int32_t>(ov_beg - c_beg + k));
                        }
                    }
                    if (producer) {
                        if (!st.vision_output_pool || !st.vision_encoder) {
                            throw std::runtime_error("Qwen35: vision producer is unavailable");
                        }
                        const Hash128 key = resolve_slice_vision_key(sl);
                        if (!reservations) reservations.emplace(*st.vision_output_pool);
                        auto acq = reservations->acquire_or_lookup(key, sl.token_count);
                        if (acq.needs_encode) {
                            const auto ent = st.vision_store.find(sl.media_handle);
                            if (ent == nullptr || ent->item == nullptr) {
                                throw std::runtime_error("Qwen35 vision cache miss without "
                                                         "resident host VisionHostEntry");
                            }
                            auto vb = qwen::vision::build_unit_encoder_batch(
                                *ent->item, sl.temporal_index, *st.model_cfg.vision);
                            if (vb.features != sl.token_count)
                                throw std::invalid_argument(
                                    "Qwen35 feature count differs from media slice");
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
        }

        // 1. Encode all cache misses inside a temporary ws scope using disjoint per-unit pinned staging
        //    (zero host-device sync, zero DMA aliasing), then scatter async D2D into paged pool blocks.
        if (!misses.empty()) {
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

        if (reservations) reservations->commit();

        // Broadcast the same extent on every TP/PCP rank, including lanes with no rows.
        if (total > 0) {
            Tensor all_vis_feats = ws.alloc_tensor(DType::BF16, {H, total});
            if (producer) {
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
                            all_vis_feats.memory_span().subspan(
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
            // Only the producer's PCP slice has a valid TP root. Populate all PCP roots first.
            if (rid.pcp.rank == 0U) {
                group_broadcast(st.comm_bindings.tp_group, all_vis_feats, 0U, exec);
            }
            group_broadcast(st.comm_bindings.pcp_group, all_vis_feats, 0U, exec);
            if (!h_vis_cols.empty()) {
                vis_feats_t =
                    all_vis_feats.slice(1, first, static_cast<std::int32_t>(h_vis_cols.size()));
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
          max_unit_tokens_(max_vision_unit_tokens) {}

    model::MultimodalExpandResult expand(const model::MultimodalExpandInput& input) override {
        model::MultimodalExpandResult result{};
        constexpr std::string_view image = "<|image_pad|>", video = "<|video_pad|>";
        std::vector<model::MediaPlaceholder> placeholders(input.placeholders.begin(),
                                                          input.placeholders.end());
        std::ranges::sort(placeholders, {}, &model::MediaPlaceholder::byte_begin);
        std::vector<bool> seen(input.media.size());
        const auto prompt_text = input.rendered_prompt;
        std::size_t count      = 0;
        for (std::size_t pos = 0; pos < prompt_text.size();) {
            const auto vid = prompt_text.find(video, pos);
            pos            = std::min(prompt_text.find(image, pos), vid);
            if (pos == std::string_view::npos) { break; }
            const bool is_video = pos == vid;
            const auto end      = pos + (is_video ? video.size() : image.size());
            if (text::overlaps(input.literal_spans, pos, end)) {
                throw std::invalid_argument("Qwen35: media placeholder overlaps literal text");
            }
            if (input.placeholders.empty()) { placeholders.push_back({pos, end, count, is_video}); }
            if (count >= placeholders.size()) {
                throw std::invalid_argument("Qwen35: extra media placeholder");
            }
            const auto& ph = placeholders[count++];
            if (ph.byte_begin != pos || ph.byte_end != end || ph.is_video != is_video ||
                ph.media_index >= input.media.size() || seen[ph.media_index] ||
                input.media[ph.media_index].kind != (is_video ? "video" : "image")) {
                throw std::invalid_argument("Qwen35: invalid media placeholder");
            }
            seen[ph.media_index] = true;
            pos                  = end;
        }
        if (count != input.media.size() || count != placeholders.size()) {
            throw std::invalid_argument("Qwen35: media and placeholder counts differ");
        }
        if (input.media.empty()) { return result; }
        if (!model_cfg_.vision) { throw std::invalid_argument("Qwen35: missing vision config"); }
        const auto& vcfg  = *model_cfg_.vision;
        const auto& vopts = model_cfg_.vision_preprocessor;
        const std::uint32_t m2 = vcfg.spatial_merge_size * vcfg.spatial_merge_size;

        // 1. Snapshot raw media bytes once per URI, hash the exact decoded snapshot, and fetch/build
        //    preprocessed BF16 patches via bounded LRU + Singleflight cache (zero TOCTOU / empty-hash collisions).
        std::vector<Hash128> content_hashes(input.media.size());
        std::vector<std::shared_ptr<const qwen::vision::PreparedVisionItem>> items;
        items.reserve(input.media.size());
        for (std::size_t mi = 0; mi < input.media.size(); ++mi) {
            const auto& ref     = input.media[mi];
            const auto modality = (ref.kind == "video") ? qwen::vision::MediaModality::Video
                                                        : qwen::vision::MediaModality::Image;
            const auto snapshot = qwen::vision::read_media_snapshot(ref.uri);
            content_hashes[mi]  = snapshot.content_hash;
            const qwen::vision::MediaCacheKey key{snapshot.content_hash, modality, options_hash_};
            auto item = media_cache_.get_or_build(key, [&]() -> qwen::vision::PreparedVisionItem {
                if (modality == qwen::vision::MediaModality::Video) {
                    return qwen::vision::preprocess_video_bytes(snapshot.bytes, vcfg, vopts);
                }
                return qwen::vision::preprocess_image_bytes(snapshot.bytes, vcfg, vopts);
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

        // 3. Expand per-temporal-unit video timestamps (<X.X seconds><|vision_start|>...<|vision_end|>)
        //    and rebase cuts, literal spans, and semantic boundaries before BPE encoding.
        std::vector<qwen::vision::PreparedVisionItem> grid_meta;
        grid_meta.reserve(items.size());
        for (const auto& sp : items) {
            qwen::vision::PreparedVisionItem meta{};
            meta.modality           = sp->modality;
            meta.grid               = sp->grid;
            meta.patch_count        = sp->patch_count;
            meta.feature_count      = sp->feature_count;
            meta.features_per_patch = sp->features_per_patch;
            meta.timestamps         = sp->timestamps;
            grid_meta.push_back(std::move(meta));
        }

        auto prompt               = qwen::vision::expand_vision_prompt(input, placeholders, grid_meta);
        const auto semantic_count = prompt.markers.size();
        for (const auto& ph : prompt.units) {
            prompt.markers.insert(prompt.markers.end(), {ph.byte_begin, ph.byte_end});
            prompt.cuts.insert(prompt.cuts.end(), {ph.byte_begin, ph.byte_end});
        }
        const auto encoded = tok_->encode_segmented_with_boundaries(
            prompt.text, prompt.markers, prompt.cuts, {}, prompt.literals);

        const std::uint32_t bt = std::max(1U, ctx_layout_.compiled.block_tokens);
        std::vector<TokenId> expanded;
        std::vector<context::MultimodalTag> tags;
        std::vector<model::MultimodalSliceRef> slices;
        std::vector<qwen::vision::MediaTokenRun> runs;
        std::vector<std::size_t> expanded_ends;
        expanded_ends.reserve(prompt.units.size());
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < prompt.units.size(); ++i) {
            const auto& ph   = prompt.units[i];
            const auto t     = ph.temporal_index;
            const auto begin = encoded.boundaries[semantic_count + 2 * i].exact_frontier;
            const auto end   = encoded.boundaries[semantic_count + 2 * i + 1].exact_frontier;
            if (!begin || !end || *end != *begin + 1) {
                throw std::invalid_argument("Qwen3.5 media pad must encode as one token");
            }
            expanded.insert(expanded.end(), encoded.input_ids.begin() + cursor,
                            encoded.input_ids.begin() + *begin);
            cursor = *end;

            const auto& item                   = grid_meta[ph.media_index];
            const std::uint32_t frame_features = item.grid.patches_per_frame() / m2;
            const std::uint32_t unit_beg       = static_cast<std::uint32_t>(expanded.size());
            const Hash128 content              = content_hashes[ph.media_index];
            if (t == 0U) { tags.push_back(context::MultimodalTag{unit_beg / bt, content}); }
            expanded.insert(expanded.end(), frame_features, encoded.input_ids[*begin]);
            expanded_ends.push_back(expanded.size());

            Hasher128 kh;
            kh.update(std::string_view("qwen35.vis.unit.v1"));
            kh.update_value(content.lo);
            kh.update_value(content.hi);
            kh.update_value(static_cast<std::uint32_t>(item.modality));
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
        expanded.insert(expanded.end(), encoded.input_ids.begin() + cursor, encoded.input_ids.end());

        result.semantic_token_boundaries.reserve(semantic_count);
        for (std::size_t i = 0; i < semantic_count; ++i) {
            const auto& b       = encoded.boundaries[i];
            const auto frontier = b.exact_frontier.value_or(b.stable_frontier);
            auto mapped         = frontier;
            for (std::size_t j = 0; j < prompt.units.size(); ++j) {
                const auto end = *encoded.boundaries[semantic_count + 2 * j + 1].exact_frontier;
                if (end > frontier) break;
                mapped = expanded_ends[j] + (frontier - end);
            }
            result.semantic_token_boundaries.push_back(static_cast<std::uint32_t>(mapped));
        }

        // 4. Compute 3D M-RoPE positions & attach zero-copy shared_ptr items to VisionItemStore.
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
