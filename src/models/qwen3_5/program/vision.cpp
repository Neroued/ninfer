#include "qwen3_5/program/internal.h"

#include "common/qwen/vision/executor.h"
#include "common/qwen/vision/media_cache.h"
#include "ninfer/core/transfer.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5 {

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
                auto source   = m.host_positions_handle ? st.vision_store.find(m.host_positions_handle)
                                                        : nullptr;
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

    Tensor vis_feats_t{};
    std::vector<std::int32_t> h_vis_cols;
    const bool forward_vision =
        rid.pp.size > 1U && st.config.speculative == model::SpeculativeKind::Mtp;
    if ((st.weights.owns_embedding || forward_vision) && st.model_cfg.vision.has_value()) {
        std::int32_t total = 0;
        std::int32_t first = 0;
        std::vector<qwen::vision::VisionSlice> slices;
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
                    if (producer) slices.push_back({&sl, ov_beg - sl.token_position, cnt});
                }
            }
        }

        // Broadcast the same extent on every TP/PCP rank, including lanes with no rows.
        Tensor features{};
        const auto count = st.weights.owns_embedding ? total : static_cast<int>(h_vis_cols.size());
        if (count > 0) {
            features = ws.alloc_tensor(DType::BF16, {H, count});
        }
        if (st.weights.owns_embedding && total > 0) {
            Tensor all_vis_feats = features.slice(1, 0, total);
            if (producer) {
                if (!st.vision_encoder) throw std::runtime_error("Vision producer unavailable");
                qwen::vision::encode_slices(slices, all_vis_feats, st.vision_store,
                                            *st.vision_encoder, *st.vision_output_pool,
                                            *st.vision_staging_ring, ws, exec);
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
        if (forward_vision && !h_vis_cols.empty()) {
            // The target stem is on the first stage, the MTP stem on the last. Relay only
            // this lane's encoder columns, in the same order as the replicated work rows.
            if (!st.weights.owns_embedding) vis_feats_t = features.slice(1, 0, count);
            const auto& pipeline = *st.comm_bindings.pipeline_exec;
            pp_ctrl_ev_a.record(exec);
            pp_ctrl_ev_a.wait(pipeline);
            group_broadcast(st.comm_bindings.pp_prev_group, vis_feats_t, 0U, pipeline);
            group_broadcast(st.comm_bindings.pp_next_group, vis_feats_t, 0U, pipeline);
            pp_ctrl_ev_b.record(pipeline);
            pp_ctrl_ev_b.wait(exec);
        }
    }

    VisionPrefillArtifacts out{};
    out.h_pos_3d    = std::move(h_pos_3d);
    out.vis_feats_t = vis_feats_t;
    out.h_vis_cols  = std::move(h_vis_cols);
    return out;
}

std::unique_ptr<model::MultimodalPreprocessor>
make_qwen35_multimodal_preprocessor(const Qwen35Config& model_cfg,
                                    const Qwen35ContextLayout& ctx_layout,
                                    std::shared_ptr<const text::Tokenizer> tok,
                                    VisionItemStore& vision_store,
                                    std::size_t media_cache_bytes,
                                    std::uint32_t max_vision_unit_tokens,
                                    const vision::VisionOutputPool* pool) {
    return std::make_unique<qwen::vision::VisionPreprocessor>(
        model_cfg.vision.value(), model_cfg.vision_preprocessor,
        std::max(1U, ctx_layout.compiled.block_tokens), std::move(tok), vision_store,
        media_cache_bytes, max_vision_unit_tokens, "qwen35.vis.unit.v1", pool);
}

} // namespace ninfer::models::qwen3_5
