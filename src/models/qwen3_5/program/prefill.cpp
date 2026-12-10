#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

StepSubmitStatus Qwen35StepExecutor::execute_ragged(const GpuStepContext& ctx,
                                                    const EnvelopeSyncInfo& si) {
    const auto& cmd          = ctx.command;
    const auto& exec         = ctx.compute_stream;
    auto& ws                 = ctx.workspace;
    const auto& rid          = st.topo.rank(st.config.rank);
    const std::int32_t H     = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t S_all = static_cast<std::int32_t>(cmd.work.size());
    if (S_all <= 0) { return StepSubmitStatus::Completed; }

    auto work_token_len = [](const model::SequenceStepWork& w) -> std::int32_t {
        if (w.kind == model::SequenceWorkKind::Prefill) {
            return static_cast<std::int32_t>(w.input_tokens.size());
        }
        return 1;
    };

    // ADP sequence-owner partitioning: each ADP lane executes attention/GDN ONLY on owned seq_ids!
    const bool use_adp = (rid.adp.size > 1U && st.comm_bindings.adp_group != nullptr);
    std::vector<std::size_t> active_indices;
    std::int32_t adp_n_slot        = 0;
    std::int32_t adp_samp_slot     = 0;
    std::int32_t adp_max_mtp_pairs = 0;
    std::vector<std::int32_t> adp_per_lane_n;
    std::vector<std::size_t> global_samp_work_idx;
    std::vector<std::int32_t> global_samp_owner;
    std::vector<std::int32_t> global_samp_local_ord;
    if (use_adp) {
        adp_per_lane_n.assign(rid.adp.size, 0);
        std::vector<std::int32_t> per_lane_s(rid.adp.size, 0);
        std::vector<std::int32_t> per_lane_mtp(rid.adp.size, 0);
        for (std::size_t idx = 0; idx < cmd.work.size(); ++idx) {
            const auto& w          = cmd.work[idx];
            const std::uint32_t ow = static_cast<std::uint32_t>(w.seq_id % rid.adp.size);
            const std::int32_t n   = work_token_len(w);
            adp_per_lane_n[ow] += n;
            per_lane_mtp[ow] += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            if (w.sample && n > 0) {
                global_samp_work_idx.push_back(idx);
                global_samp_owner.push_back(static_cast<std::int32_t>(ow));
                global_samp_local_ord.push_back(per_lane_s[ow]);
                per_lane_s[ow] += 1;
            }
            if (ow == rid.adp.rank) { active_indices.push_back(idx); }
        }
        for (std::uint32_t r = 0; r < rid.adp.size; ++r) {
            adp_n_slot        = std::max(adp_n_slot, adp_per_lane_n[r]);
            adp_samp_slot     = std::max(adp_samp_slot, per_lane_s[r]);
            adp_max_mtp_pairs = std::max(adp_max_mtp_pairs, per_lane_mtp[r]);
        }
    } else {
        active_indices.resize(cmd.work.size());
        for (std::size_t idx = 0; idx < cmd.work.size(); ++idx) { active_indices[idx] = idx; }
    }
    const std::int32_t S = static_cast<std::int32_t>(active_indices.size());

    std::vector<std::int32_t> h_tokens;
    std::vector<std::int32_t> h_pos_1d;
    std::vector<std::int32_t> h_cu(static_cast<std::size_t>(S + 1), 0);
    std::vector<std::int32_t> h_rows(static_cast<std::size_t>(S), 0);
    std::vector<std::int64_t> h_src_st(static_cast<std::size_t>(S),
                                       static_cast<std::int64_t>(context::kInvalidByteOffset));
    std::vector<std::int64_t> h_dst_st(static_cast<std::size_t>(S),
                                       static_cast<std::int64_t>(context::kInvalidByteOffset));
    std::vector<std::int32_t> h_sample_cols;
    std::vector<std::int32_t> h_sample_rows;
    std::vector<std::int32_t> h_sample_pos;
    std::vector<std::int32_t> h_sample_live;
    std::vector<std::size_t> h_sample_work_idx;

    bool any_mrope = false;
    for (const auto& w : cmd.work) {
        if (w.table_row < static_cast<std::uint32_t>(max_active_seqs) && w.token_offset == 0U &&
            w.kind == model::SequenceWorkKind::Prefill) {
            st.row_penalties_zeroed[w.table_row] = false;
        }
    }
    for (std::int32_t s = 0; s < S; ++s) {
        const std::size_t widx = active_indices[static_cast<std::size_t>(s)];
        const auto& w          = cmd.work[widx];
        const bool is_dec_row  = (w.kind != model::SequenceWorkKind::Prefill);
        if (w.mrope.enabled || !w.multimodal_slices.empty()) { any_mrope = true; }
        const std::int32_t n = work_token_len(w);
        h_cu[static_cast<std::size_t>(s + 1)] = h_cu[static_cast<std::size_t>(s)] + n;
        h_rows[static_cast<std::size_t>(s)]   = static_cast<std::int32_t>(w.table_row);
        h_src_st[static_cast<std::size_t>(s)] =
            w.zero_init_state ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                              : static_cast<std::int64_t>(w.src_state_offset);
        h_dst_st[static_cast<std::size_t>(s)] = static_cast<std::int64_t>(w.dst_state_offset);

        const std::int32_t pos_delta =
            (w.mrope.enabled && (is_dec_row || w.multimodal_slices.empty())) ? w.mrope.t_delta : 0;
        for (std::int32_t i = 0; i < n; ++i) {
            const std::int32_t tok_i =
                (static_cast<std::size_t>(i) < w.input_tokens.size())
                    ? w.input_tokens[static_cast<std::size_t>(i)]
                    : 0;
            h_tokens.push_back(tok_i);
            h_pos_1d.push_back(static_cast<std::int32_t>(w.token_offset) + i + pos_delta);
        }
        if (w.sample && n > 0) {
            h_sample_cols.push_back(h_cu[static_cast<std::size_t>(s + 1)] - 1);
            h_sample_rows.push_back(static_cast<std::int32_t>(w.table_row));
            h_sample_pos.push_back(static_cast<std::int32_t>(w.token_offset) + n - 1 + pos_delta);
            h_sample_live.push_back(1);
            h_sample_work_idx.push_back(widx);
        }
    }
    const std::int32_t N      = static_cast<std::int32_t>(h_tokens.size());
    const bool adp_zero_local = (use_adp && N <= 0);
    if (N <= 0 && !adp_zero_local) { return StepSubmitStatus::Completed; }

    std::int32_t max_seqlen = 0;
    for (std::int32_t s = 0; s < S; ++s) {
        max_seqlen = std::max(max_seqlen, h_cu[static_cast<std::size_t>(s + 1)] -
                                              h_cu[static_cast<std::size_t>(s)]);
    }

    auto vis_art       = prepare_vision_and_mrope(ctx, active_indices, h_cu, S, N, H, any_mrope,
                                                  adp_zero_local, use_adp);
    auto& h_pos_3d     = vis_art.h_pos_3d;
    Tensor vis_feats_t = vis_art.vis_feats_t;
    auto& h_vis_cols   = vis_art.h_vis_cols;

    // 5-bucket RaggedBodyGraph ({64, 128, 256, 512, 1024}) eligibility check!
    const std::uint32_t rag_bucket =
        (!suppress_ragged_graph && st.config.enable_graph && st.max_ragged_graph_tokens > 0 &&
         !use_adp && !st.offload_moe && !si.coupled && !adp_zero_local &&
         S <= st.ragged_graph_layout.max_seqs && N > 0)
            ? common::select_ragged_token_bucket(
                  static_cast<std::uint32_t>(N),
                  static_cast<std::uint32_t>(st.max_ragged_graph_tokens))
            : 0U;
    const bool use_ragged_graph = (rag_bucket > 0U);
    const std::int32_t N_bucket = static_cast<std::int32_t>(rag_bucket);
    const std::int32_t S_graph  = st.ragged_graph_layout.max_seqs;

    // Precompute all host metadata arrays (MTP + sampling) so EVERYTHING uploads in ONE async H2D.
    std::vector<std::int32_t> h_skip_first(static_cast<std::size_t>(S), 1);
    std::vector<std::int32_t> h_prev_active(static_cast<std::size_t>(S), 0);
    std::vector<std::int32_t> h_pair_cu(static_cast<std::size_t>(S + 1), 0);
    std::int32_t n_pairs         = 0;
    std::int32_t pair_max_seqlen = 0;
    const bool has_mtp_local =
        (!adp_zero_local && st.weights.owns_lm_head && st.mtp_exec != nullptr);
    const bool has_mtp_kv = (has_mtp_local && st.ctx_layout.mtp_kv_track_id != UINT32_MAX);
    if (has_mtp_local) {
        for (std::int32_t s = 0; s < S; ++s) {
            if (cmd.work[active_indices[static_cast<std::size_t>(s)]].token_offset > 0U) {
                h_skip_first[static_cast<std::size_t>(s)]  = 0;
                h_prev_active[static_cast<std::size_t>(s)] = 1;
            }
        }
        if (has_mtp_kv) {
            for (std::int32_t s = 0; s < S; ++s) {
                const std::int32_t len = h_cu[static_cast<std::size_t>(s + 1)] -
                                         h_cu[static_cast<std::size_t>(s)];
                const std::int32_t cnt =
                    std::max(0, len - h_skip_first[static_cast<std::size_t>(s)]);
                n_pairs += cnt;
                pair_max_seqlen                           = std::max(pair_max_seqlen, cnt);
                h_pair_cu[static_cast<std::size_t>(s + 1)] = n_pairs;
            }
        }
    }
    std::vector<std::int32_t> h_mtp_ones;
    if (n_pairs > 0) { h_mtp_ones.assign(static_cast<std::size_t>(n_pairs), 1); }

    const std::int32_t B_samp_glob = static_cast<std::int32_t>(global_samp_work_idx.size());
    const std::int32_t B_samp      = static_cast<std::int32_t>(h_sample_cols.size());
    const std::int32_t B_samp_eff =
        (si.coupled && vtp_replicas > 1U) ? std::max(B_samp, si.max_samp) : B_samp;

    std::vector<std::int32_t> g_rows, g_pos, g_live;
    if (st.weights.owns_lm_head && use_adp && B_samp_glob > 0 && adp_samp_slot > 0) {
        g_rows.assign(static_cast<std::size_t>(B_samp_glob), 0);
        g_pos.assign(static_cast<std::size_t>(B_samp_glob), 0);
        g_live.assign(static_cast<std::size_t>(B_samp_glob), 1);
        for (std::int32_t bi = 0; bi < B_samp_glob; ++bi) {
            const auto& w = cmd.work[global_samp_work_idx[static_cast<std::size_t>(bi)]];
            const bool is_dec_row = (w.kind != model::SequenceWorkKind::Prefill);
            const std::int32_t n  = work_token_len(w);
            const std::int32_t pd =
                (w.mrope.enabled && (is_dec_row || w.multimodal_slices.empty())) ? w.mrope.t_delta : 0;
            g_rows[static_cast<std::size_t>(bi)] = static_cast<std::int32_t>(w.table_row);
            g_pos[static_cast<std::size_t>(bi)] =
                static_cast<std::int32_t>(w.token_offset) + n - 1 + pd;
        }
    } else if (st.weights.owns_lm_head && !use_adp && B_samp_eff > B_samp) {
        h_sample_rows.resize(static_cast<std::size_t>(B_samp_eff), 0);
        h_sample_pos.resize(static_cast<std::size_t>(B_samp_eff), 0);
        h_sample_live.resize(static_cast<std::size_t>(B_samp_eff), 0);
    }

    // Pack fixed RaggedBodyGraph prefix (if active) + dynamic metadata into pinned slot -> single async H2D!
    auto* pbase     = static_cast<std::byte*>(st.slot_ragged_meta_pinned[cmd.flight_slot].data());
    std::size_t cur = use_ragged_graph ? st.ragged_graph_layout.total_bytes : 0U;
    auto pack       = [&](const void* src, std::size_t bytes) -> std::size_t {
        cur             = align_up(cur, 64U);
        std::size_t off = cur;
        if (bytes > 0U) { std::memcpy(pbase + off, src, bytes); }
        cur += bytes;
        return off;
    };
    auto rdev = [&](std::size_t off, DType dt, std::initializer_list<std::int32_t> dims) {
        return Tensor(st.ragged_meta_dev.span().subspan(off, st.ragged_meta_dev.size() - off), dt,
                      dims);
    };

    if (use_ragged_graph) {
        const auto& rl = st.ragged_graph_layout;
        auto* gp1d     = reinterpret_cast<std::int32_t*>(pbase + rl.p1d_off);
        auto* gp3d     = reinterpret_cast<std::int32_t*>(pbase + rl.p3d_off);
        auto* gcu      = reinterpret_cast<std::int32_t*>(pbase + rl.cu_off);
        auto* grow     = reinterpret_cast<std::int32_t*>(pbase + rl.row_off);
        auto* gsst     = reinterpret_cast<std::int64_t*>(pbase + rl.sst_off);
        auto* gdst     = reinterpret_cast<std::int64_t*>(pbase + rl.dst_off);

        std::memcpy(gp1d, h_pos_1d.data(), static_cast<std::size_t>(N) * sizeof(std::int32_t));
        for (std::int32_t i = N; i < N_bucket; ++i) { gp1d[i] = -1; }
        if (any_mrope) {
            for (std::int32_t ax = 0; ax < 3; ++ax) {
                std::memcpy(gp3d + static_cast<std::size_t>(ax) * static_cast<std::size_t>(N_bucket),
                            h_pos_3d.data() + static_cast<std::size_t>(ax) * static_cast<std::size_t>(N),
                            static_cast<std::size_t>(N) * sizeof(std::int32_t));
                for (std::int32_t i = N; i < N_bucket; ++i) {
                    gp3d[static_cast<std::size_t>(ax) * static_cast<std::size_t>(N_bucket) +
                         static_cast<std::size_t>(i)] = -1;
                }
            }
        }
        std::memcpy(gcu, h_cu.data(), static_cast<std::size_t>(S + 1) * sizeof(std::int32_t));
        for (std::int32_t s = S + 1; s <= S_graph; ++s) { gcu[s] = N; }
        std::memcpy(grow, h_rows.data(), static_cast<std::size_t>(S) * sizeof(std::int32_t));
        for (std::int32_t s = S; s < S_graph; ++s) { grow[s] = h_rows[0]; }
        std::memcpy(gsst, h_src_st.data(), static_cast<std::size_t>(S) * sizeof(std::int64_t));
        std::memcpy(gdst, h_dst_st.data(), static_cast<std::size_t>(S) * sizeof(std::int64_t));
        for (std::int32_t s = S; s < S_graph; ++s) {
            gsst[s] = static_cast<std::int64_t>(context::kInvalidByteOffset);
            gdst[s] = static_cast<std::int64_t>(context::kInvalidByteOffset);
        }
    }

    std::size_t tok_off = 0U, p1d_off = 0U, p3d_off = 0U, cu_off = 0U, row_off = 0U;
    std::size_t sst_off = 0U, dst_off = 0U, vcol_off = 0U;
    std::size_t mtp_act_off = 0U, mtp_skip_off = 0U, mtp_pcu_off = 0U, mtp_ones_off = 0U;
    std::size_t srows_off = 0U, spos_off = 0U, slive_off = 0U;

    if (!adp_zero_local) {
        tok_off = pack(h_tokens.data(), h_tokens.size() * sizeof(std::int32_t));
        if (use_ragged_graph) {
            p1d_off = st.ragged_graph_layout.p1d_off;
            p3d_off = st.ragged_graph_layout.p3d_off;
            cu_off  = st.ragged_graph_layout.cu_off;
            row_off = st.ragged_graph_layout.row_off;
            sst_off = st.ragged_graph_layout.sst_off;
            dst_off = st.ragged_graph_layout.dst_off;
        } else {
            p1d_off = pack(h_pos_1d.data(), h_pos_1d.size() * sizeof(std::int32_t));
            if (any_mrope) { p3d_off = pack(h_pos_3d.data(), h_pos_3d.size() * sizeof(std::int32_t)); }
            cu_off  = pack(h_cu.data(), h_cu.size() * sizeof(std::int32_t));
            row_off = pack(h_rows.data(), h_rows.size() * sizeof(std::int32_t));
            sst_off = pack(h_src_st.data(), h_src_st.size() * sizeof(std::int64_t));
            dst_off = pack(h_dst_st.data(), h_dst_st.size() * sizeof(std::int64_t));
        }
        if (!h_vis_cols.empty()) {
            vcol_off = pack(h_vis_cols.data(), h_vis_cols.size() * sizeof(std::int32_t));
        }
        if (has_mtp_local) {
            mtp_act_off = pack(h_prev_active.data(), h_prev_active.size() * sizeof(std::int32_t));
            if (n_pairs > 0) {
                mtp_skip_off = pack(h_skip_first.data(), h_skip_first.size() * sizeof(std::int32_t));
                mtp_pcu_off  = pack(h_pair_cu.data(), h_pair_cu.size() * sizeof(std::int32_t));
                mtp_ones_off = pack(h_mtp_ones.data(), h_mtp_ones.size() * sizeof(std::int32_t));
            }
        }
    }
    if (st.weights.owns_lm_head && use_adp && B_samp_glob > 0 && adp_samp_slot > 0) {
        srows_off = pack(g_rows.data(), g_rows.size() * sizeof(std::int32_t));
        spos_off  = pack(g_pos.data(), g_pos.size() * sizeof(std::int32_t));
        slive_off = pack(g_live.data(), g_live.size() * sizeof(std::int32_t));
    } else if (st.weights.owns_lm_head && !use_adp && B_samp_eff > 0) {
        srows_off = pack(h_sample_rows.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
        spos_off  = pack(h_sample_pos.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
        slive_off = pack(h_sample_live.data(),
                         static_cast<std::size_t>(B_samp_eff) * sizeof(std::int32_t));
    }
    if (cur > 0U) {
        copy_bytes_async(st.ragged_meta_dev.span().subspan(0U, cur),
                         st.slot_ragged_meta_pinned[cmd.flight_slot].span().subspan(0U, cur), exec);
    }

    Tensor norm_h{};
    Tensor raw_h{};
    Tensor dflash_cap_act{};
    ops::StateImageBatchView state_view_act{};
    ops::RaggedBatchView batch_act{};

    if (adp_zero_local) {
        RaggedTextStepInput rin{};
        rin.slot_tokens   = adp_n_slot;
        rin.zero_source   = true;
        rin.microbatch_id = cmd.microbatch_id;
        st.text_exec->forward_ragged(rin, norm_h, nullptr, ws, exec);
        if (st.weights.owns_lm_head && st.mtp_exec != nullptr &&
            st.ctx_layout.mtp_kv_track_id != UINT32_MAX && adp_max_mtp_pairs > 0) {
            ops::RaggedBatchView empty_rb{};
            ops::PagedKvTrackView empty_kv{};
            st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                                empty_kv, ws, exec, adp_max_mtp_pairs, true);
        }
    } else {
        state_view_act.arena_base  = arena_span(ctx.device_arena);
        state_view_act.src_offsets = rdev(sst_off, DType::I64, {S});
        state_view_act.dst_offsets = rdev(dst_off, DType::I64, {S});
        state_view_act.image_bytes = st.ctx_layout.compiled.device_state_bytes;
        state_view_act.num_seqs    = S;

        Tensor tok_act_t    = rdev(tok_off, DType::I32, {N});
        batch_act.cu_seqlens   = rdev(cu_off, DType::I32, {S + 1});
        batch_act.table_rows   = rdev(row_off, DType::I32, {S});
        batch_act.positions    = rdev(p1d_off, DType::I32, {N});
        batch_act.num_seqs     = S;
        batch_act.total_tokens = N;
        batch_act.max_seqlen   = max_seqlen;

        Tensor vis_cols_t{};
        if (!h_vis_cols.empty()) {
            vis_cols_t = rdev(vcol_off, DType::I32, {static_cast<std::int32_t>(h_vis_cols.size())});
        }

        // Capture previous chunk's continuation_hidden BEFORE forward_ragged overwrites it
        Tensor mtp_prev_h{};
        if (has_mtp_local) {
            mtp_prev_h   = ws.alloc_tensor(DType::BF16, {H, S});
            Tensor act_t = rdev(mtp_act_off, DType::I32, {S});
            ops::gather_state_field(state_view_act,
                                    st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                                    0, act_t, mtp_prev_h, exec);
        }

        auto main_kv = st.ctx_layout.bind_paged_track(
            st.ctx_layout.main_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
            local_cp_rank, local_cp_size);

        if (use_ragged_graph) {
            // 5-bucket RaggedBodyGraph ({64, 128, 256, 512, 1024}):
            // Pre-Graph: Embedding + Vision Scatter (variable vis_cols) + PP Recv
            // Graph:     64-layer Ragged trunk on fixed [H, N_bucket], S_graph, max_seqlen=0
            // Post-Graph: PP Send + MTP history + DFlash materialize + Sampling
            const bool has_pp = (rid.pp.size > 1U && st.stage_rt != nullptr);
            const ExecutionView& p_exec =
                st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

            Tensor pos_g = any_mrope ? rdev(p3d_off, DType::I32, {N_bucket, 3})
                                     : rdev(p1d_off, DType::I32, {N_bucket});
            if (any_mrope) {
                if (st.comm_bindings.tp_group != nullptr) {
                    group_broadcast(st.comm_bindings.tp_group, pos_g, 0U, exec);
                }
                if (st.comm_bindings.pcp_group != nullptr) {
                    group_broadcast(st.comm_bindings.pcp_group, pos_g, 0U, exec);
                }
                if (rid.pp.size > 1U) { pp_ctrl_broadcast_forward(pos_g, exec); }
            }

            Tensor emb_b{};
            Tensor pp_in_r  = has_pp ? Tensor(g_ragged_pp_in.memory_span(), DType::BF16, {H, N_bucket})
                                     : Tensor{};
            Tensor pp_out_r = has_pp ? Tensor(g_ragged_pp_out.memory_span(), DType::BF16, {H, N_bucket})
                                     : Tensor{};
            if (st.weights.owns_embedding) {
                emb_b = Tensor(g_ragged_embed.memory_span(), DType::BF16, {H, N_bucket});
                Tensor emb_act(g_ragged_embed.memory_span(), DType::BF16, {H, N});
                vtp_embed_tokens(tok_act_t, st.weights.token_embedding, st.weights.vocab_shard_begin,
                                 emb_act, rid.vocab_tp.size, (vtp_replicas > 1U),
                                 st.comm_bindings.vtp_group, ws, exec);
                if (vis_feats_t.data != nullptr && vis_cols_t.data != nullptr &&
                    vis_cols_t.ne[0] > 0) {
                    ops::scatter(vis_feats_t, vis_cols_t, emb_act, exec);
                }
                if (N < N_bucket) {
                    const std::size_t off_b = static_cast<std::size_t>(N) * static_cast<std::size_t>(H) * 2U;
                    const std::size_t pad_b =
                        static_cast<std::size_t>(N_bucket - N) * static_cast<std::size_t>(H) * 2U;
                    zero_device_bytes_kernel_async(emb_b.memory_span().subspan(off_b, pad_b), exec);
                }
            } else if (has_pp && !st.stage_rt->is_first_stage()) {
                st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_r, p_exec, exec);
            }

            ops::StateImageBatchView state_view_g{};
            state_view_g.arena_base  = arena_span(ctx.device_arena);
            state_view_g.src_offsets = rdev(sst_off, DType::I64, {S_graph});
            state_view_g.dst_offsets = rdev(dst_off, DType::I64, {S_graph});
            state_view_g.image_bytes = st.ctx_layout.compiled.device_state_bytes;
            state_view_g.num_seqs    = S_graph;

            Tensor norm_g(g_ragged_norm.memory_span(), DType::BF16, {H, N_bucket});
            Tensor raw_g = (st.mtp_exec != nullptr && g_ragged_raw.data != nullptr)
                               ? Tensor(g_ragged_raw.memory_span(), DType::BF16, {H, N_bucket})
                               : Tensor{};
            Tensor dfc_g{};
            if (st.dflash_exec != nullptr && st.model_cfg.dflash.present &&
                g_ragged_dflash_cap.data != nullptr) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                dfc_g = Tensor(g_ragged_dflash_cap.memory_span(), DType::BF16, {nt * H, N_bucket});
            }

            RaggedTextStepInput rin{};
            rin.positions           = pos_g;
            rin.batch.cu_seqlens    = rdev(cu_off, DType::I32, {S_graph + 1});
            rin.batch.table_rows    = rdev(row_off, DType::I32, {S_graph});
            rin.batch.positions     = rdev(p1d_off, DType::I32, {N_bucket});
            rin.batch.num_seqs      = S_graph;
            rin.batch.total_tokens  = N_bucket;
            rin.batch.max_seqlen    = 0; // Graph mode: enables both short_segs & long_tiles!
            rin.main_kv             = main_kv;
            rin.state               = state_view_g;
            rin.external_embed_in   = emb_b;
            rin.external_hidden_in  = pp_in_r;
            rin.external_hidden_out = pp_out_r;
            rin.external_pp_io      = has_pp;
            rin.dflash_captures     = dfc_g;
            rin.microbatch_id       = cmd.microbatch_id;
            rin.slot_tokens         = N_bucket;
            rin.graph_capture_mode  = true;

            const common::DecodeGraphKey rag_key{
                rag_bucket,
                any_mrope ? 3U : 1U,
                common::SamplingPathKind::FastGreedy,
                common::GraphPhaseKind::RaggedBody,
                false,
                -1,
            };
            (void)st.graph_suite.run_phase(rag_key, exec, [&]() {
                st.text_exec->forward_ragged(rin, norm_g, raw_g.data != nullptr ? &raw_g : nullptr,
                                             ws, exec);
            });

            if (has_pp && !st.stage_rt->is_last_stage()) {
                st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_r, exec, p_exec);
            }

            // Contiguous prefix views [H, N] over the fixed [H, N_bucket] buffers (zero copy!)
            norm_h = Tensor(g_ragged_norm.memory_span(), DType::BF16, {H, N});
            if (raw_g.data != nullptr) {
                raw_h = Tensor(g_ragged_raw.memory_span(), DType::BF16, {H, N});
            }
            if (dfc_g.data != nullptr) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                dflash_cap_act = Tensor(g_ragged_dflash_cap.memory_span(), DType::BF16, {nt * H, N});
            }
        } else {
            Tensor pos_t =
                any_mrope ? rdev(p3d_off, DType::I32, {N, 3}) : rdev(p1d_off, DType::I32, {N});
            if (any_mrope) {
                if (st.comm_bindings.tp_group != nullptr && !use_adp) {
                    group_broadcast(st.comm_bindings.tp_group, pos_t, 0U, exec);
                }
                if (st.comm_bindings.pcp_group != nullptr) {
                    group_broadcast(st.comm_bindings.pcp_group, pos_t, 0U, exec);
                }
                if (rid.pp.size > 1U) { pp_ctrl_broadcast_forward(pos_t, exec); }
            }

            RaggedTextStepInput rin{};
            rin.token_ids       = tok_act_t;
            rin.positions       = pos_t;
            rin.batch           = batch_act;
            rin.main_kv         = main_kv;
            rin.state           = state_view_act;
            rin.vision_features = vis_feats_t;
            rin.vision_dst_cols = vis_cols_t;
            rin.microbatch_id   = cmd.microbatch_id;
            rin.slot_tokens     = use_adp ? adp_n_slot : (si.coupled ? si.max_tokens : N);

            norm_h = ws.alloc_tensor(DType::BF16, {H, N});
            raw_h  = (st.mtp_exec != nullptr) ? ws.alloc_tensor(DType::BF16, {H, N}) : Tensor{};
            if (st.dflash_exec != nullptr && st.model_cfg.dflash.present) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                dflash_cap_act      = ws.alloc_tensor(DType::BF16, {nt * H, N});
                rin.dflash_captures = dflash_cap_act;
            }

            st.text_exec->forward_ragged(rin, norm_h, raw_h.data != nullptr ? &raw_h : nullptr, ws,
                                         exec);
        }

        if (!st.weights.owns_lm_head) {
            slot_had_output[cmd.flight_slot] = false;
            return StepSubmitStatus::Completed;
        }

        // MTP ragged history population via Wave 1 prepare_causal_pairs!
        if (has_mtp_kv) {
            if (n_pairs > 0) {
                auto msc      = ws.scope();
                Tensor skip_t = rdev(mtp_skip_off, DType::I32, {S});
                Tensor pcu_t  = rdev(mtp_pcu_off, DType::I32, {S + 1});
                Tensor pen_t  = rdev(mtp_ones_off, DType::I32, {n_pairs});
                Tensor phid_t = ws.alloc_tensor(DType::BF16, {H, n_pairs});
                Tensor pids_t = ws.alloc_tensor(DType::I32, {n_pairs});
                Tensor ppos_t = ws.alloc_tensor(DType::I32, {n_pairs});

                ops::RaggedCausalPairInputs cpin{};
                cpin.ragged          = batch_act;
                cpin.hidden          = raw_h;
                cpin.previous_hidden = mtp_prev_h;
                cpin.ids             = tok_act_t;
                cpin.positions       = batch_act.positions;
                cpin.skip_first      = skip_t;

                ops::RaggedCausalPairOutputs cpout{};
                cpout.ragged.cu_seqlens   = pcu_t;
                cpout.ragged.table_rows   = batch_act.table_rows;
                cpout.ragged.positions    = ppos_t;
                cpout.ragged.num_seqs     = S;
                cpout.ragged.total_tokens = n_pairs;
                cpout.ragged.max_seqlen   = pair_max_seqlen;
                cpout.hidden              = phid_t;
                cpout.ids                 = pids_t;
                cpout.positions           = ppos_t;
                ops::prepare_causal_pairs(cpin, cpout, exec);

                auto mtp_kv = st.ctx_layout.bind_paged_track(
                    st.ctx_layout.mtp_kv_track_id, arena_span(ctx.device_arena), ctx.aux_pool,
                    local_cp_rank, local_cp_size);
                const std::int32_t mtp_slot =
                    use_adp ? adp_max_mtp_pairs : (si.coupled ? si.max_mtp_pairs : n_pairs);
                st.mtp_exec->forward_ragged_history(pids_t, phid_t, pen_t, ppos_t, cpout.ragged,
                                                    mtp_kv, ws, exec, mtp_slot, false);
            } else if ((use_adp && adp_max_mtp_pairs > 0) ||
                       (si.coupled && si.max_mtp_pairs > 0)) {
                const std::int32_t mtp_slot = use_adp ? adp_max_mtp_pairs : si.max_mtp_pairs;
                ops::RaggedBatchView empty_rb{};
                ops::PagedKvTrackView empty_kv{};
                st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{},
                                                    empty_rb, empty_kv, ws, exec, mtp_slot, true);
            }
        }

        // Non-ADP DFlash ragged feature materialization (ADP+DFlash handled uniformly below!)
        if (!use_adp && st.dflash_exec != nullptr && dflash_cap_act.data != nullptr) {
            ops::PagedKvTrackView df_full{};
            const ops::PagedKvTrackView* df_full_ptr = nullptr;
            if (st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
                df_full     = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                             arena_span(ctx.device_arena),
                                                             ctx.aux_pool, local_cp_rank,
                                                             local_cp_size);
                df_full_ptr = &df_full;
            }
            st.dflash_exec->materialize_ragged(dflash_cap_act, batch_act, state_view_act,
                                               df_full_ptr, ws, exec);
        }
    }

    if (!st.weights.owns_lm_head) {
        slot_had_output[cmd.flight_slot] = false;
        return StepSubmitStatus::Completed;
    }

    // ADP + DFlash ragged materialization: AllGather target-layer captures across ADP lanes so
    // every TP-sharded DFlash rank populates KV rings for ALL global sequences!
    if (use_adp && st.dflash_exec != nullptr && st.model_cfg.dflash.present && adp_n_slot > 0) {
        auto dsc              = ws.scope();
        const std::int32_t nt = static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        const std::int32_t F  = nt * H;
        Tensor dfc_loc_pad    = ws.alloc_tensor(DType::BF16, {F, adp_n_slot});
        if (!adp_zero_local && dflash_cap_act.data != nullptr && N > 0) {
            const std::size_t valid_b = static_cast<std::size_t>(F) * static_cast<std::size_t>(N) * 2U;
            copy_bytes_async(dfc_loc_pad.memory_span().subspan(0, valid_b),
                             dflash_cap_act.const_memory_span().subspan(0, valid_b), exec);
            if (N < adp_n_slot) {
                zero_device_bytes_kernel_async(
                    dfc_loc_pad.memory_span().subspan(valid_b, dfc_loc_pad.bytes() - valid_b), exec);
            }
        } else {
            zero_device_bytes_kernel_async(dfc_loc_pad.memory_span(), exec);
        }
        Tensor dfc_all =
            ws.alloc_tensor(DType::BF16, {F, adp_n_slot * static_cast<std::int32_t>(rid.adp.size)});
        group_all_gather(st.comm_bindings.adp_group, dfc_loc_pad, dfc_all, exec);

        ops::PagedKvTrackView df_full{};
        const ops::PagedKvTrackView* df_full_ptr = nullptr;
        if (st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
            df_full     = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                         arena_span(ctx.device_arena), ctx.aux_pool,
                                                         local_cp_rank, local_cp_size);
            df_full_ptr = &df_full;
        }
        const std::size_t feat_col_bytes = static_cast<std::size_t>(F) * 2U;
        for (std::uint32_t r = 0; r < rid.adp.size; ++r) {
            const std::int32_t nr = adp_per_lane_n[r];
            if (nr <= 0) { continue; }
            auto lsc = ws.scope();
            std::vector<std::int32_t> l_cu(1, 0), l_rows, l_pos;
            std::vector<std::int64_t> l_sst, l_dst;
            std::int32_t l_max_len = 0;
            for (const auto& w : cmd.work) {
                if (static_cast<std::uint32_t>(w.seq_id % rid.adp.size) != r) { continue; }
                const bool is_dec_row = (w.kind != model::SequenceWorkKind::Prefill);
                const std::int32_t n  = work_token_len(w);
                l_cu.push_back(l_cu.back() + n);
                l_max_len = std::max(l_max_len, n);
                l_rows.push_back(static_cast<std::int32_t>(w.table_row));
                l_sst.push_back(w.zero_init_state
                                    ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                                    : static_cast<std::int64_t>(w.src_state_offset));
                l_dst.push_back(static_cast<std::int64_t>(w.dst_state_offset));
                const std::int32_t pd =
                    (w.mrope.enabled && (is_dec_row || w.multimodal_slices.empty())) ? w.mrope.t_delta
                                                                                     : 0;
                for (std::int32_t i = 0; i < n; ++i) {
                    l_pos.push_back(static_cast<std::int32_t>(w.token_offset) + i + pd);
                }
            }
            const std::int32_t sr = static_cast<std::int32_t>(l_rows.size());
            Tensor d_lcu          = ws.alloc_tensor(DType::I32, {sr + 1});
            Tensor d_lrow         = ws.alloc_tensor(DType::I32, {sr});
            Tensor d_lpos         = ws.alloc_tensor(DType::I32, {nr});
            Tensor d_lsst         = ws.alloc_tensor(DType::I64, {sr});
            Tensor d_ldst         = ws.alloc_tensor(DType::I64, {sr});
            copy_bytes(d_lcu.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_cu.data()),
                                       l_cu.size() * 4U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_lrow.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_rows.data()),
                                       l_rows.size() * 4U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_lpos.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_pos.data()),
                                       l_pos.size() * 4U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_lsst.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_sst.data()),
                                       l_sst.size() * 8U, MemoryKind::Cpu, -1},
                       exec);
            copy_bytes(d_ldst.memory_span(),
                       ConstMemorySpan{reinterpret_cast<const std::byte*>(l_dst.data()),
                                       l_dst.size() * 8U, MemoryKind::Cpu, -1},
                       exec);

            ops::RaggedBatchView rb_r{};
            rb_r.cu_seqlens   = d_lcu;
            rb_r.table_rows   = d_lrow;
            rb_r.positions    = d_lpos;
            rb_r.num_seqs     = sr;
            rb_r.total_tokens = nr;
            rb_r.max_seqlen   = l_max_len;
            ops::StateImageBatchView st_r{};
            st_r.arena_base  = arena_span(ctx.device_arena);
            st_r.src_offsets = d_lsst;
            st_r.dst_offsets = d_ldst;
            st_r.image_bytes = st.ctx_layout.compiled.device_state_bytes;
            st_r.num_seqs    = sr;

            Tensor dfc_r(dfc_all.memory_span().subspan(
                             static_cast<std::size_t>(r) * static_cast<std::size_t>(adp_n_slot) *
                                 feat_col_bytes,
                             static_cast<std::size_t>(nr) * feat_col_bytes),
                         DType::BF16, {F, nr});
            st.dflash_exec->materialize_ragged(dfc_r, rb_r, st_r, df_full_ptr, ws, exec);
        }
    }

    // Helper: shared compact grammar mask + sampling + logprobs + D2H for Prefill/MixedPacked!
    auto sample_and_stage = [&](const Tensor& samp_h, const Tensor& srows_t, const Tensor& spos_t,
                                const Tensor& slive_t, std::int32_t B_out, std::int32_t B_eff,
                                const std::vector<std::size_t>& samp_work_indices) {
        auto* pin   = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
        auto* scfgs = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
        auto* gmask = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);
        bool any_pen = false, any_ms = false, any_lp = false;
        std::size_t compact_words = 0;

        for (std::int32_t bi = 0; bi < B_eff; ++bi) {
            if (bi < B_out) {
                const auto& w = cmd.work[samp_work_indices[static_cast<std::size_t>(bi)]];
                scfgs[bi]     = build_row_sampling(w, any_pen, any_ms, any_lp, exec);
                if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                    (void)pack_compact_grammar_mask_row(scfgs[bi], w.grammar_mask, 1, gmask,
                                                        compact_words);
                    any_ms = true;
                }
            } else {
                scfgs[bi] = ops::SamplingConfig{};
            }
        }
        if (si.coupled && si.domain_any_lp) { any_lp = true; }
        if (si.coupled && si.domain_any_ms) { any_ms = true; }

        // G-02: Upload ONLY active SamplingConfigs + compact shard grammar words!
        const std::size_t sc_bytes =
            static_cast<std::size_t>(B_eff) * sizeof(ops::SamplingConfig);
        copy_bytes_async(st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                         st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                             st.meta_layout.sampling_cfgs_off, sc_bytes),
                         exec);
        if (compact_words > 0U) {
            const std::size_t gm_bytes = compact_words * sizeof(std::uint32_t);
            copy_bytes_async(
                st.fixed_meta_dev.span().subspan(st.meta_layout.grammar_masks_off, gm_bytes),
                st.slot_meta_pinned[cmd.flight_slot].span().subspan(
                    st.meta_layout.grammar_masks_off, gm_bytes),
                exec);
        }

        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
            st.meta_layout.sampling_cfgs_off);
        Tensor sout_t = ws.alloc_tensor(DType::I32, {B_eff});
        const auto lp = make_batched_logprob_outputs(B_eff, 1, any_lp);
        st.vocab_exec->sample_step(samp_h, st.weights.output_head.weight,
                                   (any_ms || any_lp) ? sc_dev : nullptr, spos_t, slive_t,
                                   Tensor{}, Tensor{}, !(any_ms || any_lp),
                                   ops::kSamplePurposePrefill, sout_t, Tensor{}, ws, exec,
                                   lp.enabled() ? &lp : nullptr);
        if (B_out > 0) {
            Tensor tcnt_t = any_pen
                                ? Tensor(st.token_counts_dev.span(), DType::I32,
                                         {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                          max_active_seqs})
                                : Tensor{};
            Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
            ops::commit_row_tokens(sout_t, Tensor{}, srows_t, slive_t, ltok_t, tcnt_t, Tensor{},
                                   Tensor{}, exec);

            const auto sl = OutputStagingLayout::compute(B_out, 1, false, any_lp,
                                                         any_lp ? kMaxTopLogprobs : 0);
            copy_bytes_async(ctx.output_staging.subspan(sl.tok_off, sl.tok_bytes),
                             sout_t.const_memory_span().subspan(0, sl.tok_bytes), exec);
            if (sl.has_logprobs) {
                copy_bytes_async(ctx.output_staging.subspan(sl.slp_off, sl.slp_bytes),
                                 g_sampled_logprobs.const_memory_span().subspan(0, sl.slp_bytes),
                                 exec);
                if (sl.tid_bytes > 0U) {
                    copy_bytes_async(ctx.output_staging.subspan(sl.tid_off, sl.tid_bytes),
                                     g_top_token_ids.const_memory_span().subspan(0, sl.tid_bytes),
                                     exec);
                    copy_bytes_async(ctx.output_staging.subspan(sl.tlp_off, sl.tlp_bytes),
                                     g_top_logprobs.const_memory_span().subspan(0, sl.tlp_bytes),
                                     exec);
                }
            }
        }
    };

    // Sample tokens for rows with w.sample == true (Prefill final chunks + MixedPacked Decode rows)
    const std::size_t col_bytes = static_cast<std::size_t>(H) * 2U;
    if (use_adp) {
        slot_had_output[cmd.flight_slot] = (B_samp_glob > 0);
        if (B_samp_glob > 0 && adp_samp_slot > 0) {
            auto ssc        = ws.scope();
            Tensor samp_loc = ws.alloc_tensor(DType::BF16, {H, adp_samp_slot});
            zero_device_bytes_kernel_async(samp_loc.memory_span(), exec);
            for (std::size_t bi = 0; bi < h_sample_cols.size(); ++bi) {
                copy_bytes_async(
                    samp_loc.memory_span().subspan(bi * col_bytes, col_bytes),
                    norm_h.const_memory_span().subspan(
                        static_cast<std::size_t>(h_sample_cols[bi]) * col_bytes, col_bytes),
                    exec);
            }
            Tensor samp_all = ws.alloc_tensor(
                DType::BF16, {H, adp_samp_slot * static_cast<std::int32_t>(rid.adp.size)});
            group_all_gather(st.comm_bindings.adp_group, samp_loc, samp_all, exec);

            Tensor samp_h = ws.alloc_tensor(DType::BF16, {H, B_samp_glob});
            for (std::int32_t bi = 0; bi < B_samp_glob; ++bi) {
                const std::size_t src_col =
                    static_cast<std::size_t>(global_samp_owner[static_cast<std::size_t>(bi)]) *
                        static_cast<std::size_t>(adp_samp_slot) +
                    static_cast<std::size_t>(global_samp_local_ord[static_cast<std::size_t>(bi)]);
                copy_bytes_async(
                    samp_h.memory_span().subspan(static_cast<std::size_t>(bi) * col_bytes, col_bytes),
                    samp_all.const_memory_span().subspan(src_col * col_bytes, col_bytes), exec);
            }
            Tensor srows_t = rdev(srows_off, DType::I32, {B_samp_glob});
            Tensor spos_t  = rdev(spos_off, DType::I32, {B_samp_glob});
            Tensor slive_t = rdev(slive_off, DType::I32, {B_samp_glob});
            sample_and_stage(samp_h, srows_t, spos_t, slive_t, B_samp_glob, B_samp_glob,
                             global_samp_work_idx);
        }
        return StepSubmitStatus::Completed;
    }

    slot_had_output[cmd.flight_slot] = (B_samp > 0);
    if (B_samp_eff > 0) {
        auto ssc       = ws.scope();
        Tensor samp_h  = ws.alloc_tensor(DType::BF16, {H, B_samp_eff});
        Tensor srows_t = rdev(srows_off, DType::I32, {B_samp_eff});
        Tensor spos_t  = rdev(spos_off, DType::I32, {B_samp_eff});
        Tensor slive_t = rdev(slive_off, DType::I32, {B_samp_eff});
        if (B_samp_eff > B_samp) { zero_device_bytes_kernel_async(samp_h.memory_span(), exec); }
        for (std::int32_t bi = 0; bi < B_samp; ++bi) {
            copy_bytes_async(
                samp_h.memory_span().subspan(static_cast<std::size_t>(bi) * col_bytes, col_bytes),
                norm_h.const_memory_span().subspan(
                    static_cast<std::size_t>(h_sample_cols[static_cast<std::size_t>(bi)]) * col_bytes,
                    col_bytes),
                exec);
        }
        sample_and_stage(samp_h, srows_t, spos_t, slive_t, B_samp, B_samp_eff, h_sample_work_idx);
    }
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::qwen3_5
