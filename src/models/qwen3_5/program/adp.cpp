#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

BatchedStepBinding Qwen35StepExecutor::pack_adp_batched_step(const GpuStepContext& ctx,
                                                             bool is_spec) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    const auto& rid        = st.topo.rank(st.config.rank);
    const std::int32_t H   = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t W   = is_spec ? std::max<std::int32_t>(1, static_cast<std::int32_t>(cmd.verify_width)) : 1;
    const bool use_graph   = cmd.use_graph && st.config.enable_graph;

    const auto plan = compute_adp_slot_plan(
        cmd, rid.adp.size, rid.adp.rank, use_graph,
        st.runtime_desc.model_spec.graph_buckets, forced_adp_b_slot);
    const std::int32_t B_all     = plan.B_all;
    const std::int32_t B_slot    = plan.B_slot;
    const std::int32_t B_all_pad = plan.B_all_pad;
    const std::int32_t T_all     = W * B_all_pad;

    const bool split_head_decision = (!is_spec && cmd.split_head_decision);
    bool any_spec_grammar          = false;
    if (is_spec) {
        for (const auto& w : cmd.work) {
            if (w.has_grammar_mask) {
                any_spec_grammar = true;
                break;
            }
        }
    }

    auto* pin       = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
    auto* h_tok     = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.tokens_off);
    auto* h_pos     = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.positions_off);
    auto* h_ppos    = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.prev_pos_off);
    auto* h_rpos    = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.rope_positions_off);
    auto* h_prpos   = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.prev_rope_pos_off);
    auto* h_rows    = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.table_rows_off);
    auto* h_gpuprev = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.use_gpu_prev_off);
    auto* h_sst     = reinterpret_cast<std::int64_t*>(pin + st.meta_layout.state_src_off);
    auto* h_dst     = reinterpret_cast<std::int64_t*>(pin + st.meta_layout.state_dst_off);
    auto* h_emben   = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.emb_enabled_off);
    auto* h_live    = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.live_rows_off);
    auto* h_ext     = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.extents_off);
    auto* h_vcol    = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.valid_cols_off);
    auto* h_scfg    = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
    auto* h_gmask   = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);

    const std::int32_t fb_row =
        (B_all > 0) ? static_cast<std::int32_t>(cmd.work[0].table_row) : 0;
    const std::int64_t fb_dst =
        (B_all > 0) ? static_cast<std::int64_t>(cmd.work[0].dst_state_offset)
                    : static_cast<std::int64_t>(context::kInvalidByteOffset);

    // Initialize all slot-aligned rows [0 .. B_all_pad) with branchless zero-valid padding.
    for (std::int32_t s = 0; s < B_all_pad; ++s) {
        h_tok[s]     = 0;
        h_pos[s]     = 0;
        h_ppos[s]    = 0;
        h_rpos[s]    = 0;
        h_prpos[s]   = 0;
        h_rows[s]    = fb_row;
        h_gpuprev[s] = 0;
        h_sst[s]     = static_cast<std::int64_t>(context::kInvalidByteOffset);
        h_dst[s]     = fb_dst;
        h_live[s]    = 0;
        h_ext[s]     = 0;
        h_vcol[s]    = 0;
        h_scfg[s]    = ops::SamplingConfig{};
        for (std::int32_t j = 0; j < W; ++j) {
            h_emben[s * W + j] = 1;
        }
    }

    bool any_pen = false, any_ms = false, any_lp = false;
    std::int32_t max_top_lp_k = 0;
    std::size_t compact_words = 0;
    for (std::int32_t i = 0; i < B_all; ++i) {
        const auto& w       = cmd.work[static_cast<std::size_t>(i)];
        if (w.table_row < static_cast<std::uint32_t>(max_active_seqs) && w.reset_penalties) {
            st.row_penalties_zeroed[w.table_row] = false;
        }
        const std::int32_t s = plan.work_to_slot[static_cast<std::size_t>(i)];
        const std::int32_t pos_kv   = static_cast<std::int32_t>(w.token_offset);
        const std::int32_t pos_rope = pos_kv + (w.mrope.enabled ? w.mrope.t_delta : 0);
        const std::int32_t k_bud =
            is_spec ? std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), W - 1) : 0;

        h_tok[s]     = w.input_tokens.empty() ? 0 : w.input_tokens[0];
        h_pos[s]     = pos_kv;
        h_ppos[s]    = std::max(0, pos_kv - 1);
        h_rpos[s]    = pos_rope;
        h_prpos[s]   = std::max(0, pos_rope - 1);
        h_rows[s]    = static_cast<std::int32_t>(w.table_row);
        h_gpuprev[s] = w.use_gpu_prev_token ? 1 : 0;
        h_sst[s]     = w.zero_init_state
                           ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                           : static_cast<std::int64_t>(w.src_state_offset);
        h_dst[s]  = static_cast<std::int64_t>(w.dst_state_offset);
        h_live[s] = 1;
        h_ext[s]  = k_bud;
        h_vcol[s] = 1 + k_bud;
        for (std::int32_t j = 0; j < W; ++j) {
            h_emben[s * W + j] = 1;
        }
        if (!split_head_decision) {
            h_scfg[s] = build_row_sampling(w, any_pen, any_ms, any_lp, max_top_lp_k, exec);
            if (!any_spec_grammar && w.has_grammar_mask && !w.grammar_mask.empty()) {
                (void)pack_compact_grammar_mask_row(h_scfg[s], w.grammar_mask, 1 + k_bud, h_gmask,
                                                    compact_words, w.grammar_mask_word_begin);
                any_ms = true;
            }
        }
    }

    // Single async H2D (ZERO host-sync copies, ZERO per-step heap allocs!)
    const std::size_t copy_sz =
        split_head_decision
            ? st.meta_layout.sampling_cfgs_off
            : (st.meta_layout.grammar_masks_off + compact_words * sizeof(std::uint32_t));
    copy_bytes_async(st.fixed_meta_dev.span().subspan(0, copy_sz),
                     st.slot_meta_pinned[cmd.flight_slot].span().subspan(0, copy_sz), exec);

    const std::size_t lane_off_i32 =
        static_cast<std::size_t>(plan.adp_rank) * static_cast<std::size_t>(B_slot) * sizeof(std::int32_t);
    const std::size_t lane_off_i64 =
        static_cast<std::size_t>(plan.adp_rank) * static_cast<std::size_t>(B_slot) * sizeof(std::int64_t);
    const std::size_t lane_off_emb = lane_off_i32 * static_cast<std::size_t>(W);

    BatchedStepBinding out{};
    out.is_zero_src         = false;
    out.is_spec             = is_spec;
    out.any_pen             = any_pen;
    out.any_ms              = any_ms;
    out.any_lp              = any_lp;
    out.max_top_lp_k        = max_top_lp_k;
    out.any_spec_grammar    = any_spec_grammar;
    out.split_head_decision = split_head_decision;
    out.use_graph           = use_graph;
    out.is_adp              = true;
    out.B_act               = B_all;
    out.B                   = B_all_pad;
    out.B_slot              = B_slot;
    out.W                   = W;
    out.H                   = H;
    out.T                   = T_all;
    out.adp_plan            = plan;
    out.spath               = any_lp ? common::SamplingPathKind::CandidateLogprob
                                     : (any_ms ? common::SamplingPathKind::CandidateMasked
                                               : common::SamplingPathKind::FastGreedy);

    // Global slot-aligned tensors [B_all_pad]
    out.d_host_tok = meta_tensor(st.meta_layout.tokens_off, DType::I32, {B_all_pad});
    out.d_pos      = meta_tensor(st.meta_layout.positions_off, DType::I32, {B_all_pad});
    out.d_ppos     = meta_tensor(st.meta_layout.prev_pos_off, DType::I32, {B_all_pad});
    out.d_rpos     = meta_tensor(st.meta_layout.rope_positions_off, DType::I32, {B_all_pad});
    out.d_prpos    = meta_tensor(st.meta_layout.prev_rope_pos_off, DType::I32, {B_all_pad});
    out.d_rows     = meta_tensor(st.meta_layout.table_rows_off, DType::I32, {B_all_pad});
    out.d_live     = meta_tensor(st.meta_layout.live_rows_off, DType::I32, {B_all_pad});
    out.d_gpuprev  = meta_tensor(st.meta_layout.use_gpu_prev_off, DType::I32, {B_all_pad});
    out.d_ext      = meta_tensor(st.meta_layout.extents_off, DType::I32, {B_all_pad});
    out.d_vcol     = meta_tensor(st.meta_layout.valid_cols_off, DType::I32, {B_all_pad});
    out.d_sst      = meta_tensor(st.meta_layout.state_src_off, DType::I64, {B_all_pad});
    out.d_dst      = meta_tensor(st.meta_layout.state_dst_off, DType::I64, {B_all_pad});
    out.d_emben    = meta_tensor(st.meta_layout.emb_enabled_off, DType::I32, {B_all_pad * W});
    out.d_scfg     = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const std::byte*>(st.fixed_meta_dev.data()) + st.meta_layout.sampling_cfgs_off);

    // Zero-copy local lane slices [adp_rank * B_slot .. +B_slot]
    out.d_ltok    = meta_tensor(st.meta_layout.tokens_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lpos    = meta_tensor(st.meta_layout.positions_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lppos   = meta_tensor(st.meta_layout.prev_pos_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lrpos   = meta_tensor(st.meta_layout.rope_positions_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lprpos  = meta_tensor(st.meta_layout.prev_rope_pos_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lrows   = meta_tensor(st.meta_layout.table_rows_off + lane_off_i32, DType::I32, {B_slot});
    out.d_llive   = meta_tensor(st.meta_layout.live_rows_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lgpuprev = meta_tensor(st.meta_layout.use_gpu_prev_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lext    = meta_tensor(st.meta_layout.extents_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lvcol   = meta_tensor(st.meta_layout.valid_cols_off + lane_off_i32, DType::I32, {B_slot});
    out.d_lsst    = meta_tensor(st.meta_layout.state_src_off + lane_off_i64, DType::I64, {B_slot});
    out.d_ldst    = meta_tensor(st.meta_layout.state_dst_off + lane_off_i64, DType::I64, {B_slot});
    out.d_lemben  = meta_tensor(st.meta_layout.emb_enabled_off + lane_off_emb, DType::I32,
                                {B_slot * W});

    out.state_view.arena_base  = arena_span(ctx.device_arena);
    out.state_view.src_offsets = out.d_sst;
    out.state_view.dst_offsets = out.d_dst;
    out.state_view.image_bytes = st.ctx_layout.compiled.device_state_bytes;
    out.state_view.num_seqs    = B_all_pad;

    out.state_view_loc.arena_base  = arena_span(ctx.device_arena);
    out.state_view_loc.src_offsets = out.d_lsst;
    out.state_view_loc.dst_offsets = out.d_ldst;
    out.state_view_loc.image_bytes = st.ctx_layout.compiled.device_state_bytes;
    out.state_view_loc.num_seqs    = B_slot;

    out.main_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.main_kv_track_id,
                                                 arena_span(ctx.device_arena), ctx.aux_pool,
                                                 local_cp_rank, local_cp_size);
    if (st.mtp_exec != nullptr && st.ctx_layout.mtp_kv_track_id != UINT32_MAX) {
        out.mtp_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.mtp_kv_track_id,
                                                    arena_span(ctx.device_arena), ctx.aux_pool,
                                                    local_cp_rank, local_cp_size);
    }
    if (st.dflash_exec != nullptr && st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
        out.df_full_kv  = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                         arena_span(ctx.device_arena), ctx.aux_pool,
                                                         local_cp_rank, local_cp_size);
        out.df_full_ptr = &out.df_full_kv;
    }

    out.spec_capture_targets = cmd.spec_capture_targets;
    out.ltok_t = Tensor(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    out.tcnt_t = (out.spath != common::SamplingPathKind::FastGreedy)
                     ? Tensor(st.token_counts_dev.span(), DType::I32,
                              {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                               max_active_seqs})
                     : Tensor{};
    return out;
}

void Qwen35StepExecutor::run_adp_decode_body(const model::StepCommand& cmd,
                                             const BatchedStepBinding& b, WorkspaceArena& ws,
                                             const ExecutionView& exec) {
    const auto& rid          = st.topo.rank(st.config.rank);
    const std::int32_t H     = b.H;
    const std::int32_t Bs    = b.B_slot;
    const std::int32_t Ball  = b.B;
    const bool has_pp        = (rid.pp.size > 1U && st.stage_rt != nullptr);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    Tensor pp_in_loc  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {H, Bs}) : Tensor{};
    Tensor pp_out_loc = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {H, Bs}) : Tensor{};

    if (has_pp && !st.stage_rt->is_first_stage()) {
        st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_loc, p_exec, exec);
    }

    const common::DecodeGraphKey body_key{
        static_cast<std::uint32_t>(Bs),
        1U,
        common::SamplingPathKind::FastGreedy, // Shared across all sampling modes & grammar!
        common::GraphPhaseKind::SplitBody,
        true,
        -1,
    };

    auto body_fn = [&]() {
        const std::size_t lane_i32_off = static_cast<std::size_t>(b.adp_plan.adp_rank) *
                                         static_cast<std::size_t>(Bs) * sizeof(std::int32_t);
        Tensor tok_loc(
            g_resolved_tok.memory_span().subspan(lane_i32_off, static_cast<std::size_t>(Bs) * 4U),
            DType::I32, {Bs});
        ops::resolve_prev_tokens(b.d_ltok, b.ltok_t, b.d_lrows, b.d_lgpuprev, tok_loc, exec);

        Tensor prev_h_loc{};
        if (st.weights.owns_lm_head && st.mtp_exec != nullptr) {
            prev_h_loc = Tensor(g_mtp_prev_h.memory_span(), DType::BF16, {H, Bs});
            ops::gather_state_field(
                b.state_view_loc, st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                0, b.d_llive, prev_h_loc, exec);
        }

        Tensor norm_loc(g_adp_norm_loc.memory_span(), DType::BF16, {H, Bs});
        Tensor raw_loc(g_raw_h.memory_span(), DType::BF16, {H, Bs});
        Tensor dfc_loc{};
        if (st.dflash_exec != nullptr && g_dflash_cap_loc.data != nullptr) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            dfc_loc = Tensor(g_dflash_cap_loc.memory_span(), DType::BF16, {nt * H, Bs});
        }

        BatchedTextStepInput bin{};
        bin.token_ids           = tok_loc.view({1, Bs});
        bin.positions           = b.d_lpos.view({1, Bs});
        bin.rope_positions      = b.d_lrpos.view({1, Bs});
        bin.valid_columns       = b.d_llive;
        bin.table_rows          = b.d_lrows;
        bin.main_kv             = b.main_kv;
        bin.state               = b.state_view_loc;
        bin.dflash_captures     = dfc_loc;
        bin.external_hidden_in  = pp_in_loc;
        bin.external_hidden_out = pp_out_loc;
        bin.external_pp_io      = has_pp;
        bin.residual_out        = (st.mtp_exec != nullptr) ? raw_loc : Tensor{};
        bin.slot_tokens         = Bs;
        bin.microbatch_id       = cmd.microbatch_id;
        bin.graph_capture_mode  = b.use_graph;
        bin.zero_source         = false;
        st.text_exec->forward_batched(bin, norm_loc, ws, exec);

        if (st.weights.owns_lm_head) {
            // Update MTP continuation_hidden & MTP KV state for local lane (fixes P-06!)
            if (st.mtp_exec != nullptr) {
                ops::scatter_state_field(
                    raw_loc, b.state_view_loc,
                    st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, b.d_llive,
                    exec);
                MtpStepInput min{};
                min.token_ids          = tok_loc.view({1, Bs});
                min.conditioning       = prev_h_loc;
                min.embedding_enabled  = Tensor(b.d_lemben.memory_span().subspan(0, static_cast<std::size_t>(Bs) * 4U), DType::I32, {Bs});
                min.positions          = b.d_lppos.view({1, Bs});
                min.rope_positions     = b.d_lprpos.view({1, Bs});
                min.valid_columns      = b.d_llive;
                min.table_rows         = b.d_lrows;
                min.mtp_kv             = b.mtp_kv;
                min.slot_tokens        = Bs;
                min.graph_capture_mode = b.use_graph;
                min.zero_source        = false;
                Tensor dummy_n{};
                st.mtp_exec->forward_batched(min, dummy_n, nullptr, ws, exec);
            }

            // Slot-aligned AllGather: norm_loc [H, B_slot] -> norm_all [H, B_all_pad] (0 copies!)
            Tensor norm_all(g_norm_h.memory_span(), DType::BF16, {H, Ball});
            group_all_gather(st.comm_bindings.adp_group, norm_loc, norm_all, exec);

            // Gather DFlash captures across ADP lanes so TP-sharded DFlash sees all sequences!
            if (st.dflash_exec != nullptr && dfc_loc.data != nullptr) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                Tensor dfc_all(g_dflash_cap.memory_span(), DType::BF16, {nt * H, Ball});
                group_all_gather(st.comm_bindings.adp_group, dfc_loc, dfc_all, exec);
                st.dflash_exec->materialize_prefix(dfc_all, b.d_pos.view({1, Ball}), b.d_live,
                                                   b.d_rows, 0, 1, b.state_view, b.df_full_ptr, ws,
                                                   exec);
            }
        }
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(body_key, exec, body_fn);
    } else {
        body_fn();
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_loc, exec, p_exec);
    }
}

void Qwen35StepExecutor::run_adp_decode_head(const BatchedStepBinding& b, WorkspaceArena& ws,
                                             const ExecutionView& exec) {
    if (!st.weights.owns_lm_head) { return; }
    const std::int32_t H    = b.H;
    const std::int32_t Bs   = b.B_slot;
    const std::int32_t Ball = b.B;
    const bool fast_g       = (b.spath == common::SamplingPathKind::FastGreedy);

    const common::DecodeGraphKey head_key{
        static_cast<std::uint32_t>(Bs),
        1U,
        b.spath,
        common::GraphPhaseKind::SplitHead,
        true,
        -1,
    };

    auto head_fn = [&]() {
        Tensor norm_all(g_norm_h.memory_span(), DType::BF16, {H, Ball});
        Tensor out_all(g_out_tokens.memory_span(), DType::I32, {Ball});
        const auto lp = make_batched_logprob_outputs(Ball, 1, b.any_lp);
        st.vocab_exec->sample_step(norm_all, st.weights.output_head.weight,
                                   fast_g ? nullptr : b.d_scfg, b.d_pos, b.d_live, Tensor{},
                                   Tensor{}, fast_g, ops::kSamplePurposeDecode, out_all, Tensor{},
                                   ws, exec, lp.enabled() ? &lp : nullptr);
        Tensor ltok_mut = b.ltok_t;
        ops::commit_row_tokens(out_all, Tensor{}, b.d_rows, b.d_live, ltok_mut, b.tcnt_t, Tensor{},
                               Tensor{}, exec);
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(head_key, exec, head_fn);
    } else {
        head_fn();
    }
}

void Qwen35StepExecutor::run_adp_spec_proposal(const model::StepCommand& /*cmd*/,
                                               const BatchedStepBinding& b, WorkspaceArena& ws,
                                               const ExecutionView& exec) {
    const std::int32_t H    = b.H;
    const std::int32_t Bs   = b.B_slot;
    const std::int32_t Ball = b.B;
    const std::int32_t W    = b.W;
    const std::int32_t K    = W - 1;
    const std::size_t lane_slot_off =
        static_cast<std::size_t>(b.adp_plan.adp_rank) * static_cast<std::size_t>(Bs);

    const common::DecodeGraphKey prop_key{
        static_cast<std::uint32_t>(Bs),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecProposal,
        true,
        -1,
    };

    auto prop_fn = [&]() {
        Tensor anc_all(g_resolved_tok.memory_span(), DType::I32, {Ball});
        ops::resolve_prev_tokens(b.d_host_tok, b.ltok_t, b.d_rows, b.d_gpuprev, anc_all, exec);
        if (!st.weights.owns_lm_head) { return; }

        Tensor drafts_all(g_drafts.memory_span(), DType::I32, {K, Ball});

        if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr) {
            Tensor anc_loc(
                g_resolved_tok.memory_span().subspan(lane_slot_off * 4U,
                                                     static_cast<std::size_t>(Bs) * 4U),
                DType::I32, {Bs});
            Tensor cond_a(g_mtp_prev_h.memory_span(), DType::BF16, {H, Bs});
            Tensor raw_a(g_mtp_raw_a.memory_span(), DType::BF16, {H, Bs});
            Tensor raw_b(g_mtp_raw_b.memory_span(), DType::BF16, {H, Bs});
            Tensor mnorm_loc(g_adp_mtp_norm_loc.memory_span(), DType::BF16, {H, Bs});
            Tensor mnorm_all(g_mtp_norm.memory_span(), DType::BF16, {H, Ball});
            Tensor step_tok_all(g_draft_step.memory_span(), DType::I32, {Ball});
            Tensor step_tok_loc(
                g_draft_step.memory_span().subspan(lane_slot_off * 4U,
                                                   static_cast<std::size_t>(Bs) * 4U),
                DType::I32, {Bs});
            Tensor pos_step_loc(g_mtp_pos_cur.memory_span(), DType::I32, {Bs});
            Tensor rpos_step_loc(g_mtp_rpos_cur.memory_span(), DType::I32, {Bs});

            ops::gather_state_field(
                b.state_view_loc, st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                0, b.d_llive, cond_a, exec);

            for (std::int32_t d = 0; d < K; ++d) {
                MtpStepInput min{};
                min.token_ids         = (d == 0) ? anc_loc.view({1, Bs}) : step_tok_loc.view({1, Bs});
                min.conditioning      = (d == 0) ? cond_a : ((d % 2 == 1) ? raw_a : raw_b);
                min.embedding_enabled = Tensor(b.d_lemben.memory_span().subspan(0, static_cast<std::size_t>(Bs) * 4U), DType::I32, {Bs});
                if (d == 0) {
                    min.positions      = b.d_lppos.view({1, Bs});
                    min.rope_positions = b.d_lprpos.view({1, Bs});
                } else if (d == 1) {
                    min.positions      = b.d_lpos.view({1, Bs});
                    min.rope_positions = b.d_lrpos.view({1, Bs});
                } else {
                    min.positions      = pos_step_loc.view({1, Bs});
                    min.rope_positions = rpos_step_loc.view({1, Bs});
                }
                min.valid_columns      = b.d_llive;
                min.table_rows         = b.d_lrows;
                min.mtp_kv             = b.mtp_kv;
                min.slot_tokens        = Bs;
                min.graph_capture_mode = b.use_graph;
                min.zero_source        = false;

                Tensor& next_raw = (d % 2 == 0) ? raw_a : raw_b;
                st.mtp_exec->forward_batched(min, mnorm_loc, &next_raw, ws, exec);
                group_all_gather(st.comm_bindings.adp_group, mnorm_loc, mnorm_all, exec);
                st.mtp_exec->propose_top1(mnorm_all, (*st.vocab_exec), b.d_pos, b.d_live,
                                          st.config.use_indexed_proposal, step_tok_all, ws, exec);

                copy_rows_async(
                    drafts_all.memory_span().subspan(static_cast<std::size_t>(d) * 4U,
                                                     drafts_all.bytes() -
                                                         static_cast<std::size_t>(d) * 4U),
                    static_cast<std::size_t>(K) * 4U, step_tok_all.const_memory_span(), 4U, 4U,
                    static_cast<std::size_t>(Ball), exec);
                if (d == 1 && K > 2) {
                    Tensor v_ids_all(g_verify_ids.memory_span(), DType::I32, {W, Ball});
                    Tensor v_pos_all(g_verify_pos.memory_span(), DType::I32, {W, Ball});
                    Tensor v_rpos_all(g_verify_rpos.memory_span(), DType::I32, {W, Ball});
                    ops::prepare_verify_inputs(anc_all, drafts_all, b.d_rpos, b.d_ext, v_ids_all,
                                               v_rpos_all, exec);
                    ops::prepare_verify_inputs(anc_all, drafts_all, b.d_pos, b.d_ext, v_ids_all,
                                               v_pos_all, exec);
                    Tensor v_pos_loc(
                        g_verify_pos.memory_span().subspan(
                            lane_slot_off * static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * 4U),
                        DType::I32, {W, Bs});
                    Tensor v_rpos_loc(
                        g_verify_rpos.memory_span().subspan(
                            lane_slot_off * static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * 4U),
                        DType::I32, {W, Bs});
                    copy_rows_async(pos_step_loc.memory_span(), 4U,
                                    v_pos_loc.const_memory_span().subspan(4U, v_pos_loc.bytes() - 4U),
                                    static_cast<std::size_t>(W) * 4U, 4U,
                                    static_cast<std::size_t>(Bs), exec);
                    copy_rows_async(rpos_step_loc.memory_span(), 4U,
                                    v_rpos_loc.const_memory_span().subspan(4U, v_rpos_loc.bytes() - 4U),
                                    static_cast<std::size_t>(W) * 4U, 4U,
                                    static_cast<std::size_t>(Bs), exec);
                } else if (d >= 2 && d + 1 < K) {
                    Tensor v_pos_loc(
                        g_verify_pos.memory_span().subspan(
                            lane_slot_off * static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * 4U),
                        DType::I32, {W, Bs});
                    Tensor v_rpos_loc(
                        g_verify_rpos.memory_span().subspan(
                            lane_slot_off * static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * 4U),
                        DType::I32, {W, Bs});
                    const std::size_t col_off = static_cast<std::size_t>(d) * 4U;
                    copy_rows_async(
                        pos_step_loc.memory_span(), 4U,
                        v_pos_loc.const_memory_span().subspan(col_off, v_pos_loc.bytes() - col_off),
                        static_cast<std::size_t>(W) * 4U, 4U, static_cast<std::size_t>(Bs), exec);
                    copy_rows_async(
                        rpos_step_loc.memory_span(), 4U,
                        v_rpos_loc.const_memory_span().subspan(col_off, v_rpos_loc.bytes() - col_off),
                        static_cast<std::size_t>(W) * 4U, 4U, static_cast<std::size_t>(Bs), exec);
                }
            }
        } else if (st.config.speculative == model::SpeculativeKind::DFlash &&
                   st.dflash_exec != nullptr) {
            // ADP + DFlash: TP-sharded DFlash runs directly over slot-aligned [B_all_pad]!
            DFlashProposeInput din{};
            din.anchors       = anc_all;
            din.frontiers     = b.d_pos;
            din.valid_columns = b.d_vcol;
            din.table_rows    = b.d_rows;
            din.live_rows     = b.d_live;
            din.state         = b.state_view;
            if (b.df_full_ptr != nullptr) { din.full_kv = b.df_full_kv; }
            din.block_width          = W;
            din.use_indexed_proposal = st.config.use_indexed_proposal;
            din.sampling_configs     = b.d_scfg;

            DFlashProposeOutputs dout{};
            dout.drafts = drafts_all;
            if (st.model_cfg.dflash.is_v2) {
                const std::int32_t topk =
                    static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
                dout.candidate_ids = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, Ball});
                dout.proposal_q    = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, Ball});
                dout.confidence    = Tensor(g_df2_conf.memory_span(), DType::FP32, {K, Ball});
            }
            st.dflash_exec->propose_block(din, (*st.vocab_exec), dout, ws, exec);
        }
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(prop_key, exec, prop_fn);
    } else {
        prop_fn();
    }
}

void Qwen35StepExecutor::run_adp_spec_target(const model::StepCommand& cmd,
                                             const BatchedStepBinding& b, WorkspaceArena& ws,
                                             const ExecutionView& exec) {
    const auto& rid          = st.topo.rank(st.config.rank);
    const std::int32_t H     = b.H;
    const std::int32_t Bs    = b.B_slot;
    const std::int32_t Ball  = b.B;
    const std::int32_t W     = b.W;
    const std::int32_t K     = W - 1;
    const std::int32_t T_loc = W * Bs;
    const std::int32_t T_all = W * Ball;
    const std::size_t lane_slot_off =
        static_cast<std::size_t>(b.adp_plan.adp_rank) * static_cast<std::size_t>(Bs);
    const bool has_pp = (rid.pp.size > 1U && st.stage_rt != nullptr);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    Tensor pp_in_loc  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {H, T_loc}) : Tensor{};
    Tensor pp_out_loc = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {H, T_loc}) : Tensor{};

    if (has_pp && !st.stage_rt->is_first_stage()) {
        st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_loc, p_exec, exec);
    }

    ops::LinearReplayRecordView replay_view{};
    const ops::LinearReplayRecordView* replay_ptr = nullptr;
    if (st.replay_layout.total_bytes > 0U &&
        st.replay_backing.size() >= st.replay_layout.total_bytes) {
        replay_view = ops::bind_linear_replay_records(st.replay_backing.span(),
                                                      st.replay_layout.with_width(W));
        replay_ptr  = &replay_view;
    }

    const common::DecodeGraphKey target_key{
        static_cast<std::uint32_t>(Bs),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecTarget,
        true,
        -1,
    };

    auto target_fn = [&]() {
        Tensor anc_all(g_resolved_tok.memory_span(), DType::I32, {Ball});
        Tensor drafts_all(g_drafts.memory_span(), DType::I32, {K, Ball});
        Tensor v_ids_all(g_verify_ids.memory_span(), DType::I32, {W, Ball});
        Tensor v_pos_all(g_verify_pos.memory_span(), DType::I32, {W, Ball});
        Tensor v_rpos_all(g_verify_rpos.memory_span(), DType::I32, {W, Ball});
        ops::prepare_verify_inputs(anc_all, drafts_all, b.d_rpos, b.d_ext, v_ids_all, v_rpos_all,
                                   exec);
        ops::prepare_verify_inputs(anc_all, drafts_all, b.d_pos, b.d_ext, v_ids_all, v_pos_all,
                                   exec);

        const std::size_t w_lane_bytes =
            lane_slot_off * static_cast<std::size_t>(W) * sizeof(std::int32_t);
        const std::size_t w_loc_bytes =
            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * sizeof(std::int32_t);
        Tensor v_ids_loc(g_verify_ids.memory_span().subspan(w_lane_bytes, w_loc_bytes), DType::I32,
                         {W, Bs});
        Tensor v_pos_loc(g_verify_pos.memory_span().subspan(w_lane_bytes, w_loc_bytes), DType::I32,
                         {W, Bs});
        Tensor v_rpos_loc(g_verify_rpos.memory_span().subspan(w_lane_bytes, w_loc_bytes), DType::I32,
                          {W, Bs});

        Tensor norm_loc(g_adp_norm_loc.memory_span(), DType::BF16, {H, T_loc});
        Tensor raw_loc(g_raw_h.memory_span(), DType::BF16, {H, T_loc});
        Tensor dfc_loc{};
        if (st.dflash_exec != nullptr && g_dflash_cap_loc.data != nullptr) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            dfc_loc = Tensor(g_dflash_cap_loc.memory_span(), DType::BF16, {nt * H, T_loc});
        }

        BatchedTextStepInput bin{};
        bin.token_ids           = v_ids_loc;
        bin.positions           = v_pos_loc;
        bin.rope_positions      = v_rpos_loc;
        bin.valid_columns       = b.d_lvcol;
        bin.table_rows          = b.d_lrows;
        bin.main_kv             = b.main_kv;
        bin.state               = b.state_view_loc;
        bin.replay_records      = replay_ptr;
        bin.dflash_captures     = dfc_loc;
        bin.external_hidden_in  = pp_in_loc;
        bin.external_hidden_out = pp_out_loc;
        bin.external_pp_io      = has_pp;
        bin.residual_out        = (st.mtp_exec != nullptr) ? raw_loc : Tensor{};
        bin.slot_tokens         = T_loc;
        bin.microbatch_id       = cmd.microbatch_id;
        bin.graph_capture_mode  = b.use_graph;
        bin.zero_source         = false;
        st.text_exec->forward_batched(bin, norm_loc, ws, exec);

        if (st.weights.owns_lm_head) {
            Tensor norm_all(g_norm_h.memory_span(), DType::BF16, {H, T_all});
            group_all_gather(st.comm_bindings.adp_group, norm_loc, norm_all, exec);
            if (st.dflash_exec != nullptr && dfc_loc.data != nullptr) {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                Tensor dfc_all(g_dflash_cap.memory_span(), DType::BF16, {nt * H, T_all});
                group_all_gather(st.comm_bindings.adp_group, dfc_loc, dfc_all, exec);
            }
        }
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(target_key, exec, target_fn);
    } else {
        target_fn();
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_loc, exec, p_exec);
    }
}

void Qwen35StepExecutor::run_adp_spec_decision(const BatchedStepBinding& b, WorkspaceArena& ws,
                                               const ExecutionView& exec,
                                               bool capture_verify_head_only) {
    const auto& rid          = st.topo.rank(st.config.rank);
    const std::int32_t H     = b.H;
    const std::int32_t Bs    = b.B_slot;
    const std::int32_t Ball  = b.B;
    const std::int32_t W     = b.W;
    const std::int32_t K     = W - 1;
    const std::int32_t T_loc = W * Bs;
    const std::int32_t T_all = W * Ball;
    const bool fast_g        = (b.spath == common::SamplingPathKind::FastGreedy);
    const std::size_t lane_slot_off =
        static_cast<std::size_t>(b.adp_plan.adp_rank) * static_cast<std::size_t>(Bs);

    Tensor norm_all(g_norm_h.memory_span(), DType::BF16, {H, T_all});
    Tensor raw_loc(g_raw_h.memory_span(), DType::BF16, {H, T_loc});
    Tensor drafts_all(g_drafts.memory_span(), DType::I32, {K, Ball});
    Tensor drafts_loc(
        g_drafts.memory_span().subspan(
            lane_slot_off * static_cast<std::size_t>(K) * 4U,
            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(K) * 4U),
        DType::I32, {K, Bs});
    Tensor v_pos_all(g_verify_pos.memory_span(), DType::I32, {W, Ball});
    Tensor v_pos_loc(
        g_verify_pos.memory_span().subspan(
            lane_slot_off * static_cast<std::size_t>(W) * 4U,
            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * 4U),
        DType::I32, {W, Bs});
    Tensor v_rpos_loc(
        g_verify_rpos.memory_span().subspan(
            lane_slot_off * static_cast<std::size_t>(W) * 4U,
            static_cast<std::size_t>(Bs) * static_cast<std::size_t>(W) * 4U),
        DType::I32, {W, Bs});
    Tensor lic_tok_all(g_licensed_tokens.memory_span(), DType::I32, {W, Ball});
    Tensor lic_cnt_all(g_licensed_counts.memory_span(), DType::I32, {Ball});
    Tensor lic_cnt_loc(
        g_licensed_counts.memory_span().subspan(lane_slot_off * 4U,
                                                static_cast<std::size_t>(Bs) * 4U),
        DType::I32, {Bs});

    Tensor dfc_all{};
    if (st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_all = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, T_all});
    }
    Tensor df2_cids_v{};
    Tensor df2_pq_v{};
    if (st.config.speculative == model::SpeculativeKind::DFlash && st.dflash_exec != nullptr &&
        st.model_cfg.dflash.is_v2 && g_df2_cids.data != nullptr) {
        const std::int32_t topk = static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
        df2_cids_v              = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, Ball});
        df2_pq_v                = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, Ball});
    }

    ops::LinearReplayRecordView replay_view{};
    const ops::LinearReplayRecordView* replay_ptr = nullptr;
    if (st.replay_layout.total_bytes > 0U &&
        st.replay_backing.size() >= st.replay_layout.total_bytes) {
        replay_view = ops::bind_linear_replay_records(st.replay_backing.span(),
                                                      st.replay_layout.with_width(W));
        replay_ptr  = &replay_view;
    }

    auto run_verify_head = [&]() {
        if (!st.weights.owns_lm_head) { return; }
        const auto lp = make_batched_logprob_outputs(Ball, W, b.any_lp);
        st.vocab_exec->verify_and_accept(
            norm_all, st.weights.output_head.weight, b.d_scfg, drafts_all, b.d_ext, b.d_pos,
            b.d_vcol, b.d_live, lic_tok_all, lic_cnt_all, ws, exec,
            (df2_cids_v.data != nullptr) ? &df2_cids_v : nullptr,
            (df2_pq_v.data != nullptr) ? &df2_pq_v : nullptr, fast_g,
            lp.enabled() ? &lp : nullptr);
    };

    auto run_fold_commit_align = [&]() {
        if (replay_ptr != nullptr) {
            st.text_exec->fold_speculative_state(*replay_ptr, b.state_view_loc, lic_cnt_loc, exec);
        }
        if (!st.weights.owns_lm_head) { return; }

        Tensor commit_col_all(g_commit_col.memory_span(), DType::I32, {Ball});
        Tensor accept_cnt_all(g_accept_cnt.memory_span(), DType::I32, {Ball});
        Tensor ltok_mut = b.ltok_t;
        ops::commit_row_tokens(lic_tok_all, lic_cnt_all, b.d_rows, b.d_live, ltok_mut, b.tcnt_t,
                               commit_col_all, accept_cnt_all, exec);

        if (st.mtp_exec != nullptr) {
            Tensor commit_col_loc(
                g_commit_col.memory_span().subspan(lane_slot_off * 4U,
                                                   static_cast<std::size_t>(Bs) * 4U),
                DType::I32, {Bs});
            Tensor accept_cnt_loc(
                g_accept_cnt.memory_span().subspan(lane_slot_off * 4U,
                                                   static_cast<std::size_t>(Bs) * 4U),
                DType::I32, {Bs});
            ops::scatter_state_batch_columns(
                raw_loc.view({H, W, Bs}), commit_col_loc, b.state_view_loc,
                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, exec);

            Tensor align_cond = ws.alloc_tensor(DType::BF16, {H, K * Bs});
            Tensor align_pos  = ws.alloc_tensor(DType::I32, {K, Bs});
            Tensor align_rpos = ws.alloc_tensor(DType::I32, {K, Bs});
            const std::size_t k_cb = static_cast<std::size_t>(K) * static_cast<std::size_t>(H) * 2U;
            const std::size_t w_cb = static_cast<std::size_t>(W) * static_cast<std::size_t>(H) * 2U;
            copy_rows_async(align_cond.memory_span(), k_cb, raw_loc.const_memory_span(), w_cb, k_cb,
                            static_cast<std::size_t>(Bs), exec);
            copy_rows_async(align_pos.memory_span(), static_cast<std::size_t>(K) * 4U,
                            v_pos_loc.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(K) * 4U, static_cast<std::size_t>(Bs), exec);
            copy_rows_async(align_rpos.memory_span(), static_cast<std::size_t>(K) * 4U,
                            v_rpos_loc.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(K) * 4U, static_cast<std::size_t>(Bs), exec);

            MtpStepInput ain{};
            ain.token_ids          = drafts_loc;
            ain.conditioning       = align_cond;
            ain.embedding_enabled  = Tensor(b.d_lemben.memory_span().subspan(0, static_cast<std::size_t>(K * Bs) * 4U), DType::I32, {K * Bs});
            ain.positions          = align_pos;
            ain.rope_positions     = align_rpos;
            ain.valid_columns      = accept_cnt_loc;
            ain.table_rows         = b.d_lrows;
            ain.mtp_kv             = b.mtp_kv;
            ain.slot_tokens        = K * Bs;
            ain.graph_capture_mode = b.use_graph;
            ain.zero_source        = false;
            Tensor dummy_norm{};
            st.mtp_exec->forward_batched(ain, dummy_norm, nullptr, ws, exec);
        }

        if (st.dflash_exec != nullptr && dfc_all.data != nullptr) {
            st.dflash_exec->materialize_prefix(dfc_all, v_pos_all, lic_cnt_all, b.d_rows, 0,
                                               static_cast<std::uint32_t>(W), b.state_view,
                                               b.df_full_ptr, ws, exec);
        }
    };

    if (!capture_verify_head_only && !b.spec_capture_targets.empty() && replay_ptr != nullptr) {
        const std::int32_t lane_beg = b.adp_plan.adp_rank * Bs;
        const std::int32_t lane_end = lane_beg + Bs;
        for (const auto& sc : b.spec_capture_targets) {
            if (sc.work_index >= b.adp_plan.work_to_slot.size()) { continue; }
            const std::int32_t gslot = b.adp_plan.work_to_slot[sc.work_index];
            if (gslot < lane_beg || gslot >= lane_end) { continue; }
            const std::int32_t lrow = gslot - lane_beg;
            const ops::LinearReplayFoldRow frow{
                .source_offset      = static_cast<std::int64_t>(sc.src_state_offset),
                .destination_offset = static_cast<std::int64_t>(sc.dst_state_offset),
                .commit_columns     = static_cast<std::int32_t>(sc.cap_cols),
            };
            st.text_exec->fold_speculative_state_rows(
                *replay_ptr, b.state_view_loc.arena_base,
                std::span<const ops::LinearReplayFoldRow>(&frow, 1), exec, lrow);
            if (st.mtp_exec != nullptr && st.weights.owns_lm_head &&
                st.ctx_layout.continuation_field_idx != UINT32_MAX && sc.cap_cols >= 1U &&
                sc.cap_cols <= static_cast<std::uint32_t>(W) && raw_loc.data != nullptr) {
                const auto cfield = st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx);
                const std::size_t col_b = static_cast<std::size_t>(H) * 2U;
                const std::size_t src_off =
                    (static_cast<std::size_t>(lrow) * static_cast<std::size_t>(W) +
                     static_cast<std::size_t>(sc.cap_cols - 1U)) *
                    col_b;
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + cfield.offset_bytes,
                                                        col_b),
                    raw_loc.const_memory_span().subspan(src_off, col_b), exec);
            }
        }
    }

    if (rid.pp.size == 1U) {
        const common::DecodeGraphKey dec_key{
            static_cast<std::uint32_t>(Bs),
            static_cast<std::uint32_t>(W),
            b.spath,
            common::GraphPhaseKind::SpecDecision,
            true,
            -1,
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(dec_key, exec, [&]() {
                run_verify_head();
                run_fold_commit_align();
            });
        } else {
            run_verify_head();
            run_fold_commit_align();
        }
    if (!capture_verify_head_only && !b.spec_capture_targets.empty() && st.dflash_exec != nullptr &&
        st.weights.owns_lm_head && st.ctx_layout.dflash_swa_k_field_idx != UINT32_MAX &&
        st.ctx_layout.dflash_swa_v_field_idx != UINT32_MAX) {
        const auto kf = st.ctx_layout.state_field(st.ctx_layout.dflash_swa_k_field_idx);
        const auto vf = st.ctx_layout.state_field(st.ctx_layout.dflash_swa_v_field_idx);
        const std::size_t k_bytes = static_cast<std::size_t>(kf.layers) * kf.layer_stride_bytes;
        const std::size_t v_bytes = static_cast<std::size_t>(vf.layers) * vf.layer_stride_bytes;
        const std::int32_t lane_beg = b.adp_plan.adp_rank * Bs;
        const std::int32_t lane_end = lane_beg + Bs;
        for (const auto& sc : b.spec_capture_targets) {
            if (sc.work_index >= b.adp_plan.work_to_slot.size()) { continue; }
            const std::int32_t gslot = b.adp_plan.work_to_slot[sc.work_index];
            if (gslot < lane_beg || gslot >= lane_end) { continue; }
            if (sc.live_state_offset == context::kInvalidByteOffset ||
                sc.dst_state_offset == context::kInvalidByteOffset ||
                sc.live_state_offset == sc.dst_state_offset) {
                continue;
            }
            if (vf.offset_bytes >= kf.offset_bytes) {
                const std::size_t span_bytes = (vf.offset_bytes - kf.offset_bytes) + v_bytes;
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + kf.offset_bytes,
                                                        span_bytes),
                    b.state_view_loc.arena_base.subspan(sc.live_state_offset + kf.offset_bytes,
                                                        span_bytes),
                    exec);
            } else {
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + kf.offset_bytes, k_bytes),
                    b.state_view_loc.arena_base.subspan(sc.live_state_offset + kf.offset_bytes, k_bytes),
                    exec);
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + vf.offset_bytes, v_bytes),
                    b.state_view_loc.arena_base.subspan(sc.live_state_offset + vf.offset_bytes, v_bytes),
                    exec);
            }
        }
    }

        return;
    }

    if (st.weights.owns_lm_head) {
        const common::DecodeGraphKey vh_key{
            static_cast<std::uint32_t>(Bs),
            static_cast<std::uint32_t>(W),
            b.spath,
            common::GraphPhaseKind::SpecDecision,
            true,
            0,
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(vh_key, exec, run_verify_head);
        } else {
            run_verify_head();
        }
    }
    if (capture_verify_head_only) { return; }

    pp_ctrl_broadcast_backward(lic_cnt_loc, exec);

    const common::DecodeGraphKey fc_key{
        static_cast<std::uint32_t>(Bs),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecDecision,
        true,
        1,
    };
    if (b.use_graph) {
        (void)st.graph_suite.run_phase(fc_key, exec, run_fold_commit_align);
    } else {
        run_fold_commit_align();
    }
    if (!capture_verify_head_only && !b.spec_capture_targets.empty() && st.dflash_exec != nullptr &&
        st.weights.owns_lm_head && st.ctx_layout.dflash_swa_k_field_idx != UINT32_MAX &&
        st.ctx_layout.dflash_swa_v_field_idx != UINT32_MAX) {
        const auto kf = st.ctx_layout.state_field(st.ctx_layout.dflash_swa_k_field_idx);
        const auto vf = st.ctx_layout.state_field(st.ctx_layout.dflash_swa_v_field_idx);
        const std::size_t k_bytes = static_cast<std::size_t>(kf.layers) * kf.layer_stride_bytes;
        const std::size_t v_bytes = static_cast<std::size_t>(vf.layers) * vf.layer_stride_bytes;
        const std::int32_t lane_beg = b.adp_plan.adp_rank * Bs;
        const std::int32_t lane_end = lane_beg + Bs;
        for (const auto& sc : b.spec_capture_targets) {
            if (sc.work_index >= b.adp_plan.work_to_slot.size()) { continue; }
            const std::int32_t gslot = b.adp_plan.work_to_slot[sc.work_index];
            if (gslot < lane_beg || gslot >= lane_end) { continue; }
            if (sc.live_state_offset == context::kInvalidByteOffset ||
                sc.dst_state_offset == context::kInvalidByteOffset ||
                sc.live_state_offset == sc.dst_state_offset) {
                continue;
            }
            if (vf.offset_bytes >= kf.offset_bytes) {
                const std::size_t span_bytes = (vf.offset_bytes - kf.offset_bytes) + v_bytes;
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + kf.offset_bytes,
                                                        span_bytes),
                    b.state_view_loc.arena_base.subspan(sc.live_state_offset + kf.offset_bytes,
                                                        span_bytes),
                    exec);
            } else {
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + kf.offset_bytes, k_bytes),
                    b.state_view_loc.arena_base.subspan(sc.live_state_offset + kf.offset_bytes, k_bytes),
                    exec);
                copy_bytes_async(
                    b.state_view_loc.arena_base.subspan(sc.dst_state_offset + vf.offset_bytes, v_bytes),
                    b.state_view_loc.arena_base.subspan(sc.live_state_offset + vf.offset_bytes, v_bytes),
                    exec);
            }
        }
    }

}

StepSubmitStatus Qwen35StepExecutor::execute_adp_batched_step(const GpuStepContext& ctx,
                                                              bool is_spec) {
    if (ctx.command.work.empty()) { return StepSubmitStatus::Completed; }
    const auto b = pack_adp_batched_step(ctx, is_spec);
    return run_batched_step_pipeline(ctx, EnvelopeSyncInfo{}, b);
}

} // namespace ninfer::models::qwen3_5
