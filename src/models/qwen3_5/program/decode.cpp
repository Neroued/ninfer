#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

void Qwen35StepExecutor::pack_draft_valid(std::byte* pin, const std::int32_t* extents, int rows,
                                          int width) const {
    // Inactive rows have zero extent. Each proposal step consumes one contiguous mask.
    auto* valid = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.draft_valid_off);
    for (int step = 0; step < width - 1; ++step) {
        for (int row = 0; row < rows; ++row) { valid[step * rows + row] = step < extents[row]; }
    }
}

BatchedStepBinding Qwen35StepExecutor::pack_batched_step(const GpuStepContext& ctx,
                                                         const EnvelopeSyncInfo& si,
                                                         bool is_spec) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);

    std::int32_t W =
        is_spec ? std::max(static_cast<std::int32_t>(cmd.verify_width), si.verify_w) : 1;
    const bool allow_graph =
        cmd.use_graph && st.config.enable_graph && (!si.coupled || si.domain_use_graph);
    const std::int32_t B_act = is_zero_src ? 0 : static_cast<std::int32_t>(cmd.work.size());
    std::int32_t B           = B_act;
    if (allow_graph && cmd.graph_bucket_rows > 0U) {
        B = std::max(B, static_cast<std::int32_t>(cmd.graph_bucket_rows));
    }
    if (si.coupled && si.max_batch > 0) { B = std::max(B, si.max_batch); }
    if (B <= 0) { B = 1; }
    if (is_spec && allow_graph && !si.domain_any_ragged) {
        W = static_cast<std::int32_t>(
            common::select_graph_verify_width(W, B, st.config.draft_tokens, st.dev_ctx.properties()));
    }
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t T = W * B;

    const bool split_head_decision =
        (!is_spec &&
         ((!is_zero_src && cmd.split_head_decision) ||
          (is_zero_src && si.coupled && vtp_replicas > 1U &&
           (cmd.split_head_decision || si.domain_any_split_head))));
    bool any_spec_grammar          = false;
    if (is_spec && !is_zero_src) {
        for (const auto& w : cmd.work) {
            if (w.has_grammar_mask) {
                any_spec_grammar = true;
                break;
            }
        }
    }

    // Pack fixed step metadata into slot's pinned buffer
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

    if (!is_zero_src) { prepare_penalty_rows(cmd.work, ctx.workspace, exec); }

    bool any_pen = false, any_ms = false, any_lp = false;
    std::int32_t max_top_lp_k = 0;
    std::size_t compact_words = 0;

    const std::int32_t fallback_row =
        (B_act > 0) ? static_cast<std::int32_t>(cmd.work[0].table_row) : 0;
    const std::int64_t fallback_dst =
        (B_act > 0) ? static_cast<std::int64_t>(cmd.work[0].dst_state_offset)
                    : static_cast<std::int64_t>(context::kInvalidByteOffset);

    for (std::int32_t b = 0; b < B; ++b) {
        if (b < B_act) {
            const auto& w = cmd.work[static_cast<std::size_t>(b)];
            const std::int32_t pos_kv   = static_cast<std::int32_t>(w.token_offset);
            const std::int32_t pos_rope =
                pos_kv + (w.mrope.enabled ? w.mrope.t_delta : 0);
            h_tok[b]     = w.input_tokens.empty() ? 0 : w.input_tokens[0];
            h_pos[b]     = pos_kv;
            h_ppos[b]    = std::max(0, pos_kv - 1);
            h_rpos[b]    = pos_rope;
            h_prpos[b]   = std::max(0, pos_rope - 1);
            h_rows[b]    = static_cast<std::int32_t>(w.table_row);
            h_live[b]    = 1;
            h_gpuprev[b] = w.use_gpu_prev_token ? 1 : 0;
            const std::int32_t k_bud =
                is_spec ? std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), W - 1)
                        : 0;
            h_ext[b]  = k_bud;
            h_vcol[b] = 1 + k_bud;
            h_sst[b]  = w.zero_init_state
                            ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                            : static_cast<std::int64_t>(w.src_state_offset);
            h_dst[b]  = static_cast<std::int64_t>(w.dst_state_offset);
            if (!split_head_decision) {
                h_scfg[b] = build_row_sampling(w, any_pen, any_ms, any_lp, max_top_lp_k, exec);
                if (!any_spec_grammar && w.has_grammar_mask && !w.grammar_mask.empty()) {
                    (void)pack_compact_grammar_mask_row(h_scfg[b], w.grammar_mask, 1 + k_bud,
                                                        h_gmask, compact_words,
                                                        w.grammar_mask_word_begin);
                    any_ms = true;
                }
            } else {
                h_scfg[b] = ops::SamplingConfig{};
            }
        } else {
            h_tok[b]     = 0;
            h_pos[b]     = 0;
            h_ppos[b]    = 0;
            h_rpos[b]    = 0;
            h_prpos[b]   = 0;
            h_rows[b]    = fallback_row;
            h_live[b]    = 0;
            h_gpuprev[b] = 0;
            h_ext[b]     = 0;
            h_vcol[b]    = 0;
            h_sst[b]     = static_cast<std::int64_t>(context::kInvalidByteOffset);
            h_dst[b]     = fallback_dst;
            h_scfg[b]    = ops::SamplingConfig{};
        }
        for (std::int32_t j = 0; j < W; ++j) {
            h_emben[b * W + j] = (b < B_act) ? 1 : 0;
        }
    }

    // G-02 / G-03: SplitHead copies only body metadata; normal/masked copies header + compact shard masks!
    if (is_spec && st.mtp_exec) pack_draft_valid(pin, h_ext, B, W);
    const std::size_t copy_sz =
        split_head_decision
            ? st.meta_layout.sampling_cfgs_off
            : (st.meta_layout.grammar_masks_off + compact_words * sizeof(std::uint32_t));
    copy_bytes_async(st.fixed_meta_dev.span().subspan(0, copy_sz),
                     st.slot_meta_pinned[cmd.flight_slot].span().subspan(0, copy_sz), exec);

    Tensor d_host_tok = meta_tensor(st.meta_layout.tokens_off, DType::I32, {B});
    Tensor d_pos      = meta_tensor(st.meta_layout.positions_off, DType::I32, {B});
    Tensor d_ppos     = meta_tensor(st.meta_layout.prev_pos_off, DType::I32, {B});
    Tensor d_rpos     = meta_tensor(st.meta_layout.rope_positions_off, DType::I32, {B});
    Tensor d_prpos    = meta_tensor(st.meta_layout.prev_rope_pos_off, DType::I32, {B});
    Tensor d_rows     = meta_tensor(st.meta_layout.table_rows_off, DType::I32, {B});
    Tensor d_live     = meta_tensor(st.meta_layout.live_rows_off, DType::I32, {B});
    Tensor d_gpuprev  = meta_tensor(st.meta_layout.use_gpu_prev_off, DType::I32, {B});
    Tensor d_ext      = meta_tensor(st.meta_layout.extents_off, DType::I32, {B});
    Tensor d_vcol     = meta_tensor(st.meta_layout.valid_cols_off, DType::I32, {B});
    Tensor d_sst      = meta_tensor(st.meta_layout.state_src_off, DType::I64, {B});
    Tensor d_dst      = meta_tensor(st.meta_layout.state_dst_off, DType::I64, {B});
    Tensor d_emben    = meta_tensor(st.meta_layout.emb_enabled_off, DType::I32, {B});
    const auto* d_scfg = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const std::byte*>(st.fixed_meta_dev.data()) + st.meta_layout.sampling_cfgs_off);

    ops::StateImageBatchView state_view{};
    state_view.arena_base  = arena_span(ctx.device_arena);
    state_view.src_offsets = d_sst;
    state_view.dst_offsets = d_dst;
    state_view.image_bytes = st.ctx_layout.compiled.device_state_bytes;
    state_view.num_seqs    = B;

    auto main_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.main_kv_track_id,
                                                  arena_span(ctx.device_arena), ctx.aux_pool,
                                                  local_cp_rank, local_cp_size);
    ops::PagedKvTrackView mtp_kv{};
    if (st.mtp_exec != nullptr && st.ctx_layout.mtp_kv_track_id != UINT32_MAX) {
        mtp_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.mtp_kv_track_id,
                                                arena_span(ctx.device_arena), ctx.aux_pool,
                                                local_cp_rank, local_cp_size);
    }
    std::optional<ops::PagedKvTrackView> df_full_kv;
    if (st.dflash_exec != nullptr && st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
        df_full_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                    arena_span(ctx.device_arena), ctx.aux_pool,
                                                    local_cp_rank, local_cp_size);
    }

    if (si.coupled && si.domain_any_lp) { any_lp = true; }
    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    const common::SamplingPathKind spath =
        any_lp ? common::SamplingPathKind::CandidateLogprob
               : (any_ms ? common::SamplingPathKind::CandidateMasked
                         : common::SamplingPathKind::FastGreedy);

    Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    Tensor tcnt_t =
        (spath != common::SamplingPathKind::FastGreedy)
            ? Tensor(st.token_counts_dev.span(), DType::I32,
                     {static_cast<std::int32_t>(st.weights.token_domain()), max_active_seqs})
            : Tensor{};

    const bool use_graph =
        allow_graph &&
        !(si.coupled && (si.domain_any_ragged || si.max_tokens > T || si.max_samp > B));
    const auto moe_regime = (si.coupled && si.domain_any_ragged) ? comm::MoeRegime::Prefill
                                                                 : comm::MoeRegime::Decode;

    BatchedStepBinding out{};
    if (vtp_replicas > 1U && si.coupled) {
        out.config_scope = common::CoupledVocabExecutor::resolve_scope(
            *ctx.envelope, si.domain_any_ragged, si.domain_any_split_head, si.domain_any_ms);
    }
    out.is_zero_src         = is_zero_src;
    out.is_spec             = is_spec;
    out.any_pen             = any_pen;
    out.any_ms              = any_ms;
    out.any_lp              = any_lp;
    out.max_top_lp_k        = max_top_lp_k;
    out.any_spec_grammar    = any_spec_grammar;
    out.split_head_decision = split_head_decision;
    out.use_graph           = use_graph;
    out.B_act               = B_act;
    out.B                   = B;
    out.W                   = W;
    out.H                   = H;
    out.T                   = T;
    out.collective_slot_tokens = si.coupled ? std::max(T, si.max_tokens) : T;
    out.moe_regime          = moe_regime;
    out.spath               = spath;
    out.d_host_tok          = d_host_tok;
    out.d_pos               = d_pos;
    out.d_ppos              = d_ppos;
    out.d_rpos              = d_rpos;
    out.d_prpos             = d_prpos;
    out.d_rows              = d_rows;
    out.d_live              = d_live;
    out.d_gpuprev           = d_gpuprev;
    out.d_ext               = d_ext;
    out.d_vcol              = d_vcol;
    out.d_sst               = d_sst;
    out.d_dst               = d_dst;
    out.d_emben             = d_emben;
    out.d_scfg              = d_scfg;
    out.state_view          = state_view;
    out.main_kv             = main_kv;
    out.mtp_kv              = mtp_kv;
    out.df_full_kv           = df_full_kv;
    out.ltok_t               = ltok_t;
    out.tcnt_t               = tcnt_t;
    out.spec_capture_targets = bind_capture_targets(cmd);
    return out;
}

void Qwen35StepExecutor::run_decode_split_body(const model::StepCommand& cmd,
                                               const EnvelopeSyncInfo& si,
                                               const BatchedStepBinding& b, WorkspaceArena& ws,
                                               const ExecutionView& exec) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t H = b.H;
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    Tensor pp_in_b  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {H, B}) : Tensor{};
    Tensor pp_out_b = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {H, B}) : Tensor{};
    Tensor relay_b  = (has_pp && st.dflash_relay.needs_relay_buffer() && g_dflash_relay.data != nullptr)
                          ? Tensor(g_dflash_relay.memory_span(), DType::BF16,
                                   {H, B, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)})
                          : Tensor{};

    // P-01: Pre-Graph PP stage receive runs on (pipeline_exec, compute_exec) outside capture!
    if (has_pp && !st.stage_rt->is_first_stage()) {
        if (st.dflash_relay.receives_from_prev()) {
            const std::array<MemorySpan, 2> fields{
                pp_in_b.memory_span(),
                relay_b.memory_span().subspan(
                    0U, st.dflash_relay.incoming_bytes(static_cast<std::size_t>(B))),
            };
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        } else {
            st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_b, p_exec, exec);
        }
    }

    Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
    Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
    Tensor raw_b(g_raw_h.memory_span(), DType::BF16, {H, B});
    Tensor dfc_b{};
    if (st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_b = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, B});
    }

    auto make_text_in = [&](bool cap_mode) {
        BatchedTextStepInput bin{};
        bin.token_ids           = tok_b.view({1, B});
        bin.positions           = b.d_pos.view({1, B});
        bin.rope_positions      = b.d_rpos.view({1, B});
        bin.valid_columns       = b.d_live;
        bin.table_rows          = b.d_rows;
        bin.main_kv             = b.main_kv;
        bin.state               = b.state_view;
        bin.dflash_captures     = dfc_b;
        bin.dflash_relay_buf    = relay_b;
        bin.external_hidden_in  = pp_in_b;
        bin.external_hidden_out = pp_out_b;
        bin.external_pp_io      = has_pp;
        bin.residual_out        = (st.mtp_exec != nullptr || st.offload_moe) ? raw_b : Tensor{};
        bin.microbatch_id       = cmd.microbatch_id;
        bin.slot_tokens         = b.collective_slot_tokens;
        bin.moe_regime          = b.moe_regime;
        bin.graph_capture_mode  = cap_mode;
        bin.zero_source         = b.is_zero_src;
        return bin;
    };

    auto run_post_trunk_state = [&](const Tensor& prev_h, bool cap_mode) {
        if (!st.weights.owns_lm_head) { return; }
        if (st.mtp_exec != nullptr) {
            ops::scatter_state_field(
                raw_b, b.state_view,
                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, b.d_live, exec);
            MtpStepInput min{};
            min.token_ids          = tok_b.view({1, B});
            min.conditioning       = prev_h;
            min.embedding_enabled  = b.d_emben;
            min.positions          = b.d_ppos.view({1, B});
            min.rope_positions     = b.d_prpos.view({1, B});
            min.valid_columns      = b.d_live;
            min.table_rows         = b.d_rows;
            min.mtp_kv             = b.mtp_kv;
            min.slot_tokens        = si.coupled ? std::max(B, si.max_mtp_pairs) : B;
            min.moe_regime         = b.moe_regime;
            min.graph_capture_mode = cap_mode;
            min.zero_source        = b.is_zero_src;
            min.kv_only            = true;
            Tensor dummy_norm{};
            st.mtp_exec->forward_batched(min, dummy_norm, nullptr, ws, exec);
        }
        if (st.dflash_exec != nullptr && dfc_b.data != nullptr) {
            st.dflash_exec->materialize_prefix(dfc_b, b.d_pos.view({1, B}), b.d_live, b.d_rows, 0,
                                               1, b.state_view,
                                               b.df_full_kv ? &*b.df_full_kv : nullptr, ws, exec);
        }
    };

    const common::DecodeGraphKey body_key{
        static_cast<std::uint32_t>(B),
        1U,
        common::SamplingPathKind::FastGreedy, // Shared across all sampling modes & grammar!
        common::GraphPhaseKind::SplitBody,
        -1,
        b.is_zero_src,
    };

    if (b.is_zero_src) {
        const bool cap_z = b.use_graph && !st.offload_moe;
        auto z_body_fn = [&]() {
            auto phase_scope = ws.scope();
            BatchedTextStepInput bin{};
            bin.slot_tokens        = b.collective_slot_tokens;
            bin.moe_regime         = b.moe_regime;
            bin.microbatch_id      = cmd.microbatch_id;
            bin.graph_capture_mode = cap_z;
            bin.zero_source        = true;
            Tensor dummy_norm{};
            st.text_exec->forward_batched(bin, dummy_norm, ws, exec);
            if (st.weights.owns_lm_head && st.mtp_exec != nullptr) {
                MtpStepInput min{};
                min.slot_tokens        = si.coupled ? std::max(B, si.max_mtp_pairs) : B;
                min.moe_regime         = b.moe_regime;
                min.graph_capture_mode = cap_z;
                min.zero_source        = true;
                min.kv_only            = true;
                Tensor dummy_mtp{};
                st.mtp_exec->forward_batched(min, dummy_mtp, nullptr, ws, exec);
            }
        };
        if (cap_z) {
            (void)st.graph_suite.run_phase(body_key, exec, z_body_fn);
        } else {
            z_body_fn();
        }
        return;
    }

    if (b.use_graph && st.offload_moe) {
        // P-08: Per-layer segmented CUDA Graph for LocalOffloadMoeBackend!
        ops::resolve_prev_tokens(b.d_host_tok, b.ltok_t, b.d_rows, b.d_gpuprev, tok_b, exec);
        Tensor prev_h{};
        if (st.weights.owns_lm_head && st.mtp_exec != nullptr) {
            prev_h = Tensor(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
            ops::gather_state_field(
                b.state_view, st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0,
                b.d_live, prev_h, exec);
        }
        auto bin = make_text_in(false);
        st.text_exec->forward_batched_offload_segmented(bin, norm_b, st.graph_suite, body_key,
                                                        offload_stages, ws, exec);
        run_post_trunk_state(prev_h, false);
    } else {
        auto body_fn = [&]() {
            auto phase_scope = ws.scope();
            ops::resolve_prev_tokens(b.d_host_tok, b.ltok_t, b.d_rows, b.d_gpuprev, tok_b, exec);
            Tensor prev_h{};
            if (st.weights.owns_lm_head && st.mtp_exec != nullptr) {
                prev_h = Tensor(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
                ops::gather_state_field(
                    b.state_view, st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                    0, b.d_live, prev_h, exec);
            }
            auto bin = make_text_in(b.use_graph);
            st.text_exec->forward_batched(bin, norm_b, ws, exec);
            run_post_trunk_state(prev_h, b.use_graph);
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(body_key, exec, body_fn);
        } else {
            body_fn();
        }
    }

    // P-01: Post-Graph PP stage send outside capture so pipeline_exec overlaps next microbatch!
    if (has_pp && !st.stage_rt->is_last_stage()) {
        if (st.dflash_relay.sends_to_next()) {
            const std::array<ConstMemorySpan, 2> fields{
                pp_out_b.const_memory_span(),
                relay_b.const_memory_span().subspan(
                    0U, st.dflash_relay.outgoing_bytes(static_cast<std::size_t>(B))),
            };
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        } else {
            st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_b, exec, p_exec);
        }
    }
}

void Qwen35StepExecutor::run_decode_split_head(const EnvelopeSyncInfo& si,
                                               const BatchedStepBinding& b, WorkspaceArena& ws,
                                               const ExecutionView& exec) {
    if (!st.weights.owns_lm_head) { return; }
    if (b.is_zero_src && vtp_replicas <= 1U) { return; }
    const std::int32_t B = b.B;
    const std::int32_t H = b.H;
    const bool fast_g    = (b.spath == common::SamplingPathKind::FastGreedy);

    const common::DecodeGraphKey head_key{
        static_cast<std::uint32_t>(B),
        1U,
        b.spath,
        common::GraphPhaseKind::SplitHead,
        -1,
        b.is_zero_src,
    };

    auto head_fn = [&]() {
        auto phase_scope = ws.scope();
        if (b.is_zero_src) {
            const std::int32_t Bs = (si.coupled && si.max_samp > B) ? si.max_samp : B;
            Tensor z_norm         = ws.alloc_tensor(DType::BF16, {H, Bs});
            Tensor z_out          = ws.alloc_tensor(DType::I32, {Bs});
            zero_device_bytes_kernel_async(z_norm.memory_span(), exec);
            const auto lp = make_batched_logprob_outputs(Bs, 1, b.any_lp);
            if (Bs > B) {
                Tensor z_pos  = ws.alloc_tensor(DType::I32, {Bs});
                Tensor z_live = ws.alloc_tensor(DType::I32, {Bs});
                zero_device_bytes_kernel_async(z_pos.memory_span(), exec);
                zero_device_bytes_kernel_async(z_live.memory_span(), exec);
                st.vocab_exec->sample_step(z_norm, st.weights.output_head.weight,
                                           fast_g ? nullptr : b.d_scfg, z_pos, z_live, Tensor{},
                                           Tensor{}, fast_g, ops::SamplePurpose::Decode, z_out,
                                           Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr,
                                           b.config_scope);
            } else {
                st.vocab_exec->sample_step(z_norm, st.weights.output_head.weight,
                                           fast_g ? nullptr : b.d_scfg, b.d_pos, b.d_live, Tensor{},
                                           Tensor{}, fast_g, ops::SamplePurpose::Decode, z_out,
                                           Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr,
                                           b.config_scope);
            }
            return;
        }
        Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
        Tensor out_b(g_out_tokens.memory_span(), DType::I32, {B});
        const auto lp = make_batched_logprob_outputs(B, 1, b.any_lp);
        if (si.coupled && vtp_replicas > 1U && si.max_samp > B) {
            auto psc              = ws.scope();
            const std::int32_t Bs = si.max_samp;
            Tensor nh_pad         = ws.alloc_tensor(DType::BF16, {H, Bs});
            Tensor pos_pad        = ws.alloc_tensor(DType::I32, {Bs});
            Tensor liv_pad        = ws.alloc_tensor(DType::I32, {Bs});
            Tensor out_pad        = ws.alloc_tensor(DType::I32, {Bs});
            zero_device_bytes_kernel_async(nh_pad.memory_span(), exec);
            zero_device_bytes_kernel_async(pos_pad.memory_span(), exec);
            zero_device_bytes_kernel_async(liv_pad.memory_span(), exec);
            copy_bytes_async(nh_pad.memory_span().subspan(0, norm_b.bytes()),
                             norm_b.const_memory_span(), exec);
            copy_bytes_async(pos_pad.memory_span().subspan(0, b.d_pos.bytes()),
                             b.d_pos.const_memory_span(), exec);
            copy_bytes_async(liv_pad.memory_span().subspan(0, b.d_live.bytes()),
                             b.d_live.const_memory_span(), exec);
            const auto lp_pad = make_batched_logprob_outputs(Bs, 1, b.any_lp);
            st.vocab_exec->sample_step(nh_pad, st.weights.output_head.weight,
                                       fast_g ? nullptr : b.d_scfg, pos_pad, liv_pad, Tensor{},
                                       Tensor{}, fast_g, ops::SamplePurpose::Decode, out_pad,
                                       Tensor{}, ws, exec, lp_pad.enabled() ? &lp_pad : nullptr,
                                       b.config_scope);
            copy_bytes_async(out_b.memory_span(),
                             out_pad.const_memory_span().subspan(0, out_b.bytes()), exec);
        } else {
            st.vocab_exec->sample_step(norm_b, st.weights.output_head.weight,
                                       fast_g ? nullptr : b.d_scfg, b.d_pos, b.d_live, Tensor{},
                                       Tensor{}, fast_g, ops::SamplePurpose::Decode, out_b,
                                       Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr,
                                       b.config_scope);
        }
        Tensor ltok_mut = b.ltok_t;
        ops::commit_row_tokens(out_b, Tensor{}, b.d_rows, b.d_live, ltok_mut, b.tcnt_t, Tensor{},
                               Tensor{}, exec);
    };

    // Rank-local configs require different collectives from the cached portable head.
    if (b.use_graph && b.config_scope == common::SamplingConfigScope::Portable) {
        (void)st.graph_suite.run_phase(head_key, exec, head_fn);
    } else {
        head_fn();
    }
}

StepSubmitStatus Qwen35StepExecutor::execute_batched_step(const GpuStepContext& ctx,
                                                          const EnvelopeSyncInfo& si) {
    const auto& cmd        = ctx.command;
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);

    // Pure-Decode ZeroSource flows through pack_batched_step -> run_decode_split_body/head so it
    // matches MoeRegime::Decode, captures a dedicated lightweight ZeroSource CUDA Graph, and
    // synchronizes SplitHead x VTP when vtp_replicas > 1. Prefill/Hybrid ZeroSource stays ragged.
    const bool zero_src_pure_decode = is_zero_src && si.coupled && !si.domain_is_spec &&
                                      !si.domain_any_ragged && si.max_batch > 0 &&
                                      si.max_tokens == si.max_batch;
    if (is_zero_src && si.coupled && !si.domain_is_spec && !zero_src_pure_decode) {
        execute_zero_source_non_spec(ctx, si);
        return StepSubmitStatus::Completed;
    }

    const bool is_spec =
        (cmd.mode == model::StepMode::SpeculativeVerify) || (is_zero_src && si.domain_is_spec);
    const auto b = pack_batched_step(ctx, si, is_spec);
    return run_batched_step_pipeline(ctx, si, b);
}

StepSubmitStatus Qwen35StepExecutor::run_batched_step_pipeline(const GpuStepContext& ctx,
                                                               const EnvelopeSyncInfo& si,
                                                               const BatchedStepBinding& b) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    const auto& rid  = st.topo.rank(st.config.rank);

    auto run_extra_warmup_heads = [&](auto&& run_head_fn) {
        if (!warmup_capture_extra_heads || !b.use_graph || !st.weights.owns_lm_head ||
            (b.is_zero_src && vtp_replicas <= 1U)) {
            return;
        }
        BatchedStepBinding extra = b;
        extra.tcnt_t =
            Tensor(st.token_counts_dev.span(), DType::I32,
                   {static_cast<std::int32_t>(st.weights.token_domain()), max_active_seqs});
        extra.any_ms             = true;
        extra.any_lp             = false;
        extra.spath              = common::SamplingPathKind::CandidateMasked;
        run_head_fn(extra);
    };

    if (!b.is_spec) {
        run_decode_split_body(cmd, si, b, ws, exec);
        if (b.split_head_decision) {
            pending_decisions[cmd.flight_slot] = PendingDecisionState{
                .active    = true,
                .step_id   = cmd.step_id,
                .stage     = model::DecisionStage::HeadSampling,
                .binding   = b,
                .sync_info = si,
            };
            return StepSubmitStatus::AwaitingDecision;
        }
        auto run_head = [&](const BatchedStepBinding& hb) {
            run_decode_split_head(si, hb, ws, exec);
        };
        run_head(b);
        run_extra_warmup_heads(run_head);
        slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
        enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
        return StepSubmitStatus::Completed;
    }

    // 4-Stage Speculative Verify (shared heavy SpecTarget graph across unconstrained & grammar!)
    run_spec_proposal_stage(cmd, b, ws, exec);

    // G-01: When any sequence has grammar, read back proposed drafts asynchronously BEFORE SpecTarget
    // so CPU TaskPool computes all K+1 masks strictly overlapped with the 64-layer SpecTarget GPU pass!
    if (b.any_spec_grammar && is_token_authority() && b.B_act > 0 && b.W > 1) {
        const std::size_t draft_bytes = static_cast<std::size_t>(b.W - 1) *
                                        static_cast<std::size_t>(b.B_act) * sizeof(std::int32_t);
        copy_bytes_async(
            st.slot_draft_readback_pinned[cmd.flight_slot].span().subspan(0, draft_bytes),
            g_drafts.const_memory_span().subspan(0, draft_bytes), exec);
        st.proposal_ready_events[cmd.flight_slot].record(exec);
    }

    // PP > 1 backward draft broadcast runs outside capture between SpecProposal and SpecTarget!
    if (rid.pp.size > 1U && !b.is_zero_src && b.W > 1) {
        const std::int32_t K = b.W - 1;
        Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, b.B});
        pp_ctrl_broadcast_backward(drafts_kb, exec);
    }

    run_spec_target_stage(cmd, b, ws, exec);

    if (b.any_spec_grammar) {
        pending_decisions[cmd.flight_slot] = PendingDecisionState{
            .active    = true,
            .step_id   = cmd.step_id,
            .stage     = model::DecisionStage::DraftProposal,
            .binding   = b,
            .sync_info = si,
        };
        return StepSubmitStatus::AwaitingDecision;
    }

    auto run_decision = [&](const BatchedStepBinding& db, bool verify_head_only) {
        run_spec_decision_stage(db, ws, exec, verify_head_only);
    };
    run_decision(b, false);
    run_extra_warmup_heads([&](const BatchedStepBinding& extra) {
        run_decision(extra, true);
    });
    slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::qwen3_5
