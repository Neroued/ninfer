#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

BatchedStepBinding Qwen35StepExecutor::pack_batched_step(const GpuStepContext& ctx,
                                                         const EnvelopeSyncInfo& si,
                                                         bool is_spec) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);

    const std::int32_t W = is_spec
                               ? std::max(static_cast<std::int32_t>(cmd.verify_width), si.verify_w)
                               : 1;
    const std::int32_t B_act = is_zero_src ? 0 : static_cast<std::int32_t>(cmd.work.size());
    std::int32_t B           = B_act;
    if (cmd.use_graph && st.config.enable_graph && cmd.graph_bucket_rows > 0U && !is_zero_src) {
        B = std::max(B, static_cast<std::int32_t>(cmd.graph_bucket_rows));
    }
    if (si.coupled && si.max_batch > 0) { B = std::max(B, si.max_batch); }
    if (B <= 0) { B = 1; }
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t T = W * B;

    // Pack fixed step metadata into slot's pinned buffer
    auto* pin          = static_cast<std::byte*>(st.slot_meta_pinned[cmd.flight_slot].data());
    auto* h_tok        = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.tokens_off);
    auto* h_pos        = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.positions_off);
    auto* h_ppos       = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.prev_pos_off);
    auto* h_rows       = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.table_rows_off);
    auto* h_live       = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.live_rows_off);
    auto* h_gpuprev    = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.use_gpu_prev_off);
    auto* h_ext        = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.extents_off);
    auto* h_vcol       = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.valid_cols_off);
    auto* h_sst        = reinterpret_cast<std::int64_t*>(pin + st.meta_layout.state_src_off);
    auto* h_dst        = reinterpret_cast<std::int64_t*>(pin + st.meta_layout.state_dst_off);
    auto* h_emben      = reinterpret_cast<std::int32_t*>(pin + st.meta_layout.emb_enabled_off);
    auto* h_scfg       = reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
    auto* h_gmask      = reinterpret_cast<std::uint32_t*>(pin + st.meta_layout.grammar_masks_off);

    bool any_pen = false, any_ms = false, any_gm = false;
    const std::int32_t fallback_row =
        (B_act > 0) ? static_cast<std::int32_t>(cmd.work[0].table_row) : 0;
    const std::int64_t fallback_dst =
        (B_act > 0) ? static_cast<std::int64_t>(cmd.work[0].dst_state_offset)
                    : static_cast<std::int64_t>(context::kInvalidByteOffset);

    for (std::int32_t b = 0; b < B; ++b) {
        if (b < B_act) {
            const auto& w = cmd.work[static_cast<std::size_t>(b)];
            const std::int32_t pos_eff =
                static_cast<std::int32_t>(w.token_offset) +
                (w.mrope.enabled ? w.mrope.t_delta : 0);
            h_tok[b]     = w.input_tokens.empty() ? 0 : w.input_tokens[0];
            h_pos[b]     = pos_eff;
            h_ppos[b]    = std::max(0, pos_eff - 1);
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
            h_scfg[b] = build_row_sampling(w, b, W, any_pen, any_ms, exec);
            if (w.has_grammar_mask && !w.grammar_mask.empty()) {
                any_gm = true;
                const std::size_t row_word_off =
                    static_cast<std::size_t>(b) * static_cast<std::size_t>(st.meta_layout.max_w) *
                    static_cast<std::size_t>(st.meta_layout.mask_words);
                const std::size_t cp =
                    std::min<std::size_t>(w.grammar_mask.size(),
                                          static_cast<std::size_t>(st.meta_layout.mask_words) *
                                              static_cast<std::size_t>(W));
                std::memcpy(h_gmask + row_word_off, w.grammar_mask.data(),
                            cp * sizeof(std::uint32_t));
            }
        } else {
            h_tok[b]     = 0;
            h_pos[b]     = 0;
            h_ppos[b]    = 0;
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

    const std::size_t copy_sz = any_gm ? st.meta_layout.total_bytes : st.meta_layout.header_bytes;
    copy_bytes_async(st.fixed_meta_dev.span().subspan(0, copy_sz),
                     st.slot_meta_pinned[cmd.flight_slot].span().subspan(0, copy_sz), exec);

    // Bind graph-stable Device tensors
    Tensor d_host_tok = meta_tensor(st.meta_layout.tokens_off, DType::I32, {B});
    Tensor d_pos      = meta_tensor(st.meta_layout.positions_off, DType::I32, {B});
    Tensor d_ppos     = meta_tensor(st.meta_layout.prev_pos_off, DType::I32, {B});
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
    ops::PagedKvTrackView df_full_kv{};
    const ops::PagedKvTrackView* df_full_ptr = nullptr;
    if (st.dflash_exec != nullptr && st.ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
        df_full_kv = st.ctx_layout.bind_paged_track(st.ctx_layout.dflash_full_kv_track_id,
                                                 arena_span(ctx.device_arena), ctx.aux_pool,
                                                 local_cp_rank, local_cp_size);
        df_full_ptr = &df_full_kv;
    }

    Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    // Bind st.token_counts_dev on the candidate-first (any_ms) graph so XGrammar + penalties
    // stay 100% inside Candidate-First CUDA Graph with ZERO Eager fallback (U8)!
    Tensor tcnt_t = any_ms
                        ? Tensor(st.token_counts_dev.span(), DType::I32,
                                 {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                  max_active_seqs})
                        : Tensor{};

    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    const bool use_graph = cmd.use_graph && st.config.enable_graph && !is_zero_src &&
                           !(si.coupled && (si.max_tokens > T || si.max_samp > B));
    // Distinct graph key encodes fast-greedy vs stochastic/masked so both can stay cached!
    const common::DecodeGraphKey gkey{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        any_ms, // reuse bool slot to separate fast-greedy vs full-vocab candidate graph!
    };


    BatchedStepBinding out{};
    out.is_zero_src = is_zero_src;
    out.is_spec     = is_spec;
    out.any_ms      = any_ms;
    out.use_graph   = use_graph;
    out.B_act       = B_act;
    out.B           = B;
    out.W           = W;
    out.H           = H;
    out.T           = T;
    out.gkey        = gkey;
    out.d_host_tok  = d_host_tok;
    out.d_pos       = d_pos;
    out.d_ppos      = d_ppos;
    out.d_rows      = d_rows;
    out.d_live      = d_live;
    out.d_gpuprev   = d_gpuprev;
    out.d_ext       = d_ext;
    out.d_vcol      = d_vcol;
    out.d_sst       = d_sst;
    out.d_dst       = d_dst;
    out.d_emben     = d_emben;
    out.d_scfg      = d_scfg;
    out.state_view  = state_view;
    out.main_kv     = main_kv;
    out.mtp_kv      = mtp_kv;
    out.df_full_kv  = df_full_kv;
    out.df_full_ptr = df_full_ptr;
    out.ltok_t      = ltok_t;
    out.tcnt_t      = tcnt_t;
    return out;
}

void Qwen35StepExecutor::run_decode_body(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                         const BatchedStepBinding& b) {
    const auto& cmd         = ctx.command;
    const auto& exec        = ctx.compute_stream;
    auto& ws                = ctx.workspace;
    const auto& rid         = st.topo.rank(st.config.rank);
    const std::int32_t B    = b.B;
    const std::int32_t H    = b.H;
    const bool any_ms       = b.any_ms;
    const bool use_graph    = b.use_graph;
    const bool is_zero_src  = b.is_zero_src;
    const auto& d_host_tok  = b.d_host_tok;
    const auto& d_pos       = b.d_pos;
    const auto& d_ppos      = b.d_ppos;
    const auto& d_rows      = b.d_rows;
    const auto& d_live      = b.d_live;
    const auto& d_gpuprev   = b.d_gpuprev;
    const auto& d_emben     = b.d_emben;
    const auto* d_scfg      = b.d_scfg;
    const auto& state_view  = b.state_view;
    const auto& main_kv     = b.main_kv;
    const auto& mtp_kv      = b.mtp_kv;
    const auto* df_full_ptr = b.df_full_ptr;
    Tensor ltok_t           = b.ltok_t;
    const auto& tcnt_t      = b.tcnt_t;
    (void)rid;
    (void)si;
    (void)d_ppos;
    (void)d_emben;
    (void)mtp_kv;
    (void)df_full_ptr;

    Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
    ops::resolve_prev_tokens(d_host_tok, ltok_t, d_rows, d_gpuprev, tok_b, exec);

    Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
    Tensor raw_b(g_raw_h.memory_span(), DType::BF16, {H, B});
    Tensor dfc_b{};
    if (st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_b = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, B});
    }

    // Capture prev continuation_hidden BEFORE main forward overwrites it
    Tensor prev_h{};
    if (st.weights.owns_lm_head && st.mtp_exec != nullptr) {
        prev_h = Tensor(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
        ops::gather_state_field(state_view,
                                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx),
                                0, d_live, prev_h, exec);
    }

    BatchedTextStepInput bin{};
    bin.token_ids          = tok_b.view({1, B});
    bin.positions          = d_pos.view({1, B});
    bin.valid_columns      = d_live;
    bin.table_rows         = d_rows;
    bin.main_kv            = main_kv;
    bin.state              = state_view;
    bin.dflash_captures    = dfc_b;
    bin.residual_out       = (st.mtp_exec != nullptr) ? raw_b : Tensor{};
    bin.microbatch_id      = cmd.microbatch_id;
    bin.slot_tokens        = si.coupled ? std::max(B, si.max_tokens) : B;
    bin.graph_capture_mode = use_graph;
    bin.zero_source        = is_zero_src;
    st.text_exec->forward_batched(bin, norm_b, ws, exec);

    if (st.weights.owns_lm_head) {
        if (st.mtp_exec != nullptr) {
            ops::scatter_state_field(
                raw_b, state_view,
                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, d_live,
                exec);
            MtpStepInput min{};
            min.token_ids          = tok_b.view({1, B});
            min.conditioning       = prev_h;
            min.embedding_enabled  = d_emben;
            min.positions          = d_ppos.view({1, B});
            min.valid_columns      = d_live;
            min.table_rows         = d_rows;
            min.mtp_kv             = mtp_kv;
            min.slot_tokens        = si.coupled ? std::max(B, si.max_mtp_pairs) : B;
            min.graph_capture_mode = use_graph;
            min.zero_source        = is_zero_src;
            Tensor dummy_norm{};
            st.mtp_exec->forward_batched(min, dummy_norm, nullptr, ws, exec);
        }
        if (st.dflash_exec != nullptr && dfc_b.data != nullptr) {
            st.dflash_exec->materialize_prefix(dfc_b, d_pos.view({1, B}), d_live, d_rows,
                                            0, 1, state_view, df_full_ptr, ws, exec);
        }
        Tensor out_b(g_out_tokens.memory_span(), DType::I32, {B});
        if (si.coupled && vtp_replicas > 1U && si.max_samp > B) {
            auto psc       = ws.scope();
            const std::int32_t Bs = si.max_samp;
            Tensor nh_pad  = ws.alloc_tensor(DType::BF16, {H, Bs});
            Tensor pos_pad = ws.alloc_tensor(DType::I32, {Bs});
            Tensor liv_pad = ws.alloc_tensor(DType::I32, {Bs});
            Tensor out_pad = ws.alloc_tensor(DType::I32, {Bs});
            zero_device_bytes_kernel_async(nh_pad.memory_span(), exec);
            zero_device_bytes_kernel_async(pos_pad.memory_span(), exec);
            zero_device_bytes_kernel_async(liv_pad.memory_span(), exec);
            copy_bytes_async(nh_pad.memory_span().subspan(0, norm_b.bytes()),
                             norm_b.const_memory_span(), exec);
            copy_bytes_async(pos_pad.memory_span().subspan(0, d_pos.bytes()),
                             d_pos.const_memory_span(), exec);
            copy_bytes_async(liv_pad.memory_span().subspan(0, d_live.bytes()),
                             d_live.const_memory_span(), exec);
            st.vocab_exec->sample_step(nh_pad, st.weights.output_head.weight,
                                   any_ms ? d_scfg : nullptr, pos_pad, liv_pad, Tensor{},
                                   Tensor{}, !any_ms, ops::kSamplePurposeDecode, out_pad,
                                   Tensor{}, ws, exec);
            copy_bytes_async(out_b.memory_span(),
                             out_pad.const_memory_span().subspan(0, out_b.bytes()), exec);
        } else {
            st.vocab_exec->sample_step(norm_b, st.weights.output_head.weight,
                                   any_ms ? d_scfg : nullptr, d_pos, d_live, Tensor{},
                                   Tensor{}, !any_ms, ops::kSamplePurposeDecode, out_b,
                                   Tensor{}, ws, exec);
        }
        ops::commit_row_tokens(out_b, Tensor{}, d_rows, d_live, ltok_t, tcnt_t,
                               Tensor{}, Tensor{}, exec);
    }

}

bool Qwen35StepExecutor::execute_batched_step(const GpuStepContext& ctx,
                                              const EnvelopeSyncInfo& si) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    const auto& rid        = st.topo.rank(st.config.rank);
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);
    if (is_zero_src && si.coupled && !si.domain_is_spec) {
        execute_zero_source_non_spec(ctx, si);
        return false;
    }
    const bool is_spec =
        (cmd.mode == model::StepMode::SpeculativeVerify) || (is_zero_src && si.domain_is_spec);
    if (!is_zero_src && rid.adp.size > 1U && st.comm_bindings.adp_group != nullptr) {
        if (!is_spec) { return execute_adp_decode(ctx); }
        if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr) {
            return execute_adp_spec_decode(ctx);
        }
    }

    const auto b  = pack_batched_step(ctx, si, is_spec);
    auto run_body = [&]() {
        if (!b.is_spec) {
            run_decode_body(ctx, si, b);
        } else {
            run_speculative_verify_body(ctx, si, b);
        }
    };

    if (b.use_graph) {
        st.graph_suite.run_or_capture(b.gkey, exec, run_body);
    } else {
        run_body();
    }

    slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    if (st.weights.owns_lm_head && b.B_act > 0) {
        if (!b.is_spec) {
            copy_bytes_async(
                ctx.output_staging.subspan(
                    0, static_cast<std::size_t>(b.B_act) * sizeof(std::int32_t)),
                g_out_tokens.const_memory_span().subspan(
                    0, static_cast<std::size_t>(b.B_act) * sizeof(std::int32_t)),
                exec);
        } else {
            const std::size_t tok_bytes = static_cast<std::size_t>(b.W) *
                                          static_cast<std::size_t>(b.B_act) * sizeof(std::int32_t);
            const std::size_t cnt_bytes =
                static_cast<std::size_t>(b.B_act) * sizeof(std::int32_t);
            copy_bytes_async(ctx.output_staging.subspan(0, tok_bytes),
                             g_licensed_tokens.const_memory_span().subspan(0, tok_bytes), exec);
            copy_bytes_async(ctx.output_staging.subspan(tok_bytes, cnt_bytes),
                             g_licensed_counts.const_memory_span().subspan(0, cnt_bytes), exec);
        }
    }
    return false;
}

} // namespace ninfer::models::qwen3_5
