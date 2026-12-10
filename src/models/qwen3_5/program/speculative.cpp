#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

void Qwen35StepExecutor::run_speculative_verify_body(const GpuStepContext& ctx,
                                                     const EnvelopeSyncInfo& si,
                                                     const BatchedStepBinding& b) {
    const auto& cmd         = ctx.command;
    const auto& exec        = ctx.compute_stream;
    auto& ws                = ctx.workspace;
    const auto& rid         = st.topo.rank(st.config.rank);
    const std::int32_t B    = b.B;
    const std::int32_t W    = b.W;
    const std::int32_t H    = b.H;
    const std::int32_t T    = b.T;
    const bool any_ms       = b.any_ms;
    const bool use_graph    = b.use_graph;
    const bool is_zero_src  = b.is_zero_src;
    const auto& d_host_tok  = b.d_host_tok;
    const auto& d_pos       = b.d_pos;
    const auto& d_ppos      = b.d_ppos;
    const auto& d_rows      = b.d_rows;
    const auto& d_live      = b.d_live;
    const auto& d_gpuprev   = b.d_gpuprev;
    const auto& d_ext       = b.d_ext;
    const auto& d_vcol      = b.d_vcol;
    const auto& d_emben     = b.d_emben;
    const auto* d_scfg      = b.d_scfg;
    const auto& state_view  = b.state_view;
    const auto& main_kv     = b.main_kv;
    const auto& mtp_kv      = b.mtp_kv;
    const auto& df_full_kv  = b.df_full_kv;
    const auto* df_full_ptr = b.df_full_ptr;
    Tensor ltok_t           = b.ltok_t;
    const auto& tcnt_t      = b.tcnt_t;
    (void)rid;
    (void)si;
    (void)T;

    const std::int32_t K = W - 1;
    Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
    ops::resolve_prev_tokens(d_host_tok, ltok_t, d_rows, d_gpuprev, anc_b, exec);

    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor df2_cids_v{};
    Tensor df2_pq_v{};

    if (is_zero_src) {
        // Coupled DP2 ZeroSource SpecVerify mirror: exact same collectives, 0 active tokens!
        if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr &&
            st.weights.owns_lm_head) {
            Tensor z_norm = ws.alloc_tensor(DType::BF16, {H, B});
            Tensor z_out  = ws.alloc_tensor(DType::I32, {B});
            zero_device_bytes_kernel_async(z_norm.memory_span(), exec);
            for (std::int32_t d = 0; d < K; ++d) {
                MtpStepInput min{};
                min.slot_tokens        = B;
                min.graph_capture_mode = use_graph;
                min.zero_source        = true;
                Tensor dn{};
                st.mtp_exec->forward_batched(min, dn, nullptr, ws, exec);
                if (vtp_replicas > 1U) {
                    st.mtp_exec->propose_top1(z_norm, (*st.vocab_exec), d_pos, d_live,
                                           st.config.use_indexed_proposal, z_out, ws, exec);
                }
            }
        }
        BatchedTextStepInput bin{};
        bin.slot_tokens        = T;
        bin.microbatch_id      = cmd.microbatch_id;
        bin.graph_capture_mode = use_graph;
        bin.zero_source        = true;
        Tensor dummy_n{};
        st.text_exec->forward_batched(bin, dummy_n, ws, exec);
        if (st.weights.owns_lm_head && vtp_replicas > 1U) {
            Tensor z_wb = ws.alloc_tensor(DType::BF16, {H, T});
            zero_device_bytes_kernel_async(z_wb.memory_span(), exec);
            Tensor z_lt(g_licensed_tokens.memory_span(), DType::I32, {W, B});
            Tensor z_lc(g_licensed_counts.memory_span(), DType::I32, {B});
            st.vocab_exec->verify_and_accept(z_wb, st.weights.output_head.weight, d_scfg,
                                         drafts_kb, d_ext, d_pos, d_vcol, d_live, z_lt,
                                         z_lc, ws, exec, nullptr, nullptr, !any_ms);
        }
        if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr &&
            st.weights.owns_lm_head) {
            MtpStepInput ain{};
            ain.slot_tokens        = K * B;
            ain.graph_capture_mode = use_graph;
            ain.zero_source        = true;
            Tensor dn{};
            st.mtp_exec->forward_batched(ain, dn, nullptr, ws, exec);
        }
    } else {
    if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr &&
        st.weights.owns_lm_head) {
        Tensor cond_a(g_mtp_prev_h.memory_span(), DType::BF16, {H, B});
        Tensor raw_a(g_mtp_raw_a.memory_span(), DType::BF16, {H, B});
        Tensor raw_b(g_mtp_raw_b.memory_span(), DType::BF16, {H, B});
        Tensor mnorm(g_mtp_norm.memory_span(), DType::BF16, {H, B});
        Tensor step_tok(g_draft_step.memory_span(), DType::I32, {B});
        Tensor pos_step(g_mtp_pos_cur.memory_span(), DType::I32, {B});

        ops::gather_state_field(
            state_view, st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0,
            d_live, cond_a, exec);

        // Copy prev_pos into mutable pos_step; we also prepare all W verify positions after
        for (std::int32_t d = 0; d < K; ++d) {
            // Compute position for MTP round d: frontier - 1 + d
            // Use prepare_verify_inputs with dummy? Even simpler: store offset positions!
            // Wait: for d == 0 use d_ppos (frontier - 1); for d >= 1 use d_pos + (d - 1)!
            MtpStepInput min{};
            min.token_ids    = (d == 0) ? anc_b.view({1, B}) : step_tok.view({1, B});
            min.conditioning = (d == 0) ? cond_a : ((d % 2 == 1) ? raw_a : raw_b);
            min.embedding_enabled = d_emben;
            if (d == 0) {
                min.positions = d_ppos.view({1, B});
            } else if (d == 1) {
                min.positions = d_pos.view({1, B});
            } else {
                // Build [W, B] positions via prepare_verify_inputs on round 1?
                // Use verify_pos row (d - 1) after precomputing verify_pos!
                min.positions = pos_step.view({1, B});
            }
            min.valid_columns      = d_live;
            min.table_rows         = d_rows;
            min.mtp_kv             = mtp_kv;
            min.graph_capture_mode = use_graph;
            min.zero_source        = is_zero_src;

            Tensor& next_raw = (d % 2 == 0) ? raw_a : raw_b;
            st.mtp_exec->forward_batched(min, mnorm, &next_raw, ws, exec);
            st.mtp_exec->propose_top1(mnorm, (*st.vocab_exec), min.positions.view({B}), d_live,
                                   st.config.use_indexed_proposal, step_tok, ws, exec);

            // Scatter step_tok[b] into drafts_kb[d, b] (pitch = K * 4 bytes)
            copy_rows_async(
                drafts_kb.memory_span().subspan(static_cast<std::size_t>(d) * 4U,
                                                drafts_kb.bytes() -
                                                    static_cast<std::size_t>(d) * 4U),
                static_cast<std::size_t>(K) * 4U, step_tok.const_memory_span(), 4U, 4U,
                static_cast<std::size_t>(B), exec);
            if (d == 1 && K > 2) {
                // Prepare verify_pos early so round d >= 2 can extract frontier + (d - 1)
                Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
                Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                ops::prepare_verify_inputs(anc_b, drafts_kb, d_pos, d_ext, v_ids, v_pos,
                                           exec);
                copy_rows_async(pos_step.memory_span(), 4U,
                                v_pos.const_memory_span().subspan(4U, v_pos.bytes() - 4U),
                                static_cast<std::size_t>(W) * 4U, 4U,
                                static_cast<std::size_t>(B), exec);
            } else if (d >= 2 && d + 1 < K) {
                Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
                const std::size_t col_off = static_cast<std::size_t>(d) * 4U;
                copy_rows_async(
                    pos_step.memory_span(), 4U,
                    v_pos.const_memory_span().subspan(col_off, v_pos.bytes() - col_off),
                    static_cast<std::size_t>(W) * 4U, 4U, static_cast<std::size_t>(B),
                    exec);
            }
        }
    } else if (st.config.speculative == model::SpeculativeKind::DFlash && st.dflash_exec != nullptr &&
               st.weights.owns_lm_head) {
        DFlashProposeInput din{};
        din.anchors              = anc_b;
        din.frontiers            = d_pos;
        din.valid_columns        = d_vcol;
        din.table_rows           = d_rows;
        din.live_rows            = d_live;
        din.state                = state_view;
        if (df_full_ptr != nullptr) { din.full_kv = df_full_kv; }
        din.block_width          = W;
        din.use_indexed_proposal = st.config.use_indexed_proposal;
        din.sampling_configs     = d_scfg;

        DFlashProposeOutputs dout{};
        dout.drafts = drafts_kb;
        if (st.model_cfg.dflash.is_v2) {
            const std::int32_t topk =
                static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
            df2_cids_v         = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, B});
            df2_pq_v           = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, B});
            dout.candidate_ids = df2_cids_v;
            dout.proposal_q    = df2_pq_v;
            dout.confidence    = Tensor(g_df2_conf.memory_span(), DType::FP32, {K, B});
        }
        st.dflash_exec->propose_block(din, (*st.vocab_exec), dout, ws, exec);
    }

    // Under PP > 1, broadcast proposed drafts_kb backward from Stage pp-1 to Stage 0!
    if (rid.pp.size > 1U) { pp_ctrl_broadcast_backward(drafts_kb, exec); }

    // Assemble [W, B] verify_ids & verify_pos
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    ops::prepare_verify_inputs(anc_b, drafts_kb, d_pos, d_ext, v_ids, v_pos, exec);

    // Target forward with ReplaySSM recording!
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor raw_wb(g_raw_h.memory_span(), DType::BF16, {H, T});
    Tensor dfc_wb{};
    if (st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, T});
    }

    ops::LinearReplayRecordView replay_view{};
    const ops::LinearReplayRecordView* replay_ptr = nullptr;
    if (st.replay_layout.total_bytes > 0U && st.replay_backing.size() >= st.replay_layout.total_bytes) {
        replay_view = ops::bind_linear_replay_records(st.replay_backing.span(),
                                                      st.replay_layout.with_width(W));
        replay_ptr  = &replay_view;
    }

    BatchedTextStepInput bin{};
    bin.token_ids          = v_ids;
    bin.positions          = v_pos;
    bin.valid_columns      = d_vcol;
    bin.table_rows         = d_rows;
    bin.main_kv            = main_kv;
    bin.state              = state_view;
    bin.replay_records     = replay_ptr;
    bin.dflash_captures    = dfc_wb;
    bin.residual_out       = (st.mtp_exec != nullptr) ? raw_wb : Tensor{};
    bin.microbatch_id      = cmd.microbatch_id;
    bin.graph_capture_mode = use_graph;
    bin.zero_source        = is_zero_src;
    st.text_exec->forward_batched(bin, norm_wb, ws, exec);

    Tensor lic_tok(g_licensed_tokens.memory_span(), DType::I32, {W, B});
    Tensor lic_cnt(g_licensed_counts.memory_span(), DType::I32, {B});
    if (st.weights.owns_lm_head) {
        st.vocab_exec->verify_and_accept(
            norm_wb, st.weights.output_head.weight, d_scfg, drafts_kb, d_ext, d_pos,
            d_vcol, d_live, lic_tok, lic_cnt, ws, exec,
            (df2_cids_v.data != nullptr) ? &df2_cids_v : nullptr,
            (df2_pq_v.data != nullptr) ? &df2_pq_v : nullptr, !any_ms);
    }

    // Under PP > 1, broadcast accepted lic_cnt backward so Stage 0 folds its GDN state!
    if (rid.pp.size > 1U) { pp_ctrl_broadcast_backward(lic_cnt, exec); }

    // Single-launch ReplaySSM fold for all local GDN layers on EVERY stage!
    if (replay_ptr != nullptr) {
        st.text_exec->fold_speculative_state(*replay_ptr, state_view, lic_cnt, exec);
    }

    if (st.weights.owns_lm_head) {
        Tensor commit_col(g_commit_col.memory_span(), DType::I32, {B});
        Tensor accept_cnt(g_accept_cnt.memory_span(), DType::I32, {B});
        ops::commit_row_tokens(lic_tok, lic_cnt, d_rows, d_live, ltok_t, tcnt_t,
                               commit_col, accept_cnt, exec);

        if (st.mtp_exec != nullptr) {
            // Save continuation_hidden at column (licensed_count - 1)
            ops::scatter_state_batch_columns(
                raw_wb.view({H, W, B}), commit_col, state_view,
                st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx), 0, exec);
            // Exact 1-layer target-conditioned MTP KV alignment for accepted columns 0..a-1!
            // Note: raw_wb[:, 0..K-1, b] is target hidden for positions frontier..frontier+K-1
            // paired with drafts_kb[0..K-1, b] -> only columns < accept_cnt[b] write mtp_kv!
            Tensor align_cond = ws.alloc_tensor(DType::BF16, {H, K * B});
            Tensor align_pos  = ws.alloc_tensor(DType::I32, {K, B});
            const std::size_t k_col_bytes =
                static_cast<std::size_t>(K) * static_cast<std::size_t>(H) * 2U;
            const std::size_t w_col_bytes =
                static_cast<std::size_t>(W) * static_cast<std::size_t>(H) * 2U;
            copy_rows_async(align_cond.memory_span(), k_col_bytes,
                            raw_wb.const_memory_span(), w_col_bytes, k_col_bytes,
                            static_cast<std::size_t>(B), exec);
            copy_rows_async(align_pos.memory_span(), static_cast<std::size_t>(K) * 4U,
                            v_pos.const_memory_span(), static_cast<std::size_t>(W) * 4U,
                            static_cast<std::size_t>(K) * 4U,
                            static_cast<std::size_t>(B), exec);

            Tensor emb_en_kb = meta_tensor(st.meta_layout.emb_enabled_off, DType::I32,
                                           {K * B});
            MtpStepInput ain{};
            ain.token_ids          = drafts_kb;
            ain.conditioning       = align_cond;
            ain.embedding_enabled  = emb_en_kb;
            ain.positions          = align_pos;
            ain.valid_columns      = accept_cnt;
            ain.table_rows         = d_rows;
            ain.mtp_kv             = mtp_kv;
            ain.graph_capture_mode = use_graph;
            ain.zero_source        = is_zero_src;
            Tensor dummy_norm{};
            st.mtp_exec->forward_batched(ain, dummy_norm, nullptr, ws, exec);
        }

        if (st.dflash_exec != nullptr && dfc_wb.data != nullptr) {
            st.dflash_exec->materialize_prefix(dfc_wb, v_pos, lic_cnt, d_rows, 0,
                                            static_cast<std::uint32_t>(W), state_view,
                                            df_full_ptr, ws, exec);
        }
    }
    } // end !is_zero_src

}

} // namespace ninfer::models::qwen3_5
