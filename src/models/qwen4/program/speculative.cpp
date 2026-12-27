#include "qwen4/program/internal.h"

#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4 {

void Qwen4StepExecutor::run_spec_proposal_stage(const model::StepCommand& /*cmd*/,
                                                const BatchedStepBinding& b, WorkspaceArena& ws,
                                                const ExecutionView& exec) {
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t K = W - 1;
    const bool cap_prop =
        b.use_graph && !(st.offload_moe && st.config.speculative == model::SpeculativeKind::Mtp);

    if (b.is_zero_src) {
        const bool mtp_zero =
            st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr;
        const bool dflash_vtp =
            st.config.speculative == model::SpeculativeKind::DFlash &&
            st.dflash_exec != nullptr && vtp_replicas > 1U;
        if (st.weights.owns_lm_head && (mtp_zero || dflash_vtp) && K > 0) {
            const common::DecodeGraphKey z_prop_key{
                static_cast<std::uint32_t>(B),
                static_cast<std::uint32_t>(W),
                common::SamplingPathKind::FastGreedy,
                common::GraphPhaseKind::SpecProposal,
                -1,
                true,
            };
            auto z_prop_fn = [&]() {
                auto sc = ws.scope();
                if (dflash_vtp) {
                    st.dflash_exec->propose_zero_source(B, W, st.config.proposal_head, ws, exec);
                } else {
                    st.mtp_exec->propose_chain_zero_source(B, K, st.config.proposal_head, ws, exec,
                                                           cap_prop);
                }
            };
            if (cap_prop) {
                (void)st.graph_suite.run_phase(z_prop_key, exec, z_prop_fn);
            } else {
                z_prop_fn();
            }
        }
        return;
    }

    const common::DecodeGraphKey prop_key{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecProposal,
        -1,
        false,
    };

    auto prop_fn = [&]() {
        auto sc = ws.scope();
        Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
        ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows, b.view.use_gpu_prev,
                                 anc_b, exec);
        if (!st.weights.owns_lm_head || K <= 0) { return; }

        Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});

        if (st.config.speculative == model::SpeculativeKind::Mtp && st.mtp_exec != nullptr) {
            st.mtp_exec->propose_chain(b.view, b.ctx_views, anc_b, st.config.proposal_head,
                                       drafts_kb, ws, exec, cap_prop);
        } else if (st.config.speculative == model::SpeculativeKind::DFlash &&
                   st.dflash_exec != nullptr) {
            common::dflash::DFlashProposeInput din{};
            din.anchors          = anc_b;
            din.frontiers        = b.view.base_positions;
            din.valid_columns    = b.view.valid_columns;
            din.table_rows       = b.view.table_rows;
            din.live_rows        = b.view.live_rows;
            din.state            = b.view.state(b.ctx_views);
            din.block_width      = W;
            din.proposal_head    = st.config.proposal_head;
            din.sampling_configs = b.view.sampling_configs;

            common::dflash::DFlashProposeOutputs dout{};
            dout.drafts = drafts_kb;
            if (st.model_cfg.dflash.is_v2 && g_df2_cids.data != nullptr) {
                const std::int32_t topk =
                    static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
                dout.candidate_ids = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, B});
                dout.proposal_q    = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, B});
                dout.confidence    = Tensor(g_df2_conf.memory_span(), DType::FP32, {K, B});
            }
            st.dflash_exec->propose_block(din, *st.vocab_exec, dout, ws, exec);
        }
    };

    if (cap_prop) {
        (void)st.graph_suite.run_phase(prop_key, exec, prop_fn);
    } else {
        prop_fn();
    }
}

void Qwen4StepExecutor::run_spec_prepare_inputs(const BatchedStepBinding& b,
                                                const ExecutionView& exec) {
    if (b.is_zero_src) { return; }
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t K = W - 1;
    Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    ops::prepare_verify_inputs(anc_b, drafts_kb, b.view.base_positions, b.view.extents, v_ids,
                               v_pos, exec);
}

void Qwen4StepExecutor::run_spec_target_unified(const model::StepCommand& cmd,
                                                const BatchedStepBinding& b, WorkspaceArena& ws,
                                                const ExecutionView& exec) {
    const auto& rid         = st.topo.rank(st.config.rank);
    const std::int32_t B    = b.B;
    const std::int32_t W    = b.W;
    const std::int32_t H    = b.H;
    const std::int32_t D    = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const std::int32_t T    = b.T;
    const bool has_pp       = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
    const bool use_trunk_graph = b.use_graph && !st.offload_moe;

    Tensor pp_in_wb  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {D, T}) : Tensor{};
    Tensor pp_out_wb = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {D, T}) : Tensor{};
    Tensor relay_wb =
        (has_pp && st.dflash_relay.needs_relay_buffer() && g_dflash_relay.data != nullptr)
            ? Tensor(g_dflash_relay.memory_span(), DType::BF16,
                     {H, T, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)})
            : Tensor{};
    if (has_pp && !st.stage_rt->is_first_stage()) {
        if (st.dflash_relay.receives_from_prev()) {
            const std::array<MemorySpan, 2> fields{
                pp_in_wb.memory_span(),
                relay_wb.memory_span().subspan(
                    0U, st.dflash_relay.incoming_bytes(static_cast<std::size_t>(T))),
            };
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        } else {
            st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_wb, p_exec, exec);
        }
    }

    const common::DecodeGraphKey target_key{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecTarget,
        -1,
        b.is_zero_src,
    };

    if (b.is_zero_src) {
        auto z_fn = [&]() {
            auto sc = ws.scope();
            BatchedTextStepInput bin{};
            bin.slot_tokens        = b.collective_slot_tokens > 0 ? b.collective_slot_tokens : T;
            bin.moe_regime         = b.moe_regime;
            bin.microbatch_id      = cmd.microbatch_id;
            bin.graph_capture_mode = use_trunk_graph;
            bin.zero_source        = true;
            Tensor dummy{};
            st.text_exec->forward_batched(bin, dummy, ws, exec);
        };
        if (use_trunk_graph) {
            (void)st.graph_suite.run_phase(target_key, exec, z_fn);
        } else {
            z_fn();
        }
        return;
    }

    const auto replay = st.replay_layout.bind(st.replay_backing.span(), W, B);
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor mtp_c =
        (st.weights.owns_lm_head && st.mtp_exec != nullptr && g_mtp_cond.data != nullptr)
            ? Tensor(g_mtp_cond.memory_span(), DType::BF16, {D, T})
            : Tensor{};
    Tensor dfc_wb{};
    if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * b.H, T});
    }

    auto target_fn = [&]() {
        auto sc = ws.scope();
        run_spec_prepare_inputs(b, exec);
        BatchedTextStepInput bin{};
        bin.token_ids            = v_ids;
        bin.positions            = v_pos;
        bin.rope_positions       = b.view.rope_positions;
        bin.valid_columns        = b.view.valid_columns;
        bin.table_rows           = b.view.table_rows;
        bin.main_kv              = b.ctx_views.main_kv;
        bin.main_qsa_index       = b.ctx_views.main_qsa_index;
        bin.state                = b.view.state(b.ctx_views);
        bin.replay_records       = &replay;
        bin.external_hidden_in   = pp_in_wb;
        bin.external_hidden_out  = pp_out_wb;
        bin.mtp_conditioning_out = mtp_c;
        bin.dflash_features_out  = dfc_wb;
        bin.dflash_relay_buf     = relay_wb;
        bin.microbatch_id        = cmd.microbatch_id;
        bin.slot_tokens          = b.collective_slot_tokens > 0 ? b.collective_slot_tokens : T;
        bin.moe_regime           = b.moe_regime;
        bin.graph_capture_mode   = use_trunk_graph;
        bin.zero_source          = false;
        st.text_exec->forward_batched(bin, norm_wb, ws, exec);
    };

    if (use_trunk_graph) {
        (void)st.graph_suite.run_phase(target_key, exec, target_fn);
    } else {
        target_fn();
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        if (st.dflash_relay.sends_to_next()) {
            const std::array<ConstMemorySpan, 2> fields{
                pp_out_wb.const_memory_span(),
                relay_wb.const_memory_span().subspan(
                    0U, st.dflash_relay.outgoing_bytes(static_cast<std::size_t>(T))),
            };
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        } else {
            st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_wb, exec, p_exec);
        }
    }
}

void Qwen4StepExecutor::run_spec_target_prefix(const model::StepCommand& cmd,
                                               const BatchedStepBinding& b,
                                               ResidualContinuation& cont, WorkspaceArena& ws,
                                               const ExecutionView& exec) {
    const auto& rid         = st.topo.rank(st.config.rank);
    const std::int32_t B    = b.B;
    const std::int32_t W    = b.W;
    const std::int32_t D    = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const std::int32_t T    = b.T;
    const bool has_pp       = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
    const bool use_trunk_graph = b.use_graph && !st.offload_moe;

    Tensor pp_in_wb = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {D, T}) : Tensor{};
    Tensor relay_wb =
        (has_pp && st.dflash_relay.needs_relay_buffer() && g_dflash_relay.data != nullptr)
            ? Tensor(g_dflash_relay.memory_span(), DType::BF16,
                     {b.H, T, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)})
            : Tensor{};
    if (has_pp && !st.stage_rt->is_first_stage()) {
        if (st.dflash_relay.receives_from_prev()) {
            const std::array<MemorySpan, 2> fields{
                pp_in_wb.memory_span(),
                relay_wb.memory_span().subspan(
                    0U, st.dflash_relay.incoming_bytes(static_cast<std::size_t>(T))),
            };
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        } else {
            st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_wb, p_exec, exec);
        }
    }

    const auto replay = st.replay_layout.bind(st.replay_backing.span(), W, B);
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor dfc_wb{};
    if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * b.H, T});
    }

    const common::DecodeGraphKey pre_key{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecTarget,
        0,
        false,
    };
    auto pre_fn = [&]() {
        auto sc = ws.scope();
        run_spec_prepare_inputs(b, exec);
        BatchedTextStepInput bin{};
        bin.token_ids           = v_ids;
        bin.positions           = v_pos;
        bin.rope_positions      = b.view.rope_positions;
        bin.valid_columns       = b.view.valid_columns;
        bin.table_rows          = b.view.table_rows;
        bin.main_kv             = b.ctx_views.main_kv;
        bin.main_qsa_index      = b.ctx_views.main_qsa_index;
        bin.state               = b.view.state(b.ctx_views);
        bin.replay_records      = &replay;
        bin.external_hidden_in  = pp_in_wb;
        bin.dflash_features_out = dfc_wb;
        bin.dflash_relay_buf    = relay_wb;
        bin.microbatch_id       = cmd.microbatch_id;
        bin.slot_tokens         = b.collective_slot_tokens > 0 ? b.collective_slot_tokens : T;
        bin.moe_regime          = b.moe_regime;
        bin.graph_capture_mode  = use_trunk_graph;
        bin.zero_source         = false;
        st.text_exec->forward_batched_prefix(bin, cont, ws, exec);
    };
    if (use_trunk_graph) {
        (void)st.graph_suite.run_phase(pre_key, exec, pre_fn);
    } else {
        pre_fn();
    }
}

void Qwen4StepExecutor::run_spec_target_suffix(const model::StepCommand& cmd,
                                               const BatchedStepBinding& b,
                                               ResidualContinuation& cont, const Tensor& embedding,
                                               WorkspaceArena& ws, const ExecutionView& exec) {
    const auto& rid         = st.topo.rank(st.config.rank);
    const std::int32_t B    = b.B;
    const std::int32_t W    = b.W;
    const std::int32_t H    = b.H;
    const std::int32_t D    = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const std::int32_t T    = b.T;
    const bool has_pp       = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
    const bool use_trunk_graph = b.use_graph && !st.offload_moe;

    const auto replay = st.replay_layout.bind(st.replay_backing.span(), W, B);
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor pp_out_wb = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {D, T}) : Tensor{};
    Tensor relay_wb =
        (has_pp && st.dflash_relay.needs_relay_buffer() && g_dflash_relay.data != nullptr)
            ? Tensor(g_dflash_relay.memory_span(), DType::BF16,
                     {H, T, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)})
            : Tensor{};
    Tensor mtp_c =
        (st.weights.owns_lm_head && st.mtp_exec != nullptr && g_mtp_cond.data != nullptr)
            ? Tensor(g_mtp_cond.memory_span(), DType::BF16, {D, T})
            : Tensor{};
    Tensor dfc_wb{};
    if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * b.H, T});
    }

    const common::DecodeGraphKey suf_key{
        static_cast<std::uint32_t>(B),
        static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy,
        common::GraphPhaseKind::SpecTarget,
        1,
        false,
    };
    auto suf_fn = [&]() {
        auto sc = ws.scope();
        BatchedTextStepInput bin{};
        bin.token_ids            = v_ids;
        bin.positions            = v_pos;
        bin.rope_positions       = b.view.rope_positions;
        bin.valid_columns        = b.view.valid_columns;
        bin.table_rows           = b.view.table_rows;
        bin.main_kv              = b.ctx_views.main_kv;
        bin.main_qsa_index       = b.ctx_views.main_qsa_index;
        bin.state                = b.view.state(b.ctx_views);
        bin.replay_records       = &replay;
        bin.external_hidden_out  = pp_out_wb;
        bin.mtp_conditioning_out = mtp_c;
        bin.dflash_features_out  = dfc_wb;
        bin.dflash_relay_buf     = relay_wb;
        bin.microbatch_id        = cmd.microbatch_id;
        bin.slot_tokens          = b.collective_slot_tokens > 0 ? b.collective_slot_tokens : T;
        bin.moe_regime           = b.moe_regime;
        bin.graph_capture_mode   = use_trunk_graph;
        bin.zero_source          = false;
        st.text_exec->forward_batched_suffix(bin, cont, embedding, norm_wb, ws, exec);
    };
    if (use_trunk_graph) {
        (void)st.graph_suite.run_phase(suf_key, exec, suf_fn);
    } else {
        suf_fn();
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        if (st.dflash_relay.sends_to_next()) {
            const std::array<ConstMemorySpan, 2> fields{
                pp_out_wb.const_memory_span(),
                relay_wb.const_memory_span().subspan(
                    0U, st.dflash_relay.outgoing_bytes(static_cast<std::size_t>(T))),
            };
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        } else {
            st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_wb, exec, p_exec);
        }
    }
}

void Qwen4StepExecutor::run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                                const ExecutionView& exec,
                                                bool capture_verify_head_only) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t D = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const std::int32_t T = b.T;
    const std::int32_t K = W - 1;
    const bool fast_g    = (b.spath == common::SamplingPathKind::FastGreedy);

    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor mtp_c =
        (st.weights.owns_lm_head && st.mtp_exec != nullptr && g_mtp_cond.data != nullptr)
            ? Tensor(g_mtp_cond.memory_span(), DType::BF16, {D, T})
            : Tensor{};
    Tensor lic_tok(g_licensed_tokens.memory_span(), DType::I32, {W, B});
    Tensor lic_cnt(g_licensed_counts.memory_span(), DType::I32, {B});

    if (b.is_zero_src) {
        if (st.weights.owns_lm_head && vtp_replicas > 1U) {
            auto sc       = ws.scope();
            Tensor z_wb   = ws.alloc_tensor(DType::BF16, {H, T});
            zero_device_bytes_kernel_async(z_wb.memory_span(), exec);
            const auto lp = make_batched_logprob_outputs(B, W, b.any_lp);
            st.vocab_exec->verify_and_accept(z_wb, st.weights.output_head.weight,
                                             b.view.sampling_configs, drafts_kb, b.view.extents,
                                             b.view.base_positions, b.view.valid_columns,
                                             b.view.live_rows, lic_tok, lic_cnt, ws, exec, nullptr,
                                             nullptr, fast_g, lp.enabled() ? &lp : nullptr,
                                             b.config_scope);
        }
        return;
    }

    Tensor dfc_wb{};
    if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dfc_wb = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * b.H, T});
    }
    Tensor df2_cids_v{};
    Tensor df2_pq_v{};
    if (st.config.speculative == model::SpeculativeKind::DFlash && st.dflash_exec != nullptr &&
        st.model_cfg.dflash.is_v2 && g_df2_cids.data != nullptr) {
        const std::int32_t topk = static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
        df2_cids_v              = Tensor(g_df2_cids.memory_span(), DType::I32, {topk, K, B});
        df2_pq_v                = Tensor(g_df2_pq.memory_span(), DType::FP32, {topk, K, B});
    }

    const auto replay = st.replay_layout.bind(st.replay_backing.span(), W, B);

    // 4/64 Dual-Boundary Checkpoint Folding BEFORE live state mutation overwrites src_state_offset!
    if (!capture_verify_head_only && !b.view.captures.empty()) {
        for (const auto& cap : b.view.captures) {
            st.text_exec->fold_speculative_checkpoint_row(
                replay, b.ctx_views.arena, b.ctx_views.image_bytes, cap.row,
                cap.src_state_offset_host, cap.dst_state_offset_host, cap.raw_cap_cols_host,
                cap.source, cap.destination, cap.raw_cap_cols, exec);

            // Preserve post-final_hc normalized sample_hidden at cap_cols on head stage.
            if (st.weights.owns_lm_head && b.ctx_views.sample_hidden.layers > 0U &&
                norm_wb.data != nullptr) {
                const auto one_st = b.ctx_views.state(cap.source, cap.destination);
                ops::scatter_state_field(
                    norm_wb.slice(1, cap.row * W + cap.raw_cap_cols_host - 1, 1), one_st,
                    b.ctx_views.sample_hidden, 0, {}, exec);
            }

            // Exact DFlash2 SWA ring checkpoint at cap_cols (safe even when F0 >= 2048!).
            if (st.dflash_exec != nullptr && st.weights.owns_lm_head && dfc_wb.data != nullptr &&
                st.ctx_layout.dflash_swa_k_field_idx != UINT32_MAX &&
                st.ctx_layout.dflash_swa_v_field_idx != UINT32_MAX &&
                cap.dst_state_offset_host >= 0) {
                // materialize_prefix performs COW before the SWA writes on this stream.
                // An absent source has no bytes to copy, so initialize the empty ring here.
                if (cap.src_state_offset_host < 0) {
                    const auto dst_off = static_cast<std::size_t>(cap.dst_state_offset_host);
                    for (auto index : {st.ctx_layout.dflash_swa_k_field_idx,
                                       st.ctx_layout.dflash_swa_v_field_idx}) {
                        const auto field = st.ctx_layout.state_field(index);
                        const auto bytes = std::size_t{field.layers} * field.layer_stride_bytes;
                        zero_device_bytes_kernel_async(
                            b.ctx_views.arena.subspan(dst_off + field.offset_bytes, bytes), exec);
                    }
                }
                const auto one_st = b.ctx_views.state(cap.source, cap.destination);
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                const std::size_t row_col_bytes =
                    static_cast<std::size_t>(nt * H) * static_cast<std::size_t>(W) * 2U;
                Tensor dfc_row(dfc_wb.memory_span().subspan(
                                   static_cast<std::size_t>(cap.row) * row_col_bytes, row_col_bytes),
                               DType::BF16, {nt * H, W});
                Tensor v_pos_row = v_pos.slice(1, cap.row, 1);
                Tensor tbl_row   = b.view.table_rows.slice(0, cap.row, 1);
                st.dflash_exec->materialize_prefix(dfc_row, v_pos_row, cap.raw_cap_cols, tbl_row, 0,
                                                   static_cast<std::uint32_t>(W), one_st, nullptr,
                                                   ws, exec);
            }
        }
    }

    auto run_verify_head = [&]() {
        if (!st.weights.owns_lm_head) { return; }
        const auto lp = make_batched_logprob_outputs(B, W, b.any_lp);
        st.vocab_exec->verify_and_accept(
            norm_wb, st.weights.output_head.weight, b.view.sampling_configs, drafts_kb,
            b.view.extents, b.view.base_positions, b.view.valid_columns, b.view.live_rows, lic_tok,
            lic_cnt, ws, exec, (df2_cids_v.data != nullptr) ? &df2_cids_v : nullptr,
            (df2_pq_v.data != nullptr) ? &df2_pq_v : nullptr, fast_g,
            lp.enabled() ? &lp : nullptr, b.config_scope);
    };

    auto run_fold_commit_align = [&]() {
        st.text_exec->fold_speculative_state(replay, b.view.state(b.ctx_views), lic_cnt, exec);
        if (!st.weights.owns_lm_head) { return; }
        Tensor commit_col(g_commit_col.memory_span(), DType::I32, {B});
        Tensor accept_cnt(g_accept_cnt.memory_span(), DType::I32, {B});
        Tensor ltok_mut = b.ltok_t;
        const Tensor fold_counts =
            rid.pp.size > 1U
                ? Tensor(st.token_counts_dev.span(), DType::I32,
                         {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs})
                : b.tcnt_t;
        ops::commit_row_tokens(lic_tok, lic_cnt, b.view.table_rows, b.view.live_rows, ltok_mut,
                               fold_counts, commit_col, accept_cnt, exec,
                               rid.pp.size > 1U ? b.view.sampling_configs : nullptr);
        if (b.ctx_views.sample_hidden.layers > 0U && norm_wb.data != nullptr) {
            ops::scatter_state_batch_columns(norm_wb.view({H, W, B}), commit_col,
                                             b.view.state(b.ctx_views), b.ctx_views.sample_hidden,
                                             0, exec);
        }
        if (st.mtp_exec != nullptr && mtp_c.data != nullptr) {
            Qwen4StepView v_mtp = b.view;
            v_mtp.token_ids     = v_ids;
            v_mtp.positions     = v_pos;
            MtpHistoryInput min{};
            min.conditioning     = mtp_c;
            min.accepted_columns = lic_cnt;
            min.commit_columns   = commit_col;
            st.mtp_exec->materialize_history_batched(v_mtp, b.ctx_views, min, ws, exec);
        }
        if (st.dflash_exec != nullptr && dfc_wb.data != nullptr) {
            st.dflash_exec->materialize_prefix(dfc_wb, v_pos, lic_cnt, b.view.table_rows, 0,
                                               static_cast<std::uint32_t>(W),
                                               b.view.state(b.ctx_views), nullptr, ws, exec);
        }
    };

    const bool use_dec_graph =
        b.use_graph && !st.offload_moe && b.view.captures.empty() &&
        b.config_scope == common::SamplingConfigScope::Portable;

    if (rid.pp.size == 1U) {
        if (use_dec_graph) {
            const common::DecodeGraphKey dec_key{
                static_cast<std::uint32_t>(B),
                static_cast<std::uint32_t>(W),
                b.spath,
                common::GraphPhaseKind::SpecDecision,
                -1,
                false,
            };
            (void)st.graph_suite.run_phase(dec_key, exec, [&]() {
                auto sc = ws.scope();
                run_verify_head();
                run_fold_commit_align();
            });
        } else {
            run_verify_head();
            run_fold_commit_align();
        }
        return;
    }

    // PP > 1: Split VerifyHead (last stage) -> outside-Graph backward broadcast(lic_cnt) -> FoldCommitAlign
    if (st.weights.owns_lm_head) {
        if (use_dec_graph) {
            const common::DecodeGraphKey vh_key{
                static_cast<std::uint32_t>(B),
                static_cast<std::uint32_t>(W),
                b.spath,
                common::GraphPhaseKind::SpecDecision,
                0,
                false,
            };
            (void)st.graph_suite.run_phase(vh_key, exec, [&]() {
                auto sc = ws.scope();
                run_verify_head();
            });
        } else {
            run_verify_head();
        }
    }
    if (capture_verify_head_only) { return; }

    pp_ctrl_broadcast_backward(lic_cnt, exec);

    if (use_dec_graph) {
        const common::DecodeGraphKey fc_key{
            static_cast<std::uint32_t>(B),
            static_cast<std::uint32_t>(W),
            common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SpecDecision,
            1,
            false,
        };
        (void)st.graph_suite.run_phase(fc_key, exec, [&]() {
            auto sc = ws.scope();
            run_fold_commit_align();
        });
    } else {
        run_fold_commit_align();
    }
}

StepSubmitStatus Qwen4StepExecutor::finish_spec_after_target(const GpuStepContext& ctx,
                                                             const EnvelopeSyncInfo& si,
                                                             const BatchedStepBinding& b) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;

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

    run_spec_decision_stage(b, ws, exec, false);
    if (warmup_capture_extra_heads && b.use_graph && !st.offload_moe && st.weights.owns_lm_head &&
        !b.is_zero_src && b.B_act > 0) {
        BatchedStepBinding extra = b;
        extra.tcnt_t             = Tensor(st.token_counts_dev.span(), DType::I32,
                                          {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                           max_active_seqs});
        extra.any_ms             = true;
        extra.any_lp             = false;
        extra.spath              = common::SamplingPathKind::CandidateMasked;
        run_spec_decision_stage(extra, ws, exec, true);
    }
    slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::qwen4
