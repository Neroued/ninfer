#include "deepseek_v41/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>

namespace ninfer::models::deepseek_v41 {

void DeepSeekV41StepExecutor::run_spec_proposal_stage(const model::StepCommand& /*cmd*/,
                                                      const BatchedStepBinding& b,
                                                      WorkspaceArena& ws,
                                                      const ExecutionView& exec) {
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t K = static_cast<std::int32_t>(st.model_cfg.dspark.block_size);
    if (st.dspark_exec == nullptr || st.dspark_exec->light_swa_only()) { return; }

    if (b.is_zero_src) {
        const bool dspark_vtp = (vtp_replicas > 1U || st.topo.rank(st.config.rank).ep.size > 1U);
        if (st.weights->owns_output_head && dspark_vtp && K > 0) {
            const common::DecodeGraphKey z_key{
                static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W),
                common::SamplingPathKind::FastGreedy, common::GraphPhaseKind::SpecProposal, -1,
                true};
            auto z_fn = [&]() {
                auto sc = ws.scope();
                Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
                zero_device_bytes_kernel_async(anc_b.memory_span(), exec);
                DsparkProposeInput din{};
                din.anchors          = anc_b;
                din.base_positions   = b.view.base_positions;
                din.step_nonces      = b.view.step_nonces;
                din.valid_columns    = b.view.dspark_valid_columns;
                din.live_rows        = b.view.live_rows;
                din.proposal_configs = b.view.proposal_configs;
                din.ctx              = &b.ctx_views;
                din.state            = b.view.state(b.ctx_views);
                din.graph_capture_mode = b.use_graph;
                din.zero_source      = true;

                const std::int32_t B_eff =
                    B * (vtp_replicas > 1U ? static_cast<std::int32_t>(st.topo.rank(st.config.rank).vocab_tp.size) : 1);
                DsparkProposeOutputs dout{};
                dout.drafts = ws.alloc_tensor(DType::I32, {K, B_eff});
                dout.proposal_ids =
                    ws.alloc_tensor(DType::I32, {ops::kSamplerCandidateCap, K, B_eff});
                dout.proposal_probs =
                    ws.alloc_tensor(DType::FP32, {ops::kSamplerCandidateCap, K, B_eff});
                st.dspark_exec->propose_block(din, *st.proposal_vocab_exec, dout, ws, exec);
            };
            if (b.use_graph) {
                (void)st.graph_suite.run_phase(z_key, exec, z_fn);
            } else {
                z_fn();
            }
        }
        return;
    }

    const common::DecodeGraphKey prop_key{
        static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy, common::GraphPhaseKind::SpecProposal, -1, false};

    auto prop_fn = [&]() {
        auto sc = ws.scope();
        Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
        ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows, b.view.use_gpu_prev,
                                 anc_b, exec);
        if (!st.weights->owns_output_head || K <= 0) { return; }

        const auto& rid          = st.topo.rank(st.config.rank);
        const std::int32_t ranks = static_cast<std::int32_t>(rid.vocab_tp.size);
        const bool cross         = (vtp_replicas > 1U && ranks > 1);
        const std::int32_t B_eff = cross ? (B * ranks) : B;

        DsparkProposeInput din{};
        din.anchors            = anc_b;
        din.base_positions     = b.view.base_positions;
        din.step_nonces        = b.view.step_nonces;
        din.valid_columns      = b.view.dspark_valid_columns;
        din.live_rows          = b.view.live_rows;
        din.swa_valid_floor    = b.view.dspark_swa_valid_floor;
        din.proposal_configs   = b.view.proposal_configs;
        din.ctx                = &b.ctx_views;
        din.state              = b.view.state(b.ctx_views);
        din.graph_capture_mode = b.use_graph;
        din.zero_source        = false;

        DsparkProposeOutputs dout{};
        if (cross) {
            dout.drafts = ws.alloc_tensor(DType::I32, {K, B_eff});
            dout.proposal_ids =
                ws.alloc_tensor(DType::I32, {ops::kSamplerCandidateCap, K, B_eff});
            dout.proposal_probs =
                ws.alloc_tensor(DType::FP32, {ops::kSamplerCandidateCap, K, B_eff});
        } else {
            dout.drafts = Tensor(g_drafts.memory_span(), DType::I32, {K, B});
            dout.proposal_ids =
                Tensor(g_proposal_ids.memory_span(), DType::I32, {ops::kSamplerCandidateCap, K, B});
            dout.proposal_probs = Tensor(g_proposal_probs.memory_span(), DType::FP32,
                                         {ops::kSamplerCandidateCap, K, B});
        }

        st.dspark_exec->propose_block(din, *st.proposal_vocab_exec, dout, ws, exec);

        if (cross) {
            // Slice local peer's [0..B) slice into fixed g_drafts / g_proposal_ids / g_proposal_probs.
            const std::int32_t r_off = static_cast<std::int32_t>(rid.vocab_tp.rank) * B;
            Tensor local_d(g_drafts.memory_span(), DType::I32, {K, B});
            Tensor local_ids(g_proposal_ids.memory_span(), DType::I32,
                             {ops::kSamplerCandidateCap, K, B});
            Tensor local_p(g_proposal_probs.memory_span(), DType::FP32,
                           {ops::kSamplerCandidateCap, K, B});
            copy_bytes_async(local_d.memory_span(), dout.drafts.slice(1, r_off, B).const_memory_span(),
                             exec);
            copy_bytes_async(local_ids.memory_span(),
                             dout.proposal_ids.slice(2, r_off, B).const_memory_span(), exec);
            copy_bytes_async(local_p.memory_span(),
                             dout.proposal_probs.slice(2, r_off, B).const_memory_span(), exec);
        }
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(prop_key, exec, prop_fn);
    } else {
        prop_fn();
    }
}

void DeepSeekV41StepExecutor::run_spec_prepare_inputs(const BatchedStepBinding& b,
                                                      const ExecutionView& exec) {
    if (b.is_zero_src) { return; }
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t K = static_cast<std::int32_t>(st.model_cfg.dspark.block_size);
    Tensor anc_b(g_resolved_tok.memory_span(), DType::I32, {B});
    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor drafts_active = (W - 1 < K) ? drafts_kb.slice(0, 0, W - 1) : drafts_kb;
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    ops::prepare_verify_inputs(anc_b, drafts_active, b.view.base_positions, b.view.extents, v_ids,
                               v_pos, exec);
}

void DeepSeekV41StepExecutor::run_spec_target_unified(
    const model::StepCommand& cmd, const BatchedStepBinding& b,
    const std::array<Tensor, 2>& engram_staged, WorkspaceArena& ws, const ExecutionView& exec) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t S = static_cast<std::int32_t>(st.model_cfg.text.mhc.streams);
    const std::int32_t T = b.T;
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    Tensor pp_res_in = has_pp ? Tensor(g_pp_res_in.memory_span(), DType::BF16, {H, S, T}) : Tensor{};
    Tensor pp_pre_in = has_pp ? Tensor(g_pp_pre_in.memory_span(), DType::FP32, {S, T}) : Tensor{};
    Tensor pp_res_out = has_pp ? Tensor(g_pp_res_out.memory_span(), DType::BF16, {H, S, T}) : Tensor{};
    Tensor pp_pre_out = has_pp ? Tensor(g_pp_pre_out.memory_span(), DType::FP32, {S, T}) : Tensor{};

    if (has_pp && !st.stage_rt->is_first_stage()) {
        const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(), pp_pre_in.memory_span()};
        st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
    }

    const common::DecodeGraphKey target_key{
        static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W),
        b.inline_decision ? b.spath : common::SamplingPathKind::FastGreedy,
        b.inline_decision ? common::GraphPhaseKind::SpecTargetWithDecision
                          : common::GraphPhaseKind::SpecTarget,
        -1, b.is_zero_src};

    if (b.is_zero_src) {
        auto z_fn = [&]() {
            auto sc = ws.scope();
            BatchedTextStepInput bin{};
            bin.slot_tokens               = b.collective_slot_tokens;
            bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
            bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
            bin.moe_regime                = b.moe_regime;
            bin.microbatch_id             = cmd.microbatch_id;
            bin.graph_capture_mode        = b.use_graph;
            bin.zero_source               = true;
            Tensor dummy{};
            st.text_exec->forward_batched(bin, dummy, ws, exec);
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(target_key, exec, z_fn);
        } else {
            z_fn();
        }
        return;
    }

    auto swa_bank = bind_verify_swa_bank(W, B);
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor dspark_wb{};
    if (st.dspark_exec != nullptr && g_dspark_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());
        dspark_wb = Tensor(g_dspark_cap.memory_span(), DType::BF16, {nt * H, T});
    }

    auto target_fn = [&]() {
        auto sc = ws.scope();
        if (engram_staged[0].data == nullptr && engram_staged[1].data == nullptr) {
            run_spec_prepare_inputs(b, exec);
        }
        BatchedTextStepInput bin{};
        bin.token_ids               = v_ids;
        bin.positions               = v_pos;
        bin.valid_columns           = b.view.valid_columns;
        bin.table_rows              = b.view.table_rows;
        bin.ctx                     = &b.ctx_views;
        bin.state                   = b.view.state(b.ctx_views);
        bin.encoder_swa_valid_floor = b.view.encoder_swa_valid_floor;
        bin.decoder_swa_valid_floor = b.view.decoder_swa_valid_floor;
        bin.engram.staged_rows      = engram_staged;
        bin.verify_temp_swa_bank    = swa_bank;
        bin.external_residual_in    = pp_res_in;
        bin.external_pre_mix_in     = pp_pre_in;
        bin.external_residual_out   = pp_res_out;
        bin.external_pre_mix_out    = pp_pre_out;
        bin.dspark_features_out     = dspark_wb;
        bin.microbatch_id             = cmd.microbatch_id;
        bin.slot_tokens               = b.collective_slot_tokens;
        bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
        bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
        bin.moe_regime                = b.moe_regime;
        bin.graph_capture_mode        = b.use_graph;
        st.text_exec->forward_batched(bin, norm_wb, ws, exec);
        if (b.inline_decision) { run_spec_decision_stage(b, ws, exec, true); }
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(target_key, exec, target_fn);
    } else {
        target_fn();
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                    pp_pre_out.const_memory_span()};
        st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
    }
}

void DeepSeekV41StepExecutor::run_spec_target_prefix(
    const model::StepCommand& cmd, const BatchedStepBinding& b, const Tensor& engram_l0,
    ResidualContinuation& cont, WorkspaceArena& ws, const ExecutionView& exec) {
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    auto swa_bank        = bind_verify_swa_bank(W, B);
    Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {W, B});
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});

    const common::DecodeGraphKey pre_key{
        static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W),
        common::SamplingPathKind::FastGreedy, common::GraphPhaseKind::SpecTarget, 0, false};
    auto pre_fn = [&]() {
        auto sc = ws.scope();
        BatchedTextStepInput bin{};
        bin.token_ids               = v_ids;
        bin.positions               = v_pos;
        bin.valid_columns           = b.view.valid_columns;
        bin.table_rows              = b.view.table_rows;
        bin.ctx                     = &b.ctx_views;
        bin.state                   = b.view.state(b.ctx_views);
        bin.encoder_swa_valid_floor = b.view.encoder_swa_valid_floor;
        bin.decoder_swa_valid_floor = b.view.decoder_swa_valid_floor;
        bin.engram.staged_rows[0]   = engram_l0;
        bin.verify_temp_swa_bank    = swa_bank;
        bin.microbatch_id             = cmd.microbatch_id;
        bin.slot_tokens               = b.collective_slot_tokens;
        bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
        bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
        bin.moe_regime                = b.moe_regime;
        bin.graph_capture_mode        = b.use_graph;
        st.text_exec->forward_batched_prefix(bin, cont, ws, exec);
    };
    if (b.use_graph) {
        (void)st.graph_suite.run_phase(pre_key, exec, pre_fn);
    } else {
        pre_fn();
    }
}

void DeepSeekV41StepExecutor::run_spec_target_suffix(
    const model::StepCommand& cmd, const BatchedStepBinding& b, const ResidualContinuation& cont,
    const Tensor& engram_l1, WorkspaceArena& ws, const ExecutionView& exec) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t S = static_cast<std::int32_t>(st.model_cfg.text.mhc.streams);
    const std::int32_t T = b.T;
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    auto swa_bank = bind_verify_swa_bank(W, B);
    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor dspark_wb{};
    if (st.dspark_exec != nullptr && g_dspark_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());
        dspark_wb = Tensor(g_dspark_cap.memory_span(), DType::BF16, {nt * H, T});
    }
    Tensor pp_res_out = has_pp ? Tensor(g_pp_res_out.memory_span(), DType::BF16, {H, S, T}) : Tensor{};
    Tensor pp_pre_out = has_pp ? Tensor(g_pp_pre_out.memory_span(), DType::FP32, {S, T}) : Tensor{};

    const common::DecodeGraphKey suf_key{
        static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W),
        b.inline_decision ? b.spath : common::SamplingPathKind::FastGreedy,
        b.inline_decision ? common::GraphPhaseKind::SpecTargetWithDecision
                          : common::GraphPhaseKind::SpecTarget,
        1, false};
    auto suf_fn = [&]() {
        auto sc = ws.scope();
        BatchedTextStepInput bin{};
        bin.positions               = v_pos;
        bin.valid_columns           = b.view.valid_columns;
        bin.table_rows              = b.view.table_rows;
        bin.ctx                     = &b.ctx_views;
        bin.state                   = b.view.state(b.ctx_views);
        bin.encoder_swa_valid_floor = b.view.encoder_swa_valid_floor;
        bin.decoder_swa_valid_floor = b.view.decoder_swa_valid_floor;
        bin.engram.staged_rows[1]   = engram_l1;
        bin.verify_temp_swa_bank    = swa_bank;
        bin.external_residual_out   = pp_res_out;
        bin.external_pre_mix_out    = pp_pre_out;
        bin.dspark_features_out     = dspark_wb;
        bin.microbatch_id             = cmd.microbatch_id;
        bin.slot_tokens               = b.collective_slot_tokens;
        bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
        bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
        bin.moe_regime                = b.moe_regime;
        bin.graph_capture_mode        = b.use_graph;
        st.text_exec->forward_batched_suffix(bin, cont, norm_wb, ws, exec);
        if (b.inline_decision) { run_spec_decision_stage(b, ws, exec, true); }
    };
    if (b.use_graph) {
        (void)st.graph_suite.run_phase(suf_key, exec, suf_fn);
    } else {
        suf_fn();
    }

    if (has_pp && !st.stage_rt->is_last_stage()) {
        const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                    pp_pre_out.const_memory_span()};
        st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
    }
}

void DeepSeekV41StepExecutor::run_spec_decision_stage(const BatchedStepBinding& b,
                                                      WorkspaceArena& ws,
                                                      const ExecutionView& exec,
                                                      bool capture_verify_head_only) {
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t B = b.B;
    const std::int32_t W = b.W;
    const std::int32_t H = b.H;
    const std::int32_t T = b.T;
    const std::int32_t K = static_cast<std::int32_t>(st.model_cfg.dspark.block_size);
    const bool fast_g    = (b.spath == common::SamplingPathKind::FastGreedy);

    Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, B});
    Tensor drafts_w = (W - 1 < K) ? drafts_kb.slice(0, 0, W - 1) : drafts_kb;
    Tensor prop_ids_full(g_proposal_ids.memory_span(), DType::I32,
                         {ops::kSamplerCandidateCap, K, B});
    Tensor prop_probs_full(g_proposal_probs.memory_span(), DType::FP32,
                           {ops::kSamplerCandidateCap, K, B});
    Tensor prop_ids =
        (W - 1 < K) ? prop_ids_full.slice(1, 0, W - 1) : prop_ids_full;
    Tensor prop_probs =
        (W - 1 < K) ? prop_probs_full.slice(1, 0, W - 1) : prop_probs_full;

    Tensor v_pos(g_verify_pos.memory_span(), DType::I32, {W, B});
    Tensor norm_wb(g_norm_h.memory_span(), DType::BF16, {H, T});
    Tensor lic_tok(g_licensed_tokens.memory_span(), DType::I32, {W, B});
    Tensor lic_cnt(g_licensed_counts.memory_span(), DType::I32, {B});
    Tensor commit_col(g_commit_col.memory_span(), DType::I32, {B});
    Tensor accept_cnt(g_accept_cnt.memory_span(), DType::I32, {B});

    if (b.is_zero_src) {
        if (!st.weights->owns_output_head || vtp_replicas <= 1U) { return; }
        zero_device_bytes_kernel_async(norm_wb.memory_span(), exec);
    }

    Tensor dspark_wb{};
    if (st.dspark_exec != nullptr && g_dspark_cap.data != nullptr) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());
        dspark_wb = Tensor(g_dspark_cap.memory_span(), DType::BF16, {nt * H, T});
    }

    auto swa_bank = bind_verify_swa_bank(W, B);

    auto run_body = [&]() {
        auto sc = ws.scope();
        if (st.weights->owns_output_head) {
            const auto lp = make_batched_logprob_outputs(B, W, b.any_lp, kMaxTopLogprobs);
            // Exact lossless speculative rejection sampling using top-20 proposal support + step_nonces!
            st.vocab_exec->verify_and_accept(
                norm_wb, st.weights->output_head.weight, b.view.sampling_configs, drafts_w,
                b.view.extents, b.view.base_positions, b.view.valid_columns, b.view.live_rows,
                lic_tok, lic_cnt, ws, exec, &prop_ids, &prop_probs, fast_g,
                lp.enabled() ? &lp : nullptr, b.config_scope, b.view.step_nonces);
            if (!b.is_zero_src) {
                Tensor ltok_mut = b.ltok_t;
                Tensor tcnt_mut = b.any_pen ? b.tcnt_t : Tensor{};
                ops::commit_row_tokens(lic_tok, lic_cnt, b.view.table_rows, b.view.live_rows,
                                       ltok_mut, tcnt_mut, commit_col, accept_cnt, exec,
                                       b.any_pen ? b.view.sampling_configs : nullptr);
            }
        }
        if (rid.pp.size > 1U && !b.is_zero_src) { pp_ctrl_broadcast_backward(lic_cnt, exec); }

        // Commit accepted SWA slots into all local main layers + 3 DSpark layers in-graph!
        if (!b.is_zero_src) {
            const auto state_v = b.view.state(b.ctx_views);
            st.text_exec->commit_verify_swa(swa_bank, v_pos, lic_cnt, b.view.live_rows, b.ctx_views,
                                            state_v, exec);
            if (st.dspark_exec != nullptr && dspark_wb.data != nullptr) {
                st.dspark_exec->commit_batched_swa(dspark_wb, v_pos, b.view.valid_columns, lic_cnt,
                                                   b.view.live_rows, b.ctx_views, state_v, ws,
                                                   exec);
            }
        }
    };

    if (capture_verify_head_only) {
        run_body();
        return;
    }

    const common::DecodeGraphKey dec_key{
        static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W), b.spath,
        common::GraphPhaseKind::SpecDecision, -1, b.is_zero_src};
    if (b.use_graph) {
        (void)st.graph_suite.run_phase(dec_key, exec, run_body);
    } else {
        run_body();
    }
}

StepSubmitStatus DeepSeekV41StepExecutor::finish_spec_after_target(const GpuStepContext& ctx,
                                                                   const EnvelopeSyncInfo& si,
                                                                   const BatchedStepBinding& b) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;

    if (b.any_spec_grammar && !b.is_zero_src) {
        auto& pd     = pending_decisions[cmd.flight_slot];
        pd.active    = true;
        pd.step_id   = cmd.step_id;
        pd.stage     = model::DecisionStage::DraftProposal;
        pd.binding   = b;
        pd.sync_info = si;
        return StepSubmitStatus::AwaitingDecision;
    }

    if (!b.inline_decision) { run_spec_decision_stage(b, ws, exec, false); }
    slot_had_output[cmd.flight_slot] =
        (st.weights->owns_output_head && !b.is_zero_src && b.B_act > 0);
    enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::deepseek_v41
