#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ninfer::models::qwen3_5 {

const GpuStepFailure* Qwen35StepExecutor::unrecoverable_error() const noexcept {
    if (const auto* failure = GpuStepExecutor::unrecoverable_error()) { return failure; }
    if (comm_failure) { return &comm_failure; }
    for (const auto& group : st.comm_groups) {
        if (auto error = group->async_error()) {
            comm_failure.cause = std::move(error);
            return &comm_failure;
        }
    }
    return nullptr;
}

bool Qwen35StepExecutor::is_token_authority() const noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    return st.weights.owns_lm_head && rid.tp.rank == 0U && rid.pcp.rank == 0U;
}

EnvelopeSyncInfo Qwen35StepExecutor::analyze_envelope(const GpuStepContext& ctx) noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    const bool is_coupled_dp =
        (ctx.envelope != nullptr && ctx.envelope->replica_commands.size() > 1U &&
         (vtp_replicas > 1U || rid.ep.size > 1U));
    return analyze_envelope_sync(ctx.envelope, is_coupled_dp);
}

void Qwen35StepExecutor::pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec) {
    const auto& rid = st.topo.rank(st.config.rank);
    if (rid.pp.size <= 1U) { return; }
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : compute_exec;
    pp_ctrl_ev_a.record(compute_exec);
    pp_ctrl_ev_a.wait(p_exec);
    if (rid.pp.rank + 1U < rid.pp.size && st.comm_bindings.pp_next_group != nullptr) {
        group_broadcast(st.comm_bindings.pp_next_group, t, 1U, p_exec);
    }
    if (rid.pp.rank > 0U && st.comm_bindings.pp_prev_group != nullptr) {
        group_broadcast(st.comm_bindings.pp_prev_group, t, 1U, p_exec);
    }
    pp_ctrl_ev_b.record(p_exec);
    pp_ctrl_ev_b.wait(compute_exec);
}


Qwen35StepExecutor::Qwen35StepExecutor(Qwen35InstanceState& state)
    : st(state),
      max_active_seqs(state.max_active_seqs),
      pp_ctrl_ev_a(state.dev_ctx),
      pp_ctrl_ev_b(state.dev_ctx) {
    const auto& rid = st.topo.rank(st.config.rank);
    local_cp_rank   = rid.kv_cp.rank;
    local_cp_size   = rid.kv_cp.size;
    vtp_replicas    = st.vtp_peers.distinct_dp_ranks.size();
    slot_had_output.assign(st.max_flight_slots, false);
    slot_output_layout.assign(st.max_flight_slots, OutputStagingLayout{});
    pending_decisions.resize(st.max_flight_slots);
    bind_graph_scratch();
}

std::size_t Qwen35StepExecutor::required_graph_scratch_bytes(
    const Qwen35Config& cfg, std::int32_t max_graph_b, std::int32_t max_w, bool enable_mtp,
    bool enable_dflash, bool enable_pp, const common::dflash::DFlashPpRelayPlan& dflash_relay) {
    const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t T = max_graph_b * max_w;
    SizingArena s;
    (void)s.alloc_tensor(DType::I32, {max_graph_b});                       // resolved_tok
    (void)s.alloc_tensor(DType::BF16, {H, T});                             // norm_h
    (void)s.alloc_tensor(DType::BF16, {H, T});                             // raw_h
    (void)s.alloc_tensor(DType::I32, {max_graph_b});                       // out_tokens
    (void)s.alloc_tensor(DType::FP32, {max_w, max_graph_b});               // sampled_logprobs
    (void)s.alloc_tensor(DType::I32, {kMaxTopLogprobs, max_w, max_graph_b});  // top_token_ids
    (void)s.alloc_tensor(DType::FP32, {kMaxTopLogprobs, max_w, max_graph_b}); // top_logprobs
    if (enable_pp) {
        (void)s.alloc_tensor(DType::BF16, {H, T}); // pp_in
        (void)s.alloc_tensor(DType::BF16, {H, T}); // pp_out
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        (void)s.alloc_tensor(DType::I32, {K, max_graph_b});     // drafts
        (void)s.alloc_tensor(DType::I32, {max_graph_b});        // draft_step
        (void)s.alloc_tensor(DType::I32, {max_w, max_graph_b}); // verify_ids
        (void)s.alloc_tensor(DType::I32, {max_w, max_graph_b}); // verify_pos
        (void)s.alloc_tensor(DType::I32, {max_w, max_graph_b}); // verify_rpos
        (void)s.alloc_tensor(DType::I32, {max_w, max_graph_b}); // licensed_tokens
        (void)s.alloc_tensor(DType::I32, {max_graph_b});        // licensed_counts
        (void)s.alloc_tensor(DType::I32, {max_graph_b});        // commit_col
        (void)s.alloc_tensor(DType::I32, {max_graph_b});        // accept_cnt
    }
    if (enable_mtp) {
        (void)s.alloc_tensor(DType::BF16, {H, max_graph_b}); // mtp_prev_h
        (void)s.alloc_tensor(DType::BF16, {H, max_graph_b}); // mtp_raw_a
        (void)s.alloc_tensor(DType::BF16, {H, max_graph_b}); // mtp_raw_b
        (void)s.alloc_tensor(DType::BF16, {H, max_graph_b}); // mtp_norm
        (void)s.alloc_tensor(DType::I32, {max_graph_b});     // mtp_pos_cur
        (void)s.alloc_tensor(DType::I32, {max_graph_b});     // mtp_rpos_cur
    }
    if (enable_dflash && cfg.dflash.present) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
        (void)s.alloc_tensor(DType::BF16, {nt * H, T}); // dflash_cap
        if (cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
            const std::int32_t K    = max_w - 1;
            (void)s.alloc_tensor(DType::I32, {topk, K, max_graph_b});
            (void)s.alloc_tensor(DType::FP32, {topk, K, max_graph_b});
            (void)s.alloc_tensor(DType::FP32, {K, max_graph_b});
        }
    }
    if (dflash_relay.needs_relay_buffer()) {
        (void)s.alloc_tensor(
            DType::BF16, {H, T, static_cast<std::int32_t>(dflash_relay.outgoing_slots)});
    }
    return s.peak_bytes(256) + 4096U;
}

void Qwen35StepExecutor::bind_graph_scratch() {
    const auto& rid                = st.topo.rank(st.config.rank);
    const std::int32_t H           = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t max_graph_b = st.meta_layout.max_batch;
    const std::int32_t max_w       = st.meta_layout.max_w;
    const std::int32_t T           = max_graph_b * max_w;
    const bool enable_pp           = (rid.pp.size > 1U);

    WorkspaceArena a(st.graph_scratch_dev.span());
    g_resolved_tok     = a.alloc_tensor(DType::I32, {max_graph_b});
    g_norm_h           = a.alloc_tensor(DType::BF16, {H, T});
    g_raw_h            = a.alloc_tensor(DType::BF16, {H, T});
    g_out_tokens       = a.alloc_tensor(DType::I32, {max_graph_b});
    g_sampled_logprobs = a.alloc_tensor(DType::FP32, {max_w, max_graph_b});
    g_top_token_ids    = a.alloc_tensor(DType::I32, {kMaxTopLogprobs, max_w, max_graph_b});
    g_top_logprobs     = a.alloc_tensor(DType::FP32, {kMaxTopLogprobs, max_w, max_graph_b});
    if (enable_pp) {
        g_pp_in  = a.alloc_tensor(DType::BF16, {H, T});
        g_pp_out = a.alloc_tensor(DType::BF16, {H, T});
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        g_drafts             = a.alloc_tensor(DType::I32, {K, max_graph_b});
        g_draft_step         = a.alloc_tensor(DType::I32, {max_graph_b});
        g_verify_ids         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_pos         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_rpos        = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_licensed_tokens    = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_licensed_counts    = a.alloc_tensor(DType::I32, {max_graph_b});
        g_commit_col         = a.alloc_tensor(DType::I32, {max_graph_b});
        g_accept_cnt         = a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (st.mtp_exec != nullptr) {
        g_mtp_prev_h  = a.alloc_tensor(DType::BF16, {H, max_graph_b});
        g_mtp_raw_a   = a.alloc_tensor(DType::BF16, {H, max_graph_b});
        g_mtp_raw_b   = a.alloc_tensor(DType::BF16, {H, max_graph_b});
        g_mtp_norm    = a.alloc_tensor(DType::BF16, {H, max_graph_b});
        g_mtp_pos_cur  = a.alloc_tensor(DType::I32, {max_graph_b});
        g_mtp_rpos_cur = a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (st.dflash_exec != nullptr && st.model_cfg.dflash.present) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        g_dflash_cap = a.alloc_tensor(DType::BF16, {nt * H, T});
        if (st.model_cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk =
                static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
            const std::int32_t K = max_w - 1;
            g_df2_cids           = a.alloc_tensor(DType::I32, {topk, K, max_graph_b});
            g_df2_pq             = a.alloc_tensor(DType::FP32, {topk, K, max_graph_b});
            g_df2_conf           = a.alloc_tensor(DType::FP32, {K, max_graph_b});
        }
    }
    if (st.dflash_relay.needs_relay_buffer()) {
        g_dflash_relay = a.alloc_tensor(
            DType::BF16, {H, T, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)});
    }
}

MemorySpan Qwen35StepExecutor::arena_span(const ArenaBacking& a) const noexcept {
    return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(), a.device_id()};
}

Tensor Qwen35StepExecutor::meta_tensor(std::size_t off, DType dt,
                                       std::initializer_list<std::int32_t> dims) const {
    return Tensor(st.fixed_meta_dev.span().subspan(off, st.fixed_meta_dev.size() - off), dt, dims);
}

common::StagedSampling Qwen35StepExecutor::stage_prefill_sampling(const GpuStepContext& ctx,
                                                                  std::int32_t batch) {
    const auto& l = st.meta_layout;
    auto& pin     = st.slot_meta_pinned[ctx.flight_slot];
    std::memset(pin.data(), 0, l.header_bytes);
    common::SamplingStage stage{&st.vtp_peers, ctx.envelope,
                                st.penalties ? st.penalties->view() : ops::ShardedPenaltyTable{},
                                st.topo.rank(st.config.rank).vocab_tp.rank};
    stage.padded_samples = batch;
    auto sampling =
        common::pack_sampling_rows(l, pin.data(), st.fixed_meta_dev.span(), ctx.command.work, batch,
                                   0, stage, st.model_cfg.eos_token_ids);
    const auto bytes = l.grammar_masks_off + sampling.mask_bytes;
    copy_bytes_async(st.fixed_meta_dev.span().subspan(0, bytes), pin.span().subspan(0, bytes),
                     ctx.compute_stream);
    return sampling;
}

ops::LogprobOutputs Qwen35StepExecutor::make_batched_logprob_outputs(std::int32_t B, std::int32_t W,
                                                                     bool enabled,
                                                                     std::int32_t top_lp_k) const {
    ops::LogprobOutputs lp{};
    if (!enabled || B <= 0 || W <= 0) { return lp; }
    const std::int32_t k = std::clamp<std::int32_t>(top_lp_k, 0, kMaxTopLogprobs);
    if (W == 1) {
        lp.sampled_logprobs = Tensor(g_sampled_logprobs.memory_span(), DType::FP32, {B});
        if (k > 0) {
            lp.top_token_ids = Tensor(g_top_token_ids.memory_span(), DType::I32, {k, B});
            lp.top_logprobs  = Tensor(g_top_logprobs.memory_span(), DType::FP32, {k, B});
        }
    } else {
        lp.sampled_logprobs = Tensor(g_sampled_logprobs.memory_span(), DType::FP32, {W, B});
        if (k > 0) {
            lp.top_token_ids = Tensor(g_top_token_ids.memory_span(), DType::I32, {k, W, B});
            lp.top_logprobs  = Tensor(g_top_logprobs.memory_span(), DType::FP32, {k, W, B});
        }
    }
    return lp;
}

void Qwen35StepExecutor::enqueue_batched_output_d2h(std::uint32_t flight_slot,
                                                    const BatchedStepBinding& b, MemorySpan staging,
                                                    const ExecutionView& exec) {
    const std::int32_t rows = b.B_act;
    if (!st.weights.owns_lm_head || rows <= 0) {
        slot_output_layout[flight_slot] = OutputStagingLayout{};
        return;
    }
    // P1-6: Skip [20, W, B] top_token_ids/top_logprobs D2H whenever max_top_lp_k == 0!
    const std::int32_t staged_top_k =
        (b.any_lp && b.max_top_lp_k > 0) ? kMaxTopLogprobs : 0;
    const auto sl = OutputStagingLayout::compute(rows, b.W, b.is_spec, b.any_lp, staged_top_k);
    slot_output_layout[flight_slot] = sl;
    if (!b.is_spec) {
        copy_bytes_async(staging.subspan(sl.tok_off, sl.tok_bytes),
                         g_out_tokens.const_memory_span().subspan(0, sl.tok_bytes), exec);
    } else {
        copy_bytes_async(staging.subspan(sl.tok_off, sl.tok_bytes),
                         g_licensed_tokens.const_memory_span().subspan(0, sl.tok_bytes), exec);
        copy_bytes_async(staging.subspan(sl.cnt_off, sl.cnt_bytes),
                         g_licensed_counts.const_memory_span().subspan(0, sl.cnt_bytes), exec);
    }
    if (sl.has_logprobs) {
        copy_bytes_async(staging.subspan(sl.slp_off, sl.slp_bytes),
                         g_sampled_logprobs.const_memory_span().subspan(0, sl.slp_bytes), exec);
        if (sl.tid_bytes > 0U) {
            copy_bytes_async(staging.subspan(sl.tid_off, sl.tid_bytes),
                             g_top_token_ids.const_memory_span().subspan(0, sl.tid_bytes), exec);
            copy_bytes_async(staging.subspan(sl.tlp_off, sl.tlp_bytes),
                             g_top_logprobs.const_memory_span().subspan(0, sl.tlp_bytes), exec);
        }
    }
    if (!b.is_spec && b.any_capture_hidden &&
        flight_slot < st.slot_hidden_capture_pinned.size()) {
        const std::size_t h_bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(b.H) * sizeof(std::uint16_t);
        copy_bytes_async(st.slot_hidden_capture_pinned[flight_slot].span().subspan(0, h_bytes),
                         g_norm_h.const_memory_span().subspan(0, h_bytes), exec);
    }
}

void Qwen35StepExecutor::execute_zero_source_non_spec(const GpuStepContext& ctx,
                                                      const EnvelopeSyncInfo& si) {
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    slot_had_output[ctx.command.flight_slot]    = false;
    slot_output_layout[ctx.command.flight_slot] = OutputStagingLayout{};
    if (si.max_tokens <= 0) { return; }

    const auto moe_regime =
        si.domain_any_ragged ? comm::MoeRegime::Prefill : comm::MoeRegime::Decode;
    RaggedTextStepInput rin{};
    rin.slot_tokens   = si.max_tokens;
    rin.moe_regime    = moe_regime;
    rin.zero_source   = true;
    rin.microbatch_id = ctx.command.microbatch_id;
    Tensor dummy_norm{};
    st.text_exec->forward_ragged(rin, dummy_norm, nullptr, ws, exec);

    if (st.weights.owns_lm_head && st.mtp_exec != nullptr && si.max_mtp_pairs > 0) {
        ops::RaggedBatchView empty_rb{};
        ops::PagedKvTrackView empty_kv{};
        st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                            empty_kv, ws, exec, si.max_mtp_pairs, true,
                                            moe_regime);
    }
    if (st.weights.owns_lm_head && vtp_replicas > 1U && si.max_samp > 0) {
        auto ssc     = ws.scope();
        Tensor zh    = ws.alloc_tensor(DType::BF16, {H, si.max_samp});
        Tensor zout  = ws.alloc_tensor(DType::I32, {si.max_samp});
        zero_device_bytes_kernel_async(zh.memory_span(), exec);
        const auto sampling = stage_prefill_sampling(ctx, si.max_samp);
        const auto lp       = make_batched_logprob_outputs(si.max_samp, 1, true);
        st.vocab_exec->sample_step(zh, st.weights.output_head.weight, sampling.batch,
                                   ops::SamplePurpose::Prefill, zout, {}, ws, exec, &lp);
        Tensor last(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
        const auto rows = meta_tensor(st.meta_layout.table_rows_off, DType::I32, {si.max_samp});
        st.vocab_exec->commit_and_sync_penalties(zout, {}, rows, sampling.batch,
                                                 st.vtp_peers.is_replica_token_authority, last, {},
                                                 {}, ws, exec);
    }
}

StepSubmitStatus Qwen35StepExecutor::execute_step(const GpuStepContext& ctx) {
    if (st.penalties) {
        if (vtp_replicas > 1U) {
            st.penalties->prepare_penalty_slots(*ctx.envelope, st.vtp_peers.distinct_dp_ranks,
                                                ctx.workspace, ctx.compute_stream);
        } else {
            st.penalties->prepare_penalty_slots(ctx.command.work, ctx.workspace,
                                                ctx.compute_stream);
        }
    }
    const auto si = analyze_envelope(ctx);
    return is_ragged_step(ctx.command) ? execute_ragged(ctx, si) : execute_batched_step(ctx, si);
}

std::optional<model::DecisionNeeded>
Qwen35StepExecutor::poll_decision(const model::StepCommand& command, std::uint64_t /*now_ns*/) {
    if (command.flight_slot >= pending_decisions.size()) { return std::nullopt; }
    const auto& pd = pending_decisions[command.flight_slot];
    if (!pd.active || pd.step_id != command.step_id) { return std::nullopt; }
    if (!is_token_authority() || !command.needs_local_decision()) { return std::nullopt; }

    if (pd.stage == model::DecisionStage::DraftProposal) {
        if (!st.proposal_ready_events[command.flight_slot].ready()) { return std::nullopt; }
    }

    model::DecisionNeeded dn{};
    dn.step_id     = command.step_id;
    dn.flight_slot = command.flight_slot;
    dn.replica_id  = command.replica_id;
    dn.stage       = pd.stage;

    const auto& b         = pd.binding;
    const std::int32_t K  = std::max<std::int32_t>(0, b.W - 1);
    const auto* drafts_h  = reinterpret_cast<const std::int32_t*>(
        st.slot_draft_readback_pinned[command.flight_slot].data());

    dn.requests.reserve(command.work.size());
    for (std::size_t i = 0; i < command.work.size(); ++i) {
        const auto& w = command.work[i];
        if (!w.has_grammar_mask) { continue; }
        model::SequenceDecisionRequest req{};
        req.request_id = w.request_id;
        req.seq_id     = w.seq_id;
        if (pd.stage == model::DecisionStage::DraftProposal && K > 0) {
            const std::int32_t slot_b = static_cast<std::int32_t>(i);
            const std::int32_t k_bud  =
                std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), K);
            req.proposed_drafts.resize(static_cast<std::size_t>(k_bud));
            for (std::int32_t d = 0; d < k_bud; ++d) {
                req.proposed_drafts[static_cast<std::size_t>(d)] =
                    drafts_h[static_cast<std::size_t>(slot_b) * static_cast<std::size_t>(K) +
                             static_cast<std::size_t>(d)];
            }
        }
        dn.requests.push_back(std::move(req));
    }
    return dn;
}

StepSubmitStatus Qwen35StepExecutor::on_decision_batch(const GpuDecisionContext& ctx) {
    if (ctx.flight_slot >= pending_decisions.size()) { return StepSubmitStatus::Completed; }
    auto& slot_pd = pending_decisions[ctx.flight_slot];
    if (!slot_pd.active || slot_pd.step_id != ctx.batch.step_id) {
        return StepSubmitStatus::Completed;
    }
    if (!slot_pd.binding.decisions.collect(ctx.batch)) return StepSubmitStatus::AwaitingDecision;
    PendingDecisionState pd = std::move(slot_pd);
    slot_pd.active          = false;

    if (pd.binding.decisions.aborted) {
        slot_had_output[ctx.flight_slot]    = false;
        slot_output_layout[ctx.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    auto& b          = pd.binding;
    const auto& si   = pd.sync_info;

    common::upload_sampling_decisions(st.meta_layout, st.slot_decision_pinned[ctx.flight_slot],
                                      st.fixed_meta_dev.span(), cmd.work, b.B, b.W,
                                      b.sampling_stage, b.decisions.replies,
                                      st.model_cfg.eos_token_ids, exec);

    if (pd.stage == model::DecisionStage::HeadSampling) {
        run_decode_split_head(si, b, ws, exec);
    } else {
        run_spec_decision_stage(b, ws, exec);
    }

    slot_had_output[ctx.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(ctx.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

std::vector<model::SequenceStepOutput>
Qwen35StepExecutor::decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) {
    std::vector<model::SequenceStepOutput> out;
    if (!st.weights.owns_lm_head || cmd.mode == model::StepMode::ZeroSource ||
        cmd.mode == model::StepMode::Idle || cmd.work.empty()) {
        return out;
    }

    auto unpack_token_lp = [&](const model::SequenceStepWork& w, const OutputStagingLayout& sl_in,
                               std::size_t flat_idx, TokenId tok_id) -> model::TokenLogprob {
        return common::unpack_token_logprob(w, sl_in, staging, flat_idx, tok_id);
    };

    const OutputStagingLayout& sl = slot_output_layout[cmd.flight_slot];
    if (sl.rows <= 0) { return out; }

    if (is_ragged_step(cmd)) {
        std::int32_t B_samp = 0;
        for (const auto& w : cmd.work) {
            const bool has_toks =
                (w.kind == model::SequenceWorkKind::Prefill) ? !w.input_tokens.empty() : true;
            if (!w.sample || !has_toks) { continue; }
            ++B_samp;
        }
        if (B_samp <= 0) { return out; }
        const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        std::size_t idx  = 0;
        out.reserve(static_cast<std::size_t>(B_samp));
        for (const auto& w : cmd.work) {
            const bool has_toks =
                (w.kind == model::SequenceWorkKind::Prefill) ? !w.input_tokens.empty() : true;
            if (!w.sample || !has_toks) { continue; }
            const TokenId tok_id = static_cast<TokenId>(toks[idx]);
            model::SequenceStepOutput o{};
            o.request_id = w.request_id;
            o.seq_id     = w.seq_id;
            o.generated_tokens.push_back(tok_id);
            if (w.sampling.return_logprobs && sl.has_logprobs) {
                o.token_logprobs.push_back(unpack_token_lp(w, sl, idx, tok_id));
            }
            if (w.capture_hidden_state &&
                cmd.flight_slot < st.slot_hidden_capture_pinned.size()) {
                const auto H = static_cast<std::size_t>(st.model_cfg.text.hidden_size);
                const auto* h_src = reinterpret_cast<const std::uint16_t*>(
                    st.slot_hidden_capture_pinned[cmd.flight_slot].data());
                o.input_hidden_bf16.assign(h_src + idx * H, h_src + (idx + 1U) * H);
            }
            out.push_back(std::move(o));
            ++idx;
        }
        return out;
    }

    if (cmd.mode == model::StepMode::Decode) {
        const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        out.reserve(cmd.work.size());
        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
            const auto& w        = cmd.work[i];
            const TokenId tok_id = static_cast<TokenId>(toks[i]);
            model::SequenceStepOutput o{};
            o.request_id = w.request_id;
            o.seq_id     = w.seq_id;
            o.generated_tokens.push_back(tok_id);
            if (w.sampling.return_logprobs && sl.has_logprobs) {
                o.token_logprobs.push_back(unpack_token_lp(w, sl, i, tok_id));
            }
            if (w.capture_hidden_state &&
                cmd.flight_slot < st.slot_hidden_capture_pinned.size()) {
                const auto H = static_cast<std::size_t>(st.model_cfg.text.hidden_size);
                const auto* h_src = reinterpret_cast<const std::uint16_t*>(
                    st.slot_hidden_capture_pinned[cmd.flight_slot].data());
                o.input_hidden_bf16.assign(h_src + i * H, h_src + (i + 1U) * H);
            }
            out.push_back(std::move(o));
        }
        return out;
    }

    if (cmd.mode == model::StepMode::SpeculativeVerify) {
        const std::int32_t W = sl.width;
        const auto* ltoks = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        const auto* lcnts = reinterpret_cast<const std::int32_t*>(staging.data + sl.cnt_off);
        out.reserve(cmd.work.size());
        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
            const auto& w            = cmd.work[i];
            const std::int32_t rcnt  = lcnts[i];
            const std::uint32_t k_pr = std::min<std::uint32_t>(
                w.draft_budget, static_cast<std::uint32_t>(std::max<std::int32_t>(0, W - 1)));
            model::SequenceStepOutput o{};
            o.request_id      = w.request_id;
            o.seq_id          = w.seq_id;
            o.proposed_drafts = k_pr;
            if (rcnt > 0) {
                const std::int32_t cnt = std::clamp(rcnt, 1, W);
                o.accepted_drafts      = static_cast<std::uint32_t>(cnt - 1);
                for (std::int32_t j = 0; j < cnt; ++j) {
                    const std::size_t flat = i * static_cast<std::size_t>(W) + static_cast<std::size_t>(j);
                    const TokenId tok_id   = static_cast<TokenId>(ltoks[flat]);
                    o.generated_tokens.push_back(tok_id);
                    if (w.sampling.return_logprobs && sl.has_logprobs) {
                        o.token_logprobs.push_back(unpack_token_lp(w, sl, flat, tok_id));
                    }
                }
            }
            out.push_back(std::move(o));
        }
        return out;
    }
    return out;
}

void Qwen35StepExecutor::on_release_sequence(std::uint32_t /*replica_id*/,
                                             context::SequenceId /*seq_id*/) {
    // VisionHostEntry lifetime is RAII-owned by RequestSpec/RequestRecord::multimodal_host_guard.
}

} // namespace ninfer::models::qwen3_5
