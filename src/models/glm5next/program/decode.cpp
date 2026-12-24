#include "glm5next/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::glm5next {

std::size_t Glm5NextStepExecutor::required_graph_scratch_bytes(
    const Glm5NextConfig& cfg, std::int32_t max_graph_b, std::int32_t max_w, bool enable_mtp,
    bool enable_dflash, bool enable_pp, const common::dflash::DFlashPpRelayPlan& dflash_relay) {
    const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(cfg.text.residual_width());
    const std::int32_t T = max_graph_b * max_w;
    SizingArena a;
    (void)a.alloc_tensor(DType::I32, {max_graph_b});
    (void)a.alloc_tensor(DType::BF16, {H, T});
    (void)a.alloc_tensor(DType::I32, {max_graph_b});
    (void)a.alloc_tensor(DType::FP32, {max_w, max_graph_b});
    (void)a.alloc_tensor(DType::I32, {kMaxTopLogprobs, max_w, max_graph_b});
    (void)a.alloc_tensor(DType::FP32, {kMaxTopLogprobs, max_w, max_graph_b});
    if (enable_mtp) {
        // GLM5Next MTP conditioning is 1*H BF16 (post-final_norm), not 4*H.
        (void)a.alloc_tensor(DType::BF16, {H, T});
    }
    if (enable_pp) {
        (void)a.alloc_tensor(DType::BF16, {D, T});
        (void)a.alloc_tensor(DType::BF16, {D, T});
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        (void)a.alloc_tensor(DType::I32, {K, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (enable_dflash && cfg.dflash.present) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
        if (nt > 0) { (void)a.alloc_tensor(DType::BF16, {nt * H, T}); }
        if (cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
            const std::int32_t K    = max_w - 1;
            (void)a.alloc_tensor(DType::I32, {topk, K, max_graph_b});
            (void)a.alloc_tensor(DType::FP32, {topk, K, max_graph_b});
            (void)a.alloc_tensor(DType::FP32, {K, max_graph_b});
        }
    }
    if (dflash_relay.needs_relay_buffer()) {
        (void)a.alloc_tensor(
            DType::BF16, {H, T, static_cast<std::int32_t>(dflash_relay.outgoing_slots)});
    }
    return align_up(std::max<std::size_t>(256U, a.peak_bytes()), 256U);
}

Glm5NextStepExecutor::Glm5NextStepExecutor(Glm5NextInstanceState& state)
    : st(state),
      local_cp_rank(state.topo.rank(state.config.rank).kv_cp.rank),
      local_cp_size(state.topo.rank(state.config.rank).kv_cp.size),
      max_active_seqs(state.max_active_seqs),
      pp_ctrl_ev_a(state.dev_ctx),
      pp_ctrl_ev_b(state.dev_ctx),
      slot_had_output(state.max_flight_slots, false),
      slot_output_layout(state.max_flight_slots),
      pending_decisions(state.max_flight_slots) {
    const auto& rid               = st.topo.rank(st.config.rank);
    const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
    vtp_replicas = (rid.vocab_tp.size > rep_stage) ? (rid.vocab_tp.size / rep_stage) : 1U;

    const std::int32_t max_w =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(st.config.draft_tokens + 1U));
    const std::size_t draft_readback_bytes =
        align_up(static_cast<std::size_t>(st.max_graph_batch) *
                         static_cast<std::size_t>(std::max<std::int32_t>(1, max_w - 1)) *
                         sizeof(std::int32_t) +
                     64U,
                 256U);
    const std::size_t ragged_samp_bytes =
        align_up(static_cast<std::size_t>(st.max_graph_batch) * 4U * sizeof(std::int32_t) + 256U,
                 256U);
    slot_draft_readback_pinned.reserve(st.max_flight_slots);
    slot_ragged_samp_pinned.reserve(st.max_flight_slots);
    proposal_ready_events.reserve(st.max_flight_slots);
    for (std::uint32_t i = 0; i < st.max_flight_slots; ++i) {
        slot_draft_readback_pinned.emplace_back(draft_readback_bytes);
        slot_ragged_samp_pinned.emplace_back(ragged_samp_bytes);
        proposal_ready_events.emplace_back(st.dev_ctx);
    }

    // With graphed decisions the existing synchronous fold remains inside its graph.
    if (max_w > 1 && st.ctx_layout.local_kda_layers > 0U &&
        st.dev_ctx.properties().prefer_eager_light_heads) {
        // Target roughly half a millisecond of recurrent-state traffic per
        // scheduling opportunity (~1 TiB/s measured), rounded up to whole rows.
        constexpr std::size_t traffic_quantum = 512ULL << 20;
        const auto& layout = st.ctx_layout;
        const auto recurrent = layout.state_field(layout.kda_recurrent_field_idx);
        const auto bytes = 2 * recurrent.per_layer_bytes * layout.local_kda_layers;
        fold_rows_per_launch_ = static_cast<std::int32_t>((traffic_quantum + bytes - 1) / bytes);
        kda_fold_stream_.emplace(st.dev_ctx);
        kda_fold_ready_event_ = CompletionEvent(st.dev_ctx);
        const auto stride = align_up(fold_row_bytes * st.max_graph_batch, alignof(std::int64_t));
        fold_metadata_ = DeviceBuffer(st.config.device_id, stride * st.max_flight_slots);
        st.mem_planner->record_device_alloc(MemoryAllocCategory::Zone2AuxAndMeta,
                                             fold_metadata_.size());
        fold_flights_.reserve(st.max_flight_slots);
        for (std::uint32_t i = 0; i < st.max_flight_slots; ++i) {
            fold_flights_.push_back({CompletionEvent(st.dev_ctx),
                                     fold_metadata_.span().subspan(i * stride, stride)});
        }
    }
    bind_graph_scratch();
}

Glm5NextStepExecutor::~Glm5NextStepExecutor() {
    if (!kda_fold_stream_) { return; }
    try {
        // Also drain a partially submitted fold if a launch or event record failed.
        kda_fold_ready_event_.record(kda_fold_stream_->view());
        kda_fold_ready_event_.synchronize();
    } catch (...) {
        device_synchronize(st.dev_ctx.device_id());
    }
}

void Glm5NextStepExecutor::sync_background_state_work(const ExecutionView& compute_stream) {
    // Sequence release itself does not touch the state. ContextStore already
    // fences reuse with this flight's compute epoch, advanced only after
    // is_step_retired observes done. Join only at an actual state dependency.
    if (pending_fold_) {
        pending_fold_->done.wait(compute_stream);
        pending_fold_ = nullptr;
    }
}

bool Glm5NextStepExecutor::is_step_retired(std::uint32_t flight_slot) const noexcept {
    if (fold_flights_.empty()) { return true; }
    const auto& flight = fold_flights_[flight_slot];
    if (!flight.outstanding) { return true; }
    try {
        if (!flight.done.ready()) { return false; }
        flight.outstanding = false;
        return true;
    } catch (...) {
        fold_failure_ = {flight_slot, std::current_exception()};
        return false;
    }
}

void Glm5NextStepExecutor::bind_graph_scratch() {
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const std::int32_t max_w =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(st.config.draft_tokens + 1U));
    const std::int32_t max_graph_b = st.max_graph_batch;
    const std::int32_t T           = max_graph_b * max_w;
    const bool enable_pp           = (st.topo.rank(st.config.rank).pp.size > 1U);

    WorkspaceArena a(st.graph_scratch_dev.span());
    g_resolved_tok     = a.alloc_tensor(DType::I32, {max_graph_b});
    g_norm_h           = a.alloc_tensor(DType::BF16, {H, T});
    g_out_tokens       = a.alloc_tensor(DType::I32, {max_graph_b});
    g_sampled_logprobs = a.alloc_tensor(DType::FP32, {max_w, max_graph_b});
    g_top_token_ids    = a.alloc_tensor(DType::I32, {kMaxTopLogprobs, max_w, max_graph_b});
    g_top_logprobs     = a.alloc_tensor(DType::FP32, {kMaxTopLogprobs, max_w, max_graph_b});
    if (st.mtp_exec != nullptr) { g_mtp_cond = a.alloc_tensor(DType::BF16, {H, T}); }
    if (enable_pp) {
        g_pp_in  = a.alloc_tensor(DType::BF16, {D, T});
        g_pp_out = a.alloc_tensor(DType::BF16, {D, T});
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        g_drafts             = a.alloc_tensor(DType::I32, {K, max_graph_b});
        g_verify_ids         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_pos         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_licensed_tokens    = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_licensed_counts    = a.alloc_tensor(DType::I32, {max_graph_b});
        g_commit_col         = a.alloc_tensor(DType::I32, {max_graph_b});
        g_accept_cnt         = a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (st.dflash_exec != nullptr && st.model_cfg.dflash.present) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        if (nt > 0) { g_dflash_cap = a.alloc_tensor(DType::BF16, {nt * H, T}); }
        if (st.model_cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk = static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
            const std::int32_t K    = max_w - 1;
            g_df2_cids              = a.alloc_tensor(DType::I32, {topk, K, max_graph_b});
            g_df2_pq                = a.alloc_tensor(DType::FP32, {topk, K, max_graph_b});
            g_df2_conf              = a.alloc_tensor(DType::FP32, {K, max_graph_b});
        }
    }
    if (st.dflash_relay.needs_relay_buffer()) {
        g_dflash_relay = a.alloc_tensor(
            DType::BF16, {H, T, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)});
    }
}

const GpuStepFailure* Glm5NextStepExecutor::unrecoverable_error() const noexcept {
    if (const auto* failure = GpuStepExecutor::unrecoverable_error()) { return failure; }
    if (fold_failure_) { return &fold_failure_; }
    if (comm_failure) { return &comm_failure; }
    for (const auto& group : st.comm_groups) {
        if (auto error = group->async_error()) {
            comm_failure.cause = std::move(error);
            return &comm_failure;
        }
    }
    return nullptr;
}

MemorySpan Glm5NextStepExecutor::arena_span(const ArenaBacking& a) const noexcept {
    return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(), a.device_id()};
}

bool Glm5NextStepExecutor::is_token_authority() const noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    return st.weights.owns_lm_head && rid.tp.rank == 0U && rid.pcp.rank == 0U;
}

EnvelopeSyncInfo Glm5NextStepExecutor::analyze_envelope(const GpuStepContext& ctx) const noexcept {
    const auto& rid          = st.topo.rank(st.config.rank);
    const bool is_coupled_dp = (ctx.envelope != nullptr &&
                                ctx.envelope->replica_commands.size() > 1U &&
                                (vtp_replicas > 1U || rid.ep.size > 1U));
    return analyze_envelope_sync(ctx.envelope, is_coupled_dp);
}

void Glm5NextStepExecutor::pp_ctrl_broadcast_backward(Tensor& t,
                                                      const ExecutionView& compute_exec) {
    const auto& rid = st.topo.rank(st.config.rank);
    if (rid.pp.size <= 1U) { return; }
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : compute_exec;
    auto bcast = [&](comm::CollectiveGroup* grp) {
        grp->enqueue({comm::Collective::Broadcast, t.dtype, static_cast<std::size_t>(t.numel()),
                      comm::Reduction::Sum, 1U},
                     t.const_memory_span(), t.memory_span(), &p_exec);
    };
    pp_ctrl_ev_a.record(compute_exec);
    pp_ctrl_ev_a.wait(p_exec);
    if (rid.pp.rank + 1U < rid.pp.size && st.pp_next_group != nullptr) { bcast(st.pp_next_group); }
    if (rid.pp.rank > 0U && st.pp_prev_group != nullptr) { bcast(st.pp_prev_group); }
    pp_ctrl_ev_b.record(p_exec);
    pp_ctrl_ev_b.wait(compute_exec);
}

void Glm5NextStepExecutor::prepare_penalty_rows(std::span<const model::SequenceStepWork> rows,
                                                WorkspaceArena& ws, const ExecutionView& exec) {
    if (st.penalty_seeds) {
        st.penalty_seeds->prepare_penalty_rows(rows, st.token_counts_dev.span(),
                                               st.row_penalties_zeroed, ws, exec);
    }
}

ops::LogprobOutputs Glm5NextStepExecutor::make_batched_logprob_outputs(
    std::int32_t B, std::int32_t W, bool enabled, std::int32_t top_lp_k) const {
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

void Glm5NextStepExecutor::enqueue_batched_output_d2h(std::uint32_t flight_slot,
                                                      const BatchedStepBinding& b,
                                                      MemorySpan staging,
                                                      const ExecutionView& exec) {
    if (!st.weights.owns_lm_head || b.is_zero_src || b.B_act <= 0) {
        slot_output_layout[flight_slot] = OutputStagingLayout{};
        return;
    }
    const std::int32_t rows         = b.B_act;
    const std::int32_t staged_top_k = (b.any_lp && b.max_top_lp_k > 0) ? kMaxTopLogprobs : 0;
    const auto sl = OutputStagingLayout::compute(rows, b.W, b.is_spec, b.any_lp, staged_top_k);
    slot_output_layout[flight_slot] = sl;
    if (b.is_spec) {
        copy_bytes_async(staging.subspan(sl.tok_off, sl.tok_bytes),
                         g_licensed_tokens.const_memory_span().subspan(0, sl.tok_bytes), exec);
        copy_bytes_async(staging.subspan(sl.cnt_off, sl.cnt_bytes),
                         g_licensed_counts.const_memory_span().subspan(0, sl.cnt_bytes), exec);
    } else {
        copy_bytes_async(staging.subspan(sl.tok_off, sl.tok_bytes),
                         g_out_tokens.const_memory_span().subspan(0, sl.tok_bytes), exec);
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
}

BatchedStepBinding Glm5NextStepExecutor::pack_batched_step(const GpuStepContext& ctx,
                                                           const EnvelopeSyncInfo& si,
                                                           bool is_spec) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);
    std::int32_t W =
        is_spec ? std::max<std::int32_t>(static_cast<std::int32_t>(cmd.verify_width), si.verify_w)
                : 1;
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
        W = static_cast<std::int32_t>(common::select_graph_verify_width(
            static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(B), st.config.draft_tokens,
            st.dev_ctx.properties()));
    }
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t T = W * B;

    const bool split_head_decision =
        (!is_spec &&
         ((!is_zero_src && cmd.split_head_decision) ||
          (is_zero_src && si.coupled && vtp_replicas > 1U &&
           (cmd.split_head_decision || si.domain_any_split_head))));
    bool any_spec_grammar = false;
    if (is_spec && !is_zero_src) {
        for (const auto& w : cmd.work) {
            if (w.has_grammar_mask) {
                any_spec_grammar = true;
                break;
            }
        }
    }

    if (!is_zero_src) { prepare_penalty_rows(cmd.work, ctx.workspace, exec); }

    Tensor tcnt_full(st.token_counts_dev.span(), DType::I32,
                     {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs});

    Glm5NextStageOptions sopts{};
    sopts.token_counts          = tcnt_full;
    sopts.captures              = is_zero_src
                                      ? std::span<const model::SpecCaptureTarget>{}
                                      : std::span<const model::SpecCaptureTarget>(cmd.spec_capture_targets);
    sopts.padded_rows           = B;
    sopts.flight_slot           = cmd.flight_slot;
    sopts.skip_sampling_configs = (split_head_decision || any_spec_grammar);

    std::span<const model::SequenceStepWork> work_span =
        is_zero_src ? std::span<const model::SequenceStepWork>{}
                    : std::span<const model::SequenceStepWork>(cmd.work);
    auto view = st.step_meta->stage_batched(work_span, W, exec, sopts);

    bool any_pen = view.sampling_flags.any_penalties;
    bool any_ms  = view.sampling_flags.any_masked_or_stochastic;
    bool any_lp  = view.sampling_flags.any_logprobs;
    if (si.coupled && si.domain_any_lp) { any_lp = true; }
    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    const common::SamplingPathKind spath =
        any_lp ? common::SamplingPathKind::CandidateLogprob
               : (any_ms ? common::SamplingPathKind::CandidateMasked
                         : common::SamplingPathKind::FastGreedy);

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
    out.is_zero_src            = is_zero_src;
    out.is_spec                = is_spec;
    out.any_pen                = any_pen;
    out.any_ms                 = any_ms;
    out.any_lp                 = any_lp;
    out.max_top_lp_k           = view.sampling_flags.max_top_logprobs;
    out.any_spec_grammar       = any_spec_grammar;
    out.split_head_decision    = split_head_decision;
    out.use_graph              = use_graph;
    // In a mixed active/empty vocabulary domain all peers must run their
    // verification collectives on the same side of the graph boundary.
    // Eager verification can publish the same token event before history materialization.
    out.inline_decision = is_spec && st.inline_spec_decision() &&
                          !is_zero_src && !any_spec_grammar && !any_lp &&
                          out.config_scope == common::SamplingConfigScope::Portable &&
                          !(si.coupled && vtp_replicas > 1U &&
                            std::ranges::any_of(ctx.envelope->replica_commands, [](const auto& c) {
                                return c.mode == model::StepMode::ZeroSource;
                            }));
    out.B_act                  = B_act;
    out.B                      = B;
    out.B_slot                 = B;
    out.W                      = W;
    out.H                      = H;
    out.T                      = T;
    out.collective_slot_tokens = si.coupled ? std::max(T, si.max_tokens) : T;
    out.moe_regime             = moe_regime;
    out.spath                  = spath;
    out.view                   = std::move(view);
    out.ctx_views = bind_glm5next_context(st.ctx_layout, arena_span(ctx.device_arena), ctx.aux_pool,
                                          local_cp_rank, local_cp_size);
    out.ltok_t    = Tensor(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    out.tcnt_t    = (spath != common::SamplingPathKind::FastGreedy) ? tcnt_full : Tensor{};
    return out;
}

void Glm5NextStepExecutor::run_decode_post_trunk_state(const EnvelopeSyncInfo& si,
                                                       const BatchedStepBinding& b,
                                                       const Tensor& tok_b, const Tensor& norm_b,
                                                       const Tensor& mtp_cond,
                                                       const Tensor& dflash_cap, WorkspaceArena& ws,
                                                       const ExecutionView& exec) {
    if (!st.weights.owns_lm_head || b.is_zero_src) { return; }
    if (b.ctx_views.sample_hidden.layers > 0U && norm_b.data != nullptr) {
        ops::scatter_state_field(norm_b, b.view.state(b.ctx_views), b.ctx_views.sample_hidden, 0U,
                                 b.view.live_rows, exec);
    }
    if (st.mtp_exec != nullptr && mtp_cond.data != nullptr) {
        Glm5NextStepView v_tok = b.view;
        v_tok.token_ids        = tok_b.view({1, b.B});
        MtpHistoryInput min{};
        min.conditioning = mtp_cond;
        min.slot_tokens  = si.coupled ? std::max(b.B, si.max_mtp_pairs) : b.B;
        st.mtp_exec->materialize_history_batched(v_tok, b.ctx_views, min, ws, exec);
    }
    if (st.dflash_exec != nullptr && dflash_cap.data != nullptr) {
        st.dflash_exec->materialize_prefix(dflash_cap, b.view.positions, b.view.live_rows,
                                           b.view.table_rows, 0U, 1U, b.view.state(b.ctx_views),
                                           nullptr, ws, exec);
    }
}

void Glm5NextStepExecutor::run_decode_split_head(const EnvelopeSyncInfo& si,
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
                                           fast_g ? nullptr : b.view.sampling_configs, z_pos,
                                           z_live, Tensor{}, Tensor{}, fast_g,
                                           ops::SamplePurpose::Decode, z_out, Tensor{}, ws, exec,
                                           lp.enabled() ? &lp : nullptr, b.config_scope);
            } else {
                st.vocab_exec->sample_step(
                    z_norm, st.weights.output_head.weight,
                    fast_g ? nullptr : b.view.sampling_configs, b.view.base_positions,
                    b.view.live_rows, Tensor{}, Tensor{}, fast_g, ops::SamplePurpose::Decode, z_out,
                    Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr, b.config_scope);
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
            copy_bytes_async(pos_pad.memory_span().subspan(0, b.view.base_positions.bytes()),
                             b.view.base_positions.const_memory_span(), exec);
            copy_bytes_async(liv_pad.memory_span().subspan(0, b.view.live_rows.bytes()),
                             b.view.live_rows.const_memory_span(), exec);
            const auto lp_pad = make_batched_logprob_outputs(Bs, 1, b.any_lp);
            st.vocab_exec->sample_step(
                nh_pad, st.weights.output_head.weight, fast_g ? nullptr : b.view.sampling_configs,
                pos_pad, liv_pad, Tensor{}, Tensor{}, fast_g, ops::SamplePurpose::Decode, out_pad,
                Tensor{}, ws, exec, lp_pad.enabled() ? &lp_pad : nullptr, b.config_scope);
            copy_bytes_async(out_b.memory_span(),
                             out_pad.const_memory_span().subspan(0, out_b.bytes()), exec);
        } else {
            st.vocab_exec->sample_step(norm_b, st.weights.output_head.weight,
                                       fast_g ? nullptr : b.view.sampling_configs,
                                       b.view.base_positions, b.view.live_rows, Tensor{}, Tensor{},
                                       fast_g, ops::SamplePurpose::Decode, out_b, Tensor{}, ws, exec,
                                       lp.enabled() ? &lp : nullptr, b.config_scope);
        }
        Tensor ltok_mut = b.ltok_t;
        ops::commit_row_tokens(out_b, Tensor{}, b.view.table_rows, b.view.live_rows, ltok_mut,
                               b.tcnt_t, Tensor{}, Tensor{}, exec);
    };

    // The cached stochastic head uses portable configs. Pointer-bearing batches
    // use a different collective sequence and must not replay that graph.
    if (b.use_graph && b.config_scope == common::SamplingConfigScope::Portable) {
        (void)st.graph_suite.run_phase(head_key, exec, head_fn);
    } else {
        head_fn();
    }
}

StepSubmitStatus Glm5NextStepExecutor::finish_decode_after_body(const GpuStepContext& ctx,
                                                                const EnvelopeSyncInfo& si,
                                                                const BatchedStepBinding& b) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;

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

    run_decode_split_head(si, b, ws, exec);
    if (warmup_capture_extra_heads && b.use_graph && st.weights.owns_lm_head &&
        (!b.is_zero_src || vtp_replicas > 1U)) {
        BatchedStepBinding extra = b;
        extra.tcnt_t             = Tensor(st.token_counts_dev.span(), DType::I32,
                                          {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                           max_active_seqs});
        extra.any_ms             = true;
        extra.any_lp             = false;
        extra.spath              = common::SamplingPathKind::CandidateMasked;
        run_decode_split_head(si, extra, ws, exec);
    }
    slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

StepSubmitStatus Glm5NextStepExecutor::execute_batched_step(const GpuStepContext& ctx,
                                                            const EnvelopeSyncInfo& si) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    auto& ws               = ctx.workspace;
    const auto& rid        = st.topo.rank(st.config.rank);
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);

    if (cmd.mode != model::StepMode::SpeculativeVerify) { sync_background_state_work(exec); }

    const bool zero_src_pure_decode =
        is_zero_src && si.coupled && !si.domain_is_spec && !si.domain_any_ragged &&
        cmd.is_decode_step && si.max_batch > 0 && si.max_tokens == si.max_batch;
    if (is_zero_src && si.coupled && !si.domain_is_spec && !zero_src_pure_decode) {
        execute_zero_source_non_spec(ctx, si);
        return StepSubmitStatus::Completed;
    }

    const bool is_spec =
        (cmd.mode == model::StepMode::SpeculativeVerify) || (is_zero_src && si.domain_is_spec);
    auto b = pack_batched_step(ctx, si, is_spec);

    const std::int32_t B = b.B;
    const std::int32_t H = b.H;
    const std::int32_t D = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    if (!is_spec) {
        Tensor pp_in_b  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {D, B}) : Tensor{};
        Tensor pp_out_b = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {D, B}) : Tensor{};
        Tensor relay_b =
            (has_pp && st.dflash_relay.needs_relay_buffer() && g_dflash_relay.data != nullptr)
                ? Tensor(g_dflash_relay.memory_span(), DType::BF16,
                         {H, B, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)})
                : Tensor{};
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
        Tensor mtp_c =
            (st.weights.owns_lm_head && st.mtp_exec != nullptr && g_mtp_cond.data != nullptr)
                ? Tensor(g_mtp_cond.memory_span(), DType::BF16, {H, B})
                : Tensor{};
        Tensor dfc_b{};
        if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            dfc_b = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, B});
        }

        auto make_bin = [&](bool cap_mode) {
            BatchedTextStepInput bin{};
            bin.token_ids            = tok_b.view({1, B});
            bin.positions            = b.view.positions;
            bin.valid_columns        = b.view.live_rows;
            bin.table_rows           = b.view.table_rows;
            bin.main_latent          = b.ctx_views.main_latent;
            bin.main_index           = b.ctx_views.main_index;
            bin.state                = b.view.state(b.ctx_views);
            bin.external_hidden_in   = pp_in_b;
            bin.external_hidden_out  = pp_out_b;
            bin.mtp_conditioning_out = mtp_c;
            bin.dflash_features_out  = dfc_b;
            bin.dflash_relay_buf     = relay_b;
            bin.microbatch_id        = cmd.microbatch_id;
            bin.slot_tokens          = si.coupled ? std::max(B, si.max_tokens) : B;
            bin.moe_regime           = b.moe_regime;
            bin.graph_capture_mode   = cap_mode;
            bin.zero_source          = b.is_zero_src;
            return bin;
        };

        if (b.is_zero_src) {
            const common::DecodeGraphKey z_key{static_cast<std::uint32_t>(B), 1U,
                                               common::SamplingPathKind::FastGreedy,
                                               common::GraphPhaseKind::SplitBody, -1, true};
            auto z_fn = [&]() {
                auto sc  = ws.scope();
                auto bin = make_bin(b.use_graph);
                Tensor dummy{};
                st.text_exec->forward_batched(bin, dummy, ws, exec);
                if (st.weights.owns_lm_head && st.mtp_exec != nullptr && si.coupled &&
                    si.max_mtp_pairs > 0) {
                    st.mtp_exec->materialize_history_zero_source(si.max_mtp_pairs, ws, exec);
                }
            };
            if (b.use_graph) {
                (void)st.graph_suite.run_phase(z_key, exec, z_fn);
            } else {
                z_fn();
            }
            return finish_decode_after_body(ctx, si, b);
        }

        const common::DecodeGraphKey body_key{
            static_cast<std::uint32_t>(B), 1U, common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SplitBody, -1, false};
        auto body_fn = [&]() {
            auto sc = ws.scope();
            ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                     b.view.use_gpu_prev, tok_b, exec);
            auto bin = make_bin(b.use_graph);
            st.text_exec->forward_batched(bin, norm_b, ws, exec);
            run_decode_post_trunk_state(si, b, tok_b, norm_b, mtp_c, dfc_b, ws, exec);
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(body_key, exec, body_fn);
        } else {
            body_fn();
        }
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
        return finish_decode_after_body(ctx, si, b);
    }

    // 4-Stage Speculative Verify (MTP or DFlash2)
    run_spec_proposal_stage(cmd, b, ws, exec);

    const std::int32_t readback_rows = b.B_act;
    if (b.any_spec_grammar && is_token_authority() && readback_rows > 0 && b.W > 1) {
        const std::size_t draft_bytes = static_cast<std::size_t>(b.W - 1) *
                                        static_cast<std::size_t>(readback_rows) *
                                        sizeof(std::int32_t);
        copy_bytes_async(
            slot_draft_readback_pinned[cmd.flight_slot].span().subspan(0, draft_bytes),
            g_drafts.const_memory_span().subspan(0, draft_bytes), exec);
        proposal_ready_events[cmd.flight_slot].record(exec);
    }

    if (rid.pp.size > 1U && !b.is_zero_src && b.W > 1) {
        Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {b.W - 1, b.B});
        pp_ctrl_broadcast_backward(drafts_kb, exec);
    }

    run_spec_target_stage(cmd, b, ws, exec);
    return finish_spec_after_target(ctx, si, b);
}

StepSubmitStatus Glm5NextStepExecutor::execute_step(const GpuStepContext& ctx) {
    const auto si = analyze_envelope(ctx);
    if (is_ragged_step(ctx.command)) {
        auto result = execute_ragged(ctx, si);
        if (st.direct_prefill && !ctx.command.work.empty()) {
            if (st.pp_prev_link) st.pp_prev_link->end_frame(ctx.compute_stream);
            if (st.pp_next_link) st.pp_next_link->end_frame(ctx.compute_stream);
        }
        return result;
    }
    if (st.direct_prefill) {
        if (st.pp_next_link) st.pp_next_link->wait_send(0, ctx.compute_stream);
        st.shared_ws_used = true;
    }
    return execute_batched_step(ctx, si);
}

void Glm5NextStepExecutor::on_cancel_step(std::uint32_t flight_slot) noexcept {
    // Backend teardown still polls is_step_retired for cancelled flights.
    try {
        sync_background_state_work(st.dev_ctx.compute_view());
    } catch (...) {
        fold_failure_ = {flight_slot, std::current_exception()};
    }
    if (flight_slot < pending_decisions.size()) { pending_decisions[flight_slot].active = false; }
}

std::optional<model::DecisionNeeded>
Glm5NextStepExecutor::poll_decision(const model::StepCommand& command, std::uint64_t /*now_ns*/) {
    if (command.flight_slot >= pending_decisions.size()) { return std::nullopt; }
    const auto& pd = pending_decisions[command.flight_slot];
    if (!pd.active || pd.step_id != command.step_id) { return std::nullopt; }
    if (!is_token_authority()) { return std::nullopt; }

    if (pd.stage == model::DecisionStage::DraftProposal) {
        if (!proposal_ready_events[command.flight_slot].ready()) { return std::nullopt; }
    }

    model::DecisionNeeded dn{};
    dn.step_id     = command.step_id;
    dn.flight_slot = command.flight_slot;
    dn.replica_id  = command.replica_id;
    dn.stage       = pd.stage;

    const auto& b        = pd.binding;
    const std::int32_t K = std::max<std::int32_t>(0, b.W - 1);
    const auto* drafts_h = reinterpret_cast<const std::int32_t*>(
        slot_draft_readback_pinned[command.flight_slot].data());

    dn.requests.reserve(command.work.size());
    for (std::size_t i = 0; i < command.work.size(); ++i) {
        const auto& w = command.work[i];
        if (!w.has_grammar_mask) { continue; }
        model::SequenceDecisionRequest req{};
        req.request_id = w.request_id;
        req.seq_id     = w.seq_id;
        if (pd.stage == model::DecisionStage::DraftProposal && K > 0) {
            const std::int32_t slot_b = static_cast<std::int32_t>(i);
            const std::int32_t k_bud =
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

StepSubmitStatus Glm5NextStepExecutor::on_decision_batch(const GpuDecisionContext& ctx) {
    if (ctx.flight_slot >= pending_decisions.size()) { return StepSubmitStatus::Completed; }
    auto& slot_pd = pending_decisions[ctx.flight_slot];
    if (!slot_pd.active || slot_pd.step_id != ctx.batch.step_id) {
        return StepSubmitStatus::Completed;
    }
    PendingDecisionState pd = std::move(slot_pd);
    slot_pd.active          = false;

    if (ctx.batch.abort_discard) {
        sync_background_state_work(ctx.compute_stream);
        slot_had_output[ctx.flight_slot]    = false;
        slot_output_layout[ctx.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    auto& b          = pd.binding;
    const auto& si   = pd.sync_info;

    Tensor tcnt_full(st.token_counts_dev.span(), DType::I32,
                     {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs});
    const auto flags = st.step_meta->stage_decision(
        b.is_zero_src ? std::span<const model::SequenceStepWork>{}
                      : std::span<const model::SequenceStepWork>(cmd.work),
        b.view, ctx.batch, b.is_spec, tcnt_full, ctx.flight_slot, exec);

    bool any_ms = flags.any_masked_or_stochastic;
    bool any_lp = flags.any_logprobs;
    if (si.coupled && si.domain_any_lp) { any_lp = true; }
    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    b.any_pen      = flags.any_penalties;
    b.any_ms       = any_ms;
    b.any_lp       = any_lp;
    b.max_top_lp_k = flags.max_top_logprobs;
    b.spath        = any_lp ? common::SamplingPathKind::CandidateLogprob
                            : (any_ms ? common::SamplingPathKind::CandidateMasked
                                      : common::SamplingPathKind::FastGreedy);
    b.tcnt_t       = (b.spath != common::SamplingPathKind::FastGreedy) ? tcnt_full : Tensor{};

    if (pd.stage == model::DecisionStage::HeadSampling) {
        run_decode_split_head(si, b, ws, exec);
    } else {
        run_spec_decision_stage(b, ws, exec, cmd.flight_slot);
    }
    slot_had_output[ctx.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(ctx.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

std::vector<model::SequenceStepOutput>
Glm5NextStepExecutor::decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) {
    std::vector<model::SequenceStepOutput> out;
    if (!st.weights.owns_lm_head || cmd.mode == model::StepMode::ZeroSource ||
        cmd.mode == model::StepMode::Idle || cmd.work.empty()) {
        return out;
    }
    const OutputStagingLayout& sl = slot_output_layout[cmd.flight_slot];
    if (sl.rows <= 0) { return out; }

    auto unpack_lp = [&](const model::SequenceStepWork& w, std::size_t flat_idx,
                         TokenId tok_id) -> model::TokenLogprob {
        return common::unpack_token_logprob(w, sl, staging, flat_idx, tok_id);
    };

    if (is_ragged_step(cmd)) {
        const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        std::size_t idx  = 0;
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
                o.token_logprobs.push_back(unpack_lp(w, idx, tok_id));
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
                o.token_logprobs.push_back(unpack_lp(w, i, tok_id));
            }
            out.push_back(std::move(o));
        }
        return out;
    }

    if (cmd.mode == model::StepMode::SpeculativeVerify) {
        const std::int32_t W = sl.width;
        const auto* ltoks    = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        const auto* lcnts    = reinterpret_cast<const std::int32_t*>(staging.data + sl.cnt_off);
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
                    const std::size_t flat =
                        i * static_cast<std::size_t>(W) + static_cast<std::size_t>(j);
                    const TokenId tok_id = static_cast<TokenId>(ltoks[flat]);
                    o.generated_tokens.push_back(tok_id);
                    if (w.sampling.return_logprobs && sl.has_logprobs) {
                        o.token_logprobs.push_back(unpack_lp(w, flat, tok_id));
                    }
                }
            }
            out.push_back(std::move(o));
        }
        return out;
    }
    return out;
}

} // namespace ninfer::models::glm5next
