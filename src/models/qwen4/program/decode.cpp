#include "qwen4/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4 {
namespace {

std::vector<ple::TokenTail> build_batched_ple_tails(std::span<const model::SequenceStepWork> rows,
                                                    std::int32_t B) {
    std::vector<ple::TokenTail> tails(static_cast<std::size_t>(B), ple::TokenTail{-1, -1});
    for (std::size_t i = 0; i < rows.size() && i < tails.size(); ++i) {
        if (rows[i].ple_token_ids.size() == 2U) {
            tails[i] = {rows[i].ple_token_ids[0], rows[i].ple_token_ids[1]};
        }
    }
    return tails;
}

} // namespace

std::size_t Qwen4StepExecutor::required_graph_scratch_bytes(const Qwen4Config& cfg,
                                                            std::int32_t max_graph_b,
                                                            std::int32_t max_w, bool enable_mtp,
                                                            bool enable_dflash, bool enable_pp) {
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
    if (enable_mtp) { (void)a.alloc_tensor(DType::BF16, {D, T}); }
    if (enable_pp) {
        (void)a.alloc_tensor(DType::BF16, {D, T});
        (void)a.alloc_tensor(DType::BF16, {D, T});
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        (void)a.alloc_tensor(DType::I32, {K, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, 3, max_graph_b});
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
    return align_up(std::max<std::size_t>(256U, a.peak_bytes()), 256U);
}

Qwen4StepExecutor::Qwen4StepExecutor(Qwen4InstanceState& state)
    : GpuStepExecutor(state.ple_driver ? &state.ple_driver->unrecoverable_error() : nullptr),
      st(state),
      local_cp_rank(state.topo.rank(state.config.rank).kv_cp.rank),
      local_cp_size(state.topo.rank(state.config.rank).kv_cp.size),
      max_active_seqs(state.max_active_seqs),
      pp_ctrl_ev_a(state.dev_ctx),
      pp_ctrl_ev_b(state.dev_ctx),
      slot_had_output(state.max_flight_slots, false),
      slot_output_layout(state.max_flight_slots),
      pending_ple(state.max_flight_slots),
      pending_decisions(state.max_flight_slots) {
    const auto& rid               = st.topo.rank(st.config.rank);
    const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
    vtp_replicas                  = (rid.vocab_tp.size > rep_stage) ? (rid.vocab_tp.size / rep_stage) : 1U;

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

    if (st.ple_driver != nullptr && st.ple_driver->requires_handoff()) {
        const std::size_t cont_bytes = ResidualContinuation::bytes(
            static_cast<int>(st.model_cfg.text.hidden_size), st.max_step_tokens);
        ple_cont_dev = DeviceBuffer(st.config.device_id, std::max<std::size_t>(256U, cont_bytes));
        if (st.weights.owns_lm_head && st.dflash_exec != nullptr &&
            !st.model_cfg.dflash.target_layer_ids.empty()) {
            const std::size_t df_bytes =
                static_cast<std::size_t>(st.model_cfg.dflash.target_layer_ids.size()) *
                st.model_cfg.text.hidden_size * static_cast<std::size_t>(st.max_step_tokens) * 2U;
            ple_dflash_cap_dev =
                DeviceBuffer(st.config.device_id, std::max<std::size_t>(256U, df_bytes));
        }
        if (st.weights.owns_embedding && st.config.enable_vision && st.model_cfg.vision.has_value()) {
            const std::size_t vf_bytes =
                static_cast<std::size_t>(st.max_step_tokens) * st.model_cfg.text.hidden_size * 2U;
            const std::size_t vc_bytes =
                static_cast<std::size_t>(st.max_step_tokens) * sizeof(std::int32_t);
            ple_vis_main_dev =
                DeviceBuffer(st.config.device_id, std::max<std::size_t>(256U, vf_bytes));
            ple_vis_main_cols_dev =
                DeviceBuffer(st.config.device_id, std::max<std::size_t>(256U, vc_bytes));
            if (st.mtp_exec != nullptr && st.weights.owns_lm_head) {
                ple_vis_hist_dev =
                    DeviceBuffer(st.config.device_id, std::max<std::size_t>(256U, vf_bytes));
                ple_vis_cols_dev =
                    DeviceBuffer(st.config.device_id, std::max<std::size_t>(256U, vc_bytes));
            }
        }
    }

    bind_graph_scratch();
}

void Qwen4StepExecutor::bind_graph_scratch() {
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
    if (st.mtp_exec != nullptr) { g_mtp_cond = a.alloc_tensor(DType::BF16, {D, T}); }
    if (enable_pp) {
        g_pp_in  = a.alloc_tensor(DType::BF16, {D, T});
        g_pp_out = a.alloc_tensor(DType::BF16, {D, T});
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        g_drafts             = a.alloc_tensor(DType::I32, {K, max_graph_b});
        g_verify_ids         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_pos         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_rpos        = a.alloc_tensor(DType::I32, {max_w, 3, max_graph_b});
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
}

ResidualContinuation Qwen4StepExecutor::bind_ple_continuation(std::int32_t tokens) const {
    WorkspaceArena a(const_cast<DeviceBuffer&>(ple_cont_dev).span());
    return ResidualContinuation::allocate(a, static_cast<int>(st.model_cfg.text.hidden_size), tokens);
}

MemorySpan Qwen4StepExecutor::arena_span(const ArenaBacking& a) const noexcept {
    return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(), a.device_id()};
}

bool Qwen4StepExecutor::is_token_authority() const noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    return st.weights.owns_lm_head && rid.tp.rank == 0U && rid.pcp.rank == 0U;
}

EnvelopeSyncInfo Qwen4StepExecutor::analyze_envelope(const GpuStepContext& ctx) const noexcept {
    const auto& rid          = st.topo.rank(st.config.rank);
    const bool is_coupled_dp = (ctx.envelope != nullptr &&
                                ctx.envelope->replica_commands.size() > 1U &&
                                (vtp_replicas > 1U || rid.ep.size > 1U));
    return analyze_envelope_sync(ctx.envelope, is_coupled_dp);
}

void Qwen4StepExecutor::pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec) {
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

void Qwen4StepExecutor::prepare_penalty_rows(std::span<const model::SequenceStepWork> rows,
                                             std::uint32_t flight_slot, const ExecutionView& exec) {
    if (st.token_counts_dev.size() == 0U) { return; }
    const auto phys_vocab_size = st.model_cfg.text.vocab_size;
    const auto row_bytes       = std::size_t{phys_vocab_size} * sizeof(std::int32_t);
    const auto in_vocab        = [&](TokenId tok) {
        return tok >= 0 && static_cast<std::uint32_t>(tok) < st.public_vocab_size;
    };
    rebuilds_.clear();
    std::size_t total_seed_tokens = 0U;

    for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        const auto& w = rows[idx];
        if (w.table_row >= static_cast<std::uint32_t>(max_active_seqs)) { continue; }
        if (w.reset_penalties) { st.row_penalties_zeroed[w.table_row] = false; }
        const bool has_pen = (w.sampling.presence_penalty != 0.0F ||
                              w.sampling.frequency_penalty != 0.0F ||
                              w.sampling.repetition_penalty != 1.0F);
        if (!has_pen || st.row_penalties_zeroed[w.table_row]) { continue; }
        const auto valid_cnt =
            static_cast<std::size_t>(std::ranges::count_if(w.generated_tokens, in_vocab));
        rebuilds_.push_back(common::PenaltyRowRebuild{
            .table_row   = w.table_row,
            .work_index  = idx,
            .seed_offset = total_seed_tokens,
            .seed_count  = valid_cnt,
        });
        total_seed_tokens += valid_cnt;
        st.row_penalties_zeroed[w.table_row] = true;
    }
    if (rebuilds_.empty()) { return; }

    DeviceBuffer* seed_dev = nullptr;
    if (total_seed_tokens > 0U) {
        const std::size_t slot =
            flight_slot < st.slot_penalty_seed_pinned.size() ? flight_slot : 0U;
        auto& pin              = st.slot_penalty_seed_pinned[slot];
        auto& dev              = st.slot_penalty_seed_dev[slot];
        const std::size_t need = total_seed_tokens * sizeof(std::int32_t);
        if (pin.size() < need) { pin = PinnedHostBuffer(std::max(need, pin.size() * 2U)); }
        if (dev.size() < need) {
            dev = DeviceBuffer(st.config.device_id, std::max(need, dev.size() * 2U));
        }
        auto* dst = reinterpret_cast<std::int32_t*>(pin.data());
        for (const auto& r : rebuilds_) {
            if (r.seed_count == 0U) { continue; }
            std::ranges::copy_if(rows[r.work_index].generated_tokens, dst + r.seed_offset,
                                 in_vocab);
        }
        copy_bytes_async(dev.span().subspan(0, need), pin.span().subspan(0, need), exec);
        seed_dev = &dev;
    }

    for (const auto& r : rebuilds_) {
        const std::size_t row_off = static_cast<std::size_t>(r.table_row) * row_bytes;
        zero_device_bytes_kernel_async(st.token_counts_dev.span().subspan(row_off, row_bytes), exec);
        if (r.seed_count > 0U) {
            Tensor ids_t(seed_dev->span().subspan(r.seed_offset * sizeof(std::int32_t),
                                                  r.seed_count * sizeof(std::int32_t)),
                         DType::I32, {static_cast<std::int32_t>(r.seed_count)});
            Tensor row_t(st.token_counts_dev.span().subspan(row_off, row_bytes), DType::I32,
                         {static_cast<std::int32_t>(phys_vocab_size)});
            ops::increment_token_counts(ids_t, row_t, exec);
        }
    }
}

ops::LogprobOutputs Qwen4StepExecutor::make_batched_logprob_outputs(std::int32_t B, std::int32_t W,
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

void Qwen4StepExecutor::enqueue_batched_output_d2h(std::uint32_t flight_slot,
                                                   const BatchedStepBinding& b, MemorySpan staging,
                                                   const ExecutionView& exec) {
    if (!st.weights.owns_lm_head || b.is_zero_src || b.B_act <= 0) {
        slot_output_layout[flight_slot] = OutputStagingLayout{};
        return;
    }
    const std::int32_t rows         = b.is_adp ? b.B : b.B_act;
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

BatchedStepBinding Qwen4StepExecutor::pack_batched_step(const GpuStepContext& ctx,
                                                        const EnvelopeSyncInfo& si, bool is_spec) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);
    const std::int32_t max_w =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(st.config.draft_tokens + 1U));
    std::int32_t W =
        is_spec ? std::max<std::int32_t>(static_cast<std::int32_t>(cmd.verify_width), si.verify_w)
                : 1;
    // DFlash2 runs a single parallel block pass and masks per-row extents via valid_columns,
    // so snapping graphed verify width to max_w reuses the warmed graph without eager fallback
    // or extra width captures when adaptive draft_budget shrinks or requests approach max_tokens.
    if (is_spec && cmd.use_graph && st.config.enable_graph &&
        !(si.coupled && si.domain_any_ragged) &&
        st.config.speculative == model::SpeculativeKind::DFlash && W < max_w) {
        W = max_w;
    }
    const std::int32_t B_act = is_zero_src ? 0 : static_cast<std::int32_t>(cmd.work.size());
    std::int32_t B           = B_act;
    if (cmd.use_graph && st.config.enable_graph && cmd.graph_bucket_rows > 0U) {
        B = std::max(B, static_cast<std::int32_t>(cmd.graph_bucket_rows));
    }
    if (si.coupled && si.max_batch > 0) { B = std::max(B, si.max_batch); }
    if (B <= 0) { B = 1; }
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

    if (!is_zero_src) { prepare_penalty_rows(cmd.work, cmd.flight_slot, exec); }

    Tensor tcnt_full(st.token_counts_dev.span(), DType::I32,
                     {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs});

    Qwen4StageOptions sopts{};
    sopts.vision                = nullptr; // Batched decode uses mrope delta directly (or PD decode).
    sopts.token_counts          = tcnt_full;
    sopts.captures              = is_zero_src ? std::span<const model::SpecCaptureTarget>{}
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

    const bool use_graph = cmd.use_graph && st.config.enable_graph &&
                           !(si.coupled && (si.domain_any_ragged || si.max_tokens > T ||
                                            si.max_samp > B));
    const auto moe_regime = (si.coupled && si.domain_any_ragged) ? comm::MoeRegime::Prefill
                                                                 : comm::MoeRegime::Decode;

    BatchedStepBinding out{};
    out.is_zero_src         = is_zero_src;
    out.is_spec             = is_spec;
    out.any_pen             = any_pen;
    out.any_ms              = any_ms;
    out.any_lp              = any_lp;
    out.max_top_lp_k        = view.sampling_flags.max_top_logprobs;
    out.any_spec_grammar    = any_spec_grammar;
    out.split_head_decision = split_head_decision;
    out.use_graph           = use_graph;
    out.is_adp              = false;
    out.B_act               = B_act;
    out.B                   = B;
    out.B_slot              = B;
    out.W                   = W;
    out.H                   = H;
    out.T                   = T;
    out.collective_slot_tokens = si.coupled ? std::max(T, si.max_tokens) : T;
    out.moe_regime          = moe_regime;
    out.spath               = spath;
    out.view                = std::move(view);
    out.ctx_views =
        bind_qwen4_context(st.ctx_layout, arena_span(ctx.device_arena), ctx.aux_pool, local_cp_rank);
    out.ltok_t = Tensor(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    out.tcnt_t = (spath != common::SamplingPathKind::FastGreedy) ? tcnt_full : Tensor{};
    return out;
}

void Qwen4StepExecutor::run_decode_post_trunk_state(const EnvelopeSyncInfo& si,
                                                    const BatchedStepBinding& b,
                                                    const Tensor& tok_b, const Tensor& norm_b,
                                                    const Tensor& mtp_cond,
                                                    const Tensor& dflash_cap, WorkspaceArena& ws,
                                                    const ExecutionView& exec) {
    if (!st.weights.owns_lm_head || b.is_zero_src) { return; }
    if (b.ctx_views.sample_hidden.layers > 0U && norm_b.data != nullptr) {
        ops::scatter_state_field(norm_b, b.view.state(b.ctx_views), b.ctx_views.sample_hidden, 0,
                                 b.view.live_rows, exec);
    }
    if (st.mtp_exec != nullptr && mtp_cond.data != nullptr) {
        Qwen4StepView v_tok = b.view;
        v_tok.token_ids     = tok_b.view({1, b.B});
        MtpHistoryInput min{};
        min.conditioning = mtp_cond;
        min.slot_tokens  = si.coupled ? std::max(b.B, si.max_mtp_pairs) : b.B;
        st.mtp_exec->materialize_history_batched(v_tok, b.ctx_views, min, ws, exec);
    }
    if (st.dflash_exec != nullptr && dflash_cap.data != nullptr) {
        st.dflash_exec->materialize_prefix(dflash_cap, b.view.positions, b.view.live_rows,
                                           b.view.table_rows, 0, 1, b.view.state(b.ctx_views),
                                           nullptr, ws, exec);
    }
}

void Qwen4StepExecutor::run_decode_split_head(const EnvelopeSyncInfo& si,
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
        false,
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
                                           fast_g ? nullptr : b.view.sampling_configs, z_pos, z_live,
                                           Tensor{}, Tensor{}, fast_g, ops::kSamplePurposeDecode,
                                           z_out, Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);
            } else {
                st.vocab_exec->sample_step(z_norm, st.weights.output_head.weight,
                                           fast_g ? nullptr : b.view.sampling_configs,
                                           b.view.base_positions, b.view.live_rows, Tensor{},
                                           Tensor{}, fast_g, ops::kSamplePurposeDecode, z_out,
                                           Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);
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
            st.vocab_exec->sample_step(nh_pad, st.weights.output_head.weight,
                                       fast_g ? nullptr : b.view.sampling_configs, pos_pad, liv_pad,
                                       Tensor{}, Tensor{}, fast_g, ops::kSamplePurposeDecode,
                                       out_pad, Tensor{}, ws, exec,
                                       lp_pad.enabled() ? &lp_pad : nullptr);
            copy_bytes_async(out_b.memory_span(),
                             out_pad.const_memory_span().subspan(0, out_b.bytes()), exec);
        } else {
            st.vocab_exec->sample_step(norm_b, st.weights.output_head.weight,
                                       fast_g ? nullptr : b.view.sampling_configs,
                                       b.view.base_positions, b.view.live_rows, Tensor{}, Tensor{},
                                       fast_g, ops::kSamplePurposeDecode, out_b, Tensor{}, ws, exec,
                                       lp.enabled() ? &lp : nullptr);
        }
        Tensor ltok_mut = b.ltok_t;
        ops::commit_row_tokens(out_b, Tensor{}, b.view.table_rows, b.view.live_rows, ltok_mut,
                               b.tcnt_t, Tensor{}, Tensor{}, exec);
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(head_key, exec, head_fn);
    } else {
        head_fn();
    }
}

StepSubmitStatus Qwen4StepExecutor::finish_decode_after_body(const GpuStepContext& ctx,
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
    if (warmup_capture_extra_heads && b.use_graph && st.weights.owns_lm_head && !b.is_zero_src &&
        b.B_act > 0) {
        BatchedStepBinding extra = b;
        extra.tcnt_t             = Tensor(st.token_counts_dev.span(), DType::I32,
                                          {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                           max_active_seqs});
        extra.any_ms             = true;
        extra.any_lp             = false;
        extra.spath              = common::SamplingPathKind::CandidateMasked;
        run_decode_split_head(si, extra, ws, exec);
        extra.any_lp = true;
        extra.spath  = common::SamplingPathKind::CandidateLogprob;
        run_decode_split_head(si, extra, ws, exec);
    }
    slot_had_output[cmd.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

StepSubmitStatus Qwen4StepExecutor::execute_batched_step(const GpuStepContext& ctx,
                                                         const EnvelopeSyncInfo& si) {
    const auto& cmd        = ctx.command;
    const auto& exec       = ctx.compute_stream;
    auto& ws               = ctx.workspace;
    const auto& rid        = st.topo.rank(st.config.rank);
    const bool is_zero_src = (cmd.mode == model::StepMode::ZeroSource);

    const bool zero_src_pure_decode =
        is_zero_src && si.coupled && !si.domain_is_spec && !si.domain_any_ragged &&
        cmd.is_decode_step && si.max_batch > 0 && si.max_tokens == si.max_batch;
    if (is_zero_src && si.coupled && !si.domain_is_spec && !zero_src_pure_decode) {
        execute_zero_source_non_spec(ctx, si);
        return StepSubmitStatus::Completed;
    }

    const bool is_spec =
        (cmd.mode == model::StepMode::SpeculativeVerify) || (is_zero_src && si.domain_is_spec);
    const auto b = pack_batched_step(ctx, si, is_spec);

    const std::int32_t B = b.B;
    const std::int32_t H = b.H;
    const std::int32_t D = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
    const bool use_trunk_graph = b.use_graph && !st.offload_moe;
    const bool use_async_ple =
        (!b.is_zero_src && st.ple_driver != nullptr && st.ple_driver->requires_handoff());

    if (!is_spec) {
        Tensor pp_in_b  = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {D, B}) : Tensor{};
        Tensor pp_out_b = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {D, B}) : Tensor{};
        if (has_pp && !st.stage_rt->is_first_stage()) {
            st.stage_rt->recv_from_prev_stage(cmd.microbatch_id, pp_in_b, p_exec, exec);
        }

        Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
        Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
        Tensor mtp_c =
            (st.weights.owns_lm_head && st.mtp_exec != nullptr && g_mtp_cond.data != nullptr)
                ? Tensor(g_mtp_cond.memory_span(), DType::BF16, {D, B})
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
            bin.rope_positions       = b.view.rope_positions;
            bin.valid_columns        = b.view.live_rows;
            bin.table_rows           = b.view.table_rows;
            bin.main_kv              = b.ctx_views.main_kv;
            bin.main_qsa_index       = b.ctx_views.main_qsa_index;
            bin.state                = b.view.state(b.ctx_views);
            bin.external_hidden_in   = pp_in_b;
            bin.external_hidden_out  = pp_out_b;
            bin.mtp_conditioning_out = mtp_c;
            bin.dflash_features_out  = dfc_b;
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
                                               common::GraphPhaseKind::SplitBody, false, -1, true};
            auto z_fn = [&]() {
                auto sc  = ws.scope();
                auto bin = make_bin(use_trunk_graph);
                Tensor dummy{};
                st.text_exec->forward_batched(bin, dummy, ws, exec);
                if (st.weights.owns_lm_head && st.mtp_exec != nullptr && si.coupled &&
                    si.max_mtp_pairs > 0) {
                    st.mtp_exec->materialize_history_zero_source(si.max_mtp_pairs, ws, exec);
                }
            };
            if (use_trunk_graph) {
                (void)st.graph_suite.run_phase(z_key, exec, z_fn);
            } else {
                z_fn();
            }
            return finish_decode_after_body(ctx, si, b);
        }

        if (use_async_ple) {
            bool any_gpu_prev = false;
            std::vector<TokenId> host_toks(static_cast<std::size_t>(B), 0);
            std::vector<std::uint32_t> valid_cols(static_cast<std::size_t>(B), 0U);
            for (std::size_t i = 0; i < cmd.work.size(); ++i) {
                valid_cols[i] = 1U;
                if (cmd.work[i].use_gpu_prev_token) { any_gpu_prev = true; }
                if (!cmd.work[i].input_tokens.empty()) { host_toks[i] = cmd.work[i].input_tokens[0]; }
            }
            if (any_gpu_prev) {
                ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                         b.view.use_gpu_prev, tok_b, exec);
            }
            auto tails = build_batched_ple_tails(cmd.work, B);
            bool begun = false;
            const ExecutionView inline_stream =
                st.ple_driver->is_host_ram() ? exec : ExecutionView{};
            if (any_gpu_prev) {
                begun = st.ple_driver->begin_batched(cmd.flight_slot, static_cast<std::uint32_t>(B),
                                                     1U, tails, {}, true, valid_cols,
                                                     inline_stream);
                if (begun) { st.ple_driver->append_device_tokens(cmd.flight_slot, tok_b, 1U, exec); }
            } else {
                begun = st.ple_driver->begin_batched(cmd.flight_slot, static_cast<std::uint32_t>(B),
                                                     1U, tails, host_toks, false, valid_cols,
                                                     inline_stream);
            }
            if (!begun) {
                if (!any_gpu_prev) {
                    ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                             b.view.use_gpu_prev, tok_b, exec);
                }
                PendingPleState st_wait{};
                st_wait.phase                = PendingPlePhase::WaitingSlotDecode;
                st_wait.step_id              = cmd.step_id;
                st_wait.si                   = si;
                st_wait.ple_tails            = std::move(tails);
                st_wait.ple_flat_ids         = std::move(host_toks);
                st_wait.ple_valid_cols       = std::move(valid_cols);
                st_wait.ple_any_gpu_prev     = any_gpu_prev;
                st_wait.binding              = b;
                pending_ple[cmd.flight_slot] = std::move(st_wait);
                return StepSubmitStatus::InProgress;
            }

            // Host RAM PLE small-batch W==1 fast path: H2D is already queued on compute/Transfer
            // stream, so capture Prefix + wait_external(ready) + Suffix + record_external(consumed)
            // (+ FastGreedy/CandidateMasked LM head & commit when eligible) in ONE unified CUDA
            // Graph to eliminate Layer 0->1 and Trunk->Head WDDM graph-launch bubbles.
            if (!any_gpu_prev && st.ple_driver->is_host_ram()) {
                if (auto ple_v = st.ple_driver->try_consume(cmd.flight_slot); ple_v.has_value()) {
                    auto cont = bind_ple_continuation(B);
                    const bool fuse_head =
                        use_trunk_graph && !has_pp && st.weights.owns_lm_head &&
                        !b.split_head_decision && !b.any_lp &&
                        (b.spath == common::SamplingPathKind::FastGreedy ||
                         b.spath == common::SamplingPathKind::CandidateMasked) &&
                        !si.coupled && b.B_act > 0 && !warmup_capture_extra_heads;
                    const bool fast_g = (b.spath == common::SamplingPathKind::FastGreedy);
                    const common::DecodeGraphKey uni_key{
                        static_cast<std::uint32_t>(B),
                        1U,
                        fuse_head ? b.spath : common::SamplingPathKind::FastGreedy,
                        common::GraphPhaseKind::SplitBody,
                        false,
                        (fuse_head ? -4 : -2) - static_cast<std::int32_t>(ple_v->upload_slot),
                        false,
                    };
                    auto uni_fn = [&]() {
                        auto sc = ws.scope();
                        ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                                 b.view.use_gpu_prev, tok_b, exec);
                        auto bin = make_bin(use_trunk_graph);
                        st.text_exec->forward_batched_prefix(bin, cont, ws, exec);
                        if (ple_v->ready_event != nullptr) {
                            if (use_trunk_graph) {
                                ple_v->ready_event->wait_external(exec);
                            } else {
                                ple_v->ready_event->wait(exec);
                            }
                        }
                        st.text_exec->forward_batched_suffix(bin, cont, ple_v->embedding, norm_b,
                                                             ws, exec);
                        if (use_trunk_graph) { ple_v->consumed_event->record_external(exec); }
                        run_decode_post_trunk_state(si, b, tok_b, norm_b, mtp_c, dfc_b, ws, exec);
                        if (fuse_head) {
                            Tensor out_b(g_out_tokens.memory_span(), DType::I32, {B});
                            st.vocab_exec->sample_step(norm_b, st.weights.output_head.weight,
                                                       fast_g ? nullptr : b.view.sampling_configs,
                                                       b.view.base_positions, b.view.live_rows,
                                                       Tensor{}, Tensor{}, fast_g,
                                                       ops::kSamplePurposeDecode, out_b, Tensor{},
                                                       ws, exec, nullptr);
                            Tensor ltok_mut = b.ltok_t;
                            ops::commit_row_tokens(out_b, Tensor{}, b.view.table_rows,
                                                   b.view.live_rows, ltok_mut, b.tcnt_t, Tensor{},
                                                   Tensor{}, exec);
                        }
                    };
                    if (use_trunk_graph) {
                        (void)st.graph_suite.run_phase(uni_key, exec, uni_fn);
                        if (warmup_capture_extra_heads && !has_pp && st.weights.owns_lm_head &&
                            !b.split_head_decision && !b.any_lp && !si.coupled && b.B_act > 0) {
                            auto cap_fused = [&](common::SamplingPathKind sp, bool fg,
                                                 const Tensor& tcnt_arg) {
                                const common::DecodeGraphKey fkey{
                                    static_cast<std::uint32_t>(B),
                                    1U,
                                    sp,
                                    common::GraphPhaseKind::SplitBody,
                                    false,
                                    -4 - static_cast<std::int32_t>(ple_v->upload_slot),
                                    false,
                                };
                                (void)st.graph_suite.run_phase(fkey, exec, [&]() {
                                    auto sc = ws.scope();
                                    ops::resolve_prev_tokens(b.view.anchors, b.ltok_t,
                                                             b.view.table_rows, b.view.use_gpu_prev,
                                                             tok_b, exec);
                                    auto bin = make_bin(true);
                                    st.text_exec->forward_batched_prefix(bin, cont, ws, exec);
                                    if (ple_v->ready_event != nullptr) {
                                        ple_v->ready_event->wait_external(exec);
                                    }
                                    st.text_exec->forward_batched_suffix(bin, cont,
                                                                         ple_v->embedding, norm_b,
                                                                         ws, exec);
                                    ple_v->consumed_event->record_external(exec);
                                    run_decode_post_trunk_state(si, b, tok_b, norm_b, mtp_c, dfc_b,
                                                                ws, exec);
                                    Tensor out_b(g_out_tokens.memory_span(), DType::I32, {B});
                                    st.vocab_exec->sample_step(
                                        norm_b, st.weights.output_head.weight,
                                        fg ? nullptr : b.view.sampling_configs,
                                        b.view.base_positions, b.view.live_rows, Tensor{}, Tensor{},
                                        fg, ops::kSamplePurposeDecode, out_b, Tensor{}, ws, exec,
                                        nullptr);
                                    Tensor ltok_mut = b.ltok_t;
                                    ops::commit_row_tokens(out_b, Tensor{}, b.view.table_rows,
                                                           b.view.live_rows, ltok_mut, tcnt_arg,
                                                           Tensor{}, Tensor{}, exec);
                                });
                            };
                            cap_fused(common::SamplingPathKind::FastGreedy, true, Tensor{});
                            Tensor tcnt_warm(st.token_counts_dev.span(), DType::I32,
                                             {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                                              max_active_seqs});
                            cap_fused(common::SamplingPathKind::CandidateMasked, false, tcnt_warm);
                        }
                        st.ple_driver->mark_consumed_external(cmd.flight_slot);
                    } else {
                        uni_fn();
                        st.ple_driver->mark_consumed(cmd.flight_slot, exec);
                    }
                    if (fuse_head) {
                        slot_had_output[cmd.flight_slot] = true;
                        enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
                        return StepSubmitStatus::Completed;
                    }
                    if (has_pp && !st.stage_rt->is_last_stage()) {
                        st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_b, exec, p_exec);
                    }
                    return finish_decode_after_body(ctx, si, b);
                }
            }

            if (!any_gpu_prev) {
                ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                         b.view.use_gpu_prev, tok_b, exec);
            }
            auto cont = bind_ple_continuation(B);
            const common::DecodeGraphKey pre_key{
                static_cast<std::uint32_t>(B), 1U, common::SamplingPathKind::FastGreedy,
                common::GraphPhaseKind::SplitBody, false, 0, false};
            auto pre_fn = [&]() {
                auto sc  = ws.scope();
                auto bin = make_bin(use_trunk_graph);
                st.text_exec->forward_batched_prefix(bin, cont, ws, exec);
            };
            if (use_trunk_graph) {
                (void)st.graph_suite.run_phase(pre_key, exec, pre_fn);
            } else {
                pre_fn();
            }

            PendingPleState st_suf{};
            st_suf.phase                 = PendingPlePhase::DecodeSuffix;
            st_suf.step_id               = cmd.step_id;
            st_suf.si                    = si;
            st_suf.binding               = b;
            st_suf.cont                  = cont;
            pending_ple[cmd.flight_slot] = std::move(st_suf);
            return StepSubmitStatus::InProgress;
        }

        const common::DecodeGraphKey body_key{
            static_cast<std::uint32_t>(B), 1U, common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SplitBody, false, -1, false};
        auto body_fn = [&]() {
            auto sc = ws.scope();
            ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                     b.view.use_gpu_prev, tok_b, exec);
            auto bin = make_bin(use_trunk_graph);
            st.text_exec->forward_batched(bin, norm_b, ws, exec);
            run_decode_post_trunk_state(si, b, tok_b, norm_b, mtp_c, dfc_b, ws, exec);
        };
        if (use_trunk_graph) {
            (void)st.graph_suite.run_phase(body_key, exec, body_fn);
        } else {
            body_fn();
        }
        if (has_pp && !st.stage_rt->is_last_stage()) {
            st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_b, exec, p_exec);
        }
        return finish_decode_after_body(ctx, si, b);
    }

    // 4-Stage Speculative Verify (MTP or Causal DFlash2)
    run_spec_proposal_stage(cmd, b, ws, exec);

    const std::int32_t readback_rows = b.is_adp ? b.B : b.B_act;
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

    if (use_async_ple) {
        bool any_gpu_prev = false;
        std::vector<TokenId> host_anchors(static_cast<std::size_t>(B), 0);
        std::vector<std::uint32_t> valid_cols(static_cast<std::size_t>(B), 0U);
        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
            const std::uint32_t k_bud =
                std::min<std::uint32_t>(cmd.work[i].draft_budget, static_cast<std::uint32_t>(b.W - 1));
            valid_cols[i] = 1U + k_bud;
            if (cmd.work[i].use_gpu_prev_token) { any_gpu_prev = true; }
            if (!cmd.work[i].input_tokens.empty()) { host_anchors[i] = cmd.work[i].input_tokens[0]; }
        }
        if (any_gpu_prev) { run_spec_prepare_inputs(b, exec); }
        auto tails = build_batched_ple_tails(cmd.work, B);
        const ExecutionView ple_inline_exec =
            st.ple_driver->is_host_ram() ? exec : ExecutionView{};
        const bool begun =
            any_gpu_prev
                ? st.ple_driver->begin_batched(cmd.flight_slot, static_cast<std::uint32_t>(B),
                                               static_cast<std::uint32_t>(b.W), tails, {}, true,
                                               valid_cols, ple_inline_exec)
                : st.ple_driver->begin_batched(cmd.flight_slot, static_cast<std::uint32_t>(B),
                                               static_cast<std::uint32_t>(b.W), tails, host_anchors,
                                               true, valid_cols, ple_inline_exec);
        if (!begun) {
            PendingPleState st_wait{};
            st_wait.phase                = PendingPlePhase::WaitingSlotSpec;
            st_wait.step_id              = cmd.step_id;
            st_wait.si                   = si;
            st_wait.ple_tails            = std::move(tails);
            st_wait.ple_flat_ids         = std::move(host_anchors);
            st_wait.ple_valid_cols       = std::move(valid_cols);
            st_wait.ple_any_gpu_prev     = any_gpu_prev;
            st_wait.binding              = b;
            pending_ple[cmd.flight_slot] = std::move(st_wait);
            return StepSubmitStatus::InProgress;
        }
        if (any_gpu_prev) {
            Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {b.W, B});
            st.ple_driver->append_device_tokens(cmd.flight_slot, v_ids,
                                                static_cast<std::uint32_t>(b.W), exec);
        } else {
            Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {b.W - 1, B});
            st.ple_driver->append_device_tokens(cmd.flight_slot, drafts_kb,
                                                static_cast<std::uint32_t>(b.W - 1), exec);
        }

        auto cont = bind_ple_continuation(b.T);
        run_spec_target_prefix(cmd, b, cont, ws, exec);
        PendingPleState st_suf{};
        st_suf.phase                 = PendingPlePhase::SpecTargetSuffix;
        st_suf.step_id               = cmd.step_id;
        st_suf.si                    = si;
        st_suf.binding               = b;
        st_suf.cont                  = cont;
        pending_ple[cmd.flight_slot] = std::move(st_suf);
        return StepSubmitStatus::InProgress;
    }

    run_spec_target_unified(cmd, b, ws, exec);
    return finish_spec_after_target(ctx, si, b);
}

StepSubmitStatus Qwen4StepExecutor::execute_step(const GpuStepContext& ctx) {
    const auto si = analyze_envelope(ctx);
    return is_ragged_step(ctx.command) ? execute_ragged(ctx, si) : execute_batched_step(ctx, si);
}

StepSubmitStatus Qwen4StepExecutor::poll_step_progress(const GpuStepContext& ctx) {
    if (st.ple_driver) { st.ple_driver->progress(); }
    if (ctx.flight_slot >= pending_ple.size()) { return StepSubmitStatus::Completed; }
    auto& pp = pending_ple[ctx.flight_slot];
    if (pp.phase == PendingPlePhase::None || pp.step_id != ctx.command.step_id) {
        return StepSubmitStatus::Completed;
    }
    if (!st.ple_driver) {
        pp.phase = PendingPlePhase::None;
        return StepSubmitStatus::Completed;
    }

    if (pp.phase == PendingPlePhase::WaitingSlotRagged) {
        if (!st.ple_driver->begin_ragged(ctx.flight_slot, static_cast<std::uint32_t>(pp.ragged_n),
                                         pp.ple_seg_offsets, pp.ple_tails, pp.ple_flat_ids)) {
            return StepSubmitStatus::InProgress;
        }
        const auto& cmd      = ctx.command;
        const auto& exec     = ctx.compute_stream;
        auto& ws             = ctx.workspace;
        const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
        auto cont            = bind_ple_continuation(pp.ragged_n);
        RaggedTextStepInput rin{};
        rin.token_ids      = pp.ragged_view.token_ids;
        rin.positions      = pp.ragged_view.rope_positions;
        rin.batch          = pp.ragged_view.ragged();
        rin.main_kv        = pp.ragged_ctx.main_kv;
        rin.main_qsa_index = pp.ragged_ctx.main_qsa_index;
        rin.state          = pp.ragged_view.state(pp.ragged_ctx);
        if (pp.ragged_has_vis_main && pp.ragged_vis_main_cols > 0) {
            rin.vision_features =
                Tensor(ple_vis_main_dev.span(), DType::BF16, {H, pp.ragged_vis_main_cols});
            rin.vision_dst_cols =
                Tensor(ple_vis_main_cols_dev.span(), DType::I32, {pp.ragged_vis_main_cols});
        }
        if (pp.ragged_has_dflash_cap && ple_dflash_cap_dev.size() > 0U) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            rin.dflash_features_out =
                Tensor(ple_dflash_cap_dev.span(), DType::BF16, {nt * H, pp.ragged_n});
        }
        rin.microbatch_id = cmd.microbatch_id;
        rin.slot_tokens   = pp.ragged_slot_tokens;
        st.text_exec->forward_ragged_prefix(rin, cont, ws, exec);
        pp.cont  = cont;
        pp.phase = PendingPlePhase::RaggedSuffix;
        return StepSubmitStatus::InProgress;
    }

    if (pp.phase == PendingPlePhase::WaitingSlotDecode) {
        const auto& b    = pp.binding;
        const auto& cmd  = ctx.command;
        const auto& exec = ctx.compute_stream;
        auto& ws         = ctx.workspace;
        Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {b.B});
        bool begun = false;
        const ExecutionView inline_stream =
            st.ple_driver->is_host_ram() ? exec : ExecutionView{};
        if (pp.ple_any_gpu_prev) {
            begun = st.ple_driver->begin_batched(ctx.flight_slot, static_cast<std::uint32_t>(b.B),
                                                 1U, pp.ple_tails, {}, true, pp.ple_valid_cols,
                                                 inline_stream);
            if (begun) { st.ple_driver->append_device_tokens(ctx.flight_slot, tok_b, 1U, exec); }
        } else {
            begun = st.ple_driver->begin_batched(ctx.flight_slot, static_cast<std::uint32_t>(b.B),
                                                 1U, pp.ple_tails, pp.ple_flat_ids, false,
                                                 pp.ple_valid_cols, inline_stream);
        }
        if (!begun) { return StepSubmitStatus::InProgress; }
        const std::int32_t D        = static_cast<std::int32_t>(st.model_cfg.text.residual_width());
        const auto& rid             = st.topo.rank(st.config.rank);
        const bool has_pp           = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
        const bool use_trunk_graph  = b.use_graph && !st.offload_moe;
        Tensor pp_in_b              = has_pp ? Tensor(g_pp_in.memory_span(), DType::BF16, {D, b.B}) : Tensor{};
        Tensor dfc_b{};
        if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            dfc_b = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * b.H, b.B});
        }
        auto cont = bind_ple_continuation(b.B);
        const common::DecodeGraphKey pre_key{
            static_cast<std::uint32_t>(b.B), 1U, common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SplitBody, false, 0, false};
        auto pre_fn = [&]() {
            auto sc = ws.scope();
            BatchedTextStepInput bin{};
            bin.token_ids           = tok_b.view({1, b.B});
            bin.positions           = b.view.positions;
            bin.rope_positions      = b.view.rope_positions;
            bin.valid_columns       = b.view.live_rows;
            bin.table_rows          = b.view.table_rows;
            bin.main_kv             = b.ctx_views.main_kv;
            bin.main_qsa_index      = b.ctx_views.main_qsa_index;
            bin.state               = b.view.state(b.ctx_views);
            bin.external_hidden_in  = pp_in_b;
            bin.dflash_features_out = dfc_b;
            bin.microbatch_id       = cmd.microbatch_id;
            bin.slot_tokens         = pp.si.coupled ? std::max(b.B, pp.si.max_tokens) : b.B;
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
        pp.cont  = cont;
        pp.phase = PendingPlePhase::DecodeSuffix;
        return StepSubmitStatus::InProgress;
    }

    if (pp.phase == PendingPlePhase::WaitingSlotSpec) {
        const auto& b    = pp.binding;
        const ExecutionView ple_inline_exec =
            st.ple_driver->is_host_ram() ? ctx.compute_stream : ExecutionView{};
        const bool begun = pp.ple_any_gpu_prev
                               ? st.ple_driver->begin_batched(
                                     ctx.flight_slot, static_cast<std::uint32_t>(b.B),
                                     static_cast<std::uint32_t>(b.W), pp.ple_tails, {}, true,
                                     pp.ple_valid_cols, ple_inline_exec)
                               : st.ple_driver->begin_batched(
                                     ctx.flight_slot, static_cast<std::uint32_t>(b.B),
                                     static_cast<std::uint32_t>(b.W), pp.ple_tails,
                                     pp.ple_flat_ids, true, pp.ple_valid_cols, ple_inline_exec);
        if (!begun) { return StepSubmitStatus::InProgress; }
        const auto& exec = ctx.compute_stream;
        if (pp.ple_any_gpu_prev) {
            Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {b.W, b.B});
            st.ple_driver->append_device_tokens(ctx.flight_slot, v_ids,
                                                static_cast<std::uint32_t>(b.W), exec);
        } else {
            Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {b.W - 1, b.B});
            st.ple_driver->append_device_tokens(ctx.flight_slot, drafts_kb,
                                                static_cast<std::uint32_t>(b.W - 1), exec);
        }
        auto cont = bind_ple_continuation(b.T);
        run_spec_target_prefix(ctx.command, b, cont, ctx.workspace, exec);
        pp.cont  = cont;
        pp.phase = PendingPlePhase::SpecTargetSuffix;
        return StepSubmitStatus::InProgress;
    }

    auto ple_v = st.ple_driver->try_consume(ctx.flight_slot);
    if (!ple_v.has_value()) { return StepSubmitStatus::InProgress; }

    PendingPleState state = std::move(pp);
    pp.phase              = PendingPlePhase::None;

    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    const auto& rid  = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t D = static_cast<std::int32_t>(st.model_cfg.text.residual_width());

    if (state.phase == PendingPlePhase::RaggedSuffix) {
        if (ple_v->ready_event != nullptr) { ple_v->ready_event->wait(exec); }
        // Demand DMA is already ordered before the suffix. Start the next lookup on
        // the worker even for short Host windows, including after slot backpressure.
        for (const auto& row : cmd.work) {
            if (row.ple_lookahead.token_count && row.seq_id % rid.adp.size == rid.adp.rank) {
                st.ple_driver->prefetch(ctx.flight_slot, row.ple_lookahead);
                break;
            }
        }
        const std::int32_t N = state.ragged_n;
        Tensor norm_h        = st.weights.owns_lm_head ? ws.alloc_tensor(DType::BF16, {H, N}) : Tensor{};
        Tensor mtp_cond      = (st.weights.owns_lm_head && st.mtp_exec != nullptr)
                                   ? ws.alloc_tensor(DType::BF16, {D, N})
                                   : Tensor{};
        Tensor dflash_cap{};
        if (state.ragged_has_dflash_cap && ple_dflash_cap_dev.size() > 0U) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            dflash_cap = Tensor(ple_dflash_cap_dev.span(), DType::BF16, {nt * H, N});
        }
        RaggedTextStepInput rin{};
        rin.token_ids            = state.ragged_view.token_ids;
        rin.positions            = state.ragged_view.rope_positions;
        rin.batch                = state.ragged_view.ragged();
        rin.main_kv              = state.ragged_ctx.main_kv;
        rin.main_qsa_index       = state.ragged_ctx.main_qsa_index;
        rin.state                = state.ragged_view.state(state.ragged_ctx);
        rin.mtp_conditioning_out = mtp_cond;
        rin.dflash_features_out  = dflash_cap;
        rin.microbatch_id        = cmd.microbatch_id;
        rin.slot_tokens          = state.ragged_slot_tokens;
        st.text_exec->forward_ragged_suffix(rin, state.cont, ple_v->embedding, norm_h, ws, exec);
        st.ple_driver->mark_consumed(ctx.flight_slot, exec);

        VisionEmbeddings vh{};
        const VisionEmbeddings* vh_ptr = nullptr;
        if (state.ragged_has_vis_history && state.ragged_vis_hist_cols > 0) {
            vh.features =
                Tensor(ple_vis_hist_dev.span(), DType::BF16, {H, state.ragged_vis_hist_cols});
            vh.columns =
                Tensor(ple_vis_cols_dev.span(), DType::I32, {state.ragged_vis_hist_cols});
            vh_ptr = &vh;
        }
        return finish_ragged_after_trunk(ctx, state.si, state.ragged_view, state.ragged_ctx, norm_h,
                                         mtp_cond, dflash_cap, vh_ptr);
    }

    if (state.phase == PendingPlePhase::DecodeSuffix) {
        const auto& b           = state.binding;
        const std::int32_t B    = b.B;
        const bool has_pp       = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
        const ExecutionView& p_exec =
            st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
        const bool use_trunk_graph = b.use_graph && !st.offload_moe;
        if (!use_trunk_graph && ple_v->ready_event != nullptr) { ple_v->ready_event->wait(exec); }

        Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
        Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
        Tensor pp_out_b = has_pp ? Tensor(g_pp_out.memory_span(), DType::BF16, {D, B}) : Tensor{};
        Tensor mtp_c =
            (st.weights.owns_lm_head && st.mtp_exec != nullptr && g_mtp_cond.data != nullptr)
                ? Tensor(g_mtp_cond.memory_span(), DType::BF16, {D, B})
                : Tensor{};
        Tensor dfc_b{};
        if (st.weights.owns_lm_head && st.dflash_exec != nullptr && g_dflash_cap.data != nullptr) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            dfc_b = Tensor(g_dflash_cap.memory_span(), DType::BF16, {nt * H, B});
        }

        const common::DecodeGraphKey suf_key{
            static_cast<std::uint32_t>(B),
            1U,
            common::SamplingPathKind::FastGreedy,
            common::GraphPhaseKind::SplitBody,
            false,
            static_cast<std::int32_t>(1U + ple_v->upload_slot),
            false,
        };
        auto suf_fn = [&]() {
            auto sc = ws.scope();
            if (use_trunk_graph && ple_v->ready_event != nullptr) {
                ple_v->ready_event->wait_external(exec);
            }
            BatchedTextStepInput bin{};
            bin.token_ids            = tok_b.view({1, B});
            bin.positions            = b.view.positions;
            bin.rope_positions       = b.view.rope_positions;
            bin.valid_columns        = b.view.live_rows;
            bin.table_rows           = b.view.table_rows;
            bin.main_kv              = b.ctx_views.main_kv;
            bin.main_qsa_index       = b.ctx_views.main_qsa_index;
            bin.state                = b.view.state(b.ctx_views);
            bin.external_hidden_out  = pp_out_b;
            bin.mtp_conditioning_out = mtp_c;
            bin.dflash_features_out  = dfc_b;
            bin.microbatch_id        = cmd.microbatch_id;
            bin.slot_tokens          = state.si.coupled ? std::max(B, state.si.max_tokens) : B;
            bin.moe_regime           = b.moe_regime;
            bin.graph_capture_mode   = use_trunk_graph;
            bin.zero_source          = false;
            st.text_exec->forward_batched_suffix(bin, state.cont, ple_v->embedding, norm_b, ws, exec);
            if (use_trunk_graph) { ple_v->consumed_event->record_external(exec); }
            run_decode_post_trunk_state(state.si, b, tok_b, norm_b, mtp_c, dfc_b, ws, exec);
        };
        if (use_trunk_graph) {
            (void)st.graph_suite.run_phase(suf_key, exec, suf_fn);
            st.ple_driver->mark_consumed_external(ctx.flight_slot);
        } else {
            suf_fn();
            st.ple_driver->mark_consumed(ctx.flight_slot, exec);
        }

        if (has_pp && !st.stage_rt->is_last_stage()) {
            st.stage_rt->send_to_next_stage(cmd.microbatch_id, pp_out_b, exec, p_exec);
        }
        return finish_decode_after_body(ctx, state.si, b);
    }

    if (state.phase == PendingPlePhase::SpecTargetSuffix) {
        const bool use_trunk_graph = state.binding.use_graph && !st.offload_moe;
        if (!use_trunk_graph && ple_v->ready_event != nullptr) { ple_v->ready_event->wait(exec); }
        run_spec_target_suffix(cmd, state.binding, state.cont, *ple_v, ws, exec);
        if (use_trunk_graph) {
            st.ple_driver->mark_consumed_external(ctx.flight_slot);
        } else {
            st.ple_driver->mark_consumed(ctx.flight_slot, exec);
        }
        return finish_spec_after_target(ctx, state.si, state.binding);
    }

    return StepSubmitStatus::Completed;
}

void Qwen4StepExecutor::on_cancel_step(std::uint32_t flight_slot) noexcept {
    if (flight_slot < pending_ple.size()) { pending_ple[flight_slot].phase = PendingPlePhase::None; }
    if (flight_slot < pending_decisions.size()) { pending_decisions[flight_slot].active = false; }
    if (st.ple_driver) { st.ple_driver->cancel(flight_slot); }
}

bool Qwen4StepExecutor::is_step_retired(std::uint32_t flight_slot) const noexcept {
    if (!st.ple_driver) { return true; }
    return st.ple_driver->is_retired(flight_slot);
}

std::optional<model::DecisionNeeded>
Qwen4StepExecutor::poll_decision(const model::StepCommand& command, std::uint64_t /*now_ns*/) {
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
    const auto* drafts_h =
        reinterpret_cast<const std::int32_t*>(slot_draft_readback_pinned[command.flight_slot].data());

    dn.requests.reserve(command.work.size());
    for (std::size_t i = 0; i < command.work.size(); ++i) {
        const auto& w = command.work[i];
        if (!w.has_grammar_mask) { continue; }
        model::SequenceDecisionRequest req{};
        req.request_id = w.request_id;
        req.seq_id     = w.seq_id;
        if (pd.stage == model::DecisionStage::DraftProposal && K > 0) {
            const std::int32_t slot_b =
                b.is_adp ? b.adp_plan.work_to_slot[i] : static_cast<std::int32_t>(i);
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

StepSubmitStatus Qwen4StepExecutor::on_decision_batch(const GpuDecisionContext& ctx) {
    if (ctx.flight_slot >= pending_decisions.size()) { return StepSubmitStatus::Completed; }
    auto& slot_pd = pending_decisions[ctx.flight_slot];
    if (!slot_pd.active || slot_pd.step_id != ctx.batch.step_id) {
        return StepSubmitStatus::Completed;
    }
    PendingDecisionState pd = std::move(slot_pd);
    slot_pd.active          = false;

    if (ctx.batch.abort_discard) {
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
        run_spec_decision_stage(b, ws, exec, false);
    }
    slot_had_output[ctx.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(ctx.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

std::vector<model::SequenceStepOutput>
Qwen4StepExecutor::decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) {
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
            const auto& w           = cmd.work[i];
            const std::int32_t rcnt = lcnts[i];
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

void Qwen4StepExecutor::on_release_vision_keys(std::span<const Hash128> keys) {
    if (!st.vision_output_pool.has_value()) { return; }
    for (const Hash128 key : keys) { st.vision_output_pool->release_pin(key); }
}

void Qwen4StepExecutor::on_release_sequence(std::uint32_t /*replica_id*/,
                                            context::SequenceId /*seq_id*/) {}

} // namespace ninfer::models::qwen4
