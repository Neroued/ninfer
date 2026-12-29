#include "deepseek_v41/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/residual/engram.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

std::vector<TokenId> build_batched_ngram_history(std::span<const model::SequenceStepWork> rows,
                                                 std::int32_t B, std::uint32_t hist_tokens) {
    std::vector<TokenId> h(static_cast<std::size_t>(B) * hist_tokens, -1);
    for (std::size_t i = 0U; i < rows.size() && i < static_cast<std::size_t>(B); ++i) {
        const auto& src = rows[i].ngram_history_ids;
        for (std::uint32_t k = 0U; k < hist_tokens && k < src.size(); ++k) {
            h[i * hist_tokens + k] = src[k];
        }
    }
    return h;
}

} // namespace

std::size_t DeepSeekV41StepExecutor::required_graph_scratch_bytes(
    const DeepSeekV41Config& cfg, std::int32_t max_graph_b, std::int32_t max_w, bool enable_dspark,
    bool enable_pp) {
    const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t S = static_cast<std::int32_t>(cfg.text.mhc.streams);
    const std::int32_t T = max_graph_b * max_w;
    SizingArena a;
    (void)a.alloc_tensor(DType::I32, {max_graph_b});
    (void)a.alloc_tensor(DType::BF16, {H, T});
    (void)a.alloc_tensor(DType::I32, {max_graph_b});
    (void)a.alloc_tensor(DType::FP32, {max_w, max_graph_b});
    (void)a.alloc_tensor(DType::I32, {kMaxTopLogprobs, max_w, max_graph_b});
    (void)a.alloc_tensor(DType::FP32, {kMaxTopLogprobs, max_w, max_graph_b});
    if (enable_pp) {
        (void)a.alloc_tensor(DType::BF16, {H, S, T});
        (void)a.alloc_tensor(DType::FP32, {S, T});
        (void)a.alloc_tensor(DType::BF16, {H, S, T});
        (void)a.alloc_tensor(DType::FP32, {S, T});
    }
    if (max_w > 1) {
        const std::int32_t K = static_cast<std::int32_t>(
            std::max<std::uint32_t>(static_cast<std::uint32_t>(max_w - 1), cfg.dspark.block_size));
        (void)a.alloc_tensor(DType::I32, {K, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {ops::kMarkovProposalCandidates, K, max_graph_b});
        (void)a.alloc_tensor(DType::FP32, {ops::kMarkovProposalCandidates, K, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_graph_b});
        (void)a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (enable_dspark && !cfg.dspark.target_layer_ids.empty()) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dspark.target_layer_ids.size());
        (void)a.alloc_tensor(DType::BF16, {nt * H, T});
    }
    return align_up(std::max<std::size_t>(256U, a.peak_bytes()), 256U);
}

DeepSeekV41StepExecutor::DeepSeekV41StepExecutor(DeepSeekV41InstanceState& state)
    : st(state),
      local_cp_rank(state.topo.rank(state.config.rank).kv_cp.rank),
      local_cp_size(state.topo.rank(state.config.rank).kv_cp.size),
      max_active_seqs(state.max_active_seqs),
      pp_ctrl_ev_a(state.dev_ctx),
      pp_ctrl_ev_b(state.dev_ctx),
      slot_had_output(state.max_flight_slots, false),
      slot_output_layout(state.max_flight_slots),
      pending_decisions(state.max_flight_slots),
      pending_engram(state.max_flight_slots) {
    vtp_replicas = st.vtp_peers.distinct_dp_ranks.size();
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
    for (std::uint32_t i = 0U; i < st.max_flight_slots; ++i) {
        slot_draft_readback_pinned.emplace_back(draft_readback_bytes);
        slot_ragged_samp_pinned.emplace_back(ragged_samp_bytes);
        proposal_ready_events.emplace_back(st.dev_ctx);
    }

    // Bind fixed-address Engram staged views onto state-owned Zone-2 buffers (already accounted
    // before Zone 3 planning, F-15).
    if (st.engram_staged_dev.size() > 0U) {
        const std::int32_t cols =
            static_cast<std::int32_t>(st.model_cfg.text.engram.num_hash_cols());
        const std::int32_t rb            = static_cast<std::int32_t>(ops::kEngramMxfp8RowBytes);
        const std::size_t per_layer_bytes = st.engram_staged_dev.size() / 2U;
        for (std::size_t s = 0U; s < 2U; ++s) {
            g_engram_staged[s] = Tensor(
                st.engram_staged_dev.span().subspan(s * per_layer_bytes, per_layer_bytes),
                DType::U8, {rb, cols, st.max_step_tokens});
        }
    }

    bind_graph_scratch();
}

void DeepSeekV41StepExecutor::bind_graph_scratch() {
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t S = static_cast<std::int32_t>(st.model_cfg.text.mhc.streams);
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
    if (enable_pp) {
        g_pp_res_in  = a.alloc_tensor(DType::BF16, {H, S, T});
        g_pp_pre_in  = a.alloc_tensor(DType::FP32, {S, T});
        g_pp_res_out = a.alloc_tensor(DType::BF16, {H, S, T});
        g_pp_pre_out = a.alloc_tensor(DType::FP32, {S, T});
    }
    if (max_w > 1) {
        const std::int32_t K = static_cast<std::int32_t>(std::max<std::uint32_t>(
            static_cast<std::uint32_t>(max_w - 1), st.model_cfg.dspark.block_size));
        g_drafts          = a.alloc_tensor(DType::I32, {K, max_graph_b});
        g_proposal_ids =
            a.alloc_tensor(DType::I32, {ops::kMarkovProposalCandidates, K, max_graph_b});
        g_proposal_probs =
            a.alloc_tensor(DType::FP32, {ops::kMarkovProposalCandidates, K, max_graph_b});
        g_verify_ids      = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_pos      = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_licensed_tokens = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_licensed_counts = a.alloc_tensor(DType::I32, {max_graph_b});
        g_commit_col      = a.alloc_tensor(DType::I32, {max_graph_b});
        g_accept_cnt      = a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (st.dspark_exec != nullptr && !st.model_cfg.dspark.target_layer_ids.empty()) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());
        g_dspark_cap = a.alloc_tensor(DType::BF16, {nt * H, T});
    }
}

ResidualContinuation DeepSeekV41StepExecutor::bind_engram_continuation(std::int32_t tokens) const {
    WorkspaceArena a(st.engram_cont_dev.span());
    return ResidualContinuation::allocate(a, static_cast<std::int32_t>(st.model_cfg.text.hidden_size),
                                          static_cast<std::int32_t>(st.model_cfg.text.mhc.streams),
                                          tokens);
}

Tensor DeepSeekV41StepExecutor::stage_engram_layer(std::size_t layer_slot,
                                                   const common::ngram::LayerView& view,
                                                   std::int32_t tokens,
                                                   const ExecutionView& exec) {
    const std::int32_t cols =
        static_cast<std::int32_t>(st.model_cfg.text.engram.num_hash_cols());
    const std::int32_t rb = static_cast<std::int32_t>(ops::kEngramMxfp8RowBytes);
    const std::size_t nbytes =
        static_cast<std::size_t>(rb) * static_cast<std::size_t>(cols) *
        static_cast<std::size_t>(tokens);

    auto dst_span = g_engram_staged[layer_slot].memory_span().subspan(0U, nbytes);
    MemorySpan scratch_span{};
    if (st.engram_column_sharded) {
        scratch_span = st.engram_ag_scratch_dev.span().subspan(0U, nbytes);
    }
    comm::CollectiveGroup* group =
        (st.engram_column_sharded || (view.device_shard != nullptr && view.device_shard->ranks > 1U))
            ? st.comm_bindings.tp_group
            : nullptr;
    const Tensor staged =
        common::ngram::stage_for_compute(view, exec, group, scratch_span, dst_span);
    if (staged.data != dst_span.data) {
        // Copy into fixed-address g_engram_staged[layer_slot] so CUDA Graph pointers are invariant
        // across DeviceStaging's 3 rotating flight slots.
        copy_bytes_async(dst_span, staged.const_memory_span().subspan(0U, nbytes), exec);
    }
    return Tensor(dst_span, DType::U8, {rb, cols, tokens});
}

std::vector<ops::Csa2TempSwaBuffer>
DeepSeekV41StepExecutor::bind_verify_swa_bank(std::int32_t width, std::int32_t batch) const {
    const std::uint32_t local_layers =
        st.ctx_layout.stage_layer_end - st.ctx_layout.stage_layer_begin;
    std::vector<ops::Csa2TempSwaBuffer> bank(local_layers);
    if (st.verify_temp_swa_dev.size() == 0U || local_layers == 0U) { return bank; }

    const std::int32_t D         = static_cast<std::int32_t>(st.model_cfg.text.csa2.head_dim);
    const auto& kv_fmt           = st.ctx_layout.kv_format;
    const std::size_t swa_row_b  = kv_fmt.swa_code_row_bytes(D);
    const bool swa_planar        = ops::Csa2KvFormat::swa_is_planar(kv_fmt.swa_kv_quant);
    const std::size_t per_layer_stride = st.verify_temp_swa_dev.size() / local_layers;
    const std::size_t live_slots =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(batch);
    const std::size_t live_code_bytes = swa_row_b * live_slots;
    const std::size_t max_w =
        static_cast<std::size_t>(std::max<std::int32_t>(1, static_cast<std::int32_t>(st.config.draft_tokens + 1U)));
    const std::size_t max_slots =
        max_w * static_cast<std::size_t>(std::max<std::int32_t>(1, st.max_graph_batch));
    const std::size_t scale_off = align_up(swa_row_b * max_slots, 256U);

    auto base = st.verify_temp_swa_dev.span();
    for (std::uint32_t i = 0U; i < local_layers; ++i) {
        const std::size_t layer_base = i * per_layer_stride;
        bank[i].head_dim             = D;
        bank[i].quant                = kv_fmt.swa_kv_quant;
        bank[i].data                 = Tensor(base.subspan(layer_base, live_code_bytes), DType::U8,
                                              {static_cast<std::int32_t>(swa_row_b), width, batch});
        if (swa_planar) {
            bank[i].scales =
                Tensor(base.subspan(layer_base + scale_off, live_slots * sizeof(float)),
                       DType::FP32, {width, batch});
        }
    }
    return bank;
}

MemorySpan DeepSeekV41StepExecutor::arena_span(const ArenaBacking& a) const noexcept {
    return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(), a.device_id()};
}

bool DeepSeekV41StepExecutor::is_token_authority() const noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    return st.weights->owns_output_head && rid.tp.rank == 0U && rid.pcp.rank == 0U;
}

EnvelopeSyncInfo DeepSeekV41StepExecutor::analyze_envelope(const GpuStepContext& ctx) const noexcept {
    const auto& rid          = st.topo.rank(st.config.rank);
    const bool is_coupled_dp = (ctx.envelope != nullptr &&
                                ctx.envelope->replica_commands.size() > 1U &&
                                (vtp_replicas > 1U || rid.ep.size > 1U));
    return analyze_envelope_sync(ctx.envelope, is_coupled_dp);
}

bool DeepSeekV41StepExecutor::use_single_engram_graph(std::int32_t tokens) const noexcept {
    if (!st.owns_engram_layers || !st.text_exec->has_engram_split()) { return true; }
    if (st.resolved_engram_placement == model::NgramPlacement::Device) { return true; }
    if (st.resolved_engram_placement == model::NgramPlacement::Host &&
        static_cast<std::uint32_t>(tokens) <= common::kInlineHostMaxTokens) {
        return true;
    }
    return false;
}

void DeepSeekV41StepExecutor::pp_ctrl_broadcast_backward(Tensor& t,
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

ops::LogprobOutputs DeepSeekV41StepExecutor::make_batched_logprob_outputs(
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

void DeepSeekV41StepExecutor::enqueue_batched_output_d2h(std::uint32_t flight_slot,
                                                         const BatchedStepBinding& b,
                                                         MemorySpan staging,
                                                         const ExecutionView& exec) {
    if (!st.weights->owns_output_head || b.is_zero_src || b.B_act <= 0) {
        slot_output_layout[flight_slot] = OutputStagingLayout{};
        return;
    }
    const std::int32_t rows         = b.B_act;
    const std::int32_t staged_top_k = (b.any_lp && b.max_top_lp_k > 0) ? kMaxTopLogprobs : 0;
    const auto sl = OutputStagingLayout::compute(rows, b.W, b.is_spec, b.any_lp, staged_top_k);
    slot_output_layout[flight_slot] = sl;
    if (b.is_spec) {
        copy_bytes_async(staging.subspan(sl.tok_off, sl.tok_bytes),
                         g_licensed_tokens.const_memory_span().subspan(0U, sl.tok_bytes), exec);
        copy_bytes_async(staging.subspan(sl.cnt_off, sl.cnt_bytes),
                         g_licensed_counts.const_memory_span().subspan(0U, sl.cnt_bytes), exec);
    } else {
        copy_bytes_async(staging.subspan(sl.tok_off, sl.tok_bytes),
                         g_out_tokens.const_memory_span().subspan(0U, sl.tok_bytes), exec);
    }
    if (sl.has_logprobs) {
        copy_bytes_async(staging.subspan(sl.slp_off, sl.slp_bytes),
                         g_sampled_logprobs.const_memory_span().subspan(0U, sl.slp_bytes), exec);
        if (sl.tid_bytes > 0U) {
            copy_bytes_async(staging.subspan(sl.tid_off, sl.tid_bytes),
                             g_top_token_ids.const_memory_span().subspan(0U, sl.tid_bytes), exec);
            copy_bytes_async(staging.subspan(sl.tlp_off, sl.tlp_bytes),
                             g_top_logprobs.const_memory_span().subspan(0U, sl.tlp_bytes), exec);
        }
    }
}

BatchedStepBinding DeepSeekV41StepExecutor::pack_batched_step(const GpuStepContext& ctx,
                                                              const EnvelopeSyncInfo& si,
                                                              bool is_spec) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    BatchedStepBinding b{};
    b.is_zero_src = (cmd.mode == model::StepMode::ZeroSource || cmd.work.empty());
    b.is_spec     = is_spec;
    b.H           = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    b.B_act       = b.is_zero_src ? 0 : static_cast<std::int32_t>(cmd.work.size());
    std::int32_t W =
        is_spec
            ? std::max<std::int32_t>(
                  2, std::max<std::int32_t>(
                         static_cast<std::int32_t>(cmd.verify_width > 1U
                                                       ? cmd.verify_width
                                                       : (st.config.draft_tokens + 1U)),
                         si.verify_w))
            : 1;
    const bool allow_graph =
        cmd.use_graph && st.config.enable_graph && (!si.coupled || si.domain_use_graph);
    const std::int32_t req_b =
        (allow_graph && cmd.graph_bucket_rows > 0U)
            ? static_cast<std::int32_t>(cmd.graph_bucket_rows)
            : std::max<std::int32_t>(1, b.B_act);
    b.B = std::max(req_b, std::max<std::int32_t>(1, si.max_batch));
    if (vtp_replicas > 1U && !is_spec) b.B = std::max(b.B, si.max_samp);
    if (is_spec && allow_graph && !si.domain_any_ragged) {
        W = static_cast<std::int32_t>(common::select_graph_verify_width(
            static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(b.B), st.config.draft_tokens,
            st.dev_ctx.properties()));
    }
    b.W                         = W;
    b.T                         = b.B * b.W;
    b.collective_slot_tokens    = si.coupled ? std::max(b.T, si.max_tokens) : b.T;
    b.encoder_domain_max_tokens = si.coupled
                                      ? static_cast<std::int32_t>(
                                            cmd.collective.encoder_domain_max_tokens)
                                      : 0;
    b.decoder_domain_max_tokens = si.coupled
                                      ? static_cast<std::int32_t>(
                                            cmd.collective.decoder_domain_max_tokens)
                                      : 0;
    b.use_graph = allow_graph && (b.B <= st.max_graph_batch) &&
                  !(si.coupled &&
                    (si.domain_any_ragged || si.max_tokens > b.T || si.max_samp > b.B));
    b.sampling_stage             = {&st.vtp_peers, ctx.envelope,
                        st.penalties ? st.penalties->view() : ops::ShardedPenaltyTable{},
                                    st.topo.rank(st.config.rank).vocab_tp.rank};
    b.decisions                  = b.sampling_stage.decisions(cmd, !is_spec);
    b.sampling_stage.defer_masks = !b.decisions.expected.empty();
    b.any_spec_grammar           = is_spec && b.sampling_stage.defer_masks;
    b.split_head_decision        = !is_spec && b.sampling_stage.defer_masks;
    // Step IDs are shared by all shards, even after uneven prefill histories.
    if (is_spec) b.sampling_stage.nonce_base = (cmd.step_id << 32) | 1U;
    b.moe_regime = (si.coupled && si.domain_any_ragged) ? comm::MoeRegime::Prefill
                                                        : comm::MoeRegime::Decode;

    b.ltok_t = Tensor(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
    DeepSeekV41StageOptions sopts{};
    sopts.sampling    = b.sampling_stage;
    sopts.padded_rows = b.B;
    sopts.flight_slot = cmd.flight_slot;

    b.view      = st.step_meta->stage_batched(cmd.work, b.W, exec, sopts);
    b.ctx_views = bind_context_views(st.ctx_layout, arena_span(ctx.device_arena), ctx.aux_pool,
                                     local_cp_rank);

    b.any_lp       = b.view.sampling.any_logprobs;
    b.max_top_lp_k = b.view.sampling.max_top_logprobs;
    const bool any_peer_zero_source =
        si.coupled && vtp_replicas > 1U &&
        std::ranges::any_of(ctx.envelope->replica_commands, [&](const auto& c) {
            return c.mode == model::StepMode::ZeroSource &&
                   std::ranges::binary_search(st.vtp_peers.distinct_dp_ranks, c.replica_id);
        });
    b.inline_decision = is_spec && st.inline_spec_decision() && !b.is_zero_src &&
                        !b.any_spec_grammar && !any_peer_zero_source;
    return b;
}

void DeepSeekV41StepExecutor::run_decode_post_trunk_state(const BatchedStepBinding& b,
                                                          const Tensor& dspark_cap,
                                                          WorkspaceArena& ws,
                                                          const ExecutionView& exec) {
    if (b.is_zero_src || st.dspark_exec == nullptr || dspark_cap.data == nullptr) { return; }
    st.dspark_exec->commit_batched_swa(dspark_cap, b.view.positions, b.view.live_rows,
                                       b.view.live_rows, b.view.live_rows, b.ctx_views,
                                       b.view.state(b.ctx_views), ws, exec);
}

void DeepSeekV41StepExecutor::run_decode_split_head(const EnvelopeSyncInfo& si,
                                                    const BatchedStepBinding& b, WorkspaceArena& ws,
                                                    const ExecutionView& exec) {
    if (!st.weights->owns_output_head) { return; }
    if (b.is_zero_src && vtp_replicas <= 1U) { return; }

    const std::int32_t B = b.B;
    const std::int32_t H = b.H;

    Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
    Tensor out_b(g_out_tokens.memory_span(), DType::I32, {B});
    if (b.is_zero_src) { zero_device_bytes_kernel_async(norm_b.memory_span(), exec); }

    const common::DecodeGraphKey head_key{static_cast<std::uint32_t>(B), 1U,
                                          common::GraphPhaseKind::SplitHead, -1, b.is_zero_src};
    auto head_fn = [&]() {
        auto sc       = ws.scope();
        const auto lp = make_batched_logprob_outputs(B, 1, true, kMaxTopLogprobs);
        st.vocab_exec->sample_step(norm_b, st.weights->output_head.weight, b.view.sampling.batch,
                                   ops::SamplePurpose::Decode, out_b, {}, ws, exec, &lp);
        Tensor last = b.ltok_t;
        st.vocab_exec->commit_and_sync_penalties(
            out_b, {}, b.view.table_rows, b.view.sampling.batch,
            st.vtp_peers.is_replica_token_authority, last, {}, {}, ws, exec);
    };

    if (b.use_graph) {
        (void)st.graph_suite.run_phase(head_key, exec, head_fn);
    } else {
        head_fn();
    }
    (void)si;
}

StepSubmitStatus DeepSeekV41StepExecutor::finish_decode_after_body(const GpuStepContext& ctx,
                                                                   const EnvelopeSyncInfo& si,
                                                                   const BatchedStepBinding& b) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;

    if (b.split_head_decision) {
        auto& pd     = pending_decisions[cmd.flight_slot];
        pd.active    = true;
        pd.step_id   = cmd.step_id;
        pd.stage     = model::DecisionStage::HeadSampling;
        pd.binding   = b;
        pd.sync_info = si;
        return StepSubmitStatus::AwaitingDecision;
    }

    run_decode_split_head(si, b, ws, exec);
    slot_had_output[cmd.flight_slot] = (st.weights->owns_output_head && !b.is_zero_src && b.B_act > 0);
    enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

StepSubmitStatus DeepSeekV41StepExecutor::execute_batched_step(const GpuStepContext& ctx,
                                                               const EnvelopeSyncInfo& si) {
    const auto& cmd   = ctx.command;
    const auto& exec  = ctx.compute_stream;
    auto& ws          = ctx.workspace;
    const auto& rid   = st.topo.rank(st.config.rank);
    const bool is_spec = (cmd.mode == model::StepMode::SpeculativeVerify ||
                          (cmd.mode == model::StepMode::ZeroSource && si.domain_is_spec));
    const auto b      = pack_batched_step(ctx, si, is_spec);

    const std::int32_t B = b.B;
    const std::int32_t H = b.H;
    const std::int32_t S = static_cast<std::int32_t>(st.model_cfg.text.mhc.streams);
    const bool has_pp    = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

    const bool use_engram = (!b.is_zero_src && st.owns_engram_layers && st.engram_driver != nullptr);

    if (!is_spec) {
        Tensor pp_res_in = has_pp ? Tensor(g_pp_res_in.memory_span(), DType::BF16, {H, S, B}) : Tensor{};
        Tensor pp_pre_in = has_pp ? Tensor(g_pp_pre_in.memory_span(), DType::FP32, {S, B}) : Tensor{};
        Tensor pp_res_out = has_pp ? Tensor(g_pp_res_out.memory_span(), DType::BF16, {H, S, B}) : Tensor{};
        Tensor pp_pre_out = has_pp ? Tensor(g_pp_pre_out.memory_span(), DType::FP32, {S, B}) : Tensor{};

        Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
        Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
        Tensor dspark_b{};
        if (st.dspark_exec != nullptr && g_dspark_cap.data != nullptr) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());
            dspark_b = Tensor(g_dspark_cap.memory_span(), DType::BF16, {nt * H, B});
        }

        auto make_bin = [&](bool cap_mode) {
            BatchedTextStepInput bin{};
            bin.token_ids                 = tok_b.view({1, B});
            bin.positions                 = b.view.positions;
            bin.valid_columns             = b.view.live_rows;
            bin.table_rows                = b.view.table_rows;
            bin.ctx                       = &b.ctx_views;
            bin.state                     = b.view.state(b.ctx_views);
            bin.encoder_swa_valid_floor   = b.view.encoder_swa_valid_floor;
            bin.decoder_swa_valid_floor   = b.view.decoder_swa_valid_floor;
            bin.external_residual_in      = pp_res_in;
            bin.external_pre_mix_in       = pp_pre_in;
            bin.external_residual_out     = pp_res_out;
            bin.external_pre_mix_out      = pp_pre_out;
            bin.dspark_features_out       = dspark_b;
            bin.microbatch_id             = cmd.microbatch_id;
            bin.slot_tokens               = b.collective_slot_tokens;
            bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
            bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
            bin.moe_regime                = b.moe_regime;
            bin.graph_capture_mode        = cap_mode;
            bin.zero_source               = b.is_zero_src;
            return bin;
        };

        if (b.is_zero_src) {
            const common::DecodeGraphKey z_key{static_cast<std::uint32_t>(B), 1U,
                                               common::GraphPhaseKind::SplitBody, -1, true};
            auto z_fn = [&]() {
                auto sc  = ws.scope();
                auto bin = make_bin(b.use_graph);
                Tensor dummy{};
                st.text_exec->forward_batched(bin, dummy, ws, exec);
            };
            if (b.use_graph) {
                (void)st.graph_suite.run_phase(z_key, exec, z_fn);
            } else {
                z_fn();
            }
            return finish_decode_after_body(ctx, si, b);
        }

        if (use_engram) {
            bool any_gpu_prev = false;
            std::vector<TokenId> host_toks(static_cast<std::size_t>(B), 0);
            std::vector<std::uint32_t> valid_cols(static_cast<std::size_t>(B), 0U);
            for (std::size_t i = 0U; i < cmd.work.size(); ++i) {
                valid_cols[i] = 1U;
                if (cmd.work[i].use_gpu_prev_token) { any_gpu_prev = true; }
                if (!cmd.work[i].input_tokens.empty()) { host_toks[i] = cmd.work[i].input_tokens[0]; }
            }
            if (any_gpu_prev) {
                ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                         b.view.use_gpu_prev, tok_b, exec);
            }
            auto history = build_batched_ngram_history(
                cmd.work, B, st.model_cfg.text.engram.history_tokens());
            const bool begun =
                any_gpu_prev
                    ? st.engram_driver->begin_batched(cmd.flight_slot, static_cast<std::uint32_t>(B),
                                                      1U, history, {}, true, valid_cols)
                    : st.engram_driver->begin_batched(cmd.flight_slot, static_cast<std::uint32_t>(B),
                                                      1U, history, host_toks, false, valid_cols);
            const bool single_g = use_single_engram_graph(B);
            if (!begun) {
                PendingEngramState pe{};
                pe.phase        = PendingEngramPhase::WaitingSlotDecode;
                pe.step_id      = cmd.step_id;
                pe.si           = si;
                pe.history      = std::move(history);
                pe.flat_ids     = std::move(host_toks);
                pe.valid_cols   = std::move(valid_cols);
                pe.any_gpu_prev = any_gpu_prev;
                pe.single_graph = single_g;
                pe.binding      = b;
                pending_engram[cmd.flight_slot] = std::move(pe);
                return StepSubmitStatus::InProgress;
            }
            if (any_gpu_prev) {
                st.engram_driver->append_device_tokens(cmd.flight_slot, tok_b, 1U, exec);
            }

            PendingEngramState pe{};
            pe.phase        = single_g ? PendingEngramPhase::WaitingBothDecode
                                       : PendingEngramPhase::DecodeNextSeg;
            pe.step_id      = cmd.step_id;
            pe.si           = si;
            pe.any_gpu_prev = any_gpu_prev;
            pe.single_graph = single_g;
            pe.binding      = b;
            pe.next_seg     = 0U;
            if (!single_g) { pe.cont = bind_engram_continuation(B); }
            pending_engram[cmd.flight_slot] = std::move(pe);
            return poll_step_progress(ctx);
        }

        // Direct single-pass Decode (PP stage without Engram, or model without Engram).
        if (has_pp && !st.stage_rt->is_first_stage()) {
            const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(), pp_pre_in.memory_span()};
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        }
        const common::DecodeGraphKey body_key{static_cast<std::uint32_t>(B), 1U,
                                              common::GraphPhaseKind::SplitBody, -1, false};
        auto body_fn = [&]() {
            auto sc = ws.scope();
            ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                     b.view.use_gpu_prev, tok_b, exec);
            auto bin = make_bin(b.use_graph);
            st.text_exec->forward_batched(bin, norm_b, ws, exec);
            run_decode_post_trunk_state(b, dspark_b, ws, exec);
        };
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(body_key, exec, body_fn);
        } else {
            body_fn();
        }
        if (has_pp && !st.stage_rt->is_last_stage()) {
            const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                        pp_pre_out.const_memory_span()};
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        }
        return finish_decode_after_body(ctx, si, b);
    }

    // SpeculativeVerify (DSpark 3L + 5-step Markov + Exact acceptance)
    run_spec_proposal_stage(cmd, b, ws, exec);

    const std::int32_t K             = static_cast<std::int32_t>(st.model_cfg.dspark.block_size);
    const std::int32_t readback_rows = b.B_act;
    if (cmd.needs_local_decision() && is_token_authority() && readback_rows > 0 && b.W > 1) {
        const std::size_t row_bytes = static_cast<std::size_t>(b.W - 1) * sizeof(std::int32_t);
        const std::size_t src_pitch = static_cast<std::size_t>(K) * sizeof(std::int32_t);
        copy_rows_async(
            slot_draft_readback_pinned[cmd.flight_slot].span().subspan(
                0U, row_bytes * static_cast<std::size_t>(readback_rows)),
            row_bytes,
            g_drafts.const_memory_span().subspan(
                0U, src_pitch * static_cast<std::size_t>(readback_rows)),
            src_pitch, row_bytes, static_cast<std::uint32_t>(readback_rows), exec);
        proposal_ready_events[cmd.flight_slot].record(exec);
    }
    if (rid.pp.size > 1U && !b.is_zero_src && b.W > 1) {
        Tensor drafts_kb(g_drafts.memory_span(), DType::I32, {K, b.B});
        pp_ctrl_broadcast_backward(drafts_kb, exec);
    }

    if (use_engram) {
        run_spec_prepare_inputs(b, exec);
        std::vector<std::uint32_t> valid_cols(static_cast<std::size_t>(B), 0U);
        for (std::size_t i = 0U; i < cmd.work.size(); ++i) {
            const std::uint32_t k_bud = std::min<std::uint32_t>(
                cmd.work[i].draft_budget, static_cast<std::uint32_t>(b.W - 1));
            valid_cols[i] = 1U + k_bud;
        }
        auto history = build_batched_ngram_history(
            cmd.work, B, st.model_cfg.text.engram.history_tokens());
        const bool single_g = use_single_engram_graph(b.T);
        const bool begun    = st.engram_driver->begin_batched(
            cmd.flight_slot, static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(b.W),
            history, {}, true, valid_cols);
        if (!begun) {
            PendingEngramState pe{};
            pe.phase        = PendingEngramPhase::WaitingSlotSpec;
            pe.step_id      = cmd.step_id;
            pe.si           = si;
            pe.history      = std::move(history);
            pe.valid_cols   = std::move(valid_cols);
            pe.single_graph = single_g;
            pe.binding      = b;
            pending_engram[cmd.flight_slot] = std::move(pe);
            return StepSubmitStatus::InProgress;
        }
        Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {b.W, B});
        st.engram_driver->append_device_tokens(cmd.flight_slot, v_ids,
                                               static_cast<std::uint32_t>(b.W), exec);
        PendingEngramState pe{};
        pe.phase        = single_g ? PendingEngramPhase::WaitingBothSpec
                                   : PendingEngramPhase::SpecNextSeg;
        pe.step_id      = cmd.step_id;
        pe.si           = si;
        pe.single_graph = single_g;
        pe.binding      = b;
        pe.next_seg     = 0U;
        if (!single_g) { pe.cont = bind_engram_continuation(b.T); }
        pending_engram[cmd.flight_slot] = std::move(pe);
        return poll_step_progress(ctx);
    }

    run_spec_target_unified(cmd, b, {Tensor{}, Tensor{}}, ws, exec);
    return finish_spec_after_target(ctx, si, b);
}

const GpuStepFailure* DeepSeekV41StepExecutor::unrecoverable_error() const noexcept {
    if (const auto* f = GpuStepExecutor::unrecoverable_error()) { return f; }
    if (async_failure_) { return &async_failure_; }
    if (st.engram_driver) {
        if (auto err = st.engram_driver->unrecoverable_error()) {
            async_failure_.cause = std::move(err);
            return &async_failure_;
        }
    }
    for (const auto& grp : st.comm_groups) {
        if (auto err = grp->async_error()) {
            async_failure_.cause = std::move(err);
            return &async_failure_;
        }
    }
    return nullptr;
}

bool DeepSeekV41StepExecutor::is_step_retired(std::uint32_t flight_slot) const noexcept {
    return !st.engram_driver || st.engram_driver->is_retired(flight_slot);
}

StepSubmitStatus DeepSeekV41StepExecutor::execute_step(const GpuStepContext& ctx) {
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
    const bool ragged_route =
        is_ragged_step(ctx.command) ||
        (ctx.command.mode == model::StepMode::ZeroSource && si.domain_any_ragged);
    return ragged_route ? execute_ragged(ctx, si) : execute_batched_step(ctx, si);
}

StepSubmitStatus DeepSeekV41StepExecutor::poll_step_progress(const GpuStepContext& ctx) {
    if (st.engram_driver) { st.engram_driver->progress(); }
    if (ctx.flight_slot >= pending_engram.size()) { return StepSubmitStatus::Completed; }
    auto& pe = pending_engram[ctx.flight_slot];
    if (pe.phase == PendingEngramPhase::None || pe.step_id != ctx.command.step_id) {
        return StepSubmitStatus::Completed;
    }

    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t S = static_cast<std::int32_t>(st.model_cfg.text.mhc.streams);
    const std::int32_t nt =
        static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());

    // 1. Retry slot admission on backpressure
    if (pe.phase == PendingEngramPhase::WaitingSlotRagged) {
        if (!st.engram_driver->begin_ragged(ctx.flight_slot, static_cast<std::uint32_t>(pe.ragged_n),
                                            pe.seg_offsets, pe.history, pe.flat_ids,
                                            pe.active_mask)) {
            return StepSubmitStatus::InProgress;
        }
        pe.next_seg = 0U;
        if (st.text_exec->has_engram_split()) { pe.cont = bind_engram_continuation(pe.ragged_n); }
        pe.phase = PendingEngramPhase::RaggedNextSeg;
        st.engram_driver->progress();
    } else if (pe.phase == PendingEngramPhase::WaitingSlotDecode) {
        const auto& b    = pe.binding;
        const bool begun = pe.any_gpu_prev
                               ? st.engram_driver->begin_batched(ctx.flight_slot,
                                                                 static_cast<std::uint32_t>(b.B),
                                                                 1U, pe.history, {}, true,
                                                                 pe.valid_cols)
                               : st.engram_driver->begin_batched(ctx.flight_slot,
                                                                 static_cast<std::uint32_t>(b.B),
                                                                 1U, pe.history, pe.flat_ids, false,
                                                                 pe.valid_cols);
        if (!begun) { return StepSubmitStatus::InProgress; }
        if (pe.any_gpu_prev) {
            Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {b.B});
            ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                     b.view.use_gpu_prev, tok_b, exec);
            st.engram_driver->append_device_tokens(ctx.flight_slot, tok_b, 1U, exec);
        }
        pe.next_seg = 0U;
        if (!pe.single_graph) { pe.cont = bind_engram_continuation(b.B); }
        pe.phase = pe.single_graph ? PendingEngramPhase::WaitingBothDecode
                                   : PendingEngramPhase::DecodeNextSeg;
        st.engram_driver->progress();
    } else if (pe.phase == PendingEngramPhase::WaitingSlotSpec) {
        const auto& b = pe.binding;
        if (!st.engram_driver->begin_batched(ctx.flight_slot, static_cast<std::uint32_t>(b.B),
                                             static_cast<std::uint32_t>(b.W), pe.history, {}, true,
                                             pe.valid_cols)) {
            return StepSubmitStatus::InProgress;
        }
        Tensor v_ids(g_verify_ids.memory_span(), DType::I32, {b.W, b.B});
        st.engram_driver->append_device_tokens(ctx.flight_slot, v_ids,
                                               static_cast<std::uint32_t>(b.W), exec);
        pe.next_seg = 0U;
        if (!pe.single_graph) { pe.cont = bind_engram_continuation(b.T); }
        pe.phase = pe.single_graph ? PendingEngramPhase::WaitingBothSpec
                                   : PendingEngramPhase::SpecNextSeg;
        st.engram_driver->progress();
    }

    // 2. Multi-segment Ragged Prefill (e.g., PP=1: Seg 0 [L0] -> Seg 1 [L1..13] -> Seg 2 [L14..39];
    //    PP4 Stage 0: [L0] -> [L1..9]; PP4 Stage 1: [L10..13] -> [L14..19]).
    //    Seg 0 launches immediately with ZERO wait so L0 GPU compute overlaps L1 Engram NVMe I/O!
    if (pe.phase == PendingEngramPhase::RaggedNextSeg) {
        const std::size_t seg_count = st.text_exec->engram_segment_count();
        const bool has_pp           = (rid.pp.size > 1U && st.stage_rt != nullptr);
        const ExecutionView& p_exec =
            st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
        const std::uint32_t dec_start_layer = st.model_cfg.text.csa2.decoder_start_layer;

        while (pe.next_seg < seg_count) {
            const std::size_t seg_idx = pe.next_seg;
            const auto& seg           = st.text_exec->engram_segment(seg_idx);
            const bool is_first       = (seg_idx == 0U);
            const bool is_last        = (seg_idx + 1U == seg_count);

            Tensor staged_eng{};
            std::size_t eng_slot = st.owned_engram_slots.size();
            if (seg.required_engram_idx != UINT32_MAX) {
                auto lv = st.engram_driver->try_consume_layer(ctx.flight_slot,
                                                              seg.required_engram_idx);
                if (!lv.has_value()) { return StepSubmitStatus::InProgress; }
                eng_slot   = st.owned_engram_slots[seg.required_engram_idx];
                staged_eng = stage_engram_layer(eng_slot, *lv, pe.ragged_n, exec);
            }

            DeepSeekVisionChunk vis_chunk{};
            Tensor pp_res_in{}, pp_pre_in{};
            if (is_first) {
                if (st.vision_runner != nullptr && pe.ragged_has_vision) {
                    vis_chunk = st.vision_runner->prepare(
                        cmd.work, st.slot_vision_cols_pinned[ctx.flight_slot].span(), ws, exec);
                }
                const std::int32_t dec_T = pe.ragged_view.compaction.active
                                               ? pe.ragged_view.compaction.dec_tokens
                                               : pe.ragged_n;
                const std::int32_t pp_in_T =
                    (st.ctx_layout.stage_layer_begin > dec_start_layer &&
                     pe.ragged_view.compaction.active)
                        ? dec_T
                        : pe.ragged_n;
                if (has_pp && !st.stage_rt->is_first_stage() && pp_in_T > 0) {
                    pp_res_in = ws.alloc_tensor(DType::BF16, {H, S, pp_in_T});
                    pp_pre_in = ws.alloc_tensor(DType::FP32, {S, pp_in_T});
                    const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(),
                                                           pp_pre_in.memory_span()};
                    st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec,
                                                            exec);
                }
            }

            if (!is_last) {
                RaggedTextStepInput rin{};
                rin.token_ids               = pe.ragged_view.token_ids;
                rin.batch                   = pe.ragged_view.ragged();
                rin.ctx                     = &pe.ragged_ctx;
                rin.state                   = pe.ragged_view.state(pe.ragged_ctx);
                rin.vision_chunk            = vis_chunk.has_vision_tokens() ? &vis_chunk : nullptr;
                rin.image_mask              = pe.ragged_view.image_mask;
                rin.encoder_swa_valid_floor = pe.ragged_view.encoder_swa_valid_floor;
                rin.decoder_swa_valid_floor = pe.ragged_view.decoder_swa_valid_floor;
                rin.seq_end_positions       = pe.ragged_view.seq_end_positions;
                rin.seq_end_positions_host  = pe.ragged_view.seq_end_positions_host;
                rin.start_layer             = pe.ragged_view.start_layer;
                rin.is_kv_readonly_replay   = pe.ragged_view.is_kv_readonly_replay;
                rin.pcp_split_active        = pe.ragged_pcp_split;
                if (eng_slot < rin.engram.staged_rows.size() && staged_eng.data != nullptr) {
                    rin.engram.staged_rows[eng_slot] = staged_eng;
                }
                rin.engram.active_mask        = pe.ragged_view.engram_active_mask;
                rin.external_residual_in      = pp_res_in;
                rin.external_pre_mix_in       = pp_pre_in;
                rin.microbatch_id             = cmd.microbatch_id;
                rin.slot_tokens               = pe.ragged_slot_tokens;
                rin.encoder_domain_max_tokens = pe.ragged_enc_dom_max;
                rin.decoder_domain_max_tokens = pe.ragged_dec_dom_max;

                Tensor dummy{};
                const ResidualContinuation* c_in = is_first ? nullptr : &pe.cont;
                st.text_exec->forward_ragged_segment(seg_idx, rin, c_in, &pe.cont, dummy, ws, exec);
                ++pe.next_seg;
                st.engram_driver->progress();
                continue;
            }

            PendingEngramState state = std::move(pe);
            pe.phase                 = PendingEngramPhase::None;

            const std::int32_t dec_T = state.ragged_view.compaction.active
                                           ? state.ragged_view.compaction.dec_tokens
                                           : state.ragged_n;
            const std::int32_t pp_out_T =
                (st.ctx_layout.stage_layer_end > dec_start_layer &&
                 state.ragged_view.compaction.active)
                    ? dec_T
                    : state.ragged_n;

            Tensor norm_h     = (st.weights->owns_output_head && dec_T > 0)
                                    ? ws.alloc_tensor(DType::BF16, {H, dec_T})
                                    : Tensor{};
            Tensor dspark_cap = (st.dspark_exec != nullptr && nt > 0 && dec_T > 0)
                                    ? ws.alloc_tensor(DType::BF16, {nt * H, dec_T})
                                    : Tensor{};

            RaggedTextStepInput rin{};
            rin.token_ids               = state.ragged_view.token_ids;
            rin.batch                   = state.ragged_view.ragged();
            rin.ctx                     = &state.ragged_ctx;
            rin.state                   = state.ragged_view.state(state.ragged_ctx);
            rin.vision_chunk            = vis_chunk.has_vision_tokens() ? &vis_chunk : nullptr;
            rin.image_mask              = state.ragged_view.image_mask;
            rin.encoder_swa_valid_floor = state.ragged_view.encoder_swa_valid_floor;
            rin.decoder_swa_valid_floor = state.ragged_view.decoder_swa_valid_floor;
            rin.seq_end_positions       = state.ragged_view.seq_end_positions;
            rin.seq_end_positions_host  = state.ragged_view.seq_end_positions_host;
            rin.start_layer             = state.ragged_view.start_layer;
            rin.is_kv_readonly_replay   = state.ragged_view.is_kv_readonly_replay;
            rin.pcp_split_active        = state.ragged_pcp_split;
            rin.compact = state.ragged_view.compaction.active ? &state.ragged_view.compaction
                                                              : nullptr;
            rin.bridge_ranges = state.ragged_view.bridge_ranges;
            rin.bridge_arena  = arena_span(ctx.device_arena);
            if (eng_slot < rin.engram.staged_rows.size() && staged_eng.data != nullptr) {
                rin.engram.staged_rows[eng_slot] = staged_eng;
            }
            rin.engram.active_mask        = state.ragged_view.engram_active_mask;
            rin.external_residual_in      = pp_res_in;
            rin.external_pre_mix_in       = pp_pre_in;
            rin.dspark_features_out       = dspark_cap;
            rin.microbatch_id             = cmd.microbatch_id;
            rin.slot_tokens               = state.ragged_slot_tokens;
            rin.encoder_domain_max_tokens = state.ragged_enc_dom_max;
            rin.decoder_domain_max_tokens = state.ragged_dec_dom_max;

            Tensor pp_res_out{}, pp_pre_out{};
            if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
                pp_res_out                = ws.alloc_tensor(DType::BF16, {H, S, pp_out_T});
                pp_pre_out                = ws.alloc_tensor(DType::FP32, {S, pp_out_T});
                rin.external_residual_out = pp_res_out;
                rin.external_pre_mix_out  = pp_pre_out;
            }

            const ResidualContinuation* c_in = is_first ? nullptr : &state.cont;
            st.text_exec->forward_ragged_segment(seg_idx, rin, c_in, nullptr, norm_h, ws, exec);
            st.engram_driver->mark_consumed(ctx.flight_slot, exec);

            if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
                const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                            pp_pre_out.const_memory_span()};
                st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
            }

            for (const auto& r : cmd.work) {
                if (r.ngram_lookahead.token_count > 0U) {
                    (void)st.engram_driver->prefetch(ctx.flight_slot, r.ngram_lookahead);
                    break;
                }
            }
            return finish_ragged_after_trunk(ctx, state.si, state.ragged_view, state.ragged_ctx,
                                             norm_h, dspark_cap);
        }
    }

    // 3. Decode single-graph (Device, Host T <= 64, or 1-slot PP4 stage): wait for all owned layers, launch 1 unified graph!
    if (pe.phase == PendingEngramPhase::WaitingBothDecode) {
        const bool single_slot = (st.owned_engram_slots.size() == 1U);
        const std::size_t slot0 = st.owned_engram_slots[0];
        if (!pe.layer0_consumed) {
            if (auto l0 = st.engram_driver->try_consume_layer(ctx.flight_slot, 0U)) {
                pe.staged_layers[slot0] = stage_engram_layer(slot0, *l0, pe.binding.B, exec);
                pe.layer0_consumed      = true;
                if (single_slot) { pe.layer1_consumed = true; }
            }
        }
        if (!single_slot && pe.layer0_consumed && !pe.layer1_consumed) {
            const std::size_t slot1 = st.owned_engram_slots[1];
            if (auto l1 = st.engram_driver->try_consume_layer(ctx.flight_slot, 1U)) {
                pe.staged_layers[slot1] = stage_engram_layer(slot1, *l1, pe.binding.B, exec);
                pe.layer1_consumed      = true;
            }
        }
        if (!pe.layer0_consumed || !pe.layer1_consumed) { return StepSubmitStatus::InProgress; }

        PendingEngramState state = std::move(pe);
        pe.phase                 = PendingEngramPhase::None;
        auto& b                  = state.binding;
        const std::int32_t B     = b.B;
        const bool has_pp        = (rid.pp.size > 1U && st.stage_rt != nullptr && !b.is_zero_src);
        const ExecutionView& p_exec =
            st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

        Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
        // Always resolve g_resolved_tok OUTSIDE the shared graph when !any_gpu_prev so warmup
        // (any_gpu_prev=true) and live host-anchor steps capture/replay identical graphs (F-04).
        if (!state.any_gpu_prev) {
            ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                     b.view.use_gpu_prev, tok_b, exec);
        }

        Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
        Tensor dspark_b = (st.dspark_exec != nullptr && g_dspark_cap.data != nullptr)
                              ? Tensor(g_dspark_cap.memory_span(), DType::BF16, {nt * H, B})
                              : Tensor{};
        Tensor pp_res_in  = has_pp ? Tensor(g_pp_res_in.memory_span(), DType::BF16, {H, S, B}) : Tensor{};
        Tensor pp_pre_in  = has_pp ? Tensor(g_pp_pre_in.memory_span(), DType::FP32, {S, B}) : Tensor{};
        Tensor pp_res_out = has_pp ? Tensor(g_pp_res_out.memory_span(), DType::BF16, {H, S, B}) : Tensor{};
        Tensor pp_pre_out = has_pp ? Tensor(g_pp_pre_out.memory_span(), DType::FP32, {S, B}) : Tensor{};

        if (has_pp && !st.stage_rt->is_first_stage()) {
            const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(), pp_pre_in.memory_span()};
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        }

        const common::DecodeGraphKey body_key{static_cast<std::uint32_t>(B), 1U,
                                              common::GraphPhaseKind::SplitBody, -1, false};
        auto unified_fn = [&]() {
            auto sc = ws.scope();
            BatchedTextStepInput bin{};
            bin.token_ids                 = tok_b.view({1, B});
            bin.positions                 = b.view.positions;
            bin.valid_columns             = b.view.live_rows;
            bin.table_rows                = b.view.table_rows;
            bin.ctx                       = &b.ctx_views;
            bin.state                     = b.view.state(b.ctx_views);
            bin.encoder_swa_valid_floor   = b.view.encoder_swa_valid_floor;
            bin.decoder_swa_valid_floor   = b.view.decoder_swa_valid_floor;
            bin.engram.staged_rows        = state.staged_layers;
            bin.external_residual_in      = pp_res_in;
            bin.external_pre_mix_in       = pp_pre_in;
            bin.external_residual_out     = pp_res_out;
            bin.external_pre_mix_out      = pp_pre_out;
            bin.dspark_features_out       = dspark_b;
            bin.microbatch_id             = cmd.microbatch_id;
            bin.slot_tokens               = b.collective_slot_tokens;
            bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
            bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
            bin.moe_regime                = b.moe_regime;
            bin.graph_capture_mode        = b.use_graph;
            st.text_exec->forward_batched(bin, norm_b, ws, exec);
            run_decode_post_trunk_state(b, dspark_b, ws, exec);
        };
        const bool fused =
            b.use_graph && st.resolved_engram_placement == model::NgramPlacement::Host &&
            common::fuse_inline_ngram_head(has_pp, state.si.coupled, st.weights->owns_output_head,
                                           st.dev_ctx.properties());
        if (fused && !b.split_head_decision) {
            if (!st.graph_suite.is_frozen() && !st.graph_suite.has_phase(body_key))
                (void)st.graph_suite.run_phase(body_key, exec, unified_fn);
            auto fused_key          = body_key;
            fused_key.segment_index = -3;
            (void)st.graph_suite.run_phase(fused_key, exec, [&] {
                unified_fn();
                auto head      = b;
                head.use_graph = false;
                run_decode_split_head(state.si, head, ws, exec);
            });
            st.engram_driver->mark_consumed(ctx.flight_slot, exec);
            slot_had_output[cmd.flight_slot] = true;
            enqueue_batched_output_d2h(cmd.flight_slot, b, ctx.output_staging, exec);
            return StepSubmitStatus::Completed;
        }
        if (b.use_graph) {
            (void)st.graph_suite.run_phase(body_key, exec, unified_fn);
            if (fused) b.use_graph = false;
        } else {
            unified_fn();
        }
        st.engram_driver->mark_consumed(ctx.flight_slot, exec);

        if (has_pp && !st.stage_rt->is_last_stage()) {
            const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                        pp_pre_out.const_memory_span()};
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        }
        return finish_decode_after_body(ctx, state.si, b);
    }

    // 4. Decode multi-segment Engram graph (Disk or Host T > 64):
    //    PP=1: Seg 0 [L0] (immediate, overlaps L1 NVMe) -> Seg 1 [L1..13] -> Seg 2 [L14..39]
    if (pe.phase == PendingEngramPhase::DecodeNextSeg) {
        const std::size_t seg_count = st.text_exec->engram_segment_count();
        const bool has_pp = (rid.pp.size > 1U && st.stage_rt != nullptr && !pe.binding.is_zero_src);
        const ExecutionView& p_exec =
            st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;

        while (pe.next_seg < seg_count) {
            const std::size_t seg_idx = pe.next_seg;
            const auto& seg           = st.text_exec->engram_segment(seg_idx);
            const bool is_first       = (seg_idx == 0U);
            const bool is_last        = (seg_idx + 1U == seg_count);

            Tensor staged_eng{};
            std::size_t eng_slot = st.owned_engram_slots.size();
            if (seg.required_engram_idx != UINT32_MAX) {
                auto lv = st.engram_driver->try_consume_layer(ctx.flight_slot,
                                                              seg.required_engram_idx);
                if (!lv.has_value()) { return StepSubmitStatus::InProgress; }
                eng_slot   = st.owned_engram_slots[seg.required_engram_idx];
                staged_eng = stage_engram_layer(eng_slot, *lv, pe.binding.B, exec);
            }

            if (!is_last) {
                const auto& b        = pe.binding;
                const std::int32_t B = b.B;
                Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
                Tensor pp_res_in{}, pp_pre_in{};
                if (is_first) {
                    if (!pe.any_gpu_prev) {
                        ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                                 b.view.use_gpu_prev, tok_b, exec);
                    }
                    if (has_pp) {
                        pp_res_in = Tensor(g_pp_res_in.memory_span(), DType::BF16, {H, S, B});
                        pp_pre_in = Tensor(g_pp_pre_in.memory_span(), DType::FP32, {S, B});
                        if (!st.stage_rt->is_first_stage()) {
                            const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(),
                                                                   pp_pre_in.memory_span()};
                            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields,
                                                                    p_exec, exec);
                        }
                    }
                }

                const common::DecodeGraphKey seg_key{static_cast<std::uint32_t>(B), 1U,
                                                     common::GraphPhaseKind::SplitBody,
                                                     static_cast<std::int32_t>(seg_idx), false};
                const ResidualContinuation* c_in = is_first ? nullptr : &pe.cont;
                auto seg_fn                      = [&]() {
                    auto sc = ws.scope();
                    BatchedTextStepInput bin{};
                    if (is_first) { bin.token_ids = tok_b.view({1, B}); }
                    bin.positions               = b.view.positions;
                    bin.valid_columns           = b.view.live_rows;
                    bin.table_rows              = b.view.table_rows;
                    bin.ctx                     = &b.ctx_views;
                    bin.state                   = b.view.state(b.ctx_views);
                    bin.encoder_swa_valid_floor = b.view.encoder_swa_valid_floor;
                    bin.decoder_swa_valid_floor = b.view.decoder_swa_valid_floor;
                    if (eng_slot < bin.engram.staged_rows.size() && staged_eng.data != nullptr) {
                        bin.engram.staged_rows[eng_slot] = staged_eng;
                    }
                    bin.external_residual_in      = pp_res_in;
                    bin.external_pre_mix_in       = pp_pre_in;
                    bin.microbatch_id             = cmd.microbatch_id;
                    bin.slot_tokens               = b.collective_slot_tokens;
                    bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
                    bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
                    bin.moe_regime                = b.moe_regime;
                    bin.graph_capture_mode        = b.use_graph;
                    Tensor dummy{};
                    st.text_exec->forward_batched_segment(seg_idx, bin, c_in, &pe.cont, dummy, ws,
                                                          exec);
                };
                if (b.use_graph) {
                    (void)st.graph_suite.run_phase(seg_key, exec, seg_fn);
                } else {
                    seg_fn();
                }
                ++pe.next_seg;
                st.engram_driver->progress();
                continue;
            }

            PendingEngramState state = std::move(pe);
            pe.phase                 = PendingEngramPhase::None;
            auto& b                  = state.binding;
            const std::int32_t B     = b.B;

            Tensor tok_b(g_resolved_tok.memory_span(), DType::I32, {B});
            Tensor pp_res_in{}, pp_pre_in{};
            if (is_first) {
                if (!state.any_gpu_prev) {
                    ops::resolve_prev_tokens(b.view.anchors, b.ltok_t, b.view.table_rows,
                                             b.view.use_gpu_prev, tok_b, exec);
                }
                if (has_pp) {
                    pp_res_in = Tensor(g_pp_res_in.memory_span(), DType::BF16, {H, S, B});
                    pp_pre_in = Tensor(g_pp_pre_in.memory_span(), DType::FP32, {S, B});
                    if (!st.stage_rt->is_first_stage()) {
                        const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(),
                                                               pp_pre_in.memory_span()};
                        st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec,
                                                                exec);
                    }
                }
            }

            Tensor norm_b(g_norm_h.memory_span(), DType::BF16, {H, B});
            Tensor dspark_b = (st.dspark_exec != nullptr && g_dspark_cap.data != nullptr)
                                  ? Tensor(g_dspark_cap.memory_span(), DType::BF16, {nt * H, B})
                                  : Tensor{};
            Tensor pp_res_out =
                has_pp ? Tensor(g_pp_res_out.memory_span(), DType::BF16, {H, S, B}) : Tensor{};
            Tensor pp_pre_out =
                has_pp ? Tensor(g_pp_pre_out.memory_span(), DType::FP32, {S, B}) : Tensor{};

            const common::DecodeGraphKey suf_key{static_cast<std::uint32_t>(B), 1U,
                                                 common::GraphPhaseKind::SplitBody,
                                                 static_cast<std::int32_t>(seg_idx), false};
            const ResidualContinuation* c_in = is_first ? nullptr : &state.cont;
            auto suf_fn                      = [&]() {
                auto sc = ws.scope();
                BatchedTextStepInput bin{};
                if (is_first) { bin.token_ids = tok_b.view({1, B}); }
                bin.positions               = b.view.positions;
                bin.valid_columns           = b.view.live_rows;
                bin.table_rows              = b.view.table_rows;
                bin.ctx                     = &b.ctx_views;
                bin.state                   = b.view.state(b.ctx_views);
                bin.encoder_swa_valid_floor = b.view.encoder_swa_valid_floor;
                bin.decoder_swa_valid_floor = b.view.decoder_swa_valid_floor;
                if (eng_slot < bin.engram.staged_rows.size() && staged_eng.data != nullptr) {
                    bin.engram.staged_rows[eng_slot] = staged_eng;
                }
                bin.external_residual_in      = pp_res_in;
                bin.external_pre_mix_in       = pp_pre_in;
                bin.external_residual_out     = pp_res_out;
                bin.external_pre_mix_out      = pp_pre_out;
                bin.dspark_features_out       = dspark_b;
                bin.microbatch_id             = cmd.microbatch_id;
                bin.slot_tokens               = b.collective_slot_tokens;
                bin.encoder_domain_max_tokens = b.encoder_domain_max_tokens;
                bin.decoder_domain_max_tokens = b.decoder_domain_max_tokens;
                bin.moe_regime                = b.moe_regime;
                bin.graph_capture_mode        = b.use_graph;
                st.text_exec->forward_batched_segment(seg_idx, bin, c_in, nullptr, norm_b, ws,
                                                      exec);
                run_decode_post_trunk_state(b, dspark_b, ws, exec);
            };
            if (b.use_graph) {
                (void)st.graph_suite.run_phase(suf_key, exec, suf_fn);
            } else {
                suf_fn();
            }
            st.engram_driver->mark_consumed(ctx.flight_slot, exec);

            if (has_pp && !st.stage_rt->is_last_stage()) {
                const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                            pp_pre_out.const_memory_span()};
                st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
            }
            return finish_decode_after_body(ctx, state.si, b);
        }
    }

    // 5. SpeculativeVerify single-graph (Device, Host T <= 64, or 1-slot PP4 stage)
    if (pe.phase == PendingEngramPhase::WaitingBothSpec) {
        const bool single_slot  = (st.owned_engram_slots.size() == 1U);
        const std::size_t slot0 = st.owned_engram_slots[0];
        if (!pe.layer0_consumed) {
            if (auto l0 = st.engram_driver->try_consume_layer(ctx.flight_slot, 0U)) {
                pe.staged_layers[slot0] = stage_engram_layer(slot0, *l0, pe.binding.T, exec);
                pe.layer0_consumed      = true;
                if (single_slot) { pe.layer1_consumed = true; }
            }
        }
        if (!single_slot && pe.layer0_consumed && !pe.layer1_consumed) {
            const std::size_t slot1 = st.owned_engram_slots[1];
            if (auto l1 = st.engram_driver->try_consume_layer(ctx.flight_slot, 1U)) {
                pe.staged_layers[slot1] = stage_engram_layer(slot1, *l1, pe.binding.T, exec);
                pe.layer1_consumed      = true;
            }
        }
        if (!pe.layer0_consumed || !pe.layer1_consumed) { return StepSubmitStatus::InProgress; }

        PendingEngramState state = std::move(pe);
        pe.phase                 = PendingEngramPhase::None;
        run_spec_target_unified(cmd, state.binding, state.staged_layers, ws, exec);
        st.engram_driver->mark_consumed(ctx.flight_slot, exec);
        return finish_spec_after_target(ctx, state.si, state.binding);
    }

    // 6. SpeculativeVerify multi-segment Engram graph (Disk or Host T > 64):
    //    PP=1: Seg 0 [L0] (immediate, overlaps L1 NVMe) -> Seg 1 [L1..13] -> Seg 2 [L14..39]
    if (pe.phase == PendingEngramPhase::SpecNextSeg) {
        const std::size_t seg_count = st.text_exec->engram_segment_count();
        while (pe.next_seg < seg_count) {
            const std::size_t seg_idx = pe.next_seg;
            const auto& seg           = st.text_exec->engram_segment(seg_idx);
            const bool is_first       = (seg_idx == 0U);
            const bool is_last        = (seg_idx + 1U == seg_count);

            Tensor staged_eng{};
            std::uint32_t eng_slot = UINT32_MAX;
            if (seg.required_engram_idx != UINT32_MAX) {
                auto lv = st.engram_driver->try_consume_layer(ctx.flight_slot,
                                                              seg.required_engram_idx);
                if (!lv.has_value()) { return StepSubmitStatus::InProgress; }
                eng_slot   = st.owned_engram_slots[seg.required_engram_idx];
                staged_eng = stage_engram_layer(eng_slot, *lv, pe.binding.T, exec);
            }

            if (!is_last) {
                const ResidualContinuation* c_in = is_first ? nullptr : &pe.cont;
                run_spec_target_segment(cmd, pe.binding, seg_idx, eng_slot, staged_eng, c_in,
                                        &pe.cont, ws, exec);
                ++pe.next_seg;
                st.engram_driver->progress();
                continue;
            }

            PendingEngramState state         = std::move(pe);
            pe.phase                         = PendingEngramPhase::None;
            const ResidualContinuation* c_in = is_first ? nullptr : &state.cont;
            run_spec_target_segment(cmd, state.binding, seg_idx, eng_slot, staged_eng, c_in,
                                    nullptr, ws, exec);
            st.engram_driver->mark_consumed(ctx.flight_slot, exec);
            return finish_spec_after_target(ctx, state.si, state.binding);
        }
    }

    return StepSubmitStatus::Completed;
}

void DeepSeekV41StepExecutor::on_cancel_step(std::uint32_t flight_slot) noexcept {
    if (st.engram_driver) { st.engram_driver->cancel(flight_slot); }
    if (flight_slot < pending_engram.size()) {
        pending_engram[flight_slot].phase = PendingEngramPhase::None;
    }
    if (flight_slot < pending_decisions.size()) {
        pending_decisions[flight_slot].active = false;
    }
}

std::optional<model::DecisionNeeded>
DeepSeekV41StepExecutor::poll_decision(const model::StepCommand& command, std::uint64_t /*now_ns*/) {
    if (command.flight_slot >= pending_decisions.size()) { return std::nullopt; }
    const auto& pd = pending_decisions[command.flight_slot];
    if (!pd.active || pd.step_id != command.step_id) { return std::nullopt; }

    if (!is_token_authority() || !command.needs_local_decision()) return std::nullopt;
    model::DecisionNeeded dn{};
    dn.step_id     = command.step_id;
    dn.flight_slot = command.flight_slot;
    dn.replica_id  = command.replica_id;
    dn.stage       = pd.stage;

    if (pd.stage == model::DecisionStage::DraftProposal) {
        if (is_token_authority() && !proposal_ready_events[command.flight_slot].ready()) {
            return std::nullopt;
        }
        const std::int32_t K = pd.binding.W - 1;
        const auto* h_drafts =
            reinterpret_cast<const std::int32_t*>(slot_draft_readback_pinned[command.flight_slot].data());
        dn.requests.reserve(command.work.size());
        for (std::size_t i = 0U; i < command.work.size(); ++i) {
            model::SequenceDecisionRequest req{};
            req.request_id = command.work[i].request_id;
            req.seq_id     = command.work[i].seq_id;
            if (is_token_authority() && K > 0) {
                const std::int32_t k_bud = std::min<std::int32_t>(
                    static_cast<std::int32_t>(command.work[i].draft_budget), K);
                req.proposed_drafts.assign(h_drafts + i * static_cast<std::size_t>(K),
                                           h_drafts + i * static_cast<std::size_t>(K) + k_bud);
            }
            dn.requests.push_back(std::move(req));
        }
    } else {
        dn.requests.reserve(command.work.size());
        for (const auto& w : command.work) {
            dn.requests.push_back(model::SequenceDecisionRequest{w.request_id, w.seq_id, {}});
        }
    }
    return dn;
}

StepSubmitStatus DeepSeekV41StepExecutor::on_decision_batch(const GpuDecisionContext& ctx) {
    auto& pd = pending_decisions.at(ctx.flight_slot);
    if (!pd.active || pd.step_id != ctx.command.step_id) { return StepSubmitStatus::Completed; }
    if (!pd.binding.decisions.collect(ctx.batch)) return StepSubmitStatus::AwaitingDecision;
    PendingDecisionState state = std::move(pd);
    pd.active                  = false;

    if (state.binding.decisions.aborted) {
        slot_had_output[ctx.flight_slot]    = false;
        slot_output_layout[ctx.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    auto& b          = state.binding;
    const bool spec  = (state.stage == model::DecisionStage::DraftProposal);
    st.step_meta->stage_decision(ctx.command.work, b.view, b.sampling_stage, b.decisions.replies,
                                 ctx.flight_slot, ctx.compute_stream);

    if (spec) {
        run_spec_decision_stage(b, ctx.workspace, ctx.compute_stream);
    } else {
        run_decode_split_head(state.sync_info, b, ctx.workspace, ctx.compute_stream);
    }
    slot_had_output[ctx.flight_slot] =
        (st.weights->owns_output_head && !b.is_zero_src && b.B_act > 0);
    enqueue_batched_output_d2h(ctx.flight_slot, b, ctx.output_staging, ctx.compute_stream);
    return StepSubmitStatus::Completed;
}

std::vector<model::SequenceStepOutput>
DeepSeekV41StepExecutor::decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) {
    std::vector<model::SequenceStepOutput> out;
    if (!slot_had_output[cmd.flight_slot] || !st.weights->owns_output_head) { return out; }
    const auto sl = slot_output_layout[cmd.flight_slot];
    if (sl.rows <= 0) { return out; }

    const auto* toks = reinterpret_cast<const TokenId*>(staging.data + sl.tok_off);
    const auto* cnts =
        sl.has_counts ? reinterpret_cast<const std::int32_t*>(staging.data + sl.cnt_off) : nullptr;
    const auto is_eos = [&](TokenId tid) {
        return std::find(st.model_cfg.eos_token_ids.begin(), st.model_cfg.eos_token_ids.end(),
                         tid) != st.model_cfg.eos_token_ids.end();
    };

    if (is_ragged_step(cmd)) {
        std::int32_t out_row = 0;
        for (const auto& w : cmd.work) {
            if (!w.sample) { continue; }
            if (out_row >= sl.rows) { break; }
            model::SequenceStepOutput so{};
            so.request_id = w.request_id;
            so.seq_id     = w.seq_id;
            const TokenId tid = toks[out_row];
            so.generated_tokens.push_back(tid);
            so.hit_eos = !w.sampling.ignore_eos && is_eos(tid);
            if (w.sampling.return_logprobs && sl.has_logprobs) {
                so.token_logprobs.push_back(common::unpack_token_logprob(
                    w, sl, staging, static_cast<std::size_t>(out_row), tid));
            }
            out.push_back(std::move(so));
            ++out_row;
        }
        return out;
    }

    const std::size_t n_rows = std::min<std::size_t>(cmd.work.size(), static_cast<std::size_t>(sl.rows));
    out.reserve(n_rows);
    for (std::size_t i = 0U; i < n_rows; ++i) {
        const auto& w = cmd.work[i];
        model::SequenceStepOutput so{};
        so.request_id = w.request_id;
        so.seq_id     = w.seq_id;
        if (sl.has_counts && cnts != nullptr) {
            const std::int32_t c = std::clamp<std::int32_t>(cnts[i], 0, sl.width);
            so.proposed_drafts   = w.draft_budget;
            so.accepted_drafts   = (c > 0) ? static_cast<std::uint32_t>(c - 1) : 0U;
            for (std::int32_t j = 0; j < c; ++j) {
                const std::size_t flat = i * static_cast<std::size_t>(sl.width) +
                                         static_cast<std::size_t>(j);
                const TokenId tid = toks[flat];
                so.generated_tokens.push_back(tid);
                if (w.sampling.return_logprobs && sl.has_logprobs) {
                    so.token_logprobs.push_back(
                        common::unpack_token_logprob(w, sl, staging, flat, tid));
                }
                if (!w.sampling.ignore_eos && is_eos(tid)) {
                    so.hit_eos = true;
                    break;
                }
            }
        } else {
            const TokenId tid = toks[i];
            so.generated_tokens.push_back(tid);
            so.hit_eos = !w.sampling.ignore_eos && is_eos(tid);
            if (w.sampling.return_logprobs && sl.has_logprobs) {
                so.token_logprobs.push_back(common::unpack_token_logprob(w, sl, staging, i, tid));
            }
        }
        out.push_back(std::move(so));
    }
    return out;
}

} // namespace ninfer::models::deepseek_v41
