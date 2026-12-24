#include "glm5next/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::models::glm5next {
namespace {

void broadcast_tensor_if_needed(comm::CollectiveGroup* group, Tensor& t,
                                const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || !t.data || t.numel() <= 0) { return; }
    group->enqueue({comm::Collective::Broadcast, t.dtype, static_cast<std::size_t>(t.numel()),
                    comm::Reduction::Sum, 0U},
                   t.const_memory_span(), t.memory_span(), &exec);
}

} // namespace

void Glm5NextStepExecutor::execute_zero_source_non_spec(const GpuStepContext& ctx,
                                                        const EnvelopeSyncInfo& si) {
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);

    RaggedTextStepInput rin{};
    rin.slot_tokens        = std::max<std::int32_t>(1, si.max_tokens);
    rin.moe_regime         = si.domain_any_ragged ? comm::MoeRegime::Prefill : comm::MoeRegime::Decode;
    rin.microbatch_id      = cmd.microbatch_id;
    rin.graph_capture_mode = false;
    rin.zero_source        = true;
    Tensor dummy_h{};
    st.text_exec->forward_ragged(rin, dummy_h, ws, exec);

    if (st.weights.owns_lm_head && st.mtp_exec != nullptr && si.coupled && si.max_mtp_pairs > 0) {
        st.mtp_exec->materialize_history_zero_source(si.max_mtp_pairs, ws, exec);
    }

    if (st.weights.owns_lm_head && vtp_replicas > 1U && si.max_samp > 0) {
        auto sc      = ws.scope();
        Tensor zh    = ws.alloc_tensor(DType::BF16, {H, si.max_samp});
        Tensor zpos  = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zlive = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zout  = ws.alloc_tensor(DType::I32, {si.max_samp});
        zero_device_bytes_kernel_async(zh.memory_span(), exec);
        zero_device_bytes_kernel_async(zpos.memory_span(), exec);
        zero_device_bytes_kernel_async(zlive.memory_span(), exec);
        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            ws.alloc_bytes(static_cast<std::size_t>(si.max_samp) * sizeof(ops::SamplingConfig))
                .data);
        if (si.domain_any_ms) {
            zero_device_bytes_kernel_async(
                MemorySpan{const_cast<std::byte*>(reinterpret_cast<const std::byte*>(sc_dev)),
                           static_cast<std::size_t>(si.max_samp) * sizeof(ops::SamplingConfig),
                           MemoryKind::Device, st.config.device_id},
                exec);
        }
        const auto lp = make_batched_logprob_outputs(si.max_samp, 1, si.domain_any_lp);
        st.vocab_exec->sample_step(zh, st.weights.output_head.weight,
                                   si.domain_any_ms ? sc_dev : nullptr, zpos, zlive, Tensor{},
                                   Tensor{}, !si.domain_any_ms, ops::SamplePurpose::Prefill, zout,
                                   Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);
    }
    slot_had_output[cmd.flight_slot]    = false;
    slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
}

StepSubmitStatus Glm5NextStepExecutor::execute_ragged(const GpuStepContext& ctx,
                                                      const EnvelopeSyncInfo& si) {
    sync_background_state_work(ctx.compute_stream);
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    if (cmd.work.empty()) {
        slot_had_output[cmd.flight_slot]    = false;
        slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    // Pipeline slot ownership is independent of the engine's P+2 flight IDs.
    // On a middle stage send and receive share the ordered pipeline stream.
    const auto slot = st.next_pp_slot;
    if (st.direct_prefill) {
        st.next_pp_slot ^= 1U;
        const auto& pipe = *st.comm_bindings.pipeline_exec;
        if (st.pp_prev_link) {
            if (st.shared_ws_used) st.pp_prev_link->release_receive(0, exec);
            st.pp_prev_link->begin_frame(slot, exec, pipe);
        }
        st.shared_ws_used = false;
        if (st.pp_next_link) st.pp_next_link->begin_frame(slot, exec, pipe);
    }
    auto& ws = slot ? st.pp_alternate_arena : ctx.workspace;
    auto frame_scope = ws.scope();
    // Peer writes into this frame may already be in flight. History uploads
    // use a separate region and cannot alias the receiving residual.
    prepare_penalty_rows(cmd.work, st.direct_prefill ? st.pp_seed_arena : ws, exec);

    std::span<const model::SequenceStepWork> work_span(cmd.work);

    Tensor tcnt_t(st.token_counts_dev.span(), DType::I32,
                  {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs});

    Glm5NextStageOptions sopts{};
    sopts.token_counts = tcnt_t;
    sopts.captures     = cmd.spec_capture_targets;
    sopts.flight_slot  = cmd.flight_slot;

    auto view = st.step_meta->stage_ragged(work_span, exec, sopts);

    Glm5NextVisionChunk vis_chunk{};
    if (st.vision_runner) {
        vis_chunk = st.vision_runner->prepare(work_span,
                                              st.slot_vision_cols_pinned[cmd.flight_slot].span(),
                                              ws, exec);
        if (rid.pp.size > 1U && st.config.speculative == model::SpeculativeKind::Mtp &&
            vis_chunk.history.features.data != nullptr) {
            const auto& pipeline = *st.comm_bindings.pipeline_exec;
            pp_ctrl_ev_a.record(exec);
            pp_ctrl_ev_a.wait(pipeline);
            broadcast_tensor_if_needed(st.pp_prev_group, vis_chunk.history.features, pipeline);
            broadcast_tensor_if_needed(st.pp_next_group, vis_chunk.history.features, pipeline);
            pp_ctrl_ev_b.record(pipeline);
            pp_ctrl_ev_b.wait(exec);
        }
    }

    const auto ctx_views = bind_glm5next_context(st.ctx_layout, arena_span(ctx.device_arena),
                                                 ctx.aux_pool, local_cp_rank, local_cp_size);
    const std::int32_t N           = view.tokens;
    const std::int32_t slot_tokens = si.coupled ? std::max(N, si.max_tokens) : N;

    common::dflash::DFlashRaggedRelayWindow relay_win{};
    if (st.dflash_relay.active) {
        std::vector<std::int32_t> h_cu;
        h_cu.reserve(work_span.size() + 1U);
        h_cu.push_back(0);
        std::int32_t cur = 0;
        for (const auto& w : work_span) {
            cur += static_cast<std::int32_t>(w.input_tokens.size());
            h_cu.push_back(cur);
        }
        relay_win = common::dflash::plan_dflash_ragged_relay_window(st.dflash_relay, h_cu,
                                                                    view.max_seqlen);
    }

    const auto relay_dev_win =
        st.dflash_relay.active
            ? common::dflash::bind_dflash_ragged_relay_device_window(
                  relay_win, view.ragged(), st.weights.owns_lm_head, ws, exec)
            : common::dflash::DFlashRaggedRelayDeviceWindow{};

    Tensor dflash_relay_buf{};
    if (st.dflash_relay.needs_relay_buffer()) {
        dflash_relay_buf = ws.alloc_tensor(
            DType::BF16,
            {H, relay_win.total_tokens, static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)});
    }
    Tensor norm_h = st.weights.owns_lm_head ? ws.alloc_tensor(DType::BF16, {H, N}) : Tensor{};
    Tensor mtp_cond =
        (st.weights.owns_lm_head && st.mtp_exec != nullptr)
            ? ws.alloc_tensor(DType::BF16, {H, N})
            : Tensor{};
    Tensor dflash_cap{};
    if (st.weights.owns_lm_head && st.dflash_exec != nullptr &&
        !st.model_cfg.dflash.target_layer_ids.empty()) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        dflash_cap = ws.alloc_tensor(
            DType::BF16, {nt * H, st.dflash_relay.active ? relay_win.total_tokens : N});
    }

    RaggedTextStepInput rin{};
    rin.token_ids            = view.token_ids;
    rin.batch                = view.ragged();
    rin.main_latent          = ctx_views.main_latent;
    rin.main_index           = ctx_views.main_index;
    rin.state                = view.state(ctx_views);
    rin.vision_features      = vis_chunk.main.features;
    rin.vision_dst_cols      = vis_chunk.main.columns;
    rin.mtp_conditioning_out = mtp_cond;
    rin.dflash_features_out  = dflash_cap;
    rin.dflash_relay_buf     = dflash_relay_buf;
    rin.dflash_relay_window  = relay_dev_win.clipped ? &relay_dev_win : nullptr;
    rin.microbatch_id        = cmd.microbatch_id;
    rin.slot_tokens          = slot_tokens;
    // Note: forward_ragged saves StateImage::sample_hidden on owns_lm_head and leaves
    // StateImage::mtp_conditioning untouched when mtp_conditioning_out is bound.
    st.text_exec->forward_ragged(rin, norm_h, ws, exec);

    if (!st.weights.owns_lm_head) {
        slot_had_output[cmd.flight_slot]    = false;
        slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    if (st.mtp_exec != nullptr && mtp_cond.data != nullptr) {
        MtpHistoryInput min{};
        min.conditioning    = mtp_cond;
        min.vision_features = vis_chunk.history.features;
        min.vision_columns  = vis_chunk.history.columns;
        min.slot_tokens     = si.coupled ? std::max(view.pairs, si.max_mtp_pairs) : view.pairs;
        st.mtp_exec->materialize_history_ragged(view, ctx_views, min, ws, exec);
    }

    const ops::RaggedBatchView* dflash_batch_override =
        relay_dev_win.clipped ? &relay_dev_win.clipped_batch : nullptr;
    const std::span<const std::int32_t> dflash_cu_override =
        relay_dev_win.clipped ? std::span<const std::int32_t>(relay_win.clipped_cu)
                              : std::span<const std::int32_t>{};

    const bool materialize_draft = (st.dflash_exec != nullptr && dflash_cap.data != nullptr);
    std::vector<std::int32_t> draft_offsets;
    if (materialize_draft && dflash_batch_override == nullptr && view.batch > 1 &&
        view.max_seqlen > static_cast<int>(st.ctx_layout.dflash_swa_capacity)) {
        draft_offsets.reserve(static_cast<std::size_t>(view.batch) + 1U);
        draft_offsets.push_back(0);
    }

    // Collect rows that request output sampling on this step.
    std::vector<std::int32_t> h_samp_cols;
    std::vector<std::int32_t> h_samp_rows;
    std::vector<std::int32_t> h_samp_pos;
    std::vector<std::int32_t> h_samp_live;
    std::vector<std::int32_t> h_samp_view_idx;
    std::int32_t tok_cursor = 0;
    std::int32_t view_idx   = 0;
    for (const auto& w : cmd.work) {
        const std::int32_t len = (w.kind == model::SequenceWorkKind::Prefill)
                                     ? static_cast<std::int32_t>(w.input_tokens.size())
                                     : 1;
        if (w.sample && len > 0) {
            h_samp_cols.push_back(tok_cursor + len - 1);
            h_samp_rows.push_back(static_cast<std::int32_t>(w.table_row));
            h_samp_pos.push_back(static_cast<std::int32_t>(w.token_offset) + len - 1);
            h_samp_live.push_back(1);
            h_samp_view_idx.push_back(view_idx);
        }
        tok_cursor += len;
        if (!draft_offsets.empty()) { draft_offsets.push_back(tok_cursor); }
        ++view_idx;
    }

    if (materialize_draft) {
        const ops::RaggedBatchView df_batch =
            dflash_batch_override != nullptr ? *dflash_batch_override : view.ragged();
        const std::span<const std::int32_t> df_cu =
            dflash_batch_override != nullptr ? dflash_cu_override
                                             : std::span<const std::int32_t>(draft_offsets);
        st.dflash_exec->materialize_ragged(dflash_cap, df_batch, view.state(ctx_views), nullptr, ws,
                                           exec, df_cu);
    }

    const std::int32_t B_samp = static_cast<std::int32_t>(h_samp_cols.size());
    const std::int32_t B_eff =
        (si.coupled && vtp_replicas > 1U) ? std::max(B_samp, si.max_samp) : B_samp;

    slot_had_output[cmd.flight_slot] = (B_samp > 0);
    if (B_samp <= 0) { slot_output_layout[cmd.flight_slot] = OutputStagingLayout{}; }
    if (B_eff <= 0) { return StepSubmitStatus::Completed; }

    if (B_eff > B_samp) {
        h_samp_cols.resize(static_cast<std::size_t>(B_eff), -1);
        h_samp_rows.resize(static_cast<std::size_t>(B_eff), 0);
        h_samp_pos.resize(static_cast<std::size_t>(B_eff), 0);
        h_samp_live.resize(static_cast<std::size_t>(B_eff), 0);
    }

    auto ssc                     = ws.scope();
    const std::size_t vec_bytes  = static_cast<std::size_t>(B_eff) * sizeof(std::int32_t);
    const std::size_t pack_bytes = 4U * vec_bytes;
    auto& samp_pin               = slot_ragged_samp_pinned[cmd.flight_slot];
    if (samp_pin.size() < pack_bytes) {
        throw std::logic_error("glm5next: ragged sampling metadata exceeds planned capacity");
    }
    auto* p_base = reinterpret_cast<std::int32_t*>(samp_pin.data());
    std::memcpy(p_base + 0 * B_eff, h_samp_cols.data(), vec_bytes);
    std::memcpy(p_base + 1 * B_eff, h_samp_rows.data(), vec_bytes);
    std::memcpy(p_base + 2 * B_eff, h_samp_pos.data(), vec_bytes);
    std::memcpy(p_base + 3 * B_eff, h_samp_live.data(), vec_bytes);
    MemorySpan d_pack = ws.alloc_bytes(pack_bytes);
    copy_bytes_async(d_pack, samp_pin.span().subspan(0, pack_bytes), exec);
    Tensor d_scols(d_pack.subspan(0U * vec_bytes, vec_bytes), DType::I32, {B_eff});
    Tensor d_srows(d_pack.subspan(1U * vec_bytes, vec_bytes), DType::I32, {B_eff});
    Tensor d_spos(d_pack.subspan(2U * vec_bytes, vec_bytes), DType::I32, {B_eff});
    Tensor d_slive(d_pack.subspan(3U * vec_bytes, vec_bytes), DType::I32, {B_eff});

    Tensor samp_h = ws.alloc_tensor(DType::BF16, {H, B_eff});
    if (B_samp > 0) {
        Tensor norm_3d(norm_h.memory_span(), DType::BF16, {H, 1, N});
        Tensor sh_3d(samp_h.memory_span(), DType::BF16, {H, 1, B_eff});
        ops::gather_batch_rows(norm_3d, d_scols, sh_3d, exec);
    } else {
        zero_device_bytes_kernel_async(samp_h.memory_span(), exec);
    }

    bool any_ms = view.sampling_flags.any_masked_or_stochastic;
    bool any_lp = view.sampling_flags.any_logprobs;
    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    if (si.coupled && si.domain_any_lp) { any_lp = true; }
    const std::int32_t eff_top_lp = any_lp ? view.sampling_flags.max_top_logprobs : 0;

    // Select per-sampled-row SamplingConfig array when B_samp < view.batch or B_eff > view.batch.
    const ops::SamplingConfig* sc_ptr = view.sampling_configs;
    if (any_ms || any_lp) {
        const bool identity_map = (B_samp == view.batch && B_eff == B_samp);
        if (!identity_map) {
            const std::size_t sc_sz = sizeof(ops::SamplingConfig);
            MemorySpan compact_sc   = ws.alloc_bytes(static_cast<std::size_t>(B_eff) * sc_sz);
            zero_device_bytes_kernel_async(compact_sc, exec);
            const auto* src_base = reinterpret_cast<const std::byte*>(view.sampling_configs);
            for (std::int32_t bi = 0; bi < B_samp; ++bi) {
                const std::size_t src_off = static_cast<std::size_t>(h_samp_view_idx[bi]) * sc_sz;
                copy_bytes_async(
                    compact_sc.subspan(static_cast<std::size_t>(bi) * sc_sz, sc_sz),
                    ConstMemorySpan{src_base + src_off, sc_sz, MemoryKind::Device,
                                    st.config.device_id},
                    exec);
            }
            sc_ptr = reinterpret_cast<const ops::SamplingConfig*>(compact_sc.data);
        }
    }

    Tensor sout_t = ws.alloc_tensor(DType::I32, {B_eff});
    const auto lp = make_batched_logprob_outputs(B_eff, 1, any_lp, eff_top_lp);
    st.vocab_exec->sample_step(samp_h, st.weights.output_head.weight,
                               (any_ms || any_lp) ? sc_ptr : nullptr, d_spos, d_slive, Tensor{},
                               Tensor{}, !(any_ms || any_lp), ops::SamplePurpose::Prefill, sout_t,
                               Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);

    if (B_samp > 0) {
        Tensor tcnt_opt =
            view.sampling_flags.any_penalties
                ? Tensor(st.token_counts_dev.span(), DType::I32,
                         {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs})
                : Tensor{};
        Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
        ops::commit_row_tokens(sout_t, Tensor{}, d_srows, d_slive, ltok_t, tcnt_opt, Tensor{},
                               Tensor{}, exec);

        const auto sl = OutputStagingLayout::compute(B_samp, 1, false, any_lp, eff_top_lp);
        slot_output_layout[cmd.flight_slot] = sl;
        copy_bytes_async(ctx.output_staging.subspan(sl.tok_off, sl.tok_bytes),
                         sout_t.const_memory_span().subspan(0, sl.tok_bytes), exec);
        if (sl.has_logprobs) {
            copy_bytes_async(ctx.output_staging.subspan(sl.slp_off, sl.slp_bytes),
                             g_sampled_logprobs.const_memory_span().subspan(0, sl.slp_bytes), exec);
            if (sl.tid_bytes > 0U) {
                copy_bytes_async(ctx.output_staging.subspan(sl.tid_off, sl.tid_bytes),
                                 g_top_token_ids.const_memory_span().subspan(0, sl.tid_bytes),
                                 exec);
                copy_bytes_async(ctx.output_staging.subspan(sl.tlp_off, sl.tlp_bytes),
                                 g_top_logprobs.const_memory_span().subspan(0, sl.tlp_bytes), exec);
            }
        }
    }
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::glm5next
