#include "qwen4/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace ninfer::models::qwen4 {
namespace {

void broadcast_tensor_if_needed(comm::CollectiveGroup* group, Tensor& t, const ExecutionView& exec) {
    if (group == nullptr || group->size() <= 1U || !t.data || t.numel() <= 0) { return; }
    group->enqueue({comm::Collective::Broadcast, t.dtype, static_cast<std::size_t>(t.numel()),
                    comm::Reduction::Sum, 0},
                   t.const_memory_span(), t.memory_span(), &exec);
}

} // namespace

void Qwen4StepExecutor::execute_zero_source_non_spec(const GpuStepContext& ctx,
                                                     const EnvelopeSyncInfo& si) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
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
        auto sc       = ws.scope();
        Tensor zh     = ws.alloc_tensor(DType::BF16, {H, si.max_samp});
        Tensor zpos   = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zlive  = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zout   = ws.alloc_tensor(DType::I32, {si.max_samp});
        zero_device_bytes_kernel_async(zh.memory_span(), exec);
        zero_device_bytes_kernel_async(zpos.memory_span(), exec);
        zero_device_bytes_kernel_async(zlive.memory_span(), exec);
        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            ws.alloc_bytes(static_cast<std::size_t>(si.max_samp) * sizeof(ops::SamplingConfig)).data);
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
                                   Tensor{}, !si.domain_any_ms, ops::kSamplePurposePrefill, zout,
                                   Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);
    }
    slot_had_output[cmd.flight_slot]    = false;
    slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
}

StepSubmitStatus Qwen4StepExecutor::execute_ragged(const GpuStepContext& ctx,
                                                   const EnvelopeSyncInfo& si) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    const auto& rid  = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    if (cmd.work.empty()) {
        slot_had_output[cmd.flight_slot]    = false;
        slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    prepare_penalty_rows(cmd.work, ctx.workspace, exec);

    std::span<const model::SequenceStepWork> work_span(cmd.work);

    const bool is_vis_producer =
        (st.weights.owns_embedding && rid.tp.rank == 0U && rid.pcp.rank == 0U &&
         st.config.enable_vision && st.model_cfg.vision.has_value());

    Tensor tcnt_t(st.token_counts_dev.span(), DType::I32,
                  {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs});

    Qwen4StageOptions sopts{};
    sopts.vision       = is_vis_producer ? &st.vision_store : nullptr;
    sopts.token_counts = tcnt_t;
    sopts.captures     = cmd.spec_capture_targets;
    sopts.flight_slot  = cmd.flight_slot;

    auto view = st.step_meta->stage_ragged(work_span, exec, sopts);

    bool any_mrope = false;
    for (const auto& w : work_span) {
        if (w.mrope.enabled || !w.multimodal_slices.empty()) {
            any_mrope = true;
            break;
        }
    }
    if (any_mrope && st.weights.owns_embedding) {
        broadcast_tensor_if_needed(st.comm_bindings.tp_group, view.rope_positions, exec);
        broadcast_tensor_if_needed(st.comm_bindings.tp_group, view.previous_rope, exec);
        broadcast_tensor_if_needed(st.comm_bindings.pcp_group, view.rope_positions, exec);
        broadcast_tensor_if_needed(st.comm_bindings.pcp_group, view.previous_rope, exec);
    }

    Qwen4VisionChunk vis_chunk{};
    if (st.vision_runner) {
        vis_chunk = st.vision_runner->prepare(work_span,
                                              st.slot_vision_cols_pinned[cmd.flight_slot].span(),
                                              ws, exec);
        if (rid.pp.size > 1 && st.config.speculative == model::SpeculativeKind::Mtp &&
            vis_chunk.history.features.data) {
            const auto& pipeline = *st.comm_bindings.pipeline_exec;
            pp_ctrl_ev_a.record(exec);
            pp_ctrl_ev_a.wait(pipeline);
            broadcast_tensor_if_needed(st.pp_prev_group, vis_chunk.history.features, pipeline);
            broadcast_tensor_if_needed(st.pp_next_group, vis_chunk.history.features, pipeline);
            pp_ctrl_ev_b.record(pipeline);
            pp_ctrl_ev_b.wait(exec);
        }
    }

    const auto ctx_views =
        bind_qwen4_context(st.ctx_layout, arena_span(ctx.device_arena), ctx.aux_pool, local_cp_rank);
    const std::int32_t N = view.tokens;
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

    const bool use_async_ple = (st.ple_driver != nullptr && st.ple_driver->requires_handoff());
    if (use_async_ple) {
        // Launch background Host/Disk PLE preparation overlapped with Layer 0 GPU prefix!
        std::vector<std::uint32_t> seg_offsets;
        std::vector<ple::TokenTail> ple_tails;
        std::vector<TokenId> flat_ids;
        const bool claimed = work_span.size() == 1 &&
                             st.ple_driver->try_claim(cmd.flight_slot, work_span.front());
        if (!claimed) {
            seg_offsets.reserve(work_span.size() + 1U);
            ple_tails.reserve(work_span.size());
            flat_ids.reserve(static_cast<std::size_t>(N));
            seg_offsets.push_back(0U);
            for (const auto& w : work_span) {
                if (w.ngram_history_ids.size() == 2U) {
                    ple_tails.push_back({w.ngram_history_ids[0], w.ngram_history_ids[1]});
                } else {
                    ple_tails.push_back({-1, -1});
                }
                for (const TokenId tid : w.input_tokens) { flat_ids.push_back(tid); }
                seg_offsets.push_back(static_cast<std::uint32_t>(flat_ids.size()));
            }
        }
        // Preserve vision history embeddings outside ctx.workspace if MTP needs them after Suffix.
        bool has_vis_hist   = false;
        std::int32_t vh_cnt = 0;
        if (st.mtp_exec != nullptr && st.weights.owns_lm_head &&
            vis_chunk.history.features.data != nullptr && vis_chunk.history.columns.data != nullptr) {
            vh_cnt = vis_chunk.history.columns.ne[0];
            if (vh_cnt > 0) {
                const std::size_t fbytes = vis_chunk.history.features.bytes();
                const std::size_t cbytes = vis_chunk.history.columns.bytes();
                if (ple_vis_hist_dev.size() < fbytes) {
                    throw std::logic_error("ple_vis_hist_dev exceeds planned capacity");
                }
                if (ple_vis_cols_dev.size() < cbytes) {
                    throw std::logic_error("ple_vis_cols_dev exceeds planned capacity");
                }
                copy_bytes_async(ple_vis_hist_dev.span().subspan(0, fbytes),
                                 vis_chunk.history.features.const_memory_span(), exec);
                copy_bytes_async(ple_vis_cols_dev.span().subspan(0, cbytes),
                                 vis_chunk.history.columns.const_memory_span(), exec);
                has_vis_hist = true;
            }
        }

        const bool has_df_cap =
            st.dflash_relay.active
                ? (st.dflash_relay.needs_relay_buffer() && ple_dflash_cap_dev.size() > 0U)
                : (st.weights.owns_lm_head && st.dflash_exec != nullptr &&
                   !st.model_cfg.dflash.target_layer_ids.empty() && ple_dflash_cap_dev.size() > 0U);
        Tensor df_persist{};
        Tensor df_relay_persist{};
        if (has_df_cap) {
            if (st.dflash_relay.active) {
                df_relay_persist = Tensor(
                    ple_dflash_cap_dev.span(), DType::BF16,
                    {H, relay_win.total_tokens,
                     static_cast<std::int32_t>(st.dflash_relay.outgoing_slots)});
            } else {
                const std::int32_t nt =
                    static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
                df_persist = Tensor(ple_dflash_cap_dev.span(), DType::BF16, {nt * H, N});
            }
        }

        if (!claimed &&
            !st.ple_driver->begin_ragged(cmd.flight_slot, static_cast<std::uint32_t>(N),
                                          seg_offsets, ple_tails, flat_ids)) {
            // All UploadSlots are retiring behind earlier GPU consumers: defer cleanly without error!
            bool has_vis_main   = false;
            std::int32_t vm_cnt = 0;
            if (vis_chunk.main.features.data != nullptr && vis_chunk.main.columns.data != nullptr) {
                vm_cnt = vis_chunk.main.columns.ne[0];
                if (vm_cnt > 0) {
                    const std::size_t fbytes = vis_chunk.main.features.bytes();
                    const std::size_t cbytes = vis_chunk.main.columns.bytes();
                    if (ple_vis_main_dev.size() < fbytes) {
                        throw std::logic_error("ple_vis_main_dev exceeds planned capacity");
                    }
                    if (ple_vis_main_cols_dev.size() < cbytes) {
                        throw std::logic_error("ple_vis_main_cols_dev exceeds planned capacity");
                    }
                    copy_bytes_async(ple_vis_main_dev.span().subspan(0, fbytes),
                                     vis_chunk.main.features.const_memory_span(), exec);
                    copy_bytes_async(ple_vis_main_cols_dev.span().subspan(0, cbytes),
                                     vis_chunk.main.columns.const_memory_span(), exec);
                    has_vis_main = true;
                }
            }
            PendingPleState st_wait{};
            st_wait.phase                  = PendingPlePhase::WaitingSlotRagged;
            st_wait.step_id                = cmd.step_id;
            st_wait.si                     = si;
            st_wait.ragged_view            = std::move(view);
            st_wait.ragged_ctx             = ctx_views;
            st_wait.ragged_n               = N;
            st_wait.ragged_slot_tokens     = slot_tokens;
            st_wait.ragged_has_vis_main    = has_vis_main;
            st_wait.ragged_vis_main_cols   = vm_cnt;
            st_wait.ragged_has_vis_history = has_vis_hist;
            st_wait.ragged_vis_hist_cols   = vh_cnt;
            st_wait.ragged_has_dflash_cap  = has_df_cap;
            st_wait.ragged_relay_win       = std::move(relay_win);
            st_wait.ple_seg_offsets        = std::move(seg_offsets);
            st_wait.ple_tails              = std::move(ple_tails);
            st_wait.ple_flat_ids           = std::move(flat_ids);
            pending_ple[cmd.flight_slot]   = std::move(st_wait);
            return StepSubmitStatus::InProgress;
        }

        auto cont          = bind_ple_continuation(N);
        const auto dev_win = st.dflash_relay.active
                                 ? common::dflash::bind_dflash_ragged_relay_device_window(
                                       relay_win, view.ragged(), /*need_clipped_batch=*/false, ws,
                                       exec)
                                 : common::dflash::DFlashRaggedRelayDeviceWindow{};
        RaggedTextStepInput rin{};
        rin.token_ids           = view.token_ids;
        rin.positions           = view.rope_positions;
        rin.previous_rope       = view.previous_rope;
        rin.batch               = view.ragged();
        rin.main_kv             = ctx_views.main_kv;
        rin.main_qsa_index      = ctx_views.main_qsa_index;
        rin.state               = view.state(ctx_views);
        rin.vision_features     = vis_chunk.main.features;
        rin.vision_dst_cols     = vis_chunk.main.columns;
        rin.dflash_features_out = df_persist;
        rin.dflash_relay_buf    = df_relay_persist;
        rin.dflash_relay_window = dev_win.clipped ? &dev_win : nullptr;
        rin.microbatch_id       = cmd.microbatch_id;
        rin.slot_tokens         = slot_tokens;
        st.text_exec->forward_ragged_prefix(rin, cont, ws, exec);

        PendingPleState st_suf{};
        st_suf.phase                  = PendingPlePhase::RaggedSuffix;
        st_suf.step_id                = cmd.step_id;
        st_suf.si                     = si;
        st_suf.ragged_view            = std::move(view);
        st_suf.ragged_ctx             = ctx_views;
        st_suf.ragged_n               = N;
        st_suf.ragged_slot_tokens     = slot_tokens;
        st_suf.ragged_has_vis_history = has_vis_hist;
        st_suf.ragged_vis_hist_cols   = vh_cnt;
        st_suf.ragged_has_dflash_cap  = has_df_cap;
        st_suf.ragged_relay_win       = std::move(relay_win);
        st_suf.cont                   = cont;
        pending_ple[cmd.flight_slot]  = std::move(st_suf);
        return StepSubmitStatus::InProgress;
    }

    // Unified single-pass Device PLE (or non-PLE PP stage).
    const auto relay_dev_win = st.dflash_relay.active
                                   ? common::dflash::bind_dflash_ragged_relay_device_window(
                                         relay_win, view.ragged(), st.weights.owns_lm_head, ws,
                                         exec)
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
            ? ws.alloc_tensor(DType::BF16,
                              {static_cast<std::int32_t>(st.model_cfg.text.residual_width()), N})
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
    rin.positions            = view.rope_positions;
    rin.previous_rope        = view.previous_rope;
    rin.batch                = view.ragged();
    rin.main_kv              = ctx_views.main_kv;
    rin.main_qsa_index       = ctx_views.main_qsa_index;
    rin.state                = view.state(ctx_views);
    rin.vision_features      = vis_chunk.main.features;
    rin.vision_dst_cols      = vis_chunk.main.columns;
    rin.mtp_conditioning_out = mtp_cond;
    rin.dflash_features_out  = dflash_cap;
    rin.dflash_relay_buf     = dflash_relay_buf;
    rin.dflash_relay_window  = relay_dev_win.clipped ? &relay_dev_win : nullptr;
    rin.microbatch_id        = cmd.microbatch_id;
    rin.slot_tokens          = slot_tokens;
    st.text_exec->forward_ragged(rin, norm_h, ws, exec);

    const VisionEmbeddings* vh_ptr =
        (vis_chunk.history.features.data != nullptr) ? &vis_chunk.history : nullptr;
    return finish_ragged_after_trunk(
        ctx, si, view, ctx_views, norm_h, mtp_cond, dflash_cap, vh_ptr,
        relay_dev_win.clipped ? &relay_dev_win.clipped_batch : nullptr,
        relay_dev_win.clipped ? std::span<const std::int32_t>(relay_win.clipped_cu)
                              : std::span<const std::int32_t>{});
}

StepSubmitStatus Qwen4StepExecutor::finish_ragged_after_trunk(
    const GpuStepContext& ctx, const EnvelopeSyncInfo& si, const Qwen4StepView& view,
    const Qwen4ContextViews& ctx_views, const Tensor& norm_h, const Tensor& mtp_cond,
    const Tensor& dflash_cap, const VisionEmbeddings* vis_hist,
    const ops::RaggedBatchView* dflash_batch_override,
    std::span<const std::int32_t> dflash_cu_override) {
    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t N = view.tokens;

    if (!st.weights.owns_lm_head) {
        slot_had_output[cmd.flight_slot]    = false;
        slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    if (st.mtp_exec != nullptr && mtp_cond.data != nullptr) {
        MtpHistoryInput min{};
        min.conditioning = mtp_cond;
        min.vision       = vis_hist;
        min.slot_tokens  = si.coupled ? std::max(view.pairs, si.max_mtp_pairs) : view.pairs;
        st.mtp_exec->materialize_history_ragged(view, ctx_views, min, ws, exec);
    }

    const bool materialize_draft = st.dflash_exec && dflash_cap.data;
    std::vector<std::int32_t> draft_offsets;
    if (materialize_draft && dflash_batch_override == nullptr && view.batch > 1 &&
        view.max_seqlen > static_cast<int>(st.ctx_layout.dflash_swa_capacity)) {
        draft_offsets.reserve(view.batch + 1);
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
        if (!draft_offsets.empty()) draft_offsets.push_back(tok_cursor);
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

    auto ssc                   = ws.scope();
    const std::size_t vec_bytes = static_cast<std::size_t>(B_eff) * sizeof(std::int32_t);
    const std::size_t pack_bytes = 4U * vec_bytes;
    auto& samp_pin              = slot_ragged_samp_pinned[cmd.flight_slot];
    if (samp_pin.size() < pack_bytes) {
        throw std::logic_error("ragged sampling metadata exceeds planned capacity");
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
                               Tensor{}, !(any_ms || any_lp), ops::kSamplePurposePrefill, sout_t,
                               Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);

    if (B_samp > 0) {
        Tensor tcnt_t =
            view.sampling_flags.any_penalties
                ? Tensor(st.token_counts_dev.span(), DType::I32,
                         {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs})
                : Tensor{};
        Tensor ltok_t(st.last_tokens_dev.span(), DType::I32, {max_active_seqs});
        ops::commit_row_tokens(sout_t, Tensor{}, d_srows, d_slive, ltok_t, tcnt_t, Tensor{},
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
                                 g_top_token_ids.const_memory_span().subspan(0, sl.tid_bytes), exec);
                copy_bytes_async(ctx.output_staging.subspan(sl.tlp_off, sl.tlp_bytes),
                                 g_top_logprobs.const_memory_span().subspan(0, sl.tlp_bytes), exec);
            }
        }
    }
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::qwen4
