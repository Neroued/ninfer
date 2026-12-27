#include "deepseek_v41/program/internal.h"

#include "deepseek_v41/vision/preprocessor.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

std::vector<std::uint8_t> build_vision_mask_host(std::span<const model::SequenceStepWork> rows) {
    bool any_slices         = false;
    std::size_t total_toks  = 0U;
    for (const auto& r : rows) {
        total_toks += r.input_tokens.empty() ? r.token_count : r.input_tokens.size();
        if (!r.multimodal_slices.empty()) { any_slices = true; }
    }
    if (!any_slices || total_toks == 0U) { return {}; }

    std::vector<std::uint8_t> mask(total_toks, 0U);
    std::size_t cursor = 0U;
    bool any_one       = false;
    for (const auto& r : rows) {
        const std::size_t len = r.input_tokens.empty() ? r.token_count : r.input_tokens.size();
        for (const auto& sl : r.multimodal_slices) {
            const std::uint32_t s_beg = std::max(r.token_offset, sl.token_position);
            const std::uint32_t s_end = std::min(r.token_offset + static_cast<std::uint32_t>(len),
                                                 sl.token_position + sl.token_count);
            for (std::uint32_t pos = s_beg; pos < s_end; ++pos) {
                const auto tok_t = vision::image_token_at(sl, pos);
                if (tok_t.image_mask) {
                    mask[cursor + (pos - r.token_offset)] = 1U;
                    any_one                               = true;
                }
            }
        }
        cursor += len;
    }
    if (!any_one) { return {}; }
    return mask;
}

void build_ragged_ngram_inputs(std::span<const model::SequenceStepWork> rows,
                               std::uint32_t hist_tokens,
                               std::span<const std::uint8_t> vision_mask,
                               std::vector<std::uint32_t>& offsets, std::vector<TokenId>& history,
                               std::vector<TokenId>& flat_ids,
                               std::vector<std::uint8_t>& active_mask) {
    offsets.clear();
    history.clear();
    flat_ids.clear();
    active_mask.clear();
    offsets.reserve(rows.size() + 1U);
    history.reserve(rows.size() * hist_tokens);
    offsets.push_back(0U);
    for (const auto& r : rows) {
        for (std::uint32_t h = 0U; h < hist_tokens; ++h) {
            history.push_back(h < r.ngram_history_ids.size() ? r.ngram_history_ids[h] : -1);
        }
        for (const TokenId tid : r.input_tokens) { flat_ids.push_back(tid); }
        offsets.push_back(static_cast<std::uint32_t>(flat_ids.size()));
    }
    if (!vision_mask.empty() && vision_mask.size() == flat_ids.size()) {
        active_mask.resize(flat_ids.size());
        for (std::size_t i = 0U; i < flat_ids.size(); ++i) {
            active_mask[i] = vision_mask[i] ? 0U : 1U;
        }
    }
}

} // namespace

void DeepSeekV41StepExecutor::execute_zero_source_non_spec(const GpuStepContext& ctx,
                                                           const EnvelopeSyncInfo& si) {
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);

    RaggedTextStepInput rin{};
    rin.slot_tokens               = std::max<std::int32_t>(1, si.max_tokens);
    rin.encoder_domain_max_tokens = static_cast<std::int32_t>(cmd.collective.encoder_domain_max_tokens);
    rin.decoder_domain_max_tokens = static_cast<std::int32_t>(cmd.collective.decoder_domain_max_tokens);
    rin.moe_regime                = si.domain_any_ragged ? comm::MoeRegime::Prefill
                                                         : comm::MoeRegime::Decode;
    rin.microbatch_id             = cmd.microbatch_id;
    rin.graph_capture_mode        = false;
    rin.zero_source               = true;
    Tensor dummy_h{};
    st.text_exec->forward_ragged(rin, dummy_h, ws, exec);

    if (st.weights->owns_output_head && vtp_replicas > 1U && si.max_samp > 0) {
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
        st.vocab_exec->sample_step(zh, st.weights->output_head.weight,
                                   si.domain_any_ms ? sc_dev : nullptr, zpos, zlive, Tensor{},
                                   Tensor{}, !si.domain_any_ms, ops::SamplePurpose::Prefill, zout,
                                   Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);
    }
    slot_had_output[cmd.flight_slot]    = false;
    slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
}

StepSubmitStatus DeepSeekV41StepExecutor::execute_ragged(const GpuStepContext& ctx,
                                                         const EnvelopeSyncInfo& si) {
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const auto& rid      = st.topo.rank(st.config.rank);
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t nt =
        static_cast<std::int32_t>(st.model_cfg.dspark.target_layer_ids.size());

    if (cmd.work.empty()) {
        if (cmd.mode == model::StepMode::ZeroSource) {
            execute_zero_source_non_spec(ctx, si);
        } else {
            slot_had_output[cmd.flight_slot]    = false;
            slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        }
        return StepSubmitStatus::Completed;
    }

    prepare_penalty_rows(cmd.work, ws, exec);
    std::span<const model::SequenceStepWork> work_span(cmd.work);

    const std::uint32_t dec_start_layer = st.model_cfg.text.csa2.decoder_start_layer;
    const bool form2_d_entry            = (work_span.front().start_layer == dec_start_layer);
    const auto vis_mask_host =
        form2_d_entry ? std::vector<std::uint8_t>{} : build_vision_mask_host(work_span);

    Tensor tcnt_t(st.token_counts_dev.span(), DType::I32,
                  {static_cast<std::int32_t>(st.model_cfg.text.vocab_size), max_active_seqs});

    DeepSeekV41StageOptions sopts{};
    sopts.token_counts        = tcnt_t;
    sopts.vision_mask_host    = vis_mask_host;
    sopts.flight_slot         = cmd.flight_slot;
    sopts.step_nonce_base     = next_nonce_;
    next_nonce_ += static_cast<std::uint64_t>(work_span.size()) + 1U;
    sopts.decoder_domain_max  = static_cast<std::int32_t>(cmd.collective.decoder_domain_max_tokens);
    sopts.decoder_tail_tokens = st.ctx_layout.swa_ring_slots;
    sopts.encoder_only_prefill = st.ctx_layout.encoder_only_prefill;

    auto view = st.step_meta->stage_ragged(work_span, exec, sopts);

    const auto ctx_views =
        bind_context_views(st.ctx_layout, arena_span(ctx.device_arena), ctx.aux_pool, local_cp_rank);
    const std::int32_t N           = view.tokens;
    const std::int32_t dec_T       = view.compaction.active ? view.compaction.dec_tokens : N;
    const std::int32_t slot_tokens = si.coupled ? std::max(N, si.max_tokens) : N;
    const std::int32_t enc_dom_max =
        si.coupled ? static_cast<std::int32_t>(cmd.collective.encoder_domain_max_tokens)
                   : (form2_d_entry ? 0 : N);
    const std::int32_t dec_dom_max =
        si.coupled ? static_cast<std::int32_t>(cmd.collective.decoder_domain_max_tokens)
                   : (st.ctx_layout.encoder_only_prefill ? 0 : dec_T);
    const bool pcp_split =
        (rid.pcp.size > 1U) && !form2_d_entry &&
        (static_cast<std::uint32_t>(view.max_seqlen) >=
         st.model_cfg.text.csa2.window_size * rid.pcp.size);

    const bool has_pp = (rid.pp.size > 1U && st.stage_rt != nullptr);
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : exec;
    const std::int32_t S = static_cast<std::int32_t>(st.model_cfg.text.mhc.streams);
    const std::int32_t pp_in_T =
        (st.ctx_layout.stage_layer_begin > dec_start_layer && view.compaction.active) ? dec_T : N;
    const std::int32_t pp_out_T =
        (st.ctx_layout.stage_layer_end > dec_start_layer && view.compaction.active) ? dec_T : N;

    // Engram async lookup (skipped on Form II D start_layer=20 or stages not owning L1/L14).
    const bool need_engram = (st.engram_driver != nullptr && st.owns_engram_layers && !form2_d_entry);
    if (need_engram) {
        std::vector<std::uint32_t> seg_offsets;
        std::vector<TokenId> history;
        std::vector<TokenId> flat_ids;
        std::vector<std::uint8_t> act_mask;
        build_ragged_ngram_inputs(work_span, st.model_cfg.text.engram.history_tokens(),
                                  vis_mask_host, seg_offsets, history, flat_ids, act_mask);

        const bool claimed =
            (work_span.size() == 1U) &&
            st.engram_driver->try_claim(cmd.flight_slot, work_span.front(), act_mask);
        const bool begun =
            claimed || st.engram_driver->begin_ragged(cmd.flight_slot, static_cast<std::uint32_t>(N),
                                                      seg_offsets, history, flat_ids, act_mask);
        if (!begun) {
            PendingEngramState pe{};
            pe.phase              = PendingEngramPhase::WaitingSlotRagged;
            pe.step_id            = cmd.step_id;
            pe.si                 = si;
            pe.seg_offsets        = std::move(seg_offsets);
            pe.history            = std::move(history);
            pe.flat_ids           = std::move(flat_ids);
            pe.active_mask        = std::move(act_mask);
            pe.ragged_view        = std::move(view);
            pe.ragged_ctx         = ctx_views;
            pe.ragged_n           = N;
            pe.ragged_slot_tokens = slot_tokens;
            pe.ragged_enc_dom_max = enc_dom_max;
            pe.ragged_dec_dom_max = dec_dom_max;
            pe.ragged_pcp_split   = pcp_split;
            pe.ragged_has_vision  = !vis_mask_host.empty();
            pending_engram[cmd.flight_slot] = std::move(pe);
            return StepSubmitStatus::InProgress;
        }

        st.engram_driver->progress();
        auto l0 = st.engram_driver->try_consume_layer(cmd.flight_slot, 0U);
        if (!l0.has_value()) {
            PendingEngramState pe{};
            pe.phase              = PendingEngramPhase::WaitingLayer0Ragged;
            pe.step_id            = cmd.step_id;
            pe.si                 = si;
            pe.ragged_view        = std::move(view);
            pe.ragged_ctx         = ctx_views;
            pe.ragged_n           = N;
            pe.ragged_slot_tokens = slot_tokens;
            pe.ragged_enc_dom_max = enc_dom_max;
            pe.ragged_dec_dom_max = dec_dom_max;
            pe.ragged_pcp_split   = pcp_split;
            pe.ragged_has_vision  = !vis_mask_host.empty();
            pending_engram[cmd.flight_slot] = std::move(pe);
            return StepSubmitStatus::InProgress;
        }

        // Deterministic collective order across all ranks: ALWAYS stage Engram layer 0 BEFORE
        // vision_runner->prepare() (matches WaitingLayer0Ragged verbatim, F-07).
        const std::size_t slot0 = st.owned_engram_slots.front();
        Tensor staged_l0        = stage_engram_layer(slot0, *l0, N, exec);
        DeepSeekVisionChunk vis_chunk{};
        if (st.vision_runner != nullptr && !vis_mask_host.empty()) {
            vis_chunk = st.vision_runner->prepare(
                work_span, st.slot_vision_cols_pinned[cmd.flight_slot].span(), ws, exec);
        }

        Tensor pp_res_in{}, pp_pre_in{};
        if (has_pp && !st.stage_rt->is_first_stage() && pp_in_T > 0) {
            pp_res_in = ws.alloc_tensor(DType::BF16, {H, S, pp_in_T});
            pp_pre_in = ws.alloc_tensor(DType::FP32, {S, pp_in_T});
            const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(), pp_pre_in.memory_span()};
            st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        }

        if (st.text_exec->has_engram_split()) {
            auto cont = bind_engram_continuation(N);
            RaggedTextStepInput rin{};
            rin.token_ids                 = view.token_ids;
            rin.batch                     = view.ragged();
            rin.ctx                       = &ctx_views;
            rin.state                     = view.state(ctx_views);
            rin.vision_chunk              = vis_chunk.has_vision_tokens() ? &vis_chunk : nullptr;
            rin.image_mask                = view.image_mask;
            rin.encoder_swa_valid_floor   = view.encoder_swa_valid_floor;
            rin.decoder_swa_valid_floor   = view.decoder_swa_valid_floor;
            rin.start_layer               = view.start_layer;
            rin.is_kv_readonly_replay     = view.is_kv_readonly_replay;
            rin.pcp_split_active          = pcp_split;
            rin.engram.staged_rows[slot0] = staged_l0;
            rin.engram.active_mask        = view.engram_active_mask;
            rin.external_residual_in      = pp_res_in;
            rin.external_pre_mix_in       = pp_pre_in;
            rin.microbatch_id             = cmd.microbatch_id;
            rin.slot_tokens               = slot_tokens;
            rin.encoder_domain_max_tokens = enc_dom_max;
            rin.decoder_domain_max_tokens = dec_dom_max;
            st.text_exec->forward_ragged_prefix(rin, cont, ws, exec);

            st.engram_driver->progress();
            auto l1 = st.engram_driver->try_consume_layer(cmd.flight_slot, 1U);
            if (!l1.has_value()) {
                PendingEngramState pe{};
                pe.phase              = PendingEngramPhase::RaggedSuffix;
                pe.step_id            = cmd.step_id;
                pe.si                 = si;
                pe.ragged_view        = std::move(view);
                pe.ragged_ctx         = ctx_views;
                pe.ragged_n           = N;
                pe.ragged_slot_tokens = slot_tokens;
                pe.ragged_enc_dom_max = enc_dom_max;
                pe.ragged_dec_dom_max = dec_dom_max;
                pe.ragged_pcp_split   = pcp_split;
                pe.ragged_has_vision  = !vis_mask_host.empty();
                pe.cont               = cont;
                pe.layer0_consumed    = true;
                pending_engram[cmd.flight_slot] = std::move(pe);
                return StepSubmitStatus::InProgress;
            }

            const std::size_t slot1 = st.owned_engram_slots[1];
            Tensor staged_l1        = stage_engram_layer(slot1, *l1, N, exec);
            Tensor norm_h           = (st.weights->owns_output_head && dec_T > 0)
                                          ? ws.alloc_tensor(DType::BF16, {H, dec_T})
                                          : Tensor{};
            Tensor dspark_cap       = (st.dspark_exec != nullptr && nt > 0 && dec_T > 0)
                                          ? ws.alloc_tensor(DType::BF16, {nt * H, dec_T})
                                          : Tensor{};

            Tensor pp_res_out{}, pp_pre_out{};
            if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
                pp_res_out                = ws.alloc_tensor(DType::BF16, {H, S, pp_out_T});
                pp_pre_out                = ws.alloc_tensor(DType::FP32, {S, pp_out_T});
                rin.external_residual_out = pp_res_out;
                rin.external_pre_mix_out  = pp_pre_out;
            }

            rin.compact                   = view.compaction.active ? &view.compaction : nullptr;
            rin.bridge_ranges             = view.bridge_ranges;
            rin.bridge_arena              = arena_span(ctx.device_arena);
            rin.engram.staged_rows[slot1] = staged_l1;
            rin.dspark_features_out       = dspark_cap;
            st.text_exec->forward_ragged_suffix(rin, cont, norm_h, ws, exec);
            st.engram_driver->mark_consumed(cmd.flight_slot, exec);

            if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
                const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                            pp_pre_out.const_memory_span()};
                st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
            }

            for (const auto& r : cmd.work) {
                if (r.ngram_lookahead.token_count > 0U) {
                    (void)st.engram_driver->prefetch(cmd.flight_slot, r.ngram_lookahead);
                    break;
                }
            }
            return finish_ragged_after_trunk(ctx, si, view, ctx_views, norm_h, dspark_cap);
        }

        // Single-Engram-layer stage (e.g., PP4 Stage 0 owning L1 or Stage 1 owning L14):
        // execute stage in one pass with staged_rows[slot0], send PP relay, and mark_consumed!
        Tensor norm_h     = (st.weights->owns_output_head && dec_T > 0)
                                ? ws.alloc_tensor(DType::BF16, {H, dec_T})
                                : Tensor{};
        Tensor dspark_cap = (st.dspark_exec != nullptr && nt > 0 && dec_T > 0)
                                ? ws.alloc_tensor(DType::BF16, {nt * H, dec_T})
                                : Tensor{};

        RaggedTextStepInput rin{};
        rin.token_ids                 = view.token_ids;
        rin.batch                     = view.ragged();
        rin.ctx                       = &ctx_views;
        rin.state                     = view.state(ctx_views);
        rin.vision_chunk              = vis_chunk.has_vision_tokens() ? &vis_chunk : nullptr;
        rin.image_mask                = view.image_mask;
        rin.encoder_swa_valid_floor   = view.encoder_swa_valid_floor;
        rin.decoder_swa_valid_floor   = view.decoder_swa_valid_floor;
        rin.start_layer               = view.start_layer;
        rin.is_kv_readonly_replay     = view.is_kv_readonly_replay;
        rin.pcp_split_active          = pcp_split;
        rin.compact                   = view.compaction.active ? &view.compaction : nullptr;
        rin.bridge_ranges             = view.bridge_ranges;
        rin.bridge_arena              = arena_span(ctx.device_arena);
        rin.engram.staged_rows[slot0] = staged_l0;
        rin.engram.active_mask        = view.engram_active_mask;
        rin.external_residual_in      = pp_res_in;
        rin.external_pre_mix_in       = pp_pre_in;
        rin.dspark_features_out       = dspark_cap;
        rin.microbatch_id             = cmd.microbatch_id;
        rin.slot_tokens               = slot_tokens;
        rin.encoder_domain_max_tokens = enc_dom_max;
        rin.decoder_domain_max_tokens = dec_dom_max;

        Tensor pp_res_out{}, pp_pre_out{};
        if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
            pp_res_out                = ws.alloc_tensor(DType::BF16, {H, S, pp_out_T});
            pp_pre_out                = ws.alloc_tensor(DType::FP32, {S, pp_out_T});
            rin.external_residual_out = pp_res_out;
            rin.external_pre_mix_out  = pp_pre_out;
        }

        st.text_exec->forward_ragged(rin, norm_h, ws, exec);
        st.engram_driver->mark_consumed(cmd.flight_slot, exec);

        if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
            const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                        pp_pre_out.const_memory_span()};
            st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
        }

        for (const auto& r : cmd.work) {
            if (r.ngram_lookahead.token_count > 0U) {
                (void)st.engram_driver->prefetch(cmd.flight_slot, r.ngram_lookahead);
                break;
            }
        }
        return finish_ragged_after_trunk(ctx, si, view, ctx_views, norm_h, dspark_cap);
    }

    // Direct single-pass ragged (no Engram on this stage, or Form II D start_layer=20).
    DeepSeekVisionChunk vis_chunk{};
    if (!form2_d_entry && st.vision_runner != nullptr && !vis_mask_host.empty()) {
        vis_chunk = st.vision_runner->prepare(
            work_span, st.slot_vision_cols_pinned[cmd.flight_slot].span(), ws, exec);
    }

    Tensor norm_h     = (st.weights->owns_output_head && dec_T > 0)
                            ? ws.alloc_tensor(DType::BF16, {H, dec_T})
                            : Tensor{};
    Tensor dspark_cap = (st.dspark_exec != nullptr && nt > 0 && dec_T > 0)
                            ? ws.alloc_tensor(DType::BF16, {nt * H, dec_T})
                            : Tensor{};

    RaggedTextStepInput rin{};
    rin.token_ids                 = view.token_ids;
    rin.batch                     = view.ragged();
    rin.ctx                       = &ctx_views;
    rin.state                     = view.state(ctx_views);
    rin.vision_chunk              = vis_chunk.has_vision_tokens() ? &vis_chunk : nullptr;
    rin.image_mask                = view.image_mask;
    rin.encoder_swa_valid_floor   = view.encoder_swa_valid_floor;
    rin.decoder_swa_valid_floor   = view.decoder_swa_valid_floor;
    rin.start_layer               = view.start_layer;
    rin.is_kv_readonly_replay     = view.is_kv_readonly_replay;
    rin.pcp_split_active          = pcp_split;
    rin.compact                   = view.compaction.active ? &view.compaction : nullptr;
    rin.bridge_ranges             = view.bridge_ranges;
    rin.bridge_arena              = arena_span(ctx.device_arena);
    rin.dspark_features_out       = dspark_cap;
    rin.microbatch_id             = cmd.microbatch_id;
    rin.slot_tokens               = slot_tokens;
    rin.encoder_domain_max_tokens = enc_dom_max;
    rin.decoder_domain_max_tokens = dec_dom_max;

    Tensor pp_res_in{}, pp_pre_in{}, pp_res_out{}, pp_pre_out{};
    if (has_pp && !st.stage_rt->is_first_stage() && !form2_d_entry && pp_in_T > 0) {
        pp_res_in = ws.alloc_tensor(DType::BF16, {H, S, pp_in_T});
        pp_pre_in = ws.alloc_tensor(DType::FP32, {S, pp_in_T});
        const std::array<MemorySpan, 2> fields{pp_res_in.memory_span(), pp_pre_in.memory_span()};
        st.stage_rt->recv_from_prev_stage_multi(cmd.microbatch_id, fields, p_exec, exec);
        rin.external_residual_in = pp_res_in;
        rin.external_pre_mix_in  = pp_pre_in;
    }
    if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
        pp_res_out                = ws.alloc_tensor(DType::BF16, {H, S, pp_out_T});
        pp_pre_out                = ws.alloc_tensor(DType::FP32, {S, pp_out_T});
        rin.external_residual_out = pp_res_out;
        rin.external_pre_mix_out  = pp_pre_out;
    }

    st.text_exec->forward_ragged(rin, norm_h, ws, exec);

    if (has_pp && !st.stage_rt->is_last_stage() && pp_out_T > 0) {
        const std::array<ConstMemorySpan, 2> fields{pp_res_out.const_memory_span(),
                                                    pp_pre_out.const_memory_span()};
        st.stage_rt->send_to_next_stage_multi(cmd.microbatch_id, fields, exec, p_exec);
    }

    return finish_ragged_after_trunk(ctx, si, view, ctx_views, norm_h, dspark_cap);
}

StepSubmitStatus DeepSeekV41StepExecutor::finish_ragged_after_trunk(
    const GpuStepContext& ctx, const EnvelopeSyncInfo& si, const DeepSeekV41StepView& view,
    const DeepSeekV41ContextViews& ctx_views, const Tensor& norm_h, const Tensor& dspark_cap) {
    const auto& cmd      = ctx.command;
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);

    // Form II Encoder-Only P or non-final PP stage: zero sampling, zero output.
    if (st.ctx_layout.encoder_only_prefill || !st.weights->owns_output_head) {
        slot_had_output[cmd.flight_slot]    = false;
        slot_output_layout[cmd.flight_slot] = OutputStagingLayout{};
        return StepSubmitStatus::Completed;
    }

    // Seed DSpark 3L SWA rings from L37..39 mean_tap (works for both Full DSpark and Form I Light DSpark).
    if (st.dspark_exec != nullptr && dspark_cap.data != nullptr) {
        const ops::RaggedBatchView dspark_batch =
            view.compaction.active ? view.compaction.dec_batch : view.ragged();
        const ops::StateImageBatchView dspark_state =
            view.compaction.active
                ? ctx_views.state(view.compaction.dec_src_state_offsets,
                                  view.compaction.dec_dst_state_offsets)
                : view.state(ctx_views);
        if (dspark_batch.total_tokens > 0) {
            st.dspark_exec->seed_prefill_swa(dspark_cap, dspark_batch, ctx_views, dspark_state, ws,
                                             exec);
        }
    }

    const std::int32_t B_samp = static_cast<std::int32_t>(view.samp_dec_cols.size());
    const std::int32_t B_eff =
        (si.coupled && vtp_replicas > 1U) ? std::max(B_samp, si.max_samp) : B_samp;

    slot_had_output[cmd.flight_slot] = (B_samp > 0);
    if (B_samp <= 0) { slot_output_layout[cmd.flight_slot] = OutputStagingLayout{}; }
    if (B_eff <= 0) { return StepSubmitStatus::Completed; }

    auto ssc = ws.scope();
    std::vector<std::int32_t> h_cols = view.samp_dec_cols;
    std::vector<std::int32_t> h_rows = view.samp_table_rows;
    std::vector<std::int32_t> h_pos  = view.samp_positions;
    std::vector<std::int32_t> h_live(static_cast<std::size_t>(B_samp), 1);
    if (B_eff > B_samp) {
        h_cols.resize(static_cast<std::size_t>(B_eff), -1);
        h_rows.resize(static_cast<std::size_t>(B_eff), 0);
        h_pos.resize(static_cast<std::size_t>(B_eff), 0);
        h_live.resize(static_cast<std::size_t>(B_eff), 0);
    }

    const std::size_t vec_bytes  = static_cast<std::size_t>(B_eff) * sizeof(std::int32_t);
    const std::size_t pack_bytes = 4U * vec_bytes;
    auto& samp_pin               = slot_ragged_samp_pinned[cmd.flight_slot];
    auto* p_base                 = reinterpret_cast<std::int32_t*>(samp_pin.data());
    std::memcpy(p_base + 0 * B_eff, h_cols.data(), vec_bytes);
    std::memcpy(p_base + 1 * B_eff, h_rows.data(), vec_bytes);
    std::memcpy(p_base + 2 * B_eff, h_pos.data(), vec_bytes);
    std::memcpy(p_base + 3 * B_eff, h_live.data(), vec_bytes);
    MemorySpan d_pack = ws.alloc_bytes(pack_bytes);
    copy_bytes_async(d_pack, samp_pin.span().subspan(0U, pack_bytes), exec);

    Tensor d_scols(d_pack.subspan(0U * vec_bytes, vec_bytes), DType::I32, {B_eff});
    Tensor d_srows(d_pack.subspan(1U * vec_bytes, vec_bytes), DType::I32, {B_eff});
    Tensor d_spos(d_pack.subspan(2U * vec_bytes, vec_bytes), DType::I32, {B_eff});
    Tensor d_slive(d_pack.subspan(3U * vec_bytes, vec_bytes), DType::I32, {B_eff});

    const std::int32_t dec_T = norm_h.ne[1];
    Tensor samp_h            = ws.alloc_tensor(DType::BF16, {H, B_eff});
    if (B_samp > 0 && dec_T > 0) {
        Tensor norm_3d(norm_h.memory_span(), DType::BF16, {H, 1, dec_T});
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

    const ops::SamplingConfig* sc_ptr = view.sampling_configs;
    if (any_ms || any_lp) {
        const bool identity = (B_samp == view.batch && B_eff == B_samp);
        if (!identity) {
            const std::size_t sc_sz = sizeof(ops::SamplingConfig);
            MemorySpan compact_sc   = ws.alloc_bytes(static_cast<std::size_t>(B_eff) * sc_sz);
            zero_device_bytes_kernel_async(compact_sc, exec);
            const auto* src_base = reinterpret_cast<const std::byte*>(view.sampling_configs);
            for (std::int32_t bi = 0; bi < B_samp; ++bi) {
                const std::size_t src_off =
                    static_cast<std::size_t>(view.samp_work_indices[static_cast<std::size_t>(bi)]) *
                    sc_sz;
                copy_bytes_async(compact_sc.subspan(static_cast<std::size_t>(bi) * sc_sz, sc_sz),
                                 ConstMemorySpan{src_base + src_off, sc_sz, MemoryKind::Device,
                                                 st.config.device_id},
                                 exec);
            }
            sc_ptr = reinterpret_cast<const ops::SamplingConfig*>(compact_sc.data);
        }
    }

    Tensor sout_t = ws.alloc_tensor(DType::I32, {B_eff});
    const auto lp = make_batched_logprob_outputs(B_eff, 1, any_lp, eff_top_lp);
    st.vocab_exec->sample_step(samp_h, st.weights->output_head.weight,
                               (any_ms || any_lp) ? sc_ptr : nullptr, d_spos, d_slive, Tensor{},
                               Tensor{}, !(any_ms || any_lp), ops::SamplePurpose::Prefill, sout_t,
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
                         sout_t.const_memory_span().subspan(0U, sl.tok_bytes), exec);
        if (sl.has_logprobs) {
            copy_bytes_async(ctx.output_staging.subspan(sl.slp_off, sl.slp_bytes),
                             g_sampled_logprobs.const_memory_span().subspan(0U, sl.slp_bytes),
                             exec);
            if (sl.tid_bytes > 0U) {
                copy_bytes_async(ctx.output_staging.subspan(sl.tid_off, sl.tid_bytes),
                                 g_top_token_ids.const_memory_span().subspan(0U, sl.tid_bytes),
                                 exec);
                copy_bytes_async(ctx.output_staging.subspan(sl.tlp_off, sl.tlp_bytes),
                                 g_top_logprobs.const_memory_span().subspan(0U, sl.tlp_bytes),
                                 exec);
            }
        }
    }
    return StepSubmitStatus::Completed;
}

} // namespace ninfer::models::deepseek_v41
