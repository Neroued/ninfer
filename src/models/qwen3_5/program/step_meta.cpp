#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen3_5 {

StepMetaLayout StepMetaLayout::build(std::int32_t max_b, std::int32_t max_width,
                            std::int32_t vocab_size) {
    StepMetaLayout l{};
    l.max_batch  = max_b;
    l.max_w      = max_width;
    l.mask_words = (vocab_size + 31) / 32;
    std::size_t cur = 0;
    auto alloc      = [&](std::size_t bytes, std::size_t align = 64) {
        cur             = align_up(cur, align);
        std::size_t off = cur;
        cur += bytes;
        return off;
    };
    const auto b = static_cast<std::size_t>(max_b);
    const auto w = static_cast<std::size_t>(max_width);
    l.tokens_off        = alloc(b * sizeof(std::int32_t));
    l.positions_off     = alloc(b * sizeof(std::int32_t));
    l.prev_pos_off      = alloc(b * sizeof(std::int32_t));
    l.table_rows_off    = alloc(b * sizeof(std::int32_t));
    l.live_rows_off     = alloc(b * sizeof(std::int32_t));
    l.use_gpu_prev_off  = alloc(b * sizeof(std::int32_t));
    l.extents_off       = alloc(b * sizeof(std::int32_t));
    l.valid_cols_off    = alloc(b * sizeof(std::int32_t));
    l.state_src_off     = alloc(b * sizeof(std::int64_t));
    l.state_dst_off     = alloc(b * sizeof(std::int64_t));
    l.emb_enabled_off   = alloc(b * w * sizeof(std::int32_t));
    l.sampling_cfgs_off = alloc(b * sizeof(ops::SamplingConfig), alignof(ops::SamplingConfig));
    l.header_bytes      = align_up(cur, 64);
    l.grammar_masks_off = alloc(b * w * static_cast<std::size_t>(l.mask_words) *
                                sizeof(std::uint32_t));
    l.total_bytes       = align_up(cur, 256);
    return l;
}

EnvelopeSyncInfo Qwen35StepExecutor::analyze_envelope(const GpuStepContext& ctx) const noexcept {
    EnvelopeSyncInfo si{};
    const auto& rid = topo.rank(rank);
    const bool is_coupled_dp =
        (ctx.envelope != nullptr && ctx.envelope->replica_commands.size() > 1U &&
         (vtp_replicas > 1U || rid.ep.size > 1U));
    if (!is_coupled_dp) { return si; }
    si.coupled = true;
    for (const auto& rc : ctx.envelope->replica_commands) {
        if (rc.mode == model::StepMode::ZeroSource || rc.mode == model::StepMode::Idle ||
            rc.work.empty()) {
            continue;
        }
        if (rc.mode == model::StepMode::SpeculativeVerify) {
            si.domain_is_spec = true;
            si.verify_w       = std::max(si.verify_w, static_cast<std::int32_t>(rc.verify_width));
        }
        std::int32_t rc_toks = 0, rc_samp = 0, rc_pairs = 0;
        const bool rc_prefill = (rc.mode == model::StepMode::Prefill);
        const std::int32_t rc_w =
            (rc.mode == model::StepMode::SpeculativeVerify)
                ? static_cast<std::int32_t>(rc.verify_width)
                : 1;
        const std::int32_t rc_b =
            (!rc_prefill && rc.use_graph && rc.graph_bucket_rows > 0U)
                ? static_cast<std::int32_t>(rc.graph_bucket_rows)
                : static_cast<std::int32_t>(rc.work.size());
        if (!rc_prefill) { si.max_batch = std::max(si.max_batch, rc_b); }
        for (const auto& w : rc.work) {
            if (w.sampling.temperature > 0.0F || w.sampling.presence_penalty != 0.0F ||
                w.sampling.frequency_penalty != 0.0F ||
                w.sampling.repetition_penalty != 1.0F ||
                (w.has_grammar_mask && !w.grammar_mask.empty())) {
                si.domain_any_ms = true;
            }
            if (rc_prefill) {
                const std::int32_t n = static_cast<std::int32_t>(w.input_tokens.size());
                rc_toks += n;
                if (w.sample && n > 0) { ++rc_samp; }
                rc_pairs += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            }
        }
        if (!rc_prefill) {
            rc_toks = rc_b * rc_w;
            if (rc.mode == model::StepMode::Decode) {
                rc_samp  = rc_b;
                rc_pairs = rc_b;
            }
        }
        si.max_tokens    = std::max(si.max_tokens, rc_toks);
        si.max_samp      = std::max(si.max_samp, rc_samp);
        si.max_mtp_pairs = std::max(si.max_mtp_pairs, rc_pairs);
    }
    return si;
}

// Backward control broadcast from Stage pp-1 -> ... -> Stage 0 strictly ordered on Pipeline stream!

void Qwen35StepExecutor::pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec) {
    const auto& rid = topo.rank(rank);
    if (rid.pp.size <= 1U) { return; }
    const ExecutionView& p_exec =
        comm_bindings.pipeline_exec ? *comm_bindings.pipeline_exec : compute_exec;
    pp_ctrl_ev_a.record(compute_exec);
    pp_ctrl_ev_a.wait(p_exec);
    if (rid.pp.rank + 1U < rid.pp.size && comm_bindings.pp_next_group != nullptr) {
        group_broadcast(comm_bindings.pp_next_group, t, 1U, p_exec);
    }
    if (rid.pp.rank > 0U && comm_bindings.pp_prev_group != nullptr) {
        group_broadcast(comm_bindings.pp_prev_group, t, 1U, p_exec);
    }
    pp_ctrl_ev_b.record(p_exec);
    pp_ctrl_ev_b.wait(compute_exec);
}

// Forward control broadcast from Stage 0 -> ... -> Stage pp-1 on Pipeline stream (for M-RoPE under PP>1)

void Qwen35StepExecutor::pp_ctrl_broadcast_forward(Tensor& t, const ExecutionView& compute_exec) {
    const auto& rid = topo.rank(rank);
    if (rid.pp.size <= 1U) { return; }
    const ExecutionView& p_exec =
        comm_bindings.pipeline_exec ? *comm_bindings.pipeline_exec : compute_exec;
    pp_ctrl_ev_a.record(compute_exec);
    pp_ctrl_ev_a.wait(p_exec);
    if (rid.pp.rank > 0U && comm_bindings.pp_prev_group != nullptr) {
        group_broadcast(comm_bindings.pp_prev_group, t, 0U, p_exec);
    }
    if (rid.pp.rank + 1U < rid.pp.size && comm_bindings.pp_next_group != nullptr) {
        group_broadcast(comm_bindings.pp_next_group, t, 0U, p_exec);
    }
    pp_ctrl_ev_b.record(p_exec);
    pp_ctrl_ev_b.wait(compute_exec);
}


Qwen35StepExecutor::Qwen35StepExecutor(const Qwen35ProgramConfig& bc, const Qwen35Config& c,
                   const Qwen35ContextLayout& cl, const Qwen35Weights& w,
                   const model::ExecutionTopology& t, model::RankId r, const DeviceContext& dc,
                   const ParallelCommBindings& cb, const Qwen35TextExecutor& te,
                   const Qwen35MtpExecutor* me, const Qwen35DFlashExecutor* de,
                   const common::CoupledVocabExecutor& ve,
                   const qwen::vision::QwenVisionEncoder* vis, VisionItemStore& vs,
                   common::DecodeGraphSuite& gs, const ops::LinearReplayRecordLayout& rl,
                   DeviceBuffer& rb, DeviceBuffer& lt, DeviceBuffer& tc, std::vector<bool>& rpz,
                   StepMetaLayout ml, std::vector<PinnedHostBuffer>& smp, DeviceBuffer& fmd,
                   DeviceBuffer& gsd, DeviceBuffer& rmd, std::vector<PinnedHostBuffer>& srmp,
                   std::int32_t max_seqs)
    : bcfg(bc), cfg(c), ctx_layout(cl), weights(w), topo(t), rank(r), dev_ctx(dc),
      comm_bindings(cb), text_exec(te), mtp_exec(me), dflash_exec(de), vocab_exec(ve),
      vision_encoder(vis), vision_store(vs), graph_suite(gs), replay_layout(rl),
      replay_backing(rb), last_tokens_dev(lt), token_counts_dev(tc), row_penalties_zeroed(rpz),
      meta_layout(ml), slot_meta_pinned(smp), fixed_meta_dev(fmd), graph_scratch_dev(gsd),
      ragged_meta_dev(rmd), slot_ragged_meta_pinned(srmp), max_active_seqs(max_seqs),
      pp_ctrl_ev_a(dc), pp_ctrl_ev_b(dc) {
    const auto& rid               = topo.rank(rank);
    local_cp_rank                 = rid.kv_cp.rank;
    local_cp_size                 = rid.kv_cp.size;
    const std::uint32_t rep_stage = std::max(1U, rid.tp.size * rid.pcp.size);
    vtp_replicas                  = (rid.vocab_tp.size > rep_stage)
                                        ? (rid.vocab_tp.size / rep_stage)
                                        : 1U;
    bind_graph_scratch();
}


std::size_t Qwen35StepExecutor::required_graph_scratch_bytes(const Qwen35Config& cfg, std::int32_t max_b,
                                                std::int32_t max_w, bool enable_mtp,
                                                bool enable_dflash) {
    const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t T = max_b * max_w;
    SizingArena s;
    (void)s.alloc_tensor(DType::I32, {max_b});             // resolved_tok
    (void)s.alloc_tensor(DType::BF16, {H, T});             // norm_h
    (void)s.alloc_tensor(DType::BF16, {H, T});             // raw_h
    (void)s.alloc_tensor(DType::I32, {max_b});             // out_tokens
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        (void)s.alloc_tensor(DType::I32, {K, max_b});      // drafts
        (void)s.alloc_tensor(DType::I32, {max_b});         // draft_step
        (void)s.alloc_tensor(DType::I32, {max_w, max_b});  // verify_ids
        (void)s.alloc_tensor(DType::I32, {max_w, max_b});  // verify_pos
        (void)s.alloc_tensor(DType::I32, {max_w, max_b});  // licensed_tokens
        (void)s.alloc_tensor(DType::I32, {max_b});         // licensed_counts
        (void)s.alloc_tensor(DType::I32, {max_b});         // commit_col
        (void)s.alloc_tensor(DType::I32, {max_b});         // accept_cnt
    }
    if (enable_mtp) {
        (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_prev_h
        (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_raw_a
        (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_raw_b
        (void)s.alloc_tensor(DType::BF16, {H, max_b});     // mtp_norm
        (void)s.alloc_tensor(DType::I32, {max_b});         // mtp_pos_cur
    }
    if (enable_dflash && cfg.dflash.present) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
        (void)s.alloc_tensor(DType::BF16, {nt * H, T});    // dflash_cap
        if (cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
            const std::int32_t K    = max_w - 1;
            (void)s.alloc_tensor(DType::I32, {topk, K, max_b});
            (void)s.alloc_tensor(DType::FP32, {topk, K, max_b});
            (void)s.alloc_tensor(DType::FP32, {K, max_b});
        }
    }
    return s.peak_bytes(256) + 4096U;
}


void Qwen35StepExecutor::bind_graph_scratch() {
    const std::int32_t H     = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t max_b = meta_layout.max_batch;
    const std::int32_t max_w = meta_layout.max_w;
    const std::int32_t T     = max_b * max_w;
    WorkspaceArena a(graph_scratch_dev.span());
    g_resolved_tok = a.alloc_tensor(DType::I32, {max_b});
    g_norm_h       = a.alloc_tensor(DType::BF16, {H, T});
    g_raw_h        = a.alloc_tensor(DType::BF16, {H, T});
    g_out_tokens   = a.alloc_tensor(DType::I32, {max_b});
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        g_drafts             = a.alloc_tensor(DType::I32, {K, max_b});
        g_draft_step         = a.alloc_tensor(DType::I32, {max_b});
        g_verify_ids         = a.alloc_tensor(DType::I32, {max_w, max_b});
        g_verify_pos         = a.alloc_tensor(DType::I32, {max_w, max_b});
        g_licensed_tokens    = a.alloc_tensor(DType::I32, {max_w, max_b});
        g_licensed_counts    = a.alloc_tensor(DType::I32, {max_b});
        g_commit_col         = a.alloc_tensor(DType::I32, {max_b});
        g_accept_cnt         = a.alloc_tensor(DType::I32, {max_b});
    }
    if (mtp_exec != nullptr) {
        g_mtp_prev_h  = a.alloc_tensor(DType::BF16, {H, max_b});
        g_mtp_raw_a   = a.alloc_tensor(DType::BF16, {H, max_b});
        g_mtp_raw_b   = a.alloc_tensor(DType::BF16, {H, max_b});
        g_mtp_norm    = a.alloc_tensor(DType::BF16, {H, max_b});
        g_mtp_pos_cur = a.alloc_tensor(DType::I32, {max_b});
    }
    if (dflash_exec != nullptr && cfg.dflash.present) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
        g_dflash_cap          = a.alloc_tensor(DType::BF16, {nt * H, T});
        if (cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
            const std::int32_t K    = max_w - 1;
            g_df2_cids = a.alloc_tensor(DType::I32, {topk, K, max_b});
            g_df2_pq   = a.alloc_tensor(DType::FP32, {topk, K, max_b});
            g_df2_conf = a.alloc_tensor(DType::FP32, {K, max_b});
        }
    }
}


MemorySpan Qwen35StepExecutor::arena_span(const ArenaBacking& a) const noexcept {
    return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(),
                      a.device_id()};
}


Tensor Qwen35StepExecutor::meta_tensor(std::size_t off, DType dt, std::initializer_list<std::int32_t> dims) const {
    return Tensor(fixed_meta_dev.span().subspan(off, fixed_meta_dev.size() - off), dt, dims);
}


ops::SamplingConfig Qwen35StepExecutor::build_row_sampling(const model::SequenceStepWork& w,
                                       std::int32_t batch_idx,
                                       std::int32_t width,
                                       bool& any_penalty,
                                       bool& any_mask_or_stoch,
                                       const ExecutionView& exec) {
    ops::SamplingConfig sc{};
    sc.temperature       = w.sampling.temperature;
    sc.top_k             = (w.sampling.top_k > 0)
                               ? std::min(w.sampling.top_k, ops::kSamplerCandidateCap)
                               : ops::kSamplerCandidateCap;
    sc.top_p             = w.sampling.top_p;
    sc.min_p             = w.sampling.min_p;
    sc.presence_penalty  = w.sampling.presence_penalty;
    sc.frequency_penalty = w.sampling.frequency_penalty;
    sc.seed              = w.sampling.seed;

    const bool has_pen = (sc.presence_penalty != 0.0F || sc.frequency_penalty != 0.0F);
    if (has_pen && token_counts_dev.size() > 0U && w.table_row < static_cast<std::uint32_t>(max_active_seqs)) {
        any_penalty = true;
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg.text.vocab_size) * sizeof(std::int32_t);
        const std::size_t row_off = static_cast<std::size_t>(w.table_row) * row_bytes;
        if (!row_penalties_zeroed[w.table_row]) {
            zero_device_bytes_kernel_async(token_counts_dev.span().subspan(row_off, row_bytes),
                                           exec);
            row_penalties_zeroed[w.table_row] = true;
        }
        sc.token_counts = reinterpret_cast<const std::int32_t*>(
            static_cast<const std::byte*>(token_counts_dev.data()) + row_off);
    }

    if (w.has_grammar_mask && !w.grammar_mask.empty()) {
        const std::size_t row_word_off =
            static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(meta_layout.max_w) *
            static_cast<std::size_t>(meta_layout.mask_words);
        const std::uint32_t* dev_base = reinterpret_cast<const std::uint32_t*>(
            static_cast<const std::byte*>(fixed_meta_dev.data()) +
            meta_layout.grammar_masks_off);
        const std::int32_t shard_word_off = weights.vocab_shard_begin / 32;
        sc.mask.words       = dev_base + row_word_off + shard_word_off;
        sc.mask.stride      = meta_layout.mask_words;
        sc.mask.vocab_begin = weights.vocab_shard_begin;
        (void)width;
    }
    if (sc.temperature > 0.0F || has_pen || sc.mask.words != nullptr) {
        any_mask_or_stoch = true;
    }
    return sc;
}


void Qwen35StepExecutor::execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si) {
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
    slot_had_output[ctx.command.flight_slot] = false;
    if (si.max_tokens <= 0) { return; }

    RaggedTextStepInput rin{};
    rin.slot_tokens   = si.max_tokens;
    rin.zero_source   = true;
    rin.microbatch_id = ctx.command.microbatch_id;
    Tensor dummy_norm{};
    text_exec.forward_ragged(rin, dummy_norm, nullptr, ws, exec);

    if (weights.owns_lm_head && mtp_exec != nullptr && si.max_mtp_pairs > 0) {
        ops::RaggedBatchView empty_rb{};
        ops::PagedKvTrackView empty_kv{};
        mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                         empty_kv, ws, exec, si.max_mtp_pairs, true);
    }
    if (weights.owns_lm_head && vtp_replicas > 1U && si.max_samp > 0) {
        auto ssc     = ws.scope();
        Tensor zh    = ws.alloc_tensor(DType::BF16, {H, si.max_samp});
        Tensor zpos  = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zlive = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zout  = ws.alloc_tensor(DType::I32, {si.max_samp});
        zero_device_bytes_kernel_async(zh.memory_span(), exec);
        zero_device_bytes_kernel_async(zpos.memory_span(), exec);
        zero_device_bytes_kernel_async(zlive.memory_span(), exec);
        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(fixed_meta_dev.data()) +
            meta_layout.sampling_cfgs_off);
        if (si.domain_any_ms) {
            auto* pin = static_cast<std::byte*>(slot_meta_pinned[ctx.command.flight_slot].data());
            auto* scfgs =
                reinterpret_cast<ops::SamplingConfig*>(pin + meta_layout.sampling_cfgs_off);
            for (std::int32_t bi = 0; bi < si.max_samp; ++bi) {
                scfgs[bi] = ops::SamplingConfig{};
            }
            const std::size_t sc_bytes =
                static_cast<std::size_t>(si.max_samp) * sizeof(ops::SamplingConfig);
            copy_bytes_async(fixed_meta_dev.span().subspan(meta_layout.sampling_cfgs_off, sc_bytes),
                             slot_meta_pinned[ctx.command.flight_slot].span().subspan(
                                 meta_layout.sampling_cfgs_off, sc_bytes),
                             exec);
        }
        vocab_exec.sample_step(zh, weights.output_head.weight, si.domain_any_ms ? sc_dev : nullptr,
                               zpos, zlive, Tensor{}, Tensor{}, !si.domain_any_ms,
                               ops::kSamplePurposePrefill, zout, Tensor{}, ws, exec);
    }
}


bool Qwen35StepExecutor::execute_step(const GpuStepContext& ctx) {
    const auto si = analyze_envelope(ctx);
    if (ctx.command.mode == model::StepMode::Prefill) { return execute_prefill(ctx, si); }
    return execute_batched_step(ctx, si);
}

std::vector<model::SequenceStepOutput>

Qwen35StepExecutor::decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) {
    std::vector<model::SequenceStepOutput> out;
    if (!weights.owns_lm_head || cmd.mode == model::StepMode::ZeroSource ||
        cmd.mode == model::StepMode::Idle || cmd.work.empty()) {
        return out;
    }
    if (cmd.mode == model::StepMode::Prefill) {
        const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data);
        std::size_t idx  = 0;
        for (const auto& w : cmd.work) {
            if (!w.sample || w.input_tokens.empty()) { continue; }
            model::SequenceStepOutput o{};
            o.request_id = w.request_id;
            o.seq_id     = w.seq_id;
            o.generated_tokens.push_back(toks[idx++]);
            out.push_back(std::move(o));
        }
        return out;
    }
    if (cmd.mode == model::StepMode::Decode) {
        const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data);
        out.reserve(cmd.work.size());
        for (std::size_t b = 0; b < cmd.work.size(); ++b) {
            model::SequenceStepOutput o{};
            o.request_id = cmd.work[b].request_id;
            o.seq_id     = cmd.work[b].seq_id;
            o.generated_tokens.push_back(toks[b]);
            out.push_back(std::move(o));
        }
        return out;
    }
    if (cmd.mode == model::StepMode::SpeculativeVerify) {
        const std::int32_t W = static_cast<std::int32_t>(cmd.verify_width);
        const std::size_t B  = cmd.work.size();
        const auto* ltoks    = reinterpret_cast<const std::int32_t*>(staging.data);
        const auto* lcnts =
            reinterpret_cast<const std::int32_t*>(staging.data + W * B * sizeof(std::int32_t));
        out.reserve(B);
        for (std::size_t b = 0; b < B; ++b) {
            const auto& w          = cmd.work[b];
            const std::int32_t cnt = std::clamp(lcnts[b], 1, W);
            const std::uint32_t k_prop =
                std::min<std::uint32_t>(w.draft_budget, static_cast<std::uint32_t>(W - 1));
            model::SequenceStepOutput o{};
            o.request_id      = w.request_id;
            o.seq_id          = w.seq_id;
            o.proposed_drafts = k_prop;
            o.accepted_drafts = static_cast<std::uint32_t>(std::max(0, cnt - 1));
            for (std::int32_t j = 0; j < cnt; ++j) {
                o.generated_tokens.push_back(ltoks[b * static_cast<std::size_t>(W) + j]);
            }
            out.push_back(std::move(o));
        }
        return out;
    }
    return out;
}


void Qwen35StepExecutor::on_release_sequence(std::uint32_t /*replica_id*/, context::SequenceId seq_id) {
    vision_store.release_sequence(seq_id);
}


} // namespace ninfer::models::qwen3_5
