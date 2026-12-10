#include "qwen3_5/program/internal.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ninfer::models::qwen3_5 {

StepMetaLayout StepMetaLayout::build(std::int32_t max_b, std::int32_t max_width,
                                     std::int32_t vocab_size, std::int32_t vocab_shard_begin,
                                     std::int32_t vocab_shard_rows) {
    StepMetaLayout l{};
    l.max_batch        = std::max<std::int32_t>(1, max_b);
    l.max_w            = std::max<std::int32_t>(1, max_width);
    l.mask_words       = (vocab_size + 31) / 32;
    l.shard_word_begin = vocab_shard_begin / 32;
    const std::int32_t shard_word_end =
        (vocab_shard_begin + std::max<std::int32_t>(1, vocab_shard_rows) + 31) / 32;
    l.shard_mask_words   = std::max<std::int32_t>(1, shard_word_end - l.shard_word_begin);
    l.shard_vocab_origin = l.shard_word_begin * 32;

    std::size_t cur = 0;
    auto alloc      = [&](std::size_t bytes, std::size_t align = 64) {
        cur             = align_up(cur, align);
        std::size_t off = cur;
        cur += bytes;
        return off;
    };
    const auto b = static_cast<std::size_t>(l.max_batch);
    const auto w = static_cast<std::size_t>(l.max_w);

    // Body-immutable fields
    l.tokens_off       = alloc(b * sizeof(std::int32_t));
    l.positions_off    = alloc(b * sizeof(std::int32_t));
    l.prev_pos_off     = alloc(b * sizeof(std::int32_t));
    l.table_rows_off   = alloc(b * sizeof(std::int32_t));
    l.use_gpu_prev_off = alloc(b * sizeof(std::int32_t));
    l.state_src_off    = alloc(b * sizeof(std::int64_t));
    l.state_dst_off    = alloc(b * sizeof(std::int64_t));
    l.emb_enabled_off  = alloc(b * w * sizeof(std::int32_t));

    // Decision-mutable contiguous suffix (updated in 1 async DMA during on_decision_batch)
    cur                  = align_up(cur, 64);
    l.decision_begin_off = cur;
    l.live_rows_off      = alloc(b * sizeof(std::int32_t));
    l.extents_off        = alloc(b * sizeof(std::int32_t));
    l.valid_cols_off     = alloc(b * sizeof(std::int32_t));
    l.sampling_cfgs_off  = alloc(b * sizeof(ops::SamplingConfig), alignof(ops::SamplingConfig));
    l.header_bytes       = align_up(cur, 64);
    l.grammar_masks_off  = alloc(b * w * static_cast<std::size_t>(l.shard_mask_words) *
                                 sizeof(std::uint32_t));
    l.total_bytes        = align_up(cur, 256);
    l.decision_bytes     = l.total_bytes - l.decision_begin_off;
    return l;
}

RaggedGraphMetaLayout RaggedGraphMetaLayout::build(std::int32_t max_graph_tokens,
                                                   std::int32_t max_b) {
    RaggedGraphMetaLayout l{};
    l.max_tokens    = std::max<std::int32_t>(1, max_graph_tokens);
    l.max_seqs      = std::max<std::int32_t>(2, max_b);
    std::size_t cur = 0;
    auto alloc      = [&](std::size_t bytes) {
        cur             = align_up(cur, 64);
        std::size_t off = cur;
        cur += bytes;
        return off;
    };
    const auto nt = static_cast<std::size_t>(l.max_tokens);
    const auto ns = static_cast<std::size_t>(l.max_seqs);
    l.p1d_off     = alloc(nt * sizeof(std::int32_t));
    l.p3d_off     = alloc(nt * 3U * sizeof(std::int32_t));
    l.cu_off      = alloc((ns + 1U) * sizeof(std::int32_t));
    l.row_off     = alloc(ns * sizeof(std::int32_t));
    l.sst_off     = alloc(ns * sizeof(std::int64_t));
    l.dst_off     = alloc(ns * sizeof(std::int64_t));
    l.total_bytes = align_up(cur, 256);
    return l;
}

OutputStagingLayout OutputStagingLayout::compute(std::int32_t rows, std::int32_t width,
                                                 bool has_counts, bool has_logprobs,
                                                 std::int32_t top_lp_k) noexcept {
    OutputStagingLayout l{};
    l.rows         = std::max<std::int32_t>(0, rows);
    l.width        = std::max<std::int32_t>(1, width);
    l.has_counts   = has_counts;
    l.has_logprobs = has_logprobs;
    l.top_lp_k     = has_logprobs ? std::clamp(top_lp_k, 0, kMaxTopLogprobs) : 0;
    if (l.rows <= 0) { return l; }

    const std::size_t r = static_cast<std::size_t>(l.rows);
    const std::size_t w = static_cast<std::size_t>(l.width);
    std::size_t cur     = 0;

    l.tok_off   = cur;
    l.tok_bytes = r * w * sizeof(std::int32_t);
    cur += l.tok_bytes;

    if (has_counts) {
        cur         = align_up(cur, 64);
        l.cnt_off   = cur;
        l.cnt_bytes = r * sizeof(std::int32_t);
        cur += l.cnt_bytes;
    }

    if (has_logprobs) {
        cur         = align_up(cur, 64);
        l.slp_off   = cur;
        l.slp_bytes = r * w * sizeof(float);
        cur += l.slp_bytes;
        if (l.top_lp_k > 0) {
            const std::size_t k = static_cast<std::size_t>(l.top_lp_k);
            cur                 = align_up(cur, 64);
            l.tid_off           = cur;
            l.tid_bytes         = r * w * k * sizeof(std::int32_t);
            cur += l.tid_bytes;

            cur         = align_up(cur, 64);
            l.tlp_off   = cur;
            l.tlp_bytes = r * w * k * sizeof(float);
            cur += l.tlp_bytes;
        }
    }
    l.total_bytes = align_up(cur, 64);
    return l;
}

bool is_ragged_step(const model::StepCommand& cmd) noexcept {
    if (cmd.mode == model::StepMode::Prefill) { return true; }
    for (const auto& w : cmd.work) {
        if (w.kind == model::SequenceWorkKind::Prefill) { return true; }
    }
    return false;
}

AdpSlotPlan compute_adp_slot_plan(const model::StepCommand& cmd, std::uint32_t adp_size,
                                  std::uint32_t adp_rank, bool use_graph,
                                  std::span<const std::uint32_t> graph_buckets,
                                  std::uint32_t forced_b_slot) noexcept {
    AdpSlotPlan plan{};
    plan.adp_size = std::max<std::int32_t>(1, static_cast<std::int32_t>(adp_size));
    plan.adp_rank = static_cast<std::int32_t>(adp_rank);
    plan.B_all    = std::min<std::int32_t>(static_cast<std::int32_t>(cmd.work.size()),
                                           kMaxAdpStackBatch);
    std::array<std::int32_t, kMaxAdpStackBatch> owners{};
    std::array<std::int32_t, kMaxAdpStackBatch> ords{};

    for (std::int32_t i = 0; i < plan.B_all; ++i) {
        const std::int32_t ow =
            static_cast<std::int32_t>(cmd.work[static_cast<std::size_t>(i)].seq_id % adp_size);
        owners[static_cast<std::size_t>(i)] = ow;
        ords[static_cast<std::size_t>(i)]   = plan.per_lane[static_cast<std::size_t>(ow)]++;
    }
    plan.B_loc            = plan.per_lane[static_cast<std::size_t>(plan.adp_rank)];
    std::int32_t max_lane = 1;
    for (std::int32_t r = 0; r < plan.adp_size; ++r) {
        max_lane = std::max(max_lane, plan.per_lane[static_cast<std::size_t>(r)]);
    }

    std::int32_t b_slot = max_lane;
    if (forced_b_slot > 0U) {
        b_slot = std::max(b_slot, static_cast<std::int32_t>(forced_b_slot));
    } else if (use_graph && !graph_buckets.empty()) {
        for (const std::uint32_t gb : graph_buckets) {
            if (static_cast<std::int32_t>(gb) >= max_lane) {
                b_slot = static_cast<std::int32_t>(gb);
                break;
            }
        }
    }
    plan.B_slot    = std::max<std::int32_t>(1, b_slot);
    plan.B_all_pad = plan.adp_size * plan.B_slot;
    for (std::int32_t i = 0; i < plan.B_all; ++i) {
        plan.work_to_slot[static_cast<std::size_t>(i)] =
            owners[static_cast<std::size_t>(i)] * plan.B_slot + ords[static_cast<std::size_t>(i)];
    }
    return plan;
}

bool Qwen35StepExecutor::is_token_authority() const noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    return st.weights.owns_lm_head && rid.tp.rank == 0U && rid.pcp.rank == 0U &&
           rid.adp.rank == 0U;
}

EnvelopeSyncInfo Qwen35StepExecutor::analyze_envelope(const GpuStepContext& ctx) const noexcept {
    EnvelopeSyncInfo si{};
    const auto& rid = st.topo.rank(st.config.rank);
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
        const bool rc_ragged = is_ragged_step(rc);
        const std::int32_t rc_w =
            (rc.mode == model::StepMode::SpeculativeVerify)
                ? static_cast<std::int32_t>(rc.verify_width)
                : 1;
        const std::int32_t rc_b =
            (!rc_ragged && rc.use_graph && rc.graph_bucket_rows > 0U)
                ? static_cast<std::int32_t>(rc.graph_bucket_rows)
                : static_cast<std::int32_t>(rc.work.size());
        if (!rc_ragged) { si.max_batch = std::max(si.max_batch, rc_b); }
        for (const auto& w : rc.work) {
            if (w.sampling.return_logprobs) {
                si.domain_any_lp = true;
                si.domain_any_ms = true;
            }
            if (w.sampling.temperature > 0.0F || w.sampling.presence_penalty != 0.0F ||
                w.sampling.frequency_penalty != 0.0F || w.sampling.repetition_penalty != 1.0F ||
                w.has_grammar_mask || !w.grammar_mask.empty()) {
                si.domain_any_ms = true;
            }
            if (rc_ragged) {
                const std::int32_t n =
                    (w.kind == model::SequenceWorkKind::Prefill)
                        ? static_cast<std::int32_t>(w.input_tokens.size())
                        : 1;
                rc_toks += n;
                if (w.sample && n > 0) { ++rc_samp; }
                rc_pairs += std::max(0, n - (w.token_offset == 0U ? 1 : 0));
            }
        }
        if (!rc_ragged) {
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

void Qwen35StepExecutor::pp_ctrl_broadcast_forward(Tensor& t, const ExecutionView& compute_exec) {
    const auto& rid = st.topo.rank(st.config.rank);
    if (rid.pp.size <= 1U) { return; }
    const ExecutionView& p_exec =
        st.comm_bindings.pipeline_exec ? *st.comm_bindings.pipeline_exec : compute_exec;
    pp_ctrl_ev_a.record(compute_exec);
    pp_ctrl_ev_a.wait(p_exec);
    if (rid.pp.rank > 0U && st.comm_bindings.pp_prev_group != nullptr) {
        group_broadcast(st.comm_bindings.pp_prev_group, t, 0U, p_exec);
    }
    if (rid.pp.rank + 1U < rid.pp.size && st.comm_bindings.pp_next_group != nullptr) {
        group_broadcast(st.comm_bindings.pp_next_group, t, 0U, p_exec);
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
    vtp_replicas    = st.topo.config.vocab_tp_size / std::max(1U, st.topo.config.tp_size);
    slot_had_output.assign(st.max_flight_slots, false);
    pending_decisions.resize(st.max_flight_slots);
    bind_graph_scratch();
}

std::size_t Qwen35StepExecutor::required_graph_scratch_bytes(
    const Qwen35Config& cfg, std::int32_t max_graph_b, std::int32_t max_local_b,
    std::int32_t max_w, bool enable_mtp, bool enable_dflash, bool enable_pp, bool enable_adp,
    std::int32_t max_ragged_graph_tokens) {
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
    if (enable_adp) {
        (void)s.alloc_tensor(DType::BF16, {H, max_local_b * max_w}); // adp_norm_loc
        if (enable_mtp) {
            (void)s.alloc_tensor(DType::BF16, {H, max_local_b}); // adp_mtp_norm_loc
        }
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        (void)s.alloc_tensor(DType::I32, {K, max_graph_b});     // drafts
        (void)s.alloc_tensor(DType::I32, {max_graph_b});        // draft_step
        (void)s.alloc_tensor(DType::I32, {max_w, max_graph_b}); // verify_ids
        (void)s.alloc_tensor(DType::I32, {max_w, max_graph_b}); // verify_pos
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
    }
    if (enable_dflash && cfg.dflash.present) {
        const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
        (void)s.alloc_tensor(DType::BF16, {nt * H, T}); // dflash_cap
        if (enable_adp) {
            (void)s.alloc_tensor(DType::BF16, {nt * H, max_local_b * max_w}); // dflash_cap_loc
        }
        if (cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk = static_cast<std::int32_t>(cfg.dflash.selector_top_k);
            const std::int32_t K    = max_w - 1;
            (void)s.alloc_tensor(DType::I32, {topk, K, max_graph_b});
            (void)s.alloc_tensor(DType::FP32, {topk, K, max_graph_b});
            (void)s.alloc_tensor(DType::FP32, {K, max_graph_b});
        }
    }
    if (max_ragged_graph_tokens > 0) {
        const std::int32_t nr = max_ragged_graph_tokens;
        (void)s.alloc_tensor(DType::BF16, {H, nr}); // ragged_embed
        (void)s.alloc_tensor(DType::BF16, {H, nr}); // ragged_norm
        if (enable_mtp) {
            (void)s.alloc_tensor(DType::BF16, {H, nr}); // ragged_raw
        }
        if (enable_dflash && cfg.dflash.present) {
            const std::int32_t nt = static_cast<std::int32_t>(cfg.dflash.target_layer_ids.size());
            (void)s.alloc_tensor(DType::BF16, {nt * H, nr}); // ragged_dflash_cap
        }
        if (enable_pp) {
            (void)s.alloc_tensor(DType::BF16, {H, nr}); // ragged_pp_in
            (void)s.alloc_tensor(DType::BF16, {H, nr}); // ragged_pp_out
        }
    }
    return s.peak_bytes(256) + 4096U;
}

void Qwen35StepExecutor::bind_graph_scratch() {
    const auto& rid                = st.topo.rank(st.config.rank);
    const std::int32_t H           = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t max_graph_b = st.meta_layout.max_batch;
    const std::int32_t max_local_b =
        std::max<std::int32_t>(1, static_cast<std::int32_t>(st.config.max_batch_size));
    const std::int32_t max_w = st.meta_layout.max_w;
    const std::int32_t T     = max_graph_b * max_w;
    const bool enable_pp     = (rid.pp.size > 1U);
    const bool enable_adp    = (rid.adp.size > 1U);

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
    if (enable_adp) {
        g_adp_norm_loc = a.alloc_tensor(DType::BF16, {H, max_local_b * max_w});
        if (st.mtp_exec != nullptr) {
            g_adp_mtp_norm_loc = a.alloc_tensor(DType::BF16, {H, max_local_b});
        }
    }
    if (max_w > 1) {
        const std::int32_t K = max_w - 1;
        g_drafts             = a.alloc_tensor(DType::I32, {K, max_graph_b});
        g_draft_step         = a.alloc_tensor(DType::I32, {max_graph_b});
        g_verify_ids         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
        g_verify_pos         = a.alloc_tensor(DType::I32, {max_w, max_graph_b});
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
        g_mtp_pos_cur = a.alloc_tensor(DType::I32, {max_graph_b});
    }
    if (st.dflash_exec != nullptr && st.model_cfg.dflash.present) {
        const std::int32_t nt =
            static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
        g_dflash_cap = a.alloc_tensor(DType::BF16, {nt * H, T});
        if (enable_adp) {
            g_dflash_cap_loc = a.alloc_tensor(DType::BF16, {nt * H, max_local_b * max_w});
        }
        if (st.model_cfg.dflash.is_v2 && max_w > 1) {
            const std::int32_t topk =
                static_cast<std::int32_t>(st.model_cfg.dflash.selector_top_k);
            const std::int32_t K = max_w - 1;
            g_df2_cids           = a.alloc_tensor(DType::I32, {topk, K, max_graph_b});
            g_df2_pq             = a.alloc_tensor(DType::FP32, {topk, K, max_graph_b});
            g_df2_conf           = a.alloc_tensor(DType::FP32, {K, max_graph_b});
        }
    }
    if (st.max_ragged_graph_tokens > 0) {
        const std::int32_t nr = st.max_ragged_graph_tokens;
        g_ragged_embed        = a.alloc_tensor(DType::BF16, {H, nr});
        g_ragged_norm         = a.alloc_tensor(DType::BF16, {H, nr});
        if (st.mtp_exec != nullptr) { g_ragged_raw = a.alloc_tensor(DType::BF16, {H, nr}); }
        if (st.dflash_exec != nullptr && st.model_cfg.dflash.present) {
            const std::int32_t nt =
                static_cast<std::int32_t>(st.model_cfg.dflash.target_layer_ids.size());
            g_ragged_dflash_cap = a.alloc_tensor(DType::BF16, {nt * H, nr});
        }
        if (enable_pp) {
            g_ragged_pp_in  = a.alloc_tensor(DType::BF16, {H, nr});
            g_ragged_pp_out = a.alloc_tensor(DType::BF16, {H, nr});
        }
    }
}

MemorySpan Qwen35StepExecutor::arena_span(const ArenaBacking& a) const noexcept {
    return MemorySpan{const_cast<std::byte*>(a.data()), a.size(), a.memory_kind(), a.device_id()};
}

Tensor Qwen35StepExecutor::meta_tensor(std::size_t off, DType dt,
                                       std::initializer_list<std::int32_t> dims) const {
    return Tensor(st.fixed_meta_dev.span().subspan(off, st.fixed_meta_dev.size() - off), dt, dims);
}

ops::SamplingConfig Qwen35StepExecutor::build_row_sampling(const model::SequenceStepWork& w,
                                                           bool& any_penalty,
                                                           bool& any_mask_or_stoch,
                                                           bool& any_logprobs,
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
    if (w.sampling.return_logprobs) {
        sc.logprob_top_k = std::clamp<std::int32_t>(static_cast<std::int32_t>(w.sampling.top_logprobs),
                                                    0, kMaxTopLogprobs);
        any_logprobs     = true;
    }

    const bool has_pen = (sc.presence_penalty != 0.0F || sc.frequency_penalty != 0.0F);
    if (has_pen && st.token_counts_dev.size() > 0U &&
        w.table_row < static_cast<std::uint32_t>(max_active_seqs)) {
        any_penalty = true;
        const std::size_t row_bytes =
            static_cast<std::size_t>(st.model_cfg.text.vocab_size) * sizeof(std::int32_t);
        const std::size_t row_off = static_cast<std::size_t>(w.table_row) * row_bytes;
        if (!st.row_penalties_zeroed[w.table_row]) {
            zero_device_bytes_kernel_async(st.token_counts_dev.span().subspan(row_off, row_bytes),
                                           exec);
            st.row_penalties_zeroed[w.table_row] = true;
        }
        sc.token_counts = reinterpret_cast<const std::int32_t*>(
            static_cast<const std::byte*>(st.token_counts_dev.data()) + row_off);
    }

    if (sc.temperature > 0.0F || has_pen || w.sampling.return_logprobs) {
        any_mask_or_stoch = true;
    }
    return sc;
}

std::size_t Qwen35StepExecutor::pack_compact_grammar_mask_row(
    ops::SamplingConfig& scfg, std::span<const std::uint32_t> full_mask, std::int32_t active_cols,
    std::uint32_t* dst_pinned_words, std::size_t& compact_words_cursor) const noexcept {
    if (full_mask.empty() || active_cols <= 0) {
        scfg.mask = ops::SamplingMask{};
        return compact_words_cursor;
    }
    const std::size_t cols_u = static_cast<std::size_t>(active_cols);
    // Derive exact tokenizer-vocab column stride (may be smaller than padded model vocab_size!).
    const std::size_t src_col_words =
        (cols_u > 0U && (full_mask.size() % cols_u) == 0U && full_mask.size() >= cols_u)
            ? (full_mask.size() / cols_u)
            : static_cast<std::size_t>(st.meta_layout.mask_words);
    const std::size_t sw_beg      = static_cast<std::size_t>(st.meta_layout.shard_word_begin);
    const std::size_t sw_cnt      = static_cast<std::size_t>(st.meta_layout.shard_mask_words);
    const std::size_t max_storage = static_cast<std::size_t>(st.meta_layout.max_batch) *
                                    static_cast<std::size_t>(st.meta_layout.max_w) * sw_cnt;
    if (compact_words_cursor + cols_u * sw_cnt > max_storage) {
        scfg.mask = ops::SamplingMask{};
        return compact_words_cursor;
    }
    const std::size_t row_start = compact_words_cursor;
    for (std::size_t c = 0; c < cols_u; ++c) {
        const std::size_t col_beg = c * src_col_words;
        const std::size_t col_end = std::min(full_mask.size(), col_beg + src_col_words);
        const std::size_t src_off = col_beg + sw_beg;
        std::uint32_t* dst        = dst_pinned_words + compact_words_cursor;
        const std::size_t avail   = (src_off < col_end) ? std::min(sw_cnt, col_end - src_off) : 0U;
        if (avail > 0U) {
            std::memcpy(dst, full_mask.data() + src_off, avail * sizeof(std::uint32_t));
        }
        if (avail < sw_cnt) {
            std::memset(dst + avail, 0, (sw_cnt - avail) * sizeof(std::uint32_t));
        }
        compact_words_cursor += sw_cnt;
    }
    const auto* dev_base = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
        st.meta_layout.grammar_masks_off);
    scfg.mask.words       = dev_base + row_start;
    scfg.mask.stride      = static_cast<std::int32_t>(sw_cnt);
    scfg.mask.vocab_begin = st.meta_layout.shard_vocab_origin;
    return compact_words_cursor;
}

ops::LogprobOutputs Qwen35StepExecutor::make_batched_logprob_outputs(std::int32_t B, std::int32_t W,
                                                                     bool enabled) const {
    ops::LogprobOutputs lp{};
    if (!enabled || B <= 0 || W <= 0) { return lp; }
    if (W == 1) {
        lp.sampled_logprobs = Tensor(g_sampled_logprobs.memory_span(), DType::FP32, {B});
        lp.top_token_ids    = Tensor(g_top_token_ids.memory_span(), DType::I32, {kMaxTopLogprobs, B});
        lp.top_logprobs     = Tensor(g_top_logprobs.memory_span(), DType::FP32, {kMaxTopLogprobs, B});
    } else {
        lp.sampled_logprobs = Tensor(g_sampled_logprobs.memory_span(), DType::FP32, {W, B});
        lp.top_token_ids    = Tensor(g_top_token_ids.memory_span(), DType::I32,
                                     {kMaxTopLogprobs, W, B});
        lp.top_logprobs     = Tensor(g_top_logprobs.memory_span(), DType::FP32,
                                     {kMaxTopLogprobs, W, B});
    }
    return lp;
}

void Qwen35StepExecutor::enqueue_batched_output_d2h(const BatchedStepBinding& b, MemorySpan staging,
                                                    const ExecutionView& exec) const {
    const std::int32_t rows = b.is_adp ? b.B : b.B_act;
    if (!st.weights.owns_lm_head || rows <= 0) { return; }
    const auto sl = OutputStagingLayout::compute(rows, b.W, b.is_spec, b.any_lp,
                                                 b.any_lp ? kMaxTopLogprobs : 0);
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
}

void Qwen35StepExecutor::execute_zero_source_non_spec(const GpuStepContext& ctx,
                                                      const EnvelopeSyncInfo& si) {
    const auto& exec     = ctx.compute_stream;
    auto& ws             = ctx.workspace;
    const std::int32_t H = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    slot_had_output[ctx.command.flight_slot] = false;
    if (si.max_tokens <= 0) { return; }

    RaggedTextStepInput rin{};
    rin.slot_tokens   = si.max_tokens;
    rin.zero_source   = true;
    rin.microbatch_id = ctx.command.microbatch_id;
    Tensor dummy_norm{};
    st.text_exec->forward_ragged(rin, dummy_norm, nullptr, ws, exec);

    if (st.weights.owns_lm_head && st.mtp_exec != nullptr && si.max_mtp_pairs > 0) {
        ops::RaggedBatchView empty_rb{};
        ops::PagedKvTrackView empty_kv{};
        st.mtp_exec->forward_ragged_history(Tensor{}, Tensor{}, Tensor{}, Tensor{}, empty_rb,
                                            empty_kv, ws, exec, si.max_mtp_pairs, true);
    }
    if (st.weights.owns_lm_head && vtp_replicas > 1U && si.max_samp > 0) {
        auto ssc     = ws.scope();
        Tensor zh    = ws.alloc_tensor(DType::BF16, {H, si.max_samp});
        Tensor zpos  = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zlive = ws.alloc_tensor(DType::I32, {si.max_samp});
        Tensor zout  = ws.alloc_tensor(DType::I32, {si.max_samp});
        zero_device_bytes_kernel_async(zh.memory_span(), exec);
        zero_device_bytes_kernel_async(zpos.memory_span(), exec);
        zero_device_bytes_kernel_async(zlive.memory_span(), exec);
        const auto* sc_dev = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(st.fixed_meta_dev.data()) +
            st.meta_layout.sampling_cfgs_off);
        if (si.domain_any_ms) {
            auto* pin = static_cast<std::byte*>(st.slot_meta_pinned[ctx.command.flight_slot].data());
            auto* scfgs =
                reinterpret_cast<ops::SamplingConfig*>(pin + st.meta_layout.sampling_cfgs_off);
            for (std::int32_t bi = 0; bi < si.max_samp; ++bi) {
                scfgs[bi] = ops::SamplingConfig{};
            }
            const std::size_t sc_bytes =
                static_cast<std::size_t>(si.max_samp) * sizeof(ops::SamplingConfig);
            copy_bytes_async(
                st.fixed_meta_dev.span().subspan(st.meta_layout.sampling_cfgs_off, sc_bytes),
                st.slot_meta_pinned[ctx.command.flight_slot].span().subspan(
                    st.meta_layout.sampling_cfgs_off, sc_bytes),
                exec);
        }
        const auto lp = make_batched_logprob_outputs(si.max_samp, 1, si.domain_any_lp);
        st.vocab_exec->sample_step(zh, st.weights.output_head.weight,
                                   si.domain_any_ms ? sc_dev : nullptr, zpos, zlive, Tensor{},
                                   Tensor{}, !si.domain_any_ms, ops::kSamplePurposePrefill, zout,
                                   Tensor{}, ws, exec, lp.enabled() ? &lp : nullptr);
    }
}

StepSubmitStatus Qwen35StepExecutor::execute_step(const GpuStepContext& ctx) {
    const auto si = analyze_envelope(ctx);
    return is_ragged_step(ctx.command) ? execute_ragged(ctx, si) : execute_batched_step(ctx, si);
}

std::optional<model::DecisionNeeded>
Qwen35StepExecutor::poll_decision(const model::StepCommand& command, std::uint64_t /*now_ns*/) {
    if (command.flight_slot >= pending_decisions.size()) { return std::nullopt; }
    const auto& pd = pending_decisions[command.flight_slot];
    if (!pd.active || pd.step_id != command.step_id) { return std::nullopt; }
    if (!is_token_authority()) { return std::nullopt; }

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

StepSubmitStatus Qwen35StepExecutor::on_decision_batch(const GpuDecisionContext& ctx) {
    if (ctx.flight_slot >= pending_decisions.size()) { return StepSubmitStatus::Completed; }
    auto& slot_pd = pending_decisions[ctx.flight_slot];
    if (!slot_pd.active || slot_pd.step_id != ctx.batch.step_id) {
        return StepSubmitStatus::Completed;
    }
    PendingDecisionState pd = slot_pd;
    slot_pd.active          = false;

    if (ctx.batch.abort_discard) {
        slot_had_output[ctx.flight_slot] = false;
        return StepSubmitStatus::Completed;
    }

    const auto& cmd  = ctx.command;
    const auto& exec = ctx.compute_stream;
    auto& ws         = ctx.workspace;
    auto& b          = pd.binding;
    const auto& si   = pd.sync_info;

    // Pack all updated decision-mutable metadata + compact shard grammar masks into slot_decision_pinned.
    auto* dpin      = static_cast<std::byte*>(st.slot_decision_pinned[ctx.flight_slot].data());
    const std::size_t base_off = st.meta_layout.decision_begin_off;
    auto* h_live    = reinterpret_cast<std::int32_t*>(dpin + (st.meta_layout.live_rows_off - base_off));
    auto* h_ext     = reinterpret_cast<std::int32_t*>(dpin + (st.meta_layout.extents_off - base_off));
    auto* h_vcol    = reinterpret_cast<std::int32_t*>(dpin + (st.meta_layout.valid_cols_off - base_off));
    auto* h_scfg    = reinterpret_cast<ops::SamplingConfig*>(
        dpin + (st.meta_layout.sampling_cfgs_off - base_off));
    auto* h_gmask   = reinterpret_cast<std::uint32_t*>(
        dpin + (st.meta_layout.grammar_masks_off - base_off));

    for (std::int32_t s = 0; s < b.B; ++s) {
        h_live[s] = 0;
        h_ext[s]  = 0;
        h_vcol[s] = 0;
        h_scfg[s] = ops::SamplingConfig{};
    }

    auto find_decision = [&](context::SequenceId seq_id) -> const model::SequenceDecisionInput* {
        for (const auto& inp : ctx.batch.inputs) {
            if (inp.seq_id == seq_id) { return &inp; }
        }
        return nullptr;
    };

    bool any_pen = false, any_ms = false, any_lp = false;
    std::size_t compact_words = 0;
    for (std::int32_t i = 0; i < b.B_act; ++i) {
        const auto& w             = cmd.work[static_cast<std::size_t>(i)];
        const std::int32_t slot_b = b.is_adp ? b.adp_plan.work_to_slot[static_cast<std::size_t>(i)] : i;
        const auto* dec           = find_decision(w.seq_id);
        if (dec != nullptr && dec->dead_end) {
            h_live[slot_b] = 0;
            h_ext[slot_b]  = 0;
            h_vcol[slot_b] = 0;
            h_scfg[slot_b] = ops::SamplingConfig{};
            continue;
        }
        h_live[slot_b] = 1;
        std::int32_t k_eff = 0;
        if (b.is_spec) {
            const std::int32_t k_bud =
                std::min<std::int32_t>(static_cast<std::int32_t>(w.draft_budget), b.W - 1);
            k_eff = (dec != nullptr)
                        ? std::min<std::int32_t>(static_cast<std::int32_t>(dec->approved_drafts.size()),
                                                 k_bud)
                        : k_bud;
        }
        h_ext[slot_b]  = k_eff;
        h_vcol[slot_b] = 1 + k_eff;
        h_scfg[slot_b] = build_row_sampling(w, any_pen, any_ms, any_lp, exec);
        if (dec != nullptr && dec->mask_active && !dec->grammar_mask.empty()) {
            (void)pack_compact_grammar_mask_row(h_scfg[slot_b], dec->grammar_mask, 1 + k_eff,
                                                h_gmask, compact_words);
            any_ms = true;
        }
    }

    if (si.coupled && si.domain_any_lp) { any_lp = true; }
    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    b.any_pen = any_pen;
    b.any_ms  = any_ms;
    b.any_lp  = any_lp;
    b.spath   = any_lp ? common::SamplingPathKind::CandidateLogprob
                       : (any_ms ? common::SamplingPathKind::CandidateMasked
                                 : common::SamplingPathKind::FastGreedy);
    b.tcnt_t  = (b.spath != common::SamplingPathKind::FastGreedy)
                    ? Tensor(st.token_counts_dev.span(), DType::I32,
                             {static_cast<std::int32_t>(st.model_cfg.text.vocab_size),
                              max_active_seqs})
                    : Tensor{};

    // Single compact async H2D uploading live_rows + extents + valid_cols + sampling_cfgs + shard masks!
    const std::size_t dec_copy_bytes =
        (st.meta_layout.grammar_masks_off - base_off) + compact_words * sizeof(std::uint32_t);
    copy_bytes_async(st.fixed_meta_dev.span().subspan(base_off, dec_copy_bytes),
                     st.slot_decision_pinned[ctx.flight_slot].span().subspan(0, dec_copy_bytes),
                     exec);

    if (pd.stage == model::DecisionStage::HeadSampling) {
        if (b.is_adp) {
            run_adp_decode_head(b, ws, exec);
        } else {
            run_decode_split_head(si, b, ws, exec);
        }
    } else {
        if (b.is_adp) {
            run_adp_spec_decision(b, ws, exec);
        } else {
            run_spec_decision_stage(b, ws, exec);
        }
    }

    slot_had_output[ctx.flight_slot] = (st.weights.owns_lm_head && b.B_act > 0);
    enqueue_batched_output_d2h(b, ctx.output_staging, exec);
    return StepSubmitStatus::Completed;
}

std::vector<model::SequenceStepOutput>
Qwen35StepExecutor::decode_outputs(const model::StepCommand& cmd, ConstMemorySpan staging) {
    std::vector<model::SequenceStepOutput> out;
    if (!st.weights.owns_lm_head || cmd.mode == model::StepMode::ZeroSource ||
        cmd.mode == model::StepMode::Idle || cmd.work.empty()) {
        return out;
    }

    auto unpack_token_lp = [&](const model::SequenceStepWork& w, const OutputStagingLayout& sl,
                               std::size_t flat_idx, TokenId tok_id) -> model::TokenLogprob {
        model::TokenLogprob tlp{};
        tlp.token_id = tok_id;
        const auto* slps = reinterpret_cast<const float*>(staging.data + sl.slp_off);
        tlp.logprob      = slps[flat_idx];
        const std::int32_t want_k = std::clamp<std::int32_t>(
            static_cast<std::int32_t>(w.sampling.top_logprobs), 0, sl.top_lp_k);
        if (want_k > 0 && sl.tid_bytes > 0U) {
            const auto* tids = reinterpret_cast<const std::int32_t*>(staging.data + sl.tid_off);
            const auto* tlps = reinterpret_cast<const float*>(staging.data + sl.tlp_off);
            const std::size_t base = flat_idx * static_cast<std::size_t>(sl.top_lp_k);
            tlp.top_logprobs.reserve(static_cast<std::size_t>(want_k));
            for (std::int32_t k = 0; k < want_k; ++k) {
                const std::int32_t tid = tids[base + static_cast<std::size_t>(k)];
                const float lp         = tlps[base + static_cast<std::size_t>(k)];
                if (tid >= 0 && std::isfinite(lp)) {
                    tlp.top_logprobs.emplace_back(static_cast<TokenId>(tid), lp);
                }
            }
        }
        return tlp;
    };

    if (is_ragged_step(cmd)) {
        std::int32_t B_samp = 0;
        bool any_lp         = false;
        for (const auto& w : cmd.work) {
            const bool has_toks =
                (w.kind == model::SequenceWorkKind::Prefill) ? !w.input_tokens.empty() : true;
            if (!w.sample || !has_toks) { continue; }
            ++B_samp;
            if (w.sampling.return_logprobs) { any_lp = true; }
        }
        if (B_samp <= 0) { return out; }
        const auto sl =
            OutputStagingLayout::compute(B_samp, 1, false, any_lp, any_lp ? kMaxTopLogprobs : 0);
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
                auto tlp          = unpack_token_lp(w, sl, idx, tok_id);
                o.sampled_logprob = tlp.logprob;
                o.top_logprobs    = tlp.top_logprobs;
                o.token_logprobs.push_back(std::move(tlp));
            }
            out.push_back(std::move(o));
            ++idx;
        }
        return out;
    }

    const auto& rid    = st.topo.rank(st.config.rank);
    const bool use_adp = (rid.adp.size > 1U && st.comm_bindings.adp_group != nullptr);
    AdpSlotPlan adp_plan{};
    if (use_adp) {
        adp_plan = compute_adp_slot_plan(cmd, rid.adp.size, rid.adp.rank,
                                         cmd.use_graph && st.config.enable_graph,
                                         st.runtime_desc.model_spec.graph_buckets,
                                         forced_adp_b_slot);
    }

    bool any_lp = false;
    for (const auto& w : cmd.work) {
        if (w.sampling.return_logprobs) { any_lp = true; }
    }
    const std::int32_t rows =
        use_adp ? adp_plan.B_all_pad : static_cast<std::int32_t>(cmd.work.size());

    if (cmd.mode == model::StepMode::Decode) {
        const auto sl =
            OutputStagingLayout::compute(rows, 1, false, any_lp, any_lp ? kMaxTopLogprobs : 0);
        const auto* toks = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        out.reserve(cmd.work.size());
        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
            const auto& w          = cmd.work[i];
            const std::size_t slot = use_adp ? static_cast<std::size_t>(adp_plan.work_to_slot[i]) : i;
            const TokenId tok_id   = static_cast<TokenId>(toks[slot]);
            model::SequenceStepOutput o{};
            o.request_id = w.request_id;
            o.seq_id     = w.seq_id;
            o.generated_tokens.push_back(tok_id);
            if (w.sampling.return_logprobs && sl.has_logprobs) {
                auto tlp          = unpack_token_lp(w, sl, slot, tok_id);
                o.sampled_logprob = tlp.logprob;
                o.top_logprobs    = tlp.top_logprobs;
                o.token_logprobs.push_back(std::move(tlp));
            }
            out.push_back(std::move(o));
        }
        return out;
    }

    if (cmd.mode == model::StepMode::SpeculativeVerify) {
        const std::int32_t W = static_cast<std::int32_t>(cmd.verify_width);
        const auto sl =
            OutputStagingLayout::compute(rows, W, true, any_lp, any_lp ? kMaxTopLogprobs : 0);
        const auto* ltoks = reinterpret_cast<const std::int32_t*>(staging.data + sl.tok_off);
        const auto* lcnts = reinterpret_cast<const std::int32_t*>(staging.data + sl.cnt_off);
        out.reserve(cmd.work.size());
        for (std::size_t i = 0; i < cmd.work.size(); ++i) {
            const auto& w            = cmd.work[i];
            const std::size_t slot   = use_adp ? static_cast<std::size_t>(adp_plan.work_to_slot[i]) : i;
            const std::int32_t rcnt  = lcnts[slot];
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
                    const std::size_t flat = slot * static_cast<std::size_t>(W) + static_cast<std::size_t>(j);
                    const TokenId tok_id   = static_cast<TokenId>(ltoks[flat]);
                    o.generated_tokens.push_back(tok_id);
                    if (w.sampling.return_logprobs && sl.has_logprobs) {
                        auto tlp = unpack_token_lp(w, sl, flat, tok_id);
                        if (j == 0) {
                            o.sampled_logprob = tlp.logprob;
                            o.top_logprobs    = tlp.top_logprobs;
                        }
                        o.token_logprobs.push_back(std::move(tlp));
                    }
                }
            }
            out.push_back(std::move(o));
        }
        return out;
    }
    return out;
}

void Qwen35StepExecutor::on_release_vision_keys(std::span<const Hash128> keys) {
    if (!st.vision_output_pool.has_value()) { return; }
    for (const Hash128 key : keys) { st.vision_output_pool->release_pin(key); }
}

void Qwen35StepExecutor::on_release_sequence(std::uint32_t /*replica_id*/,
                                             context::SequenceId seq_id) {
    st.vision_store.release_sequence(seq_id);
}

} // namespace ninfer::models::qwen3_5
