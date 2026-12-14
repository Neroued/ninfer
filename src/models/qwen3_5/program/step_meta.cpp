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
    return st.weights.owns_lm_head && rid.tp.rank == 0U && rid.pcp.rank == 0U &&
           rid.adp.rank == 0U;
}

EnvelopeSyncInfo Qwen35StepExecutor::analyze_envelope(const GpuStepContext& ctx) noexcept {
    const auto& rid = st.topo.rank(st.config.rank);
    const bool is_coupled_dp =
        (ctx.envelope != nullptr && ctx.envelope->replica_commands.size() > 1U &&
         (vtp_replicas > 1U || rid.ep.size > 1U));
    return analyze_envelope_sync(ctx.envelope, is_coupled_dp, adp_lane_counts);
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
    vtp_replicas    = std::max(1U, rid.vocab_tp.size / (rid.tp.size * rid.pcp.size));
    slot_had_output.assign(st.max_flight_slots, false);
    slot_output_layout.assign(st.max_flight_slots, OutputStagingLayout{});
    slot_adp_plan.resize(st.max_flight_slots);
    if (rid.adp.size > 1U) {
        adp_lane_counts.resize(rid.adp.size);
        for (auto& plan : slot_adp_plan) {
            plan.adp_rank = static_cast<std::int32_t>(rid.adp.rank);
            plan.work_to_slot.reserve(std::max(st.config.max_batch_size, rid.adp.size));
        }
    }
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

void Qwen35StepExecutor::prepare_penalty_rows(std::span<const model::SequenceStepWork> rows,
                                              std::uint32_t flight_slot,
                                              const ExecutionView& exec) {
    if (st.token_counts_dev.size() == 0U) { return; }
    const std::uint32_t token_domain = st.weights.token_domain();
    const std::size_t row_bytes      = static_cast<std::size_t>(token_domain) * sizeof(std::int32_t);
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
        std::size_t valid_cnt = 0U;
        for (const TokenId tok : w.generated_tokens) {
            if (tok >= 0 && static_cast<std::uint32_t>(tok) < token_domain) { ++valid_cnt; }
        }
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
            std::size_t out_i = r.seed_offset;
            for (const TokenId tok : rows[r.work_index].generated_tokens) {
                if (tok >= 0 && static_cast<std::uint32_t>(tok) < token_domain) {
                    dst[out_i++] = tok;
                }
            }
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
                         {static_cast<std::int32_t>(token_domain)});
            ops::increment_token_counts(ids_t, row_t, exec);
        }
    }
}

ops::SamplingConfig Qwen35StepExecutor::build_row_sampling(const model::SequenceStepWork& w,
                                                           bool& any_penalty,
                                                           bool& any_mask_or_stoch,
                                                           bool& any_logprobs,
                                                           std::int32_t& max_top_lp_k,
                                                           const ExecutionView& exec) {
    ops::SamplingConfig sc{};
    sc.temperature       = w.sampling.temperature;
    sc.top_k             = (w.sampling.top_k > 0)
                               ? std::min(w.sampling.top_k, ops::kSamplerCandidateCap)
                               : ops::kSamplerCandidateCap;
    sc.top_p             = w.sampling.top_p;
    sc.min_p             = w.sampling.min_p;
    sc.presence_penalty   = w.sampling.presence_penalty;
    sc.frequency_penalty  = w.sampling.frequency_penalty;
    sc.repetition_penalty = w.sampling.repetition_penalty;
    sc.seed               = w.sampling.seed;
    if (w.sampling.return_logprobs) {
        sc.logprob_top_k = std::clamp<std::int32_t>(static_cast<std::int32_t>(w.sampling.top_logprobs),
                                                    0, kMaxTopLogprobs);
        any_logprobs     = true;
        max_top_lp_k     = std::max(max_top_lp_k, sc.logprob_top_k);
    }

    if (w.min_tokens_remaining > 0U && !w.sampling.ignore_eos) {
        sc.min_tokens_remaining = static_cast<std::int32_t>(
            std::min<std::uint32_t>(w.min_tokens_remaining, 65536U));
        auto add_ban = [&](TokenId tid) {
            if (tid < 0 || sc.num_banned_tokens >= ops::SamplingConfig::kMaxBannedTokens) return;
            for (std::int32_t k = 0; k < sc.num_banned_tokens; ++k) {
                if (sc.banned_tokens[k] == tid) return;
            }
            sc.banned_tokens[sc.num_banned_tokens++] = tid;
        };
        for (const TokenId tid : st.model_cfg.eos_token_ids) { add_ban(tid); }
        for (const TokenId tid : w.sampling.stop_token_ids) { add_ban(tid); }
    }

    const bool has_pen = (sc.presence_penalty != 0.0F || sc.frequency_penalty != 0.0F ||
                          sc.repetition_penalty != 1.0F);
    if (has_pen && st.token_counts_dev.size() > 0U &&
        w.table_row < static_cast<std::uint32_t>(max_active_seqs)) {
        any_penalty = true;
        const std::size_t row_bytes =
            static_cast<std::size_t>(st.weights.token_domain()) * sizeof(std::int32_t);
        const std::size_t row_off = static_cast<std::size_t>(w.table_row) * row_bytes;
        if (!st.row_penalties_zeroed[w.table_row]) {
            zero_device_bytes_kernel_async(st.token_counts_dev.span().subspan(row_off, row_bytes),
                                           exec);
            st.row_penalties_zeroed[w.table_row] = true;
        }
        sc.token_counts = reinterpret_cast<const std::int32_t*>(
            static_cast<const std::byte*>(st.token_counts_dev.data()) + row_off);
    }

    if (sc.temperature > 0.0F || has_pen || w.sampling.return_logprobs ||
        sc.num_banned_tokens > 0) {
        any_mask_or_stoch = true;
    }
    return sc;
}

std::size_t Qwen35StepExecutor::pack_compact_grammar_mask_row(
    ops::SamplingConfig& scfg, std::span<const std::uint32_t> full_mask, std::int32_t active_cols,
    std::uint32_t* dst_pinned_words, std::size_t& compact_words_cursor,
    std::uint32_t mask_word_begin) const {
    return common::pack_compact_grammar_mask_row(
        st.meta_layout, static_cast<const std::byte*>(st.fixed_meta_dev.data()), scfg, full_mask,
        active_cols, dst_pinned_words, compact_words_cursor, mask_word_begin);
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
    const std::int32_t rows = b.adp_plan ? b.B : b.B_act;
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
                b.adp_plan ? b.adp_plan->work_to_slot[i] : static_cast<std::int32_t>(i);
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
        slot_had_output[ctx.flight_slot]    = false;
        slot_output_layout[ctx.flight_slot] = OutputStagingLayout{};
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
    std::int32_t max_top_lp_k = 0;
    std::size_t compact_words = 0;
    for (std::int32_t i = 0; i < b.B_act; ++i) {
        const auto& w             = cmd.work[static_cast<std::size_t>(i)];
        const std::int32_t slot_b =
            b.adp_plan ? b.adp_plan->work_to_slot[static_cast<std::size_t>(i)] : i;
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
        h_scfg[slot_b] = build_row_sampling(w, any_pen, any_ms, any_lp, max_top_lp_k, exec);
        h_scfg[slot_b].reject_at_extent = dec && dec->grammar_rejected_proposal;
        if (dec != nullptr && dec->mask_active && !dec->grammar_mask.empty()) {
            (void)pack_compact_grammar_mask_row(h_scfg[slot_b], dec->grammar_mask, 1 + k_eff,
                                                h_gmask, compact_words,
                                                dec->grammar_mask_word_begin);
            any_ms = true;
        }
    }

    if (si.coupled && si.domain_any_lp) { any_lp = true; }
    if (si.coupled && si.domain_any_ms) { any_ms = true; }
    b.any_pen      = any_pen;
    b.any_ms       = any_ms;
    b.any_lp       = any_lp;
    b.max_top_lp_k = max_top_lp_k;
    b.spath   = any_lp ? common::SamplingPathKind::CandidateLogprob
                       : (any_ms ? common::SamplingPathKind::CandidateMasked
                                 : common::SamplingPathKind::FastGreedy);
    b.tcnt_t       = (b.spath != common::SamplingPathKind::FastGreedy)
                         ? Tensor(st.token_counts_dev.span(), DType::I32,
                                  {static_cast<std::int32_t>(st.weights.token_domain()), max_active_seqs})
                         : Tensor{};

    // Single compact async H2D uploading live_rows + extents + valid_cols + sampling_cfgs + shard masks!
    const std::size_t dec_copy_bytes =
        (st.meta_layout.grammar_masks_off - base_off) + compact_words * sizeof(std::uint32_t);
    copy_bytes_async(st.fixed_meta_dev.span().subspan(base_off, dec_copy_bytes),
                     st.slot_decision_pinned[ctx.flight_slot].span().subspan(0, dec_copy_bytes),
                     exec);

    if (pd.stage == model::DecisionStage::HeadSampling) {
        if (b.adp_plan) {
            run_adp_decode_head(b, ws, exec);
        } else {
            run_decode_split_head(si, b, ws, exec);
        }
    } else {
        if (b.adp_plan) {
            run_adp_spec_decision(b, ws, exec);
        } else {
            run_spec_decision_stage(b, ws, exec);
        }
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
            out.push_back(std::move(o));
            ++idx;
        }
        return out;
    }

    const auto& rid              = st.topo.rank(st.config.rank);
    const AdpSlotPlan& adp_plan  = slot_adp_plan[cmd.flight_slot];
    const bool use_adp           = !adp_plan.work_to_slot.empty();
    if (rid.adp.size > 1U && st.comm_bindings.adp_group != nullptr &&
        adp_plan.work_to_slot.size() != cmd.work.size()) {
        throw std::logic_error("Qwen35: ADP slot plan missing or mismatched during decode_outputs");
    }

    if (cmd.mode == model::StepMode::Decode) {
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
                o.token_logprobs.push_back(unpack_token_lp(w, sl, slot, tok_id));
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

void Qwen35StepExecutor::on_release_vision_keys(std::span<const Hash128> keys) {
    if (!st.vision_output_pool.has_value()) { return; }
    for (const Hash128 key : keys) { st.vision_output_pool->release_pin(key); }
}

void Qwen35StepExecutor::on_release_sequence(std::uint32_t /*replica_id*/,
                                             context::SequenceId /*seq_id*/) {
    // VisionHostEntry lifetime is RAII-owned by RequestSpec/RequestRecord::multimodal_host_guard.
}

} // namespace ninfer::models::qwen3_5
