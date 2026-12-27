#include "common/coupled_vocab.h"

#include "ninfer/core/device.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::common {
namespace {

static_assert(std::is_trivially_copyable_v<ops::SamplingConfig>);

void gather(comm::CollectiveGroup& group, const Tensor& src, Tensor& dst,
            const ExecutionView& exec) {
    group.enqueue({comm::Collective::AllGather, src.dtype, static_cast<std::size_t>(src.numel())},
                  src.const_memory_span(), dst.memory_span(), &exec);
}

// The exceptional rank-local path needs both send and receive logits. Tile the batch
// to bound the send/receive pair to one projection, rounded up to even rows.
std::int32_t local_tile_rows(std::int32_t batch) { return std::max(1, (batch + 1) / 2); }

} // namespace

CoupledVocabExecutor::CoupledVocabExecutor(const CoupledVocabConfig& cfg) : cfg_(cfg) {
    if (cfg_.vocab_size <= 0 || cfg_.shard_rows <= 0 || cfg_.hidden_size <= 0) {
        throw std::invalid_argument("CoupledVocabExecutor: invalid vocab/hidden geometry");
    }
    if (cfg_.vtp_size > 1U && cfg_.vtp_group == nullptr) {
        throw std::invalid_argument("CoupledVocabExecutor: vtp_group required when vtp_size > 1");
    }
    if (cfg_.vtp_rank >= cfg_.vtp_size) {
        throw std::invalid_argument("CoupledVocabExecutor: vtp_rank >= vtp_size");
    }
}

std::size_t CoupledVocabExecutor::workspace_bytes(const CoupledVocabConfig& cfg) {
    const std::int32_t max_b    = std::max<std::int32_t>(1, cfg.max_batch);
    const std::int32_t max_w    = std::max<std::int32_t>(1, cfg.max_width);
    const std::int32_t max_cols = max_b * max_w;
    const auto ranks            = static_cast<std::int32_t>(cfg.vtp_size);
    const auto peers            = cfg.vtp_replicas > 1U ? ranks : 1;
    const auto eff_cols         = max_cols * peers;
    constexpr auto k            = ops::kSamplerCandidateCap + 1;
    ops::CandidateSpec cspec{};
    cspec.kind         = ops::CandidateKind::Top1;
    cspec.k            = 1;
    cspec.token_begin  = cfg.shard_begin;
    cspec.token_domain = cfg.vocab_size;

    const std::size_t lc_ws = ops::linear_candidates_workspace_capacity_bytes(
        cfg.lm_head_qtype, cfg.lm_head_layout, cfg.shard_rows, cfg.hidden_size, cspec, cfg.policy,
        1, eff_cols);
    const std::size_t lin_ws = ops::linear_workspace_capacity_bytes(
        cfg.lm_head_qtype, cfg.lm_head_layout, cfg.shard_rows, cfg.hidden_size, cfg.policy, 1,
        eff_cols);
    const std::size_t vc_ws = std::max(
        ops::vocabulary_candidates_workspace_capacity_bytes(
            cfg.shard_rows, eff_cols, ops::kSamplerCandidateCap, ops::CandidateFormat::KeysWithLse),
        ops::vocabulary_candidates_workspace_capacity_bytes(
            cfg.shard_rows, eff_cols, ops::kSamplerCandidateCap,
            ops::CandidateFormat::KeysWithLogprobLse));
    // The three paths have disjoint lifetimes. In particular, linear_candidates
    // scratch never overlaps the stochastic projection or its logits.
    SizingArena arena;
    const auto reserve_keys = [&](int rows) {
        (void)arena.alloc_tensor(DType::I64, {rows, max_cols, ranks});
        if (peers > 1) { (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, eff_cols}); }
    };
    {
        auto greedy = arena.scope();
        reserve_keys(1);
        if (ranks > 1) { (void)arena.alloc_tensor(DType::I64, {1, eff_cols}); }
        (void)arena.alloc_bytes(lc_ws);
    }
    {
        auto portable = arena.scope();
        reserve_keys(k);
        if (peers > 1) {
            (void)arena.alloc_bytes(sizeof(ops::SamplingConfig) * max_b * peers);
            (void)arena.alloc_tensor(DType::I32, {max_b, peers});
            (void)arena.alloc_tensor(DType::I32, {max_cols});
            (void)arena.alloc_tensor(DType::I32, {max_cols, peers});
        }
        if (ranks > 1) { (void)arena.alloc_tensor(DType::I64, {k, eff_cols}); }
        (void)arena.alloc_tensor(DType::BF16, {cfg.shard_rows, eff_cols});
        (void)arena.alloc_bytes(std::max(lin_ws, vc_ws));
    }
    if (peers > 1) {
        const auto tile = local_tile_rows(max_b) * max_w * peers;
        (void)arena.alloc_tensor(DType::I64, {k, max_cols, ranks});
        (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, tile});
        (void)arena.alloc_tensor(DType::BF16, {cfg.shard_rows, tile});
        {
            auto projection = arena.scope();
            (void)arena.alloc_bytes(lin_ws);
        }
        (void)arena.alloc_tensor(DType::BF16, {cfg.shard_rows, tile});
        (void)arena.alloc_bytes(vc_ws);
    }
    return arena.peak_bytes();
}

Tensor CoupledVocabExecutor::collect(const Tensor& hidden, const Weight& head, std::int32_t width,
                                     const ops::SamplingConfig* configs, const Tensor& valid,
                                     const Tensor& drafts, ops::CandidateFormat format, bool greedy,
                                     SamplingConfigScope scope, WorkspaceArena& workspace,
                                     const ExecutionView& exec) const {
    const auto batch = hidden.ne[1] / width;
    const auto ranks = static_cast<std::int32_t>(cfg_.vtp_size);
    const bool cross = cfg_.vtp_replicas > 1U && ranks > 1;
    const auto k     = (greedy || !configs ? 1 : ops::kSamplerCandidateCap) +
                       (format == ops::CandidateFormat::Keys ? 0 : 1);
    Tensor result    = workspace.alloc_tensor(DType::I64, {k, width, batch, ranks});
    auto scratch     = workspace.scope();

    if (cross && !greedy && configs && scope == SamplingConfigScope::RankLocal) {
        // Grammar bitsets and count rows live on the requesting device. Keep their pointers
        // local and slice only the batch dimension, preserving the draft overlay for every row.
        const auto tile = local_tile_rows(cfg_.max_batch);
        for (int first = 0; first < batch; first += tile) {
            auto chunk       = workspace.scope();
            const auto count = std::min(tile, batch - first);
            const auto cols  = width * count;
            Tensor h         = workspace.alloc_tensor(DType::BF16, {hidden.ne[0], cols * ranks});
            gather(*cfg_.vtp_group, hidden.slice(1, first * width, cols), h, exec);
            Tensor send = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, cols * ranks});
            ops::linear(h, head, send, cfg_.policy, workspace, exec);
            Tensor recv =
                workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, width, count, ranks});
            cfg_.vtp_group->enqueue({comm::Collective::AllToAll, DType::BF16,
                                     static_cast<std::size_t>(cfg_.shard_rows) * cols},
                                    send.const_memory_span(), recv.memory_span(), &exec);
            for (int r = 0; r < ranks; ++r) {
                auto out = result.slice(3, r, 1).slice(2, first, count);
                ops::vocabulary_candidates(recv.slice(3, r, 1), r * cfg_.shard_rows,
                                           cfg_.vocab_size, configs + first,
                                           valid.data ? valid.slice(0, first, count) : Tensor{},
                                           drafts.data ? drafts.slice(1, first, count) : Tensor{},
                                           format, out, workspace, exec);
            }
        }
        return result;
    }

    Tensor input      = hidden;
    Tensor all_valid  = valid;
    Tensor all_drafts = drafts;
    if (cross) {
        input = workspace.alloc_tensor(DType::BF16, {hidden.ne[0], hidden.ne[1] * ranks});
        gather(*cfg_.vtp_group, hidden, input, exec);
        if (!greedy) {
            if (configs) {
                const auto bytes = sizeof(*configs) * static_cast<std::size_t>(batch);
                const auto all   = workspace.alloc_bytes(bytes * ranks);
                cfg_.vtp_group->enqueue({comm::Collective::AllGather, DType::U8, bytes},
                                        {reinterpret_cast<const std::byte*>(configs), bytes,
                                         MemoryKind::Device, exec.device_id()},
                                        all, &exec);
                configs = reinterpret_cast<const ops::SamplingConfig*>(all.data);
            }
            if (valid.data) {
                all_valid = workspace.alloc_tensor(DType::I32, {batch * ranks});
                gather(*cfg_.vtp_group, valid, all_valid, exec);
            }
            if (drafts.data) {
                Tensor src_drafts = drafts;
                if (!src_drafts.is_contiguous() &&
                    src_drafts.nb[0] == static_cast<std::size_t>(sizeof(std::int32_t)) &&
                    src_drafts.ne[1] == batch) {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(drafts.ne[0]) * sizeof(std::int32_t);
                    const std::size_t src_pitch = static_cast<std::size_t>(drafts.nb[1]);
                    src_drafts = workspace.alloc_tensor(DType::I32, {drafts.ne[0], batch});
                    const ConstMemorySpan raw_src{
                        static_cast<const std::byte*>(drafts.data),
                        src_pitch * static_cast<std::size_t>(batch - 1) + row_bytes,
                        drafts.memory_kind, drafts.device_id};
                    copy_rows_async(src_drafts.memory_span(), row_bytes, raw_src, src_pitch,
                                    row_bytes, static_cast<std::size_t>(batch), exec);
                }
                all_drafts = workspace.alloc_tensor(DType::I32, {drafts.ne[0], batch * ranks});
                gather(*cfg_.vtp_group, src_drafts, all_drafts, exec);
            }
        }
    }
    const auto cols = input.ne[1];
    Tensor local    = ranks > 1 ? workspace.alloc_tensor(DType::I64, {k, width, cols / width})
                                : result.view({k, width, batch});
    if (greedy) {
        const ops::CandidateSpec spec{.kind         = ops::CandidateKind::Top1,
                                      .k            = 1,
                                      .token_begin  = cfg_.shard_begin,
                                      .token_domain = cfg_.vocab_size};
        auto flat = local.view({1, cols});
        ops::linear_candidates(input, head, flat, spec, cfg_.policy, workspace, exec);
    } else {
        Tensor logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, cols});
        ops::linear(input, head, logits, cfg_.policy, workspace, exec);
        ops::vocabulary_candidates(logits.view({cfg_.shard_rows, width, cols / width}),
                                   cfg_.shard_begin, cfg_.vocab_size, configs, all_valid,
                                   all_drafts, format, local, workspace, exec);
    }
    if (ranks > 1) {
        const auto op = cross ? comm::Collective::AllToAll : comm::Collective::AllGather;
        cfg_.vtp_group->enqueue({op, DType::I64, static_cast<std::size_t>(k) * hidden.ne[1]},
                                local.const_memory_span(), result.memory_span(), &exec);
    }
    return result;
}

void CoupledVocabExecutor::sample_step(
    const Tensor& hidden, const Weight& lm_head, const ops::SamplingConfig* configs_dev,
    const Tensor& logical_positions, const Tensor& live_rows, const Tensor& valid_columns,
    const Tensor& drafts, bool use_fast_greedy_path, ops::SamplePurpose purpose, Tensor& out_tokens,
    Tensor top1_probabilities, WorkspaceArena& workspace, const ExecutionView& exec,
    const ops::LogprobOutputs* logprobs, SamplingConfigScope config_scope) const {
    const std::int32_t B = hidden.ne[1];
    if (B <= 0) { return; }
    auto scope = workspace.scope();

    const bool need_logprobs = (logprobs != nullptr && logprobs->enabled());
    const bool need_lse      = need_logprobs || (top1_probabilities.data != nullptr);
    const auto fmt           = need_logprobs ? ops::CandidateFormat::KeysWithLogprobLse
                               : need_lse    ? ops::CandidateFormat::KeysWithLse
                                             : ops::CandidateFormat::Keys;
    const auto draft_rows    = drafts.data && drafts.ne[1] != B ? drafts.view({1, B}) : drafts;
    const auto gathered_4d =
        collect(hidden, lm_head, 1, configs_dev, valid_columns, draft_rows, fmt,
                use_fast_greedy_path && !need_lse, config_scope, workspace, exec);

    if (need_logprobs) {
        ops::sample_vocabulary_candidates(gathered_4d, configs_dev, logical_positions, purpose,
                                          out_tokens, *logprobs, live_rows, exec);
    } else {
        ops::sample_vocabulary_candidates(gathered_4d, configs_dev, logical_positions, purpose,
                                          out_tokens, top1_probabilities, live_rows, exec);
    }
}

void CoupledVocabExecutor::propose_top1(const Tensor& hidden, const Weight& lm_head,
                                        const Tensor& logical_positions, const Tensor& live_rows,
                                        Tensor& out_tokens, WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    sample_step(hidden, lm_head, nullptr, logical_positions, live_rows, Tensor{}, Tensor{}, true,
                ops::SamplePurpose::Decode, out_tokens, Tensor{}, workspace, exec, nullptr);
}

std::size_t CoupledVocabExecutor::markov_workspace_bytes(const CoupledVocabConfig& cfg) {
    constexpr auto k = ops::kSamplerCandidateCap;
    const auto ranks = static_cast<int>(cfg.vtp_size);
    const auto batch = cfg.max_batch * (cfg.vtp_replicas > 1 ? ranks : 1);
    const auto cols  = batch * kMarkovSteps;
    SizingArena arena;
    (void)arena.alloc_tensor(DType::BF16, {cfg.shard_rows, cols});
    {
        auto projection = arena.scope();
        if (cfg.vtp_replicas > 1) {
            (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, cols});
            (void)arena.alloc_tensor(DType::BF16, {cfg.hidden_size, cols});
        }
        (void)arena.alloc_bytes(ops::linear_workspace_capacity_bytes(
            cfg.lm_head_qtype, cfg.lm_head_layout, cfg.shard_rows, cfg.hidden_size, cfg.policy, 1,
            cols));
    }
    if (cfg.vtp_replicas > 1) {
        (void)arena.alloc_bytes(sizeof(ops::SamplingConfig) * batch);
        for (auto type : {DType::I32, DType::I32, DType::U64, DType::I32})
            (void)arena.alloc_tensor(type, {batch});
    }
    (void)arena.alloc_tensor(DType::I64, {k, 1, batch, ranks});
    if (ranks > 1) (void)arena.alloc_tensor(DType::I64, {k, 1, batch});
    (void)arena.alloc_bytes(
        ops::markov_logits_candidates_workspace_capacity_bytes(cfg.shard_rows, batch, k));
    return arena.peak_bytes();
}

void CoupledVocabExecutor::propose_markov_block(
    const Tensor& hidden, const Weight& proposal_head, const Weight& markov_embed,
    const Weight& markov_head, const ops::SamplingConfig* proposal_configs, const Tensor& anchors,
    const Tensor& base_positions, const Tensor& step_nonces, const Tensor& live_rows,
    Tensor& drafts, Tensor& proposal_ids, Tensor& proposal_probs, WorkspaceArena& workspace,
    const ExecutionView& exec, const MarkovMasks* masks) const {
    constexpr auto k      = ops::kSamplerCandidateCap;
    constexpr auto format = ops::CandidateFormat::Keys;
    const auto ranks      = static_cast<int>(cfg_.vtp_size);
    const bool cross      = cfg_.vtp_replicas > 1;
    const int batch       = hidden.ne[1] * (cross ? ranks : 1);
    if (!proposal_configs || hidden.ne[2] != kMarkovSteps || drafts.ne[0] != kMarkovSteps ||
        drafts.ne[1] != batch || proposal_ids.ne[0] != k)
        throw std::invalid_argument("Markov block expects five steps and top-20 proposal support");
    auto scope  = workspace.scope();
    auto logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, batch * kMarkovSteps});
    {
        auto projection = workspace.scope();
        auto input      = hidden.view({cfg_.hidden_size, hidden.ne[1] * kMarkovSteps});
        if (cross) {
            auto peers =
                workspace.alloc_tensor(DType::BF16, {cfg_.hidden_size, batch * kMarkovSteps});
            gather(*cfg_.vtp_group, input, peers, exec);
            input = workspace.alloc_tensor(DType::BF16, {cfg_.hidden_size, batch * kMarkovSteps});
            // Transpose only the outer peer/step dimensions before a single GEMM.
            const auto bytes = hidden.bytes() / kMarkovSteps;
            for (int step = 0; step < kMarkovSteps; ++step) {
                auto dst       = input.memory_span();
                auto src       = peers.const_memory_span();
                const auto off = step * bytes;
                copy_rows_async(dst.subspan(off * ranks, bytes * ranks), bytes,
                                src.subspan(off, src.bytes - off), hidden.bytes(), bytes, ranks,
                                exec);
            }
            if (masks) {
                cfg_.vtp_group->enqueue({comm::Collective::AllToAll, DType::I32,
                                         static_cast<std::size_t>(masks->send.numel()) / ranks},
                                        masks->send.const_memory_span(),
                                        masks->receive.memory_span(), &exec);
            }
        }
        ops::linear(input, proposal_head, logits, cfg_.policy, workspace, exec);
    }

    // Replicate the seed material once. Masked configs are bound to local device
    // pointers by the common step envelope and must never travel as raw addresses.
    if (cross && !masks) {
        const auto bytes = sizeof(*proposal_configs) * hidden.ne[1];
        auto all         = workspace.alloc_bytes(bytes * ranks);
        cfg_.vtp_group->enqueue({comm::Collective::AllGather, DType::U8, bytes},
                                {reinterpret_cast<const std::byte*>(proposal_configs), bytes,
                                 MemoryKind::Device, exec.device_id()},
                                all, &exec);
        proposal_configs = reinterpret_cast<const ops::SamplingConfig*>(all.data);
    }
    const auto replicate = [&](const Tensor& rows) {
        if (!cross || !rows.data) return rows;
        auto result = workspace.alloc_tensor(rows.dtype, {batch});
        gather(*cfg_.vtp_group, rows, result, exec);
        return result;
    };
    auto prev            = replicate(anchors);
    const auto positions = replicate(base_positions);
    const auto nonces    = replicate(step_nonces);
    const auto live      = replicate(live_rows);
    auto keys            = workspace.alloc_tensor(DType::I64, {k, 1, batch, ranks});
    auto local =
        ranks > 1 ? workspace.alloc_tensor(DType::I64, {k, 1, batch}) : keys.view({k, 1, batch});
    for (int step = 0; step < kMarkovSteps; ++step) {
        auto scratch = workspace.scope();
        ops::markov_logits_candidates(logits.slice(1, step * batch, batch), prev, markov_embed,
                                      markov_head, cfg_.shard_begin, cfg_.vocab_size,
                                      proposal_configs, drafts, step, live, format, local, nullptr,
                                      workspace, exec);
        if (ranks > 1) gather(*cfg_.vtp_group, local, keys, exec);
        ops::sample_proposal_candidates(keys, format, proposal_configs, positions, nonces, step,
                                        live, drafts, proposal_ids, proposal_probs, exec);
        prev = drafts.slice(0, step, 1).permute({1, 0, 2, 3});
    }
}

void CoupledVocabExecutor::verify_and_accept(
    const Tensor& hidden, const Weight& lm_head, const ops::SamplingConfig* configs_dev,
    const Tensor& drafts, const Tensor& current_extents, const Tensor& base_positions,
    const Tensor& valid_columns, const Tensor& live_rows, Tensor& licensed_tokens,
    Tensor& licensed_counts, WorkspaceArena& workspace, const ExecutionView& exec,
    const Tensor* candidate_ids_sparse, const Tensor* proposal_q_sparse, bool use_fast_greedy_path,
    const ops::LogprobOutputs* logprobs, SamplingConfigScope config_scope,
    const Tensor& step_nonces) const {
    const std::int32_t B = current_extents.ne[0];
    const std::int32_t T = hidden.ne[1];
    if (B <= 0 || T <= 0 || (T % B) != 0) {
        throw std::invalid_argument("CoupledVocabExecutor::verify_and_accept: invalid [W*B] shape");
    }
    const std::int32_t W     = T / B;
    const bool need_logprobs = logprobs && logprobs->enabled();
    auto scope               = workspace.scope();
    const auto fmt =
        need_logprobs ? ops::CandidateFormat::KeysWithLogprobLse : ops::CandidateFormat::Keys;
    const bool exact = candidate_ids_sparse && proposal_q_sparse &&
                       candidate_ids_sparse->ne[0] == ops::kSamplerCandidateCap;
    const bool greedy      = use_fast_greedy_path && !need_logprobs && !exact;
    const auto gathered_4d = collect(hidden, lm_head, W, configs_dev, valid_columns, drafts, fmt,
                                     greedy, config_scope, workspace, exec);

    if (exact) {
        ops::accept_vocabulary_candidates_exact(
            gathered_4d, configs_dev, drafts, *candidate_ids_sparse, *proposal_q_sparse,
            current_extents, base_positions, step_nonces, licensed_tokens, licensed_counts,
            logprobs ? *logprobs : ops::LogprobOutputs{}, live_rows, exec);
    } else if (!greedy && candidate_ids_sparse != nullptr && proposal_q_sparse != nullptr) {
        if (need_logprobs) {
            ops::accept_vocabulary_candidates_sparse(
                gathered_4d, configs_dev, drafts, *candidate_ids_sparse, *proposal_q_sparse,
                current_extents, base_positions, licensed_tokens, licensed_counts, *logprobs,
                live_rows, exec);
        } else {
            ops::accept_vocabulary_candidates_sparse(
                gathered_4d, configs_dev, drafts, *candidate_ids_sparse, *proposal_q_sparse,
                current_extents, base_positions, licensed_tokens, licensed_counts, live_rows, exec);
        }
    } else {
        if (need_logprobs) {
            ops::accept_vocabulary_candidates(gathered_4d, configs_dev, drafts, current_extents,
                                              base_positions, licensed_tokens, licensed_counts,
                                              *logprobs, live_rows, exec);
        } else {
            ops::accept_vocabulary_candidates(gathered_4d, configs_dev, drafts, current_extents,
                                              base_positions, licensed_tokens, licensed_counts,
                                              live_rows, exec);
        }
    }
}

} // namespace ninfer::models::common
