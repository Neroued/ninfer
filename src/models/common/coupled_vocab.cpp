#include "common/coupled_vocab.h"

#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::common {
namespace {

constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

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
    const std::size_t r_sz      = std::max<std::size_t>(1U, cfg.vtp_size);
    const std::size_t rep_mult  = (cfg.vtp_replicas > 1U && cfg.vtp_size > 1U) ? r_sz : 1U;
    const std::size_t k_stride  = static_cast<std::size_t>(ops::kSamplerCandidateCap + 1);
    const std::int32_t eff_cols = max_cols * static_cast<std::int32_t>(rep_mult);

    std::size_t total = 0;
    if (rep_mult > 1U) {
        // Gathered hidden [H, eff_cols] + AllToAll recv logits [V_local, eff_cols]
        total += align_up(static_cast<std::size_t>(cfg.hidden_size) *
                              static_cast<std::size_t>(eff_cols) * sizeof(std::uint16_t),
                          256U);
        total += align_up(static_cast<std::size_t>(cfg.shard_rows) *
                              static_cast<std::size_t>(eff_cols) * sizeof(std::uint16_t),
                          256U);
    }
    // Shard logits BF16 [V_local, eff_cols]
    total += align_up(static_cast<std::size_t>(cfg.shard_rows) *
                          static_cast<std::size_t>(eff_cols) * sizeof(std::uint16_t),
                      256U);
    // Local candidates I64 [K_stride, eff_cols] + gathered I64 [K_stride, W, B, R]
    total += align_up(k_stride * static_cast<std::size_t>(eff_cols) * sizeof(std::int64_t), 256U);
    total +=
        align_up(k_stride * static_cast<std::size_t>(max_cols) * r_sz * sizeof(std::int64_t), 256U);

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
            cfg.shard_rows, max_cols, ops::kSamplerCandidateCap, ops::CandidateFormat::KeysWithLse),
        ops::vocabulary_candidates_workspace_capacity_bytes(
            cfg.shard_rows, max_cols, ops::kSamplerCandidateCap,
            ops::CandidateFormat::KeysWithLogprobLse));
    total += align_up(std::max({lc_ws, lin_ws, vc_ws}), 256U);
    return align_up(total + 4096U, 256U);
}

void CoupledVocabExecutor::sample_step(const Tensor& hidden, const Weight& lm_head,
                                       const ops::SamplingConfig* configs_dev,
                                       const Tensor& logical_positions, const Tensor& live_rows,
                                       const Tensor& valid_columns, const Tensor& drafts,
                                       bool use_fast_greedy_path, std::int32_t purpose,
                                       Tensor& out_tokens, Tensor top1_probabilities,
                                       WorkspaceArena& workspace, const ExecutionView& exec,
                                       const ops::LogprobOutputs* logprobs) const {
    const std::int32_t B = hidden.ne[1];
    if (B <= 0) { return; }
    auto scope = workspace.scope();

    const bool need_logprobs = (logprobs != nullptr && logprobs->enabled());
    const bool need_lse      = need_logprobs || (top1_probabilities.data != nullptr);
    const bool cross_rep     = (cfg_.vtp_replicas > 1U && cfg_.vtp_size > 1U);
    const std::int32_t G     = static_cast<std::int32_t>(cfg_.vtp_size);
    const std::int32_t H     = hidden.ne[0];

    if (use_fast_greedy_path && !need_lse) {
        ops::CandidateSpec cspec{};
        cspec.kind         = ops::CandidateKind::Top1;
        cspec.k            = 1;
        cspec.token_begin  = cfg_.shard_begin;
        cspec.token_domain = cfg_.vocab_size;

        Tensor gathered_4d{};
        if (cross_rep) {
            Tensor h_all = workspace.alloc_tensor(DType::BF16, {H, B * G});
            cfg_.vtp_group->enqueue(
                {comm::Collective::AllGather, DType::BF16,
                 static_cast<std::size_t>(H) * static_cast<std::size_t>(B), comm::Reduction::Sum,
                 0},
                hidden.const_memory_span(), h_all.memory_span(), &exec);
            Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, B * G});
            ops::linear_candidates(h_all, lm_head, local_keys, cspec, cfg_.policy, workspace, exec);
            gathered_4d = workspace.alloc_tensor(DType::I64, {1, 1, B, G});
            cfg_.vtp_group->enqueue(
                {comm::Collective::AllToAll, DType::I64, static_cast<std::size_t>(B),
                 comm::Reduction::Sum, 0},
                local_keys.const_memory_span(), gathered_4d.memory_span(), &exec);
        } else {
            Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, B});
            ops::linear_candidates(hidden, lm_head, local_keys, cspec, cfg_.policy, workspace, exec);
            if (cfg_.vtp_size > 1U) {
                gathered_4d = workspace.alloc_tensor(DType::I64, {1, 1, B, G});
                cfg_.vtp_group->enqueue(
                    {comm::Collective::AllGather, DType::I64, static_cast<std::size_t>(B),
                     comm::Reduction::Sum, 0},
                    local_keys.const_memory_span(), gathered_4d.memory_span(), &exec);
            } else {
                gathered_4d = local_keys.reshape({1, 1, B, 1});
            }
        }

        ops::sample_vocabulary_candidates(gathered_4d, configs_dev, logical_positions, purpose,
                                          out_tokens, top1_probabilities, live_rows, exec);
        return;
    }

    const ops::CandidateFormat fmt =
        need_logprobs ? ops::CandidateFormat::KeysWithLogprobLse
                      : (top1_probabilities.data != nullptr ? ops::CandidateFormat::KeysWithLse
                                                            : ops::CandidateFormat::Keys);
    const std::int32_t k_rows =
        ops::kSamplerCandidateCap + (fmt != ops::CandidateFormat::Keys ? 1 : 0);

    Tensor gathered_4d{};
    if (cross_rep) {
        Tensor h_all = workspace.alloc_tensor(DType::BF16, {H, B * G});
        cfg_.vtp_group->enqueue(
            {comm::Collective::AllGather, DType::BF16,
             static_cast<std::size_t>(H) * static_cast<std::size_t>(B), comm::Reduction::Sum, 0},
            hidden.const_memory_span(), h_all.memory_span(), &exec);
        Tensor local_logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, B * G});
        ops::linear(h_all, lm_head, local_logits, cfg_.policy, workspace, exec);
        Tensor recv_logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, B, G});
        const std::size_t chunk_elems =
            static_cast<std::size_t>(cfg_.shard_rows) * static_cast<std::size_t>(B);
        cfg_.vtp_group->enqueue(
            {comm::Collective::AllToAll, DType::BF16, chunk_elems, comm::Reduction::Sum, 0},
            local_logits.const_memory_span(), recv_logits.memory_span(), &exec);
        gathered_4d = workspace.alloc_tensor(DType::I64, {k_rows, 1, B, G});
        const std::size_t l_chunk_bytes = chunk_elems * sizeof(std::uint16_t);
        const std::size_t c_chunk_bytes =
            static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(B) * sizeof(std::int64_t);
        for (std::int32_t s = 0; s < G; ++s) {
            const std::int32_t sb = s * cfg_.shard_rows;
            const std::int32_t sr = std::min(cfg_.shard_rows, cfg_.vocab_size - sb);
            Tensor sl(recv_logits.memory_span().subspan(static_cast<std::size_t>(s) * l_chunk_bytes,
                                                        l_chunk_bytes),
                      DType::BF16, {sr, 1, B});
            Tensor sc(gathered_4d.memory_span().subspan(static_cast<std::size_t>(s) * c_chunk_bytes,
                                                        c_chunk_bytes),
                      DType::I64, {k_rows, 1, B});
            ops::vocabulary_candidates(sl, sb, cfg_.vocab_size, configs_dev, valid_columns, drafts,
                                       fmt, sc, workspace, exec);
        }
    } else {
        Tensor local_logits_2d = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, B});
        ops::linear(hidden, lm_head, local_logits_2d, cfg_.policy, workspace, exec);
        Tensor local_logits_3d = local_logits_2d.reshape({cfg_.shard_rows, 1, B});
        Tensor local_cands     = workspace.alloc_tensor(DType::I64, {k_rows, 1, B});
        ops::vocabulary_candidates(local_logits_3d, cfg_.shard_begin, cfg_.vocab_size, configs_dev,
                                   valid_columns, drafts, fmt, local_cands, workspace, exec);
        if (cfg_.vtp_size > 1U) {
            gathered_4d = workspace.alloc_tensor(DType::I64, {k_rows, 1, B, G});
            const std::size_t local_elems =
                static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(B);
            cfg_.vtp_group->enqueue(
                {comm::Collective::AllGather, DType::I64, local_elems, comm::Reduction::Sum, 0},
                local_cands.const_memory_span(), gathered_4d.memory_span(), &exec);
        } else {
            gathered_4d = local_cands.reshape({k_rows, 1, B, 1});
        }
    }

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
                ops::kSamplePurposeDecode, out_tokens, Tensor{}, workspace, exec, nullptr);
}

void CoupledVocabExecutor::verify_and_accept(
    const Tensor& hidden, const Weight& lm_head, const ops::SamplingConfig* configs_dev,
    const Tensor& drafts, const Tensor& current_extents, const Tensor& base_positions,
    const Tensor& valid_columns, const Tensor& live_rows, Tensor& licensed_tokens,
    Tensor& licensed_counts, WorkspaceArena& workspace, const ExecutionView& exec,
    const Tensor* candidate_ids_sparse, const Tensor* proposal_q_sparse,
    bool use_fast_greedy_path, const ops::LogprobOutputs* logprobs) const {
    const std::int32_t B = current_extents.ne[0];
    const std::int32_t T = hidden.ne[1];
    if (B <= 0 || T <= 0 || (T % B) != 0) {
        throw std::invalid_argument("CoupledVocabExecutor::verify_and_accept: invalid [W*B] shape");
    }
    const std::int32_t W     = T / B;
    const std::int32_t H     = hidden.ne[0];
    const bool need_logprobs = (logprobs != nullptr && logprobs->enabled());
    const bool cross_rep     = (cfg_.vtp_replicas > 1U && cfg_.vtp_size > 1U);
    const std::int32_t G     = static_cast<std::int32_t>(cfg_.vtp_size);
    auto scope               = workspace.scope();

    if (use_fast_greedy_path && !need_logprobs) {
        ops::CandidateSpec cspec{};
        cspec.kind         = ops::CandidateKind::Top1;
        cspec.k            = 1;
        cspec.token_begin  = cfg_.shard_begin;
        cspec.token_domain = cfg_.vocab_size;

        Tensor gathered_4d{};
        if (cross_rep) {
            Tensor h_all = workspace.alloc_tensor(DType::BF16, {H, T * G});
            cfg_.vtp_group->enqueue(
                {comm::Collective::AllGather, DType::BF16,
                 static_cast<std::size_t>(H) * static_cast<std::size_t>(T), comm::Reduction::Sum,
                 0},
                hidden.const_memory_span(), h_all.memory_span(), &exec);
            Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, T * G});
            ops::linear_candidates(h_all, lm_head, local_keys, cspec, cfg_.policy, workspace, exec);
            gathered_4d = workspace.alloc_tensor(DType::I64, {1, W, B, G});
            cfg_.vtp_group->enqueue(
                {comm::Collective::AllToAll, DType::I64, static_cast<std::size_t>(T),
                 comm::Reduction::Sum, 0},
                local_keys.const_memory_span(), gathered_4d.memory_span(), &exec);
        } else {
            Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, T});
            ops::linear_candidates(hidden, lm_head, local_keys, cspec, cfg_.policy, workspace, exec);
            if (cfg_.vtp_size > 1U) {
                gathered_4d = workspace.alloc_tensor(DType::I64, {1, W, B, G});
                cfg_.vtp_group->enqueue(
                    {comm::Collective::AllGather, DType::I64, static_cast<std::size_t>(T),
                     comm::Reduction::Sum, 0},
                    local_keys.const_memory_span(), gathered_4d.memory_span(), &exec);
            } else {
                gathered_4d = local_keys.reshape({1, W, B, 1});
            }
        }

        ops::accept_vocabulary_candidates(gathered_4d, configs_dev, drafts, current_extents,
                                          base_positions, licensed_tokens, licensed_counts,
                                          live_rows, exec);
        return;
    }

    const ops::CandidateFormat fmt =
        need_logprobs ? ops::CandidateFormat::KeysWithLogprobLse : ops::CandidateFormat::Keys;
    const std::int32_t k_rows = ops::kSamplerCandidateCap + (need_logprobs ? 1 : 0);
    Tensor gathered_4d{};
    if (cross_rep) {
        Tensor h_all = workspace.alloc_tensor(DType::BF16, {H, T * G});
        cfg_.vtp_group->enqueue(
            {comm::Collective::AllGather, DType::BF16,
             static_cast<std::size_t>(H) * static_cast<std::size_t>(T), comm::Reduction::Sum, 0},
            hidden.const_memory_span(), h_all.memory_span(), &exec);
        Tensor local_logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, T * G});
        ops::linear(h_all, lm_head, local_logits, cfg_.policy, workspace, exec);
        Tensor recv_logits = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, T, G});
        const std::size_t chunk_elems =
            static_cast<std::size_t>(cfg_.shard_rows) * static_cast<std::size_t>(T);
        cfg_.vtp_group->enqueue(
            {comm::Collective::AllToAll, DType::BF16, chunk_elems, comm::Reduction::Sum, 0},
            local_logits.const_memory_span(), recv_logits.memory_span(), &exec);
        gathered_4d = workspace.alloc_tensor(DType::I64, {k_rows, W, B, G});
        const std::size_t l_chunk_bytes = chunk_elems * sizeof(std::uint16_t);
        const std::size_t c_chunk_bytes =
            static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(T) * sizeof(std::int64_t);
        for (std::int32_t s = 0; s < G; ++s) {
            const std::int32_t sb = s * cfg_.shard_rows;
            const std::int32_t sr = std::min(cfg_.shard_rows, cfg_.vocab_size - sb);
            Tensor sl(recv_logits.memory_span().subspan(static_cast<std::size_t>(s) * l_chunk_bytes,
                                                        l_chunk_bytes),
                      DType::BF16, {sr, W, B});
            Tensor sc(gathered_4d.memory_span().subspan(static_cast<std::size_t>(s) * c_chunk_bytes,
                                                        c_chunk_bytes),
                      DType::I64, {k_rows, W, B});
            ops::vocabulary_candidates(sl, sb, cfg_.vocab_size, configs_dev, valid_columns, drafts,
                                       fmt, sc, workspace, exec);
        }
    } else {
        Tensor local_logits_2d = workspace.alloc_tensor(DType::BF16, {cfg_.shard_rows, T});
        ops::linear(hidden, lm_head, local_logits_2d, cfg_.policy, workspace, exec);
        Tensor local_logits_3d = local_logits_2d.reshape({cfg_.shard_rows, W, B});
        Tensor local_keys      = workspace.alloc_tensor(DType::I64, {k_rows, W, B});
        ops::vocabulary_candidates(local_logits_3d, cfg_.shard_begin, cfg_.vocab_size, configs_dev,
                                   valid_columns, drafts, fmt, local_keys, workspace, exec);
        if (cfg_.vtp_size > 1U) {
            gathered_4d = workspace.alloc_tensor(DType::I64, {k_rows, W, B, G});
            const std::size_t local_elems =
                static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(T);
            cfg_.vtp_group->enqueue(
                {comm::Collective::AllGather, DType::I64, local_elems, comm::Reduction::Sum, 0},
                local_keys.const_memory_span(), gathered_4d.memory_span(), &exec);
        } else {
            gathered_4d = local_keys.reshape({k_rows, W, B, 1});
        }
    }

    if (candidate_ids_sparse != nullptr && proposal_q_sparse != nullptr) {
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
