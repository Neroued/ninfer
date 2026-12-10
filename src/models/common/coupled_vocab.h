#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::common {

struct CoupledVocabConfig {
    std::int32_t vocab_size       = 0; // Global token_domain
    std::int32_t shard_begin      = 0; // First global token ID owned by this VTP shard
    std::int32_t shard_rows       = 0; // Local LM head output rows (V_local)
    std::uint32_t vtp_rank        = 0;
    std::uint32_t vtp_size        = 1;
    std::uint32_t vtp_replicas    = 1; // > 1 when VTP spans multiple DP replicas
    std::int32_t hidden_size      = 0;
    std::int32_t max_batch        = 1;
    std::int32_t max_width        = 1;
    QType lm_head_qtype           = QType::BF16;
    QuantLayout lm_head_layout    = QuantLayout::Contiguous;
    ops::ActivationPolicy policy  = ops::ActivationPolicy::A16Only;
    comm::CollectiveGroup* vtp_group = nullptr; // Required when vtp_size > 1
};

// Unified L2 LM-Head + Vocabulary Sampling / Speculative Acceptance executor for vocab_tp >= 1
// (including cross-replica coupled VTP with ZeroSource).
// - Greedy unmasked/unpenalized fast path: ops::linear_candidates(Top1) -> 8 B/tok AllGather.
// - XGrammar masked / penalized / stochastic / logprobs path: shard-local ops::vocabulary_candidates
//   with SamplingMask(vocab_begin = shard_word_begin * 32) -> 160-168 B/tok AllGather (ZERO FullLogits).
// - 100% CUDA Graph capture safe on both single-GPU and multi-GPU.
class CoupledVocabExecutor {
public:
    CoupledVocabExecutor() = default;
    explicit CoupledVocabExecutor(const CoupledVocabConfig& cfg);

    [[nodiscard]] static std::size_t workspace_bytes(const CoupledVocabConfig& cfg);

    // Standard single-token-per-row sampling (Prefill last-token / Decode).
    // hidden: Device BF16 [H, B].
    // configs_dev: nullptr (unmasked greedy fast path) or Device SamplingConfig[B].
    // use_fast_greedy_path: true when no mask, no penalties, greedy, no top1_probs, no logprobs.
    void sample_step(const Tensor& hidden, const Weight& lm_head,
                     const ops::SamplingConfig* configs_dev, const Tensor& logical_positions,
                     const Tensor& live_rows, const Tensor& valid_columns, const Tensor& drafts,
                     bool use_fast_greedy_path, std::int32_t purpose, Tensor& out_tokens,
                     Tensor top1_probabilities, WorkspaceArena& workspace,
                     const ExecutionView& exec,
                     const ops::LogprobOutputs* logprobs = nullptr) const;

    // Greedy top-1 proposal (MTP draft head) across VTP >= 1 via linear_candidates(Top1).
    void propose_top1(const Tensor& hidden, const Weight& lm_head, const Tensor& logical_positions,
                      const Tensor& live_rows, Tensor& out_tokens, WorkspaceArena& workspace,
                      const ExecutionView& exec) const;

    // Speculative verification & acceptance (W = 2..32) across VTP >= 1.
    // hidden: Device BF16 [H, W * B].
    // If candidate_ids_sparse & proposal_q_sparse are non-null, runs DFlash2 sparse acceptance.
    void verify_and_accept(const Tensor& hidden, const Weight& lm_head,
                           const ops::SamplingConfig* configs_dev, const Tensor& drafts,
                           const Tensor& current_extents, const Tensor& base_positions,
                           const Tensor& valid_columns, const Tensor& live_rows,
                           Tensor& licensed_tokens, Tensor& licensed_counts,
                           WorkspaceArena& workspace, const ExecutionView& exec,
                           const Tensor* candidate_ids_sparse  = nullptr,
                           const Tensor* proposal_q_sparse     = nullptr,
                           bool use_fast_greedy_path           = false,
                           const ops::LogprobOutputs* logprobs = nullptr) const;

    [[nodiscard]] const CoupledVocabConfig& config() const noexcept { return cfg_; }

private:
    CoupledVocabConfig cfg_{};
};

} // namespace ninfer::models::common
