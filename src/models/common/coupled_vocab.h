#pragma once

#include "common/step_meta.h"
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
    std::int32_t vocab_size          = 0; // Global token_domain
    std::int32_t shard_begin         = 0; // First global token ID owned by this VTP shard
    std::int32_t shard_rows          = 0; // Local LM head output rows (V_local)
    std::uint32_t vtp_rank           = 0;
    std::uint32_t vtp_size           = 1;
    std::uint32_t vtp_replicas       = 1; // > 1 when VTP spans multiple DP replicas
    std::int32_t hidden_size         = 0;
    std::int32_t max_batch           = 1;
    std::int32_t max_width           = 1;
    QType lm_head_qtype              = QType::BF16;
    QuantLayout lm_head_layout       = QuantLayout::Contiguous;
    ops::ActivationPolicy policy     = ops::ActivationPolicy::A16Only;
    comm::CollectiveGroup* vtp_group = nullptr; // Required when vtp_size > 1
};

// All main heads use the same projection and summary exchange. Peer metadata
// comes from the step upload. Only hidden states, drafts and results move between ranks.
class CoupledVocabExecutor {
public:
    CoupledVocabExecutor() = default;
    explicit CoupledVocabExecutor(const CoupledVocabConfig& cfg);

    [[nodiscard]] static std::size_t workspace_bytes(const CoupledVocabConfig& cfg);

    // Decode and final prefill columns: hidden [H, B], optional drafts_local [1, B].
    void sample_step(const Tensor& hidden, const Weight& lm_head, const SamplingBatchView& batch,
                     ops::SamplePurpose purpose, Tensor& out_tokens, Tensor top1_probabilities,
                     WorkspaceArena& workspace, const ExecutionView& exec,
                     const ops::LogprobOutputs* logprobs = nullptr,
                     const Tensor& drafts_local          = {}) const;

    // Hidden [H, W * B], drafts [W - 1, B]. Empty proposal tensors denote point-mass
    // drafts. Otherwise pass both IDs and probabilities [K, W - 1, B].
    void verify_and_accept(const Tensor& hidden, const Weight& lm_head,
                           const SamplingBatchView& batch, const Tensor& drafts_local,
                           const Tensor& current_extents, Tensor& licensed_tokens,
                           Tensor& licensed_counts, WorkspaceArena& workspace,
                           const ExecutionView& exec, const Tensor& proposal_ids = {},
                           const Tensor& proposal_probs        = {},
                           const ops::LogprobOutputs* logprobs = nullptr) const;

    // All peers, including zero-source ranks, commit the same padded batch geometry.
    // Only the token authority of a replicated batch publishes penalty slots.
    void commit_and_sync_penalties(const Tensor& licensed_tokens, const Tensor& licensed_counts,
                                   const Tensor& table_rows, const SamplingBatchView& batch,
                                   bool is_token_authority, Tensor& last_tokens,
                                   Tensor commit_col_out, Tensor accept_count_out,
                                   WorkspaceArena& workspace, const ExecutionView& exec) const;

    // Greedy top-1 draft proposal from hidden [H, B].
    void propose_top1(const Tensor& hidden, const Weight& lm_head, const Tensor& logical_positions,
                      const Tensor& live_rows, Tensor& out_tokens, WorkspaceArena& workspace,
                      const ExecutionView& exec) const;

    static constexpr std::int32_t kMarkovSteps = 5;

    // Step-major hidden [H, B, 5] and local anchors [B]. Rows, masks and RNG metadata
    // are already in peer order. Each peer produces the full proposal distribution,
    // with a local slice of drafts [5, B_eff] and proposal support [20, 5, B_eff].
    [[nodiscard]] static std::size_t markov_workspace_bytes(const CoupledVocabConfig& cfg);
    void propose_markov_block(const Tensor& hidden, const Weight& proposal_head,
                              const Weight& markov_embed, const Weight& markov_head,
                              const ops::SamplingRowDesc* proposal_rows_all,
                              const ops::ShardedGrammarMaskTable& proposal_masks,
                              const Tensor& anchors, const Tensor& positions_all,
                              const Tensor& nonces_all, const Tensor& live_rows_all, Tensor& drafts,
                              Tensor& proposal_ids, Tensor& proposal_probs,
                              WorkspaceArena& workspace, const ExecutionView& exec) const;

    [[nodiscard]] const CoupledVocabConfig& config() const noexcept { return cfg_; }

private:
    struct Reduction {
        Tensor summaries;
        Tensor logits; // Only the single-shard exact tail needs the logits after reduction.
    };

    [[nodiscard]] Reduction reduce(const Tensor& hidden, const Weight& head,
                                   const SamplingBatchView& batch, std::int32_t width,
                                   const Tensor& drafts_local, ops::SamplePurpose purpose,
                                   WorkspaceArena& workspace, const ExecutionView& exec) const;

    CoupledVocabConfig cfg_{};
};

} // namespace ninfer::models::common
