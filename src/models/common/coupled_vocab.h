#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/model/contract.h"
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

// A portable batch has no device pointers (mask.words or token_counts) on ANY peer.
// All participants must agree before capture. Unknown batches stay on their owner's device.
enum class SamplingConfigScope { RankLocal, Portable };

// Cross-replica VTP exchanges disjoint candidate lists for portable sampling and greedy
// proposals. Replica-internal VTP gathers the same lists for a shared batch.
class CoupledVocabExecutor {
public:
    CoupledVocabExecutor() = default;
    explicit CoupledVocabExecutor(const CoupledVocabConfig& cfg);

    [[nodiscard]] static std::size_t workspace_bytes(const CoupledVocabConfig& cfg);

    // Every VTP peer, including zero-source ranks, must choose the same collective sequence.
    // Ragged and deferred heads bind configs locally. Otherwise only masks and token counts
    // introduce device pointers into the sampling configs.
    [[nodiscard]] static SamplingConfigScope
    resolve_scope(const model::CollectiveEnvelope& envelope, bool domain_any_ragged,
                  bool domain_any_split_head, bool domain_any_ms) noexcept {
        using enum SamplingConfigScope;
        if (domain_any_ragged || domain_any_split_head) return RankLocal;
        if (!domain_any_ms) return Portable;
        for (const auto& command : envelope.replica_commands) {
            for (const auto& row : command.work) {
                const auto& s = row.sampling;
                if (row.has_grammar_mask || !row.grammar_mask.empty() ||
                    s.presence_penalty != 0.0F || s.frequency_penalty != 0.0F ||
                    s.repetition_penalty != 1.0F) {
                    return RankLocal;
                }
            }
        }
        return Portable;
    }

    // Standard single-token-per-row sampling (Prefill last-token / Decode).
    // hidden: Device BF16 [H, B].
    // configs_dev: nullptr (raw K=1, no drafts) or Device SamplingConfig[B].
    // Optional valid_columns and drafts each hold B contiguous I32 values.
    // Portable configs, valid_columns and drafts must have matching presence on all ranks.
    // use_fast_greedy_path: true when no mask, no penalties, greedy, no top1_probs, no logprobs.
    void sample_step(const Tensor& hidden, const Weight& lm_head,
                     const ops::SamplingConfig* configs_dev, const Tensor& logical_positions,
                     const Tensor& live_rows, const Tensor& valid_columns, const Tensor& drafts,
                     bool use_fast_greedy_path, ops::SamplePurpose purpose, Tensor& out_tokens,
                     Tensor top1_probabilities, WorkspaceArena& workspace,
                     const ExecutionView& exec, const ops::LogprobOutputs* logprobs = nullptr,
                     SamplingConfigScope scope = SamplingConfigScope::RankLocal) const;

    // Greedy top-1 proposal (MTP draft head) across VTP >= 1 via linear_candidates(Top1).
    void propose_top1(const Tensor& hidden, const Weight& lm_head, const Tensor& logical_positions,
                      const Tensor& live_rows, Tensor& out_tokens, WorkspaceArena& workspace,
                      const ExecutionView& exec) const;

    // Speculative verification & acceptance (W = 2..32) across VTP >= 1.
    // hidden: Device BF16 [H, W * B].
    // If candidate_ids_sparse & proposal_q_sparse are non-null, runs DFlash2 sparse acceptance.
    void verify_and_accept(
        const Tensor& hidden, const Weight& lm_head, const ops::SamplingConfig* configs_dev,
        const Tensor& drafts, const Tensor& current_extents, const Tensor& base_positions,
        const Tensor& valid_columns, const Tensor& live_rows, Tensor& licensed_tokens,
        Tensor& licensed_counts, WorkspaceArena& workspace, const ExecutionView& exec,
        const Tensor* candidate_ids_sparse = nullptr, const Tensor* proposal_q_sparse = nullptr,
        bool use_fast_greedy_path = false, const ops::LogprobOutputs* logprobs = nullptr,
        SamplingConfigScope scope = SamplingConfigScope::RankLocal) const;

    [[nodiscard]] const CoupledVocabConfig& config() const noexcept { return cfg_; }

private:
    [[nodiscard]] Tensor collect(const Tensor& hidden, const Weight& head, std::int32_t width,
                                 const ops::SamplingConfig* configs, const Tensor& valid,
                                 const Tensor& drafts, ops::CandidateFormat format, bool greedy,
                                 SamplingConfigScope scope, WorkspaceArena& workspace,
                                 const ExecutionView& exec) const;
    CoupledVocabConfig cfg_{};
};

} // namespace ninfer::models::common
