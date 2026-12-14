#pragma once

#include "common/coupled_vocab.h"
#include "qwen3_5/config.h"
#include "qwen3_5/context_schema.h"
#include "qwen3_5/execution/text.h"
#include "qwen3_5/weights.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::qwen3_5 {

struct MtpVisionEmbeddings {
    Tensor features; // Encoder BF16 [H, count]
    Tensor columns;  // I32 [count] in the packed causal pairs
};

struct MtpStepInput {
    Tensor token_ids;         // Device I32 [W, B] (or [N] for ragged)
    Tensor conditioning;      // Device BF16 [H, W * B] (target residual hidden states)
    Tensor embedding_enabled; // Device I32 [W * B] (1 = active, 0 = zero embedding branch)
    Tensor positions;         // Device I32 [W, B] (logical KV-cache sequence index)
    Tensor rope_positions;    // Optional Device I32 [W, B] (M-RoPE phase index; empty => positions)
    Tensor valid_columns;     // Empty or Device I32 [B]
    Tensor table_rows;        // Device I32 [B]
    ops::PagedKvTrackView mtp_kv{};
    std::int32_t slot_tokens   = 0;
    comm::MoeRegime moe_regime = comm::MoeRegime::Unified;
    bool graph_capture_mode    = false;
    bool zero_source           = false;
    bool kv_only               = false; // History/align mode: project K/V + append KV cache only
};

// 100% platform-agnostic Qwen3.5 MTP (1-layer Full GQA + Dense/MoE) executor.
// Implements U7: paired_rmsnorm_concat(..., unit_offset=true) + Indexed Proposal Head / CoupledVocab.
class Qwen35MtpExecutor {
public:
    Qwen35MtpExecutor(const Qwen35Config& cfg, const Qwen35ContextLayout& ctx_layout,
                      const Qwen35Weights& weights, const model::ExecutionTopology& topo,
                      model::RankId rank, ParallelCommBindings comm, std::int32_t max_tokens,
                      std::int32_t max_batch);

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const;

    // Runs MTP stem + layer 0 + final_norm, outputting normalized hidden [H, W * B] and
    // optionally raw post-layer residual [H, W * B] for multi-step autoregressive chaining (MTP3!).
    void forward_batched(const MtpStepInput& in, Tensor& norm_out, Tensor* raw_out,
                         WorkspaceArena& workspace, const ExecutionView& exec) const;

    // batch.positions addresses KV. Optional [N,3] rope_positions rotates paired Q/K.
    void forward_ragged_history(const Tensor& token_ids, const Tensor& conditioning,
                                const Tensor& embedding_enabled, const Tensor& rope_positions,
                                const ops::RaggedBatchView& batch,
                                const ops::PagedKvTrackView& mtp_kv, WorkspaceArena& workspace,
                                const ExecutionView& exec, std::int32_t slot_tokens = 0,
                                bool zero_source           = false,
                                comm::MoeRegime moe_regime = comm::MoeRegime::Prefill,
                                std::span<const MtpVisionEmbeddings> vision = {}) const;

    // Proposes greedy Top-1 token IDs [B] from normalized hidden [H, B] using Indexed Proposal Head
    // in Optimized mode when loaded, otherwise the full CoupledVocabExecutor::propose_top1.
    void propose_top1(const Tensor& norm_hidden, const common::CoupledVocabExecutor& vocab,
                      const Tensor& logical_positions, const Tensor& live_rows,
                      model::ProposalHeadMode proposal_head, Tensor& out_tokens,
                      WorkspaceArena& workspace, const ExecutionView& exec) const;

private:
    void run_mtp_core(const Tensor& token_ids_flat, const Tensor& conditioning,
                      const Tensor& embedding_enabled, const Tensor& positions,
                      const Tensor& rope_positions, const Tensor& valid_columns,
                      const Tensor& table_rows, const ops::RaggedBatchView* ragged,
                      const ops::PagedKvTrackView& mtp_kv, std::int32_t W, std::int32_t B,
                      std::int32_t slot_tokens, bool graph_capture, bool zero_source, bool kv_only,
                      comm::MoeRegime moe_regime, Tensor& norm_out, Tensor* raw_out,
                      WorkspaceArena& ws, const ExecutionView& exec,
                      std::span<const MtpVisionEmbeddings> vision) const;

    const Qwen35Config& cfg_;
    const Qwen35ContextLayout& ctx_;
    const Qwen35Weights& w_;
    const model::ExecutionTopology& topo_;
    model::RankId rank_ = 0;
    ParallelCommBindings comm_{};

    std::uint32_t attn_tp_  = 1;
    std::uint32_t tp_size_  = 1;
    std::uint32_t vtp_size_     = 1;
    std::uint32_t vtp_replicas_ = 1;
    std::uint32_t dcp_size_     = 1;
    std::uint32_t dcp_rank_     = 0;
    std::uint32_t kv_cp_        = 1;
    std::uint32_t ep_size_  = 1;
    EpInputSharing ep_sharing_{};
    std::uint32_t etp_size_ = 1;
    std::uint32_t adp_size_ = 1;
    std::uint32_t adp_rank_ = 0;
    std::uint32_t sp_size_  = 1;
    std::size_t moe_ws_bytes_ = 0;
};

} // namespace ninfer::models::qwen3_5
