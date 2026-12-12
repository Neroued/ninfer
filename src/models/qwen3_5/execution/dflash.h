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
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::qwen3_5 {

struct DFlashProposeInput {
    Tensor anchors;         // Device I32 [B] (latest committed token per row)
    Tensor frontiers;       // Device I32 [B] (committed context length L per row)
    Tensor valid_columns;   // Device I32 [B] (query block width V in [0, W] per row; 0 = inactive)
    Tensor table_rows;      // Device I32 [B] (used by DFlash1 full_attention layers)
    Tensor live_rows;       // Device I32 [B]
    ops::StateImageBatchView state{};
    ops::PagedKvTrackView full_kv{}; // Optional (DFlash1 layer 5)
    std::int32_t block_width      = 8; // W = 1 anchor + (W-1) masks (e.g. K=7 => W=8)
    model::ProposalHeadMode proposal_head = model::ProposalHeadMode::Optimized;
    // DFlash2 stochastic/selector sampling configs (nullable => greedy)
    const ops::SamplingConfig* sampling_configs = nullptr;
};

struct DFlashProposeOutputs {
    Tensor drafts;        // Device I32 [W - 1, B] (or [W, B] with anchor)
    // Populated only for DFlash2 (sparse candidate selector):
    Tensor candidate_ids; // Device I32 [top_k, W - 1, B]
    Tensor proposal_q;    // Device FP32 [top_k, W - 1, B]
    Tensor confidence;    // Device FP32 [W - 1, B]
};

// Unified platform-agnostic DFlash1 (6L: 5×SWA4096 + 1×Full) &
// DFlash2 (5L: 5×SWA2048 + dynamic_grouped_conv + candidate_selector_path) executor.
class Qwen35DFlashExecutor {
public:
    Qwen35DFlashExecutor(const Qwen35Config& cfg, const Qwen35ContextLayout& ctx_layout,
                         const Qwen35Weights& weights, const model::ExecutionTopology& topo,
                         model::RankId rank, ParallelCommBindings comm, std::int32_t max_tokens,
                         std::int32_t max_batch);

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const;

    // Materializes captured target-layer features [NT * H, N] into cyclic SWA rings (+ full KV for DFlash1).
    void materialize_ragged(const Tensor& captured_features, const ops::RaggedBatchView& batch,
                            const ops::StateImageBatchView& state,
                            const ops::PagedKvTrackView* full_kv, WorkspaceArena& workspace,
                            const ExecutionView& exec) const;

    void materialize_prefix(const Tensor& captured_features, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            std::uint32_t min_count, std::uint32_t max_count,
                            const ops::StateImageBatchView& state,
                            const ops::PagedKvTrackView* full_kv, WorkspaceArena& workspace,
                            const ExecutionView& exec) const;

    // Runs DFlash1 or DFlash2 masked-block draft forward & proposal!
    void propose_block(const DFlashProposeInput& in, const common::CoupledVocabExecutor& vocab,
                       DFlashProposeOutputs& out, WorkspaceArena& workspace,
                       const ExecutionView& exec) const;

private:
    const Qwen35Config& cfg_;
    const Qwen35ContextLayout& ctx_;
    const Qwen35Weights& w_;
    const model::ExecutionTopology& topo_;
    model::RankId rank_ = 0;
    ParallelCommBindings comm_{};

    std::uint32_t tp_size_  = 1;
    std::uint32_t vtp_size_ = 1;
    std::int32_t local_hq_  = 0;
    std::int32_t local_hk_  = 0;
};

} // namespace ninfer::models::qwen3_5
