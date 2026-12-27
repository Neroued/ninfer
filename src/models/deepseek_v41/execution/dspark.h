#pragma once

#include "common/coupled_vocab.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/execution/comm_bindings.h"
#include "deepseek_v41/weights.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::deepseek_v41 {

struct DsparkProposeInput {
    Tensor anchors{};              // Device I32 [B]
    Tensor base_positions{};       // Device I32 [B]
    Tensor step_nonces{};          // Device U64 [B]
    Tensor valid_columns{};        // Device I32 [B] (block_size for live rows, 0 for padded)
    Tensor live_rows{};            // Device I32 [B] (0/1)
    Tensor swa_valid_floor{};      // Optional Device I32 [B] (dspark_swa_valid_floor)
    const ops::SamplingConfig* proposal_configs = nullptr; // Device SamplingConfig[B_eff]
    const DeepSeekV41ContextViews* ctx          = nullptr;
    ops::StateImageBatchView state{};
    const common::CoupledVocabExecutor::MarkovMasks* masks = nullptr;
    bool graph_capture_mode                                = false;
    bool zero_source                                       = false;
};

struct DsparkProposeOutputs {
    Tensor drafts{};         // Device I32  [5, B_eff]
    Tensor proposal_ids{};   // Device I32  [20, 5, B_eff]
    Tensor proposal_probs{}; // Device FP32 [20, 5, B_eff]
};

class DeepSeekV41DsparkExecutor {
public:
    DeepSeekV41DsparkExecutor(const DeepSeekV41Config& cfg, const DeepSeekV41ContextLayout& ctx,
                              const DeepSeekV41Weights& weights,
                              const model::ExecutionTopology& topo, model::RankId rank,
                              ParallelCommBindings comm, std::int32_t max_tokens,
                              std::int32_t max_batch, std::int32_t device_id);

    [[nodiscard]] bool loaded() const noexcept { return w_.dspark.loaded; }
    [[nodiscard]] bool light_swa_only() const noexcept { return w_.dspark.light_swa_only; }

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens, std::int32_t max_batch,
                                              const common::CoupledVocabConfig& proposal_vcfg) const;

    // Prefill (Ragged): seeds dspark_swa[0..2] with main_kv derived from L37..39 mean_tap.
    // Works identically for Full DSpark and Form I Light DSpark (82.6 MiB).
    void seed_prefill_swa(const Tensor& dspark_features, const ops::RaggedBatchView& batch,
                          const DeepSeekV41ContextViews& ctx,
                          const ops::StateImageBatchView& state, WorkspaceArena& ws,
                          const ExecutionView& exec) const;

    // Decode (W=1) or Verify Decision (W>1): computes main_kv from L37..39 mean_tap [3*H, W*B]
    // and commits surviving accepted_columns[b] into after_dspark_swa[0..2] (100% Graph-safe).
    void commit_batched_swa(const Tensor& dspark_features, const Tensor& positions,
                            const Tensor& valid_columns, const Tensor& accepted_columns,
                            const Tensor& live_rows, const DeepSeekV41ContextViews& ctx,
                            const ops::StateImageBatchView& state, WorkspaceArena& ws,
                            const ExecutionView& exec) const;

    // Speculative draft proposal (Full DSpark only): runs 5-token bidirectional draft block
    // [anchor, noise, noise, noise, noise] through mtp.0..2 -> mhc_post_mean_norm ->
    // step-major [H, B, 5] -> CoupledVocabExecutor::propose_markov_block.
    void propose_block(const DsparkProposeInput& in,
                       const common::CoupledVocabExecutor& proposal_vocab,
                       DsparkProposeOutputs& out, WorkspaceArena& ws,
                       const ExecutionView& exec) const;

private:
    const DeepSeekV41Config& cfg_;
    const DeepSeekV41ContextLayout& ctx_;
    const DeepSeekV41Weights& w_;
    model::RankIdentity rank_;
    model::EpInputSharing sharing_;
    ParallelCommBindings comm_;
    std::int32_t max_tokens_ = 0;
    std::vector<std::size_t> moe_workspace_;

    // Precomputed constant Device FP32 [hc_mult, max_tokens] with [1, 0, ..., 0] per column.
    DeviceBuffer init_pre_mix_buf_;
    Tensor init_pre_mix_{};
};

} // namespace ninfer::models::deepseek_v41
