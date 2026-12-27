#pragma once

#include "common/ngram/device_staging.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/execution/comm_bindings.h"
#include "deepseek_v41/weights.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::deepseek_v41 {

[[nodiscard]] std::size_t engram_injection_workspace_bytes(const DeepSeekV41Config& cfg,
                                                           const EngramLayerWeights& w,
                                                           std::int32_t max_tokens,
                                                           bool column_sharded);

// Pure-GPU Engram injection consuming pre-staged U8 [row_bytes, total_cols, T] rows
// (100% CUDA Graph-safe: ready_event wait & collectives happened before graph capture).
void run_engram_injection_staged(const DeepSeekV41Config& cfg, const EngramLayerWeights& w,
                                 const Tensor& packed_rows, const Tensor& active_mask,
                                 Tensor& residual, WorkspaceArena& ws, const ExecutionView& exec);

// Convenience eager helper: runs stage_for_compute(layer_view) then run_engram_injection_staged.
void run_engram_injection(const DeepSeekV41Config& cfg, const EngramLayerWeights& w,
                          const common::ngram::LayerView& layer_view, const Tensor& active_mask,
                          comm::CollectiveGroup* shard_group, Tensor& residual,
                          WorkspaceArena& ws, const ExecutionView& exec);

} // namespace ninfer::models::deepseek_v41
