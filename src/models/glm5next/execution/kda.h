#pragma once

#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/execution/comm_bindings.h"
#include "glm5next/weights.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

[[nodiscard]] ops::LinearAttentionGeometry kda_geometry(const TextConfig& cfg,
                                                        const Glm5NextContextLayout& ctx) noexcept;

[[nodiscard]] std::size_t kda_workspace_bytes(const TextConfig& cfg,
                                              const Glm5NextContextLayout& ctx,
                                              const KdaLayerWeights& w, std::int32_t max_tokens,
                                              std::int32_t max_batch);

// Pure local KDA forward (Ragged Prefill, Batched Decode, or SpecVerify ReplayRecord when
// records != nullptr). Produces unreduced TP partial output [H, M]; caller performs TP AllReduce
// or SP ReduceScatter.
void run_kda(const TextConfig& cfg, const Glm5NextContextLayout& ctx, const KdaLayerWeights& w,
             const Tensor& input, const TextBatch& step, const ops::StateImageBatchView& state,
             std::uint32_t local_kda_ord, const ops::LinearReplayRecordView* records,
             Tensor& output, WorkspaceArena& ws, const ExecutionView& exec,
             const ops::ActivationPacket* input_packet = nullptr);

// Folds both KDA recurrent state and conv tail across all local KDA layers in one launch.
void fold_kda(const Glm5NextContextLayout& ctx, const ops::LinearReplayRecordView& records,
              const ops::StateImageBatchView& state, const Tensor& commit_columns,
              const ExecutionView& exec);

} // namespace ninfer::models::glm5next
