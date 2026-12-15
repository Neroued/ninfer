#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

struct KdaOptions {
    float lower_bound = -5.0F; // Finite decay floor in [-5, 0] (default -5.0F)
    float scale       = 0.0F;  // 0.0F => automatic 1 / sqrt(geometry.key_dim)
    bool normalize_qk = true;  // Apply per-head L2 normalization (eps = 1e-6) to raw q and k
};

// ============================================================================
// 1. Kimi Delta Attention (KDA) Core Recurrence, Chunked Prefill & Ragged Batch
//
// Mathematical recurrence per value head h (shared Q/K head qh = h / (Hv / Hqk)):
//   a_h          = exp(a_log[h])
//   log_alpha[c] = lower_bound * sigmoid(a_h * (g[c, h, t] + dt_bias[c, h]))
//   alpha[c]     = exp(log_alpha[c])
//   b            = sigmoid(beta[h, t])
//   decayed      = S_h * diag(alpha)
//   delta        = b * (v[:, h, t] - decayed * k[:, qh, t])
//   S_h          = decayed + outer(delta, k[:, qh, t])
//   out[:, h, t] = scale * S_h * q[:, qh, t]
//
// Inputs: q/k BF16 [Dk, Hqk, ...], v/g/out BF16 [Dv|Dk, Hv, ...], beta BF16 [Hv, ...],
//         a_log FP32 [Hv], dt_bias FP32 [Dk, Hv], state FP32 or BF16 [Dk, Dv, Hv].
// Internal state stays FP32; external state supports FP32 or BF16 (single RNE on writeback).
// ============================================================================

[[nodiscard]] std::size_t
kda_workspace_capacity_bytes(LinearAttentionGeometry geometry, std::int32_t min_tokens,
                             std::int32_t max_tokens, DType state_dtype = DType::FP32,
                             std::int32_t sm_count = 0);

[[nodiscard]] std::size_t
kda_ragged_workspace_capacity_bytes(LinearAttentionGeometry geometry, std::int32_t min_tokens,
                                    std::int32_t max_tokens, std::int32_t min_seqs,
                                    std::int32_t max_seqs, DType state_dtype = DType::FP32,
                                    std::int32_t sm_count = 0);

// Single-sequence direct form (Recurrent for short T, L2-windowed Register-Direct Chunked for long T):
void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                          LinearAttentionGeometry geometry, const Tensor& state_in,
                          Tensor& state_out, WorkspaceArena& workspace, Tensor& out,
                          const ExecutionView& exec, KdaOptions opts = {});

// Batched L3 StateImage update form (Decode W=1 or multi-step W>=1; zero workspace for W<=11).
// Zero-length rows skip state reads/writes; invalid tail columns j >= valid_columns[b] write exact BF16 +0.
void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                          const Tensor& valid_columns, LinearAttentionGeometry geometry,
                          const LinearStateView& state, WorkspaceArena& workspace, Tensor& out,
                          const ExecutionView& exec, KdaOptions opts = {});

// Pure-Device Ragged varlen mixed batch form:
void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                          const RaggedBatchView& batch, LinearAttentionGeometry geometry,
                          const LinearStateView& state, WorkspaceArena& workspace, Tensor& out,
                          const ExecutionView& exec, KdaOptions opts = {});

// ============================================================================
// 2. KDA ReplaySSM (Speculative Verification Record + All-Layers Stateless Fold)
// ============================================================================

void kimi_delta_attention_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                        const Tensor& g, const Tensor& beta, const Tensor& a_log,
                                        const Tensor& dt_bias, const Tensor& valid_columns,
                                        LinearAttentionGeometry geometry,
                                        const LinearStateView& initial_state,
                                        LinearRecurrenceRecordView records, Tensor& out,
                                        const ExecutionView& exec, KdaOptions opts = {});

void kimi_delta_attention_replay_fold(const LinearReplayRecordView& records,
                                      const LinearStateAllLayersView& states,
                                      const Tensor& commit_columns, const ExecutionView& exec,
                                      std::int32_t record_row_begin = 0);

void kimi_delta_attention_replay_fold(const LinearReplayRecordView& records,
                                      const LinearStateAllLayersView& states,
                                      std::span<const LinearReplayFoldRow> rows,
                                      const ExecutionView& exec, std::int32_t record_row_begin = 0);

} // namespace ninfer::ops
