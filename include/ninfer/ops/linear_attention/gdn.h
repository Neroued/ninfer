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

struct GdnOptions {
    float scale       = 0.0F; // 0.0F => automatic 1 / sqrt(geometry.key_dim)
    bool normalize_qk = true; // Apply per-head L2 normalization (eps = 1e-6) to raw q and k
};

struct GdnControlOutputs {
    Tensor g;    // FP32 [Hv, M]
    Tensor beta; // FP32 [Hv, M]
};

// ============================================================================
// 1. Gated DeltaNet (GDN) Core Recurrence, Chunked Prefill & Ragged Mixed Batch
//
// Mathematical recurrence per value head h (shared Q/K head qh = h / (Hv / Hqk)):
//   alpha        = exp(g[h, t])
//   delta        = beta[h, t] * (v[:, h, t] - alpha * S_h * k[:, qh, t])
//   S_h          = alpha * S_h + outer(delta, k[:, qh, t])
//   out[:, h, t] = scale * S_h * q[:, qh, t]
//
// Internal state accumulation stays FP32; external state supports DType::FP32 or DType::BF16
// (single RNE round on publication). Workspace is bounded O(1) via L2-resident windowing.
// ============================================================================

[[nodiscard]] std::size_t
gdn_workspace_capacity_bytes(LinearAttentionGeometry geometry, std::int32_t min_tokens,
                             std::int32_t max_tokens, DType state_dtype = DType::FP32,
                             std::int32_t sm_count = 0);

[[nodiscard]] std::size_t
gdn_ragged_workspace_capacity_bytes(LinearAttentionGeometry geometry, std::int32_t min_tokens,
                                    std::int32_t max_tokens, std::int32_t min_seqs,
                                    std::int32_t max_seqs, DType state_dtype = DType::FP32,
                                    std::int32_t sm_count = 0);

// Single-sequence direct form (Recurrent for short T, L2-windowed Chunked for long T):
//   q, k: BF16 [Dk, Hqk, T]; v, out: BF16 [Dv, Hv, T]; g, beta: FP32 [Hv, T];
//   state_in: empty Tensor{} (zero-init) or FP32/BF16 [Dk, Dv, Hv] (may exact-alias state_out);
//   state_out: FP32/BF16 [Dk, Dv, Hv] (matching state_in when non-empty).
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, LinearAttentionGeometry geometry, const Tensor& state_in,
                     Tensor& state_out, WorkspaceArena& workspace, Tensor& out,
                     const ExecutionView& exec, GdnOptions opts = {});

// Batched L3 StateImage update form (Decode W=1 or multi-step W>=1; zero workspace for W<=15):
//   q, k: BF16 [Dk, Hqk, W, B]; v, out: BF16 [Dv, Hv, W, B]; g, beta: FP32 [Hv, W, B];
//   valid_columns: empty (all W live) or Device I32 [B] in [0, W];
//   Zero-length rows skip state reads/writes; invalid tail columns j >= valid_columns[b] write exact BF16 +0.
//   state: LinearStateView selecting matching FP32 or BF16 [Dk, Dv, Hv] per sequence.
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const Tensor& valid_columns,
                     LinearAttentionGeometry geometry, const LinearStateView& state,
                     WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                     GdnOptions opts = {});

// Pure-Device Ragged varlen mixed batch form (Continuous Batching Prefill + Decode):
//   q, k: BF16 [Dk, Hqk, N]; v, out: BF16 [Dv, Hv, N]; g, beta: FP32 [Hv, N];
//   batch: pure-Device RaggedBatchView; state: LinearStateView (num_seqs == batch.num_seqs).
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const RaggedBatchView& batch,
                     LinearAttentionGeometry geometry, const LinearStateView& state,
                     WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                     GdnOptions opts = {});

// ============================================================================
// 2. GDN ReplaySSM (Speculative Verification Record + All-Layers Stateless Fold)
// ============================================================================

// Evaluates W steps (W >= 1) from read-only initial_state and emits opaque transition records.
// Zero workspace; CUDA Graph capture/replay safe.
void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, const Tensor& valid_columns,
                                   LinearAttentionGeometry geometry,
                                   const LinearStateView& initial_state,
                                   LinearRecurrenceRecordView records, Tensor& out,
                                   const ExecutionView& exec, GdnOptions opts = {});

// Single-launch all-layer closed-form linear fold of records[0..commit_columns[b]) into
// states.recurrent_field and tail_(W_conv-1) into states.conv_field (when conv_channels > 0).
// Device metadata overload is natively CUDA Graph capture/replay safe.
void gated_delta_net_replay_fold(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 const Tensor& commit_columns, const ExecutionView& exec,
                                 std::int32_t record_row_begin = 0);

void gated_delta_net_replay_fold(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const ExecutionView& exec, std::int32_t record_row_begin = 0);

// ============================================================================
// 3. Lightweight Pure-BF16 GDN Control Gate Helpers (Fully Parameterized, Any H/K)
//    g[h, m]    = -exp(a_log[h]) * softplus(a[h, m] + dt_bias[h])
//    beta[h, m] = sigmoid(b[h, m])
// ============================================================================

void gdn_control(const Tensor& a, const Tensor& b, const Tensor& a_log, const Tensor& dt_bias,
                 GdnControlOutputs out, const ExecutionView& exec);

[[nodiscard]] std::size_t gdn_control_proj_workspace_capacity_bytes(std::int32_t value_heads,
                                                                    std::int32_t hidden_dim,
                                                                    std::int32_t min_tokens,
                                                                    std::int32_t max_tokens);

struct GdnControlProjOptions {
    bool pdl_dependent = false;
};

// Paired weights: a_weight, b_weight BF16 [K, Hv] (K contiguous); x BF16 [K, M].
void gdn_control_proj(const Tensor& x, const Tensor& a_weight, const Tensor& b_weight,
                      const Tensor& a_log, const Tensor& dt_bias, GdnControlOutputs out,
                      WorkspaceArena& workspace, const ExecutionView& exec,
                      GdnControlProjOptions opts = {});

// Combined weight: ab_weight BF16 [K, 2*Hv] (K contiguous; cols [0, Hv) = Wa, [Hv, 2*Hv) = Wb).
void gdn_control_proj(const Tensor& x, const Tensor& ab_weight, const Tensor& a_log,
                      const Tensor& dt_bias, GdnControlOutputs out, WorkspaceArena& workspace,
                      const ExecutionView& exec, GdnControlProjOptions opts = {});

// Fused Input RMSNorm + GDN Control Projection (single read of x, emits both normalized_out & g/beta):
//   n[k, m] = x[k, m] * rsqrt(mean(x[:, m]^2) + epsilon) * ((unit_offset ? 1 : 0) + norm_weight[k])
void gdn_norm_control_proj(const Tensor& x, const Tensor& norm_weight, float epsilon,
                           const Tensor& a_weight, const Tensor& b_weight, const Tensor& a_log,
                           const Tensor& dt_bias, Tensor& normalized_out,
                           GdnControlOutputs control_out, WorkspaceArena& workspace,
                           const ExecutionView& exec, bool unit_offset = true,
                           const Tensor* residual = nullptr, Tensor* residual_out = nullptr);

void gdn_norm_control_proj(const Tensor& x, const Tensor& norm_weight, float epsilon,
                           const Tensor& ab_weight, const Tensor& a_log, const Tensor& dt_bias,
                           Tensor& normalized_out, GdnControlOutputs control_out,
                           WorkspaceArena& workspace, const ExecutionView& exec,
                           bool unit_offset = true, const Tensor* residual = nullptr,
                           Tensor* residual_out = nullptr);

} // namespace ninfer::ops
