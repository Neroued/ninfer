#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/views.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

struct CausalConvOptions {
    std::int32_t width = 4;    // Causal tap width (currently 4; state holds width - 1 taps)
    bool apply_silu    = true; // Apply SiLU after FP32 causal depthwise convolution
    bool pdl_dependent = false; // Enable Blackwell PDL wait when chained directly after linear_split
};

// Three contiguous channel-partitioned outputs: out0 [C0, ...], out1 [C1, ...], out2 [C2, ...],
// with C0 + C1 + C2 == C. Supports any positive channel split (8-aligned splits take 128-bit path).
struct CausalConvSplitOutputs {
    Tensor out0;
    Tensor out1;
    Tensor out2;
};

// ============================================================================
// Depthwise causal 1D convolution (+ optional SiLU):
//   Let u[c, -(W_c-1)..-1] be initial state (oldest to newest; 0 if empty/invalid source)
//   and u[c, t] = x[c, t] for t >= 0.
//   y[c, t] = act(sum_{j=0..W_c-1} weight[c, j] * u[c, t - (W_c - 1) + j]),
//   state_out[c, 0..W_c-2] = trailing (W_c - 1) values of concat(state_in, x).
//
// Zero caller workspace; CUDA Graph capture/replay safe.
// ============================================================================

// 1. Single-sequence direct form:
//    x, out: BF16 [C, T]; weight: BF16 or FP32 [C, width];
//    state_in: empty Tensor{} (zero-init) or BF16 [C, width - 1] (may exact-alias state_out);
//    state_out: BF16 [C, width - 1].
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                        Tensor& state_out, Tensor& out, const ExecutionView& exec,
                        CausalConvOptions opts = {});

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                        Tensor& state_out, const CausalConvSplitOutputs& outputs,
                        const ExecutionView& exec, CausalConvOptions opts = {});

// 2. Batched L3 StateImage update form (Decode W=1 or multi-step W>=1):
//    x, out: BF16 [C, W, B]; valid_columns: empty (all W live) or Device I32 [B] in [0, W].
//    Zero-length rows skip state offsets/reads/writes and write exact BF16 +0 to output.
//    Invalid tail columns j >= valid_columns[b] write exact BF16 +0.
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                        const Tensor& valid_columns, Tensor& out, const ExecutionView& exec,
                        CausalConvOptions opts = {});

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                        const Tensor& valid_columns, const CausalConvSplitOutputs& outputs,
                        const ExecutionView& exec, CausalConvOptions opts = {});

// 3. Ragged varlen L3 StateImage update form (pure Device RaggedBatchView):
//    x, out: BF16 [C, N]; batch.cu_seqlens: Device I32 [S + 1].
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const RaggedBatchView& batch,
                        const LinearStateView& state, Tensor& out, const ExecutionView& exec,
                        CausalConvOptions opts = {});

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const RaggedBatchView& batch,
                        const LinearStateView& state, const CausalConvSplitOutputs& outputs,
                        const ExecutionView& exec, CausalConvOptions opts = {});

// 4. ReplaySSM record form (Speculative Verify, read-only source state):
//    x, out, conv_record: BF16 [C, W, B]; valid_columns: empty or Device I32 [B] in [0, W].
//    Writes exact represented input columns x[:, j, b] (for j < valid_columns[b]) into
//    conv_record[:, j, b] for O(1) tail_3 restoration during replay fold.
//    Source state is strictly read-only.
void causal_conv1d_silu_record(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                               const Tensor& valid_columns, Tensor& conv_record, Tensor& out,
                               const ExecutionView& exec, CausalConvOptions opts = {});

void causal_conv1d_silu_record(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                               const Tensor& valid_columns, Tensor& conv_record,
                               const CausalConvSplitOutputs& outputs, const ExecutionView& exec,
                               CausalConvOptions opts = {});


// ============================================================================
// 5. Dynamic Grouped Two-Tap Convolution (DFlash2 attention_conv / mlp_conv)
//    For h = group_size * g + j, i in [0, W), b in [0, B), G = H / group_size:
//      y[h, i, b] = (base_kernel[h, 0, side] + delta[side_off + 0*G + g, i, b]) * x[h, i, b]
//                 + I(i > 0) * (base_kernel[h, 1, side] + delta[side_off + 1*G + g, i, b]) * x[h, i-1, b]
//      out[h, i, b] = RN_BF16(y[h, i, b] + (residual ? residual[h, i, b] : 0))
//    Supports arbitrary H % group_size == 0, W >= 1, B >= 1, combined [4*G, W*B] or
//    pre-sliced [2*G, W*B] delta, optional residual (may exact-alias out), valid_columns,
//    PDL hardware overlap, 0 workspace, and CUDA Graph capture.
// ============================================================================
struct DynamicGroupedConvOptions {
    std::int32_t group_size      = 16;
    std::int32_t side            = 0;       // 0 = input side, 1 = output side
    const Tensor* residual       = nullptr; // Optional BF16 [H, W, B] (may exact-alias out)
    const Tensor* valid_columns  = nullptr; // Optional Device I32 [B]
    bool pdl_dependent           = false;
};

void dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                          Tensor& out, const ExecutionView& exec,
                          DynamicGroupedConvOptions opts = {});

} // namespace ninfer::ops

