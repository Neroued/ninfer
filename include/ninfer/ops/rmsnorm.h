#pragma once

#include "core/tensor.h"
#include "core/device.h"

namespace ninfer::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors, weight is contiguous BF16 [D], and eps
 * is positive and finite. Nonnegative empty shapes perform no device work. Nonempty backing is
 * naturally BF16-aligned. Input, weight, and output must not overlap.
 * Preserves inputs and writes out; no workspace or persistent state.
 *
 * The overload with inverse also writes inv_r to contiguous FP32 [ne[1],ne[2],ne[3]],
 * without the weight multiplier. For nonempty x, inverse belongs to the execution device,
 * is naturally FP32-aligned, and must not overlap x, weight, or out. Empty x performs no
 * writes to either output, including when D is zero and the trailing extents are positive.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             CudaExecutionView execution);
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             Tensor& inverse, CudaExecutionView execution);

/**
 * Applies RMS normalization over ne[0] and an elementwise SiLU gate. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   ideal[d,r] = x[d,r] * inv_r * weight[d] * SiLU(z[d,r]).
 *
 * `x`, `z`, and `out` are same-shaped contiguous BF16 tensors with positive extents,
 * `weight` is contiguous BF16 [D], and eps is positive and finite. This form does not apply a
 * unit offset to weight. The output must not overlap any input; read-only inputs may share
 * backing. Inputs remain unchanged and the output is fully written, without a required BF16
 * norm intermediate. No workspace or persistent state. execution supplies the stream and
 * the device's positive physical SM count.
 */
void silu_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                        Tensor& out, CudaExecutionView execution);

/**
 * Applies RMS normalization over ne[0] and an elementwise sigmoid gate. For each logical row r:
 *
 *   inv_r        = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   ideal[d,r]   = x[d,r] * inv_r * weight[d] * sigmoid(z[d,r]).
 *
 * Shapes, direct weight multiplier, effects, non-overlap, zero-workspace and execution rules
 * are the same as silu_gated_rmsnorm. Every positive D and remaining extent is supported
 * within the view's represented range and available storage. Norm and gate form one computation,
 * without a required BF16 norm intermediate.
 */
void sigmoid_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                           Tensor& out, CudaExecutionView execution);

/**
 * FP8 A8 outputs for gated RMSNorm over each 128-element head. Inputs x and z
 * are contiguous BF16 [128,32,M], weight is BF16 [128], M > 0. For each token
 * the FP32 scale is max(abs(ideal))/448 across all 32 heads. Codes store
 * E4M3 finite, round-to-nearest-even(ideal/scale), or zero for an all-zero token.
 * The unrounded gated result supplies both the scale and codes.
 * Outputs are contiguous U8 [4096,M] and FP32 [M], disjoint from each other
 * and from inputs. Inputs require 8-byte alignment, outputs 4-byte alignment.
 * Both forms use caller-owned outputs and zero scratch.
 */
void silu_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                        Tensor& codes, Tensor& scales, CudaExecutionView execution);
void sigmoid_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                           Tensor& codes, Tensor& scales, CudaExecutionView execution);
} // namespace ninfer::ops
