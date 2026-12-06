#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

enum class GatedRmsNormGate : std::uint8_t { SiLU, Sigmoid };

/**
 * Minimum call-local workspace capacity for gated_rmsnorm_linear across every
 * M in inclusive [min_tokens, max_tokens], measured from a 256-byte-aligned
 * arena cursor. Validates the target linear profile, head_dim | input_rows,
 * policy, and interval without requiring uploaded weight backing.
 */
[[nodiscard]] std::size_t gated_rmsnorm_linear_workspace_capacity_bytes(
    QType qtype, std::int32_t output_rows, std::int32_t input_rows, std::int32_t head_dim,
    LinearPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Per-head gated RMSNorm followed by a linear projection:
 *   n[d,h,m] = x[d,h,m] / sqrt((1/D) * sum_i x[i,h,m]^2 + eps) * norm_weight[d] * act(gate[d,h,m])
 *   Y[o,m]   = sum_{h,d} decode(weight)[o, h*D + d] * n[d,h,m],
 * where act is SiLU or Sigmoid according to gate_type, without a unit offset on norm_weight.
 *
 * x and gate are contiguous 16-byte-aligned BF16 [D,H,M] (D=head_dim, K=D*H), norm_weight is
 * contiguous 16-byte-aligned BF16 [D], weight represents [N,K], and out is contiguous
 * 16-byte-aligned BF16 [N,M]. M, D, H, N are positive and eps is positive and finite.
 *
 * Private intermediate representations (including BF16 staging or FP8 A8 activation encoding
 * when permitted by policy) are owned by the Op without an observable intermediate boundary.
 * Output and live workspace must be disjoint from all inputs and weight backing; read-only
 * inputs may share backing and remain unchanged. Workspace is caller-owned, call-scoped, and
 * sized by gated_rmsnorm_linear_workspace_capacity_bytes(). Supports CUDA Graph capture/replay.
 */
void gated_rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                          GatedRmsNormGate gate_type, const Weight& weight, Tensor& out,
                          LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution);

} // namespace ninfer::ops
