#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

enum class GeluMode : std::uint8_t {
    Exact = 0,
    Tanh  = 1,
};

struct SiluMulPacketOptions {
    float clamp_limit = 0.0F; // 0 = unclamped; > 0 = clamp gate<=L, up in [-L, L]
    bool write_bf16   = false;
};

// x[i] = x[i] + scale * y[i] (contiguous BF16, non-overlapping). Empty tensors are a no-op.
void residual_add(const Tensor& y, Tensor& x, const ExecutionView& exec, float scale = 1.0F);

// residual_out[d, m] = RN_BF16(FP32(residual[d, m]) + FP32(RN_BF16(FP32(update[d, m]) * FP32(gamma[d])))).
// residual, update, residual_out: contiguous BF16 [D, M]; gamma: contiguous BF16 or FP32 [D].
// residual_out may exact-alias residual.
void scaled_residual_add(const Tensor& residual, const Tensor& update, const Tensor& gamma,
                         Tensor& residual_out, const ExecutionView& exec);

// x[d, r] += bias[d] (contiguous BF16, bias [D], x ne[0]==D).
void add_bias(const Tensor& bias, Tensor& x, const ExecutionView& exec);

// out[i] = SiLU(gate[i]) * up[i] (clamped when clamp_limit > 0).
// out is contiguous BF16; gate and up are BF16 with matching shapes (arbitrary valid strides allowed).
void silu_mul(const Tensor& gate, const Tensor& up, Tensor& out, const ExecutionView& exec,
              float clamp_limit = 0.0F);

// Fused SwiGLU -> ActivationPacket producer for zero-BF16-roundtrip MLP down_proj.
// gate, up: BF16 [K, T] (contiguous or valid strided). Writes quantized payload directly into
// out_packet.opaque_storage according to plan; writes out_packet.bf16_view only if
// plan.requires_bf16 || opts.write_bf16 (or if plan uses BF16 encoding).
void silu_mul_to_packet(const Tensor& gate, const Tensor& up, const ActivationPacketPlan& plan,
                        ActivationPacket& out_packet, const ExecutionView& exec,
                        SiluMulPacketOptions opts = {});

// x[i] = x[i] * sigmoid(gate[i]) (contiguous BF16, non-overlapping).
void sigmoid_mul(const Tensor& gate, Tensor& x, const ExecutionView& exec);

// out[i] = GELU(x[i]) (contiguous BF16; out may exact-alias x for in-place execution).
void gelu(const Tensor& x, Tensor& out, GeluMode mode, const ExecutionView& exec);

// out[i] = max(0, x[i]) (contiguous BF16; out may exact-alias x for in-place execution).
void relu(const Tensor& x, Tensor& out, const ExecutionView& exec);

// out[i] = softcap * tanh(FP32(x[i]) / softcap) (contiguous BF16 or FP32; out may exact-alias x).
void logit_softcap(const Tensor& x, float softcap, Tensor& out, const ExecutionView& exec);

// Elementwise RNE cast across floating dtypes (FP32 <-> BF16 <-> FP16). Contiguous, non-overlapping.
void cast(const Tensor& src, Tensor& dst, const ExecutionView& exec);

// destination = BF16(sum_k contributions[k] [+ residual]) with FP32 accumulation and one final cast.
// contributions: 1..4 contiguous FP32 tensors of identical shape; residual: optional BF16 (may exact-alias
// destination); valid_columns: empty or Device I32 [P] with trailing tokens T = P * tokens_per_row.
void sum_contributions(std::span<const Tensor> contributions, const Tensor* residual,
                       Tensor& destination, const Tensor& valid_columns,
                       std::int32_t tokens_per_row, const ExecutionView& exec);

// Graph-safe pure-Device scalar and position integer utilities.
void set_i32_scalar(Tensor& destination, std::int32_t value, const ExecutionView& exec);
void assign_i32_scalar(const Tensor& source, Tensor& destination, const ExecutionView& exec);
void add_i32_scalars(const Tensor& lhs, const Tensor& rhs, Tensor& destination,
                     const ExecutionView& exec);
void increment_i32_scalar(Tensor& scalar, const ExecutionView& exec);
void increment_i64_scalar(Tensor& scalar, const ExecutionView& exec);
void fill_i32_positions(Tensor& positions, std::int32_t start, const ExecutionView& exec);
void offset_i32_positions(const Tensor& source, const Tensor& delta, Tensor& destination,
                          const ExecutionView& exec);

} // namespace ninfer::ops
