#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

enum class NormGateKind : std::uint8_t {
    SiLU    = 0,
    Sigmoid = 1,
};

struct RmsNormOptions {
    float epsilon          = 1e-6F;
    bool unit_offset       = false;   // true: gain = (1 + weight[d]); false: gain = weight[d]
    bool write_bf16        = false;   // For *_to_packet: force writing bf16_view even when !plan.requires_bf16
    const Tensor* residual = nullptr; // Optional BF16 [same shape as x]: r = RN_BF16(x + residual)
    Tensor* residual_out   = nullptr; // Required when residual != nullptr (may exact-alias x or residual)
    Tensor* inv_rms_out    = nullptr; // Optional FP32 [ne[1], ne[2], ne[3]] output of 1 / rms(r)
};

struct LayerNormOptions {
    float epsilon                = 1e-5F;
    const Tensor* residual       = nullptr; // Optional BF16 [D, M]
    const Tensor* residual_gamma = nullptr; // Optional BF16/FP32 [D]: r = RN_BF16(residual + RN_BF16(x * gamma))
    Tensor* residual_out         = nullptr; // Required when residual != nullptr (may exact-alias residual)
};

// Standard RMSNorm [+ optional residual_add fusion + optional inv_rms_out].
// x, out: contiguous BF16 with matching shapes; weight: contiguous BF16 or FP32 [ne[0]].
void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, const ExecutionView& exec,
             RmsNormOptions opts = {});

// Fused RMSNorm [+ residual_add] -> ActivationPacket producer (zero-BF16-roundtrip when
// !plan.requires_bf16 && !opts.write_bf16). x: contiguous BF16 [K, T]; weight: BF16 or FP32 [K].
void rmsnorm_to_packet(const Tensor& x, const Tensor& weight, const ActivationPacketPlan& plan,
                       ActivationPacket& out_packet, const ExecutionView& exec,
                       RmsNormOptions opts = {});

// Gated RMSNorm: out = rmsnorm(x, weight) * gate_fn(gate) (SiLU or Sigmoid).
void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& gate, Tensor& out,
                   NormGateKind gate_kind, const ExecutionView& exec, RmsNormOptions opts = {});

// Fused Gated RMSNorm -> ActivationPacket producer (zero-BF16-roundtrip).
void gated_rmsnorm_to_packet(const Tensor& x, const Tensor& weight, const Tensor& gate,
                             NormGateKind gate_kind, const ActivationPacketPlan& plan,
                             ActivationPacket& out_packet, const ExecutionView& exec,
                             RmsNormOptions opts = {});

// LayerNorm [+ optional scaled_residual_add fusion].
// x, out: contiguous BF16; weight: BF16 or FP32 [ne[0]]; bias: optional BF16 or FP32 [ne[0]].
void layer_norm(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& out,
                const ExecutionView& exec, LayerNormOptions opts = {});

// L2 normalization along ne[0]: out[d, r] = x[d, r] / sqrt(sum_j x[j, r]^2 + epsilon).
void l2norm(const Tensor& x, float epsilon, Tensor& out, const ExecutionView& exec);

// Structural multi-tensor fusions (fully dimension-generalized, zero hardcoded sizes):

// Pack and normalize speculative tail tokens i = 1..g (skipping anchor column 0):
//   output[d, g * b + (i - 1)] = rmsnorm(input[:, i, b], weight)[d]
// input: BF16 [D, W, B] (W >= 2), weight: BF16 or FP32 [D], output: BF16 [D, g * B] (1 <= g < W).
void rmsnorm_pack_tail(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output,
                       const ExecutionView& exec, bool unit_offset = false);

// Independently normalize embedding & hidden and concatenate along ne[0]:
//   out[0:D, m]   = enabled[m] ? rmsnorm(embedding[:, m], embedding_weight) : 0
//   out[D:2D, m]  = rmsnorm(hidden[:, m], hidden_weight)
// embedding, hidden: BF16 [D, M]; weights: BF16 or FP32 [D]; enabled: Device I32 [M]; out: BF16 [2D, M].
void paired_rmsnorm_concat(const Tensor& embedding, const Tensor& hidden,
                           const Tensor& embedding_weight, const Tensor& hidden_weight,
                           const Tensor& embedding_enabled, float epsilon, Tensor& out,
                           const ExecutionView& exec, bool unit_offset = false);

// Gather from a replicated contiguous BF16 [D, V] table and apply the paired
// normalization above without materializing [D, M]. ids and positions are I32 [M].
// A zero position or an ID outside [0, V) zeros only the embedding half.
void embedding_paired_rmsnorm_concat(const Tensor& ids, const Weight& token_embedding,
                                     const Tensor& hidden, const Tensor& embedding_weight,
                                     const Tensor& hidden_weight, const Tensor& positions,
                                     float epsilon, Tensor& out, const ExecutionView& exec,
                                     bool unit_offset = false);

// RMSNorm directly over rank-major all-gather layout without intermediate concat:
//   x[r * D_local + d, m] = gathered[d, m, r]
// gathered: BF16 [D_local, M, R]; gamma: BF16 or FP32 [D_local * R]; out: BF16 [D_local * R, M].
void rmsnorm_gathered_features(const Tensor& gathered, const Tensor& gamma, float epsilon,
                               Tensor& out, const ExecutionView& exec);

// Mix K taps with scalar weights alphas[k] in FP32, then apply RMSNorm:
//   mixed[d, m] = sum_k FP32(alphas[k]) * FP32(inputs[d, k, m])
//   out[d, m]   = rmsnorm(mixed[:, m], weight)[d]
// inputs: BF16 [D, K, M]; alphas: BF16 or FP32 [K]; weight: BF16 or FP32 [D]; out: BF16 [D, M].
void weighted_sum_rmsnorm(const Tensor& inputs, const Tensor& alphas, const Tensor& weight,
                          float epsilon, Tensor& out, const ExecutionView& exec);

} // namespace ninfer::ops
