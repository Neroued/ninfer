#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

inline constexpr std::int32_t kHcStreams = 4;

// ============================================================================
// Gated 4-Stream Residual / Hyper-Connections (HC)
//   Pure CPU-includable L1 contract (zero cuda_runtime.h, zero supports_*()).
//   Supports arbitrary H % 8 == 0, arbitrary bottleneck R > 0, arbitrary M >= 1.
//   Exact BF16 residual word boundary: all stream norms consume actual BF16 words
//   of residual/updated_residual with unit-offset gain (1 + FP32(norm_weight)).
// ============================================================================

// 1. Expand single stream [H, M] -> 4 identical streams [H, 4, M] + offset RMSNorm [H, 4, M].
void hc_expand_norm(const Tensor& embedding, const Tensor& norm_weight, float epsilon,
                    Tensor& residual, Tensor& normalized, const ExecutionView& exec);

// 2. Per-stream independent offset RMSNorm: residual [H, 4, M] -> normalized [H, 4, M].
void hc_grouped_rmsnorm(const Tensor& residual, const Tensor& norm_weight, float epsilon,
                        Tensor& normalized, const ExecutionView& exec);

// 3. Weighted residual add: updated_residual[d, s, m] = residual[d, s, m] + injection[s, m] * block_output[d, m].
//    injection: FP32 [4, M] (already activated in [0, 2]). updated_residual may exact-alias residual.
void hc_combine(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                Tensor& updated_residual, const ExecutionView& exec);

// 4. Stream mean: output[d, m] = BF16_RNE(0.25 * sum_{s=0..3} residual[d, s, m]).
//    output: BF16 [H, M] with nb[0] == 2 and nb[1] >= 2*H (16B-aligned).
void hc_stream_mean(const Tensor& residual, Tensor& output, const ExecutionView& exec);

// 5. Fused combine + per-stream offset RMSNorm (consuming BF16 updated_residual words).
void hc_combine_norm(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                     const Tensor& next_norm_weight, float epsilon, Tensor& updated_residual,
                     Tensor& normalized, const ExecutionView& exec);

// Unit-weight overload (injection == 1.0 for all streams).
void hc_combine_norm(const Tensor& residual, const Tensor& block_output,
                     const Tensor& next_norm_weight, float epsilon, Tensor& updated_residual,
                     Tensor& normalized, const ExecutionView& exec);

// 6. Gated 4-stream mix (and fused combine + norm + mix):
//    Let z = normalized viewed as [4*H, M].
//      u[r, m]            = SiLU(0.25 * (W_down @ z)[r, m])           r in [0, R)
//      g[d, s, m]         = sigmoid((W_up @ u)[d + H*s, m])           s in [0, 4)
//      x_out[d, m]        = BF16(0.25 * sum_{s=0..3} z[d, s, m] * g[d, s, m])
//      injection[s, m]    = 2.0 * sigmoid(0.25 * (W_inject @ z)[s, m]) (FP32 [4, M])
//    W_down: [R, 4*H], W_up: [4*H, R], W_inject: [4, 4*H] (any supported Weight QType).
struct HcMixWeights {
    Weight down{};
    Weight up{};
    Weight inject{};
};

// Terminal mix computes the same gated x_out. It has no injection projection
// or outgoing injection tensor. The fused form still consumes the previous
// injection (empty for unit weight) and preserves the BF16 residual boundary.
struct HcFinalMixWeights {
    Weight down{};
    Weight up{};
};

struct HcMixOptions {
    ActivationPolicy policy = ActivationPolicy::AllowA8;
    bool pdl_dependent      = false;
};

[[nodiscard]] std::size_t hc_mix_workspace_capacity_bytes(const HcMixWeights& weights,
                                                          std::int32_t hidden_size,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens,
                                                          HcMixOptions opts = {});

void hc_mix(const Tensor& normalized, const HcMixWeights& weights, WorkspaceArena& workspace,
            Tensor& x_out, Tensor& injection_out, const ExecutionView& exec,
            HcMixOptions opts = {});

[[nodiscard]] std::size_t hc_combine_mix_workspace_capacity_bytes(const HcMixWeights& weights,
                                                                  std::int32_t hidden_size,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens,
                                                                  HcMixOptions opts = {});

// Fused hc_combine + hc_grouped_rmsnorm + hc_mix (zero normalized/latent HBM writeback on SM12x).
// Pass empty `injection` Tensor for unit-weight broadcast-add (coefficient 1.0).
// updated_residual may exact-alias residual.
void hc_combine_mix(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                    const Tensor& next_norm_weight, float epsilon, const HcMixWeights& weights,
                    WorkspaceArena& workspace, Tensor& updated_residual, Tensor& x_out,
                    Tensor& next_injection_out, const ExecutionView& exec,
                    HcMixOptions opts = {});

[[nodiscard]] std::size_t hc_mix_workspace_capacity_bytes(const HcFinalMixWeights& weights,
                                                          std::int32_t hidden_size,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens,
                                                          HcMixOptions opts = {});

void hc_mix(const Tensor& normalized, const HcFinalMixWeights& weights, WorkspaceArena& workspace,
            Tensor& x_out, const ExecutionView& exec,
            HcMixOptions opts = {});

[[nodiscard]] std::size_t hc_combine_mix_workspace_capacity_bytes(const HcFinalMixWeights& weights,
                                                                  std::int32_t hidden_size,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens,
                                                                  HcMixOptions opts = {});

void hc_combine_mix(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                    const Tensor& next_norm_weight, float epsilon, const HcFinalMixWeights& weights,
                    WorkspaceArena& workspace, Tensor& updated_residual, Tensor& x_out,
                    const ExecutionView& exec,
                    HcMixOptions opts = {});

} // namespace ninfer::ops
