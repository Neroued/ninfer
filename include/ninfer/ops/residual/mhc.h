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

// ============================================================================
// Manifold-Constrained Hyper-Connections (mHC)
//   Pure CPU-includable L1 contract (zero cuda_runtime.h, zero supports_*()).
//   Parameterized geometry: supports H % 16 == 0, S >= 2.
//   Tier-1 peak specializations cover BOTH (H=4096, S=4) [GLM-5.3-Flash]
//   AND (H=5120, S=4) [DeepSeek-V4.1-Flash] without power-of-two assumptions.
//
//   Mathematical contract (independently per column m in [0, M)):
//     r      = rsqrt(sum_{i,d} X[d,i,m]^2 / (S*H) + coeff_epsilon)
//     z[a]   = r * sum_{i,d} projection[a, i*H + d] * X[d,i,m]
//     p[i]   = sigmoid(scale[0] * z[i] + base[i]) + pre_epsilon
//     q[j]   = post_multiplier * sigmoid(scale[1] * z[S + j] + base[S + j])
//     A[i,j] = scale[2] * z[2*S + S*i + j] + base[2*S + S*i + j]
//     C      = softmax_row(A) + sinkhorn_epsilon
//     C[i,j] /= sum_i C[i,j] + sinkhorn_epsilon
//     repeat (sinkhorn_iters - 1) times: row-normalize then col-normalize (+ sinkhorn_epsilon)
//     v[d]   = sum_i p[i] * X[d,i,m]
//     block_input[d,m] = RN_BF16(gamma[d] * v[d] * rsqrt(sum_d v[d]^2 / H + branch_epsilon))
//
//   Post update:
//     updated_residual[d,j,m] = RN_BF16(sum_i C[i,j,m] * residual[d,i,m]
//                                     + q[j,m] * (block_output[d,m] + aux_block_output[d,m]))
//   Optional aux_block_output is contiguous 16-byte aligned BF16 [H, M]. Add in FP32
//   before applying q. A null pointer or empty tensor contributes zero.
// ============================================================================

struct MhcGeometry {
    std::int32_t hidden  = 4096; // H > 0 && H % 16 == 0 (4096 GLM-5.3-Flash, 5120 DSv4.1-Flash)
    std::int32_t streams = 4;    // S >= 2 (Tier-1: S = 4)

    [[nodiscard]] constexpr bool valid() const noexcept {
        return hidden > 0 && (hidden % 16) == 0 && streams >= 2;
    }
    [[nodiscard]] constexpr std::int32_t projection_rows() const noexcept {
        return streams * (streams + 2);
    }
    [[nodiscard]] constexpr std::int32_t residual_width() const noexcept {
        return streams * hidden;
    }

    friend constexpr bool operator==(MhcGeometry, MhcGeometry) noexcept = default;
};

struct MhcParams {
    float coeff_epsilon           = 1e-6F;
    float branch_epsilon          = 1e-5F;
    float pre_epsilon             = 1e-6F;
    float sinkhorn_epsilon        = 1e-6F;
    float post_multiplier         = 2.0F;
    std::int32_t sinkhorn_iters   = 20;
    bool round_pre_collapse_to_bf16 = false; // true => RN_BF16(sum_i pre[i]*X[i]) before branch RMSNorm (DeepSeek-V4.1)
};

struct MhcPreWeights {
    Weight projection{}; // BF16 Contiguous [S*(S+2), S*H], 16-byte aligned
    Tensor base{};       // BF16 or FP32 [S*(S+2)]
    Tensor scale{};      // BF16 or FP32 [3]
    Tensor gamma{};      // BF16 or FP32 [H], direct gain
};

struct MhcCoefficients {
    Tensor post{}; // FP32 [S, M]
    Tensor mix{};  // FP32 [S_new, S_old, M]: mix[j, i, m] = C[i, j, m]
    Tensor pre{};  // Optional FP32 [S, M]: newly computed p[i, m] for interleaved pre_mix pipelines (DeepSeek-V4.1)
};

struct MhcPreOutputs {
    // BF16 [H, M]. May be empty only when a packet plan permits omitting BF16.
    Tensor block_input{};
    MhcCoefficients coefficients{};
    // Supply both or neither. Caller owns packet_bytes of disjoint opaque storage.
    // Quantization consumes the RN_BF16 branch result, including for packet-only output.
    ActivationPacket* packet                = nullptr;
    const ActivationPacketPlan* packet_plan = nullptr;
};

struct MhcPostPreOptions {
    const Tensor* mean_tap         = nullptr;
    const Tensor* aux_block_output = nullptr;
    const Tensor* external_pre_mix = nullptr;
};

struct MhcPostMeanNormOptions {
    const Tensor* aux_block_output = nullptr;
    const Tensor* collapse_pre_mix = nullptr;
    bool round_collapse_to_bf16    = false;
    Tensor* collapsed_pre_norm_out = nullptr;
};

// Workspace high-water capacity over inclusive [min_tokens, max_tokens].
// sm_count == 0 automatically uses the active target's ChipHardwareProfile::sm_count.
// mhc_post requires zero scratch and has no capacity query.
[[nodiscard]] std::size_t mhc_pre_workspace_capacity_bytes(MhcGeometry geom,
                                                           std::int32_t min_tokens,
                                                           std::int32_t max_tokens,
                                                           std::int32_t sm_count = 0);

[[nodiscard]] std::size_t mhc_expand_pre_workspace_capacity_bytes(MhcGeometry geom,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens,
                                                                  std::int32_t sm_count = 0);

[[nodiscard]] std::size_t mhc_post_pre_workspace_capacity_bytes(MhcGeometry geom,
                                                                std::int32_t min_tokens,
                                                                std::int32_t max_tokens,
                                                                std::int32_t sm_count = 0);

[[nodiscard]] std::size_t mhc_post_mean_norm_workspace_capacity_bytes(MhcGeometry geom,
                                                                      std::int32_t min_tokens,
                                                                      std::int32_t max_tokens,
                                                                      std::int32_t sm_count = 0);

// 1. mhc_pre: compute next post/mix (and optional pre) coefficients and normalized block_input from residual [H, S, M].
//    Optional external_pre_mix (Device FP32 [S, M]): when non-null & non-empty, collapses residual using
//    *external_pre_mix instead of newly computed p and writes newly computed p into out.coefficients.pre (required).
void mhc_pre(const Tensor& residual, const MhcPreWeights& weights, const MhcParams& params,
             MhcPreOutputs& out, WorkspaceArena& workspace, const ExecutionView& exec,
             const Tensor* external_pre_mix = nullptr);

// 2. mhc_post: apply post+mix update into updated_residual [H, S, M] (zero scratch, supports exact in-place alias).
void mhc_post(const Tensor& residual, const Tensor& block_output, const MhcCoefficients& coeff,
              Tensor& updated_residual, const ExecutionView& exec,
              const Tensor* aux_block_output = nullptr);

// 3. mhc_expand_pre: copy BF16 embedding [H, M] bit-exactly to every stream of residual [H, S, M] and run mhc_pre.
//    Supports optional external_pre_mix (Device FP32 [S, M]) with the same interleaved pre_mix semantics as mhc_pre.
void mhc_expand_pre(const Tensor& embedding, const MhcPreWeights& weights, const MhcParams& params,
                    Tensor& residual, MhcPreOutputs& out, WorkspaceArena& workspace,
                    const ExecutionView& exec, const Tensor* external_pre_mix = nullptr);

// 4. mhc_post_pre: fused mhc_post + next mhc_pre preserving the BF16 updated_residual representation boundary.
//    updated_residual may exact-alias residual; next_out is disjoint from inputs and old coeff.
//    Optional mean_tap: BF16 [H, C, B] (C * B == M, contiguous features, positive naturally aligned non-overlapping
//    column/batch strides, 16-byte aligned base). Writes RN_BF16(sum_j FP32(updated_residual[d,j,m]) / S)
//    directly without final norm (used by DFlash2 / DSpark feature tap). nullptr or empty Tensor disables the tap.
//    Optional external_pre_mix: Device FP32 [S, M] for interleaved pre_mix collapse of updated_residual.
//    NOTE: Layers with intervening residual injection (e.g. Engram) must break fusion via mhc_post -> inject -> mhc_pre.
void mhc_post_pre(const Tensor& residual, const Tensor& block_output, const MhcCoefficients& coeff,
                  const MhcPreWeights& next_weights, const MhcParams& next_params,
                  Tensor& updated_residual, MhcPreOutputs& next_out, WorkspaceArena& workspace,
                  const ExecutionView& exec, const MhcPostPreOptions& options = {});

// 5. mhc_post_mean_norm: on-chip mhc_post BF16 boundary -> stream collapse -> final RMSNorm -> BF16 hidden [H, M].
//    - collapse_pre_mix == nullptr (or empty): equal-weight 1/S stream mean.
//    - collapse_pre_mix != nullptr (Device FP32 [S, M]): weighted collapse sum_j collapse_pre_mix[j, m] * updated[d, j, m]
//      (optionally rounded to BF16 before final RMSNorm when round_collapse_to_bf16 == true).
//    - collapsed_pre_norm_out: optional Device BF16 [H, M]; when non-null & non-empty, writes RN_BF16(collapsed)
//      before final RMSNorm (used by DSpark confidence_head).
void mhc_post_mean_norm(const Tensor& residual, const Tensor& block_output,
                        const MhcCoefficients& coeff, const Tensor& gamma_final,
                        float final_epsilon, Tensor& hidden, WorkspaceArena& workspace,
                        const ExecutionView& exec, const MhcPostMeanNormOptions& options = {});

} // namespace ninfer::ops
