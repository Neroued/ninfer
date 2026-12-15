#pragma once

#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// === A. Separated Routed MoE Computation (GPU) ===
// Computes y[:, t] = sum_{j: selected(ids[j,t], t)} coeff[j, t] * F_{ids[j,t]}(x[:, t])
//                    [+ shared_term(x[:, t])] [+ residual[:, t]].
// Supports BF16/FP32 output, Write/AddResidual epilogue, ExpertSubset (All/None/MaskOnes/
// MaskZeros/BucketMask32), TokenValidity (valid_columns + active_limit/active_offset),
// MoeHitCounter, and CUDA Graph capture/replay.
[[nodiscard]] std::size_t
routed_moe_workspace_capacity_bytes(const RoutedMoeSpec& spec, const SharedExpertSpec& shared,
                                    ExpertSubsetKind subset, DType output_dtype,
                                    MoeEpilogue epilogue,
                                    std::int32_t min_tokens, std::int32_t max_tokens);

void routed_moe(const Tensor& x, const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                const ExpertRoutes& routes, ExpertSubset subset,
                const SharedExpertTerm& shared, MoeEpilogue epilogue, Tensor& out,
                WorkspaceArena& workspace, const ExecutionView& exec,
                const MoeExecOptions& opts = {});

// Consumes a pre-quantized ActivationPacket (e.g. from rmsnorm_to_packet) to eliminate redundant
// activation quantization/reads across Router, Shared, and Routed consumers.
void routed_moe(const ActivationPacket& x, const RoutedMoeSpec& spec,
                const MoeExpertsView& experts, const ExpertRoutes& routes,
                ExpertSubset subset, const SharedExpertTerm& shared,
                MoeEpilogue epilogue, Tensor& out,
                WorkspaceArena& workspace, const ExecutionView& exec,
                const MoeExecOptions& opts = {});

// Consumes an opaque MoeTokenPacket produced by route_and_pack_tokens (local or EP AllGathered).
void routed_moe(const MoeTokenPacket& packet, const RoutedMoeSpec& spec,
                const MoeExpertsView& experts, ExpertSubset subset,
                const SharedExpertTerm& shared, MoeEpilogue epilogue, Tensor& out,
                WorkspaceArena& workspace, const ExecutionView& exec,
                const MoeExecOptions& opts = {});

// === B. Host-Offload CPU Routed MoE Computation ===
// Evaluates selected experts synchronously on CPU using AVX2/AVX512/AVX512_BF16 (x86-64)
// or portable vectorized fallback (ARM64/other). Input x_cpu is contiguous BF16 [H, T];
// output out_fp32_cpu is overwritten with contiguous FP32 [H, T]. Zero hidden allocations.
[[nodiscard]] std::size_t
cpu_routed_moe_workspace_capacity_bytes(const RoutedMoeSpec& spec, ExpertSubsetKind subset,
                                        std::int32_t min_tokens, std::int32_t max_tokens);

void cpu_routed_moe(const Tensor& x_cpu, const RoutedMoeSpec& spec,
                    const CpuMoeExpertsView& experts, const ExpertRoutes& routes,
                    ExpertSubset subset, Tensor& out_fp32_cpu,
                    WorkspaceArena& workspace, const CpuExecutionView& exec = {});

// === C. Class I Single-GPU / ETP Fused MoE Fast Path ===
// Fuses routing + top-k + routed experts [+ optional shared expert] + epilogue into one
// target-optimized pipeline (shared input quantization, PDL overlap, single output write).
struct FusedMoeWeights {
    MoeRoutingInputs routing;
    MoeExpertsView routed;
    SharedExpertWeights shared{};
};

[[nodiscard]] std::size_t
fused_moe_workspace_capacity_bytes(const FusedMoeSpec& spec, ExpertSubsetKind subset,
                                   DType output_dtype, MoeEpilogue epilogue,
                                   std::int32_t min_tokens, std::int32_t max_tokens);

void fused_moe(const Tensor& x, const FusedMoeSpec& spec, const FusedMoeWeights& weights,
               ExpertSubset subset, MoeEpilogue epilogue, Tensor& out,
               WorkspaceArena& workspace, const ExecutionView& exec,
               const MoeExecOptions& opts = {});

} // namespace ninfer::ops
