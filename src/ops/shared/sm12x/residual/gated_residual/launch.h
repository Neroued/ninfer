#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "common/residual/operands.h"
#include "common/target_hardware.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace ninfer::ops::sm12x::residual::hc {

void launch_hc_expand_norm(const Tensor& embedding, const Tensor& norm_weight, float epsilon,
                           Tensor& residual, Tensor& normalized,
                           const common::ValidatedHcGeometry& v,
                           const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_hc_grouped_rmsnorm(const Tensor& residual, const Tensor& norm_weight, float epsilon,
                               Tensor& normalized, const common::ValidatedHcGeometry& v,
                               const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_hc_combine(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                       Tensor& updated_residual, const common::ValidatedHcGeometry& v,
                       const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_hc_stream_mean(const Tensor& residual, Tensor& output,
                           const common::ValidatedHcGeometry& v,
                           const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_hc_combine_norm(const Tensor& residual, const Tensor& block_output,
                            const Tensor* injection, const Tensor& next_norm_weight, float epsilon,
                            Tensor& updated_residual, Tensor& normalized,
                            const common::ValidatedHcGeometry& v,
                            const common::ChipHardwareProfile& hw, cudaStream_t stream);

[[nodiscard]] std::size_t hc_mix_workspace_bytes(const common::HcMixWeightView& weights,
                                                 std::int32_t hidden_size,
                                                 std::int32_t min_tokens, std::int32_t max_tokens,
                                                 HcMixOptions opts,
                                                 const common::ChipHardwareProfile& hw);

void launch_hc_mix(const Tensor& normalized, const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                   Tensor& x_out, float* injection_out, const common::ValidatedHcMixOperands& v,
                   HcMixOptions opts, const common::ChipHardwareProfile& hw,
                   const ExecutionView& exec);

[[nodiscard]] std::size_t hc_combine_mix_workspace_bytes(const common::HcMixWeightView& weights,
                                                         std::int32_t hidden_size,
                                                         std::int32_t min_tokens,
                                                         std::int32_t max_tokens, HcMixOptions opts,
                                                         const common::ChipHardwareProfile& hw);

void launch_hc_combine_mix(const Tensor& residual, const Tensor& block_output,
                           const Tensor& injection, const Tensor& next_norm_weight, float epsilon,
                           const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                           Tensor& updated_residual, Tensor& x_out, float* next_injection_out,
                           const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                           const common::ChipHardwareProfile& hw, const ExecutionView& exec);

// Internal FP8 & BF16 specialized engines (dispatched from hc_mix_generic.cu).
[[nodiscard]] bool is_fp8_fast_hc(const common::HcMixWeightView& w, std::int32_t H, std::int32_t R) noexcept;
[[nodiscard]] bool is_bf16_fast_hc(const common::HcMixWeightView& w, std::int32_t H, std::int32_t R) noexcept;

[[nodiscard]] std::size_t hc_fp8_workspace_bytes(bool combine, bool has_inject, std::int32_t H, std::int32_t R,
                                                 std::int32_t min_m, std::int32_t max_m,
                                                 HcMixOptions opts,
                                                 const common::ChipHardwareProfile& hw);

void launch_hc_fp8(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                   const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                   const common::HcMixWeightView& weights, WorkspaceArena& workspace, Tensor* updated_residual,
                   Tensor& x_out, float* next_injection_out,
                   const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                   const common::ChipHardwareProfile& hw, cudaStream_t stream);

[[nodiscard]] std::size_t hc_bf16_workspace_bytes(bool combine, bool has_inject, std::int32_t H, std::int32_t R,
                                                  std::int32_t min_m, std::int32_t max_m,
                                                  HcMixOptions opts,
                                                  const common::ChipHardwareProfile& hw);

void launch_hc_bf16(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                    const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                    const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                    Tensor* updated_residual, Tensor& x_out, float* next_injection_out,
                    const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                    const common::ChipHardwareProfile& hw, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::residual::hc
