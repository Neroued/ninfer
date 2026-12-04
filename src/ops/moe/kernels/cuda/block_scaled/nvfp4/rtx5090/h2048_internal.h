#pragma once

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_i512_e256_k8.h"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

void launch_shared_gate(const Tensor&, const ScaledSwiGLUTerm&, const Storage&, CudaExecutionView);
void launch_shared_down(const Tensor&, const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&,
                        const Storage&, TokenValidity, CudaExecutionView);

void launch_decode_down(const ExpertMatrixDeviceView&, const ExpertRoutes&, ExpertSubset,
                        const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&, const Storage&,
                        TokenValidity, CudaExecutionView);

void launch_small(const Tensor&, const CudaSwiGLUExperts&, const ExpertRoutes&, ExpertSubset,
                  const ScaledSwiGLUTerm*, MoeEpilogue, Tensor&, const Storage&, TokenValidity,
                  CudaExecutionView, bool shared_prepared);

bool supports_h2048(const ExpertBankDeviceView& bank);
void contract_h2048(bool gate, int columns, const ExpertMatrixDeviceView& bank, float input_divisor,
                    float product_divisor, const grouped::Storage& storage,
                    const float* coefficients, int jobs, int tokens, CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
