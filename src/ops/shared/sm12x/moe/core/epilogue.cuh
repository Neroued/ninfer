#pragma once

#include "ninfer/ops/moe/types.h"
#include "ops/shared/sm12x/moe/core/expert_access.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

void launch_zero_fp32_buffer(float* ptr, std::size_t count, cudaStream_t stream);

// Deterministic combine of per-assignment FP32 contributions [H, K * T] (indexed by t * K + j)
// + optional shared_out [H, T] BF16 (scaled by optional shared_coeff [T])
// + optional residual -> BF16 or FP32 out [H, T].
void launch_combine_contributions(const float* contributions, const std::int32_t* route_ids,
                                  const float* route_weights, DeviceSubset subset,
                                  const __nv_bfloat16* shared_out, const float* shared_coeff,
                                  const void* residual, void* out, DType out_dtype,
                                  MoeEpilogue epilogue, DeviceValidity validity,
                                  std::int32_t hidden, std::int32_t tokens, std::int32_t top_k,
                                  cudaStream_t stream);

// Finalize atomic FP32 routed_sum [H, T] + optional shared_out + residual -> BF16 or FP32 out [H, T].
void launch_combine_packed_bf16_contributions(const __nv_bfloat16* packed_contrib,
                                              const std::int32_t* assign_to_packed,
                                              const float* route_weights,
                                              const __nv_bfloat16* shared_out,
                                              const float* shared_coeff, const void* residual,
                                              void* out, DType out_dtype, MoeEpilogue epilogue,
                                              DeviceValidity validity, std::int32_t hidden,
                                              std::int32_t tokens, std::int32_t top_k,
                                              cudaStream_t stream);

void launch_finalize_routed_sum(const float* routed_sum, const __nv_bfloat16* shared_out,
                                const float* shared_coeff, const void* residual, void* out,
                                DType out_dtype, MoeEpilogue epilogue, DeviceValidity validity,
                                std::int32_t hidden, std::int32_t tokens, cudaStream_t stream);

// Fast path when routed contribution is empty (ExpertSubsetKind::None).
void launch_epilogue_only(const __nv_bfloat16* shared_out, const float* shared_coeff,
                          const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                          DeviceValidity validity, std::int32_t hidden, std::int32_t tokens,
                          cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
