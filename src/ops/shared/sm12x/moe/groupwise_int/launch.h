#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/types.h"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/moe/core/grouping.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

struct IntMoeScratch {
    GroupedRoutingBuffers grp{};
    float* mid_fp32          = nullptr; // [A, I] (Small-M direct decode)
    __nv_bfloat16* mid_bf16  = nullptr; // [A, I] (Grouped BF16 MMA)
    float* contributions     = nullptr; // [A, H]
    float* routed_sum        = nullptr; // [T, H]
    __nv_bfloat16* packed_contrib = nullptr; // [A, H] contiguous packed BF16 contributions
};

void launch_int_direct_decode(const __nv_bfloat16* x, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                              const std::int32_t* route_ids, const float* route_weights,
                              DeviceSubset subset, DeviceValidity validity,
                              MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                              const float* shared_coeff, const void* residual, void* out,
                              DType out_dtype, MoeEpilogue epilogue, float* mid_fp32,
                              cudaStream_t stream, const SharedExpertWeights* fused_q8_shared = nullptr,
                              bool wait_route_pdl = false);

void launch_int_grouped_mma(const __nv_bfloat16* x, std::int32_t tokens, const RoutedMoeSpec& spec,
                            const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                            const float* route_weights, DeviceSubset subset,
                            DeviceValidity validity, MoeHitCounter hit_counter,
                            const __nv_bfloat16* shared_out, const float* shared_coeff,
                            const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                            const IntMoeScratch& scratch, int sm_count, int grouped_waves_per_sm,
                            bool compact_sm_schedule, int tile_n, bool use_atomic,
                            int dev, cudaStream_t stream);

void launch_int_shared_expert(const __nv_bfloat16* x, std::int32_t tokens, const MoeFfnSpec& spec,
                              const SharedExpertWeights& weights, DeviceValidity validity,
                              float* mid_fp32, __nv_bfloat16* mid_bf16, __nv_bfloat16* out_bf16,
                              int small_t_limit, cudaStream_t stream);

void launch_int_shared_decode_internal(const __nv_bfloat16* x, std::int32_t tokens,
                                       const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                       DeviceValidity validity, float* mid_fp32,
                                       __nv_bfloat16* out_bf16, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
