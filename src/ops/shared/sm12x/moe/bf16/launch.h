#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/types.h"
#include "ops/shared/sm12x/moe/core/expert_access.cuh"
#include "ops/shared/sm12x/moe/core/grouping.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

struct Bf16MoeScratch {
    __nv_bfloat16* mid_bf16   = nullptr; // [A * I]
    float* contributions      = nullptr; // [A * H] (deterministic small/medium T)
    float* routed_sum         = nullptr; // [T * H] (atomic large T)
    GroupedRoutingBuffers grp{};
};

void launch_bf16_routed_moe(const __nv_bfloat16* x, std::int32_t tokens,
                            const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                            const std::int32_t* route_ids, const float* route_weights,
                            DeviceSubset subset, DeviceValidity validity,
                            MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                            const float* shared_coeff, const void* residual, void* out,
                            DType out_dtype, MoeEpilogue epilogue, const Bf16MoeScratch& scratch,
                            int sm_count, int small_t_limit, int atomic_t_thresh,
                            int grouped_tile_n, cudaStream_t stream);

void launch_bf16_shared_expert(const __nv_bfloat16* x, std::int32_t tokens,
                               const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                               DeviceValidity validity, __nv_bfloat16* mid_bf16,
                               __nv_bfloat16* out_bf16, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
