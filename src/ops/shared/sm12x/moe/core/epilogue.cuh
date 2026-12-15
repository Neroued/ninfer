#include "cuda_bridge.h"
#pragma once

#include "ninfer/ops/moe/types.h"
#include "shared/sm12x/moe/core/expert_access.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

#if defined(__CUDACC__)

__device__ __forceinline__ void red_global_add_f32(float* ptr, float val) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" : : "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void red_global_add_v4(float* ptr, float v0, float v1, float v2,
                                                  float v3) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v0), "f"(v1), "f"(v2), "f"(v3)
                 : "memory");
}

__device__ __forceinline__ void load_f32x16(const float* src, float (&xv)[16]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(src + i * 4);
        xv[i * 4 + 0]  = v.x;
        xv[i * 4 + 1]  = v.y;
        xv[i * 4 + 2]  = v.z;
        xv[i * 4 + 3]  = v.w;
    }
}

// Identity epilogue for masked tokens. Avoid floating point conversion of the
// residual (including signed zero and NaN payloads), and leave in-place sums alone.
__device__ __forceinline__ void store_inactive(std::int64_t idx, const void* residual, void* out,
                                               DType dtype, MoeEpilogue epilogue) {
    const bool add = epilogue == MoeEpilogue::AddResidual;
    if (add && (!residual || residual == out)) { return; }
    if (dtype == DType::BF16) {
        static_cast<__nv_bfloat16*>(out)[idx] =
            add ? static_cast<const __nv_bfloat16*>(residual)[idx] : __float2bfloat16_rn(0.0F);
    } else {
        static_cast<float*>(out)[idx] = add ? static_cast<const float*>(residual)[idx] : 0.0F;
    }
}

template <int Rows>
__device__ __forceinline__ void store_inactive_tile(std::int32_t t, std::int32_t hidden,
                                                    const void* residual, void* out,
                                                    DType dtype, MoeEpilogue epilogue) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x) * Rows + threadIdx.x;
    if (threadIdx.x < Rows && h < hidden) {
        store_inactive(static_cast<std::int64_t>(t) * hidden + h, residual, out, dtype, epilogue);
    }
}

__device__ __forceinline__ void store_epilogue_elem(std::int64_t idx, float val,
                                                    const __nv_bfloat16* shared_out,
                                                    const float* shared_coeff, std::int32_t t,
                                                    const void* residual, void* out,
                                                    DType out_dtype, MoeEpilogue epilogue) {
    if (shared_out) {
        const float sh = __bfloat162float(shared_out[idx]);
        val += shared_coeff ? (sh * shared_coeff[t]) : sh;
    }
    if (epilogue == MoeEpilogue::AddResidual) {
        const void* rptr = residual ? residual : out;
        if (out_dtype == DType::BF16) {
            val += __bfloat162float(static_cast<const __nv_bfloat16*>(rptr)[idx]);
        } else {
            val += static_cast<const float*>(rptr)[idx];
        }
    }
    if (out_dtype == DType::BF16) {
        static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(val);
    } else {
        static_cast<float*>(out)[idx] = val;
    }
}

#endif // defined(__CUDACC__)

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
