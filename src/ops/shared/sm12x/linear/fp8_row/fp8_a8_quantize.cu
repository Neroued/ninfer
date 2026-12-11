#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::fp8_row {
namespace {

__device__ __forceinline__ float vec8_bf16_absmax(uint4 v) {
    const float2 a = common::bf16x2_bits_to_float2(v.x);
    const float2 b = common::bf16x2_bits_to_float2(v.y);
    const float2 c = common::bf16x2_bits_to_float2(v.z);
    const float2 d = common::bf16x2_bits_to_float2(v.w);
    return fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))),
                 fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
}

__device__ __forceinline__ uint2 vec8_bf16_to_fp8(uint4 v, float inverse) {
    const float2 a = common::bf16x2_bits_to_float2(v.x);
    const float2 b = common::bf16x2_bits_to_float2(v.y);
    const float2 c = common::bf16x2_bits_to_float2(v.z);
    const float2 d = common::bf16x2_bits_to_float2(v.w);
    const std::uint32_t q0 =
        __nv_cvt_float2_to_fp8x2(make_float2(a.x * inverse, a.y * inverse), __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t q1 =
        __nv_cvt_float2_to_fp8x2(make_float2(b.x * inverse, b.y * inverse), __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t q2 =
        __nv_cvt_float2_to_fp8x2(make_float2(c.x * inverse, c.y * inverse), __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t q3 =
        __nv_cvt_float2_to_fp8x2(make_float2(d.x * inverse, d.y * inverse), __NV_SATFINITE, __NV_E4M3);
    return make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
}

// Single-pass register-cached dynamic FP8 E4M3FN quantizer (zero 2nd global load, PDL trigger).
// Holds packed BF16 uint4s in registers (4 regs/chunk) while computing warp+block absmax.
template <int Threads, int MaxChunks>
__global__ __launch_bounds__(Threads, 4) void fp8_a8_quantize_regcache_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int vecs  = k >> 3; // 8 BF16 elements (16B) per uint4

    const auto* in_vec =
        reinterpret_cast<const uint4*>(input + static_cast<std::int64_t>(token) * k);
    auto* out_vec = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);

    uint4 cached[MaxChunks];
    float maximum = 0.0F;
#pragma unroll
    for (int c = 0; c < MaxChunks; ++c) {
        const int idx = tid + c * Threads;
        if (idx < vecs) {
            cached[c] = in_vec[idx];
            maximum   = fmaxf(maximum, vec8_bf16_absmax(cached[c]));
        }
    }

    maximum = common::warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = common::warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? fmaxf(maximum / 448.0F, 1.0e-30F) : 0.0F; }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
#pragma unroll
    for (int c = 0; c < MaxChunks; ++c) {
        const int idx = tid + c * Threads;
        if (idx < vecs) { out_vec[idx] = vec8_bf16_to_fp8(cached[c], inverse); }
    }
    if (tid == 0) {
        scales[token] = scale;
        pdl::trigger_dependents();
    }
}

// General two-pass streaming quantizer for very deep K (> 8192) with PDL trigger.
template <int Threads = 256>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_rt_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int vecs  = k >> 3;

    const auto* in_vec =
        reinterpret_cast<const uint4*>(input + static_cast<std::int64_t>(token) * k);
    auto* out_vec = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);

    float maximum = 0.0F;
    for (int idx = tid; idx < vecs; idx += Threads) {
        maximum = fmaxf(maximum, vec8_bf16_absmax(in_vec[idx]));
    }
    maximum = common::warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = common::warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? fmaxf(maximum / 448.0F, 1.0e-30F) : 0.0F; }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int idx = tid; idx < vecs; idx += Threads) {
        out_vec[idx] = vec8_bf16_to_fp8(in_vec[idx], inverse);
    }
    if (tid == 0) {
        scales[token] = scale;
        pdl::trigger_dependents();
    }
}

} // namespace

void launch_fp8_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                            Fp8A8Workspace workspace, cudaStream_t stream) {
    if (!x || !workspace.codes || !workspace.scales || tokens <= 0 || k <= 0 || (k % 32) != 0) {
        throw std::invalid_argument("FP8 A8 quantize: invalid operands or K % 32 != 0");
    }
    const unsigned grid = static_cast<unsigned>(tokens);
    if (k <= 2048) {
        fp8_a8_quantize_regcache_kernel<256, 1><<<grid, 256, 0, stream>>>(
            x, workspace.codes, workspace.scales, k);
    } else if (k <= 4096) {
        fp8_a8_quantize_regcache_kernel<256, 2><<<grid, 256, 0, stream>>>(
            x, workspace.codes, workspace.scales, k);
    } else if (k <= 8192) {
        fp8_a8_quantize_regcache_kernel<256, 4><<<grid, 256, 0, stream>>>(
            x, workspace.codes, workspace.scales, k);
    } else {
        fp8_a8_quantize_rt_kernel<256><<<grid, 256, 0, stream>>>(
            x, workspace.codes, workspace.scales, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::fp8_row
