#include "ninfer/ops/conv1d.h"

#include "common/base/operands.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {
namespace {

template <typename T>
__device__ __forceinline__ float load_f32(const T* p) {
    return *p;
}

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

template <typename T>
__device__ __forceinline__ void store_f32(T* p, float v) {
    *p = v;
}

template <>
__device__ __forceinline__ void store_f32<__nv_bfloat16>(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16_rn(v);
}

// Warp-per-output-element dense 1D convolution:
//   input:  [C_in, T_in]
//   weight: [K, C_in, C_out]
//   bias:   nullptr or [C_out]
//   out:    [C_out, T_out]
// 4 warps (128 threads) per block handle 4 output channels at one output timestep t_out.
template <typename T>
__global__ void conv1d_warp_kernel(const T* __restrict__ input, const T* __restrict__ weight,
                                   const T* __restrict__ bias, T* __restrict__ out,
                                   std::int32_t c_in, std::int32_t t_in, std::int32_t k_size,
                                   std::int32_t c_out, std::int32_t t_out, std::int32_t stride,
                                   std::int32_t pad_left, std::int32_t dilation) {
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t oc   = static_cast<std::int32_t>(blockIdx.y) * 4 + warp;
    if (t >= t_out || oc >= c_out) { return; }

    const std::int32_t t_base = t * stride - pad_left;
    const T* w_oc =
        weight + static_cast<std::int64_t>(oc) * static_cast<std::int64_t>(c_in) * k_size;

    float acc = 0.0F;
    for (std::int32_t k = 0; k < k_size; ++k) {
        const std::int32_t ti = t_base + k * dilation;
        if (ti < 0 || ti >= t_in) { continue; }
        const T* x_col = input + static_cast<std::int64_t>(ti) * c_in;
        for (std::int32_t ic = lane; ic < c_in; ic += 32) {
            const float xv = load_f32(x_col + ic);
            const float wv = load_f32(w_oc + static_cast<std::int64_t>(ic) * k_size + k);
            acc            = fmaf(xv, wv, acc);
        }
    }

    acc = common::warp_sum<32>(acc);
    if (lane == 0) {
        if (bias != nullptr) { acc += load_f32(bias + oc); }
        store_f32(out + static_cast<std::int64_t>(t) * c_out + oc, acc);
    }
}

} // namespace

void conv1d(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
            const Conv1dOptions& opts, const ExecutionView& exec) {
    common::validate_conv1d(input, weight, bias, out, opts, exec.device_id());
    const std::int32_t c_in  = input.ne[0];
    const std::int32_t t_in  = input.ne[1];
    const std::int32_t k     = weight.ne[0];
    const std::int32_t c_out = weight.ne[2];
    const std::int32_t t_out = out.ne[1];

    const dim3 grid(static_cast<unsigned>(t_out),
                    static_cast<unsigned>((c_out + 3) / 4), 1U);
    constexpr unsigned kThreads = 128U;
    cudaStream_t stream         = cuda_stream_of(exec);

    if (input.dtype == DType::BF16) {
        conv1d_warp_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            bias.data != nullptr ? static_cast<const __nv_bfloat16*>(bias.data) : nullptr,
            static_cast<__nv_bfloat16*>(out.data), c_in, t_in, k, c_out, t_out, opts.stride,
            opts.pad_left, opts.dilation);
    } else {
        conv1d_warp_kernel<float><<<grid, kThreads, 0, stream>>>(
            static_cast<const float*>(input.data), static_cast<const float*>(weight.data),
            bias.data != nullptr ? static_cast<const float*>(bias.data) : nullptr,
            static_cast<float*>(out.data), c_in, t_in, k, c_out, t_out, opts.stride,
            opts.pad_left, opts.dilation);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
