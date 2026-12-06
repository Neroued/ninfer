#include "core/weight.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"

#include "core/device.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/common/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <class ActivationGeometry, int Threads = 256>
__global__ __launch_bounds__(Threads,
                             2) void fp8_a8_quantize_kernel(const __nv_bfloat16* __restrict__ input,
                                                            std::uint8_t* __restrict__ codes,
                                                            float* __restrict__ scales) {
    static_assert((ActivationGeometry::kInputRows % (Threads * 4)) == 0);
    constexpr bool kVec8           = (ActivationGeometry::kInputRows % (Threads * 8)) == 0;
    constexpr int pairs_per_token  = ActivationGeometry::kInputRows / 2;
    constexpr int pairs_per_thread = pairs_per_token / Threads;
    constexpr int warps            = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const auto row    = static_cast<std::int64_t>(token) * ActivationGeometry::kInputRows;
    const auto* src   = input + row;
    auto* dst         = codes + row;

    float2 values[pairs_per_thread];
    float maximum = 0.0F;
    if constexpr (kVec8) {
        constexpr int chunks   = pairs_per_thread / 4;
        const auto* input_vecs = reinterpret_cast<const uint4*>(src);
#pragma unroll
        for (int item = 0; item < chunks; ++item) {
            const uint4 vec        = input_vecs[tid + item * Threads];
            const unsigned w[4]    = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 v         = common::bf16x2_bits_to_float2(w[p]);
                values[item * 4 + p]   = v;
                maximum                = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
        }
    } else {
        constexpr int chunks   = pairs_per_thread / 2;
        const auto* input_vecs = reinterpret_cast<const uint2*>(src);
#pragma unroll
        for (int item = 0; item < chunks; ++item) {
            const uint2 vec     = input_vecs[tid + item * Threads];
            const float2 v0     = common::bf16x2_bits_to_float2(vec.x);
            const float2 v1     = common::bf16x2_bits_to_float2(vec.y);
            values[item * 2]    = v0;
            values[item * 2 + 1] = v1;
            maximum             = fmaxf(maximum, fmaxf(fabsf(v0.x), fabsf(v0.y)));
            maximum             = fmaxf(maximum, fmaxf(fabsf(v1.x), fabsf(v1.y)));
        }
    }
    maximum     = common::warp_max(maximum);
    float scale = 0.0F;
    if constexpr (warps == 1) {
        scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    } else {
        if (lane == 0) { warp_maxima[warp] = maximum; }
        __syncthreads();
        if (warp == 0) {
            maximum = lane < warps ? warp_maxima[lane] : 0.0F;
            maximum = common::warp_max(maximum);
            if (lane == 0) { token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F; }
        }
        __syncthreads();
        scale = token_scale;
    }

    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    if constexpr (kVec8) {
        constexpr int chunks = pairs_per_thread / 4;
        auto* output_vecs    = reinterpret_cast<uint2*>(dst);
#pragma unroll
        for (int item = 0; item < chunks; ++item) {
            const std::uint32_t p0 = __nv_cvt_float2_to_fp8x2(
                make_float2(values[item * 4].x * inverse, values[item * 4].y * inverse),
                __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t p1 = __nv_cvt_float2_to_fp8x2(
                make_float2(values[item * 4 + 1].x * inverse, values[item * 4 + 1].y * inverse),
                __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t p2 = __nv_cvt_float2_to_fp8x2(
                make_float2(values[item * 4 + 2].x * inverse, values[item * 4 + 2].y * inverse),
                __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t p3 = __nv_cvt_float2_to_fp8x2(
                make_float2(values[item * 4 + 3].x * inverse, values[item * 4 + 3].y * inverse),
                __NV_SATFINITE, __NV_E4M3);
            output_vecs[tid + item * Threads] = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
        }
    } else {
        constexpr int chunks = pairs_per_thread / 2;
        auto* output_vecs    = reinterpret_cast<std::uint32_t*>(dst);
#pragma unroll
        for (int item = 0; item < chunks; ++item) {
            const std::uint32_t p0 = __nv_cvt_float2_to_fp8x2(
                make_float2(values[item * 2].x * inverse, values[item * 2].y * inverse),
                __NV_SATFINITE, __NV_E4M3);
            const std::uint32_t p1 = __nv_cvt_float2_to_fp8x2(
                make_float2(values[item * 2 + 1].x * inverse, values[item * 2 + 1].y * inverse),
                __NV_SATFINITE, __NV_E4M3);
            output_vecs[tid + item * Threads] = p0 | (p1 << 16);
        }
    }
    if (tid == 0) { scales[token] = scale; }
}

template <class ActivationGeometry, int Threads = 256>
void launch_quantize_exact(const Tensor& x, Fp8A8Workspace workspace, cudaStream_t stream) {
    fp8_a8_quantize_kernel<ActivationGeometry, Threads><<<x.ne[1], Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), workspace.codes, workspace.scales);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_fp8_a8_quantize(const Tensor& x, const Weight& weight, Fp8A8Workspace workspace,
                            cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr) {
        throw std::invalid_argument("fp8 A8 requires caller workspace");
    }
    switch (weight.k) {
    case Fp8Activation256Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation256Geometry, 32>(x, workspace, stream);
        return;
    case Fp8Activation512Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation512Geometry, 32>(x, workspace, stream);
        return;
    case Fp8Activation2048Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation2048Geometry, 256>(x, workspace, stream);
        return;
    case Fp8Activation4096Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation4096Geometry, 256>(x, workspace, stream);
        return;
    case Fp8Activation5120Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation5120Geometry, 256>(x, workspace, stream);
        return;
    case Fp8Activation6144Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation6144Geometry, 256>(x, workspace, stream);
        return;
    case Fp8Activation8192Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation8192Geometry, 256>(x, workspace, stream);
        return;
    case Fp8Activation17408Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation17408Geometry, 256>(x, workspace, stream);
        return;
    case Fp8Activation20480Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation20480Geometry, 256>(x, workspace, stream);
        return;
    default:
        throw std::invalid_argument("fp8 A8 quantize: unsupported K");
    }
}

} // namespace ninfer::ops::detail
