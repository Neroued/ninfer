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
    static_assert((ActivationGeometry::kInputRows % (Threads * 2)) == 0);
    constexpr int pairs_per_token  = ActivationGeometry::kInputRows / 2;
    constexpr int pairs_per_thread = pairs_per_token / Threads;
    constexpr int warps            = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token         = static_cast<int>(blockIdx.x);
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const auto* input_pairs = reinterpret_cast<const std::uint32_t*>(
        input + static_cast<std::int64_t>(token) * ActivationGeometry::kInputRows);
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(
        codes + static_cast<std::int64_t>(token) * ActivationGeometry::kInputRows);

    float2 values[pairs_per_thread];
    float maximum = 0.0F;
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair = tid + item * Threads;
        values[item]   = common::bf16x2_bits_to_float2(input_pairs[pair]);
        maximum        = fmaxf(maximum, fabsf(values[item].x));
        maximum        = fmaxf(maximum, fabsf(values[item].y));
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
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair      = tid + item * Threads;
        const float2 scaled = make_float2(values[item].x * inverse, values[item].y * inverse);
        output_pairs[pair]  = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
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
