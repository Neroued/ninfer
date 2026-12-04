#include "ninfer/ops/rmsnorm.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>

namespace ninfer::ops {
namespace {
using namespace detail::rmsnorm;

template <Epilogue Gate, bool Rescale>
__device__ float gated_values(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                              const __nv_bfloat16* gate, float eps, float (&values)[4][4]) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::int64_t(blockIdx.x) * 4096;
    const auto gain = common::load_vec<uint2>(weight + lane * 4);
    const auto* w   = reinterpret_cast<const __nv_bfloat16*>(&gain);
    float maximum   = 0.F;
#pragma unroll
    for (int h = 0; h < 32 / warps; ++h) {
        const int feature = (h * warps + warp) * 128 + lane * 4;
        const auto xp     = common::load_vec<uint2>(x + base + feature);
        const auto zp     = common::load_vec<uint2>(gate + base + feature);
        const auto* xv    = reinterpret_cast<const __nv_bfloat16*>(&xp);
        const auto* zv    = reinterpret_cast<const __nv_bfloat16*>(&zp);
        float sum         = 0.F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __bfloat162float(xv[i]);
            sum           = fmaf(a, a, sum);
        }
        const float inverse = rsqrtf(common::warp_sum(sum) * (1.F / 128.F) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float input = __bfloat162float(xv[i]), z = __bfloat162float(zv[i]);
            const float weight_value = __bfloat162float(w[i]);
            float value;
            if constexpr (Rescale) {
                const float gated = apply_epilogue<Gate>(input, inverse, 1.F, z);
                value = static_cast<float>(static_cast<double>(gated) * weight_value * 0x1p64);
            } else {
                value = apply_epilogue<Gate>(input, inverse, weight_value, z);
            }
            values[h][i] = value;
            maximum      = fmaxf(maximum, fabsf(value));
        }
    }
    return maximum;
}

__device__ float token_max(float value, float* maxima) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = common::warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    return common::warp_max(lane < 8 ? maxima[lane] : 0.F);
}

template <Epilogue Gate>
__global__ void gated_fp8_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                 const __nv_bfloat16* gate, float eps, unsigned char* codes,
                                 float* scales) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::int64_t(blockIdx.x) * 4096;
    __shared__ float maxima[warps];
    float values[4][4];
    const float maximum =
        token_max(gated_values<Gate, false>(x, weight, gate, eps, values), maxima);
    float scale = maximum / 448.F;
    float inv   = scale > 0.F ? 1.F / scale : 0.F;
    if (isinf(inv)) {
        // Preserve significands when the token's FP32 scale is subnormal.
        // Round only the published scale before mapping to the E4M3 grid.
        __syncthreads();
        const float lifted =
            token_max(gated_values<Gate, true>(x, weight, gate, eps, values), maxima);
        scale = (lifted / 448.F) * 0x1p-64F;
        inv   = scale > 0.F ? 1.F / (scale * 0x1p64F) : 0.F;
    }
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (int h = 0; h < 32 / warps; ++h) {
        const auto* v     = values[h];
        const unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        const unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        common::store_vec(codes + base + (h * warps + warp) * 128 + lane * 4, lo | (hi << 16));
    }
}

template <Epilogue Gate>
void gated_fp8(const Tensor& x, const Tensor& weight, const Tensor& gate, float eps, Tensor& codes,
               Tensor& scales, CudaExecutionView e) {
    namespace operand        = common::operand;
    constexpr const char* op = "gated_rmsnorm_fp8";
    const int m              = x.ne[2];
    if (m <= 0 || !(eps > 0.F && std::isfinite(eps)))
        throw std::invalid_argument(
            "gated_rmsnorm_fp8: expected positive token count and finite positive epsilon");
    operand::tensor(x, DType::BF16, {128, 32, m}, 8, op, "x", e.device());
    operand::tensor(weight, DType::BF16, {128}, 8, op, "weight", e.device());
    operand::tensor(gate, DType::BF16, {128, 32, m}, 8, op, "gate", e.device());
    operand::tensor(codes, DType::U8, {4096, m}, 4, op, "codes", e.device());
    operand::tensor(scales, DType::FP32, {m}, 4, op, "scales", e.device());
    const auto cq = operand::range(codes, op), sq = operand::range(scales, op);
    operand::disjoint(cq, sq, op);
    for (const Tensor* in : {&x, &weight, &gate}) {
        const auto r = operand::range(*in, op);
        operand::disjoint(r, cq, op);
        operand::disjoint(r, sq, op);
    }
    gated_fp8_kernel<Gate><<<m, 256, 0, e.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(gate.data), eps, static_cast<unsigned char*>(codes.data),
        static_cast<float*>(scales.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void silu_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                        Tensor& codes, Tensor& scales, CudaExecutionView e) {
    gated_fp8<Epilogue::SiluGated>(x, weight, z, eps, codes, scales, e);
}

void sigmoid_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                           Tensor& codes, Tensor& scales, CudaExecutionView e) {
    gated_fp8<Epilogue::SigmoidGated>(x, weight, z, eps, codes, scales, e);
}
} // namespace ninfer::ops
