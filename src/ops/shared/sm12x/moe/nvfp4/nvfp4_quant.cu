#include "shared/sm12x/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

__global__ void nvfp4_quantize_input_kernel(const __nv_bfloat16* __restrict__ x,
                                            std::int32_t tokens, std::int32_t hidden,
                                            float explicit_divisor, ExpertActivationCalibration cal,
                                            DeviceValidity validity,
                                            std::uint8_t* __restrict__ out_codes,
                                            std::uint8_t* __restrict__ out_scales,
                                            std::int32_t scale_stride,
                                            float* __restrict__ zero_routed_sum) {
    const float input_divisor = resolve_gate_up_input_divisor(explicit_divisor, cal);
    const std::int64_t tid    = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    if (zero_routed_sum) {
        const std::int64_t total_f32 = static_cast<std::int64_t>(tokens) * hidden;
        const std::int64_t total_v4  = total_f32 >> 2;
        auto* dst4                   = reinterpret_cast<float4*>(zero_routed_sum);
        for (std::int64_t i = tid; i < total_v4; i += stride) {
            dst4[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
    }

    const std::int32_t groups_per_tok = hidden >> 4;
    const std::int64_t total_groups   = static_cast<std::int64_t>(tokens) * groups_per_tok;
    for (std::int64_t idx = tid; idx < total_groups; idx += stride) {
        const auto t = static_cast<std::int32_t>(idx / groups_per_tok);
        const auto g = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * groups_per_tok);
        auto* code_dst  = out_codes + static_cast<std::int64_t>(t) * (hidden >> 1) + (g << 3);
        auto* scale_row = out_scales + static_cast<std::int64_t>(t) * scale_stride;

        if (validity.is_valid(t, tokens)) {
            const auto q = common::quantize_nvfp4_k16(
                x + static_cast<std::int64_t>(t) * hidden + (g << 4), input_divisor);
            *reinterpret_cast<uint2*>(code_dst) = make_uint2(q.codes_lo, q.codes_hi);
            scale_row[g]                        = q.scale;
        } else {
            *reinterpret_cast<uint2*>(code_dst) = make_uint2(0U, 0U);
            scale_row[g]                        = 0U;
        }
        if (g == groups_per_tok - 1) {
            for (std::int32_t p = groups_per_tok; p < scale_stride; ++p) { scale_row[p] = 0U; }
        }
    }
}

} // namespace

void launch_nvfp4_quantize_input(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t hidden,
                                 float input_divisor, ExpertActivationCalibration calibration,
                                 DeviceValidity validity, std::uint8_t* out_codes,
                                 std::uint8_t* out_scales, std::int32_t scale_stride,
                                 float* zero_routed_sum, cudaStream_t stream) {
    const std::int64_t groups = static_cast<std::int64_t>(tokens) * (hidden >> 4);
    const std::int64_t work   = zero_routed_sum
                                    ? std::max(groups, (static_cast<std::int64_t>(tokens) * hidden) >> 2)
                                    : groups;
    const int threads         = 256;
    const int blocks = static_cast<int>(std::min<std::int64_t>((work + threads - 1) / threads, 65535));
    nvfp4_quantize_input_kernel<<<std::max(blocks, 1), threads, 0, stream>>>(
        x, tokens, hidden, input_divisor, calibration, validity, out_codes, out_scales,
        scale_stride, zero_routed_sum);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
