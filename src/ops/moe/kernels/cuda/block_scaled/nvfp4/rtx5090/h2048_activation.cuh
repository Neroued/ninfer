#pragma once
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
struct ExpertProduct {
    __device__ float operator()(float gate, float up) const {
        const float z = common::exp2_approx(-fabsf(gate) * common::kLog2E);
        return ((gate * (gate >= 0 ? 1.F : z)) * common::rcp_approx_ftz(1.F + z)) * up;
    }

    struct Quantizer {
        float divisor;

        __device__ std::uint8_t scale(float maximum) const {
            return common::nvfp4_activation_scale(maximum, divisor);
        }

        __device__ unsigned pair(float2 x, std::uint8_t scale) const {
            if (!scale) return 0;
            if (divisor >= 0x1p-100F && divisor <= 0x1p100F) {
                const float factor = divisor * common::rcp_approx_ftz(common::decode_e4m3(scale));
                return __nv_cvt_float2_to_fp4x2(make_float2(x.x * factor, x.y * factor), __NV_E2M1,
                                                cudaRoundNearest);
            }
            return common::quantize_nvfp4_activation_pair(x, divisor, scale);
        }
    };

    __device__ Quantizer quantizer(float divisor) const { return {divisor}; }
};
} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
