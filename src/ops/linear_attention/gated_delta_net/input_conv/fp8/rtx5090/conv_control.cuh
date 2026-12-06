#pragma once

#include "ops/linear/kernels/fp8/fp8_a16_simt.cuh"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
struct Control {
    const __nv_bfloat16* weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

// Each warp projects two FP8 rows. The first 64 warps also own one BF16 control
// row. Those dot products use the same register loads of x as the FP8 projection.
template <bool Controls, int T, class Output>
__device__ __forceinline__ void project(Fp8A16Operands a, Control c, Output output) {
    const int lane = threadIdx.x % 32;
    const int warp = blockIdx.x * 8 + threadIdx.x / 32;
    float accum[2][T]{}, ctrl[T]{};
#pragma unroll
    for (int phase = 0; phase < kInputRows / (32 * 16); ++phase) {
        const int k = (phase * 32 + lane) * 16;
        Fp8CodePack<16> weights[2];
#pragma unroll
        for (int r = 0; r < 2; ++r)
            weights[r] = load_fp8_codes<Fp8CodeCache::Default, 16>(a.codes +
                                                                   (2 * warp + r) * kInputRows + k);
        Fp8ActivationPack<16> cw;
        if constexpr (Controls)
            cw = load_fp8_activation_pack<16>(c.weights + warp * kInputRows + k);
        Fp8ActivationPack<16> act[T];
#pragma unroll
        for (int t = 0; t < T; ++t) act[t] = load_fp8_activation_pack<16>(a.x + t * kInputRows + k);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 w[2];
#pragma unroll
            for (int r = 0; r < 2; ++r)
                w[r] = decode_fp8_e4m3x2(
                    static_cast<unsigned short>(weights[r].words[i / 2] >> (16 * (i % 2))));
            float2 control_weight;
            if constexpr (Controls) control_weight = common::bf16x2_bits_to_float2(cw.words[i]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float2 x = common::bf16x2_bits_to_float2(act[t].words[i]);
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    accum[r][t] = fmaf(x.y, w[r].y, fmaf(x.x, w[r].x, accum[r][t]));
                if constexpr (Controls)
                    ctrl[t] = fmaf(x.y, control_weight.y, fmaf(x.x, control_weight.x, ctrl[t]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row     = 2 * warp + r;
        const float scale = __bfloat162float(a.scales[row]);
#pragma unroll
        for (int t = 0; t < T; ++t) accum[r][t] = common::warp_reduce_sum(accum[r][t]) * scale;
        if (!lane) output.store_row(row, accum[r]);
    }
    if constexpr (Controls) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float value = common::warp_reduce_sum(ctrl[t]);
            if (!lane) {
                if (warp < 32)
                    c.g[t * 32 + warp] =
                        -expf(c.a_log[warp]) * common::softplus(value + c.dt_bias[warp]);
                else
                    c.beta[t * 32 + warp - 32] = common::sigmoid(value);
            }
        }
    }
}

template <int T, class Output>
__global__ void conv_control_kernel(Fp8A16Operands a, Control c, Output output) {
    if (c.weights && blockIdx.x < 8)
        project<true, T>(a, c, output);
    else
        project<false, T>(a, c, output);
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
