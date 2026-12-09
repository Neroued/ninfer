#pragma once

#include "ninfer/ops/attention/geometry.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDACC__)
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include <math_constants.h>
#endif

#include <cstdint>
#include <limits>

namespace ninfer::ops::sm12x_attn {

inline constexpr float kLog2E = 1.4426950408889634074F;
inline constexpr float kLn2   = 0.6931471805599453094F;
inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();

struct DeviceMathModifiers {
    float scale                      = 0.0F;
    float logit_softcap              = 0.0F;
    const void* sinks                = nullptr; // FP32 or BF16 [Hq]
    bool sinks_is_bf16               = false;
    const __nv_bfloat16* output_gate = nullptr; // BF16 matching out layout
    float* lse_out                   = nullptr; // FP32 [Hq, W, B] or [Hq, N]
    std::uint32_t sliding_window     = 0;
    bool hadamard_k                  = false;
    bool hadamard_v                  = false;
};

inline DeviceMathModifiers make_device_modifiers(const AttentionMathOptions& opts,
                                                 float resolved_scale) noexcept {
    return DeviceMathModifiers{
        .scale          = resolved_scale,
        .logit_softcap  = opts.logit_softcap,
        .sinks          = opts.sinks != nullptr ? opts.sinks->data : nullptr,
        .sinks_is_bf16  = opts.sinks != nullptr && opts.sinks->dtype == DType::BF16,
        .output_gate    = opts.output_gate != nullptr
                              ? static_cast<const __nv_bfloat16*>(opts.output_gate->data)
                              : nullptr,
        .lse_out        = opts.lse_out != nullptr ? static_cast<float*>(opts.lse_out->data) : nullptr,
        .sliding_window = opts.sliding_window,
        .hadamard_k     = opts.hadamard_k,
        .hadamard_v     = opts.hadamard_v,
    };
}

#if defined(__CUDACC__)
struct OnlineSoftmaxRow {
    float maximum;
    float sum;
    float scaled_maximum;

    __device__ __forceinline__ OnlineSoftmaxRow()
        : maximum(kNegInf), sum(0.0F), scaled_maximum(0.0F) {}

    template <bool MayBeEmpty = true>
    __device__ __forceinline__ float update(float tile_maximum, float scale_log2) {
        const float previous = maximum;
        maximum              = fmaxf(maximum, tile_maximum);
        scaled_maximum       = maximum * scale_log2;
        if constexpr (MayBeEmpty) {
            if (maximum == kNegInf) { scaled_maximum = 0.0F; }
        }
        return common::exp2_approx(__fmaf_rn(previous, scale_log2, -scaled_maximum));
    }

    __device__ __forceinline__ void accumulate(float alpha, float tile_sum) {
        sum = __fmaf_rn(sum, alpha, tile_sum);
    }

    __device__ __forceinline__ float probability(float score, float scale_log2) const {
        return common::exp2_approx(__fmaf_rn(score, scale_log2, -scaled_maximum));
    }

    __device__ __forceinline__ void finish() { sum = common::warp_sum<4>(sum, 0xffffffffU); }
};

__device__ __forceinline__ float softmax_log2_weight(float m_log2, float sum, float combined_log2) {
    return (sum > 0.0F && isfinite(m_log2)) ? common::exp2_approx(m_log2 - combined_log2) : 0.0F;
}

__device__ __forceinline__ float natural_lse_from_log2(float m_log2, float sum) {
    return (sum > 0.0F && isfinite(m_log2)) ? (m_log2 * kLn2 + __logf(sum)) : kNegInf;
}

__device__ __forceinline__ float load_sink_logit(const DeviceMathModifiers& mod, int q_head) {
    if (mod.sinks == nullptr) { return kNegInf; }
    if (mod.sinks_is_bf16) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(mod.sinks)[q_head]);
    }
    return static_cast<const float*>(mod.sinks)[q_head];
}

__device__ __forceinline__ float apply_softcap_if(float score, float softcap) {
    if (softcap > 0.0F) { return softcap * tanhf(score / softcap); }
    return score;
}

__device__ __forceinline__ int4 bf16x8_to_f16x8(int4 raw) {
    return common::bf16x8_bits_to_f16x8_bits(raw);
}

__device__ __forceinline__ float natural_lse(float m, float l) {
    return (l > 0.0F && isfinite(m)) ? (m + logf(l)) : kNegInf;
}
#endif // __CUDACC__

} // namespace ninfer::ops::sm12x_attn
