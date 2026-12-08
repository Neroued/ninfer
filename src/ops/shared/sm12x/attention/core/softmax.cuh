#pragma once

#include "ninfer/ops/attention/geometry.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDACC__)
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include <math_constants.h>
#endif

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

struct DeviceMathModifiers {
    float scale                       = 0.0F;
    float logit_softcap               = 0.0F;
    const void* sinks                 = nullptr; // FP32 or BF16 [Hq]
    bool sinks_is_bf16                = false;
    const __nv_bfloat16* output_gate  = nullptr; // BF16 matching out layout
    float* lse_out                    = nullptr; // FP32 [Hq, W, B] or [Hq, N]
    std::uint32_t sliding_window      = 0;
    bool hadamard_k                   = false;
    bool hadamard_v                   = false;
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
__device__ __forceinline__ float load_sink_logit(const DeviceMathModifiers& mod, int q_head) {
    if (mod.sinks == nullptr) { return -CUDART_INF_F; }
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
    const float2 a = common::bf16x2_bits_to_float2(static_cast<unsigned>(raw.x));
    const float2 b = common::bf16x2_bits_to_float2(static_cast<unsigned>(raw.y));
    const float2 c = common::bf16x2_bits_to_float2(static_cast<unsigned>(raw.z));
    const float2 d = common::bf16x2_bits_to_float2(static_cast<unsigned>(raw.w));
    return make_int4(static_cast<int>(common::pack_f16x2(a.x, a.y)),
                     static_cast<int>(common::pack_f16x2(b.x, b.y)),
                     static_cast<int>(common::pack_f16x2(c.x, c.y)),
                     static_cast<int>(common::pack_f16x2(d.x, d.y)));
}

__device__ __forceinline__ float natural_lse(float m, float l) {
    return (l > 0.0F && isfinite(m)) ? (m + logf(l)) : -CUDART_INF_F;
}
#endif // __CUDACC__

} // namespace ninfer::ops::sm12x_attn
