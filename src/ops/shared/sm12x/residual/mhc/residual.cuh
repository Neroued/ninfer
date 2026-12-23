#pragma once
#include "launch.h"
#include <cuda_bf16.h>
#include "shared/cuda/primitives/convert.cuh"

namespace ninfer::ops::sm12x::residual::mhc {
// A zero batch stride denotes a packed sequence of columns.
__device__ __forceinline__ std::int64_t tap_offset(const Operands& o, std::int64_t m) {
    if (!o.tap_batch_stride) return m * o.tap_column_stride;
    const int batch = int(m) / o.tap_columns;
    return (int(m) - batch * o.tap_columns) * o.tap_column_stride + batch * o.tap_batch_stride;
}

// The input words are exactly those published to updated_residual and consumed by next-pre.
template <int Values>
__device__ __forceinline__ void store_mean_tap(Operands o, std::int64_t m, int d,
                                               const common::Bf16Vector<Values> (&values)[4]) {
    auto* destination = static_cast<__nv_bfloat16*>(o.mean_tap) + tap_offset(o, m) + d;
    common::Bf16Vector<Values> mean;
#pragma unroll
    for (int v = 0; v < Values; ++v) {
        float sum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) sum += __bfloat162float(values[s].word[v]);
        mean.word[v] = __float2bfloat16_rn(sum * .25F);
    }
    if (reinterpret_cast<std::uintptr_t>(destination) % alignof(decltype(mean)) == 0)
        mean.store(destination);
    else {
#pragma unroll
        for (int v = 0; v < Values; ++v) destination[v] = mean.word[v];
    }
}

// Produce both the optional confidence input and the norm operand from the
// same rounded post words. The extra store is independent of RMS rounding.
template <bool Extended, int Values>
__device__ __forceinline__ void collapse_post(const Operands& o, std::int64_t m, int d,
                                              const common::Bf16Vector<Values> (&residual)[4],
                                              float (&values)[Values], float& square) {
    common::F32Vector<4> weights{};
    if constexpr (Extended) {
        if (o.collapse_pre_mix)
            weights = common::F32Vector<4>::load(o.collapse_pre_mix + m * 4);
        else
            weights = {{.25F, .25F, .25F, .25F}};
    }
    common::Bf16Vector<Values> rounded;
#pragma unroll
    for (int v = 0; v < Values; ++v) {
        float value = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = __bfloat162float(residual[j].word[v]);
            if constexpr (Extended)
                value = fmaf(weights.word[j], x, value);
            else
                value += x;
        }
        if constexpr (Extended) {
            rounded.word[v] = __float2bfloat16_rn(value);
            if (o.round_collapse_to_bf16) value = __bfloat162float(rounded.word[v]);
        } else {
            value *= .25F;
        }
        values[v] = value;
        square    = fmaf(value, value, square);
    }
    if constexpr (Extended) {
        if (o.collapsed_pre_norm_out)
            rounded.store(static_cast<__nv_bfloat16*>(o.collapsed_pre_norm_out) +
                          m * o.geometry.hidden + d);
    }
}

// All old streams are held before any output is stored, including exact in-place updates.
__device__ __forceinline__ void mix_streams(const float (&x)[4], float y, const float* q,
                                            const float* c, float (&out)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float value = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) value = fmaf(c[i * 4 + j], x[i], value);
        out[j] = fmaf(q[j], y, value);
    }
}

template <int D, bool HasAux, int Values>
__device__ __forceinline__ void mixed_vectors(Operands o, std::int64_t m, int d, const float* q,
                                              const float* c,
                                              common::Bf16Vector<Values> (&out)[4]) {
    common::Bf16Vector<Values> old[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        old[i] = common::Bf16Vector<Values>::load(static_cast<const __nv_bfloat16*>(o.residual) +
                                                  m * (4 * D) + i * D + d);
    const auto y =
        common::Bf16Vector<Values>::load(static_cast<const __nv_bfloat16*>(o.block) + m * D + d);
    common::Bf16Vector<Values> aux;
    if constexpr (HasAux)
        aux =
            common::Bf16Vector<Values>::load(static_cast<const __nv_bfloat16*>(o.aux) + m * D + d);
#pragma unroll
    for (int v = 0; v < Values; ++v) {
        float x[4], values[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(old[i].word[v]);
        float block = __bfloat162float(y.word[v]);
        if constexpr (HasAux) block += __bfloat162float(aux.word[v]);
        mix_streams(x, block, q, c, values);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j].word[v] = __float2bfloat16_rn(values[j]);
    }
}

template <int D, Form F, bool HasAux = false>
__device__ __forceinline__ void residual_values(Operands o, std::int64_t m, int d,
                                                __nv_bfloat16 (&out)[4]) {
    const auto* input = static_cast<const __nv_bfloat16*>(o.residual);
    if constexpr (F == Form::ExpandPre) {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = input[m * D + d];
    } else if constexpr (F == Form::Pre) {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = input[m * (4 * D) + i * D + d];
    } else {
        float x[4], value[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(input[m * (4 * D) + i * D + d]);
        float block = __bfloat162float(static_cast<const __nv_bfloat16*>(o.block)[m * D + d]);
        if constexpr (HasAux)
            block += __bfloat162float(static_cast<const __nv_bfloat16*>(o.aux)[m * D + d]);
        mix_streams(x, block, o.post + m * 4, o.mix + m * 16, value);
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = __float2bfloat16_rn(value[i]);
    }
    if constexpr (F == Form::ExpandPre || F == Form::PostPre || F == Form::Post) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            static_cast<__nv_bfloat16*>(o.updated)[m * (4 * D) + i * D + d] = out[i];
    }
}
} // namespace ninfer::ops::sm12x::residual::mhc
