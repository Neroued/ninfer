#include "ops/shared/sm12x/linear_attention/causal_conv/launch.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

__device__ __forceinline__ float apply_act(float v, bool apply_silu) {
    return apply_silu ? common::silu(v) : v;
}

template <bool WeightFp32>
__device__ __forceinline__ void load_weight_8(const void* weight, std::int64_t off,
                                              float (&dst)[8]) {
    if constexpr (WeightFp32) {
        const auto* wp  = static_cast<const float*>(weight) + off;
        const float4 lo = common::load_vec<float4>(wp);
        const float4 hi = common::load_vec<float4>(wp + 4);
        dst[0] = lo.x; dst[1] = lo.y; dst[2] = lo.z; dst[3] = lo.w;
        dst[4] = hi.x; dst[5] = hi.y; dst[6] = hi.z; dst[7] = hi.w;
    } else {
        load_bf16_8(dst, static_cast<const __nv_bfloat16*>(weight) + off);
    }
}

template <bool WeightFp32>
__device__ __forceinline__ void load_weight_4(const void* weight, std::int64_t off,
                                              float (&dst)[4]) {
    if constexpr (WeightFp32) {
        const float4 v = common::load_vec<float4>(static_cast<const float*>(weight) + off);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        load_bf16_4(dst, static_cast<const __nv_bfloat16*>(weight) + off);
    }
}

template <bool WeightFp32>
__device__ __forceinline__ float load_weight_1(const void* weight, std::int64_t off) {
    if constexpr (WeightFp32) { return static_cast<const float*>(weight)[off]; }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[off]);
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_8(const CausalConvOutputDesc& out, std::int64_t col,
                                            std::int32_t c_base, std::int32_t channels, uint4 val) {
    if constexpr (!IsSplit) {
        common::store_vec(static_cast<__nv_bfloat16*>(out.out0) + col * channels + c_base, val);
    } else {
        if (c_base < out.c0) {
            common::store_vec(static_cast<__nv_bfloat16*>(out.out0) + col * out.c0 + c_base, val);
        } else if (c_base < out.c0 + out.c1) {
            common::store_vec(
                static_cast<__nv_bfloat16*>(out.out1) + col * out.c1 + (c_base - out.c0), val);
        } else {
            common::store_vec(static_cast<__nv_bfloat16*>(out.out2) + col * out.c2 +
                                  (c_base - out.c0 - out.c1),
                              val);
        }
    }
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_4(const CausalConvOutputDesc& out, std::int64_t col,
                                            std::int32_t c_base, std::int32_t channels, uint2 val) {
    if constexpr (!IsSplit) {
        common::store_vec(static_cast<__nv_bfloat16*>(out.out0) + col * channels + c_base, val);
    } else {
        if (c_base < out.c0) {
            common::store_vec(static_cast<__nv_bfloat16*>(out.out0) + col * out.c0 + c_base, val);
        } else if (c_base < out.c0 + out.c1) {
            common::store_vec(
                static_cast<__nv_bfloat16*>(out.out1) + col * out.c1 + (c_base - out.c0), val);
        } else {
            common::store_vec(static_cast<__nv_bfloat16*>(out.out2) + col * out.c2 +
                                  (c_base - out.c0 - out.c1),
                              val);
        }
    }
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_1(const CausalConvOutputDesc& out, std::int64_t col,
                                            std::int32_t c, std::int32_t channels,
                                            __nv_bfloat16 val) {
    if constexpr (!IsSplit) {
        static_cast<__nv_bfloat16*>(out.out0)[col * channels + c] = val;
    } else {
        if (c < out.c0) {
            static_cast<__nv_bfloat16*>(out.out0)[col * out.c0 + c] = val;
        } else if (c < out.c0 + out.c1) {
            static_cast<__nv_bfloat16*>(out.out1)[col * out.c1 + (c - out.c0)] = val;
        } else {
            static_cast<__nv_bfloat16*>(out.out2)[col * out.c2 + (c - out.c0 - out.c1)] = val;
        }
    }
}

__device__ __forceinline__ std::int32_t find_segment(const std::int32_t* cu_seqlens,
                                                     std::int32_t num_seqs, std::int32_t token) {
    std::int32_t lo = 0;
    std::int32_t hi = num_seqs;
    while (lo + 1 < hi) {
        const std::int32_t mid = lo + ((hi - lo) >> 1);
        if (cu_seqlens[mid] <= token) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ============================================================================
// 0. Fast Small-T (T <= 4) Vec4 (64-bit, 256 ch/CTA) Single-Launch Kernel
//    Maximizes SM occupancy for Decode (T=1) & Speculative Verify (T=2..4).
// ============================================================================
template <bool WeightFp32, bool IsSplit, bool PdlWait>
__global__ __launch_bounds__(64, 8) void causal_conv_direct_small_t_vec4_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ weight,
    const __nv_bfloat16* __restrict__ state_in, __nv_bfloat16* __restrict__ state_out,
    CausalConvOutputDesc out, std::int32_t channels, std::int32_t width, bool apply_silu) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }

    const std::int32_t c_base =
        (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
         static_cast<std::int32_t>(threadIdx.x)) *
        2;
    if (c_base >= channels) { return; }

    auto load_w2 = [&](std::int64_t off) -> float2 {
        if constexpr (WeightFp32) {
            return common::load_vec<float2>(static_cast<const float*>(weight) + off);
        } else {
            return __bfloat1622float2(
                common::load_vec<__nv_bfloat162>(static_cast<const __nv_bfloat16*>(weight) + off));
        }
    };
    const float2 w0 = load_w2(c_base);
    const float2 w1 = load_w2(static_cast<std::int64_t>(channels) + c_base);
    const float2 w2 = load_w2(static_cast<std::int64_t>(2) * channels + c_base);
    const float2 w3 = load_w2(static_cast<std::int64_t>(3) * channels + c_base);

    std::uint32_t b0 = 0U, b1 = 0U, b2 = 0U;
    float2 s0{0.0F, 0.0F}, s1{0.0F, 0.0F}, s2{0.0F, 0.0F};
    if (state_in != nullptr) {
        b0 = common::load_vec<std::uint32_t>(state_in + c_base);
        b1 = common::load_vec<std::uint32_t>(state_in + static_cast<std::int64_t>(channels) + c_base);
        b2 = common::load_vec<std::uint32_t>(state_in + static_cast<std::int64_t>(2) * channels + c_base);
        s0 = common::bf16x2_bits_to_float2(b0);
        s1 = common::bf16x2_bits_to_float2(b1);
        s2 = common::bf16x2_bits_to_float2(b2);
    }

    for (std::int32_t t = 0; t < width; ++t) {
        const std::uint32_t xb =
            common::load_vec<std::uint32_t>(x + static_cast<std::int64_t>(t) * channels + c_base);
        const float2 xf  = common::bf16x2_bits_to_float2(xb);
        const float a0   = fmaf(w3.x, xf.x, fmaf(w2.x, s2.x, fmaf(w1.x, s1.x, w0.x * s0.x)));
        const float a1   = fmaf(w3.y, xf.y, fmaf(w2.y, s2.y, fmaf(w1.y, s1.y, w0.y * s0.y)));
        const std::uint32_t packed =
            common::pack_bf16x2(apply_act(a0, apply_silu), apply_act(a1, apply_silu));
        if constexpr (!IsSplit) {
            common::store_vec(
                static_cast<__nv_bfloat16*>(out.out0) + static_cast<std::int64_t>(t) * channels +
                    c_base,
                packed);
        } else {
            if (c_base < out.c0) {
                common::store_vec(
                    static_cast<__nv_bfloat16*>(out.out0) + static_cast<std::int64_t>(t) * out.c0 +
                        c_base,
                    packed);
            } else if (c_base < out.c0 + out.c1) {
                common::store_vec(
                    static_cast<__nv_bfloat16*>(out.out1) + static_cast<std::int64_t>(t) * out.c1 +
                        (c_base - out.c0),
                    packed);
            } else {
                common::store_vec(
                    static_cast<__nv_bfloat16*>(out.out2) + static_cast<std::int64_t>(t) * out.c2 +
                        (c_base - out.c0 - out.c1),
                    packed);
            }
        }
        b0 = b1; b1 = b2; b2 = xb;
        s0 = s1; s1 = s2; s2 = xf;
    }

    common::store_vec(state_out + c_base, b0);
    common::store_vec(state_out + static_cast<std::int64_t>(channels) + c_base, b1);
    common::store_vec(state_out + static_cast<std::int64_t>(2) * channels + c_base, b2);
}

// ============================================================================
// 1. Direct Single-Sequence 2D Parallel Causal Conv (Adaptive TimeTile)
//    When PublishState == true: single-launch (grid_y == 1 OR state_in != state_out).
//    When PublishState == false: strictly read-only on state_in; paired with PDL tail publish!
// ============================================================================
template <bool Vec8, bool WeightFp32, bool IsSplit, bool PdlWait, bool PublishState>
__global__ __launch_bounds__(64, 8) void causal_conv_direct_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ weight,
    const __nv_bfloat16* __restrict__ state_in, __nv_bfloat16* __restrict__ state_out,
    CausalConvOutputDesc out, std::int32_t channels, std::int32_t width, std::int32_t time_tile,
    bool apply_silu) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }

    const std::int32_t t_start = static_cast<std::int32_t>(blockIdx.y) * time_tile;
    const std::int32_t t_end   = min(width, t_start + time_tile);
    if (t_start >= width) { return; }

    if constexpr (Vec8) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            8;
        if (c_base >= channels) { return; }

        float w0[8], w1[8], w2[8], w3[8];
        load_weight_8<WeightFp32>(weight, c_base, w0);
        load_weight_8<WeightFp32>(weight, static_cast<std::int64_t>(channels) + c_base, w1);
        load_weight_8<WeightFp32>(weight, static_cast<std::int64_t>(2) * channels + c_base, w2);
        load_weight_8<WeightFp32>(weight, static_cast<std::int64_t>(3) * channels + c_base, w3);

        auto load_tap = [&](std::int32_t idx, float (&dst)[8]) -> uint4 {
            if (idx < 0) {
                if (state_in == nullptr) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { dst[i] = 0.0F; }
                    return {0, 0, 0, 0};
                }
                return load_bf16_8(dst, state_in + static_cast<std::int64_t>(idx + 3) * channels + c_base);
            }
            return load_bf16_8(dst, x + static_cast<std::int64_t>(idx) * channels + c_base);
        };

        float s0[8], s1[8], s2[8];
        uint4 b0 = load_tap(t_start - 3, s0);
        uint4 b1 = load_tap(t_start - 2, s1);
        uint4 b2 = load_tap(t_start - 1, s2);

        for (std::int32_t t = t_start; t < t_end; ++t) {
            float xf[8];
            const uint4 xb = load_bf16_8(xf, x + static_cast<std::int64_t>(t) * channels + c_base);
            float oy[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float acc =
                    fmaf(w3[i], xf[i], fmaf(w2[i], s2[i], fmaf(w1[i], s1[i], w0[i] * s0[i])));
                oy[i] = apply_act(acc, apply_silu);
            }
            const uint4 packed{
                common::pack_bf16x2(oy[0], oy[1]),
                common::pack_bf16x2(oy[2], oy[3]),
                common::pack_bf16x2(oy[4], oy[5]),
                common::pack_bf16x2(oy[6], oy[7]),
            };
            store_out_8<IsSplit>(out, t, c_base, channels, packed);
            b0 = b1; b1 = b2; b2 = xb;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = xf[i];
            }
        }

        if constexpr (PublishState) {
            if (t_end == width) {
                common::store_vec(state_out + c_base, b0);
                common::store_vec(state_out + static_cast<std::int64_t>(channels) + c_base, b1);
                common::store_vec(state_out + static_cast<std::int64_t>(2) * channels + c_base, b2);
            }
        }
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }

        const float w0 = load_weight_1<WeightFp32>(weight, c);
        const float w1 = load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(channels) + c);
        const float w2 =
            load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(2) * channels + c);
        const float w3 =
            load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(3) * channels + c);

        auto load_tap = [&](std::int32_t idx) -> __nv_bfloat16 {
            if (idx < 0) {
                return state_in ? state_in[static_cast<std::int64_t>(idx + 3) * channels + c]
                                : __float2bfloat16(0.0F);
            }
            return x[static_cast<std::int64_t>(idx) * channels + c];
        };

        __nv_bfloat16 b0 = load_tap(t_start - 3);
        __nv_bfloat16 b1 = load_tap(t_start - 2);
        __nv_bfloat16 b2 = load_tap(t_start - 1);
        float s0 = __bfloat162float(b0), s1 = __bfloat162float(b1), s2 = __bfloat162float(b2);

        for (std::int32_t t = t_start; t < t_end; ++t) {
            const __nv_bfloat16 xb = x[static_cast<std::int64_t>(t) * channels + c];
            const float xf         = __bfloat162float(xb);
            const float acc        = fmaf(w3, xf, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
            store_out_1<IsSplit>(out, t, c, channels,
                                 __float2bfloat16_rn(apply_act(acc, apply_silu)));
            b0 = b1; b1 = b2; b2 = xb;
            s0 = s1; s1 = s2; s2 = xf;
        }

        if constexpr (PublishState) {
            if (t_end == width) {
                state_out[c]                                           = b0;
                state_out[static_cast<std::int64_t>(channels) + c]     = b1;
                state_out[static_cast<std::int64_t>(2) * channels + c] = b2;
            }
        }
    }
    if constexpr (!PublishState) { pdl::trigger_dependents(); }
}

template <bool Vec8>
__global__ __launch_bounds__(64, 8) void causal_conv_direct_publish_state_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ state_in,
    __nv_bfloat16* __restrict__ state_out, std::int32_t channels, std::int32_t width) {
    pdl::wait_for_dependencies();
    if constexpr (Vec8) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            8;
        if (c_base >= channels) { return; }
        auto fetch = [&](std::int32_t j) -> uint4 {
            const std::int32_t idx = width - 3 + j;
            if (idx >= 0) {
                return common::load_vec<uint4>(x + static_cast<std::int64_t>(idx) * channels + c_base);
            }
            if (state_in != nullptr) {
                return common::load_vec<uint4>(
                    state_in + static_cast<std::int64_t>(idx + 3) * channels + c_base);
            }
            return {0, 0, 0, 0};
        };
        const uint4 b0 = fetch(0);
        const uint4 b1 = fetch(1);
        const uint4 b2 = fetch(2);
        common::store_vec(state_out + c_base, b0);
        common::store_vec(state_out + static_cast<std::int64_t>(channels) + c_base, b1);
        common::store_vec(state_out + static_cast<std::int64_t>(2) * channels + c_base, b2);
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }
        auto fetch = [&](std::int32_t j) -> __nv_bfloat16 {
            const std::int32_t idx = width - 3 + j;
            if (idx >= 0) { return x[static_cast<std::int64_t>(idx) * channels + c]; }
            return state_in ? state_in[static_cast<std::int64_t>(idx + 3) * channels + c]
                            : __float2bfloat16(0.0F);
        };
        const __nv_bfloat16 b0 = fetch(0);
        const __nv_bfloat16 b1 = fetch(1);
        const __nv_bfloat16 b2 = fetch(2);
        state_out[c]                                           = b0;
        state_out[static_cast<std::int64_t>(channels) + c]     = b1;
        state_out[static_cast<std::int64_t>(2) * channels + c] = b2;
    }
}

// ============================================================================
// 2. Pure-Device Ragged Causal Conv (Adaptive TimeTile + Race-Free PDL Publish)
// ============================================================================
template <bool Vec8, bool WeightFp32, bool IsSplit, bool PdlWait, bool PublishState>
__global__ __launch_bounds__(64, 8) void causal_conv_ragged_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ weight,
    const std::int32_t* __restrict__ cu_seqlens, const std::byte* __restrict__ arena_base,
    const std::int64_t* __restrict__ src_offsets, const std::int64_t* __restrict__ dst_offsets,
    std::size_t state_field_offset, CausalConvOutputDesc out, std::int32_t channels,
    std::int32_t total_tokens, std::int32_t num_seqs, std::int32_t time_tile, bool apply_silu) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }

    const std::int32_t t_start = static_cast<std::int32_t>(blockIdx.y) * time_tile;
    const std::int32_t t_end   = min(total_tokens, t_start + time_tile);
    if (t_start >= total_tokens && !(PublishState && blockIdx.y == 0)) { return; }

    if constexpr (Vec8) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            8;
        if (c_base >= channels) { return; }

        float w0[8], w1[8], w2[8], w3[8];
        load_weight_8<WeightFp32>(weight, c_base, w0);
        load_weight_8<WeightFp32>(weight, static_cast<std::int64_t>(channels) + c_base, w1);
        load_weight_8<WeightFp32>(weight, static_cast<std::int64_t>(2) * channels + c_base, w2);
        load_weight_8<WeightFp32>(weight, static_cast<std::int64_t>(3) * channels + c_base, w3);

        std::int32_t seg = (t_start < total_tokens) ? find_segment(cu_seqlens, num_seqs, t_start)
                                                    : num_seqs;
        std::int32_t t   = t_start;
        while (t < t_end && seg < num_seqs) {
            const std::int32_t seg_start = cu_seqlens[seg];
            const std::int32_t seg_end   = cu_seqlens[seg + 1];
            if (seg_end <= t) {
                ++seg;
                continue;
            }
            const std::int32_t run_end = min(t_end, seg_end);
            const std::int64_t src_off = src_offsets[seg];
            const bool valid_src       = is_valid_state_offset(src_off);
            const auto* st_in =
                valid_src ? reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                   state_field_offset)
                          : nullptr;

            auto seed_tap = [&](std::int32_t local_idx, float (&dst)[8]) -> uint4 {
                if (local_idx < 0) {
                    if (st_in == nullptr) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) { dst[i] = 0.0F; }
                        return {0, 0, 0, 0};
                    }
                    return load_bf16_8(
                        dst, st_in + static_cast<std::int64_t>(local_idx + 3) * channels + c_base);
                }
                return load_bf16_8(
                    dst, x + static_cast<std::int64_t>(seg_start + local_idx) * channels + c_base);
            };

            const std::int32_t l0 = t - seg_start;
            float s0[8], s1[8], s2[8];
            uint4 b0 = seed_tap(l0 - 3, s0);
            uint4 b1 = seed_tap(l0 - 2, s1);
            uint4 b2 = seed_tap(l0 - 1, s2);

            for (; t < run_end; ++t) {
                float xf[8];
                const uint4 xb = load_bf16_8(xf, x + static_cast<std::int64_t>(t) * channels + c_base);
                float oy[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float acc =
                        fmaf(w3[i], xf[i], fmaf(w2[i], s2[i], fmaf(w1[i], s1[i], w0[i] * s0[i])));
                    oy[i] = apply_act(acc, apply_silu);
                }
                const uint4 packed{
                    common::pack_bf16x2(oy[0], oy[1]),
                    common::pack_bf16x2(oy[2], oy[3]),
                    common::pack_bf16x2(oy[4], oy[5]),
                    common::pack_bf16x2(oy[6], oy[7]),
                };
                store_out_8<IsSplit>(out, t, c_base, channels, packed);
                b0 = b1; b1 = b2; b2 = xb;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = xf[i];
                }
            }
            if (run_end == seg_end) {
                if constexpr (PublishState) {
                    const std::int64_t dst_off = dst_offsets[seg];
                    auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                        const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                    common::store_vec(st_out + c_base, b0);
                    common::store_vec(st_out + static_cast<std::int64_t>(channels) + c_base, b1);
                    common::store_vec(st_out + static_cast<std::int64_t>(2) * channels + c_base, b2);
                }
                ++seg;
            }
        }
        if constexpr (PublishState) {
            for (std::int32_t s = 0; s < num_seqs; ++s) {
                if (cu_seqlens[s] == cu_seqlens[s + 1]) {
                    const std::int64_t src_off = src_offsets[s];
                    const std::int64_t dst_off = dst_offsets[s];
                    const bool valid_src       = is_valid_state_offset(src_off);
                    if (!valid_src || src_off != dst_off) {
                        auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                        uint4 z0{0, 0, 0, 0}, z1{0, 0, 0, 0}, z2{0, 0, 0, 0};
                        if (valid_src) {
                            const auto* st_in = reinterpret_cast<const __nv_bfloat16*>(
                                arena_base + src_off + state_field_offset);
                            z0 = common::load_vec<uint4>(st_in + c_base);
                            z1 = common::load_vec<uint4>(
                                st_in + static_cast<std::int64_t>(channels) + c_base);
                            z2 = common::load_vec<uint4>(
                                st_in + static_cast<std::int64_t>(2) * channels + c_base);
                        }
                        common::store_vec(st_out + c_base, z0);
                        common::store_vec(st_out + static_cast<std::int64_t>(channels) + c_base, z1);
                        common::store_vec(st_out + static_cast<std::int64_t>(2) * channels + c_base,
                                          z2);
                    }
                }
            }
        }
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }

        const float w0 = load_weight_1<WeightFp32>(weight, c);
        const float w1 = load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(channels) + c);
        const float w2 =
            load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(2) * channels + c);
        const float w3 =
            load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(3) * channels + c);

        std::int32_t seg = (t_start < total_tokens) ? find_segment(cu_seqlens, num_seqs, t_start)
                                                    : num_seqs;
        std::int32_t t   = t_start;
        while (t < t_end && seg < num_seqs) {
            const std::int32_t seg_start = cu_seqlens[seg];
            const std::int32_t seg_end   = cu_seqlens[seg + 1];
            if (seg_end <= t) {
                ++seg;
                continue;
            }
            const std::int32_t run_end = min(t_end, seg_end);
            const std::int64_t src_off = src_offsets[seg];
            const bool valid_src       = is_valid_state_offset(src_off);
            const auto* st_in =
                valid_src ? reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                   state_field_offset)
                          : nullptr;

            auto seed_tap = [&](std::int32_t local_idx) -> __nv_bfloat16 {
                if (local_idx < 0) {
                    return st_in ? st_in[static_cast<std::int64_t>(local_idx + 3) * channels + c]
                                 : __float2bfloat16(0.0F);
                }
                return x[static_cast<std::int64_t>(seg_start + local_idx) * channels + c];
            };

            const std::int32_t l0 = t - seg_start;
            __nv_bfloat16 b0      = seed_tap(l0 - 3);
            __nv_bfloat16 b1      = seed_tap(l0 - 2);
            __nv_bfloat16 b2      = seed_tap(l0 - 1);
            float s0 = __bfloat162float(b0), s1 = __bfloat162float(b1), s2 = __bfloat162float(b2);

            for (; t < run_end; ++t) {
                const __nv_bfloat16 xb = x[static_cast<std::int64_t>(t) * channels + c];
                const float xf         = __bfloat162float(xb);
                const float acc        = fmaf(w3, xf, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
                store_out_1<IsSplit>(out, t, c, channels,
                                     __float2bfloat16_rn(apply_act(acc, apply_silu)));
                b0 = b1; b1 = b2; b2 = xb;
                s0 = s1; s1 = s2; s2 = xf;
            }
            if (run_end == seg_end) {
                if constexpr (PublishState) {
                    const std::int64_t dst_off = dst_offsets[seg];
                    auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                        const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                    st_out[c]                                           = b0;
                    st_out[static_cast<std::int64_t>(channels) + c]     = b1;
                    st_out[static_cast<std::int64_t>(2) * channels + c] = b2;
                }
                ++seg;
            }
        }
        if constexpr (PublishState) {
            for (std::int32_t s = 0; s < num_seqs; ++s) {
                if (cu_seqlens[s] == cu_seqlens[s + 1]) {
                    const std::int64_t src_off = src_offsets[s];
                    const std::int64_t dst_off = dst_offsets[s];
                    const bool valid_src       = is_valid_state_offset(src_off);
                    if (!valid_src || src_off != dst_off) {
                        auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                        __nv_bfloat16 z0 = __float2bfloat16(0.0F);
                        __nv_bfloat16 z1 = z0, z2 = z0;
                        if (valid_src) {
                            const auto* st_in = reinterpret_cast<const __nv_bfloat16*>(
                                arena_base + src_off + state_field_offset);
                            z0 = st_in[c];
                            z1 = st_in[static_cast<std::int64_t>(channels) + c];
                            z2 = st_in[static_cast<std::int64_t>(2) * channels + c];
                        }
                        st_out[c]                                           = z0;
                        st_out[static_cast<std::int64_t>(channels) + c]     = z1;
                        st_out[static_cast<std::int64_t>(2) * channels + c] = z2;
                    }
                }
            }
        }
    }
    if constexpr (!PublishState) { pdl::trigger_dependents(); }
}

template <bool Vec8>
__global__ __launch_bounds__(64, 8) void causal_conv_ragged_publish_state_kernel(
    const __nv_bfloat16* __restrict__ x, const std::int32_t* __restrict__ cu_seqlens,
    const std::byte* __restrict__ arena_base, const std::int64_t* __restrict__ src_offsets,
    const std::int64_t* __restrict__ dst_offsets, std::size_t state_field_offset,
    std::int32_t channels, std::int32_t num_seqs) {
    pdl::wait_for_dependencies();

    const std::int32_t s = static_cast<std::int32_t>(blockIdx.y);
    if (s >= num_seqs) { return; }

    const std::int32_t seg_start = cu_seqlens[s];
    const std::int32_t seg_end   = cu_seqlens[s + 1];
    const std::int32_t len       = seg_end - seg_start;
    const std::int64_t src_off   = src_offsets[s];
    const std::int64_t dst_off   = dst_offsets[s];
    const bool valid_src         = is_valid_state_offset(src_off);
    if (len == 0 && valid_src && src_off == dst_off) { return; }

    const auto* st_in = valid_src ? reinterpret_cast<const __nv_bfloat16*>(
                                        arena_base + src_off + state_field_offset)
                                  : nullptr;
    auto* st_out      = reinterpret_cast<__nv_bfloat16*>(
        const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);

    if constexpr (Vec8) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            8;
        if (c_base >= channels) { return; }
        auto fetch = [&](std::int32_t j) -> uint4 {
            const std::int32_t local_idx = len - 3 + j;
            if (local_idx >= 0) {
                return common::load_vec<uint4>(
                    x + static_cast<std::int64_t>(seg_start + local_idx) * channels + c_base);
            }
            if (st_in != nullptr) {
                return common::load_vec<uint4>(
                    st_in + static_cast<std::int64_t>(local_idx + 3) * channels + c_base);
            }
            return {0, 0, 0, 0};
        };
        const uint4 b0 = fetch(0);
        const uint4 b1 = fetch(1);
        const uint4 b2 = fetch(2);
        common::store_vec(st_out + c_base, b0);
        common::store_vec(st_out + static_cast<std::int64_t>(channels) + c_base, b1);
        common::store_vec(st_out + static_cast<std::int64_t>(2) * channels + c_base, b2);
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }
        auto fetch = [&](std::int32_t j) -> __nv_bfloat16 {
            const std::int32_t local_idx = len - 3 + j;
            if (local_idx >= 0) {
                return x[static_cast<std::int64_t>(seg_start + local_idx) * channels + c];
            }
            return st_in ? st_in[static_cast<std::int64_t>(local_idx + 3) * channels + c]
                         : __float2bfloat16(0.0F);
        };
        const __nv_bfloat16 b0 = fetch(0);
        const __nv_bfloat16 b1 = fetch(1);
        const __nv_bfloat16 b2 = fetch(2);
        st_out[c]                                           = b0;
        st_out[static_cast<std::int64_t>(channels) + c]     = b1;
        st_out[static_cast<std::int64_t>(2) * channels + c] = b2;
    }
}

bool is_aligned(const void* p, std::size_t a) noexcept {
    return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & (a - 1U)) == 0U;
}

bool can_use_vec8(const void* x, const void* weight, const void* s0, const void* s1,
                  const CausalConvOutputDesc& out, const common::ValidatedCausalConv& v) {
    if ((v.channels & 7) != 0) { return false; }
    if (!is_aligned(x, 16) || !is_aligned(weight, 16) || !is_aligned(s0, 16) ||
        !is_aligned(s1, 16) || !is_aligned(out.out0, 16)) {
        return false;
    }
    if (v.is_split) {
        if (((out.c0 & 7) != 0) || ((out.c1 & 7) != 0) || ((out.c2 & 7) != 0) ||
            !is_aligned(out.out1, 16) || !is_aligned(out.out2, 16)) {
            return false;
        }
    }
    return true;
}

bool can_use_vec4(const void* x, const void* weight, const void* s0, const void* s1,
                  const CausalConvOutputDesc& out, const common::ValidatedCausalConv& v) {
    if ((v.channels & 3) != 0) { return false; }
    const std::size_t wa = v.weight_is_fp32 ? 16U : 8U;
    if (!is_aligned(x, 8) || !is_aligned(weight, wa) || !is_aligned(s0, 8) ||
        !is_aligned(s1, 8) || !is_aligned(out.out0, 8)) {
        return false;
    }
    if (v.is_split) {
        if (((out.c0 & 3) != 0) || ((out.c1 & 3) != 0) || ((out.c2 & 3) != 0) ||
            !is_aligned(out.out1, 8) || !is_aligned(out.out2, 8)) {
            return false;
        }
    }
    return true;
}

// SM-aware monotonic TimeTile selector:
// Chooses the largest tile in {4, 8, 16, 32, 64} that still fills at least ~2 waves of SMs,
// maximizing temporal seed amortization without ever starving SMs at medium T!
std::int32_t select_conv_time_tile(std::int32_t c_blocks, std::int32_t width,
                                   std::int32_t sm_count) {
    if (width <= 4) { return width; }
    const std::int32_t target_ctas = std::max(sm_count * 4, 128);
    constexpr std::int32_t kTiles[5]{64, 32, 16, 8, 4};
    for (std::int32_t tile : kTiles) {
        const std::int32_t t_blocks = common::div_up(width, tile);
        if (static_cast<std::int64_t>(c_blocks) * t_blocks >= target_ctas) { return tile; }
    }
    return 4;
}

} // namespace

void launch_causal_conv_direct(const void* x, const void* weight, const void* state_in,
                               void* state_out, const CausalConvOutputDesc& out,
                               const common::ValidatedCausalConv& v, const TargetPolicy& policy,
                               cudaStream_t stream) {
    const auto* xp  = static_cast<const __nv_bfloat16*>(x);
    const auto* sip = static_cast<const __nv_bfloat16*>(state_in);
    auto* sop       = static_cast<__nv_bfloat16*>(state_out);

    // Fast single-launch Vec4 path for Decode (T=1) & short Verify (T<=4): 2x more CTAs than Vec8!
    if (v.width <= 4 && can_use_vec4(x, weight, state_in, state_out, out, v)) {
        constexpr int kThr = 64;
        const int c_blocks = common::div_up(v.channels / 2, kThr);
        const dim3 grid(static_cast<unsigned>(c_blocks));
        const auto run = [&]<bool WF32, bool Split, bool Pdl>() {
            if constexpr (Pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(kThr), 0, stream},
                    causal_conv_direct_small_t_vec4_kernel<WF32, Split, true>, xp, weight, sip, sop,
                    out, v.channels, v.width, v.apply_silu));
            } else {
                causal_conv_direct_small_t_vec4_kernel<WF32, Split, false>
                    <<<grid, kThr, 0, stream>>>(xp, weight, sip, sop, out, v.channels, v.width,
                                                v.apply_silu);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto d_pdl = [&]<bool WF32, bool Split>() {
            if (v.pdl_dependent) run.template operator()<WF32, Split, true>();
            else run.template operator()<WF32, Split, false>();
        };
        const auto d_split = [&]<bool WF32>() {
            if (v.is_split) d_pdl.template operator()<WF32, true>();
            else d_pdl.template operator()<WF32, false>();
        };
        if (v.weight_is_fp32) d_split.template operator()<true>();
        else d_split.template operator()<false>();
        return;
    }

    const bool vec8             = can_use_vec8(x, weight, state_in, state_out, out, v);
    constexpr int kThr          = 64;
    const int c_blocks          = vec8 ? common::div_up(v.channels / 8, kThr)
                                       : common::div_up(v.channels, kThr);
    const std::int32_t tile     = select_conv_time_tile(c_blocks, v.width, policy.hw.sm_count);
    const int t_blocks          = common::div_up(v.width, tile);
    const dim3 grid(static_cast<unsigned>(c_blocks), static_cast<unsigned>(t_blocks));
    const bool in_place_multi   = (state_in == state_out) && (t_blocks > 1);

    const auto dispatch = [&]<bool V8, bool WF32, bool Split, bool Pdl, bool Pub>() {
        if constexpr (Pdl) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(kThr), 0, stream},
                causal_conv_direct_kernel<V8, WF32, Split, true, Pub>, xp, weight, sip, sop, out,
                v.channels, v.width, tile, v.apply_silu));
        } else {
            causal_conv_direct_kernel<V8, WF32, Split, false, Pub>
                <<<grid, kThr, 0, stream>>>(xp, weight, sip, sop, out, v.channels, v.width, tile,
                                            v.apply_silu);
            CUDA_CHECK(cudaGetLastError());
        }
        if constexpr (!Pub) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(c_blocks)), dim3(kThr), 0, stream},
                causal_conv_direct_publish_state_kernel<V8>, xp, sip, sop, v.channels, v.width));
        }
    };

    const auto d_pub = [&]<bool V8, bool WF32, bool Split, bool Pdl>() {
        if (in_place_multi) dispatch.template operator()<V8, WF32, Split, Pdl, false>();
        else dispatch.template operator()<V8, WF32, Split, Pdl, true>();
    };
    const auto d_pdl = [&]<bool V8, bool WF32, bool Split>() {
        if (v.pdl_dependent) d_pub.template operator()<V8, WF32, Split, true>();
        else d_pub.template operator()<V8, WF32, Split, false>();
    };
    const auto d_split = [&]<bool V8, bool WF32>() {
        if (v.is_split) d_pdl.template operator()<V8, WF32, true>();
        else d_pdl.template operator()<V8, WF32, false>();
    };
    const auto d_wf = [&]<bool V8>() {
        if (v.weight_is_fp32) d_split.template operator()<V8, true>();
        else d_split.template operator()<V8, false>();
    };
    if (vec8) d_wf.template operator()<true>();
    else d_wf.template operator()<false>();
}

void launch_causal_conv_ragged(const void* x, const void* weight, const std::int32_t* cu_seqlens,
                               const std::byte* arena_base, const std::int64_t* src_offsets,
                               const std::int64_t* dst_offsets, const CausalConvOutputDesc& out,
                               const common::ValidatedCausalConv& v, const TargetPolicy& policy,
                               cudaStream_t stream) {
    const bool vec8         = can_use_vec8(x, weight, arena_base + v.state_field_offset, nullptr, out, v);
    constexpr int kThr      = 64;
    const int c_blocks      = vec8 ? common::div_up(v.channels / 8, kThr)
                                   : common::div_up(v.channels, kThr);
    const std::int32_t tile = select_conv_time_tile(c_blocks, std::max(v.width, 1), policy.hw.sm_count);
    const int t_blocks      = std::max(1, common::div_up(v.width, tile));
    const dim3 grid(static_cast<unsigned>(c_blocks), static_cast<unsigned>(t_blocks));
    const bool multi_tile   = (t_blocks > 1);
    const auto* xp          = static_cast<const __nv_bfloat16*>(x);

    const auto dispatch = [&]<bool V8, bool WF32, bool Split, bool Pdl, bool Pub>() {
        if constexpr (Pdl) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(kThr), 0, stream},
                causal_conv_ragged_kernel<V8, WF32, Split, true, Pub>, xp, weight, cu_seqlens,
                arena_base, src_offsets, dst_offsets, v.state_field_offset, out, v.channels,
                v.width, v.batch, tile, v.apply_silu));
        } else {
            causal_conv_ragged_kernel<V8, WF32, Split, false, Pub>
                <<<grid, kThr, 0, stream>>>(xp, weight, cu_seqlens, arena_base, src_offsets,
                                            dst_offsets, v.state_field_offset, out, v.channels,
                                            v.width, v.batch, tile, v.apply_silu);
            CUDA_CHECK(cudaGetLastError());
        }
        if constexpr (!Pub) {
            const dim3 pub_grid(static_cast<unsigned>(c_blocks), static_cast<unsigned>(v.batch));
            CUDA_CHECK(pdl::launch_dependent(
                {pub_grid, dim3(kThr), 0, stream}, causal_conv_ragged_publish_state_kernel<V8>, xp,
                cu_seqlens, arena_base, src_offsets, dst_offsets, v.state_field_offset, v.channels,
                v.batch));
        }
    };

    const auto d_pub = [&]<bool V8, bool WF32, bool Split, bool Pdl>() {
        if (multi_tile) dispatch.template operator()<V8, WF32, Split, Pdl, false>();
        else dispatch.template operator()<V8, WF32, Split, Pdl, true>();
    };
    const auto d_pdl = [&]<bool V8, bool WF32, bool Split>() {
        if (v.pdl_dependent) d_pub.template operator()<V8, WF32, Split, true>();
        else d_pub.template operator()<V8, WF32, Split, false>();
    };
    const auto d_split = [&]<bool V8, bool WF32>() {
        if (v.is_split) d_pdl.template operator()<V8, WF32, true>();
        else d_pdl.template operator()<V8, WF32, false>();
    };
    const auto d_wf = [&]<bool V8>() {
        if (v.weight_is_fp32) d_split.template operator()<V8, true>();
        else d_split.template operator()<V8, false>();
    };
    if (vec8) d_wf.template operator()<true>();
    else d_wf.template operator()<false>();
}

} // namespace ninfer::ops::sm12x::linear_attn
