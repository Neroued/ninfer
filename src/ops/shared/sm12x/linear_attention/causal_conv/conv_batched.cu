#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/causal_conv/launch.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

struct OutPtrs {
    __nv_bfloat16* out0;
    __nv_bfloat16* out1;
    __nv_bfloat16* out2;
    std::int32_t c0;
    std::int32_t c1;
    std::int32_t c2;
};

__device__ __forceinline__ float apply_act(float v, bool apply_silu) {
    return apply_silu ? common::silu(v) : v;
}

template <bool WeightFp32>
__device__ __forceinline__ void load_weight_8(float (&dst)[8], const void* weight,
                                              std::int64_t offset) {
    if constexpr (WeightFp32) {
        const auto* p  = static_cast<const float*>(weight) + offset;
        const float4 a = common::load_vec<float4>(p);
        const float4 b = common::load_vec<float4>(p + 4);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        load_bf16_8(dst, static_cast<const __nv_bfloat16*>(weight) + offset);
    }
}

template <bool WeightFp32>
__device__ __forceinline__ float load_weight_1(const void* weight, std::int64_t offset) {
    if constexpr (WeightFp32) {
        return static_cast<const float*>(weight)[offset];
    } else {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[offset]);
    }
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_8(const OutPtrs& out, std::int64_t col,
                                            std::int32_t c_base, std::int32_t channels, uint4 vec) {
    if constexpr (!IsSplit) {
        common::store_vec(out.out0 + col * channels + c_base, vec);
    } else {
        const std::int32_t s1 = out.c0;
        const std::int32_t s2 = out.c0 + out.c1;
        if (c_base + 8 <= s1) {
            common::store_vec(out.out0 + col * out.c0 + c_base, vec);
        } else if (c_base >= s1 && c_base + 8 <= s2) {
            common::store_vec(out.out1 + col * out.c1 + (c_base - s1), vec);
        } else if (c_base >= s2) {
            common::store_vec(out.out2 + col * out.c2 + (c_base - s2), vec);
        } else {
            const auto* elems = reinterpret_cast<const __nv_bfloat16*>(&vec);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::int32_t ch = c_base + i;
                if (ch < s1) {
                    out.out0[col * out.c0 + ch] = elems[i];
                } else if (ch < s2) {
                    out.out1[col * out.c1 + (ch - s1)] = elems[i];
                } else {
                    out.out2[col * out.c2 + (ch - s2)] = elems[i];
                }
            }
        }
    }
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_1(const OutPtrs& out, std::int64_t col, std::int32_t ch,
                                            std::int32_t channels, __nv_bfloat16 val) {
    if constexpr (!IsSplit) {
        out.out0[col * channels + ch] = val;
    } else {
        const std::int32_t s1 = out.c0;
        const std::int32_t s2 = out.c0 + out.c1;
        if (ch < s1) {
            out.out0[col * out.c0 + ch] = val;
        } else if (ch < s2) {
            out.out1[col * out.c1 + (ch - s1)] = val;
        } else {
            out.out2[col * out.c2 + (ch - s2)] = val;
        }
    }
}

__device__ __forceinline__ uint4 pack_8_act(const float (&vals)[8], bool apply_silu) {
    return {
        common::pack_bf16x2(apply_act(vals[0], apply_silu), apply_act(vals[1], apply_silu)),
        common::pack_bf16x2(apply_act(vals[2], apply_silu), apply_act(vals[3], apply_silu)),
        common::pack_bf16x2(apply_act(vals[4], apply_silu), apply_act(vals[5], apply_silu)),
        common::pack_bf16x2(apply_act(vals[6], apply_silu), apply_act(vals[7], apply_silu)),
    };
}

// 128-bit vectorized Batched Update / Record kernel (8 channels per thread, PDL-aware).
// Handles arbitrary W>=1, B>=1, masked valid_columns, zero-init kInvalidStateOffset, in-place & CoW.
template <bool WeightFp32, bool IsSplit, bool IsRecord, bool PdlDependent, int BlockThreads = 256>
__global__ __launch_bounds__(BlockThreads, 2) void conv_batched_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ weight,
    const std::byte* arena_base, std::size_t state_field_offset,
    const std::int64_t* __restrict__ src_offsets, const std::int64_t* __restrict__ dst_offsets,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* __restrict__ conv_record,
    OutPtrs out, std::int32_t channels, std::int32_t width, std::int32_t batch, bool apply_silu) {
    const std::int32_t c_base = (static_cast<std::int32_t>(blockIdx.x) * blockDim.x +
                                 static_cast<std::int32_t>(threadIdx.x)) *
                                8;
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.y);
    if (c_base >= channels || b >= batch) { return; }

    if constexpr (PdlDependent) { pdl::wait_for_dependencies(); }

    const std::int32_t valid = valid_columns ? valid_columns[b] : width;
    const std::int64_t col0  = static_cast<std::int64_t>(b) * width;
    if (valid <= 0) {
        const uint4 zero{0, 0, 0, 0};
        for (std::int32_t t = 0; t < width; ++t) {
            store_out_8<IsSplit>(out, col0 + t, c_base, channels, zero);
        }
        return;
    }

    float w0[8], w1[8], w2[8], w3[8];
    load_weight_8<WeightFp32>(w0, weight, c_base);
    load_weight_8<WeightFp32>(w1, weight, static_cast<std::int64_t>(channels) + c_base);
    load_weight_8<WeightFp32>(w2, weight, static_cast<std::int64_t>(2) * channels + c_base);
    load_weight_8<WeightFp32>(w3, weight, static_cast<std::int64_t>(3) * channels + c_base);

    const std::int64_t src_off = src_offsets[b];
    float s0[8], s1[8], s2[8];
    uint4 s1_bits{0, 0, 0, 0}, s2_bits{0, 0, 0, 0};
    if (is_valid_state_offset(src_off)) {
        const auto* st_in = reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                   state_field_offset);
        load_bf16_8(s0, st_in + c_base);
        s1_bits = load_bf16_8(s1, st_in + static_cast<std::int64_t>(channels) + c_base);
        s2_bits = load_bf16_8(s2, st_in + static_cast<std::int64_t>(2) * channels + c_base);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] = s1[i] = s2[i] = 0.0F; }
    }

    uint4 s0_bits{0, 0, 0, 0};
    for (std::int32_t t = 0; t < valid; ++t) {
        float cur[8];
        const uint4 cur_bits = load_bf16_8(cur, x + (col0 + t) * channels + c_base);
        if constexpr (IsRecord) {
            store_uint4_streaming(conv_record + (col0 + t) * channels + c_base, cur_bits);
        }
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(w3[i], cur[i], fmaf(w2[i], s2[i], fmaf(w1[i], s1[i], w0[i] * s0[i])));
            s0[i]  = s1[i];
            s1[i]  = s2[i];
            s2[i]  = cur[i];
        }
        s0_bits = s1_bits;
        s1_bits = s2_bits;
        s2_bits = cur_bits;
        store_out_8<IsSplit>(out, col0 + t, c_base, channels, pack_8_act(acc, apply_silu));
    }
    if constexpr (!IsRecord) {
        const std::int64_t dst_off = dst_offsets[b];
        auto* st_out =
            reinterpret_cast<__nv_bfloat16*>(const_cast<std::byte*>(arena_base) + dst_off +
                                             state_field_offset);
        common::store_vec(st_out + c_base, s0_bits);
        common::store_vec(st_out + static_cast<std::int64_t>(channels) + c_base, s1_bits);
        common::store_vec(st_out + static_cast<std::int64_t>(2) * channels + c_base, s2_bits);
    }
    if (valid < width) {
        const uint4 zero{0, 0, 0, 0};
        for (std::int32_t t = valid; t < width; ++t) {
            store_out_8<IsSplit>(out, col0 + t, c_base, channels, zero);
        }
    }
}

// Parallel-in-time Record kernel (IsRecord=true, width>1): st_in is read-only so all W tokens
// compute concurrently across grid.y (e.g. C=8192, W=8, B=1 -> 128 CTAs instead of 4 serial CTAs).
template <bool WeightFp32, bool IsSplit, bool PdlDependent>
__global__ __launch_bounds__(64, 4) void conv_batched_vec8_record_par_t_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ weight,
    const std::byte* arena_base, std::size_t state_field_offset,
    const std::int64_t* __restrict__ src_offsets, const std::int32_t* __restrict__ valid_columns,
    __nv_bfloat16* __restrict__ conv_record, OutPtrs out, std::int32_t channels,
    std::int32_t width, std::int32_t batch, bool apply_silu) {
    const std::int32_t c_base =
        (static_cast<std::int32_t>(blockIdx.x) * 64 + static_cast<std::int32_t>(threadIdx.x)) * 8;
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.z);
    if (c_base >= channels || t >= width || b >= batch) { return; }

    if constexpr (PdlDependent) { pdl::wait_for_dependencies(); }

    const std::int32_t valid = valid_columns ? valid_columns[b] : width;
    const std::int64_t col   = static_cast<std::int64_t>(b) * width + t;
    if (t >= valid) {
        store_out_8<IsSplit>(out, col, c_base, channels, uint4{0, 0, 0, 0});
        return;
    }

    float w0[8], w1[8], w2[8], w3[8];
    load_weight_8<WeightFp32>(w0, weight, c_base);
    load_weight_8<WeightFp32>(w1, weight, static_cast<std::int64_t>(channels) + c_base);
    load_weight_8<WeightFp32>(w2, weight, static_cast<std::int64_t>(2) * channels + c_base);
    load_weight_8<WeightFp32>(w3, weight, static_cast<std::int64_t>(3) * channels + c_base);

    const std::int64_t col0    = static_cast<std::int64_t>(b) * width;
    const std::int64_t src_off = src_offsets[b];
    const auto* st_in          = is_valid_state_offset(src_off)
                                     ? reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                              state_field_offset)
                                     : nullptr;

    auto load_tap = [&](std::int32_t rel, float (&dst)[8]) {
        if (rel >= 0) {
            load_bf16_8(dst, x + (col0 + rel) * channels + c_base);
        } else if (st_in != nullptr) {
            load_bf16_8(dst, st_in + static_cast<std::int64_t>(3 + rel) * channels + c_base);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { dst[i] = 0.0F; }
        }
    };

    float p0[8], p1[8], p2[8], cur[8];
    load_tap(t - 3, p0);
    load_tap(t - 2, p1);
    load_tap(t - 1, p2);
    const uint4 cur_bits = load_bf16_8(cur, x + col * channels + c_base);
    store_uint4_streaming(conv_record + col * channels + c_base, cur_bits);

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(w3[i], cur[i], fmaf(w2[i], p2[i], fmaf(w1[i], p1[i], w0[i] * p0[i])));
    }
    store_out_8<IsSplit>(out, col, c_base, channels, pack_8_act(acc, apply_silu));
}

// Scalar fallback for odd channel counts (C % 8 != 0) or < 16B alignment.
template <bool WeightFp32, bool IsSplit, bool IsRecord, bool PdlDependent>
__global__ __launch_bounds__(256, 2) void conv_batched_scalar_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ weight,
    const std::byte* arena_base, std::size_t state_field_offset,
    const std::int64_t* __restrict__ src_offsets, const std::int64_t* __restrict__ dst_offsets,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* __restrict__ conv_record,
    OutPtrs out, std::int32_t channels, std::int32_t width, std::int32_t batch, bool apply_silu) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) * blockDim.x +
                           static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t b = static_cast<std::int32_t>(blockIdx.y);
    if (c >= channels || b >= batch) { return; }

    if constexpr (PdlDependent) { pdl::wait_for_dependencies(); }

    const std::int32_t valid = valid_columns ? valid_columns[b] : width;
    const std::int64_t col0  = static_cast<std::int64_t>(b) * width;
    if (valid <= 0) {
        for (std::int32_t t = 0; t < width; ++t) {
            store_out_1<IsSplit>(out, col0 + t, c, channels, __float2bfloat16(0.0F));
        }
        return;
    }

    const float w0 = load_weight_1<WeightFp32>(weight, c);
    const float w1 = load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(channels) + c);
    const float w2 = load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(2) * channels + c);
    const float w3 = load_weight_1<WeightFp32>(weight, static_cast<std::int64_t>(3) * channels + c);

    const std::int64_t src_off = src_offsets[b];
    __nv_bfloat16 b0 = __float2bfloat16(0.0F), b1 = __float2bfloat16(0.0F),
                  b2 = __float2bfloat16(0.0F);
    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F;
    if (is_valid_state_offset(src_off)) {
        const auto* st_in = reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                   state_field_offset);
        b0 = st_in[c];
        b1 = st_in[static_cast<std::int64_t>(channels) + c];
        b2 = st_in[static_cast<std::int64_t>(2) * channels + c];
        s0 = __bfloat162float(b0);
        s1 = __bfloat162float(b1);
        s2 = __bfloat162float(b2);
    }

    for (std::int32_t t = 0; t < valid; ++t) {
        const __nv_bfloat16 xb = x[(col0 + t) * channels + c];
        const float xf         = __bfloat162float(xb);
        if constexpr (IsRecord) { conv_record[(col0 + t) * channels + c] = xb; }
        const float acc = fmaf(w3, xf, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
        store_out_1<IsSplit>(out, col0 + t, c, channels,
                             __float2bfloat16_rn(apply_act(acc, apply_silu)));
        b0 = b1; b1 = b2; b2 = xb;
        s0 = s1; s1 = s2; s2 = xf;
    }
    if constexpr (!IsRecord) {
        const std::int64_t dst_off = dst_offsets[b];
        auto* st_out =
            reinterpret_cast<__nv_bfloat16*>(const_cast<std::byte*>(arena_base) + dst_off +
                                             state_field_offset);
        st_out[c]                                        = b0;
        st_out[static_cast<std::int64_t>(channels) + c]  = b1;
        st_out[static_cast<std::int64_t>(2) * channels + c] = b2;
    }
    for (std::int32_t t = valid; t < width; ++t) {
        store_out_1<IsSplit>(out, col0 + t, c, channels, __float2bfloat16(0.0F));
    }
}

bool is_aligned16(const void* p) noexcept {
    return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

bool can_use_vec8(const void* x, const void* w, const void* s0, const void* s1,
                  const CausalConvOutputDesc& out, std::int32_t channels) noexcept {
    if ((channels & 7) != 0) { return false; }
    if (!is_aligned16(x) || !is_aligned16(w) || !is_aligned16(s0) || !is_aligned16(s1) ||
        !is_aligned16(out.out0)) {
        return false;
    }
    if (out.is_split) {
        if (((out.c0 & 7) != 0) || ((out.c1 & 7) != 0) || ((out.c2 & 7) != 0) ||
            !is_aligned16(out.out1) || !is_aligned16(out.out2)) {
            return false;
        }
    }
    return true;
}

template <class Kernel, class... Args>
void submit_maybe_pdl(bool pdl_dep, dim3 grid, dim3 block, cudaStream_t stream, Kernel kernel,
                      Args&&... args) {
    if (pdl_dep) {
        CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream}, kernel,
                                         std::forward<Args>(args)...));
    } else {
        kernel<<<grid, block, 0, stream>>>(std::forward<Args>(args)...);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void launch_causal_conv_batched(const void* x, const void* weight, const std::byte* arena_base,
                                const std::int64_t* src_offsets, const std::int64_t* dst_offsets,
                                const std::int32_t* valid_columns, void* conv_record,
                                const CausalConvOutputDesc& out,
                                const common::ValidatedCausalConv& v, cudaStream_t stream) {
    const bool is_record = conv_record != nullptr;
    // Check 16B alignment of arena_base + state_field_offset as well as x/weight/conv_record.
    const bool state_16b =
        ((reinterpret_cast<std::uintptr_t>(arena_base) + v.state_field_offset) & 15U) == 0U;
    const bool vec8 =
        state_16b && can_use_vec8(x, weight, conv_record, nullptr, out, v.channels);
    const OutPtrs op{static_cast<__nv_bfloat16*>(out.out0), static_cast<__nv_bfloat16*>(out.out1),
                     static_cast<__nv_bfloat16*>(out.out2), out.c0, out.c1, out.c2};
    const int c_threads = vec8 ? (v.channels / 8) : v.channels;
    const bool par_t    = vec8 && is_record && v.width > 1;
    const bool small_ctas =
        vec8 && !par_t && (static_cast<std::int64_t>(common::div_up(c_threads, 256)) * v.batch < 32);
    const dim3 block(256);
    const dim3 grid(common::div_up(c_threads, 256), static_cast<unsigned>(v.batch));

    const auto dispatch = [&]<bool W, bool S, bool R, bool P>() {
        if (par_t) {
            if constexpr (R) {
                const dim3 pgrid(common::div_up(c_threads, 64), static_cast<unsigned>(v.width),
                                 static_cast<unsigned>(v.batch));
                submit_maybe_pdl(P, pgrid, dim3(64), stream,
                                 conv_batched_vec8_record_par_t_kernel<W, S, P>,
                                 static_cast<const __nv_bfloat16*>(x), weight, arena_base,
                                 v.state_field_offset, src_offsets, valid_columns,
                                 static_cast<__nv_bfloat16*>(conv_record), op, v.channels, v.width,
                                 v.batch, v.apply_silu);
            }
        } else if (vec8 && small_ctas) {
            const dim3 sgrid(common::div_up(c_threads, 64), static_cast<unsigned>(v.batch));
            submit_maybe_pdl(P, sgrid, dim3(64), stream, conv_batched_vec8_kernel<W, S, R, P, 64>,
                             static_cast<const __nv_bfloat16*>(x), weight, arena_base,
                             v.state_field_offset, src_offsets, dst_offsets, valid_columns,
                             static_cast<__nv_bfloat16*>(conv_record), op, v.channels, v.width,
                             v.batch, v.apply_silu);
        } else if (vec8) {
            submit_maybe_pdl(P, grid, block, stream, conv_batched_vec8_kernel<W, S, R, P, 256>,
                             static_cast<const __nv_bfloat16*>(x), weight, arena_base,
                             v.state_field_offset, src_offsets, dst_offsets, valid_columns,
                             static_cast<__nv_bfloat16*>(conv_record), op, v.channels, v.width,
                             v.batch, v.apply_silu);
        } else {
            submit_maybe_pdl(P, grid, block, stream, conv_batched_scalar_kernel<W, S, R, P>,
                             static_cast<const __nv_bfloat16*>(x), weight, arena_base,
                             v.state_field_offset, src_offsets, dst_offsets, valid_columns,
                             static_cast<__nv_bfloat16*>(conv_record), op, v.channels, v.width,
                             v.batch, v.apply_silu);
        }
    };
    const auto d3 = [&]<bool W, bool S, bool R>() {
        if (v.pdl_dependent) dispatch.template operator()<W, S, R, true>();
        else dispatch.template operator()<W, S, R, false>();
    };
    const auto d2 = [&]<bool W, bool S>() {
        if (is_record) d3.template operator()<W, S, true>();
        else d3.template operator()<W, S, false>();
    };
    const auto d1 = [&]<bool W>() {
        if (v.is_split) d2.template operator()<W, true>();
        else d2.template operator()<W, false>();
    };
    if (v.weight_is_fp32) d1.template operator()<true>();
    else d1.template operator()<false>();
}

} // namespace ninfer::ops::sm12x::linear_attn
