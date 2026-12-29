#include "cuda_bridge.h"
#include "ninfer/ops/elementwise.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/packet_emit.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

inline unsigned grid_for_1d(std::int64_t items, int block = 256) noexcept {
    const std::int64_t raw = (items + block - 1) / block;
    return static_cast<unsigned>(std::min<std::int64_t>(raw, 65535));
}

__device__ __forceinline__ float silu_dev(float g) {
    const float e = __expf(-fabsf(g));
    return g >= 0.0F ? __fdividef(g, 1.0F + e) : __fdividef(g * e, 1.0F + e);
}

__device__ __forceinline__ float sigmoid_dev(float g) {
    const float e = __expf(-fabsf(g));
    return g >= 0.0F ? __fdividef(1.0F, 1.0F + e) : __fdividef(e, 1.0F + e);
}

__device__ __forceinline__ float swiglu_dev(float g, float u, float clamp_limit) {
    if (clamp_limit > 0.0F) {
        g = fminf(g, clamp_limit);
        u = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    }
    return silu_dev(g) * u;
}

// -----------------------------------------------------------------------------
// 1. residual_add
// -----------------------------------------------------------------------------
template <bool UnitScale>
__global__ void residual_add_vec8_kernel(const uint4* __restrict__ y, uint4* __restrict__ x,
                                         std::int64_t vecs, float scale) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 yv = y[i];
        const uint4 xv = x[i];
        auto add_pair  = [&](std::uint32_t xb, std::uint32_t yb) -> std::uint32_t {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            const float2 yf = common::bf16x2_bits_to_float2(yb);
            if constexpr (UnitScale) {
                return common::pack_bf16x2(xf.x + yf.x, xf.y + yf.y);
            } else {
                return common::pack_bf16x2(fmaf(scale, yf.x, xf.x), fmaf(scale, yf.y, xf.y));
            }
        };
        x[i] = make_uint4(add_pair(xv.x, yv.x), add_pair(xv.y, yv.y), add_pair(xv.z, yv.z),
                          add_pair(xv.w, yv.w));
    }
}

__global__ void residual_add_scalar_kernel(const __nv_bfloat16* __restrict__ y,
                                           __nv_bfloat16* __restrict__ x, std::int64_t n,
                                           float scale) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float xv = __bfloat162float(x[i]);
        const float yv = __bfloat162float(y[i]);
        x[i]           = __float2bfloat16_rn(fmaf(scale, yv, xv));
    }
}

// -----------------------------------------------------------------------------
// 2. scaled_residual_add
// -----------------------------------------------------------------------------
template <bool Fp32Gamma>
__global__ void scaled_residual_add_vec8_kernel(const uint4* __restrict__ res,
                                                const uint4* __restrict__ upd,
                                                const void* __restrict__ gamma,
                                                uint4* __restrict__ out, int vecs_per_row,
                                                std::int64_t total_vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total_vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int col  = static_cast<int>(i % vecs_per_row);
        const uint4 rv = res[i];
        const uint4 uv = upd[i];
        float g[8];
        if constexpr (Fp32Gamma) {
            const float4 g0 = reinterpret_cast<const float4*>(gamma)[col * 2];
            const float4 g1 = reinterpret_cast<const float4*>(gamma)[col * 2 + 1];
            g[0] = g0.x; g[1] = g0.y; g[2] = g0.z; g[3] = g0.w;
            g[4] = g1.x; g[5] = g1.y; g[6] = g1.z; g[7] = g1.w;
        } else {
            const uint4 gv = reinterpret_cast<const uint4*>(gamma)[col];
            const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
            const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
            const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
            const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
            g[0] = g0.x; g[1] = g0.y; g[2] = g1.x; g[3] = g1.y;
            g[4] = g2.x; g[5] = g2.y; g[6] = g3.x; g[7] = g3.y;
        }
        auto step = [&](std::uint32_t rb, std::uint32_t ub, float g0, float g1) -> std::uint32_t {
            const float2 rf = common::bf16x2_bits_to_float2(rb);
            const float2 uf = common::bf16x2_bits_to_float2(ub);
            const float s0  = __bfloat162float(__float2bfloat16_rn(uf.x * g0));
            const float s1  = __bfloat162float(__float2bfloat16_rn(uf.y * g1));
            return common::pack_bf16x2(rf.x + s0, rf.y + s1);
        };
        out[i] = make_uint4(step(rv.x, uv.x, g[0], g[1]), step(rv.y, uv.y, g[2], g[3]),
                            step(rv.z, uv.z, g[4], g[5]), step(rv.w, uv.w, g[6], g[7]));
    }
}

template <bool Fp32Gamma>
__global__ void scaled_residual_add_scalar_kernel(const __nv_bfloat16* __restrict__ res,
                                                  const __nv_bfloat16* __restrict__ upd,
                                                  const void* __restrict__ gamma,
                                                  __nv_bfloat16* __restrict__ out, int d,
                                                  std::int64_t total) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int col = static_cast<int>(i % d);
        const float g = Fp32Gamma ? static_cast<const float*>(gamma)[col]
                                  : __bfloat162float(static_cast<const __nv_bfloat16*>(gamma)[col]);
        const float s = __bfloat162float(__float2bfloat16_rn(__bfloat162float(upd[i]) * g));
        out[i]        = __float2bfloat16_rn(__bfloat162float(res[i]) + s);
    }
}

// -----------------------------------------------------------------------------
// 3. add_bias
// -----------------------------------------------------------------------------
__global__ void add_bias_vec8_kernel(const uint4* __restrict__ bias, uint4* __restrict__ x,
                                     int vecs_per_row, std::int64_t total_vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total_vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 bv = bias[static_cast<int>(i % vecs_per_row)];
        const uint4 xv = x[i];
        auto add2      = [&](std::uint32_t xb, std::uint32_t bb) {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            const float2 bf = common::bf16x2_bits_to_float2(bb);
            return common::pack_bf16x2(xf.x + bf.x, xf.y + bf.y);
        };
        x[i] = make_uint4(add2(xv.x, bv.x), add2(xv.y, bv.y), add2(xv.z, bv.z), add2(xv.w, bv.w));
    }
}

__global__ void add_bias_scalar_kernel(const __nv_bfloat16* __restrict__ bias,
                                       __nv_bfloat16* __restrict__ x, int d, std::int64_t total) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) +
                                   __bfloat162float(bias[static_cast<int>(i % d)]));
    }
}

// -----------------------------------------------------------------------------
// 4. silu_mul (contiguous vec8 + general strided) & silu_mul_to_packet (zero-BF16-roundtrip!)
// -----------------------------------------------------------------------------
__global__ void silu_mul_vec8_kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up,
                                     uint4* __restrict__ out, std::int64_t vecs,
                                     float clamp_limit) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 gv = gate[i];
        const uint4 uv = up[i];
        auto pair_op   = [&](std::uint32_t gb, std::uint32_t ub) {
            const float2 gf = common::bf16x2_bits_to_float2(gb);
            const float2 uf = common::bf16x2_bits_to_float2(ub);
            return common::pack_bf16x2(swiglu_dev(gf.x, uf.x, clamp_limit),
                                       swiglu_dev(gf.y, uf.y, clamp_limit));
        };
        out[i] = make_uint4(pair_op(gv.x, uv.x), pair_op(gv.y, uv.y), pair_op(gv.z, uv.z),
                            pair_op(gv.w, uv.w));
    }
}

struct Stride4D {
    std::int32_t ne[4];
    std::size_t nb[4];
};

__global__ void silu_mul_strided_kernel(const std::uint8_t* __restrict__ gate, Stride4D g_st,
                                        const std::uint8_t* __restrict__ up, Stride4D u_st,
                                        __nv_bfloat16* __restrict__ out, std::int64_t total,
                                        float clamp_limit) {
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        std::int64_t rem = idx;
        const std::int64_t i0 = rem % g_st.ne[0]; rem /= g_st.ne[0];
        const std::int64_t i1 = rem % g_st.ne[1]; rem /= g_st.ne[1];
        const std::int64_t i2 = rem % g_st.ne[2]; rem /= g_st.ne[2];
        const std::int64_t i3 = rem;
        const std::size_t g_off = i0 * g_st.nb[0] + i1 * g_st.nb[1] + i2 * g_st.nb[2] + i3 * g_st.nb[3];
        const std::size_t u_off = i0 * u_st.nb[0] + i1 * u_st.nb[1] + i2 * u_st.nb[2] + i3 * u_st.nb[3];
        const float gf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(gate + g_off));
        const float uf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(up + u_off));
        out[idx]       = __float2bfloat16_rn(swiglu_dev(gf, uf, clamp_limit));
    }
}

// Fused SwiGLU -> FP8_ROW_A8 (single CTA per token, 256 threads)
template <bool WriteBf16>
__global__ __launch_bounds__(256, 2) void silu_mul_to_fp8_row_kernel(
    const __nv_bfloat16* __restrict__ gate, std::size_t g_col_stride,
    const __nv_bfloat16* __restrict__ up, std::size_t u_col_stride,
    std::uint8_t* __restrict__ codes, float* __restrict__ scales,
    __nv_bfloat16* __restrict__ bf16_out, int k, float clamp_limit) {
    __shared__ float warp_maxima[8];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int vecs  = k >> 3;

    const auto* g_row = reinterpret_cast<const uint4*>(
        reinterpret_cast<const std::uint8_t*>(gate) + static_cast<std::size_t>(token) * g_col_stride);
    const auto* u_row = reinterpret_cast<const uint4*>(
        reinterpret_cast<const std::uint8_t*>(up) + static_cast<std::size_t>(token) * u_col_stride);
    auto* c_row = reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(token) * k);
    auto* b_row = WriteBf16 ? reinterpret_cast<uint4*>(bf16_out + static_cast<std::int64_t>(token) * k)
                            : nullptr;

    float amax = 0.0F;
    for (int idx = tid; idx < vecs; idx += 256) {
        const uint4 gv = g_row[idx];
        const uint4 uv = u_row[idx];
        const float2 g0 = common::bf16x2_bits_to_float2(gv.x), u0 = common::bf16x2_bits_to_float2(uv.x);
        const float2 g1 = common::bf16x2_bits_to_float2(gv.y), u1 = common::bf16x2_bits_to_float2(uv.y);
        const float2 g2 = common::bf16x2_bits_to_float2(gv.z), u2 = common::bf16x2_bits_to_float2(uv.z);
        const float2 g3 = common::bf16x2_bits_to_float2(gv.w), u3 = common::bf16x2_bits_to_float2(uv.w);
        const float v0 = swiglu_dev(g0.x, u0.x, clamp_limit), v1 = swiglu_dev(g0.y, u0.y, clamp_limit);
        const float v2 = swiglu_dev(g1.x, u1.x, clamp_limit), v3 = swiglu_dev(g1.y, u1.y, clamp_limit);
        const float v4 = swiglu_dev(g2.x, u2.x, clamp_limit), v5 = swiglu_dev(g2.y, u2.y, clamp_limit);
        const float v6 = swiglu_dev(g3.x, u3.x, clamp_limit), v7 = swiglu_dev(g3.y, u3.y, clamp_limit);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        if constexpr (WriteBf16) {
            b_row[idx] = make_uint4(common::pack_bf16x2(v0, v1), common::pack_bf16x2(v2, v3),
                                    common::pack_bf16x2(v4, v5), common::pack_bf16x2(v6, v7));
        }
    }
    amax = common::warp_max(amax);
    if (lane == 0) { warp_maxima[warp] = amax; }
    __syncthreads();
    if (warp == 0) {
        amax = lane < 8 ? warp_maxima[lane] : 0.0F;
        amax = common::warp_max(amax);
        if (lane == 0) { token_scale = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F; }
    }
    __syncthreads();
    const float sc  = token_scale;
    const float inv = sc > 0.0F ? 1.0F / sc : 0.0F;
    for (int idx = tid; idx < vecs; idx += 256) {
        const uint4 gv = g_row[idx];
        const uint4 uv = u_row[idx];
        const float2 g0 = common::bf16x2_bits_to_float2(gv.x), u0 = common::bf16x2_bits_to_float2(uv.x);
        const float2 g1 = common::bf16x2_bits_to_float2(gv.y), u1 = common::bf16x2_bits_to_float2(uv.y);
        const float2 g2 = common::bf16x2_bits_to_float2(gv.z), u2 = common::bf16x2_bits_to_float2(uv.z);
        const float2 g3 = common::bf16x2_bits_to_float2(gv.w), u3 = common::bf16x2_bits_to_float2(uv.w);
        const std::uint32_t q0 = __nv_cvt_float2_to_fp8x2(
            make_float2(swiglu_dev(g0.x, u0.x, clamp_limit) * inv,
                        swiglu_dev(g0.y, u0.y, clamp_limit) * inv),
            __NV_SATFINITE, __NV_E4M3);
        const std::uint32_t q1 = __nv_cvt_float2_to_fp8x2(
            make_float2(swiglu_dev(g1.x, u1.x, clamp_limit) * inv,
                        swiglu_dev(g1.y, u1.y, clamp_limit) * inv),
            __NV_SATFINITE, __NV_E4M3);
        const std::uint32_t q2 = __nv_cvt_float2_to_fp8x2(
            make_float2(swiglu_dev(g2.x, u2.x, clamp_limit) * inv,
                        swiglu_dev(g2.y, u2.y, clamp_limit) * inv),
            __NV_SATFINITE, __NV_E4M3);
        const std::uint32_t q3 = __nv_cvt_float2_to_fp8x2(
            make_float2(swiglu_dev(g3.x, u3.x, clamp_limit) * inv,
                        swiglu_dev(g3.y, u3.y, clamp_limit) * inv),
            __NV_SATFINITE, __NV_E4M3);
        c_row[idx] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
    }
    if (tid == 0) { scales[token] = sc; }
}

// Fused SwiGLU -> MXFP8_A8 (single pass, 4 threads per 32-element group, ZERO BF16 roundtrip)
template <bool WriteBf16>
__global__ void silu_mul_to_mxfp8_kernel(const __nv_bfloat16* __restrict__ gate,
                                         std::size_t g_col_stride,
                                         const __nv_bfloat16* __restrict__ up,
                                         std::size_t u_col_stride,
                                         std::uint8_t* __restrict__ codes,
                                         std::uint8_t* __restrict__ scales,
                                         __nv_bfloat16* __restrict__ bf16_out, int k,
                                         int total_groups, float clamp_limit) {
    const int groups_per_tok = k / 32;
    const int group = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x)) / 4;
    const int part = static_cast<int>(threadIdx.x) & 3;
    if (group >= total_groups) { return; }
    const int tok    = group / groups_per_tok;
    const int g_in_t = group - tok * groups_per_tok;
    const int d0     = g_in_t * 32 + part * 8;

    const auto* gp = reinterpret_cast<const __nv_bfloat16*>(
        reinterpret_cast<const std::uint8_t*>(gate) + static_cast<std::size_t>(tok) * g_col_stride) + d0;
    const auto* up_p = reinterpret_cast<const __nv_bfloat16*>(
        reinterpret_cast<const std::uint8_t*>(up) + static_cast<std::size_t>(tok) * u_col_stride) + d0;
    const uint4 gv = common::load_vec<uint4>(gp);
    const uint4 uv = common::load_vec<uint4>(up_p);
    const unsigned gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const unsigned uw[4] = {uv.x, uv.y, uv.z, uv.w};

    float vals[8];
    float maximum = 0.0F;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 gf = common::bf16x2_bits_to_float2(gw[p]);
        const float2 uf = common::bf16x2_bits_to_float2(uw[p]);
        vals[2 * p]     = swiglu_dev(gf.x, uf.x, clamp_limit);
        vals[2 * p + 1] = swiglu_dev(gf.y, uf.y, clamp_limit);
        maximum         = fmaxf(maximum, fmaxf(fabsf(vals[2 * p]), fabsf(vals[2 * p + 1])));
    }
    if constexpr (WriteBf16) {
        const uint4 bv = make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                    common::pack_bf16x2(vals[2], vals[3]),
                                    common::pack_bf16x2(vals[4], vals[5]),
                                    common::pack_bf16x2(vals[6], vals[7]));
        common::store_vec(bf16_out + static_cast<std::int64_t>(tok) * k + d0, bv);
    }
    const unsigned mask = __activemask();
    maximum             = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 1, 4));
    maximum             = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 2, 4));
    const auto sc       = common::fp8_ue8m0_scale(maximum);
    unsigned q[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        q[p] = common::fp8_quant_code2(vals[2 * p], vals[2 * p + 1], sc.inverse_scale);
    }
    common::store_vec(codes + static_cast<std::int64_t>(group) * 32 + part * 8,
                      make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16)));
    if (part == 0) { scales[group] = sc.scale; }
}

// Fused SwiGLU -> FP8_BLOCK_A8 (single pass, 16 threads per 128-element K-block)
template <bool WriteBf16>
__global__ __launch_bounds__(256, 4) void silu_mul_to_fp8_block_kernel(
    const __nv_bfloat16* __restrict__ gate, std::size_t g_col_stride,
    const __nv_bfloat16* __restrict__ up, std::size_t u_col_stride,
    std::uint8_t* __restrict__ codes, float* __restrict__ scales,
    __nv_bfloat16* __restrict__ bf16_out, int tokens, int k, int total_tokens, int token_offset,
    float clamp_limit) {
    __shared__ float s_scales[16];
    const int sublane    = static_cast<int>(threadIdx.x) & 15;
    const int hw         = static_cast<int>(threadIdx.x) >> 4;
    const int kb         = static_cast<int>(blockIdx.x);
    const int token_base = static_cast<int>(blockIdx.y) * 16;
    const int token      = token_base + hw;
    const bool active    = token < tokens;

    float vals[8]{};
    float amax = 0.0F;
    if (active) {
        const int g_tok  = token_offset + token;
        const int d0     = kb * 128 + sublane * 8;
        const auto* gp   = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const std::uint8_t*>(gate) + static_cast<std::size_t>(g_tok) * g_col_stride) + d0;
        const auto* up_p = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const std::uint8_t*>(up) + static_cast<std::size_t>(g_tok) * u_col_stride) + d0;
        const uint4 gv = common::load_vec<uint4>(gp);
        const uint4 uv = common::load_vec<uint4>(up_p);
        const unsigned gw[4] = {gv.x, gv.y, gv.z, gv.w};
        const unsigned uw[4] = {uv.x, uv.y, uv.z, uv.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = common::bf16x2_bits_to_float2(gw[p]);
            const float2 uf = common::bf16x2_bits_to_float2(uw[p]);
            vals[2 * p]     = swiglu_dev(gf.x, uf.x, clamp_limit);
            vals[2 * p + 1] = swiglu_dev(gf.y, uf.y, clamp_limit);
            amax            = fmaxf(amax, fmaxf(fabsf(vals[2 * p]), fabsf(vals[2 * p + 1])));
        }
        if constexpr (WriteBf16) {
            const uint4 bv = make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                        common::pack_bf16x2(vals[2], vals[3]),
                                        common::pack_bf16x2(vals[4], vals[5]),
                                        common::pack_bf16x2(vals[6], vals[7]));
            common::store_vec(bf16_out + static_cast<std::int64_t>(g_tok) * k + d0, bv);
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));
    if (active) {
        const float sc  = amax > 0.0F ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
        const float inv = sc > 0.0F ? 1.0F / sc : 0.0F;
        const std::uint32_t q0 = __nv_cvt_float2_to_fp8x2(make_float2(vals[0] * inv, vals[1] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint32_t q1 = __nv_cvt_float2_to_fp8x2(make_float2(vals[2] * inv, vals[3] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint32_t q2 = __nv_cvt_float2_to_fp8x2(make_float2(vals[4] * inv, vals[5] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint32_t q3 = __nv_cvt_float2_to_fp8x2(make_float2(vals[6] * inv, vals[7] * inv), __NV_SATFINITE, __NV_E4M3);
        const int g_tok = token_offset + token;
        common::store_vec(codes + static_cast<std::int64_t>(g_tok) * k + kb * 128 + sublane * 8,
                          make_uint2(q0 | (q1 << 16), q2 | (q3 << 16)));
        if (sublane == 0) { s_scales[hw] = sc; }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int out_tok = token_base + static_cast<int>(threadIdx.x);
        if (out_tok < tokens) {
            scales[static_cast<std::int64_t>(kb) * total_tokens + token_offset + out_tok] =
                s_scales[threadIdx.x];
        }
    }
}

// Fused SwiGLU -> NVFP4_A4 (single pass, 1 thread per 16-element group, RowMajor/Tiled128/Tiled256)
template <int TileTokens, bool WriteBf16>
__global__ __launch_bounds__(256, 2) void silu_mul_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate, std::size_t g_col_stride,
    const __nv_bfloat16* __restrict__ up, std::size_t u_col_stride,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ bf16_out, int k, int tokens, float input_scale, float clamp_limit) {
    const int groups_per_row     = k >> 4;
    const int code_bytes_per_row = k >> 1;
    const std::int64_t task =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total_tasks = static_cast<std::int64_t>(tokens) * groups_per_row;
    if (task >= total_tasks) { return; }

    const int tok   = static_cast<int>(task / groups_per_row);
    const int group = static_cast<int>(task - static_cast<std::int64_t>(tok) * groups_per_row);
    const int d0    = group * 16;

    const auto* gp = reinterpret_cast<const __nv_bfloat16*>(
        reinterpret_cast<const std::uint8_t*>(gate) + static_cast<std::size_t>(tok) * g_col_stride) + d0;
    const auto* up_p = reinterpret_cast<const __nv_bfloat16*>(
        reinterpret_cast<const std::uint8_t*>(up) + static_cast<std::size_t>(tok) * u_col_stride) + d0;

    const uint4 gv0 = common::load_vec<uint4>(gp);
    const uint4 gv1 = common::load_vec<uint4>(gp + 8);
    const uint4 uv0 = common::load_vec<uint4>(up_p);
    const uint4 uv1 = common::load_vec<uint4>(up_p + 8);
    const unsigned gw[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
    const unsigned uw[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};

    float vals[16];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 gf = common::bf16x2_bits_to_float2(gw[p]);
        const float2 uf = common::bf16x2_bits_to_float2(uw[p]);
        vals[2 * p]     = swiglu_dev(gf.x, uf.x, clamp_limit);
        vals[2 * p + 1] = swiglu_dev(gf.y, uf.y, clamp_limit);
    }
    if constexpr (WriteBf16) {
        common::store_vec(bf16_out + static_cast<std::int64_t>(tok) * k + d0,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
        common::store_vec(bf16_out + static_cast<std::int64_t>(tok) * k + d0 + 8,
                          make_uint4(common::pack_bf16x2(vals[8], vals[9]),
                                     common::pack_bf16x2(vals[10], vals[11]),
                                     common::pack_bf16x2(vals[12], vals[13]),
                                     common::pack_bf16x2(vals[14], vals[15])));
    }
    const auto q = cuda_detail::quantize_nvfp4_k16_regs(vals, input_scale);
    common::store_vec(codes + static_cast<std::int64_t>(tok) * code_bytes_per_row + group * 8,
                      make_uint2(q.codes_lo, q.codes_hi));
    if constexpr (TileTokens > 1) {
        scales[cuda_detail::nvfp4_tiled_scale_offset<TileTokens>(tok, group, groups_per_row)] = q.scale;
    } else {
        scales[static_cast<std::int64_t>(tok) * groups_per_row + group] = q.scale;
    }
}

// -----------------------------------------------------------------------------
// 5. sigmoid_mul, gelu, logit_softcap, cast, sum_contributions, scalar/positions
// -----------------------------------------------------------------------------
__global__ void sigmoid_mul_vec8_kernel(const uint4* __restrict__ gate, uint4* __restrict__ x,
                                        std::int64_t vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 gv = gate[i];
        const uint4 xv = x[i];
        auto pair_op   = [&](std::uint32_t xb, std::uint32_t gb) {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            const float2 gf = common::bf16x2_bits_to_float2(gb);
            return common::pack_bf16x2(xf.x * sigmoid_dev(gf.x), xf.y * sigmoid_dev(gf.y));
        };
        x[i] = make_uint4(pair_op(xv.x, gv.x), pair_op(xv.y, gv.y), pair_op(xv.z, gv.z),
                          pair_op(xv.w, gv.w));
    }
}

__global__ void sigmoid_mul_scalar_kernel(const __nv_bfloat16* __restrict__ gate,
                                          __nv_bfloat16* __restrict__ x, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * sigmoid_dev(__bfloat162float(gate[i])));
    }
}

template <GeluMode Mode>
__device__ __forceinline__ float gelu_dev(float z) {
    if constexpr (Mode == GeluMode::Exact) {
        return 0.5F * z * (1.0F + erff(z * 0.70710678118654752440F));
    } else {
        constexpr float kSqrt2OverPi = 0.79788456080286535588F;
        return 0.5F * z * (1.0F + tanhf(kSqrt2OverPi * fmaf(0.044715F * z * z, z, z)));
    }
}

template <GeluMode Mode>
__global__ void gelu_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ out,
                                 std::int64_t vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 xv = x[i];
        auto pair_op   = [&](std::uint32_t xb) {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            return common::pack_bf16x2(gelu_dev<Mode>(xf.x), gelu_dev<Mode>(xf.y));
        };
        out[i] = make_uint4(pair_op(xv.x), pair_op(xv.y), pair_op(xv.z), pair_op(xv.w));
    }
}

template <GeluMode Mode>
__global__ void gelu_scalar_kernel(const __nv_bfloat16* __restrict__ x,
                                   __nv_bfloat16* __restrict__ out, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(gelu_dev<Mode>(__bfloat162float(x[i])));
    }
}

__device__ __forceinline__ float relu_dev(float z) { return z < 0.0F ? 0.0F : z; }

__global__ void relu_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ out,
                                 std::int64_t vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 xv = x[i];
        auto pair_op   = [&](std::uint32_t xb) {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            return common::pack_bf16x2(relu_dev(xf.x), relu_dev(xf.y));
        };
        out[i] = make_uint4(pair_op(xv.x), pair_op(xv.y), pair_op(xv.z), pair_op(xv.w));
    }
}

__global__ void relu_scalar_kernel(const __nv_bfloat16* __restrict__ x,
                                   __nv_bfloat16* __restrict__ out, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(relu_dev(__bfloat162float(x[i])));
    }
}

__global__ void logit_softcap_bf16_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ out,
                                               std::int64_t vecs, float softcap,
                                               float inv_softcap) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 xv = x[i];
        auto pair_op   = [&](std::uint32_t xb) {
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            return common::pack_bf16x2(softcap * tanhf(xf.x * inv_softcap),
                                       softcap * tanhf(xf.y * inv_softcap));
        };
        out[i] = make_uint4(pair_op(xv.x), pair_op(xv.y), pair_op(xv.z), pair_op(xv.w));
    }
}

__global__ void logit_softcap_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ x,
                                                 __nv_bfloat16* __restrict__ out, std::int64_t n,
                                                 float softcap, float inv_softcap) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(softcap * tanhf(__bfloat162float(x[i]) * inv_softcap));
    }
}

__global__ void logit_softcap_f32_vec4_kernel(const float4* __restrict__ x, float4* __restrict__ out,
                                              std::int64_t vecs, float softcap, float inv_softcap) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = x[i];
        out[i]         = make_float4(softcap * tanhf(v.x * inv_softcap),
                                     softcap * tanhf(v.y * inv_softcap),
                                     softcap * tanhf(v.z * inv_softcap),
                                     softcap * tanhf(v.w * inv_softcap));
    }
}

__global__ void logit_softcap_f32_scalar_kernel(const float* __restrict__ x, float* __restrict__ out,
                                                std::int64_t n, float softcap, float inv_softcap) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = softcap * tanhf(x[i] * inv_softcap);
    }
}

template <class SrcT, class DstT>
__device__ __forceinline__ DstT cast_elem(SrcT v) {
    float f = 0.0F;
    if constexpr (std::is_same_v<SrcT, float>) f = v;
    else if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) f = __bfloat162float(v);
    else f = __half2float(v);

    if constexpr (std::is_same_v<DstT, float>) return f;
    else if constexpr (std::is_same_v<DstT, __nv_bfloat16>) return __float2bfloat16_rn(f);
    else return __float2half_rn(f);
}

template <class SrcT, class DstT>
__global__ void cast_kernel(const SrcT* __restrict__ src, DstT* __restrict__ dst, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = cast_elem<SrcT, DstT>(src[i]);
    }
}

__global__ void cast_f32_to_bf16_vec4_kernel(const float4* __restrict__ src,
                                             uint2* __restrict__ dst, std::int64_t vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = src[i];
        dst[i]         = make_uint2(common::pack_bf16x2(v.x, v.y), common::pack_bf16x2(v.z, v.w));
    }
}

__global__ void cast_bf16_to_f32_vec4_kernel(const uint2* __restrict__ src,
                                             float4* __restrict__ dst, std::int64_t vecs) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vecs; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint2 v   = src[i];
        const float2 lo = common::bf16x2_bits_to_float2(v.x);
        const float2 hi = common::bf16x2_bits_to_float2(v.y);
        dst[i]          = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
}

struct ContribPtrs {
    const float* ptr[4]{};
};

template <int Count, bool HasRes, bool HasMask>
__global__ void sum_contributions_kernel(ContribPtrs c, const __nv_bfloat16* __restrict__ res,
                                         __nv_bfloat16* __restrict__ dst,
                                         const std::int32_t* __restrict__ valid_cols, int d,
                                         int tokens_per_row, std::int64_t total) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        if constexpr (HasMask) {
            const std::int64_t tok = i / d;
            const int row          = static_cast<int>(tok / tokens_per_row);
            const int col          = static_cast<int>(tok - static_cast<std::int64_t>(row) * tokens_per_row);
            if (col >= valid_cols[row]) {
                dst[i] = HasRes ? res[i] : __float2bfloat16_rn(0.0F);
                continue;
            }
        }
        float sum = 0.0F;
#pragma unroll
        for (int k = 0; k < Count; ++k) { sum += c.ptr[k][i]; }
        if constexpr (HasRes) { sum += __bfloat162float(res[i]); }
        dst[i] = __float2bfloat16_rn(sum);
    }
}

__global__ void set_i32_scalar_kernel(std::int32_t* dst, std::int32_t val) { *dst = val; }
__global__ void assign_i32_scalar_kernel(const std::int32_t* src, std::int32_t* dst) { *dst = *src; }
__global__ void add_i32_scalars_kernel(const std::int32_t* a, const std::int32_t* b, std::int32_t* dst) {
    *dst = *a + *b;
}
__global__ void inc_i32_scalar_kernel(std::int32_t* s) { *s += 1; }
__global__ void inc_i64_scalar_kernel(std::int64_t* s) { *s += 1; }
__global__ void fill_i32_positions_kernel(std::int32_t* pos, std::int32_t start, std::int32_t n) {
    for (std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int32_t>(gridDim.x) * blockDim.x) {
        pos[i] = start + i;
    }
}
__global__ void offset_i32_positions_kernel(const std::int32_t* src, const std::int32_t* delta,
                                            std::int32_t* dst, std::int32_t n) {
    const std::int32_t d = *delta;
    for (std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int32_t>(gridDim.x) * blockDim.x) {
        dst[i] = src[i] + d;
    }
}

} // namespace

void residual_add(const Tensor& y, Tensor& x, const ExecutionView& exec, float scale) {
    if (!exec.valid()) { throw std::invalid_argument("residual_add: invalid ExecutionView"); }
    common::validate_residual_add(y, x, scale, exec.device_id());
    const std::int64_t n = common::tensor_numel(x);
    if (n == 0) { return; }
    if ((n % 8) == 0 && common::is_aligned_ptr(y.data, 16) && common::is_aligned_ptr(x.data, 16)) {
        const std::int64_t vecs = n / 8;
        if (scale == 1.0F) {
            residual_add_vec8_kernel<true><<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(y.data), static_cast<uint4*>(x.data), vecs, 1.0F);
        } else {
            residual_add_vec8_kernel<false><<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(y.data), static_cast<uint4*>(x.data), vecs, scale);
        }
    } else {
        residual_add_scalar_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(y.data), static_cast<__nv_bfloat16*>(x.data), n, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

void scaled_residual_add(const Tensor& residual, const Tensor& update, const Tensor& gamma,
                         Tensor& residual_out, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("scaled_residual_add: invalid ExecutionView"); }
    common::validate_scaled_residual_add(residual, update, gamma, residual_out, exec.device_id());
    const std::int64_t n = common::tensor_numel(residual);
    if (n == 0) { return; }
    const int d             = residual.ne[0];
    const bool fp32_gamma   = gamma.dtype == DType::FP32;
    const bool can_vec      = (d % 8) == 0 && common::is_aligned_ptr(residual.data, 16) &&
                              common::is_aligned_ptr(update.data, 16) &&
                              common::is_aligned_ptr(residual_out.data, 16) &&
                              common::is_aligned_ptr(gamma.data, 16);
    if (can_vec) {
        const std::int64_t vecs = n / 8;
        if (fp32_gamma) {
            scaled_residual_add_vec8_kernel<true><<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(residual.data), static_cast<const uint4*>(update.data),
                gamma.data, static_cast<uint4*>(residual_out.data), d / 8, vecs);
        } else {
            scaled_residual_add_vec8_kernel<false><<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(residual.data), static_cast<const uint4*>(update.data),
                gamma.data, static_cast<uint4*>(residual_out.data), d / 8, vecs);
        }
    } else {
        if (fp32_gamma) {
            scaled_residual_add_scalar_kernel<true><<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(residual.data),
                static_cast<const __nv_bfloat16*>(update.data), gamma.data,
                static_cast<__nv_bfloat16*>(residual_out.data), d, n);
        } else {
            scaled_residual_add_scalar_kernel<false><<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(residual.data),
                static_cast<const __nv_bfloat16*>(update.data), gamma.data,
                static_cast<__nv_bfloat16*>(residual_out.data), d, n);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void add_bias(const Tensor& bias, Tensor& x, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("add_bias: invalid ExecutionView"); }
    common::validate_add_bias(bias, x, exec.device_id());
    const std::int64_t n = common::tensor_numel(x);
    if (n == 0) { return; }
    const int d = x.ne[0];
    if ((d % 8) == 0 && common::is_aligned_ptr(bias.data, 16) && common::is_aligned_ptr(x.data, 16)) {
        const std::int64_t vecs = n / 8;
        add_bias_vec8_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint4*>(bias.data), static_cast<uint4*>(x.data), d / 8, vecs);
    } else {
        add_bias_scalar_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(bias.data), static_cast<__nv_bfloat16*>(x.data), d, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul(const Tensor& gate, const Tensor& up, Tensor& out, const ExecutionView& exec,
              float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("silu_mul: invalid ExecutionView"); }
    common::validate_silu_mul(gate, up, out, clamp_limit, exec.device_id());
    const std::int64_t n = common::tensor_numel(out);
    if (n == 0) { return; }
    if (gate.is_contiguous() && up.is_contiguous() && (n % 8) == 0 &&
        common::is_aligned_ptr(gate.data, 16) && common::is_aligned_ptr(up.data, 16) &&
        common::is_aligned_ptr(out.data, 16)) {
        const std::int64_t vecs = n / 8;
        silu_mul_vec8_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint4*>(gate.data), static_cast<const uint4*>(up.data),
            static_cast<uint4*>(out.data), vecs, clamp_limit);
    } else {
        Stride4D gs{}, us{};
        for (int i = 0; i < 4; ++i) {
            gs.ne[i] = gate.ne[i]; gs.nb[i] = gate.nb[i];
            us.ne[i] = up.ne[i];   us.nb[i] = up.nb[i];
        }
        silu_mul_strided_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const std::uint8_t*>(gate.data), gs,
            static_cast<const std::uint8_t*>(up.data), us,
            static_cast<__nv_bfloat16*>(out.data), n, clamp_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul_to_packet(const Tensor& gate, const Tensor& up, const ActivationPacketPlan& plan,
                        ActivationPacket& out_packet, const ExecutionView& exec,
                        SiluMulPacketOptions opts) {
    if (!exec.valid()) { throw std::invalid_argument("silu_mul_to_packet: invalid ExecutionView"); }
    common::check_nonneg_finite(opts.clamp_limit, "clamp_limit", "silu_mul_to_packet");
    if (gate.dtype != DType::BF16 || up.dtype != DType::BF16 || !common::same_shape(gate, up)) {
        throw std::invalid_argument("silu_mul_to_packet: gate and up must be matching BF16");
    }
    common::check_device_tensor(gate, "gate", exec.device_id(), "silu_mul_to_packet", false);
    common::check_device_tensor(up, "up", exec.device_id(), "silu_mul_to_packet", false);
    if (gate.ne[2] != 1 || gate.ne[3] != 1 || gate.nb[0] != 2 || up.nb[0] != 2) {
        throw std::invalid_argument("silu_mul_to_packet: gate and up must be 2D [K, T] with contiguous features");
    }
    const std::int32_t k      = gate.ne[0];
    const std::int32_t tokens = gate.ne[1];
    const auto tgt = cuda_detail::bind_fused_packet_target(
        plan, out_packet, k, tokens, opts.write_bf16, exec.device_id(), "silu_mul_to_packet");

    if (tgt.runtime_kind == common::kPktTagBf16Alias || tgt.runtime_kind == common::kPktTagBf16Copy) {
        silu_mul(gate, up, out_packet.bf16_view, exec, opts.clamp_limit);
        return;
    }

    const bool write_bf16 = tgt.bf16_out != nullptr;
    const auto* gp        = static_cast<const __nv_bfloat16*>(gate.data);
    const auto* up_p      = static_cast<const __nv_bfloat16*>(up.data);
    const std::size_t gcs = gate.nb[1];
    const std::size_t ucs = up.nb[1];

    if (tgt.runtime_kind == common::kPktTagFp8RowA8) {
        if (write_bf16) {
            silu_mul_to_fp8_row_kernel<true><<<static_cast<unsigned>(tokens), 256, 0, cuda_stream_of(exec)>>>(
                gp, gcs, up_p, ucs, tgt.codes, static_cast<float*>(tgt.scales), tgt.bf16_out, k,
                opts.clamp_limit);
        } else {
            silu_mul_to_fp8_row_kernel<false><<<static_cast<unsigned>(tokens), 256, 0, cuda_stream_of(exec)>>>(
                gp, gcs, up_p, ucs, tgt.codes, static_cast<float*>(tgt.scales), nullptr, k,
                opts.clamp_limit);
        }
    } else if (tgt.runtime_kind == common::kPktTagMxfp8A8) {
        const int total_groups = (k / 32) * tokens;
        const unsigned blocks  = static_cast<unsigned>(common::div_up(total_groups, 64));
        if (write_bf16) {
            silu_mul_to_mxfp8_kernel<true><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                gp, gcs, up_p, ucs, tgt.codes, static_cast<std::uint8_t*>(tgt.scales), tgt.bf16_out,
                k, total_groups, opts.clamp_limit);
        } else {
            silu_mul_to_mxfp8_kernel<false><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                gp, gcs, up_p, ucs, tgt.codes, static_cast<std::uint8_t*>(tgt.scales), nullptr, k,
                total_groups, opts.clamp_limit);
        }
    } else if (tgt.runtime_kind == common::kPktTagFp8BlockA8) {
        common::for_each_token_slice(tokens, 16, [&](int offset, int count) {
            const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>((count + 15) / 16));
            if (write_bf16) {
                silu_mul_to_fp8_block_kernel<true><<<grid, 256, 0, cuda_stream_of(exec)>>>(
                    gp, gcs, up_p, ucs, tgt.codes, static_cast<float*>(tgt.scales), tgt.bf16_out,
                    count, k, tokens, offset, opts.clamp_limit);
            } else {
                silu_mul_to_fp8_block_kernel<false><<<grid, 256, 0, cuda_stream_of(exec)>>>(
                    gp, gcs, up_p, ucs, tgt.codes, static_cast<float*>(tgt.scales), nullptr, count,
                    k, tokens, offset, opts.clamp_limit);
            }
        });
    } else if (cuda_detail::is_nvfp4_packet_kind(tgt.runtime_kind)) {
        const std::int64_t tasks = static_cast<std::int64_t>(tokens) * (k / 16);
        const unsigned blocks    = static_cast<unsigned>((tasks + 255) / 256);
        auto launch_nvfp4        = [&]<int TileT>() {
            if (write_bf16) {
                silu_mul_to_nvfp4_kernel<TileT, true><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                    gp, gcs, up_p, ucs, tgt.codes, static_cast<std::uint8_t*>(tgt.scales),
                    tgt.bf16_out, k, tokens, tgt.nvfp4_input_scale, opts.clamp_limit);
            } else {
                silu_mul_to_nvfp4_kernel<TileT, false><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                    gp, gcs, up_p, ucs, tgt.codes, static_cast<std::uint8_t*>(tgt.scales), nullptr,
                    k, tokens, tgt.nvfp4_input_scale, opts.clamp_limit);
            }
        };
        if (tgt.runtime_kind == cuda_detail::kPktTagNvfp4Tiled128) launch_nvfp4.template operator()<128>();
        else if (tgt.runtime_kind == cuda_detail::kPktTagNvfp4Tiled256) launch_nvfp4.template operator()<256>();
        else launch_nvfp4.template operator()<1>();
        cuda_detail::zero_nvfp4_pad_scales(tgt.runtime_kind, static_cast<std::uint8_t*>(tgt.scales),
                                           tokens, tgt.padded_tokens, k, cuda_stream_of(exec));
    } else {
        throw std::invalid_argument("silu_mul_to_packet: unknown ActivationPacket encoding tag");
    }
    CUDA_CHECK(cudaGetLastError());
}

void sigmoid_mul(const Tensor& gate, Tensor& x, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("sigmoid_mul: invalid ExecutionView"); }
    common::validate_sigmoid_mul(gate, x, exec.device_id());
    const std::int64_t n = common::tensor_numel(x);
    if (n == 0) { return; }
    if ((n % 8) == 0 && common::is_aligned_ptr(gate.data, 16) && common::is_aligned_ptr(x.data, 16)) {
        const std::int64_t vecs = n / 8;
        sigmoid_mul_vec8_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint4*>(gate.data), static_cast<uint4*>(x.data), vecs);
    } else {
        sigmoid_mul_scalar_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(x.data), n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gelu(const Tensor& x, Tensor& out, GeluMode mode, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("gelu: invalid ExecutionView"); }
    common::validate_gelu(x, out, exec.device_id());
    const std::int64_t n = common::tensor_numel(x);
    if (n == 0) { return; }
    const bool vec8 =
        (n % 8) == 0 && common::is_aligned_ptr(x.data, 16) && common::is_aligned_ptr(out.data, 16);
    if (vec8) {
        const std::int64_t vecs = n / 8;
        if (mode == GeluMode::Exact) {
            gelu_vec8_kernel<GeluMode::Exact><<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(x.data), static_cast<uint4*>(out.data), vecs);
        } else {
            gelu_vec8_kernel<GeluMode::Tanh><<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(x.data), static_cast<uint4*>(out.data), vecs);
        }
    } else {
        if (mode == GeluMode::Exact) {
            gelu_scalar_kernel<GeluMode::Exact><<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), n);
        } else {
            gelu_scalar_kernel<GeluMode::Tanh><<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), n);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void relu(const Tensor& x, Tensor& out, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("relu: invalid ExecutionView"); }
    common::validate_relu(x, out, exec.device_id());
    const std::int64_t n = common::tensor_numel(x);
    if (n == 0) { return; }
    if ((n % 8) == 0 && common::is_aligned_ptr(x.data, 16) && common::is_aligned_ptr(out.data, 16)) {
        const std::int64_t vecs = n / 8;
        relu_vec8_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint4*>(x.data), static_cast<uint4*>(out.data), vecs);
    } else {
        relu_scalar_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void logit_softcap(const Tensor& x, float softcap, Tensor& out, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("logit_softcap: invalid ExecutionView"); }
    common::validate_logit_softcap(x, softcap, out, exec.device_id());
    const std::int64_t n = common::tensor_numel(x);
    if (n == 0) { return; }
    const float inv_s = 1.0F / softcap;
    if (x.dtype == DType::BF16) {
        if ((n % 8) == 0 && common::is_aligned_ptr(x.data, 16) && common::is_aligned_ptr(out.data, 16)) {
            const std::int64_t vecs = n / 8;
            logit_softcap_bf16_vec8_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const uint4*>(x.data), static_cast<uint4*>(out.data), vecs, softcap,
                inv_s);
        } else {
            logit_softcap_bf16_scalar_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), n,
                softcap, inv_s);
        }
    } else {
        if ((n % 4) == 0 && common::is_aligned_ptr(x.data, 16) && common::is_aligned_ptr(out.data, 16)) {
            const std::int64_t vecs = n / 4;
            logit_softcap_f32_vec4_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const float4*>(x.data), static_cast<float4*>(out.data), vecs, softcap,
                inv_s);
        } else {
            logit_softcap_f32_scalar_kernel<<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const float*>(x.data), static_cast<float*>(out.data), n, softcap, inv_s);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void cast(const Tensor& src, Tensor& dst, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("cast: invalid ExecutionView"); }
    common::validate_cast(src, dst, exec.device_id());
    const std::int64_t n = common::tensor_numel(src);
    if (n == 0) { return; }
    if (src.dtype == dst.dtype) {
        CUDA_CHECK(cudaMemcpyAsync(dst.data, src.data,
                                   static_cast<std::size_t>(n) * dtype_size(src.dtype),
                                   cudaMemcpyDeviceToDevice, cuda_stream_of(exec)));
        return;
    }
    if (src.dtype == DType::FP32 && dst.dtype == DType::BF16 && (n % 4) == 0 &&
        common::is_aligned_ptr(src.data, 16) && common::is_aligned_ptr(dst.data, 8)) {
        const std::int64_t vecs = n / 4;
        cast_f32_to_bf16_vec4_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const float4*>(src.data), static_cast<uint2*>(dst.data), vecs);
    } else if (src.dtype == DType::BF16 && dst.dtype == DType::FP32 && (n % 4) == 0 &&
               common::is_aligned_ptr(src.data, 8) && common::is_aligned_ptr(dst.data, 16)) {
        const std::int64_t vecs = n / 4;
        cast_bf16_to_f32_vec4_kernel<<<grid_for_1d(vecs), 256, 0, cuda_stream_of(exec)>>>(
            static_cast<const uint2*>(src.data), static_cast<float4*>(dst.data), vecs);
    } else {
        auto launch = [&]<class S, class D>() {
            cast_kernel<S, D><<<grid_for_1d(n), 256, 0, cuda_stream_of(exec)>>>(
                static_cast<const S*>(src.data), static_cast<D*>(dst.data), n);
        };
        if (src.dtype == DType::FP32 && dst.dtype == DType::BF16) launch.template operator()<float, __nv_bfloat16>();
        else if (src.dtype == DType::FP32 && dst.dtype == DType::FP16) launch.template operator()<float, __half>();
        else if (src.dtype == DType::BF16 && dst.dtype == DType::FP32) launch.template operator()<__nv_bfloat16, float>();
        else if (src.dtype == DType::BF16 && dst.dtype == DType::FP16) launch.template operator()<__nv_bfloat16, __half>();
        else if (src.dtype == DType::FP16 && dst.dtype == DType::FP32) launch.template operator()<__half, float>();
        else if (src.dtype == DType::FP16 && dst.dtype == DType::BF16) launch.template operator()<__half, __nv_bfloat16>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void sum_contributions(std::span<const Tensor> contributions, const Tensor* residual,
                       Tensor& destination, const Tensor& valid_columns,
                       std::int32_t tokens_per_row, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("sum_contributions: invalid ExecutionView"); }
    common::validate_sum_contributions(contributions, residual, destination, valid_columns,
                                       tokens_per_row, exec.device_id());
    const std::int64_t total = common::tensor_numel(destination);
    ContribPtrs ptrs{};
    for (std::size_t i = 0; i < contributions.size(); ++i) {
        ptrs.ptr[i] = static_cast<const float*>(contributions[i].data);
    }
    const auto* res_ptr  = residual ? static_cast<const __nv_bfloat16*>(residual->data) : nullptr;
    const auto* mask_ptr = valid_columns.data != nullptr && common::tensor_numel(valid_columns) > 0
                               ? static_cast<const std::int32_t*>(valid_columns.data)
                               : nullptr;
    auto dispatch        = [&]<int C>() {
        if (res_ptr && mask_ptr) {
            sum_contributions_kernel<C, true, true><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                ptrs, res_ptr, static_cast<__nv_bfloat16*>(destination.data), mask_ptr,
                destination.ne[0], tokens_per_row, total);
        } else if (res_ptr) {
            sum_contributions_kernel<C, true, false><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                ptrs, res_ptr, static_cast<__nv_bfloat16*>(destination.data), nullptr,
                destination.ne[0], tokens_per_row, total);
        } else if (mask_ptr) {
            sum_contributions_kernel<C, false, true><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                ptrs, nullptr, static_cast<__nv_bfloat16*>(destination.data), mask_ptr,
                destination.ne[0], tokens_per_row, total);
        } else {
            sum_contributions_kernel<C, false, false><<<grid_for_1d(total), 256, 0, cuda_stream_of(exec)>>>(
                ptrs, nullptr, static_cast<__nv_bfloat16*>(destination.data), nullptr,
                destination.ne[0], tokens_per_row, total);
        }
    };
    switch (contributions.size()) {
    case 1: dispatch.template operator()<1>(); break;
    case 2: dispatch.template operator()<2>(); break;
    case 3: dispatch.template operator()<3>(); break;
    case 4: dispatch.template operator()<4>(); break;
    default: throw std::invalid_argument("sum_contributions: unsupported count");
    }
    CUDA_CHECK(cudaGetLastError());
}

void set_i32_scalar(Tensor& destination, std::int32_t value, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("set_i32_scalar: invalid ExecutionView"); }
    common::check_contiguous_dtype(destination, DType::I32, "destination", exec.device_id(),
                                   "set_i32_scalar", false);
    if (common::tensor_numel(destination) != 1) {
        throw std::invalid_argument("set_i32_scalar: requires 1 element");
    }
    set_i32_scalar_kernel<<<1, 1, 0, cuda_stream_of(exec)>>>(
        static_cast<std::int32_t*>(destination.data), value);
    CUDA_CHECK(cudaGetLastError());
}

void assign_i32_scalar(const Tensor& source, Tensor& destination, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("assign_i32_scalar: invalid ExecutionView"); }
    common::check_contiguous_dtype(source, DType::I32, "source", exec.device_id(),
                                   "assign_i32_scalar", false);
    common::check_contiguous_dtype(destination, DType::I32, "destination", exec.device_id(),
                                   "assign_i32_scalar", false);
    if (common::tensor_numel(source) != 1 || common::tensor_numel(destination) != 1) {
        throw std::invalid_argument("assign_i32_scalar: requires 1 element");
    }
    common::check_disjoint(source, destination, "source and destination", "assign_i32_scalar");
    assign_i32_scalar_kernel<<<1, 1, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(source.data),
        static_cast<std::int32_t*>(destination.data));
    CUDA_CHECK(cudaGetLastError());
}

void add_i32_scalars(const Tensor& lhs, const Tensor& rhs, Tensor& destination,
                     const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("add_i32_scalars: invalid ExecutionView"); }
    common::check_contiguous_dtype(lhs, DType::I32, "lhs", exec.device_id(), "add_i32_scalars", false);
    common::check_contiguous_dtype(rhs, DType::I32, "rhs", exec.device_id(), "add_i32_scalars", false);
    common::check_contiguous_dtype(destination, DType::I32, "destination", exec.device_id(),
                                   "add_i32_scalars", false);
    if (common::tensor_numel(lhs) != 1 || common::tensor_numel(rhs) != 1 ||
        common::tensor_numel(destination) != 1) {
        throw std::invalid_argument("add_i32_scalars: requires 1 element");
    }
    common::check_disjoint(lhs, destination, "lhs and destination", "add_i32_scalars");
    common::check_disjoint(rhs, destination, "rhs and destination", "add_i32_scalars");
    add_i32_scalars_kernel<<<1, 1, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(lhs.data), static_cast<const std::int32_t*>(rhs.data),
        static_cast<std::int32_t*>(destination.data));
    CUDA_CHECK(cudaGetLastError());
}

void increment_i32_scalar(Tensor& scalar, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("increment_i32_scalar: invalid ExecutionView"); }
    common::check_contiguous_dtype(scalar, DType::I32, "scalar", exec.device_id(),
                                   "increment_i32_scalar", false);
    if (common::tensor_numel(scalar) != 1) {
        throw std::invalid_argument("increment_i32_scalar: requires 1 element");
    }
    inc_i32_scalar_kernel<<<1, 1, 0, cuda_stream_of(exec)>>>(static_cast<std::int32_t*>(scalar.data));
    CUDA_CHECK(cudaGetLastError());
}

void increment_i64_scalar(Tensor& scalar, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("increment_i64_scalar: invalid ExecutionView"); }
    common::check_contiguous_dtype(scalar, DType::I64, "scalar", exec.device_id(),
                                   "increment_i64_scalar", false);
    if (common::tensor_numel(scalar) != 1) {
        throw std::invalid_argument("increment_i64_scalar: requires 1 element");
    }
    inc_i64_scalar_kernel<<<1, 1, 0, cuda_stream_of(exec)>>>(static_cast<std::int64_t*>(scalar.data));
    CUDA_CHECK(cudaGetLastError());
}

void fill_i32_positions(Tensor& positions, std::int32_t start, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("fill_i32_positions: invalid ExecutionView"); }
    common::check_contiguous_dtype(positions, DType::I32, "positions", exec.device_id(),
                                   "fill_i32_positions", false);
    if (positions.ne[1] != 1 || positions.ne[2] != 1 || positions.ne[3] != 1) {
        throw std::invalid_argument("fill_i32_positions: must be 1D [T]");
    }
    if (start < 0) { throw std::invalid_argument("fill_i32_positions: negative start"); }
    fill_i32_positions_kernel<<<grid_for_1d(positions.ne[0]), 256, 0, cuda_stream_of(exec)>>>(
        static_cast<std::int32_t*>(positions.data), start, positions.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void offset_i32_positions(const Tensor& source, const Tensor& delta, Tensor& destination,
                          const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("offset_i32_positions: invalid ExecutionView"); }
    common::check_contiguous_dtype(source, DType::I32, "source", exec.device_id(),
                                   "offset_i32_positions", false);
    common::check_contiguous_dtype(delta, DType::I32, "delta", exec.device_id(),
                                   "offset_i32_positions", false);
    common::check_contiguous_dtype(destination, DType::I32, "destination", exec.device_id(),
                                   "offset_i32_positions", false);
    if (source.ne[1] != 1 || source.ne[2] != 1 || source.ne[3] != 1 ||
        !common::same_shape(source, destination) || common::tensor_numel(delta) != 1) {
        throw std::invalid_argument("offset_i32_positions: invalid shapes");
    }
    common::check_disjoint_or_exact_alias(source, destination, "source and destination",
                                          "offset_i32_positions");
    common::check_disjoint(delta, destination, "delta and destination", "offset_i32_positions");
    offset_i32_positions_kernel<<<grid_for_1d(source.ne[0]), 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(source.data),
        static_cast<const std::int32_t*>(delta.data),
        static_cast<std::int32_t*>(destination.data), source.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
