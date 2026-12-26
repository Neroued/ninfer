#include "shared/sm12x/linear/grouped/grouped_common.cuh"

#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace ninfer::ops::sm12x::grouped {
namespace {

// ============================================================================
// 1. FP8_ROW A16 & A8 Decode GEMV / SIMT (T = 1..6, arbitrary N_g, K_g, T)
// ============================================================================

template <Cache Policy>
__device__ __forceinline__ uint4 load_u4_fp8(const void* p) {
    if constexpr (Policy == Cache::ca) {
        return common::load_vec<uint4>(p);
    } else {
        return __ldcg(reinterpret_cast<const uint4*>(p));
    }
}

__device__ __forceinline__ void decode_fp8x8_row(uint2 packed, float (&w)[8]) {
    const unsigned b0 = common::fp8_e4m3x2_to_bf16x2_bits(packed.x & 0xFFFFu);
    const unsigned b1 = common::fp8_e4m3x2_to_bf16x2_bits(packed.x >> 16);
    const unsigned b2 = common::fp8_e4m3x2_to_bf16x2_bits(packed.y & 0xFFFFu);
    const unsigned b3 = common::fp8_e4m3x2_to_bf16x2_bits(packed.y >> 16);
    const float2 f0   = common::bf16x2_bits_to_float2(b0);
    const float2 f1   = common::bf16x2_bits_to_float2(b1);
    const float2 f2   = common::bf16x2_bits_to_float2(b2);
    const float2 f3   = common::bf16x2_bits_to_float2(b3);
    w[0]              = f0.x;
    w[1]              = f0.y;
    w[2]              = f1.x;
    w[3]              = f1.y;
    w[4]              = f2.x;
    w[5]              = f2.y;
    w[6]              = f3.x;
    w[7]              = f3.y;
}

__device__ __forceinline__ void mac_fp8_a16_x8(const float (&w)[8], uint4 xv, float& a0, float& a1) {
    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
    a0              = fmaf(w[0], x0.x, a0);
    a1              = fmaf(w[1], x0.y, a1);
    a0              = fmaf(w[2], x1.x, a0);
    a1              = fmaf(w[3], x1.y, a1);
    a0              = fmaf(w[4], x2.x, a0);
    a1              = fmaf(w[5], x2.y, a1);
    a0              = fmaf(w[6], x3.x, a0);
    a1              = fmaf(w[7], x3.y, a1);
}

__device__ __forceinline__ void mac_fp8_a8_x8(const float (&w)[8], uint2 xv, float& a0, float& a1) {
    float xf[8];
    decode_fp8x8_row(xv, xf);
    a0 = fmaf(w[0], xf[0], a0);
    a1 = fmaf(w[1], xf[1], a1);
    a0 = fmaf(w[2], xf[2], a0);
    a1 = fmaf(w[3], xf[3], a1);
    a0 = fmaf(w[4], xf[4], a0);
    a1 = fmaf(w[5], xf[5], a1);
    a0 = fmaf(w[6], xf[6], a0);
    a1 = fmaf(w[7], xf[7], a1);
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache, bool FullK, bool FullTokens>
__global__ __launch_bounds__(RowsPerCta* KWarps * 32, 2) void grouped_fp8_row_a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_codes,
    const __nv_bfloat16* __restrict__ w_scales, __nv_bfloat16* __restrict__ out, int groups,
    int n_g, int k_g, int tokens) {
    constexpr int kWarpK = 32 * 16;
    constexpr int kCtaK  = KWarps * kWarpK;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_grp  = warp / KWarps;
    const int k_warp   = warp - row_grp * KWarps;
    const int row      = static_cast<int>(blockIdx.x) * RowsPerCta + row_grp;
    const int tok_base = static_cast<int>(blockIdx.y) * ActiveTokens;
    const int g        = static_cast<int>(blockIdx.z);

    const int active_t = FullTokens ? ActiveTokens : min(ActiveTokens, tokens - tok_base);
    if constexpr (!FullTokens) {
        if (active_t <= 0) { return; }
    }

    float a0[ActiveTokens];
    float a1[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) {
        a0[t] = 0.0F;
        a1[t] = 0.0F;
    }

    const int full_iters        = k_g / kCtaK;
    const int base_col          = k_warp * kWarpK + lane * 16;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;
    const __nv_bfloat16* x_base =
        x + (static_cast<std::int64_t>(tok_base) * groups + g) * k_g;

    if (row < n_g) {
        const std::uint8_t* wc = w_codes + (static_cast<std::int64_t>(g) * n_g + row) * k_g;
#pragma unroll 2
        for (int it = 0; it < full_iters; ++it) {
            const int col  = it * kCtaK + base_col;
            const uint4 cv = load_u4_fp8<WCache>(wc + col);
            float w_lo[8];
            float w_hi[8];
            decode_fp8x8_row(make_uint2(cv.x, cv.y), w_lo);
            decode_fp8x8_row(make_uint2(cv.z, cv.w), w_hi);
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    const __nv_bfloat16* xp =
                        x_base + static_cast<std::int64_t>(t) * x_stride + col;
                    const uint4 x_lo = load_u4_fp8<Cache::ca>(xp);
                    const uint4 x_hi = load_u4_fp8<Cache::ca>(xp + 8);
                    mac_fp8_a16_x8(w_lo, x_lo, a0[t], a1[t]);
                    mac_fp8_a16_x8(w_hi, x_hi, a0[t], a1[t]);
                }
            }
        }
        if constexpr (!FullK) {
            const int rem_base = full_iters * kCtaK;
            const int tid_k    = k_warp * 32 + lane;
            const int vec_end  = ((k_g & 15) == 0) ? k_g : rem_base;
            for (int col = rem_base + tid_k * 16; col < vec_end; col += KWarps * 32 * 16) {
                const uint4 cv = load_u4_fp8<WCache>(wc + col);
                float w_lo[8];
                float w_hi[8];
                decode_fp8x8_row(make_uint2(cv.x, cv.y), w_lo);
                decode_fp8x8_row(make_uint2(cv.z, cv.w), w_hi);
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const __nv_bfloat16* xp =
                            x_base + static_cast<std::int64_t>(t) * x_stride + col;
                        mac_fp8_a16_x8(w_lo, load_u4_fp8<Cache::ca>(xp), a0[t], a1[t]);
                        mac_fp8_a16_x8(w_hi, load_u4_fp8<Cache::ca>(xp + 8), a0[t], a1[t]);
                    }
                }
            }
            for (int col = vec_end + tid_k; col < k_g; col += KWarps * 32) {
                const float wf = common::decode_e4m3(wc[col]);
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const float xf =
                            __bfloat162float(x_base[static_cast<std::int64_t>(t) * x_stride + col]);
                        a0[t] = fmaf(wf, xf, a0[t]);
                    }
                }
            }
        }
    }

    float warp_sum[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) { warp_sum[t] = common::warp_reduce_sum(a0[t] + a1[t]); }

    if constexpr (KWarps == 1) {
        if (lane == 0 && row < n_g) {
            const float ws =
                __bfloat162float(__ldg(w_scales + static_cast<std::int64_t>(g) * n_g + row));
            const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
            __nv_bfloat16* out_base =
                out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    out_base[static_cast<std::int64_t>(t) * out_stride] =
                        __float2bfloat16_rn(warp_sum[t] * ws);
                }
            }
        }
        return;
    }

    __shared__ float smem[RowsPerCta][KWarps][ActiveTokens];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) { smem[row_grp][k_warp][t] = warp_sum[t]; }
    }
    __syncthreads();

    if (k_warp == 0 && lane == 0 && row < n_g) {
        const float ws =
            __bfloat162float(__ldg(w_scales + static_cast<std::int64_t>(g) * n_g + row));
        const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
        __nv_bfloat16* out_base =
            out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            if (FullTokens || t < active_t) {
                float total = smem[row_grp][0][t];
#pragma unroll
                for (int kw = 1; kw < KWarps; ++kw) { total += smem[row_grp][kw][t]; }
                out_base[static_cast<std::int64_t>(t) * out_stride] =
                    __float2bfloat16_rn(total * ws);
            }
        }
    }
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache, bool FullK, bool FullTokens>
__global__ __launch_bounds__(RowsPerCta* KWarps * 32, 2) void grouped_fp8_row_a8_gemv_kernel(
    const std::uint8_t* __restrict__ x_codes, const float* __restrict__ x_scales,
    const std::uint8_t* __restrict__ w_codes, const __nv_bfloat16* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ out, int groups, int n_g, int k_g, int tokens) {
    constexpr int kWarpK = 32 * 16;
    constexpr int kCtaK  = KWarps * kWarpK;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_grp  = warp / KWarps;
    const int k_warp   = warp - row_grp * KWarps;
    const int row      = static_cast<int>(blockIdx.x) * RowsPerCta + row_grp;
    const int tok_base = static_cast<int>(blockIdx.y) * ActiveTokens;
    const int g        = static_cast<int>(blockIdx.z);

    const int active_t = FullTokens ? ActiveTokens : min(ActiveTokens, tokens - tok_base);
    if constexpr (!FullTokens) {
        if (active_t <= 0) { return; }
    }

    float a0[ActiveTokens];
    float a1[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) {
        a0[t] = 0.0F;
        a1[t] = 0.0F;
    }

    const int full_iters        = k_g / kCtaK;
    const int base_col          = k_warp * kWarpK + lane * 16;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;
    const std::uint8_t* x_base =
        x_codes + (static_cast<std::int64_t>(tok_base) * groups + g) * k_g;

    if (row < n_g) {
        const std::uint8_t* wc = w_codes + (static_cast<std::int64_t>(g) * n_g + row) * k_g;
#pragma unroll 2
        for (int it = 0; it < full_iters; ++it) {
            const int col  = it * kCtaK + base_col;
            const uint4 cv = load_u4_fp8<WCache>(wc + col);
            float w_lo[8];
            float w_hi[8];
            decode_fp8x8_row(make_uint2(cv.x, cv.y), w_lo);
            decode_fp8x8_row(make_uint2(cv.z, cv.w), w_hi);
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    const uint4 xv = load_u4_fp8<Cache::ca>(
                        x_base + static_cast<std::int64_t>(t) * x_stride + col);
                    mac_fp8_a8_x8(w_lo, make_uint2(xv.x, xv.y), a0[t], a1[t]);
                    mac_fp8_a8_x8(w_hi, make_uint2(xv.z, xv.w), a0[t], a1[t]);
                }
            }
        }
        if constexpr (!FullK) {
            const int rem_base = full_iters * kCtaK;
            const int tid_k    = k_warp * 32 + lane;
            const int vec_end  = ((k_g & 15) == 0) ? k_g : rem_base;
            for (int col = rem_base + tid_k * 16; col < vec_end; col += KWarps * 32 * 16) {
                const uint4 cv = load_u4_fp8<WCache>(wc + col);
                float w_lo[8];
                float w_hi[8];
                decode_fp8x8_row(make_uint2(cv.x, cv.y), w_lo);
                decode_fp8x8_row(make_uint2(cv.z, cv.w), w_hi);
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const uint4 xv = load_u4_fp8<Cache::ca>(
                            x_base + static_cast<std::int64_t>(t) * x_stride + col);
                        mac_fp8_a8_x8(w_lo, make_uint2(xv.x, xv.y), a0[t], a1[t]);
                        mac_fp8_a8_x8(w_hi, make_uint2(xv.z, xv.w), a0[t], a1[t]);
                    }
                }
            }
            for (int col = vec_end + tid_k; col < k_g; col += KWarps * 32) {
                const float wf = common::decode_e4m3(wc[col]);
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const float xf = common::decode_e4m3(
                            x_base[static_cast<std::int64_t>(t) * x_stride + col]);
                        a0[t] = fmaf(wf, xf, a0[t]);
                    }
                }
            }
        }
    }

    float warp_sum[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) { warp_sum[t] = common::warp_reduce_sum(a0[t] + a1[t]); }

    if constexpr (KWarps == 1) {
        if (lane == 0 && row < n_g) {
            const float ws =
                __bfloat162float(__ldg(w_scales + static_cast<std::int64_t>(g) * n_g + row));
            const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
            __nv_bfloat16* out_base =
                out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    const float xs =
                        __ldg(x_scales + static_cast<std::int64_t>(tok_base + t) * groups + g);
                    out_base[static_cast<std::int64_t>(t) * out_stride] =
                        __float2bfloat16_rn(warp_sum[t] * ws * xs);
                }
            }
        }
        return;
    }

    __shared__ float smem[RowsPerCta][KWarps][ActiveTokens];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) { smem[row_grp][k_warp][t] = warp_sum[t]; }
    }
    __syncthreads();

    if (k_warp == 0 && lane == 0 && row < n_g) {
        const float ws =
            __bfloat162float(__ldg(w_scales + static_cast<std::int64_t>(g) * n_g + row));
        const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
        __nv_bfloat16* out_base =
            out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            if (FullTokens || t < active_t) {
                float total = smem[row_grp][0][t];
#pragma unroll
                for (int kw = 1; kw < KWarps; ++kw) { total += smem[row_grp][kw][t]; }
                const float xs =
                    __ldg(x_scales + static_cast<std::int64_t>(tok_base + t) * groups + g);
                out_base[static_cast<std::int64_t>(t) * out_stride] =
                    __float2bfloat16_rn(total * ws * xs);
            }
        }
    }
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache>
void launch_fp8_row_a16_gemv(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                             const __nv_bfloat16* w_scales, const GroupedLaunchCommon& c) {
    constexpr int kCtaK = KWarps * 32 * 16;
    const bool full_k   = (c.k_g % kCtaK) == 0;
    const bool full_t   = (c.tokens % ActiveTokens) == 0;
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, RowsPerCta)),
                    static_cast<unsigned>(common::div_up(c.tokens, ActiveTokens)),
                    static_cast<unsigned>(c.groups));
    const dim3 block(static_cast<unsigned>(RowsPerCta * KWarps * 32));
    auto go = [&]<bool FK, bool FT>() {
        grouped_fp8_row_a16_gemv_kernel<RowsPerCta, KWarps, ActiveTokens, WCache, FK, FT>
            <<<grid, block, 0, c.stream>>>(x, w_codes, w_scales, c.out, c.groups, c.n_g, c.k_g,
                                           c.tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full_k && full_t) {
        go.template operator()<true, true>();
    } else if (full_k) {
        go.template operator()<true, false>();
    } else if (full_t) {
        go.template operator()<false, true>();
    } else {
        go.template operator()<false, false>();
    }
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache>
void launch_fp8_row_a8_gemv(const std::uint8_t* x_codes, const float* x_scales,
                            const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                            const GroupedLaunchCommon& c) {
    constexpr int kCtaK = KWarps * 32 * 16;
    const bool full_k   = (c.k_g % kCtaK) == 0;
    const bool full_t   = (c.tokens % ActiveTokens) == 0;
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, RowsPerCta)),
                    static_cast<unsigned>(common::div_up(c.tokens, ActiveTokens)),
                    static_cast<unsigned>(c.groups));
    const dim3 block(static_cast<unsigned>(RowsPerCta * KWarps * 32));
    auto go = [&]<bool FK, bool FT>() {
        grouped_fp8_row_a8_gemv_kernel<RowsPerCta, KWarps, ActiveTokens, WCache, FK, FT>
            <<<grid, block, 0, c.stream>>>(x_codes, x_scales, w_codes, w_scales, c.out, c.groups,
                                           c.n_g, c.k_g, c.tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full_k && full_t) {
        go.template operator()<true, true>();
    } else if (full_k) {
        go.template operator()<true, false>();
    } else if (full_t) {
        go.template operator()<false, true>();
    } else {
        go.template operator()<false, false>();
    }
}

// ============================================================================
// 2. FP8_ROW A16 Sliced-K MMA (T = 7..32 & A16Only Prefill)
// ============================================================================

template <int BR, int BT, int KWarps, int WarpK, int Stages>
struct GroupedFp8RowA16SlicedStorage {
    static constexpr int kPadR    = BR < 16 ? 16 : BR;
    static constexpr int kBlockK  = KWarps * WarpK;
    static constexpr int kCodes   = Stages * kPadR * kBlockK;
    static constexpr int kAct     = Stages * KWarps * BT * WarpK * 2;
    static constexpr int kStaging = kCodes + kAct;
    static constexpr int kMR      = kPadR / 16;
    static constexpr int kMT      = BT / 8;
    static constexpr int kPartial = KWarps * kMR * kMT * 32 * 4 * sizeof(float);
    static constexpr int kBytes   = kStaging > kPartial ? kStaging : kPartial;
};

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
__global__ __launch_bounds__(KWarps * 32, MinBlocks) void grouped_fp8_row_a16_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_codes,
    const __nv_bfloat16* __restrict__ w_scales, __nv_bfloat16* __restrict__ out, int groups,
    int n_g, int k_g, int tokens) {
    using Storage          = GroupedFp8RowA16SlicedStorage<BR, BT, KWarps, WarpK, Stages>;
    constexpr int kPadR    = Storage::kPadR;
    constexpr int kBlockK  = KWarps * WarpK;
    constexpr int kThreads = KWarps * 32;
    constexpr int MR       = Storage::kMR;
    constexpr int MT       = Storage::kMT;

    extern __shared__ __align__(128) unsigned char raw[];
    auto* code_s = raw;
    auto* act_s  = reinterpret_cast<__nv_bfloat16*>(raw + Storage::kCodes);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int row0     = static_cast<int>(blockIdx.x) * BR;
    const int tok0     = static_cast<int>(blockIdx.y) * BT;
    const int g        = static_cast<int>(blockIdx.z);
    const int k_groups = common::div_up(k_g, kBlockK);

    const std::uint8_t* wc_g    = w_codes + static_cast<std::int64_t>(g) * n_g * k_g;
    const __nv_bfloat16* x_g    = x + static_cast<std::int64_t>(g) * k_g;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;

    auto stage = [&](int slot, int grp) {
        const int kb = grp * kBlockK;
        for (int item = tid; item < kPadR * (kBlockK / 16); item += kThreads) {
            const int lr     = item / (kBlockK / 16);
            const int chunk  = item % (kBlockK / 16);
            const int r      = row0 + lr;
            const int kk     = kb + chunk * 16;
            const bool valid = (lr < BR) && (r < n_g) && (kk < k_g);
            common::cp_async_zfill<16, Cache::cg>(
                code_s + slot * kPadR * kBlockK + lr * kBlockK + (chunk ^ (lr & 7)) * 16,
                wc_g + (valid ? static_cast<std::int64_t>(r) * k_g + kk : 0), valid ? 16 : 0);
        }
        for (int item = lane; item < BT * (WarpK / 8); item += 32) {
            const int lt     = item / (WarpK / 8);
            const int col    = (item % (WarpK / 8)) * 8;
            const int tok    = tok0 + lt;
            const int kk     = kb + warp * WarpK + col;
            const bool valid = (tok < tokens) && (kk < k_g);
            auto* dst        = act_s + (slot * KWarps + warp) * BT * WarpK;
            common::cp_async_zfill<16, Cache::ca>(
                dst + lt * WarpK + common::swizzle_xor_64(lt, col),
                x_g + (valid ? static_cast<std::int64_t>(tok) * x_stride + kk : 0), valid ? 16 : 0);
        }
    };

    float accum[MR][MT][4]{};
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (s < k_groups) {
            stage(s, s);
            common::cp_commit();
        }
    }

#pragma unroll 1
    for (int grp = 0; grp < k_groups; ++grp) {
        if (grp + Stages <= k_groups) {
            common::cp_wait<Stages - 1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();
        const int slot = grp % Stages;
        const auto* xs = act_s + (slot * KWarps + warp) * BT * WarpK;
        auto pair      = [&](int lr, int col) -> unsigned {
            if constexpr (BR < 16) {
                if (lr >= BR) { return 0u; }
            }
            const int column = warp * WarpK + col;
            const int byte   = ((column >> 4) ^ (lr & 7)) * 16 + (column & 15);
            const auto bits  = common::load_vec<std::uint16_t>(code_s + slot * kPadR * kBlockK +
                                                              lr * kBlockK + byte);
            return common::fp8_e4m3x2_to_bf16x2_bits(bits);
        };
#pragma unroll
        for (int kk = 0; kk < WarpK; kk += 16) {
            unsigned af[MR][4];
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
                const int lr = mi * 16 + gid;
                const int c  = kk + lid * 2;
                af[mi][0]    = pair(lr, c);
                af[mi][1]    = pair(lr + 8, c);
                af[mi][2]    = pair(lr, c + 8);
                af[mi][3]    = pair(lr + 8, c + 8);
            }
            unsigned bf[MT][2];
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                const int lt  = ni * 8 + (lane & 7);
                const int col = kk + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x2(bf[ni][0], bf[ni][1],
                                    common::smem_addr(xs + lt * WarpK +
                                                      common::swizzle_xor_64(lt, col)));
            }
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
                for (int ni = 0; ni < MT; ++ni) {
                    auto& a = accum[mi][ni];
                    common::mma_bf16(a[0], a[1], a[2], a[3], af[mi][0], af[mi][1], af[mi][2],
                                     af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
        }
        __syncthreads();
        if (grp + Stages < k_groups) {
            stage(slot, grp + Stages);
            common::cp_commit();
        }
    }

    auto* partial = reinterpret_cast<float*>(raw);
    if (warp != 0) {
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                const auto& a = accum[mi][ni];
                common::store_vec(partial + ((warp * MR * MT + mi * MT + ni) * 32 + lane) * 4,
                                  make_float4(a[0], a[1], a[2], a[3]));
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const __nv_bfloat16* ws_g = w_scales + static_cast<std::int64_t>(g) * n_g;
        const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
            const int lr   = mi * 16 + gid;
            const int gr0  = row0 + lr;
            const int gr8  = gr0 + 8;
            const float s0 = (lr < BR && gr0 < n_g) ? __bfloat162float(__ldg(ws_g + gr0)) : 0.0F;
            const float s8 =
                (lr + 8 < BR && gr8 < n_g) ? __bfloat162float(__ldg(ws_g + gr8)) : 0.0F;
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                auto& a = accum[mi][ni];
#pragma unroll
                for (int sp = 1; sp < KWarps; ++sp) {
                    const float4 b = common::load_vec<float4>(
                        partial + ((sp * MR * MT + mi * MT + ni) * 32 + lane) * 4);
                    a[0] += b.x;
                    a[1] += b.y;
                    a[2] += b.z;
                    a[3] += b.w;
                }
                const int gt0 = tok0 + ni * 8 + 2 * lid;
                if (gt0 < tokens) {
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0, a[0] * s0); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0, a[2] * s8); }
                }
                if (gt0 + 1 < tokens) {
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0 + 1, a[1] * s0); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0 + 1, a[3] * s8); }
                }
            }
        }
    }
}

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
void launch_fp8_row_a16_sliced_k(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                                 const __nv_bfloat16* w_scales, const GroupedLaunchCommon& c) {
    constexpr int kSmem = GroupedFp8RowA16SlicedStorage<BR, BT, KWarps, WarpK, Stages>::kBytes;
    constexpr auto kernel =
        grouped_fp8_row_a16_sliced_k_kernel<BR, BT, KWarps, WarpK, Stages, MinBlocks>;
    const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, BR)),
                    static_cast<unsigned>(common::div_up(c.tokens, BT)),
                    static_cast<unsigned>(c.groups));
    kernel<<<grid, KWarps * 32, shared, c.stream>>>(x, w_codes, w_scales, c.out, c.groups, c.n_g,
                                                    c.k_g, c.tokens);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 3. FP8_ROW A8 Sliced-K MMA (T = 7..32 & small-G T = 48..64)
//    Supports BR=8 (padded to 16 in SMEM) and BR=16/32!
// ============================================================================

template <int BR, int BT, int KWarps, int WarpK, int Stages>
struct GroupedFp8RowA8SlicedStorage {
    static constexpr int kPadR    = BR < 16 ? 16 : BR;
    static constexpr int kBlockK  = KWarps * WarpK;
    static constexpr int kWBytes  = Stages * kPadR * kBlockK;
    static constexpr int kXBytes  = Stages * BT * kBlockK;
    static constexpr int kStaging = kWBytes + kXBytes;
    static constexpr int kMR      = kPadR / 16;
    static constexpr int kMT      = BT / 8;
    static constexpr int kPartial = KWarps * kMR * kMT * 32 * 4 * sizeof(float);
    static constexpr int kBytes   = kStaging > kPartial ? kStaging : kPartial;
};

__device__ __forceinline__ int fp8_sk_swizzle(int row, int col) { return col ^ ((row & 7) * 16); }

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
__global__ __launch_bounds__(KWarps * 32, MinBlocks) void grouped_fp8_row_a8_sliced_k_kernel(
    const std::uint8_t* __restrict__ x_codes, const float* __restrict__ x_scales,
    const std::uint8_t* __restrict__ w_codes, const __nv_bfloat16* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ out, int groups, int n_g, int k_g, int tokens) {
    using Storage          = GroupedFp8RowA8SlicedStorage<BR, BT, KWarps, WarpK, Stages>;
    constexpr int kPadR    = Storage::kPadR;
    constexpr int kBlockK  = KWarps * WarpK;
    constexpr int kThreads = KWarps * 32;
    constexpr int MR       = Storage::kMR;
    constexpr int MT       = Storage::kMT;

    extern __shared__ __align__(128) unsigned char raw[];
    auto* ws_smem = raw;
    auto* xs_smem = ws_smem + Storage::kWBytes;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int row0     = static_cast<int>(blockIdx.x) * BR;
    const int tok0     = static_cast<int>(blockIdx.y) * BT;
    const int g        = static_cast<int>(blockIdx.z);
    const int k_groups = common::div_up(k_g, kBlockK);

    const std::uint8_t* wc_g     = w_codes + static_cast<std::int64_t>(g) * n_g * k_g;
    const std::uint8_t* xc_g     = x_codes + static_cast<std::int64_t>(g) * k_g;
    const std::int64_t xc_stride = static_cast<std::int64_t>(groups) * k_g;

    auto stage = [&](int slot, int grp) {
        const int kb = grp * kBlockK;
        for (int item = tid; item < kPadR * (kBlockK / 16); item += kThreads) {
            const int lr     = item / (kBlockK / 16);
            const int col    = (item % (kBlockK / 16)) * 16;
            const int r      = row0 + lr;
            const int kk     = kb + col;
            const bool valid = (lr < BR) && (r < n_g) && (kk < k_g);
            common::cp_async_zfill<16, Cache::cg>(
                ws_smem + slot * kPadR * kBlockK + lr * kBlockK + fp8_sk_swizzle(lr, col),
                wc_g + (valid ? static_cast<std::int64_t>(r) * k_g + kk : 0), valid ? 16 : 0);
        }
        for (int item = tid; item < BT * (kBlockK / 16); item += kThreads) {
            const int lt     = item / (kBlockK / 16);
            const int col    = (item % (kBlockK / 16)) * 16;
            const int tok    = tok0 + lt;
            const int kk     = kb + col;
            const bool valid = (tok < tokens) && (kk < k_g);
            common::cp_async_zfill<16, Cache::ca>(
                xs_smem + slot * BT * kBlockK + lt * kBlockK + fp8_sk_swizzle(lt, col),
                xc_g + (valid ? static_cast<std::int64_t>(tok) * xc_stride + kk : 0),
                valid ? 16 : 0);
        }
    };

    float accum[MR][MT][4]{};
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (s < k_groups) {
            stage(s, s);
            common::cp_commit();
        }
    }

    const int warp_k0 = warp * WarpK;
#pragma unroll 1
    for (int grp = 0; grp < k_groups; ++grp) {
        if (grp + Stages <= k_groups) {
            common::cp_wait<Stages - 1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();
        const int slot    = grp % Stages;
        const auto* w_cur = ws_smem + slot * kPadR * kBlockK;
        const auto* x_cur = xs_smem + slot * BT * kBlockK;

#pragma unroll
        for (int kk = 0; kk < WarpK; kk += 32) {
            unsigned af[MR][4];
            unsigned bf[MT][2];
            const int col_a = warp_k0 + kk + (lane >> 4) * 16;
            const int col_b = warp_k0 + kk + ((lane >> 3) & 1) * 16;
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
                const int lr = mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    common::smem_addr(w_cur + lr * kBlockK +
                                                      fp8_sk_swizzle(lr, col_a)));
            }
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                const int lt = ni * 8 + (lane & 7);
                common::ldmatrix_x2(bf[ni][0], bf[ni][1],
                                    common::smem_addr(x_cur + lt * kBlockK +
                                                      fp8_sk_swizzle(lt, col_b)));
            }
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
                for (int ni = 0; ni < MT; ++ni) {
                    auto& a = accum[mi][ni];
                    common::mma_fp8_e4m3(a[0], a[1], a[2], a[3], af[mi][0], af[mi][1], af[mi][2],
                                         af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
        }
        __syncthreads();
        if (grp + Stages < k_groups) {
            stage(slot, grp + Stages);
            common::cp_commit();
        }
    }

    auto* partial = reinterpret_cast<float*>(raw);
    if (warp != 0) {
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                const auto& a = accum[mi][ni];
                common::store_vec(partial + ((warp * MR * MT + mi * MT + ni) * 32 + lane) * 4,
                                  make_float4(a[0], a[1], a[2], a[3]));
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const __nv_bfloat16* ws_g = w_scales + static_cast<std::int64_t>(g) * n_g;
        const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
            const int lr   = mi * 16 + gid;
            const int gr0  = row0 + lr;
            const int gr8  = gr0 + 8;
            const float s0 = (lr < BR && gr0 < n_g) ? __bfloat162float(__ldg(ws_g + gr0)) : 0.0F;
            const float s8 =
                (lr + 8 < BR && gr8 < n_g) ? __bfloat162float(__ldg(ws_g + gr8)) : 0.0F;
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                auto& a = accum[mi][ni];
#pragma unroll
                for (int sp = 1; sp < KWarps; ++sp) {
                    const float4 b = common::load_vec<float4>(
                        partial + ((sp * MR * MT + mi * MT + ni) * 32 + lane) * 4);
                    a[0] += b.x;
                    a[1] += b.y;
                    a[2] += b.z;
                    a[3] += b.w;
                }
                const int gt0 = tok0 + ni * 8 + 2 * lid;
                if (gt0 < tokens) {
                    const float xs0 = __ldg(x_scales + static_cast<std::int64_t>(gt0) * groups + g);
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0, a[0] * s0 * xs0); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0, a[2] * s8 * xs0); }
                }
                if (gt0 + 1 < tokens) {
                    const float xs1 =
                        __ldg(x_scales + static_cast<std::int64_t>(gt0 + 1) * groups + g);
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0 + 1, a[1] * s0 * xs1); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0 + 1, a[3] * s8 * xs1); }
                }
            }
        }
    }
}

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
void launch_fp8_row_a8_sliced_k(const std::uint8_t* x_codes, const float* x_scales,
                                const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                                const GroupedLaunchCommon& c) {
    constexpr int kSmem = GroupedFp8RowA8SlicedStorage<BR, BT, KWarps, WarpK, Stages>::kBytes;
    constexpr auto kernel =
        grouped_fp8_row_a8_sliced_k_kernel<BR, BT, KWarps, WarpK, Stages, MinBlocks>;
    const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, BR)),
                    static_cast<unsigned>(common::div_up(c.tokens, BT)),
                    static_cast<unsigned>(c.groups));
    kernel<<<grid, KWarps * 32, shared, c.stream>>>(x_codes, x_scales, w_codes, w_scales, c.out,
                                                    c.groups, c.n_g, c.k_g, c.tokens);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 4. FP8_ROW A8 3D TMA BK=128 Kernel (ActivationPacket, SWIZZLE_128B + L2_128B)
//    Zero scales inside K-loop, 4 K32 MMAs per stage, TailWave & Uniform Split-K!
// ============================================================================

struct alignas(128) GroupedFp8RowTmaMaps {
    CUtensorMap activation;
    CUtensorMap weight;
};

__device__ __forceinline__ int fp8_k128_swizzle(int row, int col) {
    return row * 128 + (col ^ ((row & 7) * 16));
}

template <int BR, int BT, int Stages>
struct GroupedFp8RowTmaK128Storage {
    static constexpr int kCodeBytes    = Stages * (BR + BT) * 128;
    static constexpr int kEpBytes      = (BR >= 128 && BT >= 128) ? 0 : (((BR + 63) / 64 * 64) * BT * 2);
    static constexpr int kScratchBytes =
        ((kCodeBytes > kEpBytes ? kCodeBytes : kEpBytes) + 127) / 128 * 128;
    static constexpr int kBarrierBytes = 2 * Stages * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = kScratchBytes + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, bool Coop8, int SplitMode,
          bool Full>
__global__ __launch_bounds__(((BR / WR) * (BT / WT) + (Coop8 ? 0 : 1)) * 32, MinBlocks) void
grouped_fp8_row_a8_tma_k128_kernel(const __grid_constant__ GroupedFp8RowTmaMaps maps,
                                   const float* __restrict__ x_scales,
                                   const __nv_bfloat16* __restrict__ w_scales,
                                   __nv_bfloat16* __restrict__ out,
                                   float* __restrict__ split_partials, int groups, int n_g, int k_g,
                                   int tokens, int group_rows, int full_tiles, int tail_tiles,
                                   int split_ctas) {
    constexpr int kConsumerWarps = (BR / WR) * (BT / WT);
    constexpr int kProdThreads   = Coop8 ? 0 : 32;
    constexpr int kTotalThreads  = (kConsumerWarps + (Coop8 ? 0 : 1)) * 32;
    constexpr int kWarpsTokens   = BT / WT;
    constexpr int kMmaRows       = WR / 16;
    constexpr int kMmaTokens     = WT / 8;
    static_assert((kMmaTokens % 2) == 0);
    using Storage = GroupedFp8RowTmaK128Storage<BR, BT, Stages>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights = storage;
    auto* inputs  = weights + Stages * BR * 128;
    auto* full    = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty   = full + Stages;

    const int raw_tid = static_cast<int>(threadIdx.x);

    if (raw_tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int total_k128 = k_g >> 7;
    int linear_tile      = static_cast<int>(blockIdx.x);
    int k128_begin       = 0;
    int k128_tiles       = total_k128;
    int split_idx        = 0;
    int partial_slot     = -1;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_k128 / splits;
        const int rem    = total_k128 - per * splits;
        k128_begin       = split_idx * per + (split_idx < rem ? split_idx : rem);
        k128_tiles       = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        decode_tail_split(linear_tile, partial_slot, k128_begin, k128_tiles, total_k128, full_tiles,
                          tail_tiles, split_ctas);
    }

    const int row_tiles = common::div_up(n_g, BR);
    const int tok_tiles = common::div_up(tokens, BT);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(linear_tile, row_tiles, tok_tiles, group_rows, g, row_tile, tok_tile);
    const int row_begin   = row_tile * BR;
    const int token_begin = tok_tile * BT;
    // Rotate K-phase on full tiles when per-group FP8 X fits comfortably in L2 (<= 4 MiB).
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && k128_tiles > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 4194304LL);
    const int k_phase = use_k_phase ? ((row_tile * 7) % k128_tiles) : 0;
    auto rot_k            = [&](int idx) -> int {
        int oi = idx + k_phase;
        if (oi >= k128_tiles) { oi -= k128_tiles; }
        return k128_begin + oi;
    };

    auto issue_code_tma = [&](int slot, int k128_global) {
        common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 128);
        common::tma_load_3d(inputs + slot * BT * 128, &maps.activation, k128_global * 128, g,
                            token_begin, full + slot);
        common::tma_load_3d(weights + slot * BR * 128, &maps.weight, k128_global * 128, row_begin,
                            g, full + slot);
    };

    constexpr bool kStreamWarpOut = (BR >= 128 && BT >= 128);
    if constexpr (!Coop8) {
        if (raw_tid < kProdThreads) {
            if (raw_tid == 0) {
                int i        = 0;
                unsigned par = 0U;
                for (; i + Stages <= k128_tiles; i += Stages) {
#pragma unroll
                    for (int s = 0; s < Stages; ++s) {
                        common::cta_mbarrier_wait(empty + s, 1U ^ par);
                        issue_code_tma(s, rot_k(i + s));
                    }
                    par ^= 1U;
                }
                for (int s = 0; i < k128_tiles; ++i, ++s) {
                    common::cta_mbarrier_wait(empty + s, 1U ^ par);
                    issue_code_tma(s, rot_k(i));
                }
            }
            if constexpr (SplitMode == 1 || kStreamWarpOut) {
                return;
            } else {
                __syncthreads();
                if constexpr (SplitMode == 2) {
                    if (partial_slot >= 0) { return; }
                }
                float dummy_acc[kMmaRows][kMmaTokens][4]{};
                const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g,
                                                    groups * n_g};
                finish_mma_tile_vectorized<BR, BT, WR, WT, kProdThreads, kTotalThreads, Full, !Full,
                                           false, true, false>(tile_out, IdentityEpilogue{},
                                                               storage, dummy_acc, row_begin,
                                                               token_begin, n_g, tokens);
                return;
            }
        }
    }

    const int tid  = raw_tid - kProdThreads;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr   = warp / kWarpsTokens;
    const int wt   = warp - wr * kWarpsTokens;

    auto release_slot = [&](int s) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
    };

    float accum[kMmaRows][kMmaTokens][4]{};

    // Staggered ldmatrix_x4 + mma_fp8_e4m3 interleaving eliminates stalled_wait!
    auto compute_k128 = [&](const unsigned char* ws, const unsigned char* xs, int slot_to_release) {
        unsigned af[2][kMmaRows][4];
        unsigned bf[2][kMmaTokens][2];

        auto load_a_one = [&](int buf, int step, int mi) {
            const int row = wr * WR + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int col = step * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(af[buf][mi][0], af[buf][mi][1], af[buf][mi][2], af[buf][mi][3],
                                common::smem_addr(ws + fp8_k128_swizzle(row, col)));
        };
        auto load_b_pair = [&](int buf, int step, int n2) {
            const int ni    = n2 << 1;
            const int token = wt * WT + (ni + (lane >> 4)) * 8 + (lane & 7);
            const int col   = step * 32 + ((lane >> 3) & 1) * 16;
            common::ldmatrix_x4(bf[buf][ni][0], bf[buf][ni][1], bf[buf][ni + 1][0],
                                bf[buf][ni + 1][1],
                                common::smem_addr(xs + fp8_k128_swizzle(token, col)));
        };

        load_a_one(0, 0, 0);
#pragma unroll
        for (int n2 = 0; n2 < kMmaTokens / 2; ++n2) { load_b_pair(0, 0, n2); }

        constexpr int kNumA      = kMmaRows;
        constexpr int kNumB      = kMmaTokens / 2;
        constexpr int kNLoads    = kNumA + kNumB;
        constexpr int kPairs     = (kNumA < kNumB) ? kNumA : kNumB;
        constexpr int kTotalMmas = kMmaRows * kMmaTokens;

        auto run_step = [&]<int Step>() {
            constexpr int cur      = Step & 1;
            constexpr int nxt      = cur ^ 1;
            constexpr int kNxtBase = (Step == 0) ? (kNumA - 1) : 0;
            constexpr int kAvail   = kTotalMmas - kNxtBase;
            constexpr int kLStep   = (kAvail >= 2 * kNLoads) ? 2 : 1;

            auto emit_mma = [&]<int Idx>() {
                constexpr int mi = Idx / kMmaTokens;
                constexpr int ni = Idx % kMmaTokens;
                if constexpr (Step == 0 && Idx < kNumA - 1) {
                    load_a_one(0, 0, Idx + 1);
                } else if constexpr (Step < 3 && Idx >= kNxtBase &&
                                     ((Idx - kNxtBase) % kLStep) == 0 &&
                                     ((Idx - kNxtBase) / kLStep) < kNLoads) {
                    constexpr int ld = (Idx - kNxtBase) / kLStep;
                    if constexpr (ld < 2 * kPairs) {
                        if constexpr ((ld & 1) == 0) {
                            load_a_one(nxt, Step + 1, ld >> 1);
                        } else {
                            load_b_pair(nxt, Step + 1, ld >> 1);
                        }
                    } else if constexpr (kNumA > kNumB) {
                        load_a_one(nxt, Step + 1, kPairs + (ld - 2 * kPairs));
                    } else {
                        load_b_pair(nxt, Step + 1, kPairs + (ld - 2 * kPairs));
                    }
                }
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3(a[0], a[1], a[2], a[3], af[cur][mi][0], af[cur][mi][1],
                                     af[cur][mi][2], af[cur][mi][3], bf[cur][ni][0],
                                     bf[cur][ni][1]);
                if constexpr (Step == 3 && Idx == (kTotalMmas / 2) - 1) {
                    release_slot(slot_to_release);
                }
            };
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                (emit_mma.template operator()<static_cast<int>(Is)>(), ...);
            }(std::make_index_sequence<kTotalMmas>{});
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        run_step.template operator()<2>();
        run_step.template operator()<3>();
    };

    if constexpr (Coop8) {
        if (raw_tid == 0) {
#pragma unroll
            for (int s = 0; s < Stages; ++s) {
                if (s < k128_tiles) { issue_code_tma(s, rot_k(s)); }
            }
        }
    }

    int slot  = 0;
    int phase = 0;
#pragma unroll 1
    for (int kt = 0; kt < k128_tiles; ++kt) {
        common::cta_mbarrier_wait(full + slot, phase);
        compute_k128(weights + slot * BR * 128, inputs + slot * BT * 128, slot);
        if constexpr (Coop8) {
            if (kt + Stages < k128_tiles && raw_tid == 0) {
                common::cta_mbarrier_wait(empty + slot, phase);
                issue_code_tma(slot, rot_k(kt + Stages));
            }
        }
        if (++slot == Stages) {
            slot = 0;
            phase ^= 1;
        }
    }

    // Apply per-row weight scale * per-token activation scale once in registers!
    const __nv_bfloat16* ws_g = w_scales + static_cast<std::int64_t>(g) * n_g;
    float xs0_arr[kMmaTokens];
    float xs1_arr[kMmaTokens];
#pragma unroll
    for (int ni = 0; ni < kMmaTokens; ++ni) {
        const int t0 = token_begin + wt * WT + ni * 8 + ((lane & 3) << 1);
        xs0_arr[ni]  = (Full || t0 < tokens)
                           ? __ldg(x_scales + static_cast<std::int64_t>(t0) * groups + g)
                           : 0.0F;
        xs1_arr[ni]  = (Full || t0 + 1 < tokens)
                           ? __ldg(x_scales + static_cast<std::int64_t>(t0 + 1) * groups + g)
                           : 0.0F;
    }
#pragma unroll
    for (int mi = 0; mi < kMmaRows; ++mi) {
        const int r0   = row_begin + wr * WR + mi * 16 + (lane >> 2);
        const float w0 = (Full || r0 < n_g) ? __bfloat162float(__ldg(ws_g + r0)) : 0.0F;
        const float w8 = (Full || r0 + 8 < n_g) ? __bfloat162float(__ldg(ws_g + r0 + 8)) : 0.0F;
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            accum[mi][ni][0] *= w0 * xs0_arr[ni];
            accum[mi][ni][1] *= w0 * xs1_arr[ni];
            accum[mi][ni][2] *= w8 * xs0_arr[ni];
            accum[mi][ni][3] *= w8 * xs1_arr[ni];
        }
    }

    if constexpr (SplitMode == 1) {
        if (tid == 0) { pdl::trigger_dependents(); }
        const std::int64_t plane_elems = static_cast<std::int64_t>(tokens) * groups * n_g;
        const std::int64_t col_stride  = static_cast<std::int64_t>(groups) * n_g;
        float* plane_g =
            split_partials + static_cast<std::int64_t>(split_idx) * plane_elems +
            static_cast<std::int64_t>(g) * n_g;
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            const int t0   = token_begin + wt * WT + ni * 8 + ((lane & 3) << 1);
            float* col0    = plane_g + static_cast<std::int64_t>(t0) * col_stride;
            float* col1    = col0 + col_stride;
            const bool t0v = Full || (t0 < tokens);
            const bool t1v = Full || (t0 + 1 < tokens);
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int r0  = row_begin + wr * WR + mi * 16 + (lane >> 2);
                const auto& a = accum[mi][ni];
                if (t0v) {
                    if (Full || r0 < n_g) { col0[r0] = a[0]; }
                    if (Full || r0 + 8 < n_g) { col0[r0 + 8] = a[2]; }
                }
                if (t1v) {
                    if (Full || r0 < n_g) { col1[r0] = a[1]; }
                    if (Full || r0 + 8 < n_g) { col1[r0 + 8] = a[3]; }
                }
            }
        }
        return;
    }

    if constexpr (!kStreamWarpOut) { __syncthreads(); }
    if constexpr (SplitMode == 2) {
        if (partial_slot >= 0) {
            if (tid == 0) { pdl::trigger_dependents(); }
            float* dst = split_partials + static_cast<std::int64_t>(partial_slot) * BR * BT;
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int rl0 = wr * WR + mi * 16 + (lane >> 2);
#pragma unroll
                for (int ni = 0; ni < kMmaTokens; ++ni) {
                    const int tl0 = wt * WT + ni * 8 + ((lane & 3) << 1);
                    const auto& a = accum[mi][ni];
                    dst[tl0 * BR + rl0]             = a[0];
                    dst[(tl0 + 1) * BR + rl0]       = a[1];
                    dst[tl0 * BR + (rl0 + 8)]       = a[2];
                    dst[(tl0 + 1) * BR + (rl0 + 8)] = a[3];
                }
            }
            return;
        }
    }

    const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
    if constexpr (kStreamWarpOut) {
        const int gid = lane >> 2;
        const int lid = lane & 3;
#pragma unroll
        for (int mi = 0; mi < kMmaRows; ++mi) {
            const int gr = row_begin + wr * WR + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                const int gt  = token_begin + wt * WT + ni * 8 + 2 * lid;
                const auto& a = accum[mi][ni];
                store_mma_fragment_warp_bf16<true, false, !Full>(
                    tile_out, IdentityEpilogue{}, gr, gt, make_float4(a[0], a[1], a[2], a[3]), n_g,
                    tokens);
            }
        }
    } else {
        finish_mma_tile_vectorized<BR, BT, WR, WT, kProdThreads, kTotalThreads, Full, !Full, false,
                                   true, false>(tile_out, IdentityEpilogue{}, storage, accum,
                                                row_begin, token_begin, n_g, tokens);
    }
}

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, bool Coop8>
void launch_fp8_row_a8_tma_k128(const std::uint8_t* x_codes, const float* x_scales,
                                const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                                const GroupedLaunchCommon& c, const GroupedSplitPlan& plan,
                                int group_rows) {
    const int row_tiles   = common::div_up(c.n_g, BR);
    const int tok_tiles   = common::div_up(c.tokens, BT);
    const int total_tiles = c.groups * row_tiles * tok_tiles;
    const bool is_full    = ((c.tokens % BT) == 0) && ((c.n_g % BR) == 0) &&
                         (((c.groups * c.n_g) & 7) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(c.out) & 15U) == 0U);

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BR, BT);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    const GroupedFp8RowTmaMaps maps{
        make_grouped_fp8_x_tma_map(x_codes, c.groups, c.tokens, c.k_g, BT, 128, true),
        make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 128, true),
    };

    auto launch = [&]<int Mode, bool Full>() {
        constexpr auto kernel = grouped_fp8_row_a8_tma_k128_kernel<
            BR, BT, WR, WT, Stages, MinBlocks, Coop8, Mode, Full>;
        constexpr int kSmem = GroupedFp8RowTmaK128Storage<BR, BT, Stages>::kSharedBytes;
        constexpr int kTh   = ((BR / WR) * (BT / WT) + (Coop8 ? 0 : 1)) * 32;
        const int shared    = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, kTh, shared, c.stream>>>(maps, x_scales, w_scales, c.out, partials, c.groups,
                                                c.n_g, c.k_g, c.tokens, group_rows, plan.full_tiles,
                                                plan.tail_tiles, plan.split_ctas);
        CUDA_CHECK(cudaGetLastError());
    };

    if (plan.mode == 1) {
        if (is_full) {
            launch.template operator()<1, true>();
        } else {
            launch.template operator()<1, false>();
        }
        launch_grouped_splitk_reduce(partials, c.out, c.groups, c.n_g, c.tokens, plan.splits,
                                     c.stream);
    } else if (plan.mode == 2) {
        if (is_full) {
            launch.template operator()<2, true>();
        } else {
            launch.template operator()<2, false>();
        }
        launch_grouped_tail_reduce<BR, BT>(partials, c.out, c, group_rows, plan);
    } else {
        if (is_full) {
            launch.template operator()<0, true>();
        } else {
            launch.template operator()<0, false>();
        }
    }
}

// 384t Warp-Specialized (128t @ 32 regs producer + 256t @ 232 regs consumers) Cross-Slot
// Pipelined 128x256 BK=128 FP8_ROW Kernel: beats 256t Coop8 by -50us on GB10 UMA!
template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, int SplitMode, bool Full>
__global__ __launch_bounds__(384, MinBlocks) void grouped_fp8_row_a8_tma_k128_ws_kernel(
    const __grid_constant__ GroupedFp8RowTmaMaps maps, const float* __restrict__ x_scales,
    const __nv_bfloat16* __restrict__ w_scales, __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_partials, int groups, int n_g, int k_g, int tokens, int group_rows,
    int full_tiles, int tail_tiles, int split_ctas) {
    static_assert(Stages == 2 && (BR / WR) * (BT / WT) == 8 && ((WT / 8) % 2) == 0);
    constexpr int kProdThreads = 128;
    constexpr int kWarpsTokens = BT / WT;
    constexpr int kMmaRows     = WR / 16;
    constexpr int kMmaTokens   = WT / 8;
    using Storage              = GroupedFp8RowTmaK128Storage<BR, BT, Stages>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights = storage;
    auto* inputs  = weights + Stages * BR * 128;
    auto* full    = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty   = full + Stages;

    const int raw_tid = static_cast<int>(threadIdx.x);
    if (raw_tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, 8);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int total_k128 = k_g >> 7;
    int linear_tile      = static_cast<int>(blockIdx.x);
    int k128_begin       = 0;
    int k128_tiles       = total_k128;
    int split_idx        = 0;
    int partial_slot     = -1;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_k128 / splits;
        const int rem    = total_k128 - per * splits;
        k128_begin       = split_idx * per + (split_idx < rem ? split_idx : rem);
        k128_tiles       = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        decode_tail_split(linear_tile, partial_slot, k128_begin, k128_tiles, total_k128, full_tiles,
                          tail_tiles, split_ctas);
    }

    const int row_tiles = common::div_up(n_g, BR);
    const int tok_tiles = common::div_up(tokens, BT);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(linear_tile, row_tiles, tok_tiles, group_rows, g, row_tile, tok_tile);
    const int row_begin   = row_tile * BR;
    const int token_begin = tok_tile * BT;
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && k128_tiles > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 4194304LL);
    const int k_phase = use_k_phase ? ((row_tile * 7) % k128_tiles) : 0;
    auto rot_k        = [&](int idx) -> int {
        int oi = idx + k_phase;
        if (oi >= k128_tiles) { oi -= k128_tiles; }
        return k128_begin + oi;
    };

    if (raw_tid < kProdThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        if (raw_tid == 0 && k128_tiles > 0) {
            auto issue_code_tma = [&](int slot, int k128_global) {
                common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 128);
                common::tma_load_3d(inputs + slot * BT * 128, &maps.activation, k128_global * 128,
                                    g, token_begin, full + slot);
                common::tma_load_3d(weights + slot * BR * 128, &maps.weight, k128_global * 128,
                                    row_begin, g, full + slot);
            };
            int i        = 0;
            unsigned par = 0U;
            for (; i + 2 <= k128_tiles; i += 2) {
                common::cta_mbarrier_wait(empty + 0, 1U ^ par);
                issue_code_tma(0, rot_k(i));
                common::cta_mbarrier_wait(empty + 1, 1U ^ par);
                issue_code_tma(1, rot_k(i + 1));
                par ^= 1U;
            }
            if (i < k128_tiles) {
                common::cta_mbarrier_wait(empty + 0, 1U ^ par);
                issue_code_tma(0, rot_k(i));
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");

    const int tid  = raw_tid - kProdThreads;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr   = warp / kWarpsTokens;
    const int wt   = warp - wr * kWarpsTokens;

    auto release_slot = [&](int s) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
    };

    float accum[kMmaRows][kMmaTokens][4]{};
    unsigned af[2][kMmaRows][4];
    unsigned bf[2][kMmaTokens][2];

    auto load_a_one = [&](const unsigned char* ws, int buf, int step, int mi) {
        const int row = wr * WR + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int col = step * 32 + (lane >> 4) * 16;
        common::ldmatrix_x4(af[buf][mi][0], af[buf][mi][1], af[buf][mi][2], af[buf][mi][3],
                            common::smem_addr(ws + fp8_k128_swizzle(row, col)));
    };
    auto load_b_pair = [&](const unsigned char* xs, int buf, int step, int n2) {
        const int ni    = n2 << 1;
        const int token = wt * WT + (ni + (lane >> 4)) * 8 + (lane & 7);
        const int col   = step * 32 + ((lane >> 3) & 1) * 16;
        common::ldmatrix_x4(bf[buf][ni][0], bf[buf][ni][1], bf[buf][ni + 1][0], bf[buf][ni + 1][1],
                            common::smem_addr(xs + fp8_k128_swizzle(token, col)));
    };

    if (k128_tiles > 0) {
        common::cta_mbarrier_wait(full + 0, 0);
#pragma unroll
        for (int mi = 0; mi < kMmaRows; ++mi) { load_a_one(weights, 0, 0, mi); }
#pragma unroll
        for (int n2 = 0; n2 < kMmaTokens / 2; ++n2) { load_b_pair(inputs, 0, 0, n2); }
    }

    constexpr int kNumA      = kMmaRows;
    constexpr int kNumB      = kMmaTokens / 2;
    constexpr int kNLoads    = kNumA + kNumB;
    constexpr int kPairs     = (kNumA < kNumB) ? kNumA : kNumB;
    constexpr int kTotalMmas = kMmaRows * kMmaTokens;
    constexpr int kHalfM     = kMmaRows / 2;
    constexpr int kTailMmas  = (kMmaRows - kHalfM) * kMmaTokens;

#pragma unroll 1
    for (int kt = 0; kt < k128_tiles; ++kt) {
        const int slot       = kt & 1;
        const int next_slot  = slot ^ 1;
        const int next_phase = ((kt + 1) >> 1) & 1;
        const bool has_next  = (kt + 1 < k128_tiles);
        const unsigned char* ws   = weights + slot * BR * 128;
        const unsigned char* xs   = inputs + slot * BT * 128;
        const unsigned char* ws_n = weights + next_slot * BR * 128;
        const unsigned char* xs_n = inputs + next_slot * BT * 128;

        auto run_step = [&]<int Step>() {
            constexpr int cur    = Step & 1;
            constexpr int nxt    = cur ^ 1;
            constexpr int kLStep = (kTotalMmas >= 2 * kNLoads) ? 2 : 1;
            auto emit_mma        = [&]<int Idx>() {
                constexpr int mi = Idx / kMmaTokens;
                constexpr int ni = Idx % kMmaTokens;
                if constexpr ((Idx % kLStep) == 0 && (Idx / kLStep) < kNLoads) {
                    constexpr int ld = Idx / kLStep;
                    if constexpr (ld < 2 * kPairs) {
                        if constexpr ((ld & 1) == 0) {
                            load_a_one(ws, nxt, Step + 1, ld >> 1);
                        } else {
                            load_b_pair(xs, nxt, Step + 1, ld >> 1);
                        }
                    } else if constexpr (kNumA > kNumB) {
                        load_a_one(ws, nxt, Step + 1, kPairs + (ld - 2 * kPairs));
                    } else {
                        load_b_pair(xs, nxt, Step + 1, kPairs + (ld - 2 * kPairs));
                    }
                }
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3(a[0], a[1], a[2], a[3], af[cur][mi][0], af[cur][mi][1],
                                     af[cur][mi][2], af[cur][mi][3], bf[cur][ni][0],
                                     bf[cur][ni][1]);
            };
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                (emit_mma.template operator()<static_cast<int>(Is)>(), ...);
            }(std::make_index_sequence<kTotalMmas>{});
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        run_step.template operator()<2>();

#pragma unroll
        for (int mi = 0; mi < kHalfM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1],
                                     af[1][mi][2], af[1][mi][3], bf[1][ni][0], bf[1][ni][1]);
            }
        }
        release_slot(slot);
        if (has_next) { common::cta_mbarrier_wait(full + next_slot, next_phase); }

        constexpr int kNextStep = (kTailMmas >= 2 * kNLoads) ? 2 : 1;
        auto emit_step3_hi      = [&]<int J>() {
            constexpr int mi = kHalfM + J / kMmaTokens;
            constexpr int ni = J % kMmaTokens;
            if constexpr ((J % kNextStep) == 0 && (J / kNextStep) < kNLoads) {
                if (has_next) {
                    constexpr int ld = J / kNextStep;
                    if constexpr (ld < 2 * kPairs) {
                        if constexpr ((ld & 1) == 0) {
                            load_a_one(ws_n, 0, 0, ld >> 1);
                        } else {
                            load_b_pair(xs_n, 0, 0, ld >> 1);
                        }
                    } else if constexpr (kNumA > kNumB) {
                        load_a_one(ws_n, 0, 0, kPairs + (ld - 2 * kPairs));
                    } else {
                        load_b_pair(xs_n, 0, 0, kPairs + (ld - 2 * kPairs));
                    }
                }
            }
            auto& a = accum[mi][ni];
            common::mma_fp8_e4m3(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1], af[1][mi][2],
                                 af[1][mi][3], bf[1][ni][0], bf[1][ni][1]);
        };
        [&]<std::size_t... Js>(std::index_sequence<Js...>) {
            (emit_step3_hi.template operator()<static_cast<int>(Js)>(), ...);
        }(std::make_index_sequence<kTailMmas>{});
    }

    const __nv_bfloat16* ws_g = w_scales + static_cast<std::int64_t>(g) * n_g;
    float xs0_arr[kMmaTokens];
    float xs1_arr[kMmaTokens];
#pragma unroll
    for (int ni = 0; ni < kMmaTokens; ++ni) {
        const int t0 = token_begin + wt * WT + ni * 8 + ((lane & 3) << 1);
        xs0_arr[ni]  = (Full || t0 < tokens)
                           ? __ldg(x_scales + static_cast<std::int64_t>(t0) * groups + g)
                           : 0.0F;
        xs1_arr[ni]  = (Full || t0 + 1 < tokens)
                           ? __ldg(x_scales + static_cast<std::int64_t>(t0 + 1) * groups + g)
                           : 0.0F;
    }
#pragma unroll
    for (int mi = 0; mi < kMmaRows; ++mi) {
        const int r0   = row_begin + wr * WR + mi * 16 + (lane >> 2);
        const float w0 = (Full || r0 < n_g) ? __bfloat162float(__ldg(ws_g + r0)) : 0.0F;
        const float w8 = (Full || r0 + 8 < n_g) ? __bfloat162float(__ldg(ws_g + r0 + 8)) : 0.0F;
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            accum[mi][ni][0] *= w0 * xs0_arr[ni];
            accum[mi][ni][1] *= w0 * xs1_arr[ni];
            accum[mi][ni][2] *= w8 * xs0_arr[ni];
            accum[mi][ni][3] *= w8 * xs1_arr[ni];
        }
    }

    if constexpr (SplitMode == 1) {
        if (tid == 0) { pdl::trigger_dependents(); }
        const std::int64_t plane_elems = static_cast<std::int64_t>(tokens) * groups * n_g;
        const std::int64_t col_stride  = static_cast<std::int64_t>(groups) * n_g;
        float* plane_g =
            split_partials + static_cast<std::int64_t>(split_idx) * plane_elems +
            static_cast<std::int64_t>(g) * n_g;
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            const int t0   = token_begin + wt * WT + ni * 8 + ((lane & 3) << 1);
            float* col0    = plane_g + static_cast<std::int64_t>(t0) * col_stride;
            float* col1    = col0 + col_stride;
            const bool t0v = Full || (t0 < tokens);
            const bool t1v = Full || (t0 + 1 < tokens);
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int r0  = row_begin + wr * WR + mi * 16 + (lane >> 2);
                const auto& a = accum[mi][ni];
                if (t0v) {
                    if (Full || r0 < n_g) { col0[r0] = a[0]; }
                    if (Full || r0 + 8 < n_g) { col0[r0 + 8] = a[2]; }
                }
                if (t1v) {
                    if (Full || r0 < n_g) { col1[r0] = a[1]; }
                    if (Full || r0 + 8 < n_g) { col1[r0 + 8] = a[3]; }
                }
            }
        }
        return;
    }

    if constexpr (SplitMode == 2) {
        if (partial_slot >= 0) {
            if (tid == 0) { pdl::trigger_dependents(); }
            float* dst = split_partials + static_cast<std::int64_t>(partial_slot) * BR * BT;
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int rl0 = wr * WR + mi * 16 + (lane >> 2);
#pragma unroll
                for (int ni = 0; ni < kMmaTokens; ++ni) {
                    const int tl0 = wt * WT + ni * 8 + ((lane & 3) << 1);
                    const auto& a = accum[mi][ni];
                    dst[tl0 * BR + rl0]             = a[0];
                    dst[(tl0 + 1) * BR + rl0]       = a[1];
                    dst[tl0 * BR + (rl0 + 8)]       = a[2];
                    dst[(tl0 + 1) * BR + (rl0 + 8)] = a[3];
                }
            }
            return;
        }
    }

    const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
    const int gid = lane >> 2;
    const int lid = lane & 3;
#pragma unroll
    for (int mi = 0; mi < kMmaRows; ++mi) {
        const int gr = row_begin + wr * WR + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            const int gt  = token_begin + wt * WT + ni * 8 + 2 * lid;
            const auto& a = accum[mi][ni];
            store_mma_fragment_warp_bf16<true, false, !Full>(
                tile_out, IdentityEpilogue{}, gr, gt, make_float4(a[0], a[1], a[2], a[3]), n_g,
                tokens);
        }
    }
}

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks>
void launch_fp8_row_a8_tma_k128_ws(const std::uint8_t* x_codes, const float* x_scales,
                                   const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                                   const GroupedLaunchCommon& c, const GroupedSplitPlan& plan,
                                   int group_rows) {
    const int row_tiles   = common::div_up(c.n_g, BR);
    const int tok_tiles   = common::div_up(c.tokens, BT);
    const int total_tiles = c.groups * row_tiles * tok_tiles;
    const bool is_full    = ((c.tokens % BT) == 0) && ((c.n_g % BR) == 0) &&
                         (((c.groups * c.n_g) & 1) == 0);

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BR, BT);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    const GroupedFp8RowTmaMaps maps{
        make_grouped_fp8_x_tma_map(x_codes, c.groups, c.tokens, c.k_g, BT, 128, true),
        make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 128, true),
    };

    auto launch = [&]<int Mode, bool Full>() {
        constexpr auto kernel =
            grouped_fp8_row_a8_tma_k128_ws_kernel<BR, BT, WR, WT, Stages, MinBlocks, Mode, Full>;
        constexpr int kSmem = GroupedFp8RowTmaK128Storage<BR, BT, Stages>::kSharedBytes;
        const int shared    = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, 384, shared, c.stream>>>(maps, x_scales, w_scales, c.out, partials, c.groups,
                                                c.n_g, c.k_g, c.tokens, group_rows, plan.full_tiles,
                                                plan.tail_tiles, plan.split_ctas);
        CUDA_CHECK(cudaGetLastError());
    };

    if (plan.mode == 1) {
        if (is_full) {
            launch.template operator()<1, true>();
        } else {
            launch.template operator()<1, false>();
        }
        launch_grouped_splitk_reduce(partials, c.out, c.groups, c.n_g, c.tokens, plan.splits,
                                     c.stream);
    } else if (plan.mode == 2) {
        if (is_full) {
            launch.template operator()<2, true>();
        } else {
            launch.template operator()<2, false>();
        }
        launch_grouped_tail_reduce<BR, BT>(partials, c.out, c, group_rows, plan);
    } else {
        if (is_full) {
            launch.template operator()<0, true>();
        } else {
            launch.template operator()<0, false>();
        }
    }
}

struct Fp8RowRoute {
    enum Kind : std::uint8_t {
        Gemv,
        SlicedK,
        FusedTma,
        Tma64x64,
        Tma64x128,
        Tma128x64,
        Tma128x128,
        Tma128x256,
    } kind  = Gemv;
    int br  = 64;
    int bt  = 64;
    int occ = 2;
    GroupedSplitPlan split{};
};

Fp8RowRoute plan_fp8_row_route(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                               std::int32_t tokens, ActivationPolicy policy, int sm_count,
                               bool for_a8_tma, bool ptrs_aligned = true) {
    if (tokens <= 2) { return {Fp8RowRoute::Gemv, 1, 1, 2, {}}; }
    if (policy == ActivationPolicy::A16Only) {
        return ((k_g % 64) == 0 && ptrs_aligned) ? Fp8RowRoute{Fp8RowRoute::SlicedK, 16, 16, 2, {}}
                                                 : Fp8RowRoute{Fp8RowRoute::Gemv, 1, 1, 2, {}};
    }
    const int sliced_max_t = (!for_a8_tma && groups * n_g <= 1024) ? 16 : 32;
    if (tokens <= sliced_max_t || !ptrs_aligned || (k_g % 128) != 0) {
        return ((k_g % 64) == 0 && ptrs_aligned) ? Fp8RowRoute{Fp8RowRoute::SlicedK, 16, 16, 2, {}}
                                                 : Fp8RowRoute{Fp8RowRoute::Gemv, 1, 1, 2, {}};
    }
    if (!for_a8_tma) { return {Fp8RowRoute::FusedTma, 128, 128, 1, {}}; }

    const int k_tiles    = k_g >> 7;
    const int total_rows = groups * n_g;
    auto pick            = [&](Fp8RowRoute::Kind k, int br, int bt, int occ) -> Fp8RowRoute {
        const int tiles = groups * common::div_up(n_g, br) * common::div_up(tokens, bt);
        const auto sp   = plan_grouped_split(tiles, k_tiles, sm_count, occ, 2, 8, true, br * bt);
        return {k, br, bt, occ, sp};
    };
    if (tokens <= 64) { return pick(Fp8RowRoute::Tma64x64, 64, 64, 2); }
    if (tokens <= 96) {
        return (total_rows > 1024 && n_g >= 256) ? pick(Fp8RowRoute::Tma128x64, 128, 64, 2)
                                                 : pick(Fp8RowRoute::Tma64x64, 64, 64, 2);
    }
    if (tokens <= 192) {
        return (tokens == 128 && total_rows > 1024) ? pick(Fp8RowRoute::Tma64x128, 64, 128, 2)
                                                    : pick(Fp8RowRoute::Tma64x64, 64, 64, 2);
    }
    if (tokens <= 1024) {
        const int tiles_128 = groups * common::div_up(n_g, 128) * common::div_up(tokens, 128);
        if (tiles_128 >= (sm_count * 2) / 3) { return pick(Fp8RowRoute::Tma128x128, 128, 128, 1); }
        return pick(Fp8RowRoute::Tma64x64, 64, 64, 2);
    }
    // T >= 2048: 128x256_K128_S2 384t WS + Cross-Slot ldmatrix + streaming stores!
    const int tiles_128x256 = groups * common::div_up(n_g, 128) * common::div_up(tokens, 256);
    if (n_g >= 128 && tiles_128x256 >= sm_count) {
        return pick(Fp8RowRoute::Tma128x256, 128, 256, 1);
    }
    return pick(Fp8RowRoute::Tma128x128, 128, 128, 1);
}

} // namespace

std::size_t grouped_fp8_row_workspace_bytes(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                                            ActivationPolicy policy, std::int32_t min_tokens,
                                            std::int32_t max_tokens, int sm_count) {
    std::size_t max_bytes = 0ULL;
    if (policy != ActivationPolicy::A16Only) {
        max_bytes = grouped_fused_bf16_fp8_workspace_bytes(groups, n_g, k_g, min_tokens, max_tokens,
                                                           sm_count);
    }
    auto consider = [&](std::int32_t t) {
        if (t < min_tokens || t > max_tokens) { return; }
        const auto r = plan_fp8_row_route(groups, n_g, k_g, t, policy, sm_count, true);
        max_bytes    = std::max(
            max_bytes, grouped_splitk_partial_bytes(r.split, groups, n_g, t, r.br, r.bt));
        if (r.kind >= Fp8RowRoute::Tma64x64) {
            max_bytes =
                std::max(max_bytes, grouped_tail_max_partial_bytes(sm_count, r.occ, r.br, r.bt));
        }
    };
    consider(min_tokens);
    consider(max_tokens);
    for (const int t : {17, 24, 32, 33, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096}) {
        consider(t);
    }
    return max_bytes;
}

void launch_grouped_fp8_row_bf16(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                                 const __nv_bfloat16* w_scales, ActivationPolicy policy,
                                 const GroupedLaunchCommon& c) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(w_codes) & 15U) == 0U);
    const auto route =
        plan_fp8_row_route(c.groups, c.n_g, c.k_g, c.tokens, policy, c.sm_count, false, aligned);
    if (route.kind == Fp8RowRoute::Gemv) {
        const int total_rows = c.groups * c.n_g;
        const bool use_kw1   = (total_rows >= 512) && (total_rows <= 4096);
        const bool use_r4    = (total_rows >= c.sm_count * 32) && (c.k_g >= 2048);
        if (use_kw1) {
            if (total_rows <= 1024) {
                if (c.tokens == 1) {
                    launch_fp8_row_a16_gemv<2, 1, 1, Cache::cg>(x, w_codes, w_scales, c);
                } else if (c.tokens == 2) {
                    launch_fp8_row_a16_gemv<2, 1, 2, Cache::cg>(x, w_codes, w_scales, c);
                } else if (c.tokens <= 4) {
                    launch_fp8_row_a16_gemv<2, 1, 4, Cache::cg>(x, w_codes, w_scales, c);
                } else {
                    launch_fp8_row_a16_gemv<2, 1, 6, Cache::cg>(x, w_codes, w_scales, c);
                }
                return;
            }
            if (c.tokens == 1) {
                launch_fp8_row_a16_gemv<4, 1, 1, Cache::cg>(x, w_codes, w_scales, c);
            } else if (c.tokens == 2) {
                launch_fp8_row_a16_gemv<4, 1, 2, Cache::cg>(x, w_codes, w_scales, c);
            } else if (c.tokens <= 4) {
                launch_fp8_row_a16_gemv<4, 1, 4, Cache::cg>(x, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a16_gemv<4, 1, 6, Cache::cg>(x, w_codes, w_scales, c);
            }
            return;
        }
        if (c.tokens == 1) {
            if (use_r4) {
                launch_fp8_row_a16_gemv<4, 4, 1, Cache::cg>(x, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a16_gemv<1, 8, 1, Cache::cg>(x, w_codes, w_scales, c);
            }
        } else if (c.tokens == 2) {
            if (use_r4) {
                launch_fp8_row_a16_gemv<4, 4, 2, Cache::cg>(x, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a16_gemv<1, 8, 2, Cache::cg>(x, w_codes, w_scales, c);
            }
        } else if (c.tokens <= 4) {
            launch_fp8_row_a16_gemv<4, 1, 4, Cache::cg>(x, w_codes, w_scales, c);
        } else {
            launch_fp8_row_a16_gemv<4, 1, 6, Cache::cg>(x, w_codes, w_scales, c);
        }
        return;
    }
    if (route.kind == Fp8RowRoute::SlicedK) {
        const int total_rows = c.groups * c.n_g;
        if (c.tokens <= 8) {
            launch_fp8_row_a16_sliced_k<16, 8, 8, 64, 2, 2>(x, w_codes, w_scales, c);
        } else if (c.tokens <= 16) {
            launch_fp8_row_a16_sliced_k<16, 16, 8, 64, 2, 2>(x, w_codes, w_scales, c);
        } else {
            if (total_rows >= 4096 && (c.k_g % 128) == 0) {
                launch_fp8_row_a16_sliced_k<32, 32, 4, 128, 2, 1>(x, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a16_sliced_k<16, 32, 8, 64, 2, 1>(x, w_codes, w_scales, c);
            }
        }
        return;
    }
    launch_grouped_fused_bf16_fp8_tma(x, w_codes, w_scales, false, c);
}

void launch_grouped_fp8_row_a8(const std::uint8_t* x_codes, const float* x_scales,
                               const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                               const GroupedLaunchCommon& c) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x_codes) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(w_codes) & 15U) == 0U);
    const auto route = plan_fp8_row_route(c.groups, c.n_g, c.k_g, c.tokens,
                                          ActivationPolicy::AllowA8, c.sm_count, true, aligned);
    switch (route.kind) {
    case Fp8RowRoute::Gemv: {
        const int total_rows = c.groups * c.n_g;
        const bool use_kw1   = (total_rows >= 512) && (total_rows <= 4096);
        const bool use_r4    = (total_rows >= c.sm_count * 32) && (c.k_g >= 2048);
        if (use_kw1) {
            if (total_rows <= 1024) {
                if (c.tokens == 1) {
                    launch_fp8_row_a8_gemv<2, 1, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                               c);
                } else if (c.tokens == 2) {
                    launch_fp8_row_a8_gemv<2, 1, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                               c);
                } else if (c.tokens <= 4) {
                    launch_fp8_row_a8_gemv<2, 1, 4, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                               c);
                } else {
                    launch_fp8_row_a8_gemv<2, 1, 6, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                               c);
                }
                return;
            }
            if (c.tokens == 1) {
                launch_fp8_row_a8_gemv<4, 1, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else if (c.tokens == 2) {
                launch_fp8_row_a8_gemv<4, 1, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else if (c.tokens <= 4) {
                launch_fp8_row_a8_gemv<4, 1, 4, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a8_gemv<4, 1, 6, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            }
            return;
        }
        if (c.tokens == 1) {
            if (use_r4) {
                launch_fp8_row_a8_gemv<4, 4, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a8_gemv<1, 8, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            }
        } else if (c.tokens == 2) {
            if (use_r4) {
                launch_fp8_row_a8_gemv<4, 4, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else {
                launch_fp8_row_a8_gemv<1, 8, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            }
        } else if (c.tokens <= 4) {
            launch_fp8_row_a8_gemv<4, 1, 4, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
        } else {
            launch_fp8_row_a8_gemv<4, 1, 6, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
        }
        return;
    }
    case Fp8RowRoute::SlicedK: {
        if (c.tokens <= 8) {
            launch_fp8_row_a8_sliced_k<16, 8, 8, 64, 2, 2>(x_codes, x_scales, w_codes, w_scales, c);
        } else if (c.tokens <= 16) {
            launch_fp8_row_a8_sliced_k<16, 16, 8, 64, 2, 2>(x_codes, x_scales, w_codes, w_scales,
                                                            c);
        } else {
            launch_fp8_row_a8_sliced_k<16, 32, 8, 64, 2, 2>(x_codes, x_scales, w_codes, w_scales,
                                                            c);
        }
        return;
    }
    case Fp8RowRoute::Tma64x64:
        launch_fp8_row_a8_tma_k128<64, 64, 32, 16, 3, 2, true>(x_codes, x_scales, w_codes, w_scales,
                                                               c, route.split, 16);
        return;
    case Fp8RowRoute::Tma64x128:
        launch_fp8_row_a8_tma_k128<64, 128, 32, 32, 2, 2, true>(x_codes, x_scales, w_codes,
                                                                w_scales, c, route.split, 16);
        return;
    case Fp8RowRoute::Tma128x64:
        launch_fp8_row_a8_tma_k128<128, 64, 32, 32, 2, 2, true>(x_codes, x_scales, w_codes,
                                                                w_scales, c, route.split, 8);
        return;
    case Fp8RowRoute::Tma128x128:
    case Fp8RowRoute::FusedTma:
        launch_fp8_row_a8_tma_k128<128, 128, 64, 32, 3, 1, false>(x_codes, x_scales, w_codes,
                                                                  w_scales, c, route.split, 8);
        return;
    case Fp8RowRoute::Tma128x256:
        launch_fp8_row_a8_tma_k128_ws<128, 256, 64, 64, 2, 1>(x_codes, x_scales, w_codes, w_scales,
                                                              c, route.split, 8);
        return;
    }
}

} // namespace ninfer::ops::sm12x::grouped
