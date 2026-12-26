#include "shared/sm12x/linear/grouped/grouped_common.cuh"

#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace ninfer::ops::sm12x::grouped {
namespace {

// ============================================================================
// 1. MXFP8 A16 & A8 Decode GEMV / SIMT (T = 1..2, arbitrary N_g, K_g)
//    V=32 per lane => 2 x uint4 codes + 1 exact UE8M0 scale byte/lane
// ============================================================================

template <Cache Policy>
__device__ __forceinline__ uint4 load_u4_mxfp8(const void* p) {
    if constexpr (Policy == Cache::ca) {
        return common::load_vec<uint4>(p);
    } else {
        return __ldcg(reinterpret_cast<const uint4*>(p));
    }
}

__device__ __forceinline__ void decode_fp8x8_to_f32(uint2 packed, float (&w)[8]) {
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

__device__ __forceinline__ void mac_f32x8_bf16x8(const float (&w)[8], uint4 xv, float& p0,
                                                 float& p1) {
    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
    p0              = fmaf(w[0], x0.x, p0);
    p1              = fmaf(w[1], x0.y, p1);
    p0              = fmaf(w[2], x1.x, p0);
    p1              = fmaf(w[3], x1.y, p1);
    p0              = fmaf(w[4], x2.x, p0);
    p1              = fmaf(w[5], x2.y, p1);
    p0              = fmaf(w[6], x3.x, p0);
    p1              = fmaf(w[7], x3.y, p1);
}

__device__ __forceinline__ void mac_f32x8_fp8x8(const float (&w)[8], uint2 xv, float& p0,
                                                float& p1) {
    float xf[8];
    decode_fp8x8_to_f32(xv, xf);
    p0 = fmaf(w[0], xf[0], p0);
    p1 = fmaf(w[1], xf[1], p1);
    p0 = fmaf(w[2], xf[2], p0);
    p1 = fmaf(w[3], xf[3], p1);
    p0 = fmaf(w[4], xf[4], p0);
    p1 = fmaf(w[5], xf[5], p1);
    p0 = fmaf(w[6], xf[6], p0);
    p1 = fmaf(w[7], xf[7], p1);
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache, bool FullTokens>
__global__ __launch_bounds__(RowsPerCta* KWarps * 32, 2) void grouped_mxfp8_a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, __nv_bfloat16* __restrict__ out, int groups, int n_g,
    int k_g, int tokens) {
    constexpr int kGroupsPerStep = KWarps * 32;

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

    float acc[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) { acc[t] = 0.0F; }

    const int k_groups          = k_g >> 5;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;
    const __nv_bfloat16* x_base =
        x + (static_cast<std::int64_t>(tok_base) * groups + g) * k_g;

    if (row < n_g) {
        const std::int64_t row_idx = static_cast<std::int64_t>(g) * n_g + row;
        const std::uint8_t* wc     = w_codes + row_idx * k_g;
        const std::uint8_t* ws     = w_scales + row_idx * k_groups;

        for (int kg = k_warp * 32 + lane; kg < k_groups; kg += kGroupsPerStep) {
            const int k0        = kg << 5;
            const uint4 c_lo    = load_u4_mxfp8<WCache>(wc + k0);
            const uint4 c_hi    = load_u4_mxfp8<WCache>(wc + k0 + 16);
            const float w_scale = common::ue8m0_to_float(__ldg(ws + kg));

            const uint2 chunks[4] = {
                make_uint2(c_lo.x, c_lo.y),
                make_uint2(c_lo.z, c_lo.w),
                make_uint2(c_hi.x, c_hi.y),
                make_uint2(c_hi.z, c_hi.w),
            };
            float p0[ActiveTokens];
            float p1[ActiveTokens];
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                p0[t] = 0.0F;
                p1[t] = 0.0F;
            }
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                float wf[8];
                decode_fp8x8_to_f32(chunks[ch], wf);
                const int col = k0 + ch * 8;
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const uint4 xv = load_u4_mxfp8<Cache::ca>(
                            x_base + static_cast<std::int64_t>(t) * x_stride + col);
                        mac_f32x8_bf16x8(wf, xv, p0[t], p1[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) { acc[t] = fmaf(p0[t] + p1[t], w_scale, acc[t]); }
            }
        }
    }

    float warp_sum[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) { warp_sum[t] = common::warp_reduce_sum(acc[t]); }

    if constexpr (KWarps == 1) {
        if (lane == 0 && row < n_g) {
            const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
            __nv_bfloat16* out_base =
                out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    out_base[static_cast<std::int64_t>(t) * out_stride] =
                        __float2bfloat16_rn(warp_sum[t]);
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
        const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
        __nv_bfloat16* out_base =
            out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            if (FullTokens || t < active_t) {
                float total = smem[row_grp][0][t];
#pragma unroll
                for (int kw = 1; kw < KWarps; ++kw) { total += smem[row_grp][kw][t]; }
                out_base[static_cast<std::int64_t>(t) * out_stride] = __float2bfloat16_rn(total);
            }
        }
    }
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache, bool FullTokens>
__global__ __launch_bounds__(RowsPerCta* KWarps * 32, 2) void grouped_mxfp8_a8_gemv_kernel(
    const std::uint8_t* __restrict__ x_codes, const std::uint8_t* __restrict__ x_scales,
    const std::uint8_t* __restrict__ w_codes, const std::uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ out, int groups, int n_g, int k_g, int tokens) {
    constexpr int kGroupsPerStep = KWarps * 32;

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

    float acc[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) { acc[t] = 0.0F; }

    const int k_groups           = k_g >> 5;
    const std::int64_t xc_stride = static_cast<std::int64_t>(groups) * k_g;
    const std::int64_t xs_stride = static_cast<std::int64_t>(groups) * k_groups;
    const std::uint8_t* xc_base =
        x_codes + (static_cast<std::int64_t>(tok_base) * groups + g) * k_g;
    const std::uint8_t* xs_base =
        x_scales + (static_cast<std::int64_t>(tok_base) * groups + g) * k_groups;

    if (row < n_g) {
        const std::int64_t row_idx = static_cast<std::int64_t>(g) * n_g + row;
        const std::uint8_t* wc     = w_codes + row_idx * k_g;
        const std::uint8_t* ws     = w_scales + row_idx * k_groups;

        for (int kg = k_warp * 32 + lane; kg < k_groups; kg += kGroupsPerStep) {
            const int k0        = kg << 5;
            const uint4 c_lo    = load_u4_mxfp8<WCache>(wc + k0);
            const uint4 c_hi    = load_u4_mxfp8<WCache>(wc + k0 + 16);
            const float w_scale = common::ue8m0_to_float(__ldg(ws + kg));

            const uint2 chunks[4] = {
                make_uint2(c_lo.x, c_lo.y),
                make_uint2(c_lo.z, c_lo.w),
                make_uint2(c_hi.x, c_hi.y),
                make_uint2(c_hi.z, c_hi.w),
            };
            float p0[ActiveTokens];
            float p1[ActiveTokens];
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                p0[t] = 0.0F;
                p1[t] = 0.0F;
            }
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                float wf[8];
                decode_fp8x8_to_f32(chunks[ch], wf);
                const int col = k0 + ch * 8;
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const uint2 xv = common::load_vec<uint2>(
                            xc_base + static_cast<std::int64_t>(t) * xc_stride + col);
                        mac_f32x8_fp8x8(wf, xv, p0[t], p1[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    const float xs = common::ue8m0_to_float(
                        __ldg(xs_base + static_cast<std::int64_t>(t) * xs_stride + kg));
                    acc[t] = fmaf(p0[t] + p1[t], w_scale * xs, acc[t]);
                }
            }
        }
    }

    float warp_sum[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) { warp_sum[t] = common::warp_reduce_sum(acc[t]); }

    if constexpr (KWarps == 1) {
        if (lane == 0 && row < n_g) {
            const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
            __nv_bfloat16* out_base =
                out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    out_base[static_cast<std::int64_t>(t) * out_stride] =
                        __float2bfloat16_rn(warp_sum[t]);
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
        const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
        __nv_bfloat16* out_base =
            out + (static_cast<std::int64_t>(tok_base) * groups + g) * n_g + row;
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            if (FullTokens || t < active_t) {
                float total = smem[row_grp][0][t];
#pragma unroll
                for (int kw = 1; kw < KWarps; ++kw) { total += smem[row_grp][kw][t]; }
                out_base[static_cast<std::int64_t>(t) * out_stride] = __float2bfloat16_rn(total);
            }
        }
    }
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache>
void launch_mxfp8_a16_gemv(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                           const std::uint8_t* w_scales, const GroupedLaunchCommon& c) {
    const bool full_t = (c.tokens % ActiveTokens) == 0;
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, RowsPerCta)),
                    static_cast<unsigned>(common::div_up(c.tokens, ActiveTokens)),
                    static_cast<unsigned>(c.groups));
    const dim3 block(static_cast<unsigned>(RowsPerCta * KWarps * 32));
    if (full_t) {
        grouped_mxfp8_a16_gemv_kernel<RowsPerCta, KWarps, ActiveTokens, WCache, true>
            <<<grid, block, 0, c.stream>>>(x, w_codes, w_scales, c.out, c.groups, c.n_g, c.k_g,
                                           c.tokens);
    } else {
        grouped_mxfp8_a16_gemv_kernel<RowsPerCta, KWarps, ActiveTokens, WCache, false>
            <<<grid, block, 0, c.stream>>>(x, w_codes, w_scales, c.out, c.groups, c.n_g, c.k_g,
                                           c.tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int RowsPerCta, int KWarps, int ActiveTokens, Cache WCache>
void launch_mxfp8_a8_gemv(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                          const std::uint8_t* w_codes, const std::uint8_t* w_scales,
                          const GroupedLaunchCommon& c) {
    const bool full_t = (c.tokens % ActiveTokens) == 0;
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, RowsPerCta)),
                    static_cast<unsigned>(common::div_up(c.tokens, ActiveTokens)),
                    static_cast<unsigned>(c.groups));
    const dim3 block(static_cast<unsigned>(RowsPerCta * KWarps * 32));
    if (full_t) {
        grouped_mxfp8_a8_gemv_kernel<RowsPerCta, KWarps, ActiveTokens, WCache, true>
            <<<grid, block, 0, c.stream>>>(x_codes, x_scales, w_codes, w_scales, c.out, c.groups,
                                           c.n_g, c.k_g, c.tokens);
    } else {
        grouped_mxfp8_a8_gemv_kernel<RowsPerCta, KWarps, ActiveTokens, WCache, false>
            <<<grid, block, 0, c.stream>>>(x_codes, x_scales, w_codes, w_scales, c.out, c.groups,
                                           c.n_g, c.k_g, c.tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 2. MXFP8 A16 Sliced-K MMA (T = 3..32 & A16Only Prefill)
// ============================================================================

template <int BR, int BT, int KWarps, int WarpK, int Stages>
struct GroupedMxfp8A16SlicedStorage {
    static constexpr int kBlockK  = KWarps * WarpK;
    static constexpr int kCodes   = Stages * BR * kBlockK;
    static constexpr int kAct     = Stages * KWarps * BT * WarpK * 2;
    static constexpr int kScales  = Stages * BR * (kBlockK / 32);
    static constexpr int kStaging = kCodes + kAct + kScales;
    static constexpr int kMR      = (BR + 15) / 16;
    static constexpr int kMT      = (BT + 7) / 8;
    static constexpr int kPartial = KWarps * kMR * 16 * kMT * 8 * sizeof(float);
    static constexpr int kBytes   = kStaging > kPartial ? kStaging : kPartial;
};

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
__global__ __launch_bounds__(KWarps * 32, MinBlocks) void grouped_mxfp8_a16_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, __nv_bfloat16* __restrict__ out, int groups, int n_g,
    int k_g, int tokens) {
    using Storage          = GroupedMxfp8A16SlicedStorage<BR, BT, KWarps, WarpK, Stages>;
    constexpr int kBlockK  = KWarps * WarpK;
    constexpr int kThreads = KWarps * 32;
    constexpr int MR       = Storage::kMR;
    constexpr int MT       = Storage::kMT;

    extern __shared__ __align__(128) unsigned char raw[];
    auto* code_s  = raw;
    auto* act_s   = reinterpret_cast<__nv_bfloat16*>(raw + Storage::kCodes);
    auto* scale_s = raw + Storage::kCodes + Storage::kAct;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int row0     = static_cast<int>(blockIdx.x) * BR;
    const int tok0     = static_cast<int>(blockIdx.y) * BT;
    const int g        = static_cast<int>(blockIdx.z);
    const int k_groups = common::div_up(k_g, kBlockK);
    const int ks_dim   = k_g >> 5;

    const std::uint8_t* wc_g    = w_codes + static_cast<std::int64_t>(g) * n_g * k_g;
    const std::uint8_t* ws_g    = w_scales + static_cast<std::int64_t>(g) * n_g * ks_dim;
    const __nv_bfloat16* x_g    = x + static_cast<std::int64_t>(g) * k_g;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;

    float accum[MR][MT][4]{};

    auto stage = [&](int slot, int grp) {
        const int kb = grp * kBlockK;
        for (int item = tid; item < BR * (kBlockK / 16); item += kThreads) {
            const int lr     = item / (kBlockK / 16);
            const int chunk  = item % (kBlockK / 16);
            const int r      = row0 + lr;
            const int kk     = kb + chunk * 16;
            const bool valid = (r < n_g) && (kk < k_g);
            common::cp_async_zfill<16, Cache::cg>(
                code_s + slot * BR * kBlockK + lr * kBlockK + (chunk ^ (lr & 7)) * 16,
                wc_g + (valid ? static_cast<std::int64_t>(r) * k_g + kk : 0), valid ? 16 : 0);
        }
        for (int item = tid; item < BR * (kBlockK / 128); item += kThreads) {
            const int lr     = item / (kBlockK / 128);
            const int g128   = item % (kBlockK / 128);
            const int r      = row0 + lr;
            const int kk     = kb + g128 * 128;
            const bool valid = (r < n_g) && (kk < k_g);
            common::cp_async_zfill<4>(
                scale_s + slot * BR * (kBlockK / 32) + item * 4,
                ws_g + (valid ? static_cast<std::int64_t>(r) * ks_dim + (kk >> 5) : 0),
                valid ? 4 : 0);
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
        auto pair      = [&](int lr, int col, unsigned scale_word) -> unsigned {
            if constexpr (BR < 16) {
                if (lr >= BR) { return 0u; }
            }
            const int column = warp * WarpK + col;
            const int byte   = ((column >> 4) ^ (lr & 7)) * 16 + (column & 15);
            const auto bits  = common::load_vec<std::uint16_t>(code_s + slot * BR * kBlockK +
                                                              lr * kBlockK + byte);
            const auto scale = static_cast<std::uint8_t>(scale_word >> (((col & 127) >> 5) * 8));
            return common::fp8_dequant_bf16x2(bits, scale);
        };
#pragma unroll
        for (int sg = 0; sg < WarpK; sg += 128) {
            unsigned packed_scales[MR][2]{};
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
                const int lr       = mi * 16 + gid;
                const auto* source = scale_s + slot * BR * (kBlockK / 32) + lr * (kBlockK / 32) +
                                     warp * (WarpK / 32) + (sg >> 5);
                packed_scales[mi][0] = common::load_vec<unsigned>(source);
                if constexpr (BR >= 16) {
                    packed_scales[mi][1] = common::load_vec<unsigned>(source + 8 * (kBlockK / 32));
                }
            }
#pragma unroll
            for (int kk = sg; kk < sg + 128; kk += 16) {
                unsigned af[MR][4];
#pragma unroll
                for (int mi = 0; mi < MR; ++mi) {
                    const int lr = mi * 16 + gid;
                    const int c  = kk + lid * 2;
                    af[mi][0]    = pair(lr, c, packed_scales[mi][0]);
                    af[mi][1]    = pair(lr + 8, c, packed_scales[mi][1]);
                    af[mi][2]    = pair(lr, c + 8, packed_scales[mi][0]);
                    af[mi][3]    = pair(lr + 8, c + 8, packed_scales[mi][1]);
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
        const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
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
                const int lr  = mi * 16 + gid;
                const int lt  = ni * 8 + 2 * lid;
                const int gr0 = row0 + lr;
                const int gr8 = gr0 + 8;
                const int gt0 = tok0 + lt;
                if (lt < BT && gt0 < tokens) {
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0, a[0]); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0, a[2]); }
                }
                if (lt + 1 < BT && gt0 + 1 < tokens) {
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0 + 1, a[1]); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0 + 1, a[3]); }
                }
            }
        }
    }
}

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
void launch_mxfp8_a16_sliced_k(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                               const std::uint8_t* w_scales, const GroupedLaunchCommon& c) {
    constexpr int kSmem = GroupedMxfp8A16SlicedStorage<BR, BT, KWarps, WarpK, Stages>::kBytes;
    constexpr auto kernel =
        grouped_mxfp8_a16_sliced_k_kernel<BR, BT, KWarps, WarpK, Stages, MinBlocks>;
    const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, BR)),
                    static_cast<unsigned>(common::div_up(c.tokens, BT)),
                    static_cast<unsigned>(c.groups));
    kernel<<<grid, KWarps * 32, shared, c.stream>>>(x, w_codes, w_scales, c.out, c.groups, c.n_g,
                                                    c.k_g, c.tokens);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 3. MXFP8 A8 Sliced-K MMA (T = 3..32, ActivationPacket kPktTagMxfp8A8)
//    Supports BR=8 (padded to 16 in SMEM) and BR=16/32, native QMMA!
// ============================================================================

template <int BR, int BT, int KWarps, int WarpK, int Stages>
struct GroupedMxfp8A8SlicedStorage {
    static constexpr int kPadR    = BR < 16 ? 16 : BR;
    static constexpr int kBlockK  = KWarps * WarpK;
    static constexpr int kWBytes  = Stages * kPadR * kBlockK;
    static constexpr int kXBytes  = Stages * BT * kBlockK;
    static constexpr int kWSBytes = Stages * kPadR * (kBlockK / 32);
    static constexpr int kXSBytes = Stages * BT * (kBlockK / 32);
    static constexpr int kStaging = kWBytes + kXBytes + kWSBytes + kXSBytes;
    static constexpr int kMR      = kPadR / 16;
    static constexpr int kMT      = BT / 8;
    static constexpr int kPartial = KWarps * kMR * kMT * 32 * 4 * sizeof(float);
    static constexpr int kBytes   = kStaging > kPartial ? kStaging : kPartial;
};

__device__ __forceinline__ int mxfp8_sk_swizzle(int row, int col) { return col ^ ((row & 7) * 16); }

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
__global__ __launch_bounds__(KWarps * 32, MinBlocks) void grouped_mxfp8_a8_sliced_k_kernel(
    const std::uint8_t* __restrict__ x_codes, const std::uint8_t* __restrict__ x_scales,
    const std::uint8_t* __restrict__ w_codes, const std::uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ out, int groups, int n_g, int k_g, int tokens) {
    static_assert((BR == 8 || BR % 16 == 0) && BT % 8 == 0 && WarpK % 128 == 0);
    using Storage          = GroupedMxfp8A8SlicedStorage<BR, BT, KWarps, WarpK, Stages>;
    constexpr int kPadR    = Storage::kPadR;
    constexpr int kBlockK  = KWarps * WarpK;
    constexpr int kThreads = KWarps * 32;
    constexpr int MR       = Storage::kMR;
    constexpr int MT       = Storage::kMT;
    constexpr int kSPerRow = kBlockK / 32;

    extern __shared__ __align__(128) unsigned char raw[];
    auto* ws_smem = raw;
    auto* xs_smem = ws_smem + Storage::kWBytes;
    auto* sw_smem = xs_smem + Storage::kXBytes;
    auto* sx_smem = sw_smem + Storage::kWSBytes;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int row0     = static_cast<int>(blockIdx.x) * BR;
    const int tok0     = static_cast<int>(blockIdx.y) * BT;
    const int g        = static_cast<int>(blockIdx.z);
    const int k_groups = common::div_up(k_g, kBlockK);
    const int ks_dim   = k_g >> 5;

    const std::uint8_t* wc_g     = w_codes + static_cast<std::int64_t>(g) * n_g * k_g;
    const std::uint8_t* ws_g     = w_scales + static_cast<std::int64_t>(g) * n_g * ks_dim;
    const std::uint8_t* xc_g     = x_codes + static_cast<std::int64_t>(g) * k_g;
    const std::uint8_t* xs_g     = x_scales + static_cast<std::int64_t>(g) * ks_dim;
    const std::int64_t xc_stride = static_cast<std::int64_t>(groups) * k_g;
    const std::int64_t xs_stride = static_cast<std::int64_t>(groups) * ks_dim;

    auto stage = [&](int slot, int grp) {
        const int kb = grp * kBlockK;
        for (int item = tid; item < kPadR * (kBlockK / 16); item += kThreads) {
            const int lr     = item / (kBlockK / 16);
            const int col    = (item % (kBlockK / 16)) * 16;
            const int r      = row0 + lr;
            const int kk     = kb + col;
            const bool valid = (lr < BR) && (r < n_g) && (kk < k_g);
            common::cp_async_zfill<16, Cache::cg>(
                ws_smem + slot * kPadR * kBlockK + lr * kBlockK + mxfp8_sk_swizzle(lr, col),
                wc_g + (valid ? static_cast<std::int64_t>(r) * k_g + kk : 0), valid ? 16 : 0);
        }
        for (int item = tid; item < BT * (kBlockK / 16); item += kThreads) {
            const int lt     = item / (kBlockK / 16);
            const int col    = (item % (kBlockK / 16)) * 16;
            const int tok    = tok0 + lt;
            const int kk     = kb + col;
            const bool valid = (tok < tokens) && (kk < k_g);
            common::cp_async_zfill<16, Cache::ca>(
                xs_smem + slot * BT * kBlockK + lt * kBlockK + mxfp8_sk_swizzle(lt, col),
                xc_g + (valid ? static_cast<std::int64_t>(tok) * xc_stride + kk : 0),
                valid ? 16 : 0);
        }
        for (int item = tid; item < kPadR * (kSPerRow / 4); item += kThreads) {
            const int lr     = item / (kSPerRow / 4);
            const int sc     = (item % (kSPerRow / 4)) * 4;
            const int r      = row0 + lr;
            const int ksc    = (kb >> 5) + sc;
            const bool valid = (lr < BR) && (r < n_g) && (ksc < ks_dim);
            common::cp_async_zfill<4>(
                sw_smem + slot * kPadR * kSPerRow + item * 4,
                ws_g + (valid ? static_cast<std::int64_t>(r) * ks_dim + ksc : 0), valid ? 4 : 0);
        }
        for (int item = tid; item < BT * (kSPerRow / 4); item += kThreads) {
            const int lt     = item / (kSPerRow / 4);
            const int sc     = (item % (kSPerRow / 4)) * 4;
            const int tok    = tok0 + lt;
            const int ksc    = (kb >> 5) + sc;
            const bool valid = (tok < tokens) && (ksc < ks_dim);
            common::cp_async_zfill<4>(
                sx_smem + slot * BT * kSPerRow + item * 4,
                xs_g + (valid ? static_cast<std::int64_t>(tok) * xs_stride + ksc : 0),
                valid ? 4 : 0);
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
        const int slot     = grp % Stages;
        const auto* w_cur  = ws_smem + slot * kPadR * kBlockK;
        const auto* x_cur  = xs_smem + slot * BT * kBlockK;
        const auto* sw_cur = sw_smem + slot * kPadR * kSPerRow;
        const auto* sx_cur = sx_smem + slot * BT * kSPerRow;

#pragma unroll
        for (int k128 = 0; k128 < WarpK; k128 += 128) {
            const int k_off = warp_k0 + k128;
            const int s_off = k_off >> 5;
            unsigned sw[MR];
            unsigned sx[MT];
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
                const int lr = mi * 16 + gid + (lid == 1 ? 8 : 0);
                sw[mi]       = common::load_vec<unsigned>(sw_cur + lr * kSPerRow + s_off);
            }
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                const int lt = ni * 8 + gid;
                sx[ni]       = common::load_vec<unsigned>(sx_cur + lt * kSPerRow + s_off);
            }
            auto run_step = [&]<unsigned short Sel>() {
                unsigned af[MR][4];
                unsigned bf[MT][2];
                const int col_a = k_off + static_cast<int>(Sel) * 32 + (lane >> 4) * 16;
                const int col_b = k_off + static_cast<int>(Sel) * 32 + ((lane >> 3) & 1) * 16;
#pragma unroll
                for (int mi = 0; mi < MR; ++mi) {
                    const int lr = mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                        common::smem_addr(w_cur + lr * kBlockK +
                                                          mxfp8_sk_swizzle(lr, col_a)));
                }
#pragma unroll
                for (int ni = 0; ni < MT; ++ni) {
                    const int lt = ni * 8 + (lane & 7);
                    common::ldmatrix_x2(bf[ni][0], bf[ni][1],
                                        common::smem_addr(x_cur + lt * kBlockK +
                                                          mxfp8_sk_swizzle(lt, col_b)));
                }
#pragma unroll
                for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < MT; ++ni) {
                        auto& a = accum[mi][ni];
                        common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[mi][0], af[mi][1],
                                                    af[mi][2], af[mi][3], bf[ni][0], bf[ni][1],
                                                    sw[mi], sx[ni], Sel);
                    }
                }
            };
            run_step.template operator()<0>();
            run_step.template operator()<1>();
            run_step.template operator()<2>();
            run_step.template operator()<3>();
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
        const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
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
                const int lr  = mi * 16 + gid;
                const int gr0 = row0 + lr;
                const int gr8 = gr0 + 8;
                const int gt0 = tok0 + ni * 8 + 2 * lid;
                if (gt0 < tokens) {
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0, a[0]); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0, a[2]); }
                }
                if (gt0 + 1 < tokens) {
                    if (lr < BR && gr0 < n_g) { tile_out.store(gr0, gt0 + 1, a[1]); }
                    if (lr + 8 < BR && gr8 < n_g) { tile_out.store(gr8, gt0 + 1, a[3]); }
                }
            }
        }
    }
}

template <int BR, int BT, int KWarps, int WarpK, int Stages, int MinBlocks>
void launch_mxfp8_a8_sliced_k(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                              const std::uint8_t* w_codes, const std::uint8_t* w_scales,
                              const GroupedLaunchCommon& c) {
    constexpr int kSmem = GroupedMxfp8A8SlicedStorage<BR, BT, KWarps, WarpK, Stages>::kBytes;
    constexpr auto kernel =
        grouped_mxfp8_a8_sliced_k_kernel<BR, BT, KWarps, WarpK, Stages, MinBlocks>;
    const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, BR)),
                    static_cast<unsigned>(common::div_up(c.tokens, BT)),
                    static_cast<unsigned>(c.groups));
    kernel<<<grid, KWarps * 32, shared, c.stream>>>(x_codes, x_scales, w_codes, w_scales, c.out,
                                                    c.groups, c.n_g, c.k_g, c.tokens);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 4. Shared MXFP8 / Fused Partial & Epilogue Helper
// ============================================================================

template <int BR, int BT, int WR, int WT, int ProdThreads, int TotalThreads, int SplitMode,
          bool Full>
__device__ __forceinline__ void mxfp8_finish_tile(unsigned char* storage,
                                                  float (&accum)[WR / 16][WT / 8][4],
                                                  __nv_bfloat16* out, float* split_partials, int g,
                                                  int row_begin, int token_begin, int groups,
                                                  int n_g, int tokens, int wr, int wt, int lane,
                                                  int split_idx, int partial_slot,
                                                  int trigger_tid) {
    constexpr int kMmaRows   = WR / 16;
    constexpr int kMmaTokens = WT / 8;

    if constexpr (SplitMode == 1) {
        if (trigger_tid == 0) { pdl::trigger_dependents(); }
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
            if (trigger_tid == 0) { pdl::trigger_dependents(); }
            float* dst =
                split_partials + static_cast<std::int64_t>(partial_slot) * BR * BT;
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
    if constexpr (BR >= 128 && BT >= 128) {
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
        finish_mma_tile_vectorized<BR, BT, WR, WT, ProdThreads, TotalThreads, Full, !Full, false,
                                   true, false>(tile_out, IdentityEpilogue{}, storage, accum,
                                                row_begin, token_begin, n_g, tokens);
    }
}

// ============================================================================
// 5. MXFP8 A8 3D TMA BK=128 Kernel (ActivationPacket, SWIZZLE_128B + L2_128B)
//    - Supports TmaScales=true (3D TMA UE8M0 scales, SC=2, 16B/row, 512 K-elem/TMA)
//      AND TmaScales=false (DirectLdg, 0 scale SMEM -> 2 CTAs/SM on transition tiles).
//    - Staggered ldmatrix_x4 + QMMA interleaving eliminates stalled_wait!
//    - Full TailWave & Uniform Split-K support!
// ============================================================================

struct alignas(128) GroupedMxfp8TmaMaps {
    CUtensorMap activation;
    CUtensorMap weight;
};

struct alignas(128) GroupedMxfp8ScaledTmaMaps {
    CUtensorMap activation;
    CUtensorMap weight;
    CUtensorMap activation_scales;
    CUtensorMap weight_scales;
};

template <bool TmaScales>
using GroupedMxfp8TmaDesc =
    std::conditional_t<TmaScales, GroupedMxfp8ScaledTmaMaps, GroupedMxfp8TmaMaps>;

__device__ __forceinline__ int k128_swizzle_byte(int row, int col) {
    return row * 128 + (col ^ ((row & 7) * 16));
}

template <int BR, int BT, int Stages, bool TmaScales>
struct GroupedMxfp8TmaK128Storage {
    static constexpr int kScaleStages  = TmaScales ? 2 : 0;
    static constexpr int kCodeBytes    = Stages * (BR + BT) * 128;
    static constexpr int kScaleBytes   = kScaleStages * (BR + BT) * 16;
    static constexpr int kStageBytes   = kCodeBytes + kScaleBytes;
    static constexpr int kEpBytes      = ((BR + 63) / 64 * 64) * BT * 2;
    static constexpr int kScratchBytes =
        ((kStageBytes > kEpBytes ? kStageBytes : kEpBytes) + 127) / 128 * 128;
    static constexpr int kBarrierBytes = 2 * (Stages + kScaleStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = kScratchBytes + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, bool Coop8, bool TmaScales,
          int SplitMode, bool Full>
__global__ __launch_bounds__(((BR / WR) * (BT / WT) + (Coop8 ? 0 : 1)) * 32, MinBlocks) void
grouped_mxfp8_a8_tma_k128_kernel(const __grid_constant__ GroupedMxfp8TmaDesc<TmaScales> maps,
                                 const std::uint8_t* __restrict__ x_scales,
                                 const std::uint8_t* __restrict__ w_scales,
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
    constexpr int kSC            = TmaScales ? 2 : 0;
    static_assert((kMmaTokens % 2) == 0);
    using Storage = GroupedMxfp8TmaK128Storage<BR, BT, Stages, TmaScales>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights       = storage;
    auto* inputs        = weights + Stages * BR * 128;
    auto* weight_scales = storage + Storage::kCodeBytes;
    auto* input_scales  = weight_scales + kSC * BR * 16;
    auto* full          = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty         = full + Stages;
    auto* sf_full       = empty + Stages;
    auto* sf_empty      = sf_full + kSC;

    const int raw_tid = static_cast<int>(threadIdx.x);

    if (raw_tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, kConsumerWarps);
        }
#pragma unroll
        for (int s = 0; s < kSC; ++s) {
            common::cta_mbarrier_init(sf_full + s, 1);
            common::cta_mbarrier_init(sf_empty + s, kConsumerWarps);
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

    auto issue_code_tma = [&](int slot, int k128_global) {
        common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 128);
        common::tma_load_3d(inputs + slot * BT * 128, &maps.activation, k128_global * 128, g,
                            token_begin, full + slot);
        common::tma_load_3d(weights + slot * BR * 128, &maps.weight, k128_global * 128, row_begin,
                            g, full + slot);
    };

    auto issue_scale_tma = [&](int sf_slot, int tma_group) {
        if constexpr (TmaScales) {
            common::cta_mbarrier_arrive_expect_tx(sf_full + sf_slot, (BR + BT) * 16);
            common::tma_load_3d(input_scales + sf_slot * BT * 16, &maps.activation_scales,
                                tma_group * 16, g, token_begin, sf_full + sf_slot);
            common::tma_load_3d(weight_scales + sf_slot * BR * 16, &maps.weight_scales,
                                tma_group * 16, row_begin, g, sf_full + sf_slot);
        }
    };

    const int g_begin = k128_begin >> 2;
    const int num_sf_groups =
        (k128_tiles > 0) ? (((k128_begin + k128_tiles - 1) >> 2) - g_begin + 1) : 0;
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && k128_tiles > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 4194304LL &&
         (!TmaScales || (num_sf_groups > 1 && (k128_tiles & 3) == 0)));
    const int sf_off = (TmaScales && use_k_phase) ? ((row_tile * 3) % num_sf_groups) : 0;
    const int k_phase =
        TmaScales ? (sf_off << 2) : (use_k_phase ? ((row_tile * 7) % k128_tiles) : 0);
    auto rot_k128 = [&](int kt) -> int {
        int ok = kt + k_phase;
        if (ok >= k128_tiles) { ok -= k128_tiles; }
        return k128_begin + ok;
    };
    auto rot_sf = [&](int s) -> int {
        int os = s + sf_off;
        if (os >= num_sf_groups) { os -= num_sf_groups; }
        return g_begin + os;
    };

    constexpr bool kStreamWarpOut = (BR >= 128 && BT >= 128);
    if constexpr (!Coop8) {
        if (raw_tid < kProdThreads) {
            if (raw_tid == 0) {
                if constexpr (TmaScales) {
                    for (int sf_idx = 0; sf_idx < kSC && sf_idx < num_sf_groups; ++sf_idx) {
                        issue_scale_tma(sf_idx & 1, rot_sf(sf_idx));
                    }
                }
                int next_sf  = kSC;
                int slot     = 0;
                unsigned par = 0U;
#pragma unroll 1
                for (int kt = 0; kt < k128_tiles; ++kt) {
                    const int lin_k128 = k128_begin + kt;
                    if constexpr (TmaScales) {
                        const int sf_idx = (lin_k128 >> 2) - g_begin;
                        // Prefetch next_sf at sub=2 of sf_idx == next_sf - 1: 3 K128 steps after
                        // consumers released sf_empty and 2 K128 steps before consumers need sf_full!
                        if (sf_idx + 1 == next_sf && (lin_k128 & 3) == 2 &&
                            next_sf < num_sf_groups) {
                            const int sf_slot = next_sf & 1;
                            common::cta_mbarrier_wait(sf_empty + sf_slot,
                                                      ((next_sf - kSC) >> 1) & 1U);
                            issue_scale_tma(sf_slot, rot_sf(next_sf));
                            ++next_sf;
                        }
                    }
                    common::cta_mbarrier_wait(empty + slot, 1U ^ par);
                    issue_code_tma(slot, rot_k128(kt));
                    if (++slot == Stages) {
                        slot = 0;
                        par ^= 1U;
                    }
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

    const int ks_dim             = k_g >> 5;
    const std::uint8_t* ws_g     = w_scales + static_cast<std::int64_t>(g) * n_g * ks_dim;
    const std::uint8_t* xs_g     = x_scales + static_cast<std::int64_t>(g) * ks_dim;
    const std::int64_t xs_stride = static_cast<std::int64_t>(groups) * ks_dim;

    auto release_slot = [&](int s) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
    };

    float accum[kMmaRows][kMmaTokens][4]{};

    // Staggered ldmatrix_x4 + QMMA interleaving across all 4 K32 steps!
    auto compute_k128 = [&](const unsigned char* ws, const unsigned char* xs, int slot_to_release,
                            const unsigned (&sw)[kMmaRows], const unsigned (&sx)[kMmaTokens]) {
        unsigned af[2][kMmaRows][4];
        unsigned bf[2][kMmaTokens][2];

        auto load_a_one = [&](int buf, int step, int mi) {
            const int row = wr * WR + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int col = step * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(af[buf][mi][0], af[buf][mi][1], af[buf][mi][2], af[buf][mi][3],
                                common::smem_addr(ws + k128_swizzle_byte(row, col)));
        };
        auto load_b_pair = [&](int buf, int step, int n2) {
            const int ni    = n2 << 1;
            const int token = wt * WT + (ni + (lane >> 4)) * 8 + (lane & 7);
            const int col   = step * 32 + ((lane >> 3) & 1) * 16;
            common::ldmatrix_x4(bf[buf][ni][0], bf[buf][ni][1], bf[buf][ni + 1][0],
                                bf[buf][ni + 1][1],
                                common::smem_addr(xs + k128_swizzle_byte(token, col)));
        };

        // Preload A[0] and all B[0..MT/2-1] for step 0; issue A[1..MR-1] during first MMAs.
        load_a_one(0, 0, 0);
#pragma unroll
        for (int n2 = 0; n2 < kMmaTokens / 2; ++n2) { load_b_pair(0, 0, n2); }

        constexpr int kNumA      = kMmaRows;
        constexpr int kNumB      = kMmaTokens / 2;
        constexpr int kNLoads    = kNumA + kNumB;
        constexpr int kPairs     = (kNumA < kNumB) ? kNumA : kNumB;
        constexpr int kTotalMmas = kMmaRows * kMmaTokens;

        auto run_step = [&]<unsigned short Sel>() {
            constexpr int cur      = static_cast<int>(Sel) & 1;
            constexpr int nxt      = cur ^ 1;
            constexpr int kNxtBase = (Sel == 0) ? (kNumA - 1) : 0;
            constexpr int kAvail   = kTotalMmas - kNxtBase;
            constexpr int kLStep   = (kAvail >= 2 * kNLoads) ? 2 : 1;

            auto emit_mma = [&]<int Idx>() {
                constexpr int mi = Idx / kMmaTokens;
                constexpr int ni = Idx % kMmaTokens;
                if constexpr (Sel == 0 && Idx < kNumA - 1) {
                    load_a_one(0, 0, Idx + 1);
                } else if constexpr (Sel < 3 && Idx >= kNxtBase &&
                                     ((Idx - kNxtBase) % kLStep) == 0 &&
                                     ((Idx - kNxtBase) / kLStep) < kNLoads) {
                    constexpr int ld = (Idx - kNxtBase) / kLStep;
                    if constexpr (ld < 2 * kPairs) {
                        if constexpr ((ld & 1) == 0) {
                            load_a_one(nxt, static_cast<int>(Sel) + 1, ld >> 1);
                        } else {
                            load_b_pair(nxt, static_cast<int>(Sel) + 1, ld >> 1);
                        }
                    } else if constexpr (kNumA > kNumB) {
                        load_a_one(nxt, static_cast<int>(Sel) + 1, kPairs + (ld - 2 * kPairs));
                    } else {
                        load_b_pair(nxt, static_cast<int>(Sel) + 1, kPairs + (ld - 2 * kPairs));
                    }
                }
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[cur][mi][0], af[cur][mi][1],
                                            af[cur][mi][2], af[cur][mi][3], bf[cur][ni][0],
                                            bf[cur][ni][1], sw[mi], sx[ni], Sel);
                if constexpr (Sel == 3 && Idx == (kTotalMmas / 2) - 1) {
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
                if (s < k128_tiles) { issue_code_tma(s, rot_k128(s)); }
            }
            if constexpr (TmaScales) {
                for (int sf_idx = 0; sf_idx < kSC && sf_idx < num_sf_groups; ++sf_idx) {
                    issue_scale_tma(sf_idx & 1, rot_sf(sf_idx));
                }
            }
        }
    }

    int slot  = 0;
    int phase = 0;
#pragma unroll 1
    for (int kt = 0; kt < k128_tiles; ++kt) {
        const int lin_k128    = k128_begin + kt;
        const int k128_global = rot_k128(kt);
        unsigned sw[kMmaRows];
        unsigned sx[kMmaTokens];

        const int sf_idx  = TmaScales ? ((lin_k128 >> 2) - g_begin) : 0;
        const int sf_slot = sf_idx & 1;

        if constexpr (!TmaScales) {
            const std::uint8_t* ws_k = ws_g + static_cast<std::int64_t>(k128_global) * 4;
            const std::uint8_t* xs_k = xs_g + static_cast<std::int64_t>(k128_global) * 4;
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int r = row_begin + wr * WR + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
                sw[mi]      = (Full || r < n_g)
                                  ? common::load_ldg<unsigned>(ws_k + static_cast<std::int64_t>(r) * ks_dim)
                                  : 0U;
            }
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                const int tok = token_begin + wt * WT + ni * 8 + (lane >> 2);
                sx[ni]        = (Full || tok < tokens)
                                    ? common::load_ldg<unsigned>(
                                          xs_k + static_cast<std::int64_t>(tok) * xs_stride)
                                    : 0U;
            }
        }

        common::cta_mbarrier_wait(full + slot, phase);

        if constexpr (TmaScales) {
            if (kt == 0 || (lin_k128 & 3) == 0) {
                common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
            }
            const int sf_byte_off = (lin_k128 & 3) * 4;
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int row = wr * WR + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
                sw[mi]        = common::load_vec<unsigned>(weight_scales + sf_slot * BR * 16 +
                                                    row * 16 + sf_byte_off);
            }
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                const int tok = wt * WT + ni * 8 + (lane >> 2);
                sx[ni]        = common::load_vec<unsigned>(input_scales + sf_slot * BT * 16 +
                                                    tok * 16 + sf_byte_off);
            }
            if ((lin_k128 & 3) == 3) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) { common::cta_mbarrier_arrive(sf_empty + sf_slot); }
            }
        }

        compute_k128(weights + slot * BR * 128, inputs + slot * BT * 128, slot, sw, sx);

        if constexpr (Coop8) {
            if constexpr (TmaScales) {
                if ((lin_k128 & 3) == 3 && sf_idx + kSC < num_sf_groups && raw_tid == 0) {
                    common::cta_mbarrier_wait(sf_empty + sf_slot, (sf_idx >> 1) & 1U);
                    issue_scale_tma(sf_slot, rot_sf(sf_idx + kSC));
                }
            }
            if (kt + Stages < k128_tiles && raw_tid == 0) {
                common::cta_mbarrier_wait(empty + slot, phase);
                issue_code_tma(slot, rot_k128(kt + Stages));
            }
        }
        if (++slot == Stages) {
            slot = 0;
            phase ^= 1;
        }
    }

    if constexpr (SplitMode == 1 || kStreamWarpOut) {
        mxfp8_finish_tile<BR, BT, WR, WT, kProdThreads, kTotalThreads, SplitMode, Full>(
            storage, accum, out, split_partials, g, row_begin, token_begin, groups, n_g, tokens,
            wr, wt, lane, split_idx, partial_slot, tid);
        return;
    }

    __syncthreads();
    mxfp8_finish_tile<BR, BT, WR, WT, kProdThreads, kTotalThreads, SplitMode, Full>(
        storage, accum, out, split_partials, g, row_begin, token_begin, groups, n_g, tokens, wr, wt,
        lane, split_idx, partial_slot, tid);
}

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, bool Coop8, bool TmaScales>
void launch_mxfp8_a8_tma_k128(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                              const std::uint8_t* w_codes, const std::uint8_t* w_scales,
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

    const auto make_maps = [&]() -> GroupedMxfp8TmaDesc<TmaScales> {
        const auto xmap = make_grouped_fp8_x_tma_map(x_codes, c.groups, c.tokens, c.k_g, BT, 128, true);
        const auto wmap = make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 128, true);
        if constexpr (TmaScales) {
            return GroupedMxfp8ScaledTmaMaps{
                xmap, wmap, make_grouped_mxfp8_xs_tma_map(x_scales, c.groups, c.tokens, c.k_g, BT),
                make_grouped_mxfp8_ws_tma_map(w_scales, c.groups, c.n_g, c.k_g, BR)};
        } else {
            return GroupedMxfp8TmaMaps{xmap, wmap};
        }
    };
    const auto maps = make_maps();

    auto launch = [&]<int Mode, bool Full>() {
        constexpr auto kernel = grouped_mxfp8_a8_tma_k128_kernel<
            BR, BT, WR, WT, Stages, MinBlocks, Coop8, TmaScales, Mode, Full>;
        constexpr int kSmem = GroupedMxfp8TmaK128Storage<BR, BT, Stages, TmaScales>::kSharedBytes;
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

// ============================================================================
// 5b. MXFP8 A8 BK=128 384t Warp-Specialized + Producer-Warpgroup LDG.128 Scale Bridge
//     - Warp 0 (tid==0): dedicated 3D TMA code producer (SWIZZLE_128B + L2_128B)
//     - Warps 1..1+BT/128 (64t for 128x128, 96t for 128x256): async LDG.128 (K512 uint4)
//       scale bridge writing 4B/row into 1-stage 1.0-1.5 KiB SMEM (0 bank conflicts,
//       0 cp.async mio_throttle, 0 consumer LDG long_scoreboard, 0 scale TMA descriptors!)
//     - Unlocks BOTH 128x128_BK128_S3 (97.1 KiB) AND 128x256_BK128_S2 (97.6 KiB) <= 99 KiB!
// ============================================================================

template <int BR, int BT, int Stages>
struct GroupedMxfp8TmaK128BridgeStorage {
    static constexpr int kSfStages     = (BT == 128) ? 2 : 1;
    static constexpr int kCodeBytes    = Stages * (BR + BT) * 128;
    static constexpr int kScaleBytes   = kSfStages * (BR + BT) * 4;
    static constexpr int kScratchBytes = ((kCodeBytes + kScaleBytes + 127) / 128) * 128;
    static constexpr int kBarrierBytes = 2 * (Stages + kSfStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = kScratchBytes + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, bool Vec16, int SplitMode,
          bool Full>
__global__ __launch_bounds__(384, MinBlocks) void grouped_mxfp8_a8_tma_k128_bridge_ws_kernel(
    const __grid_constant__ GroupedMxfp8TmaMaps maps, const std::uint8_t* __restrict__ x_scales,
    const std::uint8_t* __restrict__ w_scales, __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_partials, int groups, int n_g, int k_g, int tokens, int group_rows,
    int full_tiles, int tail_tiles, int split_ctas) {
    static_assert((Stages == 2 || Stages == 3) && BR == 128 && (BT == 128 || BT == 256) &&
                  (BR / WR) * (BT / WT) == 8 && ((WT / 8) % 2) == 0);
    constexpr int kProdThreads  = 128;
    constexpr int kScaleWarps   = 1 + (BT / 128);
    constexpr int kScaleThreads = kScaleWarps * 32;
    constexpr int kWarpsTokens  = BT / WT;
    constexpr int kMmaRows      = WR / 16;
    constexpr int kMmaTokens    = WT / 8;
    using Storage               = GroupedMxfp8TmaK128BridgeStorage<BR, BT, Stages>;
    constexpr int kSfStages     = Storage::kSfStages;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights  = storage;
    auto* inputs   = weights + Stages * BR * 128;
    auto* sf_w     = reinterpret_cast<unsigned*>(storage + Storage::kCodeBytes);
    auto* sf_x     = sf_w + kSfStages * BR;
    auto* full     = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty    = full + Stages;
    auto* sf_full  = empty + Stages;
    auto* sf_empty = sf_full + kSfStages;

    const int raw_tid = static_cast<int>(threadIdx.x);
    if (raw_tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, 8);
        }
#pragma unroll
        for (int s = 0; s < kSfStages; ++s) {
            common::cta_mbarrier_init(sf_full + s, kScaleThreads);
            common::cta_mbarrier_init(sf_empty + s, 256);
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

    // For Vec16 (K512 coalesced 4-lane scale prefetch), keep k_phase a multiple of 4 K128 steps!
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && k128_tiles > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 4194304LL &&
         (!Vec16 || ((k128_tiles & 3) == 0 && k128_tiles >= 8)));
    const int k_phase =
        use_k_phase ? (Vec16 ? (((row_tile * 3) % (k128_tiles >> 2)) << 2)
                             : ((row_tile * 7) % k128_tiles))
                    : 0;
    auto rot_k = [&](int idx) -> int {
        int oi = idx + k_phase;
        if (oi >= k128_tiles) { oi -= k128_tiles; }
        return k128_begin + oi;
    };

    if (raw_tid < kProdThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        const int pwarp = raw_tid >> 5;
        const int plane = raw_tid & 31;
        if (pwarp == 0) {
            if (plane == 0 && k128_tiles > 0) {
                auto issue_code_tma = [&](int slot, int k128_global) {
                    common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 128);
                    common::tma_load_3d(inputs + slot * BT * 128, &maps.activation,
                                        k128_global * 128, g, token_begin, full + slot);
                    common::tma_load_3d(weights + slot * BR * 128, &maps.weight, k128_global * 128,
                                        row_begin, g, full + slot);
                };
                if constexpr (Stages == 2) {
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
                } else {
                    int slot     = 0;
                    unsigned par = 0U;
#pragma unroll 1
                    for (int i = 0; i < k128_tiles; ++i) {
                        common::cta_mbarrier_wait(empty + slot, 1U ^ par);
                        issue_code_tma(slot, rot_k(i));
                        if (++slot == Stages) {
                            slot = 0;
                            par ^= 1U;
                        }
                    }
                }
            }
        } else if (pwarp <= kScaleWarps && k128_tiles > 0) {
            const int ks_dim            = k_g >> 5;
            const std::uint8_t* my_base = nullptr;
            std::int64_t my_row_stride  = 0;
            unsigned* my_dst_base       = nullptr;
            int my_dst_stride           = 0;
            unsigned valid_mask         = 0xFU;
            if (pwarp == 1) {
                my_base       = w_scales + static_cast<std::int64_t>(g) * n_g * ks_dim +
                          static_cast<std::int64_t>(row_begin + plane) * ks_dim;
                my_row_stride = static_cast<std::int64_t>(ks_dim) * 32;
                my_dst_base   = sf_w + plane;
                my_dst_stride = BR;
                if constexpr (!Full) {
                    valid_mask = 0U;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_begin + plane + j * 32 < n_g) { valid_mask |= (1U << j); }
                    }
                }
            } else {
                const int t_off              = (pwarp - 2) * 128 + plane;
                const std::int64_t xs_stride = static_cast<std::int64_t>(groups) * ks_dim;
                my_base                      = x_scales + static_cast<std::int64_t>(g) * ks_dim +
                          static_cast<std::int64_t>(token_begin + t_off) * xs_stride;
                my_row_stride = xs_stride * 32;
                my_dst_base   = sf_x + t_off;
                my_dst_stride = BT;
                if constexpr (!Full) {
                    valid_mask = 0U;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (token_begin + t_off + j * 32 < tokens) { valid_mask |= (1U << j); }
                    }
                }
            }

            if constexpr (Vec16) {
                auto load_u4 = [&](int k512_grp, uint4 (&v)[4]) {
                    const std::uint8_t* p = my_base + static_cast<std::int64_t>(k512_grp) * 16;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (Full || ((valid_mask >> j) & 1U)) {
                            v[j] = common::load_ldg<uint4>(p + j * my_row_stride);
                        } else {
                            v[j] = make_uint4(0U, 0U, 0U, 0U);
                        }
                    }
                };
                uint4 v[4];
                load_u4(rot_k(0) >> 2, v);
#pragma unroll 1
                for (int kt = 0; kt < k128_tiles; ++kt) {
                    const int k128_g = rot_k(kt);
                    const int sub    = k128_g & 3;
                    unsigned wv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wv[j] = (sub == 0) ? v[j].x : (sub == 1) ? v[j].y : (sub == 2) ? v[j].z : v[j].w;
                    }
                    const int sf_s = (kSfStages == 2) ? (kt & 1) : 0;
                    if constexpr (kSfStages == 2) {
                        if (kt >= 2) {
                            common::cta_mbarrier_wait(sf_empty + sf_s,
                                                      static_cast<unsigned>(((kt >> 1) & 1) ^ 1));
                        }
                    } else {
                        if (kt > 0) {
                            common::cta_mbarrier_wait(sf_empty, static_cast<unsigned>((kt - 1) & 1));
                        }
                    }
                    unsigned* dst = my_dst_base + sf_s * my_dst_stride;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { dst[j * 32] = wv[j]; }
                    common::cta_mbarrier_arrive(sf_full + sf_s);
                    if (sub == 3 && kt + 1 < k128_tiles) { load_u4(rot_k(kt + 1) >> 2, v); }
                }
            } else {
                auto load_u1 = [&](int k128_g, unsigned (&wv)[4]) {
                    const std::uint8_t* p = my_base + static_cast<std::int64_t>(k128_g) * 4;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wv[j] = (Full || ((valid_mask >> j) & 1U))
                                    ? common::load_ldg<unsigned>(p + j * my_row_stride)
                                    : 0U;
                    }
                };
                unsigned wv[4];
                load_u1(rot_k(0), wv);
#pragma unroll 1
                for (int kt = 0; kt < k128_tiles; ++kt) {
                    const int sf_s = (kSfStages == 2) ? (kt & 1) : 0;
                    if constexpr (kSfStages == 2) {
                        if (kt >= 2) {
                            common::cta_mbarrier_wait(sf_empty + sf_s,
                                                      static_cast<unsigned>(((kt >> 1) & 1) ^ 1));
                        }
                    } else {
                        if (kt > 0) {
                            common::cta_mbarrier_wait(sf_empty, static_cast<unsigned>((kt - 1) & 1));
                        }
                    }
                    unsigned* dst = my_dst_base + sf_s * my_dst_stride;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { dst[j * 32] = wv[j]; }
                    common::cta_mbarrier_arrive(sf_full + sf_s);
                    if (kt + 1 < k128_tiles) { load_u1(rot_k(kt + 1), wv); }
                }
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
                            common::smem_addr(ws + k128_swizzle_byte(row, col)));
    };
    auto load_b_pair = [&](const unsigned char* xs, int buf, int step, int n2) {
        const int ni    = n2 << 1;
        const int token = wt * WT + (ni + (lane >> 4)) * 8 + (lane & 7);
        const int col   = step * 32 + ((lane >> 3) & 1) * 16;
        common::ldmatrix_x4(bf[buf][ni][0], bf[buf][ni][1], bf[buf][ni + 1][0], bf[buf][ni + 1][1],
                            common::smem_addr(xs + k128_swizzle_byte(token, col)));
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

    int slot  = 0;
    int phase = 0;
#pragma unroll 1
    for (int kt = 0; kt < k128_tiles; ++kt) {
        const int next_slot  = (Stages == 2) ? (slot ^ 1) : ((slot == 2) ? 0 : (slot + 1));
        const int next_phase = (Stages == 2) ? (phase ^ slot) : (phase ^ (slot == 2 ? 1 : 0));
        const bool has_next  = (kt + 1 < k128_tiles);
        const unsigned char* ws   = weights + slot * BR * 128;
        const unsigned char* xs   = inputs + slot * BT * 128;
        const unsigned char* ws_n = weights + next_slot * BR * 128;
        const unsigned char* xs_n = inputs + next_slot * BT * 128;

        const int sf_s      = (kSfStages == 2) ? (kt & 1) : 0;
        const unsigned sf_p = (kSfStages == 2) ? static_cast<unsigned>((kt >> 1) & 1)
                                               : static_cast<unsigned>(kt & 1);
        common::cta_mbarrier_wait(sf_full + sf_s, sf_p);
        unsigned sw[kMmaRows];
        unsigned sx[kMmaTokens];
        const unsigned* sfw_cur = sf_w + sf_s * BR;
        const unsigned* sfx_cur = sf_x + sf_s * BT;
#pragma unroll
        for (int mi = 0; mi < kMmaRows; ++mi) {
            const int row = wr * WR + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
            sw[mi]        = sfw_cur[row];
        }
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            const int tok = wt * WT + ni * 8 + (lane >> 2);
            sx[ni]        = sfx_cur[tok];
        }
        common::cta_mbarrier_arrive(sf_empty + sf_s);

        auto run_step = [&]<unsigned short Sel>() {
            constexpr int cur    = static_cast<int>(Sel) & 1;
            constexpr int nxt    = cur ^ 1;
            constexpr int kLStep = (kTotalMmas >= 2 * kNLoads) ? 2 : 1;
            auto emit_mma        = [&]<int Idx>() {
                constexpr int mi = Idx / kMmaTokens;
                constexpr int ni = Idx % kMmaTokens;
                if constexpr ((Idx % kLStep) == 0 && (Idx / kLStep) < kNLoads) {
                    constexpr int ld = Idx / kLStep;
                    if constexpr (ld < 2 * kPairs) {
                        if constexpr ((ld & 1) == 0) {
                            load_a_one(ws, nxt, static_cast<int>(Sel) + 1, ld >> 1);
                        } else {
                            load_b_pair(xs, nxt, static_cast<int>(Sel) + 1, ld >> 1);
                        }
                    } else if constexpr (kNumA > kNumB) {
                        load_a_one(ws, nxt, static_cast<int>(Sel) + 1, kPairs + (ld - 2 * kPairs));
                    } else {
                        load_b_pair(xs, nxt, static_cast<int>(Sel) + 1, kPairs + (ld - 2 * kPairs));
                    }
                }
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[cur][mi][0], af[cur][mi][1],
                                            af[cur][mi][2], af[cur][mi][3], bf[cur][ni][0],
                                            bf[cur][ni][1], sw[mi], sx[ni], Sel);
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
            const unsigned sa = sw[mi];
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1],
                                            af[1][mi][2], af[1][mi][3], bf[1][ni][0], bf[1][ni][1],
                                            sa, sx[ni], 3);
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
            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1],
                                        af[1][mi][2], af[1][mi][3], bf[1][ni][0], bf[1][ni][1],
                                        sw[mi], sx[ni], 3);
        };
        [&]<std::size_t... Js>(std::index_sequence<Js...>) {
            (emit_step3_hi.template operator()<static_cast<int>(Js)>(), ...);
        }(std::make_index_sequence<kTailMmas>{});

        slot  = next_slot;
        phase = next_phase;
    }

    if constexpr (SplitMode == 1 || SplitMode == 2) {
        if (SplitMode == 1 || partial_slot >= 0) {
            mxfp8_finish_tile<BR, BT, WR, WT, kProdThreads, 384, SplitMode, Full>(
                storage, accum, out, split_partials, g, row_begin, token_begin, groups, n_g, tokens,
                wr, wt, lane, split_idx, partial_slot, tid);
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
void launch_mxfp8_a8_tma_k128_bridge_ws(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                                        const std::uint8_t* w_codes, const std::uint8_t* w_scales,
                                        const GroupedLaunchCommon& c, const GroupedSplitPlan& plan,
                                        int group_rows) {
    const int row_tiles   = common::div_up(c.n_g, BR);
    const int tok_tiles   = common::div_up(c.tokens, BT);
    const int total_tiles = c.groups * row_tiles * tok_tiles;
    const bool is_full    = ((c.tokens % BT) == 0) && ((c.n_g % BR) == 0) &&
                         (((c.groups * c.n_g) & 1) == 0);
    const bool vec16 = ((c.k_g % 512) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(x_scales) & 15U) == 0U) &&
                       ((reinterpret_cast<std::uintptr_t>(w_scales) & 15U) == 0U);

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BR, BT);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    const GroupedMxfp8TmaMaps maps{
        make_grouped_fp8_x_tma_map(x_codes, c.groups, c.tokens, c.k_g, BT, 128, true),
        make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 128, true),
    };

    auto launch = [&]<bool V16, int Mode, bool Full>() {
        constexpr auto kernel = grouped_mxfp8_a8_tma_k128_bridge_ws_kernel<
            BR, BT, WR, WT, Stages, MinBlocks, V16, Mode, Full>;
        constexpr int kSmem = GroupedMxfp8TmaK128BridgeStorage<BR, BT, Stages>::kSharedBytes;
        const int shared    = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, 384, shared, c.stream>>>(maps, x_scales, w_scales, c.out, partials, c.groups,
                                                c.n_g, c.k_g, c.tokens, group_rows, plan.full_tiles,
                                                plan.tail_tiles, plan.split_ctas);
        CUDA_CHECK(cudaGetLastError());
    };
    auto dispatch_mode = [&]<bool V16>() {
        if (plan.mode == 1) {
            if (is_full) {
                launch.template operator()<V16, 1, true>();
            } else {
                launch.template operator()<V16, 1, false>();
            }
            launch_grouped_splitk_reduce(partials, c.out, c.groups, c.n_g, c.tokens, plan.splits,
                                         c.stream);
        } else if (plan.mode == 2) {
            if (is_full) {
                launch.template operator()<V16, 2, true>();
            } else {
                launch.template operator()<V16, 2, false>();
            }
            launch_grouped_tail_reduce<BR, BT>(partials, c.out, c, group_rows, plan);
        } else {
            if (is_full) {
                launch.template operator()<V16, 0, true>();
            } else {
                launch.template operator()<V16, 0, false>();
            }
        }
    };
    if (vec16) {
        dispatch_mode.template operator()<true>();
    } else {
        dispatch_mode.template operator()<false>();
    }
}

// ============================================================================
// 5d. MXFP8 A8 128x192 BK=128 2-Stage 384t WS + 3D TMA Scales (90.1 KiB <= 99 KiB!)
//     - Combines BK=128 SWIZZLE_128B + L2_128B (half barriers/fences vs K64!)
//       WITH 3D TMA scales SC=2 (0% LDG long_scoreboard, 0% cp.async mio_throttle!)
//       AND non-draining sub=2 scale prefetch + cross-slot ldmatrix_x4!
//     - Matches Spark's highest-efficiency MXFP8 compute tile (calib 5062: +5.8% BW, +1% MMA)!
// ============================================================================

template <int BR, int BT, int Stages>
struct GroupedMxfp8TmaK128TmaSStorage {
    static constexpr int kScaleStages  = 2;
    static constexpr int kCodeBytes    = Stages * (BR + BT) * 128;
    static constexpr int kScaleBytes   = kScaleStages * (BR + BT) * 16;
    static constexpr int kScratchBytes = ((kCodeBytes + kScaleBytes + 127) / 128) * 128;
    static constexpr int kBarrierBytes = 2 * (Stages + kScaleStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = kScratchBytes + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BR, int BT, int WR, int WT, int Stages, int MinBlocks, int SplitMode, bool Full>
__global__ __launch_bounds__(384, MinBlocks) void grouped_mxfp8_a8_tma_k128_tmas_ws_kernel(
    const __grid_constant__ GroupedMxfp8ScaledTmaMaps maps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_partials, int groups, int n_g, int k_g, int tokens, int group_rows,
    int full_tiles, int tail_tiles, int split_ctas) {
    static_assert(Stages == 2 && (BR / WR) * (BT / WT) == 8 && ((WT / 8) % 2) == 0);
    constexpr int kProdThreads = 128;
    constexpr int kWarpsTokens = BT / WT;
    constexpr int kMmaRows     = WR / 16;
    constexpr int kMmaTokens   = WT / 8;
    static_assert(kMmaRows * kMmaTokens >= kMmaRows + (kMmaTokens / 2));
    constexpr int kSC          = 2;
    using Storage              = GroupedMxfp8TmaK128TmaSStorage<BR, BT, Stages>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights       = storage;
    auto* inputs        = weights + Stages * BR * 128;
    auto* weight_scales = storage + Storage::kCodeBytes;
    auto* input_scales  = weight_scales + kSC * BR * 16;
    auto* full          = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty         = full + Stages;
    auto* sf_full       = empty + Stages;
    auto* sf_empty      = sf_full + kSC;

    const int raw_tid = static_cast<int>(threadIdx.x);
    if (raw_tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, 8);
        }
#pragma unroll
        for (int s = 0; s < kSC; ++s) {
            common::cta_mbarrier_init(sf_full + s, 1);
            common::cta_mbarrier_init(sf_empty + s, 8);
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

    const int g_begin = k128_begin >> 2;
    const int num_sf_groups =
        (k128_tiles > 0) ? (((k128_begin + k128_tiles - 1) >> 2) - g_begin + 1) : 0;
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && num_sf_groups > 1 &&
         (k128_tiles & 3) == 0 && static_cast<std::int64_t>(tokens) * k_g <= 4194304LL);
    const int sf_off = use_k_phase ? ((row_tile * 3) % num_sf_groups) : 0;
    auto rot_sf = [&](int s) -> int {
        int os = s + sf_off;
        if (os >= num_sf_groups) { os -= num_sf_groups; }
        return g_begin + os;
    };
    auto rot_k128 = [&](int k128) -> int {
        int ok = k128 + (sf_off << 2);
        if (ok >= k128_tiles) { ok -= k128_tiles; }
        return k128_begin + ok;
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
            auto issue_scale_tma = [&](int sf_slot, int tma_group) {
                common::cta_mbarrier_arrive_expect_tx(sf_full + sf_slot, (BR + BT) * 16);
                common::tma_load_3d(input_scales + sf_slot * BT * 16, &maps.activation_scales,
                                    tma_group * 16, g, token_begin, sf_full + sf_slot);
                common::tma_load_3d(weight_scales + sf_slot * BR * 16, &maps.weight_scales,
                                    tma_group * 16, row_begin, g, sf_full + sf_slot);
            };

            for (int s = 0; s < kSC && s < num_sf_groups; ++s) { issue_scale_tma(s, rot_sf(s)); }
            int next_sf = kSC;
#pragma unroll 1
            for (int kt = 0; kt < k128_tiles; ++kt) {
                const int lin_k128 = k128_begin + kt;
                const int sf_idx   = (lin_k128 >> 2) - g_begin;
                if (sf_idx + 1 == next_sf && (lin_k128 & 3) == 2 && next_sf < num_sf_groups) {
                    const int sf_slot = next_sf & 1;
                    common::cta_mbarrier_wait(sf_empty + sf_slot, ((next_sf - kSC) >> 1) & 1U);
                    issue_scale_tma(sf_slot, rot_sf(next_sf));
                    ++next_sf;
                }
                const int slot     = kt & 1;
                const unsigned par = static_cast<unsigned>((kt >> 1) & 1);
                common::cta_mbarrier_wait(empty + slot, 1U ^ par);
                issue_code_tma(slot, rot_k128(kt));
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
                            common::smem_addr(ws + k128_swizzle_byte(row, col)));
    };
    auto load_b_pair = [&](const unsigned char* xs, int buf, int step, int n2) {
        const int ni    = n2 << 1;
        const int token = wt * WT + (ni + (lane >> 4)) * 8 + (lane & 7);
        const int col   = step * 32 + ((lane >> 3) & 1) * 16;
        common::ldmatrix_x4(bf[buf][ni][0], bf[buf][ni][1], bf[buf][ni + 1][0], bf[buf][ni + 1][1],
                            common::smem_addr(xs + k128_swizzle_byte(token, col)));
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
        const int lin_k128 = k128_begin + kt;
        const int sf_idx   = (lin_k128 >> 2) - g_begin;
        const int sf_slot  = sf_idx & 1;
        if (kt == 0 || (lin_k128 & 3) == 0) {
            common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
        }

        unsigned sw[kMmaRows];
        unsigned sx[kMmaTokens];
        const int sf_byte_off = (lin_k128 & 3) * 4;
#pragma unroll
        for (int mi = 0; mi < kMmaRows; ++mi) {
            const int row = wr * WR + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
            sw[mi] = common::load_vec<unsigned>(weight_scales + sf_slot * BR * 16 + row * 16 +
                                                sf_byte_off);
        }
#pragma unroll
        for (int ni = 0; ni < kMmaTokens; ++ni) {
            const int tok = wt * WT + ni * 8 + (lane >> 2);
            sx[ni] = common::load_vec<unsigned>(input_scales + sf_slot * BT * 16 + tok * 16 +
                                                sf_byte_off);
        }
        if ((lin_k128 & 3) == 3) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(sf_empty + sf_slot); }
        }

        const int slot       = kt & 1;
        const int next_slot  = slot ^ 1;
        const int next_phase = ((kt + 1) >> 1) & 1;
        const bool has_next  = (kt + 1 < k128_tiles);
        const unsigned char* ws   = weights + slot * BR * 128;
        const unsigned char* xs   = inputs + slot * BT * 128;
        const unsigned char* ws_n = weights + next_slot * BR * 128;
        const unsigned char* xs_n = inputs + next_slot * BT * 128;

        auto run_step = [&]<unsigned short Sel>() {
            constexpr int cur    = static_cast<int>(Sel) & 1;
            constexpr int nxt    = cur ^ 1;
            constexpr int kLStep = (kTotalMmas >= 2 * kNLoads) ? 2 : 1;
            auto emit_mma        = [&]<int Idx>() {
                constexpr int mi = Idx / kMmaTokens;
                constexpr int ni = Idx % kMmaTokens;
                if constexpr ((Idx % kLStep) == 0 && (Idx / kLStep) < kNLoads) {
                    constexpr int ld = Idx / kLStep;
                    if constexpr (ld < 2 * kPairs) {
                        if constexpr ((ld & 1) == 0) {
                            load_a_one(ws, nxt, static_cast<int>(Sel) + 1, ld >> 1);
                        } else {
                            load_b_pair(xs, nxt, static_cast<int>(Sel) + 1, ld >> 1);
                        }
                    } else if constexpr (kNumA > kNumB) {
                        load_a_one(ws, nxt, static_cast<int>(Sel) + 1, kPairs + (ld - 2 * kPairs));
                    } else {
                        load_b_pair(xs, nxt, static_cast<int>(Sel) + 1, kPairs + (ld - 2 * kPairs));
                    }
                }
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[cur][mi][0], af[cur][mi][1],
                                            af[cur][mi][2], af[cur][mi][3], bf[cur][ni][0],
                                            bf[cur][ni][1], sw[mi], sx[ni], Sel);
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
            const unsigned sa = sw[mi];
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1],
                                            af[1][mi][2], af[1][mi][3], bf[1][ni][0], bf[1][ni][1],
                                            sa, sx[ni], 3);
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
            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1],
                                        af[1][mi][2], af[1][mi][3], bf[1][ni][0], bf[1][ni][1],
                                        sw[mi], sx[ni], 3);
        };
        [&]<std::size_t... Js>(std::index_sequence<Js...>) {
            (emit_step3_hi.template operator()<static_cast<int>(Js)>(), ...);
        }(std::make_index_sequence<kTailMmas>{});
        if constexpr (kNLoads > kTailMmas) {
            if (has_next) {
                auto emit_rem_ld = [&]<int Off>() {
                    constexpr int ld = kTailMmas + Off;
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
                };
                [&]<std::size_t... Os>(std::index_sequence<Os...>) {
                    (emit_rem_ld.template operator()<static_cast<int>(Os)>(), ...);
                }(std::make_index_sequence<kNLoads - kTailMmas>{});
            }
        }
    }

    if constexpr (SplitMode == 1 || SplitMode == 2) {
        if (SplitMode == 1 || partial_slot >= 0) {
            mxfp8_finish_tile<BR, BT, WR, WT, kProdThreads, 384, SplitMode, Full>(
                storage, accum, out, split_partials, g, row_begin, token_begin, groups, n_g, tokens,
                wr, wt, lane, split_idx, partial_slot, tid);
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
void launch_mxfp8_a8_tma_k128_tmas_ws(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                                      const std::uint8_t* w_codes, const std::uint8_t* w_scales,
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

    const GroupedMxfp8ScaledTmaMaps maps{
        make_grouped_fp8_x_tma_map(x_codes, c.groups, c.tokens, c.k_g, BT, 128, true),
        make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 128, true),
        make_grouped_mxfp8_xs_tma_map(x_scales, c.groups, c.tokens, c.k_g, BT),
        make_grouped_mxfp8_ws_tma_map(w_scales, c.groups, c.n_g, c.k_g, BR),
    };

    auto launch = [&]<int Mode, bool Full>() {
        constexpr auto kernel =
            grouped_mxfp8_a8_tma_k128_tmas_ws_kernel<BR, BT, WR, WT, Stages, MinBlocks, Mode, Full>;
        constexpr int kSmem = GroupedMxfp8TmaK128TmaSStorage<BR, BT, Stages>::kSharedBytes;
        const int shared    = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, 384, shared, c.stream>>>(maps, c.out, partials, c.groups, c.n_g, c.k_g,
                                                c.tokens, group_rows, plan.full_tiles,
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

// ============================================================================
// 6. Fused 4D-TMA-X(BF16) + 3D-TMA-W(FP8) In-Register Quad Quantize Kernel!
//    - Supports BK = 128 (128B W + 256B X LPDDR5X burst!) & BK = 64 (3-stage!)
//    - Native SM121 cvt.rn.satfinite.e4m3x2.bf16x2 + branchless UE8M0 scale +
//      batched 2/4-wide ILP quantizer interleaved with QMMA!
// ============================================================================

struct alignas(128) GroupedFusedTmaMaps {
    CUtensorMap weight_fp8;
    CUtensorMap x_bf16;
};

struct alignas(128) GroupedFusedScaledTmaMaps {
    CUtensorMap weight_fp8;
    CUtensorMap x_bf16;
    CUtensorMap weight_scales;
};

template <bool TmaWScales>
using GroupedFusedTmaDesc =
    std::conditional_t<TmaWScales, GroupedFusedScaledTmaMaps, GroupedFusedTmaMaps>;

template <int BK>
__device__ __forceinline__ int fused_w_swizzle_byte(int row, int col) {
    if constexpr (BK == 128) {
        return row * 128 + (col ^ ((row & 7) * 16));
    } else {
        return row * 64 + (col ^ (((row >> 1) & 3) * 16));
    }
}

template <int BK>
__device__ __forceinline__ int fused_x_bf16_col(int row, int col) {
    if constexpr (BK == 128) {
        const int chunk = (row * 128 + col) >> 6;
        return (col & ~63) + ((((col & 63) >> 3) ^ (chunk & 7)) << 3) + (col & 7);
    } else {
        return (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
    }
}

__device__ __forceinline__ unsigned max_bf16x2_u32(unsigned a, unsigned b) {
    unsigned r;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ unsigned mul_bf16x2_u32(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ unsigned bf16x2_to_e4m3x2_u32(unsigned a) {
#if defined(__CUDA_ARCH__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
    std::uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(res) : "r"(a));
    return static_cast<unsigned>(res);
#else
    const float2 f = common::bf16x2_bits_to_float2(a);
    return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3));
#endif
}

// Branchless N-wide ILP quad BF16 -> UE8M0 FP8 quantizer directly producing m16n8k32 B operands!
template <int BK, int Count, int BaseNi, int MT>
__device__ __forceinline__ void quant_bf16_smem_to_mma_b_batch(const __nv_bfloat16* xs_bf16,
                                                               int tok_base, int step, int lid,
                                                               unsigned (&bf)[MT][2],
                                                               unsigned (&sx)[MT]) {
    const int c0 = step * 32 + lid * 4;
    const int c1 = c0 + 16;

    uint2 lo[Count];
    uint2 hi[Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const int tok = tok_base + (BaseNi + i) * 8;
        lo[i]         = common::load_vec<uint2>(xs_bf16 + tok * BK + fused_x_bf16_col<BK>(tok, c0));
        hi[i]         = common::load_vec<uint2>(xs_bf16 + tok * BK + fused_x_bf16_col<BK>(tok, c1));
    }

    unsigned am[Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const unsigned m01 = max_bf16x2_u32(lo[i].x & 0x7FFF7FFFu, lo[i].y & 0x7FFF7FFFu);
        const unsigned m23 = max_bf16x2_u32(hi[i].x & 0x7FFF7FFFu, hi[i].y & 0x7FFF7FFFu);
        am[i]              = max_bf16x2_u32(m01, m23);
    }
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        am[i] = max_bf16x2_u32(am[i], __shfl_xor_sync(0xffffffffu, am[i], 1, 4));
    }
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        am[i] = max_bf16x2_u32(am[i], __shfl_xor_sync(0xffffffffu, am[i], 2, 4));
    }

    unsigned inv_bf16[Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        // 100% branchless UE8M0 scale:
        //   amax == 0 => exp = 0 (2^-127), inv = 0x7F00 (2^+127), +-0 * 2^127 = +-0 -> code 0!
        //   finite max BF16 (0x7F7F) => exp = 247 <= 253, inv = 2^(254-247) = 2^7 (normal finite).
        const unsigned amax_u16 = max(am[i] & 0xFFFFu, am[i] >> 16);
        const int exp           = min(253, max(0, static_cast<int>(amax_u16 >> 7) - 8 +
                                                      static_cast<int>((amax_u16 & 0x7Fu) > 0x60u)));
        sx[BaseNi + i]          = static_cast<unsigned>(exp);
        const unsigned inv_exp  = static_cast<unsigned>(254 - exp) << 7;
        inv_bf16[i]             = inv_exp | (inv_exp << 16);
    }

#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const unsigned q0 = bf16x2_to_e4m3x2_u32(mul_bf16x2_u32(lo[i].x, inv_bf16[i]));
        const unsigned q1 = bf16x2_to_e4m3x2_u32(mul_bf16x2_u32(lo[i].y, inv_bf16[i]));
        const unsigned q2 = bf16x2_to_e4m3x2_u32(mul_bf16x2_u32(hi[i].x, inv_bf16[i]));
        const unsigned q3 = bf16x2_to_e4m3x2_u32(mul_bf16x2_u32(hi[i].y, inv_bf16[i]));
        bf[BaseNi + i][0] = q0 | (q1 << 16);
        bf[BaseNi + i][1] = q2 | (q3 << 16);
    }
}

template <int BR, int BT, int BK, int StagesW, int StagesX, bool TmaWScales>
struct GroupedFusedRegQuantStorage {
    static constexpr int kScaleStages  = TmaWScales ? 2 : 0;
    static constexpr int kWBytes       = StagesW * BR * BK;
    static constexpr int kXBytes       = StagesX * BT * BK * 2;
    static constexpr int kScaleBytes   = kScaleStages * BR * 16;
    static constexpr int kStageBytes   = kWBytes + kXBytes + kScaleBytes;
    static constexpr int kEpBytes      = (BR >= 128 && BT >= 128) ? 0 : (((BR + 63) / 64 * 64) * BT * 2);
    static constexpr int kScratchBytes =
        ((kStageBytes > kEpBytes ? kStageBytes : kEpBytes) + 127) / 128 * 128;
    static constexpr int kBarrierBytes =
        2 * (StagesW + StagesX + kScaleStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes = kScratchBytes + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BR, int BT, int BK, int WR, int WT, int StagesW, int StagesX, int MinBlocks,
          bool IsMxfp8, bool TmaWScales, int SplitMode, bool Full>
__global__ __launch_bounds__(256, MinBlocks) void grouped_fused_bf16_fp8_tma_regquant_kernel(
    const __grid_constant__ GroupedFusedTmaDesc<TmaWScales> maps,
    const void* __restrict__ w_scales_raw, __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_partials, int groups, int n_g, int k_g, int tokens, int group_rows,
    int full_tiles, int tail_tiles, int split_ctas) {
    static_assert((BR / WR) * (BT / WT) == 8);
    static_assert(BK == 64 || BK == 128);
    static_assert(!TmaWScales || IsMxfp8);
    constexpr int kWarpsTokens = BT / WT;
    constexpr int kMmaRows     = WR / 16;
    constexpr int kMmaTokens   = WT / 8;
    constexpr int kSteps       = BK / 32;
    constexpr int kSC          = TmaWScales ? 2 : 0;
    constexpr int kKtPerSf     = 512 / BK;
    static_assert(kMmaRows >= 2 && (kMmaTokens == 2 || kMmaTokens == 4));
    using Storage = GroupedFusedRegQuantStorage<BR, BT, BK, StagesW, StagesX, TmaWScales>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* w_smem        = storage;
    auto* x_smem        = reinterpret_cast<__nv_bfloat16*>(storage + Storage::kWBytes);
    auto* weight_scales = storage + Storage::kWBytes + Storage::kXBytes;
    auto* full_w        = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty_w       = full_w + StagesW;
    auto* full_x        = empty_w + StagesW;
    auto* empty_x       = full_x + StagesX;
    auto* sf_full       = empty_x + StagesX;
    auto* sf_empty      = sf_full + kSC;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr   = warp / kWarpsTokens;
    const int wt   = warp - wr * kWarpsTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < StagesW; ++s) {
            common::cta_mbarrier_init(full_w + s, 1);
            common::cta_mbarrier_init(empty_w + s, 8);
        }
#pragma unroll
        for (int s = 0; s < StagesX; ++s) {
            common::cta_mbarrier_init(full_x + s, 1);
            common::cta_mbarrier_init(empty_x + s, 8);
        }
#pragma unroll
        for (int s = 0; s < kSC; ++s) {
            common::cta_mbarrier_init(sf_full + s, 1);
            common::cta_mbarrier_init(sf_empty + s, 8);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int total_kt = k_g / BK;
    int linear_tile    = static_cast<int>(blockIdx.x);
    int kt_begin       = 0;
    int kt_count       = total_kt;
    int split_idx      = 0;
    int partial_slot   = -1;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_kt / splits;
        const int rem    = total_kt - per * splits;
        kt_begin         = split_idx * per + (split_idx < rem ? split_idx : rem);
        kt_count         = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        decode_tail_split(linear_tile, partial_slot, kt_begin, kt_count, total_kt, full_tiles,
                          tail_tiles, split_ctas);
    }

    const int row_tiles = common::div_up(n_g, BR);
    const int tok_tiles = common::div_up(tokens, BT);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(linear_tile, row_tiles, tok_tiles, group_rows, g, row_tile, tok_tile);
    const int row_begin   = row_tile * BR;
    const int token_begin = tok_tile * BT;

    const int g_begin = kt_begin / kKtPerSf;
    const int num_sf_groups =
        (kt_count > 0) ? (((kt_begin + kt_count - 1) / kKtPerSf) - g_begin + 1) : 0;

    // LPDDR5X bank/channel lockstep breaker: phase-shift K on full tiles when per-group BF16 X <= 2 MiB
    // so larger T keeps all row_tiles lockstepped on X[g, tok_tile, k] in L2!
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && kt_count > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 1048576LL);
    const int sf_off = (TmaWScales && use_k_phase && num_sf_groups > 1 && (kt_count % kKtPerSf) == 0)
                           ? ((row_tile * 3) % num_sf_groups)
                           : 0;
    const int k_phase =
        TmaWScales ? (sf_off * kKtPerSf) : (use_k_phase ? ((row_tile * 7) % kt_count) : 0);
    auto rot_kt = [&](int kt) -> int {
        int ok = kt + k_phase;
        if (ok >= kt_count) { ok -= kt_count; }
        return kt_begin + ok;
    };
    auto rot_sf = [&](int s) -> int {
        int os = s + sf_off;
        if (os >= num_sf_groups) { os -= num_sf_groups; }
        return g_begin + os;
    };

    auto issue_w_tma = [&](int sw_slot, int kt_global) {
        common::cta_mbarrier_arrive_expect_tx(full_w + sw_slot, BR * BK);
        common::tma_load_3d(w_smem + sw_slot * BR * BK, &maps.weight_fp8, kt_global * BK,
                            row_begin, g, full_w + sw_slot);
    };
    auto issue_x_tma = [&](int sx_slot, int kt_global) {
        common::cta_mbarrier_arrive_expect_tx(full_x + sx_slot, BT * BK * 2);
        common::tma_load_4d(x_smem + sx_slot * BT * BK, &maps.x_bf16, 0, kt_global * (BK / 64), g,
                            token_begin, full_x + sx_slot);
    };
    auto issue_ws_tma = [&](int sf_slot, int tma_group) {
        if constexpr (TmaWScales) {
            common::cta_mbarrier_arrive_expect_tx(sf_full + sf_slot, BR * 16);
            common::tma_load_3d(weight_scales + sf_slot * BR * 16, &maps.weight_scales,
                                tma_group * 16, row_begin, g, sf_full + sf_slot);
        }
    };

    const int ks_dim = k_g >> 5;
    const std::uint8_t* ws_g =
        (IsMxfp8 && !TmaWScales)
            ? (static_cast<const std::uint8_t*>(w_scales_raw) +
               static_cast<std::int64_t>(g) * n_g * ks_dim)
            : nullptr;

    auto release_bar = [&](std::uint64_t* bar) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(bar); }
    };

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < StagesW; ++s) {
            if (s < kt_count) { issue_w_tma(s, rot_kt(s)); }
        }
#pragma unroll
        for (int s = 0; s < StagesX; ++s) {
            if (s < kt_count) { issue_x_tma(s, rot_kt(s)); }
        }
        if constexpr (TmaWScales) {
            for (int s = 0; s < kSC && s < num_sf_groups; ++s) { issue_ws_tma(s, rot_sf(s)); }
        }
    }

    float accum[kMmaRows][kMmaTokens][4]{};
    int slot_w  = 0;
    int phase_w = 0;
    int slot_x  = 0;
    int phase_x = 0;

    if constexpr (BK == 64 && StagesX >= 2 && StagesW >= 2) {
        // Cross-slot software-pipelined BK=64 loop:
        //   - Quantizes next slot's Step 0 during current slot's Step 1 (0 cold-start stalled_wait!)
        //   - Releases empty_x at Step 0 Mi=4 and fires next X TMA at end of Step 0 (half-step earlier!)
        //   - Loads MXFP8 TmaWScales as uint32 pairs once per K128 (half LDS traffic, >>=16 on odd kt!)
        unsigned af[2][4];
        unsigned bf[2][kMmaTokens][2];
        unsigned sx[2][kMmaTokens];
        unsigned sw[kMmaRows]{};

        auto load_a_ws = [&](const unsigned char* ws, int buf, int step, int mi) {
            const int row = wr * WR + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int col = step * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(af[buf][0], af[buf][1], af[buf][2], af[buf][3],
                                common::smem_addr(ws + fused_w_swizzle_byte<BK>(row, col)));
        };

        if (kt_count > 0) {
            common::cta_mbarrier_wait(full_x + 0, 0);
            quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(x_smem, wt * WT + gid, 0, lid,
                                                                 bf[0], sx[0]);
            if constexpr (kMmaTokens == 4) {
                quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(x_smem, wt * WT + gid, 0, lid,
                                                                     bf[0], sx[0]);
            }
            common::cta_mbarrier_wait(full_w + 0, 0);
            load_a_ws(w_smem, 0, 0, 0);
        }

#pragma unroll 1
        for (int kt = 0; kt < kt_count; ++kt) {
            const int lin_kt    = kt_begin + kt;
            const int kt_global = rot_kt(kt);
            const bool has_next = (kt + 1 < kt_count);
            const int nslot_x   = (slot_x + 1 == StagesX) ? 0 : (slot_x + 1);
            const int nphase_x  = phase_x ^ (nslot_x == 0 ? 1 : 0);
            const int nslot_w   = (slot_w + 1 == StagesW) ? 0 : (slot_w + 1);
            const int nphase_w  = phase_w ^ (nslot_w == 0 ? 1 : 0);

            if constexpr (TmaWScales) {
                const int sf_idx  = (lin_kt / kKtPerSf) - g_begin;
                const int sf_slot = sf_idx & 1;
                const int sub_kt  = lin_kt & (kKtPerSf - 1);
                if (kt == 0 || sub_kt == 0) {
                    common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
                }
                if (kt == 0 || (lin_kt & 1) == 0) {
                    const int sf_byte_off = (sub_kt & ~1) * 2;
#pragma unroll
                    for (int mi = 0; mi < kMmaRows; ++mi) {
                        const int lr = wr * WR + mi * 16 + gid + (lid == 1 ? 8 : 0);
                        sw[mi]       = common::load_vec<unsigned>(
                            weight_scales + sf_slot * BR * 16 + lr * 16 + sf_byte_off);
                        if (kt == 0 && (lin_kt & 1) == 1) { sw[mi] >>= 16; }
                    }
                    // Last read of sf_slot happens at sub_kt == 6 (or kt==0 && sub_kt==7):
                    // release sf_empty ONE full K64 iteration early -> 0 Warp-0 sf_empty stall!
                    if (sub_kt >= kKtPerSf - 2) { release_bar(sf_empty + sf_slot); }
                }
                if (sub_kt == kKtPerSf - 1 && sf_idx + kSC < num_sf_groups && tid == 0) {
                    common::cta_mbarrier_wait(sf_empty + sf_slot, (sf_idx >> 1) & 1U);
                    issue_ws_tma(sf_slot, rot_sf(sf_idx + kSC));
                }
            } else if constexpr (IsMxfp8) {
                const std::uint8_t* ws_k = ws_g + static_cast<std::int64_t>(kt_global) * 2;
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) {
                    const int r = row_begin + wr * WR + mi * 16 + gid + (lid == 1 ? 8 : 0);
                    sw[mi]      = (Full || r < n_g)
                                      ? static_cast<unsigned>(common::load_ldg<std::uint16_t>(
                                            ws_k + static_cast<std::int64_t>(r) * ks_dim))
                                      : 0U;
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) { sw[mi] = 0x7F7F7F7Fu; }
            }

            const unsigned char* ws      = w_smem + slot_w * BR * BK;
            const __nv_bfloat16* xs_bf16 = x_smem + slot_x * BT * BK;

            // Step 0: quantize Step 1 of cur slot_x, release empty_x at Mi=4!
            auto emit_s0 = [&]<int Mi>() {
                constexpr int cur_a = Mi & 1;
                if constexpr (Mi + 1 < kMmaRows) {
                    load_a_ws(ws, cur_a ^ 1, 0, Mi + 1);
                } else {
                    load_a_ws(ws, 0, 1, 0);
                }
                if constexpr (kMmaTokens == 2) {
                    if constexpr (Mi == 0) {
                        quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                            xs_bf16, wt * WT + gid, 1, lid, bf[1], sx[1]);
                        release_bar(empty_x + slot_x);
                    }
                } else {
                    if constexpr (Mi == 0) {
                        quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                            xs_bf16, wt * WT + gid, 1, lid, bf[1], sx[1]);
                    } else if constexpr (Mi == (kMmaRows / 2)) {
                        quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(
                            xs_bf16, wt * WT + gid, 1, lid, bf[1], sx[1]);
                        release_bar(empty_x + slot_x);
                    }
                }
                const unsigned sa = sw[Mi];
#pragma unroll
                for (int ni = 0; ni < kMmaTokens; ++ni) {
                    auto& a = accum[Mi][ni];
                    mma_fp8_e4m3_scaled_ab(a[0], a[1], a[2], a[3], af[cur_a][0], af[cur_a][1],
                                           af[cur_a][2], af[cur_a][3], bf[0][ni][0], bf[0][ni][1],
                                           sa, 0, sx[0][ni], 0);
                }
            };
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                (emit_s0.template operator()<static_cast<int>(Is)>(), ...);
            }(std::make_index_sequence<kMmaRows>{});

            // Fire next X TMA half an iteration early + await next_slot_x for cross-slot quant!
            if (tid == 0 && kt + StagesX < kt_count) {
                common::cta_mbarrier_wait(empty_x + slot_x, phase_x);
                issue_x_tma(slot_x, rot_kt(kt + StagesX));
            }
            const __nv_bfloat16* xs_next = x_smem + nslot_x * BT * BK;
            if (has_next) { common::cta_mbarrier_wait(full_x + nslot_x, nphase_x); }

            // Step 1: quantize Step 0 of next_slot_x into bf[0]/sx[0] behind Step 1 QMMAs,
            // and release empty_w right after Mi=6 loads af[1] for Mi=7 (8 QMMAs early -> 0 stall!)
            auto emit_s1 = [&]<int Mi>() {
                constexpr int cur_a = Mi & 1;
                if constexpr (Mi + 1 < kMmaRows) { load_a_ws(ws, cur_a ^ 1, 1, Mi + 1); }
                if constexpr (Mi == kMmaRows - 2) { release_bar(empty_w + slot_w); }
                if constexpr (kMmaTokens == 2) {
                    if constexpr (Mi == 0) {
                        if (has_next) {
                            quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                                xs_next, wt * WT + gid, 0, lid, bf[0], sx[0]);
                        }
                    }
                } else {
                    if constexpr (Mi == 0) {
                        if (has_next) {
                            quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                                xs_next, wt * WT + gid, 0, lid, bf[0], sx[0]);
                        }
                    } else if constexpr (Mi == (kMmaRows / 2)) {
                        if (has_next) {
                            quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(
                                xs_next, wt * WT + gid, 0, lid, bf[0], sx[0]);
                        }
                    }
                }
                const unsigned sa = sw[Mi];
#pragma unroll
                for (int ni = 0; ni < kMmaTokens; ++ni) {
                    auto& a = accum[Mi][ni];
                    mma_fp8_e4m3_scaled_ab(a[0], a[1], a[2], a[3], af[cur_a][0], af[cur_a][1],
                                           af[cur_a][2], af[cur_a][3], bf[1][ni][0], bf[1][ni][1],
                                           sa, 1, sx[1][ni], 0);
                }
            };
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                (emit_s1.template operator()<static_cast<int>(Is)>(), ...);
            }(std::make_index_sequence<kMmaRows>{});

            if constexpr (TmaWScales) {
                if ((lin_kt & 1) == 0) {
#pragma unroll
                    for (int mi = 0; mi < kMmaRows; ++mi) { sw[mi] >>= 16; }
                }
            }
            if (tid == 0 && kt + StagesW < kt_count) {
                common::cta_mbarrier_wait(empty_w + slot_w, phase_w);
                issue_w_tma(slot_w, rot_kt(kt + StagesW));
            }
            if (has_next) {
                common::cta_mbarrier_wait(full_w + nslot_w, nphase_w);
                load_a_ws(w_smem + nslot_w * BR * BK, 0, 0, 0);
            }
            slot_w  = nslot_w;
            phase_w = nphase_w;
            slot_x  = nslot_x;
            phase_x = nphase_x;
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < kt_count; ++kt) {
            const int lin_kt    = kt_begin + kt;
            const int kt_global = rot_kt(kt);

            unsigned sw[kMmaRows];
            if constexpr (TmaWScales) {
                const int sf_idx  = (lin_kt / kKtPerSf) - g_begin;
                const int sf_slot = sf_idx & 1;
                const int sub_kt  = lin_kt & (kKtPerSf - 1);
                if (kt == 0 || sub_kt == 0) {
                    common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
                }
                const int sf_byte_off = sub_kt * kSteps;
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) {
                    const int lr = wr * WR + mi * 16 + gid + (lid == 1 ? 8 : 0);
                    sw[mi]       = common::load_vec<unsigned>(weight_scales + sf_slot * BR * 16 +
                                                              lr * 16 + sf_byte_off);
                }
                if (sub_kt == kKtPerSf - 1) {
                    release_bar(sf_empty + sf_slot);
                    if (sf_idx + kSC < num_sf_groups && tid == 0) {
                        common::cta_mbarrier_wait(sf_empty + sf_slot, (sf_idx >> 1) & 1U);
                        issue_ws_tma(sf_slot, rot_sf(sf_idx + kSC));
                    }
                }
            } else if constexpr (IsMxfp8) {
                const std::uint8_t* ws_k = ws_g + static_cast<std::int64_t>(kt_global) * kSteps;
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) {
                    const int r = row_begin + wr * WR + mi * 16 + gid + (lid == 1 ? 8 : 0);
                    sw[mi]      = (Full || r < n_g)
                                      ? common::load_ldg<unsigned>(
                                            ws_k + static_cast<std::int64_t>(r) * ks_dim)
                                      : 0U;
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) { sw[mi] = 0x7F7F7F7Fu; }
            }

            common::cta_mbarrier_wait(full_x + slot_x, phase_x);
            common::cta_mbarrier_wait(full_w + slot_w, phase_w);
            const unsigned char* ws      = w_smem + slot_w * BR * BK;
            const __nv_bfloat16* xs_bf16 = x_smem + slot_x * BT * BK;

            unsigned af[2][4];
            unsigned bf[2][kMmaTokens][2];
            unsigned sx[2][kMmaTokens];

            auto load_a = [&](int buf, int step, int mi) {
                const int row = wr * WR + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int col = step * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(af[buf][0], af[buf][1], af[buf][2], af[buf][3],
                                    common::smem_addr(ws + fused_w_swizzle_byte<BK>(row, col)));
            };

            quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(xs_bf16, wt * WT + gid, 0, lid,
                                                                 bf[0], sx[0]);
            if constexpr (kMmaTokens == 4) {
                quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(xs_bf16, wt * WT + gid, 0, lid,
                                                                     bf[0], sx[0]);
            }
            load_a(0, 0, 0);

            auto run_k_step = [&]<int Step>() {
                constexpr int cur_s = Step & 1;
                constexpr int nxt_s = cur_s ^ 1;
                auto emit_row       = [&]<int Mi>() {
                    constexpr int cur_a = Mi & 1;
                    if constexpr (Mi + 1 < kMmaRows) {
                        load_a(cur_a ^ 1, Step, Mi + 1);
                    } else if constexpr (Step + 1 < kSteps) {
                        load_a(0, Step + 1, 0);
                    }
                    if constexpr (Step + 1 < kSteps) {
                        if constexpr (kMmaTokens == 2) {
                            if constexpr (Mi == 0) {
                                quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                                    xs_bf16, wt * WT + gid, Step + 1, lid, bf[nxt_s], sx[nxt_s]);
                            }
                        } else {
                            if constexpr (Mi == 0) {
                                quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                                    xs_bf16, wt * WT + gid, Step + 1, lid, bf[nxt_s], sx[nxt_s]);
                            } else if constexpr (Mi == (kMmaRows / 2)) {
                                quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(
                                    xs_bf16, wt * WT + gid, Step + 1, lid, bf[nxt_s], sx[nxt_s]);
                            }
                        }
                    }
                    const unsigned sa = sw[Mi];
#pragma unroll
                    for (int ni = 0; ni < kMmaTokens; ++ni) {
                        auto& a = accum[Mi][ni];
                        mma_fp8_e4m3_scaled_ab(a[0], a[1], a[2], a[3], af[cur_a][0], af[cur_a][1],
                                               af[cur_a][2], af[cur_a][3], bf[cur_s][ni][0],
                                               bf[cur_s][ni][1], sa,
                                               static_cast<unsigned short>(Step), sx[cur_s][ni], 0);
                    }
                    if constexpr (Step == kSteps - 1 && Mi == kMmaRows - 1) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (lane == 0) {
                            common::cta_mbarrier_arrive(empty_x + slot_x);
                            common::cta_mbarrier_arrive(empty_w + slot_w);
                        }
                    }
                };
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    (emit_row.template operator()<static_cast<int>(Is)>(), ...);
                }(std::make_index_sequence<kMmaRows>{});
            };
            [&]<std::size_t... Ss>(std::index_sequence<Ss...>) {
                (run_k_step.template operator()<static_cast<int>(Ss)>(), ...);
            }(std::make_index_sequence<kSteps>{});

            if (tid == 0) {
                if (kt + StagesX < kt_count) {
                    common::cta_mbarrier_wait(empty_x + slot_x, phase_x);
                    issue_x_tma(slot_x, rot_kt(kt + StagesX));
                }
                if (kt + StagesW < kt_count) {
                    common::cta_mbarrier_wait(empty_w + slot_w, phase_w);
                    issue_w_tma(slot_w, rot_kt(kt + StagesW));
                }
            }
            if (++slot_w == StagesW) {
                slot_w = 0;
                phase_w ^= 1;
            }
            if (++slot_x == StagesX) {
                slot_x = 0;
                phase_x ^= 1;
            }
        }
    }

    if constexpr (!IsMxfp8) {
        const auto* w_row_scales =
            static_cast<const __nv_bfloat16*>(w_scales_raw) + static_cast<std::int64_t>(g) * n_g;
#pragma unroll
        for (int mi = 0; mi < kMmaRows; ++mi) {
            const int r0   = row_begin + wr * WR + mi * 16 + gid;
            const float s0 = (Full || r0 < n_g) ? __bfloat162float(__ldg(w_row_scales + r0)) : 0.0F;
            const float s8 =
                (Full || r0 + 8 < n_g) ? __bfloat162float(__ldg(w_row_scales + r0 + 8)) : 0.0F;
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                accum[mi][ni][0] *= s0;
                accum[mi][ni][1] *= s0;
                accum[mi][ni][2] *= s8;
                accum[mi][ni][3] *= s8;
            }
        }
    }

    if constexpr (SplitMode != 1 && !(BR >= 128 && BT >= 128)) { __syncthreads(); }
    mxfp8_finish_tile<BR, BT, WR, WT, 0, 256, SplitMode, Full>(
        storage, accum, out, split_partials, g, row_begin, token_begin, groups, n_g, tokens, wr, wt,
        lane, split_idx, partial_slot, tid);
}

template <int BR, int BT, int BK, int WR, int WT, int StagesW, int StagesX, int MinBlocks,
          bool IsMxfp8, bool TmaWScales>
void launch_fused_bf16_fp8_tma_regquant(const __nv_bfloat16* x_bf16, const std::uint8_t* w_codes,
                                        const void* w_scales, const GroupedLaunchCommon& c,
                                        const GroupedSplitPlan& plan, int group_rows) {
    const int row_tiles   = common::div_up(c.n_g, BR);
    const int tok_tiles   = common::div_up(c.tokens, BT);
    const int total_tiles = c.groups * row_tiles * tok_tiles;
    const bool is_full =
        ((c.tokens % BT) == 0) && ((c.n_g % BR) == 0) &&
        ((BR >= 128 && BT >= 128) ? (((c.groups * c.n_g) & 1) == 0)
                                  : ((((c.groups * c.n_g) & 7) == 0) &&
                                     ((reinterpret_cast<std::uintptr_t>(c.out) & 15U) == 0U)));

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BR, BT);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    auto make_maps = [&]() -> GroupedFusedTmaDesc<TmaWScales> {
        if constexpr (TmaWScales) {
            return GroupedFusedScaledTmaMaps{
                make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, BK, BK >= 128),
                make_grouped_bf16_x_tma_map(x_bf16, c.groups, c.tokens, c.k_g, BT, BK, true),
                make_grouped_mxfp8_ws_tma_map(static_cast<const std::uint8_t*>(w_scales), c.groups,
                                              c.n_g, c.k_g, BR),
            };
        } else {
            return GroupedFusedTmaMaps{
                make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, BK, BK >= 128),
                make_grouped_bf16_x_tma_map(x_bf16, c.groups, c.tokens, c.k_g, BT, BK, true),
            };
        }
    };
    const auto maps = make_maps();

    auto launch = [&]<int Mode, bool Full>() {
        constexpr auto kernel = grouped_fused_bf16_fp8_tma_regquant_kernel<
            BR, BT, BK, WR, WT, StagesW, StagesX, MinBlocks, IsMxfp8, TmaWScales, Mode, Full>;
        constexpr int kSmem =
            GroupedFusedRegQuantStorage<BR, BT, BK, StagesW, StagesX, TmaWScales>::kSharedBytes;
        const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, 256, shared, c.stream>>>(maps, w_scales, c.out, partials, c.groups, c.n_g,
                                                c.k_g, c.tokens, group_rows, plan.full_tiles,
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

// 384t Warp-Specialized (128t @ 32 regs producer + 256t @ 232 regs consumers) Asymmetric-Stage
// Fused BF16->FP8 RegQuant BK=64 Kernel (256x128_K64):
//   - Dedicated producer keeps X 3 stages ahead (StagesX=3) while W runs 2/3 stages ahead,
//     with non-draining scale prefetch at sub_kt==4 (6 K64 steps after sf_empty release!).
//   - Eliminates ALL Warp-0 TMA skew on MXFP8 Tensor (StagesW=2, StagesX=3, SC=2 = 88 KiB)
//     and FP8_ROW Tensor (StagesW=3, StagesX=3 = 96 KiB)!
template <int BR, int BT, int WR, int WT, int StagesW, int StagesX, int MinBlocks, bool IsMxfp8,
          bool TmaWScales, int SplitMode, bool Full>
__global__ __launch_bounds__(384, MinBlocks) void grouped_fused_bf16_fp8_tma_regquant_ws_kernel(
    const __grid_constant__ GroupedFusedTmaDesc<TmaWScales> maps,
    const void* __restrict__ w_scales_raw, __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_partials, int groups, int n_g, int k_g, int tokens, int group_rows,
    int full_tiles, int tail_tiles, int split_ctas) {
    static_assert((BR / WR) * (BT / WT) == 8 && StagesW >= 2 && StagesX >= 2);
    static_assert(!TmaWScales || IsMxfp8);
    constexpr int BK           = 64;
    constexpr int kProdThreads = 128;
    constexpr int kWarpsTokens = BT / WT;
    constexpr int kMmaRows     = WR / 16;
    constexpr int kMmaTokens   = WT / 8;
    constexpr int kSC          = TmaWScales ? 2 : 0;
    constexpr int kKtPerSf     = 8; // 512 / 64
    static_assert(kMmaRows >= 2 && (kMmaTokens == 2 || kMmaTokens == 4));
    using Storage = GroupedFusedRegQuantStorage<BR, BT, BK, StagesW, StagesX, TmaWScales>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* w_smem        = storage;
    auto* x_smem        = reinterpret_cast<__nv_bfloat16*>(storage + Storage::kWBytes);
    auto* weight_scales = storage + Storage::kWBytes + Storage::kXBytes;
    auto* full_w        = reinterpret_cast<std::uint64_t*>(storage + Storage::kScratchBytes);
    auto* empty_w       = full_w + StagesW;
    auto* full_x        = empty_w + StagesW;
    auto* empty_x       = full_x + StagesX;
    auto* sf_full       = empty_x + StagesX;
    auto* sf_empty      = sf_full + kSC;

    const int raw_tid = static_cast<int>(threadIdx.x);
    if (raw_tid == 0) {
#pragma unroll
        for (int s = 0; s < StagesW; ++s) {
            common::cta_mbarrier_init(full_w + s, 1);
            common::cta_mbarrier_init(empty_w + s, 8);
        }
#pragma unroll
        for (int s = 0; s < StagesX; ++s) {
            common::cta_mbarrier_init(full_x + s, 1);
            common::cta_mbarrier_init(empty_x + s, 8);
        }
#pragma unroll
        for (int s = 0; s < kSC; ++s) {
            common::cta_mbarrier_init(sf_full + s, 1);
            common::cta_mbarrier_init(sf_empty + s, 8);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int total_kt = k_g / BK;
    int linear_tile    = static_cast<int>(blockIdx.x);
    int kt_begin       = 0;
    int kt_count       = total_kt;
    int split_idx      = 0;
    int partial_slot   = -1;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_kt / splits;
        const int rem    = total_kt - per * splits;
        kt_begin         = split_idx * per + (split_idx < rem ? split_idx : rem);
        kt_count         = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        decode_tail_split(linear_tile, partial_slot, kt_begin, kt_count, total_kt, full_tiles,
                          tail_tiles, split_ctas);
    }

    const int row_tiles = common::div_up(n_g, BR);
    const int tok_tiles = common::div_up(tokens, BT);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(linear_tile, row_tiles, tok_tiles, group_rows, g, row_tile, tok_tile);
    const int row_begin   = row_tile * BR;
    const int token_begin = tok_tile * BT;

    const int g_begin = kt_begin / kKtPerSf;
    const int num_sf_groups =
        (kt_count > 0) ? (((kt_begin + kt_count - 1) / kKtPerSf) - g_begin + 1) : 0;
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && kt_count > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 1048576LL);
    const int sf_off = (TmaWScales && use_k_phase && num_sf_groups > 1 && (kt_count % kKtPerSf) == 0)
                           ? ((row_tile * 3) % num_sf_groups)
                           : 0;
    const int k_phase =
        TmaWScales ? (sf_off * kKtPerSf) : (use_k_phase ? ((row_tile * 7) % kt_count) : 0);
    auto rot_kt = [&](int kt) -> int {
        int ok = kt + k_phase;
        if (ok >= kt_count) { ok -= kt_count; }
        return kt_begin + ok;
    };
    auto rot_sf = [&](int s) -> int {
        int os = s + sf_off;
        if (os >= num_sf_groups) { os -= num_sf_groups; }
        return g_begin + os;
    };

    if (raw_tid < kProdThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        if (raw_tid == 0 && kt_count > 0) {
            auto issue_w_tma = [&](int sw_slot, int kt_global) {
                common::cta_mbarrier_arrive_expect_tx(full_w + sw_slot, BR * BK);
                common::tma_load_3d(w_smem + sw_slot * BR * BK, &maps.weight_fp8, kt_global * BK,
                                    row_begin, g, full_w + sw_slot);
            };
            auto issue_x_tma = [&](int sx_slot, int kt_global) {
                common::cta_mbarrier_arrive_expect_tx(full_x + sx_slot, BT * BK * 2);
                common::tma_load_4d(x_smem + sx_slot * BT * BK, &maps.x_bf16, 0, kt_global, g,
                                    token_begin, full_x + sx_slot);
            };
            auto issue_ws_tma = [&](int sf_slot, int tma_group) {
                if constexpr (TmaWScales) {
                    common::cta_mbarrier_arrive_expect_tx(sf_full + sf_slot, BR * 16);
                    common::tma_load_3d(weight_scales + sf_slot * BR * 16, &maps.weight_scales,
                                        tma_group * 16, row_begin, g, sf_full + sf_slot);
                }
            };
            if constexpr (TmaWScales) {
                for (int s = 0; s < kSC && s < num_sf_groups; ++s) { issue_ws_tma(s, rot_sf(s)); }
            }
            // Give X a 1-stage head start when StagesX > StagesW so X runs full 3 stages ahead!
            constexpr int kXLead = (StagesX > StagesW) ? (StagesX - StagesW) : 0;
            int sx_s             = 0;
            unsigned sx_p        = 0U;
            for (int l = 0; l < kXLead && l < kt_count; ++l) {
                issue_x_tma(sx_s, rot_kt(l));
                if (++sx_s == StagesX) {
                    sx_s = 0;
                    sx_p ^= 1U;
                }
            }
            int next_sf   = kSC;
            int sw_s      = 0;
            unsigned sw_p = 0U;
#pragma unroll 1
            for (int kt = 0; kt < kt_count; ++kt) {
                if constexpr (TmaWScales) {
                    const int lin_kt = kt_begin + kt;
                    const int sf_idx = (lin_kt / kKtPerSf) - g_begin;
                    if (sf_idx + 1 == next_sf && (lin_kt & (kKtPerSf - 1)) == 4 &&
                        next_sf < num_sf_groups) {
                        const int sf_slot = next_sf & 1;
                        common::cta_mbarrier_wait(sf_empty + sf_slot, ((next_sf - kSC) >> 1) & 1U);
                        issue_ws_tma(sf_slot, rot_sf(next_sf));
                        ++next_sf;
                    }
                }
                common::cta_mbarrier_wait(empty_w + sw_s, 1U ^ sw_p);
                issue_w_tma(sw_s, rot_kt(kt));
                if (++sw_s == StagesW) {
                    sw_s = 0;
                    sw_p ^= 1U;
                }
                const int x_kt = kt + kXLead;
                if (x_kt < kt_count) {
                    common::cta_mbarrier_wait(empty_x + sx_s, 1U ^ sx_p);
                    issue_x_tma(sx_s, rot_kt(x_kt));
                    if (++sx_s == StagesX) {
                        sx_s = 0;
                        sx_p ^= 1U;
                    }
                }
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
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const int ks_dim = k_g >> 5;
    const std::uint8_t* ws_g =
        (IsMxfp8 && !TmaWScales)
            ? (static_cast<const std::uint8_t*>(w_scales_raw) +
               static_cast<std::int64_t>(g) * n_g * ks_dim)
            : nullptr;

    auto release_bar = [&](std::uint64_t* bar) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(bar); }
    };

    float accum[kMmaRows][kMmaTokens][4]{};
    unsigned af[2][4];
    unsigned bf[2][kMmaTokens][2];
    unsigned sx[2][kMmaTokens];
    unsigned sw[kMmaRows]{};

    auto load_a_ws = [&](const unsigned char* ws, int buf, int step, int mi) {
        const int row = wr * WR + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int col = step * 32 + (lane >> 4) * 16;
        common::ldmatrix_x4(af[buf][0], af[buf][1], af[buf][2], af[buf][3],
                            common::smem_addr(ws + fused_w_swizzle_byte<BK>(row, col)));
    };

    if (kt_count > 0) {
        common::cta_mbarrier_wait(full_x + 0, 0);
        quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(x_smem, wt * WT + gid, 0, lid, bf[0],
                                                             sx[0]);
        if constexpr (kMmaTokens == 4) {
            quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(x_smem, wt * WT + gid, 0, lid,
                                                                 bf[0], sx[0]);
        }
        common::cta_mbarrier_wait(full_w + 0, 0);
        load_a_ws(w_smem, 0, 0, 0);
    }

    int slot_w  = 0;
    int phase_w = 0;
    int slot_x  = 0;
    int phase_x = 0;
#pragma unroll 1
    for (int kt = 0; kt < kt_count; ++kt) {
        const int lin_kt    = kt_begin + kt;
        const int kt_global = rot_kt(kt);
        const bool has_next = (kt + 1 < kt_count);
        const int nslot_x   = (slot_x + 1 == StagesX) ? 0 : (slot_x + 1);
        const int nphase_x  = phase_x ^ (nslot_x == 0 ? 1 : 0);
        const int nslot_w   = (slot_w + 1 == StagesW) ? 0 : (slot_w + 1);
        const int nphase_w  = phase_w ^ (nslot_w == 0 ? 1 : 0);

        if constexpr (TmaWScales) {
            const int sf_idx  = (lin_kt / kKtPerSf) - g_begin;
            const int sf_slot = sf_idx & 1;
            const int sub_kt  = lin_kt & (kKtPerSf - 1);
            if (kt == 0 || sub_kt == 0) {
                common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
            }
            if (kt == 0 || (lin_kt & 1) == 0) {
                const int sf_byte_off = (sub_kt & ~1) * 2;
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) {
                    const int lr = wr * WR + mi * 16 + gid + (lid == 1 ? 8 : 0);
                    sw[mi]       = common::load_vec<unsigned>(weight_scales + sf_slot * BR * 16 +
                                                              lr * 16 + sf_byte_off);
                    if (kt == 0 && (lin_kt & 1) == 1) { sw[mi] >>= 16; }
                }
                if (sub_kt >= kKtPerSf - 2) { release_bar(sf_empty + sf_slot); }
            }
        } else if constexpr (IsMxfp8) {
            const std::uint8_t* ws_k = ws_g + static_cast<std::int64_t>(kt_global) * 2;
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) {
                const int r = row_begin + wr * WR + mi * 16 + gid + (lid == 1 ? 8 : 0);
                sw[mi]      = (Full || r < n_g)
                                  ? static_cast<unsigned>(common::load_ldg<std::uint16_t>(
                                        ws_k + static_cast<std::int64_t>(r) * ks_dim))
                                  : 0U;
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < kMmaRows; ++mi) { sw[mi] = 0x7F7F7F7Fu; }
        }

        const unsigned char* ws      = w_smem + slot_w * BR * BK;
        const __nv_bfloat16* xs_bf16 = x_smem + slot_x * BT * BK;

        auto emit_s0 = [&]<int Mi>() {
            constexpr int cur_a = Mi & 1;
            if constexpr (Mi + 1 < kMmaRows) {
                load_a_ws(ws, cur_a ^ 1, 0, Mi + 1);
            } else {
                load_a_ws(ws, 0, 1, 0);
            }
            if constexpr (kMmaTokens == 2) {
                if constexpr (Mi == 0) {
                    quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(xs_bf16, wt * WT + gid, 1,
                                                                         lid, bf[1], sx[1]);
                    release_bar(empty_x + slot_x);
                }
            } else {
                if constexpr (Mi == 0) {
                    quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(xs_bf16, wt * WT + gid, 1,
                                                                         lid, bf[1], sx[1]);
                } else if constexpr (Mi == (kMmaRows / 2)) {
                    quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(xs_bf16, wt * WT + gid, 1,
                                                                         lid, bf[1], sx[1]);
                    release_bar(empty_x + slot_x);
                }
            }
            const unsigned sa = sw[Mi];
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                auto& a = accum[Mi][ni];
                mma_fp8_e4m3_scaled_ab(a[0], a[1], a[2], a[3], af[cur_a][0], af[cur_a][1],
                                       af[cur_a][2], af[cur_a][3], bf[0][ni][0], bf[0][ni][1], sa,
                                       0, sx[0][ni], 0);
            }
        };
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (emit_s0.template operator()<static_cast<int>(Is)>(), ...);
        }(std::make_index_sequence<kMmaRows>{});

        const __nv_bfloat16* xs_next = x_smem + nslot_x * BT * BK;
        if (has_next) { common::cta_mbarrier_wait(full_x + nslot_x, nphase_x); }

        auto emit_s1 = [&]<int Mi>() {
            constexpr int cur_a = Mi & 1;
            if constexpr (Mi + 1 < kMmaRows) { load_a_ws(ws, cur_a ^ 1, 1, Mi + 1); }
            if constexpr (Mi == kMmaRows - 2) { release_bar(empty_w + slot_w); }
            if constexpr (kMmaTokens == 2) {
                if constexpr (Mi == 0) {
                    if (has_next) {
                        quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                            xs_next, wt * WT + gid, 0, lid, bf[0], sx[0]);
                    }
                }
            } else {
                if constexpr (Mi == 0) {
                    if (has_next) {
                        quant_bf16_smem_to_mma_b_batch<BK, 2, 0, kMmaTokens>(
                            xs_next, wt * WT + gid, 0, lid, bf[0], sx[0]);
                    }
                } else if constexpr (Mi == (kMmaRows / 2)) {
                    if (has_next) {
                        quant_bf16_smem_to_mma_b_batch<BK, 2, 2, kMmaTokens>(
                            xs_next, wt * WT + gid, 0, lid, bf[0], sx[0]);
                    }
                }
            }
            const unsigned sa = sw[Mi];
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                auto& a = accum[Mi][ni];
                mma_fp8_e4m3_scaled_ab(a[0], a[1], a[2], a[3], af[cur_a][0], af[cur_a][1],
                                       af[cur_a][2], af[cur_a][3], bf[1][ni][0], bf[1][ni][1], sa,
                                       1, sx[1][ni], 0);
            }
        };
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (emit_s1.template operator()<static_cast<int>(Is)>(), ...);
        }(std::make_index_sequence<kMmaRows>{});

        if constexpr (TmaWScales) {
            if ((lin_kt & 1) == 0) {
#pragma unroll
                for (int mi = 0; mi < kMmaRows; ++mi) { sw[mi] >>= 16; }
            }
        }
        if (has_next) {
            common::cta_mbarrier_wait(full_w + nslot_w, nphase_w);
            load_a_ws(w_smem + nslot_w * BR * BK, 0, 0, 0);
        }
        slot_w  = nslot_w;
        phase_w = nphase_w;
        slot_x  = nslot_x;
        phase_x = nphase_x;
    }

    if constexpr (!IsMxfp8) {
        const auto* w_row_scales =
            static_cast<const __nv_bfloat16*>(w_scales_raw) + static_cast<std::int64_t>(g) * n_g;
#pragma unroll
        for (int mi = 0; mi < kMmaRows; ++mi) {
            const int r0   = row_begin + wr * WR + mi * 16 + gid;
            const float s0 = (Full || r0 < n_g) ? __bfloat162float(__ldg(w_row_scales + r0)) : 0.0F;
            const float s8 =
                (Full || r0 + 8 < n_g) ? __bfloat162float(__ldg(w_row_scales + r0 + 8)) : 0.0F;
#pragma unroll
            for (int ni = 0; ni < kMmaTokens; ++ni) {
                accum[mi][ni][0] *= s0;
                accum[mi][ni][1] *= s0;
                accum[mi][ni][2] *= s8;
                accum[mi][ni][3] *= s8;
            }
        }
    }

    if constexpr (SplitMode == 1 || SplitMode == 2) {
        if (SplitMode == 1 || partial_slot >= 0) {
            mxfp8_finish_tile<BR, BT, WR, WT, kProdThreads, 384, SplitMode, Full>(
                storage, accum, out, split_partials, g, row_begin, token_begin, groups, n_g, tokens,
                wr, wt, lane, split_idx, partial_slot, tid);
            return;
        }
    }
    const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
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

template <int BR, int BT, int WR, int WT, int StagesW, int StagesX, int MinBlocks, bool IsMxfp8,
          bool TmaWScales>
void launch_fused_bf16_fp8_tma_regquant_ws(const __nv_bfloat16* x_bf16,
                                           const std::uint8_t* w_codes, const void* w_scales,
                                           const GroupedLaunchCommon& c,
                                           const GroupedSplitPlan& plan, int group_rows) {
    const int row_tiles   = common::div_up(c.n_g, BR);
    const int tok_tiles   = common::div_up(c.tokens, BT);
    const int total_tiles = c.groups * row_tiles * tok_tiles;
    const bool is_full    = ((c.tokens % BT) == 0) && ((c.n_g % BR) == 0) &&
                         (((c.groups * c.n_g) & 1) == 0);

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BR, BT);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    auto make_maps = [&]() -> GroupedFusedTmaDesc<TmaWScales> {
        if constexpr (TmaWScales) {
            return GroupedFusedScaledTmaMaps{
                make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 64, false),
                make_grouped_bf16_x_tma_map(x_bf16, c.groups, c.tokens, c.k_g, BT, 64, true),
                make_grouped_mxfp8_ws_tma_map(static_cast<const std::uint8_t*>(w_scales), c.groups,
                                              c.n_g, c.k_g, BR),
            };
        } else {
            return GroupedFusedTmaMaps{
                make_grouped_fp8_w_tma_map(w_codes, c.groups, c.n_g, c.k_g, BR, 64, false),
                make_grouped_bf16_x_tma_map(x_bf16, c.groups, c.tokens, c.k_g, BT, 64, true),
            };
        }
    };
    const auto maps = make_maps();

    auto launch = [&]<int Mode, bool Full>() {
        constexpr auto kernel = grouped_fused_bf16_fp8_tma_regquant_ws_kernel<
            BR, BT, WR, WT, StagesW, StagesX, MinBlocks, IsMxfp8, TmaWScales, Mode, Full>;
        constexpr int kSmem =
            GroupedFusedRegQuantStorage<BR, BT, 64, StagesW, StagesX, TmaWScales>::kSharedBytes;
        const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, 384, shared, c.stream>>>(maps, w_scales, c.out, partials, c.groups, c.n_g,
                                                c.k_g, c.tokens, group_rows, plan.full_tiles,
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

// ============================================================================
// 7. Routing Plans (Packet A8 K128 + TmaScales vs Tensor Fused RegQuant K128)
// ============================================================================

struct Mxfp8Route {
    enum Kind : std::uint8_t {
        Gemv,
        SlicedK,
        Tma64x64,
        Tma64x128,
        Tma128x64,
        Tma128x128Ldg,
        Tma128x128TmaS,
        Tma128x256K64,
        Tma256x64K64,
        Tma256x128K64,
    } kind  = Gemv;
    int br  = 64;
    int bt  = 64;
    int occ = 2;
    GroupedSplitPlan split{};
};

Mxfp8Route plan_mxfp8_a8_tma(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                             std::int32_t tokens, int sm_count) {
    const int k128       = k_g >> 7;
    const int total_rows = groups * n_g;
    auto pick            = [&](Mxfp8Route::Kind k, int br, int bt, int occ) -> Mxfp8Route {
        const int tiles = groups * common::div_up(n_g, br) * common::div_up(tokens, bt);
        const auto sp   = plan_grouped_split(tiles, k128, sm_count, occ, 2, 8, true, br * bt);
        return {k, br, bt, occ, sp};
    };
    if (tokens <= 64) { return pick(Mxfp8Route::Tma64x64, 64, 64, 2); }
    if (tokens <= 96) {
        return (total_rows > 1024 && n_g >= 256) ? pick(Mxfp8Route::Tma128x64, 128, 64, 2)
                                                 : pick(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    if (tokens <= 192) {
        return (tokens == 128 && total_rows > 1024) ? pick(Mxfp8Route::Tma64x128, 64, 128, 2)
                                                    : pick(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    if (tokens <= 384) {
        const int tiles_128 = groups * common::div_up(n_g, 128) * common::div_up(tokens, 128);
        if (tiles_128 >= (sm_count * 2) / 3) { return pick(Mxfp8Route::Tma128x128Ldg, 128, 128, 1); }
        return pick(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    // T = 512..1024: 128x128_K128_S2 384t WS + 3D TMA scales (72 KiB, 0% LDG scale stalls!) when
    // K_g % 512 == 0, else 128x128_K128_S3 bridge_ws.
    if (tokens <= 1024) {
        const int tiles_128 = groups * common::div_up(n_g, 128) * common::div_up(tokens, 128);
        if (tiles_128 >= (sm_count * 2) / 3) {
            return pick(Mxfp8Route::Tma128x128TmaS, 128, 128, 1);
        }
        return pick(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    // T >= 2048: 128x192_K128_S2 384t WS + 3D TMA Scales (90.1 KiB, BK=128 + L2_128B,
    // 0% LDG long_scoreboard, 0% cp.async mio_throttle, 97.8% wave fill on 8x & 4x!).
    if (n_g >= 128 && (k_g % 512) == 0) {
        const int tiles_128x192 = groups * common::div_up(n_g, 128) * common::div_up(tokens, 192);
        if (tiles_128x192 >= sm_count) { return pick(Mxfp8Route::Tma128x256K64, 128, 192, 1); }
    }
    return pick(Mxfp8Route::Tma128x128TmaS, 128, 128, 1);
}

Mxfp8Route plan_fused_regquant_tma(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                                   std::int32_t tokens, int sm_count) {
    const int k128       = k_g >> 7;
    const int k64        = k_g >> 6;
    const int total_rows = groups * n_g;
    auto pick128         = [&](Mxfp8Route::Kind k, int br, int bt, int occ) -> Mxfp8Route {
        const int tiles = groups * common::div_up(n_g, br) * common::div_up(tokens, bt);
        const auto sp   = plan_grouped_split(tiles, k128, sm_count, occ, 2, 8, true, br * bt);
        return {k, br, bt, occ, sp};
    };
    auto pick64 = [&](Mxfp8Route::Kind k, int br, int bt, int occ) -> Mxfp8Route {
        const int tiles = groups * common::div_up(n_g, br) * common::div_up(tokens, bt);
        const auto sp   = plan_grouped_split(tiles, k64, sm_count, occ, 4, 8, true, br * bt);
        return {k, br, bt, occ, sp};
    };
    if (tokens <= 64) { return pick128(Mxfp8Route::Tma64x64, 64, 64, 2); }
    if (tokens <= 96) {
        return (total_rows > 1024 && n_g >= 256) ? pick128(Mxfp8Route::Tma128x64, 128, 64, 1)
                                                 : pick128(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    if (tokens <= 192) {
        return (tokens == 128 && total_rows > 1024) ? pick128(Mxfp8Route::Tma64x128, 64, 128, 1)
                                                    : pick128(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    if (tokens <= 512) {
        const int tiles_128 = groups * common::div_up(n_g, 128) * common::div_up(tokens, 128);
        if (tiles_128 >= (sm_count * 2) / 3) { return pick128(Mxfp8Route::Tma128x128Ldg, 128, 128, 1); }
        return pick128(Mxfp8Route::Tma64x64, 64, 64, 2);
    }
    // T >= 1024: 256x64_K64 WS wins on 2x512x2048 T>=2048 (-11%) & 1x T=1024 (-6.6%);
    // 256x128_K64 WS is optimal for 8x, 4x, 2x T=1024, and 1x T>=2048 (minimal X quant work!).
    if (n_g >= 256) {
        const int tiles_256x128 = groups * common::div_up(n_g, 256) * common::div_up(tokens, 128);
        if (total_rows <= 1024 && (tokens <= 1024 || k_g <= 2048)) {
            if (tokens == 1024 && k_g <= 2048) {
                return pick64(Mxfp8Route::Tma256x128K64, 256, 128, 1);
            }
            return pick64(Mxfp8Route::Tma256x64K64, 256, 64, 1);
        }
        if (tiles_256x128 >= (sm_count * 2) / 3) {
            return pick64(Mxfp8Route::Tma256x128K64, 256, 128, 1);
        }
    }
    return pick128(Mxfp8Route::Tma128x128Ldg, 128, 128, 1);
}

Mxfp8Route plan_mxfp8_route(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                            std::int32_t tokens, ActivationPolicy policy, int sm_count,
                            bool for_a8_pkt, bool ptrs_aligned = true) {
    if (tokens <= 2) { return {Mxfp8Route::Gemv, 1, 1, 2, {}}; }
    if (policy == ActivationPolicy::A16Only) {
        return ((k_g % 128) == 0 && ptrs_aligned) ? Mxfp8Route{Mxfp8Route::SlicedK, 16, 16, 2, {}}
                                                  : Mxfp8Route{Mxfp8Route::Gemv, 1, 1, 2, {}};
    }
    const int sliced_max_t = (!for_a8_pkt && groups * n_g <= 1024) ? 16 : 32;
    if (tokens <= sliced_max_t || !ptrs_aligned || (k_g % 128) != 0) {
        return ((k_g % 128) == 0 && ptrs_aligned) ? Mxfp8Route{Mxfp8Route::SlicedK, 16, 16, 2, {}}
                                                  : Mxfp8Route{Mxfp8Route::Gemv, 1, 1, 2, {}};
    }
    return for_a8_pkt ? plan_mxfp8_a8_tma(groups, n_g, k_g, tokens, sm_count)
                      : plan_fused_regquant_tma(groups, n_g, k_g, tokens, sm_count);
}

} // namespace

std::size_t grouped_fused_bf16_fp8_workspace_bytes(std::int32_t groups, std::int32_t n_g,
                                                   std::int32_t k_g, std::int32_t min_tokens,
                                                   std::int32_t max_tokens, int sm_count) {
    std::size_t max_bytes  = 0ULL;
    const int sliced_max_t = (groups * n_g <= 1024) ? 16 : 32;
    auto consider          = [&](std::int32_t t) {
        if (t < min_tokens || t > max_tokens || t <= sliced_max_t || (k_g % 128) != 0) { return; }
        const auto r = plan_fused_regquant_tma(groups, n_g, k_g, t, sm_count);
        max_bytes    = std::max(
            max_bytes, grouped_splitk_partial_bytes(r.split, groups, n_g, t, r.br, r.bt));
        max_bytes =
            std::max(max_bytes, grouped_tail_max_partial_bytes(sm_count, r.occ, r.br, r.bt));
    };
    consider(min_tokens);
    consider(max_tokens);
    for (const int t : {17, 24, 32, 33, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096}) {
        consider(t);
    }
    return max_bytes;
}

// Shared fused 4D-TMA-X + 3D-TMA-W in-register quantize launcher (MXFP8 & FP8_ROW Tensor).
void launch_grouped_fused_bf16_fp8_tma(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                                       const void* w_scales, bool is_mxfp8,
                                       const GroupedLaunchCommon& c) {
    const auto route = plan_fused_regquant_tma(c.groups, c.n_g, c.k_g, c.tokens, c.sm_count);
    const bool can_tma_ws = is_mxfp8 && ((c.k_g % 512) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(w_scales) & 15U) == 0U);
    auto dispatch = [&]<bool IsMx>() {
        switch (route.kind) {
        case Mxfp8Route::Tma64x64:
            launch_fused_bf16_fp8_tma_regquant<64, 64, 128, 32, 16, 2, 2, 2, IsMx, false>(
                x, w_codes, w_scales, c, route.split, 16);
            return;
        case Mxfp8Route::Tma128x64:
            launch_fused_bf16_fp8_tma_regquant<128, 64, 128, 64, 16, 2, 2, 1, IsMx, false>(
                x, w_codes, w_scales, c, route.split, 8);
            return;
        case Mxfp8Route::Tma64x128:
            launch_fused_bf16_fp8_tma_regquant<64, 128, 128, 32, 32, 2, 2, 1, IsMx, false>(
                x, w_codes, w_scales, c, route.split, 16);
            return;
        case Mxfp8Route::Tma256x64K64:
            if constexpr (IsMx) {
                if (can_tma_ws) {
                    launch_fused_bf16_fp8_tma_regquant_ws<256, 64, 128, 16, 3, 4, 1, true, true>(
                        x, w_codes, w_scales, c, route.split, 4);
                    return;
                }
            }
            launch_fused_bf16_fp8_tma_regquant_ws<256, 64, 128, 16, 3, 4, 1, IsMx, false>(
                x, w_codes, w_scales, c, route.split, 4);
            return;
        case Mxfp8Route::Tma256x128K64:
            if constexpr (IsMx) {
                if (can_tma_ws) {
                    // 384t WS Asymmetric StagesW=2 + StagesX=3 + SC=2 (88 KiB): 0 Warp-0 TMA skew!
                    launch_fused_bf16_fp8_tma_regquant_ws<256, 128, 128, 32, 2, 3, 1, true, true>(
                        x, w_codes, w_scales, c, route.split, 4);
                    return;
                }
            }
            launch_fused_bf16_fp8_tma_regquant_ws<256, 128, 128, 32, 3, 3, 1, IsMx, false>(
                x, w_codes, w_scales, c, route.split, 4);
            return;
        case Mxfp8Route::Tma128x128Ldg:
        default:
            launch_fused_bf16_fp8_tma_regquant<128, 128, 128, 64, 32, 2, 2, 1, IsMx, false>(
                x, w_codes, w_scales, c, route.split, 8);
            return;
        }
    };
    if (is_mxfp8) {
        dispatch.template operator()<true>();
    } else {
        dispatch.template operator()<false>();
    }
}

std::size_t grouped_mxfp8_workspace_bytes(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                                          ActivationPolicy policy, std::int32_t min_tokens,
                                          std::int32_t max_tokens, int sm_count) {
    std::size_t max_bytes = 0ULL;
    if (policy != ActivationPolicy::A16Only) {
        max_bytes = grouped_fused_bf16_fp8_workspace_bytes(groups, n_g, k_g, min_tokens, max_tokens,
                                                           sm_count);
    }
    auto consider = [&](std::int32_t t) {
        if (t < min_tokens || t > max_tokens) { return; }
        const auto r = plan_mxfp8_route(groups, n_g, k_g, t, policy, sm_count, true);
        max_bytes    = std::max(
            max_bytes, grouped_splitk_partial_bytes(r.split, groups, n_g, t, r.br, r.bt));
        if (r.kind >= Mxfp8Route::Tma64x64) {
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

void launch_grouped_mxfp8_bf16(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                               const std::uint8_t* w_scales, ActivationPolicy policy,
                               const GroupedLaunchCommon& c) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(w_codes) & 15U) == 0U);
    const auto route =
        plan_mxfp8_route(c.groups, c.n_g, c.k_g, c.tokens, policy, c.sm_count, false, aligned);
    if (route.kind == Mxfp8Route::Gemv) {
        const int total_rows = c.groups * c.n_g;
        const bool use_kw1   = (total_rows >= 512) && (total_rows <= 2048);
        const bool use_r4    = (total_rows >= c.sm_count * 32) && (c.k_g >= 2048);
        if (use_kw1) {
            if (total_rows <= 1024) {
                if (c.tokens == 1) {
                    launch_mxfp8_a16_gemv<2, 1, 1, Cache::cg>(x, w_codes, w_scales, c);
                } else if (c.tokens == 2) {
                    launch_mxfp8_a16_gemv<2, 1, 2, Cache::cg>(x, w_codes, w_scales, c);
                } else if (c.tokens <= 4) {
                    launch_mxfp8_a16_gemv<2, 1, 4, Cache::cg>(x, w_codes, w_scales, c);
                } else {
                    launch_mxfp8_a16_gemv<2, 1, 6, Cache::cg>(x, w_codes, w_scales, c);
                }
                return;
            }
            if (c.tokens == 1) {
                launch_mxfp8_a16_gemv<4, 1, 1, Cache::cg>(x, w_codes, w_scales, c);
            } else if (c.tokens == 2) {
                launch_mxfp8_a16_gemv<4, 1, 2, Cache::cg>(x, w_codes, w_scales, c);
            } else if (c.tokens <= 4) {
                launch_mxfp8_a16_gemv<4, 1, 4, Cache::cg>(x, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a16_gemv<4, 1, 6, Cache::cg>(x, w_codes, w_scales, c);
            }
            return;
        }
        if (c.tokens == 1) {
            if (use_r4) {
                launch_mxfp8_a16_gemv<4, 4, 1, Cache::cg>(x, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a16_gemv<1, 8, 1, Cache::cg>(x, w_codes, w_scales, c);
            }
        } else if (c.tokens == 2) {
            if (use_r4) {
                launch_mxfp8_a16_gemv<4, 4, 2, Cache::cg>(x, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a16_gemv<1, 8, 2, Cache::cg>(x, w_codes, w_scales, c);
            }
        } else if (c.tokens <= 4) {
            launch_mxfp8_a16_gemv<2, 4, 4, Cache::cg>(x, w_codes, w_scales, c);
        } else {
            launch_mxfp8_a16_gemv<2, 4, 6, Cache::cg>(x, w_codes, w_scales, c);
        }
        return;
    }
    if (route.kind == Mxfp8Route::SlicedK) {
        const int total_rows = c.groups * c.n_g;
        if (c.tokens <= 8) {
            launch_mxfp8_a16_sliced_k<16, 8, 4, 128, 2, 2>(x, w_codes, w_scales, c);
        } else if (c.tokens <= 16) {
            launch_mxfp8_a16_sliced_k<16, 16, 4, 128, 2, 2>(x, w_codes, w_scales, c);
        } else {
            if (total_rows >= 4096) {
                launch_mxfp8_a16_sliced_k<32, 32, 4, 128, 2, 1>(x, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a16_sliced_k<16, 32, 4, 128, 2, 1>(x, w_codes, w_scales, c);
            }
        }
        return;
    }
    launch_grouped_fused_bf16_fp8_tma(x, w_codes, w_scales, true, c);
}

void launch_grouped_mxfp8_a8(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                             const std::uint8_t* w_codes, const std::uint8_t* w_scales,
                             const GroupedLaunchCommon& c) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x_codes) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(w_codes) & 15U) == 0U);
    const auto route = plan_mxfp8_route(c.groups, c.n_g, c.k_g, c.tokens, ActivationPolicy::AllowA8,
                                        c.sm_count, true, aligned);
    switch (route.kind) {
    case Mxfp8Route::Gemv: {
        const int total_rows = c.groups * c.n_g;
        const bool use_kw1   = (total_rows >= 512) && (total_rows <= 2048);
        const bool use_r4    = (total_rows >= c.sm_count * 32) && (c.k_g >= 2048);
        if (use_kw1) {
            if (total_rows <= 1024) {
                if (c.tokens == 1) {
                    launch_mxfp8_a8_gemv<2, 1, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                             c);
                } else if (c.tokens == 2) {
                    launch_mxfp8_a8_gemv<2, 1, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                             c);
                } else if (c.tokens <= 4) {
                    launch_mxfp8_a8_gemv<2, 1, 4, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                             c);
                } else {
                    launch_mxfp8_a8_gemv<2, 1, 6, Cache::cg>(x_codes, x_scales, w_codes, w_scales,
                                                             c);
                }
                return;
            }
            if (c.tokens == 1) {
                launch_mxfp8_a8_gemv<4, 1, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else if (c.tokens == 2) {
                launch_mxfp8_a8_gemv<4, 1, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else if (c.tokens <= 4) {
                launch_mxfp8_a8_gemv<4, 1, 4, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a8_gemv<4, 1, 6, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            }
            return;
        }
        if (c.tokens == 1) {
            if (use_r4) {
                launch_mxfp8_a8_gemv<4, 4, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a8_gemv<1, 8, 1, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            }
        } else if (c.tokens == 2) {
            if (use_r4) {
                launch_mxfp8_a8_gemv<4, 4, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            } else {
                launch_mxfp8_a8_gemv<1, 8, 2, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
            }
        } else if (c.tokens <= 4) {
            launch_mxfp8_a8_gemv<2, 4, 4, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
        } else {
            launch_mxfp8_a8_gemv<2, 4, 6, Cache::cg>(x_codes, x_scales, w_codes, w_scales, c);
        }
        return;
    }
    case Mxfp8Route::SlicedK: {
        const int total_rows = c.groups * c.n_g;
        if (c.tokens <= 8) {
            launch_mxfp8_a8_sliced_k<16, 8, 4, 128, 2, 2>(x_codes, x_scales, w_codes, w_scales, c);
        } else if (c.tokens <= 16) {
            launch_mxfp8_a8_sliced_k<16, 16, 4, 128, 2, 2>(x_codes, x_scales, w_codes, w_scales, c);
        } else {
            if (total_rows > 4096) {
                launch_mxfp8_a8_sliced_k<32, 32, 4, 128, 2, 1>(x_codes, x_scales, w_codes, w_scales,
                                                               c);
            } else {
                launch_mxfp8_a8_sliced_k<16, 32, 4, 128, 2, 1>(x_codes, x_scales, w_codes, w_scales,
                                                               c);
            }
        }
        return;
    }
    case Mxfp8Route::Tma64x64:
        launch_mxfp8_a8_tma_k128<64, 64, 32, 16, 3, 2, true, false>(x_codes, x_scales, w_codes,
                                                                    w_scales, c, route.split, 16);
        return;
    case Mxfp8Route::Tma64x128:
        launch_mxfp8_a8_tma_k128<64, 128, 32, 32, 2, 2, true, false>(x_codes, x_scales, w_codes,
                                                                     w_scales, c, route.split, 16);
        return;
    case Mxfp8Route::Tma128x64:
        launch_mxfp8_a8_tma_k128<128, 64, 32, 32, 2, 2, true, false>(x_codes, x_scales, w_codes,
                                                                     w_scales, c, route.split, 8);
        return;
    case Mxfp8Route::Tma128x128Ldg:
        launch_mxfp8_a8_tma_k128<128, 128, 64, 32, 3, 1, false, false>(
            x_codes, x_scales, w_codes, w_scales, c, route.split, 8);
        return;
    case Mxfp8Route::Tma128x128TmaS: {
        const bool can_tma_scales = ((c.k_g % 512) == 0) &&
                                    ((reinterpret_cast<std::uintptr_t>(x_scales) & 15U) == 0U) &&
                                    ((reinterpret_cast<std::uintptr_t>(w_scales) & 15U) == 0U);
        if (can_tma_scales && c.tokens >= 1024) {
            launch_mxfp8_a8_tma_k128_tmas_ws<128, 128, 64, 32, 2, 1>(x_codes, x_scales, w_codes,
                                                                     w_scales, c, route.split, 8);
        } else {
            launch_mxfp8_a8_tma_k128_bridge_ws<128, 128, 64, 32, 3, 1>(x_codes, x_scales, w_codes,
                                                                       w_scales, c, route.split, 8);
        }
        return;
    }
    case Mxfp8Route::Tma128x256K64:
    case Mxfp8Route::Tma256x64K64:
    case Mxfp8Route::Tma256x128K64: {
        const bool can_tma_scales = ((c.k_g % 512) == 0) &&
                                    ((reinterpret_cast<std::uintptr_t>(x_scales) & 15U) == 0U) &&
                                    ((reinterpret_cast<std::uintptr_t>(w_scales) & 15U) == 0U);
        if (can_tma_scales) {
            launch_mxfp8_a8_tma_k128_tmas_ws<128, 192, 64, 48, 2, 1>(x_codes, x_scales, w_codes,
                                                                     w_scales, c, route.split, 8);
        } else {
            launch_mxfp8_a8_tma_k128_bridge_ws<128, 128, 64, 32, 3, 1>(x_codes, x_scales, w_codes,
                                                                       w_scales, c, route.split, 8);
        }
        return;
    }
    }
}

} // namespace ninfer::ops::sm12x::grouped
