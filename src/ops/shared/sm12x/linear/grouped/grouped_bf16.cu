#include "shared/sm12x/linear/grouped/grouped_common.cuh"

#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::grouped {
namespace {

// ============================================================================
// 1. BF16 Decode GEMV / SIMT (T = 1..8, arbitrary N_g, K_g, T)
// ============================================================================

template <Cache Policy>
__device__ __forceinline__ uint4 load_u4(const void* p) {
    if constexpr (Policy == Cache::ca) {
        return common::load_vec<uint4>(p);
    } else {
        return __ldcg(reinterpret_cast<const uint4*>(p));
    }
}

template <int Chains>
__device__ __forceinline__ void mac_bf16x8(uint4 wv, uint4 xv, float (&acc)[Chains]) {
    constexpr int kMask  = Chains - 1;
    const unsigned ww[4] = {wv.x, wv.y, wv.z, wv.w};
    const unsigned xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf          = common::bf16x2_bits_to_float2(ww[i]);
        const float2 xf          = common::bf16x2_bits_to_float2(xw[i]);
        acc[(2 * i) & kMask]     = fmaf(wf.x, xf.x, acc[(2 * i) & kMask]);
        acc[(2 * i + 1) & kMask] = fmaf(wf.y, xf.y, acc[(2 * i + 1) & kMask]);
    }
}

template <int RowsPerCta, int KWarps, int ActiveTokens, int Chains, Cache WCache, bool FullK,
          bool FullTokens>
__global__ __launch_bounds__(RowsPerCta* KWarps * 32, 2) void grouped_bf16_gemv_simt_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int groups, int n_g, int k_g, int tokens) {
    static_assert(ActiveTokens >= 1 && ActiveTokens <= 8);
    constexpr int kWarpKStep = 32 * 8;
    constexpr int kCtaKStep  = KWarps * kWarpKStep;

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

    float acc[ActiveTokens][Chains];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) {
#pragma unroll
        for (int c = 0; c < Chains; ++c) { acc[t][c] = 0.0F; }
    }

    const int full_iters        = k_g / kCtaKStep;
    const int k_phase           = (full_iters > 1)
                                      ? ((static_cast<int>(blockIdx.x) * 4 + g * 3) % full_iters)
                                      : 0;
    const int base_col          = k_warp * kWarpKStep + lane * 8;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;
    const __nv_bfloat16* x_base =
        x + (static_cast<std::int64_t>(tok_base) * groups + g) * k_g;

    if (row < n_g) {
        const __nv_bfloat16* w_row =
            w + (static_cast<std::int64_t>(g) * n_g + row) * k_g;
#pragma unroll 2
        for (int it = 0; it < full_iters; ++it) {
            int oit        = it + k_phase;
            if (oit >= full_iters) { oit -= full_iters; }
            const int col  = oit * kCtaKStep + base_col;
            const uint4 wv = load_u4<WCache>(w_row + col);
            if constexpr (ActiveTokens == 1) {
                const uint4 xv = load_u4<Cache::ca>(x_base + col);
                mac_bf16x8<Chains>(wv, xv, acc[0]);
            } else if constexpr (ActiveTokens <= 4) {
                uint4 xv[ActiveTokens];
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        xv[t] = load_u4<Cache::ca>(
                            x_base + static_cast<std::int64_t>(t) * x_stride + col);
                    }
                }
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) { mac_bf16x8<Chains>(wv, xv[t], acc[t]); }
                }
            } else {
#pragma unroll
                for (int tb = 0; tb < ActiveTokens; tb += 4) {
                    uint4 xv[4];
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        if (tb + dt < ActiveTokens && (FullTokens || tb + dt < active_t)) {
                            xv[dt] = load_u4<Cache::ca>(
                                x_base + static_cast<std::int64_t>(tb + dt) * x_stride + col);
                        }
                    }
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        if (tb + dt < ActiveTokens && (FullTokens || tb + dt < active_t)) {
                            mac_bf16x8<Chains>(wv, xv[dt], acc[tb + dt]);
                        }
                    }
                }
            }
        }

        if constexpr (!FullK) {
            const int rem_base = full_iters * kCtaKStep;
            const int tid_k    = k_warp * 32 + lane;
            const int vec_end  = ((k_g & 7) == 0) ? k_g : rem_base;
            for (int col = rem_base + tid_k * 8; col < vec_end; col += KWarps * 32 * 8) {
                const uint4 wv = load_u4<WCache>(w_row + col);
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const uint4 xv = load_u4<Cache::ca>(
                            x_base + static_cast<std::int64_t>(t) * x_stride + col);
                        mac_bf16x8<Chains>(wv, xv, acc[t]);
                    }
                }
            }
            for (int col = vec_end + tid_k; col < k_g; col += KWarps * 32) {
                const float wf = __bfloat162float(w_row[col]);
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        const float xf =
                            __bfloat162float(x_base[static_cast<std::int64_t>(t) * x_stride + col]);
                        acc[t][0] = fmaf(wf, xf, acc[t][0]);
                    }
                }
            }
        }
    }

    float warp_sum[ActiveTokens];
#pragma unroll
    for (int t = 0; t < ActiveTokens; ++t) {
        float s = acc[t][0];
#pragma unroll
        for (int c = 1; c < Chains; ++c) { s += acc[t][c]; }
        warp_sum[t] = common::warp_reduce_sum(s);
    }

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

template <int RowsPerCta, int KWarps, int ActiveTokens, int Chains, Cache WCache>
void launch_bf16_gemv_simt(const __nv_bfloat16* x, const __nv_bfloat16* w,
                           const GroupedLaunchCommon& c) {
    constexpr int kCtaKStep = KWarps * 32 * 8;
    const bool full_k       = (c.k_g % kCtaKStep) == 0;
    const bool full_t       = (c.tokens % ActiveTokens) == 0;
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, RowsPerCta)),
                    static_cast<unsigned>(common::div_up(c.tokens, ActiveTokens)),
                    static_cast<unsigned>(c.groups));
    const dim3 block(static_cast<unsigned>(RowsPerCta * KWarps * 32));
    auto go = [&]<bool FK, bool FT>() {
        grouped_bf16_gemv_simt_kernel<RowsPerCta, KWarps, ActiveTokens, Chains, WCache, FK, FT>
            <<<grid, block, 0, c.stream>>>(x, w, c.out, c.groups, c.n_g, c.k_g, c.tokens);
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
// 2. BF16 Sliced-K Tensor Core MMA (T = 9..64 & non-TMA fallback)
//    512B-1024B contiguous cp.async row bursts saturate GB10 LPDDR5X at ~90-95%!
// ============================================================================

__device__ __forceinline__ int bf16_xor64_col(int row, int col) {
    return (col & ~63) + ((((col & 63) >> 3) ^ (row & 7)) << 3) + (col & 7);
}

template <int BM, int BN, int WarpK, int KWarps, int Stages>
constexpr int grouped_bf16_sliced_smem_bytes() {
    constexpr int kPadM        = BM < 16 ? 16 : BM;
    constexpr int kBlockK      = WarpK * KWarps;
    constexpr int kStageBytes  = Stages * (kPadM + BN) * kBlockK * 2;
    constexpr int kReduceBytes = KWarps * kPadM * BN * 4;
    return kStageBytes > kReduceBytes ? kStageBytes : kReduceBytes;
}

template <int BM, int BN, int WarpK, int KWarps, int Stages, int MinBlocks, bool FullM, bool FullN,
          bool FullK>
__global__ __launch_bounds__(KWarps * 32, MinBlocks) void grouped_bf16_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int groups, int n_g, int k_g, int tokens) {
    constexpr int kPadM       = BM < 16 ? 16 : BM;
    constexpr int kBlockK     = WarpK * KWarps;
    constexpr int kMmaM       = kPadM / 16;
    constexpr int kMmaN       = BN / 8;
    constexpr int kThreads    = KWarps * 32;
    constexpr int kStageElems = (kPadM + BN) * kBlockK;

    const int row0     = static_cast<int>(blockIdx.x) * BM;
    const int tok0     = static_cast<int>(blockIdx.y) * BN;
    const int g        = static_cast<int>(blockIdx.z);
    const int k_groups = common::div_up(k_g, kBlockK);

    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* staging = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* partial = reinterpret_cast<float*>(smem_raw);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int warp_k0 = warp * WarpK;
    const int a_mat   = lane >> 3;
    const int a_rin   = lane & 7;
    const int a_roff  = a_rin + ((a_mat & 1) << 3);
    const int a_coff  = (a_mat >> 1) << 3;
    const int b_rin   = lane & 7;
    const int b_koff  = ((lane >> 3) & 1) << 3;

    const __nv_bfloat16* w_g    = w + static_cast<std::int64_t>(g) * n_g * k_g;
    const __nv_bfloat16* x_g    = x + static_cast<std::int64_t>(g) * k_g;
    const std::int64_t x_stride = static_cast<std::int64_t>(groups) * k_g;

    auto stage_group = [&](int stage, int grp) {
        const int k0 = grp * kBlockK;
        auto* as     = staging + stage * kStageElems;
        auto* bs     = as + kPadM * kBlockK;

        constexpr int kWVecs = BM * (kBlockK / 8);
        for (int item = tid; item < kWVecs; item += kThreads) {
            const int lr = item / (kBlockK / 8);
            const int k8 = (item - lr * (kBlockK / 8)) * 8;
            const int gr = row0 + lr;
            const int kk = k0 + k8;
            auto* dst    = as + lr * kBlockK + bf16_xor64_col(lr, k8);
            if constexpr (FullM && FullK) {
                common::cp_async<16, Cache::cg>(dst, w_g + static_cast<std::int64_t>(gr) * k_g + kk);
            } else {
                const bool ok_r = FullM || (gr < n_g);
                const int valid =
                    ok_r && (FullK || kk < k_g) ? (FullK ? 16 : min(8, k_g - kk) * 2) : 0;
                common::cp_async_zfill<16, Cache::cg>(
                    dst, w_g + static_cast<std::int64_t>(ok_r ? gr : 0) * k_g + (kk < k_g ? kk : 0),
                    valid);
            }
        }
        constexpr int kXVecs = BN * (kBlockK / 8);
        for (int item = tid; item < kXVecs; item += kThreads) {
            const int lt = item / (kBlockK / 8);
            const int k8 = (item - lt * (kBlockK / 8)) * 8;
            const int gt = tok0 + lt;
            const int kk = k0 + k8;
            auto* dst    = bs + lt * kBlockK + bf16_xor64_col(lt, k8);
            if constexpr (FullN && FullK) {
                common::cp_async<16, Cache::ca>(dst, x_g + static_cast<std::int64_t>(gt) * x_stride +
                                                         kk);
            } else {
                const bool ok_t = FullN || (gt < tokens);
                const int valid =
                    ok_t && (FullK || kk < k_g) ? (FullK ? 16 : min(8, k_g - kk) * 2) : 0;
                common::cp_async_zfill<16, Cache::ca>(
                    dst,
                    x_g + static_cast<std::int64_t>(ok_t ? gt : 0) * x_stride + (kk < k_g ? kk : 0),
                    valid);
            }
        }
    };

    float acc[kMmaM][kMmaN][4] = {};

    const int prefetch_n = min(Stages - 1, k_groups);
    for (int s = 0; s < prefetch_n; ++s) {
        stage_group(s, s);
        common::cp_commit();
    }

    for (int grp = 0; grp < k_groups; ++grp) {
        const int next_g = grp + Stages - 1;
        if (next_g < k_groups) {
            stage_group(next_g % Stages, next_g);
            common::cp_commit();
            common::cp_wait<Stages - 1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        const int stage = grp % Stages;
        const auto* as  = staging + stage * kStageElems;
        const auto* bs  = as + kPadM * kBlockK;

        constexpr int kKSteps = WarpK / 16;
        unsigned a_frag[2][kMmaM][4];
        unsigned b_frag[2][kMmaN][2];

        auto load_step = [&](int ks, int buf) {
            const int k_base = warp_k0 + ks * 16;
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int lr  = mi * 16 + a_roff;
                const int col = k_base + a_coff;
                common::ldmatrix_x4(a_frag[buf][mi][0], a_frag[buf][mi][1], a_frag[buf][mi][2],
                                    a_frag[buf][mi][3],
                                    common::smem_addr(as + lr * kBlockK + bf16_xor64_col(lr, col)));
            }
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int lt  = ni * 8 + b_rin;
                const int col = k_base + b_koff;
                common::ldmatrix_x2(b_frag[buf][ni][0], b_frag[buf][ni][1],
                                    common::smem_addr(bs + lt * kBlockK + bf16_xor64_col(lt, col)));
            }
        };

        load_step(0, 0);
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < kKSteps) { load_step(ks + 1, cur ^ 1); }
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2],
                                     a_frag[cur][mi][3], b_frag[cur][ni][0], b_frag[cur][ni][1]);
                }
            }
        }
        __syncthreads();
    }

    constexpr int kTileElems = kPadM * BN;
    auto* my_slot            = partial + warp * kTileElems;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int lr = mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int lt                         = ni * 8 + 2 * lid;
            my_slot[lt * kPadM + lr]             = acc[mi][ni][0];
            my_slot[(lt + 1) * kPadM + lr]       = acc[mi][ni][1];
            my_slot[lt * kPadM + (lr + 8)]       = acc[mi][ni][2];
            my_slot[(lt + 1) * kPadM + (lr + 8)] = acc[mi][ni][3];
        }
    }
    __syncthreads();

    __nv_bfloat16* out_g          = out + static_cast<std::int64_t>(g) * n_g;
    const std::int64_t out_stride = static_cast<std::int64_t>(groups) * n_g;
    constexpr int kOutElems       = BM * BN;
    for (int idx = tid; idx < kOutElems; idx += kThreads) {
        const int lt = idx / BM;
        const int lr = idx - lt * BM;
        const int gr = row0 + lr;
        const int gt = tok0 + lt;
        if ((FullM || gr < n_g) && (FullN || gt < tokens)) {
            const int pidx = lt * kPadM + lr;
            float sum      = partial[pidx];
#pragma unroll
            for (int kw = 1; kw < KWarps; ++kw) { sum += partial[kw * kTileElems + pidx]; }
            out_g[static_cast<std::int64_t>(gt) * out_stride + gr] = __float2bfloat16_rn(sum);
        }
    }
}

template <int BM, int BN, int WarpK, int KWarps, int Stages, int MinBlocks>
void launch_bf16_sliced_k(const __nv_bfloat16* x, const __nv_bfloat16* w,
                          const GroupedLaunchCommon& c) {
    constexpr int kBlockK = WarpK * KWarps;
    constexpr int kSmem   = grouped_bf16_sliced_smem_bytes<BM, BN, WarpK, KWarps, Stages>();
    const bool full_m     = (c.n_g % BM) == 0;
    const bool full_n     = (c.tokens % BN) == 0;
    const bool full_k     = (c.k_g % kBlockK) == 0;
    const dim3 grid(static_cast<unsigned>(common::div_up(c.n_g, BM)),
                    static_cast<unsigned>(common::div_up(c.tokens, BN)),
                    static_cast<unsigned>(c.groups));
    const dim3 block(static_cast<unsigned>(KWarps * 32));
    auto go = [&]<bool FM, bool FN, bool FK>() {
        constexpr auto kernel =
            grouped_bf16_sliced_k_kernel<BM, BN, WarpK, KWarps, Stages, MinBlocks, FM, FN, FK>;
        const int shared = common::prepare_shared<kSmem, kernel, true>(c.device_id);
        kernel<<<grid, block, shared, c.stream>>>(x, w, c.out, c.groups, c.n_g, c.k_g, c.tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full_m && full_n && full_k) {
        go.template operator()<true, true, true>();
    } else if (full_m && full_k) {
        go.template operator()<true, false, true>();
    } else {
        go.template operator()<false, false, false>();
    }
}

// ============================================================================
// 3. Shared BF16 4D TMA Helpers + Partial/Output Epilogue
// ============================================================================

struct alignas(128) GroupedBf16TmaMaps {
    CUtensorMap weight;
    CUtensorMap activation;
};

template <int BK>
__device__ __forceinline__ int bf16_tma128_col(int row, int col) {
    const int chunk = (row * BK + col) >> 6;
    return (col & ~63) + ((((col & 63) >> 3) ^ (chunk & 7)) << 3) + (col & 7);
}

template <int BM, int BN, int WM, int WN, int SplitMode, bool PredRows>
__device__ __forceinline__ void bf16_finish_tile(float (&acc)[WM / 16][WN / 8][4],
                                                 __nv_bfloat16* out, float* split_partials, int g,
                                                 int row0, int tok0, int groups, int n_g,
                                                 int tokens, int warp, int lane, int split_idx,
                                                 int partial_slot, int trigger_tid) {
    constexpr int kWarpsN = BN / WN;
    constexpr int kMmaM   = WM / 16;
    constexpr int kMmaN   = WN / 8;
    const int wm          = warp / kWarpsN;
    const int wn          = warp - wm * kWarpsN;
    const int gid         = lane >> 2;
    const int lid         = lane & 3;

    if constexpr (SplitMode == 1) {
        if (trigger_tid == 0) { pdl::trigger_dependents(); }
        const std::int64_t plane_elems = static_cast<std::int64_t>(tokens) * groups * n_g;
        const std::int64_t col_stride  = static_cast<std::int64_t>(groups) * n_g;
        float* plane_g =
            split_partials + static_cast<std::int64_t>(split_idx) * plane_elems +
            static_cast<std::int64_t>(g) * n_g;
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int r0 = row0 + wm * WM + mi * 16 + gid;
            const int r8 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int t0  = tok0 + wn * WN + ni * 8 + 2 * lid;
                const auto& a = acc[mi][ni];
                if (t0 < tokens) {
                    float* col0 = plane_g + static_cast<std::int64_t>(t0) * col_stride;
                    if (!PredRows || r0 < n_g) { col0[r0] = a[0]; }
                    if (!PredRows || r8 < n_g) { col0[r8] = a[2]; }
                }
                if (t0 + 1 < tokens) {
                    float* col1 = plane_g + static_cast<std::int64_t>(t0 + 1) * col_stride;
                    if (!PredRows || r0 < n_g) { col1[r0] = a[1]; }
                    if (!PredRows || r8 < n_g) { col1[r8] = a[3]; }
                }
            }
        }
        return;
    }

    if constexpr (SplitMode == 2) {
        if (partial_slot >= 0) {
            if (trigger_tid == 0) { pdl::trigger_dependents(); }
            float* dst = split_partials + static_cast<std::int64_t>(partial_slot) * BM * BN;
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int rl0 = wm * WM + mi * 16 + gid;
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    const int tl0 = wn * WN + ni * 8 + 2 * lid;
                    const auto& a = acc[mi][ni];
                    dst[tl0 * BM + rl0]             = a[0];
                    dst[(tl0 + 1) * BM + rl0]       = a[1];
                    dst[tl0 * BM + (rl0 + 8)]       = a[2];
                    dst[(tl0 + 1) * BM + (rl0 + 8)] = a[3];
                }
            }
            return;
        }
    }

    const ContiguousBf16Output tile_out{out + static_cast<std::int64_t>(g) * n_g, groups * n_g};
    // Stream large-tile stores (cs.u32) to eliminate L2 write-allocate pollution (-33..67 MB DRAM!).
    constexpr bool kStreaming = (BN >= 128 || BM >= 128);
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int gt  = tok0 + wn * WN + ni * 8 + 2 * lid;
            const auto& a = acc[mi][ni];
            store_mma_fragment_warp_bf16<kStreaming, false, PredRows>(
                tile_out, IdentityEpilogue{}, gr, gt, make_float4(a[0], a[1], a[2], a[3]), n_g,
                tokens);
        }
    }
}

// ============================================================================
// 4. BF16 4D TMA Register-B All-Compute MMA (Supports BK = 64 & BK = 128!)
//    - BK=64: 128x128 in 49 KiB SMEM -> 2 CTAs/SM -> 104T (84.4%) compute!
//    - BK=128: 64x64 (49 KiB, 2 CTAs/SM) & 128x128 (98 KiB, 256B row burst!)
// ============================================================================

template <int BM, int BN, int BK, int WM, int WN, int MinBlocks, int SplitMode, bool PredRows>
__global__ __launch_bounds__(((BM / WM) * (BN / WN)) * 32, MinBlocks) void
grouped_bf16_tma_regb_kernel(const __grid_constant__ GroupedBf16TmaMaps maps,
                             __nv_bfloat16* __restrict__ out, float* __restrict__ split_partials,
                             int groups, int n_g, int k_g, int tokens, int group_rows,
                             int full_tiles, int tail_tiles, int split_ctas) {
    static_assert(BK == 64 || BK == 128);
    constexpr int kWarpsN     = BN / WN;
    constexpr int kMmaM       = WM / 16;
    constexpr int kMmaN       = WN / 8;
    constexpr int kKSteps     = BK / 16;
    constexpr int kStageBytes = (2 * BM + BN) * BK * 2;
    constexpr int kBarrierOff = ((kStageBytes + 127) / 128) * 128;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* a_smem  = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* b_smem  = a_smem + 2 * BM * BK;
    auto* a_ready = reinterpret_cast<std::uint64_t*>(storage + kBarrierOff);
    auto* b_ready = a_ready + 2;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        common::cta_mbarrier_init(a_ready, 1);
        common::cta_mbarrier_init(a_ready + 1, 1);
        common::cta_mbarrier_init(b_ready, 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int total_kt = k_g / BK;
    int linear_tile    = static_cast<int>(blockIdx.x);
    int k_begin        = 0;
    int k_count        = total_kt;
    int split_idx      = 0;
    int partial_slot   = -1;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_kt / splits;
        const int rem    = total_kt - per * splits;
        k_begin          = split_idx * per + (split_idx < rem ? split_idx : rem);
        k_count          = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        decode_tail_split(linear_tile, partial_slot, k_begin, k_count, total_kt, full_tiles,
                          tail_tiles, split_ctas);
    }

    const int row_tiles = common::div_up(n_g, BM);
    const int tok_tiles = common::div_up(tokens, BN);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(linear_tile, row_tiles, tok_tiles, group_rows, g, row_tile, tok_tile);
    const int row0 = row_tile * BM;
    const int tok0 = tok_tile * BN;
    // Rotate K-phase on full tiles when per-group BF16 X <= 4 MiB (T <= 512, where 1.5 active
    // groups at occ=2 occupy <= 18 MiB < 24 MiB L2!) using row_tile ONLY (never tok_tile!).
    // At T >= 1024, occ=2 (96 CTAs) + k_phase spans 24+ MiB and causes +43 MB L2 thrashing!
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && k_count > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 2097152LL);
    const int k_phase = use_k_phase ? ((row_tile * 7) % k_count) : 0;
    auto rot_k = [&](int idx) -> int {
        int oi = idx + k_phase;
        if (oi >= k_count) { oi -= k_count; }
        return k_begin + oi;
    };

    auto issue_a = [&](int stage, int kt_global) {
        if (tid == 0) {
            common::cta_mbarrier_arrive_expect_tx(a_ready + stage, BM * BK * 2);
            common::tma_load_4d(a_smem + stage * BM * BK, &maps.weight, 0, kt_global * (BK / 64),
                                row0, g, a_ready + stage);
        }
    };
    auto issue_b = [&](int kt_global) {
        if (tid == 0) {
            common::cta_mbarrier_arrive_expect_tx(b_ready, BN * BK * 2);
            common::tma_load_4d(b_smem, &maps.activation, 0, kt_global * (BK / 64), g, tok0,
                                b_ready);
        }
    };

    const int wm     = warp / kWarpsN;
    const int wn     = warp - wm * kWarpsN;
    const int a_mat  = lane >> 3;
    const int a_roff = (lane & 7) + ((a_mat & 1) << 3);
    const int a_coff = (a_mat >> 1) << 3;
    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    float acc[kMmaM][kMmaN][4] = {};
    if (k_count > 0) {
        issue_a(0, rot_k(0));
        if (k_count > 1) { issue_a(1, rot_k(1)); }
        issue_b(rot_k(0));
    }

#pragma unroll 1
    for (int i = 0; i < k_count; ++i) {
        const int stage = i & 1;
        common::cta_mbarrier_wait(a_ready + stage, (i >> 1) & 1U);
        common::cta_mbarrier_wait(b_ready, i & 1U);

        unsigned b_regs[kKSteps][kMmaN][2];
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int lt  = wn * WN + ni * 8 + b_rin;
                const int col = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    b_regs[ks][ni][0], b_regs[ks][ni][1],
                    common::smem_addr(b_smem + lt * BK + bf16_tma128_col<BK>(lt, col)));
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (i + 1 < k_count) { issue_b(rot_k(i + 1)); }

        const auto* as = a_smem + stage * BM * BK;
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                unsigned af[4];
                const int lr  = wm * WM + mi * 16 + a_roff;
                const int col = ks * 16 + a_coff;
                common::ldmatrix_x4(
                    af[0], af[1], af[2], af[3],
                    common::smem_addr(as + lr * BK + bf16_tma128_col<BK>(lr, col)));
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[0], af[1], af[2], af[3], b_regs[ks][ni][0],
                                     b_regs[ks][ni][1]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (i + 2 < k_count) { issue_a(stage, rot_k(i + 2)); }
    }

    asm volatile("" ::: "memory");
    bf16_finish_tile<BM, BN, WM, WN, SplitMode, PredRows>(
        acc, out, split_partials, g, row0, tok0, groups, n_g, tokens, warp, lane, split_idx,
        partial_slot, tid);
}

template <int BM, int BN, int BK, int WM, int WN, int MinBlocks>
void launch_bf16_tma_regb(const __nv_bfloat16* x, const __nv_bfloat16* w,
                          const GroupedLaunchCommon& c, const GroupedSplitPlan& plan,
                          int group_rows) {
    constexpr int kThreads    = ((BM / WM) * (BN / WN)) * 32;
    constexpr int kStageBytes = (2 * BM + BN) * BK * 2;
    constexpr int kSmemBytes  = ((kStageBytes + 127) / 128) * 128 + 3 * 8;
    const int row_tiles       = common::div_up(c.n_g, BM);
    const int tok_tiles       = common::div_up(c.tokens, BN);
    const int total_tiles     = c.groups * row_tiles * tok_tiles;
    const bool pred_rows      = (c.n_g % BM) != 0;

    const GroupedBf16TmaMaps maps{
        make_grouped_bf16_w_tma_map(w, c.groups, c.n_g, c.k_g, BM, BK, BK >= 128),
        make_grouped_bf16_x_tma_map(x, c.groups, c.tokens, c.k_g, BN, BK, true),
    };

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BM, BN);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    auto run = [&]<int Mode, bool Pred>() {
        constexpr auto kernel =
            grouped_bf16_tma_regb_kernel<BM, BN, BK, WM, WN, MinBlocks, Mode, Pred>;
        const int shared = common::prepare_shared<kSmemBytes, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, kThreads, shared, c.stream>>>(maps, c.out, partials, c.groups, c.n_g, c.k_g,
                                                     c.tokens, group_rows, plan.full_tiles,
                                                     plan.tail_tiles, plan.split_ctas);
        CUDA_CHECK(cudaGetLastError());
    };

    if (plan.mode == 1) {
        if (pred_rows) {
            run.template operator()<1, true>();
        } else {
            run.template operator()<1, false>();
        }
        launch_grouped_splitk_reduce(partials, c.out, c.groups, c.n_g, c.tokens, plan.splits,
                                     c.stream);
    } else if (plan.mode == 2) {
        if (pred_rows) {
            run.template operator()<2, true>();
        } else {
            run.template operator()<2, false>();
        }
        launch_grouped_tail_reduce<BM, BN>(partials, c.out, c, group_rows, plan);
    } else {
        if (pred_rows) {
            run.template operator()<0, true>();
        } else {
            run.template operator()<0, false>();
        }
    }
}

// ============================================================================
// 5. BF16 4D TMA Warp-Specialized MMA with General BK in {64, 128, 256}
//    - BK=256 (512B contiguous row burst!) for 32x64_K256_S2 & 32x32_K256_S3!
//    - BK=128 (256B contiguous row burst!) for 64x128_K128_S2 & 128x64_K128_S2!
// ============================================================================

template <int BM, int BN, int BK, int WM, int WN, bool PingPong>
__device__ __forceinline__ void bf16_tma_compute(const __nv_bfloat16* as, const __nv_bfloat16* bs,
                                                 float (&acc)[WM / 16][WN / 8][4], int warp,
                                                 int lane) {
    constexpr int kWarpsN = BN / WN;
    constexpr int kMmaM   = WM / 16;
    constexpr int kMmaN   = WN / 8;
    constexpr int kKSteps = BK / 16;

    const int wm     = warp / kWarpsN;
    const int wn     = warp - wm * kWarpsN;
    const int a_mat  = lane >> 3;
    const int a_roff = (lane & 7) + ((a_mat & 1) << 3);
    const int a_coff = (a_mat >> 1) << 3;
    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    auto load_frags = [&](int ks, unsigned (&af)[kMmaM][4], unsigned (&bf)[kMmaN][2]) {
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int lr  = wm * WM + mi * 16 + a_roff;
            const int col = ks * 16 + a_coff;
            common::ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                common::smem_addr(as + lr * BK + bf16_tma128_col<BK>(lr, col)));
        }
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int lt  = wn * WN + ni * 8 + b_rin;
            const int col = ks * 16 + b_koff;
            common::ldmatrix_x2(bf[ni][0], bf[ni][1],
                                common::smem_addr(bs + lt * BK + bf16_tma128_col<BK>(lt, col)));
        }
    };

    if constexpr (PingPong) {
        unsigned af[2][kMmaM][4];
        unsigned bf[2][kMmaN][2];
        load_frags(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < kKSteps) { load_frags(ks + 1, af[cur ^ 1], bf[cur ^ 1]); }
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[cur][mi][0], af[cur][mi][1], af[cur][mi][2], af[cur][mi][3],
                                     bf[cur][ni][0], bf[cur][ni][1]);
                }
            }
        }
    } else {
        unsigned af[kMmaM][4];
        unsigned bf[kMmaN][2];
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            load_frags(ks, af, bf);
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0],
                                     bf[ni][1]);
                }
            }
        }
    }
}

template <int BM, int BN, int BK, int WM, int WN, int Stages, int MinBlocks, bool Redistribute,
          int SplitMode, bool PredRows>
__global__ __launch_bounds__(((BM / WM) * (BN / WN) + (Redistribute ? 4 : 1)) * 32, MinBlocks) void
grouped_bf16_tma_ws_kernel(const __grid_constant__ GroupedBf16TmaMaps maps,
                           __nv_bfloat16* __restrict__ out, float* __restrict__ split_partials,
                           int groups, int n_g, int k_g, int tokens, int group_rows, int full_tiles,
                           int tail_tiles, int split_ctas) {
    constexpr int kConsumerWarps = (BM / WM) * (BN / WN);
    constexpr int kProdThreads   = Redistribute ? 128 : 32;
    constexpr int kMmaM          = WM / 16;
    constexpr int kMmaN          = WN / 8;
    constexpr int kStageBytes    = Stages * (BM + BN) * BK * 2;
    constexpr int kBarrierOffset = ((kStageBytes + 127) / 128) * 128;
    constexpr bool kPingPong     = Redistribute || (kMmaM * kMmaN < 16) || (MinBlocks == 1);

    extern __shared__ __align__(128) unsigned char storage[];
    auto* a_smem = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* b_smem = a_smem + Stages * BM * BK;
    auto* full   = reinterpret_cast<std::uint64_t*>(storage + kBarrierOffset);
    auto* empty  = full + Stages;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int total_kt = k_g / BK;
    int linear_tile    = static_cast<int>(blockIdx.x);
    int k_begin        = 0;
    int k_count        = total_kt;
    int split_idx      = 0;
    int partial_slot   = -1;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_kt / splits;
        const int rem    = total_kt - per * splits;
        k_begin          = split_idx * per + (split_idx < rem ? split_idx : rem);
        k_count          = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        decode_tail_split(linear_tile, partial_slot, k_begin, k_count, total_kt, full_tiles,
                          tail_tiles, split_ctas);
    }

    const int row_tiles = common::div_up(n_g, BM);
    const int tok_tiles = common::div_up(tokens, BN);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(linear_tile, row_tiles, tok_tiles, group_rows, g, row_tile, tok_tile);
    const int row0 = row_tile * BM;
    const int tok0 = tok_tile * BN;
    // Rotate K-phase on full tiles when per-group BF16 X <= 4 MiB (T <= 512, where 1.5 active
    // groups at occ=2 occupy <= 18 MiB < 24 MiB L2!) using row_tile ONLY (never tok_tile!).
    // At T >= 1024, occ=2 (96 CTAs) + k_phase spans 24+ MiB and causes +43 MB L2 thrashing!
    const bool use_k_phase =
        ((SplitMode == 0 || (SplitMode == 2 && partial_slot < 0)) && k_count > 1 &&
         static_cast<std::int64_t>(tokens) * k_g <= 2097152LL);
    const int k_phase = use_k_phase ? ((row_tile * 7) % k_count) : 0;

    if (static_cast<int>(threadIdx.x) < kProdThreads) {
        if constexpr (Redistribute) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        }
        if (threadIdx.x == 0) {
            int i        = 0;
            unsigned par = 0U;
            for (; i + Stages <= k_count; i += Stages) {
#pragma unroll
                for (int s = 0; s < Stages; ++s) {
                    common::cta_mbarrier_wait(empty + s, 1U ^ par);
                    common::cta_mbarrier_arrive_expect_tx(full + s, (BM + BN) * BK * 2);
                    int oi = i + s + k_phase;
                    if (oi >= k_count) { oi -= k_count; }
                    const int k_sec = (k_begin + oi) * (BK / 64);
                    common::tma_load_4d(a_smem + s * BM * BK, &maps.weight, 0, k_sec, row0, g,
                                        full + s);
                    common::tma_load_4d(b_smem + s * BN * BK, &maps.activation, 0, k_sec, g, tok0,
                                        full + s);
                }
                par ^= 1U;
            }
            for (int s = 0; i < k_count; ++i, ++s) {
                common::cta_mbarrier_wait(empty + s, 1U ^ par);
                common::cta_mbarrier_arrive_expect_tx(full + s, (BM + BN) * BK * 2);
                int oi = i + k_phase;
                if (oi >= k_count) { oi -= k_count; }
                const int k_sec = (k_begin + oi) * (BK / 64);
                common::tma_load_4d(a_smem + s * BM * BK, &maps.weight, 0, k_sec, row0, g,
                                    full + s);
                common::tma_load_4d(b_smem + s * BN * BK, &maps.activation, 0, k_sec, g, tok0,
                                    full + s);
            }
        }
        return;
    }

    if constexpr (Redistribute) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    }

    const int tid  = static_cast<int>(threadIdx.x) - kProdThreads;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[kMmaM][kMmaN][4] = {};

    int i        = 0;
    unsigned par = 0U;
    for (; i + Stages <= k_count; i += Stages) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_wait(full + s, par);
            bf16_tma_compute<BM, BN, BK, WM, WN, kPingPong>(a_smem + s * BM * BK,
                                                            b_smem + s * BN * BK, acc, warp, lane);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
        }
        par ^= 1U;
    }
    for (int s = 0; i < k_count; ++i, ++s) {
        common::cta_mbarrier_wait(full + s, par);
        bf16_tma_compute<BM, BN, BK, WM, WN, kPingPong>(a_smem + s * BM * BK, b_smem + s * BN * BK,
                                                        acc, warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
    }

    bf16_finish_tile<BM, BN, WM, WN, SplitMode, PredRows>(
        acc, out, split_partials, g, row0, tok0, groups, n_g, tokens, warp, lane, split_idx,
        partial_slot, tid);
}

template <int BM, int BN, int BK, int WM, int WN, int Stages, int MinBlocks, bool Redistribute>
void launch_bf16_tma_ws(const __nv_bfloat16* x, const __nv_bfloat16* w,
                        const GroupedLaunchCommon& c, const GroupedSplitPlan& plan,
                        int group_rows) {
    constexpr int kThreads    = ((BM / WM) * (BN / WN) + (Redistribute ? 4 : 1)) * 32;
    constexpr int kStageBytes = Stages * (BM + BN) * BK * 2;
    constexpr int kSmemBytes  = ((kStageBytes + 127) / 128) * 128 + 2 * Stages * 8;
    const int row_tiles       = common::div_up(c.n_g, BM);
    const int tok_tiles       = common::div_up(c.tokens, BN);
    const int total_tiles     = c.groups * row_tiles * tok_tiles;
    const bool pred_rows      = (c.n_g % BM) != 0;

    const GroupedBf16TmaMaps maps{
        make_grouped_bf16_w_tma_map(w, c.groups, c.n_g, c.k_g, BM, BK, true),
        make_grouped_bf16_x_tma_map(x, c.groups, c.tokens, c.k_g, BN, BK, true),
    };

    float* partials      = nullptr;
    const std::size_t pb = grouped_splitk_partial_bytes(plan, c.groups, c.n_g, c.tokens, BM, BN);
    if (pb > 0) { partials = reinterpret_cast<float*>(c.ws->alloc_bytes(pb, 256).data); }

    auto run = [&]<int Mode, bool Pred>() {
        constexpr auto kernel = grouped_bf16_tma_ws_kernel<BM, BN, BK, WM, WN, Stages, MinBlocks,
                                                           Redistribute, Mode, Pred>;
        const int shared      = common::prepare_shared<kSmemBytes, kernel, true>(c.device_id);
        const dim3 grid(
            static_cast<unsigned>(Mode == 2 ? (plan.full_tiles + plan.split_ctas) : total_tiles),
            static_cast<unsigned>(Mode == 1 ? plan.splits : 1));
        kernel<<<grid, kThreads, shared, c.stream>>>(maps, c.out, partials, c.groups, c.n_g, c.k_g,
                                                     c.tokens, group_rows, plan.full_tiles,
                                                     plan.tail_tiles, plan.split_ctas);
        CUDA_CHECK(cudaGetLastError());
    };

    if (plan.mode == 1) {
        if (pred_rows) {
            run.template operator()<1, true>();
        } else {
            run.template operator()<1, false>();
        }
        launch_grouped_splitk_reduce(partials, c.out, c.groups, c.n_g, c.tokens, plan.splits,
                                     c.stream);
    } else if (plan.mode == 2) {
        if (pred_rows) {
            run.template operator()<2, true>();
        } else {
            run.template operator()<2, false>();
        }
        launch_grouped_tail_reduce<BM, BN>(partials, c.out, c, group_rows, plan);
    } else {
        if (pred_rows) {
            run.template operator()<0, true>();
        } else {
            run.template operator()<0, false>();
        }
    }
}

struct Bf16Route {
    enum Kind : std::uint8_t {
        GemvSimt,
        SlicedK,
        Tma32x64K256,
        Tma64x64K128S3,
        Tma64x128K128S2,
        RegB128x128K64,
        RegB64x64K64,
    } kind  = GemvSimt;
    int bm  = 64;
    int bn  = 64;
    int occ = 1;
    GroupedSplitPlan split{};
};

Bf16Route plan_bf16_route(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                          std::int32_t tokens, int sm_count, bool ptrs_aligned = true) {
    if (tokens <= 8) { return {Bf16Route::GemvSimt, 1, 1, 2, {}}; }
    if (!ptrs_aligned || (k_g % 64) != 0 || k_g < 64) { return {Bf16Route::SlicedK, 16, 16, 1, {}}; }
    // T = 9..64: Sliced-K with 512B-1024B contiguous cp.async row bursts hits ~85-95% LPDDR5X BW!
    if (tokens <= 64) { return {Bf16Route::SlicedK, 32, 64, 1, {}}; }

    auto pick = [&](Bf16Route::Kind k, int bm, int bn, int bk, int occ) -> Bf16Route {
        const int tiles = groups * common::div_up(n_g, bm) * common::div_up(tokens, bn);
        const int kt    = k_g / bk;
        const auto sp =
            plan_grouped_split(tiles, kt, sm_count, occ, bk >= 256 ? 2 : 4, 8, true, bm * bn);
        return {k, bm, bn, occ, sp};
    };

    // T = 96..128: 512B contiguous row burst (BK=256) saturates LPDDR5X at ~81% on G>=4;
    // small-G (total_rows <= 1024) uses 64x64_K128_S3 to avoid 32x64's 64-tile TailWave overhead!
    if (tokens <= 128 && (k_g % 256) == 0 && groups * n_g > 1024) {
        const int tiles_32x64 = groups * common::div_up(n_g, 32) * common::div_up(tokens, 64);
        if (tiles_32x64 >= sm_count) { return pick(Bf16Route::Tma32x64K256, 32, 64, 256, 1); }
    }
    // T = 192..256: 64x128_K128_S2 (256B contiguous row bursts, only 2 tok_tiles -> 77-80% PASS!)
    if (tokens <= 256 && (k_g % 128) == 0) {
        const int tiles_64x128 = groups * common::div_up(n_g, 64) * common::div_up(tokens, 128);
        if (n_g >= 64 && tiles_64x128 >= sm_count) {
            return pick(Bf16Route::Tma64x128K128S2, 64, 128, 128, 1);
        }
        return pick(Bf16Route::Tma64x64K128S3, 64, 64, 128, 1);
    }
    // T >= 384: RegB 128x128 K64 achieves occ=2 (96 CTAs!) -> beats Spark single-GEMM ops::linear
    // at T=512 (+11% EffRF), T=1024 (+12% EffRF), T=2048 (-39us), and T=4096 (-45us / 81.3% TC)!
    if (n_g >= 128) { return pick(Bf16Route::RegB128x128K64, 128, 128, 64, 2); }
    return pick(Bf16Route::RegB64x64K64, 64, 64, 64, 2);
}

} // namespace

std::size_t grouped_bf16_workspace_bytes(std::int32_t groups, std::int32_t n_g, std::int32_t k_g,
                                         std::int32_t min_tokens, std::int32_t max_tokens,
                                         int sm_count) {
    std::size_t max_bytes = 0ULL;
    auto consider         = [&](std::int32_t t) {
        if (t < min_tokens || t > max_tokens) { return; }
        const auto r = plan_bf16_route(groups, n_g, k_g, t, sm_count);
        max_bytes    = std::max(
            max_bytes, grouped_splitk_partial_bytes(r.split, groups, n_g, t, r.bm, r.bn));
        if (r.kind >= Bf16Route::Tma32x64K256) {
            max_bytes = std::max(max_bytes,
                                 grouped_tail_max_partial_bytes(sm_count, r.occ, r.bm, r.bn));
        }
    };
    consider(min_tokens);
    consider(max_tokens);
    for (const int t : {65, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096}) { consider(t); }
    return max_bytes;
}

void launch_grouped_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                         const GroupedLaunchCommon& c) {
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(w) & 15U) == 0U);
    const auto route = plan_bf16_route(c.groups, c.n_g, c.k_g, c.tokens, c.sm_count, aligned);

    switch (route.kind) {
    case Bf16Route::GemvSimt: {
        const int total_rows = c.groups * c.n_g;
        // KWarps=1 eliminates __syncthreads() barrier stall on short-K small-G (e.g. 2x512x2048);
        // keep KWarps=8 on long-K small-G (e.g. 1x1024x4096) where 8 warps hide 400ns UMA latency!
        const bool use_kw1   = (total_rows >= 512) && (total_rows <= 2048) && (c.k_g <= 2048);
        const bool use_r4    = (total_rows >= c.sm_count * 16) && (c.k_g >= 1024);
        if (use_kw1) {
            if (c.tokens == 1) {
                launch_bf16_gemv_simt<4, 1, 1, 4, Cache::ca>(x, w, c);
            } else if (c.tokens == 2) {
                launch_bf16_gemv_simt<4, 1, 2, 2, Cache::ca>(x, w, c);
            } else if (c.tokens <= 4) {
                launch_bf16_gemv_simt<4, 1, 4, 2, Cache::cg>(x, w, c);
            } else if (c.tokens <= 6) {
                launch_bf16_gemv_simt<4, 1, 6, 2, Cache::cg>(x, w, c);
            } else {
                launch_bf16_gemv_simt<4, 1, 8, 2, Cache::cg>(x, w, c);
            }
            return;
        }
        if (c.tokens == 1) {
            if (use_r4) {
                launch_bf16_gemv_simt<4, 4, 1, 4, Cache::ca>(x, w, c);
            } else {
                launch_bf16_gemv_simt<1, 8, 1, 4, Cache::ca>(x, w, c);
            }
        } else if (c.tokens == 2) {
            if (use_r4) {
                launch_bf16_gemv_simt<4, 4, 2, 2, Cache::ca>(x, w, c);
            } else {
                launch_bf16_gemv_simt<1, 8, 2, 2, Cache::ca>(x, w, c);
            }
        } else if (c.tokens <= 4) {
            if (use_r4) {
                launch_bf16_gemv_simt<2, 4, 4, 2, Cache::cg>(x, w, c);
            } else {
                launch_bf16_gemv_simt<1, 8, 4, 2, Cache::cg>(x, w, c);
            }
        } else if (c.tokens <= 6) {
            launch_bf16_gemv_simt<1, 8, 6, 2, Cache::cg>(x, w, c);
        } else {
            launch_bf16_gemv_simt<1, 8, 8, 2, Cache::cg>(x, w, c);
        }
        return;
    }
    case Bf16Route::SlicedK: {
        if ((c.k_g % 8) != 0 || !aligned) {
            launch_bf16_gemv_simt<1, 4, 4, 2, Cache::ca>(x, w, c);
            return;
        }
        const int total_rows = c.groups * c.n_g;
        if (c.tokens <= 16) {
            launch_bf16_sliced_k<16, 16, 64, 8, 2, 1>(x, w, c);
        } else if (c.tokens <= 32) {
            launch_bf16_sliced_k<16, 32, 64, 8, 2, 1>(x, w, c);
        } else {
            if (total_rows <= 1024) {
                launch_bf16_sliced_k<16, 64, 32, 8, 2, 1>(x, w, c);
            } else {
                launch_bf16_sliced_k<32, 64, 32, 8, 2, 1>(x, w, c);
            }
        }
        return;
    }
    case Bf16Route::Tma32x64K256:
        launch_bf16_tma_ws<32, 64, 256, 16, 16, 2, 1, false>(x, w, c, route.split, 8);
        return;
    case Bf16Route::Tma64x64K128S3:
        launch_bf16_tma_ws<64, 64, 128, 32, 16, 3, 1, false>(x, w, c, route.split, 16);
        return;
    case Bf16Route::Tma64x128K128S2:
        launch_bf16_tma_ws<64, 128, 128, 32, 32, 2, 1, false>(x, w, c, route.split, 16);
        return;
    case Bf16Route::RegB128x128K64:
        launch_bf16_tma_regb<128, 128, 64, 64, 32, 2>(x, w, c, route.split, 8);
        return;
    case Bf16Route::RegB64x64K64:
        launch_bf16_tma_regb<64, 64, 64, 32, 16, 2>(x, w, c, route.split, 8);
        return;
    }
}

} // namespace ninfer::ops::sm12x::grouped
