#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/spec.cuh"
#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::bf16 {

template <int Values>
struct alignas(Values * 2) Bf16VecPack {
    static_assert(Values == 4 || Values == 8 || Values == 16);
    std::uint32_t words[Values / 2];
};

template <Cache Policy, int Values>
__device__ __forceinline__ Bf16VecPack<Values> load_bf16_vec(const __nv_bfloat16* p) {
    if constexpr (Policy == Cache::ca) {
        if constexpr (Values <= 8) {
            return common::load_vec<Bf16VecPack<Values>>(p);
        } else {
            Bf16VecPack<16> r;
            const auto lo = common::load_vec<Bf16VecPack<8>>(p);
            const auto hi = common::load_vec<Bf16VecPack<8>>(p + 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                r.words[i]     = lo.words[i];
                r.words[i + 4] = hi.words[i];
            }
            return r;
        }
    } else {
        if constexpr (Values == 4) {
            const uint2 b = __ldcg(reinterpret_cast<const uint2*>(p));
            return common::load_vec<Bf16VecPack<4>>(&b);
        } else if constexpr (Values == 8) {
            const uint4 b = __ldcg(reinterpret_cast<const uint4*>(p));
            return common::load_vec<Bf16VecPack<8>>(&b);
        } else {
            Bf16VecPack<16> r;
            const auto lo = load_bf16_vec<Cache::cg, 8>(p);
            const auto hi = load_bf16_vec<Cache::cg, 8>(p + 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                r.words[i]     = lo.words[i];
                r.words[i + 4] = hi.words[i];
            }
            return r;
        }
    }
}

template <int Values, int Chains>
__device__ __forceinline__ void mac_bf16_vec(const Bf16VecPack<Values>& w,
                                             const Bf16VecPack<Values>& x,
                                             float (&acc)[Chains]) {
    constexpr int kMask = Chains - 1;
#pragma unroll
    for (int i = 0; i < Values / 2; ++i) {
        const float2 wf          = common::bf16x2_bits_to_float2(w.words[i]);
        const float2 xf          = common::bf16x2_bits_to_float2(x.words[i]);
        acc[(2 * i) & kMask]     = fmaf(wf.x, xf.x, acc[(2 * i) & kMask]);
        acc[(2 * i + 1) & kMask] = fmaf(wf.y, xf.y, acc[(2 * i + 1) & kMask]);
    }
}

// Unified BF16 GEMV / SIMT kernel (T = 1..Spec.tile.n, handles arbitrary N, K, T).
// For T=1 (Gemv) and T=2..8 (Simt): loads and unpacks each weight pack ONCE and multiplies against
// all ActiveTokens in registers, reducing K across k_warps in SMEM with 0 global workspace.
template <GemmKernelSpec Spec, int ActiveTokens, bool FullK, bool FullTokens, class Output,
          class Epilogue, bool Paired = false>
__global__ __launch_bounds__(Spec.threads(), Spec.pipe.min_blocks) void bf16_gemv_simt_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ w,
    const __grid_constant__ Output output, Epilogue epilogue, std::int32_t rows,
    std::int32_t runtime_k, std::int32_t tokens, std::int32_t k_phase_stride) {
    static_assert(ActiveTokens >= 1 && ActiveTokens <= 8);
    static_assert(!Paired || (Spec.tile.m >= 2 && (Spec.tile.m % 2) == 0));
    constexpr int kRowsPerWarp   = Spec.rows_per_warp;
    constexpr int kKWarps        = Spec.warp.k_warps;
    constexpr int kRowGroups     = Spec.warps_m();
    constexpr int kValues        = Spec.values_per_lane;
    constexpr int kChains        = Spec.accum_chains;
    constexpr int kStep          = 32 * kValues;
    constexpr int kCtaKStep      = kKWarps * kStep;
    constexpr bool kPairedInWarp = Paired && (kRowsPerWarp >= 2);
    constexpr int kHalfRPW       = kPairedInWarp ? (kRowsPerWarp / 2) : kRowsPerWarp;
    constexpr int kHalfRG        = (Paired && !kPairedInWarp) ? (kRowGroups / 2) : kRowGroups;

    const int k          = Spec.static_k > 0 ? Spec.static_k : runtime_k;
    const int half_rows  = rows >> 1;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_grp    = warp / kKWarps;
    const int k_warp     = warp - row_grp * kKWarps;
    const int row_base   = [&]() {
        if constexpr (kPairedInWarp) {
            return static_cast<int>(blockIdx.x) * (Spec.tile.m / 2) + row_grp * kHalfRPW;
        } else if constexpr (Paired) {
            const int out_grp = (row_grp < kHalfRG) ? row_grp : (row_grp - kHalfRG);
            return static_cast<int>(blockIdx.x) * kHalfRG + out_grp;
        } else {
            return static_cast<int>(blockIdx.x) * Spec.tile.m + row_grp * kRowsPerWarp;
        }
    }();
    const auto map_weight_row = [&](int r, int& out_r) -> int {
        if constexpr (kPairedInWarp) {
            out_r = row_base + ((r < kHalfRPW) ? r : (r - kHalfRPW));
            return (r < kHalfRPW) ? out_r : (half_rows + out_r);
        } else if constexpr (Paired) {
            out_r = row_base;
            return (row_grp < kHalfRG) ? out_r : (half_rows + out_r);
        } else {
            out_r = row_base + r;
            return out_r;
        }
    };
    const int row_limit = Paired ? half_rows : rows;
    const int tok_base  = static_cast<int>(blockIdx.y) * ActiveTokens;

    if constexpr (Spec.enable_pdl) {
        pdl::wait_for_dependencies();
    }

    const int active_t = FullTokens
                             ? ActiveTokens
                             : ((tok_base + ActiveTokens <= tokens) ? ActiveTokens
                                                                    : (tokens - tok_base));
    if constexpr (!FullTokens) {
        if (active_t <= 0) { return; }
    }

    float acc[kRowsPerWarp][ActiveTokens][kChains];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t)
#pragma unroll
            for (int c = 0; c < kChains; ++c) acc[r][t][c] = 0.0F;

    const int full_iters = k / kCtaKStep;
    const int phase =
        (k_phase_stride > 0 && full_iters > 1)
            ? static_cast<int>((static_cast<std::int64_t>(blockIdx.x) * k_phase_stride) % full_iters)
            : 0;
    const int base_col           = k_warp * kStep + lane * kValues;
    const __nv_bfloat16* x_base  = x + static_cast<std::int64_t>(tok_base) * k;

    // Main vectorized K loop
    if constexpr (kRowsPerWarp == 1) {
        int out_r = 0;
        const int gr = map_weight_row(0, out_r);
        if (out_r < row_limit) {
            const __nv_bfloat16* const w_row = w + static_cast<std::int64_t>(gr) * k;
            int oit                          = phase;
#pragma unroll Spec.phase_unroll
            for (int it = 0; it < full_iters; ++it) {
                const int col = oit * kCtaKStep + base_col;
                if (++oit == full_iters) { oit = 0; }
                const auto wv = load_bf16_vec<Spec.weight_cache, kValues>(w_row + col);
                if constexpr (ActiveTokens == 1) {
                    const auto xv = load_bf16_vec<Cache::ca, kValues>(x_base + col);
                    mac_bf16_vec<kValues, kChains>(wv, xv, acc[0][0]);
                } else if constexpr (ActiveTokens <= 4) {
                    Bf16VecPack<kValues> xv[ActiveTokens];
#pragma unroll
                    for (int t = 0; t < ActiveTokens; ++t) {
                        if (FullTokens || t < active_t) {
                            xv[t] = load_bf16_vec<Cache::ca, kValues>(
                                x_base + static_cast<std::int64_t>(t) * k + col);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < ActiveTokens; ++t) {
                        if (FullTokens || t < active_t) {
                            mac_bf16_vec<kValues, kChains>(wv, xv[t], acc[0][t]);
                        }
                    }
                } else {
#pragma unroll
                    for (int tb = 0; tb < ActiveTokens; tb += 4) {
                        Bf16VecPack<kValues> xv[4];
#pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            if (FullTokens || tb + dt < active_t) {
                                xv[dt] = load_bf16_vec<Cache::ca, kValues>(
                                    x_base + static_cast<std::int64_t>(tb + dt) * k + col);
                            }
                        }
#pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            if (FullTokens || tb + dt < active_t) {
                                mac_bf16_vec<kValues, kChains>(wv, xv[dt], acc[0][tb + dt]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        int oit = phase;
#pragma unroll Spec.phase_unroll
        for (int it = 0; it < full_iters; ++it) {
            const int col = oit * kCtaKStep + base_col;
            if (++oit == full_iters) { oit = 0; }
            Bf16VecPack<kValues> xv[ActiveTokens];
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                if (FullTokens || t < active_t) {
                    xv[t] = load_bf16_vec<Cache::ca, kValues>(
                        x_base + static_cast<std::int64_t>(t) * k + col);
                }
            }
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                int out_r    = 0;
                const int gr = map_weight_row(r, out_r);
                if (out_r < row_limit) {
                    const auto wv = load_bf16_vec<Spec.weight_cache, kValues>(
                        w + static_cast<std::int64_t>(gr) * k + col);
#pragma unroll
                    for (int t = 0; t < ActiveTokens; ++t) {
                        if (FullTokens || t < active_t) {
                            mac_bf16_vec<kValues, kChains>(wv, xv[t], acc[r][t]);
                        }
                    }
                }
            }
        }
    }

    // Remainder K tail (16-byte vectorized path for K % 8 == 0, scalar fallback for < 8)
    if constexpr (!FullK) {
        const int rem_base = full_iters * kCtaKStep;
        const int tid_k    = k_warp * 32 + lane;
        const int vec_end  = ((k & 7) == 0) ? k : rem_base;
        for (int col = rem_base + tid_k * 8; col < vec_end; col += kKWarps * 32 * 8) {
            if constexpr (kRowsPerWarp == 1) {
                int out_r    = 0;
                const int gr = map_weight_row(0, out_r);
                if (out_r < row_limit) {
                    const auto wv = load_bf16_vec<Spec.weight_cache, 8>(
                        w + static_cast<std::int64_t>(gr) * k + col);
                    if constexpr (ActiveTokens == 1) {
                        const auto xv = load_bf16_vec<Cache::ca, 8>(x_base + col);
                        mac_bf16_vec<8, kChains>(wv, xv, acc[0][0]);
                    } else if constexpr (ActiveTokens <= 4) {
                        Bf16VecPack<8> xv[ActiveTokens];
#pragma unroll
                        for (int t = 0; t < ActiveTokens; ++t) {
                            if (FullTokens || t < active_t) {
                                xv[t] = load_bf16_vec<Cache::ca, 8>(
                                    x_base + static_cast<std::int64_t>(t) * k + col);
                            }
                        }
#pragma unroll
                        for (int t = 0; t < ActiveTokens; ++t) {
                            if (FullTokens || t < active_t) {
                                mac_bf16_vec<8, kChains>(wv, xv[t], acc[0][t]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int tb = 0; tb < ActiveTokens; tb += 4) {
                            Bf16VecPack<8> xv[4];
#pragma unroll
                            for (int dt = 0; dt < 4; ++dt) {
                                if (FullTokens || tb + dt < active_t) {
                                    xv[dt] = load_bf16_vec<Cache::ca, 8>(
                                        x_base + static_cast<std::int64_t>(tb + dt) * k + col);
                                }
                            }
#pragma unroll
                            for (int dt = 0; dt < 4; ++dt) {
                                if (FullTokens || tb + dt < active_t) {
                                    mac_bf16_vec<8, kChains>(wv, xv[dt], acc[0][tb + dt]);
                                }
                            }
                        }
                    }
                }
            } else {
                Bf16VecPack<8> xv[ActiveTokens];
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (FullTokens || t < active_t) {
                        xv[t] = load_bf16_vec<Cache::ca, 8>(
                            x_base + static_cast<std::int64_t>(t) * k + col);
                    }
                }
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    int out_r    = 0;
                    const int gr = map_weight_row(r, out_r);
                    if (out_r < row_limit) {
                        const auto wv = load_bf16_vec<Spec.weight_cache, 8>(
                            w + static_cast<std::int64_t>(gr) * k + col);
#pragma unroll
                        for (int t = 0; t < ActiveTokens; ++t) {
                            if (FullTokens || t < active_t) {
                                mac_bf16_vec<8, kChains>(wv, xv[t], acc[r][t]);
                            }
                        }
                    }
                }
            }
        }
        for (int col = vec_end + tid_k; col < k; col += kKWarps * 32) {
            float xf[ActiveTokens];
#pragma unroll
            for (int t = 0; t < ActiveTokens; ++t) {
                xf[t] = (FullTokens || t < active_t)
                            ? __bfloat162float(x_base[static_cast<std::int64_t>(t) * k + col])
                            : 0.0F;
            }
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                int out_r    = 0;
                const int gr = map_weight_row(r, out_r);
                if (out_r < row_limit) {
                    const float wf = __bfloat162float(w[static_cast<std::int64_t>(gr) * k + col]);
#pragma unroll
                    for (int t = 0; t < ActiveTokens; ++t) {
                        if (FullTokens || t < active_t) { acc[r][t][0] = fmaf(wf, xf[t], acc[r][t][0]); }
                    }
                }
            }
        }
    }

    // Intra-warp reduction
    float warp_sum[kRowsPerWarp][ActiveTokens];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            float s = acc[r][t][0];
#pragma unroll
            for (int c = 1; c < kChains; ++c) { s += acc[r][t][c]; }
            warp_sum[r][t] = common::warp_reduce_sum(s);
        }
    }

    if constexpr (kKWarps == 1 && !Paired) {
        if (lane == 0) {
            const int cta_row0  = static_cast<int>(blockIdx.x) * Spec.tile.m;
            const auto dst      = bind_bf16_tile_output(output, cta_row0);
            const int row_shift = kIsBf16SingleSegOutput<Output> ? cta_row0 : 0;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int gr = row_base + r;
                if (gr < rows) {
#pragma unroll
                    for (int t = 0; t < ActiveTokens; ++t) {
                        if (t < active_t) {
                            const int gt = tok_base + t;
                            dst.store(gr - row_shift, gt, epilogue.apply(gr, gt, warp_sum[r][t]));
                        }
                    }
                }
            }
        }
    } else if constexpr (kKWarps == 1 && kPairedInWarp) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kHalfRPW; ++r) {
                const int out_r = row_base + r;
                if (out_r < half_rows) {
#pragma unroll
                    for (int t = 0; t < ActiveTokens; ++t) {
                        if (t < active_t) {
                            output.store(out_r, tok_base + t,
                                         epilogue.apply_pair(out_r, tok_base + t, warp_sum[r][t],
                                                             warp_sum[r + kHalfRPW][t]));
                        }
                    }
                }
            }
        }
    } else {
        __shared__ float smem[kRowGroups][kKWarps][kRowsPerWarp][ActiveTokens];
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) smem[row_grp][k_warp][r][t] = warp_sum[r][t];
        }
        __syncthreads();
        if constexpr (Paired) {
            if (k_warp == 0 && lane == 0 && (kPairedInWarp || row_grp < kHalfRG)) {
#pragma unroll
                for (int r = 0; r < kHalfRPW; ++r) {
                    const int out_r = row_base + r;
                    if (out_r < half_rows) {
#pragma unroll
                        for (int t = 0; t < ActiveTokens; ++t) {
                            if (t < active_t) {
                                float g = smem[row_grp][0][r][t];
                                float u = kPairedInWarp
                                              ? smem[row_grp][0][r + kHalfRPW][t]
                                              : smem[row_grp + kHalfRG][0][r][t];
#pragma unroll
                                for (int kw = 1; kw < kKWarps; ++kw) {
                                    g += smem[row_grp][kw][r][t];
                                    u += kPairedInWarp
                                             ? smem[row_grp][kw][r + kHalfRPW][t]
                                             : smem[row_grp + kHalfRG][kw][r][t];
                                }
                                output.store(out_r, tok_base + t,
                                             epilogue.apply_pair(out_r, tok_base + t, g, u));
                            }
                        }
                    }
                }
            }
        } else {
            if (k_warp == 0 && lane == 0) {
                const int cta_row0  = static_cast<int>(blockIdx.x) * Spec.tile.m;
                const auto dst      = bind_bf16_tile_output(output, cta_row0);
                const int row_shift = kIsBf16SingleSegOutput<Output> ? cta_row0 : 0;
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    const int gr = row_base + r;
                    if (gr < rows) {
#pragma unroll
                        for (int t = 0; t < ActiveTokens; ++t) {
                            if (t < active_t) {
                                float s = smem[row_grp][0][r][t];
#pragma unroll
                                for (int kw = 1; kw < kKWarps; ++kw) {
                                    s += smem[row_grp][kw][r][t];
                                }
                                const int gt = tok_base + t;
                                dst.store(gr - row_shift, gt, epilogue.apply(gr, gt, s));
                            }
                        }
                    }
                }
            }
        }
    }

    if constexpr (Spec.enable_pdl) {
        if (tid == 0) { pdl::trigger_dependents(); }
    }
}

template <GemmKernelSpec Spec, bool Paired = false, class Output, class Epilogue>
inline void launch_bf16_gemv_simt(const __nv_bfloat16* x, const __nv_bfloat16* w, Output output,
                                  Epilogue epilogue, std::int32_t m, std::int32_t k, std::int32_t n,
                                  std::int32_t k_phase_stride, cudaStream_t stream) {
    constexpr int kTileN     = Spec.tile.n;
    constexpr int kCtaKStep  = Spec.warp.k_warps * 32 * Spec.values_per_lane;
    const unsigned grid_m    = static_cast<unsigned>(
        Paired ? common::div_up(m / 2, Spec.tile.m / 2) : common::div_up(m, Spec.tile.m));
    const unsigned grid_n    = static_cast<unsigned>(common::div_up(n, kTileN));
    const dim3 grid(grid_m, grid_n, 1);
    const dim3 block(static_cast<unsigned>(Spec.threads()), 1, 1);
    const bool full_k = (k % kCtaKStep) == 0;
    const bool full_t = (kTileN == 1) || ((n % kTileN) == 0);

    auto dispatch = [&]<bool FK, bool FT>() {
        if (sm12x::maybe_capture_occ(
                bf16_gemv_simt_kernel<Spec, kTileN, FK, FT, Output, Epilogue, Paired>,
                Spec.threads(), 0)) {
            return;
        }
        if constexpr (Spec.enable_pdl) {
            pdl::LaunchConfig cfg{grid, block, 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                cfg, bf16_gemv_simt_kernel<Spec, kTileN, FK, FT, Output, Epilogue, Paired>,
                x, w, output, epilogue, m, k, n, k_phase_stride));
        } else {
            bf16_gemv_simt_kernel<Spec, kTileN, FK, FT, Output, Epilogue, Paired>
                <<<grid, block, 0, stream>>>(x, w, output, epilogue, m, k, n, k_phase_stride);
        }
    };

    if constexpr (kTileN == 1) {
        if (full_k) {
            dispatch.template operator()<true, true>();
        } else {
            dispatch.template operator()<false, true>();
        }
    } else {
        if (full_k) {
            if (full_t) {
                dispatch.template operator()<true, true>();
            } else {
                dispatch.template operator()<true, false>();
            }
        } else {
            if (full_t) {
                dispatch.template operator()<false, true>();
            } else {
                dispatch.template operator()<false, false>();
            }
        }
    }
    if (sm12x::occ_probe_active()) { return; }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::bf16
