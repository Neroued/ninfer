#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/moe/nvfp4/launch.h"
#include "shared/sm12x/moe/nvfp4/csf_pair.cuh"

#include "cuda_bridge.h"
#include "common/moe/planner.h"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/csf32.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {
namespace {

template <int KStep>
__device__ __forceinline__ int swizzle_k(int row, int byte_col) {
    // 64B row stride (KStep=128) already toggles the high bank bit across adjacent rows;
    // 128B row stride (KStep=256) wraps every row and swizzles across 8x16B banks.
    constexpr int shift = (KStep / 128) & 1;
    return byte_col ^ (((row >> shift) & (shift ? 3 : 7)) << 4);
}

template <int TileN, int KStep = 128, int Stages = 2>
struct Nvfp4MmaTile {
    static constexpr int kKSub     = KStep / 64;
    static constexpr int kKSeg     = KStep / 32;
    static constexpr int kThreads  = (TileN >= 64) ? 256 : 128;
    static constexpr int kWarps    = kThreads / 32;
    static constexpr int kWarpCols = (TileN >= 64) ? (TileN / 2) : TileN;
    static constexpr int kMmaCols  = kWarpCols / 8;
    static constexpr int kMinBlks  = (TileN >= 64) ? 2 : ((Stages >= 3) ? 1 : ((KStep >= 256) ? 2 : 3));

    alignas(16) std::uint8_t w[Stages][128][KStep / 2];
    alignas(16) std::uint8_t x[Stages][TileN][KStep / 2];
    alignas(16) unsigned w_scales[Stages][128 * kKSub];
    alignas(16) unsigned x_scales[Stages][TileN * kKSub];
    std::int32_t sources[TileN];
    std::int32_t dst_idx[TileN];
    float weights[TileN];
};

template <int TileN, int KStep, int Stages, bool Gate, bool IsCsf32>
__device__ __forceinline__ void stage_nvfp4_tile(
    Nvfp4MmaTile<TileN, KStep, Stages>& tile, int stage, int kt, int row0,
    const ResolvedExpertMatrix& mat, const std::uint8_t* __restrict__ x_codes,
    const std::uint8_t* __restrict__ x_scales, int x_scale_stride, int x_scale_tile_tokens,
    int k_dim, int total_rows, int intermediate, int active_cols, std::uint64_t stream_policy,
    std::uint64_t retained_policy) {
    using Tile             = Nvfp4MmaTile<TileN, KStep, Stages>;
    constexpr int kThreads = Tile::kThreads;
    constexpr int kWarps   = Tile::kWarps;
    constexpr int kKSeg    = Tile::kKSeg;
    constexpr int kKSub    = Tile::kKSub;
    const int tid          = threadIdx.x;
    const int k_base       = kt * KStep;
    const std::int64_t rstr = k_dim >> 1;

    // 1. Stage 128 rows x (KStep/2) bytes weight codes with L2 evict_first streaming hint
    for (int task = tid; task < 128 * kKSeg; task += kThreads) {
        const int row     = task / kKSeg;
        const int segment = task & (kKSeg - 1);
        const int wr = Gate ? (row0 + (row & 63) + (row >= 64 ? intermediate : 0)) : (row0 + row);
        const bool ok =
            (Gate ? (row0 + (row & 63) < intermediate) : (wr < total_rows)) &&
            (k_base + segment * 32 < k_dim);
        common::cp_async_cache_hint<Cache::cg>(
            &tile.w[stage][row][swizzle_k<KStep>(row, segment * 16)],
            mat.codes + static_cast<std::int64_t>(ok ? wr : 0) * rstr +
                (ok ? (k_base >> 1) + segment * 16 : 0),
            ok ? 16 : 0, stream_policy);
    }

    // 2. Stage 128 rows x (KStep/16) scale bytes (Swizzled cp.async or Csf32 warp decode)
    if constexpr (!IsCsf32) {
        if (!Gate && (row0 + 128 <= total_rows)) {
            // Down full 128-row tile: all 4 row-quads are contiguous 16B per sub-row in BlockScaleK16M128x4.
            for (int task = tid; task < kKSub * 32; task += kThreads) {
                const int sub_row = task & 31;
                const int k64     = task >> 5;
                const bool ok     = (k_base + k64 * 64 < k_dim);
                auto* dst = reinterpret_cast<std::uint8_t*>(tile.w_scales[stage]) + k64 * 512 +
                            sub_row * 16;
                const std::int64_t off =
                    ok ? common::nvfp4_scale_byte_offset(row0 + sub_row, (k_base >> 4) + k64 * 4,
                                                         k_dim)
                       : 0;
                common::cp_async_zfill<16, Cache::ca>(dst, mat.scales + off, ok ? 16 : 0);
            }
        } else {
            for (int task = tid; task < kKSub * 64; task += kThreads) {
                const int sub_row = task & 31;
                const int part    = (task >> 5) & 1;
                const int k64     = task >> 6;
                const int r_start = Gate ? (row0 + part * intermediate) : (row0 + part * 64);
                const int wr      = r_start + sub_row;
                const bool ok     = (Gate ? (row0 + sub_row < intermediate) : (wr < total_rows)) &&
                                (k_base + k64 * 64 < k_dim);
                auto* dst = reinterpret_cast<std::uint8_t*>(tile.w_scales[stage]) + k64 * 512 +
                            sub_row * 16 + part * 8;
                const std::int64_t off =
                    ok ? common::nvfp4_scale_byte_offset(wr, (k_base >> 4) + k64 * 4, k_dim) : 0;
                common::cp_async_zfill<8, Cache::ca>(dst, mat.scales + off, ok ? 8 : 0);
            }
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        // 8 * kKSub warp tasks: k64 in [0,kKSub), quad in [0,4), half in [0,2)
        for (int task = warp; task < kKSub * 8; task += kWarps) {
            const int half = task & 1;
            const int quad = (task >> 1) & 3;
            const int k64  = task >> 3;
            const int r32  = Gate ? (row0 + (quad >> 1) * intermediate + (quad & 1) * 32)
                                  : (row0 + quad * 32);
            const int col2 = (k_base >> 4) + k64 * 4 + half * 2;
            const bool ok  = (Gate ? (row0 + (quad & 1) * 32 < intermediate) : (r32 < total_rows)) &&
                            (col2 < (k_dim >> 4));
            auto* dst = reinterpret_cast<std::uint8_t*>(tile.w_scales[stage]) + k64 * 512 +
                        quad * 4 + half * 2;
            if (ok) {
                common::csf32_dev::decode_block_32x2_to_linear(
                    mat.csf, static_cast<unsigned>(r32), static_cast<unsigned>(col2), dst, 16U);
            } else {
                dst[lane * 16 + 0] = 0U;
                dst[lane * 16 + 1] = 0U;
            }
        }
    }

    // 3. Stage active_cols x (KStep/2) bytes input codes with L2 evict_last retained hint
    for (int task = tid; task < active_cols * kKSeg; task += kThreads) {
        const int col     = task / kKSeg;
        const int segment = task & (kKSeg - 1);
        const int src     = tile.sources[col];
        const bool ok     = (src >= 0) && (k_base + segment * 32 < k_dim);
        common::cp_async_cache_hint<Cache::ca>(
            &tile.x[stage][col][swizzle_k<KStep>(col, segment * 16)],
            x_codes + static_cast<std::int64_t>(ok ? src : 0) * rstr +
                (ok ? (k_base >> 1) + segment * 16 : 0),
            ok ? 16 : 0, retained_policy);
    }

    // 4. Stage active_cols x (KStep/16) input scale bytes
    if (x_scale_tile_tokens == 0 && (x_scale_stride & 7) == 0 &&
        (reinterpret_cast<std::uintptr_t>(x_scales) & 7U) == 0) {
        constexpr int kScale8 = KStep / 128;
        for (int task = tid; task < active_cols * kScale8; task += kThreads) {
            const int col  = task / kScale8;
            const int part = task & (kScale8 - 1);
            const int src  = tile.sources[col];
            const bool ok  = (src >= 0) && (k_base + part * 128 < k_dim);
            const std::int64_t off =
                ok ? (static_cast<std::int64_t>(src) * x_scale_stride + (k_base >> 4) + part * 8)
                   : 0;
            common::cp_async_zfill<8, Cache::ca>(&tile.x_scales[stage][col * kKSub + part * 2],
                                                 x_scales + off, ok ? 8 : 0);
        }
    } else {
        for (int task = tid; task < active_cols * kKSub; task += kThreads) {
            const int col  = task / kKSub;
            const int k64  = task & (kKSub - 1);
            const int src  = tile.sources[col];
            const bool ok  = (src >= 0) && (k_base + k64 * 64 < k_dim);
            std::int64_t off = 0;
            if (ok) {
                const int grp = (k_base >> 4) + k64 * 4;
                if (x_scale_tile_tokens > 0) {
                    const int tiles_per_plane = (k_dim >> 4) >> 4;
                    const int tok_tile        = src / x_scale_tile_tokens;
                    const int grp_tile        = grp >> 4;
                    off = static_cast<std::int64_t>(tok_tile * tiles_per_plane + grp_tile) *
                              (static_cast<std::int64_t>(x_scale_tile_tokens) << 4) +
                          static_cast<std::int64_t>(src - tok_tile * x_scale_tile_tokens) * 16 +
                          (grp & 15);
                } else {
                    off = static_cast<std::int64_t>(src) * x_scale_stride + grp;
                }
            }
            common::cp_async_zfill<4, Cache::ca>(&tile.x_scales[stage][col * kKSub + k64],
                                                 x_scales + off, ok ? 4 : 0);
        }
    }
    common::cp_commit();
}

template <int TileN, int KStep, int Stages, bool Gate, bool IsCsf32>
__device__ __forceinline__ void contract_nvfp4_tile(
    Nvfp4MmaTile<TileN, KStep, Stages>& tile, int row0, const ResolvedExpertMatrix& mat,
    const std::uint8_t* __restrict__ x_codes, const std::uint8_t* __restrict__ x_scales,
    int x_scale_stride, int x_scale_tile_tokens, int k_dim, int total_rows, int intermediate,
    int active_cols, std::uint64_t stream_policy, std::uint64_t retained_policy,
    float (&acc)[2][Nvfp4MmaTile<TileN, KStep, Stages>::kMmaCols][4]) {
    using Tile              = Nvfp4MmaTile<TileN, KStep, Stages>;
    constexpr int kWarpCols = Tile::kWarpCols;
    constexpr int kMmaCols  = Tile::kMmaCols;
    constexpr int kKSub     = Tile::kKSub;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int k_tiles       = (k_dim + KStep - 1) / KStep;

#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (s < k_tiles) {
            stage_nvfp4_tile<TileN, KStep, Stages, Gate, IsCsf32>(
                tile, s, s, row0, mat, x_codes, x_scales, x_scale_stride, x_scale_tile_tokens,
                k_dim, total_rows, intermediate, active_cols, stream_policy, retained_policy);
        } else {
            common::cp_commit();
        }
    }

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = (Stages == 1) ? 0 : (kt % Stages);
        common::cp_wait<Stages - 1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < kKSub; ++ki) {
            if (kt * KStep + ki * 64 >= k_dim) { break; }
            unsigned a[2][4];
            unsigned as[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int row_base = Gate ? (warp_m * 16 + m * 64) : (warp_m * 32 + m * 16);
                const int r_ld     = row_base + (lane & 7) + (((lane >> 3) & 1) * 8);
                const int c_ld     = ki * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(
                    a[m][0], a[m][1], a[m][2], a[m][3],
                    common::smem_addr(&tile.w[st][r_ld][swizzle_k<KStep>(r_ld, c_ld)]));
                const int sr = row_base + ((lane & 1) << 3) + (lane >> 2);
                as[m]        = tile.w_scales[st][ki * 128 + (sr & 31) * 4 + (sr >> 5)];
            }
#pragma unroll
            for (int n = 0; n < kMmaCols; ++n) {
                const int col0 = warp_n * kWarpCols + n * 8;
                if (col0 >= active_cols) { continue; }
                const int r_ld = col0 + (lane & 7);
                const int c_ld = ki * 32 + ((lane >> 3) & 1) * 16;
                unsigned b[2];
                common::ldmatrix_x2(
                    b[0], b[1],
                    common::smem_addr(&tile.x[st][r_ld][swizzle_k<KStep>(r_ld, c_ld)]));
                const unsigned bs = tile.x_scales[st][(col0 + (lane >> 2)) * kKSub + ki];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    common::mma_nvfp4_e4m3(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                           a[m][0], a[m][1], a[m][2], a[m][3], b[0], b[1], as[m],
                                           bs);
                }
            }
        }
        __syncthreads();

        const int next = kt + Stages;
        if (next < k_tiles) {
            stage_nvfp4_tile<TileN, KStep, Stages, Gate, IsCsf32>(
                tile, st, next, row0, mat, x_codes, x_scales, x_scale_stride, x_scale_tile_tokens,
                k_dim, total_rows, intermediate, active_cols, stream_policy, retained_policy);
        } else {
            common::cp_commit();
        }
    }
    common::cp_wait<0>();
}


template <int TileN, int KStep, int Stages, bool IsCsf32, class Act>
__global__ __launch_bounds__(Nvfp4MmaTile<TileN, KStep, Stages>::kThreads,
                             Nvfp4MmaTile<TileN, KStep, Stages>::kMinBlks) void
nvfp4_grouped_gate_up_mma_kernel(const std::uint8_t* __restrict__ x_codes,
                                 const std::uint8_t* __restrict__ x_scales, int x_scale_stride,
                                 int x_scale_tile_tokens, bool per_assignment,
                                 ExpertMatrixDeviceView gu_bank,
                                 float in_quant_div, ExpertActivationCalibration cal,
                                 GroupedRoutingBuffers grp, Act act,
                                 std::uint8_t* __restrict__ mid_codes,
                                 std::uint8_t* __restrict__ mid_scales, int mid_scale_stride,
                                 bool is_mul, int hidden, int intermediate) {
    using Tile = Nvfp4MmaTile<TileN, KStep, Stages>;
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    auto& tile              = *reinterpret_cast<Tile*>(smem_raw);
    constexpr int kThreads  = Tile::kThreads;
    constexpr int kWarpCols = Tile::kWarpCols;
    constexpr int kMmaCols  = Tile::kMmaCols;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp & 3;
    const int warp_n   = (TileN >= 64) ? (warp >> 2) : 0;
    const int num_jobs = grp.select_jobs();
    const int r_tiles  = (intermediate + 63) / 64;
    const int total    = num_jobs * r_tiles;

    const std::uint64_t stream_pol   = common::l2_streaming_policy();
    const std::uint64_t retained_pol = common::l2_retained_policy();

    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        const int job    = task / r_tiles;
        const int r_tile = task % r_tiles;
        const int row0   = r_tile * 64;
        const int expert = grp.job_experts[job];
        const int start  = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(gu_bank, expert);

        if (!mat.valid) {
            const int grps_tile = min(64, intermediate - row0) >> 4;
            for (int idx = tid; idx < count * grps_tile; idx += kThreads) {
                const int c      = idx / grps_tile;
                const int g      = idx % grps_tile;
                const int packed = start + c;
                const int feat   = row0 + (g << 4);
                *reinterpret_cast<uint2*>(mid_codes +
                                          static_cast<std::int64_t>(packed) * (intermediate >> 1) +
                                          (feat >> 1)) = make_uint2(0U, 0U);
                auto* srow = mid_scales + static_cast<std::int64_t>(packed) * mid_scale_stride;
                srow[feat >> 4] = 0U;
                if (feat + 16 == intermediate) {
                    for (int p = (intermediate >> 4); p < mid_scale_stride; ++p) { srow[p] = 0U; }
                }
            }
            __syncthreads();
            continue;
        }

        if (tid < TileN) {
            tile.sources[tid] = tid >= count ? -1
                                : per_assignment ? start + tid : grp.sorted_tokens[start + tid];
        }
        __syncthreads();

        float acc[2][kMmaCols][4] = {};
        contract_nvfp4_tile<TileN, KStep, Stages, true, IsCsf32>(
            tile, row0, mat, x_codes, x_scales, x_scale_stride, x_scale_tile_tokens, hidden,
            2 * intermediate, intermediate, count, stream_pol, retained_pol, acc);

        const float in_div   = resolve_gate_up_input_divisor(in_quant_div, cal, expert);
        const float prod_div = resolve_activation_divisor(cal, true, expert);
        const float alpha = nvfp4_alpha(in_div, mat.matrix_scale, is_mul);
        const int feat_base = row0 + warp_m * 16;

#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int c      = col_pair + t;
                const int packed = (c < count) ? (start + c) : -1;
                float lo = 0.0F, hi = 0.0F;
                if (packed >= 0) {
                    lo = act(acc[0][n][t] * alpha, acc[1][n][t] * alpha);
                    hi = act(acc[0][n][t + 2] * alpha, acc[1][n][t + 2] * alpha);
                }
                store_product_nvfp4(lo, hi, prod_div, mid_codes, mid_scales, mid_scale_stride,
                                    intermediate, packed, feat_base);
            }
        }
        __syncthreads();
    }
}

template <int TileN, int KStep, int Stages, bool Atomic, bool IsCsf32>
__global__ __launch_bounds__(Nvfp4MmaTile<TileN, KStep, Stages>::kThreads,
                             Nvfp4MmaTile<TileN, KStep, Stages>::kMinBlks) void
nvfp4_grouped_down_mma_kernel(const std::uint8_t* __restrict__ mid_codes,
                              const std::uint8_t* __restrict__ mid_scales, int mid_scale_stride,
                              ExpertMatrixDeviceView dn_bank, ExpertActivationCalibration cal,
                              GroupedRoutingBuffers grp, float* __restrict__ dst_buf, bool is_mul,
                              int hidden, int intermediate, int down_row_window) {
    using Tile = Nvfp4MmaTile<TileN, KStep, Stages>;
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    auto& tile              = *reinterpret_cast<Tile*>(smem_raw);
    constexpr int kThreads  = Tile::kThreads;
    constexpr int kWarpCols = Tile::kWarpCols;
    constexpr int kMmaCols  = Tile::kMmaCols;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp & 3;
    const int warp_n   = (TileN >= 64) ? (warp >> 2) : 0;
    const int num_jobs = grp.select_jobs();
    const int r_tiles  = (hidden + 127) / 128;
    const int total    = num_jobs * r_tiles;

    const std::uint64_t stream_pol   = common::l2_streaming_policy();
    const std::uint64_t retained_pol = common::l2_retained_policy();

    const int full_wins =
        (down_row_window > 0 && down_row_window < r_tiles) ? (r_tiles / down_row_window) : 0;
    const int full_tasks = full_wins * down_row_window * num_jobs;
    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        int job    = 0;
        int r_tile = 0;
        if (full_wins > 0) {
            if (task < full_tasks) {
                const int w_size = num_jobs * down_row_window;
                const int w_idx  = task / w_size;
                const int rem    = task - w_idx * w_size;
                job              = rem / down_row_window;
                r_tile           = w_idx * down_row_window + (rem - job * down_row_window);
            } else {
                const int rem    = task - full_tasks;
                const int last_w = r_tiles - full_wins * down_row_window;
                job              = rem / last_w;
                r_tile           = full_wins * down_row_window + (rem - job * last_w);
            }
        } else {
            job    = task / r_tiles;
            r_tile = task % r_tiles;
        }
        const int row0   = r_tile * 128;
        const int expert = grp.job_experts[job];
        const int start  = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(dn_bank, expert);

        if (!mat.valid) {
            if constexpr (!Atomic) {
                const int rows_tile = min(128, hidden - row0);
                for (int idx = tid; idx < count * rows_tile; idx += kThreads) {
                    const int c = idx / rows_tile;
                    const int r = row0 + (idx % rows_tile);
                    const int a = grp.sorted_assign[start + c];
                    dst_buf[static_cast<std::int64_t>(a) * hidden + r] = 0.0F;
                }
            }
            __syncthreads();
            continue;
        }

        if (tid < TileN) {
            if (tid < count) {
                tile.sources[tid] = start + tid; // mid_codes is packed-indexed!
                tile.dst_idx[tid] = Atomic ? grp.sorted_tokens[start + tid]
                                           : grp.sorted_assign[start + tid];
                tile.weights[tid] = grp.sorted_weights[start + tid];
            } else {
                tile.sources[tid] = -1;
                tile.dst_idx[tid] = -1;
                tile.weights[tid] = 0.0F;
            }
        }
        __syncthreads();

        float acc[2][kMmaCols][4] = {};
        contract_nvfp4_tile<TileN, KStep, Stages, false, IsCsf32>(
            tile, row0, mat, mid_codes, mid_scales, mid_scale_stride, 0, intermediate, hidden,
            intermediate, count, stream_pol, retained_pol, acc);

        const float in_div = resolve_activation_divisor(cal, true, expert);
        const Nvfp4RouteScale route_scale(in_div, mat.matrix_scale, is_mul);

        if constexpr (Atomic) {
            if ((hidden & 3) == 0) {
#pragma unroll
                for (int n = 0; n < kMmaCols; ++n) {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const auto quad = common::mma_row_quad(make_float4(
                            acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]));
                        const int c      = warp_n * kWarpCols + n * 8 + quad.column;
                        const int hr     = row0 + warp_m * 32 + m * 16 + quad.row;
                        if (c < count && hr < hidden) {
                            const float sc = route_scale(tile.weights[c]);
                            red_global_add_v4(
                                dst_buf + static_cast<std::int64_t>(tile.dst_idx[c]) * hidden + hr,
                                quad.values.x * sc, quad.values.y * sc, quad.values.z * sc,
                                quad.values.w * sc);
                        }
                    }
                }
                __syncthreads();
                continue;
            }
        }

#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int c        = col_pair + t;
                if (c >= count) { continue; }
                const float scale = route_scale(tile.weights[c]);
                float* dst_row = dst_buf + static_cast<std::int64_t>(tile.dst_idx[c]) * hidden;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int hr = row0 + warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                        if (hr < hidden) {
                            const float raw = acc[m][n][t + 2 * half];
                            const float v = raw * scale;
                            if constexpr (Atomic) {
                                red_global_add_f32(dst_row + hr, v);
                            } else {
                                dst_row[hr] = v;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Shared expert MMA kernels (single dense NVFP4/NVFP4_MUL expert, Swizzled or Csf32)
template <int TileN, bool IsCsf32, class Act>
__global__ __launch_bounds__(Nvfp4MmaTile<TileN, 128, 2>::kThreads, 2) void
nvfp4_shared_gate_up_mma_kernel(const std::uint8_t* __restrict__ x_codes,
                                const std::uint8_t* __restrict__ x_scales, int x_scale_stride,
                                ExpertMatrixDeviceView gu_single, float weight_scale, bool is_mul,
                                float gu_in_div, float dn_in_div, DeviceValidity validity, Act act,
                                std::uint8_t* __restrict__ mid_codes,
                                std::uint8_t* __restrict__ mid_scales, int mid_scale_stride,
                                int hidden, int intermediate, int tokens) {
    __shared__ Nvfp4MmaTile<TileN, 128, 2> tile;
    constexpr int kWarpCols = Nvfp4MmaTile<TileN, 128, 2>::kWarpCols;
    constexpr int kMmaCols  = Nvfp4MmaTile<TileN, 128, 2>::kMmaCols;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp & 3;
    const int warp_n = (TileN >= 64) ? (warp >> 2) : 0;
    const int row0   = blockIdx.x * 64;
    const int t0     = blockIdx.y * TileN;
    const int count  = min(TileN, tokens - t0);
    if (count <= 0) { return; }

    const auto mat = resolve_expert_matrix(gu_single, 0);
    if (tid < TileN) {
        const int tok     = t0 + tid;
        tile.sources[tid] = (tid < count && validity.is_valid(tok, tokens)) ? tok : -1;
    }
    __syncthreads();

    float acc[2][kMmaCols][4] = {};
    contract_nvfp4_tile<TileN, 128, 2, true, IsCsf32>(
        tile, row0, mat, x_codes, x_scales, x_scale_stride, 0, hidden, 2 * intermediate,
        intermediate, count, common::l2_streaming_policy(), common::l2_retained_policy(), acc);

    const float alpha = nvfp4_alpha(gu_in_div, weight_scale, is_mul);
    const int feat_base = row0 + warp_m * 16;

#pragma unroll
    for (int n = 0; n < kMmaCols; ++n) {
        const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c   = col_pair + t;
            const int tok = (c < count) ? (t0 + c) : -1;
            const bool ok = (tok >= 0) && (tile.sources[c] >= 0);
            const float lo =
                ok ? act(acc[0][n][t] * alpha,
                         acc[1][n][t] * alpha)
                   : 0.0F;
            const float hi =
                ok ? act(acc[0][n][t + 2] * alpha,
                         acc[1][n][t + 2] * alpha)
                   : 0.0F;
            store_product_nvfp4(lo, hi, dn_in_div, mid_codes, mid_scales, mid_scale_stride,
                                intermediate, tok, feat_base);
        }
    }
}

template <int TileN, bool IsCsf32>
__global__ __launch_bounds__(Nvfp4MmaTile<TileN, 128, 2>::kThreads, 2) void
nvfp4_shared_down_mma_kernel(const std::uint8_t* __restrict__ mid_codes,
                             const std::uint8_t* __restrict__ mid_scales, int mid_scale_stride,
                             ExpertMatrixDeviceView dn_single, float weight_scale, bool is_mul,
                             float dn_in_div, DeviceValidity validity,
                             __nv_bfloat16* __restrict__ out_bf16, int hidden, int intermediate,
                             int tokens) {
    __shared__ Nvfp4MmaTile<TileN, 128, 2> tile;
    constexpr int kWarpCols = Nvfp4MmaTile<TileN, 128, 2>::kWarpCols;
    constexpr int kMmaCols  = Nvfp4MmaTile<TileN, 128, 2>::kMmaCols;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp & 3;
    const int warp_n = (TileN >= 64) ? (warp >> 2) : 0;
    const int row0   = blockIdx.x * 128;
    const int t0     = blockIdx.y * TileN;
    const int count  = min(TileN, tokens - t0);
    if (count <= 0) { return; }

    const auto mat = resolve_expert_matrix(dn_single, 0);
    if (tid < TileN) {
        const int tok     = t0 + tid;
        tile.sources[tid] = (tid < count && validity.is_valid(tok, tokens)) ? tok : -1;
    }
    __syncthreads();

    float acc[2][kMmaCols][4] = {};
    contract_nvfp4_tile<TileN, 128, 2, false, IsCsf32>(
        tile, row0, mat, mid_codes, mid_scales, mid_scale_stride, 0, intermediate, hidden,
        intermediate, count, common::l2_streaming_policy(), common::l2_retained_policy(), acc);

    const float alpha = nvfp4_alpha(dn_in_div, weight_scale, is_mul);

#pragma unroll
    for (int n = 0; n < kMmaCols; ++n) {
        const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = col_pair + t;
            if (c >= count || tile.sources[c] < 0) { continue; }
            const int tok = tile.sources[c];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int hr = row0 + warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                    if (hr < hidden) {
                        out_bf16[static_cast<std::int64_t>(tok) * hidden + hr] =
                            __float2bfloat16_rn(
                                acc[m][n][t + 2 * half] * alpha);
                    }
                }
            }
        }
    }
}

template <class Fn>
void dispatch_tile_n(int tile_n, Fn&& fn) {
    if (tile_n >= 128) {
        fn.template operator()<128>();
    } else if (tile_n >= 64) {
        fn.template operator()<64>();
    } else if (tile_n >= 32) {
        fn.template operator()<32>();
    } else if (tile_n >= 16) {
        fn.template operator()<16>();
    } else {
        fn.template operator()<8>();
    }
}

template <class Fn>
void dispatch_bool(bool v, Fn&& fn) {
    if (v) {
        fn.template operator()<true>();
    } else {
        fn.template operator()<false>();
    }
}

} // namespace

void launch_nvfp4_quantize_assignments(const __nv_bfloat16* x, int tokens, int hidden, int top_k,
                                       const std::int32_t* route_ids, ExpertActivationCalibration cal,
                                       const Nvfp4MoeScratch& scratch, int scale_stride,
                                       bool zero_routed_sum, cudaStream_t stream);

void launch_nvfp4_grouped_mma(const __nv_bfloat16* x_bf16, const std::uint8_t* preq_codes,
                              const std::uint8_t* preq_scales, std::int32_t preq_scale_stride,
                              std::int32_t preq_scale_tile_tokens, float preq_divisor,
                              std::int32_t tokens, const RoutedMoeSpec& spec,
                              const MoeExpertsView& experts, const std::int32_t* route_ids,
                              const float* route_weights, DeviceSubset subset,
                              DeviceValidity validity, MoeHitCounter hit_counter,
                              const __nv_bfloat16* shared_out, const float* shared_coeff,
                              const void* residual, void* out, DType out_dtype,
                              MoeEpilogue epilogue, const Nvfp4MoeScratch& scratch, int sm_count,
                              std::size_t l2_bytes, int grouped_waves_per_sm,
                              int tma_min_avg_load, bool compact_sm_schedule, int tile_n,
                              bool use_atomic, int dev, cudaStream_t stream,
                              cudaEvent_t shared_ready_event, bool wait_route_pdl,
                              bool skip_finalize, bool routed_sum_already_zeroed) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const std::int32_t K = spec.top_k;
    const std::int32_t E = spec.experts;

    const bool per_assignment = per_assignment_input(experts.calibration);
    int tma_cols = select_nvfp4_tma_cols(spec, experts.bank, preq_scale_tile_tokens, tokens,
                                         use_atomic, tma_min_avg_load, compact_sm_schedule);
    if (tma_cols == 256 && !per_assignment) { tma_cols = tokens > 64 ? 128 : 0; }
    const bool use_tma = (tma_cols > 0);
    const int eff_tile_n =
        use_tma ? tma_cols
                : ((tile_n >= 128)
                       ? 128
                       : (tile_n >= 64 ? 64 : (tile_n >= 32 ? 32 : (tile_n >= 16 ? 16 : 8))));
    const bool gu_csf = (experts.bank.gate_up.layout == QuantLayout::Csf32);
    const bool dn_csf = (experts.bank.down.layout == QuantLayout::Csf32);

    auto tiles = tma_cols == 256 ? ExpertTiles{{0, 16, 64, 128, 1024}, {2, 16, 64, 128, 128, 1024}}
                                 : kQuantTiles;
    if (compact_sm_schedule && !gu_csf && !dn_csf) {
        // A single tile for a medium-load expert can read the original
        // activations directly, without the gather for a dense TMA stream.
        tiles = ExpertTiles{{8, 16, 32, 64, 128}, {8, 16, 32, 64, 128, 128}};
    }
    // One warp covers two K16 groups in each lane. Bound the full-K
    // compressed scale tile to 16 KiB per CTA.
    if (gu_csf && dn_csf && per_assignment &&
        spec.ffn.activation.kind == MoeActivationKind::ClampedSwiGlu && H % 1024 == 0 &&
        I % 1024 == 0 && H <= 4096 && I <= 4096) {
        tiles.upper[0] = 2;
    }
    // When all possible assignments fit into the first bucket, grouping
    // can publish its jobs directly, without a second scan or an empty launch.
    const int first      = tiles.upper[0] ? 0 : 1;
    const bool single    = compact_sm_schedule && tokens <= tiles.upper[first];
    const bool split     = compact_sm_schedule && first == 0 && !single && tokens <= tiles.upper[1];
    const int group_cols = compact_sm_schedule ? (single ? tiles.columns[first] : 0) : eff_tile_n;
    const bool need_input_quant = !per_assignment && (!preq_codes || !preq_scales);
    const bool grp_armed_pdl    = launch_moe_grouping(
        route_ids, route_weights, tokens, E, K, group_cols, subset, validity, hit_counter,
        scratch.grp, stream, wait_route_pdl, need_input_quant, split ? &tiles : nullptr);

    const std::uint8_t* in_codes  = preq_codes;
    const std::uint8_t* in_scales = preq_scales;
    std::int32_t in_scale_stride  = preq_scale_stride;
    std::int32_t in_scale_tile_t  = (in_codes && in_scales) ? preq_scale_tile_tokens : 0;
    const float in_quant_div =
        (in_codes && in_scales && preq_divisor > 0.0F) ? preq_divisor : 0.0F;

    const bool fuse_zero_in_quant =
        use_atomic && !routed_sum_already_zeroed && (!in_codes || !in_scales);
    const bool sum_is_zeroed = routed_sum_already_zeroed || fuse_zero_in_quant;
    if (per_assignment) {
        in_scale_stride = static_cast<int>(common::nvfp4_sorted_scale_stride(H));
        launch_nvfp4_quantize_assignments(x_bf16, tokens, H, K, route_ids, experts.calibration,
                                          scratch, in_scale_stride, fuse_zero_in_quant, stream);
        in_codes  = scratch.gathered_codes;
        in_scales = scratch.gathered_scales;
    } else if (!in_codes || !in_scales) {
        in_scale_stride = ((H >> 4) + 7) & ~7;
        launch_nvfp4_quantize_input(x_bf16, tokens, H, in_quant_div, experts.calibration, validity,
                                    scratch.in_codes, scratch.in_scales, in_scale_stride,
                                    fuse_zero_in_quant ? scratch.routed_sum : nullptr, stream,
                                    grp_armed_pdl);
        in_codes  = scratch.in_codes;
        in_scales = scratch.in_scales;
    }

    const std::int32_t mid_scale_stride = ((I >> 4) + 15) & ~15;
    const bool gu_mul                   = (spec.ffn.gate_up_qtype == QType::NVFP4_MUL);
    const bool dn_mul                   = (spec.ffn.down_qtype == QType::NVFP4_MUL);
    if (compact_sm_schedule && !single && !split) {
        launch_expert_tiles(scratch.grp, E, tiles, stream);
    }
    if (use_atomic && !sum_is_zeroed) {
        launch_zero_fp32_buffer(scratch.routed_sum, static_cast<std::size_t>(tokens) * H, stream);
    }
    for_each_quant_tile(
        scratch.grp, tokens, group_cols, compact_sm_schedule && !single,
        [&](GroupedRoutingBuffers grp, int width) {
            if (width == 2) {
                const ClampedSwiGluAct act{spec.ffn.activation.clamp_limit};
                const int blocks = sm_count * (I < H / 2 ? 8 : 6);
                const auto launch = [&]<int Hidden, int Intermediate>() {
                    csf_pair::contract<true, Hidden, Intermediate><<<blocks, 256, H * 4, stream>>>(
                        in_codes, in_scales, experts.bank.gate_up, experts.calibration, grp,
                        scratch.mid_codes, scratch.mid_scales, nullptr, act, H, I);
                    CUDA_CHECK(cudaGetLastError());
                    csf_pair::contract<false, Hidden, Intermediate><<<blocks, 256, I * 4, stream>>>(
                        scratch.mid_codes, scratch.mid_scales, experts.bank.down, experts.calibration,
                        grp, nullptr, nullptr, scratch.routed_sum, act, H, I);
                    CUDA_CHECK(cudaGetLastError());
                };
                if (H == 4096 && I == 2048)
                    launch.template operator()<4096, 2048>();
                else if (H == 4096 && I == 1024)
                    launch.template operator()<4096, 1024>();
                else
                    launch.template operator()<0, 0>();
                return;
            }
            if (use_tma && (tma_cols == 256 ||
                            (compact_sm_schedule ? grp.bucket == kDenseBucket : width == tma_cols))) {
                return;
            }
            const bool small_sm = compact_sm_schedule;
            const std::int64_t avg_load =
                (static_cast<std::int64_t>(tokens) * K) / std::max<std::int32_t>(1, E);
            const int max_jobs = std::min(tokens * K, (tokens * K) / width + E);

            const bool full_wave = tokens * K >= sm_count * width;
            // When a wider bucket is reachable and even all assignments cannot
            // fill a wave of 32-column tiles, keep two resident CTAs per SM.
            const bool shallow = width == 32 && tokens > width && !full_wave;

            int dn_row_win = 0;
            if (use_atomic && l2_bytes > 0) {
                const std::size_t sum_b = static_cast<std::size_t>(tokens) * H * sizeof(float);
                if (sum_b > (l2_bytes / 2U)) {
                    if (small_sm) {
                        // Sweep up to four row tiles while the FP32 destinations fit
                        // in a third of L2. Adjacent tiles reuse the packed product.
                        const auto tile_b = std::size_t(tokens) * 128 * sizeof(float);
                        const auto product_bytes = std::size_t(tokens) * K * (I / 16) * 9;
                        dn_row_win = (width == 32 || product_bytes > (2 * l2_bytes / 3))
                                         ? std::clamp(int(l2_bytes / (3 * tile_b)), 1, 4)
                                         : 1;
                    } else {
                        const int dn_r_tiles = (H + 127) / 128;
                        const std::size_t tile_b =
                            static_cast<std::size_t>(tokens) * 128U * sizeof(float);
                        const std::size_t budget =
                            (sum_b > l2_bytes) ? (l2_bytes / 8U) : (l2_bytes / 6U);
                        const std::size_t target = std::max<std::size_t>(budget, tile_b);
                        dn_row_win =
                            std::clamp(static_cast<int>(target / std::max<std::size_t>(tile_b, 1U)),
                                       1, dn_r_tiles);
                    }
                } else if (small_sm && !dn_csf && width == 32 && full_wave) {
                    // The three-stage tile occupies one CTA per SM. With a wave of
                    // packed tiles and a cacheable sum, reuse each product across
                    // four row tiles before advancing to the next expert.
                    dn_row_win = 4;
                }
            }

            int gu_cap = std::max(sm_count * std::max(grouped_waves_per_sm, 1), 64);
            int dn_cap = gu_cap;
            if (small_sm) {
                if (width >= 64) {
                    gu_cap = sm_count * (width >= 128 ? 2 : 4);
                    dn_cap = sm_count * (dn_row_win > 0 ? 2 : 4);
                } else {
                    const int q = (avg_load >= 1) ? 12 : 6;
                    gu_cap      = sm_count * q;
                    // Keep persistent workers close in the same output window.
                    // Long queues cross windows before the other routes accumulate.
                    dn_cap = sm_count * (width == 32 && dn_row_win ? 2 : q);
                }
            }
            const int gu_blocks = std::max(1, std::min(max_jobs * ((I + 63) / 64), gu_cap));
            const int dn_blocks = std::max(1, std::min(max_jobs * ((H + 127) / 128), dn_cap));

            dispatch_tile_n(width, [&]<int TN>() {
                dispatch_bool(gu_csf, [&]<bool IsCsf>() {
                    dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                        auto run_gu = [&]<int KStep, int Stages>() {
                            using Tile          = Nvfp4MmaTile<TN, KStep, Stages>;
                            constexpr int kSmem = static_cast<int>(sizeof(Tile));
                            constexpr auto k =
                                nvfp4_grouped_gate_up_mma_kernel<TN, KStep, Stages, IsCsf,
                                                                 decltype(act)>;
                            if constexpr (kSmem > 48 * 1024) {
                                common::prepare_shared<kSmem, k>(dev);
                            }
                            k<<<gu_blocks, Tile::kThreads, kSmem, stream>>>(
                                in_codes, in_scales, in_scale_stride, in_scale_tile_t,
                                per_assignment, experts.bank.gate_up, in_quant_div,
                                experts.calibration, grp, act, scratch.mid_codes,
                                scratch.mid_scales, mid_scale_stride, gu_mul, H, I);
                        };
                        if (small_sm && !IsCsf) {
                            if constexpr (TN >= 64) {
                                run_gu.template operator()<256, 1>();
                            } else if (shallow) {
                                run_gu.template operator()<256, 2>();
                            } else {
                                run_gu.template operator()<256, 3>();
                            }
                        } else if (!IsCsf && TN <= 32) {
                            run_gu.template operator()<256, 2>();
                        } else {
                            run_gu.template operator()<128, 2>();
                        }
                    });
                });
            });
            CUDA_CHECK(cudaGetLastError());

            dispatch_tile_n(width, [&]<int TN>() {
                dispatch_bool(use_atomic, [&]<bool Atomic>() {
                    dispatch_bool(dn_csf, [&]<bool IsCsf>() {
                        auto run_dn = [&]<int KStep, int Stages>() {
                            using Tile          = Nvfp4MmaTile<TN, KStep, Stages>;
                            constexpr int kSmem = static_cast<int>(sizeof(Tile));
                            constexpr auto k =
                                nvfp4_grouped_down_mma_kernel<TN, KStep, Stages, Atomic, IsCsf>;
                            if constexpr (kSmem > 48 * 1024) {
                                common::prepare_shared<kSmem, k>(dev);
                            }
                            k<<<dn_blocks, Tile::kThreads, kSmem, stream>>>(
                                scratch.mid_codes, scratch.mid_scales, mid_scale_stride,
                                experts.bank.down, experts.calibration, grp,
                                use_atomic ? scratch.routed_sum : scratch.contributions, dn_mul, H,
                                I, dn_row_win);
                        };
                        if (small_sm && !IsCsf) {
                            if constexpr (TN >= 64) {
                                run_dn.template operator()<256, 1>();
                            } else if (shallow) {
                                run_dn.template operator()<256, 2>();
                            } else {
                                run_dn.template operator()<256, 3>();
                            }
                        } else if (!IsCsf && TN <= 32) {
                            run_dn.template operator()<256, 2>();
                        } else {
                            run_dn.template operator()<128, 2>();
                        }
                    });
                });
            });
            CUDA_CHECK(cudaGetLastError());
        },
        tiles);
    if (use_tma) {
        auto dense = scratch;
        if (compact_sm_schedule && !single) { dense.grp.bucket = kDenseBucket; }
        launch_nvfp4_tma_grouped_pair(in_codes, in_scales, in_scale_stride, in_quant_div,
                                      mid_scale_stride, tokens, spec, experts, dense, tiles, tma_cols,
                                      sm_count, l2_bytes, dev, stream, true);
    }
    if (shared_ready_event != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready_event, 0));
    }

    if (use_atomic) {
        if (!skip_finalize) {
            launch_finalize_routed_sum(scratch.routed_sum, shared_out, shared_coeff, residual, out,
                                       out_dtype, epilogue, validity, H, tokens, stream);
        }
    } else {
        launch_combine_contributions(scratch.contributions, route_ids, nullptr, subset,
                                     shared_out, shared_coeff, residual, out, out_dtype, epilogue,
                                     validity, H, tokens, K, stream);
    }
}

void launch_nvfp4_shared_expert(const __nv_bfloat16* x, std::int32_t tokens,
                                const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                DeviceValidity validity, float* mid_fp32, std::uint8_t* in_codes,
                                std::uint8_t* in_scales, std::uint8_t* mid_codes,
                                std::uint8_t* mid_scales, __nv_bfloat16* out_bf16,
                                int small_t_limit, cudaStream_t stream) {
    const std::int32_t H = spec.hidden;
    const std::int32_t I = spec.intermediate;
    const auto gu_view   = single_weight_as_expert_view(weights.gate_up);
    const auto dn_view   = single_weight_as_expert_view(weights.down);
    const bool gu_mul    = (spec.gate_up_qtype == QType::NVFP4_MUL);
    const bool dn_mul    = (spec.down_qtype == QType::NVFP4_MUL);
    const bool gu_csf    = (gu_view.layout == QuantLayout::Csf32);
    const bool dn_csf    = (dn_view.layout == QuantLayout::Csf32);

    if (tokens <= small_t_limit && mid_fp32 != nullptr) {
        launch_nvfp4_shared_decode_internal(x, tokens, spec, weights, validity, mid_fp32, out_bf16,
                                            stream);
        return;
    }

    const std::int32_t in_scale_stride  = ((H >> 4) + 7) & ~7;
    const std::int32_t mid_scale_stride = ((I >> 4) + 7) & ~7;
    const float gu_div = weights.gate_up.input_scale > 0.0F ? weights.gate_up.input_scale : 1.0F;
    const float dn_div = weights.down.input_scale > 0.0F ? weights.down.input_scale : 1.0F;

    launch_nvfp4_quantize_input(x, tokens, H, gu_div, ExpertActivationCalibration{}, validity,
                                in_codes, in_scales, in_scale_stride, nullptr, stream);

    const float gu_ws = weights.gate_up.weight_scale > 0.0F ? weights.gate_up.weight_scale : 1.0F;
    const float dn_ws = weights.down.weight_scale > 0.0F ? weights.down.weight_scale : 1.0F;
    auto run_shared = [&]<int TN>() {
        const dim3 gu_grid((I + 63) / 64, (tokens + TN - 1) / TN);
        const dim3 dn_grid((H + 127) / 128, (tokens + TN - 1) / TN);
        dispatch_bool(gu_csf, [&]<bool IsCsf>() {
            dispatch_moe_activation(spec.activation, [&](auto act) {
                nvfp4_shared_gate_up_mma_kernel<TN, IsCsf>
                    <<<gu_grid, Nvfp4MmaTile<TN, 128, 2>::kThreads, 0, stream>>>(
                        in_codes, in_scales, in_scale_stride, gu_view, gu_ws, gu_mul, gu_div,
                        dn_div, validity, act, mid_codes, mid_scales, mid_scale_stride, H, I,
                        tokens);
            });
        });
        CUDA_CHECK(cudaGetLastError());
        dispatch_bool(dn_csf, [&]<bool IsCsf>() {
            nvfp4_shared_down_mma_kernel<TN, IsCsf>
                <<<dn_grid, Nvfp4MmaTile<TN, 128, 2>::kThreads, 0, stream>>>(
                    mid_codes, mid_scales, mid_scale_stride, dn_view, dn_ws, dn_mul, dn_div,
                    validity, out_bf16, H, I, tokens);
        });
        CUDA_CHECK(cudaGetLastError());
    };
    if (tokens >= 48) {
        run_shared.template operator()<64>();
    } else {
        run_shared.template operator()<32>();
    }
}

} // namespace ninfer::ops::sm12x::moe
