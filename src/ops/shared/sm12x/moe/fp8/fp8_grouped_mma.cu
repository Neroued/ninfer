#include "shared/sm12x/moe/fp8/launch.h"

#include "common/moe/planner.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::sm12x::moe {
namespace {

constexpr int kKStep  = 128;
constexpr int kStages = 2;

__device__ __forceinline__ int swizzle_128b(int row, int byte_col) {
    return byte_col ^ ((row & 7) << 4);
}

// Quantizes BF16 x [H, T] -> FP8 per-64-K FP32 scales (is_mxfp8=false) OR MXFP8 per-32-K UE8M0 scales (is_mxfp8=true).
__global__ void fp8_quantize_input_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t tokens,
                                          std::int32_t hidden, bool is_mxfp8,
                                          DeviceValidity validity,
                                          std::uint8_t* __restrict__ out_codes,
                                          void* __restrict__ out_scales,
                                          float* __restrict__ zero_routed_sum) {
    const std::int64_t gtid   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    if (zero_routed_sum) {
        const std::int64_t total_v4 = (static_cast<std::int64_t>(tokens) * hidden) >> 2;
        auto* dst4                  = reinterpret_cast<float4*>(zero_routed_sum);
        for (std::int64_t i = gtid; i < total_v4; i += stride) {
            dst4[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
    }

    const int lane                = threadIdx.x & 31;
    const std::int64_t warp_id    = gtid >> 5;
    const std::int64_t warp_count = stride >> 5;

    if (is_mxfp8) {
        const std::int32_t grps = hidden >> 5; // 32-element groups
        const std::int64_t total_grps = static_cast<std::int64_t>(tokens) * grps;
        auto* s_u8                    = static_cast<std::uint8_t*>(out_scales);
        for (std::int64_t idx = warp_id; idx < total_grps; idx += warp_count) {
            const auto t = static_cast<std::int32_t>(idx / grps);
            const auto g = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * grps);
            const std::int64_t off = static_cast<std::int64_t>(t) * hidden + (g << 5) + lane;
            if (validity.is_valid(t, tokens)) {
                const float v    = __bfloat162float(x[off]);
                const float amax = common::warp_max(fabsf(v));
                const auto sc    = common::fp8_ue8m0_scale(amax);
                out_codes[off]   = common::fp8_quant_code(v, sc.inverse_scale);
                if (lane == 0) { s_u8[idx] = sc.scale; }
            } else {
                out_codes[off] = 0U;
                if (lane == 0) { s_u8[idx] = 127U; }
            }
        }
    } else {
        const std::int32_t grps = hidden >> 6; // 64-element groups (2 elems per lane)
        const std::int64_t total_grps = static_cast<std::int64_t>(tokens) * grps;
        auto* s_f32                   = static_cast<float*>(out_scales);
        for (std::int64_t idx = warp_id; idx < total_grps; idx += warp_count) {
            const auto t = static_cast<std::int32_t>(idx / grps);
            const auto g = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * grps);
            const std::int64_t off = static_cast<std::int64_t>(t) * hidden + (g << 6) + lane * 2;
            if (validity.is_valid(t, tokens)) {
                const unsigned raw = *reinterpret_cast<const unsigned*>(x + off);
                const float2 v     = common::bf16x2_bits_to_float2(raw);
                const float amax   = common::warp_max(fmaxf(fabsf(v.x), fabsf(v.y)));
                const float sc     = common::fp8_fp32_scale(amax);
                *reinterpret_cast<std::uint16_t*>(out_codes + off) = common::fp8_quant_fp32_pair(v, sc);
                if (lane == 0) { s_f32[idx] = sc; }
            } else {
                *reinterpret_cast<std::uint16_t*>(out_codes + off) = 0U;
                if (lane == 0) { s_f32[idx] = 0.0F; }
            }
        }
    }
}

void launch_fp8_quantize_input(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t hidden,
                               bool is_mxfp8, DeviceValidity validity, std::uint8_t* out_codes,
                               void* out_scales, float* zero_routed_sum, cudaStream_t stream) {
    const std::int64_t warps_needed =
        static_cast<std::int64_t>(tokens) * (is_mxfp8 ? (hidden >> 5) : (hidden >> 6));
    const std::int64_t thr_q = warps_needed * 32;
    const std::int64_t thr_z =
        zero_routed_sum ? ((static_cast<std::int64_t>(tokens) * hidden) >> 2) : 0;
    const int threads = 256;
    const int blocks =
        static_cast<int>(std::min<std::int64_t>((std::max(thr_q, thr_z) + threads - 1) / threads, 65535));
    fp8_quantize_input_kernel<<<std::max(blocks, 1), threads, 0, stream>>>(
        x, tokens, hidden, is_mxfp8, validity, out_codes, out_scales, zero_routed_sum);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Part A: Non-MXFP8 Grouped MMA (Block128_BF16 / Block128_FP32 / Block64_BF16 / Row_BF16)
// ============================================================================
template <int TileN>
struct Fp8MmaSmem {
    // A narrow panel fits four weight stages in one resident CTA. Two
    // stages suffice once storing more token columns would exceed shared memory.
    static constexpr int kPipe     = TileN <= 32 ? 4 : 2;
    static constexpr int kThreads  = (TileN >= 64) ? 256 : 128;
    static constexpr int kWarps    = kThreads / 32;
    static constexpr int kWarpCols = (TileN >= 64) ? (TileN / 2) : TileN;
    static constexpr int kMmaCols  = kWarpCols / 8;

    union {
        struct {
            alignas(16) std::uint8_t w[kPipe][128][kKStep];
            alignas(16) std::uint8_t x[kPipe][TileN][kKStep];
            alignas(16) float x_scales[kPipe][TileN][2]; // 2 x 64-K input scales per 128-K stage
        } pipe;
        alignas(16) float mid[TileN][64]; // Reused in GateUp epilogue for fused Act + per-64 FP8 quant!
    };
    float row_scales[128]; // Used only by RowBf16 (512 B)
    std::int32_t sources[TileN];
    std::int32_t dst_idx[TileN];
    float weights[TileN];
};

__device__ __forceinline__ float load_block_w_scale(const std::byte* scales, Fp8ScaleMode mode,
                                                    int row_base, int k64, int k_dim) {
    if (mode == Fp8ScaleMode::Block128Bf16) {
        const int k_blks = (k_dim + 127) >> 7;
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[
            static_cast<std::int64_t>(row_base >> 7) * k_blks + (k64 >> 1)]);
    }
    if (mode == Fp8ScaleMode::Block128Fp32) {
        const int k_blks = (k_dim + 127) >> 7;
        return reinterpret_cast<const float*>(scales)[
            static_cast<std::int64_t>(row_base >> 7) * k_blks + (k64 >> 1)];
    }
    if (mode == Fp8ScaleMode::Block64Bf16) {
        const int k_blks = (k_dim + 63) >> 6;
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[
            static_cast<std::int64_t>(row_base >> 6) * k_blks + k64]);
    }
    return 1.0F; // RowBf16 applies row_scales once in epilogue!
}

template <int TileN, bool Gate>
__device__ __forceinline__ void stage_fp8_tile(
    Fp8MmaSmem<TileN>& tile, int stage, int kt, int row0, const ResolvedExpertMatrix& mat,
    const std::uint8_t* __restrict__ x_codes, const float* __restrict__ x_scales,
    int x_scale_group_k, int k_dim, int total_rows, int intermediate, int active_cols,
    std::uint64_t stream_pol, std::uint64_t retained_pol) {
    constexpr int kThreads = Fp8MmaSmem<TileN>::kThreads;
    const int tid          = threadIdx.x;
    const int k_base       = kt * kKStep;

    // 1. Stage 128 weight rows x 128 bytes (1024 x 16-byte chunks)
    for (int task = tid; task < 128 * 8; task += kThreads) {
        const int row = task >> 3;
        const int col = (task & 7) << 4;
        const int wr  = Gate ? (row0 + (row & 63) + (row >= 64 ? intermediate : 0)) : (row0 + row);
        const bool ok =
            (Gate ? (row0 + (row & 63) < intermediate) : (wr < total_rows)) && (k_base + col < k_dim);
        common::cp_async_cache_hint<Cache::cg>(
            &tile.pipe.w[stage][row][swizzle_128b(row, col)],
            mat.codes + static_cast<std::int64_t>(ok ? wr : 0) * k_dim + (ok ? k_base + col : 0),
            ok ? 16 : 0, stream_pol);
    }

    // 2. Stage active_cols x 128 bytes input codes
    for (int task = tid; task < active_cols * 8; task += kThreads) {
        const int c   = task >> 3;
        const int col = (task & 7) << 4;
        const int src = tile.sources[c];
        const bool ok = (src >= 0) && (k_base + col < k_dim);
        common::cp_async_cache_hint<Cache::ca>(
            &tile.pipe.x[stage][c][swizzle_128b(c, col)],
            x_codes + static_cast<std::int64_t>(ok ? src : 0) * k_dim + (ok ? k_base + col : 0),
            ok ? 16 : 0, retained_pol);
    }

    // 3. Stage input scales (2 x float per column for the two 64-K sub-segments)
    for (int task = tid; task < active_cols * 2; task += kThreads) {
        const int c   = task >> 1;
        const int sub = task & 1;
        const int src = tile.sources[c];
        const int k64 = kt * 2 + sub;
        const bool ok = (src >= 0) && (k64 * 64 < k_dim);
        if (ok) {
            std::int64_t s_off = 0;
            if (x_scale_group_k == 0) {
                s_off = src;
            } else if (x_scale_group_k < 0) {
                s_off = static_cast<std::int64_t>(k64 >> 1) * static_cast<std::int64_t>(-x_scale_group_k) + src;
            } else if (x_scale_group_k == 128) {
                s_off = static_cast<std::int64_t>(src) * ((k_dim + 127) >> 7) + (k64 >> 1);
            } else {
                s_off = static_cast<std::int64_t>(src) * ((k_dim + 63) >> 6) + k64;
            }
            common::cp_async_zfill<4, Cache::ca>(&tile.pipe.x_scales[stage][c][sub],
                                                 x_scales + s_off, 4);
        } else {
            common::cp_async_zfill<4, Cache::ca>(&tile.pipe.x_scales[stage][c][sub], x_scales, 0);
        }
    }
    common::cp_commit();
}

template <int TileN, bool Gate>
__device__ __forceinline__ void contract_fp8_tile(
    Fp8MmaSmem<TileN>& tile, int row0, const ResolvedExpertMatrix& mat, Fp8ScaleMode mode,
    const std::uint8_t* __restrict__ x_codes, const float* __restrict__ x_scales,
    int x_scale_group_k, int k_dim, int total_rows, int intermediate, int active_cols,
    std::uint64_t stream_pol, std::uint64_t retained_pol,
    float (&acc)[2][Fp8MmaSmem<TileN>::kMmaCols][4]) {
    constexpr int kWarpCols = Fp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Fp8MmaSmem<TileN>::kMmaCols;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int k_tiles       = (k_dim + kKStep - 1) / kKStep;

    constexpr int stages = Fp8MmaSmem<TileN>::kPipe;
    for (int s = 0; s < stages; ++s) {
        if (s < k_tiles) {
            stage_fp8_tile<TileN, Gate>(tile, s, s, row0, mat, x_codes, x_scales, x_scale_group_k,
                                        k_dim, total_rows, intermediate, active_cols, stream_pol,
                                        retained_pol);
        } else {
            common::cp_commit();
        }
    }

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt % stages;
        common::cp_wait<stages - 1>();
        __syncthreads();

        // Two 64-K sub-segments per 128-K stage (each runs 2 x m16n8k32 atoms)
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64 = kt * 2 + sub;
            if (k64 * 64 >= k_dim) { break; }

            // Each warp owns rows inside a single 64-row block!
            const float sw0 =
                load_block_w_scale(mat.scales, mode, Gate ? row0 : (row0 + warp_m * 32), k64, k_dim);
            const float sw1 =
                Gate ? load_block_w_scale(mat.scales, mode, row0 + intermediate, k64, k_dim) : sw0;

            constexpr int kNBlk = (kMmaCols >= 2) ? 2 : kMmaCols;
#pragma unroll
            for (int nb = 0; nb < kMmaCols; nb += kNBlk) {
                if (warp_n * kWarpCols + nb * 8 >= active_cols) { break; }
                float p[2][kNBlk][4] = {};
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const int ki = sub * 2 + part;
                    unsigned a[2][4];
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const int row_base = Gate ? (warp_m * 16 + m * 64) : (warp_m * 32 + m * 16);
                        const int r_ld     = row_base + (lane & 7) + (((lane >> 3) & 1) * 8);
                        const int c_ld     = ki * 32 + (lane >> 4) * 16;
                        common::ldmatrix_x4(
                            a[m][0], a[m][1], a[m][2], a[m][3],
                            common::smem_addr(&tile.pipe.w[st][r_ld][swizzle_128b(r_ld, c_ld)]));
                    }
#pragma unroll
                    for (int j = 0; j < kNBlk; ++j) {
                        const int col0 = warp_n * kWarpCols + (nb + j) * 8;
                        if (col0 >= active_cols) { break; }
                        const int b_r = col0 + (lane & 7);
                        const int b_c = ki * 32 + ((lane >> 3) & 1) * 16;
                        unsigned b[2];
                        common::ldmatrix_x2(
                            b[0], b[1],
                            common::smem_addr(&tile.pipe.x[st][b_r][swizzle_128b(b_r, b_c)]));
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            common::mma_fp8_e4m3(p[m][j][0], p[m][j][1], p[m][j][2], p[m][j][3],
                                                 a[m][0], a[m][1], a[m][2], a[m][3], b[0], b[1]);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < kNBlk; ++j) {
                    const int n    = nb + j;
                    const int col0 = warp_n * kWarpCols + n * 8;
                    if (col0 >= active_cols) { break; }
                    const int c_even = col0 + (lane & 3) * 2;
                    const float sx0  = tile.pipe.x_scales[st][c_even][sub];
                    const float sx1 =
                        (c_even + 1 < active_cols) ? tile.pipe.x_scales[st][c_even + 1][sub] : 0.0F;
                    const float f00 = sw0 * sx0;
                    const float f01 = sw0 * sx1;
                    const float f10 = sw1 * sx0;
                    const float f11 = sw1 * sx1;
                    acc[0][n][0]    = fmaf(p[0][j][0], f00, acc[0][n][0]);
                    acc[0][n][1]    = fmaf(p[0][j][1], f01, acc[0][n][1]);
                    acc[0][n][2]    = fmaf(p[0][j][2], f00, acc[0][n][2]);
                    acc[0][n][3]    = fmaf(p[0][j][3], f01, acc[0][n][3]);
                    acc[1][n][0]    = fmaf(p[1][j][0], f10, acc[1][n][0]);
                    acc[1][n][1]    = fmaf(p[1][j][1], f11, acc[1][n][1]);
                    acc[1][n][2]    = fmaf(p[1][j][2], f10, acc[1][n][2]);
                    acc[1][n][3]    = fmaf(p[1][j][3], f11, acc[1][n][3]);
                }
            }
        }
        __syncthreads();

        const int next = kt + stages;
        if (next < k_tiles) {
            stage_fp8_tile<TileN, Gate>(tile, st, next, row0, mat, x_codes, x_scales, x_scale_group_k,
                                        k_dim, total_rows, intermediate, active_cols, stream_pol,
                                        retained_pol);
        } else {
            common::cp_commit();
        }
    }
    common::cp_wait<0>();
}

template <int TileN, class Act>
__global__ __launch_bounds__(Fp8MmaSmem<TileN>::kThreads, 1) void
fp8_grouped_gate_up_mma_kernel(const std::uint8_t* __restrict__ x_codes,
                               const float* __restrict__ x_scales, int x_scale_group_k,
                               ExpertMatrixDeviceView gu_bank, Fp8ScaleMode mode,
                               GroupedRoutingBuffers grp, Act act,
                               std::uint8_t* __restrict__ mid_codes,
                               float* __restrict__ mid_scales, int hidden, int intermediate) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Fp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kThreads  = Fp8MmaSmem<TileN>::kThreads;
    constexpr int kWarps    = Fp8MmaSmem<TileN>::kWarps;
    constexpr int kWarpCols = Fp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Fp8MmaSmem<TileN>::kMmaCols;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp & 3;
    const int warp_n   = (TileN >= 64) ? (warp >> 2) : 0;
    const int num_jobs = grp.select_jobs();
    const int r_tiles  = (intermediate + 63) / 64;
    const int total    = num_jobs * r_tiles;
    const int mid_grps = intermediate >> 6;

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
            for (int idx = tid; idx < count * 16; idx += kThreads) {
                const int c = idx >> 4;
                const int q = idx & 15;
                *reinterpret_cast<unsigned*>(
                    mid_codes + static_cast<std::int64_t>(start + c) * intermediate + row0 + q * 4) =
                    0U;
                if (q == 0) {
                    mid_scales[static_cast<std::int64_t>(start + c) * mid_grps + r_tile] = 0.0F;
                }
            }
            __syncthreads();
            continue;
        }

        if (tid < TileN) {
            tile.sources[tid] = (tid < count) ? grp.sorted_tokens[start + tid] : -1;
        }
        if (mode == Fp8ScaleMode::RowBf16 && tid < 128) {
            const int wr = row0 + (tid & 63) + (tid >= 64 ? intermediate : 0);
            tile.row_scales[tid] =
                (row0 + (tid & 63) < intermediate)
                    ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[wr])
                    : 0.0F;
        }
        __syncthreads();

        float acc[2][kMmaCols][4] = {};
        contract_fp8_tile<TileN, true>(tile, row0, mat, mode, x_codes, x_scales, x_scale_group_k,
                                       hidden, 2 * intermediate, intermediate, count, stream_pol,
                                       retained_pol, acc);
        __syncthreads(); // Ensure pipe union is completely finished before reusing SMEM as tile.mid!

        const bool is_row = (mode == Fp8ScaleMode::RowBf16);
        const int r0_loc  = warp_m * 16 + (lane >> 2);
        const int r1_loc  = r0_loc + 8;
        const float rs_g0 = is_row ? tile.row_scales[r0_loc] : 1.0F;
        const float rs_g1 = is_row ? tile.row_scales[r1_loc] : 1.0F;
        const float rs_u0 = is_row ? tile.row_scales[64 + r0_loc] : 1.0F;
        const float rs_u1 = is_row ? tile.row_scales[64 + r1_loc] : 1.0F;

#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int c = col_pair + t;
                if (c < count) {
                    tile.mid[c][r0_loc] = act(acc[0][n][t] * rs_g0, acc[1][n][t] * rs_u0);
                    tile.mid[c][r1_loc] = act(acc[0][n][t + 2] * rs_g1, acc[1][n][t + 2] * rs_u1);
                }
            }
        }
        __syncthreads();

        // On-chip per-64-K FP8 quantization directly to mid_codes + mid_scales!
        for (int c = warp; c < count; c += kWarps) {
            const float v0   = tile.mid[c][lane * 2];
            const float v1   = tile.mid[c][lane * 2 + 1];
            const float amax = common::warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            const float sc   = common::fp8_fp32_scale(amax);
            const std::uint16_t packed = common::fp8_quant_fp32_pair(make_float2(v0, v1), sc);
            const int dst_col          = start + c;
            *reinterpret_cast<std::uint16_t*>(
                mid_codes + static_cast<std::int64_t>(dst_col) * intermediate + row0 + lane * 2) =
                packed;
            if (lane == 0) {
                mid_scales[static_cast<std::int64_t>(dst_col) * mid_grps + r_tile] = sc;
            }
        }
        __syncthreads();
    }
}

template <int TileN, bool Atomic>
__global__ __launch_bounds__(Fp8MmaSmem<TileN>::kThreads, 1) void
fp8_grouped_down_mma_kernel(const std::uint8_t* __restrict__ mid_codes,
                            const float* __restrict__ mid_scales, ExpertMatrixDeviceView dn_bank,
                            Fp8ScaleMode mode, GroupedRoutingBuffers grp,
                            float* __restrict__ dst_buf, int hidden, int intermediate) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Fp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kThreads  = Fp8MmaSmem<TileN>::kThreads;
    constexpr int kWarpCols = Fp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Fp8MmaSmem<TileN>::kMmaCols;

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

    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        const int job    = task / r_tiles;
        const int r_tile = task % r_tiles;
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
                tile.sources[tid] = start + tid;
                tile.dst_idx[tid] =
                    Atomic ? grp.sorted_tokens[start + tid] : grp.sorted_assign[start + tid];
                tile.weights[tid] = grp.sorted_weights[start + tid];
            } else {
                tile.sources[tid] = -1;
                tile.dst_idx[tid] = -1;
                tile.weights[tid] = 0.0F;
            }
        }
        if (mode == Fp8ScaleMode::RowBf16 && tid < 128) {
            const int wr = row0 + tid;
            tile.row_scales[tid] =
                (wr < hidden) ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[wr])
                              : 0.0F;
        }
        __syncthreads();

        float acc[2][kMmaCols][4] = {};
        contract_fp8_tile<TileN, false>(tile, row0, mat, mode, mid_codes, mid_scales, 64,
                                        intermediate, hidden, intermediate, count, stream_pol,
                                        retained_pol, acc);

        const bool is_row = (mode == Fp8ScaleMode::RowBf16);
#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int c = col_pair + t;
                if (c >= count) { continue; }
                const int dst_row_idx = tile.dst_idx[c];
                const float coeff     = tile.weights[c];
                float* dst_row        = dst_buf + static_cast<std::int64_t>(dst_row_idx) * hidden;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int loc_r = warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                        const int hr    = row0 + loc_r;
                        if (hr < hidden) {
                            const float rs  = is_row ? tile.row_scales[loc_r] : 1.0F;
                            const float val = acc[m][n][t + 2 * half] * rs;
                            if constexpr (Atomic) {
                                red_global_add_f32(dst_row + hr, val * coeff);
                            } else {
                                dst_row[hr] = val;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Part B: MXFP8 Grouped MMA (Hardware-native mma_fp8_e4m3_scaled UE8M0)
// ============================================================================
template <int TileN>
struct Mxfp8MmaSmem {
    static constexpr int kThreads  = (TileN >= 64) ? 256 : 128;
    static constexpr int kWarps    = kThreads / 32;
    static constexpr int kWarpCols = (TileN >= 64) ? (TileN / 2) : TileN;
    static constexpr int kMmaCols  = kWarpCols / 8;

    union {
        struct {
            alignas(16) std::uint8_t w[kStages][128][kKStep];
            alignas(16) std::uint8_t x[kStages][TileN][kKStep];
            alignas(16) unsigned w_scales[kStages][128];   // 4 UE8M0 bytes/row per 128-K stage
            alignas(16) unsigned x_scales[kStages][TileN]; // 4 UE8M0 bytes/col per 128-K stage
        } pipe;
        alignas(16) float mid[TileN][64];
    };
    std::int32_t sources[TileN];
    std::int32_t dst_idx[TileN];
    float weights[TileN];
};

template <int TileN, bool Gate>
__device__ __forceinline__ void stage_mxfp8_tile(
    Mxfp8MmaSmem<TileN>& tile, int stage, int kt, int row0, const ResolvedExpertMatrix& mat,
    const std::uint8_t* __restrict__ x_codes, const std::uint8_t* __restrict__ x_scales, int k_dim,
    int total_rows, int intermediate, int active_cols, std::uint64_t stream_pol,
    std::uint64_t retained_pol) {
    constexpr int kThreads = Mxfp8MmaSmem<TileN>::kThreads;
    const int tid          = threadIdx.x;
    const int k_base       = kt * kKStep;
    const int s_stride     = k_dim >> 5;

    for (int task = tid; task < 128 * 8; task += kThreads) {
        const int row = task >> 3;
        const int col = (task & 7) << 4;
        const int wr  = Gate ? (row0 + (row & 63) + (row >= 64 ? intermediate : 0)) : (row0 + row);
        const bool ok =
            (Gate ? (row0 + (row & 63) < intermediate) : (wr < total_rows)) && (k_base + col < k_dim);
        common::cp_async_cache_hint<Cache::cg>(
            &tile.pipe.w[stage][row][swizzle_128b(row, col)],
            mat.codes + static_cast<std::int64_t>(ok ? wr : 0) * k_dim + (ok ? k_base + col : 0),
            ok ? 16 : 0, stream_pol);
    }

    // 4 UE8M0 bytes per row (when K % 128 == 64 on tail tile, load 2 bytes + zero upper 2 via direct load)
    const int rem_grps = min(4, (k_dim - k_base) >> 5);
    if (tid < 128) {
        const int row = tid;
        const int wr  = Gate ? (row0 + (row & 63) + (row >= 64 ? intermediate : 0)) : (row0 + row);
        const bool ok = (Gate ? (row0 + (row & 63) < intermediate) : (wr < total_rows));
        if (ok && rem_grps == 4 && (s_stride & 3) == 0) {
            common::cp_async_zfill<4, Cache::ca>(
                &tile.pipe.w_scales[stage][row],
                mat.scales + static_cast<std::int64_t>(wr) * s_stride + kt * 4, 4);
        } else if (ok) {
            unsigned packed = 0U;
            const auto* sb = reinterpret_cast<const std::uint8_t*>(mat.scales) +
                             static_cast<std::int64_t>(wr) * s_stride + kt * 4;
            for (int g = 0; g < rem_grps; ++g) { packed |= static_cast<unsigned>(sb[g]) << (g * 8); }
            tile.pipe.w_scales[stage][row] = packed;
        } else {
            tile.pipe.w_scales[stage][row] = 0U;
        }
    }

    for (int task = tid; task < active_cols * 8; task += kThreads) {
        const int c   = task >> 3;
        const int col = (task & 7) << 4;
        const int src = tile.sources[c];
        const bool ok = (src >= 0) && (k_base + col < k_dim);
        common::cp_async_cache_hint<Cache::ca>(
            &tile.pipe.x[stage][c][swizzle_128b(c, col)],
            x_codes + static_cast<std::int64_t>(ok ? src : 0) * k_dim + (ok ? k_base + col : 0),
            ok ? 16 : 0, retained_pol);
    }

    if (tid < active_cols) {
        const int src = tile.sources[tid];
        if (src >= 0 && rem_grps == 4 && (s_stride & 3) == 0) {
            common::cp_async_zfill<4, Cache::ca>(
                &tile.pipe.x_scales[stage][tid],
                x_scales + static_cast<std::int64_t>(src) * s_stride + kt * 4, 4);
        } else if (src >= 0) {
            unsigned packed = 0U;
            const auto* sb  = x_scales + static_cast<std::int64_t>(src) * s_stride + kt * 4;
            for (int g = 0; g < rem_grps; ++g) { packed |= static_cast<unsigned>(sb[g]) << (g * 8); }
            tile.pipe.x_scales[stage][tid] = packed;
        } else {
            tile.pipe.x_scales[stage][tid] = 0U;
        }
    }
    common::cp_commit();
}

template <int TileN, bool Gate>
__device__ __forceinline__ void contract_mxfp8_tile(
    Mxfp8MmaSmem<TileN>& tile, int row0, const ResolvedExpertMatrix& mat,
    const std::uint8_t* __restrict__ x_codes, const std::uint8_t* __restrict__ x_scales, int k_dim,
    int total_rows, int intermediate, int active_cols, std::uint64_t stream_pol,
    std::uint64_t retained_pol, float (&acc)[2][Mxfp8MmaSmem<TileN>::kMmaCols][4]) {
    constexpr int kWarpCols = Mxfp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Mxfp8MmaSmem<TileN>::kMmaCols;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int k_tiles       = (k_dim + kKStep - 1) / kKStep;

    for (int s = 0; s < kStages; ++s) {
        if (s < k_tiles) {
            stage_mxfp8_tile<TileN, Gate>(tile, s, s, row0, mat, x_codes, x_scales, k_dim,
                                          total_rows, intermediate, active_cols, stream_pol,
                                          retained_pol);
        } else {
            common::cp_commit();
        }
    }

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt % kStages;
        common::cp_wait<kStages - 1>();
        __syncthreads();

        unsigned sw[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int row_base = Gate ? (warp_m * 16 + m * 64) : (warp_m * 32 + m * 16);
            const int sr       = row_base + (lane >> 2) + ((lane & 1) << 3);
            sw[m]              = tile.pipe.w_scales[st][sr];
        }

        unsigned sb[kMmaCols];
#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col0 = warp_n * kWarpCols + n * 8;
            sb[n]          = (col0 < active_cols) ? tile.pipe.x_scales[st][col0 + (lane >> 2)] : 0U;
        }
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            if (kt * kKStep + ki * 32 >= k_dim) { break; }
            unsigned a[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int row_base = Gate ? (warp_m * 16 + m * 64) : (warp_m * 32 + m * 16);
                const int r_ld     = row_base + (lane & 7) + (((lane >> 3) & 1) * 8);
                const int c_ld     = ki * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(
                    a[m][0], a[m][1], a[m][2], a[m][3],
                    common::smem_addr(&tile.pipe.w[st][r_ld][swizzle_128b(r_ld, c_ld)]));
            }
#pragma unroll
            for (int n = 0; n < kMmaCols; ++n) {
                const int col0 = warp_n * kWarpCols + n * 8;
                if (col0 >= active_cols) { break; }
                const int b_r = col0 + (lane & 7);
                const int b_c = ki * 32 + ((lane >> 3) & 1) * 16;
                unsigned b[2];
                common::ldmatrix_x2(
                    b[0], b[1], common::smem_addr(&tile.pipe.x[st][b_r][swizzle_128b(b_r, b_c)]));
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    common::mma_fp8_e4m3_scaled(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                                acc[m][n][3], a[m][0], a[m][1], a[m][2], a[m][3],
                                                b[0], b[1], sw[m], sb[n],
                                                static_cast<unsigned short>(ki));
                }
            }
        }
        __syncthreads();

        const int next = kt + kStages;
        if (next < k_tiles) {
            stage_mxfp8_tile<TileN, Gate>(tile, st, next, row0, mat, x_codes, x_scales, k_dim,
                                          total_rows, intermediate, active_cols, stream_pol,
                                          retained_pol);
        } else {
            common::cp_commit();
        }
    }
    common::cp_wait<0>();
}

template <int TileN, class Act>
__global__ __launch_bounds__(Mxfp8MmaSmem<TileN>::kThreads, 1) void
mxfp8_grouped_gate_up_mma_kernel(const std::uint8_t* __restrict__ x_codes,
                                 const std::uint8_t* __restrict__ x_scales,
                                 ExpertMatrixDeviceView gu_bank, GroupedRoutingBuffers grp, Act act,
                                 std::uint8_t* __restrict__ mid_codes,
                                 std::uint8_t* __restrict__ mid_scales, int hidden,
                                 int intermediate) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Mxfp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kThreads  = Mxfp8MmaSmem<TileN>::kThreads;
    constexpr int kWarps    = Mxfp8MmaSmem<TileN>::kWarps;
    constexpr int kWarpCols = Mxfp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Mxfp8MmaSmem<TileN>::kMmaCols;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp & 3;
    const int warp_n   = (TileN >= 64) ? (warp >> 2) : 0;
    const int num_jobs = grp.select_jobs();
    const int r_tiles  = (intermediate + 63) / 64;
    const int total    = num_jobs * r_tiles;
    const int mid_grps = intermediate >> 5;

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
            for (int idx = tid; idx < count * 16; idx += kThreads) {
                const int c = idx >> 4;
                const int q = idx & 15;
                *reinterpret_cast<unsigned*>(
                    mid_codes + static_cast<std::int64_t>(start + c) * intermediate + row0 + q * 4) =
                    0U;
                if (q < 2) {
                    mid_scales[static_cast<std::int64_t>(start + c) * mid_grps + (row0 >> 5) + q] =
                        127U;
                }
            }
            __syncthreads();
            continue;
        }

        if (tid < TileN) {
            tile.sources[tid] = (tid < count) ? grp.sorted_tokens[start + tid] : -1;
        }
        __syncthreads();

        float acc[2][kMmaCols][4] = {};
        contract_mxfp8_tile<TileN, true>(tile, row0, mat, x_codes, x_scales, hidden,
                                         2 * intermediate, intermediate, count, stream_pol,
                                         retained_pol, acc);
        __syncthreads();

        const int r0_loc = warp_m * 16 + (lane >> 2);
        const int r1_loc = r0_loc + 8;
#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int c = col_pair + t;
                if (c < count) {
                    tile.mid[c][r0_loc] = act(acc[0][n][t], acc[1][n][t]);
                    tile.mid[c][r1_loc] = act(acc[0][n][t + 2], acc[1][n][t + 2]);
                }
            }
        }
        __syncthreads();

        // On-chip per-32-K MXFP8 quantization (2 groups of 32 per 64 features)
        for (int c = warp; c < count; c += kWarps) {
            const int dst_col = start + c;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float v    = tile.mid[c][g * 32 + lane];
                const float amax = common::warp_max(fabsf(v));
                const auto sc    = common::fp8_ue8m0_scale(amax);
                mid_codes[static_cast<std::int64_t>(dst_col) * intermediate + row0 + g * 32 + lane] =
                    common::fp8_quant_code(v, sc.inverse_scale);
                if (lane == 0) {
                    mid_scales[static_cast<std::int64_t>(dst_col) * mid_grps + (row0 >> 5) + g] =
                        sc.scale;
                }
            }
        }
        __syncthreads();
    }
}

template <int TileN, bool Atomic>
__global__ __launch_bounds__(Mxfp8MmaSmem<TileN>::kThreads, 1) void
mxfp8_grouped_down_mma_kernel(const std::uint8_t* __restrict__ mid_codes,
                              const std::uint8_t* __restrict__ mid_scales,
                              ExpertMatrixDeviceView dn_bank, GroupedRoutingBuffers grp,
                              float* __restrict__ dst_buf, int hidden, int intermediate) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Mxfp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kThreads  = Mxfp8MmaSmem<TileN>::kThreads;
    constexpr int kWarpCols = Mxfp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Mxfp8MmaSmem<TileN>::kMmaCols;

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

    for (int task = blockIdx.x; task < total; task += gridDim.x) {
        const int job    = task / r_tiles;
        const int r_tile = task % r_tiles;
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
                tile.sources[tid] = start + tid;
                tile.dst_idx[tid] =
                    Atomic ? grp.sorted_tokens[start + tid] : grp.sorted_assign[start + tid];
                tile.weights[tid] = grp.sorted_weights[start + tid];
            } else {
                tile.sources[tid] = -1;
                tile.dst_idx[tid] = -1;
                tile.weights[tid] = 0.0F;
            }
        }
        __syncthreads();

        float acc[2][kMmaCols][4] = {};
        contract_mxfp8_tile<TileN, false>(tile, row0, mat, mid_codes, mid_scales, intermediate,
                                          hidden, intermediate, count, stream_pol, retained_pol,
                                          acc);

#pragma unroll
        for (int n = 0; n < kMmaCols; ++n) {
            const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int c = col_pair + t;
                if (c >= count) { continue; }
                const int dst_row_idx = tile.dst_idx[c];
                const float coeff     = tile.weights[c];
                float* dst_row        = dst_buf + static_cast<std::int64_t>(dst_row_idx) * hidden;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int hr = row0 + warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                        if (hr < hidden) {
                            const float val = acc[m][n][t + 2 * half];
                            if constexpr (Atomic) {
                                red_global_add_f32(dst_row + hr, val * coeff);
                            } else {
                                dst_row[hr] = val;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Shared expert MMA kernels (non-MXFP8 + MXFP8, TileN = 32 / 64)
template <int TileN, class Act>
__global__ __launch_bounds__(Fp8MmaSmem<TileN>::kThreads, 1) void
fp8_shared_gate_up_mma_kernel(const std::uint8_t* __restrict__ x_codes,
                              const float* __restrict__ x_scales, ExpertMatrixDeviceView gu_single,
                              Fp8ScaleMode mode, DeviceValidity validity, Act act,
                              std::uint8_t* __restrict__ mid_codes, float* __restrict__ mid_scales,
                              int hidden, int intermediate, int tokens) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Fp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kWarps    = Fp8MmaSmem<TileN>::kWarps;
    constexpr int kWarpCols = Fp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Fp8MmaSmem<TileN>::kMmaCols;
    const int tid           = threadIdx.x;
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int row0          = blockIdx.x * 64;
    const int t0            = blockIdx.y * TileN;
    const int count         = min(TileN, tokens - t0);
    if (count <= 0) { return; }

    const auto mat = resolve_expert_matrix(gu_single, 0);
    if (tid < TileN) {
        const int tok     = t0 + tid;
        tile.sources[tid] = (tid < count && validity.is_valid(tok, tokens)) ? tok : -1;
    }
    if (mode == Fp8ScaleMode::RowBf16 && tid < 128) {
        const int wr = row0 + (tid & 63) + (tid >= 64 ? intermediate : 0);
        tile.row_scales[tid] =
            (row0 + (tid & 63) < intermediate)
                ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[wr])
                : 0.0F;
    }
    __syncthreads();

    float acc[2][kMmaCols][4] = {};
    contract_fp8_tile<TileN, true>(tile, row0, mat, mode, x_codes, x_scales, 64, hidden,
                                   2 * intermediate, intermediate, count,
                                   common::l2_streaming_policy(), common::l2_retained_policy(), acc);
    __syncthreads();

    const bool is_row = (mode == Fp8ScaleMode::RowBf16);
    const int r0_loc  = warp_m * 16 + (lane >> 2);
    const int r1_loc  = r0_loc + 8;
    const float rs_g0 = is_row ? tile.row_scales[r0_loc] : 1.0F;
    const float rs_g1 = is_row ? tile.row_scales[r1_loc] : 1.0F;
    const float rs_u0 = is_row ? tile.row_scales[64 + r0_loc] : 1.0F;
    const float rs_u1 = is_row ? tile.row_scales[64 + r1_loc] : 1.0F;

#pragma unroll
    for (int n = 0; n < kMmaCols; ++n) {
        const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = col_pair + t;
            if (c < count) {
                const bool ok       = (tile.sources[c] >= 0);
                tile.mid[c][r0_loc] = ok ? act(acc[0][n][t] * rs_g0, acc[1][n][t] * rs_u0) : 0.0F;
                tile.mid[c][r1_loc] =
                    ok ? act(acc[0][n][t + 2] * rs_g1, acc[1][n][t + 2] * rs_u1) : 0.0F;
            }
        }
    }
    __syncthreads();

    const int mid_grps = intermediate >> 6;
    for (int c = warp; c < count; c += kWarps) {
        const float v0             = tile.mid[c][lane * 2];
        const float v1             = tile.mid[c][lane * 2 + 1];
        const float amax           = common::warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc             = common::fp8_fp32_scale(amax);
        const std::uint16_t packed = common::fp8_quant_fp32_pair(make_float2(v0, v1), sc);
        const int tok              = t0 + c;
        *reinterpret_cast<std::uint16_t*>(
            mid_codes + static_cast<std::int64_t>(tok) * intermediate + row0 + lane * 2) = packed;
        if (lane == 0) {
            mid_scales[static_cast<std::int64_t>(tok) * mid_grps + blockIdx.x] = sc;
        }
    }
}

template <int TileN>
__global__ __launch_bounds__(Fp8MmaSmem<TileN>::kThreads, 1) void
fp8_shared_down_mma_kernel(const std::uint8_t* __restrict__ mid_codes,
                           const float* __restrict__ mid_scales, ExpertMatrixDeviceView dn_single,
                           Fp8ScaleMode mode, DeviceValidity validity,
                           __nv_bfloat16* __restrict__ out_bf16, int hidden, int intermediate,
                           int tokens) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Fp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kWarpCols = Fp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Fp8MmaSmem<TileN>::kMmaCols;
    const int tid           = threadIdx.x;
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int row0          = blockIdx.x * 128;
    const int t0            = blockIdx.y * TileN;
    const int count         = min(TileN, tokens - t0);
    if (count <= 0) { return; }

    const auto mat = resolve_expert_matrix(dn_single, 0);
    if (tid < TileN) {
        const int tok     = t0 + tid;
        tile.sources[tid] = (tid < count && validity.is_valid(tok, tokens)) ? tok : -1;
    }
    if (mode == Fp8ScaleMode::RowBf16 && tid < 128) {
        const int wr = row0 + tid;
        tile.row_scales[tid] =
            (wr < hidden) ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[wr])
                          : 0.0F;
    }
    __syncthreads();

    float acc[2][kMmaCols][4] = {};
    contract_fp8_tile<TileN, false>(tile, row0, mat, mode, mid_codes, mid_scales, 64, intermediate,
                                    hidden, intermediate, count, common::l2_streaming_policy(),
                                    common::l2_retained_policy(), acc);

    const bool is_row = (mode == Fp8ScaleMode::RowBf16);
#pragma unroll
    for (int n = 0; n < kMmaCols; ++n) {
        const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = col_pair + t;
            if (c >= count) { continue; }
            const int tok = t0 + c;
            const bool ok = (tile.sources[c] >= 0);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int loc_r = warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                    const int hr    = row0 + loc_r;
                    if (hr < hidden) {
                        const float rs = is_row ? tile.row_scales[loc_r] : 1.0F;
                        out_bf16[static_cast<std::int64_t>(tok) * hidden + hr] =
                            __float2bfloat16_rn(ok ? (acc[m][n][t + 2 * half] * rs) : 0.0F);
                    }
                }
            }
        }
    }
}

template <int TileN, class Act>
__global__ __launch_bounds__(Mxfp8MmaSmem<TileN>::kThreads, 1) void
mxfp8_shared_gate_up_mma_kernel(const std::uint8_t* __restrict__ x_codes,
                                const std::uint8_t* __restrict__ x_scales,
                                ExpertMatrixDeviceView gu_single, DeviceValidity validity, Act act,
                                std::uint8_t* __restrict__ mid_codes,
                                std::uint8_t* __restrict__ mid_scales, int hidden, int intermediate,
                                int tokens) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Mxfp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kWarps    = Mxfp8MmaSmem<TileN>::kWarps;
    constexpr int kWarpCols = Mxfp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Mxfp8MmaSmem<TileN>::kMmaCols;
    const int tid           = threadIdx.x;
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int row0          = blockIdx.x * 64;
    const int t0            = blockIdx.y * TileN;
    const int count         = min(TileN, tokens - t0);
    if (count <= 0) { return; }

    const auto mat = resolve_expert_matrix(gu_single, 0);
    if (tid < TileN) {
        const int tok     = t0 + tid;
        tile.sources[tid] = (tid < count && validity.is_valid(tok, tokens)) ? tok : -1;
    }
    __syncthreads();

    float acc[2][kMmaCols][4] = {};
    contract_mxfp8_tile<TileN, true>(tile, row0, mat, x_codes, x_scales, hidden, 2 * intermediate,
                                     intermediate, count, common::l2_streaming_policy(),
                                     common::l2_retained_policy(), acc);
    __syncthreads();

    const int r0_loc = warp_m * 16 + (lane >> 2);
    const int r1_loc = r0_loc + 8;
#pragma unroll
    for (int n = 0; n < kMmaCols; ++n) {
        const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = col_pair + t;
            if (c < count) {
                const bool ok       = (tile.sources[c] >= 0);
                tile.mid[c][r0_loc] = ok ? act(acc[0][n][t], acc[1][n][t]) : 0.0F;
                tile.mid[c][r1_loc] = ok ? act(acc[0][n][t + 2], acc[1][n][t + 2]) : 0.0F;
            }
        }
    }
    __syncthreads();

    const int mid_grps = intermediate >> 5;
    for (int c = warp; c < count; c += kWarps) {
        const int tok = t0 + c;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const float v    = tile.mid[c][g * 32 + lane];
            const float amax = common::warp_max(fabsf(v));
            const auto sc    = common::fp8_ue8m0_scale(amax);
            mid_codes[static_cast<std::int64_t>(tok) * intermediate + row0 + g * 32 + lane] =
                common::fp8_quant_code(v, sc.inverse_scale);
            if (lane == 0) {
                mid_scales[static_cast<std::int64_t>(tok) * mid_grps + (row0 >> 5) + g] = sc.scale;
            }
        }
    }
}

template <int TileN>
__global__ __launch_bounds__(Mxfp8MmaSmem<TileN>::kThreads, 1) void
mxfp8_shared_down_mma_kernel(const std::uint8_t* __restrict__ mid_codes,
                             const std::uint8_t* __restrict__ mid_scales,
                             ExpertMatrixDeviceView dn_single, DeviceValidity validity,
                             __nv_bfloat16* __restrict__ out_bf16, int hidden, int intermediate,
                             int tokens) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& tile = *reinterpret_cast<Mxfp8MmaSmem<TileN>*>(smem_raw);

    constexpr int kWarpCols = Mxfp8MmaSmem<TileN>::kWarpCols;
    constexpr int kMmaCols  = Mxfp8MmaSmem<TileN>::kMmaCols;
    const int tid           = threadIdx.x;
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int warp_m        = warp & 3;
    const int warp_n        = (TileN >= 64) ? (warp >> 2) : 0;
    const int row0          = blockIdx.x * 128;
    const int t0            = blockIdx.y * TileN;
    const int count         = min(TileN, tokens - t0);
    if (count <= 0) { return; }

    const auto mat = resolve_expert_matrix(dn_single, 0);
    if (tid < TileN) {
        const int tok     = t0 + tid;
        tile.sources[tid] = (tid < count && validity.is_valid(tok, tokens)) ? tok : -1;
    }
    __syncthreads();

    float acc[2][kMmaCols][4] = {};
    contract_mxfp8_tile<TileN, false>(tile, row0, mat, mid_codes, mid_scales, intermediate, hidden,
                                      intermediate, count, common::l2_streaming_policy(),
                                      common::l2_retained_policy(), acc);

#pragma unroll
    for (int n = 0; n < kMmaCols; ++n) {
        const int col_pair = warp_n * kWarpCols + n * 8 + (lane & 3) * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = col_pair + t;
            if (c >= count) { continue; }
            const int tok = t0 + c;
            const bool ok = (tile.sources[c] >= 0);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int hr = row0 + warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                    if (hr < hidden) {
                        out_bf16[static_cast<std::int64_t>(tok) * hidden + hr] =
                            __float2bfloat16_rn(ok ? acc[m][n][t + 2 * half] : 0.0F);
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

} // namespace

void launch_fp8_grouped_mma(const __nv_bfloat16* x_bf16, const std::uint8_t* preq_codes,
                            const void* preq_scales, std::int32_t preq_group_k,
                            std::int32_t tokens, const RoutedMoeSpec& spec,
                            const MoeExpertsView& experts, const std::int32_t* route_ids,
                            const float* route_weights, DeviceSubset subset,
                            DeviceValidity validity, MoeHitCounter hit_counter,
                            const __nv_bfloat16* shared_out, const float* shared_coeff,
                            const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                            const Fp8MoeScratch& scratch, int sm_count, int grouped_waves_per_sm,
                            int tile_n, bool compact_sm_schedule, bool use_atomic, int dev, cudaEvent_t shared_ready,
                            cudaStream_t stream) {
    const std::int32_t H    = spec.ffn.hidden;
    const std::int32_t I    = spec.ffn.intermediate;
    const std::int32_t K    = spec.top_k;
    const std::int32_t E    = spec.experts;
    const Fp8ScaleMode gu_m = fp8_scale_mode_from_qtype(spec.ffn.gate_up_qtype);
    const Fp8ScaleMode dn_m = fp8_scale_mode_from_qtype(spec.ffn.down_qtype);
    const bool is_mxfp8     = (gu_m == Fp8ScaleMode::Mxfp8);

    const bool dynamic = compact_sm_schedule && !is_mxfp8;
    const bool use_tma = can_use_fp8_tma_grouped(spec, experts.bank, tokens, use_atomic, dynamic);
    const int eff_tile_n = use_tma ? 128 : ((tile_n >= 128) ? 128 : (tile_n >= 64 ? 64 : (tile_n >= 32 ? 32 : (tile_n >= 16 ? 16 : 8))));
    const bool single    = dynamic && tokens <= kQuantTiles.upper[1];
    const int group_cols = dynamic ? (single ? kQuantTiles.columns[1] : 0) : eff_tile_n;
    launch_moe_grouping(route_ids, route_weights, tokens, E, K, group_cols, subset, validity,
                        hit_counter, scratch.grp, stream);

    const std::uint8_t* in_codes = preq_codes;
    const void* in_scales        = preq_scales;
    std::int32_t in_group_k      = preq_group_k;

    if (!in_codes || !in_scales) {
        launch_fp8_quantize_input(x_bf16, tokens, H, is_mxfp8, validity, scratch.in_codes,
                                  scratch.in_scales, use_atomic ? scratch.routed_sum : nullptr,
                                  stream);
        in_codes   = scratch.in_codes;
        in_scales  = scratch.in_scales;
        in_group_k = is_mxfp8 ? 32 : 64;
    } else if (use_atomic) {
        launch_zero_fp32_buffer(scratch.routed_sum, static_cast<std::size_t>(tokens) * H, stream);
    }

    if (dynamic && !single) { launch_expert_tiles(scratch.grp, E, kQuantTiles, stream); }
    for_each_quant_tile(
        scratch.grp, tokens, group_cols, dynamic && !single,
        [&](GroupedRoutingBuffers grp, int width) {
            if (use_tma && width == 128) return;
            const int max_jobs  = std::min(tokens * K, (tokens * K) / width + E);
            const int block_cap = sm_count * (dynamic ? 6 : grouped_waves_per_sm);
            const int gu_blocks = std::min(max_jobs * ((I + 63) / 64), block_cap);
            const int dn_blocks = std::min(max_jobs * ((H + 127) / 128), block_cap);

            if (is_mxfp8) {
                dispatch_tile_n(width, [&]<int TN>() {
                    dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                        using ActT         = decltype(act);
                        constexpr auto kGu = mxfp8_grouped_gate_up_mma_kernel<TN, ActT>;
                        const int smem =
                            common::prepare_shared<sizeof(Mxfp8MmaSmem<TN>), kGu, true>(dev);
                        kGu<<<std::max(gu_blocks, 1), Mxfp8MmaSmem<TN>::kThreads, smem, stream>>>(
                            in_codes, static_cast<const std::uint8_t*>(in_scales),
                            experts.bank.gate_up, grp, act, scratch.mid_codes,
                            static_cast<std::uint8_t*>(scratch.mid_scales), H, I);
                    });
                    CUDA_CHECK(cudaGetLastError());

                    if (use_atomic) {
                        constexpr auto kDn = mxfp8_grouped_down_mma_kernel<TN, true>;
                        const int smem =
                            common::prepare_shared<sizeof(Mxfp8MmaSmem<TN>), kDn, true>(dev);
                        kDn<<<std::max(dn_blocks, 1), Mxfp8MmaSmem<TN>::kThreads, smem, stream>>>(
                            scratch.mid_codes, static_cast<const std::uint8_t*>(scratch.mid_scales),
                            experts.bank.down, grp, scratch.routed_sum, H, I);
                    } else {
                        constexpr auto kDn = mxfp8_grouped_down_mma_kernel<TN, false>;
                        const int smem =
                            common::prepare_shared<sizeof(Mxfp8MmaSmem<TN>), kDn, true>(dev);
                        kDn<<<std::max(dn_blocks, 1), Mxfp8MmaSmem<TN>::kThreads, smem, stream>>>(
                            scratch.mid_codes, static_cast<const std::uint8_t*>(scratch.mid_scales),
                            experts.bank.down, grp, scratch.contributions, H, I);
                    }
                    CUDA_CHECK(cudaGetLastError());
                });
            } else {
                dispatch_tile_n(width, [&]<int TN>() {
                    dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                        using ActT         = decltype(act);
                        constexpr auto kGu = fp8_grouped_gate_up_mma_kernel<TN, ActT>;
                        const int smem =
                            common::prepare_shared<sizeof(Fp8MmaSmem<TN>), kGu, true>(dev);
                        kGu<<<std::max(gu_blocks, 1), Fp8MmaSmem<TN>::kThreads, smem, stream>>>(
                            in_codes, static_cast<const float*>(in_scales), in_group_k,
                            experts.bank.gate_up, gu_m, grp, act, scratch.mid_codes,
                            static_cast<float*>(scratch.mid_scales), H, I);
                    });
                    CUDA_CHECK(cudaGetLastError());

                    if (use_atomic) {
                        constexpr auto kDn = fp8_grouped_down_mma_kernel<TN, true>;
                        const int smem =
                            common::prepare_shared<sizeof(Fp8MmaSmem<TN>), kDn, true>(dev);
                        kDn<<<std::max(dn_blocks, 1), Fp8MmaSmem<TN>::kThreads, smem, stream>>>(
                            scratch.mid_codes, static_cast<const float*>(scratch.mid_scales),
                            experts.bank.down, dn_m, grp, scratch.routed_sum, H, I);
                    } else {
                        constexpr auto kDn = fp8_grouped_down_mma_kernel<TN, false>;
                        const int smem =
                            common::prepare_shared<sizeof(Fp8MmaSmem<TN>), kDn, true>(dev);
                        kDn<<<std::max(dn_blocks, 1), Fp8MmaSmem<TN>::kThreads, smem, stream>>>(
                            scratch.mid_codes, static_cast<const float*>(scratch.mid_scales),
                            experts.bank.down, dn_m, grp, scratch.contributions, H, I);
                    }
                    CUDA_CHECK(cudaGetLastError());
                });
            }
        });
    if (use_tma) {
        auto dense = scratch;
        if (dynamic) { dense.grp.bucket = kDenseBucket; }
        launch_fp8_tma_grouped_pair(in_codes, in_scales, in_group_k, tokens, spec, experts.bank,
                                    dense, dev, stream);
    }

    if (shared_ready) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    if (use_atomic) {
        // With deferred shared down, the caller consumes the FP32 sum.
        if (!out) { return; }
        launch_finalize_routed_sum(scratch.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
    } else {
        launch_combine_contributions(scratch.contributions, route_ids, route_weights, subset,
                                     shared_out, shared_coeff, residual, out, out_dtype, epilogue,
                                     validity, H, tokens, K, stream);
    }
}

void launch_fp8_shared_expert(const __nv_bfloat16* x, std::int32_t tokens, const MoeFfnSpec& spec,
                              const SharedExpertWeights& weights, DeviceValidity validity,
                              float* mid_fp32, std::uint8_t* in_codes, void* in_scales,
                              std::uint8_t* mid_codes, void* mid_scales, __nv_bfloat16* out_bf16,
                              int small_t_limit, int dev, cudaStream_t stream) {
    if (common::moe_requires_a16(spec) || tokens <= small_t_limit) {
        if (mid_fp32 == nullptr || tokens > 65535) {
            throw std::invalid_argument("FP8 shared A16 requires FP32 scratch and at most 65535 tokens");
        }
        launch_fp8_shared_decode_internal(x, tokens, spec, weights, validity, mid_fp32, out_bf16,
                                          stream);
        return;
    }

    const std::int32_t H    = spec.hidden;
    const std::int32_t I    = spec.intermediate;
    const auto gu_view      = single_weight_as_expert_view(weights.gate_up);
    const auto dn_view      = single_weight_as_expert_view(weights.down);
    const Fp8ScaleMode gu_m = fp8_scale_mode_from_qtype(spec.gate_up_qtype);
    const Fp8ScaleMode dn_m = fp8_scale_mode_from_qtype(spec.down_qtype);
    const bool is_mxfp8     = (gu_m == Fp8ScaleMode::Mxfp8);

    if (gu_m == Fp8ScaleMode::RowBf16 && dn_m == Fp8ScaleMode::RowBf16 &&
        launch_fp8_row_shared_tma(x, tokens, spec, weights, validity, in_codes,
                                  static_cast<float*>(in_scales), mid_codes,
                                  static_cast<float*>(mid_scales), out_bf16, dev, stream)) {
        return;
    }

    launch_fp8_quantize_input(x, tokens, H, is_mxfp8, validity, in_codes, in_scales, nullptr,
                              stream);

    auto run_sh = [&]<int TN>() {
        const dim3 gu_grid((I + 63) / 64, (tokens + TN - 1) / TN);
        const dim3 dn_grid((H + 127) / 128, (tokens + TN - 1) / TN);
        if (is_mxfp8) {
            dispatch_moe_activation(spec.activation, [&](auto act) {
                using ActT = decltype(act);
                constexpr auto kGu = mxfp8_shared_gate_up_mma_kernel<TN, ActT>;
                const int smem = common::prepare_shared<sizeof(Mxfp8MmaSmem<TN>), kGu, true>(dev);
                kGu<<<gu_grid, Mxfp8MmaSmem<TN>::kThreads, smem, stream>>>(
                    in_codes, static_cast<const std::uint8_t*>(in_scales), gu_view, validity, act,
                    mid_codes, static_cast<std::uint8_t*>(mid_scales), H, I, tokens);
            });
            CUDA_CHECK(cudaGetLastError());
            constexpr auto kDn = mxfp8_shared_down_mma_kernel<TN>;
            const int smem = common::prepare_shared<sizeof(Mxfp8MmaSmem<TN>), kDn, true>(dev);
            kDn<<<dn_grid, Mxfp8MmaSmem<TN>::kThreads, smem, stream>>>(
                mid_codes, static_cast<const std::uint8_t*>(mid_scales), dn_view, validity,
                out_bf16, H, I, tokens);
            CUDA_CHECK(cudaGetLastError());
        } else {
            dispatch_moe_activation(spec.activation, [&](auto act) {
                using ActT = decltype(act);
                constexpr auto kGu = fp8_shared_gate_up_mma_kernel<TN, ActT>;
                const int smem = common::prepare_shared<sizeof(Fp8MmaSmem<TN>), kGu, true>(dev);
                kGu<<<gu_grid, Fp8MmaSmem<TN>::kThreads, smem, stream>>>(
                    in_codes, static_cast<const float*>(in_scales), gu_view, gu_m, validity, act,
                    mid_codes, static_cast<float*>(mid_scales), H, I, tokens);
            });
            CUDA_CHECK(cudaGetLastError());
            constexpr auto kDn = fp8_shared_down_mma_kernel<TN>;
            const int smem = common::prepare_shared<sizeof(Fp8MmaSmem<TN>), kDn, true>(dev);
            kDn<<<dn_grid, Fp8MmaSmem<TN>::kThreads, smem, stream>>>(
                mid_codes, static_cast<const float*>(mid_scales), dn_view, dn_m, validity, out_bf16,
                H, I, tokens);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (tokens >= 48) {
        run_sh.template operator()<64>();
    } else {
        run_sh.template operator()<32>();
    }
}

} // namespace ninfer::ops::sm12x::moe
