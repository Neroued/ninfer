#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

// High-throughput mbarrier A8 FP8 TMA MMA kernel for FP8_E4M3FN_BLOCK128X128_{FP32,BF16}.
// - Unit-scale SM12x MXFP8 MMA (common::mma_fp8_e4m3 / mma_fp8_e4m3_zero: 838 TF on 5090 / 250 TF on Spark).
// - Zero-producer-warp mbarrier pipeline + weight-prefetched PDL overlap with upstream quantize.
// - Ping-pong tile_acc[2] on 1-block/SM large-T schedules: spreads FP32 scale promotion evenly across
//   all 4 ks steps of the following tile/chunk for full Tensor Core + CUDA Core dual-issue overlap.
// - Zero-spill SMEM-staged 128-bit uint4 coalesced epilogue (eliminates SplitBf16Output STACK:216 spill).

#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sm12x::fp8_block {

struct NullSplitKTag {};

struct Fp8BlockA8Operands {
    const std::uint8_t* x_codes = nullptr; // [tokens, k] E4M3FN
    const float* x_scales       = nullptr; // [k / 128, tokens] FP32
    const std::uint8_t* w_codes = nullptr; // [rows, k] E4M3FN
    const void* w_scales        = nullptr; // [ceil(rows / 128), k / 128] FP32 or BF16
    int rows                    = 0;
    int k                       = 0;
    int tokens                  = 0;
    bool scale_is_bf16          = false;
};

template <int BlockRows, int BlockTokens, int WarpRows, int WarpTokens, int Stages = 2,
          int MinBlocksPerSm = 1, int RowChunks = 1>
struct Fp8BlockA8TmaSchedule {
    static constexpr int kBlockRows      = BlockRows;
    static constexpr int kBlockTokens    = BlockTokens;
    static constexpr int kBlockK         = 128;
    static constexpr int kWarpRows       = WarpRows;
    static constexpr int kWarpTokens     = WarpTokens;
    static constexpr int kWarpsRows      = BlockRows / WarpRows;
    static constexpr int kWarpsTokens    = BlockTokens / WarpTokens;
    static constexpr int kWarps          = kWarpsRows * kWarpsTokens;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kMmaTokens      = WarpTokens / 16;
    static constexpr int kMmaRows        = WarpRows / 8;
    static constexpr int kRowChunks      = RowChunks;
    static constexpr int kChunkMmaRows   = kMmaRows / RowChunks;
    static constexpr int kMmaK           = 4; // 128 / 32
    static constexpr int kStages         = Stages;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kCodeBytes      = Stages * (BlockRows + BlockTokens) * kBlockK;
    static constexpr int kBarrierOffset  = ((kCodeBytes + 127) / 128) * 128;
    static constexpr int kSharedBytes =
        kBarrierOffset + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));

    static_assert(BlockRows >= 64 && (BlockRows % 64) == 0);
    static_assert(BlockTokens >= 16 && (BlockTokens % 16) == 0);
    static_assert(WarpRows <= 128 && (128 % WarpRows) == 0 && (BlockRows % WarpRows) == 0);
    static_assert((BlockTokens % WarpTokens) == 0 && (WarpTokens % 16) == 0);
    static_assert(RowChunks >= 1 && (kMmaRows % RowChunks) == 0);
    static_assert(kWarps <= 12 && kSharedBytes <= 99 * 1024);
    static_assert(BlockTokens * (BlockRows + 8) * static_cast<int>(sizeof(__nv_bfloat16)) <=
                  kCodeBytes);
};

__device__ __forceinline__ int fp8_block_tma_swizzle_128b(int row, int logical_byte) {
    return logical_byte ^ ((row & 7) << 4);
}

__device__ __forceinline__ void fp8_block_raster_coords(int linear, int row_tiles, int token_tiles,
                                                        int raster_order, int group_size,
                                                        int& row_tile, int& token_tile) {
    if (raster_order == 0) {
        token_tile = linear / row_tiles;
        row_tile   = linear - token_tile * row_tiles;
    } else if (raster_order == 1 || group_size <= 1) {
        row_tile   = linear / token_tiles;
        token_tile = linear - row_tile * token_tiles;
    } else if (raster_order == 2) {
        const int group_span  = group_size * token_tiles;
        const int group       = linear / group_span;
        const int first_row   = group * group_size;
        const int active_rows = min(group_size, row_tiles - first_row);
        const int within      = linear - group * group_span;
        token_tile            = within / active_rows;
        row_tile              = first_row + (within - token_tile * active_rows);
    } else {
        const int group_span   = group_size * row_tiles;
        const int group        = linear / group_span;
        const int first_tok    = group * group_size;
        const int active_toks  = min(group_size, token_tiles - first_tok);
        const int within       = linear - group * group_span;
        row_tile               = within / active_toks;
        token_tile             = first_tok + (within - row_tile * active_toks);
    }
}

template <class S, class Epilogue>
inline constexpr int fp8_block_a8_barrier_offset = []() constexpr {
    constexpr int ep = linear_epilogue_bytes<S, Epilogue>;
    constexpr int sz = S::kCodeBytes > ep ? S::kCodeBytes : ep;
    return ((sz + 127) / 128) * 128;
}();

template <class S, class Epilogue>
inline constexpr int fp8_block_a8_shared_bytes =
    fp8_block_a8_barrier_offset<S, Epilogue> + 2 * S::kStages * static_cast<int>(sizeof(std::uint64_t));

// SplitMode: 0 = None, 1 = Uniform (NullSplitKTag dedup), 2 = TailWave (full->output, tail->compact partials)
template <class S, bool Full, int SplitMode, class Output, class Epilogue, bool PairedRows = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void fp8_block_a8_tma_kernel(
    const __grid_constant__ fp8_row::Fp8TmaDescriptors maps, Fp8BlockA8Operands p, Output output,
    Epilogue epilogue, float* __restrict__ split_partials, int raster_order, int group_size,
    int full_tiles, int tail_tiles, int split_ctas) {
    constexpr int BR   = S::kBlockRows;
    constexpr int BT   = S::kBlockTokens;
    constexpr int BK   = S::kBlockK;
    constexpr int ST   = S::kStages;
    constexpr int MT   = S::kMmaTokens;
    constexpr int MR   = S::kMmaRows;
    constexpr int RC   = S::kRowChunks;
    constexpr int MR_C = S::kChunkMmaRows;
    static_assert(!PairedRows || (SplitMode == 0 && (BR == 64 || BR == 128 || (BR == 192 && RC == 2))));

    const int row_tiles   = Full ? (p.rows / BR) : common::div_up(p.rows, BR);
    const int token_tiles = Full ? (p.tokens / BT) : common::div_up(p.tokens, BT);
    const int k_blocks    = p.k / BK;

    int linear_tile  = static_cast<int>(blockIdx.x);
    int split_idx    = 0;
    int partial_slot = -1;
    int kt_begin     = 0;
    int kt_count     = k_blocks;

    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = k_blocks / splits;
        const int rem    = k_blocks - per * splits;
        kt_begin         = split_idx * per + (split_idx < rem ? split_idx : rem);
        kt_count         = per + (split_idx < rem ? 1 : 0);
    } else if constexpr (SplitMode == 2) {
        if (linear_tile >= full_tiles) {
            partial_slot         = linear_tile - full_tiles;
            const int base       = split_ctas / tail_tiles;
            const int extra      = split_ctas - base * tail_tiles;
            const int pivot      = extra * (base + 1);
            const int tail_idx   = partial_slot < pivot
                                       ? (partial_slot / (base + 1))
                                       : (extra + (partial_slot - pivot) / base);
            const int parts      = base + (tail_idx < extra ? 1 : 0);
            const int first_slot = tail_idx * base + (tail_idx < extra ? tail_idx : extra);
            const int part_idx   = partial_slot - first_slot;
            linear_tile          = full_tiles + tail_idx;
            const int per        = k_blocks / parts;
            const int rem        = k_blocks - per * parts;
            kt_begin             = part_idx * per + (part_idx < rem ? part_idx : rem);
            kt_count             = per + (part_idx < rem ? 1 : 0);
        }
    }

    int row_tile = 0, token_tile = 0;
    fp8_block_raster_coords(linear_tile, row_tiles, token_tiles, raster_order, group_size,
                            row_tile, token_tile);
    const int row_begin   = row_tile * (PairedRows ? (BR / 2) : BR);
    const int token_begin = token_tile * BT;
    const int token_limit = p.tokens;

    extern __shared__ __align__(128) unsigned char shared_raw[];
    auto* act_smem        = shared_raw;
    auto* wt_smem         = act_smem + ST * BT * BK;
    constexpr int kBarOff = PairedRows ? fp8_block_a8_barrier_offset<S, Epilogue> : S::kBarrierOffset;
    auto* full            = reinterpret_cast<std::uint64_t*>(shared_raw + kBarOff);
    auto* empty           = full + ST;

    auto issue_weight_stage = [&](int s, int kt_abs) {
        if constexpr (PairedRows) {
            common::tma_load_2d(wt_smem + s * BR * BK, &maps.weight, kt_abs * BK, row_begin,
                                full + s);
            common::tma_load_2d(wt_smem + s * BR * BK + (BR / 2) * BK, &maps.weight, kt_abs * BK,
                                row_begin + (p.rows >> 1), full + s);
        } else {
            common::tma_load_2d(wt_smem + s * BR * BK, &maps.weight, kt_abs * BK, row_begin,
                                full + s);
        }
    };

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, S::kWarps);
        }
        common::cta_mbarrier_fence_init();
        // Prefetch Stage-0 weights BEFORE PDL wait so weight TMA overlaps upstream quantize.
        if (kt_count > 0) {
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * BK);
            issue_weight_stage(0, kt_begin);
        }
    }
    __syncthreads();

    // All threads synchronize PDL dependency before reading x_scales or launching activation TMA.
    pdl::wait_for_dependencies();

    if (threadIdx.x == 0 && kt_count > 0) {
        common::tma_load_2d(act_smem, &maps.activation, kt_begin * BK, token_begin, full + 0);
        const int preload = min(ST, kt_count);
        for (int s = 1; s < preload; ++s) {
            common::cta_mbarrier_arrive_expect_tx(full + s, (BT + BR) * BK);
            common::tma_load_2d(act_smem + s * BT * BK, &maps.activation,
                                (kt_begin + s) * BK, token_begin, full + s);
            issue_weight_stage(s, kt_begin + s);
        }
    }

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp_token = warp / S::kWarpsRows;
    const int warp_row   = warp % S::kWarpsRows;

    const int a_mat      = lane >> 3;
    const int a_row_off  = (lane & 7) + ((a_mat & 1) << 3);
    const int a_col_byte = (a_mat >> 1) * 16;
    const int b_row_off  = lane & 7;
    const int b_col_byte = ((lane >> 3) & 1) * 16;

    const int max_w_row_blk = (p.rows - 1) >> 7;
    const auto phys_scale_blk = [&](int local_r) -> int {
        const int half_n = p.rows >> 1;
        const int pr = PairedRows
                           ? (local_r < (BR / 2) ? (row_begin + local_r)
                                                 : (row_begin + (local_r - BR / 2) + half_n))
                           : (row_begin + local_r);
        const int blk = pr >> 7;
        return Full ? blk : (blk < max_w_row_blk ? blk : max_w_row_blk);
    };
    const int w_row_blk0         = phys_scale_blk(warp_row * S::kWarpRows);
    const int w_row_blk1         = (PairedRows && BR == 192)
                                       ? phys_scale_blk(warp_row * S::kWarpRows + S::kWarpRows / 2)
                                       : w_row_blk0;
    const std::int64_t w_sc_off0 = static_cast<std::int64_t>(w_row_blk0) * k_blocks;
    const std::int64_t w_sc_off1 = static_cast<std::int64_t>(w_row_blk1) * k_blocks;
    const int tok_base           = token_begin + warp_token * S::kWarpTokens + (lane >> 2);

    float global_acc[MT][MR][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int mr = 0; mr < MR; ++mr) {
            global_acc[mt][mr][0] = 0.0F;
            global_acc[mt][mr][1] = 0.0F;
            global_acc[mt][mr][2] = 0.0F;
            global_acc[mt][mr][3] = 0.0F;
        }
    }

#pragma unroll 1
    for (int kt = 0; kt < kt_count; ++kt) {
        const int stage             = kt % ST;
        const unsigned phase        = static_cast<unsigned>((kt / ST) & 1);
        const int kt_global         = (SplitMode == 0) ? kt : (kt_begin + kt);
        const std::uint8_t* a_stage = act_smem + stage * BT * BK;
        const std::uint8_t* b_stage = wt_smem + stage * BR * BK;

        const float w_scale0 =
            load_fp8_block_scale(p.w_scales, w_sc_off0 + kt_global, p.scale_is_bf16);
        const float w_scale1 = (PairedRows && BR == 192)
                                   ? load_fp8_block_scale(p.w_scales, w_sc_off1 + kt_global,
                                                          p.scale_is_bf16)
                                   : w_scale0;
        const float* x_scale_col = p.x_scales + static_cast<std::int64_t>(kt_global) * p.tokens;
        float x_sc0[MT], x_sc1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = tok_base + mt * 16;
            const int t1 = t0 + 8;
            x_sc0[mt] =
                (Full || t0 < token_limit) ? common::load_ldg<float>(x_scale_col + t0) : 0.0F;
            x_sc1[mt] =
                (Full || t1 < token_limit) ? common::load_ldg<float>(x_scale_col + t1) : 0.0F;
        }

        common::cta_mbarrier_wait(full + stage, phase);

        float tile_acc[MT][MR_C][4];
        unsigned a_frag[MT][4];
        unsigned b_frag[2][2];

        auto load_b = [&](int buf, int ks, int mr_global) {
            const int r  = warp_row * S::kWarpRows + mr_global * 8 + b_row_off;
            const int pb = fp8_block_tma_swizzle_128b(r, ks * 32 + b_col_byte);
            common::ldmatrix_x2(b_frag[buf][0], b_frag[buf][1],
                                common::smem_addr(b_stage + r * BK + pb));
        };

#pragma unroll
        for (int rc = 0; rc < RC; ++rc) {
            const float w_scale = (PairedRows && BR == 192 && rc == 1) ? w_scale1 : w_scale0;
            float s0[MT], s1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                s0[mt] = x_sc0[mt] * w_scale;
                s1[mt] = x_sc1[mt] * w_scale;
            }
            const int mr_base = rc * MR_C;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r  = warp_token * S::kWarpTokens + mt * 16 + a_row_off;
                    const int pb = fp8_block_tma_swizzle_128b(r, ks * 32 + a_col_byte);
                    common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                        a_frag[mt][3],
                                        common::smem_addr(a_stage + r * BK + pb));
                }
                load_b(0, ks, mr_base);
#pragma unroll
                for (int mr_c = 0; mr_c < MR_C; ++mr_c) {
                    const int cur = mr_c & 1;
                    if (mr_c + 1 < MR_C) { load_b(cur ^ 1, ks, mr_base + mr_c + 1); }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (ks == 0) {
                            common::mma_fp8_e4m3_zero(
                                tile_acc[mt][mr_c][0], tile_acc[mt][mr_c][1],
                                tile_acc[mt][mr_c][2], tile_acc[mt][mr_c][3],
                                a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                b_frag[cur][0], b_frag[cur][1]);
                        } else {
                            common::mma_fp8_e4m3(
                                tile_acc[mt][mr_c][0], tile_acc[mt][mr_c][1],
                                tile_acc[mt][mr_c][2], tile_acc[mt][mr_c][3],
                                a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                b_frag[cur][0], b_frag[cur][1]);
                        }
                    }
                    if (ks == 3 && mr_c > 0) {
                        const int prev_c = mr_c - 1;
                        const int prev_g = mr_base + prev_c;
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            global_acc[mt][prev_g][0] = __fmaf_rn(
                                tile_acc[mt][prev_c][0], s0[mt], global_acc[mt][prev_g][0]);
                            global_acc[mt][prev_g][1] = __fmaf_rn(
                                tile_acc[mt][prev_c][1], s0[mt], global_acc[mt][prev_g][1]);
                            global_acc[mt][prev_g][2] = __fmaf_rn(
                                tile_acc[mt][prev_c][2], s1[mt], global_acc[mt][prev_g][2]);
                            global_acc[mt][prev_g][3] = __fmaf_rn(
                                tile_acc[mt][prev_c][3], s1[mt], global_acc[mt][prev_g][3]);
                        }
                    }
                }
            }
            if (rc == RC - 1) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) { common::cta_mbarrier_arrive(empty + stage); }
                if (threadIdx.x == 0 && kt + ST < kt_count) {
                    common::cta_mbarrier_wait(empty + stage, phase);
                    common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                    common::tma_load_2d(act_smem + stage * BT * BK, &maps.activation,
                                        (kt_global + ST) * BK, token_begin, full + stage);
                    issue_weight_stage(stage, kt_global + ST);
                }
            }
            {
                constexpr int last_c = MR_C - 1;
                const int last_g     = mr_base + last_c;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    global_acc[mt][last_g][0] =
                        __fmaf_rn(tile_acc[mt][last_c][0], s0[mt], global_acc[mt][last_g][0]);
                    global_acc[mt][last_g][1] =
                        __fmaf_rn(tile_acc[mt][last_c][1], s0[mt], global_acc[mt][last_g][1]);
                    global_acc[mt][last_g][2] =
                        __fmaf_rn(tile_acc[mt][last_c][2], s1[mt], global_acc[mt][last_g][2]);
                    global_acc[mt][last_g][3] =
                        __fmaf_rn(tile_acc[mt][last_c][3], s1[mt], global_acc[mt][last_g][3]);
                }
            }
        }
    }

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }

    if constexpr (SplitMode == 1) {
        const std::int64_t split_base =
            static_cast<std::int64_t>(split_idx) * static_cast<std::int64_t>(p.rows) * p.tokens;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = tok_base + mt * 16;
            const int t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r0 = row_begin + warp_row * S::kWarpRows + mr * 8 + ((lane & 3) << 1);
                if (!Full && r0 >= p.rows) { continue; }
                if (Full || t0 < token_limit) {
                    *reinterpret_cast<float2*>(split_partials + split_base +
                                               static_cast<std::int64_t>(t0) * p.rows + r0) =
                        make_float2(global_acc[mt][mr][0], global_acc[mt][mr][1]);
                }
                if (Full || t1 < token_limit) {
                    *reinterpret_cast<float2*>(split_partials + split_base +
                                               static_cast<std::int64_t>(t1) * p.rows + r0) =
                        make_float2(global_acc[mt][mr][2], global_acc[mt][mr][3]);
                }
            }
        }
    } else {
        if constexpr (SplitMode == 2) {
            if (partial_slot >= 0) {
                float* dst_tile = split_partials + static_cast<std::int64_t>(partial_slot) *
                                                       static_cast<std::int64_t>(BT) * BR;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int tl0 = warp_token * S::kWarpTokens + mt * 16 + (lane >> 2);
                    const int tl1 = tl0 + 8;
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        const int rl0 = warp_row * S::kWarpRows + mr * 8 + ((lane & 3) << 1);
                        *reinterpret_cast<float2*>(dst_tile + static_cast<std::int64_t>(tl0) * BR +
                                                   rl0) =
                            make_float2(global_acc[mt][mr][0], global_acc[mt][mr][1]);
                        *reinterpret_cast<float2*>(dst_tile + static_cast<std::int64_t>(tl1) * BR +
                                                   rl0) =
                            make_float2(global_acc[mt][mr][2], global_acc[mt][mr][3]);
                    }
                }
                return;
            }
        }
        if constexpr (PairedRows) {
            __syncthreads();
            epilogue.template finish_tile<S, Full>(output, shared_raw, global_acc, row_begin,
                                                   token_begin, p.rows, token_limit);
        } else {
            // Stage BF16 results into retired TMA SMEM so global_acc dies before SplitBf16Output
            // addressing runs (STACK:216 -> STACK:0) and emit 128-bit coalesced uint4 stores.
            __syncthreads();
            constexpr int kOutStride = BR + 8;
            auto* smem_out           = reinterpret_cast<__nv_bfloat16*>(shared_raw);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int lt0 = warp_token * S::kWarpTokens + mt * 16 + (lane >> 2);
                const int lt1 = lt0 + 8;
                const int t0  = token_begin + lt0;
                const int t1  = token_begin + lt1;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int lr0 = warp_row * S::kWarpRows + mr * 8 + ((lane & 3) << 1);
                    const int r0  = row_begin + lr0;
                    if (!Full && r0 >= p.rows) { continue; }
                    if (Full || t0 < token_limit) {
                        const float o0 = epilogue.apply(r0, t0, global_acc[mt][mr][0]);
                        const float o1 = epilogue.apply(r0 + 1, t0, global_acc[mt][mr][1]);
                        *reinterpret_cast<__nv_bfloat162*>(smem_out + lt0 * kOutStride + lr0) =
                            __floats2bfloat162_rn(o0, o1);
                    }
                    if (Full || t1 < token_limit) {
                        const float o2 = epilogue.apply(r0, t1, global_acc[mt][mr][2]);
                        const float o3 = epilogue.apply(r0 + 1, t1, global_acc[mt][mr][3]);
                        *reinterpret_cast<__nv_bfloat162*>(smem_out + lt1 * kOutStride + lr0) =
                            __floats2bfloat162_rn(o2, o3);
                    }
                }
            }
            __syncthreads();

            constexpr int kVecCols = BR / 8;
            constexpr int kTotalV  = BT * kVecCols;
            if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
                const bool vec_ok = Full || output.can_vector_store(row_begin, BR, p.rows);
#pragma unroll 1
                for (int vec = static_cast<int>(threadIdx.x); vec < kTotalV; vec += S::kThreads) {
                    const int lt = vec / kVecCols;
                    const int lr = (vec - lt * kVecCols) * 8;
                    const int gt = token_begin + lt;
                    if (Full || gt < token_limit) {
                        if (vec_ok) {
                            output.store_vector(row_begin + lr, gt,
                                                common::load_vec<uint4>(smem_out + lt * kOutStride + lr));
                        } else {
                            const __nv_bfloat16* src = smem_out + lt * kOutStride + lr;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if (row_begin + lr + i < p.rows) {
                                    *output.at(row_begin + lr + i, gt) = src[i];
                                }
                            }
                        }
                    }
                }
            } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
                ContiguousBf16Output fast_out{};
                int fast_row0      = 0;
                const bool is_fast = (Full || row_begin + BR <= p.rows) &&
                                     output.try_resolve_contiguous(row_begin, BR, fast_out, fast_row0);
#pragma unroll 1
                for (int vec = static_cast<int>(threadIdx.x); vec < kTotalV; vec += S::kThreads) {
                    const int lt = vec / kVecCols;
                    const int lr = (vec - lt * kVecCols) * 8;
                    const int gt = token_begin + lt;
                    if (Full || gt < token_limit) {
                        if (is_fast) {
                            fast_out.store_vector(
                                fast_row0 + lr, gt,
                                common::load_vec<uint4>(smem_out + lt * kOutStride + lr));
                        } else {
                            const __nv_bfloat16* src = smem_out + lt * kOutStride + lr;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if (Full || row_begin + lr + i < p.rows) {
                                    *output.at(row_begin + lr + i, gt) = src[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <class Schedule, bool PairedRows = false, class Output, class Epilogue>
void launch_fp8_block_a8_tma(const Fp8BlockA8Operands& p, Output output, Epilogue epilogue,
                             float* split_partials, const RuntimeTileSchedule& sched,
                             int dev, cudaStream_t stream, bool join_pdl = false) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        if constexpr (!PairedRows) {
            constexpr int bytes = Schedule::kSharedBytes;
            (void)sm12x::maybe_capture_occ(
                fp8_block_a8_tma_kernel<Schedule, true, 0, Output, Epilogue>,
                Schedule::kThreads, bytes);
        }
        return;
    }
    if (!p.x_codes || !p.x_scales || !p.w_codes || !p.w_scales || p.rows <= 0 || p.k <= 0 ||
        p.tokens <= 0) {
        throw std::invalid_argument("FP8_BLOCK A8 TMA: invalid operands");
    }
    if ((p.rows % 64) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8 TMA: requires rows % 64 == 0 and K % 128 == 0");
    }

    if constexpr (PairedRows) {
        if ((p.rows % Schedule::kBlockRows) != 0) {
            throw std::invalid_argument("FP8_BLOCK A8 TMA paired: requires rows % BlockRows == 0");
        }
    }
    const fp8_row::Fp8TmaDescriptors maps{
        fp8_row::fp8_tma_map(p.x_codes, p.tokens, p.k, Schedule::kBlockTokens, Schedule::kBlockK),
        fp8_row::fp8_tma_map(p.w_codes, p.rows, p.k,
                             PairedRows ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows,
                             Schedule::kBlockK),
    };

    const bool full_tile =
        (p.rows % Schedule::kBlockRows) == 0 && (p.tokens % Schedule::kBlockTokens) == 0;
    const int row_tiles   = common::div_up(p.rows, Schedule::kBlockRows);
    const int token_tiles = common::div_up(p.tokens, Schedule::kBlockTokens);
    const int base_tiles  = row_tiles * token_tiles;
    const int k_blocks    = p.k / Schedule::kBlockK;

    RuntimeTileSchedule eff_sched = sched;
    if (eff_sched.grid_ctas <= 0 || eff_sched.tiles_m != row_tiles ||
        eff_sched.tiles_n != token_tiles) {
        common::RasterPlan rp{sched.raster_order, std::max<std::int32_t>(1, sched.group_size)};
        common::SplitKPlan skp{};
        eff_sched = make_runtime_schedule(p.rows, p.tokens, p.k, Schedule::kBlockRows,
                                          Schedule::kBlockTokens, Schedule::kBlockK, rp, skp);
    }
    if (split_partials == nullptr && eff_sched.split_k_mode != common::SplitKMode::None) {
        common::RasterPlan rp{eff_sched.raster_order, eff_sched.group_size};
        common::SplitKPlan skp{};
        eff_sched = make_runtime_schedule(p.rows, p.tokens, p.k, Schedule::kBlockRows,
                                          Schedule::kBlockTokens, Schedule::kBlockK, rp, skp);
    }

    const int raster_order = static_cast<int>(eff_sched.raster_order);
    const int group_size   = std::max<int>(1, static_cast<int>(eff_sched.group_size));

    if constexpr (!PairedRows) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform && eff_sched.uniform_splits > 1) {
            const int eff_splits = std::min<int>(eff_sched.uniform_splits, k_blocks);
            const dim3 grid(static_cast<unsigned>(base_tiles), static_cast<unsigned>(eff_splits));
            const auto go = [&]<bool Full>(std::bool_constant<Full>) {
                constexpr auto kernel =
                    fp8_block_a8_tma_kernel<Schedule, Full, 1, NullSplitKTag, NullSplitKTag>;
                constexpr int bytes = Schedule::kSharedBytes;
                (void)common::prepare_shared<bytes, kernel>(dev);
                if (join_pdl) {
                    const pdl::LaunchConfig lcfg{grid, dim3(Schedule::kThreads),
                                                 static_cast<std::size_t>(bytes), stream};
                    CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, NullSplitKTag{},
                                                     NullSplitKTag{}, split_partials, raster_order,
                                                     group_size, 0, 0, 0));
                } else {
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, NullSplitKTag{}, NullSplitKTag{}, split_partials, raster_order,
                        group_size, 0, 0, 0);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (full_tile) go(std::true_type{});
            else go(std::false_type{});
            eff_sched.uniform_splits = eff_splits;
            launch_split_k_reduce(eff_sched, split_partials, p.rows, p.tokens, Schedule::kBlockRows,
                                  Schedule::kBlockTokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        } else if (eff_sched.split_k_mode == common::SplitKMode::TailWave &&
                   eff_sched.tail_tiles > 0) {
            const unsigned grid = static_cast<unsigned>(eff_sched.grid_ctas);
            const auto go       = [&]<bool Full>(std::bool_constant<Full>) {
                constexpr auto kernel = fp8_block_a8_tma_kernel<Schedule, Full, 2, Output, Epilogue>;
                constexpr int bytes   = Schedule::kSharedBytes;
                (void)common::prepare_shared<bytes, kernel>(dev);
                if (join_pdl) {
                    const pdl::LaunchConfig lcfg{dim3(grid), dim3(Schedule::kThreads),
                                                 static_cast<std::size_t>(bytes), stream};
                    CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, epilogue,
                                                     split_partials, raster_order, group_size,
                                                     eff_sched.full_tiles, eff_sched.tail_tiles,
                                                     eff_sched.split_ctas));
                } else {
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, output, epilogue, split_partials, raster_order, group_size,
                        eff_sched.full_tiles, eff_sched.tail_tiles, eff_sched.split_ctas);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (full_tile) go(std::true_type{});
            else go(std::false_type{});
            launch_split_k_reduce(eff_sched, split_partials, p.rows, p.tokens, Schedule::kBlockRows,
                                  Schedule::kBlockTokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned grid = static_cast<unsigned>(base_tiles);
            const auto go       = [&]<bool Full>(std::bool_constant<Full>) {
                constexpr auto kernel = fp8_block_a8_tma_kernel<Schedule, Full, 0, Output, Epilogue>;
                constexpr int bytes   = Schedule::kSharedBytes;
                (void)common::prepare_shared<bytes, kernel>(dev);
                if (join_pdl) {
                    const pdl::LaunchConfig lcfg{dim3(grid), dim3(Schedule::kThreads),
                                                 static_cast<std::size_t>(bytes), stream};
                    CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, epilogue,
                                                     nullptr, raster_order, group_size, 0, 0, 0));
                } else {
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, output, epilogue, nullptr, raster_order, group_size, 0, 0, 0);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (full_tile) go(std::true_type{});
            else go(std::false_type{});
        }
    } else {
        const unsigned grid = static_cast<unsigned>(base_tiles);
        const auto go       = [&]<bool Full>(std::bool_constant<Full>) {
            constexpr auto kernel =
                fp8_block_a8_tma_kernel<Schedule, Full, 0, Output, Epilogue, true>;
            constexpr int bytes = fp8_block_a8_shared_bytes<Schedule, Epilogue>;
            (void)common::prepare_shared<bytes, kernel>(dev);
            if (join_pdl) {
                const pdl::LaunchConfig lcfg{dim3(grid), dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(bytes), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, epilogue, nullptr,
                                                 raster_order, group_size, 0, 0, 0));
            } else {
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    maps, p, output, epilogue, nullptr, raster_order, group_size, 0, 0, 0);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (full_tile) go(std::true_type{});
        else go(std::false_type{});
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
