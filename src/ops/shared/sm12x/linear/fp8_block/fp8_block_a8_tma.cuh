#pragma once

// High-throughput warp-specialized A8 FP8 TMA MMA kernel for FP8_E4M3FN_BLOCK128X128_FP32.
// - Unit-scale SM12x MXFP8 MMA (common::mma_fp8_e4m3: 838 TF on RTX 5090 / 250 TF on Spark).
// - Dedicated TMA producer warp (zero __syncthreads() in K-loop).
// - Zero-chunking single-pass SMEM reads with streamed ping-pong b_frag[2][2] (4 regs instead
//   of 16) so every tile compiles with STACK:0 / LOCAL:0.
// - Preloads w_scale and x_scales[MT] before the 4-step MMA inner loop so FP32 block-scale
//   promotion executes with zero scale-load latency while TMA overlaps the next stage.

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/shared/sm12x/linear/core/tile_scheduler.cuh"
#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/epilogue/epilogue.cuh"
#include "ops/shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "ops/shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"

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
    const float* w_scales       = nullptr; // [ceil(rows / 128), k / 128] FP32
    int rows                    = 0;
    int k                       = 0;
    int tokens                  = 0;
};

template <int BlockRows, int BlockTokens, int WarpRows, int WarpTokens, int Stages = 2,
          int MinBlocksPerSm = 1, int RasterGroupRows = 8>
struct Fp8BlockA8TmaSchedule {
    static constexpr int kBlockRows       = BlockRows;
    static constexpr int kBlockTokens     = BlockTokens;
    static constexpr int kBlockK          = 128;
    static constexpr int kWarpRows        = WarpRows;
    static constexpr int kWarpTokens      = WarpTokens;
    static constexpr int kWarpsRows       = BlockRows / WarpRows;
    static constexpr int kWarpsTokens     = BlockTokens / WarpTokens;
    static constexpr int kConsumerWarps   = kWarpsRows * kWarpsTokens;
    static constexpr int kConsumerThreads = kConsumerWarps * 32;
    static constexpr int kProducerThreads = 32;
    static constexpr int kThreads         = kConsumerThreads + kProducerThreads;
    static constexpr int kMmaTokens       = WarpTokens / 16;
    static constexpr int kMmaRows         = WarpRows / 8;
    static constexpr int kMmaK            = 4; // 128 / 32
    static constexpr int kStages          = Stages;
    static constexpr int kMinBlocksPerSm  = MinBlocksPerSm;
    static constexpr int kRasterGroupRows = RasterGroupRows;
    static constexpr int kCodeBytes       = Stages * (BlockRows + BlockTokens) * kBlockK;
    static constexpr int kBarrierOffset   = ((kCodeBytes + 127) / 128) * 128;
    static constexpr int kSharedBytes =
        kBarrierOffset + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));

    static_assert(BlockRows >= 64 && (BlockRows % 64) == 0);
    static_assert(BlockTokens >= 16 && (BlockTokens % 16) == 0);
    static_assert(WarpRows <= 128 && (128 % WarpRows) == 0 && (BlockRows % WarpRows) == 0);
    static_assert((BlockTokens % WarpTokens) == 0 && (WarpTokens % 16) == 0);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

__device__ __forceinline__ int fp8_block_tma_swizzle_128b(int row, int logical_byte) {
    return logical_byte ^ ((row & 7) << 4);
}

template <class S>
__device__ __forceinline__ void fp8_block_raster_coords(int linear, int row_tiles, int token_tiles,
                                                        int& row_tile, int& token_tile) {
    constexpr int group_rows = S::kRasterGroupRows;
    if constexpr (group_rows <= 1) {
        row_tile   = linear / token_tiles;
        token_tile = linear - row_tile * token_tiles;
    } else {
        const int group_span  = group_rows * token_tiles;
        const int group       = linear / group_span;
        const int first_row   = group * group_rows;
        const int active_rows = min(group_rows, row_tiles - first_row);
        const int within      = linear - group * group_span;
        row_tile              = first_row + within % active_rows;
        token_tile            = within / active_rows;
    }
}

template <class S, bool Full, bool SplitK, class Output, class Epilogue>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void fp8_block_a8_tma_kernel(
    const __grid_constant__ fp8_row::Fp8TmaDescriptors maps, Fp8BlockA8Operands p, Output output,
    Epilogue epilogue, float* __restrict__ split_partials, int token_offset, int count) {
    constexpr int BR = S::kBlockRows;
    constexpr int BT = S::kBlockTokens;
    constexpr int BK = S::kBlockK;
    constexpr int ST = S::kStages;
    constexpr int MT = S::kMmaTokens;
    constexpr int MR = S::kMmaRows;

    const int row_tiles   = p.rows / BR;
    const int token_tiles = common::div_up(count, BT);
    const int k_blocks    = p.k / BK;

    int row_tile = 0, token_tile = 0;
    fp8_block_raster_coords<S>(static_cast<int>(blockIdx.x), row_tiles, token_tiles, row_tile,
                               token_tile);
    const int row_begin   = row_tile * BR;
    const int token_begin = token_offset + token_tile * BT;
    const int token_limit = token_offset + count;

    int split_idx = 0;
    int kt_begin  = 0;
    int kt_count  = k_blocks;
    if constexpr (SplitK) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        kt_begin         = (k_blocks * split_idx) / splits;
        const int kt_end = (k_blocks * (split_idx + 1)) / splits;
        kt_count         = kt_end - kt_begin;
    }

    extern __shared__ __align__(128) unsigned char shared_raw[];
    auto* act_smem = shared_raw;
    auto* wt_smem  = act_smem + ST * BT * BK;
    auto* full     = reinterpret_cast<std::uint64_t*>(shared_raw + S::kBarrierOffset);
    auto* empty    = full + ST;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < S::kProducerThreads) {
        if (threadIdx.x == 0) {
            for (int kt = 0; kt < kt_count; ++kt) {
                const int stage = kt % ST;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / ST) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                common::tma_load_2d(act_smem + stage * BT * BK, &maps.activation,
                                    (kt_begin + kt) * BK, token_begin, full + stage);
                common::tma_load_2d(wt_smem + stage * BR * BK, &maps.weight,
                                    (kt_begin + kt) * BK, row_begin, full + stage);
            }
        }
        return;
    }

    const int tid        = static_cast<int>(threadIdx.x) - S::kProducerThreads;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int warp_token = warp / S::kWarpsRows;
    const int warp_row   = warp % S::kWarpsRows;

    const int a_mat      = lane >> 3;
    const int a_row_off  = (lane & 7) + ((a_mat & 1) << 3);
    const int a_col_byte = (a_mat >> 1) * 16;
    const int b_row_off  = lane & 7;
    const int b_col_byte = ((lane >> 3) & 1) * 16;

    const int w_row_blk      = (row_begin + warp_row * S::kWarpRows) >> 7;
    const float* w_scale_row = p.w_scales + static_cast<std::int64_t>(w_row_blk) * k_blocks;
    const int tok_base       = token_begin + warp_token * S::kWarpTokens + (lane >> 2);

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
        const int kt_global         = kt_begin + kt;
        const std::uint8_t* a_stage = act_smem + stage * BT * BK;
        const std::uint8_t* b_stage = wt_smem + stage * BR * BK;

        // Preload scalar scales into registers BEFORE MMA so scale load latency is 100% hidden!
        const float w_scale      = common::load_ldg<float>(w_scale_row + kt_global);
        const float* x_scale_col = p.x_scales + static_cast<std::int64_t>(kt_global) * p.tokens;
        float xs0[MT], xs1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = tok_base + mt * 16;
            const int t1 = t0 + 8;
            xs0[mt]      = (Full || t0 < token_limit) ? common::load_ldg<float>(x_scale_col + t0) : 0.0F;
            xs1[mt]      = (Full || t1 < token_limit) ? common::load_ldg<float>(x_scale_col + t1) : 0.0F;
        }

        common::cta_mbarrier_wait(full + stage, (kt / ST) & 1U);

        float tile_acc[MT][MR][4] = {};
        unsigned a_frag[MT][4];
        unsigned b_frag[2][2];

        auto load_b = [&](int buf, int ks, int mr) {
            const int r  = warp_row * S::kWarpRows + mr * 8 + b_row_off;
            const int pb = fp8_block_tma_swizzle_128b(r, ks * 32 + b_col_byte);
            common::ldmatrix_x2(b_frag[buf][0], b_frag[buf][1],
                                common::smem_addr(b_stage + r * BK + pb));
        };

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r  = warp_token * S::kWarpTokens + mt * 16 + a_row_off;
                const int pb = fp8_block_tma_swizzle_128b(r, ks * 32 + a_col_byte);
                common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                    common::smem_addr(a_stage + r * BK + pb));
            }
            load_b(0, ks, 0);
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int cur = mr & 1;
                if (mr + 1 < MR) { load_b(cur ^ 1, ks, mr + 1); }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    common::mma_fp8_e4m3(tile_acc[mt][mr][0], tile_acc[mt][mr][1],
                                         tile_acc[mt][mr][2], tile_acc[mt][mr][3],
                                         a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                         a_frag[mt][3], b_frag[cur][0], b_frag[cur][1]);
                }
            }
        }

        // Release stage BEFORE FP32 promotion so TMA overlaps next tile load with scale FMAs!
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + stage); }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float s0 = xs0[mt] * w_scale;
            const float s1 = xs1[mt] * w_scale;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                global_acc[mt][mr][0] = __fmaf_rn(tile_acc[mt][mr][0], s0, global_acc[mt][mr][0]);
                global_acc[mt][mr][1] = __fmaf_rn(tile_acc[mt][mr][1], s0, global_acc[mt][mr][1]);
                global_acc[mt][mr][2] = __fmaf_rn(tile_acc[mt][mr][2], s1, global_acc[mt][mr][2]);
                global_acc[mt][mr][3] = __fmaf_rn(tile_acc[mt][mr][3], s1, global_acc[mt][mr][3]);
            }
        }
    }

    if constexpr (SplitK) {
        const std::int64_t split_base =
            static_cast<std::int64_t>(split_idx) * static_cast<std::int64_t>(p.rows) * p.tokens;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = tok_base + mt * 16;
            const int t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r0 = row_begin + warp_row * S::kWarpRows + mr * 8 + ((lane & 3) << 1);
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
        const auto tile_output = linear_output_tile<BR>(output, row_begin);
        const auto store_pair  = [&](int r0, int tok, float v0, float v1) {
            const float o0 = epilogue.apply(r0, tok, v0);
            const float o1 = epilogue.apply(r0 + 1, tok, v1);
            if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
                *reinterpret_cast<__nv_bfloat162*>(tile_output.at(r0, tok)) =
                    __floats2bfloat162_rn(o0, o1);
            } else {
                tile_output.store(r0, tok, o0);
                tile_output.store(r0 + 1, tok, o1);
            }
        };
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = tok_base + mt * 16;
            const int t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r0 = row_begin + warp_row * S::kWarpRows + mr * 8 + ((lane & 3) << 1);
                if (Full || t0 < token_limit) {
                    store_pair(r0, t0, global_acc[mt][mr][0], global_acc[mt][mr][1]);
                }
                if (Full || t1 < token_limit) {
                    store_pair(r0, t1, global_acc[mt][mr][2], global_acc[mt][mr][3]);
                }
            }
        }
    }
}

template <class Schedule, class Output, class Epilogue>
void launch_fp8_block_a8_tma(const Fp8BlockA8Operands& p, Output output, Epilogue epilogue,
                             float* split_partials, const RuntimeTileSchedule& sched,
                             cudaStream_t stream) {
    if (!p.x_codes || !p.x_scales || !p.w_codes || !p.w_scales || p.rows <= 0 || p.k <= 0 ||
        p.tokens <= 0) {
        throw std::invalid_argument("FP8_BLOCK A8 TMA: invalid operands");
    }
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8 TMA: requires complete row and K128 tiles");
    }

    const fp8_row::Fp8TmaDescriptors maps{
        fp8_row::fp8_tma_map(p.x_codes, p.tokens, p.k, Schedule::kBlockTokens, Schedule::kBlockK),
        fp8_row::fp8_tma_map(p.w_codes, p.rows, p.k, Schedule::kBlockRows, Schedule::kBlockK),
    };

    const int k_blocks   = p.k / Schedule::kBlockK;
    int effective_splits = 1;
    if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::Uniform &&
        sched.uniform_splits > 1) {
        effective_splits = std::min<int>(sched.uniform_splits, k_blocks);
    }

    if (effective_splits >= 2) {
        common::for_each_token_slice(
            p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
                const unsigned tiles =
                    static_cast<unsigned>((p.rows / Schedule::kBlockRows) *
                                          common::div_up(count, Schedule::kBlockTokens));
                const dim3 grid(tiles, static_cast<unsigned>(effective_splits));
                const auto launch = [&]<bool Full>(std::bool_constant<Full>) {
                    constexpr auto kernel =
                        fp8_block_a8_tma_kernel<Schedule, Full, true, NullSplitKTag, NullSplitKTag>;
                    constexpr int bytes = Schedule::kSharedBytes;
                    (void)common::prepare_shared<bytes, kernel>();
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, NullSplitKTag{}, NullSplitKTag{}, split_partials, offset, count);
                    CUDA_CHECK(cudaGetLastError());
                };
                if ((count % Schedule::kBlockTokens) == 0)
                    launch(std::true_type{});
                else
                    launch(std::false_type{});
            });
        RuntimeTileSchedule eff_sched = sched;
        eff_sched.split_k_mode        = common::SplitKMode::Uniform;
        eff_sched.uniform_splits      = effective_splits;
        launch_split_k_reduce(eff_sched, split_partials, p.rows, p.tokens, Schedule::kBlockRows,
                              Schedule::kBlockTokens, output, epilogue, stream);
        CUDA_CHECK(cudaGetLastError());
    } else {
        common::for_each_token_slice(
            p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
                const unsigned tiles =
                    static_cast<unsigned>((p.rows / Schedule::kBlockRows) *
                                          common::div_up(count, Schedule::kBlockTokens));
                const auto launch = [&]<bool Full>(std::bool_constant<Full>) {
                    constexpr auto kernel =
                        fp8_block_a8_tma_kernel<Schedule, Full, false, Output, Epilogue>;
                    constexpr int bytes = Schedule::kSharedBytes;
                    (void)common::prepare_shared<bytes, kernel>();
                    kernel<<<tiles, Schedule::kThreads, bytes, stream>>>(
                        maps, p, output, epilogue, nullptr, offset, count);
                    CUDA_CHECK(cudaGetLastError());
                };
                if ((count % Schedule::kBlockTokens) == 0)
                    launch(std::true_type{});
                else
                    launch(std::false_type{});
            });
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
