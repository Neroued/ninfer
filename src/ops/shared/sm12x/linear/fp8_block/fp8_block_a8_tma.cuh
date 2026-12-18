#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

// High-throughput mbarrier A8 FP8 TMA MMA kernel for FP8_E4M3FN_BLOCK128X128_{FP32,BF16}.
// - Unit-scale SM12x MXFP8 MMA (common::mma_fp8_e4m3 / mma_fp8_e4m3_zero: 838-1012 TF on 5090 / 250 TF on Spark).
// - Zero-producer-warp mbarrier pipeline + weight-prefetched PDL overlap with upstream quantize.
// - True ping-pong tile_acc[2] across even RowChunks: interleaves 1 independent FP32 scale-promotion
//   FFMA per MMA across all 4 ks steps of the following chunk for full TC + CUDA core dual-issue overlap.
// - Unified RuntimeTileSchedule (None / Uniform / TailWave Split-K + dynamic Raster) and SingleSegTileBind.
// - Zero-spill SMEM-staged 128-bit uint4 coalesced epilogue.

#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ninfer::ops::sm12x::fp8_block {

struct NullSplitKTag {};

template <int N, class Fn>
__device__ __forceinline__ void fp8_block_static_for(Fn&& fn) {
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (fn(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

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

enum class Fp8BlockPingPong : std::uint8_t {
    CrossKt   = 0, // Full cross-kt tile_acc[2] ping-pong (RC=1 2-step kt or RC=2 even chunks, 1:1 QMMA/FFMA)
    Pipelined = 1, // Zero-spill single-buffer RC=2 mr_c-pipelined ks=3 promotion (12-warp 168-reg & MT=3 255-reg)
};

template <int BlockRows, int BlockTokens, int WarpRows, int WarpTokens, int Stages = 2,
          int MinBlocksPerSm = 1, int RowChunks = 2, int ProducerWarps = 0,
          Fp8BlockPingPong PingPong = Fp8BlockPingPong::CrossKt>
struct Fp8BlockA8TmaSchedule {
    static constexpr int kBlockRows           = BlockRows;
    static constexpr int kBlockTokens         = BlockTokens;
    static constexpr int kBlockK              = 128;
    static constexpr int kWarpRows            = WarpRows;
    static constexpr int kWarpTokens          = WarpTokens;
    static constexpr int kWarpsRows           = BlockRows / WarpRows;
    static constexpr int kWarpsTokens         = BlockTokens / WarpTokens;
    static constexpr int kConsumerWarps       = kWarpsRows * kWarpsTokens;
    static constexpr int kProducerWarps       = ProducerWarps;
    static constexpr int kWarps               = kConsumerWarps + kProducerWarps;
    static constexpr int kConsumerThreads     = kConsumerWarps * 32;
    static constexpr int kProducerThreads     = kProducerWarps * 32;
    static constexpr bool kConsumerSubset     = (ProducerWarps > 0);
    static constexpr Fp8BlockPingPong kPingPong = PingPong;
    static constexpr int kThreads             = kWarps * 32;
    static constexpr int kMmaTokens           = WarpTokens / 16;
    static constexpr int kMmaRows             = WarpRows / 8;
    static constexpr int kRowChunks           = RowChunks;
    static constexpr int kChunkMmaRows        = kMmaRows / RowChunks;
    static constexpr int kMmaK                = 4; // 128 / 32
    static constexpr int kStages              = Stages;
    static constexpr int kMinBlocksPerSm      = MinBlocksPerSm;
    static constexpr int kCodeBytes           = Stages * (BlockRows + BlockTokens) * kBlockK;
    static constexpr int kBarrierOffset       = ((kCodeBytes + 127) / 128) * 128;
    static constexpr int kSharedBytes =
        kBarrierOffset + 2 * Stages * static_cast<int>(sizeof(std::uint64_t)) +
        4 * static_cast<int>(sizeof(int));

    static_assert(BlockRows >= 32 && (BlockRows % 32) == 0);
    static_assert(BlockTokens >= 16 && (BlockTokens % 16) == 0);
    static_assert(WarpRows <= 128 && (128 % WarpRows) == 0 && (BlockRows % WarpRows) == 0);
    static_assert((BlockTokens % WarpTokens) == 0 && (WarpTokens % 16) == 0);
    static_assert((RowChunks == 1 || (RowChunks >= 2 && (RowChunks % 2) == 0)) &&
                  (kMmaRows % RowChunks) == 0);
    static_assert(ProducerWarps == 0 || ProducerWarps == 1 || ProducerWarps == 4);
    static_assert(kWarps <= 12 && kSharedBytes <= 99 * 1024);
    static_assert(BlockTokens * (BlockRows + 8) * static_cast<int>(sizeof(__nv_bfloat16)) <=
                  kCodeBytes);
};

__device__ __forceinline__ int fp8_block_tma_swizzle_128b(int row, int logical_byte) {
    return logical_byte ^ ((row & 7) << 4);
}

__device__ __forceinline__ void fma_rn_volatile(float& acc, float a, float b) {
    asm volatile("fma.rn.f32 %0, %1, %2, %0;\n" : "+f"(acc) : "f"(a), "f"(b));
}

template <class S, class Epilogue>
inline constexpr int fp8_block_a8_barrier_offset = []() constexpr {
    constexpr int ep = linear_epilogue_bytes<S, Epilogue>;
    constexpr int sz = S::kCodeBytes > ep ? S::kCodeBytes : ep;
    return ((sz + 127) / 128) * 128;
}();

template <class S, class Epilogue>
inline constexpr int fp8_block_a8_shared_bytes =
    fp8_block_a8_barrier_offset<S, Epilogue> + 2 * S::kStages * static_cast<int>(sizeof(std::uint64_t)) +
    4 * static_cast<int>(sizeof(int));

// SplitMode: 0 = None, 1 = Uniform (NullSplitKTag dedup), 2 = TailWave (full->output, tail->compact partials)
template <class S, bool Full, int SplitMode, class Output, class Epilogue, bool PairedRows = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void fp8_block_a8_tma_kernel(
    const __grid_constant__ fp8_row::Fp8TmaDescriptors maps, Fp8BlockA8Operands p, Output output,
    Epilogue epilogue, float* __restrict__ split_partials, RuntimeTileSchedule sched) {
    constexpr int BR   = S::kBlockRows;
    constexpr int BT   = S::kBlockTokens;
    constexpr int BK   = S::kBlockK;
    constexpr int ST   = S::kStages;
    constexpr int MT   = S::kMmaTokens;
    constexpr int MR   = S::kMmaRows;
    constexpr int RC   = S::kRowChunks;
    constexpr int MR_C = S::kChunkMmaRows;
    static_assert(!PairedRows || (SplitMode == 0 && (BR == 64 || BR == 128 || (BR == 192 && (RC % 2) == 0))));

    const int k_blocks = p.k / BK;
    int row_tile       = 0;
    int token_tile     = 0;
    int split_idx      = 0;
    int partial_slot   = -1;
    int kt_begin       = 0;
    int kt_count       = k_blocks;

    if constexpr (SplitMode == 0) {
        decode_raster_coords(sched, static_cast<int>(blockIdx.x), row_tile, token_tile);
    } else {
        const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
        if (!tw.valid) { return; }
        row_tile   = tw.tile_m;
        token_tile = tw.tile_n;
        kt_begin   = tw.k_tile_begin;
        kt_count   = tw.k_tile_end - tw.k_tile_begin;
        if constexpr (SplitMode == 1) {
            split_idx = tw.partial_slot;
        } else if (tw.is_split_partial) {
            partial_slot = tw.partial_slot;
        }
    }

    const int row_begin   = row_tile * (PairedRows ? (BR / 2) : BR);
    const int token_begin = token_tile * BT;
    const int token_limit = p.tokens;

    extern __shared__ __align__(128) unsigned char shared_raw[];
    auto* act_smem        = shared_raw;
    auto* wt_smem         = act_smem + ST * BT * BK;
    constexpr int kBarOff = PairedRows ? fp8_block_a8_barrier_offset<S, Epilogue> : S::kBarrierOffset;
    auto* full            = reinterpret_cast<std::uint64_t*>(shared_raw + kBarOff);
    auto* empty           = full + ST;
    auto* tile_coords     = reinterpret_cast<int*>(empty + ST);

    auto issue_weight_stage = [&](int s, int kt_abs, int rb) {
        if constexpr (PairedRows) {
            common::tma_load_2d(wt_smem + s * BR * BK, &maps.weight, kt_abs * BK, rb, full + s);
            common::tma_load_2d(wt_smem + s * BR * BK + (BR / 2) * BK, &maps.weight, kt_abs * BK,
                                rb + (p.rows >> 1), full + s);
        } else {
            common::tma_load_2d(wt_smem + s * BR * BK, &maps.weight, kt_abs * BK, rb, full + s);
        }
    };

    if (threadIdx.x == 0) {
        tile_coords[0] = row_begin;
        tile_coords[1] = token_begin;
        tile_coords[2] = (SplitMode == 1) ? split_idx : partial_slot;
        tile_coords[3] = (SplitMode == 0) ? p.k : ((kt_begin + kt_count) * BK);
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
        // Prefetch Stage-0 weights BEFORE PDL wait so weight TMA overlaps upstream quantize.
        if (kt_count > 0) {
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * BK);
            issue_weight_stage(0, kt_begin, row_begin);
        }
    }
    __syncthreads();

    // All threads synchronize PDL dependency before reading x_scales or launching activation TMA.
    pdl::wait_for_dependencies();

    if constexpr (S::kProducerWarps > 0) {
        if (static_cast<int>(threadIdx.x) >= S::kConsumerThreads) {
            if constexpr (S::kProducerWarps == 4) {
                asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
                if (static_cast<int>(threadIdx.x) >= S::kConsumerThreads + 32) { return; }
            }
            if ((static_cast<int>(threadIdx.x) & 31) == 0 && kt_count > 0) {
                common::tma_load_2d(act_smem, &maps.activation, kt_begin * BK, token_begin,
                                    full + 0);
                const int preload = min(ST, kt_count);
                for (int s = 1; s < preload; ++s) {
                    common::cta_mbarrier_arrive_expect_tx(full + s, (BT + BR) * BK);
                    common::tma_load_2d(act_smem + s * BT * BK, &maps.activation,
                                        (kt_begin + s) * BK, token_begin, full + s);
                    issue_weight_stage(s, kt_begin + s, row_begin);
                }
                int ps      = 0;
                unsigned pp = 0U;
#pragma unroll 1
                for (int kt = ST; kt < kt_count; ++kt) {
                    const int kt_global = (SplitMode == 0) ? kt : (kt_begin + kt);
                    common::cta_mbarrier_wait(empty + ps, pp);
                    common::cta_mbarrier_arrive_expect_tx(full + ps, (BT + BR) * BK);
                    common::tma_load_2d(act_smem + ps * BT * BK, &maps.activation, kt_global * BK,
                                        token_begin, full + ps);
                    issue_weight_stage(ps, kt_global, row_begin);
                    if (++ps == ST) {
                        ps = 0;
                        pp ^= 1U;
                    }
                }
            }
            return;
        }
        if constexpr (S::kProducerWarps == 4) {
            asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
        }
    } else {
        if (threadIdx.x == 0 && kt_count > 0) {
            common::tma_load_2d(act_smem, &maps.activation, kt_begin * BK, token_begin, full + 0);
            const int preload = min(ST, kt_count);
            for (int s = 1; s < preload; ++s) {
                common::cta_mbarrier_arrive_expect_tx(full + s, (BT + BR) * BK);
                common::tma_load_2d(act_smem + s * BT * BK, &maps.activation,
                                    (kt_begin + s) * BK, token_begin, full + s);
                issue_weight_stage(s, kt_begin + s, row_begin);
            }
        }
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;

    // Precompute single swizzled base SMEM address for A and B:
    // - mt*16 rows and mr_global*8 rows are multiples of 8 -> (row & 7) invariant across mt / mr_global.
    // - ks*32 (bits 5..6) is disjoint from col_byte (bit 4) and stage/mt/mr offsets are 128B-aligned,
    //   so mt*2048 and mr_global*1024 fold directly into LDSM immediate offsets (0 ALU ops).
    std::uint32_t a_smem_base0 = 0U;
    std::uint32_t b_smem_base  = 0U;
    int w_sc_off0              = 0;
    [[maybe_unused]] int w_sc_off1 = 0;
    int tok_base               = 0;
    {
        const int warp       = static_cast<int>(threadIdx.x) >> 5;
        const int warp_token = warp / S::kWarpsRows;
        const int warp_row   = warp % S::kWarpsRows;

        const int a_mat      = lane >> 3;
        const int a_row_off  = (lane & 7) + ((a_mat & 1) << 3);
        const int a_col_byte = (a_mat >> 1) * 16;
        const int b_row_off  = lane & 7;
        const int b_col_byte = ((lane >> 3) & 1) * 16;

        const int a_r0 = warp_token * S::kWarpTokens + a_row_off;
        a_smem_base0   = common::smem_addr(act_smem) +
                         static_cast<std::uint32_t>(a_r0 * BK +
                                                    fp8_block_tma_swizzle_128b(a_r0, a_col_byte));
        const int b_r0 = warp_row * S::kWarpRows + b_row_off;
        b_smem_base    = common::smem_addr(wt_smem) +
                         static_cast<std::uint32_t>(b_r0 * BK +
                                                    fp8_block_tma_swizzle_128b(b_r0, b_col_byte));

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
        const int w_row_blk0 = phys_scale_blk(warp_row * S::kWarpRows);
        w_sc_off0            = w_row_blk0 * k_blocks;
        if constexpr (PairedRows && BR == 192) {
            const int w_row_blk1 = phys_scale_blk(warp_row * S::kWarpRows + S::kWarpRows / 2);
            w_sc_off1            = w_row_blk1 * k_blocks;
        }
        tok_base = token_begin + warp_token * S::kWarpTokens + (lane >> 2);
    }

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

    [[maybe_unused]] int stage_st3      = 0;
    [[maybe_unused]] unsigned phase_st3 = 0U;

    if constexpr (S::kPingPong == Fp8BlockPingPong::CrossKt && RC == 1) {
        // RC=1 cross-kt tile_acc[2] ping-pong (2-step unrolled kt loop for compile-time buffer index):
        // - Keeps M88.4 = 4*MT (half the LDSM.x4 of RC=2!).
        // - 100% 1:1 interleaved QMMA / FFMA across all 4 ks steps with zero spill.
        static_assert(!(PairedRows && BR == 192), "PairedRows BR=192 requires RC >= 2");
        const int w_sc_step = p.scale_is_bf16 ? static_cast<int>(sizeof(__nv_bfloat16))
                                              : static_cast<int>(sizeof(float));
        const auto* w_sc_ptr0 =
            static_cast<const std::uint8_t*>(p.w_scales) +
            static_cast<std::int64_t>(w_sc_off0 + kt_begin) * w_sc_step;
        const float* x_sc_ptr =
            p.x_scales + static_cast<std::int64_t>(kt_begin) * p.tokens + tok_base;
        [[maybe_unused]] unsigned tok_ok_mask = 0U;
        if constexpr (!Full) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (tok_base + mt * 16 < token_limit) { tok_ok_mask |= (1U << (mt * 2)); }
                if (tok_base + mt * 16 + 8 < token_limit) { tok_ok_mask |= (1U << (mt * 2 + 1)); }
            }
        }

        float tile_acc[2][MT][MR][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                tile_acc[1][mt][mr][0] = 0.0F;
                tile_acc[1][mt][mr][1] = 0.0F;
                tile_acc[1][mt][mr][2] = 0.0F;
                tile_acc[1][mt][mr][3] = 0.0F;
            }
        }
        float prev_s0[MT], prev_s1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            prev_s0[mt] = 0.0F;
            prev_s1[mt] = 0.0F;
        }

        auto run_kt_step = [&]<int CurBuf>(std::integral_constant<int, CurBuf>, int stage,
                                           unsigned phase, int kt_rem) {
            constexpr int PrevBuf = CurBuf ^ 1;
            common::cta_mbarrier_wait(full + stage, phase);

            const std::uint32_t a_stage_base =
                a_smem_base0 + static_cast<std::uint32_t>(stage * BT * BK);
            const std::uint32_t b_stage_base =
                b_smem_base + static_cast<std::uint32_t>(stage * BR * BK);

            unsigned a_frag[MT][4];
            unsigned b_frag[2][2];
            float w_scale_cur = 0.0F;

            fp8_block_static_for<4>([&](auto ks_c) {
                constexpr int ks              = decltype(ks_c)::value;
                constexpr std::uint32_t k_xor = static_cast<std::uint32_t>(ks * 32);
                const std::uint32_t a_ks_base = a_stage_base ^ k_xor;
                const std::uint32_t b_ks_base = b_stage_base ^ k_xor;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                        a_frag[mt][3],
                                        a_ks_base + static_cast<std::uint32_t>(mt * (16 * BK)));
                }
                common::ldmatrix_x2(b_frag[0][0], b_frag[0][1], b_ks_base);

                fp8_block_static_for<MR>([&](auto mr_c) {
                    constexpr int mr    = decltype(mr_c)::value;
                    constexpr int b_cur = mr & 1;
                    if constexpr (mr + 1 < MR) {
                        common::ldmatrix_x2(
                            b_frag[b_cur ^ 1][0], b_frag[b_cur ^ 1][1],
                            b_ks_base + static_cast<std::uint32_t>((mr + 1) * (8 * BK)));
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if constexpr (ks == 0) {
                            common::mma_fp8_e4m3_zero(
                                tile_acc[CurBuf][mt][mr][0], tile_acc[CurBuf][mt][mr][1],
                                tile_acc[CurBuf][mt][mr][2], tile_acc[CurBuf][mt][mr][3],
                                a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                b_frag[b_cur][0], b_frag[b_cur][1]);
                        } else {
                            common::mma_fp8_e4m3(
                                tile_acc[CurBuf][mt][mr][0], tile_acc[CurBuf][mt][mr][1],
                                tile_acc[CurBuf][mt][mr][2], tile_acc[CurBuf][mt][mr][3],
                                a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                b_frag[b_cur][0], b_frag[b_cur][1]);
                        }
                        const float p_scale = (ks < 2) ? prev_s0[mt] : prev_s1[mt];
                        fma_rn_volatile(global_acc[mt][mr][ks], tile_acc[PrevBuf][mt][mr][ks],
                                        p_scale);
                    }
                });

                if constexpr (ks == 1) {
                    w_scale_cur = p.scale_is_bf16
                                      ? __bfloat162float(common::load_ldg<__nv_bfloat16>(w_sc_ptr0))
                                      : common::load_ldg<float>(w_sc_ptr0);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const float x0 =
                            (Full || ((tok_ok_mask >> (mt * 2)) & 1U)) ? x_sc_ptr[mt * 16] : 0.0F;
                        prev_s0[mt] = x0 * w_scale_cur;
                    }
                } else if constexpr (ks == 3) {
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const float x1 = (Full || ((tok_ok_mask >> (mt * 2 + 1)) & 1U))
                                             ? x_sc_ptr[mt * 16 + 8]
                                             : 0.0F;
                        prev_s1[mt] = x1 * w_scale_cur;
                    }
                }
            });

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(empty + stage); }
            if constexpr (S::kProducerWarps == 0) {
                if (threadIdx.x == 0 && kt_rem > ST) {
                    const int k_next = tile_coords[3] - (kt_rem - ST) * BK;
                    common::cta_mbarrier_wait(empty + stage, phase);
                    common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                    common::tma_load_2d(act_smem + stage * BT * BK, &maps.activation, k_next,
                                        tile_coords[1], full + stage);
                    issue_weight_stage(stage, k_next >> 7, tile_coords[0]);
                }
            }
            x_sc_ptr += p.tokens;
            w_sc_ptr0 += w_sc_step;
        };

        int kt_rem   = kt_count;
        int last_buf = 1;
        unsigned phase_st2 = 0U;
#pragma unroll 1
        while (kt_rem > 0) {
            if constexpr (ST == 2) {
                run_kt_step(std::integral_constant<int, 0>{}, 0, phase_st2, kt_rem);
                --kt_rem;
                if (kt_rem == 0) {
                    last_buf = 0;
                    break;
                }
                run_kt_step(std::integral_constant<int, 1>{}, 1, phase_st2, kt_rem);
                --kt_rem;
                phase_st2 ^= 1U;
            } else {
                run_kt_step(std::integral_constant<int, 0>{}, stage_st3, phase_st3, kt_rem);
                if (++stage_st3 == ST) {
                    stage_st3 = 0;
                    phase_st3 ^= 1U;
                }
                --kt_rem;
                if (kt_rem == 0) {
                    last_buf = 0;
                    break;
                }
                run_kt_step(std::integral_constant<int, 1>{}, stage_st3, phase_st3, kt_rem);
                if (++stage_st3 == ST) {
                    stage_st3 = 0;
                    phase_st3 ^= 1U;
                }
                --kt_rem;
            }
        }

        auto flush_buf = [&]<int Buf>(std::integral_constant<int, Buf>) {
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    global_acc[mt][mr][0] =
                        __fmaf_rn(tile_acc[Buf][mt][mr][0], prev_s0[mt], global_acc[mt][mr][0]);
                    global_acc[mt][mr][1] =
                        __fmaf_rn(tile_acc[Buf][mt][mr][1], prev_s0[mt], global_acc[mt][mr][1]);
                    global_acc[mt][mr][2] =
                        __fmaf_rn(tile_acc[Buf][mt][mr][2], prev_s1[mt], global_acc[mt][mr][2]);
                    global_acc[mt][mr][3] =
                        __fmaf_rn(tile_acc[Buf][mt][mr][3], prev_s1[mt], global_acc[mt][mr][3]);
                }
            }
        };
        if (last_buf == 0) {
            flush_buf(std::integral_constant<int, 0>{});
        } else {
            flush_buf(std::integral_constant<int, 1>{});
        }
    } else if constexpr (S::kPingPong == Fp8BlockPingPong::CrossKt) {
        // Full cross-kt ping-pong across even RowChunks (cur = rc & 1, prev = cur ^ 1):
        // 100% of FP32 scale-promotion FFMAs are interleaved 1:1 with QMMAs across all 4 ks steps.
        // Compact pointer induction (w_sc_ptr0, x_sc_ptr, tok_ok_mask) + uniform kt keeps
        // CrossKt schedules spill-free across all output / epilogue / split-K variants.
        const int w_sc_step = p.scale_is_bf16 ? static_cast<int>(sizeof(__nv_bfloat16))
                                              : static_cast<int>(sizeof(float));
        const auto* w_sc_ptr0 =
            static_cast<const std::uint8_t*>(p.w_scales) +
            static_cast<std::int64_t>(w_sc_off0 + kt_begin) * w_sc_step;
        [[maybe_unused]] const auto* w_sc_ptr1 =
            static_cast<const std::uint8_t*>(p.w_scales) +
            static_cast<std::int64_t>(w_sc_off1 + kt_begin) * w_sc_step;
        const float* x_sc_ptr =
            p.x_scales + static_cast<std::int64_t>(kt_begin) * p.tokens + tok_base;
        [[maybe_unused]] unsigned tok_ok_mask = 0U;
        if constexpr (!Full) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (tok_base + mt * 16 < token_limit) { tok_ok_mask |= (1U << (mt * 2)); }
                if (tok_base + mt * 16 + 8 < token_limit) { tok_ok_mask |= (1U << (mt * 2 + 1)); }
            }
        }

        float tile_acc[2][MT][MR_C][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int mr_c = 0; mr_c < MR_C; ++mr_c) {
                tile_acc[1][mt][mr_c][0] = 0.0F;
                tile_acc[1][mt][mr_c][1] = 0.0F;
                tile_acc[1][mt][mr_c][2] = 0.0F;
                tile_acc[1][mt][mr_c][3] = 0.0F;
            }
        }
        float prev_s0[MT], prev_s1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            prev_s0[mt] = 0.0F;
            prev_s1[mt] = 0.0F;
        }

        // Uniform kt counter stays in UR (0 GPRs) for stage/phase/TMA datapath.
#pragma unroll 1
        for (int kt = 0; kt < kt_count; ++kt) {
            const int stage      = (ST == 2) ? (kt & 1) : stage_st3;
            const unsigned phase = (ST == 2) ? static_cast<unsigned>((kt >> 1) & 1) : phase_st3;

            common::cta_mbarrier_wait(full + stage, phase);

            const std::uint32_t a_stage_base =
                a_smem_base0 + static_cast<std::uint32_t>(stage * BT * BK);
            const std::uint32_t b_stage_base =
                b_smem_base + static_cast<std::uint32_t>(stage * BR * BK);

            unsigned a_frag[MT][4];
            unsigned b_frag[2][2];
            float w_scale_cur = 0.0F;

            fp8_block_static_for<RC>([&](auto rc_c) {
                constexpr int rc           = decltype(rc_c)::value;
                constexpr int cur_buf      = rc & 1;
                constexpr int prev_buf     = cur_buf ^ 1;
                constexpr int mr_base      = rc * MR_C;
                constexpr int prev_mr_base = ((rc == 0) ? (RC - 1) : (rc - 1)) * MR_C;

                fp8_block_static_for<4>([&](auto ks_c) {
                    constexpr int ks              = decltype(ks_c)::value;
                    constexpr std::uint32_t k_xor = static_cast<std::uint32_t>(ks * 32);
                    const std::uint32_t a_ks_base = a_stage_base ^ k_xor;
                    const std::uint32_t b_ks_base = b_stage_base ^ k_xor;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                            a_frag[mt][3],
                                            a_ks_base + static_cast<std::uint32_t>(mt * (16 * BK)));
                    }
                    common::ldmatrix_x2(
                        b_frag[0][0], b_frag[0][1],
                        b_ks_base + static_cast<std::uint32_t>(mr_base * (8 * BK)));

                    fp8_block_static_for<MR_C>([&](auto mr_c_c) {
                        constexpr int mr_c  = decltype(mr_c_c)::value;
                        constexpr int b_cur = mr_c & 1;
                        if constexpr (mr_c + 1 < MR_C) {
                            common::ldmatrix_x2(
                                b_frag[b_cur ^ 1][0], b_frag[b_cur ^ 1][1],
                                b_ks_base +
                                    static_cast<std::uint32_t>((mr_base + mr_c + 1) * (8 * BK)));
                        }
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            if constexpr (ks == 0) {
                                common::mma_fp8_e4m3_zero(
                                    tile_acc[cur_buf][mt][mr_c][0], tile_acc[cur_buf][mt][mr_c][1],
                                    tile_acc[cur_buf][mt][mr_c][2], tile_acc[cur_buf][mt][mr_c][3],
                                    a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                    b_frag[b_cur][0], b_frag[b_cur][1]);
                            } else {
                                common::mma_fp8_e4m3(
                                    tile_acc[cur_buf][mt][mr_c][0], tile_acc[cur_buf][mt][mr_c][1],
                                    tile_acc[cur_buf][mt][mr_c][2], tile_acc[cur_buf][mt][mr_c][3],
                                    a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                    b_frag[b_cur][0], b_frag[b_cur][1]);
                            }
                            const float p_scale = (ks < 2) ? prev_s0[mt] : prev_s1[mt];
                            fma_rn_volatile(global_acc[mt][prev_mr_base + mr_c][ks],
                                            tile_acc[prev_buf][mt][mr_c][ks], p_scale);
                        }
                    });

                    // Reload prev_s in-place right after last consumption (0 extra cur_s regs).
                    if constexpr (rc == 0 && ks == 1) {
                        w_scale_cur = p.scale_is_bf16
                                          ? __bfloat162float(common::load_ldg<__nv_bfloat16>(w_sc_ptr0))
                                          : common::load_ldg<float>(w_sc_ptr0);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const float x0 =
                                (Full || ((tok_ok_mask >> (mt * 2)) & 1U)) ? x_sc_ptr[mt * 16] : 0.0F;
                            prev_s0[mt] = x0 * w_scale_cur;
                        }
                    } else if constexpr (rc == 0 && ks == 3) {
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const float x1 =
                                (Full || ((tok_ok_mask >> (mt * 2 + 1)) & 1U)) ? x_sc_ptr[mt * 16 + 8]
                                                                               : 0.0F;
                            prev_s1[mt] = x1 * w_scale_cur;
                        }
                    } else if constexpr (PairedRows && BR == 192 && rc == RC / 2 && ks == 1) {
                        w_scale_cur = p.scale_is_bf16
                                          ? __bfloat162float(common::load_ldg<__nv_bfloat16>(w_sc_ptr1))
                                          : common::load_ldg<float>(w_sc_ptr1);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const float x0 =
                                (Full || ((tok_ok_mask >> (mt * 2)) & 1U)) ? x_sc_ptr[mt * 16] : 0.0F;
                            prev_s0[mt] = x0 * w_scale_cur;
                        }
                    } else if constexpr (PairedRows && BR == 192 && rc == RC / 2 && ks == 3) {
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const float x1 =
                                (Full || ((tok_ok_mask >> (mt * 2 + 1)) & 1U)) ? x_sc_ptr[mt * 16 + 8]
                                                                               : 0.0F;
                            prev_s1[mt] = x1 * w_scale_cur;
                        }
                    }
                });

                if constexpr (rc == RC - 1) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + stage); }
                    if constexpr (S::kProducerWarps == 0) {
                        if (threadIdx.x == 0 && kt + ST < kt_count) {
                            const int kt_next = ((SplitMode == 0) ? kt : (kt_begin + kt)) + ST;
                            common::cta_mbarrier_wait(empty + stage, phase);
                            common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                            common::tma_load_2d(act_smem + stage * BT * BK, &maps.activation,
                                                kt_next * BK, token_begin, full + stage);
                            issue_weight_stage(stage, kt_next, row_begin);
                        }
                    }
                }
            });

            x_sc_ptr += p.tokens;
            w_sc_ptr0 += w_sc_step;
            if constexpr (PairedRows && BR == 192) { w_sc_ptr1 += w_sc_step; }
            if constexpr (ST != 2) {
                if (++stage_st3 == ST) {
                    stage_st3 = 0;
                    phase_st3 ^= 1U;
                }
            }
        }

        // Flush the final chunk (rc = RC - 1, always in tile_acc[1]).
        constexpr int last_mr_base = (RC - 1) * MR_C;
#pragma unroll
        for (int mr_c = 0; mr_c < MR_C; ++mr_c) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                global_acc[mt][last_mr_base + mr_c][0] = __fmaf_rn(
                    tile_acc[1][mt][mr_c][0], prev_s0[mt], global_acc[mt][last_mr_base + mr_c][0]);
                global_acc[mt][last_mr_base + mr_c][1] = __fmaf_rn(
                    tile_acc[1][mt][mr_c][1], prev_s0[mt], global_acc[mt][last_mr_base + mr_c][1]);
                global_acc[mt][last_mr_base + mr_c][2] = __fmaf_rn(
                    tile_acc[1][mt][mr_c][2], prev_s1[mt], global_acc[mt][last_mr_base + mr_c][2]);
                global_acc[mt][last_mr_base + mr_c][3] = __fmaf_rn(
                    tile_acc[1][mt][mr_c][3], prev_s1[mt], global_acc[mt][last_mr_base + mr_c][3]);
            }
        }
    } else {
        // Zero-spill single-buffer RC=2 mr_c-pipelined promotion (for 12-warp 168-reg and MT=3
        // 255-reg schedules where 3+ warps/subpartition hide FFMA issue latency without needing a
        // second tile_acc buffer):
        // - Hoisted a_smem_base0 / b_smem_base folds mt*2048 & mr*1024 into LDSM immediates.
        // - Compact w_sc_ptr0 / x_sc_ptr / tok_ok_mask + uniform kt + tile_coords + ep_tid
        //   eliminates baseline stack spills (0/0/0B spill across Full=1 & Full=0).
        // - Plain __fmaf_rn promotes mr_c-1 during ks=3 and last mr_c after empty_arrive so ptxas
        //   freely overlaps FFMA / LDSM / QMMA across warps without volatile barriers.
        static_assert(ST == 2, "Pipelined mode expects ST == 2");
        const int w_sc_step = p.scale_is_bf16 ? static_cast<int>(sizeof(__nv_bfloat16))
                                              : static_cast<int>(sizeof(float));
        const auto* w_sc_ptr0 =
            static_cast<const std::uint8_t*>(p.w_scales) +
            static_cast<std::int64_t>(w_sc_off0 + kt_begin) * w_sc_step;
        [[maybe_unused]] const auto* w_sc_ptr1 =
            static_cast<const std::uint8_t*>(p.w_scales) +
            static_cast<std::int64_t>(w_sc_off1 + kt_begin) * w_sc_step;
        const float* x_sc_ptr =
            p.x_scales + static_cast<std::int64_t>(kt_begin) * p.tokens + tok_base;
        [[maybe_unused]] unsigned tok_ok_mask = 0U;
        if constexpr (!Full) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (tok_base + mt * 16 < token_limit) { tok_ok_mask |= (1U << (mt * 2)); }
                if (tok_base + mt * 16 + 8 < token_limit) { tok_ok_mask |= (1U << (mt * 2 + 1)); }
            }
        }

#pragma unroll 1
        for (int kt = 0; kt < kt_count; ++kt) {
            const int stage      = kt & 1;
            const unsigned phase = static_cast<unsigned>((kt >> 1) & 1);

            const float w_scale0 =
                p.scale_is_bf16
                    ? __bfloat162float(common::load_ldg<__nv_bfloat16>(w_sc_ptr0))
                    : common::load_ldg<float>(w_sc_ptr0);
            const float w_scale1 =
                (PairedRows && BR == 192)
                    ? (p.scale_is_bf16
                           ? __bfloat162float(common::load_ldg<__nv_bfloat16>(w_sc_ptr1))
                           : common::load_ldg<float>(w_sc_ptr1))
                    : w_scale0;
            // Issue scale LDGs asynchronously BEFORE mbarrier_wait, deferring the dependent
            // FMULs to rc=0 ks=3 so LDG latency is 100% hidden behind ks=0..2 QMMAs.
            float x_sc0[MT], x_sc1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                x_sc0[mt] =
                    (Full || ((tok_ok_mask >> (mt * 2)) & 1U)) ? x_sc_ptr[mt * 16] : 0.0F;
                x_sc1[mt] =
                    (Full || ((tok_ok_mask >> (mt * 2 + 1)) & 1U)) ? x_sc_ptr[mt * 16 + 8] : 0.0F;
            }

            common::cta_mbarrier_wait(full + stage, phase);

            const std::uint32_t a_stage_base =
                a_smem_base0 + static_cast<std::uint32_t>(stage * BT * BK);
            const std::uint32_t b_stage_base =
                b_smem_base + static_cast<std::uint32_t>(stage * BR * BK);

            float tile_acc[MT][MR_C][4];
            unsigned a_frag[MT][4];
            unsigned b_frag[2][2];
            float s0[MT], s1[MT];

            fp8_block_static_for<RC>([&](auto rc_c) {
                constexpr int rc      = decltype(rc_c)::value;
                constexpr int mr_base = rc * MR_C;

                fp8_block_static_for<4>([&](auto ks_c) {
                    constexpr int ks              = decltype(ks_c)::value;
                    constexpr std::uint32_t k_xor = static_cast<std::uint32_t>(ks * 32);
                    const std::uint32_t a_ks_base = a_stage_base ^ k_xor;
                    const std::uint32_t b_ks_base = b_stage_base ^ k_xor;
                    if constexpr (ks == 3 && (rc == 0 || (PairedRows && BR == 192 && rc == RC / 2))) {
                        const float ws = (PairedRows && BR == 192 && rc >= RC / 2) ? w_scale1 : w_scale0;
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            s0[mt] = x_sc0[mt] * ws;
                            s1[mt] = x_sc1[mt] * ws;
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                            a_frag[mt][3],
                                            a_ks_base + static_cast<std::uint32_t>(mt * (16 * BK)));
                    }
                    common::ldmatrix_x2(
                        b_frag[0][0], b_frag[0][1],
                        b_ks_base + static_cast<std::uint32_t>(mr_base * (8 * BK)));

                    fp8_block_static_for<MR_C>([&](auto mr_c_c) {
                        constexpr int mr_c  = decltype(mr_c_c)::value;
                        constexpr int b_cur = mr_c & 1;
                        if constexpr (mr_c + 1 < MR_C) {
                            common::ldmatrix_x2(
                                b_frag[b_cur ^ 1][0], b_frag[b_cur ^ 1][1],
                                b_ks_base +
                                    static_cast<std::uint32_t>((mr_base + mr_c + 1) * (8 * BK)));
                        }
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            if constexpr (ks == 0) {
                                common::mma_fp8_e4m3_zero(
                                    tile_acc[mt][mr_c][0], tile_acc[mt][mr_c][1],
                                    tile_acc[mt][mr_c][2], tile_acc[mt][mr_c][3],
                                    a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                    b_frag[b_cur][0], b_frag[b_cur][1]);
                            } else {
                                common::mma_fp8_e4m3(
                                    tile_acc[mt][mr_c][0], tile_acc[mt][mr_c][1],
                                    tile_acc[mt][mr_c][2], tile_acc[mt][mr_c][3],
                                    a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                    b_frag[b_cur][0], b_frag[b_cur][1]);
                            }
                        }
                        if constexpr (ks == 3 && mr_c > 0) {
                            constexpr int prev_c = mr_c - 1;
                            constexpr int prev_g = mr_base + prev_c;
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
                    });
                });

                if constexpr (rc == RC - 1) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + stage); }
                    if constexpr (S::kProducerWarps == 0) {
                        if (threadIdx.x == 0 && kt + ST < kt_count) {
                            const int kt_next = ((SplitMode == 0) ? kt : (kt_begin + kt)) + ST;
                            common::cta_mbarrier_wait(empty + stage, phase);
                            common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                            common::tma_load_2d(act_smem + stage * BT * BK, &maps.activation,
                                                kt_next * BK, token_begin, full + stage);
                            issue_weight_stage(stage, kt_next, row_begin);
                        }
                    }
                }
                {
                    constexpr int last_c = MR_C - 1;
                    constexpr int last_g = mr_base + last_c;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        global_acc[mt][last_g][0] = __fmaf_rn(
                            tile_acc[mt][last_c][0], s0[mt], global_acc[mt][last_g][0]);
                        global_acc[mt][last_g][1] = __fmaf_rn(
                            tile_acc[mt][last_c][1], s0[mt], global_acc[mt][last_g][1]);
                        global_acc[mt][last_g][2] = __fmaf_rn(
                            tile_acc[mt][last_c][2], s1[mt], global_acc[mt][last_g][2]);
                        global_acc[mt][last_g][3] = __fmaf_rn(
                            tile_acc[mt][last_c][3], s1[mt], global_acc[mt][last_g][3]);
                    }
                }
            });

            x_sc_ptr += p.tokens;
            w_sc_ptr0 += w_sc_step;
            if constexpr (PairedRows && BR == 192) { w_sc_ptr1 += w_sc_step; }
        }
    }

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }

    const int ep_row_begin    = tile_coords[0];
    const int ep_token_begin  = tile_coords[1];
    const int ep_slot_coord   = tile_coords[2];
    // Prevent NVCC from hoisting epilogue threadIdx arithmetic across the mainloop.
    int ep_tid = static_cast<int>(threadIdx.x);
    asm volatile("" : "+r"(ep_tid));
    const int ep_lane         = ep_tid & 31;
    const int warp            = ep_tid >> 5;
    const int warp_token      = warp / S::kWarpsRows;
    const int warp_row        = warp % S::kWarpsRows;

    if constexpr (SplitMode == 1) {
        const int ep_tok_base = ep_token_begin + warp_token * S::kWarpTokens + (ep_lane >> 2);
        const std::int64_t split_base =
            static_cast<std::int64_t>(ep_slot_coord) * static_cast<std::int64_t>(p.rows) * p.tokens;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = ep_tok_base + mt * 16;
            const int t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r0 = ep_row_begin + warp_row * S::kWarpRows + mr * 8 + ((ep_lane & 3) << 1);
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
            if (ep_slot_coord >= 0) {
                float* dst_tile = split_partials + static_cast<std::int64_t>(ep_slot_coord) *
                                                       static_cast<std::int64_t>(BT) * BR;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int tl0 = warp_token * S::kWarpTokens + mt * 16 + (ep_lane >> 2);
                    const int tl1 = tl0 + 8;
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        const int rl0 = warp_row * S::kWarpRows + mr * 8 + ((ep_lane & 3) << 1);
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
        auto sync_consumers = []() {
            if constexpr (S::kProducerWarps > 0) {
                asm volatile("bar.sync 1, %0;" ::"r"(S::kConsumerThreads) : "memory");
            } else {
                __syncthreads();
            }
        };
        if constexpr (PairedRows) {
            sync_consumers();
            epilogue.template finish_tile<S, Full>(output, shared_raw, global_acc, ep_row_begin,
                                                   ep_token_begin, p.rows, token_limit);
        } else {
            // Stage BF16 results into retired TMA SMEM so global_acc dies before epilogue
            // addressing runs and emit 128-bit coalesced uint4 stores.
            sync_consumers();
            constexpr int kOutStride = BR + 8;
            auto* smem_out           = reinterpret_cast<__nv_bfloat16*>(shared_raw);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int lt0 = warp_token * S::kWarpTokens + mt * 16 + (ep_lane >> 2);
                const int lt1 = lt0 + 8;
                const int t0  = ep_token_begin + lt0;
                const int t1  = ep_token_begin + lt1;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int lr0 = warp_row * S::kWarpRows + mr * 8 + ((ep_lane & 3) << 1);
                    const int r0  = ep_row_begin + lr0;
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
            sync_consumers();

            constexpr int kVecCols = BR / 8;
            constexpr int kTotalV  = BT * kVecCols;
            if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
                const bool vec_ok = Full || output.can_vector_store(ep_row_begin, BR, p.rows);
#pragma unroll 1
                for (int vec = ep_tid; vec < kTotalV; vec += S::kConsumerThreads) {
                    const int lt = vec / kVecCols;
                    const int lr = (vec - lt * kVecCols) * 8;
                    const int gt = ep_token_begin + lt;
                    if (Full || gt < token_limit) {
                        if (vec_ok) {
                            output.store_vector(ep_row_begin + lr, gt,
                                                common::load_vec<uint4>(smem_out + lt * kOutStride + lr));
                        } else {
                            const __nv_bfloat16* src = smem_out + lt * kOutStride + lr;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if (ep_row_begin + lr + i < p.rows) {
                                    *output.at(ep_row_begin + lr + i, gt) = src[i];
                                }
                            }
                        }
                    }
                }
            } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
                // Single-segment invariant guaranteed by router (split_bm_gcd % BR == 0).
                const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, ep_row_begin);
#pragma unroll 1
                for (int vec = ep_tid; vec < kTotalV; vec += S::kConsumerThreads) {
                    const int lt = vec / kVecCols;
                    const int lr = (vec - lt * kVecCols) * 8;
                    const int gt = ep_token_begin + lt;
                    if (Full || gt < token_limit) {
                        bound.store_vector(
                            lr, gt, common::load_vec<uint4>(smem_out + lt * kOutStride + lr));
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
        const bool full_tile =
            (p.rows % Schedule::kBlockRows) == 0 && (p.tokens % Schedule::kBlockTokens) == 0;
        if constexpr (PairedRows) {
            constexpr int bytes = fp8_block_a8_shared_bytes<Schedule, Epilogue>;
            if (full_tile) {
                (void)sm12x::maybe_capture_occ(
                    fp8_block_a8_tma_kernel<Schedule, true, 0, Output, Epilogue, true>,
                    Schedule::kThreads, bytes);
            } else {
                (void)sm12x::maybe_capture_occ(
                    fp8_block_a8_tma_kernel<Schedule, false, 0, Output, Epilogue, true>,
                    Schedule::kThreads, bytes);
            }
        } else {
            constexpr int bytes = Schedule::kSharedBytes;
            if (sched.split_k_mode == common::SplitKMode::Uniform && sched.uniform_splits > 1) {
                if (full_tile) {
                    (void)sm12x::maybe_capture_occ(
                        fp8_block_a8_tma_kernel<Schedule, true, 1, NullSplitKTag, NullSplitKTag>,
                        Schedule::kThreads, bytes);
                } else {
                    (void)sm12x::maybe_capture_occ(
                        fp8_block_a8_tma_kernel<Schedule, false, 1, NullSplitKTag, NullSplitKTag>,
                        Schedule::kThreads, bytes);
                }
            } else if (sched.split_k_mode == common::SplitKMode::TailWave &&
                       sched.tail_tiles > 0) {
                if (full_tile) {
                    (void)sm12x::maybe_capture_occ(
                        fp8_block_a8_tma_kernel<Schedule, true, 2, Output, Epilogue>,
                        Schedule::kThreads, bytes);
                } else {
                    (void)sm12x::maybe_capture_occ(
                        fp8_block_a8_tma_kernel<Schedule, false, 2, Output, Epilogue>,
                        Schedule::kThreads, bytes);
                }
            } else {
                if (full_tile) {
                    (void)sm12x::maybe_capture_occ(
                        fp8_block_a8_tma_kernel<Schedule, true, 0, Output, Epilogue>,
                        Schedule::kThreads, bytes);
                } else {
                    (void)sm12x::maybe_capture_occ(
                        fp8_block_a8_tma_kernel<Schedule, false, 0, Output, Epilogue>,
                        Schedule::kThreads, bytes);
                }
            }
        }
        return;
    }
    if (!p.x_codes || !p.x_scales || !p.w_codes || !p.w_scales || p.rows <= 0 || p.k <= 0 ||
        p.tokens <= 0) {
        throw std::invalid_argument("FP8_BLOCK A8 TMA: invalid operands");
    }
    if ((p.rows % 32) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8 TMA: requires rows % 32 == 0 and K % 128 == 0");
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
    const int k_blocks    = p.k / Schedule::kBlockK;

    RuntimeTileSchedule eff_sched = sched;
    if (eff_sched.grid_ctas <= 0 || eff_sched.tiles_m != row_tiles ||
        eff_sched.tiles_n != token_tiles ||
        (split_partials == nullptr && eff_sched.split_k_mode != common::SplitKMode::None)) {
        common::RasterPlan rp{sched.raster_order, std::max<std::int32_t>(1, sched.group_size)};
        common::SplitKPlan skp{};
        eff_sched = make_runtime_schedule(p.rows, p.tokens, p.k, Schedule::kBlockRows,
                                          Schedule::kBlockTokens, Schedule::kBlockK, rp, skp);
    }

    if constexpr (!PairedRows) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform && eff_sched.uniform_splits > 1) {
            if (eff_sched.uniform_splits > k_blocks) {
                common::RasterPlan rp{eff_sched.raster_order, eff_sched.group_size};
                common::SplitKPlan skp{common::SplitKMode::Uniform, k_blocks};
                eff_sched = make_runtime_schedule(p.rows, p.tokens, p.k, Schedule::kBlockRows,
                                                  Schedule::kBlockTokens, Schedule::kBlockK, rp, skp);
            }
            const unsigned grid = static_cast<unsigned>(eff_sched.grid_ctas);
            const auto go       = [&]<bool Full>(std::bool_constant<Full>) {
                constexpr auto kernel =
                    fp8_block_a8_tma_kernel<Schedule, Full, 1, NullSplitKTag, NullSplitKTag>;
                constexpr int bytes = Schedule::kSharedBytes;
                (void)common::prepare_shared<bytes, kernel>(dev);
                if (join_pdl) {
                    const pdl::LaunchConfig lcfg{dim3(grid), dim3(Schedule::kThreads),
                                                 static_cast<std::size_t>(bytes), stream};
                    CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, NullSplitKTag{},
                                                     NullSplitKTag{}, split_partials, eff_sched));
                } else {
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, NullSplitKTag{}, NullSplitKTag{}, split_partials, eff_sched);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (full_tile) go(std::true_type{});
            else go(std::false_type{});

            if constexpr (std::is_same_v<Output, SplitBf16Output>) {
                if ((p.rows % Schedule::kBlockRows) == 0 && p.tokens <= 65535) {
                    const pdl::LaunchConfig rcfg{
                        dim3(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                             static_cast<unsigned>(p.tokens)),
                        dim3(32), 0, stream};
                    CUDA_CHECK(pdl::launch_dependent(
                        rcfg, uniform_split_k_reduce_single_seg<Schedule::kBlockRows, Epilogue>,
                        split_partials, output.plan, p.rows, p.tokens, eff_sched.uniform_splits,
                        epilogue));
                    return;
                }
            }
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
                                                     split_partials, eff_sched));
                } else {
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, output, epilogue, split_partials, eff_sched);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (full_tile) go(std::true_type{});
            else go(std::false_type{});

            if constexpr (std::is_same_v<Output, SplitBf16Output>) {
                if ((p.rows % Schedule::kBlockRows) == 0) {
                    constexpr int kTileVecs = (Schedule::kBlockRows / 8) * Schedule::kBlockTokens;
                    constexpr int kChunks   = (kTileVecs + 127) / 128;
                    const pdl::LaunchConfig rcfg{
                        dim3(static_cast<unsigned>(eff_sched.tail_tiles),
                             static_cast<unsigned>(kChunks)),
                        dim3(128), 0, stream};
                    CUDA_CHECK(pdl::launch_dependent(
                        rcfg,
                        tail_wave_split_k_reduce_single_seg<Schedule::kBlockRows,
                                                            Schedule::kBlockTokens, Epilogue>,
                        split_partials, eff_sched, output.plan, p.tokens, epilogue));
                    return;
                }
            }
            launch_split_k_reduce(eff_sched, split_partials, p.rows, p.tokens, Schedule::kBlockRows,
                                  Schedule::kBlockTokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned grid = static_cast<unsigned>(eff_sched.grid_ctas);
            const auto go       = [&]<bool Full>(std::bool_constant<Full>) {
                constexpr auto kernel = fp8_block_a8_tma_kernel<Schedule, Full, 0, Output, Epilogue>;
                constexpr int bytes   = Schedule::kSharedBytes;
                (void)common::prepare_shared<bytes, kernel>(dev);
                if (join_pdl) {
                    const pdl::LaunchConfig lcfg{dim3(grid), dim3(Schedule::kThreads),
                                                 static_cast<std::size_t>(bytes), stream};
                    CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, epilogue,
                                                     nullptr, eff_sched));
                } else {
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        maps, p, output, epilogue, nullptr, eff_sched);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (full_tile) go(std::true_type{});
            else go(std::false_type{});
        }
    } else {
        const unsigned grid = static_cast<unsigned>(eff_sched.grid_ctas);
        const auto go       = [&]<bool Full>(std::bool_constant<Full>) {
            constexpr auto kernel =
                fp8_block_a8_tma_kernel<Schedule, Full, 0, Output, Epilogue, true>;
            constexpr int bytes = fp8_block_a8_shared_bytes<Schedule, Epilogue>;
            (void)common::prepare_shared<bytes, kernel>(dev);
            if (join_pdl) {
                const pdl::LaunchConfig lcfg{dim3(grid), dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(bytes), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, epilogue, nullptr,
                                                 eff_sched));
            } else {
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    maps, p, output, epilogue, nullptr, eff_sched);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (full_tile) go(std::true_type{});
        else go(std::false_type{});
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
