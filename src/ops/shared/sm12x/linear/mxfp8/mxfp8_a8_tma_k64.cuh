#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

#include "pdl.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"
#include "shared/sm12x/linear/fp8_common/native_common.cuh"
#include "shared/sm12x/linear/fp8_common/native_schedule.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace ninfer::ops::sm12x::mxfp8 {
using namespace ninfer::ops::sm12x::fp8_native;
using fp8_row::Fp8IdentityRows;
using fp8_row::Fp8TmaDescriptors;
using fp8_row::fp8_tma_map;

// Cooperative 8-warp (256-thread) BK=64, 3-stage TMA MXFP8 schedule.
// Using 8 warps instead of 9 allocates 2 warps per SM120 subpartition, raising the
// register budget from 168 to 255 regs/thread so 128x256 / 256x128 / 96x128 / 128x128 / 64x128
// run full cross-stage software-pipelined ldmatrix.x4 + MMA with 0 spills.
template <int Rows, int Tokens, int Stages, bool TmaScales>
struct Mxfp8TmaK64StageStorage {
    static constexpr int kScaleStages  = 2;
    static constexpr int kScaleStride  = TmaScales ? 16 : 4;
    static constexpr int kCodeBytes    = Stages * (Rows + Tokens) * 64;
    static constexpr int kScaleBytes   = kScaleStages * (Rows + Tokens) * kScaleStride;
    static constexpr int kStorageBytes = kCodeBytes + kScaleBytes;
    static constexpr int kBarrierBytes = 2 * (Stages + kScaleStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = (kStorageBytes + 127) / 128 * 128 + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BlockRows, int BlockTokens, int WarpRows = 64, int WarpTokens = 64,
          int Stages = 3, int MinBlocksPerSm = 1, int RasterGroupRows = 8>
struct Mxfp8A8TmaK64Schedule
    : NativeFp8MmaSchedule<BlockRows, BlockTokens, 64, WarpRows, WarpTokens, Stages,
                           MinBlocksPerSm, RasterGroupRows> {
    static constexpr int kWarps           = (BlockRows / WarpRows) * (BlockTokens / WarpTokens);
    static constexpr int kThreads         = kWarps * 32;
    static constexpr int kProducerThreads = 0;
    static constexpr int kConsumerThreads = kThreads;
    static constexpr bool kTmaScales      = true;
    static_assert(Stages == 3);
    static_assert(kWarps == 8 && kThreads == 256);
    static_assert(BlockRows <= 256 && BlockTokens <= 256);
    static_assert(((BlockTokens / WarpTokens) > 0) && ((WarpTokens / 8) % 2 == 0));
};

template <class S, bool TmaScales>
using Mxfp8TmaK64Storage =
    Mxfp8TmaK64StageStorage<S::kBlockRows, S::kBlockTokens, S::kStages, TmaScales>;

template <class S, class Epilogue, bool TmaScales>
inline constexpr int mxfp8_tma_k64_scratch_bytes = [] {
    constexpr int epilogue = linear_epilogue_bytes<S, Epilogue>;
    constexpr int staging  = Mxfp8TmaK64Storage<S, TmaScales>::kStorageBytes;
    constexpr int bytes    = staging > epilogue ? staging : epilogue;
    return (bytes + 127) / 128 * 128;
}();

// 64B TMA swizzle (CU_TENSOR_MAP_SWIZZLE_64B): 4 x 16B segments per row, swizzled per 128B (2 rows).
__device__ __forceinline__ int mxfp8_tma_k64_code_offset(int row, int col) {
    return row * 64 + (col ^ (((row >> 1) & 3) * 16));
}

template <class S, bool Full, bool TmaScales, int SplitMode, class Output, class Epilogue,
          class Rows = Fp8IdentityRows>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void mxfp8_a8_tma_k64_kernel(
    const __grid_constant__ Mxfp8TmaDescriptors<TmaScales> maps, Mxfp8A8Operands p, Output output,
    Epilogue epilogue, Rows rows, float* __restrict__ split_partials, int raster_order = -1,
    int group_size = 1, int full_tiles = 0, int tail_tiles = 0, int split_ctas = 0) {
    constexpr int BR             = S::kBlockRows;
    constexpr int BT             = S::kBlockTokens;
    constexpr int ST             = S::kStages;
    constexpr int SC             = 2;
    constexpr int Panels         = Rows::kPaired ? (BR / 2) : BR;
    using Storage                = Mxfp8TmaK64Storage<S, TmaScales>;
    constexpr int kScaleStride   = Storage::kScaleStride;
    constexpr int barrier_offset = (SplitMode == 1)
                                       ? ((Storage::kStorageBytes + 127) / 128 * 128)
                                       : mxfp8_tma_k64_scratch_bytes<S, Epilogue, TmaScales>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights       = storage;
    auto* inputs        = weights + ST * BR * 64;
    auto* weight_scales = storage + Storage::kCodeBytes;
    auto* input_scales  = weight_scales + SC * BR * kScaleStride;
    auto* full          = reinterpret_cast<std::uint64_t*>(storage + barrier_offset);
    auto* empty         = full + ST;
    auto* sf_full       = empty + ST;
    auto* sf_empty      = sf_full + SC;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr   = warp / S::kWarpsTokens;
    const int wt   = warp % S::kWarpsTokens;

    // Partition K in units of 128 elements (2 K64 tiles) so k64_begin and k64_tiles are always even.
    const int k          = p.k;
    const int total_k128 = k >> 7;
    int linear_tile      = static_cast<int>(blockIdx.x);
    int split_idx        = 0;
    int partial_slot     = -1;
    int k128_begin       = 0;
    int k128_tiles       = total_k128;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_k128 / splits;
        const int rem    = total_k128 - per * splits;
        k128_begin       = split_idx * per + (split_idx < rem ? split_idx : rem);
        k128_tiles       = per + (split_idx < rem ? 1 : 0);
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
            const int per        = total_k128 / parts;
            const int rem        = total_k128 - per * parts;
            k128_begin           = part_idx * per + (part_idx < rem ? part_idx : rem);
            k128_tiles           = per + (part_idx < rem ? 1 : 0);
        }
    }

    int row_tile, token_tile;
    if (raster_order >= 0) {
        const int row_tiles   = common::div_up(p.rows, BR);
        const int token_tiles = common::div_up(p.tokens, BT);
        const int linear      = linear_tile;
        if (raster_order == 0) {
            token_tile = linear / row_tiles;
            row_tile   = linear - token_tile * row_tiles;
        } else if (raster_order == 1) {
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
            const int group_span  = group_size * row_tiles;
            const int group       = linear / group_span;
            const int first_tok   = group * group_size;
            const int active_toks = min(group_size, token_tiles - first_tok);
            const int within      = linear - group * group_span;
            row_tile              = within / active_toks;
            token_tile            = first_tok + (within - row_tile * active_toks);
        }
    } else {
        native_fp8_tile<S>(linear_tile, p.rows, p.tokens, row_tile, token_tile);
    }
    const int row_begin   = row_tile * (BR / (Rows::kPaired ? 2 : 1));
    const int token_begin = token_tile * BT;
    if constexpr (SplitMode == 0) {
        if constexpr (requires { output.clear_if_empty(0, 0, 0, 0); })
            if (output.clear_if_empty(row_begin, token_begin, min(BR, p.rows - row_begin),
                                      min(BT, p.tokens - token_begin)))
                return;
    }

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, S::kWarps);
        }
#pragma unroll
        for (int s = 0; s < SC; ++s) {
            common::cta_mbarrier_init(sf_full + s, TmaScales ? 1 : S::kThreads);
            common::cta_mbarrier_init(sf_empty + s, S::kWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    auto issue_code_tma = [&](int slot, int k64_global) {
        common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 64);
        common::tma_load_2d(inputs + slot * BT * 64, &maps.activation, k64_global * 64,
                            token_begin, full + slot);
#pragma unroll
        for (int row = 0; row < BR; row += Panels) {
            common::tma_load_2d(weights + slot * BR * 64 + row * 64, &maps.weight, k64_global * 64,
                                rows.weight_row(row_begin, row, p.rows), full + slot);
        }
    };

    auto issue_scale_tma = [&](int sf_slot, int tma_group) {
        if constexpr (TmaScales) {
            common::cta_mbarrier_arrive_expect_tx(sf_full + sf_slot, (BR + BT) * 16);
            common::tma_load_2d(input_scales + sf_slot * BT * 16, &maps.activation_scales,
                                tma_group * 16, token_begin, sf_full + sf_slot);
#pragma unroll
            for (int row = 0; row < BR; row += Panels) {
                common::tma_load_2d(weight_scales + sf_slot * BR * 16 + row * 16,
                                    &maps.weight_scales, tma_group * 16,
                                    rows.weight_row(row_begin, row, p.rows), sf_full + sf_slot);
            }
        }
    };

    const int scale_row_stride = k >> 5;
    auto issue_scale_cpasync = [&](int sf_slot, int k128_global) {
        if constexpr (!TmaScales) {
            for (int r = tid; r < BR; r += S::kThreads) {
                const int gr     = rows.weight_row(row_begin, r, p.rows);
                const bool valid = Full || gr < p.rows;
                common::cp_async_zfill<4>(
                    weight_scales + sf_slot * BR * 4 + r * 4,
                    p.scales + (valid ? static_cast<std::int64_t>(gr) * scale_row_stride +
                                            k128_global * 4
                                      : 0),
                    valid ? 4 : 0);
            }
            for (int t = tid; t < BT; t += S::kThreads) {
                const int gt     = token_begin + t;
                const bool valid = Full || gt < p.tokens;
                common::cp_async_zfill<4>(
                    input_scales + sf_slot * BT * 4 + t * 4,
                    p.x_scales + (valid ? static_cast<std::int64_t>(gt) * scale_row_stride +
                                              k128_global * 4
                                        : 0),
                    valid ? 4 : 0);
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];"
                         :
                         : "r"(common::smem_addr(sf_full + sf_slot))
                         : "memory");
        }
    };

    float accum[S::kMmaRows][S::kMmaTokens][4]{};
    const int k64_begin     = k128_begin << 1;
    const int k64_tiles     = k128_tiles << 1;
    const int g_begin       = k128_begin >> 2;
    const int num_sf_groups = (k128_tiles > 0) ? (((k128_begin + k128_tiles - 1) >> 2) - g_begin + 1)
                                               : 0;

    pdl::wait_for_dependencies();

    auto adv3 = [](int& s, int& ph) {
        if (++s == ST) {
            s = 0;
            ph ^= 1;
        }
    };

    auto release_slot = [&](int s) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
    };

    // Keep fragment arrays local to compute_k64 (~215 regs, 0 spill):
    //   1. Preload only A[0] + B[0..MT/2-1] before first QMMA; issue A[1..MR-1] during mi=0.
    //   2. Interleave step 1 ldmatrix.x4 loads into buf 1 across step 0 MMAs.
    //   3. Release empty[slot] halfway through step 1 MMAs (after all step 1 LDSMs drained so
    //      MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S never stalls, yet still arrives early).
    auto compute_k64 = [&]<int Sel0, int Sel1>(const unsigned char* ws, const unsigned char* xs,
                                               int slot_to_release,
                                               const unsigned (&sw)[S::kMmaRows],
                                               const unsigned (&sx)[S::kMmaTokens]) {
        unsigned af[2][S::kMmaRows][4];
        unsigned bf[2][S::kMmaTokens][2];

        auto load_a_one = [&](int buf, int step, int mi) {
            const int row = wr * S::kWarpRows + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int col = step * 32 + (lane >> 4) * 16;
            common::ldmatrix_x4(af[buf][mi][0], af[buf][mi][1], af[buf][mi][2], af[buf][mi][3],
                                common::smem_addr(ws + mxfp8_tma_k64_code_offset(row, col)));
        };
        auto load_b_pair = [&](int buf, int step, int n2) {
            const int ni    = n2 << 1;
            const int token = wt * S::kWarpTokens + (ni + (lane >> 4)) * 8 + (lane & 7);
            const int col   = step * 32 + ((lane >> 3) & 1) * 16;
            common::ldmatrix_x4(bf[buf][ni][0], bf[buf][ni][1], bf[buf][ni + 1][0],
                                bf[buf][ni + 1][1],
                                common::smem_addr(xs + mxfp8_tma_k64_code_offset(token, col)));
        };

        load_a_one(0, 0, 0);
#pragma unroll
        for (int n2 = 0; n2 < S::kMmaTokens / 2; ++n2) { load_b_pair(0, 0, n2); }

        constexpr int kNumA       = S::kMmaRows;
        constexpr int kNumB       = S::kMmaTokens / 2;
        constexpr int kNLoads     = kNumA + kNumB;
        constexpr int kPairs      = (kNumA < kNumB) ? kNumA : kNumB;
        constexpr int kTotalMmas  = S::kMmaRows * S::kMmaTokens;
        constexpr int kStep1Base  = (S::kMmaTokens >= 8) ? 4 : (S::kMmaRows - 1);
        constexpr int kStep1Step  = (S::kMmaTokens >= 8) ? 2 : 1;

        auto emit_step0 = [&]<int Idx>() {
            constexpr int mi = Idx / S::kMmaTokens;
            constexpr int ni = Idx % S::kMmaTokens;
            if constexpr (Idx < kNumA - 1) {
                load_a_one(0, 0, Idx + 1);
            } else if constexpr (Idx >= kStep1Base && ((Idx - kStep1Base) % kStep1Step) == 0 &&
                                 ((Idx - kStep1Base) / kStep1Step) < kNLoads) {
                constexpr int ld = (Idx - kStep1Base) / kStep1Step;
                if constexpr (ld < 2 * kPairs) {
                    if constexpr ((ld & 1) == 0) {
                        load_a_one(1, 1, ld >> 1);
                    } else {
                        load_b_pair(1, 1, ld >> 1);
                    }
                } else if constexpr (kNumA > kNumB) {
                    load_a_one(1, 1, kPairs + (ld - 2 * kPairs));
                } else {
                    load_b_pair(1, 1, kPairs + (ld - 2 * kPairs));
                }
            }
            auto& a = accum[mi][ni];
            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[0][mi][0], af[0][mi][1],
                                        af[0][mi][2], af[0][mi][3], bf[0][ni][0], bf[0][ni][1],
                                        sw[mi], sx[ni], Sel0);
        };
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (emit_step0.template operator()<static_cast<int>(Is)>(), ...);
        }(std::make_index_sequence<kTotalMmas>{});

        constexpr int kReleaseAfterMi = (S::kMmaRows / 2) - 1;
#pragma unroll
        for (int mi = 0; mi < S::kMmaRows; ++mi) {
            const unsigned sa = sw[mi];
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                auto& a = accum[mi][ni];
                common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[1][mi][0], af[1][mi][1],
                                            af[1][mi][2], af[1][mi][3], bf[1][ni][0], bf[1][ni][1],
                                            sa, sx[ni], Sel1);
            }
            if (mi == kReleaseAfterMi) { release_slot(slot_to_release); }
        }
    };

    // Prologue: prefetch first 2 K64 code stages and first 2 scale stages.
    if (k128_tiles > 0) {
        if (tid == 0) {
            issue_code_tma(0, k64_begin);
            issue_code_tma(1, k64_begin + 1);
            if constexpr (TmaScales) {
                issue_scale_tma(0, g_begin);
                if (num_sf_groups >= 2) { issue_scale_tma(1, g_begin + 1); }
            }
        }
        if constexpr (!TmaScales) {
            issue_scale_cpasync(0, k128_begin);
            if (k128_tiles >= 2) { issue_scale_cpasync(1, k128_begin + 1); }
        }
    }

    int slot      = 0;
    int phase     = 0;
    int prev_slot = 2;
    int prev_ph   = 0;

#pragma unroll 1
    for (int k128 = 0; k128 < k128_tiles; ++k128) {
        const int k128_global = k128_begin + k128;
        const int kt0         = k128 << 1;

        // Issue code TMA 2 stages ahead into prev_slot (released 1 full K64 stage earlier).
        if (kt0 + 2 < k64_tiles && tid == 0) {
            if (kt0 > 0) { common::cta_mbarrier_wait(empty + prev_slot, prev_ph); }
            issue_code_tma(prev_slot, k64_begin + kt0 + 2);
        }

        const int sf_idx  = TmaScales ? ((k128_global >> 2) - g_begin) : k128;
        const int sf_slot = sf_idx & 1;
        if constexpr (TmaScales) {
            if (k128 == 0 || (k128_global & 3) == 0) {
                common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
            }
        } else {
            common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
        }

        unsigned sw[S::kMmaRows], sx[S::kMmaTokens];
        const int sf_byte_off = TmaScales ? ((k128_global & 3) * 4) : 0;
#pragma unroll
        for (int mi = 0; mi < S::kMmaRows; ++mi) {
            const int row = wr * S::kWarpRows + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
            sw[mi]        = common::load_vec<unsigned>(
                weight_scales + sf_slot * BR * kScaleStride + row * kScaleStride + sf_byte_off);
        }
#pragma unroll
        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
            const int token = wt * S::kWarpTokens + ni * 8 + (lane >> 2);
            sx[ni]          = common::load_vec<unsigned>(
                input_scales + sf_slot * BT * kScaleStride + token * kScaleStride + sf_byte_off);
        }

        const bool release_sf = TmaScales ? ((k128_global & 3) == 3) : true;
        if (release_sf) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(sf_empty + sf_slot); }
        }

        common::cta_mbarrier_wait(full + slot, phase);
        compute_k64.template operator()<0, 1>(weights + slot * BR * 64, inputs + slot * BT * 64,
                                              slot, sw, sx);

        // Prefetch next scale stage into the just-released sf_slot.
        if constexpr (TmaScales) {
            if (release_sf && sf_idx + SC < num_sf_groups && tid == 0) {
                common::cta_mbarrier_wait(sf_empty + sf_slot, (sf_idx >> 1) & 1U);
                issue_scale_tma(sf_slot, g_begin + sf_idx + SC);
            }
        } else {
            if (k128 + SC < k128_tiles) {
                common::cta_mbarrier_wait(sf_empty + sf_slot, (sf_idx >> 1) & 1U);
                issue_scale_cpasync(sf_slot, k128_global + SC);
            }
        }

        prev_slot = slot;
        prev_ph   = phase;
        adv3(slot, phase);

        const int kt1 = kt0 + 1;
        if (kt1 + 2 < k64_tiles && tid == 0) {
            common::cta_mbarrier_wait(empty + prev_slot, prev_ph);
            issue_code_tma(prev_slot, k64_begin + kt1 + 2);
        }
        common::cta_mbarrier_wait(full + slot, phase);
        compute_k64.template operator()<2, 3>(weights + slot * BR * 64, inputs + slot * BT * 64,
                                              slot, sw, sx);

        prev_slot = slot;
        prev_ph   = phase;
        adv3(slot, phase);
    }

    __syncthreads();
    if (tid == 0) { pdl::trigger_dependents(); }

    if constexpr (SplitMode == 1) {
        float* split_ptr =
            split_partials +
            static_cast<std::int64_t>(split_idx) * static_cast<std::int64_t>(p.rows) * p.tokens;
#pragma unroll
        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
            const int t0   = token_begin + wt * S::kWarpTokens + ni * 8 + ((lane & 3) << 1);
            float* col0    = split_ptr + static_cast<std::int64_t>(t0) * p.rows;
            float* col1    = col0 + p.rows;
            const bool t0v = Full || (t0 < p.tokens);
            const bool t1v = Full || (t0 + 1 < p.tokens);
#pragma unroll
            for (int mi = 0; mi < S::kMmaRows; ++mi) {
                const int r0  = row_begin + wr * S::kWarpRows + mi * 16 + (lane >> 2);
                const auto& a = accum[mi][ni];
                if (t0v) {
                    if (Full || r0 < p.rows) col0[r0] = a[0];
                    if (Full || r0 + 8 < p.rows) col0[r0 + 8] = a[2];
                }
                if (t1v) {
                    if (Full || r0 < p.rows) col1[r0] = a[1];
                    if (Full || r0 + 8 < p.rows) col1[r0 + 8] = a[3];
                }
            }
        }
    } else {
        if constexpr (SplitMode == 2) {
            if (partial_slot >= 0) {
                float* dst_tile = split_partials + static_cast<std::int64_t>(partial_slot) *
                                                       static_cast<std::int64_t>(BT) * BR;
#pragma unroll
                for (int mi = 0; mi < S::kMmaRows; ++mi) {
                    const int rl0 = wr * S::kWarpRows + mi * 16 + (lane >> 2);
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int tl0 = wt * S::kWarpTokens + ni * 8 + ((lane & 3) << 1);
                        const auto& a = accum[mi][ni];
                        dst_tile[static_cast<std::int64_t>(tl0) * BR + rl0]         = a[0];
                        dst_tile[static_cast<std::int64_t>(tl0 + 1) * BR + rl0]     = a[1];
                        dst_tile[static_cast<std::int64_t>(tl0) * BR + rl0 + 8]     = a[2];
                        dst_tile[static_cast<std::int64_t>(tl0 + 1) * BR + rl0 + 8] = a[3];
                    }
                }
                return;
            }
        }
        if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
            const ContiguousBf16Output bound = output.bind(row_begin);
            if constexpr (Full && BR == 128 && BT == 128 &&
                          (std::is_base_of_v<IdentityEpilogue, Epilogue> ||
                           std::is_base_of_v<BiasEpilogue, Epilogue>)) {
                static_assert(Storage::kStorageBytes >= BR * BT * sizeof(__nv_bfloat16));
                if constexpr (Epilogue::kHasBias) {
                    finish_mma_tile_vectorized<BR, BT, S::kWarpRows, S::kWarpTokens, 0, S::kThreads,
                                               true, false, false, true, false>(
                        bound, BiasEpilogue{epilogue.bias + row_begin}, storage, accum, 0,
                        token_begin, BR, p.tokens);
                } else {
                    finish_mma_tile_vectorized<BR, BT, S::kWarpRows, S::kWarpTokens, 0, S::kThreads,
                                               true, false, false, true, false>(
                        bound, IdentityEpilogue{}, storage, accum, 0, token_begin, BR, p.tokens);
                }
            } else {
                const ShiftedContiguousBf16Output shifted{bound.data, bound.ld, -row_begin};
                native_fp8_finish<S, Full>(shifted, epilogue, storage, accum, row_begin,
                                           token_begin, p.rows, p.tokens);
            }
        } else if constexpr (Full && BR == 128 && BT == 128 && !Rows::kPaired &&
                             std::is_same_v<Output, ContiguousBf16Output> &&
                             (std::is_base_of_v<IdentityEpilogue, Epilogue> ||
                              std::is_base_of_v<BiasEpilogue, Epilogue>)) {
            static_assert(Storage::kStorageBytes >= BR * BT * sizeof(__nv_bfloat16));
            finish_mma_tile_vectorized<BR, BT, S::kWarpRows, S::kWarpTokens, 0, S::kThreads, true,
                                       false, false, true, false>(
                output, epilogue, storage, accum, row_begin, token_begin, p.rows, p.tokens);
        } else {
            native_fp8_finish<S, Full>(output, epilogue, storage, accum, row_begin, token_begin,
                                       p.rows, p.tokens);
        }
    }
}

template <class S, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_mxfp8_a8_tma_k64(const Mxfp8A8Operands& p, Output output, Epilogue epilogue,
                             float* split_partials, const RuntimeTileSchedule& sched, int dev,
                             cudaStream_t stream, Rows rows = {}, bool join_pdl = false) {
    const bool probing = sm12x::occ_probe_active();
    if (!probing) {
        if (!p.x || !p.codes || !p.scales || !p.x_scales || p.rows <= 0 || p.tokens <= 0 ||
            p.k <= 0 || (p.k % 128) != 0) {
            throw std::invalid_argument("MXFP8 TMA K64 requires valid operands and K % 128 == 0");
        }
    }

    constexpr int Panels = Rows::kPaired ? (S::kBlockRows / 2) : S::kBlockRows;
    const auto make_maps = [&]<bool TmaScales>(std::bool_constant<TmaScales>) {
        const auto xmap = fp8_tma_map(p.x, p.tokens, p.k, S::kBlockTokens, 64);
        const auto wmap = fp8_tma_map(p.codes, p.rows, p.k, Panels, 64);
        if constexpr (TmaScales) {
            return Mxfp8ScaledTmaDescriptors{
                xmap, wmap, mxfp8_scale_tma_map(p.x_scales, p.tokens, p.k, S::kBlockTokens),
                mxfp8_scale_tma_map(p.scales, p.rows, p.k, Panels)};
        } else {
            return Fp8TmaDescriptors{xmap, wmap};
        }
    };

    const bool want_tma_scales =
        (p.k % 512 == 0) && ((reinterpret_cast<std::uintptr_t>(p.scales) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(p.x_scales) & 15U) == 0U);

    const auto is_full_aligned = [&]() -> bool {
        bool full = (p.tokens % S::kBlockTokens == 0) && (p.rows % S::kBlockRows == 0);
        if constexpr (S::kBlockRows == 128 && S::kBlockTokens == 128 && !Rows::kPaired) {
            if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
                full = full && ((reinterpret_cast<std::uintptr_t>(output.data) & 15U) == 0U) &&
                       ((output.ld & 7) == 0);
            } else if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
                for (int i = 0; full && i < output.plan.count; ++i) {
                    const auto& seg = output.plan.segments[i];
                    const auto* ptr =
                        static_cast<const __nv_bfloat16*>(seg.data) + seg.row_offset;
                    if (((seg.dst_ld & 7) != 0) ||
                        ((reinterpret_cast<std::uintptr_t>(ptr) & 15U) != 0U)) {
                        full = false;
                    }
                }
            }
        }
        return full;
    };

    const auto blocks =
        common::div_up(p.rows, S::kBlockRows) * common::div_up(p.tokens, S::kBlockTokens);

    if constexpr (!Rows::kPaired) {
        const int k128_tiles = p.k >> 7;
        int effective_splits = 1;
        if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::Uniform &&
            sched.uniform_splits > 1) {
            effective_splits = std::min<int>(sched.uniform_splits, k128_tiles);
        }

        if (effective_splits >= 2) {
            const auto launch_sk = [&]<bool TmaScales, bool Full>(std::bool_constant<TmaScales>,
                                                                  std::bool_constant<Full>) {
                constexpr auto kernel =
                    mxfp8_a8_tma_k64_kernel<S, Full, TmaScales, 1, NullSplitKTag, NullSplitKTag,
                                            Rows>;
                constexpr int bytes = Mxfp8TmaK64Storage<S, TmaScales>::kSharedBytes;
                if (probing) [[unlikely]] {
                    (void)sm12x::maybe_capture_occ(kernel, S::kThreads, bytes);
                    return;
                }
                const auto maps   = make_maps(std::bool_constant<TmaScales>{});
                const auto shared = common::prepare_shared<bytes, kernel, true>(dev);
                const dim3 grid(static_cast<unsigned>(blocks),
                                static_cast<unsigned>(effective_splits));
                const int r_ord = static_cast<int>(sched.raster_order);
                const int r_grp = std::max<int>(1, sched.group_size);
                if (join_pdl) {
                    const pdl::LaunchConfig lcfg{grid, dim3(S::kThreads),
                                                 static_cast<std::size_t>(shared), stream};
                    CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, NullSplitKTag{},
                                                     NullSplitKTag{}, rows, split_partials, r_ord,
                                                     r_grp, 0, 0, 0));
                } else {
                    kernel<<<grid, S::kThreads, shared, stream>>>(
                        maps, p, NullSplitKTag{}, NullSplitKTag{}, rows, split_partials, r_ord,
                        r_grp, 0, 0, 0);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            auto sel_sk = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
                if (p.tokens % S::kBlockTokens == 0 && p.rows % S::kBlockRows == 0)
                    launch_sk(ts, std::true_type{});
                else
                    launch_sk(ts, std::false_type{});
            };
            if (want_tma_scales)
                sel_sk(std::true_type{});
            else
                sel_sk(std::false_type{});
            if (probing) [[unlikely]] { return; }
            RuntimeTileSchedule eff_sched = sched;
            eff_sched.split_k_mode        = common::SplitKMode::Uniform;
            eff_sched.uniform_splits      = effective_splits;
            launch_mxfp8_split_k_reduce<S::kBlockRows, S::kBlockTokens>(
                eff_sched, split_partials, p.rows, p.tokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::TailWave &&
            sched.tail_tiles > 0 && sched.grid_ctas > 0 &&
            sched.tiles_m == common::div_up(p.rows, S::kBlockRows) &&
            sched.tiles_n == common::div_up(p.tokens, S::kBlockTokens)) {
            auto dispatch_tw = [&]<bool AllowFull>(auto active_ep, std::bool_constant<AllowFull>) {
                using ActiveEp    = decltype(active_ep);
                const auto launch = [&]<bool TmaScales, bool Full>(std::bool_constant<TmaScales>,
                                                                   std::bool_constant<Full>) {
                    constexpr auto kernel =
                        mxfp8_a8_tma_k64_kernel<S, Full, TmaScales, 2, Output, ActiveEp, Rows>;
                    constexpr int bytes = mxfp8_tma_k64_scratch_bytes<S, ActiveEp, TmaScales> +
                                          Mxfp8TmaK64Storage<S, TmaScales>::kBarrierBytes;
                    if (probing) [[unlikely]] {
                        (void)sm12x::maybe_capture_occ(kernel, S::kThreads, bytes);
                        return;
                    }
                    const auto maps   = make_maps(std::bool_constant<TmaScales>{});
                    const auto shared = common::prepare_shared<bytes, kernel, true>(dev);
                    const int r_ord   = static_cast<int>(sched.raster_order);
                    const int r_grp   = std::max<int>(1, sched.group_size);
                    if (join_pdl) {
                        const pdl::LaunchConfig lcfg{dim3(static_cast<unsigned>(sched.grid_ctas)),
                                                     dim3(S::kThreads),
                                                     static_cast<std::size_t>(shared), stream};
                        CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, active_ep,
                                                         rows, split_partials, r_ord, r_grp,
                                                         sched.full_tiles, sched.tail_tiles,
                                                         sched.split_ctas));
                    } else {
                        kernel<<<static_cast<unsigned>(sched.grid_ctas), S::kThreads, shared,
                                 stream>>>(maps, p, output, active_ep, rows, split_partials, r_ord,
                                           r_grp, sched.full_tiles, sched.tail_tiles,
                                           sched.split_ctas);
                        CUDA_CHECK(cudaGetLastError());
                    }
                };
                auto sel_tw = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
                    if constexpr (AllowFull) {
                        if (is_full_aligned())
                            launch(ts, std::true_type{});
                        else
                            launch(ts, std::false_type{});
                    } else {
                        launch(ts, std::false_type{});
                    }
                };
                if (want_tma_scales)
                    sel_tw(std::true_type{});
                else
                    sel_tw(std::false_type{});
            };
            if constexpr (Epilogue::kHasResidual) {
                dispatch_tw(epilogue, std::false_type{});
            } else if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
                dispatch_tw(make_warp_fragment_store<true, true>(epilogue), std::true_type{});
            } else if ((p.rows & 15) == 0) {
                dispatch_tw(make_warp_fragment_store<true, true>(epilogue), std::true_type{});
            } else {
                dispatch_tw(epilogue, std::false_type{});
            }
            if (probing) [[unlikely]] { return; }
            launch_mxfp8_split_k_reduce<S::kBlockRows, S::kBlockTokens>(
                sched, split_partials, p.rows, p.tokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    auto dispatch_unsplit = [&]<bool AllowFull>(auto active_ep, std::bool_constant<AllowFull>) {
        using ActiveEp    = decltype(active_ep);
        const auto launch = [&]<bool TmaScales, bool Full>(std::bool_constant<TmaScales>,
                                                           std::bool_constant<Full>) {
            constexpr auto kernel =
                mxfp8_a8_tma_k64_kernel<S, Full, TmaScales, 0, Output, ActiveEp, Rows>;
            constexpr int bytes = mxfp8_tma_k64_scratch_bytes<S, ActiveEp, TmaScales> +
                                  Mxfp8TmaK64Storage<S, TmaScales>::kBarrierBytes;
            if (probing) [[unlikely]] {
                (void)sm12x::maybe_capture_occ(kernel, S::kThreads, bytes);
                return;
            }
            const auto maps   = make_maps(std::bool_constant<TmaScales>{});
            const auto shared = common::prepare_shared<bytes, kernel, true>(dev);
            const int r_ord   = static_cast<int>(sched.raster_order);
            const int r_grp   = std::max<int>(1, sched.group_size);
            if (join_pdl) {
                const pdl::LaunchConfig lcfg{dim3(static_cast<unsigned>(blocks)), dim3(S::kThreads),
                                             static_cast<std::size_t>(shared), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, maps, p, output, active_ep, rows,
                                                 nullptr, r_ord, r_grp, 0, 0, 0));
            } else {
                kernel<<<static_cast<unsigned>(blocks), S::kThreads, shared, stream>>>(
                    maps, p, output, active_ep, rows, nullptr, r_ord, r_grp, 0, 0, 0);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        auto sel = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
            if constexpr (AllowFull) {
                if (is_full_aligned())
                    launch(ts, std::true_type{});
                else
                    launch(ts, std::false_type{});
            } else {
                launch(ts, std::false_type{});
            }
        };
        if (want_tma_scales)
            sel(std::true_type{});
        else
            sel(std::false_type{});
    };

    if constexpr (Rows::kPaired) {
        dispatch_unsplit(epilogue, std::true_type{});
    } else if constexpr (Epilogue::kHasResidual) {
        dispatch_unsplit(epilogue, std::false_type{});
    } else if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
        dispatch_unsplit(make_warp_fragment_store<true, true>(epilogue), std::true_type{});
    } else if ((p.rows & 15) == 0) {
        dispatch_unsplit(make_warp_fragment_store<true, true>(epilogue), std::true_type{});
    } else {
        dispatch_unsplit(epilogue, std::false_type{});
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
