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
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <algorithm>
#include <type_traits>

namespace ninfer::ops::sm12x::mxfp8 {
using namespace ninfer::ops::sm12x::fp8_native;
using fp8_row::Fp8IdentityRows;
using fp8_row::Fp8TmaDescriptors;
using fp8_row::fp8_tma_map;

template <int Rows, int Tokens, int K, int Stages, bool TmaScales, bool DirectLdgScales = false>
struct Mxfp8TmaStageStorage {
    static constexpr int kScaleStages = (TmaScales && !DirectLdgScales) ? 2 : 0;
    static constexpr int kScaleBytes =
        DirectLdgScales
            ? 0
            : (TmaScales ? kScaleStages * (Rows + Tokens) * 16 : Stages * (Rows + Tokens) * (K / 32));
    static constexpr int kStorageBytes = Stages * (Rows + Tokens) * K + kScaleBytes;
    static constexpr int kBarrierBytes = 2 * (Stages + kScaleStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = (kStorageBytes + 127) / 128 * 128 + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BlockRows, int BlockTokens, int BlockK = 128, int WarpRows = 32, int WarpTokens = 32,
          int Stages = 2, int MinBlocksPerSm = 1, int RasterGroupRows = 8, bool TmaScales = false,
          int FragmentStages = 2, int RasterGroupTokens = 0, bool DirectLdgScales = false>
struct Mxfp8A8TmaSchedule
    : NativeFp8MmaSchedule<BlockRows, BlockTokens, BlockK, WarpRows, WarpTokens, Stages,
                           MinBlocksPerSm, RasterGroupRows>,
      Mxfp8TmaStageStorage<BlockRows, BlockTokens, BlockK, Stages, TmaScales, DirectLdgScales> {
    static constexpr int kConsumerWarps      = (BlockRows / WarpRows) * (BlockTokens / WarpTokens);
    static constexpr int kConsumerThreads    = kConsumerWarps * 32;
    static constexpr int kProducerThreads    = 32;
    static constexpr int kThreads            = kConsumerThreads + kProducerThreads;
    static constexpr bool kTmaScales         = TmaScales && !DirectLdgScales;
    static constexpr bool kDirectLdgScales   = DirectLdgScales;
    static constexpr int kFragmentStages     = FragmentStages;
    static constexpr int kRasterGroupTokens  = RasterGroupTokens;
    static_assert(BlockK == 128 || BlockK == 256);
    static_assert(BlockRows <= 256 && BlockTokens <= 256);
    static_assert(kThreads <= 1024 && (FragmentStages == 1 || FragmentStages == 2));
};

struct NullSplitKTag {};

struct Mxfp8ScaledTmaDescriptors {
    CUtensorMap activation, weight, activation_scales, weight_scales;
};

template <bool TmaScales>
using Mxfp8TmaDescriptors =
    std::conditional_t<TmaScales, Mxfp8ScaledTmaDescriptors, Fp8TmaDescriptors>;

inline CUtensorMap mxfp8_scale_tma_map(const std::uint8_t* pointer, int rows, int k,
                                       int block_rows) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{static_cast<std::uint64_t>(k / 32),
                                     static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[]{static_cast<std::uint64_t>(k / 32)};
    const std::uint32_t box[]{16, static_cast<std::uint32_t>(block_rows)}, steps[]{1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
        strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("MXFP8 scale TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

template <class S>
struct Mxfp8TmaConsumerSchedule : S {
    static constexpr int kThreads         = S::kConsumerThreads;
    static constexpr int kProducerThreads = 0;
    static constexpr bool kConsumerSubset = true;
};

template <class S, class Rows>
inline constexpr int mxfp8_tma_panel_rows = [] {
    if constexpr (requires { Rows::kTmaRowsPerPanel; })
        return Rows::kTmaRowsPerPanel;
    else if constexpr (Rows::kPaired)
        return S::kBlockRows / 2;
    else
        return S::kBlockRows;
}();

template <class S, bool TmaScales>
using Mxfp8TmaStorage = Mxfp8TmaStageStorage<S::kBlockRows, S::kBlockTokens, S::kBlockK, S::kStages,
                                             TmaScales, S::kDirectLdgScales>;

template <class S, class Epilogue, bool TmaScales = S::kTmaScales>
inline constexpr int mxfp8_tma_scratch_bytes = [] {
    constexpr int epilogue = linear_epilogue_bytes<Mxfp8TmaConsumerSchedule<S>, Epilogue>;
    constexpr int staging  = Mxfp8TmaStorage<S, TmaScales>::kStorageBytes;
    constexpr int bytes    = staging > epilogue ? staging : epilogue;
    return (bytes + 127) / 128 * 128;
}();

template <int Rows>
__device__ __forceinline__ int mxfp8_tma_code_offset(int row, int col) {
    return (col / 128) * Rows * 128 + row * 128 + ((col & 127) ^ ((row & 7) * 16));
}

template <class S, class Rows>
__device__ __forceinline__ void
mxfp8_tma_scale_stage(const Mxfp8ScaledTmaDescriptors& maps, const Rows& rows, int row_begin,
                      int token_begin, int row_count, int sf_idx, int tma_group,
                      unsigned char* weight_scales, unsigned char* input_scales,
                      std::uint64_t* full, std::uint64_t* empty) {
    constexpr int BR     = S::kBlockRows;
    constexpr int BT     = S::kBlockTokens;
    constexpr int Panels = mxfp8_tma_panel_rows<S, Rows>;
    const int slot       = sf_idx & 1;
    common::cta_mbarrier_wait(empty + slot, 1U ^ ((sf_idx >> 1) & 1U));
    common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 16);
    common::tma_load_2d(input_scales + slot * BT * 16, &maps.activation_scales, tma_group * 16,
                        token_begin, full + slot);
#pragma unroll
    for (int row = 0; row < BR; row += Panels)
        common::tma_load_2d(weight_scales + slot * BR * 16 + row * 16, &maps.weight_scales,
                            tma_group * 16, rows.weight_row(row_begin, row, row_count),
                            full + slot);
}

// SplitMode: 0 = None, 1 = Uniform (NullSplitKTag), 2 = TailWave (full->output, tail->compact partials)
template <class S, bool Full, bool TmaScales, int SplitMode, class Output, class Epilogue, class Rows>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void mxfp8_a8_tma_kernel(
    const __grid_constant__ Mxfp8TmaDescriptors<TmaScales> maps, Mxfp8A8Operands p, Output output,
    Epilogue epilogue, Rows rows, float* __restrict__ split_partials,
    int raster_order = -1, int group_size = 1, int full_tiles = 0, int tail_tiles = 0,
    int split_ctas = 0) {
    constexpr int BR              = S::kBlockRows;
    constexpr int BT              = S::kBlockTokens;
    constexpr int BK              = S::kBlockK;
    constexpr int ST              = S::kStages;
    constexpr int Groups          = BK / 32;
    constexpr int Words           = BK / 128;
    constexpr int SFSteps         = 512 / BK;
    constexpr int FS              = S::kFragmentStages;
    constexpr bool DirectLdg      = S::kDirectLdgScales;
    using Storage                 = Mxfp8TmaStorage<S, TmaScales>;
    constexpr int SC              = Storage::kScaleStages;
    constexpr int Panels          = mxfp8_tma_panel_rows<S, Rows>;
    using Consumer                = Mxfp8TmaConsumerSchedule<S>;
    constexpr int code_bytes      = ST * (BR + BT) * BK;
    constexpr int barrier_offset  = (SplitMode == 1) ? ((Storage::kStorageBytes + 127) / 128 * 128)
                                                     : mxfp8_tma_scratch_bytes<S, Epilogue, TmaScales>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights       = storage;
    auto* inputs        = weights + ST * BR * BK;
    auto* weight_scales = storage + code_bytes;
    auto* input_scales  = weight_scales + (TmaScales ? SC * BR * 16 : ST * BR * Groups);
    auto* full          = reinterpret_cast<std::uint64_t*>(storage + barrier_offset);
    auto* empty         = full + ST;
    auto* sf_full       = empty + ST;
    auto* sf_empty      = sf_full + SC;

    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const bool producer = tid >= S::kConsumerThreads;
    const int k             = S::kStaticK ? S::kStaticK : p.k;
    const int total_k_tiles = k / BK;
    int linear_tile         = static_cast<int>(blockIdx.x);
    int split_idx           = 0;
    int partial_slot        = -1;
    int kt_begin            = 0;
    int k_tiles             = total_k_tiles;
    if constexpr (SplitMode == 1) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        const int per    = total_k_tiles / splits;
        const int rem    = total_k_tiles - per * splits;
        kt_begin         = split_idx * per + (split_idx < rem ? split_idx : rem);
        k_tiles          = per + (split_idx < rem ? 1 : 0);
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
            const int per        = total_k_tiles / parts;
            const int rem        = total_k_tiles - per * parts;
            kt_begin             = part_idx * per + (part_idx < rem ? part_idx : rem);
            k_tiles              = per + (part_idx < rem ? 1 : 0);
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
            common::cta_mbarrier_init(full + s, (TmaScales || DirectLdg) ? 1 : 33);
            common::cta_mbarrier_init(empty + s, S::kConsumerWarps);
        }
#pragma unroll
        for (int s = 0; s < SC; ++s) {
            common::cta_mbarrier_init(sf_full + s, 1);
            common::cta_mbarrier_init(sf_empty + s, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    float accum[S::kMmaRows][S::kMmaTokens][4]{};
    const int g_begin = kt_begin / SFSteps;
    pdl::wait_for_dependencies();
    if (producer) {
        if constexpr (TmaScales) {
            if (lane == 0 && k_tiles > 0) {
                const int num_sf_groups = (kt_begin + k_tiles - 1) / SFSteps - g_begin + 1;
                for (int sf_idx = 0; sf_idx < SC && sf_idx < num_sf_groups; ++sf_idx)
                    mxfp8_tma_scale_stage<S>(maps, rows, row_begin, token_begin, p.rows, sf_idx,
                                             g_begin + sf_idx, weight_scales, input_scales,
                                             sf_full, sf_empty);
            }
        }
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int kt_global = kt_begin + kt;
            const int slot      = kt % ST;
            common::cta_mbarrier_wait(empty + slot, 1U ^ ((kt / ST) & 1U));
            if (lane == 0) {
                if constexpr (TmaScales) {
                    if (kt_global % SFSteps == 0) {
                        const int sf_idx = kt_global / SFSteps - g_begin;
                        if (sf_idx >= SC)
                            mxfp8_tma_scale_stage<S>(maps, rows, row_begin, token_begin, p.rows,
                                                     sf_idx, g_begin + sf_idx, weight_scales,
                                                     input_scales, sf_full, sf_empty);
                    }
                }
                common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * BK);
#pragma unroll
                for (int sector = 0; sector < Words; ++sector) {
                    common::tma_load_2d(inputs + slot * BT * BK + sector * BT * 128,
                                        &maps.activation, kt_global * BK + sector * 128,
                                        token_begin, full + slot);
#pragma unroll
                    for (int row = 0; row < BR; row += Panels) {
                        common::tma_load_2d(weights + slot * BR * BK + sector * BR * 128 +
                                                row * 128,
                                            &maps.weight, kt_global * BK + sector * 128,
                                            rows.weight_row(row_begin, row, p.rows), full + slot);
                    }
                }
            }
            if constexpr (!TmaScales && !DirectLdg) {
                for (int item = lane; item < BR * Words; item += 32) {
                    const int row        = item / Words;
                    const int word       = item % Words;
                    const int source_row = rows.weight_row(row_begin, row, p.rows);
                    const bool valid     = source_row < p.rows;
                    common::cp_async_zfill<4>(
                        weight_scales + slot * BR * Groups + item * 4,
                        p.scales + (valid ? static_cast<std::int64_t>(source_row) * (k / 32) +
                                                kt_global * Groups + word * 4
                                          : 0),
                        valid ? 4 : 0);
                }
                for (int item = lane; item < BT * Words; item += 32) {
                    const int token  = token_begin + item / Words;
                    const int word   = item % Words;
                    const bool valid = Full || token < p.tokens;
                    common::cp_async_zfill<4>(
                        input_scales + slot * BT * Groups + item * 4,
                        p.x_scales + (valid ? static_cast<std::int64_t>(token) * (k / 32) +
                                                  kt_global * Groups + word * 4
                                            : 0),
                        valid ? 4 : 0);
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];"
                             :
                             : "r"(common::smem_addr(full + slot))
                             : "memory");
            }
        }
    } else {
        const int warp = tid >> 5;
        const int wr = warp / S::kWarpsTokens, wt = warp % S::kWarpsTokens;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int kt_global = kt_begin + kt;
            const int slot      = kt % ST;
            unsigned sw[S::kMmaRows][Words], sx[S::kMmaTokens][Words];
            if constexpr (DirectLdg) {
                // Prefetch weight scales (DRAM-streaming) before mbarrier wait; keep only
                // 1 base pointer + stride live to stay within the 168-reg 9-warp SM120 budget.
                const auto* w_scale_k = p.scales + static_cast<std::int64_t>(kt_global) * Groups;
                int s_stride          = k >> 5;
                asm("" : "+l"(w_scale_k), "+r"(s_stride));
#pragma unroll
                for (int mi = 0; mi < S::kMmaRows; ++mi) {
                    const int row =
                        wr * S::kWarpRows + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
                    const int src_row = rows.weight_row(row_begin, row, p.rows);
#pragma unroll
                    for (int word = 0; word < Words; ++word) {
                        sw[mi][word] = (Full || src_row < p.rows)
                                           ? common::load_ldg<unsigned>(
                                                 w_scale_k +
                                                 static_cast<std::int64_t>(src_row) * s_stride +
                                                 word * 4)
                                           : 0U;
                    }
                }
            }
            common::cta_mbarrier_wait(full + slot, (kt / ST) & 1U);
            constexpr bool kStreamBScales =
                (S::kMmaRows * S::kMmaTokens >= 24) && (FS == 1) && (!DirectLdg || Full);
            if constexpr (DirectLdg && !kStreamBScales) {
                // Activation scales (BT * 4B) are L1-hot across all consumer warps.
                const auto* x_scale_k = p.x_scales + static_cast<std::int64_t>(kt_global) * Groups;
                int s_stride          = k >> 5;
                asm("" : "+l"(x_scale_k), "+r"(s_stride));
#pragma unroll
                for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                    const int token   = wt * S::kWarpTokens + ni * 8 + (lane >> 2);
                    const int src_tok = token_begin + token;
#pragma unroll
                    for (int word = 0; word < Words; ++word) {
                        sx[ni][word] = (Full || src_tok < p.tokens)
                                           ? common::load_ldg<unsigned>(
                                                 x_scale_k +
                                                 static_cast<std::int64_t>(src_tok) * s_stride +
                                                 word * 4)
                                           : 0U;
                    }
                }
            }
            const int sf_idx  = kt_global / SFSteps - g_begin;
            const int sf_slot = sf_idx & 1;
            if constexpr (TmaScales)
                if (kt == 0 || kt_global % SFSteps == 0)
                    common::cta_mbarrier_wait(sf_full + sf_slot, (sf_idx >> 1) & 1U);
            const auto* ws = weights + slot * BR * BK;
            const auto* xs = inputs + slot * BT * BK;
            if constexpr (!DirectLdg) {
#pragma unroll
                for (int mi = 0; mi < S::kMmaRows; ++mi) {
                    const int row =
                        wr * S::kWarpRows + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
#pragma unroll
                    for (int word = 0; word < Words; ++word) {
                        sw[mi][word] = common::load_vec<unsigned>(
                            weight_scales +
                            (TmaScales ? sf_slot * BR * 16 + row * 16 + (kt_global % SFSteps) * Groups
                                       : slot * BR * Groups + row * Groups) +
                            word * 4);
                    }
                }
                if constexpr (!kStreamBScales) {
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int token = wt * S::kWarpTokens + ni * 8 + (lane >> 2);
#pragma unroll
                        for (int word = 0; word < Words; ++word) {
                            sx[ni][word] = common::load_vec<unsigned>(
                                input_scales +
                                (TmaScales ? sf_slot * BT * 16 + token * 16 +
                                                 (kt_global % SFSteps) * Groups
                                           : slot * BT * Groups + token * Groups) +
                                word * 4);
                        }
                    }
                }
            }

            if constexpr (S::kMmaRows * S::kMmaTokens >= 24 && FS == 1) {
                // Stream bf[2][2] (4 regs instead of 12-16) so 24/32-MMA tiles stay 0-spill.
                unsigned af[S::kMmaRows][4];
                unsigned bf[2][2];
                const auto* x_scale_k =
                    (DirectLdg && kStreamBScales)
                        ? (p.x_scales + static_cast<std::int64_t>(kt_global) * Groups)
                        : nullptr;
                int x_s_stride = (DirectLdg && kStreamBScales) ? (k >> 5) : 0;
                if constexpr (DirectLdg && kStreamBScales) {
                    asm("" : "+l"(x_scale_k), "+r"(x_s_stride));
                }
                auto load_b = [&](int buf, int step, int ni) {
                    const int token = wt * S::kWarpTokens + ni * 8 + (lane & 7);
                    const int col   = step * 32 + ((lane >> 3) & 1) * 16;
                    common::ldmatrix_x2(bf[buf][0], bf[buf][1],
                                        common::smem_addr(xs + mxfp8_tma_code_offset<BT>(token, col)));
                };
#pragma unroll
                for (int step = 0; step < Groups; ++step) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int row =
                            wr * S::kWarpRows + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        const int col = step * 32 + (lane >> 4) * 16;
                        common::ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                            common::smem_addr(ws + mxfp8_tma_code_offset<BR>(row, col)));
                    }
                    load_b(0, step, 0);
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int cur = ni & 1;
                        if (ni + 1 < S::kMmaTokens) { load_b(cur ^ 1, step, ni + 1); }
                        unsigned sb;
                        if constexpr (DirectLdg && kStreamBScales) {
                            const int src_tok = token_begin + wt * S::kWarpTokens + ni * 8 + (lane >> 2);
                            sb = (Full || src_tok < p.tokens)
                                     ? common::load_ldg<unsigned>(
                                           x_scale_k +
                                           static_cast<std::int64_t>(src_tok) * x_s_stride +
                                           (step / 4) * 4)
                                     : 0U;
                        } else if constexpr (kStreamBScales) {
                            const int token = wt * S::kWarpTokens + ni * 8 + (lane >> 2);
                            sb = common::load_vec<unsigned>(
                                input_scales +
                                (TmaScales ? sf_slot * BT * 16 + token * 16 +
                                                 (kt_global % SFSteps) * Groups
                                           : slot * BT * Groups + token * Groups) +
                                (step / 4) * 4);
                        } else {
                            sb = sx[ni][step / 4];
                        }
#pragma unroll
                        for (int mi = 0; mi < S::kMmaRows; ++mi) {
                            const unsigned sa = sw[mi][step / 4];
                            auto& a           = accum[mi][ni];
                            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[mi][0], af[mi][1],
                                                        af[mi][2], af[mi][3], bf[cur][0], bf[cur][1],
                                                        sa, sb, step % 4);
                        }
                    }
                }
            } else {
                unsigned af[FS][S::kMmaRows][4], bf[FS][S::kMmaTokens][2];
                const auto load = [&](int frag, int step) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int row =
                            wr * S::kWarpRows + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        const int col = step * 32 + (lane >> 4) * 16;
                        common::ldmatrix_x4(
                            af[frag][mi][0], af[frag][mi][1], af[frag][mi][2], af[frag][mi][3],
                            common::smem_addr(ws + mxfp8_tma_code_offset<BR>(row, col)));
                    }
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int token = wt * S::kWarpTokens + ni * 8 + (lane & 7);
                        const int col   = step * 32 + ((lane >> 3) & 1) * 16;
                        common::ldmatrix_x2(
                            bf[frag][ni][0], bf[frag][ni][1],
                            common::smem_addr(xs + mxfp8_tma_code_offset<BT>(token, col)));
                    }
                };
                if constexpr (FS == 2) load(0, 0);
#pragma unroll
                for (int step = 0; step < Groups; ++step) {
                    const int frag = FS == 1 ? 0 : step & 1;
                    if constexpr (FS == 1)
                        load(0, step);
                    else if (step + 1 < Groups)
                        load(frag ^ 1, step + 1);
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const unsigned sa = sw[mi][step / 4];
#pragma unroll
                        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                            const unsigned sb = sx[ni][step / 4];
                            auto& a           = accum[mi][ni];
                            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[frag][mi][0],
                                                        af[frag][mi][1], af[frag][mi][2],
                                                        af[frag][mi][3], bf[frag][ni][0],
                                                        bf[frag][ni][1], sa, sb, step % 4);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) {
                common::cta_mbarrier_arrive(empty + slot);
                if constexpr (TmaScales) {
                    if (kt_global % SFSteps == SFSteps - 1)
                        common::cta_mbarrier_arrive(sf_empty + sf_slot);
                }
            }
        }
    }
    __syncthreads();
    if (producer) return;
    if (tid == 0) { pdl::trigger_dependents(); }

    if constexpr (SplitMode == 1) {
        const int warp = tid >> 5;
        const int wr = warp / S::kWarpsTokens, wt = warp % S::kWarpsTokens;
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
                const int warp  = tid >> 5;
                const int wr    = warp / S::kWarpsTokens;
                const int wt    = warp % S::kWarpsTokens;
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
        // The retired staging area is large enough to transpose a complete
        // square tile. Only the consumer warps participate in this barrier.
        if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
            const ContiguousBf16Output bound = output.bind(row_begin);
            if constexpr (Full && BR == 128 && BT == 128 &&
                          (std::is_base_of_v<IdentityEpilogue, Epilogue> ||
                           std::is_base_of_v<BiasEpilogue, Epilogue>)) {
                static_assert(Storage::kStorageBytes >= BR * BT * sizeof(__nv_bfloat16));
                if constexpr (Epilogue::kHasBias) {
                    finish_mma_tile_vectorized<BR, BT, S::kWarpRows, S::kWarpTokens, 0,
                                               S::kConsumerThreads, true, false, false, true, true>(
                        bound, BiasEpilogue{epilogue.bias + row_begin}, storage, accum, 0,
                        token_begin, BR, p.tokens);
                } else {
                    finish_mma_tile_vectorized<BR, BT, S::kWarpRows, S::kWarpTokens, 0,
                                               S::kConsumerThreads, true, false, false, true, true>(
                        bound, IdentityEpilogue{}, storage, accum, 0, token_begin, BR, p.tokens);
                }
            } else {
                const ShiftedContiguousBf16Output shifted{bound.data, bound.ld, -row_begin};
                native_fp8_finish<Consumer, Full>(shifted, epilogue, storage, accum, row_begin,
                                                  token_begin, p.rows, p.tokens);
            }
        } else if constexpr (Full && BR == 128 && BT == 128 &&
                             std::is_same_v<Output, ContiguousBf16Output> &&
                             (std::is_base_of_v<IdentityEpilogue, Epilogue> ||
                              std::is_base_of_v<BiasEpilogue, Epilogue>)) {
            static_assert(Storage::kStorageBytes >= BR * BT * sizeof(__nv_bfloat16));
            finish_mma_tile_vectorized<BR, BT, S::kWarpRows, S::kWarpTokens, 0,
                                       S::kConsumerThreads, true, false, false, true, true>(
                output, epilogue, storage, accum, row_begin, token_begin, p.rows, p.tokens);
        } else {
            native_fp8_finish<Consumer, Full>(output, epilogue, storage, accum, row_begin,
                                              token_begin, p.rows, p.tokens);
        }
    }
}

template <int BM, int BN, class Output, class Epilogue>
inline void launch_mxfp8_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                        std::int32_t m, std::int32_t n, Output output,
                                        Epilogue epilogue, cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, Mxfp8SingleSegOutput>) {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(m / BM), static_cast<unsigned>(n)),
                dim3(static_cast<unsigned>(std::clamp(BM / 8, 32, 256))), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, uniform_split_k_reduce_single_seg<BM, Epilogue>, partials, output.plan, m, n,
                sched.uniform_splits, epilogue));
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            constexpr int kTileVecs = (BM >> 3) * BN;
            const unsigned chunks   = static_cast<unsigned>((kTileVecs + 127) / 128);
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(sched.tail_tiles), chunks), dim3(128), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

template <class S, bool PaddedCodes = false, class Output, class Epilogue,
          class Rows = Fp8IdentityRows>
void launch_mxfp8_a8_tma(const Mxfp8A8Operands& p, Output output, Epilogue epilogue,
                         float* split_partials, const RuntimeTileSchedule& sched,
                         int dev, cudaStream_t stream, Rows rows = {}, bool join_pdl = false) {
    constexpr int panel = mxfp8_tma_panel_rows<S, Rows>;
    static_assert(panel > 0 && panel % 8 == 0 && S::kBlockRows % panel == 0);
    const bool probing = sm12x::occ_probe_active();
    if (!probing) {
        validate_native_fp8<S>(p);
        if (!p.x_scales || p.k % S::kBlockK)
            throw std::invalid_argument("MXFP8 TMA requires input scales and complete K tiles");
    }

    const auto make_maps = [&]<bool TmaScales>(std::bool_constant<TmaScales>) {
        const int code_tokens =
            PaddedCodes ? mxfp8_a8_padded_tokens(p.tokens, S::kBlockTokens) : p.tokens;
        const auto xmap = fp8_tma_map(p.x, code_tokens, p.k, S::kBlockTokens, 128);
        const auto wmap = fp8_tma_map(p.codes, p.rows, p.k, panel, 128);
        if constexpr (TmaScales) {
            return Mxfp8ScaledTmaDescriptors{
                xmap, wmap, mxfp8_scale_tma_map(p.x_scales, p.tokens, p.k, S::kBlockTokens),
                mxfp8_scale_tma_map(p.scales, p.rows, p.k, panel)};
        } else {
            return Fp8TmaDescriptors{xmap, wmap};
        }
    };

    const bool want_tma_scales = [&] {
        if constexpr (S::kTmaScales) {
            return p.k % 512 == 0 && (reinterpret_cast<std::uintptr_t>(p.scales) & 15U) == 0U &&
                   (reinterpret_cast<std::uintptr_t>(p.x_scales) & 15U) == 0U;
        }
        return false;
    }();

    const auto is_full_aligned = [&]() -> bool {
        bool full = (p.tokens % S::kBlockTokens == 0) && (p.rows % S::kBlockRows == 0);
        if constexpr (S::kBlockRows == 128 && S::kBlockTokens == 128) {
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
    const int k_tiles    = p.k / S::kBlockK;
    int effective_splits = 1;
    if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::Uniform &&
        sched.uniform_splits > 1) {
        effective_splits = std::min<int>(sched.uniform_splits, k_tiles);
    }

    if constexpr (!Rows::kPaired) {
        // SplitMode == 1: Uniform Split-K (supports both TmaScales and CpAsync/DirectLdg).
        if (effective_splits >= 2) {
            const auto launch_sk = [&]<bool TmaScales, bool Full>(std::bool_constant<TmaScales>,
                                                                  std::bool_constant<Full>) {
                constexpr auto kernel = mxfp8_a8_tma_kernel<S, Full, TmaScales, 1, NullSplitKTag,
                                                            NullSplitKTag, Rows>;
                constexpr int bytes   = Mxfp8TmaStorage<S, TmaScales>::kSharedBytes;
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
            const auto dispatch_sk_full = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
                if (p.tokens % S::kBlockTokens == 0 && p.rows % S::kBlockRows == 0)
                    launch_sk(ts, std::true_type{});
                else
                    launch_sk(ts, std::false_type{});
            };
            if constexpr (S::kTmaScales) {
                if (want_tma_scales)
                    dispatch_sk_full(std::true_type{});
                else
                    dispatch_sk_full(std::false_type{});
            } else {
                dispatch_sk_full(std::false_type{});
            }
            if (probing) [[unlikely]] { return; }
            RuntimeTileSchedule eff_sched = sched;
            eff_sched.split_k_mode        = common::SplitKMode::Uniform;
            eff_sched.uniform_splits      = effective_splits;
            launch_mxfp8_split_k_reduce<S::kBlockRows, S::kBlockTokens>(
                eff_sched, split_partials, p.rows, p.tokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        // SplitMode == 2: TailWave Split-K (supports TmaScales, SingleSegTileBind, 128x128 vec).
        if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::TailWave &&
            sched.tail_tiles > 0 && sched.grid_ctas > 0 &&
            sched.tiles_m == common::div_up(p.rows, S::kBlockRows) &&
            sched.tiles_n == common::div_up(p.tokens, S::kBlockTokens)) {
            auto dispatch_tw = [&]<bool AllowFull>(auto active_ep, std::bool_constant<AllowFull>) {
                using ActiveEp = decltype(active_ep);
                const auto launch_tw = [&]<bool TmaScales, bool Full>(std::bool_constant<TmaScales>,
                                                                      std::bool_constant<Full>) {
                    constexpr auto kernel =
                        mxfp8_a8_tma_kernel<S, Full, TmaScales, 2, Output, ActiveEp, Rows>;
                    constexpr int bytes = mxfp8_tma_scratch_bytes<S, ActiveEp, TmaScales> +
                                          Mxfp8TmaStorage<S, TmaScales>::kBarrierBytes;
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
                const auto sel_tw = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
                    if constexpr (AllowFull) {
                        if (is_full_aligned())
                            launch_tw(ts, std::true_type{});
                        else
                            launch_tw(ts, std::false_type{});
                    } else {
                        launch_tw(ts, std::false_type{});
                    }
                };
                if constexpr (S::kTmaScales) {
                    if (want_tma_scales)
                        sel_tw(std::true_type{});
                    else
                        sel_tw(std::false_type{});
                } else {
                    sel_tw(std::false_type{});
                }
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
                mxfp8_a8_tma_kernel<S, Full, TmaScales, 0, Output, ActiveEp, Rows>;
            constexpr int bytes = mxfp8_tma_scratch_bytes<S, ActiveEp, TmaScales> +
                                  Mxfp8TmaStorage<S, TmaScales>::kBarrierBytes;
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
        const auto selected = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
            if constexpr (AllowFull) {
                if (is_full_aligned())
                    launch(ts, std::true_type{});
                else
                    launch(ts, std::false_type{});
            } else {
                launch(ts, std::false_type{});
            }
        };
        if constexpr (S::kTmaScales) {
            if (want_tma_scales) {
                selected(std::true_type{});
                return;
            }
        }
        selected(std::false_type{});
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
