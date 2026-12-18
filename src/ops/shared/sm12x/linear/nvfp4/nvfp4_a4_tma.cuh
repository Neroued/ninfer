#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "pdl.cuh"
#pragma once

#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"

#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_operands.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_schedule.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::sm12x::nvfp4 {

struct alignas(128) Nvfp4A4TmaDescriptors {
    CUtensorMap a_codes;
    CUtensorMap b_codes;
    CUtensorMap a_scales;
    CUtensorMap b_scales;
};

inline void nvfp4_check_driver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name != nullptr ? name : "CUDA error"));
}

inline CUtensorMap
nvfp4_make_tma_2d(void* address, CUtensorMapDataType data_type, std::uint64_t columns,
                  std::uint64_t rows, std::uint64_t row_stride_bytes, std::uint32_t box_columns,
                  std::uint32_t box_rows, CUtensorMapSwizzle swizzle, const char* operation,
                  CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    CUtensorMap map{};
    const std::uint64_t global_dim[]     = {columns, rows};
    const std::uint64_t global_stride[]  = {row_stride_bytes};
    const std::uint32_t box_dim[]        = {box_columns, box_rows};
    const std::uint32_t element_stride[] = {1, 1};
    nvfp4_check_driver(cuTensorMapEncodeTiled(&map, data_type, 2, address, global_dim,
                                              global_stride, box_dim, element_stride,
                                              CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promotion,
                                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
                       operation);
    return map;
}

template <class Schedule, class Rows>
Nvfp4A4TmaDescriptors make_nvfp4_a4_tma_descriptors(const Nvfp4A4Operands& p) {
    if (p.k <= 0 || (p.k % 256) != 0) {
        throw std::invalid_argument("NVFP4 TMA requires K % 256 == 0");
    }
    constexpr int tile      = Schedule::kBlockTokens;
    constexpr int code_rows = Rows::kPaired ? Schedule::kBlockRows / 2 : Schedule::kBlockRows;
    Nvfp4A4TmaDescriptors d{};
    d.a_codes = nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.x), CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                  static_cast<std::uint64_t>(p.k / 2),
                                  static_cast<std::uint64_t>(p.tokens),
                                  static_cast<std::uint64_t>(p.k / 2), 64, tile,
                                  CU_TENSOR_MAP_SWIZZLE_64B, "encode activation codes TMA");
    d.b_codes = nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                  static_cast<std::uint64_t>(p.k / 2),
                                  static_cast<std::uint64_t>(p.rows),
                                  static_cast<std::uint64_t>(p.k / 2), 64, code_rows,
                                  CU_TENSOR_MAP_SWIZZLE_64B, "encode weight codes TMA",
                                  Schedule::kWeightCodePromotion);
    if constexpr (Schedule::kScaleLayout == Nvfp4ScaleLayout::RowMajor) {
        // RowMajor activation scales: [tokens, K/16] uint8; each K256 tile is 16 bytes per token.
        d.a_scales = nvfp4_make_tma_2d(
            const_cast<std::uint8_t*>(p.x_scales), CU_TENSOR_MAP_DATA_TYPE_UINT8,
            static_cast<std::uint64_t>(p.k / 16), static_cast<std::uint64_t>(p.tokens),
            static_cast<std::uint64_t>(p.k / 16), 16, tile, CU_TENSOR_MAP_SWIZZLE_NONE,
            "encode row-major activation scales TMA");
    } else {
        // Tiled128 / Tiled256 activation scales: contiguous 128B rows, each K256 x BT slab is
        // BT * 16 bytes = (BT / 8) rows of 128B. Supports BT | kLayoutTokens (e.g. T128 on Tiled256).
        constexpr int kLayoutTokens = kNvfp4ScaleTileTokens<Schedule::kScaleLayout>;
        const std::uint64_t padded  = static_cast<std::uint64_t>(
            nvfp4_a4_padded_tokens(p.tokens, Schedule::kScaleLayout));
        const std::uint64_t rows_128b =
            (padded / static_cast<std::uint64_t>(kLayoutTokens)) *
            static_cast<std::uint64_t>(p.k / 256) *
            static_cast<std::uint64_t>(kLayoutTokens / 8);
        d.a_scales = nvfp4_make_tma_2d(
            const_cast<std::uint8_t*>(p.x_scales), CU_TENSOR_MAP_DATA_TYPE_UINT8, 128, rows_128b,
            128, 128, static_cast<std::uint32_t>(tile / 8), CU_TENSOR_MAP_SWIZZLE_NONE,
            "encode tiled activation scales TMA");
    }
    // Weight scales: each (m_tile_128, k128_stage) = 1024 contiguous bytes = 8 rows of 128B.
    const std::uint64_t b_scale_rows_128b =
        static_cast<std::uint64_t>(p.rows / 128) * static_cast<std::uint64_t>(p.k / 64) * 4ULL;
    d.b_scales = nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.scales),
                                   CU_TENSOR_MAP_DATA_TYPE_UINT8, 128, b_scale_rows_128b, 128, 128,
                                   8, CU_TENSOR_MAP_SWIZZLE_NONE, "encode weight scales TMA");
    return d;
}

template <class Schedule, class Rows>
struct Nvfp4A4TmaTensorStorage {
    static constexpr int kBScaleBytes =
        Rows::kPaired ? 1024 : Schedule::kBScaleBytesPerBranchStage;
    alignas(128)
        std::uint8_t a_codes[Schedule::kStages][Schedule::kBlockTokens * Schedule::kCodeRowBytes];
    alignas(128)
        std::uint8_t b_codes[Schedule::kStages][Schedule::kBlockRows * Schedule::kCodeRowBytes];
    alignas(16) std::uint32_t
        a_scale4[Schedule::kScaleSlots][Schedule::kBlockTokens * Schedule::kScaleWordsPerRow];
    alignas(16) std::uint8_t b_scales[Schedule::kStages][Rows::kPaired ? 2 : 1][kBScaleBytes];
};

template <class Schedule, class Rows, class Epilogue>
union alignas(128) Nvfp4A4TmaScratch {
    Nvfp4A4TmaTensorStorage<Schedule, Rows> tensors;
    static constexpr int kEpilogueBytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
            return Epilogue::template kSharedBytes<Schedule>;
        else
            return 1;
    }();
    unsigned char epilogue_scratch[kEpilogueBytes];
    __nv_bfloat16 output[Schedule::kBlockTokens * (Schedule::kBlockRows + 8)];
};

template <class Schedule, class Rows, class Epilogue>
struct Nvfp4A4TmaSharedStorage {
    Nvfp4A4TmaScratch<Schedule, Rows, Epilogue> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
    int meta_row_begin;
    int meta_token_begin;
    int meta_k_begin;
    int meta_k_tiles;
    int meta_partial_slot;
    int meta_flags; // bit 0: valid, bit 1: is_split_partial
};

template <class Schedule, class Rows, bool JoinPdl, class Shared>
__device__ __forceinline__ void
nvfp4_a4_tma_produce(const Nvfp4A4TmaDescriptors& descriptors, Shared& shared, int row_begin,
                     int token_begin, int output_rows, int K, int k_tile_begin, int kKTiles) {
    if constexpr (Schedule::kUseRegRealloc) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
    }
    if (threadIdx.x != 0) { return; }

    constexpr int branches     = Rows::kPaired ? 2 : 1;
    constexpr int loaded_rows  = Schedule::kBlockRows / branches;
    constexpr int kRowTiles128 = Rows::kPaired ? 1 : Schedule::kRowTiles128;
    constexpr std::uint32_t kScaleBytes =
        Schedule::kBlockTokens * Schedule::kScaleWordsPerRow * 4U;
    constexpr std::uint32_t kBScaleBytes =
        static_cast<std::uint32_t>(branches * kRowTiles128 * 1024);
    constexpr std::uint32_t kTransactionBytes =
        Schedule::kBlockTokens * Schedule::kCodeRowBytes +
        Schedule::kBlockRows * Schedule::kCodeRowBytes + kScaleBytes + kBScaleBytes;

    int stage                 = 0;
    std::uint32_t empty_phase = 1U;
    int scale_slot            = 0;
    const int k64_total       = K >> 6;
    const int k256_total      = K >> 8;

#pragma unroll 1
    for (int local_kt = 0; local_kt < kKTiles; ++local_kt) {
        const int k_tile = k_tile_begin + local_kt;
        common::cta_mbarrier_wait(&shared.empty[stage], empty_phase);
        const bool load_scales = (local_kt & 1) == 0;
        common::cta_mbarrier_arrive_expect_tx(
            &shared.full[stage],
            load_scales ? kTransactionBytes : kTransactionBytes - kScaleBytes);

        auto& tensors = shared.scratch.tensors;
        // Issue static weight TMA loads FIRST so Stage-0 weight fetch overlaps with
        // upstream quantize kernel before pdl::wait_for_dependencies().
#pragma unroll
        for (int branch = 0; branch < branches; ++branch) {
            const int branch_row0 =
                Rows::kPaired ? (row_begin + branch * (output_rows >> 1)) : row_begin;
            common::tma_load_2d(
                tensors.b_codes[stage] + branch * loaded_rows * Schedule::kCodeRowBytes,
                &descriptors.b_codes, k_tile * Schedule::kCodeRowBytes, branch_row0,
                &shared.full[stage]);
            const int base_m_tile = branch_row0 >> 7;
#pragma unroll
            for (int rt = 0; rt < kRowTiles128; ++rt) {
                const int scale_row_128b =
                    ((base_m_tile + rt) * k64_total + k_tile * Schedule::kK64PerStage) * 4;
                common::tma_load_2d(tensors.b_scales[stage][branch] + rt * 1024,
                                    &descriptors.b_scales, 0, scale_row_128b, &shared.full[stage]);
            }
        }
        if constexpr (JoinPdl) {
            if (local_kt == 0) { pdl::wait_for_dependencies(); }
        }
        common::tma_load_2d(tensors.a_codes[stage], &descriptors.a_codes,
                            k_tile * Schedule::kCodeRowBytes, token_begin, &shared.full[stage]);
        if (load_scales) {
            if constexpr (Schedule::kScaleLayout == Nvfp4ScaleLayout::RowMajor) {
                common::tma_load_2d(tensors.a_scale4[scale_slot], &descriptors.a_scales,
                                    (k_tile >> 1) * 16, token_begin, &shared.full[stage]);
            } else {
                constexpr int kLayoutTokens   = kNvfp4ScaleTileTokens<Schedule::kScaleLayout>;
                constexpr int kRows128PerTile = kLayoutTokens / 8;
                const int layout_tile =
                    (token_begin / kLayoutTokens) * k256_total + (k_tile >> 1);
                const int sub_row = (token_begin & (kLayoutTokens - 1)) >> 3;
                common::tma_load_2d(tensors.a_scale4[scale_slot], &descriptors.a_scales, 0,
                                    layout_tile * kRows128PerTile + sub_row, &shared.full[stage]);
            }
        }
        if (++stage == Schedule::kStages) {
            stage = 0;
            empty_phase ^= 1U;
        }
        if ((local_kt & 1) != 0) {
            if (++scale_slot == Schedule::kScaleSlots) { scale_slot = 0; }
        }
    }
}

template <class Schedule, class Rows, class Shared>
__device__ __forceinline__ void
nvfp4_a4_tma_consume(Shared& shared,
                     float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                     int row_begin, int output_rows, int kKTiles, int warp_m, int warp_n,
                     int lane) {
    constexpr int branches    = Rows::kPaired ? 2 : 1;
    constexpr int loaded_rows = Schedule::kBlockRows / branches;
    constexpr int per_branch  = Schedule::kMmaRows / branches;

    auto& tensors           = shared.scratch.tensors;
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row       = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row       = lane >> 2;

    const auto load_k64 = [&](int stage, int scale_slot, int k_tile_parity, int local_k64,
                              unsigned (&a_frag)[Schedule::kMmaTokens][4],
                              unsigned (&b_frag)[Schedule::kMmaRows][2],
                              unsigned (&a_sc)[Schedule::kMmaTokens],
                              unsigned (&b_sc)[Schedule::kMmaRows]) {
#pragma unroll
        for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
            const int row          = warp_m * Schedule::kWarpTokens + mma_m * 16 + a_row_offset;
            const int logical_byte = local_k64 * 32 + a_column_byte;
            const int physical_byte =
                ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
            const auto* address =
                tensors.a_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
            common::ldmatrix_x4(a_frag[mma_m][0], a_frag[mma_m][1], a_frag[mma_m][2],
                                a_frag[mma_m][3], common::smem_addr(address));
            const int scale_row = warp_m * Schedule::kWarpTokens + mma_m * 16 + sfa_row;
            a_sc[mma_m] =
                tensors.a_scale4[scale_slot][scale_row * Schedule::kScaleWordsPerRow +
                                             k_tile_parity * Schedule::kK64PerStage + local_k64];
        }
#pragma unroll
        for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
            const int branch       = mma_n / per_branch;
            const int fragment     = mma_n % per_branch;
            const int pair_row     = warp_n * (Schedule::kWarpRows / branches) + fragment * 8;
            const int row          = branch * loaded_rows + pair_row + b_row_offset;
            const int logical_byte = local_k64 * 32 + b_column_byte;
            const int physical_byte =
                ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
            const auto* address =
                tensors.b_codes[stage] + row * Schedule::kCodeRowBytes + physical_byte;
            common::ldmatrix_x2(b_frag[mma_n][0], b_frag[mma_n][1], common::smem_addr(address));
            const int branch_row0_mod128 =
                Rows::kPaired
                    ? ((row_begin + branch * (output_rows >> 1)) & 127)
                    : (Schedule::kBlockRows >= 128 ? 0 : (row_begin & 127));
            const int full_scale_row = branch_row0_mod128 + pair_row + sfb_row;
            const int rt =
                (!Rows::kPaired && Schedule::kRowTiles128 > 1) ? (full_scale_row >> 7) : 0;
            const int scale_row = full_scale_row & 127;
            b_sc[mma_n]         = common::load_vec<unsigned>(
                tensors.b_scales[stage][branch] + rt * 1024 +
                (local_k64 * 32 + (scale_row & 31)) * 16 + (scale_row >> 5) * 4);
        }
    };

    const auto run_mma = [&](const unsigned (&a_frag)[Schedule::kMmaTokens][4],
                             const unsigned (&b_frag)[Schedule::kMmaRows][2],
                             const unsigned (&a_sc)[Schedule::kMmaTokens],
                             const unsigned (&b_sc)[Schedule::kMmaRows]) {
#pragma unroll
        for (int mma_m = 0; mma_m < Schedule::kMmaTokens; ++mma_m) {
#pragma unroll
            for (int mma_n = 0; mma_n < Schedule::kMmaRows; ++mma_n) {
                common::mma_nvfp4_e4m3(
                    accumulators[mma_m][mma_n][0], accumulators[mma_m][mma_n][1],
                    accumulators[mma_m][mma_n][2], accumulators[mma_m][mma_n][3],
                    a_frag[mma_m][0], a_frag[mma_m][1], a_frag[mma_m][2], a_frag[mma_m][3],
                    b_frag[mma_n][0], b_frag[mma_n][1], a_sc[mma_m], b_sc[mma_n]);
            }
        }
    };

    int stage                = 0;
    std::uint32_t full_phase = 0U;
    int scale_slot           = 0;

#pragma unroll 1
    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);
        const int parity = k_tile & 1;

        if constexpr (Schedule::kPipelineK64) {
            unsigned a_frag[2][Schedule::kMmaTokens][4];
            unsigned b_frag[2][Schedule::kMmaRows][2];
            unsigned a_sc[2][Schedule::kMmaTokens];
            unsigned b_sc[2][Schedule::kMmaRows];

            // Pipeline k64=0 and k64=1 SMEM fragment loads, run k64=0 MMAs while k64=1 loads
            // complete in the background, then release empty[stage] BEFORE k64=1 MMAs so the
            // TMA producer overlaps stage refill with the entire second half of the stage.
            load_k64(stage, scale_slot, parity, 0, a_frag[0], b_frag[0], a_sc[0], b_sc[0]);
            load_k64(stage, scale_slot, parity, 1, a_frag[1], b_frag[1], a_sc[1], b_sc[1]);
            run_mma(a_frag[0], b_frag[0], a_sc[0], b_sc[0]);

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(&shared.empty[stage]); }

            run_mma(a_frag[1], b_frag[1], a_sc[1], b_sc[1]);
        } else {
#pragma unroll
            for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
                unsigned a_frag[Schedule::kMmaTokens][4];
                unsigned b_frag[Schedule::kMmaRows][2];
                unsigned a_sc[Schedule::kMmaTokens];
                unsigned b_sc[Schedule::kMmaRows];
                load_k64(stage, scale_slot, parity, local_k64, a_frag, b_frag, a_sc, b_sc);
                run_mma(a_frag, b_frag, a_sc, b_sc);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(&shared.empty[stage]); }
        }

        if (++stage == Schedule::kStages) {
            stage = 0;
            full_phase ^= 1U;
        }
        if (parity != 0) {
            if (++scale_slot == Schedule::kScaleSlots) { scale_slot = 0; }
        }
    }
}

// ============================================================================
// 1. Unified Scheduled Linear TMA Kernel (None / TailWave Split-K + SingleSeg)
// ============================================================================
template <class Schedule, class OutputPolicy, class Epilogue, bool TailSplit, bool JoinPdl>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_a4_tma_scheduled_kernel(
    const __grid_constant__ Nvfp4A4TmaDescriptors descriptors, float alpha,
    const __grid_constant__ Epilogue epilogue, const __grid_constant__ OutputPolicy output,
    const __grid_constant__ RuntimeTileSchedule sched, float* __restrict__ partials,
    int token_count, int output_rows, int input_rows) {
    const int K = Schedule::kStaticK ? Schedule::kStaticK : input_rows;

    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared =
        *reinterpret_cast<Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, Epilogue>*>(
            shared_bytes);

    if (threadIdx.x == 0) {
        const TileWork tw0       = decode_tile_work(sched, static_cast<int>(blockIdx.x));
        shared.meta_row_begin    = tw0.tile_m * Schedule::kBlockRows;
        shared.meta_token_begin  = tw0.tile_n * Schedule::kBlockTokens;
        shared.meta_k_begin      = tw0.k_tile_begin * 2;
        shared.meta_k_tiles      = (tw0.k_tile_end - tw0.k_tile_begin) * 2;
        shared.meta_partial_slot = tw0.partial_slot;
        shared.meta_flags        = (tw0.valid ? 1 : 0) | (tw0.is_split_partial ? 2 : 0);
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if ((shared.meta_flags & 1) == 0) { return; }

    if (threadIdx.x < Schedule::kProducerThreads) {
        nvfp4_a4_tma_produce<Schedule, Nvfp4IdentityRows, JoinPdl>(
            descriptors, shared, shared.meta_row_begin, shared.meta_token_begin, output_rows, K,
            shared.meta_k_begin, shared.meta_k_tiles);
        return;
    }

    if constexpr (Schedule::kUseRegRealloc) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsRows;
    const int warp_n          = warp - warp_m * Schedule::kWarpsRows;

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    nvfp4_a4_tma_consume<Schedule, Nvfp4IdentityRows>(
        shared, accumulators, Schedule::kBlockRows >= 128 ? 0 : shared.meta_row_begin, output_rows,
        shared.meta_k_tiles, warp_m, warp_n, lane);

    if (consumer_thread == 0) { pdl::trigger_dependents(); }

    const int row_begin   = shared.meta_row_begin;
    const int token_begin = shared.meta_token_begin;

    if constexpr (TailSplit) {
        if ((shared.meta_flags & 2) != 0) {
            constexpr int BT = Schedule::kBlockTokens;
            constexpr int BR = Schedule::kBlockRows;
            float* tile_base =
                partials + static_cast<std::size_t>(shared.meta_partial_slot) * BT * BR;
            const int ar     = lane >> 2;
            const int ac     = 2 * (lane & 3);
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                const int lt0 = warp_m * Schedule::kWarpTokens + mt * 16 + ar;
                const int lt1 = lt0 + 8;
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    const int lr = warp_n * Schedule::kWarpRows + mr * 8 + ac;
                    if (token_begin + lt0 < token_count) {
                        common::store_vec(tile_base + lt0 * BR + lr,
                                          make_float2(accumulators[mt][mr][0] * alpha,
                                                      accumulators[mt][mr][1] * alpha));
                    }
                    if (token_begin + lt1 < token_count) {
                        common::store_vec(tile_base + lt1 * BR + lr,
                                          make_float2(accumulators[mt][mr][2] * alpha,
                                                      accumulators[mt][mr][3] * alpha));
                    }
                }
            }
            return;
        }
    }

    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
    constexpr int stride = Schedule::kBlockRows + 8;
    auto* tile           = shared.scratch.output;
    const int ar         = lane >> 2;
    const int ac         = 2 * (lane & 3);
#pragma unroll
    for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
        const int t0 = warp_m * Schedule::kWarpTokens + mt * 16 + ar;
        const int t1 = t0 + 8;
#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
            const int row = warp_n * Schedule::kWarpRows + mr * 8 + ac;
            float a = accumulators[mt][mr][0] * alpha, b = accumulators[mt][mr][1] * alpha;
            float c = accumulators[mt][mr][2] * alpha, d = accumulators[mt][mr][3] * alpha;
            if (token_begin + t0 < token_count) {
                a = epilogue.apply(row_begin + row, token_begin + t0, a);
                b = epilogue.apply(row_begin + row + 1, token_begin + t0, b);
            }
            if (token_begin + t1 < token_count) {
                c = epilogue.apply(row_begin + row, token_begin + t1, c);
                d = epilogue.apply(row_begin + row + 1, token_begin + t1, d);
            }
            *reinterpret_cast<__nv_bfloat162*>(tile + t0 * stride + row) =
                __floats2bfloat162_rn(a, b);
            *reinterpret_cast<__nv_bfloat162*>(tile + t1 * stride + row) =
                __floats2bfloat162_rn(c, d);
        }
    }
    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    if constexpr (std::is_same_v<OutputPolicy, SingleSegBf16Output>) {
        const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, row_begin);
        for (int item = consumer_thread; item < Schedule::kBlockTokens * (Schedule::kBlockRows / 8);
             item += Schedule::kConsumerThreads) {
            const int t = item / (Schedule::kBlockRows / 8);
            const int r = (item % (Schedule::kBlockRows / 8)) * 8;
            if (token_begin + t < token_count) {
                bound.store_vector(r, token_begin + t,
                                   common::load_vec<uint4>(tile + t * stride + r));
            }
        }
    } else {
        for (int item = consumer_thread; item < Schedule::kBlockTokens * (Schedule::kBlockRows / 8);
             item += Schedule::kConsumerThreads) {
            const int t = item / (Schedule::kBlockRows / 8);
            const int r = (item % (Schedule::kBlockRows / 8)) * 8;
            if (token_begin + t < token_count) {
                linear_store_bf16_vector(output, row_begin + r, token_begin + t,
                                         common::load_vec<uint4>(tile + t * stride + r));
            }
        }
    }
}

// ============================================================================
// 2. Unified Uniform Split-K Linear TMA Kernel (epilogue-agnostic -> 2 symbols)
// ============================================================================
template <class Schedule, bool JoinPdl>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a4_tma_uniform_splitk_kernel(const __grid_constant__ Nvfp4A4TmaDescriptors descriptors,
                                   float alpha,
                                   const __grid_constant__ RuntimeTileSchedule sched,
                                   float* __restrict__ partials, int token_count, int output_rows,
                                   int input_rows) {
    const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tw.valid) { return; }

    const int K            = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    const int row_begin    = tw.tile_m * Schedule::kBlockRows;
    const int token_begin  = tw.tile_n * Schedule::kBlockTokens;
    const int k_tile_begin = tw.k_tile_begin * 2;
    const int kKTiles      = (tw.k_tile_end - tw.k_tile_begin) * 2;

    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<
        Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, IdentityEpilogue>*>(shared_bytes);

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < Schedule::kProducerThreads) {
        nvfp4_a4_tma_produce<Schedule, Nvfp4IdentityRows, JoinPdl>(
            descriptors, shared, row_begin, token_begin, output_rows, K, k_tile_begin, kKTiles);
        return;
    }

    if constexpr (Schedule::kUseRegRealloc) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsRows;
    const int warp_n          = warp - warp_m * Schedule::kWarpsRows;

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    nvfp4_a4_tma_consume<Schedule, Nvfp4IdentityRows>(
        shared, accumulators, row_begin, output_rows, kKTiles, warp_m, warp_n, lane);

    if (consumer_thread == 0) { pdl::trigger_dependents(); }

    const std::size_t plane = static_cast<std::size_t>(tw.partial_slot) *
                              static_cast<std::size_t>(output_rows) *
                              static_cast<std::size_t>(token_count);
    const int ar = lane >> 2;
    const int ac = 2 * (lane & 3);
#pragma unroll
    for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
        const int t0 = token_begin + warp_m * Schedule::kWarpTokens + mt * 16 + ar;
        const int t1 = t0 + 8;
#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
            const int row = row_begin + warp_n * Schedule::kWarpRows + mr * 8 + ac;
            if (t0 < token_count) {
                common::store_vec(
                    partials + plane + static_cast<std::size_t>(t0) * output_rows + row,
                    make_float2(accumulators[mt][mr][0] * alpha, accumulators[mt][mr][1] * alpha));
            }
            if (t1 < token_count) {
                common::store_vec(
                    partials + plane + static_cast<std::size_t>(t1) * output_rows + row,
                    make_float2(accumulators[mt][mr][2] * alpha, accumulators[mt][mr][3] * alpha));
            }
        }
    }
}

// ============================================================================
// 3. Paired SwiGLU TMA Kernel (supports ContiguousBf16Output & PacketOutputs)
// ============================================================================
template <class Schedule, class Epilogue, class OutputPolicy, class Rows, bool JoinPdl = false>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_a4_tma_paired_kernel(
    const __grid_constant__ Nvfp4A4TmaDescriptors descriptors, float alpha,
    const __grid_constant__ Epilogue epilogue, const __grid_constant__ OutputPolicy output,
    const __grid_constant__ RuntimeTileSchedule sched, int token_count, int output_rows,
    int input_rows) {
    static_assert(Rows::kPaired, "nvfp4_a4_tma_paired_kernel requires paired Rows policy");
    const int K                = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    constexpr int loaded_rows  = Schedule::kBlockRows / 2;
    const int kKTiles          = K / Schedule::kBlockK;

    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared =
        *reinterpret_cast<Nvfp4A4TmaSharedStorage<Schedule, Rows, Epilogue>*>(shared_bytes);

    if (threadIdx.x == 0) {
        const TileWork tw0      = decode_tile_work(sched, static_cast<int>(blockIdx.x));
        shared.meta_row_begin   = tw0.tile_m * loaded_rows;
        shared.meta_token_begin = tw0.tile_n * Schedule::kBlockTokens;
        shared.meta_flags       = tw0.valid ? 1 : 0;
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if ((shared.meta_flags & 1) == 0) { return; }

    if (threadIdx.x < Schedule::kProducerThreads) {
        nvfp4_a4_tma_produce<Schedule, Rows, JoinPdl>(
            descriptors, shared, shared.meta_row_begin, shared.meta_token_begin, output_rows, K, 0,
            kKTiles);
        return;
    }

    if constexpr (Schedule::kUseRegRealloc) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsRows;
    const int warp_n          = warp - warp_m * Schedule::kWarpsRows;

    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    nvfp4_a4_tma_consume<Schedule, Rows>(
        shared, accumulators, shared.meta_row_begin, output_rows, kKTiles, warp_m, warp_n, lane);

    const int row_begin   = shared.meta_row_begin;
    const int token_begin = shared.meta_token_begin;

#pragma unroll
    for (int mt = 0; mt < Schedule::kMmaTokens; ++mt)
#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr)
#pragma unroll
            for (int v = 0; v < 4; ++v) accumulators[mt][mr][v] *= alpha;
    epilogue.template finish_tile<Schedule, false>(
        output, shared_bytes, accumulators, row_begin, token_begin, output_rows, token_count);
    if (consumer_thread == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Split-K Reduction Launcher (Contiguous + SingleSegSplit, Uniform + TailWave)
// ============================================================================
template <int BM, int BN, class Output, class Epilogue>
inline void launch_nvfp4_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                        std::int32_t m, std::int32_t n, Output output,
                                        Epilogue epilogue, cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(m / BM), static_cast<unsigned>(n)),
                dim3(static_cast<unsigned>(std::max(32, BM / 8))), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, uniform_split_k_reduce_single_seg<BM, Epilogue>, partials, output.plan, m, n,
                sched.uniform_splits, epilogue));
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            const int tile_vecs = (BM >> 3) * BN;
            const int chunks    = (tile_vecs + 127) / 128;
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(sched.tail_tiles), static_cast<unsigned>(chunks)),
                dim3(128), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

template <class Schedule, class Output, class Epilogue>
inline void launch_nvfp4_a4_tma_scheduled(const Nvfp4A4Operands& p,
                                          const RuntimeTileSchedule& sched, Output output,
                                          Epilogue epilogue, int dev, cudaStream_t stream,
                                          float* partials = nullptr, std::size_t partial_bytes = 0,
                                          bool join_pdl = false) {
    constexpr int smem_direct =
        static_cast<int>(sizeof(Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, Epilogue>));
    constexpr int smem_uniform = static_cast<int>(
        sizeof(Nvfp4A4TmaSharedStorage<Schedule, Nvfp4IdentityRows, IdentityEpilogue>));
    static_assert(smem_direct <= 99 * 1024 && smem_uniform <= 99 * 1024);

    if (sm12x::occ_probe_active()) [[unlikely]] {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            (void)sm12x::maybe_capture_occ(nvfp4_a4_tma_uniform_splitk_kernel<Schedule, false>,
                                           Schedule::kThreads, smem_uniform);
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            (void)sm12x::maybe_capture_occ(
                nvfp4_a4_tma_scheduled_kernel<Schedule, Output, Epilogue, true, false>,
                Schedule::kThreads, smem_direct);
        } else {
            (void)sm12x::maybe_capture_occ(
                nvfp4_a4_tma_scheduled_kernel<Schedule, Output, Epilogue, false, false>,
                Schedule::kThreads, smem_direct);
        }
        return;
    }

    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % 256) != 0 ||
        p.scale_layout != Schedule::kScaleLayout) {
        throw std::invalid_argument(
            "NVFP4 TMA operands do not match row/K tiles or activation-scale layout");
    }
    const auto aligned = [](const void* v) {
        return reinterpret_cast<std::uintptr_t>(v) % 16 == 0;
    };
    if (!aligned(p.x) || !aligned(p.codes) || !aligned(p.scales) || !aligned(p.x_scales)) {
        throw std::invalid_argument("NVFP4 TMA operands require 16-byte alignment");
    }

    const auto descriptors = make_nvfp4_a4_tma_descriptors<Schedule, Nvfp4IdentityRows>(p);

    if (sched.split_k_mode == common::SplitKMode::Uniform) {
        const std::size_t needed =
            split_k_partial_bytes(sched, p.rows, p.tokens, Schedule::kBlockRows, Schedule::kBlockTokens);
        if (!partials || partial_bytes < needed) {
            throw std::invalid_argument("NVFP4 A4 TMA Uniform Split-K requires partials workspace");
        }
        auto run_u = [&]<bool Pdl>() {
            constexpr auto kernel = nvfp4_a4_tma_uniform_splitk_kernel<Schedule, Pdl>;
            (void)common::prepare_shared<smem_uniform, kernel, true>(dev);
            const dim3 grid(static_cast<unsigned>(sched.grid_ctas));
            if constexpr (Pdl) {
                const pdl::LaunchConfig lcfg{grid, dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(smem_uniform), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, descriptors, p.alpha, sched,
                                                 partials, p.tokens, p.rows, p.k));
            } else {
                kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(smem_uniform), stream>>>(
                    descriptors, p.alpha, sched, partials, p.tokens, p.rows, p.k);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (join_pdl) run_u.template operator()<true>();
        else run_u.template operator()<false>();
        launch_nvfp4_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
            sched, partials, p.rows, p.tokens, output, epilogue, stream);
        return;
    }

    const bool is_tail = (sched.split_k_mode == common::SplitKMode::TailWave);
    if (is_tail) {
        const std::size_t needed =
            split_k_partial_bytes(sched, p.rows, p.tokens, Schedule::kBlockRows, Schedule::kBlockTokens);
        if (!partials || partial_bytes < needed) {
            throw std::invalid_argument("NVFP4 A4 TMA TailWave Split-K requires partials workspace");
        }
    }
    auto run_s = [&]<bool Tail, bool Pdl>() {
        constexpr auto kernel =
            nvfp4_a4_tma_scheduled_kernel<Schedule, Output, Epilogue, Tail, Pdl>;
        (void)common::prepare_shared<smem_direct, kernel, true>(dev);
        const dim3 grid(static_cast<unsigned>(sched.grid_ctas));
        if constexpr (Pdl) {
            const pdl::LaunchConfig lcfg{grid, dim3(Schedule::kThreads),
                                         static_cast<std::size_t>(smem_direct), stream};
            CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, descriptors, p.alpha, epilogue, output,
                                             sched, partials, p.tokens, p.rows, p.k));
        } else {
            kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(smem_direct), stream>>>(
                descriptors, p.alpha, epilogue, output, sched, partials, p.tokens, p.rows, p.k);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    if (is_tail && join_pdl) run_s.template operator()<true, true>();
    else if (is_tail) run_s.template operator()<true, false>();
    else if (join_pdl) run_s.template operator()<false, true>();
    else run_s.template operator()<false, false>();

    if (is_tail) {
        launch_nvfp4_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
            sched, partials, p.rows, p.tokens, output, epilogue, stream);
    }
}

template <class Schedule, class Output, class Epilogue, class Rows>
inline void launch_nvfp4_a4_tma_paired(const Nvfp4A4Operands& p, Output output, Epilogue epilogue,
                                       int dev, cudaStream_t stream, common::RasterPlan raster,
                                       Rows = {}, bool join_pdl = false) {
    static_assert(Rows::kPaired && Rows::kWarpPaired,
                  "launch_nvfp4_a4_tma_paired requires warp-paired SwiGLU rows");
    constexpr int bytes =
        static_cast<int>(sizeof(Nvfp4A4TmaSharedStorage<Schedule, Rows, Epilogue>));
    static_assert(bytes <= 99 * 1024);
    if (sm12x::maybe_capture_occ(
            nvfp4_a4_tma_paired_kernel<Schedule, Epilogue, Output, Rows, false>, Schedule::kThreads,
            bytes)) {
        return;
    }
    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % 256) != 0 ||
        p.scale_layout != Schedule::kScaleLayout) {
        throw std::invalid_argument(
            "NVFP4 paired TMA operands do not match row/K tiles or activation-scale layout");
    }
    const auto aligned = [](const void* v) {
        return reinterpret_cast<std::uintptr_t>(v) % 16 == 0;
    };
    if (!aligned(p.x) || !aligned(p.codes) || !aligned(p.scales) || !aligned(p.x_scales)) {
        throw std::invalid_argument("NVFP4 paired TMA operands require 16-byte alignment");
    }
    const auto descriptors = make_nvfp4_a4_tma_descriptors<Schedule, Rows>(p);
    const auto sched       = make_runtime_schedule(p.rows, p.tokens, p.k, Schedule::kBlockRows,
                                                   Schedule::kBlockTokens, 256, raster, {});
    auto run               = [&]<bool Pdl>() {
        constexpr auto kernel = nvfp4_a4_tma_paired_kernel<Schedule, Epilogue, Output, Rows, Pdl>;
        (void)common::prepare_shared<bytes, kernel, true>(dev);
        const dim3 grid(static_cast<unsigned>(sched.grid_ctas));
        if constexpr (Pdl) {
            const pdl::LaunchConfig lcfg{grid, dim3(Schedule::kThreads),
                                         static_cast<std::size_t>(bytes), stream};
            CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, descriptors, p.alpha, epilogue, output,
                                             sched, p.tokens, p.rows, p.k));
        } else {
            kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), stream>>>(
                descriptors, p.alpha, epilogue, output, sched, p.tokens, p.rows, p.k);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    if (join_pdl) run.template operator()<true>();
    else run.template operator()<false>();
}

} // namespace ninfer::ops::sm12x::nvfp4
