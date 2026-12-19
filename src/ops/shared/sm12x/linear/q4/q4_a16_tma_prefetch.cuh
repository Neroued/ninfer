#include "cuda_bridge.h"
#pragma once

#include "common/numeric/math.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::q4 {

struct Q4SplitKNullTag {};

// Self-contained Q4_G64_FP16 TMA Prefetch MMA schedule with unified 1D
// RuntimeTileSchedule (dynamic Raster + Uniform & TailWave Split-K).
template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks = 1, int StaticK = 0,
          int CodeGroup = 2, int RasterRows = 16, int Lookahead = 4, int KPhaseStride = 1,
          int BlockK = 64, int InputStages = 2>
struct Q4A16TmaPrefetchSchedule {
    static constexpr int kBlockRows = Rows, kBlockTokens = Tokens, kBlockK = BlockK,
                         kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int kWarpGridRows = Rows / WarpRows, kWarpGridTokens = Tokens / WarpTokens;
    static constexpr int kWarps = kWarpGridRows * kWarpGridTokens, kThreads = kWarps * 32;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8,
                         kMmaKSteps      = BlockK / 16;
    static constexpr int kMinBlocksPerSm = MinBlocks, kStaticK = StaticK, kCodeGroup = CodeGroup,
                         kPhaseStride = KPhaseStride, kCodeStages = 2, kRasterRows = RasterRows,
                         kLookahead = Lookahead, kInputStages = InputStages;
    static constexpr int kSharedBytes =
        ((BlockK * (2 * Rows + 2 * InputStages * Tokens + Rows * CodeGroup) +
          8 * (InputStages + kCodeStages) + 1023) /
         1024) *
        1024;
    static_assert(Rows > 0 && Tokens > 0 && MinBlocks > 0 && Lookahead > 0 && RasterRows >= 0);
    static_assert(CodeGroup == 1 || CodeGroup == 2);
    static_assert(KPhaseStride >= 0);
    static_assert(Rows % WarpRows == 0 && Tokens % WarpTokens == 0 && WarpRows % 16 == 0 &&
                  WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(InputStages == 1 || InputStages == 2);
    static_assert(StaticK == 0 || (StaticK >= 256 && StaticK % (2 * BlockK * CodeGroup) == 0));
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class S>
struct Q4A16TmaPrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[S::kBlockRows * S::kBlockK];
    alignas(1024) __nv_bfloat16 activations[S::kInputStages][S::kBlockTokens * S::kBlockK];
    alignas(
        128) std::uint8_t codes[S::kCodeStages][S::kBlockRows * (S::kBlockK / 2) * S::kCodeGroup];
    alignas(8) std::uint64_t ready[S::kInputStages], codes_ready[S::kCodeStages];
};

template <int BlockK, int Rows>
__device__ __forceinline__ int q4_tma_shared_index(int row, int col) {
    if constexpr (BlockK == 64) { return row * 64 + common::swizzle_xor_64(row, col); }
    return ((col / 64) * Rows + row) * 64 + common::swizzle_xor_64(row, col % 64);
}

union alignas(16) Q4TmaBf16x8Bits {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

__device__ __forceinline__ uint4 q4_tma_decode_eight(unsigned packed, std::uint16_t scale_bits) {
    const float scale   = __half2float(__ushort_as_half(scale_bits));
    const float bias    = -32776.0f * scale;
    const unsigned even = (packed & 0x0f0f0f0fu) ^ 0x08080808u;
    const unsigned odd  = ((packed >> 4) & 0x0f0f0f0fu) ^ 0x08080808u;
    const auto value    = [&](unsigned word, unsigned selector) {
        return __fmaf_rn(__uint_as_float(__byte_perm(word, 0x47000000u, selector)), scale, bias);
    };
    Q4TmaBf16x8Bits decoded;
    decoded.pair[0] = __floats2bfloat162_rn(value(even, 0x7504), value(odd, 0x7504));
    decoded.pair[1] = __floats2bfloat162_rn(value(even, 0x7514), value(odd, 0x7514));
    decoded.pair[2] = __floats2bfloat162_rn(value(even, 0x7524), value(odd, 0x7524));
    decoded.pair[3] = __floats2bfloat162_rn(value(even, 0x7534), value(odd, 0x7534));
    return decoded.raw;
}

struct alignas(128) Q4A16TmaDescriptors {
    CUtensorMap x, codes;
};

inline CUtensorMap q4_a16_tensor_map(void* address, CUtensorMapDataType type, std::uint64_t columns,
                                     std::uint64_t rows, std::uint64_t stride,
                                     std::uint32_t tile_columns, std::uint32_t tile_rows,
                                     CUtensorMapSwizzle swizzle) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{columns, rows}, strides[]{stride};
    const std::uint32_t box[]{tile_columns, tile_rows}, step[]{1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, type, 2, address, dimensions, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("Q4 A16 TMA descriptor: ") +
                                 (name ? name : "CUDA driver error"));
    }
    return result;
}

template <class Cfg, bool Full, class Output, class Epilogue,
          common::SplitKMode SplitMode = common::SplitKMode::None, bool Paired = false>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q4_a16_tma_prefetch_kernel(
    const __grid_constant__ Q4LinearOperands operands,
    const __grid_constant__ Q4A16TmaDescriptors maps,
    const __grid_constant__ RuntimeTileSchedule sched, const __grid_constant__ Output output,
    const __grid_constant__ Epilogue epilogue, float* __restrict__ split_partials = nullptr) {
    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int kOutputRowsPerCta = Paired ? (BM / 2) : BM;
    constexpr int Group             = Cfg::kCodeGroup;
    constexpr int Stages            = Cfg::kCodeStages;
    constexpr int kGroupsPerChunk   = (Group == 1) ? 2 : 1;
    constexpr bool kFastG1None =
        (SplitMode == common::SplitKMode::None && Group == 1 && MT * NT < 12);

    const int cta_id      = static_cast<int>(blockIdx.x);
    int tile_m            = 0;
    int tile_n            = 0;
    int group_begin       = 0;
    int part_groups       = 0;
    int partial_slot      = -1;
    bool is_split_partial = false;
    if constexpr (kFastG1None) {
        if (cta_id >= sched.grid_ctas) { return; }
        decode_raster_coords(sched, cta_id, tile_m, tile_n);
        part_groups = sched.total_k_tiles * kGroupsPerChunk;
    } else {
        const TileWork tw = decode_tile_work(sched, cta_id);
        if (!tw.valid) { return; }
        tile_m           = tw.tile_m;
        tile_n           = tw.tile_n;
        group_begin      = tw.k_tile_begin * kGroupsPerChunk;
        part_groups      = (tw.k_tile_end - tw.k_tile_begin) * kGroupsPerChunk;
        partial_slot     = tw.partial_slot;
        is_split_partial = tw.is_split_partial;
    }

    using Storage = Q4A16TmaPrefetchStorage<Cfg>;
    static_assert(sizeof(Storage) == Cfg::kSharedBytes);
    extern __shared__ __align__(1024) unsigned char scratch[];
    auto& storage     = *reinterpret_cast<Storage*>(scratch);
    auto& As          = storage.weights;
    auto& Bs          = storage.activations;
    auto& Cr          = storage.codes;
    auto& ready       = storage.ready;
    auto& codes_ready = storage.codes_ready;

    const int tid        = static_cast<int>(threadIdx.x);
    const int m0         = tile_m * kOutputRowsPerCta;
    const int n0         = tile_n * BN;
    const int nkt        = part_groups * Group;
    const int tile_begin = kFastG1None ? 0 : (group_begin * Group);
    const int phase_group =
        (Cfg::kPhaseStride > 0 && part_groups > 1) ? ((tile_m * Cfg::kPhaseStride) % part_groups) : 0;
    const int phase_tile = phase_group * Group;
    const auto k_index   = [&](int tile) {
        const int idx = tile + phase_tile;
        if constexpr (kFastG1None) {
            return idx >= nkt ? idx - nkt : idx;
        } else {
            return tile_begin + (idx >= nkt ? idx - nkt : idx);
        }
    };
    const auto code_index = [&](int group) {
        const int idx = group + phase_group;
        if constexpr (kFastG1None) {
            return idx >= part_groups ? idx - part_groups : idx;
        } else {
            return group_begin + (idx >= part_groups ? idx - part_groups : idx);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (tid == 0) {
        for (int i = 0; i < Cfg::kInputStages; ++i) { common::cta_mbarrier_init(&ready[i], 1); }
        for (int i = 0; i < Stages; ++i) { common::cta_mbarrier_init(&codes_ready[i], 1); }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    auto issue_x_t0 = [&](int stage, int kt) {
        auto* barrier = &ready[stage];
        common::cta_mbarrier_arrive_expect_tx(barrier, BN * BK * 2);
#pragma unroll
        for (int sector = 0; sector < BK / 64; ++sector) {
            common::tma_load_2d(Bs[stage] + sector * BN * 64, &maps.x,
                                k_index(kt) * BK + sector * 64, n0, barrier);
        }
    };
    auto prefetch_codes_t0 = [&](int group) {
        if (group < part_groups) {
            const int c_col = code_index(group) * Group * BK / 2;
            asm volatile(
                "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                    &maps.codes),
                "r"(c_col), "r"(m0)
                : "memory");
            if constexpr (Paired) {
                const int half_m = operands.rows >> 1;
                asm volatile(
                    "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                        &maps.codes),
                    "r"(c_col), "r"(m0 + half_m)
                    : "memory");
            }
        }
    };
    auto issue_codes_t0 = [&](int stage, int group) {
        prefetch_codes_t0(group + Cfg::kLookahead);
        auto* barrier   = &codes_ready[stage];
        const int c_col = code_index(group) * Group * BK / 2;
        common::cta_mbarrier_arrive_expect_tx(barrier, BM * (BK / 2) * Group);
        if constexpr (Paired) {
            const int half_m = operands.rows >> 1;
            common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
            common::tma_load_2d(Cr[stage] + (BM / 2) * (BK / 2) * Group, &maps.codes, c_col,
                                m0 + half_m, barrier);
        } else {
            common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
        }
    };
    if (tid == 0) {
        for (int group = 0; group < Cfg::kLookahead; ++group) { prefetch_codes_t0(group); }
    }
    auto issue_x = [&](int stage, int kt) {
        if (tid == 0) { issue_x_t0(stage, kt); }
    };
    auto issue_codes = [&](int stage, int group) {
        if (tid == 0) { issue_codes_t0(stage, group); }
    };

    constexpr int ScaleVecs  = (BM * (BK / 8) + Cfg::kThreads - 1) / Cfg::kThreads;
    constexpr int ScalePacks = (ScaleVecs + 1) / 2;

    if constexpr (!Paired && MT * NT >= 16 && Cfg::kInputStages == 1 && Group == 1 &&
                  ScalePacks == 1) {
        // High-accumulator-footprint path (e.g. 64x256: 64 acc regs): single-body runtime-slot
        // loop with packed u32 scale pairs and streaming reg_b[NT][2] guarantees 0-spill occ=2.
        const auto load_scale_pack = [&](int kt) -> std::uint32_t {
            if (kt >= nkt) { return 0U; }
            const int k_tile = k_index(kt);
            const int kg     = (Cfg::kStaticK > 0 ? Cfg::kStaticK : operands.k) / 64;
            const auto ld_s  = [&](int v) -> std::uint16_t {
                const int item = tid + v * Cfg::kThreads;
                if (item >= BM * (BK / 8)) { return 0; }
                const int row   = item / (BK / 8);
                const int chunk = item - row * (BK / 8);
                return common::load_ldg<std::uint16_t>(
                    operands.scales +
                    (std::int64_t(m0 + row) * kg + k_tile * (BK / 64) + (chunk >> 3)) * 2);
            };
            return static_cast<std::uint32_t>(ld_s(0)) |
                   ((ScaleVecs > 1 ? static_cast<std::uint32_t>(ld_s(1)) : 0U) << 16);
        };
        std::uint32_t sc0 = load_scale_pack(0);
        std::uint32_t sc1 = load_scale_pack(1);
        if (0 < nkt) { issue_x(0, 0); }
        for (int stage = 0; stage < Stages; ++stage) {
            if (stage < part_groups) { issue_codes(stage, stage); }
        }
#pragma unroll 1
        for (int kt = 0; kt < nkt; ++kt) {
            const int slot     = kt & 1;
            const int warp     = tid >> 5;
            const int lane     = tid & 31;
            const int wm       = warp / Cfg::kWarpGridTokens;
            const int wn       = warp % Cfg::kWarpGridTokens;
            const int b_rin    = lane & 7;
            const int b_koff   = ((lane >> 3) & 1) << 3;
            const int a_mat    = lane >> 3;
            const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
            const int a_coloff = (a_mat >> 1) << 3;
            if (tid == 0) {
                common::cta_mbarrier_wait(&ready[0], kt & 1);
                common::cta_mbarrier_wait(&codes_ready[slot], (kt >> 1) & 1);
            }
            __syncthreads();
            const std::uint32_t cur_sc  = slot ? sc1 : sc0;
            constexpr int kChunksPerRow = BK / 8;
#pragma unroll
            for (int v = 0; v < ScaleVecs; ++v) {
                const int item = tid + v * Cfg::kThreads;
                if (item >= BM * kChunksPerRow) { continue; }
                const int row         = item / kChunksPerRow;
                const int chunk       = item - row * kChunksPerRow;
                const int col         = chunk * 8;
                const unsigned packed = *reinterpret_cast<const unsigned*>(
                    &Cr[slot][row * (BK / 2) + col / 2]);
                const std::uint16_t sc = static_cast<std::uint16_t>(cur_sc >> ((v & 1) * 16));
                common::store_vec(&As[q4_tma_shared_index<BK, BM>(row, col)],
                                  q4_tma_decode_eight(packed, sc));
            }
            if (kt + 2 < nkt) {
                const std::uint32_t nxt = load_scale_pack(kt + 2);
                if (slot) { sc1 = nxt; }
                else { sc0 = nxt; }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (kt + Stages < part_groups) { issue_codes(slot, kt + Stages); }
#pragma unroll 1
            for (int ks = 0; ks < KSUB; ++ks) {
                unsigned reg_b[NT][2];
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int br = wn * WN + ni * 8 + b_rin;
                    const int bc = ks * 16 + b_koff;
                    common::ldmatrix_x2(
                        reg_b[ni][0], reg_b[ni][1],
                        common::smem_addr(&Bs[0][q4_tma_shared_index<BK, BN>(br, bc)]));
                }
                if (ks == KSUB - 1) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                    if (kt + 1 < nkt) { issue_x(0, kt + 1); }
                }
                unsigned af[4];
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int ar = wm * WM + mi * 16 + a_rowoff;
                    const int ac = ks * 16 + a_coloff;
                    common::ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        common::smem_addr(&As[q4_tma_shared_index<BK, BM>(ar, ac)]));
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                         acc[mi][ni][3], af[0], af[1], af[2], af[3],
                                         reg_b[ni][0], reg_b[ni][1]);
                    }
                }
            }
        }
    } else {
        // Fast full-overlap pipeline for MT * NT < 16 schedules & SwiGLU:
        // precomputed addresses, unpacked u16 scale registers, and stage_scales after __syncthreads()
        // so global scale loads overlap 100% with the MMA loop without delaying ldmatrix or TMA.
        const auto* __restrict__ scales = operands.scales;
        const int half_m                = operands.rows >> 1;
        const int kg                    = (Cfg::kStaticK > 0 ? Cfg::kStaticK : operands.k) / 64;
        const int warp                  = tid >> 5;
        const int lane                  = tid & 31;
        const int wm                    = warp / Cfg::kWarpGridTokens;
        const int wn                    = warp % Cfg::kWarpGridTokens;
        const int a_mat                 = lane >> 3;
        const int a_rin                 = lane & 7;
        const int a_rowoff              = a_rin + ((a_mat & 1) << 3);
        const int a_coloff              = (a_mat >> 1) << 3;
        const int b_rin                 = lane & 7;
        const int b_koff                = ((lane >> 3) & 1) << 3;

        std::uint16_t scale_regs[2][ScaleVecs];
        auto stage_scales = [&]<int Slot>(int kt) {
            const bool valid = (kt < nkt);
            const int k_tile = valid ? k_index(kt) : 0;
#pragma unroll
            for (int v = 0; v < ScaleVecs; ++v) {
                const int item = tid + v * Cfg::kThreads;
                if (item < BM * (BK / 8)) {
                    const int row   = item / (BK / 8);
                    const int chunk = item - row * (BK / 8);
                    const int grow  = Paired
                                          ? ((row < BM / 2) ? (m0 + row)
                                                            : (m0 + half_m + (row - BM / 2)))
                                          : (m0 + row);
                    scale_regs[Slot][v] =
                        valid ? common::load_ldg<std::uint16_t>(
                                    scales + (std::int64_t(grow) * kg + k_tile * (BK / 64) +
                                              (chunk >> 3)) *
                                                 2)
                              : 0;
                }
            }
        };
        auto dequant_w = [&]<int Slot>(int kt) {
            constexpr int kChunksPerRow = BK / 8;
#pragma unroll
            for (int v = 0; v < ScaleVecs; ++v) {
                const int item = tid + v * Cfg::kThreads;
                if (item >= BM * kChunksPerRow) { continue; }
                const int row         = item / kChunksPerRow;
                const int chunk       = item - row * kChunksPerRow;
                const int col         = chunk * 8;
                const unsigned packed = *reinterpret_cast<const unsigned*>(
                    &Cr[(kt / Group) % Stages]
                       [row * BK * Group / 2 + (kt % Group) * BK / 2 + col / 2]);
                common::store_vec(&As[q4_tma_shared_index<BK, BM>(row, col)],
                                  q4_tma_decode_eight(packed, scale_regs[Slot][v]));
            }
        };

        if (0 < nkt) { stage_scales.template operator()<0>(0); }
        if (1 < nkt) { stage_scales.template operator()<1>(1); }
        for (int stage = 0; stage < Cfg::kInputStages; ++stage) {
            if (stage < nkt) { issue_x(stage, stage); }
        }
        for (int stage = 0; stage < Stages; ++stage) {
            if (stage < part_groups) { issue_codes(stage, stage); }
        }

        auto compute = [&]<int Slot>(int kt) {
            constexpr int InputSlot = Slot % Cfg::kInputStages;
            if constexpr (Group == 1 && MT * NT < 12) {
                if (tid < 32) {
                    if (tid == 0) {
                        common::cta_mbarrier_wait(&ready[InputSlot], (kt / Cfg::kInputStages) & 1);
                        common::cta_mbarrier_wait(&codes_ready[kt % Stages], (kt / Stages) & 1);
                    }
                }
            } else {
                if (tid == 0) {
                    common::cta_mbarrier_wait(&ready[InputSlot], (kt / Cfg::kInputStages) & 1);
                }
                if (kt % Group == 0 && tid == 0) {
                    common::cta_mbarrier_wait(&codes_ready[(kt / Group) % Stages],
                                              ((kt / Group) / Stages) & 1);
                }
            }
            __syncthreads();
            dequant_w.template operator()<Slot>(kt);
            unsigned reg_b[KSUB][NT][2];
#pragma unroll
            for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int br = wn * WN + ni * 8 + b_rin;
                    const int bc = ks * 16 + b_koff;
                    common::ldmatrix_x2(
                        reg_b[ks][ni][0], reg_b[ks][ni][1],
                        common::smem_addr(&Bs[InputSlot][q4_tma_shared_index<BK, BN>(br, bc)]));
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (kt + 2 < nkt) { stage_scales.template operator()<Slot>(kt + 2); }
            if constexpr (Group == 1 && MT * NT < 12) {
                if (tid < 32) {
                    if (tid == 0) {
                        if (kt + Cfg::kInputStages < nkt) {
                            issue_x_t0(InputSlot, kt + Cfg::kInputStages);
                        }
                        if (kt + Stages < part_groups) { issue_codes_t0(kt % Stages, kt + Stages); }
                    }
                }
            } else {
                if (kt + Cfg::kInputStages < nkt) { issue_x(InputSlot, kt + Cfg::kInputStages); }
                if (kt % Group == Group - 1 && kt / Group + Stages < part_groups) {
                    issue_codes((kt / Group) % Stages, kt / Group + Stages);
                }
            }
            unsigned af[2][4];
            const auto load_a = [&](int slot, int mi, int ks) {
                const int ar = wm * WM + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                common::ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                    common::smem_addr(&As[q4_tma_shared_index<BK, BM>(ar, ac)]));
            };
            load_a(0, 0, 0);
#pragma unroll
            for (int fragment = 0; fragment < KSUB * MT; ++fragment) {
                const int slot = fragment & 1, mi = fragment % MT, ks = fragment / MT;
                if (fragment + 1 < KSUB * MT) {
                    load_a(slot ^ 1, (fragment + 1) % MT, (fragment + 1) / MT);
                }
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                     reg_b[ks][ni][0], reg_b[ks][ni][1]);
                }
            }
        };
#pragma unroll 1
        for (int kt = 0; kt < nkt; kt += 2) {
            compute.template operator()<0>(kt);
            if constexpr (Group == 1 && MT * NT < 12) {
                compute.template operator()<1>(kt + 1);
            } else {
                if (kt + 1 < nkt) { compute.template operator()<1>(kt + 1); }
            }
        }
    }

    const int m    = operands.rows;
    const int n    = operands.tokens;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Cfg::kWarpGridTokens;
    const int wn   = warp % Cfg::kWarpGridTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    if constexpr (SplitMode == common::SplitKMode::Uniform) {
        const int ep_slot = (MT * NT >= 12) ? decode_tile_work(sched, cta_id).partial_slot
                                            : partial_slot;
        if (tid == 0) { pdl::trigger_dependents(); }
        const std::int64_t split_base =
            static_cast<std::int64_t>(ep_slot) * static_cast<std::int64_t>(m) * n;
        const auto store_p = [&](int row, int token, float value) {
            if (Full || (row < m && token < n)) {
                split_partials[split_base + static_cast<std::int64_t>(token) * m + row] = value;
            }
        };
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                const float* a = acc[mi][ni];
                store_p(r0, c0, a[0]);
                store_p(r0, c0 + 1, a[1]);
                store_p(r0 + 8, c0, a[2]);
                store_p(r0 + 8, c0 + 1, a[3]);
            }
        }
        return;
    } else if constexpr (Paired) {
        if (tid == 0) { pdl::trigger_dependents(); }
        epilogue.template finish_tile<Cfg, Full>(output, scratch, acc, m0, n0, m, n);
        return;
    } else {
        if constexpr (SplitMode == common::SplitKMode::TailWave) {
            const bool ep_is_split =
                (MT * NT >= 12) ? decode_tile_work(sched, cta_id).is_split_partial
                                : is_split_partial;
            if (ep_is_split) {
                const int ep_slot = (MT * NT >= 12) ? decode_tile_work(sched, cta_id).partial_slot
                                                    : partial_slot;
                if (tid == 0) { pdl::trigger_dependents(); }
                float* tile_base =
                    split_partials + static_cast<std::size_t>(ep_slot) * BM * BN;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int lr0 = wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int lc0  = wn * WN + ni * 8 + 2 * lid;
                        const float* a = acc[mi][ni];
                        if (Full || n0 + lc0 < n) {
                            tile_base[lc0 * BM + lr0]     = a[0];
                            tile_base[lc0 * BM + lr0 + 8] = a[2];
                        }
                        if (Full || n0 + lc0 + 1 < n) {
                            tile_base[(lc0 + 1) * BM + lr0]     = a[1];
                            tile_base[(lc0 + 1) * BM + lr0 + 8] = a[3];
                        }
                    }
                }
                return;
            }
        }
        const auto output_tile = q4_bind_output(output, m0);
        if constexpr (MT * NT >= 16 && requires {
                          epilogue.store_fragment(output_tile, 0, 0, float4{}, m, n);
                      }) {
            // Park the last row-strip (16 floats/thread) in retired TMA SMEM so the
            // epilogue never exceeds 128 registers (0 bytes stack frame / 0 bytes spill).
            static_assert(static_cast<std::size_t>(Cfg::kThreads) * NT * sizeof(float4) <=
                          static_cast<std::size_t>(Cfg::kSharedBytes));
            __syncthreads();
            auto* ep_park = reinterpret_cast<float4*>(scratch);
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                ep_park[tid * NT + ni] = make_float4(acc[MT - 1][ni][0], acc[MT - 1][ni][1],
                                                     acc[MT - 1][ni][2], acc[MT - 1][ni][3]);
            }
            if (tid == 0) { pdl::trigger_dependents(); }
#pragma unroll
            for (int mi = 0; mi < MT - 1; ++mi) {
                const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                    const float* a = acc[mi][ni];
                    epilogue.store_fragment(output_tile, r0, c0,
                                            make_float4(a[0], a[1], a[2], a[3]), m, n);
                }
            }
            {
                const int r0 = m0 + wm * WM + (MT - 1) * 16 + gid;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int c0 = n0 + wn * WN + ni * 8 + 2 * lid;
                    epilogue.store_fragment(output_tile, r0, c0, ep_park[tid * NT + ni], m, n);
                }
            }
        } else if constexpr (requires {
                                 epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc,
                                                                          m0, n0, m, n);
                             }) {
            epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0, m, n);
        } else {
            if (tid == 0) { pdl::trigger_dependents(); }
            const auto store = [&](int row, int token, float value) {
                if (Full || (row < m && token < n)) {
                    output_tile.store(row, token, epilogue.apply(row, token, value));
                }
            };
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                    const float* a = acc[mi][ni];
                    store(r0, c0, a[0]);
                    store(r0, c0 + 1, a[1]);
                    store(r0 + 8, c0, a[2]);
                    store(r0 + 8, c0 + 1, a[3]);
                }
            }
        }
    }
}

template <class Schedule, bool Paired = false, class Output, class Epilogue,
          class ScalarEpilogue = Epilogue>
void launch_q4_a16_tma_prefetch(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                                int dev, cudaStream_t stream, int raster_order = -1,
                                int group_size = 1, float* split_partials = nullptr,
                                const RuntimeTileSchedule* sched = nullptr,
                                ScalarEpilogue scalar_epilogue   = {}) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.tokens % Schedule::kBlockTokens) == 0;
        const auto mode = (!Paired && sched != nullptr) ? sched->split_k_mode
                                                        : common::SplitKMode::None;
        auto probe      = [&]<bool Full>() {
            if constexpr (!Paired) {
                if (mode == common::SplitKMode::Uniform) {
                    (void)sm12x::maybe_capture_occ(
                        q4_a16_tma_prefetch_kernel<Schedule, Full, Q4SplitKNullTag, Q4SplitKNullTag,
                                                   common::SplitKMode::Uniform, false>,
                        Schedule::kThreads, sizeof(Q4A16TmaPrefetchStorage<Schedule>));
                    return;
                }
                if (mode == common::SplitKMode::TailWave) {
                    (void)sm12x::maybe_capture_occ(
                        q4_a16_tma_prefetch_kernel<Schedule, Full, Output, Epilogue,
                                                   common::SplitKMode::TailWave, false>,
                        Schedule::kThreads, q4_mma_shared_bytes<Schedule, Epilogue, Output>);
                    return;
                }
            }
            (void)sm12x::maybe_capture_occ(
                q4_a16_tma_prefetch_kernel<Schedule, Full, Output, Epilogue,
                                           common::SplitKMode::None, Paired>,
                Schedule::kThreads, q4_mma_shared_bytes<Schedule, Epilogue, Output>);
        };
        if (full) { probe.template operator()<true>(); }
        else { probe.template operator()<false>(); }
        return;
    }

    validate_q4_operands(operands);
    if ((Schedule::kStaticK > 0 && operands.k != Schedule::kStaticK) ||
        operands.padded_k != operands.k || operands.k < 256 ||
        operands.k % (2 * Schedule::kBlockK * Schedule::kCodeGroup) != 0) {
        throw std::invalid_argument("Q4 A16 prefetched TMA requires matching padding-free K >= 256");
    }
    if (operands.rows % Schedule::kBlockRows != 0) {
        throw std::invalid_argument("Q4 A16 prefetched TMA requires complete row tiles");
    }

    Q4A16TmaDescriptors maps;
    maps.x = q4_a16_tensor_map(const_cast<__nv_bfloat16*>(operands.x),
                               CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, operands.k, operands.tokens,
                               static_cast<std::uint64_t>(operands.k) * 2, 64,
                               Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_128B);
    maps.codes = q4_a16_tensor_map(const_cast<std::uint8_t*>(operands.codes),
                                   CU_TENSOR_MAP_DATA_TYPE_UINT8, operands.k / 2, operands.rows,
                                   operands.k / 2, (Schedule::kBlockK / 2) * Schedule::kCodeGroup,
                                   Paired ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows,
                                   CU_TENSOR_MAP_SWIZZLE_NONE);

    const common::RasterPlan fallback_raster =
        (raster_order >= 0)
            ? common::RasterPlan{static_cast<common::RasterOrder>(raster_order),
                                 std::max<int>(1, group_size)}
            : (Schedule::kRasterRows > 0
                   ? common::RasterPlan{common::RasterOrder::GroupedRows, Schedule::kRasterRows}
                   : common::RasterPlan{common::RasterOrder::RowFast, 1});
    const int total_groups        = operands.k / (Schedule::kBlockK * Schedule::kCodeGroup);
    constexpr int kGroupsPerChunk = (Schedule::kCodeGroup == 1) ? 2 : 1;
    const int total_chunks        = total_groups / kGroupsPerChunk;
    constexpr int kOutRowsPerCta  = Paired ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    const int rows_out            = Paired ? (operands.rows / 2) : operands.rows;
    const RuntimeTileSchedule eff_sched = q4_make_chunked_schedule(
        rows_out, operands.tokens, kOutRowsPerCta, Schedule::kBlockTokens, total_chunks, 1,
        !Paired && split_partials != nullptr && sched != nullptr, sched, fallback_raster);

    const bool full = (operands.tokens % Schedule::kBlockTokens) == 0;
    const dim3 grid(static_cast<unsigned>(eff_sched.grid_ctas));

    if constexpr (!Paired) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform) {
            const auto launch_u = [&]<bool Full>() {
                constexpr auto kernel =
                    q4_a16_tma_prefetch_kernel<Schedule, Full, Q4SplitKNullTag, Q4SplitKNullTag,
                                               common::SplitKMode::Uniform, false>;
                constexpr int bytes = sizeof(Q4A16TmaPrefetchStorage<Schedule>);
                static_assert(bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, eff_sched, Q4SplitKNullTag{}, Q4SplitKNullTag{}, split_partials);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full) { launch_u.template operator()<true>(); }
            else { launch_u.template operator()<false>(); }
            launch_q4_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, scalar_epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (eff_sched.split_k_mode == common::SplitKMode::TailWave) {
            const auto launch_tw = [&]<bool Full>() {
                constexpr auto kernel =
                    q4_a16_tma_prefetch_kernel<Schedule, Full, Output, Epilogue,
                                               common::SplitKMode::TailWave, false>;
                constexpr int bytes = q4_mma_shared_bytes<Schedule, Epilogue, Output>;
                static_assert(bytes >= sizeof(Q4A16TmaPrefetchStorage<Schedule>) &&
                              bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, eff_sched, output, epilogue, split_partials);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full) { launch_tw.template operator()<true>(); }
            else { launch_tw.template operator()<false>(); }
            launch_q4_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, scalar_epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const auto launch_none = [&]<bool Full>() {
        constexpr auto kernel =
            q4_a16_tma_prefetch_kernel<Schedule, Full, Output, Epilogue, common::SplitKMode::None,
                                       Paired>;
        constexpr int bytes = q4_mma_shared_bytes<Schedule, Epilogue, Output>;
        static_assert(bytes >= sizeof(Q4A16TmaPrefetchStorage<Schedule>) && bytes <= 99 * 1024);
        (void)common::prepare_shared<bytes, kernel>(dev);
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(operands, maps, eff_sched, output,
                                                            epilogue, nullptr);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full) { launch_none.template operator()<true>(); }
    else { launch_none.template operator()<false>(); }
}

} // namespace ninfer::ops::sm12x::q4
