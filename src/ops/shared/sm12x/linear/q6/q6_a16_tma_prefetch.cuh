#pragma once

// Q6_G64_FP16 native TMA Prefetch MMA kernel with:
// - 2D TMA loads for activations (X) and 4-bit low codes (Cr), with L2 prefetch lookahead.
// - Unconditional L1-cached parallel LDG staging for FP16 scales and 2-bit high bits (8-lane
//   scale requests coalesce in L1 without predication, shuffle, or LDG scoreboard serialization).
// - Fast PRMT + XOR 6-bit unpack into BF16 weights.
// - Full runtime dynamic Raster + Uniform & TailWave Split-K via RuntimeTileSchedule
//   (handling odd k-tile slices and graceful fallback when split_partials == nullptr).
// - Zero-overhead SingleSegTileBind integration on Q6SingleSegOutput.

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/q6/q6_operands.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::sm12x::q6 {

struct Q6TmaNullTag {};

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks = 1,
          int CodeGroup = 1, int Lookahead = 4, int KPhaseStride = 1,
          int BlockK = 64, int InputStages = 2>
struct Q6A16TmaPrefetchSchedule {
    static constexpr int kBlockRows = Rows, kBlockTokens = Tokens, kBlockK = BlockK,
                         kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int kWarpGridRows = Rows / WarpRows, kWarpGridTokens = Tokens / WarpTokens;
    static constexpr int kWarps = kWarpGridRows * kWarpGridTokens, kThreads = kWarps * 32;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8,
                         kMmaKSteps      = BlockK / 16;
    static constexpr int kMinBlocksPerSm = MinBlocks, kCodeGroup = CodeGroup,
                         kPhaseStride = KPhaseStride, kCodeStages = 2,
                         kLookahead = Lookahead, kInputStages = InputStages;
    static constexpr int kSharedBytes =
        ((BlockK * (2 * Rows + 2 * InputStages * Tokens + Rows * CodeGroup) +
          8 * (InputStages + kCodeStages) + 1023) /
         1024) *
        1024;

    static_assert(Rows > 0 && Tokens > 0 && MinBlocks > 0 && Lookahead > 0);
    static_assert(CodeGroup == 1 || CodeGroup == 2);
    static_assert(KPhaseStride >= 0);
    static_assert(Rows % WarpRows == 0 && Tokens % WarpTokens == 0 && WarpRows % 16 == 0 &&
                  WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(InputStages == 1 || InputStages == 2);
    static_assert((Rows * (BlockK / 8)) % 32 == 0 && (kThreads % 32) == 0);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class S>
struct Q6A16TmaPrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[S::kBlockRows * S::kBlockK];
    alignas(1024) __nv_bfloat16 activations[S::kInputStages][S::kBlockTokens * S::kBlockK];
    alignas(128) std::uint8_t codes[S::kCodeStages][S::kBlockRows * (S::kBlockK / 2) * S::kCodeGroup];
    alignas(8) std::uint64_t ready[S::kInputStages], codes_ready[S::kCodeStages];
};

template <int BlockK, int Rows>
__device__ __forceinline__ int q6_tma_shared_index(int row, int col) {
    if constexpr (BlockK == 64) {
        return row * 64 + common::swizzle_xor_64(row, col);
    }
    return ((col / 64) * Rows + row) * 64 + common::swizzle_xor_64(row, col % 64);
}

union alignas(16) Q6TmaBf16x8Bits {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

__device__ __forceinline__ uint4 q6_tma_decode_eight(unsigned packed, unsigned high_bits,
                                                     unsigned scale_bits) {
    const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(scale_bits)));
    const float bias  = -32800.0f * scale;
    // Flip bit 5 of each 6-bit element via odd bits of high_bits (0xaaaau), then replicate
    // low/high bytes with PRMT to align 2-bit high fields into bits [5:4] of each byte.
    const unsigned p    = __byte_perm(high_bits ^ 0xaaaau, 0u, 0x1100u);
    const unsigned even = (packed & 0x0f0f0f0fu) | (p & 0x30003000u) | ((p << 4) & 0x00300030u);
    const unsigned odd =
        ((packed >> 4) & 0x0f0f0f0fu) | ((p >> 2) & 0x30003000u) | ((p << 2) & 0x00300030u);
    const auto value = [&](unsigned word, unsigned selector) {
        return __fmaf_rn(__uint_as_float(__byte_perm(word, 0x47000000u, selector)), scale, bias);
    };
    Q6TmaBf16x8Bits decoded;
    decoded.pair[0] = __floats2bfloat162_rn(value(even, 0x7504), value(odd, 0x7504));
    decoded.pair[1] = __floats2bfloat162_rn(value(even, 0x7514), value(odd, 0x7514));
    decoded.pair[2] = __floats2bfloat162_rn(value(even, 0x7524), value(odd, 0x7524));
    decoded.pair[3] = __floats2bfloat162_rn(value(even, 0x7534), value(odd, 0x7534));
    return decoded.raw;
}

struct alignas(128) Q6A16TmaDescriptors {
    CUtensorMap x;
    CUtensorMap codes;
};

inline CUtensorMap q6_a16_tensor_map(void* address, CUtensorMapDataType type,
                                     std::uint64_t columns, std::uint64_t rows,
                                     std::uint64_t stride, std::uint32_t tile_columns,
                                     std::uint32_t tile_rows, CUtensorMapSwizzle swizzle) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{columns, rows}, strides[]{stride};
    const std::uint32_t box[]{tile_columns, tile_rows}, step[]{1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, type, 2, address, dimensions, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("Q6 A16 TMA descriptor: ") +
                                 (name ? name : "CUDA driver error"));
    }
    return result;
}

template <class Schedule, bool Paired, class Output, class Epilogue>
constexpr int q6_tma_shared_bytes() {
    if constexpr (Paired) {
        constexpr int s = Schedule::kSharedBytes;
        constexpr int e = Epilogue::template kSharedBytesFor<Schedule, Output>;
        constexpr int m = s > e ? s : e;
        return ((m + 1023) / 1024) * 1024;
    } else {
        return Schedule::kSharedBytes;
    }
}

template <bool UniformSplitK, bool Paired, int Group>
__device__ __forceinline__ TileWork q6_decode_tile_work(const RuntimeTileSchedule& s,
                                                        std::int32_t cta_id) noexcept {
    if constexpr (Paired) {
        TileWork w{};
        if (cta_id < 0 || cta_id >= s.grid_ctas) { return w; }
        w.valid = true;
        decode_raster_coords(s, cta_id, w.tile_m, w.tile_n);
        w.k_tile_begin     = 0;
        w.k_tile_end       = s.total_k_tiles;
        w.is_split_partial = false;
        w.partial_slot     = -1;
        return w;
    } else if constexpr (UniformSplitK) {
        TileWork w{};
        if (cta_id < 0 || cta_id >= s.grid_ctas) { return w; }
        w.valid                       = true;
        const std::int32_t base_tiles = s.tiles_m * s.tiles_n;
        const std::int32_t split_idx  = static_cast<std::int32_t>(
            s.uniform_splits_div.divide(static_cast<std::uint32_t>(cta_id)));
        const std::int32_t linear_tile = cta_id - split_idx * base_tiles;
        decode_raster_coords(s, linear_tile, w.tile_m, w.tile_n);
        const std::int32_t per = s.total_k_tiles / s.uniform_splits;
        const std::int32_t rem = s.total_k_tiles - per * s.uniform_splits;
        w.k_tile_begin         = split_idx * per + (split_idx < rem ? split_idx : rem);
        w.k_tile_end           = w.k_tile_begin + per + (split_idx < rem ? 1 : 0);
        w.is_split_partial     = true;
        w.partial_slot         = split_idx;
        return w;
    } else {
        return decode_tile_work(s, cta_id);
    }
}

template <class Cfg, bool Full, bool UniformSplitK, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q6_a16_tma_prefetch_kernel(
    Q6LinearOperands operands, const __grid_constant__ Q6A16TmaDescriptors maps,
    const __grid_constant__ Output output, Epilogue epilogue, float* __restrict__ split_partials,
    const __grid_constant__ RuntimeTileSchedule sched) {
    const TileWork work = q6_decode_tile_work<UniformSplitK, Paired, Cfg::kCodeGroup>(
        sched, static_cast<int>(blockIdx.x));
    if (!work.valid) { return; }

    const int m                     = operands.rows;
    const int k                     = operands.k;
    const int n                     = operands.tokens;
    const int half_m                = m >> 1;
    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int Group             = Cfg::kCodeGroup;
    constexpr int Stages            = Cfg::kCodeStages;
    constexpr int kOutputRowsPerCta = Paired ? (BM / 2) : BM;

    using Storage = Q6A16TmaPrefetchStorage<Cfg>;
    static_assert(sizeof(Storage) == Cfg::kSharedBytes);
    extern __shared__ __align__(1024) unsigned char scratch[];
    auto& storage     = *reinterpret_cast<Storage*>(scratch);
    auto& As          = storage.weights;
    auto& Bs          = storage.activations;
    auto& Cr          = storage.codes;
    auto& ready       = storage.ready;
    auto& codes_ready = storage.codes_ready;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Cfg::kWarpGridTokens;
    const int wn   = warp % Cfg::kWarpGridTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const int m0           = work.tile_m * kOutputRowsPerCta;
    const int n0           = work.tile_n * BN;
    const int kg           = k / 64;
    const int group_begin  = work.k_tile_begin;
    const int slice_groups = work.k_tile_end - work.k_tile_begin;
    if (slice_groups <= 0) { return; }

    const int nkt        = slice_groups * Group;
    const int tile_begin = group_begin * Group;

    // Rotate complete quantization groups within this slice while pairing codes, high, scales, and X.
    const int phase_group = (work.tile_m * Cfg::kPhaseStride) % slice_groups;
    const int phase_tile  = phase_group * Group;
    const auto k_index    = [&](int tile) {
        const int idx = tile + phase_tile;
        return tile_begin + (idx >= nkt ? idx - nkt : idx);
    };
    const auto code_index = [&](int group) {
        const int idx = group + phase_group;
        return group_begin + (idx >= slice_groups ? idx - slice_groups : idx);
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

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < Cfg::kInputStages; ++i) common::cta_mbarrier_init(&ready[i], 1);
#pragma unroll
        for (int i = 0; i < Stages; ++i) common::cta_mbarrier_init(&codes_ready[i], 1);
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
        if (group < slice_groups) {
            const int c_col = code_index(group) * Group * (BK / 2);
            asm volatile(
                "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(&maps.codes),
                "r"(c_col), "r"(m0)
                : "memory");
            if constexpr (Paired) {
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
        const int c_col = code_index(group) * Group * (BK / 2);
        common::cta_mbarrier_arrive_expect_tx(barrier, BM * (BK / 2) * Group);
        if constexpr (Paired) {
            common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
            common::tma_load_2d(Cr[stage] + (BM / 2) * (BK / 2) * Group, &maps.codes, c_col,
                                m0 + half_m, barrier);
        } else {
            common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
        }
    };
    auto issue_x = [&](int stage, int kt) {
        if (tid == 0) { issue_x_t0(stage, kt); }
    };
    auto prefetch_codes = [&](int group) {
        if (group < slice_groups && tid == 0) { prefetch_codes_t0(group); }
    };
    auto issue_codes = [&](int stage, int group) {
        prefetch_codes(group + Cfg::kLookahead);
        if (tid == 0) {
            auto* barrier   = &codes_ready[stage];
            const int c_col = code_index(group) * Group * (BK / 2);
            common::cta_mbarrier_arrive_expect_tx(barrier, BM * (BK / 2) * Group);
            if constexpr (Paired) {
                common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
                common::tma_load_2d(Cr[stage] + (BM / 2) * (BK / 2) * Group, &maps.codes, c_col,
                                    m0 + half_m, barrier);
            } else {
                common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
            }
        }
    };

    constexpr int kChunksPerRow = BK / 8;
    constexpr int kTotalItems   = BM * kChunksPerRow;
    constexpr int kFullVecs     = kTotalItems / Cfg::kThreads;
    constexpr int ScaleVecs     = (kTotalItems + Cfg::kThreads - 1) / Cfg::kThreads;
    std::uint16_t scale_regs[2][ScaleVecs];
    std::uint16_t high_regs[2][ScaleVecs];

    auto stage_scales_high = [&]<int Slot>(int kt) {
        const int k_tile = k_index(kt);
        auto load_vec    = [&](int v) {
            const int item  = tid + v * Cfg::kThreads;
            const int row   = item / kChunksPerRow;
            const int chunk = item - row * kChunksPerRow;
            const int grow  = Paired
                                  ? ((row < BM / 2) ? (m0 + row) : (m0 + half_m + (row - BM / 2)))
                                  : (m0 + row);
            scale_regs[Slot][v] = common::load_ldg<std::uint16_t>(
                operands.scales +
                (std::int64_t(grow) * kg + k_tile * (BK / 64) + (chunk >> 3)) * 2);
            high_regs[Slot][v] = common::load_ldg<std::uint16_t>(
                operands.high + (std::int64_t(grow) * (k / 8) + k_tile * (BK / 8) + chunk) * 2);
        };
#pragma unroll
        for (int v = 0; v < kFullVecs; ++v) { load_vec(v); }
        if constexpr (kFullVecs < ScaleVecs) {
            if (tid + kFullVecs * Cfg::kThreads < kTotalItems) { load_vec(kFullVecs); }
        }
    };
    auto dequant_w = [&]<int Slot>(int kt) {
        const int c_stage = (kt / Group) % Stages;
        const int c_sub   = kt % Group;
        auto decode_vec   = [&](int v) {
            const int item        = tid + v * Cfg::kThreads;
            const int row         = item / kChunksPerRow;
            const int chunk       = item - row * kChunksPerRow;
            const int col         = chunk * 8;
            const unsigned packed = *reinterpret_cast<const unsigned*>(
                &Cr[c_stage][row * (BK / 2) * Group + c_sub * (BK / 2) + chunk * 4]);
            common::store_vec(
                &As[q6_tma_shared_index<BK, BM>(row, col)],
                q6_tma_decode_eight(packed, high_regs[Slot][v], scale_regs[Slot][v]));
        };
#pragma unroll
        for (int v = 0; v < kFullVecs; ++v) { decode_vec(v); }
        if constexpr (kFullVecs < ScaleVecs) {
            if (tid + kFullVecs * Cfg::kThreads < kTotalItems) { decode_vec(kFullVecs); }
        }
    };

    constexpr bool kScaleFirst = (Group == 2) || UniformSplitK || Paired;
    if constexpr (kScaleFirst) {
        for (int group = 0; group < Cfg::kLookahead; ++group) prefetch_codes(group);
        stage_scales_high.template operator()<0>(0);
        if (1 < nkt) stage_scales_high.template operator()<1>(1);
#pragma unroll
        for (int stage = 0; stage < Cfg::kInputStages; ++stage) {
            if (stage < nkt) issue_x(stage, stage);
        }
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            if (stage < slice_groups) issue_codes(stage, stage);
        }
    } else {
        if (tid == 0) {
#pragma unroll
            for (int group = 0; group < Cfg::kLookahead; ++group) prefetch_codes_t0(group);
#pragma unroll
            for (int stage = 0; stage < Cfg::kInputStages; ++stage) {
                if (stage < nkt) issue_x_t0(stage, stage);
            }
#pragma unroll
            for (int stage = 0; stage < Stages; ++stage) {
                if (stage < slice_groups) issue_codes_t0(stage, stage);
            }
        }
        stage_scales_high.template operator()<0>(0);
        if (1 < nkt) stage_scales_high.template operator()<1>(1);
    }

    constexpr bool kPrecomputeAsAddr = (MT <= 2 && BK == 128);
    std::uint32_t as_addr[kPrecomputeAsAddr ? MT : 1][kPrecomputeAsAddr ? 4 : 1];
    if constexpr (kPrecomputeAsAddr) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int ar = wm * WM + mi * 16 + a_rowoff;
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                as_addr[mi][k4] = common::smem_addr(
                    &As[q6_tma_shared_index<128, BM>(ar, k4 * 16 + a_coloff)]);
            }
        }
    }

    auto compute = [&]<int Slot>(int kt) {
        constexpr int InputSlot = Slot % Cfg::kInputStages;
        if (tid == 0) {
            common::cta_mbarrier_wait(&ready[InputSlot], (kt / Cfg::kInputStages) & 1);
            if (Group == 1 || (kt % Group == 0)) {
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
                const int br = wn * WN + ni * 8 + b_rin, bc = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    reg_b[ks][ni][0], reg_b[ks][ni][1],
                    common::smem_addr(&Bs[InputSlot][q6_tma_shared_index<BK, BN>(br, bc)]));
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if constexpr (kScaleFirst) {
            if (kt + 2 < nkt) stage_scales_high.template operator()<Slot>(kt + 2);
            if (kt + Cfg::kInputStages < nkt) issue_x(InputSlot, kt + Cfg::kInputStages);
            if ((Group == 1 || (kt % Group == Group - 1)) && kt / Group + Stages < slice_groups) {
                issue_codes((kt / Group) % Stages, kt / Group + Stages);
            }
        } else {
            if (tid == 0) {
                if (kt + Cfg::kInputStages < nkt) issue_x_t0(InputSlot, kt + Cfg::kInputStages);
                if (kt + Stages < slice_groups) {
                    issue_codes_t0(kt % Stages, kt + Stages);
                }
            }
            if (kt + 2 < nkt) stage_scales_high.template operator()<Slot>(kt + 2);
        }

        if constexpr (MT * NT < 16) {
            unsigned af[2][4];
            const auto load_a = [&](int slot, int mi, int ks) {
                if constexpr (kPrecomputeAsAddr) {
                    const std::uint32_t addr =
                        as_addr[mi][ks & 3] + static_cast<std::uint32_t>((ks >> 2) * BM * 64 * 2);
                    common::ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3], addr);
                } else {
                    const int ar = wm * WM + mi * 16 + a_rowoff, ac = ks * 16 + a_coloff;
                    common::ldmatrix_x4(
                        af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                        common::smem_addr(&As[q6_tma_shared_index<BK, BM>(ar, ac)]));
                }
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
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                     acc[mi][ni][3], af[slot][0], af[slot][1], af[slot][2],
                                     af[slot][3], reg_b[ks][ni][0], reg_b[ks][ni][1]);
                }
            }
        } else {
            // Single-buffered A fragment keeps 64x256 (MT*NT=16, occ=2) under 128 regs.
#pragma unroll
            for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    unsigned af[4];
                    const int ar = wm * WM + mi * 16 + a_rowoff, ac = ks * 16 + a_coloff;
                    common::ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        common::smem_addr(&As[q6_tma_shared_index<BK, BM>(ar, ac)]));
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                         acc[mi][ni][3], af[0], af[1], af[2], af[3],
                                         reg_b[ks][ni][0], reg_b[ks][ni][1]);
                    }
                }
            }
        }
    };

    if constexpr (UniformSplitK && Group == 1) {
        const int nkt_even = nkt & ~1;
#pragma unroll 1
        for (int kt = 0; kt < nkt_even; kt += 2) {
            compute.template operator()<0>(kt);
            compute.template operator()<1>(kt + 1);
        }
        if (nkt & 1) {
            compute.template operator()<0>(nkt_even);
        }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < nkt; kt += 2) {
            compute.template operator()<0>(kt);
            if constexpr (Group == 2 || Paired) {
                compute.template operator()<1>(kt + 1);
            } else {
                if (kt + 1 < nkt) {
                    compute.template operator()<1>(kt + 1);
                }
            }
        }
    }

    if constexpr (UniformSplitK) {
        const std::int64_t split_base =
            static_cast<std::int64_t>(work.partial_slot) * static_cast<std::int64_t>(m) * n;
        const auto store_partial = [&](int row, int token, float value) {
            if (Full || token < n) {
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
                store_partial(r0, c0, a[0]);
                store_partial(r0, c0 + 1, a[1]);
                store_partial(r0 + 8, c0, a[2]);
                store_partial(r0 + 8, c0 + 1, a[3]);
            }
        }
        if (tid == 0) { pdl::trigger_dependents(); }
    } else if constexpr (Paired) {
        epilogue.template finish_tile<Cfg, Full>(output, scratch, acc, m0, n0, m, n);
    } else {
        if (sched.split_k_mode == common::SplitKMode::TailWave &&
            static_cast<int>(blockIdx.x) >= sched.full_tiles) {
            const int slot = static_cast<int>(blockIdx.x) - sched.full_tiles;
            float* const dst =
                split_partials + static_cast<std::int64_t>(slot) * (BM * BN);
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int lr0 = wm * WM + mi * 16 + gid;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int lt0  = wn * WN + ni * 8 + 2 * lid;
                    const float* a = acc[mi][ni];
                    dst[lt0 * BM + lr0]           = a[0];
                    dst[(lt0 + 1) * BM + lr0]     = a[1];
                    dst[lt0 * BM + lr0 + 8]       = a[2];
                    dst[(lt0 + 1) * BM + lr0 + 8] = a[3];
                }
            }
            if (tid == 0) { pdl::trigger_dependents(); }
            return;
        }
        if constexpr (std::is_same_v<Output, Q6SingleSegOutput>) {
            const auto bound = SingleSegTileBind{}(output.plan, m0);
            const ShiftedContiguousBf16Output fast_out{bound.data, bound.ld, -m0};
            epilogue.template finish_tile<Cfg, Full>(fast_out, scratch, acc, m0, n0, m, n);
        } else {
            epilogue.template finish_tile<Cfg, Full>(output, scratch, acc, m0, n0, m, n);
        }
    }
}

template <class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_q6_a16_tma_prefetch(const Q6LinearOperands& operands, Output output, Epilogue epilogue,
                                float* split_partials, const RuntimeTileSchedule& sched,
                                int dev, cudaStream_t stream) {
    constexpr int BM    = Schedule::kBlockRows;
    constexpr int BN    = Schedule::kBlockTokens;
    constexpr int BK    = Schedule::kBlockK;
    constexpr int Group = Schedule::kCodeGroup;

    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.tokens % BN == 0);
        if constexpr (Paired) {
            constexpr int bytes = q6_tma_shared_bytes<Schedule, true, Output, Epilogue>();
            if (full) {
                (void)sm12x::maybe_capture_occ(
                    q6_a16_tma_prefetch_kernel<Schedule, true, false, Output, Epilogue, true>,
                    Schedule::kThreads, bytes);
            } else {
                (void)sm12x::maybe_capture_occ(
                    q6_a16_tma_prefetch_kernel<Schedule, false, false, Output, Epilogue, true>,
                    Schedule::kThreads, bytes);
            }
        } else if (split_partials != nullptr &&
                   sched.split_k_mode == common::SplitKMode::Uniform &&
                   sched.uniform_splits > 1) {
            constexpr int bytes = Schedule::kSharedBytes;
            if (full) {
                (void)sm12x::maybe_capture_occ(
                    q6_a16_tma_prefetch_kernel<Schedule, true, true, Q6TmaNullTag, Q6TmaNullTag,
                                               false>,
                    Schedule::kThreads, bytes);
            } else {
                (void)sm12x::maybe_capture_occ(
                    q6_a16_tma_prefetch_kernel<Schedule, false, true, Q6TmaNullTag, Q6TmaNullTag,
                                               false>,
                    Schedule::kThreads, bytes);
            }
        } else {
            using ActiveEp      = CtaWarpStoreAdapter<Epilogue, true>;
            constexpr int bytes = Schedule::kSharedBytes;
            if (full) {
                (void)sm12x::maybe_capture_occ(
                    q6_a16_tma_prefetch_kernel<Schedule, true, false, Output, ActiveEp, false>,
                    Schedule::kThreads, bytes);
            } else {
                (void)sm12x::maybe_capture_occ(
                    q6_a16_tma_prefetch_kernel<Schedule, false, false, Output, ActiveEp, false>,
                    Schedule::kThreads, bytes);
            }
        }
        return;
    }

    validate_q6_operands(operands);
    constexpr int kMinKAlign = (Paired && Group == 1) ? (2 * BK) : (BK * Group);
    if (operands.padded_k != operands.k || operands.k < kMinKAlign ||
        operands.k % kMinKAlign != 0) {
        throw std::invalid_argument("Q6 A16 prefetched TMA requires matching padding-free K");
    }
    if (operands.rows % BM != 0) {
        throw std::invalid_argument("Q6 A16 prefetched TMA requires complete row tiles");
    }

    Q6A16TmaDescriptors maps;
    maps.x = q6_a16_tensor_map(const_cast<__nv_bfloat16*>(operands.x),
                               CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, operands.k, operands.tokens,
                               std::uint64_t(operands.k) * 2, 64, BN, CU_TENSOR_MAP_SWIZZLE_128B);
    maps.codes = q6_a16_tensor_map(
        const_cast<std::uint8_t*>(operands.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8, operands.k / 2,
        operands.rows, operands.k / 2, (BK / 2) * Group, Paired ? (BM / 2) : BM,
        CU_TENSOR_MAP_SWIZZLE_NONE);

    RuntimeTileSchedule eff_sched = sched;
    const int expected_tiles_m    = operands.rows / BM;
    const int expected_tiles_n    = common::div_up(operands.tokens, BN);
    const int expected_k_tiles    = operands.k / (BK * Group);
    const bool need_rebuild =
        eff_sched.grid_ctas <= 0 || eff_sched.tiles_m != expected_tiles_m ||
        eff_sched.tiles_n != expected_tiles_n || eff_sched.total_k_tiles != expected_k_tiles ||
        (Paired && eff_sched.split_k_mode != common::SplitKMode::None) ||
        (!Paired && split_partials == nullptr &&
         eff_sched.split_k_mode != common::SplitKMode::None);
    if (need_rebuild) {
        common::SplitKPlan sk{};
        if constexpr (!Paired) {
            if (split_partials != nullptr) {
                if (eff_sched.split_k_mode == common::SplitKMode::Uniform &&
                    eff_sched.uniform_splits > 1) {
                    sk = {common::SplitKMode::Uniform, eff_sched.uniform_splits};
                } else if (eff_sched.split_k_mode == common::SplitKMode::TailWave &&
                           eff_sched.tail_tiles > 0 && eff_sched.split_ctas > eff_sched.tail_tiles) {
                    sk = {common::SplitKMode::TailWave, 1, eff_sched.full_tiles,
                          eff_sched.tail_tiles, eff_sched.split_ctas};
                }
            }
        }
        eff_sched = make_runtime_schedule(
            operands.rows, operands.tokens, operands.k, BM, BN, BK * Group,
            {eff_sched.raster_order, std::max<std::int32_t>(1, eff_sched.group_size)}, sk);
    }

    const dim3 grid(static_cast<unsigned>(eff_sched.grid_ctas));
    const bool full = (operands.tokens % BN == 0);

    if constexpr (!Paired) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform && eff_sched.uniform_splits > 1) {
            const auto launch_uniform = [&]<bool Full>(std::bool_constant<Full>) {
                constexpr auto kernel =
                    q6_a16_tma_prefetch_kernel<Schedule, Full, true, Q6TmaNullTag, Q6TmaNullTag,
                                               false>;
                constexpr int bytes = Schedule::kSharedBytes;
                static_assert(bytes == sizeof(Q6A16TmaPrefetchStorage<Schedule>) &&
                              bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, Q6TmaNullTag{}, Q6TmaNullTag{}, split_partials, eff_sched);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full) {
                launch_uniform(std::true_type{});
            } else {
                launch_uniform(std::false_type{});
            }
            launch_q6_split_k_reduce<BM, BN>(eff_sched, split_partials, operands.rows,
                                             operands.tokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    auto dispatch = [&](auto active_ep) {
        using ActiveEp = decltype(active_ep);
        const auto launch = [&]<bool Full>(std::bool_constant<Full>) {
            constexpr auto kernel =
                q6_a16_tma_prefetch_kernel<Schedule, Full, false, Output, ActiveEp, Paired>;
            constexpr int bytes = q6_tma_shared_bytes<Schedule, Paired, Output, ActiveEp>();
            static_assert(bytes >= sizeof(Q6A16TmaPrefetchStorage<Schedule>) &&
                          bytes <= 99 * 1024);
            (void)common::prepare_shared<bytes, kernel>(dev);
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                operands, maps, output, active_ep, split_partials, eff_sched);
            CUDA_CHECK(cudaGetLastError());
        };
        if (full) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
    };

    if constexpr (Paired) {
        dispatch(epilogue);
    } else {
        dispatch(make_cta_warp_store<true>(epilogue));
        if (eff_sched.split_k_mode == common::SplitKMode::TailWave && eff_sched.tail_tiles > 0) {
            launch_q6_split_k_reduce<BM, BN>(eff_sched, split_partials, operands.rows,
                                             operands.tokens, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// Canonical Q6 TMA Prefetch schedules shared by linear (q6_tma.cu) and SwiGLU (q6_swiglu.cu).
using Q6TmaSched_32x32_K128  = Q6A16TmaPrefetchSchedule<32, 32, 32, 8, 3, 1, 4, 1, 128, 2>;
using Q6TmaSched_32x40_K128  = Q6A16TmaPrefetchSchedule<32, 40, 32, 8, 2, 1, 4, 1, 128, 2>;
using Q6TmaSched_32x48_K128  = Q6A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 1, 4, 1, 128, 2>;
using Q6TmaSched_32x56_K128  = Q6A16TmaPrefetchSchedule<32, 56, 32, 8, 2, 1, 4, 1, 128, 2>;
using Q6TmaSched_32x64_K64   = Q6A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 2, 4, 1, 64, 2>;
using Q6TmaSched_32x128_K64  = Q6A16TmaPrefetchSchedule<32, 128, 32, 16, 2, 1, 4, 1, 64, 2>;
using Q6TmaSched_64x32_K128  = Q6A16TmaPrefetchSchedule<64, 32, 32, 8, 2, 1, 4, 1, 128, 2>;
using Q6TmaSched_64x40_K128  = Q6A16TmaPrefetchSchedule<64, 40, 32, 8, 2, 1, 4, 1, 128, 2>;
using Q6TmaSched_64x48_K128  = Q6A16TmaPrefetchSchedule<64, 48, 32, 16, 2, 1, 4, 1, 128, 2>;
using Q6TmaSched_64x56_K128  = Q6A16TmaPrefetchSchedule<64, 56, 64, 8, 2, 1, 4, 1, 128, 1>;
using Q6TmaSched_64x64_K128  = Q6A16TmaPrefetchSchedule<64, 64, 32, 16, 2, 1, 4, 1, 128, 1>;
using Q6TmaSched_64x96_K64   = Q6A16TmaPrefetchSchedule<64, 96, 32, 24, 2, 1, 4, 1, 64, 2>;
using Q6TmaSched_64x128_K64  = Q6A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 1, 4, 1, 64, 2>;
using Q6TmaSched_64x256_K64  = Q6A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 1, 4, 1, 64, 1>;
using Q6TmaSched_128x128_K64 = Q6A16TmaPrefetchSchedule<128, 128, 32, 32, 1, 1, 4, 1, 64, 2>;

} // namespace ninfer::ops::sm12x::q6
