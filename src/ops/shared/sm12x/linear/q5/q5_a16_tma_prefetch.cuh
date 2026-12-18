#include "cuda_bridge.h"
#pragma once

// Dedicated native SM12x Q5_G64_FP16 TMA Prefetch MMA kernel.
// Key properties:
// - Raw 4-bit codes are transferred via 2D TMA with L2 prefetch; 1-bit high planes (16B/row/K128)
//   and FP16 scales (4B/row/K128) share a 2-stage L1-cached (.ca) cp.async pipeline into SMEM,
//   eliminating scalar LDG.U8 amplification AND avoiding 16B half-sector TMA L2 traffic on high.
// - Multiply-scatter bit unpacking + native BF16x2 arithmetic cuts Q5 decode ALU cost.
// - Unified RuntimeTileSchedule supports dynamic RasterOrder + Uniform & TailWave Split-K
//   at K128 granularity (align_k = 128) with zero-overhead SingleSegTileBind.

#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::sm12x::q5 {

struct Q5NullSplitKTag {};

enum class Q5TmaSplitMode : int {
    None     = 0,
    Uniform  = 1,
    TailWave = 2,
};

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks = 1, int BlockK = 64,
          int InputStages = 2, int CodeGroup = 1, int Lookahead = 2, int KPhaseStride = 1,
          bool DoubleBufA = true, bool PreloadB = true>
struct Q5A16TmaPrefetchSchedule {
    static constexpr int kBlockRows      = Rows;
    static constexpr int kBlockTokens    = Tokens;
    static constexpr int kBlockK         = BlockK;
    static constexpr int kStepK          = 128; // Every scheduled K tile is 128 elements (2 Q5 groups)
    static constexpr int kSubSteps       = kStepK / BlockK;
    static constexpr int kWarpRows       = WarpRows;
    static constexpr int kWarpTokens     = WarpTokens;
    static constexpr int kWarpGridRows   = Rows / WarpRows;
    static constexpr int kWarpGridTokens = Tokens / WarpTokens;
    static constexpr int kWarps          = kWarpGridRows * kWarpGridTokens;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kMmaRows        = WarpRows / 16;
    static constexpr int kMmaTokens      = WarpTokens / 8;
    static constexpr int kMmaKSteps      = BlockK / 16;
    static constexpr int kMinBlocksPerSm = MinBlocks;
    static constexpr int kInputStages    = InputStages;
    static constexpr int kCodeGroup      = CodeGroup;
    static constexpr int kCodeStages     = 2;
    static constexpr int kScaleStages    = 2;
    static constexpr int kLookahead      = Lookahead;
    static constexpr int kPhaseStride    = KPhaseStride;
    static constexpr bool kDoubleBufA    = DoubleBufA;
    static constexpr bool kPreloadB      = PreloadB;

    static_assert(Rows > 0 && Tokens > 0 && MinBlocks > 0 && Lookahead > 0);
    static_assert(Rows % WarpRows == 0 && Tokens % WarpTokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(InputStages == 1 || InputStages == 2);
    static_assert((BlockK == 64 && (CodeGroup == 1 || CodeGroup == 2)) ||
                  (BlockK == 128 && CodeGroup == 1));
    static_assert(PreloadB || (BlockK == 64 && CodeGroup == 1));
    static_assert(kThreads <= 1024);

    static constexpr int kRawBytes =
        Rows * BlockK * 2 + InputStages * Tokens * BlockK * 2 +
        kCodeStages * Rows * (BlockK / 2) * CodeGroup + 2 * Rows * 16 +
        kScaleStages * Rows * 4 + 8 * (InputStages + kCodeStages);
    static constexpr int kSharedBytes = ((kRawBytes + 1023) / 1024) * 1024;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <class S>
struct Q5A16TmaPrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[S::kBlockRows * S::kBlockK];
    alignas(1024) __nv_bfloat16 activations[S::kInputStages][S::kBlockTokens * S::kBlockK];
    alignas(128)
        std::uint8_t codes[S::kCodeStages][S::kBlockRows * (S::kBlockK / 2) * S::kCodeGroup];
    alignas(128) std::uint8_t high[2][S::kBlockRows * 16];
    alignas(16) std::uint32_t scales[S::kScaleStages][S::kBlockRows];
    alignas(8) std::uint64_t ready[S::kInputStages];
    alignas(8) std::uint64_t codes_ready[S::kCodeStages];
};

template <int BlockK, int Rows>
__device__ __forceinline__ int q5_tma_shared_index(int row, int col) {
    if constexpr (BlockK == 64) return row * 64 + common::swizzle_xor_64(row, col);
    return ((col / 64) * Rows + row) * 64 + common::swizzle_xor_64(row, col % 64);
}

union alignas(16) Q5TmaBf16x8Bits {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

// Native SM120 BF16x2 Q5 decode:
// 1. Multiply-scatter high bits into 4-bit nibbles (u in [0, 31], bit-exact).
// 2. Pack into four bf16x2 words 0x43004300 | u_even | (u_odd << 16) == (128+u0, 128+u1).
// 3. sub.rn.bf16x2(..., 0x43104310) gives bit-exact bf16x2(q0, q1) with zero I2F/F2FP.
// 4. mul.rn.bf16x2(..., scale_bf16x2) applies group scale at 2x BF16 SIMD throughput.
__device__ __forceinline__ uint4 q5_tma_decode_eight(unsigned packed, std::uint8_t high_byte,
                                                     std::uint16_t scale_bits) {
    const float sf          = __half2float(__ushort_as_half(scale_bits));
    const unsigned short sb = __bfloat16_as_ushort(__float2bfloat16_rn(sf));
    const unsigned scale2   = static_cast<unsigned>(sb) | (static_cast<unsigned>(sb) << 16);
    const unsigned nh       = static_cast<unsigned>(high_byte) ^ 0xffu;
    const unsigned e_hi     = ((nh & 0x55u) * 0x00410410u) & 0x10101010u;
    const unsigned o_hi     = ((nh & 0xAAu) * 0x00208208u) & 0x10101010u;
    const unsigned even     = (packed & 0x0f0f0f0fu) | e_hi;
    const unsigned odd      = ((packed >> 4) & 0x0f0f0f0fu) | o_hi;
    const unsigned lo4      = __byte_perm(even, odd, 0x5140);
    const unsigned hi4      = __byte_perm(even, odd, 0x7362);
    unsigned r0             = __byte_perm(lo4, 0x4300u, 0x5150);
    unsigned r1             = __byte_perm(lo4, 0x4300u, 0x5352);
    unsigned r2             = __byte_perm(hi4, 0x4300u, 0x5150);
    unsigned r3             = __byte_perm(hi4, 0x4300u, 0x5352);
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(0x43104310u));
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(0x43104310u));
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(0x43104310u));
    asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(0x43104310u));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(scale2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(scale2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(scale2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(scale2));
    return make_uint4(r0, r1, r2, r3);
}

struct alignas(128) Q5A16TmaDescriptors {
    CUtensorMap x;
    CUtensorMap codes;
};

inline CUtensorMap q5_a16_tensor_map(const char* what, void* address, CUtensorMapDataType type,
                                     std::uint64_t columns, std::uint64_t rows,
                                     std::uint64_t stride, std::uint32_t tile_columns,
                                     std::uint32_t tile_rows, CUtensorMapSwizzle swizzle) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{columns, rows};
    const std::uint64_t strides[]{stride};
    const std::uint32_t box[]{tile_columns, tile_rows};
    const std::uint32_t step[]{1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, type, 2, address, dimensions, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("Q5 A16 TMA ") + what + " descriptor: " +
                                 (name ? name : "CUDA driver error"));
    }
    return result;
}

template <class Schedule, class Output, class Epilogue, bool Paired>
inline constexpr int q5_tma_shared_bytes = []() constexpr {
    constexpr int s = static_cast<int>(sizeof(Q5A16TmaPrefetchStorage<Schedule>));
    if constexpr (Paired) {
        constexpr int e = []() constexpr {
            if constexpr (requires { Epilogue::template kSharedBytesFor<Schedule, Output>; }) {
                return Epilogue::template kSharedBytesFor<Schedule, Output>;
            } else {
                return Epilogue::template kSharedBytes<Schedule>;
            }
        }();
        constexpr int m = s > e ? s : e;
        return ((m + 1023) / 1024) * 1024;
    } else {
        constexpr int e = linear_epilogue_bytes<Schedule, Epilogue>;
        constexpr int m = s > e ? s : e;
        return ((m + 1023) / 1024) * 1024;
    }
}();

template <class Cfg, bool Full, Q5TmaSplitMode SplitMode, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q5_a16_tma_prefetch_kernel(
    Q5LinearOperands operands, const __grid_constant__ Q5A16TmaDescriptors maps,
    const __grid_constant__ Output output, const __grid_constant__ Epilogue epilogue,
    float* __restrict__ split_partials, RuntimeTileSchedule sched) {
    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int kSubSteps         = Cfg::kSubSteps; // 2 for BK=64, 1 for BK=128
    constexpr int kCodeGroup        = Cfg::kCodeGroup;
    constexpr int kCodeStages       = Cfg::kCodeStages;
    constexpr int kOutputRowsPerCta = Paired ? (BM / 2) : BM;

    int m0, n0, step_begin, n_steps, phase_step;
    {
        const TileWork tw = decode_tile_work(sched, static_cast<std::int32_t>(blockIdx.x));
        if (!tw.valid) { return; }
        step_begin = tw.k_tile_begin;
        n_steps    = tw.k_tile_end - tw.k_tile_begin; // in K128 units
        if (n_steps <= 0) { return; }
        m0         = tw.tile_m * kOutputRowsPerCta;
        n0         = tw.tile_n * BN;
        phase_step = (Cfg::kPhaseStride == 0) ? 0 : ((tw.tile_m * Cfg::kPhaseStride) % n_steps);
    }

    const int k        = operands.k;
    const int half_m   = Paired ? (operands.rows >> 1) : 0;
    const int kg       = k >> 6; // groups of 64 per row
    const int kh_bytes = k >> 3; // high bytes per row (multiple of 16 since k % 128 == 0)

    using Storage = Q5A16TmaPrefetchStorage<Cfg>;
    static_assert(sizeof(Storage) == Cfg::kSharedBytes);
    extern __shared__ __align__(1024) unsigned char scratch[];
    auto& storage     = *reinterpret_cast<Storage*>(scratch);
    auto& As          = storage.weights;
    auto& Bs          = storage.activations;
    auto& Cr          = storage.codes;
    auto& Hr          = storage.high;
    auto& Sr          = storage.scales;
    auto& ready       = storage.ready;
    auto& codes_ready = storage.codes_ready;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Cfg::kWarpGridTokens;
    const int wn   = warp % Cfg::kWarpGridTokens;

    // Optionally rotate K128 phase per row tile within this CTA's assigned K slice.
    const auto step_k128 = [&](int s) -> int {
        if constexpr (Cfg::kPhaseStride == 0) {
            return step_begin + s;
        } else {
            const int idx = s + phase_step;
            return step_begin + (idx >= n_steps ? idx - n_steps : idx);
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
        for (int i = 0; i < kCodeStages; ++i) common::cta_mbarrier_init(&codes_ready[i], 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    auto issue_x = [&](int x_slot, int k_sub_idx) {
        if (tid == 0) {
            const int s   = k_sub_idx / kSubSteps;
            const int sub = k_sub_idx - s * kSubSteps;
            const int k0  = step_k128(s) * 128 + sub * BK;
            auto* barrier = &ready[x_slot];
            common::cta_mbarrier_arrive_expect_tx(barrier, BN * BK * 2);
#pragma unroll
            for (int sector = 0; sector < BK / 64; ++sector) {
                common::tma_load_2d(Bs[x_slot] + sector * BN * 64, &maps.x, k0 + sector * 64, n0,
                                    barrier);
            }
        }
    };

    auto prefetch_step = [&](int s) {
        if (s < n_steps && tid == 0) {
            const int k128 = step_k128(s);
            if constexpr (BK == 64 && kCodeGroup == 1) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c_col = k128 * 64 + sub * 32;
                    asm volatile(
                        "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                            &maps.codes),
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
            } else {
                const int c_col = k128 * 64;
                asm volatile(
                    "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                        &maps.codes),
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
        }
    };

    auto stage_high_and_scales = [&](int h_slot, int s) {
        if (s < n_steps) {
            const int k128 = step_k128(s);
            auto row_of    = [&](int r) -> int {
                return Paired ? ((r < BM / 2) ? (m0 + r) : (m0 + half_m + (r - BM / 2))) : (m0 + r);
            };
            if constexpr (2 * BM <= Cfg::kThreads) {
                if (tid < BM) {
                    const int grow = row_of(tid);
                    common::cp_async<16>(
                        &Hr[h_slot][tid * 16],
                        operands.high + static_cast<std::int64_t>(grow) * kh_bytes + k128 * 16);
                } else if (tid < 2 * BM) {
                    const int r    = tid - BM;
                    const int grow = row_of(r);
                    common::cp_async<4>(
                        &Sr[h_slot][r],
                        operands.scales + (static_cast<std::int64_t>(grow) * kg + k128 * 2) * 2);
                }
            } else if constexpr (BM <= Cfg::kThreads) {
                if (tid < BM) {
                    const int grow = row_of(tid);
                    common::cp_async<16>(
                        &Hr[h_slot][tid * 16],
                        operands.high + static_cast<std::int64_t>(grow) * kh_bytes + k128 * 16);
                    common::cp_async<4>(
                        &Sr[h_slot][tid],
                        operands.scales + (static_cast<std::int64_t>(grow) * kg + k128 * 2) * 2);
                }
            } else {
                for (int r = tid; r < BM; r += Cfg::kThreads) {
                    const int grow = row_of(r);
                    common::cp_async<16>(
                        &Hr[h_slot][r * 16],
                        operands.high + static_cast<std::int64_t>(grow) * kh_bytes + k128 * 16);
                    common::cp_async<4>(
                        &Sr[h_slot][r],
                        operands.scales + (static_cast<std::int64_t>(grow) * kg + k128 * 2) * 2);
                }
            }
        }
        common::cp_commit();
    };

    // Issue 2D TMA codes load on codes_ready[c_slot] (high + scales use L1-cached cp.async).
    auto issue_codes = [&](int c_slot, int s, bool do_prefetch, int sub_idx) {
        if (do_prefetch) { prefetch_step(s + Cfg::kLookahead); }
        if (tid == 0) {
            const int k128  = step_k128(s);
            auto* barrier   = &codes_ready[c_slot];
            const int c_tx  = BM * (BK / 2) * kCodeGroup;
            const int c_col = k128 * 64 + sub_idx * 32;
            common::cta_mbarrier_arrive_expect_tx(barrier, c_tx);
            if constexpr (Paired) {
                common::tma_load_2d(Cr[c_slot], &maps.codes, c_col, m0, barrier);
                common::tma_load_2d(Cr[c_slot] + (BM / 2) * (BK / 2) * kCodeGroup, &maps.codes,
                                    c_col, m0 + half_m, barrier);
            } else {
                common::tma_load_2d(Cr[c_slot], &maps.codes, c_col, m0, barrier);
            }
        }
    };

    constexpr int kChunksPerRow = BK / 8;
    constexpr int kTotalChunks  = BM * kChunksPerRow;
    constexpr int kDequantIters = (kTotalChunks + Cfg::kThreads - 1) / Cfg::kThreads;

    auto dequant_w = [&](int c_slot, int h_slot, int sub) {
        const std::uint8_t* cr_base = Cr[c_slot];
        const std::uint8_t* hr_base = Hr[h_slot];
        const std::uint32_t* sr     = Sr[h_slot];
        auto dequant_iter = [&](int v) {
            const int item = tid + v * Cfg::kThreads;
            if (item >= kTotalChunks) { return; }
            const int row   = item / kChunksPerRow;
            const int chunk = item - row * kChunksPerRow;
            const int col   = chunk * 8;
            const int c_off = (BK == 64 && kCodeGroup == 2)
                                  ? (row * 64 + sub * 32 + chunk * 4)
                                  : (row * (BK / 2) + chunk * 4);
            const unsigned packed  = *reinterpret_cast<const unsigned*>(cr_base + c_off);
            const int h_off        = (BK == 64) ? (row * 16 + sub * 8 + chunk) : (row * 16 + chunk);
            const std::uint8_t hb  = hr_base[h_off];
            const std::uint32_t sp = sr[row];
            const int group_sel    = (BK == 64) ? sub : (chunk >> 3);
            const std::uint16_t sb = static_cast<std::uint16_t>(sp >> (group_sel * 16));
            common::store_vec(&As[q5_tma_shared_index<BK, BM>(row, col)],
                              q5_tma_decode_eight(packed, hb, sb));
        };
        if constexpr (!Cfg::kPreloadB) {
#pragma unroll 1
            for (int v = 0; v < kDequantIters; ++v) { dequant_iter(v); }
        } else {
#pragma unroll
            for (int v = 0; v < kDequantIters; ++v) { dequant_iter(v); }
        }
    };

    auto run_mma = [&](const unsigned (&reg_b)[KSUB][NT][2]) {
        if constexpr (Cfg::kDoubleBufA) {
            unsigned af[2][4];
            const auto load_a = [&](int slot, int mi, int ks) {
                const int ar = wm * WM + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                common::ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                    common::smem_addr(&As[q5_tma_shared_index<BK, BM>(ar, ac)]));
            };
            load_a(0, 0, 0);
#pragma unroll
            for (int fragment = 0; fragment < KSUB * MT; ++fragment) {
                const int slot = fragment & 1;
                const int mi   = fragment % MT;
                const int ks   = fragment / MT;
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
        } else {
            unsigned af[4];
#pragma unroll
            for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int ar = wm * WM + mi * 16 + a_rowoff;
                    const int ac = ks * 16 + a_coloff;
                    common::ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        common::smem_addr(&As[q5_tma_shared_index<BK, BM>(ar, ac)]));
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

    auto run_mma_direct_b = [&](int x_slot) {
        const int ln    = static_cast<int>(threadIdx.x) & 31;
        const int am    = ln >> 3;
        const int ar_in = (ln & 7) + ((am & 1) << 3);
        const int ac_in = (am >> 1) << 3;
        const int br_in = ln & 7;
        const int bk_in = ((ln >> 3) & 1) << 3;
        unsigned af[4];
        unsigned b0, b1;
#pragma unroll 1
        for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + br_in;
                const int bc = ks * 16 + bk_in;
                common::ldmatrix_x2(
                    b0, b1,
                    common::smem_addr(&Bs[x_slot][q5_tma_shared_index<BK, BN>(br, bc)]));
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int ar = wm * WM + mi * 16 + ar_in;
                    const int ac = ks * 16 + ac_in;
                    common::ldmatrix_x4(
                        af[0], af[1], af[2], af[3],
                        common::smem_addr(&As[q5_tma_shared_index<BK, BM>(ar, ac)]));
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[0], af[1], af[2], af[3], b0, b1);
                }
            }
        }
    };

    // Prolog: prime L2 prefetch, 2-stage L1-cached high+scales cp.async, X TMA, codes TMA.
    const int total_subs = n_steps * kSubSteps;
#pragma unroll
    for (int s = 0; s < Cfg::kLookahead; ++s) { prefetch_step(s); }
    stage_high_and_scales(0, 0);
    stage_high_and_scales(1, 1);
#pragma unroll
    for (int i = 0; i < Cfg::kInputStages; ++i) {
        if (i < total_subs) { issue_x(i, i); }
    }

    if constexpr (!Cfg::kPreloadB) {
        // Low-register occ=2 path (BK=64, CG=1, IS=1): streams B fragments directly from Bs[0]
        // with unroll-1 on ks and single packed phase_mask (0 spill at occ=2 on 64x256 & 128x96).
        issue_codes(0, 0, true, 0);
        issue_codes(1, 0, false, 1);
        unsigned phase_mask = 0u; // bit0=ready[0], bit1=codes_ready[0], bit2=codes_ready[1]
#pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int h_slot = s & 1;
            // Sub-step 0 (kt = 2*s)
            {
                if (tid == 0) {
                    common::cta_mbarrier_wait(&codes_ready[0],
                                              static_cast<int>((phase_mask >> 1) & 1u));
                }
                common::cp_wait<1>();
                __syncthreads();
                dequant_w(0, h_slot, 0);
                if (tid == 0) {
                    common::cta_mbarrier_wait(&ready[0], static_cast<int>(phase_mask & 1u));
                }
                phase_mask ^= 3u;
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();

                if (s + 1 < n_steps) { issue_codes(0, s + 1, true, 0); }
                run_mma_direct_b(0);
                __syncthreads();
                issue_x(0, s * 2 + 1);
            }
            // Sub-step 1 (kt = 2*s + 1)
            {
                if (tid == 0) {
                    common::cta_mbarrier_wait(&codes_ready[1],
                                              static_cast<int>((phase_mask >> 2) & 1u));
                }
                __syncthreads();
                dequant_w(1, h_slot, 1);
                if (tid == 0) {
                    common::cta_mbarrier_wait(&ready[0], static_cast<int>(phase_mask & 1u));
                }
                phase_mask ^= 5u;
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();

                stage_high_and_scales(h_slot, s + 2);
                if (s + 1 < n_steps) { issue_codes(1, s + 1, false, 1); }
                run_mma_direct_b(0);
                __syncthreads();
                if (s + 1 < n_steps) { issue_x(0, (s + 1) * 2); }
            }
        }
    } else if constexpr (BK == 64 && kCodeGroup == 1) {
        // c_slot = 0 holds sub 0; c_slot = 1 holds sub 1.
        issue_codes(0, 0, true, 0);
        issue_codes(1, 0, false, 1);
        unsigned x_phase_mask = 0u;
        unsigned c_phase_mask = 0u;
#pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int h_slot = s & 1;
            // Sub-step 0 (kt = 2*s)
            {
                const int kt     = s * 2;
                const int x_slot = kt % Cfg::kInputStages;
                if (tid == 0) {
                    common::cta_mbarrier_wait(&ready[x_slot],
                                              static_cast<int>((x_phase_mask >> x_slot) & 1u));
                    common::cta_mbarrier_wait(&codes_ready[0], static_cast<int>(c_phase_mask & 1u));
                }
                x_phase_mask ^= (1u << x_slot);
                c_phase_mask ^= 1u;
                common::cp_wait<1>();
                __syncthreads();

                dequant_w(0, h_slot, 0);
                unsigned reg_b[KSUB][NT][2];
#pragma unroll
                for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int br = wn * WN + ni * 8 + b_rin;
                        const int bc = ks * 16 + b_koff;
                        common::ldmatrix_x2(
                            reg_b[ks][ni][0], reg_b[ks][ni][1],
                            common::smem_addr(&Bs[x_slot][q5_tma_shared_index<BK, BN>(br, bc)]));
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();

                if (kt + Cfg::kInputStages < total_subs) { issue_x(x_slot, kt + Cfg::kInputStages); }
                if (s + 1 < n_steps) { issue_codes(0, s + 1, true, 0); }

                run_mma(reg_b);
            }
            // Sub-step 1 (kt = 2*s + 1)
            {
                const int kt     = s * 2 + 1;
                const int x_slot = kt % Cfg::kInputStages;
                if (tid == 0) {
                    common::cta_mbarrier_wait(&ready[x_slot],
                                              static_cast<int>((x_phase_mask >> x_slot) & 1u));
                    common::cta_mbarrier_wait(&codes_ready[1],
                                              static_cast<int>((c_phase_mask >> 1) & 1u));
                }
                x_phase_mask ^= (1u << x_slot);
                c_phase_mask ^= 2u;
                __syncthreads();

                dequant_w(1, h_slot, 1);
                unsigned reg_b[KSUB][NT][2];
#pragma unroll
                for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int br = wn * WN + ni * 8 + b_rin;
                        const int bc = ks * 16 + b_koff;
                        common::ldmatrix_x2(
                            reg_b[ks][ni][0], reg_b[ks][ni][1],
                            common::smem_addr(&Bs[x_slot][q5_tma_shared_index<BK, BN>(br, bc)]));
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();

                stage_high_and_scales(h_slot, s + 2);
                if (kt + Cfg::kInputStages < total_subs) { issue_x(x_slot, kt + Cfg::kInputStages); }
                if (s + 1 < n_steps) { issue_codes(1, s + 1, false, 1); }

                run_mma(reg_b);
            }
        }
    } else {
        // Bundled K128 transfer: (BK==64 && CodeGroup==2) or (BK==128 && CodeGroup==1).
        // Each step s uses c_slot = h_slot = s & 1 for codes, high, and scales.
        issue_codes(0, 0, true, 0);
        if (1 < n_steps) { issue_codes(1, 1, true, 0); }
        unsigned x_phase_mask = 0u;
        unsigned c_phase_mask = 0u;
#pragma unroll 1
        for (int s = 0; s < n_steps; ++s) {
            const int slot = s & 1;
#pragma unroll
            for (int sub = 0; sub < kSubSteps; ++sub) {
                const int kt     = s * kSubSteps + sub;
                const int x_slot = kt % Cfg::kInputStages;
                if (tid == 0) {
                    common::cta_mbarrier_wait(&ready[x_slot],
                                              static_cast<int>((x_phase_mask >> x_slot) & 1u));
                    if (sub == 0) {
                        common::cta_mbarrier_wait(&codes_ready[slot],
                                                  static_cast<int>((c_phase_mask >> slot) & 1u));
                    }
                }
                x_phase_mask ^= (1u << x_slot);
                if (sub == 0) {
                    c_phase_mask ^= (1u << slot);
                    common::cp_wait<1>();
                }
                __syncthreads();

                dequant_w(slot, slot, sub);
                unsigned reg_b[KSUB][NT][2];
#pragma unroll
                for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int br = wn * WN + ni * 8 + b_rin;
                        const int bc = ks * 16 + b_koff;
                        common::ldmatrix_x2(
                            reg_b[ks][ni][0], reg_b[ks][ni][1],
                            common::smem_addr(&Bs[x_slot][q5_tma_shared_index<BK, BN>(br, bc)]));
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();

                if (kt + Cfg::kInputStages < total_subs) { issue_x(x_slot, kt + Cfg::kInputStages); }
                if (sub == kSubSteps - 1) {
                    stage_high_and_scales(slot, s + 2);
                    if (s + 2 < n_steps) { issue_codes(slot, s + 2, true, 0); }
                }

                run_mma(reg_b);
            }
        }
    }

    common::cp_wait<0>();

    const int m   = operands.rows;
    const int n   = operands.tokens;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    if constexpr (SplitMode == Q5TmaSplitMode::Uniform) {
        const TileWork tw_ep = decode_tile_work(sched, static_cast<std::int32_t>(blockIdx.x));
        const std::int64_t split_base =
            static_cast<std::int64_t>(tw_ep.partial_slot) * static_cast<std::int64_t>(m) * n;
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
        __syncthreads();
        epilogue.template finish_tile<Cfg, Full>(output, scratch, acc, m0, n0, m, n);
    } else {
        auto store_direct_tile = [&]() {
            if constexpr (!Cfg::kPreloadB && (BM * BN * 2 <= Cfg::kSharedBytes)) {
                // Low-register SMEM-staged 128-bit epilogue for 64-acc occ=2 tiles (64x256, 128x96):
                // avoids warp-shuffle epilogue register pressure (0 spill, 0 stack) and emits STG.128.
                __syncthreads();
                auto* ep_smem = reinterpret_cast<__nv_bfloat16*>(scratch);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int lr0 = wm * WM + mi * 16 + gid;
                    const int gr0 = m0 + lr0;
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int lc0  = wn * WN + ni * 8 + 2 * lid;
                        const int gc0  = n0 + lc0;
                        const float* a = acc[mi][ni];
                        if (Full || gc0 < n) {
                            ep_smem[lc0 * BM + lr0] =
                                __float2bfloat16_rn(epilogue.apply(gr0, gc0, a[0]));
                            ep_smem[lc0 * BM + lr0 + 8] =
                                __float2bfloat16_rn(epilogue.apply(gr0 + 8, gc0, a[2]));
                        }
                        if (Full || gc0 + 1 < n) {
                            ep_smem[(lc0 + 1) * BM + lr0] =
                                __float2bfloat16_rn(epilogue.apply(gr0, gc0 + 1, a[1]));
                            ep_smem[(lc0 + 1) * BM + lr0 + 8] =
                                __float2bfloat16_rn(epilogue.apply(gr0 + 8, gc0 + 1, a[3]));
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) { pdl::trigger_dependents(); }
                const auto out_tile   = bind_q5_shifted_output(output, m0);
                const int active_toks = Full ? BN : min(BN, n - n0);
                if ((out_tile.ld & 7) == 0) {
                    constexpr int kVecRows = BM >> 3;
                    const int total_vecs   = kVecRows * active_toks;
                    for (int idx = tid; idx < total_vecs; idx += Cfg::kThreads) {
                        const int lt  = idx / kVecRows;
                        const int lr  = (idx - lt * kVecRows) << 3;
                        const uint4 v = *reinterpret_cast<const uint4*>(ep_smem + lt * BM + lr);
                        out_tile.store_vector(m0 + lr, n0 + lt, v);
                    }
                } else {
                    const int total_elems = BM * active_toks;
                    for (int idx = tid; idx < total_elems; idx += Cfg::kThreads) {
                        const int lt                    = idx / BM;
                        const int lr                    = idx - lt * BM;
                        *out_tile.at(m0 + lr, n0 + lt) = ep_smem[lt * BM + lr];
                    }
                }
            } else {
                const auto out_tile = bind_q5_shifted_output(output, m0);
                epilogue.template finish_tile<Cfg, Full>(out_tile, scratch, acc, m0, n0, m, n);
            }
        };

        if constexpr (SplitMode == Q5TmaSplitMode::TailWave) {
            const TileWork tw_ep = decode_tile_work(sched, static_cast<std::int32_t>(blockIdx.x));
            if (tw_ep.is_split_partial) {
                const std::int64_t slot_base = static_cast<std::int64_t>(tw_ep.partial_slot) *
                                               static_cast<std::int64_t>(BM) * BN;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int lr0 = wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int lt0  = wn * WN + ni * 8 + 2 * lid;
                        const float* a = acc[mi][ni];
                        split_partials[slot_base + lt0 * BM + lr0]           = a[0];
                        split_partials[slot_base + (lt0 + 1) * BM + lr0]     = a[1];
                        split_partials[slot_base + lt0 * BM + (lr0 + 8)]     = a[2];
                        split_partials[slot_base + (lt0 + 1) * BM + (lr0 + 8)] = a[3];
                    }
                }
                if (tid == 0) { pdl::trigger_dependents(); }
            } else {
                store_direct_tile();
            }
        } else {
            store_direct_tile();
        }
    }
}

template <class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_q5_a16_tma_prefetch(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                                float* split_partials, const RuntimeTileSchedule& sched, int dev,
                                cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.tokens % Schedule::kBlockTokens) == 0;
        if constexpr (Paired) {
            constexpr int bytes = q5_tma_shared_bytes<Schedule, Output, Epilogue, true>;
            auto probe          = [&]<bool Full>() {
                (void)sm12x::maybe_capture_occ(
                    q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::None, Output,
                                               Epilogue, true>,
                    Schedule::kThreads, bytes);
            };
            if (full) probe.template operator()<true>();
            else probe.template operator()<false>();
        } else {
            auto wrapped          = make_cta_warp_store<true>(epilogue);
            using WrappedEp       = decltype(wrapped);
            constexpr int bytes_d = q5_tma_shared_bytes<Schedule, Output, WrappedEp, false>;
            constexpr int bytes_u = Schedule::kSharedBytes;
            auto probe            = [&]<bool Full>() {
                if (sched.split_k_mode == common::SplitKMode::Uniform) {
                    (void)sm12x::maybe_capture_occ(
                        q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::Uniform,
                                                   Q5NullSplitKTag, Q5NullSplitKTag, false>,
                        Schedule::kThreads, bytes_u);
                } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
                    (void)sm12x::maybe_capture_occ(
                        q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::TailWave, Output,
                                                   WrappedEp, false>,
                        Schedule::kThreads, bytes_d);
                } else {
                    (void)sm12x::maybe_capture_occ(
                        q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::None, Output,
                                                   WrappedEp, false>,
                        Schedule::kThreads, bytes_d);
                }
            };
            if (full) probe.template operator()<true>();
            else probe.template operator()<false>();
        }
        return;
    }

    validate_q5_operands(operands);
    if (operands.padded_k != operands.k || operands.k < 128 || (operands.k % 128) != 0) {
        throw std::invalid_argument("Q5 A16 TMA prefetch requires padding-free K aligned to 128");
    }
    if ((operands.rows % Schedule::kBlockRows) != 0) {
        throw std::invalid_argument("Q5 A16 TMA prefetch requires rows aligned to BM");
    }

    const int code_box_rows = Paired ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    Q5A16TmaDescriptors maps;
    maps.x = q5_a16_tensor_map("x", const_cast<__nv_bfloat16*>(operands.x),
                               CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, operands.k, operands.tokens,
                               static_cast<std::uint64_t>(operands.k) * 2ULL, 64,
                               Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_128B);
    maps.codes = q5_a16_tensor_map("codes", const_cast<std::uint8_t*>(operands.codes),
                                   CU_TENSOR_MAP_DATA_TYPE_UINT8, operands.k / 2, operands.rows,
                                   static_cast<std::uint64_t>(operands.k / 2),
                                   (Schedule::kBlockK / 2) * Schedule::kCodeGroup, code_box_rows,
                                   CU_TENSOR_MAP_SWIZZLE_NONE);

    // Ensure RuntimeTileSchedule uses K128 granularity and gracefully degrades when a legacy
    // caller requests Split-K without providing partials.
    common::SplitKPlan sk{};
    if constexpr (!Paired) {
        if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::Uniform &&
            sched.uniform_splits > 1) {
            sk = {common::SplitKMode::Uniform, sched.uniform_splits};
        } else if (split_partials != nullptr &&
                   sched.split_k_mode == common::SplitKMode::TailWave && sched.tail_tiles > 0 &&
                   sched.split_ctas > sched.tail_tiles) {
            sk = {common::SplitKMode::TailWave, 1, sched.full_tiles, sched.tail_tiles,
                  sched.split_ctas};
        }
    }
    const common::RasterPlan rast{sched.raster_order, sched.group_size};
    const int sched_m  = Paired ? (operands.rows / 2) : operands.rows;
    const int sched_bm = Paired ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    const RuntimeTileSchedule eff_sched = make_runtime_schedule(
        sched_m, operands.tokens, operands.k, sched_bm, Schedule::kBlockTokens, Schedule::kStepK,
        rast, sk);
    const dim3 grid(static_cast<unsigned>(eff_sched.grid_ctas));
    const bool full_tokens = (operands.tokens % Schedule::kBlockTokens) == 0;

    if constexpr (!Paired) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform) {
            auto launch_u = [&]<bool Full>() {
                constexpr auto kernel =
                    q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::Uniform,
                                               Q5NullSplitKTag, Q5NullSplitKTag, false>;
                constexpr int bytes = Schedule::kSharedBytes;
                static_assert(bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, Q5NullSplitKTag{}, Q5NullSplitKTag{}, split_partials, eff_sched);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full_tokens) launch_u.template operator()<true>();
            else launch_u.template operator()<false>();
            launch_q5_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, epilogue,
                stream);
            return;
        }
        auto active_ep = make_cta_warp_store<true>(epilogue);
        using ActiveEp = decltype(active_ep);
        if (eff_sched.split_k_mode == common::SplitKMode::TailWave) {
            auto launch_tw = [&]<bool Full>() {
                constexpr auto kernel =
                    q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::TailWave, Output,
                                               ActiveEp, false>;
                constexpr int bytes = q5_tma_shared_bytes<Schedule, Output, ActiveEp, false>;
                static_assert(bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, output, active_ep, split_partials, eff_sched);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full_tokens) launch_tw.template operator()<true>();
            else launch_tw.template operator()<false>();
            launch_q5_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, epilogue,
                stream);
            return;
        }
        auto launch_d = [&]<bool Full>() {
            constexpr auto kernel =
                q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::None, Output, ActiveEp,
                                           false>;
            constexpr int bytes = q5_tma_shared_bytes<Schedule, Output, ActiveEp, false>;
            static_assert(bytes <= 99 * 1024);
            (void)common::prepare_shared<bytes, kernel>(dev);
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(operands, maps, output, active_ep,
                                                                nullptr, eff_sched);
            CUDA_CHECK(cudaGetLastError());
        };
        if (full_tokens) launch_d.template operator()<true>();
        else launch_d.template operator()<false>();
    } else {
        auto launch_p = [&]<bool Full>() {
            constexpr auto kernel =
                q5_a16_tma_prefetch_kernel<Schedule, Full, Q5TmaSplitMode::None, Output, Epilogue,
                                           true>;
            constexpr int bytes = q5_tma_shared_bytes<Schedule, Output, Epilogue, true>;
            static_assert(bytes <= 99 * 1024);
            (void)common::prepare_shared<bytes, kernel>(dev);
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(operands, maps, output, epilogue,
                                                                nullptr, eff_sched);
            CUDA_CHECK(cudaGetLastError());
        };
        if (full_tokens) launch_p.template operator()<true>();
        else launch_p.template operator()<false>();
    }
}

} // namespace ninfer::ops::sm12x::q5
