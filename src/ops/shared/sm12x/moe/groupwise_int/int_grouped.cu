#include "ops/shared/sm12x/moe/groupwise_int/launch.h"

#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/quant/integer.cuh"
#include "ops/shared/sm12x/moe/core/activation.cuh"
#include "ops/shared/sm12x/moe/core/epilogue.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {
namespace {

template <QType Q, int BK = 64>
struct IntMmaTraits {
    static constexpr int kGroupK      = (Q == QType::Q8_G32_FP16) ? 32 : 64;
    static constexpr int kGroupsPerBK = BK / kGroupK;
    static constexpr int kCodeBytesBK = (Q == QType::Q8_G32_FP16) ? BK : (BK / 2);
    static constexpr int kHighBytesBK =
        (Q == QType::Q5_G64_FP16) ? (BK / 8) : ((Q == QType::Q6_G64_FP16) ? (BK / 4) : 0);
};

constexpr int kMaxPreloadScaleGroups = 64;

__device__ __forceinline__ void red_global_add_f32(float* ptr, float val) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" : : "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void red_global_add_v4(float* ptr, float v0, float v1, float v2,
                                                  float v3) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "f"(v0), "f"(v1), "f"(v2), "f"(v3)
                 : "memory");
}

template <QType Q, int Stages, int BK = 64>
struct HighPlaneSmem {
    static constexpr int kBytes = IntMmaTraits<Q, BK>::kHighBytesBK > 0
                                      ? Stages * 64 * IntMmaTraits<Q, BK>::kHighBytesBK
                                      : 16;
    __align__(16) std::uint8_t data[kBytes];
};

template <QType Q, int TileN, int BK, int Stages>
struct IntGroupedSmem {
    using T = IntMmaTraits<Q, BK>;
    __align__(16) __nv_bfloat16 As[64 * BK];
    __align__(16) __nv_bfloat16 Bs[Stages][TileN * BK];
    __align__(16) std::uint8_t sC[Stages][64 * T::kCodeBytesBK];
    HighPlaneSmem<Q, Stages, BK> sH_wrap;
};

template <int kThreads>
__device__ __forceinline__ void stage_scales_all_64(const std::uint8_t* scales,
                                                    std::uint8_t* s_sr,
                                                    std::int32_t stride_groups,
                                                    std::int32_t row0_lo, std::int32_t row0_hi,
                                                    std::int32_t max_rows, bool full_rows,
                                                    int tid) {
    const int chunks_per_row = (stride_groups * 2 + 15) / 16;
    const int row_bytes      = chunks_per_row * 16;
    if ((stride_groups & 7) == 0) {
        const int total = 64 * chunks_per_row;
        if (full_rows) {
            for (int item = tid; item < total; item += kThreads) {
                const int r   = item / chunks_per_row;
                const int c   = item - r * chunks_per_row;
                const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                               : (row0_lo + r);
                const std::int64_t g_byte =
                    static_cast<std::int64_t>(g_r) * stride_groups * 2 + c * 16;
                common::cp_async<16, Cache::cg>(s_sr + r * row_bytes + c * 16, scales + g_byte);
            }
        } else {
            for (int item = tid; item < total; item += kThreads) {
                const int r   = item / chunks_per_row;
                const int c   = item - r * chunks_per_row;
                const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                               : (row0_lo + r);
                const bool ok = (g_r < max_rows);
                const std::int64_t g_byte =
                    static_cast<std::int64_t>(ok ? g_r : 0) * stride_groups * 2 + c * 16;
                common::cp_async_zfill<16, Cache::cg>(s_sr + r * row_bytes + c * 16,
                                                      scales + g_byte, ok ? 16 : 0);
            }
        }
    } else {
        const int total = 64 * stride_groups;
        for (int item = tid; item < total; item += kThreads) {
            const int r   = item / stride_groups;
            const int g   = item - r * stride_groups;
            const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                           : (row0_lo + r);
            std::uint16_t val = 0;
            if (g_r < max_rows) {
                val = *reinterpret_cast<const std::uint16_t*>(
                    scales + (static_cast<std::int64_t>(g_r) * stride_groups + g) * 2);
            }
            *reinterpret_cast<std::uint16_t*>(s_sr + r * row_bytes + g * 2) = val;
        }
    }
}

template <QType Q, int kThreads, int BK = 64>
__device__ __forceinline__ void stage_weight_64x64(const std::uint8_t* codes,
                                                   const std::uint8_t* high,
                                                   std::uint8_t* sC, std::uint8_t* sH, int kt,
                                                   std::int32_t stride_groups,
                                                   std::int32_t row0_lo, std::int32_t row0_hi,
                                                   std::int32_t max_rows, bool full_rows,
                                                   int tid) {
    using T                      = IntMmaTraits<Q, BK>;
    constexpr int kCodeChunksRow = T::kCodeBytesBK / 16;
    constexpr int kHighPerGroup  = (Q == QType::Q5_G64_FP16) ? 8 : ((Q == QType::Q6_G64_FP16) ? 16 : 0);
    const int g0                 = kt * T::kGroupsPerBK;

    if (full_rows) {
#pragma unroll
        for (int item = tid; item < 64 * kCodeChunksRow; item += kThreads) {
            const int r   = item / kCodeChunksRow;
            const int c   = item & (kCodeChunksRow - 1);
            const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                           : (row0_lo + r);
            const std::int64_t gi = static_cast<std::int64_t>(g_r) * stride_groups + g0;
            common::cp_async<16, Cache::cg>(sC + r * T::kCodeBytesBK + c * 16,
                                            codes + gi * 32 + c * 16);
        }
        if constexpr (T::kHighBytesBK == 8) {
            if (tid < 64) {
                const int r = tid;
                const int g_r =
                    (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                   : (row0_lo + r);
                const std::int64_t gi = static_cast<std::int64_t>(g_r) * stride_groups + g0;
                common::cp_async<8>(sH + r * 8, high + gi * kHighPerGroup);
            }
        } else if constexpr (T::kHighBytesBK >= 16) {
            constexpr int kHChunks = T::kHighBytesBK / 16;
#pragma unroll
            for (int item = tid; item < 64 * kHChunks; item += kThreads) {
                const int r   = item / kHChunks;
                const int c   = item & (kHChunks - 1);
                const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                               : (row0_lo + r);
                const std::int64_t gi = static_cast<std::int64_t>(g_r) * stride_groups + g0;
                common::cp_async<16, Cache::cg>(sH + r * T::kHighBytesBK + c * 16,
                                                high + gi * kHighPerGroup + c * 16);
            }
        }
    } else {
        for (int item = tid; item < 64 * kCodeChunksRow; item += kThreads) {
            const int r   = item / kCodeChunksRow;
            const int c   = item & (kCodeChunksRow - 1);
            const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                           : (row0_lo + r);
            const bool ok = (g_r < max_rows);
            const std::int64_t gi = static_cast<std::int64_t>(ok ? g_r : 0) * stride_groups + g0;
            common::cp_async_zfill<16, Cache::cg>(sC + r * T::kCodeBytesBK + c * 16,
                                                  codes + gi * 32 + c * 16, ok ? 16 : 0);
        }
        if constexpr (T::kHighBytesBK == 8) {
            if (tid < 64) {
                const int r = tid;
                const int g_r =
                    (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                   : (row0_lo + r);
                const bool ok = (g_r < max_rows);
                const std::int64_t gi =
                    static_cast<std::int64_t>(ok ? g_r : 0) * stride_groups + g0;
                common::cp_async_zfill<8>(sH + r * 8, high + gi * kHighPerGroup, ok ? 8 : 0);
            }
        } else if constexpr (T::kHighBytesBK >= 16) {
            constexpr int kHChunks = T::kHighBytesBK / 16;
            for (int item = tid; item < 64 * kHChunks; item += kThreads) {
                const int r   = item / kHChunks;
                const int c   = item & (kHChunks - 1);
                const int g_r = (row0_hi >= 0) ? ((r < 32) ? (row0_lo + r) : (row0_hi + (r - 32)))
                                               : (row0_lo + r);
                const bool ok = (g_r < max_rows);
                const std::int64_t gi =
                    static_cast<std::int64_t>(ok ? g_r : 0) * stride_groups + g0;
                common::cp_async_zfill<16, Cache::cg>(sH + r * T::kHighBytesBK + c * 16,
                                                      high + gi * kHighPerGroup + c * 16,
                                                      ok ? 16 : 0);
            }
        }
    }
}

template <bool PreloadScales>
__device__ __forceinline__ float load_row_scale_t(const std::uint8_t* s_sr,
                                                  const std::uint8_t* g_scales, int sr_row_bytes,
                                                  std::int32_t stride_groups, std::int32_t row0_lo,
                                                  std::int32_t row0_hi, std::int32_t max_rows,
                                                  int local_row, int group_idx) {
    if constexpr (PreloadScales) {
        return __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
            s_sr + local_row * sr_row_bytes + group_idx * 2)));
    } else {
        const int g_r = (row0_hi >= 0) ? ((local_row < 32) ? (row0_lo + local_row)
                                                           : (row0_hi + (local_row - 32)))
                                       : (row0_lo + local_row);
        if (g_r >= max_rows) { return 0.0F; }
        return __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
            g_scales + (static_cast<std::int64_t>(g_r) * stride_groups + group_idx) * 2)));
    }
}

template <QType Q, int kThreads, bool PreloadScales, int BK = 64>
__device__ __forceinline__ void decode_staged_64x64_to_bf16(
    const std::uint8_t* sC, const std::uint8_t* sH, const std::uint8_t* s_sr,
    const std::uint8_t* g_scales, int sr_row_bytes, std::int32_t stride_groups,
    std::int32_t row0_lo, std::int32_t row0_hi, std::int32_t max_rows, __nv_bfloat16* As, int kt,
    int tid) {
    using T                   = IntMmaTraits<Q, BK>;
    constexpr int kChunksRow  = BK / 8;
    constexpr int kTotalItems = 64 * kChunksRow;
    if constexpr (Q == QType::Q4_G64_FP16) {
#pragma unroll
        for (int item = tid; item < kTotalItems; item += kThreads) {
            const int row   = item / kChunksRow;
            const int chunk = item & (kChunksRow - 1);
            unsigned dec[4];
            common::Q4MmaDecodeAtom::decode_eight(
                *reinterpret_cast<const unsigned*>(sC + row * T::kCodeBytesBK + chunk * 4), dec);
            common::store_vec(&As[row * BK + common::swizzle_xor_64(row, chunk * 8)],
                              make_int4(static_cast<int>(dec[0]), static_cast<int>(dec[1]),
                                        static_cast<int>(dec[2]), static_cast<int>(dec[3])));
        }
    } else if constexpr (Q == QType::Q5_G64_FP16) {
#pragma unroll
        for (int item = tid; item < kTotalItems; item += kThreads) {
            const int row   = item / kChunksRow;
            const int chunk = item & (kChunksRow - 1);
            const int g_idx = kt * T::kGroupsPerBK + (chunk >> 3);
            const float sc  = load_row_scale_t<PreloadScales>(
                s_sr, g_scales, sr_row_bytes, stride_groups, row0_lo, row0_hi, max_rows, row,
                g_idx);
            unsigned dec[4];
            common::Q5MmaDecodeAtom::decode_eight(
                *reinterpret_cast<const unsigned*>(sC + row * T::kCodeBytesBK + chunk * 4),
                sH + row * T::kHighBytesBK + chunk, sc, dec);
            common::store_vec(&As[row * BK + common::swizzle_xor_64(row, chunk * 8)],
                              make_int4(static_cast<int>(dec[0]), static_cast<int>(dec[1]),
                                        static_cast<int>(dec[2]), static_cast<int>(dec[3])));
        }
    } else if constexpr (Q == QType::Q6_G64_FP16) {
#pragma unroll
        for (int item = tid; item < kTotalItems; item += kThreads) {
            const int row   = item / kChunksRow;
            const int chunk = item & (kChunksRow - 1);
            const int g_idx = kt * T::kGroupsPerBK + (chunk >> 3);
            const float sc  = load_row_scale_t<PreloadScales>(
                s_sr, g_scales, sr_row_bytes, stride_groups, row0_lo, row0_hi, max_rows, row,
                g_idx);
            unsigned dec[4];
            common::Q6MmaDecodeAtom::decode_eight(
                *reinterpret_cast<const unsigned*>(sC + row * T::kCodeBytesBK + chunk * 4),
                sH + row * T::kHighBytesBK + chunk * 2, sc, dec);
            common::store_vec(&As[row * BK + common::swizzle_xor_64(row, chunk * 8)],
                              make_int4(static_cast<int>(dec[0]), static_cast<int>(dec[1]),
                                        static_cast<int>(dec[2]), static_cast<int>(dec[3])));
        }
    } else {
#pragma unroll
        for (int item = tid; item < kTotalItems; item += kThreads) {
            const int row   = item / kChunksRow;
            const int chunk = item & (kChunksRow - 1);
            const uint2 raw = *reinterpret_cast<const uint2*>(sC + row * T::kCodeBytesBK + chunk * 8);
            const auto* c   = reinterpret_cast<const std::int8_t*>(&raw);
            unsigned dec[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __nv_bfloat162 v = __floats2bfloat162_rn(static_cast<float>(c[2 * p]),
                                                               static_cast<float>(c[2 * p + 1]));
                dec[p]                 = *reinterpret_cast<const unsigned*>(&v);
            }
            common::store_vec(&As[row * BK + common::swizzle_xor_64(row, chunk * 8)],
                              make_int4(static_cast<int>(dec[0]), static_cast<int>(dec[1]),
                                        static_cast<int>(dec[2]), static_cast<int>(dec[3])));
        }
    }
}

// ============================================================================
// Grouped GateUp + Activation BF16 Tensor Core MMA
// 4 warps = 128 threads ALWAYS!
// - TileN=32: WarpCols=8  (WarpNT=1) -> high occupancy + deep pipeline for memory-bound T=64..512
// - TileN=64: WarpCols=16 (WarpNT=2) -> 2x As ldmatrix_x4 reuse per MMA -> 140+ TFLOPS at T=2048..4096!
// ============================================================================
enum class IntDownOutMode { AssignFp32, AtomicFp32, PackedBf16 };

template <QType Q, int TileN, int Stages, bool PreloadScales, int BK, int Warps, class Act>
__global__ __launch_bounds__(Warps * 32, (BK >= 128 && TileN >= 64) ? ((Stages == 1) ? 2 : 1) : 3) void
int_grouped_gate_up_mma_kernel(const __nv_bfloat16* __restrict__ x,
                               ExpertMatrixDeviceView gate_up_bank, GroupedRoutingBuffers grp,
                               Act act, __nv_bfloat16* __restrict__ mid_bf16, std::int32_t hidden,
                               std::int32_t intermediate) {
    using T                    = IntMmaTraits<Q, BK>;
    using SmemLayout           = IntGroupedSmem<Q, TileN, BK, Stages>;
    constexpr int kBM          = 64;
    constexpr int kBK          = BK;
    constexpr int kWarps       = Warps;
    constexpr int kThreads     = Warps * 32;
    constexpr int kWarpCols    = TileN / kWarps; // 8 for (32,4w) or (64,8w), 16 for (64,4w)
    constexpr int kWarpNT      = kWarpCols / 8;  // 1 or 2
    constexpr int kStageChunks = kBK / 8;        // 8 or 16
    constexpr int kStageIters  = (TileN * kStageChunks) / kThreads;

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    auto& smem       = *reinterpret_cast<SmemLayout*>(smem_raw);
    auto* As         = smem.As;
    auto& Bs         = smem.Bs;
    auto& sC         = smem.sC;
    auto& sH_wrap    = smem.sH_wrap;
    auto* s_sr       = smem_raw + ((sizeof(SmemLayout) + 15U) & ~15U);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;

    const std::int32_t total_jobs    = grp.meta[0];
    const std::int32_t row_blocks    = (intermediate + 31) / 32;
    const std::int32_t total_work    = total_jobs * row_blocks;
    const std::int32_t k_tiles       = hidden / kBK;
    const std::int32_t stride_groups = ((hidden + 127) & ~127) / T::kGroupK;
    const int sr_row_bytes           = ((stride_groups * 2 + 15) / 16) * 16;

    for (std::int32_t work = static_cast<std::int32_t>(blockIdx.x); work < total_work;
         work += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t job    = work / row_blocks;
        const std::int32_t rb     = work - job * row_blocks;
        const std::int32_t expert = grp.job_experts[job];
        const std::int32_t p0     = grp.job_starts[job];
        const std::int32_t cols   = grp.job_counts[job];
        const std::int32_t i0     = rb * 32;
        const bool full_rows      = (i0 + 32 <= intermediate);

        const auto mat = resolve_expert_matrix(gate_up_bank, expert);
        if (!mat.valid) {
            if (warp * kWarpCols < cols) {
                for (int r = lane; r < 32; r += 32) {
                    if (i0 + r < intermediate) {
                        for (int c = 0; c < kWarpCols; ++c) {
                            if (warp * kWarpCols + c < cols) {
                                mid_bf16[static_cast<std::int64_t>(p0 + warp * kWarpCols + c) *
                                             intermediate +
                                         i0 + r] = __float2bfloat16_rn(0.0F);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

        const auto* codes  = reinterpret_cast<const std::uint8_t*>(mat.codes);
        const auto* high   = reinterpret_cast<const std::uint8_t*>(mat.high);
        const auto* scales = reinterpret_cast<const std::uint8_t*>(mat.scales);

        const __nv_bfloat16* src_row[kStageIters];
#pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int col = (tid + it * kThreads) / kStageChunks;
            const int tok = grp.sorted_tokens[col < cols ? (p0 + col) : p0];
            src_row[it]   = x + static_cast<std::int64_t>(tok) * hidden;
        }

        auto stage_inputs = [&](int st, int kt) {
            const int k0 = kt * kBK;
#pragma unroll
            for (int it = 0; it < kStageIters; ++it) {
                const int item = tid + it * kThreads;
                const int col  = item / kStageChunks;
                const int k8   = item & (kStageChunks - 1);
                common::cp_async_zfill<16, Cache::cg>(
                    &Bs[st][col * kBK + common::swizzle_xor_64(col, k8 * 8)],
                    src_row[it] + k0 + k8 * 8, (col < cols) ? 16 : 0);
            }
            std::uint8_t* h_dst =
                (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
            stage_weight_64x64<Q, kThreads, kBK>(codes, high, sC[st], h_dst, kt, stride_groups, i0,
                                                 intermediate + i0, 2 * intermediate, full_rows,
                                                 tid);
        };

        if constexpr (PreloadScales) {
            stage_scales_all_64<kThreads>(scales, s_sr, stride_groups, i0, intermediate + i0,
                                          2 * intermediate, full_rows, tid);
        }
        common::cp_commit();

        if (k_tiles >= Stages) {
#pragma unroll
            for (int s = 0; s < Stages; ++s) {
                stage_inputs(s, s);
                common::cp_commit();
            }
        } else {
#pragma unroll
            for (int s = 0; s < Stages; ++s) {
                if (s < k_tiles) { stage_inputs(s, s); }
                common::cp_commit();
            }
        }

        float acc[4][kWarpNT][4] = {};

#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st = kt % Stages;
            common::cp_wait<Stages - 1>();
            __syncthreads();
            const std::uint8_t* h_src =
                (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
            decode_staged_64x64_to_bf16<Q, kThreads, PreloadScales, kBK>(
                sC[st], h_src, s_sr, scales, sr_row_bytes, stride_groups, i0, intermediate + i0,
                2 * intermediate, As, kt, tid);
            __syncthreads();

            if (warp * kWarpCols < cols) {
                if constexpr (Q == QType::Q4_G64_FP16) {
#pragma unroll
                    for (int grp_k = 0; grp_k < T::kGroupsPerBK; ++grp_k) {
                        float partial[4][kWarpNT][4] = {};
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int ki = grp_k * 4 + k;
                            unsigned af[4][4];
                            unsigned bf[kWarpNT][2];
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const int ar = mi * 16 + a_rowoff;
                                const int ac = ki * 16 + a_coloff;
                                common::ldmatrix_x4(
                                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    common::smem_addr(
                                        &As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                            }
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                const int br = warp * kWarpCols + ni * 8 + b_rin;
                                const int bc = ki * 16 + b_koff;
                                common::ldmatrix_x2(
                                    bf[ni][0], bf[ni][1],
                                    common::smem_addr(
                                        &Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
                                    common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1],
                                                     partial[mi][ni][2], partial[mi][ni][3],
                                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                                     bf[ni][0], bf[ni][1]);
                                }
                            }
                        }
                        const int g_idx = kt * T::kGroupsPerBK + grp_k;
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int row0 = mi * 16 + gid;
                            const int row1 = row0 + 8;
                            float s0       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       i0, intermediate + i0, 2 * intermediate,
                                                       row0, g_idx)
                                                 : 0.0F;
                            float s1       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       i0, intermediate + i0, 2 * intermediate,
                                                       row1, g_idx)
                                                 : 0.0F;
                            s0             = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                            s1             = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                                acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                                acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                                acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                            }
                        }
                    }
                } else if constexpr (Q == QType::Q8_G32_FP16) {
#pragma unroll
                    for (int grp_k = 0; grp_k < 2; ++grp_k) {
                        float partial[4][kWarpNT][4] = {};
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int ki = grp_k * 2 + k;
                            unsigned af[4][4];
                            unsigned bf[kWarpNT][2];
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const int ar = mi * 16 + a_rowoff;
                                const int ac = ki * 16 + a_coloff;
                                common::ldmatrix_x4(
                                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    common::smem_addr(
                                        &As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                            }
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                const int br = warp * kWarpCols + ni * 8 + b_rin;
                                const int bc = ki * 16 + b_koff;
                                common::ldmatrix_x2(
                                    bf[ni][0], bf[ni][1],
                                    common::smem_addr(
                                        &Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
                                    common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1],
                                                     partial[mi][ni][2], partial[mi][ni][3],
                                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                                     bf[ni][0], bf[ni][1]);
                                }
                            }
                        }
                        const int g_idx = kt * 2 + grp_k;
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int row0 = mi * 16 + gid;
                            const int row1 = row0 + 8;
                            float s0       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       i0, intermediate + i0, 2 * intermediate,
                                                       row0, g_idx)
                                                 : 0.0F;
                            float s1       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       i0, intermediate + i0, 2 * intermediate,
                                                       row1, g_idx)
                                                 : 0.0F;
                            s0             = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                            s1             = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                                acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                                acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                                acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int ki = 0; ki < (kBK / 16); ++ki) {
                        unsigned af[4][4];
                        unsigned bf[kWarpNT][2];
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int ar = mi * 16 + a_rowoff;
                            const int ac = ki * 16 + a_coloff;
                            common::ldmatrix_x4(
                                af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                        }
#pragma unroll
                        for (int ni = 0; ni < kWarpNT; ++ni) {
                            const int br = warp * kWarpCols + ni * 8 + b_rin;
                            const int bc = ki * 16 + b_koff;
                            common::ldmatrix_x2(
                                bf[ni][0], bf[ni][1],
                                common::smem_addr(
                                    &Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                                 acc[mi][ni][3], af[mi][0], af[mi][1], af[mi][2],
                                                 af[mi][3], bf[ni][0], bf[ni][1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            const int next = kt + Stages;
            if (next < k_tiles) { stage_inputs(st, next); }
            common::cp_commit();
        }
        common::cp_wait<0>();
        __syncthreads();

        if (warp * kWarpCols < cols) {
#pragma unroll
            for (int ni = 0; ni < kWarpNT; ++ni) {
                const int lc0 = warp * kWarpCols + ni * 8 + 2 * lid;
                const int lc1 = lc0 + 1;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r0 = i0 + mi * 16 + gid;
                    const int r1 = r0 + 8;
                    if (lc0 < cols) {
                        const std::int64_t base =
                            static_cast<std::int64_t>(p0 + lc0) * intermediate;
                        if (r0 < intermediate) {
                            mid_bf16[base + r0] =
                                __float2bfloat16_rn(act(acc[mi][ni][0], acc[mi + 2][ni][0]));
                        }
                        if (r1 < intermediate) {
                            mid_bf16[base + r1] =
                                __float2bfloat16_rn(act(acc[mi][ni][2], acc[mi + 2][ni][2]));
                        }
                    }
                    if (lc1 < cols) {
                        const std::int64_t base =
                            static_cast<std::int64_t>(p0 + lc1) * intermediate;
                        if (r0 < intermediate) {
                            mid_bf16[base + r0] =
                                __float2bfloat16_rn(act(acc[mi][ni][1], acc[mi + 2][ni][1]));
                        }
                        if (r1 < intermediate) {
                            mid_bf16[base + r1] =
                                __float2bfloat16_rn(act(acc[mi][ni][3], acc[mi + 2][ni][3]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Grouped Down BF16 Tensor Core MMA (4 warps = 128 threads, WarpNT=1/2!)
// ============================================================================
template <QType Q, int TileN, int Stages, bool PreloadScales, IntDownOutMode OutMode, int BK,
          int Warps>
__global__ __launch_bounds__(Warps * 32, (BK >= 128 && TileN >= 64) ? ((Stages == 1) ? 2 : 1) : 3) void
int_grouped_down_mma_kernel(const __nv_bfloat16* __restrict__ mid_bf16,
                            ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp,
                            void* __restrict__ dst_ptr, std::int32_t hidden,
                            std::int32_t intermediate, std::int32_t down_row_window) {
    using T                    = IntMmaTraits<Q, BK>;
    using SmemLayout           = IntGroupedSmem<Q, TileN, BK, Stages>;
    constexpr int kBM          = 64;
    constexpr int kBK          = BK;
    constexpr int kWarps       = Warps;
    constexpr int kThreads     = Warps * 32;
    constexpr int kWarpCols    = TileN / kWarps; // 8 or 16
    constexpr int kWarpNT      = kWarpCols / 8;  // 1 or 2
    constexpr int kStageChunks = kBK / 8;        // 8 or 16
    constexpr int kStageIters  = (TileN * kStageChunks) / kThreads;

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    auto& smem       = *reinterpret_cast<SmemLayout*>(smem_raw);
    auto* As         = smem.As;
    auto& Bs         = smem.Bs;
    auto& sC         = smem.sC;
    auto& sH_wrap    = smem.sH_wrap;
    auto* s_sr       = smem_raw + ((sizeof(SmemLayout) + 15U) & ~15U);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;

    const std::int32_t total_jobs    = grp.meta[0];
    const std::int32_t row_blocks    = (hidden + 63) / 64;
    const std::int32_t total_work    = total_jobs * row_blocks;
    const std::int32_t k_tiles       = intermediate / kBK;
    const std::int32_t stride_groups = ((intermediate + 127) & ~127) / T::kGroupK;
    const int sr_row_bytes           = ((stride_groups * 2 + 15) / 16) * 16;

    const std::int32_t full_wins =
        (down_row_window > 0 && down_row_window < row_blocks) ? (row_blocks / down_row_window) : 0;
    const std::int32_t full_tasks = full_wins * down_row_window * total_jobs;
    for (std::int32_t work = static_cast<std::int32_t>(blockIdx.x); work < total_work;
         work += static_cast<std::int32_t>(gridDim.x)) {
        std::int32_t job = 0;
        std::int32_t rb  = 0;
        if (full_wins > 0) {
            if (work < full_tasks) {
                const std::int32_t w_size = total_jobs * down_row_window;
                const std::int32_t w_idx  = work / w_size;
                const std::int32_t rem    = work - w_idx * w_size;
                job                       = rem / down_row_window;
                rb                        = w_idx * down_row_window + (rem - job * down_row_window);
            } else {
                const std::int32_t rem    = work - full_tasks;
                const std::int32_t last_w = row_blocks - full_wins * down_row_window;
                job                       = rem / last_w;
                rb                        = full_wins * down_row_window + (rem - job * last_w);
            }
        } else {
            job = work / row_blocks;
            rb  = work - job * row_blocks;
        }
        const std::int32_t expert = grp.job_experts[job];
        const std::int32_t p0     = grp.job_starts[job];
        const std::int32_t cols   = grp.job_counts[job];
        const std::int32_t h0     = rb * 64;
        const bool full_rows      = (h0 + 64 <= hidden);

        const auto mat = resolve_expert_matrix(down_bank, expert);
        if (!mat.valid) {
            if constexpr (OutMode == IntDownOutMode::AssignFp32) {
                auto* dst_fp32 = static_cast<float*>(dst_ptr);
                if (warp * kWarpCols < cols) {
                    for (int r = lane; r < 64; r += 32) {
                        if (h0 + r < hidden) {
                            for (int c = 0; c < kWarpCols; ++c) {
                                if (warp * kWarpCols + c < cols) {
                                    const std::int32_t a =
                                        grp.sorted_assign[p0 + warp * kWarpCols + c];
                                    dst_fp32[static_cast<std::int64_t>(a) * hidden + h0 + r] = 0.0F;
                                }
                            }
                        }
                    }
                }
            } else if constexpr (OutMode == IntDownOutMode::PackedBf16) {
                auto* dst_bf16 = static_cast<__nv_bfloat16*>(dst_ptr);
                if (warp * kWarpCols < cols) {
                    for (int r = lane; r < 64; r += 32) {
                        if (h0 + r < hidden) {
                            for (int c = 0; c < kWarpCols; ++c) {
                                if (warp * kWarpCols + c < cols) {
                                    const std::int32_t pos = p0 + warp * kWarpCols + c;
                                    dst_bf16[static_cast<std::int64_t>(pos) * hidden + h0 + r] =
                                        __float2bfloat16_rn(0.0F);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

        const auto* codes  = reinterpret_cast<const std::uint8_t*>(mat.codes);
        const auto* high   = reinterpret_cast<const std::uint8_t*>(mat.high);
        const auto* scales = reinterpret_cast<const std::uint8_t*>(mat.scales);

        const __nv_bfloat16* src_row[kStageIters];
#pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int col  = (tid + it * kThreads) / kStageChunks;
            const int pcol = (col < cols) ? (p0 + col) : p0;
            src_row[it]    = mid_bf16 + static_cast<std::int64_t>(pcol) * intermediate;
        }

        auto stage_inputs = [&](int st, int kt) {
            const int k0 = kt * kBK;
#pragma unroll
            for (int it = 0; it < kStageIters; ++it) {
                const int item = tid + it * kThreads;
                const int col  = item / kStageChunks;
                const int k8   = item & (kStageChunks - 1);
                common::cp_async_zfill<16, Cache::cg>(
                    &Bs[st][col * kBK + common::swizzle_xor_64(col, k8 * 8)],
                    src_row[it] + k0 + k8 * 8, (col < cols) ? 16 : 0);
            }
            std::uint8_t* h_dst =
                (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
            stage_weight_64x64<Q, kThreads, kBK>(codes, high, sC[st], h_dst, kt, stride_groups, h0,
                                                 -1, hidden, full_rows, tid);
        };

        if constexpr (PreloadScales) {
            stage_scales_all_64<kThreads>(scales, s_sr, stride_groups, h0, -1, hidden, full_rows,
                                          tid);
        }
        common::cp_commit();

        if (k_tiles >= Stages) {
#pragma unroll
            for (int s = 0; s < Stages; ++s) {
                stage_inputs(s, s);
                common::cp_commit();
            }
        } else {
#pragma unroll
            for (int s = 0; s < Stages; ++s) {
                if (s < k_tiles) { stage_inputs(s, s); }
                common::cp_commit();
            }
        }

        float acc[4][kWarpNT][4] = {};

#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st = kt % Stages;
            common::cp_wait<Stages - 1>();
            __syncthreads();
            const std::uint8_t* h_src =
                (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
            decode_staged_64x64_to_bf16<Q, kThreads, PreloadScales, kBK>(
                sC[st], h_src, s_sr, scales, sr_row_bytes, stride_groups, h0, -1, hidden, As, kt,
                tid);
            __syncthreads();

            if (warp * kWarpCols < cols) {
                if constexpr (Q == QType::Q4_G64_FP16) {
#pragma unroll
                    for (int grp_k = 0; grp_k < T::kGroupsPerBK; ++grp_k) {
                        float partial[4][kWarpNT][4] = {};
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int ki = grp_k * 4 + k;
                            unsigned af[4][4];
                            unsigned bf[kWarpNT][2];
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const int ar = mi * 16 + a_rowoff;
                                const int ac = ki * 16 + a_coloff;
                                common::ldmatrix_x4(
                                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    common::smem_addr(
                                        &As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                            }
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                const int br = warp * kWarpCols + ni * 8 + b_rin;
                                const int bc = ki * 16 + b_koff;
                                common::ldmatrix_x2(
                                    bf[ni][0], bf[ni][1],
                                    common::smem_addr(
                                        &Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
                                    common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1],
                                                     partial[mi][ni][2], partial[mi][ni][3],
                                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                                     bf[ni][0], bf[ni][1]);
                                }
                            }
                        }
                        const int g_idx = kt * T::kGroupsPerBK + grp_k;
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int row0 = mi * 16 + gid;
                            const int row1 = row0 + 8;
                            float s0       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       h0, -1, hidden, row0, g_idx)
                                                 : 0.0F;
                            float s1       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       h0, -1, hidden, row1, g_idx)
                                                 : 0.0F;
                            s0             = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                            s1             = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                                acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                                acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                                acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                            }
                        }
                    }
                } else if constexpr (Q == QType::Q8_G32_FP16) {
#pragma unroll
                    for (int grp_k = 0; grp_k < 2; ++grp_k) {
                        float partial[4][kWarpNT][4] = {};
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int ki = grp_k * 2 + k;
                            unsigned af[4][4];
                            unsigned bf[kWarpNT][2];
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const int ar = mi * 16 + a_rowoff;
                                const int ac = ki * 16 + a_coloff;
                                common::ldmatrix_x4(
                                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    common::smem_addr(
                                        &As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                            }
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                const int br = warp * kWarpCols + ni * 8 + b_rin;
                                const int bc = ki * 16 + b_koff;
                                common::ldmatrix_x2(
                                    bf[ni][0], bf[ni][1],
                                    common::smem_addr(
                                        &Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
                                    common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1],
                                                     partial[mi][ni][2], partial[mi][ni][3],
                                                     af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                                     bf[ni][0], bf[ni][1]);
                                }
                            }
                        }
                        const int g_idx = kt * 2 + grp_k;
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int row0 = mi * 16 + gid;
                            const int row1 = row0 + 8;
                            float s0       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       h0, -1, hidden, row0, g_idx)
                                                 : 0.0F;
                            float s1       = (lid == 0)
                                                 ? load_row_scale_t<PreloadScales>(
                                                       s_sr, scales, sr_row_bytes, stride_groups,
                                                       h0, -1, hidden, row1, g_idx)
                                                 : 0.0F;
                            s0             = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                            s1             = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                            for (int ni = 0; ni < kWarpNT; ++ni) {
                                acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                                acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                                acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                                acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int ki = 0; ki < (kBK / 16); ++ki) {
                        unsigned af[4][4];
                        unsigned bf[kWarpNT][2];
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int ar = mi * 16 + a_rowoff;
                            const int ac = ki * 16 + a_coloff;
                            common::ldmatrix_x4(
                                af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                        }
#pragma unroll
                        for (int ni = 0; ni < kWarpNT; ++ni) {
                            const int br = warp * kWarpCols + ni * 8 + b_rin;
                            const int bc = ki * 16 + b_koff;
                            common::ldmatrix_x2(
                                bf[ni][0], bf[ni][1],
                                common::smem_addr(
                                    &Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                                 acc[mi][ni][3], af[mi][0], af[mi][1], af[mi][2],
                                                 af[mi][3], bf[ni][0], bf[ni][1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            const int next = kt + Stages;
            if (next < k_tiles) { stage_inputs(st, next); }
            common::cp_commit();
        }
        common::cp_wait<0>();
        __syncthreads();

        if (warp * kWarpCols < cols) {
#pragma unroll
            for (int ni = 0; ni < kWarpNT; ++ni) {
                const int lc0 = warp * kWarpCols + ni * 8 + 2 * lid;
                const int lc1 = lc0 + 1;
                const bool v0 = (lc0 < cols);
                const bool v1 = (lc1 < cols);
                if constexpr (OutMode == IntDownOutMode::AtomicFp32) {
                    auto* dst_fp32 = static_cast<float*>(dst_ptr);
                    if ((hidden & 3) == 0) {
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const auto quad = common::mma_row_quad(make_float4(
                                acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]));
                            const int lc = warp * kWarpCols + ni * 8 + quad.column;
                            const int hr = h0 + mi * 16 + quad.row;
                            if (lc < cols && hr < hidden) {
                                const std::int32_t tok = grp.sorted_tokens[p0 + lc];
                                const float wt         = grp.sorted_weights[p0 + lc];
                                red_global_add_v4(
                                    dst_fp32 + static_cast<std::int64_t>(tok) * hidden + hr,
                                    quad.values.x * wt, quad.values.y * wt, quad.values.z * wt,
                                    quad.values.w * wt);
                            }
                        }
                    } else {
                        const std::int32_t tok0 = v0 ? grp.sorted_tokens[p0 + lc0] : 0;
                        const std::int32_t tok1 = v1 ? grp.sorted_tokens[p0 + lc1] : 0;
                        const float w0          = v0 ? grp.sorted_weights[p0 + lc0] : 0.0F;
                        const float w1          = v1 ? grp.sorted_weights[p0 + lc1] : 0.0F;
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int r0 = h0 + mi * 16 + gid;
                            const int r1 = r0 + 8;
                            if (v0) {
                                if (r0 < hidden) {
                                    red_global_add_f32(
                                        dst_fp32 + static_cast<std::int64_t>(tok0) * hidden + r0,
                                        acc[mi][ni][0] * w0);
                                }
                                if (r1 < hidden) {
                                    red_global_add_f32(
                                        dst_fp32 + static_cast<std::int64_t>(tok0) * hidden + r1,
                                        acc[mi][ni][2] * w0);
                                }
                            }
                            if (v1) {
                                if (r0 < hidden) {
                                    red_global_add_f32(
                                        dst_fp32 + static_cast<std::int64_t>(tok1) * hidden + r0,
                                        acc[mi][ni][1] * w1);
                                }
                                if (r1 < hidden) {
                                    red_global_add_f32(
                                        dst_fp32 + static_cast<std::int64_t>(tok1) * hidden + r1,
                                        acc[mi][ni][3] * w1);
                                }
                            }
                        }
                    }
                } else if constexpr (OutMode == IntDownOutMode::PackedBf16) {
                    auto* dst_bf16 = static_cast<__nv_bfloat16*>(dst_ptr);
                    const std::int64_t row_p0 = static_cast<std::int64_t>(p0 + lc0) * hidden;
                    const std::int64_t row_p1 = static_cast<std::int64_t>(p0 + lc1) * hidden;
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0 = h0 + mi * 16 + gid;
                        const int r1 = r0 + 8;
                        if (v0) {
                            if (r0 < hidden) { dst_bf16[row_p0 + r0] = __float2bfloat16_rn(acc[mi][ni][0]); }
                            if (r1 < hidden) { dst_bf16[row_p0 + r1] = __float2bfloat16_rn(acc[mi][ni][2]); }
                        }
                        if (v1) {
                            if (r0 < hidden) { dst_bf16[row_p1 + r0] = __float2bfloat16_rn(acc[mi][ni][1]); }
                            if (r1 < hidden) { dst_bf16[row_p1 + r1] = __float2bfloat16_rn(acc[mi][ni][3]); }
                        }
                    }
                } else {
                    auto* dst_fp32        = static_cast<float*>(dst_ptr);
                    const std::int32_t a0 = v0 ? grp.sorted_assign[p0 + lc0] : 0;
                    const std::int32_t a1 = v1 ? grp.sorted_assign[p0 + lc1] : 0;
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0 = h0 + mi * 16 + gid;
                        const int r1 = r0 + 8;
                        if (v0) {
                            if (r0 < hidden) {
                                dst_fp32[static_cast<std::int64_t>(a0) * hidden + r0] =
                                    acc[mi][ni][0];
                            }
                            if (r1 < hidden) {
                                dst_fp32[static_cast<std::int64_t>(a0) * hidden + r1] =
                                    acc[mi][ni][2];
                            }
                        }
                        if (v1) {
                            if (r0 < hidden) {
                                dst_fp32[static_cast<std::int64_t>(a1) * hidden + r0] =
                                    acc[mi][ni][1];
                            }
                            if (r1 < hidden) {
                                dst_fp32[static_cast<std::int64_t>(a1) * hidden + r1] =
                                    acc[mi][ni][3];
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
// Shared Expert MMA (4 warps = 128 threads, TileN=64, WarpNT=2)
// ============================================================================
template <QType Q, int TileN, bool PreloadScales, class Act>
__global__ __launch_bounds__(128, 3) void int_shared_gate_up_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* codes, const std::uint8_t* high,
    const std::uint8_t* scales, Act act, DeviceValidity validity,
    __nv_bfloat16* __restrict__ mid_bf16, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    using T                   = IntMmaTraits<Q>;
    constexpr int kBM         = 64;
    constexpr int kBK         = 64;
    constexpr int kStages     = 2;
    constexpr int kWarps      = 4;
    constexpr int kThreads    = 128;
    constexpr int kWarpCols   = TileN / kWarps;
    constexpr int kWarpNT     = kWarpCols / 8;
    constexpr int kStageIters = (TileN * (kBK / 8)) / kThreads;

    extern __shared__ __align__(16) std::uint8_t s_sr[];
    __shared__ __align__(16) __nv_bfloat16 As[kBM * kBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kStages][TileN * kBK];
    __shared__ __align__(16) std::uint8_t sC[kStages][kBM * T::kCodeBytesBK];
    __shared__ HighPlaneSmem<Q, kStages> sH_wrap;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int i0         = static_cast<int>(blockIdx.x) * 32;
    const int token0     = static_cast<int>(blockIdx.y) * TileN;
    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff   = (a_mat >> 1) << 3;
    const int b_rin      = lane & 7;
    const int b_koff     = ((lane >> 3) & 1) << 3;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const bool full_rows = (i0 + 32 <= intermediate);

    const std::int32_t k_tiles       = hidden / kBK;
    const std::int32_t stride_groups = ((hidden + 127) & ~127) / T::kGroupK;
    const int sr_row_bytes           = ((stride_groups * 2 + 15) / 16) * 16;

    auto stage_inputs = [&](int st, int kt) {
        const int k0 = kt * kBK;
#pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int item = tid + it * kThreads;
            const int col  = item >> 3;
            const int k8   = item & 7;
            const int tt   = token0 + col;
            common::cp_async_zfill<16, Cache::cg>(
                &Bs[st][col * kBK + common::swizzle_xor_64(col, k8 * 8)],
                x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * hidden + k0 + k8 * 8,
                (tt < tokens) ? 16 : 0);
        }
        std::uint8_t* h_dst =
            (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
        stage_weight_64x64<Q, kThreads>(codes, high, sC[st], h_dst, kt, stride_groups, i0,
                                        intermediate + i0, 2 * intermediate, full_rows, tid);
    };

    if constexpr (PreloadScales) {
        stage_scales_all_64<kThreads>(scales, s_sr, stride_groups, i0, intermediate + i0,
                                      2 * intermediate, full_rows, tid);
    }
    common::cp_commit();
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
        if (s < k_tiles) { stage_inputs(s, s); }
        common::cp_commit();
    }

    float acc[4][kWarpNT][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt & 1;
        common::cp_wait<1>();
        __syncthreads();
        const std::uint8_t* h_src =
            (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
        decode_staged_64x64_to_bf16<Q, kThreads, PreloadScales>(
            sC[st], h_src, s_sr, scales, sr_row_bytes, stride_groups, i0, intermediate + i0,
            2 * intermediate, As, kt, tid);
        __syncthreads();
        if constexpr (Q == QType::Q4_G64_FP16) {
            float partial[4][kWarpNT][4] = {};
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                unsigned af[4][4], bf[kWarpNT][2];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int ar = mi * 16 + a_rowoff, ac = ki * 16 + a_coloff;
                    common::ldmatrix_x4(
                        af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                }
#pragma unroll
                for (int ni = 0; ni < kWarpNT; ++ni) {
                    const int br = warp * kWarpCols + ni * 8 + b_rin, bc = ki * 16 + b_koff;
                    common::ldmatrix_x2(
                        bf[ni][0], bf[ni][1],
                        common::smem_addr(&Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1], partial[mi][ni][2],
                                         partial[mi][ni][3], af[mi][0], af[mi][1], af[mi][2],
                                         af[mi][3], bf[ni][0], bf[ni][1]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row0 = mi * 16 + gid, row1 = row0 + 8;
                float s0 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                            s_sr, scales, sr_row_bytes, stride_groups, i0,
                                            intermediate + i0, 2 * intermediate, row0, kt)
                                      : 0.0F;
                float s1 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                            s_sr, scales, sr_row_bytes, stride_groups, i0,
                                            intermediate + i0, 2 * intermediate, row1, kt)
                                      : 0.0F;
                s0 = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                s1 = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                for (int ni = 0; ni < kWarpNT; ++ni) {
                    acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
        } else if constexpr (Q == QType::Q8_G32_FP16) {
#pragma unroll
            for (int grp_k = 0; grp_k < 2; ++grp_k) {
                float partial[4][kWarpNT][4] = {};
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int ki = grp_k * 2 + k;
                    unsigned af[4][4], bf[kWarpNT][2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int ar = mi * 16 + a_rowoff, ac = ki * 16 + a_coloff;
                        common::ldmatrix_x4(
                            af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                    }
#pragma unroll
                    for (int ni = 0; ni < kWarpNT; ++ni) {
                        const int br = warp * kWarpCols + ni * 8 + b_rin, bc = ki * 16 + b_koff;
                        common::ldmatrix_x2(
                            bf[ni][0], bf[ni][1],
                            common::smem_addr(&Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1],
                                             partial[mi][ni][2], partial[mi][ni][3], af[mi][0],
                                             af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                        }
                    }
                }
                const int g_idx = kt * 2 + grp_k;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int row0 = mi * 16 + gid, row1 = row0 + 8;
                    float s0 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                                s_sr, scales, sr_row_bytes, stride_groups, i0,
                                                intermediate + i0, 2 * intermediate, row0, g_idx)
                                          : 0.0F;
                    float s1 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                                s_sr, scales, sr_row_bytes, stride_groups, i0,
                                                intermediate + i0, 2 * intermediate, row1, g_idx)
                                          : 0.0F;
                    s0 = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                    s1 = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                    for (int ni = 0; ni < kWarpNT; ++ni) {
                        acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                unsigned af[4][4], bf[kWarpNT][2];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int ar = mi * 16 + a_rowoff, ac = ki * 16 + a_coloff;
                    common::ldmatrix_x4(
                        af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                }
#pragma unroll
                for (int ni = 0; ni < kWarpNT; ++ni) {
                    const int br = warp * kWarpCols + ni * 8 + b_rin, bc = ki * 16 + b_koff;
                    common::ldmatrix_x2(
                        bf[ni][0], bf[ni][1],
                        common::smem_addr(&Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                         acc[mi][ni][3], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                         bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
        __syncthreads();
        if (kt + kStages < k_tiles) { stage_inputs(st, kt + kStages); }
        common::cp_commit();
    }
    common::cp_wait<0>();

#pragma unroll
    for (int ni = 0; ni < kWarpNT; ++ni) {
        const int c0 = token0 + warp * kWarpCols + ni * 8 + 2 * lid;
        const int c1 = c0 + 1;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = i0 + mi * 16 + gid;
            const int r1 = r0 + 8;
            if (c0 < tokens) {
                const bool live = validity.is_valid(c0, tokens);
                if (r0 < intermediate) {
                    mid_bf16[static_cast<std::int64_t>(c0) * intermediate + r0] =
                        __float2bfloat16_rn(live ? act(acc[mi][ni][0], acc[mi + 2][ni][0]) : 0.0F);
                }
                if (r1 < intermediate) {
                    mid_bf16[static_cast<std::int64_t>(c0) * intermediate + r1] =
                        __float2bfloat16_rn(live ? act(acc[mi][ni][2], acc[mi + 2][ni][2]) : 0.0F);
                }
            }
            if (c1 < tokens) {
                const bool live = validity.is_valid(c1, tokens);
                if (r0 < intermediate) {
                    mid_bf16[static_cast<std::int64_t>(c1) * intermediate + r0] =
                        __float2bfloat16_rn(live ? act(acc[mi][ni][1], acc[mi + 2][ni][1]) : 0.0F);
                }
                if (r1 < intermediate) {
                    mid_bf16[static_cast<std::int64_t>(c1) * intermediate + r1] =
                        __float2bfloat16_rn(live ? act(acc[mi][ni][3], acc[mi + 2][ni][3]) : 0.0F);
                }
            }
        }
    }
}

template <QType Q, int TileN, bool PreloadScales>
__global__ __launch_bounds__(128, 3) void int_shared_down_mma_kernel(
    const __nv_bfloat16* __restrict__ mid_bf16, const std::uint8_t* codes, const std::uint8_t* high,
    const std::uint8_t* scales, DeviceValidity validity, __nv_bfloat16* __restrict__ out_bf16,
    std::int32_t hidden, std::int32_t intermediate, std::int32_t tokens) {
    using T                   = IntMmaTraits<Q>;
    constexpr int kBM         = 64;
    constexpr int kBK         = 64;
    constexpr int kStages     = 2;
    constexpr int kWarps      = 4;
    constexpr int kThreads    = 128;
    constexpr int kWarpCols   = TileN / kWarps;
    constexpr int kWarpNT     = kWarpCols / 8;
    constexpr int kStageIters = (TileN * (kBK / 8)) / kThreads;

    extern __shared__ __align__(16) std::uint8_t s_sr[];
    __shared__ __align__(16) __nv_bfloat16 As[kBM * kBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kStages][TileN * kBK];
    __shared__ __align__(16) std::uint8_t sC[kStages][kBM * T::kCodeBytesBK];
    __shared__ HighPlaneSmem<Q, kStages> sH_wrap;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int h0         = static_cast<int>(blockIdx.x) * 64;
    const int token0     = static_cast<int>(blockIdx.y) * TileN;
    const int a_mat      = lane >> 3;
    const int a_rin      = lane & 7;
    const int a_rowoff   = a_rin + ((a_mat & 1) << 3);
    const int a_coloff   = (a_mat >> 1) << 3;
    const int b_rin      = lane & 7;
    const int b_koff     = ((lane >> 3) & 1) << 3;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const bool full_rows = (h0 + 64 <= hidden);

    const std::int32_t k_tiles       = intermediate / kBK;
    const std::int32_t stride_groups = ((intermediate + 127) & ~127) / T::kGroupK;
    const int sr_row_bytes           = ((stride_groups * 2 + 15) / 16) * 16;

    auto stage_inputs = [&](int st, int kt) {
        const int k0 = kt * kBK;
#pragma unroll
        for (int it = 0; it < kStageIters; ++it) {
            const int item = tid + it * kThreads;
            const int col  = item >> 3;
            const int k8   = item & 7;
            const int tt   = token0 + col;
            common::cp_async_zfill<16, Cache::cg>(
                &Bs[st][col * kBK + common::swizzle_xor_64(col, k8 * 8)],
                mid_bf16 + static_cast<std::int64_t>(tt < tokens ? tt : 0) * intermediate + k0 +
                    k8 * 8,
                (tt < tokens) ? 16 : 0);
        }
        std::uint8_t* h_dst =
            (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
        stage_weight_64x64<Q, kThreads>(codes, high, sC[st], h_dst, kt, stride_groups, h0, -1,
                                        hidden, full_rows, tid);
    };

    if constexpr (PreloadScales) {
        stage_scales_all_64<kThreads>(scales, s_sr, stride_groups, h0, -1, hidden, full_rows, tid);
    }
    common::cp_commit();
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
        if (s < k_tiles) { stage_inputs(s, s); }
        common::cp_commit();
    }

    float acc[4][kWarpNT][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt & 1;
        common::cp_wait<1>();
        __syncthreads();
        const std::uint8_t* h_src =
            (T::kHighBytesBK > 0) ? (sH_wrap.data + st * kBM * T::kHighBytesBK) : nullptr;
        decode_staged_64x64_to_bf16<Q, kThreads, PreloadScales>(
            sC[st], h_src, s_sr, scales, sr_row_bytes, stride_groups, h0, -1, hidden, As, kt, tid);
        __syncthreads();
        if constexpr (Q == QType::Q4_G64_FP16) {
            float partial[4][kWarpNT][4] = {};
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                unsigned af[4][4], bf[kWarpNT][2];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int ar = mi * 16 + a_rowoff, ac = ki * 16 + a_coloff;
                    common::ldmatrix_x4(
                        af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                }
#pragma unroll
                for (int ni = 0; ni < kWarpNT; ++ni) {
                    const int br = warp * kWarpCols + ni * 8 + b_rin, bc = ki * 16 + b_koff;
                    common::ldmatrix_x2(
                        bf[ni][0], bf[ni][1],
                        common::smem_addr(&Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1], partial[mi][ni][2],
                                         partial[mi][ni][3], af[mi][0], af[mi][1], af[mi][2],
                                         af[mi][3], bf[ni][0], bf[ni][1]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row0 = mi * 16 + gid, row1 = row0 + 8;
                float s0 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                            s_sr, scales, sr_row_bytes, stride_groups, h0, -1,
                                            hidden, row0, kt)
                                      : 0.0F;
                float s1 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                            s_sr, scales, sr_row_bytes, stride_groups, h0, -1,
                                            hidden, row1, kt)
                                      : 0.0F;
                s0 = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                s1 = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                for (int ni = 0; ni < kWarpNT; ++ni) {
                    acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
        } else if constexpr (Q == QType::Q8_G32_FP16) {
#pragma unroll
            for (int grp_k = 0; grp_k < 2; ++grp_k) {
                float partial[4][kWarpNT][4] = {};
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int ki = grp_k * 2 + k;
                    unsigned af[4][4], bf[kWarpNT][2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int ar = mi * 16 + a_rowoff, ac = ki * 16 + a_coloff;
                        common::ldmatrix_x4(
                            af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                    }
#pragma unroll
                    for (int ni = 0; ni < kWarpNT; ++ni) {
                        const int br = warp * kWarpCols + ni * 8 + b_rin, bc = ki * 16 + b_koff;
                        common::ldmatrix_x2(
                            bf[ni][0], bf[ni][1],
                            common::smem_addr(&Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            common::mma_bf16(partial[mi][ni][0], partial[mi][ni][1],
                                             partial[mi][ni][2], partial[mi][ni][3], af[mi][0],
                                             af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                        }
                    }
                }
                const int g_idx = kt * 2 + grp_k;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int row0 = mi * 16 + gid, row1 = row0 + 8;
                    float s0 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                                s_sr, scales, sr_row_bytes, stride_groups, h0, -1,
                                                hidden, row0, g_idx)
                                          : 0.0F;
                    float s1 = (lid == 0) ? load_row_scale_t<PreloadScales>(
                                                s_sr, scales, sr_row_bytes, stride_groups, h0, -1,
                                                hidden, row1, g_idx)
                                          : 0.0F;
                    s0 = __shfl_sync(0xFFFFFFFFU, s0, gid * 4);
                    s1 = __shfl_sync(0xFFFFFFFFU, s1, gid * 4);
#pragma unroll
                    for (int ni = 0; ni < kWarpNT; ++ni) {
                        acc[mi][ni][0] = fmaf(partial[mi][ni][0], s0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(partial[mi][ni][1], s0, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(partial[mi][ni][2], s1, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(partial[mi][ni][3], s1, acc[mi][ni][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                unsigned af[4][4], bf[kWarpNT][2];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int ar = mi * 16 + a_rowoff, ac = ki * 16 + a_coloff;
                    common::ldmatrix_x4(
                        af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        common::smem_addr(&As[ar * kBK + common::swizzle_xor_64(ar, ac)]));
                }
#pragma unroll
                for (int ni = 0; ni < kWarpNT; ++ni) {
                    const int br = warp * kWarpCols + ni * 8 + b_rin, bc = ki * 16 + b_koff;
                    common::ldmatrix_x2(
                        bf[ni][0], bf[ni][1],
                        common::smem_addr(&Bs[st][br * kBK + common::swizzle_xor_64(br, bc)]));
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                         acc[mi][ni][3], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                         bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
        __syncthreads();
        if (kt + kStages < k_tiles) { stage_inputs(st, kt + kStages); }
        common::cp_commit();
    }
    common::cp_wait<0>();

#pragma unroll
    for (int ni = 0; ni < kWarpNT; ++ni) {
        const int c0 = token0 + warp * kWarpCols + ni * 8 + 2 * lid;
        const int c1 = c0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = h0 + mi * 16 + gid;
            const int r1 = r0 + 8;
            if (c0 < tokens) {
                const bool live = validity.is_valid(c0, tokens);
                if (r0 < hidden) {
                    out_bf16[static_cast<std::int64_t>(c0) * hidden + r0] =
                        __float2bfloat16_rn(live ? acc[mi][ni][0] : 0.0F);
                }
                if (r1 < hidden) {
                    out_bf16[static_cast<std::int64_t>(c0) * hidden + r1] =
                        __float2bfloat16_rn(live ? acc[mi][ni][2] : 0.0F);
                }
            }
            if (c1 < tokens) {
                const bool live = validity.is_valid(c1, tokens);
                if (r0 < hidden) {
                    out_bf16[static_cast<std::int64_t>(c1) * hidden + r0] =
                        __float2bfloat16_rn(live ? acc[mi][ni][1] : 0.0F);
                }
                if (r1 < hidden) {
                    out_bf16[static_cast<std::int64_t>(c1) * hidden + r1] =
                        __float2bfloat16_rn(live ? acc[mi][ni][3] : 0.0F);
                }
            }
        }
    }
}

template <class Fn>
void dispatch_int_qtype(QType q, Fn&& fn) {
    if (q == QType::Q4_G64_FP16) { fn.template operator()<QType::Q4_G64_FP16>(); }
    else if (q == QType::Q5_G64_FP16) { fn.template operator()<QType::Q5_G64_FP16>(); }
    else if (q == QType::Q6_G64_FP16) { fn.template operator()<QType::Q6_G64_FP16>(); }
    else { fn.template operator()<QType::Q8_G32_FP16>(); }
}

std::size_t scale_sr_bytes(QType q, std::int32_t k_dim) {
    const int gk = (q == QType::Q8_G32_FP16) ? 32 : 64;
    const int sg = ((k_dim + 127) & ~127) / gk;
    if (sg > kMaxPreloadScaleGroups) { return 0; }
    const int row_bytes = ((sg * 2 + 15) / 16) * 16;
    return static_cast<std::size_t>(64) * row_bytes;
}

} // namespace

void launch_int_grouped_mma(const __nv_bfloat16* x, std::int32_t tokens, const RoutedMoeSpec& spec,
                            const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                            const float* route_weights, DeviceSubset subset,
                            DeviceValidity validity, MoeHitCounter hit_counter,
                            const __nv_bfloat16* shared_out, const float* shared_coeff,
                            const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                            const IntMoeScratch& scratch, int sm_count, std::size_t l2_bytes,
                            int queued_ctas_per_sm, int tile_n, bool use_atomic,
                            cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const std::int32_t K = spec.top_k;

    const int avg_load = (tokens * K) / std::max(1, spec.experts);
    int tn             = (avg_load >= 24) ? 64 : 32;
    if (tile_n <= 32 && tn > 32) { tn = 32; }

    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, K, tn, subset, validity,
                        hit_counter, scratch.grp, stream);

    const int max_jobs    = (tokens * K) / tn + spec.experts;
    const int block_cap   = sm_count * std::max(queued_ctas_per_sm, 32);
    const int gate_blocks = std::max(1, std::min(max_jobs * ((I + 31) / 32), block_cap));
    const int down_blocks = std::max(1, std::min(max_jobs * ((H + 63) / 64), block_cap));

    (void)l2_bytes;
    const std::size_t gu_sr = scale_sr_bytes(spec.ffn.gate_up_qtype, H);
    const std::size_t dn_sr = scale_sr_bytes(spec.ffn.down_qtype, I);
    const bool small_sm     = (sm_count <= 64);
    const bool gu_bk128 =
        (spec.ffn.gate_up_qtype != QType::Q8_G32_FP16) && ((H % 128) == 0) && small_sm;
    const bool dn_bk128 =
        (spec.ffn.down_qtype != QType::Q8_G32_FP16) && ((I % 128) == 0) && small_sm;

    auto launch_gu = [&]<int TN, bool Preload>() {
        dispatch_int_qtype(spec.ffn.gate_up_qtype, [&]<QType Q>() {
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                auto invoke = [&]<int Stages, int BK, int Warps>() {
                    using Smem = IntGroupedSmem<Q, TN, BK, Stages>;
                    const std::size_t smem_bytes =
                        ((sizeof(Smem) + 15U) & ~15U) + (Preload ? gu_sr : 0U);
                    auto k = int_grouped_gate_up_mma_kernel<Q, TN, Stages, Preload, BK, Warps,
                                                            decltype(act)>;
                    if (smem_bytes > 48U * 1024U) {
                        CUDA_CHECK(cudaFuncSetAttribute(
                            k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(smem_bytes)));
                    }
                    k<<<gate_blocks, Warps * 32, smem_bytes, stream>>>(x, bank.gate_up, scratch.grp,
                                                                       act, scratch.mid_bf16, H, I);
                };
                if constexpr (TN == 64) {
                    if (small_sm) {
                        if constexpr (Q != QType::Q8_G32_FP16) {
                            if (gu_bk128 && avg_load <= 80) {
                                // Spread/medium load: 36 KB SMEM -> 2 CTAs/SM + full 64B weight reads!
                                invoke.template operator()<1, 128, 8>();
                                return;
                            }
                        }
                        // Packed/dense load: 32 KB SMEM -> 3 CTAs/SM = 24 warps/SM!
                        invoke.template operator()<2, 64, 8>();
                    } else {
                        invoke.template operator()<2, 64, 4>();
                    }
                    return;
                }
                if constexpr (Q != QType::Q8_G32_FP16) {
                    if (gu_bk128) {
                        invoke.template operator()<2, 128, 4>();
                        return;
                    }
                }
                if constexpr (TN == 32 && Q == QType::Q4_G64_FP16) {
                    if (avg_load <= 16 && gu_sr <= 4096) {
                        invoke.template operator()<6, 64, 4>();
                    } else {
                        invoke.template operator()<2, 64, 4>();
                    }
                } else if constexpr (TN == 32 && Q == QType::Q8_G32_FP16) {
                    invoke.template operator()<3, 64, 4>();
                } else {
                    invoke.template operator()<2, 64, 4>();
                }
            });
        });
    };
    if (tn == 32) {
        if (gu_sr > 0) { launch_gu.template operator()<32, true>(); }
        else { launch_gu.template operator()<32, false>(); }
    } else {
        if (gu_sr > 0) { launch_gu.template operator()<64, true>(); }
        else { launch_gu.template operator()<64, false>(); }
    }
    CUDA_CHECK(cudaGetLastError());

    const int dn_row_win = 0;

    auto launch_dn = [&]<int TN, bool Preload, IntDownOutMode Mode>(void* dst) {
        dispatch_int_qtype(spec.ffn.down_qtype, [&]<QType Q>() {
            auto invoke = [&]<int Stages, int BK, int Warps>() {
                using Smem = IntGroupedSmem<Q, TN, BK, Stages>;
                const std::size_t smem_bytes =
                    ((sizeof(Smem) + 15U) & ~15U) + (Preload ? dn_sr : 0U);
                auto k = int_grouped_down_mma_kernel<Q, TN, Stages, Preload, Mode, BK, Warps>;
                if (smem_bytes > 48U * 1024U) {
                    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem_bytes)));
                }
                k<<<down_blocks, Warps * 32, smem_bytes, stream>>>(
                    scratch.mid_bf16, bank.down, scratch.grp, dst, H, I, dn_row_win);
            };
            if constexpr (TN == 64) {
                if (small_sm) {
                    if constexpr (Q != QType::Q8_G32_FP16) {
                        if (dn_bk128 && avg_load <= 80) {
                            // Spread/medium load: 38 KB SMEM -> 2 CTAs/SM + 16B Q5 high-plane reads!
                            invoke.template operator()<1, 128, 8>();
                            return;
                        }
                    }
                    // Packed/dense load: 30-32 KB SMEM -> 3 CTAs/SM = 24 warps/SM!
                    invoke.template operator()<2, 64, 8>();
                } else {
                    invoke.template operator()<2, 64, 4>();
                }
                return;
            }
            if constexpr (Q != QType::Q8_G32_FP16) {
                if (dn_bk128) {
                    invoke.template operator()<2, 128, 4>();
                    return;
                }
            }
            if constexpr (TN == 32 && Q == QType::Q8_G32_FP16) {
                invoke.template operator()<3, 64, 4>();
            } else {
                invoke.template operator()<2, 64, 4>();
            }
        });
    };

    if (scratch.packed_contrib != nullptr && scratch.grp.assign_to_packed != nullptr) {
        if (tn == 32) {
            if (dn_sr > 0) {
                launch_dn.template operator()<32, true, IntDownOutMode::PackedBf16>(
                    scratch.packed_contrib);
            } else {
                launch_dn.template operator()<32, false, IntDownOutMode::PackedBf16>(
                    scratch.packed_contrib);
            }
        } else {
            if (dn_sr > 0) {
                launch_dn.template operator()<64, true, IntDownOutMode::PackedBf16>(
                    scratch.packed_contrib);
            } else {
                launch_dn.template operator()<64, false, IntDownOutMode::PackedBf16>(
                    scratch.packed_contrib);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        launch_combine_packed_bf16_contributions(
            scratch.packed_contrib, scratch.grp.assign_to_packed, route_weights, shared_out,
            shared_coeff, residual, out, out_dtype, epilogue, validity, H, tokens, K, stream);
    } else if (use_atomic) {
        launch_zero_fp32_buffer(scratch.routed_sum, static_cast<std::size_t>(tokens) * H, stream);
        if (tn == 32) {
            if (dn_sr > 0) {
                launch_dn.template operator()<32, true, IntDownOutMode::AtomicFp32>(
                    scratch.routed_sum);
            } else {
                launch_dn.template operator()<32, false, IntDownOutMode::AtomicFp32>(
                    scratch.routed_sum);
            }
        } else {
            if (dn_sr > 0) {
                launch_dn.template operator()<64, true, IntDownOutMode::AtomicFp32>(
                    scratch.routed_sum);
            } else {
                launch_dn.template operator()<64, false, IntDownOutMode::AtomicFp32>(
                    scratch.routed_sum);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        launch_finalize_routed_sum(scratch.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
    } else {
        if (tn == 32) {
            if (dn_sr > 0) {
                launch_dn.template operator()<32, true, IntDownOutMode::AssignFp32>(
                    scratch.contributions);
            } else {
                launch_dn.template operator()<32, false, IntDownOutMode::AssignFp32>(
                    scratch.contributions);
            }
        } else {
            if (dn_sr > 0) {
                launch_dn.template operator()<64, true, IntDownOutMode::AssignFp32>(
                    scratch.contributions);
            } else {
                launch_dn.template operator()<64, false, IntDownOutMode::AssignFp32>(
                    scratch.contributions);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        launch_combine_contributions(scratch.contributions, route_ids, route_weights, subset,
                                     shared_out, shared_coeff, residual, out, out_dtype, epilogue,
                                     validity, H, tokens, K, stream);
    }
}

void launch_int_shared_expert(const __nv_bfloat16* x, std::int32_t tokens, const MoeFfnSpec& spec,
                              const SharedExpertWeights& weights, DeviceValidity validity,
                              float* mid_fp32, __nv_bfloat16* mid_bf16, __nv_bfloat16* out_bf16,
                              int small_t_limit, cudaStream_t stream) {
    if (tokens <= small_t_limit || mid_bf16 == nullptr) {
        launch_int_shared_decode_internal(x, tokens, spec, weights, validity, mid_fp32, out_bf16,
                                          stream);
        return;
    }
    const auto* gu_c = reinterpret_cast<const std::uint8_t*>(weights.gate_up.qdata);
    const auto* gu_h = reinterpret_cast<const std::uint8_t*>(weights.gate_up.qhigh);
    const auto* gu_s = reinterpret_cast<const std::uint8_t*>(weights.gate_up.scales);
    const auto* dn_c = reinterpret_cast<const std::uint8_t*>(weights.down.qdata);
    const auto* dn_h = reinterpret_cast<const std::uint8_t*>(weights.down.qhigh);
    const auto* dn_s = reinterpret_cast<const std::uint8_t*>(weights.down.scales);

    const std::size_t gu_sr = scale_sr_bytes(spec.gate_up_qtype, spec.hidden);
    const std::size_t dn_sr = scale_sr_bytes(spec.down_qtype, spec.intermediate);

    const dim3 gu_grid((spec.intermediate + 31) / 32, (tokens + 63) / 64);
    dispatch_int_qtype(spec.gate_up_qtype, [&]<QType Q>() {
        dispatch_moe_activation(spec.activation, [&](auto act) {
            if (gu_sr > 0) {
                int_shared_gate_up_mma_kernel<Q, 64, true><<<gu_grid, 128, gu_sr, stream>>>(
                    x, gu_c, gu_h, gu_s, act, validity, mid_bf16, spec.hidden, spec.intermediate,
                    tokens);
            } else {
                int_shared_gate_up_mma_kernel<Q, 64, false><<<gu_grid, 128, 0, stream>>>(
                    x, gu_c, gu_h, gu_s, act, validity, mid_bf16, spec.hidden, spec.intermediate,
                    tokens);
            }
        });
    });
    CUDA_CHECK(cudaGetLastError());

    const dim3 dn_grid((spec.hidden + 63) / 64, (tokens + 63) / 64);
    dispatch_int_qtype(spec.down_qtype, [&]<QType Q>() {
        if (dn_sr > 0) {
            int_shared_down_mma_kernel<Q, 64, true><<<dn_grid, 128, dn_sr, stream>>>(
                mid_bf16, dn_c, dn_h, dn_s, validity, out_bf16, spec.hidden, spec.intermediate,
                tokens);
        } else {
            int_shared_down_mma_kernel<Q, 64, false><<<dn_grid, 128, 0, stream>>>(
                mid_bf16, dn_c, dn_h, dn_s, validity, out_bf16, spec.hidden, spec.intermediate,
                tokens);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
