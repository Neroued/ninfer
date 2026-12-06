#pragma once
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/launch.h"
#include "core/device.h"
#include "core/weight.h"
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/workspace.h"

#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

struct Q4TopKOutput {
    std::uint64_t* partial_keys;
    const std::int32_t* row_to_global_ids;
    std::int32_t producer_groups;
    std::int32_t valid_rows = kLinearTopKMappedRows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int group = row / kLinearTopK;
        const int rank  = row % kLinearTopK;
        const std::int64_t offset =
            (static_cast<std::int64_t>(token) * producer_groups + group) * kLinearTopK + rank;
        partial_keys[offset] = row < valid_rows
                                   ? common::score_id_order_key(
                                         value, row_to_global_ids ? row_to_global_ids[row] : row)
                                   : 0;
    }
};

using Q4GroupedWarpSort = cub::WarpMergeSort<std::uint64_t, 4, 32>;

// Signed 4-bit integers [-8, 7] map exactly to BF16 via (128 + (nibble ^ 8)) - 136.
__device__ __forceinline__ unsigned q4_pair_to_bf16x2(std::uint8_t code) {
    const unsigned lo     = (static_cast<unsigned>(code) & 15u) ^ 8u;
    const unsigned hi     = (static_cast<unsigned>(code) >> 4) ^ 8u;
    const unsigned biased = (lo | (hi << 16)) | 0x43004300u;
    unsigned result;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(biased), "r"(0x43084308u));
    return result;
}

__device__ __forceinline__ int q4_topk_swizzle(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// Row-parallel Tensor Core Q4 MMA + single CTA-end 128-key Top-K sort.
// 8 warps each own 16 complete rows (128 rows/CTA = kLinearTopKGroupedRows), loading full
// 128B-aligned code lines (kBlockK=256) with Cache::ca and 8B/16B coalesced scale loads,
// zero cross-warp K-reduction, and one WarpMergeSort per CTA.
template <int kHidden, int Capacity, Cache WeightCache = Cache::ca>
__global__ __launch_bounds__(256, 2) void q4_grouped_ksplit_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const std::int32_t* __restrict__ row_to_global_ids,
    std::int32_t valid_rows, std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups,
    int columns) {
    constexpr int kWarps         = 8;
    constexpr int kThreads       = kWarps * 32;
    constexpr int kRowsPerWarp   = 16;
    constexpr int kBlockRows     = kWarps * kRowsPerWarp; // 128
    constexpr int kBlockK        = 256;                   // 4 Q4 groups = 128B full cache line/row
    constexpr int kGroupsPerStep = kBlockK / 64;          // 4
    constexpr int kStages        = 2;
    constexpr int kTileCols      = Capacity;
    constexpr int kTokenMmas     = kTileCols / 8;
    constexpr int kGroupsPerRow  = kHidden / 64;
    constexpr int kKTiles        = kHidden / kBlockK;
    constexpr int kCodeRowBytes  = kHidden / 2;
    constexpr int kScaleRowBytes = kGroupsPerRow * 2;
    constexpr bool kPreloadScale = (kHidden == 2048 && Capacity <= 8);
    static_assert(kBlockRows == kLinearTopKGroupedRows && (kHidden % kBlockK) == 0);
    static_assert(Capacity == 8 || Capacity == 16);

    union ReusableStorage {
        struct {
            alignas(16) std::uint8_t codes[kStages][kBlockRows][kBlockK / 2];
            alignas(16) std::uint16_t scales[kPreloadScale ? 1 : kStages][kBlockRows]
                                            [kPreloadScale ? kGroupsPerRow : kGroupsPerStep];
            alignas(16) __nv_bfloat16 x[kStages][kGroupsPerStep][kTileCols][64];
        } staging;

        struct {
            alignas(16) float scores[kBlockRows][kTileCols];
            typename Q4GroupedWarpSort::TempStorage sort[kWarps];
        } epilogue;
    };

    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<ReusableStorage*>(shared_bytes);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int cta_row0 = static_cast<int>(blockIdx.x) * kBlockRows;

    if constexpr (kPreloadScale) {
        // All 128 rows x 64B scales = 8 KiB contiguous: load once via 16B coalesced cp.async.
        constexpr int kScaleVecs = kBlockRows * (kScaleRowBytes / 16); // 512
        for (int item = tid; item < kScaleVecs; item += kThreads) {
            const int row = item >> 2, chunk = item & 3;
            common::cp_async<16, WeightCache>(
                &reusable.staging.scales[0][row][chunk * 8],
                scales + static_cast<std::int64_t>(cta_row0 + row) * kScaleRowBytes + chunk * 16);
        }
    }

    const auto stage_tile = [&](int slot, int k_tile) {
        const int code_col0 = k_tile * (kBlockK / 2);
        // 128 rows x 8 uint4 (128B full line) = 1024 uint4 -> 4 passes across 256 threads.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int item  = tid + pass * kThreads;
            const int row   = item >> 3;
            const int chunk = item & 7;
            common::cp_async<16, WeightCache>(
                &reusable.staging.codes[slot][row][chunk * 16],
                codes + static_cast<std::int64_t>(cta_row0 + row) * kCodeRowBytes + code_col0 +
                    chunk * 16);
        }
        if constexpr (!kPreloadScale) {
            if (tid < kBlockRows) {
                common::cp_async<8, WeightCache>(
                    &reusable.staging.scales[slot][tid][0],
                    scales + static_cast<std::int64_t>(cta_row0 + tid) * kScaleRowBytes +
                        k_tile * (kGroupsPerStep * 2));
            }
        }
        constexpr int kXItems = kGroupsPerStep * Capacity * 8;
        for (int item = tid; item < kXItems; item += kThreads) {
            const int k8             = (item & 7) << 3;
            const int tok_g          = item >> 3;
            const int tok            = tok_g % Capacity;
            const int g              = tok_g / Capacity;
            const bool valid         = tok < columns;
            const std::int64_t index = valid ? static_cast<std::int64_t>(tok) * kHidden +
                                                   k_tile * kBlockK + g * 64 + k8
                                             : 0;
            common::cp_async_zfill<16, Cache::ca>(
                &reusable.staging.x[slot][g][tok][q4_topk_swizzle(tok, k8)], hidden + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    stage_tile(0, 0);
    stage_tile(1, 1);

    float acc[kTokenMmas][4] = {};
    const int row0           = warp * kRowsPerWarp;

#pragma unroll 1
    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        const int slot = k_tile & 1;
        if (k_tile + 1 < kKTiles)
            common::cp_wait<1>();
        else
            common::cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int g = 0; g < kGroupsPerStep; ++g) {
            float group_acc[kTokenMmas][4] = {};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int byte0 = g * 32 + ks * 8 + lid;
                const unsigned a0 =
                    q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid][byte0]);
                const unsigned a1 =
                    q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid + 8][byte0]);
                const unsigned a2 =
                    q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid][byte0 + 4]);
                const unsigned a3 =
                    q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid + 8][byte0 + 4]);
#pragma unroll
                for (int ni = 0; ni < kTokenMmas; ++ni) {
                    const int br = ni * 8 + (lane & 7);
                    const int bk = ks * 16 + (((lane >> 3) & 1) << 3);
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &reusable.staging.x[slot][g][br][q4_topk_swizzle(br, bk)]));
                    common::mma_bf16(group_acc[ni][0], group_acc[ni][1], group_acc[ni][2],
                                     group_acc[ni][3], a0, a1, a2, a3, b0, b1);
                }
            }
            const int sc_slot = kPreloadScale ? 0 : slot;
            const int sc_col  = kPreloadScale ? (k_tile * kGroupsPerStep + g) : g;
            const float top =
                __half2float(__ushort_as_half(reusable.staging.scales[sc_slot][row0 + gid][sc_col]));
            const float bottom = __half2float(
                __ushort_as_half(reusable.staging.scales[sc_slot][row0 + gid + 8][sc_col]));
#pragma unroll
            for (int ni = 0; ni < kTokenMmas; ++ni) {
                acc[ni][0] = fmaf(group_acc[ni][0], top, acc[ni][0]);
                acc[ni][1] = fmaf(group_acc[ni][1], top, acc[ni][1]);
                acc[ni][2] = fmaf(group_acc[ni][2], bottom, acc[ni][2]);
                acc[ni][3] = fmaf(group_acc[ni][3], bottom, acc[ni][3]);
            }
        }

        if (k_tile + kStages < kKTiles) {
            __syncthreads();
            stage_tile(slot, k_tile + kStages);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int ni = 0; ni < kTokenMmas; ++ni) {
        const int col0                                     = ni * 8 + 2 * lid;
        reusable.epilogue.scores[row0 + gid][col0]         = acc[ni][0];
        reusable.epilogue.scores[row0 + gid][col0 + 1]     = acc[ni][1];
        reusable.epilogue.scores[row0 + gid + 8][col0]     = acc[ni][2];
        reusable.epilogue.scores[row0 + gid + 8][col0 + 1] = acc[ni][3];
    }
    __syncthreads();

    const int group = static_cast<int>(blockIdx.x);
    for (int col = warp; col < columns; col += kWarps) {
        std::uint64_t keys[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local_row = lane + i * 32;
            const int row       = cta_row0 + local_row;
            if (row < valid_rows) {
                const int global_id = row_to_global_ids ? row_to_global_ids[row] : row;
                keys[i] =
                    common::score_id_order_key(reusable.epilogue.scores[local_row][col], global_id);
            } else {
                keys[i] = 0;
            }
        }
        Q4GroupedWarpSort(reusable.epilogue.sort[warp]).Sort(keys, common::ScoreIdOrderGreater{});
        if (lane < kLinearTopK / 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rank = lane * 4 + i;
                const std::int64_t dst =
                    (static_cast<std::int64_t>(col) * producer_groups + group) * kLinearTopK +
                    rank;
                partial_keys[dst] = keys[i];
            }
        }
    }
}

// 256B-contiguous-row Tensor Core Q4 MMA for Capacity==8 (kBlockK=512, 2 passes x 64 rows = 128
// rows/CTA, 4 M-warps x 2 K-warps, 16B coalesced scales, 49.0 KiB SMEM -> 2 CTAs/SM, 1 sort/CTA).
template <int kHidden, Cache WeightCache = Cache::ca>
__global__ __launch_bounds__(256, 2) void q4_grouped_k512_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const std::int32_t* __restrict__ row_to_global_ids,
    std::int32_t valid_rows, std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups,
    int columns) {
    constexpr int kWarps         = 8;
    constexpr int kThreads       = kWarps * 32;
    constexpr int kMWarps        = 4;
    constexpr int kKWarps        = 2;
    constexpr int kRowsPerWarp   = 16;
    constexpr int kPassRows      = kMWarps * kRowsPerWarp; // 64
    constexpr int kBlockRows     = kLinearTopKGroupedRows; // 128
    constexpr int kPasses        = kBlockRows / kPassRows; // 2
    constexpr int kBlockK        = 512;                    // 8 Q4 groups = 256B contiguous/row
    constexpr int kGroupsPerStep = kBlockK / 64;           // 8
    constexpr int kGroupsPerWarp = kGroupsPerStep / kKWarps; // 4
    constexpr int kStages        = 2;
    constexpr int kTileCols      = 8;
    constexpr int kGroupsPerRow  = kHidden / 64;
    constexpr int kKTiles        = kHidden / kBlockK;
    constexpr int kCodeRowBytes  = kHidden / 2;
    constexpr int kScaleRowBytes = kGroupsPerRow * 2;
    static_assert(kBlockRows == 128 && (kHidden % kBlockK) == 0);

    union ReusableStorage {
        struct {
            alignas(16) std::uint8_t codes[kStages][kPassRows][kBlockK / 2]; // 32 KiB
            alignas(16) std::uint16_t scales[kStages][kPassRows][kGroupsPerStep]; // 1 KiB
            alignas(16) __nv_bfloat16 x[kStages][kGroupsPerStep][kTileCols][64];  // 16 KiB
        } staging;

        alignas(16) float partial[kMWarps][32][4]; // 2 KiB

        struct {
            alignas(16) float scores[kBlockRows][kTileCols];
            typename Q4GroupedWarpSort::TempStorage sort[kWarps];
        } epilogue;
    };

    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<ReusableStorage*>(shared_bytes);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int warp_m   = warp >> 1; // 0..3
    const int warp_k   = warp & 1;  // 0..1
    const int cta_row0 = static_cast<int>(blockIdx.x) * kBlockRows;

    const auto stage_tile = [&](int slot, int pass_row0, int k_tile) {
        const int code_col0 = k_tile * (kBlockK / 2);
        // 64 rows x 16 uint4 (256B contiguous/row) = 1024 uint4 -> 4 passes across 256 threads.
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int item  = tid + p * kThreads;
            const int row   = item >> 4;
            const int chunk = item & 15;
            common::cp_async<16, WeightCache>(
                &reusable.staging.codes[slot][row][chunk * 16],
                codes + static_cast<std::int64_t>(pass_row0 + row) * kCodeRowBytes + code_col0 +
                    chunk * 16);
        }
        if (tid < kPassRows) {
            // 16B coalesced scale load (8 x uint16) per row.
            common::cp_async<16, WeightCache>(
                &reusable.staging.scales[slot][tid][0],
                scales + static_cast<std::int64_t>(pass_row0 + tid) * kScaleRowBytes +
                    k_tile * (kGroupsPerStep * 2));
        }
        // 8 groups x 8 tokens x 8 uint4 = 512 uint4 -> 2 passes across 256 threads.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int item           = tid + p * kThreads;
            const int k8             = (item & 7) << 3;
            const int tok            = (item >> 3) & 7;
            const int g              = item >> 6;
            const bool valid         = tok < columns;
            const std::int64_t index = valid ? static_cast<std::int64_t>(tok) * kHidden +
                                                   k_tile * kBlockK + g * 64 + k8
                                             : 0;
            common::cp_async_zfill<16, Cache::ca>(
                &reusable.staging.x[slot][g][tok][q4_topk_swizzle(tok, k8)], hidden + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    float saved_pass[kPasses][4];
    const int row0 = warp_m * kRowsPerWarp;

#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int pass_row0 = cta_row0 + pass * kPassRows;
        stage_tile(0, pass_row0, 0);
        stage_tile(1, pass_row0, 1);

        float acc[4] = {};
#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            const int slot = k_tile & 1;
            if (k_tile + 1 < kKTiles)
                common::cp_wait<1>();
            else
                common::cp_wait<0>();
            __syncthreads();

#pragma unroll
            for (int lg = 0; lg < kGroupsPerWarp; ++lg) {
                const int g          = warp_k * kGroupsPerWarp + lg;
                float group_acc[4]   = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int byte0 = g * 32 + ks * 8 + lid;
                    const unsigned a0 =
                        q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid][byte0]);
                    const unsigned a1 =
                        q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid + 8][byte0]);
                    const unsigned a2 =
                        q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid][byte0 + 4]);
                    const unsigned a3 =
                        q4_pair_to_bf16x2(reusable.staging.codes[slot][row0 + gid + 8][byte0 + 4]);
                    const int br = lane & 7;
                    const int bk = ks * 16 + (((lane >> 3) & 1) << 3);
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &reusable.staging.x[slot][g][br][q4_topk_swizzle(br, bk)]));
                    common::mma_bf16(group_acc[0], group_acc[1], group_acc[2], group_acc[3], a0, a1,
                                     a2, a3, b0, b1);
                }
                const float top =
                    __half2float(__ushort_as_half(reusable.staging.scales[slot][row0 + gid][g]));
                const float bottom = __half2float(
                    __ushort_as_half(reusable.staging.scales[slot][row0 + gid + 8][g]));
                acc[0] = fmaf(group_acc[0], top, acc[0]);
                acc[1] = fmaf(group_acc[1], top, acc[1]);
                acc[2] = fmaf(group_acc[2], bottom, acc[2]);
                acc[3] = fmaf(group_acc[3], bottom, acc[3]);
            }

            if (k_tile + kStages < kKTiles) {
                __syncthreads();
                stage_tile(slot, pass_row0, k_tile + kStages);
            }
        }

        common::cp_wait<0>();
        __syncthreads();
        if (warp_k == 1) {
            common::store_vec(reusable.partial[warp_m][lane],
                              make_float4(acc[0], acc[1], acc[2], acc[3]));
        }
        __syncthreads();
        if (warp_k == 0) {
            const float4 partner = common::load_vec<float4>(reusable.partial[warp_m][lane]);
            saved_pass[pass][0]  = acc[0] + partner.x;
            saved_pass[pass][1]  = acc[1] + partner.y;
            saved_pass[pass][2]  = acc[2] + partner.z;
            saved_pass[pass][3]  = acc[3] + partner.w;
        }
        __syncthreads();
    }

    if (warp_k == 0) {
        const int col0 = 2 * lid;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r                                       = pass * kPassRows + row0 + gid;
            reusable.epilogue.scores[r][col0]                 = saved_pass[pass][0];
            reusable.epilogue.scores[r][col0 + 1]             = saved_pass[pass][1];
            reusable.epilogue.scores[r + 8][col0]             = saved_pass[pass][2];
            reusable.epilogue.scores[r + 8][col0 + 1]         = saved_pass[pass][3];
        }
    }
    __syncthreads();

    const int group = static_cast<int>(blockIdx.x);
    for (int col = warp; col < columns; col += kWarps) {
        std::uint64_t keys[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local_row = lane + i * 32;
            const int row       = cta_row0 + local_row;
            if (row < valid_rows) {
                const int global_id = row_to_global_ids ? row_to_global_ids[row] : row;
                keys[i] =
                    common::score_id_order_key(reusable.epilogue.scores[local_row][col], global_id);
            } else {
                keys[i] = 0;
            }
        }
        Q4GroupedWarpSort(reusable.epilogue.sort[warp]).Sort(keys, common::ScoreIdOrderGreater{});
        if (lane < kLinearTopK / 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rank = lane * 4 + i;
                const std::int64_t dst =
                    (static_cast<std::int64_t>(col) * producer_groups + group) * kLinearTopK +
                    rank;
                partial_keys[dst] = keys[i];
            }
        }
    }
}

template <int kHidden, int Capacity, std::int32_t kValidRows>
void launch_q4_topk_grouped(const Tensor& hidden, const Weight& head,
                            const Tensor* row_to_global_ids, const LinearTopKWorkspace& workspace,
                            cudaStream_t stream) {
    if constexpr (Capacity == 8 && kHidden >= 5120) {
        constexpr int kSharedBytes = 2 * 64 * 256 + 2 * 64 * 16 + 2 * 8 * 8 * 64 * 2;
        constexpr auto kernel      = q4_grouped_k512_topk_kernel<kHidden, Cache::ca>;
        const int shared           = common::prepare_shared<kSharedBytes, kernel, true>();
        kernel<<<workspace.producer_groups, 256, shared, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const std::uint8_t*>(head.scales),
            row_to_global_ids ? static_cast<const std::int32_t*>(row_to_global_ids->data) : nullptr,
            kValidRows, static_cast<std::uint64_t*>(workspace.partial_keys.data),
            workspace.producer_groups, hidden.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int kBlockRows     = kLinearTopKGroupedRows;
    constexpr int kBlockK        = 256;
    constexpr int kGroupsPerStep = kBlockK / 64;
    constexpr int kGroupsPerRow  = kHidden / 64;
    constexpr bool kPreloadScale = (kHidden == 2048 && Capacity <= 8);
    constexpr int kStagingBytes  = 2 * kBlockRows * (kBlockK / 2) +
                                  (kPreloadScale ? 1 : 2) * kBlockRows *
                                      (kPreloadScale ? kGroupsPerRow : kGroupsPerStep) * 2 +
                                  2 * kGroupsPerStep * Capacity * 64 * 2;
    constexpr int kSharedBytes = (kStagingBytes + 15) / 16 * 16;
    constexpr auto kernel      = q4_grouped_ksplit_topk_kernel<kHidden, Capacity, Cache::ca>;
    const int shared           = common::prepare_shared<kSharedBytes, kernel, true>();
    kernel<<<workspace.producer_groups, 256, shared, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const std::uint8_t*>(head.qdata),
        static_cast<const std::uint8_t*>(head.scales),
        row_to_global_ids ? static_cast<const std::int32_t*>(row_to_global_ids->data) : nullptr,
        kValidRows, static_cast<std::uint64_t*>(workspace.partial_keys.data),
        workspace.producer_groups, hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace
} // namespace ninfer::ops::detail
