#pragma once

#include "ops/softmax_attention/qsa/indexer/arguments.h"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"

namespace ninfer::ops::detail::qsa {

template <int QueryTile, bool Vector, int Threads = (QueryTile > 16 ? QueryTile * 8 : 128),
          int IndexHeads = kIndexHeads, int IndexHeadDim = kIndexHeadDim,
          Cache KeyCache = Cache::cg, class Arguments, class Store>
__device__ __forceinline__ void indexer_score_tile(const Arguments& a, int b, int start,
                                                   int first_key, int key_end, int key_stride,
                                                   __nv_bfloat16* pipe, Store store) {
    constexpr int KeyTile       = kIndexerStageKeys<IndexHeadDim>;
    constexpr int WarpsPerGroup = (Threads / 32) / (QueryTile / 4);
    constexpr int KeyGroups     = KeyTile / 8 < WarpsPerGroup ? KeyTile / 8 : WarpsPerGroup;
    constexpr int WarpKeys      = KeyTile / KeyGroups;
    constexpr int NT = WarpKeys / 8, Steps = IndexHeadDim / 16;
    static_assert(IndexHeads % 4 == 0 && IndexHeadDim % 64 == 0);
    constexpr int HeadGroups = IndexHeads / 4;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int tile_end = min(a.width, start + QueryTile);
    if constexpr (!Arguments::ragged) tile_end = min(tile_end, a.valid[b] - a.begin);
    // Split this query tile at real segment boundaries. A wide window needs no
    // per-slot CTA map. Short segments exit before any scoring operand is touched.
    for (int q0 = start; q0 < tile_end;) {
        const int segment = indexer_segment(a, q0, b);
        int end           = tile_end;
        if constexpr (Arguments::ragged) end = min(end, a.cu_seqlens[segment + 1] - a.begin);
        const int last   = a.positions[a.column(b * a.width + end - 1)] + 1;
        const int length = min(key_end, last / 4);
        // All-select depends on the full causal history, even when this block
        // owns only the first 512 keys of a much longer history.
        if (last / 4 <= kIndexerSelected || first_key >= length) {
            q0 = end;
            continue;
        }
        const auto stage = [&](int g0, int buffer) {
            constexpr int Chunks = IndexHeadDim / 8;
            auto* tile           = pipe + buffer * KeyTile * IndexHeadDim;
            for (int i = tid; i < KeyTile * Chunks; i += Threads) {
                const int row = i / Chunks, d = i % Chunks * 8;
                auto* dst = tile + row * IndexHeadDim + (d ^ ((row & 7) * 8));
                if (g0 + row >= length) {
                    common::store_vec(dst, make_uint4(0, 0, 0, 0));
                    continue;
                }
                const auto* src = a.key(segment, g0 + row) + d;
                if constexpr (Vector)
                    common::cp_async<16, KeyCache>(dst, src);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = src[j];
                }
            }
            common::cp_commit();
        };
        stage(first_key, 0);
        unsigned qf[HeadGroups][Steps][4];
        int limit[2], slot[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = warp / KeyGroups * 16 + lane / 4 + half * 8;
            const int t   = q0 + row / 4;
            slot[half]    = b * a.width + t;
            limit[half]   = t < end ? (last - (end - 1 - t)) / 4 : 0;
#pragma unroll
            for (int h = 0; h < HeadGroups; ++h) {
#pragma unroll
                for (int k = 0; k < Steps; ++k) {
#pragma unroll
                    for (int col = 0; col < 2; ++col) {
                        unsigned value = 0;
                        if (limit[half] > kIndexerSelected) {
                            const auto* q = a.query +
                                            a.column(slot[half]) * IndexHeads * IndexHeadDim +
                                            (h * 4 + row % 4) * IndexHeadDim;
                            value = common::load_ldg<unsigned>(q + k * 16 + lane % 4 * 2 + col * 8);
                        }
                        qf[h][k][half + 2 * col] = value;
                    }
                }
            }
        }
        int buffer = 0;
        for (int g0 = first_key; g0 < length; g0 += key_stride) {
            common::cp_wait<0>();
            __syncthreads();
            const int next = g0 + key_stride;
            if (next < length) stage(next, 1 - buffer);
            const auto* keys = pipe + buffer * KeyTile * IndexHeadDim;
            float acc[HeadGroups][NT][4]{};
#pragma unroll
            for (int k = 0; k < Steps; ++k) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int row = warp % KeyGroups * WarpKeys + n * 8 + (lane & 7);
                    const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                    unsigned bf[2];
                    common::ldmatrix_x2(
                        bf[0], bf[1],
                        common::smem_addr(keys + row * IndexHeadDim + (d ^ ((row & 7) * 8))));
#pragma unroll
                    for (int h = 0; h < HeadGroups; ++h) {
                        const auto& q = qf[h][k];
                        auto& v       = acc[h][n];
                        common::mma_bf16(v[0], v[1], v[2], v[3], q[0], q[1], q[2], q[3], bf[0],
                                         bf[1]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float value = 0;
#pragma unroll
                    for (int h = 0; h < HeadGroups; ++h) value += fmaxf(acc[h][n][j], 0.F);
                    value += __shfl_xor_sync(0xffffffffu, value, 4);
                    value += __shfl_xor_sync(0xffffffffu, value, 8);
                    const int g = g0 + warp % KeyGroups * WarpKeys + n * 8 + lane % 4 * 2 + j % 2;
                    if (lane / 4 % 4 == 0 && limit[j / 2] > kIndexerSelected && g < limit[j / 2])
                        store(slot[j / 2], g, value);
                }
            }
            buffer = 1 - buffer;
        }
        q0 = end;
        if (q0 < tile_end) __syncthreads();
    }
}

template <int QueryTile, bool Vector, class Arguments, int IndexHeads = kIndexHeads,
          int IndexHeadDim = kIndexHeadDim>
__global__ __launch_bounds__(QueryTile > 16 ? QueryTile * 8 : 128) void indexer_score_mma_kernel(
    const __grid_constant__ Arguments a) {
    extern __shared__ __align__(16) __nv_bfloat16 pipe[];
    const int per_row = (a.width + QueryTile - 1) / QueryTile;
    const int groups = per_row * a.batch, group = blockIdx.x % groups;
    constexpr int Threads = QueryTile > 16 ? QueryTile * 8 : 128;
    indexer_score_tile<QueryTile, Vector, Threads, IndexHeads, IndexHeadDim>(
        a, group / per_row, group % per_row * QueryTile,
        (blockIdx.x / groups) * kIndexerStageKeys<IndexHeadDim>, a.columns,
        (gridDim.x / groups) * kIndexerStageKeys<IndexHeadDim>, pipe,
        [&](int slot, int g, float value) {
            a.scores[std::int64_t(slot) * a.columns + g] = value;
        });
}
} // namespace ninfer::ops::detail::qsa
