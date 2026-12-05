#pragma once

#include "ops/softmax_attention/qsa/indexer/score.cuh"
#include "ops/softmax_attention/qsa/indexer/select.cuh"

#include <cooperative_groups.h>

namespace ninfer::ops::detail::qsa {

template <int Blocks, bool Vector, class Arguments>
__global__ __launch_bounds__(256) void __cluster_dims__(Blocks, 1, 1)
    indexer_mma_partition(const __grid_constant__ Arguments a, int first_part) {
    constexpr int Tile = Blocks * 4, Shard = kIndexerPartition / Blocks;
    extern __shared__ __align__(16) __nv_bfloat16 pipe[];
    auto* scores =
        reinterpret_cast<float*>(pipe + 2 * kIndexerStageKeys<kIndexHeadDim> * kIndexHeadDim);
    auto cluster      = cooperative_groups::this_cluster();
    const int rank    = Blocks == 1 ? 0 : cluster.block_rank();
    const int task    = blockIdx.x / Blocks;
    const int per_row = (a.width + Tile - 1) / Tile;
    const int groups = per_row * a.batch, group = task % groups;
    const int start = group % per_row * Tile, b = group / per_row;
    const int part = first_part + task / groups, first = part * kIndexerPartition;
    const int shard_first = first + rank * Shard;
    // Each block stages one key shard for all queries. After scoring it owns
    // four complete selections and reads their other shards from its peers.
    indexer_score_tile<Tile, Vector, 256>(
        a, b, start, shard_first, shard_first + Shard, kIndexerStageKeys<kIndexHeadDim>, pipe,
        [&](int slot, int g, float value) {
            scores[(slot - (b * a.width + start)) * Shard + g - shard_first] = value;
        });
    if constexpr (Blocks == 1)
        __syncthreads();
    else
        cluster.sync();
    auto& radix = *reinterpret_cast<Top512Storage<8, 8>*>(pipe);
    for (int t = start + rank * 4; t < min(start + (rank + 1) * 4, a.width); ++t) {
        const int slot = b * a.width + t, visible = a.visible(slot);
        const int count = min(kIndexerPartition, visible - first);
        if (visible <= kIndexerSelected || count <= 0) continue;
        std::uint64_t keys[kIndexerPartition / 256];
        auto* row = scores + (t - start) * Shard;
        if constexpr (Blocks == 1) {
            indexer_load_score_keys<kIndexerPartition>(keys, row, first, count);
        } else {
#pragma unroll
            for (int j = 0; j < kIndexerPartition / 256; ++j) {
                const int i = j * 256 + threadIdx.x;
                keys[j]     = i < count
                                  ? common::score_id_order_key(
                                    *cluster.map_shared_rank(row + i % Shard, i / Shard), first + i)
                                  : 0;
            }
        }
        indexer_store_partition<kIndexerPartition>(a, slot, part, visible, keys, radix);
        __syncthreads();
    }
    if constexpr (Blocks > 1) cluster.sync(); // Peers have finished using this shard.
}

} // namespace ninfer::ops::detail::qsa
