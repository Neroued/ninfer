#pragma once

#include "ops/common/attention/partition.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

// Maximum batch size that uses dynamic multi-sequence split pooling in shared memory.
// For B > kMaxDynamicPoolBatch, pool_splits == B and uses_partials == false (direct 1-to-1).
inline constexpr int kMaxDynamicPoolBatch = 128;

struct DeviceSplitPoolSmem {
    std::int32_t tiles[kMaxDynamicPoolBatch];
    std::int32_t splits[kMaxDynamicPoolBatch];
    std::int32_t offsets[kMaxDynamicPoolBatch];
};

// Collaboratively fill `smem` with the makespan-optimal split assignment across B sequences.
// TileCountFn(int b) -> int32_t visible tiles (0 if inactive / empty row).
template <class TileCountFn>
__device__ __forceinline__ void populate_split_pool_smem(DeviceSplitPoolSmem& smem,
                                                         const common::PersistentSplitConfig& cfg,
                                                         int batch_size, int tid,
                                                         TileCountFn&& tile_count_fn) {
    if (tid < batch_size) { smem.tiles[tid] = tile_count_fn(tid); }
    __syncthreads();
    if (tid == 0) {
        common::assign_persistent_pool_splits(cfg, smem.tiles, batch_size, smem.splits,
                                              smem.offsets);
    }
    __syncthreads();
}

} // namespace ninfer::ops::sm12x_attn
