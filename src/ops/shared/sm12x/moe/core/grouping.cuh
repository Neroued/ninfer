#include "cuda_bridge.h"
#pragma once

#include "ninfer/ops/moe/types.h"
#include "shared/sm12x/moe/core/expert_access.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

struct GroupedRoutingBuffers {
    std::int32_t* counts         = nullptr; // [E + 1]
    std::int32_t* offsets        = nullptr; // [E + 1]
    std::int32_t* cursors        = nullptr; // [E + 1]
    std::int32_t* sorted_assign  = nullptr; // [A] original flat assignment index (t * K + j)
    std::int32_t* sorted_tokens  = nullptr; // [A] token index t
    float* sorted_weights        = nullptr; // [A] route weight
    std::int32_t* job_experts    = nullptr; // [max_jobs]
    std::int32_t* job_starts     = nullptr; // [max_jobs] offset into sorted_*
    std::int32_t* job_counts     = nullptr; // [max_jobs] columns in this job (<= tile_n)
    std::int32_t* meta =
        nullptr; // [0]=num_jobs, [1]=total_assign, [2]=active_experts, [3]=max_load
    std::int32_t* assign_to_packed =
        nullptr; // optional [A] flat assign -> packed slot (-1 if skipped)
    int bucket = -1;

#if defined(__CUDACC__)
    // Resolve a launch's compact range once per CTA. The full packing and
    // assignment count remain available to consumers such as TMA gathers.
    __device__ __forceinline__ int select_jobs() {
        if (bucket < 0) { return meta[0]; }
        const int first = meta[4 + bucket * 2];
        job_experts += first;
        job_starts += first;
        job_counts += first;
        return meta[5 + bucket * 2];
    }
#endif
};

struct ExpertTiles {
    static constexpr int count = 6;
    int upper[count - 1];
    int columns[count];
};

// Vector-width groups share one tile. Full 128-column groups may use
// TMA on affine banks, with the same packed rows as the small MMA tiles.
inline constexpr ExpertTiles kQuantTiles{{0, 8, 16, 32, 64}, {2, 8, 16, 32, 64, 128}};
inline constexpr int kDenseBucket = ExpertTiles::count - 1;

template <class Launch>
inline void for_each_quant_tile(GroupedRoutingBuffers grp, int tokens, int static_width,
                                bool dynamic, Launch&& launch, ExpertTiles tiles = kQuantTiles) {
    if (!dynamic) {
        launch(grp, static_width);
        return;
    }
    for (int b = tiles.upper[0] ? 0 : 1; b < ExpertTiles::count; ++b) {
        if (b && tokens <= tiles.upper[b - 1]) break;
        grp.bucket = b;
        launch(grp, tiles.columns[b]);
    }
}

void launch_expert_tiles(GroupedRoutingBuffers buf, int experts, ExpertTiles tiles,
                         cudaStream_t stream, bool column_major = false);

// Launches device-side grouping + job generation (zero host sync, zero cudaMemsetAsync).
// A zero tile_n only packs assignments, for subsequent launch_expert_tiles.
// Positive tile_n: maximum assignment columns per grouped MMA job (e.g. 16, 32, 64, 128).
// For a batch that fits a single job per expert in either of the first two
// buckets, two_buckets requests their compact job lists during the scan.
// Returns true iff the single-block path armed pdl::trigger_dependents() for an overlapping
// independent kernel (such as input quantization).
bool launch_moe_grouping(const std::int32_t* route_ids, const float* route_weights,
                         std::int32_t tokens, std::int32_t experts, std::int32_t top_k,
                         std::int32_t tile_n, DeviceSubset subset, DeviceValidity validity,
                         MoeHitCounter hit_counter, GroupedRoutingBuffers buf, cudaStream_t stream,
                         bool pdl_wait = false, bool pdl_trigger = false,
                         const ExpertTiles* two_buckets = nullptr);

} // namespace ninfer::ops::sm12x::moe
