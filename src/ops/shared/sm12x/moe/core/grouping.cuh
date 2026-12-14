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
    std::int32_t* meta           = nullptr; // [0]=num_jobs, [1]=total_assign, [2]=active_experts, [3]=max_load
    std::int32_t* assign_to_packed = nullptr; // optional [A] flat assign -> packed slot (-1 if skipped)
};

// Launches device-side grouping + job generation (zero host sync, zero cudaMemsetAsync).
// tile_n: maximum assignment columns per grouped MMA job (e.g. 16, 32, 64, 128).
// Returns true iff the single-block path armed pdl::trigger_dependents() for an overlapping
// independent kernel (such as input quantization).
bool launch_moe_grouping(const std::int32_t* route_ids, const float* route_weights,
                         std::int32_t tokens, std::int32_t experts, std::int32_t top_k,
                         std::int32_t tile_n, DeviceSubset subset, DeviceValidity validity,
                         MoeHitCounter hit_counter, GroupedRoutingBuffers buf, cudaStream_t stream,
                         bool pdl_wait = false, bool pdl_trigger = false);

} // namespace ninfer::ops::sm12x::moe
