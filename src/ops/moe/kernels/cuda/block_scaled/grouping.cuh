#pragma once

#include "ops/moe/kernels/cuda/launch.h"

#include <cuda_runtime.h>
#include <climits>

namespace ninfer::ops::detail::moe_cuda::block_scaled {

template <int Experts>
__device__ int inclusive_expert_scan(int value, int* totals) {
    static_assert(Experts % 32 == 0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int carry = __shfl_up_sync(0xffffffff, value, delta);
        if (lane >= delta) value += carry;
    }
    if (lane == 31) totals[warp] = value;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Experts / 32 - 1; ++w)
        if (w < warp) value += totals[w];
    __syncthreads();
    return value;
}

template <int Experts, int TopK, int MaxTokens, bool RecordPackedRoutes, class Group, class Policy>
__global__ void group_small(const int* ids, ExpertSubsetKind subset, const int* mask, Group g,
                            int tokens, int columns, int* packed_routes, Policy policy) {
    __shared__ int counts[Experts], ranks[TopK * MaxTokens];
    const int tid = threadIdx.x;
    counts[tid]   = 0;
    policy.wait();
    __syncthreads();
    for (int a = tid; a < TopK * tokens; a += Experts) {
        const int expert = ids[a];
        ranks[a] = expert_in_subset(subset, mask, expert) ? atomicAdd(counts + expert, 1) : -1;
    }
    __syncthreads();
    policy.publish_groups(g, counts[tid], columns);
    __syncthreads();
    if (!policy.pack(g)) return;
    for (int a = tid; a < TopK * tokens; a += Experts) {
        int packed = -1;
        if (ranks[a] >= 0) {
            const int e           = ids[a];
            const int rank        = counts[e] == tokens ? a / TopK : ranks[a];
            packed                = g.offsets[e] + rank;
            g.assignments[packed] = a;
        }
        if constexpr (RecordPackedRoutes)
            if (packed_routes) packed_routes[a] = packed;
    }
}

template <int Experts>
__global__ void count_routes(const int* ids, ExpertSubsetKind subset, const int* mask, int* counts,
                             int assignments) {
    __shared__ int local[Experts];
    local[threadIdx.x] = 0;
    __syncthreads();
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < assignments) {
        const int e = ids[a];
        if (expert_in_subset(subset, mask, e)) atomicAdd(local + e, 1);
    }
    __syncthreads();
    const int count = local[threadIdx.x];
    if (count) atomicAdd(counts + threadIdx.x, count);
}

template <int TopK, bool RecordPackedRoutes, class Group>
__global__ void pack_routes(const int* ids, ExpertSubsetKind subset, const int* mask, Group g,
                            int tokens, int* packed_routes) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= TopK * tokens) return;
    const int e = ids[a];
    int packed  = -1;
    if (expert_in_subset(subset, mask, e)) {
        // Full-load experts have one assignment per token. Pack them in token order.
        packed = g.counts[e] == tokens ? g.offsets[e] + a / TopK : atomicAdd(g.cursors + e, 1);
        g.assignments[packed] = a;
    }
    if constexpr (RecordPackedRoutes)
        if (packed_routes) packed_routes[a] = packed;
}

template <int Experts, int TopK, class Group>
__device__ __forceinline__ bool fully_covered_groups(Group g, int assignments, bool density,
                                                     bool ordered) {
    if (!ordered) return false;
    if (!density) {
        // Distinct route IDs give at most one assignment per expert and token.
        // Equal nonempty counts at T therefore cover every token in each group.
        const int tokens = assignments / TopK;
        return g.load_range && g.load_range[0] == tokens && g.load_range[1] == tokens;
    }
    // Distinct IDs bound every expert's count by T. Reaching active*T means
    // every active expert covers every token, independent of route-slot order.
    const int active = g.jobs[2];
    return active > 0 && g.offsets[Experts] == active * (assignments / TopK);
}

// Publish [minimum nonempty load, maximum load, active experts].
// An empty selection produces [INT_MAX, 0, 0].
template <int Experts>
__device__ __forceinline__ void publish_load_range(int* range, int count) {
    if (!range) return;
    constexpr int warps = (Experts + 31) / 32;
    __shared__ int minima[warps], maxima[warps], actives[warps];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int low = count ? count : INT_MAX, high = count;
    int active = __popc(__ballot_sync(0xffffffff, count > 0));
#pragma unroll
    for (int d = 16; d; d /= 2) {
        low  = min(low, __shfl_down_sync(0xffffffff, low, d));
        high = max(high, __shfl_down_sync(0xffffffff, high, d));
    }
    if (!lane) {
        minima[warp]  = low;
        maxima[warp]  = high;
        actives[warp] = active;
    }
    __syncthreads();
    if (!warp) {
        low    = lane < warps ? minima[lane] : INT_MAX;
        high   = lane < warps ? maxima[lane] : 0;
        active = lane < warps ? actives[lane] : 0;
#pragma unroll
        for (int d = 16; d; d /= 2) {
            low  = min(low, __shfl_down_sync(0xffffffff, low, d));
            high = max(high, __shfl_down_sync(0xffffffff, high, d));
            active += __shfl_down_sync(0xffffffff, active, d);
        }
        if (!lane) {
            range[0] = low;
            range[1] = high;
            range[2] = active;
        }
    }
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled
