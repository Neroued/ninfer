#pragma once

#include "common/attention/partition.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {

inline constexpr int kMaxDynamicPoolBatch = common::kWarpPoolRows;
using common::StatelessRowSplit;
using common::StatelessWorkerSlice;

struct WarpSplitPool {
    StatelessRowSplit s[4]; // handles lanes b = lane + 32*k for k in 0..3 (B <= 128)

    __device__ __forceinline__ StatelessRowSplit row(int b) const {
        const int seg  = b >> 5;
        const int lane = b & 31;
        const StatelessRowSplit r = (seg == 0) ? s[0] : (seg == 1 ? s[1] : (seg == 2 ? s[2] : s[3]));
        return {__shfl_sync(0xffffffffU, r.offset, lane),
                __shfl_sync(0xffffffffU, r.count, lane),
                __shfl_sync(0xffffffffU, r.tiles, lane)};
    }

    __device__ __forceinline__ StatelessWorkerSlice worker(int slot) const {
        int b = -1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned m = __ballot_sync(
                0xffffffffU, s[k].count > 0 && slot >= s[k].offset && slot < s[k].offset + s[k].count);
            if (m != 0U) {
                b = (__ffs(m) - 1) + k * 32;
                break;
            }
        }
        if (b < 0) { return {-1, 0, 0, 0, 0}; }
        const auto r = row(b);
        return {b, slot - r.offset, r.count, r.offset, r.tiles};
    }
};

// Every thread in a full warp calls this identically with TileCountFn(int b) -> int visible_tiles.
template <class TileCountFn>
__device__ __forceinline__ WarpSplitPool compute_warp_split_pool(
    const common::PersistentSplitConfig& cfg, int batch_size, TileCountFn&& tile_count_fn) {
    constexpr unsigned kMask = 0xffffffffU;
    const int lane           = static_cast<int>(threadIdx.x) & 31;

    int t[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = lane + k * 32;
        t[k]        = (b < batch_size) ? tile_count_fn(b) : 0;
    }

    auto cap_for = [&](int tiles) -> int {
        if (tiles <= 0) { return 0; }
        const int by_t = tiles / cfg.min_tiles_per_split;
        int c          = by_t < 1 ? 1 : by_t;
        return c < cfg.max_splits_per_seq ? c : cfg.max_splits_per_seq;
    };

    // O(1) uniform fast path: equal share floor(pool_splits / B) -> zero load imbalance!
    const int first_t = __shfl_sync(kMask, t[0], 0);
    bool eq_lane      = true;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = lane + k * 32;
        if (b < batch_size && t[k] != first_t) { eq_lane = false; }
    }
    if (__all_sync(kMask, eq_lane)) {
        int s = 0;
        if (first_t > 0) {
            const int c           = cap_for(first_t);
            const int equal_share = cfg.pool_splits / batch_size;
            s                     = c < equal_share ? c : equal_share;
            if (s < 1) { s = 1; }
        }
        WarpSplitPool pool{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = lane + k * 32;
            pool.s[k]   = {b * s, b < batch_size ? s : 0, t[k]};
        }
        return pool;
    }

    // Skewed / ragged proportional redistribution (64-bit safe up to L = 4M+).
    int cap[4], cnt[4];
    int used_lane = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        cap[k] = cap_for(t[k]);
        cnt[k] = cap[k] > 0 ? 1 : 0;
        used_lane += cnt[k];
    }
    int remaining = cfg.pool_splits - __reduce_add_sync(kMask, used_lane);

    for (int pass = 0; pass < 2 && remaining > 0; ++pass) {
        std::uint64_t w_lane = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (cnt[k] < cap[k]) { w_lane += static_cast<std::uint64_t>(t[k]); }
        }
        // Warp-reduce uint64_t weight sum
        std::uint64_t total_w = w_lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total_w += __shfl_xor_sync(kMask, total_w, off);
        }
        if (total_w == 0ULL) { break; }
        int add_lane = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int room = cap[k] - cnt[k];
            if (room > 0) {
                const int add_raw = static_cast<int>(
                    (static_cast<std::uint64_t>(remaining) * static_cast<std::uint64_t>(t[k])) /
                    total_w);
                const int add = add_raw < room ? add_raw : room;
                cnt[k] += add;
                add_lane += add;
            }
        }
        const int added = __reduce_add_sync(kMask, add_lane);
        remaining -= added;
        if (added == 0) { break; }
    }

    // Single-pass ballot top-off for remaining slots
    if (remaining > 0) {
        const unsigned pmask = (1U << lane) - 1U;
        int prior            = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned m = __ballot_sync(kMask, cnt[k] < cap[k]);
            if (cnt[k] < cap[k] && (prior + __popc(m & pmask)) < remaining) { ++cnt[k]; }
            prior += __popc(m);
        }
    }

    // Exclusive prefix sum across 4 segments x 32 lanes
    int pref[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int v = cnt[k];
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            const int prev = __shfl_up_sync(kMask, v, step);
            if (lane >= step) { v += prev; }
        }
        pref[k] = v;
    }
    const int tot0 = __shfl_sync(kMask, pref[0], 31);
    const int tot1 = tot0 + __shfl_sync(kMask, pref[1], 31);
    const int tot2 = tot1 + __shfl_sync(kMask, pref[2], 31);

    WarpSplitPool pool{};
    pool.s[0] = {pref[0] - cnt[0], cnt[0], t[0]};
    pool.s[1] = {tot0 + pref[1] - cnt[1], cnt[1], t[1]};
    pool.s[2] = {tot1 + pref[2] - cnt[2], cnt[2], t[2]};
    pool.s[3] = {tot2 + pref[3] - cnt[3], cnt[3], t[3]};
    return pool;
}

// One block owns the whole table. Strip-mining keeps SMEM constant even for
// thousands of slots. Each thread holds the first stripe in registers.
template <bool SingleStripe, class Args, class Visibility>
__global__ void build_large_batch_split_pool_kernel(Args args, Visibility visibility) {
    constexpr int threads   = 256;
    constexpr unsigned mask = 0xffffffffU;
    const int tid           = threadIdx.x;
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const int batch         = visibility.batch(args);
    if (batch <= kMaxDynamicPoolBatch) { return; } // ragged live count can shrink on replay
    auto* hdr      = args.split_plan;
    auto* rows     = hdr->rows();
    auto* workers  = hdr->workers(args.batch);
    const auto cfg = args.split;

    __shared__ int4 fanout[threads];
    __shared__ int jobs;
    if (!tid) { jobs = 0; }
    __shared__ unsigned long long weight[8];
    __shared__ int count[8], smallest[8], padding[8], prefix[8];
    int active = 0, shortest = INT_MAX, padded = 0, first = 0;
    unsigned long long total = 0;
#pragma unroll 1
    for (int b = tid; b < batch; b += threads) {
        const int t = visibility.tiles(args, b);
        if (b == tid) {
            first = t;
        } else {
            rows[b].tiles = t;
        }
        active += t > 0;
        if (t > 0) { shortest = min(shortest, t); }
        padded |= visibility.padded(args, b);
        total += t;
        if constexpr (SingleStripe) { break; }
    }
    if constexpr (SingleStripe) {
        // Each warp has at most 32 rows of 32-token tiles. A single
        // warp sum fits uint32, but the block sum and weighting need 64 bits.
        total = __reduce_add_sync(mask, static_cast<unsigned>(total));
    } else {
        for (int i = 16; i > 0; i >>= 1) { total += __shfl_down_sync(mask, total, i); }
    }
    active   = __reduce_add_sync(mask, active);
    shortest = __reduce_min_sync(mask, shortest);
    padded   = __reduce_or_sync(mask, padded);
    if (!lane) {
        weight[warp]   = total;
        count[warp]    = active;
        smallest[warp] = shortest;
        padding[warp]  = padded;
    }
    __syncthreads();
    total = weight[lane & 7];
    for (int i = 4; i > 0; i >>= 1) { total += __shfl_xor_sync(mask, total, i); }
    active   = __reduce_add_sync(mask, lane < 8 ? count[lane] : 0);
    shortest = __reduce_min_sync(mask, lane < 8 ? smallest[lane] : INT_MAX);
    padded   = __reduce_or_sync(mask, lane < 8 ? padding[lane] : 0);

    int used = 0;
#pragma unroll 1
    for (int base = 0; base < batch; base += threads) {
        const int b = base + tid;
        const int t = base == 0 ? first : (b < batch ? rows[b].tiles : 0);
        const int n = common::large_pool_count(cfg, t, active, shortest, total);
        int sum     = n;
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            const int prev = __shfl_up_sync(mask, sum, step);
            if (lane >= step) { sum += prev; }
        }
        if (lane == 31) { prefix[warp] = sum; }
        __syncthreads();
        const int wsum   = lane < 8 ? prefix[lane] : 0;
        const int offset = used + __reduce_add_sync(mask, lane < warp ? wsum : 0) + sum - n;
        used += __reduce_add_sync(mask, wsum);
        if (b < batch) { rows[b] = {offset, n, t}; }
        // Schedule each large expansion as one warp job. In particular, a
        // contiguous live prefix in a padded graph can occupy all eight warps.
        if (n >= 8) {
            fanout[atomicAdd(&jobs, 1)] = make_int4(b, offset, n, t);
        } else {
#pragma unroll 1
            for (int i = 0; i < n; ++i) { workers[offset + i] = {b, offset, n, t}; }
        }
        __syncthreads();
#pragma unroll 1
        for (int j = warp; j < jobs; j += 8) {
            const auto job = fanout[j];
#pragma unroll 1
            for (int i = lane; i < job.z; i += 32) {
                workers[job.y + i] = {job.x, job.y, job.z, job.w};
            }
        }
        if constexpr (SingleStripe) { break; }
        if (base + threads < batch) {
            __syncthreads();
            if (!tid) { jobs = 0; }
        }
    }
#pragma unroll 1
    for (int i = used + tid; i < cfg.pool_splits; i += threads) { workers[i] = {-1, 0, 0, 0}; }
    if (!tid) { *hdr = {used > active, padded != 0}; }
}

template <class Args, class Visibility>
inline void build_split_pool(const Args& args, Visibility visibility, cudaStream_t stream) {
    if (args.batch <= 256) {
        build_large_batch_split_pool_kernel<true><<<1, 256, 0, stream>>>(args, visibility);
    } else {
        build_large_batch_split_pool_kernel<false><<<1, 256, 0, stream>>>(args, visibility);
    }
}

} // namespace ninfer::ops::sm12x_attn
