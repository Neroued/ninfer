#pragma once

#include "ops/common/attention/partition.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

inline constexpr int kMaxDynamicPoolBatch = 128;

// Pure warp-register stateless split-KV pool (ZERO global writes, ZERO reset kernel, ZERO SMEM,
// ~20 cycles/CTA, 64-bit arithmetic supporting L = 1..4M+, up to B <= 128 sequences in 4 regs/lane).
struct StatelessRowSplit {
    int offset; // base partial slot in [0, pool_splits)
    int count;  // active splits assigned to this sequence (0 = empty/inactive)
    int tiles;  // visible KV tiles for this sequence
};

struct StatelessWorkerSlice {
    int batch;        // assigned sequence in [0, B), or -1 if idle CTA
    int local_split;  // [0, num_splits)
    int num_splits;   // total active splits for this sequence
    int partial_base; // base partial slot in [0, pool_splits)
    int tiles;        // visible KV tiles for this sequence
};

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

// Temporary compatibility helper for not-yet-rewritten context_swa/ragged files (removed in Steps 5-6).
struct DeviceSplitPoolSmem {
    std::int32_t tiles[kMaxDynamicPoolBatch];
    std::int32_t splits[kMaxDynamicPoolBatch];
    std::int32_t offsets[kMaxDynamicPoolBatch];
};

template <class TileCountFn>
__device__ __forceinline__ void populate_split_pool_smem(DeviceSplitPoolSmem& smem,
                                                         const common::PersistentSplitConfig& cfg,
                                                         int batch_size, int tid,
                                                         TileCountFn&& tile_count_fn) {
    if (tid < 32) {
        const auto pool = compute_warp_split_pool(cfg, batch_size, tile_count_fn);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = tid + k * 32;
            if (b < batch_size) {
                smem.tiles[b]   = pool.s[k].tiles;
                smem.splits[b]  = pool.s[k].count;
                smem.offsets[b] = pool.s[k].offset;
            }
        }
    }
    __syncthreads();
}

} // namespace ninfer::ops::sm12x_attn
