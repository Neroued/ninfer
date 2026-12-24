#pragma once
#include "compressor_common.cuh"
#include <cub/block/block_radix_sort.cuh>

namespace ninfer::ops::sm12x_attn::csa2 {
constexpr int threads = 256;
constexpr int max_k   = 2048;

struct Selection {
    int *ids, *count;
    Key* keys;
    int k;

    __device__ Selection row(int q) const {
        auto base = size_t(q) * k;
        return {ids + base, count + q, keys ? keys + base : nullptr, k};
    }
};

inline Selection output(const Tensor& ids, const Tensor& count, const Tensor& keys, int k, int n,
                        int dev, bool need_keys) {
    require(k > 0 && k <= max_k && ids.ne[0] == k, "csa2: expected top-k in [1,2048]");
    check(ids, DType::I32, std::int64_t(k) * n, dev, "selection ids");
    check(count, DType::I32, n, dev, "selection counts");
    if (need_keys || keys.data) check(keys, DType::U64, std::int64_t(k) * n, dev, "selection keys");
    return {ptr<int>(ids), ptr<int>(count), ptr<Key>(keys), k};
}

__device__ inline Key pack(float score, unsigned id) {
    unsigned b = __float_as_uint(score == 0 ? 0.f : score);
    return (Key((b >> 31) ? ~b : b ^ 0x80000000u) << 32) | ~id;
}

// Sort descending. Swapping the two halves orders by ascending ID then
// descending score instead, so duplicate candidate IDs become adjacent.
template <bool ById>
__device__ inline void sort_keys(Key* keys, int capacity) {
    int n = max(32, 1 << (32 - __clz(capacity - 1)));
    for (int i = threadIdx.x; i < n; i += threads) {
        Key k   = i < capacity ? keys[i] : 0;
        keys[i] = ById ? (k << 32) | (k >> 32) : k;
    }
    __syncthreads();
    // Warp-local stages stay in registers. Only cross-warp comparisons
    // need shared memory round trips and CTA barriers.
    for (int width = 2; width <= n; width *= 2) {
        for (int step = width / 2; step >= 32; step /= 2) {
            for (int i = threadIdx.x; i < n / 2; i += threads) {
                int j = i + (i & -step);
                Key x = keys[j], y = keys[j + step];
                bool flip      = (j & width) ? x > y : x < y;
                keys[j]        = flip ? y : x;
                keys[j + step] = flip ? x : y;
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < n; i += threads) {
            Key x = keys[i];
#pragma unroll
            for (int step = 16; step; step /= 2)
                if (step < width) {
                    Key other    = __shfl_xor_sync(0xffffffffu, x, step);
                    bool smaller = bool(i & step) != bool(i & width);
                    if (smaller ? x > other : x < other) x = other;
                }
            keys[i] = (ById && width == n) ? (x << 32) | (x >> 32) : x;
        }
        __syncthreads();
    }
}

// With no returned scores the second ordering needs only a 31-bit ID.
// Recycle the key array after all lanes have loaded their own items.
template <int Items, bool CheckDuplicates = false, bool Narrow = true>
__device__ bool publish_ids(Key* keys, Selection out) {
    using Radix = cub::BlockRadixSort<unsigned, threads, Items>;
    static_assert(sizeof(typename Radix::TempStorage) <= max_k * sizeof(Key));
    auto& scratch = *reinterpret_cast<typename Radix::TempStorage*>(keys);
    unsigned ids[Items];
    bool wide = false;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i  = j * threads + threadIdx.x;
        ids[j] = i < out.k && keys[i] ? ~unsigned(keys[i]) : 0x7fffffff;
        if constexpr (Narrow) wide |= ids[j] != 0x7fffffff && ids[j] >= 0xffff;
    }
    if constexpr (Narrow) {
        int bits = __syncthreads_or(wide) ? 31 : 16;
        Radix(scratch).SortBlockedToStriped(ids, 0, bits);
    } else {
        __syncthreads();
        Radix(scratch).SortBlockedToStriped(ids, 0, 31);
    }
    __syncthreads();
    auto* sorted = reinterpret_cast<unsigned*>(keys);
#pragma unroll
    for (int j = 0; j < Items; j++) sorted[j * threads + threadIdx.x] = ids[j];
    __syncthreads();
    if constexpr (CheckDuplicates) {
        bool duplicate = false;
#pragma unroll
        for (int j = 0; j < Items; j++) {
            int i = j * threads + threadIdx.x;
            if (i && ids[j] != 0x7fffffff && ids[j] == sorted[i - 1]) duplicate = true;
        }
        if (__syncthreads_or(duplicate)) return false;
    }
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = j * threads + threadIdx.x;
        if (i < out.k) {
            bool live  = ids[j] != 0x7fffffff;
            out.ids[i] = live ? int(ids[j]) : -1;
            if (!live && (!i || sorted[i - 1] != 0x7fffffff)) *out.count = i;
            if (live && i + 1 == out.k) *out.count = out.k;
        }
    }
    __syncthreads();
    return true;
}

// Score-sorted keys and position-sorted IDs are distinct output contracts.
// Keep the radix width static inside fused score CTAs. A variable
// width changes instruction scheduling in their long scoring loops.
template <bool Narrow = true>
__device__ inline void publish_selection(Key* keys, Selection out, unsigned page = 1,
                                         unsigned rank = 0, unsigned cp = 1, bool sorted = false) {
    if (cp > 1) {
        for (int i = threadIdx.x; i < out.k; i += threads)
            if (((~unsigned(keys[i])) / page) % cp != rank) keys[i] = 0;
        __syncthreads();
    }
    if (out.keys && (!sorted || cp > 1)) sort_keys<false>(keys, out.k);
    if (out.keys) {
        for (int i = threadIdx.x; i < out.k; i += threads) out.keys[i] = keys[i];
        __syncthreads();
    }
    if (out.k <= 512)
        publish_ids<2, false, Narrow>(keys, out);
    else
        publish_ids<8, false, Narrow>(keys, out);
}
} // namespace ninfer::ops::sm12x_attn::csa2
