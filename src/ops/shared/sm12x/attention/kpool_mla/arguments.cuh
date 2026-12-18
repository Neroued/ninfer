#pragma once
#include "common/attention/kpool_mla_operands.h"
#include <cuda_bf16.h>

namespace ninfer::ops::sm12x_attn::kpool {

__device__ inline int segment(common::kpool::Batch a, int m) {
    if (!a.cu) return m / a.tokens;
    int lo = 0, hi = a.sequences;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (a.cu[mid] <= m)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

struct Work {
    int row, end, pools, size;
};

struct Arguments {
    common::kpool::Batch batch;
    const __nv_bfloat16 *query, *latent;
    const void *key_up, *value_up;
    const std::uint8_t *key_scales, *value_scales;
    bool key_mxfp8, value_mxfp8;
    const std::uint8_t *latent_fp8, *latent_scales;
    std::uint8_t *query_fp8, *query_scales;
    const int *selection_rows, *ids, *counts, *ends;
    const std::uint32_t* tables;
    std::int64_t table_stride, begin;
    __nv_bfloat16 *mapped, *out;
    float *numerator, *maximum, *denominator, *lse;
    int width, splits, streaming_splits, tile, pool, top, shift, device;
    float scale;
    std::size_t latent_bytes;

    __device__ bool selection(int local, int& row) const {
        if (local >= width) return false;
        const int m = begin + local;
        if (batch.valid && m % batch.tokens >= batch.valid[m / batch.tokens]) return false;
        row = selection_rows ? selection_rows[m] : m;
        return true;
    }

    __device__ int endpoint(int local, int row) const {
        return ends ? ends[row] : batch.positions[begin + local] + 1;
    }

    // Projection only needs the endpoint if there are no complete blocks.
    __device__ bool active(int local) const {
        int row;
        if (!selection(local, row)) return false;
        return counts[row] || (endpoint(local, row) & (pool - 1));
    }

    template <bool FixedPool = false>
    __device__ Work work(int local) const {
        int row;
        if (!selection(local, row)) return {};
        const int end = endpoint(local, row), n = counts[row], tokens = FixedPool ? 4 : pool;
        return {row, end, n, n * tokens + (end & (tokens - 1))};
    }

    __device__ int token(Work w, int i) const {
        const int block = i / pool;
        return block < w.pools ? ids[std::int64_t(w.row) * top + block] * pool + i % pool
                               : w.end - (w.end & (pool - 1)) + i - w.pools * pool;
    }

    __device__ std::uint64_t address(const std::uint32_t* table, int token, int bytes) const {
        return (std::uint64_t(table[token >> shift]) << 8) + (token & ((1 << shift) - 1)) * bytes;
    }

    // All stages derive the same split count from the selected set on replay.
    // A short row uses fewer CTAs, while long rows fill the available SM wave.
    __device__ int split_count(Work w, int tiles) const {
        const int budget = w.end > 65536 ? streaming_splits : splits;
        return min(budget, tiles);
    }

    __device__ int split_count(Work w) const { return split_count(w, (w.size + tile - 1) / tile); }

    __device__ int partial(int local, int split, int head) const {
        return (local * splits + split) * 64 + head;
    }
};
} // namespace ninfer::ops::sm12x_attn::kpool
