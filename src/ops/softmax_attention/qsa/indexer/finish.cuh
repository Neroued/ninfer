#pragma once

#include "ops/softmax_attention/qsa/indexer/select.cuh"

namespace ninfer::ops::detail::qsa {

// A 64-partition row carries up to 32768 candidates. Refine one 32-bit word
// per thread at a time. The low word breaks ties at the selected score.
struct IndexerMergeRadix {
    unsigned hist[8][256];
    cub::BlockScan<int, 1024>::TempStorage output_scan;
    unsigned prefix;
    int remaining, boundary_count;
};

template <int Items>
__device__ bool indexer_merge_cutoff(unsigned (&word)[Items], IndexerMergeRadix& s) {
    const int tid = threadIdx.x;
    unsigned mask = 0;
    if (tid == 0) s.prefix = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = tid; j < 2048; j += 1024) s.hist[j / 256][j % 256] = 0;
        __syncthreads();
        const unsigned prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const unsigned x = word[j];
            if (x && (x & mask) == prefix) atomicAdd(&s.hist[tid / 32 % 8][(x >> shift) & 255], 1u);
        }
        __syncthreads();
        int bin = 0;
        if (tid < 256) {
#pragma unroll
            for (int copy = 0; copy < 8; ++copy) bin += s.hist[copy][tid];
        }
        const int remaining = s.remaining;
        int below, total;
        cub::BlockScan<int, 1024>(s.output_scan).ExclusiveSum(bin, below, total);
        const int above = total - below - bin;
        __syncthreads();
        if (above < remaining && remaining <= above + bin) {
            s.prefix         = prefix | unsigned(tid) << shift;
            s.remaining      = remaining - above;
            s.boundary_count = bin;
        }
        __syncthreads();
        mask |= 255u << shift;
        if (s.boundary_count == s.remaining) return true;
    }
    return false;
}

template <int MaxParts, int Partition = kIndexerPartition, class Arguments>
__global__ __launch_bounds__(1024) void indexer_merge_large(const __grid_constant__ Arguments a) {
    constexpr int Items = MaxParts * kIndexerSelected / 1024;
    __shared__ IndexerMergeRadix radix;
    const int slot = blockIdx.x, visible = a.visible(slot);
    if (visible <= kIndexerSelected) {
        if (threadIdx.x < 256) indexer_store_all(a, slot, visible);
        return;
    }
    if (visible <= Partition) return;
    const int last_part = (visible - 1) / Partition;
    const int valid =
        last_part * kIndexerSelected + min(kIndexerSelected, visible - last_part * Partition);
    const auto* input = a.candidates + std::int64_t(slot) * a.partitions * kIndexerSelected;
    unsigned word[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * 1024 + threadIdx.x;
        word[j]     = i < valid ? unsigned(input[i] >> 32) : 0;
    }
    if (threadIdx.x == 0) radix.remaining = kIndexerSelected;
    const bool done      = indexer_merge_cutoff(word, radix);
    const unsigned score = radix.prefix;
    unsigned id_cutoff   = 0;
    if (!done) {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int i = j * 1024 + threadIdx.x;
            word[j]     = word[j] == score ? unsigned(input[i]) : 0;
        }
        __syncthreads();
        indexer_merge_cutoff(word, radix);
        id_cutoff = radix.prefix;
    }
    const auto threshold = (std::uint64_t(score) << 32) | id_cutoff;
    unsigned keep        = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * 1024 + threadIdx.x;
        if (i < valid && input[i] >= threshold) keep |= 1u << j;
    }
    int rank;
    cub::BlockScan<int, 1024>(radix.output_scan).ExclusiveSum(__popc(keep), rank);
    const auto column = a.column(slot);
    if (!threadIdx.x) a.counts[column] = kIndexerSelected;
    auto* ids = a.ids + column * kIndexerSelected;
    while (keep) {
        const int j = __ffs(keep) - 1;
        ids[rank++] = common::id_from_order_key(input[j * 1024 + threadIdx.x]);
        keep &= keep - 1;
    }
}
} // namespace ninfer::ops::detail::qsa
