#pragma once

#include "ops/softmax_attention/qsa/indexer/plan.h"
#include "ops/softmax_attention/qsa/indexer/work_map.cuh"
#include "ops/softmax_attention/kernels/topk_512.cuh"
#include "ops/softmax_attention/qsa/indexer/radix.cuh"

namespace ninfer::ops::detail::qsa {

template <class Arguments>
__device__ __forceinline__ void indexer_store_all(const Arguments& a, std::int64_t slot,
                                                  int visible) {
    const auto column = a.column(slot);
    const int tid     = threadIdx.x;
    if (tid == 0) a.counts[column] = visible;
    if (visible == 0) return;
    auto* out      = a.ids + column * kIndexerSelected;
    int vector_end = 0;
    if (reinterpret_cast<std::uintptr_t>(out) % alignof(int4) == 0) {
        vector_end = (visible / 4) * 4;
        for (int i = 4 * tid; i < vector_end; i += 4 * 256)
            reinterpret_cast<int4*>(out)[i / 4] = make_int4(i, i + 1, i + 2, i + 3);
    }
    for (int i = vector_end + tid; i < visible; i += 256) out[i] = i;
}

__global__
__launch_bounds__(256) void indexer_select_all_kernel(const __grid_constant__ IndexerArguments a) {
    const auto slots = std::int64_t(a.width) * a.batch;
    for (std::int64_t slot = blockIdx.x; slot < slots; slot += gridDim.x)
        indexer_store_all(a, slot, a.visible(slot));
}

__global__ __launch_bounds__(256) void indexer_select_all_ragged_kernel(
    const __grid_constant__ RaggedIndexerArguments a) {
    for (std::int64_t slot = blockIdx.x; slot < a.width; slot += gridDim.x)
        indexer_store_all(a, slot, a.visible(slot));
}

inline void launch_indexer_select_all(RaggedIndexerArguments a, int workers, cudaStream_t stream) {
    a.width = a.tokens;
    indexer_select_all_ragged_kernel<<<workers, 256, 0, stream>>>(a);
}

__global__ void indexer_idle_kernel() {}

inline void launch_indexer_select_all(IndexerArguments a, int workers, cudaStream_t stream,
                                      int nodes = 3) {
    indexer_select_all_kernel<<<workers, 256, 0, stream>>>(a);
    for (int n = 1; n < nodes; ++n) indexer_idle_kernel<<<1, 1, 0, stream>>>();
}

template <int Partition, bool Vector = true>
__device__ __forceinline__ void indexer_load_score_keys(std::uint64_t (&keys)[Partition / 256],
                                                        const float* scores, int first, int count) {
    // The short-partition store consumes the first count entries in striped order.
    // For radix selection, key membership is independent of register ordering.
    if (Vector && count > kIndexerSelected) {
#pragma unroll
        for (int j = 0; j < Partition / 256; j += 4) {
            const int i = 256 * j + 4 * threadIdx.x;
            float4 values{};
            if (i + 4 <= count) values = reinterpret_cast<const float4*>(scores)[i / 4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float value = i + 4 <= count  ? (&values.x)[k]
                                    : i + k < count ? scores[i + k]
                                                    : 0;
                keys[j + k] = i + k < count ? common::score_id_order_key(value, first + i + k) : 0;
            }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < Partition / 256; ++j) {
        const int i = j * 256 + threadIdx.x;
        keys[j]     = i < count ? common::score_id_order_key(scores[i], first + i) : 0;
    }
}

template <bool ScoreArray, int Items, int Bits, int Copies, class Store>
__device__ void indexer_select_keys(std::uint64_t (&keys)[Items], int count,
                                    Top512Storage<Bits, Copies>& radix, Store store) {
    if constexpr (ScoreArray && Bits == 8) {
        indexer_select_top512(keys, count, radix, store);
        return;
    }
    select_top512(keys, count, radix, store);
}

template <int Bits, int Copies, bool Decode, class Arguments>
__global__
__launch_bounds__(256) void indexer_single_select_kernel(const __grid_constant__ Arguments a) {
    __shared__ Top512Storage<Bits, Copies> radix;
    const int slots = a.width * a.batch;
    for (std::int64_t slot = blockIdx.x; slot < slots; slot += gridDim.x) {
        const int visible = a.visible(slot);
        if (visible <= kIndexerSelected) {
            indexer_store_all(a, slot, visible);
            continue;
        }
        const auto column = a.column(slot);
        const auto select = [&]<int Extent>() {
            std::uint64_t keys[Extent / 256];
            indexer_load_score_keys<Extent, Bits == 8>(keys, a.scores + slot * a.columns, 0,
                                                       visible);
            indexer_select_keys<true>(keys, visible, radix,
                                      Top512StoreIds{a.ids + column * kIndexerSelected});
        };
        if (Decode && visible <= 1024)
            select.template operator()<1024>();
        else if (Decode && visible <= 2048)
            select.template operator()<2048>();
        else
            select.template operator()<kIndexerPartition>();
        if (threadIdx.x == 0) a.counts[column] = kIndexerSelected;
        __syncthreads();
    }
}

template <int Partition, bool ScoreArray = false, int Items, int Bits, int Copies, class Arguments>
__device__ void indexer_store_partition(const Arguments& group, int slot, int part, int visible,
                                        std::uint64_t (&keys)[Items],
                                        Top512Storage<Bits, Copies>& radix) {
    const int count = min(Partition, visible - part * Partition);
    if (visible <= Partition) {
        const auto column = group.column(slot);
        indexer_select_keys<ScoreArray>(keys, count, radix,
                                        Top512StoreIds{group.ids + column * kIndexerSelected});
        if (threadIdx.x == 0) group.counts[column] = kIndexerSelected;
    } else {
        // A discarded key has 512 better keys in its own partition, so it
        // cannot belong to the global Top512.
        auto* out =
            group.candidates + (std::int64_t(slot) * group.partitions + part) * kIndexerSelected;
        indexer_select_keys<ScoreArray>(keys, count, radix, Top512StoreKeys{out});
    }
}

template <int Partition, int Bits, int Copies, class Arguments>
__device__ void indexer_select_partition(const Arguments& group, int slot, int part, int visible,
                                         Top512Storage<Bits, Copies>& radix) {
    const int first = part * Partition;
    const int count = min(Partition, visible - first);
    std::uint64_t keys[Partition / 256];
    indexer_load_score_keys<Partition, Bits == 8>(
        keys, group.scores + std::int64_t(slot) * group.columns + first, first, count);
    indexer_store_partition<Partition, true>(group, slot, part, visible, keys, radix);
}

template <int Partition, int Bits, int Copies, class Arguments>
__global__
__launch_bounds__(256) void indexer_partition_select(const __grid_constant__ Arguments a) {
    const int slot = blockIdx.x / a.partitions, part = blockIdx.x % a.partitions;
    const int visible = a.visible(slot);
    if (visible <= kIndexerSelected || part * Partition >= visible) return;
    __shared__ Top512Storage<Bits, Copies> radix;
    indexer_select_partition<Partition>(a, slot, part, visible, radix);
}

template <int Partition, int Bits, int Copies, int MinBlocks, int MaxQueries, bool Reverse = false,
          bool BatchedLoop = false, class Arguments = IndexerArguments>
__global__
__launch_bounds__(256,
                  MinBlocks) void indexer_partition_kernel(const __grid_constant__ Arguments a) {
    __shared__ std::conditional_t<Arguments::ragged, RaggedIndexerSlots<MaxQueries>,
                                  IndexerJobs<MaxQueries>>
        jobs;
    __shared__ Top512Storage<Bits, Copies> radix;
    for_each_indexer_job_group<MaxQueries, BatchedLoop>(
        a, [&](const auto& group, int worker, int stride) {
            if (!jobs.template build<1, Partition>(group)) return;
            const int total = jobs.prefix[jobs.groups];
            for (int step = worker; step < total; step += stride) {
                const int job  = Reverse ? total - 1 - step : step;
                const int slot = jobs.group_for(job), part = job - jobs.prefix[slot];
                indexer_select_partition<Partition>(group, slot, part, jobs.visible[slot], radix);
                __syncthreads();
            }
        });
}

template <int Partition, int Bits, int Copies, int MaxPartitions,
          class Arguments = IndexerArguments>
__global__ __launch_bounds__(256) void indexer_finish_kernel(const __grid_constant__ Arguments a) {
    __shared__ Top512Storage<Bits, Copies> radix;
    const int slot = blockIdx.x, tid = threadIdx.x, visible = a.visible(slot);
    if (visible <= kIndexerSelected) {
        indexer_store_all(a, slot, visible);
        return;
    }
    if (visible <= Partition) return; // The partition kernel stored this row's final selection.

    const int parts = (visible + Partition - 1) / Partition;
    const int count = parts * kIndexerSelected;
    // Mask the unwritten suffix of the last partition before reading reused scratch.
    const int valid =
        count - kIndexerSelected + min(kIndexerSelected, visible - (parts - 1) * Partition);
    const auto* input   = a.candidates + std::int64_t(slot) * a.partitions * kIndexerSelected;
    constexpr int Items = MaxPartitions * kIndexerSelected / 256;
    std::uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * 256 + tid;
        keys[j]     = i < valid ? input[i] : 0;
    }
    const auto column = a.column(slot);
    if (tid == 0) a.counts[column] = kIndexerSelected;
    select_top512(keys, count, radix, Top512StoreIds{a.ids + column * kIndexerSelected});
}

template <int Bits, int Copies, bool Decode = false, class Arguments>
void launch_indexer_single_select(Arguments a, int workers, cudaStream_t stream, bool pad = true) {
    indexer_single_select_kernel<Bits, Copies, Decode><<<workers, 256, 0, stream>>>(a);
    if constexpr (!Arguments::ragged)
        if (pad) indexer_idle_kernel<<<1, 1, 0, stream>>>();
}

template <int Bits, int Copies, int Partition = kIndexerPartition, class Arguments>
void launch_indexer_finish(Arguments a, cudaStream_t stream) {
    const int slots = a.width * a.batch;
    if (a.partitions <= 4)
        indexer_finish_kernel<Partition, Bits, Copies, 4><<<slots, 256, 0, stream>>>(a);
    else
        indexer_finish_kernel<Partition, Bits, Copies, 16><<<slots, 256, 0, stream>>>(a);
}
} // namespace ninfer::ops::detail::qsa
