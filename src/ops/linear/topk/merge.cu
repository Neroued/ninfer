#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/topk/dispatch.h"

#include "core/device.h"
#include "ops/linear/topk/workspace.h"

#include <cub/block/block_merge_sort.cuh>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

inline constexpr int kMergeThreads        = 256;
inline constexpr int kMergeItemsPerThread = 2;

using MergeSort = cub::BlockMergeSort<std::uint64_t, kMergeThreads, kMergeItemsPerThread>;

__device__ __forceinline__ std::int64_t partial_offset(std::int32_t column, std::int32_t group,
                                                       std::int32_t rank,
                                                       std::int32_t group_stride) {
    return (static_cast<std::int64_t>(column) * group_stride + group) * kLinearTopK + rank;
}

__global__ void zero_u64_kernel(std::uint64_t* data, std::int64_t count) {
    const std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) data[index] = 0;
}

template <bool KeysOnly, bool Accumulate>
__device__ void publish_keys(const std::uint64_t (&keys)[kMergeItemsPerThread], int column,
                             int* candidate_ids, float* candidate_scores,
                             std::uint64_t* candidate_keys) {
    const int tid = threadIdx.x;
    if constexpr (Accumulate) {
        if (tid < 32) {
            const auto even = __shfl_sync(common::kFullWarpMask, keys[0], tid / 2);
            const auto odd  = __shfl_sync(common::kFullWarpMask, keys[1], tid / 2);
            auto key        = tid < kLinearTopK
                                  ? (tid & 1 ? odd : even)
                                  : candidate_keys[std::int64_t(column) * kLinearTopK + 31 - tid];
#pragma unroll
            for (int distance = 16; distance; distance /= 2) {
                const auto other = __shfl_xor_sync(common::kFullWarpMask, key, distance);
                key              = (tid & distance) ? min(key, other) : max(key, other);
            }
            if (tid < kLinearTopK) {
                const auto offset = std::int64_t(column) * kLinearTopK + tid;
                if constexpr (KeysOnly)
                    candidate_keys[offset] = key;
                else {
                    candidate_ids[offset]    = common::id_from_order_key(key);
                    candidate_scores[offset] = common::score_from_order_key(key);
                }
            }
        }
    } else {
#pragma unroll
        for (int item = 0; item < kMergeItemsPerThread; ++item) {
            const int rank = tid * kMergeItemsPerThread + item;
            if (rank < kLinearTopK) {
                const std::uint64_t key = keys[item];
                const std::int64_t out  = static_cast<std::int64_t>(column) * kLinearTopK + rank;
                if constexpr (KeysOnly)
                    candidate_keys[out] = key;
                else {
                    candidate_ids[out]    = common::id_from_order_key(key);
                    candidate_scores[out] = common::score_from_order_key(key);
                }
            }
        }
    }
}

template <bool KeysOnly, bool Accumulate>
__global__ __launch_bounds__(kMergeThreads, 2) void linear_topk_single_merge_kernel(
    const std::uint64_t* input, int input_groups, int* ids, float* scores, std::uint64_t* output) {
    __shared__ typename MergeSort::TempStorage storage;
    const int column = blockIdx.x;
    std::uint64_t keys[kMergeItemsPerThread];
#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int rank = int(threadIdx.x) * kMergeItemsPerThread + item;
        keys[item]     = rank < input_groups * kLinearTopK
                             ? input[std::int64_t(column) * input_groups * kLinearTopK + rank]
                             : 0;
    }
    MergeSort(storage).Sort(keys, common::ScoreIdOrderGreater{});
    publish_keys<KeysOnly, Accumulate>(keys, column, ids, scores, output);
}

__global__ __launch_bounds__(kMergeThreads, 2) void linear_topk_reduce_kernel(
    const std::uint64_t* __restrict__ input_keys, std::uint64_t* __restrict__ output_keys,
    std::int32_t input_groups, std::int32_t output_groups) {
    const std::int32_t output_group = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t column       = static_cast<std::int32_t>(blockIdx.y);
    const int tid                   = static_cast<int>(threadIdx.x);

    __shared__ typename MergeSort::TempStorage sort_storage;
    std::uint64_t keys[kMergeItemsPerThread];

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int p             = tid * kMergeItemsPerThread + item;
        const int local_partial = p / kLinearTopK;
        const int rank          = p - local_partial * kLinearTopK;
        const int input_group   = output_group * kLinearTopKMergeFanIn + local_partial;
        keys[item]              = input_group < input_groups
                                      ? input_keys[partial_offset(column, input_group, rank, input_groups)]
                                      : 0;
    }

    MergeSort(sort_storage).Sort(keys, common::ScoreIdOrderGreater{});
#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int rank = tid * kMergeItemsPerThread + item;
        if (rank < kLinearTopK) {
            output_keys[partial_offset(column, output_group, rank, output_groups)] = keys[item];
        }
    }
}

} // namespace

template <bool KeysOnly, bool Accumulate = false>
void launch_merge(const LinearTopKWorkspace& workspace, int* ids, float* scores,
                  std::uint64_t* keys, cudaStream_t stream) {
    const auto* final_input = static_cast<const std::uint64_t*>(workspace.partial_keys.data);
    int final_groups        = workspace.producer_groups;
    if (workspace.producer_groups > kLinearTopKMergeFanIn) {
        const dim3 first_grid(static_cast<unsigned>(workspace.merge_groups),
                              static_cast<unsigned>(workspace.columns), 1U);
        linear_topk_reduce_kernel<<<first_grid, kMergeThreads, 0, stream>>>(
            static_cast<const std::uint64_t*>(workspace.partial_keys.data),
            static_cast<std::uint64_t*>(workspace.group_keys.data), workspace.producer_groups,
            workspace.merge_groups);
        CUDA_CHECK(cudaGetLastError());
        final_input  = static_cast<const std::uint64_t*>(workspace.group_keys.data);
        final_groups = workspace.merge_groups;

        if (workspace.secondary_groups != 0) {
            const dim3 second_grid(static_cast<unsigned>(workspace.secondary_groups),
                                   static_cast<unsigned>(workspace.columns), 1U);
            linear_topk_reduce_kernel<<<second_grid, kMergeThreads, 0, stream>>>(
                static_cast<const std::uint64_t*>(workspace.group_keys.data),
                static_cast<std::uint64_t*>(workspace.secondary_keys.data), workspace.merge_groups,
                workspace.secondary_groups);
            CUDA_CHECK(cudaGetLastError());
            final_input  = static_cast<const std::uint64_t*>(workspace.secondary_keys.data);
            final_groups = workspace.secondary_groups;
        }
    }
    linear_topk_single_merge_kernel<KeysOnly, Accumulate>
        <<<workspace.columns, kMergeThreads, 0, stream>>>(final_input, final_groups, ids, scores,
                                                          keys);
    CUDA_CHECK(cudaGetLastError());
}

void launch_linear_topk_zero_keys(Tensor& keys, cudaStream_t stream) {
    const std::int64_t count = keys.numel();
    if (count <= 0) return;
    constexpr int kBlock = 256;
    zero_u64_kernel<<<static_cast<unsigned>((count + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        static_cast<std::uint64_t*>(keys.data), count);
    CUDA_CHECK(cudaGetLastError());
}

void launch_linear_topk_merge(const LinearTopKWorkspace& workspace, Tensor& ids, Tensor& scores,
                              cudaStream_t stream) {
    launch_merge<false>(workspace, static_cast<int*>(ids.data), static_cast<float*>(scores.data),
                        nullptr, stream);
}

void launch_linear_topk_merge_final(const LinearTopKWorkspace& workspace, Tensor& keys, Tensor& ids,
                                    Tensor& scores, cudaStream_t stream) {
    launch_merge<false, true>(workspace, static_cast<int*>(ids.data),
                              static_cast<float*>(scores.data),
                              static_cast<std::uint64_t*>(keys.data), stream);
}

void launch_linear_topk_merge_keys(const LinearTopKWorkspace& workspace, Tensor& keys,
                                   cudaStream_t stream) {
    launch_merge<true>(workspace, nullptr, nullptr, static_cast<std::uint64_t*>(keys.data), stream);
}

void launch_linear_topk_merge_keys_accumulate(const LinearTopKWorkspace& workspace, Tensor& keys,
                                              cudaStream_t stream) {
    launch_merge<true, true>(workspace, nullptr, nullptr, static_cast<std::uint64_t*>(keys.data),
                             stream);
}

} // namespace ninfer::ops::detail
