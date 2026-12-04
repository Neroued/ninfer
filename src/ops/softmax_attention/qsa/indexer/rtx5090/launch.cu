#include "ops/softmax_attention/qsa/indexer/plan.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/softmax_attention/qsa/indexer/score.cuh"
#include "ops/softmax_attention/qsa/indexer/rtx5090/score_simt.cuh"
#include "ops/softmax_attention/qsa/indexer/rtx5090/finish.cuh"

#include <cooperative_groups.h>

namespace ninfer::ops::detail::qsa {
namespace {
template <int Blocks, bool Vector, class Arguments>
__global__ __launch_bounds__(256) void __cluster_dims__(Blocks, 1, 1)
    indexer_mma_partition(const __grid_constant__ Arguments a, int first_part) {
    constexpr int Tile = Blocks * 4, Shard = kIndexerPartition / Blocks;
    extern __shared__ __align__(16) __nv_bfloat16 pipe[];
    auto* scores =
        reinterpret_cast<float*>(pipe + 2 * kIndexerStageKeys<kIndexHeadDim> * kIndexHeadDim);
    auto cluster      = cooperative_groups::this_cluster();
    const int rank    = Blocks == 1 ? 0 : cluster.block_rank();
    const int task    = blockIdx.x / Blocks;
    const int per_row = (a.width + Tile - 1) / Tile;
    const int groups = per_row * a.batch, group = task % groups;
    const int start = group % per_row * Tile, b = group / per_row;
    const int part = first_part + task / groups, first = part * kIndexerPartition;
    const int shard_first = first + rank * Shard;
    // Each block stages one key shard for all queries. After scoring it owns
    // four complete selections and reads their other shards from its peers.
    indexer_score_tile<Tile, Vector, 256>(
        a, b, start, shard_first, shard_first + Shard, kIndexerStageKeys<kIndexHeadDim>, pipe,
        [&](int slot, int g, float value) {
            scores[(slot - (b * a.width + start)) * Shard + g - shard_first] = value;
        });
    if constexpr (Blocks == 1)
        __syncthreads();
    else
        cluster.sync();
    auto& radix = *reinterpret_cast<Top512Storage<8, 8>*>(pipe);
    for (int t = start + rank * 4; t < min(start + (rank + 1) * 4, a.width); ++t) {
        const int slot = b * a.width + t, visible = a.visible(slot);
        const int count = min(kIndexerPartition, visible - first);
        if (visible <= kIndexerSelected || count <= 0) continue;
        std::uint64_t keys[kIndexerPartition / 256];
        auto* row = scores + (t - start) * Shard;
        if constexpr (Blocks == 1) {
            indexer_load_score_keys<kIndexerPartition>(keys, row, first, count);
        } else {
#pragma unroll
            for (int j = 0; j < kIndexerPartition / 256; ++j) {
                const int i = j * 256 + threadIdx.x;
                keys[j]     = i < count
                                  ? common::score_id_order_key(
                                    *cluster.map_shared_rank(row + i % Shard, i / Shard), first + i)
                                  : 0;
            }
        }
        indexer_store_partition<kIndexerPartition>(a, slot, part, visible, keys, radix);
        __syncthreads();
    }
    if constexpr (Blocks > 1) cluster.sync(); // Peers have finished using this shard.
}

template <int Tile, bool Vector, class Arguments>
void launch_score(Arguments a, IndexerWindowPlan plan, cudaStream_t stream) {
    constexpr int threads = Tile > 16 ? Tile * 8 : 128;
    constexpr auto kernel = indexer_score_mma_kernel<Tile, Vector, Arguments>;
    constexpr int bytes =
        2 * kIndexerStageKeys<kIndexHeadDim> * kIndexHeadDim * sizeof(__nv_bfloat16);
    const int shared = common::prepare_shared<bytes, kernel, true>();
    kernel<<<plan.score_workers, threads, shared, stream>>>(a);
}

template <int Partition = kIndexerPartition, class Arguments>
void launch_merge(Arguments a, cudaStream_t stream) {
    const int slots = a.width * a.batch;
    if (a.partitions <= 4)
        indexer_finish_kernel<Partition, 8, 8, 4><<<slots, 256, 0, stream>>>(a);
    else if (a.partitions <= 8)
        indexer_merge_large<8, Partition><<<slots, 1024, 0, stream>>>(a);
    else if (a.partitions <= 16)
        indexer_merge_large<16, Partition><<<slots, 1024, 0, stream>>>(a);
    else if (a.partitions <= 32)
        indexer_merge_large<32, Partition><<<slots, 1024, 0, stream>>>(a);
    else
        indexer_merge_large<64, Partition><<<slots, 1024, 0, stream>>>(a);
}

template <bool Vector, class Arguments>
void launch_scoring_window(Arguments a, IndexerPlan plan, IndexerWindowPlan window,
                           cudaStream_t stream) {
    if (plan.partition_scores_on_chip) {
        const auto submit = [&]<int Blocks>() {
            constexpr auto kernel = indexer_mma_partition<Blocks, Vector, Arguments>;
            constexpr int bytes =
                4 * kIndexerPartition * sizeof(float) +
                2 * kIndexerStageKeys<kIndexHeadDim> * kIndexHeadDim * sizeof(__nv_bfloat16);
            const int shared = common::prepare_shared<bytes, kernel, true>();
            // Two disjoint ranges keep regular verify patchable with candidate-only scratch.
            const int splits = plan.patch_nodes ? 2 : 1;
            for (int split = 0; split < splits; ++split) {
                const int first_part = split * a.partitions / splits;
                kernel<<<window.score_workers / splits, 256, shared, stream>>>(a, first_part);
            }
        };
        if (window.query_tile == 32)
            submit.template operator()<8>();
        else
            submit.template operator()<1>();
        launch_merge(a, stream);
        return;
    }
    if (window.score == IndexerScore::Simt16) {
        indexer_score_simt_kernel<Vector>
            <<<window.score_workers, kIndexerSimtThreads, 0, stream>>>(a);
    } else {
        switch (window.query_tile) {
        case 4:
            launch_score<4, Vector>(a, window, stream);
            break;
        case 8:
            launch_score<8, Vector>(a, window, stream);
            break;
        case 16:
            launch_score<16, Vector>(a, window, stream);
            break;
        default:
            launch_score<32, Vector>(a, window, stream);
            break;
        }
    }
    if (a.partitions == 1) {
        if (plan.window_queries <= 4)
            launch_indexer_single_select<8, 2, true>(a, window.select_workers, stream,
                                                     plan.patch_nodes != 0);
        else
            launch_indexer_single_select<8, 2>(a, window.select_workers, stream,
                                               plan.patch_nodes != 0);
    } else {
        indexer_partition_select<kIndexerPartition, 8, 2>
            <<<window.select_workers, 256, 0, stream>>>(a);
        launch_merge(a, stream);
    }
}
} // namespace

template <class Arguments>
void launch_indexer_windows(Arguments input, IndexerPlan plan, std::size_t,
                            std::size_t key_alignment, CudaExecutionView execution,
                            std::span<const std::int32_t> offsets) {
    const auto stream = execution.stream();
    const int sms     = execution.multiprocessor_count();
    if constexpr (Arguments::ragged) plan.patch_nodes = 0;
    if (!plan.partitions) {
        const int workers = indexer_workers(2, sms, std::int64_t(input.tokens) * input.batch);
        if constexpr (Arguments::ragged)
            launch_indexer_select_all(input, workers, stream);
        else
            launch_indexer_select_all(input, workers, stream, plan.patch_nodes);
        return;
    }
    int longest = input.width;
    if constexpr (Arguments::ragged) {
        longest = 1;
        for (std::size_t i = 1; i < offsets.size(); ++i)
            longest = std::max(longest, offsets[i] - offsets[i - 1]);
    }
    const bool vector = common::operand::aligned(input.keys, 16) && input.key_row_stride % 8 == 0 &&
                        key_alignment % 16 == 0;
    for (std::int64_t first = 0; first < input.batch; first += plan.window_batch) {
        auto rows         = input;
        rows.batch        = std::min(plan.window_batch, input.batch - int(first));
        const auto column = first * input.tokens;
        rows.query += column * kIndexHeads * kIndexHeadDim;
        rows.positions += column;
        rows.ids += column * kIndexerSelected;
        rows.counts += column;
        rows.valid += first;
        rows.table_rows += first;
        for_each_indexer_window(rows, plan, [&](Arguments a) {
            const auto window = select_indexer_window(plan, a.width, a.batch, sms, false, longest);
            const auto launch = [&](auto args) {
                if (vector)
                    launch_scoring_window<true>(args, plan, window, stream);
                else
                    launch_scoring_window<false>(args, plan, window, stream);
            };
            if constexpr (Arguments::ragged) {
                if (const auto row = single_segment_indexer_window(a, offsets)) {
                    launch(*row);
                    return;
                }
            }
            launch(a);
        });
    }
}

template void launch_indexer_windows(IndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);
template void launch_indexer_windows(RaggedIndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);
} // namespace ninfer::ops::detail::qsa
