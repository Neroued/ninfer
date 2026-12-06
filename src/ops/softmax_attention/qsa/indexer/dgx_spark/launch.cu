#include "ops/softmax_attention/qsa/indexer/plan.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/softmax_attention/qsa/indexer/dgx_spark/score.cuh"
#include "ops/softmax_attention/qsa/indexer/dgx_spark/score_tma.cuh"
#include "ops/softmax_attention/qsa/indexer/dgx_spark/simt.cuh"
#include "ops/softmax_attention/qsa/indexer/finish.cuh"
#include "ops/softmax_attention/qsa/indexer/partition_score.cuh"
#include "ops/softmax_attention/qsa/indexer/score_simt.cuh"

#include <limits>
#include <optional>

namespace ninfer::ops::detail::qsa {
namespace {
template <int Tile, bool Vector, int Stages, bool RetainKeys = false, int MapCapacity = 32,
          class Arguments>
void launch_score(Arguments args, IndexerWindowPlan plan, cudaStream_t stream) {
    constexpr int threads = Tile > 16 ? Tile * 8 : 128;
    constexpr auto kernel =
        indexer_score_pipeline_kernel<Tile, Vector, Stages, RetainKeys, MapCapacity, Arguments>;
    const int shared = common::prepare_shared<Stages * kIndexerKeyTile * 128 * 2, kernel, true>();
    kernel<<<plan.score_workers, threads, shared, stream>>>(args);
}

template <bool Vector, class Arguments>
void launch_score(Arguments args, IndexerWindowPlan plan, cudaStream_t stream) {
    if (plan.score == IndexerScore::Simt16) {
        const int slots = args.width * args.batch;
        if constexpr (!Arguments::ragged) {
            if (args.batch <= 4 && plan.stages == 2) {
                indexer_score_simt_pipeline_kernel<Vector>
                    <<<plan.score_workers, kIndexerSimtThreads, 0, stream>>>(args);
                return;
            }
        }
        if constexpr (Arguments::ragged)
            indexer_score_simt_kernel<16, 128, Vector, kIndexerMaxWindowQueries, false>
                <<<plan.score_workers, 128, 0, stream>>>(args);
        else if (slots > kIndexerMaxWindowQueries)
            indexer_score_simt_kernel<16, 128, Vector, kIndexerMaxWindowQueries, true>
                <<<plan.score_workers, 128, 0, stream>>>(args);
        else if (slots > 64)
            indexer_score_simt_kernel<16, 128, Vector, kIndexerMaxWindowQueries, false>
                <<<plan.score_workers, 128, 0, stream>>>(args);
        else
            indexer_score_simt_kernel<16, 128, Vector, 64, false>
                <<<plan.score_workers, 128, 0, stream>>>(args);
        return;
    }
    if (plan.score == IndexerScore::Simt8) {
        indexer_score_simt_kernel<8, 128, Vector, Arguments::ragged ? kIndexerMaxWindowQueries : 64>
            <<<plan.score_workers, 128, 0, stream>>>(args);
        return;
    }
    const auto submit = [&]<int Tile>() {
        if constexpr (Arguments::ragged) {
            if (plan.stages == 2)
                launch_score<Tile, Vector, 2, false, kIndexerMaxWindowQueries>(args, plan, stream);
            else
                launch_score<Tile, Vector, 1, false, kIndexerMaxWindowQueries>(args, plan, stream);
            return;
        }
        if constexpr (Tile <= 16) {
            if (((args.width + Tile - 1) / Tile) * args.batch > 32) {
                if (plan.stages == 2)
                    launch_score<Tile, Vector, 2, false, kIndexerMaxWindowQueries>(args, plan,
                                                                                   stream);
                else
                    launch_score<Tile, Vector, 1, false, kIndexerMaxWindowQueries>(args, plan,
                                                                                   stream);
                return;
            }
        }
        if (plan.stages == 2) {
            launch_score<Tile, Vector, 2>(args, plan, stream);
            return;
        }
        launch_score<Tile, Vector, 1>(args, plan, stream);
    };
    switch (plan.query_tile) {
    case 4:
        submit.template operator()<4>();
        break;
    case 8:
        submit.template operator()<8>();
        break;
    case 16:
        submit.template operator()<16>();
        break;
    case 32:
        submit.template operator()<32>();
        break;
    case 64:
        submit.template operator()<64>();
        break;
    case 128:
        if constexpr (Vector) {
            if (plan.retain_keys) {
                launch_score<128, true, 2, true, Arguments::ragged ? kIndexerMaxWindowQueries : 32>(
                    args, plan, stream);
                break;
            }
        }
        launch_score<128, Vector, 2, false, Arguments::ragged ? kIndexerMaxWindowQueries : 32>(
            args, plan, stream);
        break;
    }
}

template <class Arguments>
void launch_finish(Arguments args, cudaStream_t stream) {
    const int slots = args.width * args.batch;
    if (args.partitions <= 4)
        indexer_finish_kernel<kIndexerPartition, 8, 2, 4><<<slots, 256, 0, stream>>>(args);
    else if (args.partitions <= 8)
        indexer_merge_large<8><<<slots, 1024, 0, stream>>>(args);
    else if (args.partitions <= 16)
        indexer_merge_large<16><<<slots, 1024, 0, stream>>>(args);
    else if (args.partitions == 32)
        indexer_merge_large<32><<<slots, 1024, 0, stream>>>(args);
    else
        indexer_merge_large<64><<<slots, 1024, 0, stream>>>(args);
}

template <bool Vector, class Arguments>
void launch_partition_scores(Arguments args, IndexerWindowPlan plan, int patch_nodes,
                             cudaStream_t stream) {
    const auto submit = [&]<int Blocks>() {
        constexpr auto kernel = indexer_mma_partition<Blocks, Vector, Arguments>;
        constexpr int bytes =
            4 * kIndexerPartition * sizeof(float) +
            2 * kIndexerStageKeys<kIndexHeadDim> * kIndexHeadDim * sizeof(__nv_bfloat16);
        const int shared = common::prepare_shared<bytes, kernel, true>();
        const int ranges = patch_nodes ? 2 : 1;
        for (int i = 0; i < ranges; ++i)
            kernel<<<plan.score_workers / ranges, 256, shared, stream>>>(args, i * args.partitions /
                                                                                   ranges);
    };
    if (plan.query_tile == 32)
        submit.template operator()<8>();
    else if (plan.query_tile == 16)
        submit.template operator()<4>();
    else if (plan.query_tile == 8)
        submit.template operator()<2>();
    else
        submit.template operator()<1>();
    launch_finish(args, stream);
}

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

template <class Arguments>
void launch_window(Arguments args, IndexerPlan window_storage, IndexerWindowPlan plan,
                   bool vector_cache, const CUtensorMap* map, bool pad_graph_nodes,
                   CudaExecutionView execution) {
    const auto stream = execution.stream();
    if (window_storage.partition_scores_on_chip) {
        if (vector_cache)
            launch_partition_scores<true>(args, plan, window_storage.patch_nodes, stream);
        else
            launch_partition_scores<false>(args, plan, window_storage.patch_nodes, stream);
        return;
    }
    if (plan.score == IndexerScore::Tma) {
        const int shared = common::prepare_shared<kIndexerTmaSharedBytes<Arguments>,
                                                  indexer_score_tma_kernel<Arguments>, true>();
        indexer_score_tma_kernel<Arguments>
            <<<plan.score_workers, 128, shared, stream>>>(args, *map);
    } else if (vector_cache)
        launch_score<true>(args, plan, stream);
    else
        launch_score<false>(args, plan, stream);
    if (args.partitions == 1) {
        launch_indexer_single_select<6, 2>(args, plan.select_workers, stream, pad_graph_nodes);
        return;
    }
    const auto partition = [&]<int Queries, bool BatchedLoop>() {
        if (plan.reverse_selection)
            indexer_partition_kernel<kIndexerPartition, 8, 2, 3, Queries, true, BatchedLoop>
                <<<plan.select_workers, 256, 0, stream>>>(args);
        else
            indexer_partition_kernel<kIndexerPartition, 8, 2, 3, Queries, false, BatchedLoop>
                <<<plan.select_workers, 256, 0, stream>>>(args);
    };
    const int slots = args.width * args.batch;
    if (args.partitions > 16)
        indexer_partition_select<kIndexerPartition, 8, 2>
            <<<slots * args.partitions, 256, 0, stream>>>(args);
    else if (slots <= 64)
        partition.template operator()<64, false>();
    else if (slots <= kIndexerMaxWindowQueries)
        partition.template operator()<kIndexerMaxWindowQueries, false>();
    else if constexpr (!Arguments::ragged) {
        if (slots <= kIndexerGraphPatchMaxSlots)
            partition.template operator()<kIndexerGraphPatchMaxSlots, false>();
        else
            partition.template operator()<kIndexerMaxWindowQueries, true>();
    }
    launch_finish(args, stream);
}
} // namespace

template <class Arguments>
void launch_indexer_windows(Arguments input, IndexerPlan plan, std::size_t key_bytes,
                            std::size_t key_alignment, CudaExecutionView execution,
                            std::span<const std::int32_t> offsets) {
    const bool vector_cache = common::operand::aligned(input.keys, 16) &&
                              input.key_row_stride % 8 == 0 && key_alignment % 16 == 0;
    const bool tma_cache = vector_cache && common::operand::aligned(input.keys, 128) &&
                           key_alignment % 128 == 0 &&
                           key_bytes / 128 <= std::size_t(std::numeric_limits<int>::max());
    std::optional<CUtensorMap> map;
    const int sms            = execution.multiprocessor_count();
    const bool capturing     = !Arguments::ragged && stream_is_capturing(execution.stream());
    const bool pad_nodes     = !Arguments::ragged && (plan.patch_nodes != 0 || capturing);
    if (!input.partitions) {
        const int workers = indexer_workers(2, sms, std::int64_t(input.tokens) * input.batch);
        if constexpr (Arguments::ragged)
            launch_indexer_select_all(input, workers, execution.stream());
        else {
            const int batch_windows = (input.batch + plan.window_batch - 1) / plan.window_batch;
            const int token_windows = (input.tokens + plan.window_tokens - 1) / plan.window_tokens;
            const int nodes         = pad_nodes ? 3 * batch_windows * token_windows : 1;
            auto all                = input;
            all.width               = input.tokens;
            launch_indexer_select_all(all, workers, execution.stream(), nodes);
        }
        return;
    }
    int max_query_span = input.tokens;
    if constexpr (Arguments::ragged) {
        plan.patch_nodes = 0;
        if (!plan.partition_scores_on_chip) {
            plan.window_tokens = std::min(plan.window_tokens, kIndexerMaxWindowQueries);
        } else {
            max_query_span = 1;
            for (std::size_t i = 1; i < offsets.size(); ++i)
                max_query_span = std::max(max_query_span, offsets[i] - offsets[i - 1]);
        }
    }
    for (std::int64_t first = 0; first < input.batch; first += plan.window_batch) {
        auto rows         = input;
        const auto column = first * input.tokens;
        rows.batch        = std::min(plan.window_batch, input.batch - int(first));
        rows.query += column * kIndexHeads * kIndexHeadDim;
        rows.positions += column;
        rows.ids += column * kIndexerSelected;
        rows.counts += column;
        rows.valid += first;
        rows.table_rows += first;
        for_each_indexer_window(rows, plan, [&](Arguments a) {
            auto window =
                select_indexer_window(plan, a.width, a.batch, sms, tma_cache, max_query_span);
            if constexpr (Arguments::ragged) {
                if (const auto row = single_segment_indexer_window(a, offsets)) {
                    if (window.score == IndexerScore::Tma && !map)
                        map.emplace(make_indexer_key_map(input, key_bytes));
                    launch_window(*row, plan, window, vector_cache, map ? &*map : nullptr, false,
                                  execution);
                    return;
                }
                if (!plan.partition_scores_on_chip) {
                    const int mean     = 1 + (a.tokens - 1) / a.segments;
                    const int estimate = std::min(a.width, mean);
                    const int segments = (a.width + estimate - 1) / estimate;
                    const int tile     = tma_cache && estimate <= 4 && a.width > 32 ? 4 : estimate;
                    window = select_indexer_window(plan, tile, segments, sms, tma_cache);
                }
            }
            if (window.score == IndexerScore::Tma && !map)
                map.emplace(make_indexer_key_map(input, key_bytes));
            launch_window(a, plan, window, vector_cache, map ? &*map : nullptr, pad_nodes,
                          execution);
        });
    }
}

template void launch_indexer_windows(IndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);
template void launch_indexer_windows(RaggedIndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);

} // namespace ninfer::ops::detail::qsa
