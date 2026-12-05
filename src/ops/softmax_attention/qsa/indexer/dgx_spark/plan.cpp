#include "ops/softmax_attention/qsa/indexer/plan.h"

namespace ninfer::ops::detail::qsa {
namespace {
constexpr int kGraphScoreBudget   = 32 * 1024 * 1024;
constexpr int kPrefillScoreBudget = 128 * 1024 * 1024;

int score_slots(int columns, int budget = kGraphScoreBudget) {
    return budget / (columns * int(sizeof(float)));
}
} // namespace

int indexer_workspace_breakpoint(int batch, ContextBucket bucket) {
    return std::min(kIndexerGraphPatchMaxSlots, score_slots(context_bucket_tokens(bucket) / 4)) /
           batch;
}

IndexerPlan select_indexer_plan(int tokens, int batch, ContextBucket bucket) {
    const int columns     = context_bucket_tokens(bucket) / 4;
    const int parts       = columns <= kIndexerSelected ? 0 : std::max(1, columns / kIndexerPartition);
    const auto slots      = std::int64_t(tokens) * batch;
    const int patch_nodes = slots <= kIndexerGraphPatchMaxSlots ? 3 : 0;
    // A wider eager window reuses each streamed key tile across more prefill queries.
    // On Spark kPrefillScoreBudget/sizeof(float) >= kIndexerMaxWindowQueries across all buckets,
    // so (rows, width) depends only on (tokens, batch) across K2..M1.
    const int capacity =
        patch_nodes ? int(slots)
                    : std::min(kIndexerMaxWindowQueries, score_slots(columns, kPrefillScoreBudget));
    const int rows  = std::min(batch, capacity);
    const int width = std::min(tokens, capacity / rows);
    if (!parts) return {width, 0, columns, 0, rows, false, patch_nodes};
    return {width,      rows * width, columns,
            parts,      rows,         patch_nodes && slots > score_slots(columns),
            patch_nodes};
}

IndexerWindowPlan select_indexer_window(IndexerPlan plan, int width, int batch, int sms,
                                        bool tma_cache, int max_query_span) {
    const int slots = width * batch;
    if (plan.partitions == 0) return {0, 0, indexer_workers(2, sms, slots)};
    if (plan.partition_scores_on_chip) {
        // Spread a key partition across CTAs so each key tile serves a wider query group.
        const int span   = std::min(width, max_query_span);
        const int blocks = span >= 32 ? 8 : span >= 16 ? 4 : span >= 8 ? 2 : 1;
        const int tile   = blocks * 4;
        return {tile, ((width + tile - 1) / tile) * batch * plan.partitions * blocks, slots, 2};
    }
    const int tile            = width <= 4    ? 4
                                : width <= 8  ? 8
                                : width <= 16 ? 16
                                : width <= 32 ? 32
                                : width <= 64 ? 64
                                              : 128;
    const bool batched_single = width == 1 && batch > 1 && plan.columns >= 2048;
    auto score                = IndexerScore::Mma;
    const bool tma            = tma_cache && width == 4 && plan.columns >= 16384 &&
                     ((batch == 1 && plan.columns <= 32768) || (batch > 8 && batch <= 32));
    if (tma)
        score = IndexerScore::Tma;
    else if (width == 1 && batch == 1 && plan.columns >= 32768 && plan.columns <= 65536)
        score = IndexerScore::Simt8;
    else if (batched_single || (width == 1 && batch == 1 && plan.columns >= 16384))
        score = IndexerScore::Simt16;
    const int stages       = score == IndexerScore::Tma || (tile >= 32 && plan.columns <= 8192) ||
                               (tile <= 16 && plan.columns >= 8192) || tile == 128
                                 ? 2
                                 : 1;
    const int resident     = score == IndexerScore::Tma      ? 2
                             : score == IndexerScore::Simt16 ? (batched_single ? 8 : 6)
                             : score == IndexerScore::Simt8  ? 12
                             : tile == 128                   ? 1
                             : stages == 2 || tile >= 32     ? 2
                             : tile == 16                    ? 4
                                                             : 5;
    const int rows         = score == IndexerScore::Mma || score == IndexerScore::Tma
                                 ? (width + tile - 1) / tile
                                 : width;
    const auto tasks       = std::int64_t(batch) * rows * (plan.columns / kIndexerKeyTile);
    const int select_waves = width > 32 ? 8 : 4;
    // Retain reused keys where the wider score window competes with them for L2 capacity.
    const bool retain_keys = tile == 128 && plan.partitions == 8;
    return {tile,
            indexer_workers(resident, sms, tasks),
            indexer_workers(select_waves, sms, std::int64_t(slots) * plan.partitions),
            stages,
            score,
            slots > 64,
            retain_keys};
}
} // namespace ninfer::ops::detail::qsa
