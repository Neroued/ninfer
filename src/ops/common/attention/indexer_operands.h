#pragma once

#include "ninfer/ops/attention/indexer.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

enum class IndexKeyCodec : std::uint8_t {
    Bf16     = 0,
    Fp8G128  = 1,
};

struct ValidatedIndexerOperands {
    SparseBlockIndexerGeometry geometry{};
    IndexKeyCodec key_codec       = IndexKeyCodec::Bf16;
    std::size_t key_data_off      = 0;
    std::size_t key_scale_off     = 0;
    std::uint32_t page_tokens     = 64;
    std::uint32_t blocks_per_page = 16;
    std::uint32_t max_pages       = 0;
    std::uint32_t cp_rank         = 0;
    std::uint32_t cp_size         = 1;
    bool host_direct              = false;
    bool is_ragged                = false;
    bool weights_fp32             = false;
    std::int32_t tokens           = 0; // T (batched) or N (ragged)
    std::int32_t batch            = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs         = 0; // B (batched) or S (ragged)
    bool has_valid_columns        = false;
    bool has_selection_end        = false;
    bool has_block_ids            = true;
    bool has_block_keys           = false;
};

struct ValidatedTopkMergeOperands {
    std::int32_t top_k            = 0;
    std::int32_t queries          = 0;
    std::uint32_t blocks_per_page = 0;
    std::uint32_t cp_rank         = 0;
    std::uint32_t cp_size         = 1;
};

// Descriptors scale with the query batch. Candidate storage is a fixed pool shared by
// all waves. Neither depends on the number of pages or on live context lengths.
struct IndexerTile {
    int first, count, row, visible;
    int base, splits;
};

struct IndexerPlan {
    int active, cursor, slots;
};

struct IndexerWorkspace {
    // A single weighted query has enough arithmetic per page to justify
    // two reduction levels. Reserve the leaves and their disjoint parents.
    static constexpr int leaf_count   = 128;
    static constexpr int fan_in       = 8;
    static constexpr int parent_count = leaf_count / fan_in;
    static constexpr int tree_top_k   = 512;
    static constexpr int query_width  = 32;
    static constexpr int row_keys     = 960;
    static constexpr int max_parts    = 32;

    std::size_t metadata;
    std::size_t candidates;
    std::size_t prepared;
};

[[nodiscard]] IndexerWorkspace indexer_workspace(SparseBlockIndexerGeometry geometry, int queries,
                                                 int sm_count, std::size_t l2);

[[nodiscard]] std::size_t
compute_sparse_block_indexer_workspace_bytes(SparseBlockIndexerGeometry geometry,
                                             std::int32_t max_queries, std::int32_t sm_count,
                                             std::size_t l2 = 0);

[[nodiscard]] ValidatedIndexerOperands
validate_sparse_block_indexer_batched(const Tensor& index_query, const Tensor& head_weights,
                                      const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                                      const Tensor& positions, const Tensor& valid_columns,
                                      const Tensor& table_rows,
                                      SparseBlockIndexerGeometry geometry,
                                      const SparseBlockSelection& out);

[[nodiscard]] ValidatedIndexerOperands
validate_sparse_block_indexer_ragged(const Tensor& index_query, const Tensor& head_weights,
                                     const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                                     const RaggedBatchView& batch,
                                     SparseBlockIndexerGeometry geometry,
                                     const SparseBlockSelection& out);

[[nodiscard]] ValidatedTopkMergeOperands
validate_sparse_block_topk_merge(const Tensor& gathered_keys, std::uint32_t blocks_per_page,
                                 std::uint32_t cp_rank, std::uint32_t cp_size,
                                 const SparseBlockSelection& out);

} // namespace ninfer::ops::common
