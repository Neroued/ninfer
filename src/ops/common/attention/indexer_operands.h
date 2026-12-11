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
    bool host_direct              = false;
    bool is_ragged                = false;
    bool weights_fp32             = false;
    std::int32_t tokens           = 0; // T (batched) or N (ragged)
    std::int32_t batch            = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs         = 0; // B (batched) or S (ragged)
    bool has_valid_columns        = false;
};

// Strictly O(1) workspace capacity independent of context length L:
// Persistent split-pool candidate buffer for split-block low-concurrency long-context decode.
[[nodiscard]] std::size_t compute_sparse_block_indexer_workspace_bytes(
    SparseBlockIndexerGeometry geometry, std::int32_t max_queries, std::int32_t sm_count);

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

} // namespace ninfer::ops::common
