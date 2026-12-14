#pragma once

#include "ninfer/ops/attention/qsa.h"
#include "common/attention/operands.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

inline constexpr std::size_t kQsaUnionTileMaxBytes = 24576;
inline constexpr int kQsaWarpPoolLimit             = 128;
inline constexpr int kQsaMaxUnionSplits            = 4;
inline constexpr int kQsaPoolSplitCap              = 32;
inline constexpr int kQsaMinSplitBlocks            = 16;

struct QsaScheduleHeader {
    int num_tiles;
    int num_fallback_q;
    int workers; // decode worker count or next fallback job beyond the initial grid
    int any_split;
};

struct QsaSplitRow {
    int offset;
    int count;
    int blocks;
};

struct QsaSparsePlan {
    int max_tiles          = 0;
    int union_splits       = 1;
    int pool_splits        = 0;
    std::size_t meta_bytes = 0;
    std::size_t acc_bytes  = 0;
    std::size_t ml_bytes   = 0;
};

// segments == 0 denotes rectangular input. No context lengths enter planning.
[[nodiscard]] QsaSparsePlan plan_qsa_sparse_gqa(AttentionHeadGeometry geometry, bool quantized,
                                                int batch, int tokens, int segments, int sms);

struct ValidatedQsaPrepare {
    std::int32_t query_heads      = 0;
    std::int32_t kv_heads         = 0;
    std::int32_t tokens           = 0; // T (batched) or N (ragged)
    std::int32_t batch            = 0; // B (batched) or 1 (ragged)
    std::int32_t num_seqs         = 0;
    std::int32_t rope_axes        = 1; // 1 or 3
    std::int32_t record_cols      = 0;
    bool has_queries              = false;
    bool is_ragged                = false;
    bool has_records              = false;
    bool has_valid_columns        = false;
    ResolvedKvPlanes main_kv{};
    std::size_t index_key_off     = 0;
    std::uint32_t index_max_pages = 0;
};

struct ValidatedQsaTailExtract {
    std::int32_t batch       = 0;
    std::int32_t record_cols = 0;
    bool is_ragged           = false;
    bool has_live_rows       = false;
};

struct ValidatedQsaSparseGqa {
    AttentionHeadGeometry geometry{};
    std::int32_t tokens        = 0;
    std::int32_t batch         = 0;
    std::int32_t num_seqs      = 0;
    std::int32_t top_k         = kQsaSelectedBlocks;
    bool is_ragged             = false;
    bool has_valid_columns     = false;
    ResolvedKvPlanes main_kv{};
};

[[nodiscard]] ValidatedQsaPrepare
validate_qsa_prepare(const Tensor* p_query, const Tensor& p_key, const Tensor& p_value,
                     const Tensor* p_index_query, const Tensor& p_index_key,
                     const QsaKvPrepareParameters& kv_params, const Tensor* query_norm,
                     const Tensor* index_query_norm, const Tensor* positions,
                     const Tensor* valid_columns, const Tensor* table_rows,
                     const RaggedBatchView* ragged, const Tensor& rope_positions,
                     const QsaTailStateView& before, const PagedKvTrackView& main_track,
                     const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                     const QsaRawRecordWriteView& records, const Tensor* query_out,
                     const Tensor* index_query_out);

[[nodiscard]] ValidatedQsaTailExtract
validate_qsa_tail_extract(const QsaTailStateView& before, const Tensor& raw_keys,
                          const Tensor& rope_positions, const Tensor* base_positions,
                          const Tensor* record_valid, const Tensor* accepted_columns,
                          const RaggedBatchView* ragged, const QsaTailStateView& after,
                          const Tensor* live_rows);

[[nodiscard]] std::size_t compute_qsa_sparse_gqa_workspace_bytes(AttentionHeadGeometry geometry,
                                                                 const AttentionKvFormat& kv_format,
                                                                 int batch, int min_tokens,
                                                                 int max_tokens, int max_segments,
                                                                 int sm_count);

[[nodiscard]] ValidatedQsaSparseGqa
validate_qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                        const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                        const Tensor* positions, const Tensor* valid_columns,
                        const Tensor* table_rows, const RaggedBatchView* ragged,
                        const SparseBlockSelection& selected, AttentionHeadGeometry geometry,
                        const Tensor& out);

} // namespace ninfer::ops::common
