#pragma once

#include "ninfer/ops/attention/qsa.h"
#include "common/attention/operands.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

inline constexpr std::size_t kQsaUnionTileMaxBytes = 16384;

[[nodiscard]] inline std::int32_t compute_qsa_max_splits_per_query(
    std::int32_t kv_heads, std::int32_t queries, std::int32_t sm_count) noexcept {
    const std::int32_t sms = sm_count > 0 ? sm_count : 1;
    const std::int32_t hkv = std::max(1, kv_heads);
    const std::int64_t denom =
        std::max<std::int64_t>(1, static_cast<std::int64_t>(queries) * hkv);
    const std::int64_t cap   = (queries <= 2) ? 64 : 32;
    const std::int64_t raw_q = (static_cast<std::int64_t>(sms) * 2 + denom - 1) / denom;
    std::int64_t res         = std::clamp<std::int64_t>(raw_q, 1, cap);
    if (queries >= 8) {
        const std::int64_t u_denom =
            ((static_cast<std::int64_t>(queries) + 7) / 8) * static_cast<std::int64_t>(hkv);
        if (u_denom < static_cast<std::int64_t>(sms) * 2) {
            const std::int64_t raw_u = (static_cast<std::int64_t>(sms) * 2) / u_denom;
            res                      = std::max(res, std::clamp<std::int64_t>(raw_u, 1, 4));
        }
    }
    return static_cast<std::int32_t>(res);
}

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

[[nodiscard]] std::size_t
compute_qsa_sparse_gqa_workspace_bytes(AttentionHeadGeometry geometry,
                                       const AttentionKvFormat& kv_format,
                                       std::int32_t max_queries, std::int32_t sm_count);

[[nodiscard]] ValidatedQsaSparseGqa
validate_qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                        const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                        const Tensor* positions, const Tensor* valid_columns,
                        const Tensor* table_rows, const RaggedBatchView* ragged,
                        const SparseBlockSelection& selected, AttentionHeadGeometry geometry,
                        const Tensor& out);

} // namespace ninfer::ops::common
