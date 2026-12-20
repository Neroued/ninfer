#include "common/attention/indexer_operands.h"

#include "common/numeric/math.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

void require(bool cond, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string("sparse_block_indexer: ") + msg); }
}

void validate_geometry(SparseBlockIndexerGeometry g) {
    require(g.head_dim > 0 && (g.head_dim % 16) == 0, "head_dim must be positive multiple of 16");
    require(!g.hadamard_keys || g.head_dim == 128, "hadamard_keys requires head_dim == 128");
    require(g.index_heads > 0, "index_heads must be positive");
    require(g.block_tokens > 0 && (64 % g.block_tokens) == 0, "block_tokens must divide 64");
    require(g.top_k > 0 && g.top_k <= 2048, "top_k must be in [1, 2048]");
}

void resolve_index_track(const PagedKvTrackView& track, std::uint32_t layer_idx,
                         SparseBlockIndexerGeometry g, ValidatedIndexerOperands& out) {
    require(track.arena_base.data != nullptr && track.arena_base.bytes > 0,
            "index_track.arena_base is empty");
    require(track.block_tokens > 0 && (track.block_tokens % g.block_tokens) == 0,
            "index_track.block_tokens must be a multiple of geometry.block_tokens");
    require(track.num_planes >= 1 && track.num_planes <= kMaxPagedTrackPlanes,
            "index_track must contain at least 1 plane (keys)");
    const bool host_direct = (track.residency == context::TrackResidency::HostDirect);
    require(track.page_table.data != nullptr && track.page_table.is_contiguous() &&
                track.max_pages_per_seq > 0 &&
                track.page_table.ne[0] == static_cast<std::int32_t>(track.max_pages_per_seq) &&
                track.page_table.ne[1] >= 1 && track.page_table.ne[2] == 1 &&
                track.page_table.ne[3] == 1,
            "index_track.page_table invalid");
    require(track.page_table.dtype == (host_direct ? DType::I64 : DType::I32),
            "index_track.page_table dtype mismatch (I32 DeviceResident / I64 HostDirect)");

    const auto& kp = track.planes[0];
    require(layer_idx < kp.layers, "layer_idx out of range");
    require(kp.leading_extent == static_cast<std::uint32_t>(g.head_dim),
            "key plane leading_extent must match head_dim");
    out.key_data_off = kp.offset_bytes + static_cast<std::size_t>(layer_idx) * kp.layer_stride_bytes;
    if (kp.quant == context::KvQuantFormat::None) {
        require(kp.dtype == DType::BF16, "unquantized index keys must be BF16");
        require(!g.hadamard_keys, "hadamard_keys requires Fp8Group128Ue8m0 index keys");
        out.key_codec = IndexKeyCodec::Bf16;
    } else if (kp.quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        require((g.head_dim % 128) == 0, "FP8 G128 index keys require head_dim % 128 == 0");
        require(kp.dtype == DType::FP8_E4M3FN && track.num_planes >= 2,
                "FP8 index key plane must be FP8_E4M3FN with scale plane at planes[1]");
        const auto& sp = track.planes[1];
        require(layer_idx < sp.layers, "layer_idx out of range for key scale plane");
        out.key_codec     = IndexKeyCodec::Fp8G128;
        out.key_scale_off = sp.offset_bytes + static_cast<std::size_t>(layer_idx) * sp.layer_stride_bytes;
    } else {
        require(false,
                "unsupported index key quant format (supported: None/BF16, Fp8Group128Ue8m0)");
    }

    require(track.cp_size >= 1U && track.cp_rank < track.cp_size,
            "index_track invalid cp_rank/cp_size");
    out.page_tokens     = track.block_tokens;
    out.blocks_per_page = track.block_tokens / static_cast<std::uint32_t>(g.block_tokens);
    out.max_pages       = track.max_pages_per_seq;
    out.cp_rank         = track.cp_rank;
    out.cp_size         = track.cp_size;
    out.host_direct     = host_direct;
}

void validate_selection_outputs(const SparseBlockSelection& out, std::int32_t top_k,
                                std::int32_t d0, std::int32_t d1, std::uint32_t cp_size,
                                ValidatedIndexerOperands& v) {
    const bool has_ids  = (out.block_ids.data != nullptr);
    const bool has_cnt  = (out.block_counts.data != nullptr);
    const bool has_keys = (out.block_keys.data != nullptr);
    require(has_ids == has_cnt,
            "out.block_ids and out.block_counts must both be set or both be empty");
    if (cp_size == 1U) {
        require(has_ids, "out.block_ids and out.block_counts are required when cp_size == 1");
    } else {
        require(has_keys, "out.block_keys is required when cp_size > 1");
    }
    if (has_ids) {
        require(out.block_ids.dtype == DType::I32 && out.block_ids.is_contiguous() &&
                    out.block_ids.ne[0] == top_k && out.block_ids.ne[1] == d0 &&
                    out.block_ids.ne[2] == d1 && out.block_ids.ne[3] == 1,
                "out.block_ids must be contiguous I32 [top_k, T, B] or [top_k, N]");
        require(out.block_counts.dtype == DType::I32 && out.block_counts.is_contiguous() &&
                    out.block_counts.ne[0] == d0 && out.block_counts.ne[1] == d1 &&
                    out.block_counts.ne[2] == 1 && out.block_counts.ne[3] == 1,
                "out.block_counts must be contiguous I32 [T, B] or [N]");
    }
    if (has_keys) {
        require(is_device_memory(out.block_keys.memory_kind) &&
                    out.block_keys.dtype == DType::U64 && out.block_keys.is_contiguous() &&
                    out.block_keys.ne[0] == top_k && out.block_keys.ne[1] == d0 &&
                    out.block_keys.ne[2] == d1 && out.block_keys.ne[3] == 1,
                "out.block_keys must be contiguous Device U64 [top_k, T, B] or [top_k, N]");
    }
    if (out.selection_end.data != nullptr) {
        require(out.selection_end.dtype == DType::I32 && out.selection_end.is_contiguous() &&
                    out.selection_end.ne[0] == d0 && out.selection_end.ne[1] == d1 &&
                    out.selection_end.ne[2] == 1 && out.selection_end.ne[3] == 1,
                "out.selection_end must be contiguous I32 [T, B] or [N]");
        v.has_selection_end = true;
    }
    v.has_block_ids  = has_ids;
    v.has_block_keys = has_keys;
}

} // namespace

IndexerWorkspace indexer_workspace(SparseBlockIndexerGeometry g, int queries, int sms,
                                   std::size_t l2) {
    const std::size_t q        = queries;
    const std::size_t metadata = sizeof(IndexerPlan) + q * (2 * sizeof(IndexerTile) + sizeof(int));
    using Layout               = IndexerWorkspace;
    constexpr std::size_t per_sm            = Layout::query_width * Layout::row_keys * sizeof(std::uint64_t);
    constexpr std::size_t min_prefill_slots = 160;
    const auto sm_budget = per_sm * std::max<std::size_t>(sms, min_prefill_slots);
    const auto l2_budget = l2 ? std::max(l2 / 2, per_sm * min_prefill_slots) : sm_budget;
    const auto budget    = std::min(sm_budget, l2_budget);
    // Capacity must be monotone in Q. A range that includes one KPool
    // query must also accommodate its wider two-level reduction.
    const std::size_t leaves = q * Layout::max_parts * Layout::row_keys;
    const std::size_t tree   = g.index_heads == 32 && g.top_k == Layout::tree_top_k
                                   ? std::min(q, std::size_t(4)) *
                                       (Layout::leaf_count + Layout::parent_count) *
                                       Layout::tree_top_k
                                   : 0;
    const auto bytes         = std::min(std::max(leaves, tree) * sizeof(std::uint64_t), budget);
    // One E4M3 vector and one FP32 scaled coefficient per rotated head.
    const auto prepared = g.hadamard_keys ? q * g.index_heads * (128 + sizeof(float)) : 0;
    return {align_up<256U>(metadata), align_up<256U>(bytes), align_up<256U>(prepared)};
}

std::size_t compute_sparse_block_indexer_workspace_bytes(SparseBlockIndexerGeometry geometry,
                                                         std::int32_t max_queries,
                                                         std::int32_t sm_count, std::size_t l2) {
    validate_geometry(geometry);
    require(max_queries > 0, "max_queries must be positive");
    const auto ws = indexer_workspace(geometry, max_queries, std::max(sm_count, 1), l2);
    return ws.metadata + ws.candidates + ws.prepared;
}

ValidatedIndexerOperands
validate_sparse_block_indexer_batched(const Tensor& index_query, const Tensor& head_weights,
                                      const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                                      const Tensor& positions, const Tensor& valid_columns,
                                      const Tensor& table_rows, SparseBlockIndexerGeometry geometry,
                                      const SparseBlockSelection& out) {
    validate_geometry(geometry);
    require(index_query.data != nullptr && index_query.dtype == DType::BF16 &&
                index_query.is_contiguous() && index_query.ne[0] == geometry.head_dim &&
                index_query.ne[1] == geometry.index_heads && index_query.ne[2] > 0 &&
                index_query.ne[3] > 0,
            "batched index_query must be contiguous BF16 [D, H_I, T, B]");
    const auto T = index_query.ne[2];
    const auto B = index_query.ne[3];

    ValidatedIndexerOperands v{};
    v.geometry  = geometry;
    v.is_ragged = false;
    v.tokens    = T;
    v.batch     = B;
    v.num_seqs  = B;

    if (geometry.weighted) {
        require(head_weights.data != nullptr &&
                    (head_weights.dtype == DType::BF16 || head_weights.dtype == DType::FP32) &&
                    head_weights.is_contiguous() && head_weights.ne[0] == geometry.index_heads &&
                    head_weights.ne[1] == T && head_weights.ne[2] == B && head_weights.ne[3] == 1,
                "weighted indexer requires contiguous BF16/FP32 head_weights [H_I, T, B]");
        v.weights_fp32 = (head_weights.dtype == DType::FP32);
    }

    require(positions.data != nullptr && positions.dtype == DType::I32 &&
                positions.is_contiguous() && positions.ne[0] == T && positions.ne[1] == B &&
                positions.ne[2] == 1 && positions.ne[3] == 1,
            "positions must be contiguous I32 [T, B]");
    if (valid_columns.data != nullptr) {
        require(valid_columns.dtype == DType::I32 && valid_columns.is_contiguous() &&
                    valid_columns.ne[0] == B && valid_columns.ne[1] == 1 &&
                    valid_columns.ne[2] == 1 && valid_columns.ne[3] == 1,
                "valid_columns must be contiguous I32 [B]");
        v.has_valid_columns = true;
    }
    require(table_rows.data != nullptr && table_rows.dtype == DType::I32 &&
                table_rows.is_contiguous() && table_rows.ne[0] == B && table_rows.ne[1] == 1 &&
                table_rows.ne[2] == 1 && table_rows.ne[3] == 1,
            "table_rows must be contiguous I32 [B]");
    resolve_index_track(index_track, layer_idx, geometry, v);
    validate_selection_outputs(out, geometry.top_k, T, B, v.cp_size, v);
    return v;
}

ValidatedIndexerOperands
validate_sparse_block_indexer_ragged(const Tensor& index_query, const Tensor& head_weights,
                                     const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                                     const RaggedBatchView& batch,
                                     SparseBlockIndexerGeometry geometry,
                                     const SparseBlockSelection& out) {
    validate_geometry(geometry);
    require(batch.total_tokens > 0 && batch.num_seqs > 0, "invalid ragged batch");
    require(index_query.data != nullptr && index_query.dtype == DType::BF16 &&
                index_query.is_contiguous() && index_query.ne[0] == geometry.head_dim &&
                index_query.ne[1] == geometry.index_heads &&
                index_query.ne[2] == batch.total_tokens && index_query.ne[3] == 1,
            "ragged index_query must be contiguous BF16 [D, H_I, N]");

    ValidatedIndexerOperands v{};
    v.geometry  = geometry;
    v.is_ragged = true;
    v.tokens    = batch.total_tokens;
    v.batch     = 1;
    v.num_seqs  = batch.num_seqs;

    if (geometry.weighted) {
        require(head_weights.data != nullptr &&
                    (head_weights.dtype == DType::BF16 || head_weights.dtype == DType::FP32) &&
                    head_weights.is_contiguous() && head_weights.ne[0] == geometry.index_heads &&
                    head_weights.ne[1] == batch.total_tokens && head_weights.ne[2] == 1 &&
                    head_weights.ne[3] == 1,
                "weighted ragged indexer requires contiguous BF16/FP32 head_weights [H_I, N]");
        v.weights_fp32 = (head_weights.dtype == DType::FP32);
    }

    require(batch.positions.data != nullptr && batch.positions.dtype == DType::I32 &&
                batch.positions.is_contiguous() && batch.positions.ne[0] == batch.total_tokens,
            "batch.positions must be I32 [N]");
    require(batch.cu_seqlens.data != nullptr && batch.cu_seqlens.dtype == DType::I32 &&
                batch.cu_seqlens.is_contiguous() &&
                batch.cu_seqlens.ne[0] == batch.num_seqs + 1,
            "batch.cu_seqlens must be I32 [S + 1]");
    require(batch.table_rows.data != nullptr && batch.table_rows.dtype == DType::I32 &&
                batch.table_rows.is_contiguous() && batch.table_rows.ne[0] == batch.num_seqs,
            "batch.table_rows must be I32 [S]");
    resolve_index_track(index_track, layer_idx, geometry, v);
    validate_selection_outputs(out, geometry.top_k, batch.total_tokens, 1, v.cp_size, v);
    return v;
}

ValidatedTopkMergeOperands
validate_sparse_block_topk_merge(const Tensor& gathered_keys, std::uint32_t blocks_per_page,
                                 std::uint32_t cp_rank, std::uint32_t cp_size,
                                 const SparseBlockSelection& out) {
    auto require_merge = [](bool cond, const char* msg) {
        if (!cond) {
            throw std::invalid_argument(std::string("sparse_block_topk_merge: ") + msg);
        }
    };
    require_merge(blocks_per_page > 0U, "blocks_per_page must be positive");
    require_merge(cp_size >= 1U && cp_rank < cp_size, "invalid cp_rank/cp_size");
    require_merge(gathered_keys.dtype == DType::U64, "gathered_keys must be U64");
    require_merge(out.block_ids.dtype == DType::I32, "out.block_ids must be I32");
    require_merge(out.block_counts.dtype == DType::I32, "out.block_counts must be I32");

    const std::int32_t top_k = gathered_keys.ne[0];
    require_merge(top_k > 0 && top_k <= 2048, "top_k must be in [1, 2048]");
    require_merge(out.block_counts.ne[0] >= 0 && out.block_counts.ne[1] >= 0 &&
                      out.block_counts.ne[2] == 1 && out.block_counts.ne[3] == 1,
                  "out.block_counts must have shape [T, B] or [N]");
    const std::int32_t d0 = out.block_counts.ne[0];
    const std::int32_t d1 = out.block_counts.ne[1];
    require_merge(out.block_ids.ne[0] == top_k && out.block_ids.ne[1] == d0 &&
                      out.block_ids.ne[2] == d1 && out.block_ids.ne[3] == 1,
                  "out.block_ids shape must match [top_k, T, B] or [top_k, N]");
    const std::int64_t q64 = static_cast<std::int64_t>(d0) * static_cast<std::int64_t>(d1);
    require_merge(q64 <= INT_MAX, "query count exceeds INT_MAX");
    const auto q = static_cast<std::int32_t>(q64);

    const bool match_3d =
        (gathered_keys.ne[1] == q && gathered_keys.ne[2] == static_cast<std::int32_t>(cp_size) &&
         gathered_keys.ne[3] == 1);
    const bool match_4d =
        (gathered_keys.ne[1] == d0 && gathered_keys.ne[2] == d1 &&
         gathered_keys.ne[3] == static_cast<std::int32_t>(cp_size));
    require_merge(match_3d || match_4d,
                  "gathered_keys must have shape [top_k, Q, cp_size] or [top_k, T, B, cp_size]");

    if (q > 0) {
        require_merge(gathered_keys.data != nullptr &&
                          is_device_memory(gathered_keys.memory_kind) &&
                          gathered_keys.is_contiguous(),
                      "gathered_keys must be contiguous Device U64");
        require_merge(out.block_ids.data != nullptr &&
                          is_device_memory(out.block_ids.memory_kind) &&
                          out.block_ids.is_contiguous(),
                      "out.block_ids must be contiguous Device I32");
        require_merge(out.block_counts.data != nullptr &&
                          is_device_memory(out.block_counts.memory_kind) &&
                          out.block_counts.is_contiguous(),
                      "out.block_counts must be contiguous Device I32");
    }
    return ValidatedTopkMergeOperands{
        .top_k           = top_k,
        .queries         = q,
        .blocks_per_page = blocks_per_page,
        .cp_rank         = cp_rank,
        .cp_size         = cp_size,
    };
}

} // namespace ninfer::ops::common
