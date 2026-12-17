#include "common/attention/indexer_operands.h"

#include "common/numeric/math.h"

#include <algorithm>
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

    out.page_tokens     = track.block_tokens;
    out.blocks_per_page = track.block_tokens / static_cast<std::uint32_t>(g.block_tokens);
    out.max_pages       = track.max_pages_per_seq;
    out.host_direct     = host_direct;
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
    require(out.block_ids.data != nullptr && out.block_ids.dtype == DType::I32 &&
                out.block_ids.is_contiguous() && out.block_ids.ne[0] == geometry.top_k &&
                out.block_ids.ne[1] == T && out.block_ids.ne[2] == B && out.block_ids.ne[3] == 1,
            "out.block_ids must be contiguous I32 [top_k, T, B]");
    require(out.block_counts.data != nullptr && out.block_counts.dtype == DType::I32 &&
                out.block_counts.is_contiguous() && out.block_counts.ne[0] == T &&
                out.block_counts.ne[1] == B && out.block_counts.ne[2] == 1 &&
                out.block_counts.ne[3] == 1,
            "out.block_counts must be contiguous I32 [T, B]");
    if (out.selection_end.data != nullptr) {
        require(out.selection_end.dtype == DType::I32 && out.selection_end.is_contiguous() &&
                    out.selection_end.ne[0] == T && out.selection_end.ne[1] == B &&
                    out.selection_end.ne[2] == 1 && out.selection_end.ne[3] == 1,
                "out.selection_end must be contiguous I32 [T, B]");
        v.has_selection_end = true;
    }
    resolve_index_track(index_track, layer_idx, geometry, v);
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
    require(out.block_ids.data != nullptr && out.block_ids.dtype == DType::I32 &&
                out.block_ids.is_contiguous() && out.block_ids.ne[0] == geometry.top_k &&
                out.block_ids.ne[1] == batch.total_tokens && out.block_ids.ne[2] == 1 &&
                out.block_ids.ne[3] == 1,
            "ragged out.block_ids must be contiguous I32 [top_k, N]");
    require(out.block_counts.data != nullptr && out.block_counts.dtype == DType::I32 &&
                out.block_counts.is_contiguous() && out.block_counts.ne[0] == batch.total_tokens &&
                out.block_counts.ne[1] == 1 && out.block_counts.ne[2] == 1 &&
                out.block_counts.ne[3] == 1,
            "ragged out.block_counts must be contiguous I32 [N]");
    if (out.selection_end.data != nullptr) {
        require(out.selection_end.dtype == DType::I32 && out.selection_end.is_contiguous() &&
                    out.selection_end.ne[0] == batch.total_tokens &&
                    out.selection_end.ne[1] == 1 && out.selection_end.ne[2] == 1 &&
                    out.selection_end.ne[3] == 1,
                "ragged out.selection_end must be contiguous I32 [N]");
        v.has_selection_end = true;
    }
    resolve_index_track(index_track, layer_idx, geometry, v);
    return v;
}

} // namespace ninfer::ops::common
