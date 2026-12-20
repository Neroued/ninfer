#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// ============================================================================
// Unified Cross-Model Sparse Block Indexer
//   Serves BOTH QSA (Qwen4: index_heads=4, weighted=false, BF16 index keys)
//   AND KPool MLA (GLM5Next: index_heads=32, weighted=true, BF16 or FP8 UE8M0 G128 keys).
//
//   Mathematical contract:
//     For each live query q with position p, C = floor((p + 1) / block_tokens), g in [0, C):
//       S[q, g] = sum_{h=0..H_I-1} w[q, h] * max(0, dot(index_query[:, h, q], K_index[:, g]))
//     where w[q, h] = 1.0 when !geometry.weighted, else FP32(head_weights[h, q]).
//     Selects top min(top_k, C) distinct logical block IDs g in [0, C); exact ties prefer smaller g.
//     When C <= top_k, emits 0..C-1 directly without reading query/keys/page-table contents.
//
//   L1 Graph-Invariant Persistent Contract:
//     - Zero ContextBucket, zero Graph node patching, zero L / B / T ceilings.
//     - Workspace depends strictly on (geometry, B, T, sm_count) — O(1) independent of L!
//     - Zero FP32 full-scores HBM buffer.
// ============================================================================
struct SparseBlockIndexerGeometry {
    std::int32_t head_dim     = 128;
    std::int32_t index_heads  = 4;
    std::int32_t block_tokens = 4;
    std::int32_t top_k        = 512;
    bool weighted             = false;
    bool hadamard_keys        = false; // true => FP8 keys stored in normalized H128 basis (R = H128/sqrt(128));
                                       //         query rotated by R and per-head G128 FP8 quantized
};

struct SparseBlockSelection {
    Tensor block_ids{};     // Device I32 [top_k, T, B] (batched) or [top_k, N] (ragged); optional when cp_size > 1 & block_keys set
    Tensor block_counts{};  // Device I32 [T, B]        (batched) or [N]        (ragged); optional when cp_size > 1 & block_keys set
    Tensor selection_end{}; // optional Device I32 [T, B] (batched) or [N] (ragged):
                            // frozen exclusive original-token end E = p + 1 (0 for inert rows); empty disables write
    Tensor block_keys{};    // optional Device U64 [top_k, T, B] or [top_k, N]: packed (score | ~global_block_id), 0ULL empty; required when cp_size > 1
};

// sm_count == 0 defaults to active target ChipHardwareProfile::sm_count.
[[nodiscard]] std::size_t
sparse_block_indexer_workspace_capacity_bytes(SparseBlockIndexerGeometry geometry,
                                              std::int32_t batch_size, std::int32_t min_tokens,
                                              std::int32_t max_tokens, std::int32_t sm_count = 0);

[[nodiscard]] std::size_t sparse_block_indexer_ragged_workspace_capacity_bytes(
    SparseBlockIndexerGeometry geometry, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments, std::int32_t sm_count = 0);

// Batched form:
//   index_query:   BF16 [D, H_I, T, B]
//   head_weights:  optional BF16/FP32 [H_I, T, B] (required iff geometry.weighted)
//   positions:     Device I32 [T, B]; valid_columns: optional Device I32 [B]; table_rows: Device I32 [B]
//   index_track:   L3 PagedKvTrackView (plane 0 = index keys BF16 or FP8_E4M3FN [D, page_blocks, 1],
//                  optional scale plane for Fp8Group128Ue8m0; block_tokens = 64 -> 16 blocks/page)
void sparse_block_indexer(const Tensor& index_query, const Tensor& head_weights,
                          const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                          const Tensor& positions, const Tensor& valid_columns,
                          const Tensor& table_rows, SparseBlockIndexerGeometry geometry,
                          WorkspaceArena& workspace, SparseBlockSelection& out,
                          const ExecutionView& exec);

// Ragged form:
//   index_query:   BF16 [D, H_I, N]
//   head_weights:  optional BF16/FP32 [H_I, N] (required iff geometry.weighted)
//   batch:         RaggedBatchView (positions I32 [N], cu_seqlens I32 [S + 1], table_rows I32 [S])
void sparse_block_indexer(const Tensor& index_query, const Tensor& head_weights,
                          const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                          const RaggedBatchView& batch, SparseBlockIndexerGeometry geometry,
                          WorkspaceArena& workspace, SparseBlockSelection& out,
                          const ExecutionView& exec);

// Pure-compute, zero-workspace, Graph-safe global Top-K merge + local CP ownership filter.
// - gathered_keys: contiguous Device U64 [top_k, Q, cp_size] (ragged/flat)
//                  or [top_k, T, B, cp_size] (batched, Q = T * B).
// - blocks_per_page: index_track.block_tokens / geometry.block_tokens (e.g. 16).
// - out.block_ids:    contiguous Device I32 [top_k, T, B] or [top_k, N].
// - out.block_counts: contiguous Device I32 [T, B]        or [N].
//   (out.selection_end is not modified; already populated by sparse_block_indexer.)
void sparse_block_topk_merge(const Tensor& gathered_keys, std::uint32_t blocks_per_page,
                             std::uint32_t cp_rank, std::uint32_t cp_size,
                             SparseBlockSelection& out, const ExecutionView& exec);

} // namespace ninfer::ops
