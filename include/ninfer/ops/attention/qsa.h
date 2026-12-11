#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/views.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

inline constexpr std::int32_t kQsaHeadDim          = 256;
inline constexpr std::int32_t kQsaIndexHeadDim     = 128;
inline constexpr std::int32_t kQsaIndexHeads       = 4;
inline constexpr std::int32_t kQsaBlockTokens      = 4;
inline constexpr std::int32_t kQsaTailTokens       = 3;
inline constexpr std::int32_t kQsaSelectedBlocks   = 512;

// ============================================================================
// QSA (Query-Sparse Attention) — Native L3 PagedKvTrackView + StateImageBatchView
//   Zero ContextBucket, zero supports_*(), zero L / B / T limits.
//   Supports arbitrary Hq % Hkv == 0 and all 5 KV codecs (BF16/FP16, Int8G64,
//   Fp8G128Ue8m0, Nvfp4G16, mixed K8V4 with Sylvester H256/16 Hadamard).
// ============================================================================
struct QsaTailStateView {
    StateImageBatchView state{};
    StateFieldSlice raw_keys_field{};   // BF16 [128, 3] per sequence
    StateFieldSlice first_rope_field{}; // I32  [3]      per sequence
    std::uint32_t layer_idx = 0;
};

struct QsaRawRecordWriteView {
    Tensor raw_keys;       // BF16 [128, R, B] (batched) or [128, N] (ragged)
    Tensor rope_positions; // I32  [3, R, B]   (batched) or [3, N]   (ragged)
    Tensor offsets;        // Device I32 [B]   (batched only; empty for ragged)
};

struct QsaRawRecordReadView {
    Tensor raw_keys;       // BF16 [128, R, B]
    Tensor rope_positions; // I32  [3, R, B]
    Tensor base_positions; // Device I32 [B], F0 (input position of column 0)
    Tensor valid_columns;  // Device I32 [B], u in [0, R]
};

struct QsaKvProjectionView {
    Tensor key;       // BF16 [256, Hkv, T, B] or [256, Hkv, N]
    Tensor value;     // BF16 [256, Hkv, T, B] or [256, Hkv, N]
    Tensor index_key; // BF16 [128, T, B]      or [128, N]
};

struct QsaProjectionView {
    Tensor query;       // BF16 [256, Hq, T, B]  or [256, Hq, N]
    Tensor key;         // BF16 [256, Hkv, T, B] or [256, Hkv, N]
    Tensor value;       // BF16 [256, Hkv, T, B] or [256, Hkv, N]
    Tensor index_query; // BF16 [128, 4, T, B]   or [128, 4, N]
    Tensor index_key;   // BF16 [128, T, B]      or [128, N]
};

struct QsaKvPrepareParameters {
    Tensor key_norm;       // BF16 [256], unit-offset gain = 1 + FP32(w)
    Tensor index_key_norm; // BF16 [128], unit-offset gain = 1 + FP32(w)
    float rms_epsilon        = 1e-6F;
    float rope_theta         = 1e7F;
    std::uint32_t rotary_dim = 64;
    std::array<std::uint32_t, 3> rope_sections{11, 11, 10};
    bool rope_interleaved = true;
};

struct QsaPrepareParameters {
    QsaKvPrepareParameters kv{};
    Tensor query_norm;       // BF16 [256], unit-offset
    Tensor index_query_norm; // BF16 [128], unit-offset
};

// 1. qsa_prepare / qsa_prepare_kv (Zero workspace, Graph-safe):
//    Fuses Q/K/IQ offset RMSNorm + interleaved 3D M-RoPE (rotary_dim=64, [11,11,10])
//    + Main KV codec encode & paged write (including H256/16 Hadamard for quantized caches)
//    + 4-token BF16-mean compressed Index Key pooling + norm + RoPE + paged write
//    + optional raw_records capture for speculative verify tail extraction.
//    `query` may exact-alias `projected.query`; `index_query` may exact-alias `projected.index_query`.
void qsa_prepare(const QsaProjectionView& projected, const QsaPrepareParameters& parameters,
                 const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                 const Tensor& rope_positions, const QsaTailStateView& before,
                 const PagedKvTrackView& main_track, const PagedKvTrackView& index_track,
                 std::uint32_t layer_idx, QsaRawRecordWriteView records, Tensor& query,
                 Tensor& index_query, const ExecutionView& exec);

void qsa_prepare(const QsaProjectionView& projected, const QsaPrepareParameters& parameters,
                 const RaggedBatchView& batch, const Tensor& rope_positions,
                 const QsaTailStateView& before, const PagedKvTrackView& main_track,
                 const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                 QsaRawRecordWriteView records, Tensor& query, Tensor& index_query,
                 const ExecutionView& exec);

void qsa_prepare_kv(const QsaKvProjectionView& projected, const QsaKvPrepareParameters& parameters,
                    const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                    const Tensor& rope_positions, const QsaTailStateView& before,
                    const PagedKvTrackView& main_track, const PagedKvTrackView& index_track,
                    std::uint32_t layer_idx, QsaRawRecordWriteView records,
                    const ExecutionView& exec);

void qsa_prepare_kv(const QsaKvProjectionView& projected, const QsaKvPrepareParameters& parameters,
                    const RaggedBatchView& batch, const Tensor& rope_positions,
                    const QsaTailStateView& before, const PagedKvTrackView& main_track,
                    const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                    QsaRawRecordWriteView records, const ExecutionView& exec);

// 2. qsa_tail_extract (Zero workspace, exact BF16/I32 bit-preserving, Graph-safe):
//    Extracts trailing (F1 % 4) raw index-key words and first_rope after accepting `accepted_columns`.
void qsa_tail_extract(const QsaTailStateView& before, const QsaRawRecordReadView& records,
                      const Tensor& accepted_columns, const QsaTailStateView& after,
                      const Tensor& live_rows, const ExecutionView& exec);

void qsa_tail_extract(const QsaTailStateView& before, const Tensor& raw_keys,
                      const Tensor& rope_positions, const RaggedBatchView& batch,
                      const QsaTailStateView& after, const ExecutionView& exec);

// 3. qsa_sparse_gqa (Fused sigmoid(output_gate), O(1) workspace independent of L):
//    Attends over J = union_{i < block_counts} {4*g..4*g+3} U [4*floor((p+1)/4), p+1).
//    out[d, h, q] = BF16(attn[d, h, q] * sigmoid(FP32(output_gate[d, h, q]))).
[[nodiscard]] std::size_t
qsa_sparse_gqa_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                        const AttentionKvFormat& kv_format,
                                        std::int32_t batch_size, std::int32_t min_tokens,
                                        std::int32_t max_tokens, std::int32_t sm_count = 0);

[[nodiscard]] std::size_t qsa_sparse_gqa_ragged_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, const AttentionKvFormat& kv_format, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t min_segments, std::int32_t max_segments,
    std::int32_t sm_count = 0);

void qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                    const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                    const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
                    const SparseBlockSelection& selected, AttentionHeadGeometry geometry,
                    WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec);

void qsa_sparse_gqa(const Tensor& query, const Tensor& output_gate,
                    const PagedKvTrackView& main_track, std::uint32_t layer_idx,
                    const RaggedBatchView& batch, const SparseBlockSelection& selected,
                    AttentionHeadGeometry geometry, WorkspaceArena& workspace, Tensor& out,
                    const ExecutionView& exec);

} // namespace ninfer::ops
