#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

inline constexpr std::int32_t kPleNgramHeads   = 16;
inline constexpr std::int32_t kPleConvHistory  = 9; // 4 taps with dilation 3 -> taps at t-9, t-6, t-3, t
inline constexpr std::int32_t kPleConvTaps     = 4;
inline constexpr std::int32_t kPleConvDilation = 3;
inline constexpr std::int32_t kPleStreams      = 4;

// ============================================================================
// 1. N-Gram Embedding Lookup (Unified 3-Format PLE Table Family)
//    Formats supported:
//      - QType::NF4_G16_E4M3FN  + QuantLayout::RowPagedG16_4K (requires nf4_decode_lut BF16 [16, 128])
//      - QType::Q8_G32_FP16     + QuantLayout::RowSplit OR QuantLayout::RowPagedG32_4K
//      - QType::BF16            + QuantLayout::Contiguous
//    Hash math (exact U64 wrap):
//      u = x*m[0] ^ p*m[1] (^ o*m[2] for heads 8..15), where if p == eos then o := eos.
//      global_row(h) = offsets[h] + positive_mod(I64(u), vocab_sizes[h]).
//    Each head contributes W features (NF4: W%16==0, Q8: W%32==0, BF16: W%8==0), H = 16 * W.
//    Rows absent from all shards emit exact BF16 +0 (enabling TP/EP shard reduction).
// ============================================================================
struct NgramHashParameters {
    std::array<std::uint64_t, 3> multipliers{};
    std::array<std::uint32_t, kPleNgramHeads> vocab_sizes{};
    std::array<std::uint32_t, kPleNgramHeads> offsets{};
};

// For every PLE state view (batched and ragged), context::kInvalidByteOffset in
// src_offsets[s] means a cold sequence. Lookup and token tail extraction use
// {eos, eos}. Convolution and history extraction use nine columns of exact
// BF16 +0. Neither cold state requires an arena read.
// Independently, kInvalidByteOffset in dst_offsets[s] suppresses state writes
// for that sequence, including fused updates. Other outputs are still computed.
//
// Native L3 state view selecting dense I32 [2] token tails (oldest first) per sequence.
struct PleTokenTailView {
    StateImageBatchView state{};
    StateFieldSlice token_ids_field{};
    std::uint32_t layer_idx = 0;
};

struct PleTableShard {
    QType format             = QType::NF4_G16_E4M3FN;
    QuantLayout layout       = QuantLayout::RowPagedG16_4K;
    MemorySpan data{};             // Raw device bytes for this shard
    Tensor nf4_decode_lut;         // Contiguous BF16 [16, 128] for NF4_G16_E4M3FN; empty otherwise
    std::uint32_t row_begin  = 0;  // Inclusive global row index
    std::uint32_t rows       = 0;  // Number of rows covered by this shard
    std::uint32_t width      = 0;  // Per-head feature width W (H = 16 * W)
};

// Batched: token_ids I32 [T, B], valid_columns I32 [B], embedding BF16 [H, T, B].
void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const PleTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleTableShard> shards,
                            Tensor& embedding, const ExecutionView& exec);

// Ragged: token_ids I32 [N], batch.cu_seqlens I32 [S + 1], embedding BF16 [H, N].
void ngram_embedding_lookup(const Tensor& token_ids, const RaggedBatchView& batch,
                            const PleTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleTableShard> shards,
                            Tensor& embedding, const ExecutionView& exec);

// ============================================================================
// 2. PLE Gate, Dilated Causal Conv1d (dilation=3, width=4), Residual Add & State Extract
//    H features per stream, C = 4 streams, D = H * C channels (c = d + H * s).
//    Supports arbitrary H % 8 == 0, arbitrary T >= 1, arbitrary B >= 1.
// ============================================================================
struct PleProjectionView {
    Tensor key;   // BF16 [H, 4, T, B] (batched) or [H, 4, N] (ragged)
    Tensor value; // BF16 [H, T, B]    (batched) or [H, N]    (ragged)
};

struct PleGateParameters {
    Tensor norm_key;   // BF16 [H, 4], unit-offset weights
    Tensor norm_query; // BF16 [H, 4], unit-offset weights
    Tensor norm_conv;  // BF16 [H, 4], unit-offset weights
    float rms_epsilon = 1e-6F;
};

// Native L3 state view selecting dense BF16 [D, 9] convolution history (oldest first).
struct PleConvStateView {
    StateImageBatchView state{};
    StateFieldSlice history_field{};
    std::uint32_t layer_idx = 0;
};

struct PleConvRecordWindowView {
    Tensor values;  // BF16 [D, R, B]
    Tensor offsets; // Device I32 [B], record column corresponding to local t = 0
};

struct PleConvRecordReadView {
    Tensor values;        // BF16 [D, R, B], column 0 immediately follows before history
    Tensor valid_columns; // Device I32 [B], u[b] in [0, R]
};

struct PleConvNormOutput {
    Tensor weight;     // BF16 [H, 4], unit-offset gain
    float epsilon = 1e-6F;
    Tensor normalized; // BF16 [H, 4, T, B] or [H, 4, N]
};

// Gate (Batched): writes gated_value BF16 [H, 4, T, B] and records.values[:, offsets[b]+t, b].
void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const Tensor& valid_columns,
              PleConvRecordWindowView records, Tensor& gated_value, const ExecutionView& exec);

// Gate (Ragged): writes gated_value BF16 [H, 4, N] and record_values BF16 [D, N].
void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const RaggedBatchView& batch,
              Tensor& record_values, Tensor& gated_value, const ExecutionView& exec);

// Dilated Conv + SiLU + Residual Add (Batched & Ragged; optional fused next HC norm).
void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const Tensor& valid_columns, const PleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  const ExecutionView& exec, const PleConvNormOutput* norm = nullptr);

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const RaggedBatchView& batch, const PleConvStateView& before,
                  const Tensor& current_values, Tensor& updated_residual,
                  const ExecutionView& exec, const PleConvNormOutput* norm = nullptr);

// Fused Gate + Dilated Conv + SiLU + Residual Add (+ optional next HC norm + optional state/record out).
// Uses Thread Block Cluster SMEM exchange on SM12x for small/mid windows and seamless separated
// execution for arbitrary large T / B (zero artificial T/B ceiling).
// Exactly one of `record_dest` or `state_after` controls history output:
//   - If `record_dest != nullptr`: writes normalized conv input N to record_dest (no state mutation).
//   - Else if `state_after != nullptr`: writes trailing 9 columns directly to state_after (respecting
//     optional `live_rows` Device I32 [B]; may alias `before` in-place).
[[nodiscard]] std::size_t ple_gate_conv_add_workspace_capacity_bytes(std::int32_t features,
                                                                     std::int32_t max_tokens,
                                                                     std::int32_t max_batch,
                                                                     bool update_history);

void ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                       const PleGateParameters& parameters, const Tensor& kernel,
                       const Tensor& valid_columns, const PleConvStateView& before,
                       const PleConvRecordWindowView* record_dest,
                       const PleConvStateView* state_after, const Tensor* live_rows,
                       Tensor& updated_residual, const PleConvNormOutput* norm,
                       WorkspaceArena& workspace, const ExecutionView& exec);

// Exact BF16 bit-preserving trailing-9 state extraction (Batched speculative verify & Ragged prefill).
void ple_state_extract(const PleConvStateView& before, const PleConvRecordReadView& records,
                       const Tensor& accepted_columns, const PleConvStateView& after,
                       const Tensor& live_rows, const ExecutionView& exec);

void ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                       const RaggedBatchView& batch, const PleConvStateView& after,
                       const ExecutionView& exec);

// Keep the last two raw IDs of (before tail, accepted tokens), oldest first.
// A cold source contributes {eos, eos}. An absent destination or live_rows[s] == 0
// suppresses writes. Supports per-sequence in-place updates and CUDA Graph capture.
// Batched decode, verify or checkpoint: I32 [T, B] with contiguous dim 0,
// accepted_columns I32 [B] clamped to [0, T], optional live_rows I32 [B].
void ple_token_tail_extract(const Tensor& token_ids, const Tensor& accepted_columns,
                            const PleTokenTailView& before, std::int32_t eos,
                            const PleTokenTailView& after, const Tensor* live_rows,
                            const ExecutionView& exec);

// Ragged prefill: contiguous token_ids I32 [N], batch.cu_seqlens I32 [S + 1].
void ple_token_tail_extract(const Tensor& token_ids, const RaggedBatchView& batch,
                            const PleTokenTailView& before, std::int32_t eos,
                            const PleTokenTailView& after, const ExecutionView& exec);

} // namespace ninfer::ops
