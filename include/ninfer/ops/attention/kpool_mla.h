#pragma once

#include "ninfer/context/types.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// ============================================================================
// KPool Sparse MLA — Absorbed Latent MLA + 4-Token Contiguous Block Indexer
//   Pure CPU-includable L1 contract (zero cuda_runtime.h, zero supports_*()).
//   L1 Graph-Invariant Persistent Contract:
//     - Zero ContextBucket, zero OpGraphProfile, zero host-side L branching.
//     - kpool_mla_prepare is strictly domain-decoupled from ninfer_ops_linear
//       (consumes upstream linear_split outputs with optional Blackwell PDL).
//     - kpool_sparse_mla uses Device-side dynamic Split-KV over actual |J|
//       with O(1) workspace independent of context length L.
// ============================================================================

struct KpoolMlaGeometry {
    std::int32_t query_heads     = 64;
    std::int32_t query_dim       = 256;
    std::int32_t value_dim       = 256;
    std::int32_t latent_dim      = 512;
    std::int32_t query_rank      = 1536;
    std::int32_t index_heads     = 32;
    std::int32_t index_dim       = 128;
    std::int32_t block_tokens    = 4;   // 4 for KPool (3-slot raw tail); 1 reduces to 1-tok DSA
    std::int32_t selected_blocks = 512; // max selected logical blocks (|J| <= selected_blocks * block_tokens + block_tokens - 1)

    [[nodiscard]] constexpr bool valid() const noexcept {
        return query_heads > 0 && query_dim > 0 && value_dim > 0 && latent_dim > 0 &&
               query_rank > 0 && index_heads > 0 && index_dim > 0 && (index_dim % 16) == 0 &&
               block_tokens > 0 && (64 % block_tokens) == 0 && selected_blocks > 0 &&
               selected_blocks <= 2048;
    }

    friend constexpr bool operator==(KpoolMlaGeometry, KpoolMlaGeometry) noexcept = default;
};

struct KpoolMlaKvFormat {
    context::KvQuantFormat latent_quant = context::KvQuantFormat::None; // None(BF16) | Fp8Group128Ue8m0
    context::KvQuantFormat index_quant  = context::KvQuantFormat::None; // None(BF16) | Fp8Group128Ue8m0
    bool index_hadamard                 = false; // true when index_quant == Fp8Group128Ue8m0 (H128 basis)
    std::uint32_t page_tokens           = 64;    // L3 PagedKvTrackView page span (power of two)

    friend constexpr bool operator==(KpoolMlaKvFormat, KpoolMlaKvFormat) noexcept = default;
};

// Binding to L3 StateImage raw KPool tail fields (BF16 [Di, block_tokens - 1] per layer).
// At frontier F, columns [0, F % block_tokens) store chronological raw words; remaining columns are BF16 +0.
struct KpoolTailStateView {
    StateImageBatchView state{};
    StateFieldSlice raw_keys_field{};
    StateFieldSlice raw_gates_field{};
    std::uint32_t layer_idx = 0; // single layer for prepare; kpool_tail_extract processes all layers
};

struct KpoolRawRecordWriteView {
    Tensor raw_keys{};  // BF16 [Di, W, B] (batched) or [Di, N] (ragged)
    Tensor raw_gates{}; // BF16 [Di, W, B] (batched) or [Di, N] (ragged)
    Tensor offsets{};   // Device I32 [B] (batched only; empty for ragged)
};

struct KpoolRawRecordReadView {
    Tensor raw_keys{};       // BF16 [Di, W, R, L] (outer strides may be padded, non-overlapping)
    Tensor raw_gates{};      // BF16 [Di, W, R, L]
    Tensor base_positions{}; // Device I32 [R], frontier F0 at record column 0
    Tensor valid_columns{};  // Device I32 [R], available prefix length u in [0, W]
};

// ============================================================================
// 1. kpool_mla_prepare (Zero workspace, Graph-safe, pure domain decoupling):
//    Consumes upstream linear_split outputs:
//      c     = z_c * latent_norm / sqrt(mean(z_c^2) + rms_epsilon) -> latent_track (BF16 or FP8 G128)
//      q_r   = BF16(z_q * query_norm / sqrt(mean(z_q^2) + rms_epsilon))           [optional]
//      k_raw = BF16((z_k - mean(z_k)) * index_norm / sqrt(var(z_k) + index_epsilon) + index_bias)
//      g_raw = BF16(z_g); head_coeff = FP32(z_w)                                  [optional]
//    Completes every full pool g in [floor(F / B_t), floor((F + n) / B_t)):
//      logits[r, d] = FP32(g_raw[B_t*g + r, d]) + FP32(pool_ape[d, r])
//      pooled[d, g] = sum_r softmax_r(logits[:, d])[r] * FP32(k_raw[B_t*g + r, d])
//      index_track  = BF16(pooled) or FP8 G128 UE8M0 of R*pooled (R = H128/sqrt(128))
//    Mode selection:
//      - Empty records.raw_keys => update mode (writes canonical F+n tail into after_tail;
//        after_tail may exact-alias before_tail for same-row in-place updates).
//      - Non-empty records.raw_keys => record mode (writes actual BF16 k_raw/g_raw to records
//        and preserves before_tail; after_tail is not accessed).
//    Absent query_raw / head_coeff_raw naturally express Full / QueryAndHistory / History modes.
//    Inert columns t >= valid_columns[b] write exact +0 to requested outputs and touch no cache/tail/records.
// ============================================================================
struct KpoolMlaPrepareInput {
    Tensor latent_raw{};     // BF16 [Dc, T, B] or [Dc, N]
    Tensor index_key_raw{};  // BF16 [Di, T, B] or [Di, N]
    Tensor pool_gate_raw{};  // BF16 [Di, T, B] or [Di, N]
    Tensor query_raw{};      // optional BF16 [Rq, T, B] or [Rq, N]
    Tensor head_coeff_raw{}; // optional BF16 [Hi, T, B] or [Hi, N]
};

struct KpoolMlaPrepareParams {
    Tensor latent_norm{};    // BF16/FP32 [Dc], direct gain
    Tensor query_norm{};     // optional BF16/FP32 [Rq], direct gain (required iff query_raw present)
    Tensor index_norm{};     // BF16/FP32 [Di], LayerNorm gain
    Tensor index_bias{};     // BF16/FP32 [Di], LayerNorm bias
    Tensor pool_ape{};       // BF16 [Di, block_tokens]
    float rms_epsilon      = 1e-5F;
    float index_epsilon    = 1e-6F;
    bool index_hadamard    = true;  // applies when index_track uses Fp8Group128Ue8m0
    bool pdl_dependent     = false; // waits on upstream linear_split PDL trigger
};

struct KpoolMlaPrepareOutput {
    Tensor query_lowrank{}; // optional BF16 [Rq, T, B] or [Rq, N] (may exact-alias in.query_raw)
    Tensor head_coeff{};    // optional FP32 [Hi, T, B] or [Hi, N]
};

void kpool_mla_prepare(const KpoolMlaPrepareInput& in, const KpoolMlaPrepareParams& params,
                       const Tensor& positions, const Tensor& valid_columns,
                       const Tensor& table_rows, const KpoolTailStateView& before_tail,
                       const KpoolTailStateView& after_tail, const PagedKvTrackView& latent_track,
                       const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                       KpoolRawRecordWriteView records, KpoolMlaPrepareOutput& out,
                       const ExecutionView& exec);

void kpool_mla_prepare(const KpoolMlaPrepareInput& in, const KpoolMlaPrepareParams& params,
                       const RaggedBatchView& batch, const KpoolTailStateView& before_tail,
                       const KpoolTailStateView& after_tail, const PagedKvTrackView& latent_track,
                       const PagedKvTrackView& index_track, std::uint32_t layer_idx,
                       KpoolRawRecordWriteView records, KpoolMlaPrepareOutput& out,
                       const ExecutionView& exec);

// ============================================================================
// 2. kpool_tail_extract (Zero workspace, exact BF16 bit-preserving across L layers):
//    Restores the (F1 % block_tokens) tail after accepting `accepted_columns[b]`.
//    a == 0 is a strict no-op on both source and destination (even when disjoint).
//    Supports exact in-place same-row alias or disjoint after_tail.
// ============================================================================
void kpool_tail_extract(const KpoolTailStateView& before_tail,
                        const KpoolRawRecordReadView& records, const Tensor& accepted_columns,
                        const KpoolTailStateView& after_tail, const Tensor& live_rows,
                        const ExecutionView& exec);

void kpool_tail_extract(const KpoolTailStateView& before_tail, const Tensor& raw_keys,
                        const Tensor& raw_gates, const RaggedBatchView& batch,
                        const KpoolTailStateView& after_tail, const ExecutionView& exec);

// ============================================================================
// 3. kpool_sparse_mla (Absorbed Sparse MLA, O(1) workspace independent of L):
//    For each live query with selection row r = selection_rows[m] (or m if empty):
//      E = selected.selection_end ? selection_end[r] : (positions[m] + 1)
//      J = union_{i < count[r]} {B_t*g_i .. B_t*g_i + B_t - 1} U [B_t*floor(E/B_t), E)
//      q_latent_h = transpose(U_K[h]) * query_h
//      a_h        = softmax_J(scale * dot(q_latent_h, c_j))
//      u_h        = sum_{j in J} a_h[j] * c_j
//      out_h      = BF16(U_V[h] * u_h)
//    Note: when block_tokens == 1, [B_t*floor(E/B_t), E) is empty (pure 1-token DSA set).
//    Empty J and inert queries write exact BF16 +0 without reading payload.
// ============================================================================
struct KpoolMlaFactors {
    // Logical [Hq * Dq, Dc] / [Hq * Dv, Dc] in native per-head row order.
    // Supported formats: BF16 Contiguous or MXFP8 RowGroupScale (G32 along Dc).
    Weight key_up{};
    Weight value_up{};
};

struct KpoolSparseMlaOptions {
    float scale     = 0.0F;    // 0.0F => 1 / sqrt(query_dim) (1/16 for Dq=256)
    Tensor* lse_out = nullptr; // optional Device FP32 [Hq, T, B] or [Hq, N]
};

[[nodiscard]] std::size_t kpool_sparse_mla_workspace_capacity_bytes(
    KpoolMlaGeometry geometry, const KpoolMlaKvFormat& kv_format, QType key_up_qtype,
    QType value_up_qtype, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t sm_count = 0);

[[nodiscard]] std::size_t kpool_sparse_mla_ragged_workspace_capacity_bytes(
    KpoolMlaGeometry geometry, const KpoolMlaKvFormat& kv_format, QType key_up_qtype,
    QType value_up_qtype, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments, std::int32_t sm_count = 0);

void kpool_sparse_mla(const Tensor& query, const KpoolMlaFactors& factors,
                      const PagedKvTrackView& latent_track, std::uint32_t layer_idx,
                      const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& table_rows, const SparseBlockSelection& selected,
                      const Tensor& selection_rows, KpoolMlaGeometry geometry,
                      WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                      KpoolSparseMlaOptions opts = {});

void kpool_sparse_mla(const Tensor& query, const KpoolMlaFactors& factors,
                      const PagedKvTrackView& latent_track, std::uint32_t layer_idx,
                      const RaggedBatchView& batch, const SparseBlockSelection& selected,
                      const Tensor& selection_rows, KpoolMlaGeometry geometry,
                      WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                      KpoolSparseMlaOptions opts = {});

} // namespace ninfer::ops
