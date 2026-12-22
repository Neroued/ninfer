#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

// ============================================================================
// Engram Conditional N-gram Memory (Pure CPU-includable L1 Contract)
//   - Row storage contract: 264 B/row row-interleaved MXFP8
//     [256 B FP8_E4M3FN | 8 B UE8M0] (group_size = 32 along row_dim = 256).
//   - Deterministic 64-bit N-gram hashing helper shared by host lookahead,
//     storage engines, and unit tests.
//   - Zero cuda_runtime.h, zero supports_*(), zero workspace, Graph-safe.
// ============================================================================

inline constexpr std::int32_t kEngramMxfp8GroupSize = 32;
inline constexpr std::int32_t kEngramRowDim         = 256;
inline constexpr std::size_t kEngramMxfp8RowBytes   = 264; // 256 B FP8_E4M3FN + 8 B UE8M0
inline constexpr std::int32_t kEngramDeadToken      = -1;

// Static per-layer hash parameters (baked into .ninfer artifact static resources).
struct EngramHashSpec {
    std::int32_t max_ngram_size    = 4; // Generates 2-gram .. max_ngram_size-gram
    std::int32_t num_heads         = 8; // Hash heads per n-gram order
    std::int32_t pad_compressed_id = 0; // compressed_token_map[engram_pad_token_id]
    std::span<const std::int32_t> compressed_token_map{}; // [vocab_size]
    std::span<const std::int64_t> multipliers{};          // [max_ngram_size], odd positive i64
    std::span<const std::int64_t> primes{};               // [(max_ngram_size - 1) * num_heads]
    std::span<const std::int64_t> offsets{};              // [(max_ngram_size - 1) * num_heads]

    [[nodiscard]] constexpr std::int32_t num_hash_cols() const noexcept {
        return max_ngram_size > 1 && num_heads > 0 ? (max_ngram_size - 1) * num_heads : 0;
    }

    [[nodiscard]] constexpr std::int32_t history_len() const noexcept {
        return max_ngram_size > 1 ? (max_ngram_size - 1) : 0;
    }
};

// Pure deterministic CPU N-gram hash computation (exact match to official engram.py).
//   history_in:        optional [max_ngram_size - 1] chronological compressed IDs (or kEngramDeadToken)
//                      preceding input_ids[0]; empty means start of sequence (all prior slots DEAD).
//   input_ids:         [T] raw token IDs in [0, compressed_token_map.size()).
//   token_active_mask: optional [T] U8 (0 => DEAD image/masked position, non-zero => active); empty => all active.
//   out_hash_ids:      [T * num_hash_cols] I64 row indices into the layer's Engram table (column-major [col, t]).
//   history_out:       optional [max_ngram_size - 1] updated chronological tail after input_ids[T - 1]
//                      (may alias history_in).
void compute_engram_hashes_cpu(const EngramHashSpec& spec,
                               std::span<const std::int32_t> history_in,
                               std::span<const std::int32_t> input_ids,
                               std::span<const std::uint8_t> token_active_mask,
                               std::span<std::int64_t> out_hash_ids,
                               std::span<std::int32_t> history_out = {});

// Device-side dequantization of gathered row-interleaved MXFP8 Engram rows.
//   packed_rows: contiguous Device U8 [row_bytes, num_hash_cols, T] (or [row_bytes * num_hash_cols, T])
//                where row_bytes == row_dim + row_dim / 32 (264 for row_dim = 256).
//                Each row packs [row_dim bytes FP8_E4M3FN | (row_dim / 32) bytes UE8M0].
//   out_bf16:    contiguous Device BF16 [num_hash_cols * row_dim, T] (disjoint from packed_rows).
void engram_mxfp8_dequant(const Tensor& packed_rows, std::int32_t num_hash_cols,
                          std::int32_t row_dim, Tensor& out_bf16, const ExecutionView& exec);

struct EngramGateParams {
    float norm_epsilon  = 1e-20F;
    float dot_clamp_min = 1e-6F;

    friend constexpr bool operator==(EngramGateParams, EngramGateParams) noexcept = default;
};

// Engram gated residual injection into the S-stream mHC residual (zero workspace, Graph-safe).
//   Per (t, s) independently over d in [0, H):
//     rstd = rsqrt(mean_d(h^2) + norm_epsilon) * rsqrt(mean_d(k^2) + norm_epsilon)
//     dot  = sum_d(h[d] * qk_weight[d, s] * k[d]) * rstd * H^(-0.5)
//     gate = (active_mask empty || active_mask[t] != 0)
//            ? sigmoid(copysign(sqrt(max(|dot|, dot_clamp_min)), dot)) : 0
//     out[d, s, t] = (active_mask non-empty && active_mask[t] == 0)
//                    ? residual[d, s, t]
//                    : RN_BF16(h[d] + gate * value[d, t])
//   key:         contiguous Device BF16 [H, S, T]
//   value:       contiguous Device BF16 [H, T]
//   qk_weight:   contiguous Device FP32 or BF16 [H, S] (offline pre-multiplied q_weight * k_weight)
//   residual:    contiguous Device BF16 [H, S, T]
//   active_mask: optional contiguous Device U8 or BOOL [T] (0 => gate forced to 0; empty => all active)
//   out:         contiguous Device BF16 [H, S, T] (may exact-alias residual)
void engram_gated_residual(const Tensor& key, const Tensor& value, const Tensor& qk_weight,
                           const Tensor& residual, const Tensor& active_mask,
                           EngramGateParams params, Tensor& out, const ExecutionView& exec);

} // namespace ninfer::ops
