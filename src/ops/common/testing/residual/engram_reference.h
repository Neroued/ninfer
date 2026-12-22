#pragma once

#include "ninfer/ops/residual/engram.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

// Pure FP64 reference for engram_mxfp8_dequant:
//   packed_rows: [T * num_hash_cols * (row_dim + row_dim / 32)] bytes
//   out_f64:     [T * num_hash_cols * row_dim]
void reference_engram_mxfp8_dequant_f64(std::span<const std::uint8_t> packed_rows,
                                        std::int32_t tokens, std::int32_t num_hash_cols,
                                        std::int32_t row_dim, std::vector<double>& out_f64);

// Pure FP64 reference for engram_gated_residual (matches inference/model.py:350-366):
//   key:         BF16 [H, S, T]
//   value:       BF16 [H, T]
//   qk_weight:   FP64 [H, S] (pre-multiplied q_weight * k_weight)
//   residual:    BF16 [H, S, T]
//   active_mask: optional [T] U8 (0 => exact residual passthrough, gate forced to 0)
//   out_f64:     FP64 [H, S, T]
//   out_bf16:    optional exact BF16 output [H, S, T] (preserves residual bits on active_mask==0)
void reference_engram_gated_residual_f64(
    std::span<const std::uint16_t> key_bf16, std::span<const std::uint16_t> value_bf16,
    std::span<const double> qk_weight, std::span<const std::uint16_t> residual_bf16,
    std::span<const std::uint8_t> active_mask, std::int32_t hidden, std::int32_t streams,
    std::int32_t tokens, EngramGateParams params, std::vector<double>& out_f64,
    std::vector<std::uint16_t>* out_bf16 = nullptr);

} // namespace ninfer::ops::common
