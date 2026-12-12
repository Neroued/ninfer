#pragma once

#include "ninfer/core/nf4.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/ple.h"
#include "common/testing/linear/reference.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

// ============================================================================
// 1. Gated Residual (HC) Exact FP64 References (preserving BF16 residual word boundary)
// ============================================================================
void reference_hc_expand_norm_f64(std::span<const std::uint16_t> embedding_bf16,
                                  std::span<const std::uint16_t> norm_weight_bf16, std::int32_t H,
                                  std::int32_t M, float epsilon,
                                  std::vector<std::uint16_t>& residual_bf16_out,
                                  std::vector<double>& normalized_f64_out);

void reference_hc_grouped_rmsnorm_f64(std::span<const std::uint16_t> residual_bf16,
                                      std::span<const std::uint16_t> norm_weight_bf16,
                                      std::int32_t H, std::int32_t M, float epsilon,
                                      std::vector<double>& normalized_f64_out);

void reference_hc_combine_f64(std::span<const std::uint16_t> residual_bf16,
                              std::span<const std::uint16_t> block_output_bf16,
                              std::span<const float> injection_f32, std::int32_t H, std::int32_t M,
                              std::vector<std::uint16_t>& updated_residual_bf16_out);

void reference_hc_stream_mean_f64(std::span<const std::uint16_t> residual_bf16, std::int32_t H,
                                  std::int32_t M, std::vector<double>& out_f64);

void reference_hc_mix_f64(std::span<const std::uint16_t> normalized_bf16, const HostWeightView& w_down,
                          const HostWeightView& w_up,
                          std::int32_t H, std::int32_t M, std::vector<double>& x_out_f64);

void reference_hc_combine_mix_f64(std::span<const std::uint16_t> residual_bf16,
                                  std::span<const std::uint16_t> block_output_bf16,
                                  std::span<const float> injection_f32,
                                  std::span<const std::uint16_t> next_norm_weight_bf16,
                                  float epsilon, const HostWeightView& w_down,
                                  const HostWeightView& w_up,
                                  std::int32_t H, std::int32_t M,
                                  std::vector<std::uint16_t>& updated_residual_bf16_out,
                                  std::vector<double>& x_out_f64);

void reference_hc_mix_f64(std::span<const std::uint16_t> normalized_bf16, const HostWeightView& w_down,
                          const HostWeightView& w_up, const HostWeightView& w_inject,
                          std::int32_t H, std::int32_t M, std::vector<double>& x_out_f64,
                          std::vector<double>& injection_out_f64);

void reference_hc_combine_mix_f64(std::span<const std::uint16_t> residual_bf16,
                                  std::span<const std::uint16_t> block_output_bf16,
                                  std::span<const float> injection_f32, // empty => unit weight 1.0
                                  std::span<const std::uint16_t> next_norm_weight_bf16,
                                  float epsilon, const HostWeightView& w_down,
                                  const HostWeightView& w_up, const HostWeightView& w_inject,
                                  std::int32_t H, std::int32_t M,
                                  std::vector<std::uint16_t>& updated_residual_bf16_out,
                                  std::vector<double>& x_out_f64,
                                  std::vector<double>& next_injection_out_f64);

// ============================================================================
// 2. PLE Exact FP64 / Bit-Exact References (NF4 + Q8 RowSplit/Paged + BF16)
// ============================================================================
struct HostPleShard {
    QType format             = QType::NF4_G16_E4M3FN;
    QuantLayout layout       = QuantLayout::RowPagedG16_4K;
    std::span<const std::uint8_t> data{};
    const Nf4Bf16Lut* nf4_lut = nullptr;
    std::uint32_t row_begin   = 0;
    std::uint32_t rows        = 0;
    std::uint32_t width       = 0;
};

void reference_ngram_embedding_lookup(std::span<const std::int32_t> token_ids,
                                      std::span<const std::int32_t> valid_columns, // [B]
                                      std::span<const std::int32_t> before_tails,  // [2, B]
                                      std::int32_t T, std::int32_t B,
                                      const NgramHashParameters& hash, std::int32_t eos,
                                      std::span<const HostPleShard> shards,
                                      std::vector<std::uint16_t>& embedding_bf16_out);

void reference_ple_gate_conv_add_f64(std::span<const std::uint16_t> proj_key_bf16,
                                     std::span<const std::uint16_t> proj_val_bf16,
                                     std::span<const std::uint16_t> residual_bf16,
                                     std::span<const std::uint16_t> norm_key_bf16,
                                     std::span<const std::uint16_t> norm_query_bf16,
                                     std::span<const std::uint16_t> norm_conv_bf16,
                                     std::span<const std::uint16_t> kernel_bf16,
                                     std::span<const std::uint16_t> before_history_bf16, // [D, 9, B]
                                     std::span<const std::int32_t> valid_columns,        // [B]
                                     std::int32_t H, std::int32_t T, std::int32_t B, float epsilon,
                                     std::span<const std::uint16_t> next_hc_norm_weight, // empty or [H, 4]
                                     float next_hc_epsilon,
                                     std::vector<std::uint16_t>& gated_bf16_out,
                                     std::vector<std::uint16_t>& conv_input_bf16_out, // [D, T, B]
                                     std::vector<std::uint16_t>& updated_residual_bf16_out,
                                     std::vector<double>* normalized_f64_out = nullptr,
                                     std::vector<std::uint16_t>* after_history_bf16_out = nullptr);

void reference_ple_state_extract(std::span<const std::uint16_t> before_history_bf16, // [D, 9, B]
                                 std::span<const std::uint16_t> record_values_bf16,  // [D, R, B]
                                 std::span<const std::int32_t> accepted_columns,     // [B]
                                 std::span<const std::int32_t> live_rows,            // empty or [B]
                                 std::int32_t D, std::int32_t R, std::int32_t B,
                                 std::vector<std::uint16_t>& after_history_bf16_out);

// ============================================================================
// 3. Dynamic Grouped Two-Tap Convolution FP64 Reference
// ============================================================================
void reference_dynamic_grouped_conv_f64(std::span<const std::uint16_t> x_bf16,
                                        std::span<const std::uint16_t> base_kernel_bf16,
                                        bool base_two_sides,
                                        std::span<const std::uint16_t> delta_bf16,
                                        std::int32_t delta_stride, std::int32_t delta_side_off,
                                        std::span<const std::uint16_t> residual_bf16,
                                        std::span<const std::int32_t> valid_columns,
                                        std::int32_t H, std::int32_t W, std::int32_t B,
                                        std::int32_t group_size, std::int32_t side,
                                        std::vector<double>& out_f64);

} // namespace ninfer::ops::common
