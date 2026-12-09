#pragma once

#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

// Independent FP64 reference for causal depthwise 1D convolution (+ optional SiLU).
// x_bf16: [C, T]; weight_f64: [C, width] (oldest tap j=0 .. newest tap j=width-1);
// state_in_bf16: empty (zero-init) or [C, width-1];
// state_out_bf16: [C, width-1] exact trailing BF16 words; out_f64: [C, T].
void reference_causal_conv1d_f64(std::span<const std::uint16_t> x_bf16,
                                 std::span<const double> weight_f64,
                                 std::span<const std::uint16_t> state_in_bf16,
                                 std::int32_t channels, std::int32_t tokens, std::int32_t width,
                                 bool apply_silu, std::vector<std::uint16_t>& state_out_bf16,
                                 std::vector<double>& out_f64);

// Independent FP64 reference for GDN sequence recurrence:
// q_bf16/k_bf16: [Dk, Hqk, T]; v_bf16: [Dv, Hv, T]; g_f32/beta_f32: [Hv, T];
// state_in_f64: empty (zero-init) or [Dk, Dv, Hv] (already decoded from FP32 or BF16 storage).
// state_out_f64: final state [Dk, Dv, Hv] (if state_dtype == BF16, rounded once RNE to BF16 -> double);
// out_f64: [Dv, Hv, T].
void reference_gdn_sequence_f64(std::span<const std::uint16_t> q_bf16,
                                std::span<const std::uint16_t> k_bf16,
                                std::span<const std::uint16_t> v_bf16,
                                std::span<const float> g_f32, std::span<const float> beta_f32,
                                LinearAttentionGeometry geom, std::int32_t tokens, float scale,
                                bool normalize_qk, DType state_dtype,
                                std::span<const double> state_in_f64,
                                std::vector<double>& state_out_f64, std::vector<double>& out_f64);

// Independent FP64 reference for KDA sequence recurrence:
// q_bf16/k_bf16: [Dk, Hqk, T]; v_bf16: [Dv, Hv, T]; g_bf16: [Dk, Hv, T]; beta_bf16: [Hv, T];
// a_log_f32: [Hv]; dt_bias_f32: [Dk, Hv].
void reference_kda_sequence_f64(std::span<const std::uint16_t> q_bf16,
                                std::span<const std::uint16_t> k_bf16,
                                std::span<const std::uint16_t> v_bf16,
                                std::span<const std::uint16_t> g_bf16,
                                std::span<const std::uint16_t> beta_bf16,
                                std::span<const float> a_log_f32,
                                std::span<const float> dt_bias_f32, LinearAttentionGeometry geom,
                                std::int32_t tokens, float lower_bound, float scale,
                                bool normalize_qk, DType state_dtype,
                                std::span<const double> state_in_f64,
                                std::vector<double>& state_out_f64, std::vector<double>& out_f64);

// Independent FP64 reference for GDN control activation:
// a_bf16, b_bf16: [Hv, M]; a_log_f32, dt_bias_f32: [Hv]; g_f64, beta_f64: [Hv, M].
void reference_gdn_control_f64(std::span<const std::uint16_t> a_bf16,
                               std::span<const std::uint16_t> b_bf16,
                               std::span<const float> a_log_f32,
                               std::span<const float> dt_bias_f32, std::int32_t heads,
                               std::int32_t tokens, std::vector<double>& g_f64,
                               std::vector<double>& beta_f64);

// Independent FP64 reference for GDN control projection (+ optional fused input RMSNorm):
// x_bf16: [K, M]; norm_weight_bf16: empty or [K]; a_w/b_w: [K, Hv]; a_log/dt_bias: [Hv].
void reference_gdn_control_proj_f64(std::span<const std::uint16_t> x_bf16,
                                    std::span<const std::uint16_t> norm_weight_bf16, float epsilon,
                                    bool unit_offset, std::span<const std::uint16_t> a_weight_bf16,
                                    std::span<const std::uint16_t> b_weight_bf16,
                                    std::span<const float> a_log_f32,
                                    std::span<const float> dt_bias_f32, std::int32_t heads,
                                    std::int32_t hidden_dim, std::int32_t tokens,
                                    std::vector<double>* normalized_out_f64,
                                    std::vector<double>& g_f64, std::vector<double>& beta_f64);

} // namespace ninfer::ops::common
