#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

[[nodiscard]] float bf16_bits_to_float(std::uint16_t bits) noexcept;
[[nodiscard]] std::uint16_t float_to_bf16_bits_rn(float value) noexcept;
[[nodiscard]] float fp16_bits_to_float(std::uint16_t bits) noexcept;
[[nodiscard]] float fp8_e4m3fn_to_float(std::uint8_t bits) noexcept;
[[nodiscard]] float fp4_e2m1_to_float(std::uint8_t nibble) noexcept;
[[nodiscard]] float ue8m0_to_float(std::uint8_t bits) noexcept;

struct HostWeightView {
    QType qtype           = QType::BF16;
    QuantLayout layout    = QuantLayout::Contiguous;
    std::int32_t n        = 0;
    std::int32_t k        = 0;
    std::int32_t padded_k = 0;
    const void* qdata     = nullptr;
    const void* qhigh     = nullptr;
    const void* scales    = nullptr;
    float weight_scale    = 1.0F;
};

void decode_weight_row_f64(const HostWeightView& w, std::int32_t row, double* dst);

void reference_linear_f64(const HostWeightView& w, const std::uint16_t* x_bf16,
                          std::int32_t tokens, const std::uint16_t* bias_bf16,
                          const std::uint16_t* residual_bf16,
                          std::span<const std::int32_t> rows_to_eval,
                          std::vector<double>& out_f64);

void reference_linear_swiglu_f64(const HostWeightView& w, const std::uint16_t* x_bf16,
                                 std::int32_t tokens, const std::uint16_t* bias_bf16,
                                 float clamp_limit, std::span<const std::int32_t> rows_to_eval,
                                 std::vector<double>& out_f64);

void reference_linear_candidates_f64(const HostWeightView& w, const std::uint16_t* x_bf16,
                                     std::int32_t tokens, const std::uint16_t* bias_bf16,
                                     const CandidateSpec& spec,
                                     const std::int32_t* host_row_to_global_ids,
                                     std::vector<std::int64_t>& out_keys);

// Pure FP64 G-group block-diagonal reference:
//   w_group describes one group [N_g, K_g] at group 0 (codes & scales packed contiguously across G groups).
//   x_bf16: [K_g, G, T] (offset = (t * G + g) * K_g + k)
//   out_f64: [N_g, G, T] (offset = (t * G + g) * N_g + n)
void reference_grouped_linear_f64(const HostWeightView& w_group0, std::int32_t groups,
                                  const std::uint16_t* x_bf16, std::int32_t tokens,
                                  std::vector<double>& out_f64);

} // namespace ninfer::ops::common
