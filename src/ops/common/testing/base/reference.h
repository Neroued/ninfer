#pragma once

#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/normalization.h"
#include "ops/common/testing/linear/reference.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::common {

void reference_residual_add_f64(std::span<const std::uint16_t> y, std::span<const std::uint16_t> x,
                                float scale, std::vector<double>& out_f64);

void reference_silu_mul_f64(std::span<const std::uint16_t> gate, std::span<const std::uint16_t> up,
                            float clamp_limit, std::vector<double>& out_f64);

void reference_sigmoid_mul_f64(std::span<const std::uint16_t> gate, std::span<const std::uint16_t> x,
                               std::vector<double>& out_f64);

void reference_gelu_f64(std::span<const std::uint16_t> x, GeluMode mode,
                        std::vector<double>& out_f64);

void reference_logit_softcap_f64(std::span<const double> x, float softcap,
                                 std::vector<double>& out_f64);

void reference_rmsnorm_f64(std::span<const std::uint16_t> x, std::span<const double> weight,
                           std::int32_t d, std::int64_t rows, float eps, bool unit_offset,
                           std::span<const std::uint16_t> residual,
                           std::span<const std::uint16_t> gate, bool has_gate,
                           NormGateKind gate_kind, std::vector<double>& out_f64,
                           std::vector<double>* residual_out_f64 = nullptr,
                           std::vector<double>* inv_rms_f64      = nullptr);

void reference_layer_norm_f64(std::span<const std::uint16_t> x, std::span<const double> weight,
                              std::span<const double> bias, std::int32_t d, std::int64_t rows,
                              float eps, std::span<const std::uint16_t> residual,
                              std::span<const double> residual_gamma, std::vector<double>& out_f64,
                              std::vector<double>* residual_out_f64 = nullptr);

void reference_l2norm_f64(std::span<const std::uint16_t> x, std::int32_t d, std::int64_t rows,
                          float eps, std::vector<double>& out_f64);

} // namespace ninfer::ops::common
