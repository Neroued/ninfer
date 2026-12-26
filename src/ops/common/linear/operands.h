#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/grouped_linear.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/split_plan.h"

#include <cstdint>
#include <span>

namespace ninfer::ops::common {

[[nodiscard]] std::int32_t validate_split_widths(std::span<const std::int32_t> rows);

void validate_token_range(std::int32_t min_tokens, std::int32_t max_tokens, const char* op_name);

void validate_bf16_matrix_2d(const Tensor& t, const char* name, const char* op_name);

void validate_device_weight_2d(const Weight& w, const char* op_name);

void validate_device_weight_3d_raw(const Weight& w, const char* op_name);

void validate_grouped_linear_workspace_args(QType qtype, QuantLayout layout, std::int32_t groups,
                                            std::int32_t n_per_group, std::int32_t k_per_group,
                                            ActivationPolicy policy, std::int32_t min_tokens,
                                            std::int32_t max_tokens);

void validate_grouped_linear_operands(const Tensor& x, const Weight& w, const Tensor& out,
                                      std::int32_t exec_device);

void validate_grouped_linear_packet_operands(const ActivationPacket& x, const Weight& w,
                                             const Tensor& out, std::int32_t exec_device);

void validate_optional_bias(const Tensor* bias, std::int32_t expected_rows,
                            MemoryKind expected_memory, std::int32_t expected_device,
                            const char* op_name);

void validate_linear_operands(const Tensor& x, const Weight& w, const Tensor& out,
                              const LinearEpilogue& epilogue, std::int32_t exec_device);

void validate_linear_pair_operands(const Tensor& x0, const Tensor& x1,
                                   const Weight& w0, const Weight& w1,
                                   const Tensor& y0, const Tensor& y1,
                                   const LinearEpilogue& ep0, const LinearEpilogue& ep1,
                                   std::int32_t exec_device);

void validate_linear_packet_operands(const ActivationPacket& x, const Weight& w, const Tensor& out,
                                     const LinearEpilogue& epilogue, std::int32_t exec_device);

LinearSplitPlan validate_linear_split_operands(const Tensor& x, const Weight& w,
                                               std::span<const SplitOutputSlice> outputs,
                                               const Tensor* bias, std::int32_t exec_device);

LinearSplitPlan validate_linear_split_packet_operands(const ActivationPacket& x, const Weight& w,
                                                      std::span<const SplitOutputSlice> outputs,
                                                      const Tensor* bias,
                                                      std::int32_t exec_device);

void validate_linear_swiglu_operands(const Tensor& x, const Weight& gate_up_w, const Tensor& out,
                                     const Tensor* bias, float clamp_limit,
                                     std::int32_t exec_device);

void validate_linear_swiglu_packet_operands(const ActivationPacket& x, const Weight& gate_up_w,
                                            const Tensor& out, const Tensor* bias,
                                            float clamp_limit, std::int32_t exec_device);

void validate_linear_swiglu_to_packet_operands(const Tensor& x, const Weight& gate_up_w,
                                               const ActivationPacketPlan& out_plan,
                                               const ActivationPacket& out_packet,
                                               const Tensor* bias, float clamp_limit,
                                               std::int32_t exec_device);

void validate_linear_swiglu_packet_to_packet_operands(const ActivationPacket& x,
                                                      const Weight& gate_up_w,
                                                      const ActivationPacketPlan& out_plan,
                                                      const ActivationPacket& out_packet,
                                                      const Tensor* bias, float clamp_limit,
                                                      std::int32_t exec_device);

void validate_candidate_spec(const CandidateSpec& spec, std::int32_t n,
                             MemoryKind expected_memory, std::int32_t expected_device,
                             bool require_device_map = true);

void validate_linear_candidates_operands(const Tensor& x, const Weight& w, const Tensor& out_keys,
                                         const CandidateSpec& spec, const Tensor* bias,
                                         std::int32_t exec_device);

void validate_linear_candidates_packet_operands(const ActivationPacket& x, const Weight& w,
                                                const Tensor& out_keys, const CandidateSpec& spec,
                                                const Tensor* bias, std::int32_t exec_device);

// Helper returning effective weight bytes per element (for Roofline & cost model).
[[nodiscard]] constexpr double qtype_weight_bytes_per_elem(QType qtype) noexcept {
    switch (qtype) {
    case QType::BF16: return 2.0;
    case QType::Q8_G32_FP16: return 1.0 + 2.0 / 32.0;
    case QType::Q6_G64_FP16: return 0.75 + 2.0 / 64.0;
    case QType::Q5_G64_FP16: return 0.625 + 2.0 / 64.0;
    case QType::Q4_G64_FP16: return 0.5 + 2.0 / 64.0;
    case QType::FP8_E4M3FN_ROW_BF16: return 1.0;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: return 1.0 + 4.0 / 16384.0;
    case QType::MXFP8: return 1.0 + 1.0 / 32.0;
    case QType::FP4_E2M1_G256_FP32: return 0.5 + 4.0 / 256.0;
    case QType::INT8_ROW_FP32: return 1.0;
    case QType::INT4_ROW_FP32: return 0.5;
    case QType::NVFP4:
    case QType::NVFP4_MUL: return 0.5 + 1.0 / 16.0;
    default: return 2.0;
    }
}

} // namespace ninfer::ops::common
