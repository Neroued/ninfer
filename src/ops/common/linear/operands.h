#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/split_plan.h"

#include <cstdint>
#include <span>

namespace ninfer::ops::common {

void validate_token_range(std::int32_t min_tokens, std::int32_t max_tokens, const char* op_name);

void validate_bf16_matrix_2d(const Tensor& t, const char* name, const char* op_name);

void validate_device_weight_2d(const Weight& w, const char* op_name);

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
[[nodiscard]] double qtype_weight_bytes_per_elem(QType qtype) noexcept;

} // namespace ninfer::ops::common
