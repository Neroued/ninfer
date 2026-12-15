#pragma once

#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

[[nodiscard]] inline bool is_moe_nvfp4_qtype(QType q) noexcept {
    return q == QType::NVFP4 || q == QType::NVFP4_MUL;
}

[[nodiscard]] inline bool is_moe_fp8_non_mx_qtype(QType q) noexcept {
    return q == QType::FP8_E4M3FN_BLOCK128X128_BF16 || q == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
           q == QType::FP8_E4M3FN_BLOCK64X64_BF16 || q == QType::FP8_E4M3FN_ROW_BF16;
}

[[nodiscard]] inline bool is_moe_fp8_family_qtype(QType q) noexcept {
    return is_moe_fp8_non_mx_qtype(q) || q == QType::MXFP8;
}

[[nodiscard]] inline bool is_moe_int_qtype(QType q) noexcept {
    return q == QType::Q4_G64_FP16 || q == QType::Q5_G64_FP16 || q == QType::Q6_G64_FP16 ||
           q == QType::Q8_G32_FP16;
}

[[nodiscard]] inline bool is_moe_fp4_g256_qtype(QType q) noexcept {
    return q == QType::FP4_E2M1_G256_FP32;
}

[[nodiscard]] inline bool is_moe_int4_row_qtype(QType q) noexcept {
    return q == QType::INT4_ROW_FP32;
}

[[nodiscard]] inline std::size_t moe_align_up(std::size_t n, std::size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
}

void validate_moe_activation(const MoeActivationSpec& spec);
void validate_moe_routing_spec(const MoeRoutingSpec& spec);
void validate_moe_ffn_spec(const MoeFfnSpec& spec, const char* context);
void validate_routed_moe_spec(const RoutedMoeSpec& spec);
void validate_shared_expert_spec(const SharedExpertSpec& spec, std::int32_t expected_hidden);
void validate_fused_moe_spec(const FusedMoeSpec& spec);

void validate_moe_token_interval(std::int32_t min_tokens, std::int32_t max_tokens);
void validate_moe_output_epilogue(DType output_dtype, MoeEpilogue epilogue);
void validate_moe_subset_kind(ExpertSubsetKind kind);

void validate_token_validity(const TokenValidity& validity, std::int32_t tokens,
                             bool require_device, std::int32_t device_id);
void validate_moe_subset(const ExpertSubset& subset, std::int32_t experts,
                         bool require_device, std::int32_t device_id);
void validate_moe_routes(const ExpertRoutes& routes, std::int32_t top_k, std::int32_t tokens,
                         bool require_device, std::int32_t device_id);
void validate_moe_hit_counter(const MoeHitCounter& counter, std::int32_t experts);

void validate_routing_tensors(const Tensor& x, const MoeRoutingSpec& spec,
                              const MoeRoutingInputs& weights, const ExpertRoutes* routes,
                              const Tensor* shared_coefficients, std::int32_t device_id,
                              const MoeExecOptions& opts);

void validate_moe_experts_device(const MoeExpertsView& experts, const RoutedMoeSpec& spec,
                                 ExpertSubsetKind subset, std::int32_t device_id);
void validate_moe_experts_cpu(const CpuMoeExpertsView& experts, const RoutedMoeSpec& spec,
                              ExpertSubsetKind subset);
void validate_shared_expert_term(const SharedExpertTerm& term, const SharedExpertSpec& spec,
                                 std::int32_t tokens, std::int32_t device_id);

void validate_moe_io_tensors(const Tensor* x_bf16, std::int32_t hidden, std::int32_t tokens,
                             DType output_dtype, MoeEpilogue epilogue, const Tensor& out,
                             const MoeExecOptions& opts, bool require_device,
                             std::int32_t device_id);

// Returns true if (qtype, layout) is a valid MoE weight combination.
[[nodiscard]] bool is_valid_moe_weight_format(QType qtype, QuantLayout layout) noexcept;

// Required K / N alignment for a given (qtype, layout) pair.
[[nodiscard]] std::int32_t moe_weight_k_alignment(QType qtype, QuantLayout layout) noexcept;
[[nodiscard]] std::int32_t moe_weight_n_alignment(QType qtype, QuantLayout layout) noexcept;

// Weight byte density (bytes/element including scales) for Roofline & cost modeling.
[[nodiscard]] double moe_weight_bytes_per_element(QType qtype, QuantLayout layout) noexcept;

} // namespace ninfer::ops::common
