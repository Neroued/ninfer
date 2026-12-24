#include "common/moe/operands.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

bool is_contiguous_2d(const Tensor& t, std::int32_t d0, std::int32_t d1, DType dtype) noexcept {
    return t.data != nullptr && t.dtype == dtype && t.ne[0] == d0 && t.ne[1] == d1 &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous();
}

bool is_contiguous_1d(const Tensor& t, std::int32_t d0, DType dtype) noexcept {
    return t.data != nullptr && t.dtype == dtype && t.ne[0] == d0 && t.ne[1] == 1 &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous();
}

void check_tensor_mem(const Tensor& t, bool require_device, std::int32_t device_id,
                      const char* label) {
    if (require_device) {
        if (!is_device_memory(t.memory_kind) || (device_id >= 0 && t.device_id != device_id)) {
            throw std::invalid_argument(std::string(label) + ": must reside on execution device");
        }
    } else {
        if (!is_host_accessible(t.memory_kind)) {
            throw std::invalid_argument(std::string(label) + ": must be host-accessible");
        }
    }
}

void check_weight_matches_spec(const Weight& w, QType qtype, QuantLayout layout,
                               std::int32_t expected_n, std::int32_t expected_k,
                               std::int32_t device_id, const char* label) {
    if (!w.qdata && !w.payload) {
        throw std::invalid_argument(std::string(label) + ": weight payload is null");
    }
    if (!is_device_memory(w.memory_kind) || (device_id >= 0 && w.device_id != device_id)) {
        throw std::invalid_argument(std::string(label) + ": weight must reside on execution device");
    }
    if (w.qtype != qtype || w.layout != layout) {
        throw std::invalid_argument(std::string(label) + ": weight format/layout disagrees with spec");
    }
    if (w.n != expected_n || w.k != expected_k) {
        throw std::invalid_argument(std::string(label) + ": weight dimensions disagree with spec");
    }
}

} // namespace

bool is_valid_moe_weight_format(QType qtype, QuantLayout layout) noexcept {
    switch (qtype) {
    case QType::BF16:
        return layout == QuantLayout::Contiguous;
    case QType::NVFP4:
        return layout == QuantLayout::BlockScaleK16M128x4 ||
               layout == QuantLayout::BatchedBlockScaleK16M128x4;
    case QType::NVFP4_MUL:
        return layout == QuantLayout::BlockScaleK16M128x4 ||
               layout == QuantLayout::BatchedBlockScaleK16M128x4 ||
               layout == QuantLayout::Csf32;
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
        return layout == QuantLayout::BlockScaleM128K128;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
        return layout == QuantLayout::BlockScaleM64K64;
    case QType::FP8_E4M3FN_ROW_BF16:
        return layout == QuantLayout::RowScale;
    case QType::MXFP8:
        return layout == QuantLayout::RowGroupScale;
    case QType::FP4_E2M1_G256_FP32:
        return layout == QuantLayout::RowGroupScale;
    case QType::INT4_ROW_FP32:
        return layout == QuantLayout::RowScale;
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::Q8_G32_FP16:
        return layout == QuantLayout::RowSplit;
    case QType::EXL3_MUL1_B2:
    case QType::EXL3_MUL1_B3:
    case QType::EXL3_MUL1_B4:
        return layout == QuantLayout::Exl3TileNMajor || layout == QuantLayout::Exl3TileKMajor;
    default:
        return false;
    }
}

std::int32_t moe_weight_k_alignment(QType qtype, QuantLayout layout) noexcept {
    switch (qtype) {
    case QType::BF16:
        return 16;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        return layout == QuantLayout::Csf32 ? 64 : 64;
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        return 128;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
        return 16;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
        return 64;
    case QType::FP8_E4M3FN_ROW_BF16:
        return 32;
    case QType::MXFP8:
        return 32;
    case QType::FP4_E2M1_G256_FP32:
        return 256;
    case QType::INT4_ROW_FP32:
        return 32;
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        return 64;
    case QType::Q8_G32_FP16:
        return 32;
    case QType::EXL3_MUL1_B2:
    case QType::EXL3_MUL1_B3:
    case QType::EXL3_MUL1_B4:
        return 128;
    default:
        return 1;
    }
}

std::int32_t moe_weight_n_alignment(QType qtype, QuantLayout layout) noexcept {
    switch (qtype) {
    case QType::BF16:
        return 16;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        return layout == QuantLayout::Csf32 ? 32 : 128;
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
        return 128;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
        return 64;
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::MXFP8:
    case QType::FP4_E2M1_G256_FP32:
    case QType::INT4_ROW_FP32:
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::Q8_G32_FP16:
        return 16;
    case QType::EXL3_MUL1_B2:
    case QType::EXL3_MUL1_B3:
    case QType::EXL3_MUL1_B4:
        return 128;
    default:
        return 1;
    }
}

double moe_weight_bytes_per_element(QType qtype, QuantLayout layout) noexcept {
    switch (qtype) {
    case QType::BF16:
        return 2.0;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        return layout == QuantLayout::Csf32 ? (0.5 + 0.5 / 16.0) : (0.5 + 1.0 / 16.0);
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        return 1.0 + 2.0 / 16384.0;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
        return 1.0 + 4.0 / 16384.0;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
        return 1.0 + 2.0 / 4096.0;
    case QType::FP8_E4M3FN_ROW_BF16:
        return 1.0;
    case QType::MXFP8:
        return 1.0 + 1.0 / 32.0;
    case QType::FP4_E2M1_G256_FP32:
        return 0.5 + 4.0 / 256.0;
    case QType::INT4_ROW_FP32:
        return 0.5;
    case QType::Q4_G64_FP16:
        return 0.5 + 2.0 / 64.0;
    case QType::Q5_G64_FP16:
        return 0.625 + 2.0 / 64.0;
    case QType::Q6_G64_FP16:
        return 0.75 + 2.0 / 64.0;
    case QType::Q8_G32_FP16:
        return 1.0 + 2.0 / 32.0;
    case QType::EXL3_MUL1_B2:
        return 0.25;
    case QType::EXL3_MUL1_B3:
        return 0.375;
    case QType::EXL3_MUL1_B4:
        return 0.5;
    default:
        return 2.0;
    }
}

void validate_moe_activation(const MoeActivationSpec& spec) {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu:
    case MoeActivationKind::GeGlu:
    case MoeActivationKind::Relu2:
        return;
    case MoeActivationKind::ClampedSwiGlu:
        if (!std::isfinite(spec.clamp_limit) || spec.clamp_limit <= 0.0F) {
            throw std::invalid_argument("ClampedSwiGlu requires finite positive clamp_limit");
        }
        return;
    case MoeActivationKind::SoftcappedSwiGlu:
        if (!std::isfinite(spec.gate_softcap) || spec.gate_softcap <= 0.0F ||
            !std::isfinite(spec.up_softcap) || spec.up_softcap <= 0.0F) {
            throw std::invalid_argument(
                "SoftcappedSwiGlu requires finite positive gate_softcap and up_softcap");
        }
        return;
    }
    throw std::invalid_argument("unsupported MoeActivationKind");
}

void validate_moe_routing_spec(const MoeRoutingSpec& spec) {
    if (spec.hidden <= 0 || (spec.hidden % 16) != 0) {
        throw std::invalid_argument("moe routing: hidden must be positive and multiple of 16");
    }
    if (spec.experts <= 0) {
        throw std::invalid_argument("moe routing: experts must be positive");
    }
    if (spec.top_k <= 0 || spec.top_k > spec.experts) {
        throw std::invalid_argument("moe routing: top_k must be in [1, experts]");
    }
    switch (spec.kind) {
    case MoeRoutingKind::TopKSoftmax:
        return;
    case MoeRoutingKind::TopKSigmoid:
        if (spec.has_shared_gate) {
            throw std::invalid_argument("TopKSigmoid does not support control shared_gate row");
        }
        if (!std::isfinite(spec.scaling_factor) || spec.scaling_factor <= 0.0F ||
            !std::isfinite(spec.normalization_epsilon) || spec.normalization_epsilon < 0.0F) {
            throw std::invalid_argument("TopKSigmoid requires valid scaling_factor and epsilon");
        }
        return;
    case MoeRoutingKind::GroupLimitedTopK:
        if (spec.has_shared_gate) {
            throw std::invalid_argument("GroupLimitedTopK does not support control shared_gate row");
        }
        if (!std::isfinite(spec.scaling_factor) || spec.scaling_factor <= 0.0F ||
            !std::isfinite(spec.normalization_epsilon) || spec.normalization_epsilon < 0.0F) {
            throw std::invalid_argument("GroupLimitedTopK requires valid scaling_factor and epsilon");
        }
        if (spec.num_groups <= 0 || (spec.experts % spec.num_groups) != 0 ||
            spec.top_k_groups <= 0 || spec.top_k_groups > spec.num_groups) {
            throw std::invalid_argument("GroupLimitedTopK: invalid num_groups / top_k_groups");
        }
        if (spec.top_k > spec.top_k_groups * (spec.experts / spec.num_groups)) {
            throw std::invalid_argument(
                "GroupLimitedTopK: top_k exceeds experts available in top_k_groups");
        }
        return;
    case MoeRoutingKind::TopKSqrtSoftplus:
        if (spec.has_shared_gate) {
            throw std::invalid_argument(
                "TopKSqrtSoftplus does not support control shared_gate row");
        }
        if (!std::isfinite(spec.scaling_factor) || spec.scaling_factor <= 0.0F ||
            !std::isfinite(spec.normalization_epsilon) || spec.normalization_epsilon < 0.0F ||
            !std::isfinite(spec.gate_temperature) || spec.gate_temperature <= 0.0F) {
            throw std::invalid_argument(
                "TopKSqrtSoftplus requires valid scaling_factor, epsilon, and gate_temperature");
        }
        return;
    }
    throw std::invalid_argument("unsupported MoeRoutingKind");
}

void validate_moe_ffn_spec(const MoeFfnSpec& spec, const char* context) {
    validate_moe_activation(spec.activation);
    if (spec.hidden <= 0 || spec.intermediate <= 0) {
        throw std::invalid_argument(std::string(context) + ": hidden and intermediate must be positive");
    }
    if (!is_valid_moe_weight_format(spec.gate_up_qtype, spec.gate_up_layout)) {
        throw std::invalid_argument(std::string(context) + ": unsupported gate_up QType/QuantLayout");
    }
    if (!is_valid_moe_weight_format(spec.down_qtype, spec.down_layout)) {
        throw std::invalid_argument(std::string(context) + ": unsupported down QType/QuantLayout");
    }
    const auto gu_k_align = moe_weight_k_alignment(spec.gate_up_qtype, spec.gate_up_layout);
    const auto gu_n_align = moe_weight_n_alignment(spec.gate_up_qtype, spec.gate_up_layout);
    const auto dn_k_align = moe_weight_k_alignment(spec.down_qtype, spec.down_layout);
    const auto dn_n_align = moe_weight_n_alignment(spec.down_qtype, spec.down_layout);
    if ((spec.hidden % gu_k_align) != 0 || (spec.hidden % dn_n_align) != 0 || (spec.hidden % 16) != 0) {
        throw std::invalid_argument(std::string(context) + ": hidden does not satisfy format alignment");
    }
    // gate_up has 2 * I rows and H cols (or split I + I for EXL3 dual-suh); down has H rows and I cols.
    const bool gu_is_exl3 = spec.gate_up_layout == QuantLayout::Exl3TileNMajor ||
                            spec.gate_up_layout == QuantLayout::Exl3TileKMajor;
    if ((gu_is_exl3 && (spec.intermediate % gu_n_align) != 0) ||
        (!gu_is_exl3 && ((2 * spec.intermediate) % gu_n_align) != 0) ||
        (spec.intermediate % dn_k_align) != 0 || (spec.intermediate % 16) != 0) {
        throw std::invalid_argument(
            std::string(context) + ": intermediate does not satisfy format alignment");
    }
}

void validate_routed_moe_spec(const RoutedMoeSpec& spec) {
    validate_moe_ffn_spec(spec.ffn, "routed_moe");
    if (spec.experts <= 0) {
        throw std::invalid_argument("routed_moe: experts must be positive");
    }
    if (spec.top_k <= 0 || spec.top_k > spec.experts) {
        throw std::invalid_argument("routed_moe: top_k must be in [1, experts]");
    }
}

void validate_shared_expert_spec(const SharedExpertSpec& spec, std::int32_t expected_hidden) {
    if (spec.kind == SharedExpertKind::None) { return; }
    if (spec.kind != SharedExpertKind::Unscaled && spec.kind != SharedExpertKind::Scaled) {
        throw std::invalid_argument("unsupported SharedExpertKind");
    }
    validate_moe_ffn_spec(spec.ffn, "shared_expert");
    if (spec.ffn.hidden != expected_hidden) {
        throw std::invalid_argument("shared_expert: hidden disagrees with routed hidden");
    }
}

void validate_fused_moe_spec(const FusedMoeSpec& spec) {
    validate_moe_routing_spec(spec.routing);
    validate_routed_moe_spec(spec.routed);
    if (spec.routing.hidden != spec.routed.ffn.hidden ||
        spec.routing.experts != spec.routed.experts ||
        spec.routing.top_k != spec.routed.top_k) {
        throw std::invalid_argument("fused_moe: routing and routed geometry disagree");
    }
    validate_shared_expert_spec(spec.shared, spec.routed.ffn.hidden);
    if (spec.shared.kind == SharedExpertKind::Scaled && !spec.routing.has_shared_gate) {
        throw std::invalid_argument("fused_moe: Scaled shared expert requires routing.has_shared_gate");
    }
    if (spec.shared.kind != SharedExpertKind::Scaled && spec.routing.has_shared_gate) {
        throw std::invalid_argument("fused_moe: routing.has_shared_gate requires Scaled shared expert");
    }
}

void validate_moe_token_interval(std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("moe: token interval requires 0 < min_tokens <= max_tokens");
    }
}

void validate_moe_output_epilogue(DType output_dtype, MoeEpilogue epilogue) {
    if (output_dtype != DType::BF16 && output_dtype != DType::FP32) {
        throw std::invalid_argument("moe: output_dtype must be BF16 or FP32");
    }
    if (epilogue != MoeEpilogue::Write && epilogue != MoeEpilogue::AddResidual) {
        throw std::invalid_argument("moe: unsupported MoeEpilogue");
    }
}

void validate_moe_subset_kind(ExpertSubsetKind kind) {
    switch (kind) {
    case ExpertSubsetKind::All:
    case ExpertSubsetKind::None:
    case ExpertSubsetKind::MaskOnes:
    case ExpertSubsetKind::MaskZeros:
    case ExpertSubsetKind::ReplicaGated:
        return;
    }
    throw std::invalid_argument("moe: unsupported ExpertSubsetKind");
}

void validate_token_validity(const TokenValidity& validity, std::int32_t tokens,
                             bool require_device, std::int32_t device_id) {
    if (validity.valid_columns.data != nullptr) {
        if (validity.stride_per_row <= 0 || (tokens % validity.stride_per_row) != 0) {
            throw std::invalid_argument(
                "token validity: tokens must be a multiple of stride_per_row > 0");
        }
        const std::int32_t rows = tokens / validity.stride_per_row;
        if (!is_contiguous_1d(validity.valid_columns, rows, DType::I32)) {
            throw std::invalid_argument(
                "token validity: valid_columns must be contiguous I32 [P]");
        }
        check_tensor_mem(validity.valid_columns, require_device, device_id,
                         "token validity valid_columns");
    }
    if (validity.active_limit.data != nullptr) {
        if (!is_contiguous_1d(validity.active_limit, 1, DType::I32)) {
            throw std::invalid_argument(
                "token validity: active_limit must be contiguous 1-element I32");
        }
        check_tensor_mem(validity.active_limit, require_device, device_id,
                         "token validity active_limit");
    }
}

void validate_moe_subset(const ExpertSubset& subset, std::int32_t experts,
                         bool require_device, std::int32_t device_id) {
    validate_moe_subset_kind(subset.kind);
    if (subset.kind == ExpertSubsetKind::All || subset.kind == ExpertSubsetKind::None) { return; }
    if (subset.token_block_gap && !subset.token_block_size) {
        throw std::invalid_argument("moe subset: token block gap requires a nonzero block size");
    }
    if (subset.kind == ExpertSubsetKind::ReplicaGated && subset.mask.dtype != DType::U32) {
        throw std::invalid_argument("moe subset: ReplicaGated requires a U32 [E] mask");
    }
    const bool valid_dtype = subset.mask.dtype == DType::I32 || subset.mask.dtype == DType::U32;
    if (!subset.mask.data || !valid_dtype || subset.mask.ne[0] != experts ||
        subset.mask.ne[1] != 1 || subset.mask.ne[2] != 1 || subset.mask.ne[3] != 1 ||
        !subset.mask.is_contiguous()) {
        throw std::invalid_argument("moe subset: mask must be contiguous I32/U32 [E]");
    }
    check_tensor_mem(subset.mask, require_device, device_id, "moe subset mask");
}

void validate_moe_routes(const ExpertRoutes& routes, std::int32_t top_k, std::int32_t tokens,
                         bool require_device, std::int32_t device_id) {
    if (!is_contiguous_2d(routes.ids, top_k, tokens, DType::I32)) {
        throw std::invalid_argument("moe routes: ids must be contiguous I32 [K, T]");
    }
    if (!is_contiguous_2d(routes.coefficients, top_k, tokens, DType::FP32)) {
        throw std::invalid_argument("moe routes: coefficients must be contiguous FP32 [K, T]");
    }
    check_tensor_mem(routes.ids, require_device, device_id, "moe routes.ids");
    check_tensor_mem(routes.coefficients, require_device, device_id, "moe routes.coefficients");
}

void validate_moe_hit_counter(const MoeHitCounter& counter, std::int32_t experts) {
    if (!counter.base) { return; }
    if (counter.bank_dev != nullptr && counter.bank_stride < static_cast<std::uint32_t>(experts)) {
        throw std::invalid_argument("moe hit_counter: bank_stride must be >= experts");
    }
}

void validate_routing_tensors(const Tensor& x, const MoeRoutingSpec& spec,
                              const MoeRoutingInputs& weights, const ExpertRoutes* routes,
                              const Tensor* shared_coefficients, std::int32_t device_id,
                              const MoeExecOptions& opts) {
    validate_moe_routing_spec(spec);
    if (!x.data || x.dtype != DType::BF16 || x.ne[0] != spec.hidden || x.ne[1] <= 0 ||
        x.ne[2] != 1 || x.ne[3] != 1 || !x.is_contiguous()) {
        throw std::invalid_argument("moe routing: x must be contiguous BF16 [H, T], T > 0");
    }
    check_tensor_mem(x, true, device_id, "moe routing x");

    const std::int32_t expected_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    check_weight_matches_spec(weights.control, QType::BF16, QuantLayout::Contiguous, expected_rows,
                              spec.hidden, device_id, "moe routing control");

    if (spec.kind == MoeRoutingKind::TopKSigmoid ||
        spec.kind == MoeRoutingKind::GroupLimitedTopK ||
        spec.kind == MoeRoutingKind::TopKSqrtSoftplus) {
        if (!is_contiguous_1d(weights.correction_bias, spec.experts, DType::FP32)) {
            throw std::invalid_argument(
                "moe routing: correction_bias must be contiguous FP32 [E]");
        }
        check_tensor_mem(weights.correction_bias, true, device_id, "moe routing correction_bias");
    }

    const std::int32_t tokens = x.ne[1];
    if (weights.correction_bias_vl.data != nullptr) {
        if (spec.kind == MoeRoutingKind::TopKSoftmax) {
            throw std::invalid_argument(
                "moe routing: correction_bias_vl is unsupported for TopKSoftmax");
        }
        if (!is_contiguous_1d(weights.correction_bias_vl, spec.experts, DType::FP32)) {
            throw std::invalid_argument(
                "moe routing: correction_bias_vl must be contiguous FP32 [E]");
        }
        check_tensor_mem(weights.correction_bias_vl, true, device_id,
                         "moe routing correction_bias_vl");
    }
    if (weights.image_token_mask.data != nullptr) {
        if (weights.correction_bias_vl.data == nullptr) {
            throw std::invalid_argument(
                "moe routing: image_token_mask requires correction_bias_vl");
        }
        const bool valid_mask_dt = weights.image_token_mask.dtype == DType::U8 ||
                                   weights.image_token_mask.dtype == DType::BOOL;
        if (!valid_mask_dt || !is_contiguous_1d(weights.image_token_mask, tokens,
                                                weights.image_token_mask.dtype)) {
            throw std::invalid_argument(
                "moe routing: image_token_mask must be contiguous U8 or BOOL [T]");
        }
        check_tensor_mem(weights.image_token_mask, true, device_id,
                         "moe routing image_token_mask");
    }
    validate_token_validity(opts.validity, tokens, true, device_id);
    if (routes) {
        validate_moe_routes(*routes, spec.top_k, tokens, true, device_id);
    }
    if (spec.has_shared_gate) {
        if (!shared_coefficients || !is_contiguous_1d(*shared_coefficients, tokens, DType::FP32)) {
            throw std::invalid_argument(
                "moe routing: has_shared_gate requires contiguous FP32 [T] shared_coefficients");
        }
        check_tensor_mem(*shared_coefficients, true, device_id, "moe routing shared_coefficients");
    }
}

void validate_moe_experts_device(const MoeExpertsView& experts, const RoutedMoeSpec& spec,
                                 ExpertSubsetKind subset, std::int32_t device_id) {
    const auto validate_calibration = [&](const float* scales, std::uint32_t count,
                                          float scalar, QType format) {
        if ((scales == nullptr) != (count == 0) ||
            (count && count != 1 && count != static_cast<std::uint32_t>(spec.experts))) {
            throw std::invalid_argument("routed_moe: expected a scalar or full logical calibration table");
        }
        if (scalar != 0.0F && (!std::isfinite(scalar) || scalar < 0.0F)) {
            throw std::invalid_argument("routed_moe: calibration divisor must be finite and positive");
        }
        if (!is_moe_nvfp4_qtype(format) && (scales || (scalar != 0.0F && scalar != 1.0F))) {
            throw std::invalid_argument("routed_moe: activation calibration requires NVFP4 weights");
        }
    };
    const auto& cal = experts.calibration;
    validate_calibration(cal.gate_up_scales, cal.gate_up_count, cal.gate_up_scalar,
                         spec.ffn.gate_up_qtype);
    validate_calibration(cal.down_scales, cal.down_count, cal.down_scalar, spec.ffn.down_qtype);
    if (subset == ExpertSubsetKind::None) { return; }
    const auto& b = experts.bank;
    if (!is_device_memory(b.memory_kind) || (device_id >= 0 && b.device_id != device_id)) {
        throw std::invalid_argument("routed_moe: expert bank must reside on execution device");
    }
    if (b.count < static_cast<std::uint32_t>(spec.experts)) {
        throw std::invalid_argument("routed_moe: expert bank count < spec.experts");
    }
    if (b.gate_up.format != spec.ffn.gate_up_qtype || b.gate_up.layout != spec.ffn.gate_up_layout) {
        throw std::invalid_argument("routed_moe: gate_up bank format/layout disagrees with spec");
    }
    if (b.down.format != spec.ffn.down_qtype || b.down.layout != spec.ffn.down_layout) {
        throw std::invalid_argument("routed_moe: down bank format/layout disagrees with spec");
    }
    if (!b.gate_up.codes || !b.down.codes) {
        throw std::invalid_argument("routed_moe: expert bank codes pointer is null");
    }
    const bool gu_is_exl3 = b.gate_up.layout == QuantLayout::Exl3TileNMajor ||
                            b.gate_up.layout == QuantLayout::Exl3TileKMajor;
    const bool dn_is_exl3 = b.down.layout == QuantLayout::Exl3TileNMajor ||
                            b.down.layout == QuantLayout::Exl3TileKMajor;
    if (gu_is_exl3) {
        if (!b.up.codes || !b.up.high || !b.up.scales || !b.gate_up.high || !b.gate_up.scales) {
            throw std::invalid_argument(
                "routed_moe: EXL3 experts require separate gate (w1) and up (w3) banks with suh/svh");
        }
        if (b.up.format != spec.ffn.gate_up_qtype || b.up.layout != spec.ffn.gate_up_layout) {
            throw std::invalid_argument("routed_moe: EXL3 up bank format/layout disagrees with spec");
        }
    }
    if (dn_is_exl3 && (!b.down.high || !b.down.scales)) {
        throw std::invalid_argument("routed_moe: EXL3 down bank requires suh and svh planes");
    }
    if ((is_moe_nvfp4_qtype(b.gate_up.format) && !b.gate_up.matrix_scales) ||
        (is_moe_nvfp4_qtype(b.down.format) && !b.down.matrix_scales)) {
        throw std::invalid_argument("routed_moe: NVFP4 expert bank requires matrix_scales");
    }
}

void validate_moe_experts_cpu(const CpuMoeExpertsView& experts, const RoutedMoeSpec& spec,
                              ExpertSubsetKind subset) {
    if (subset == ExpertSubsetKind::None) { return; }
    if (!experts.gate_up.parent || !experts.down.parent) {
        throw std::invalid_argument("cpu_routed_moe: weight bank parent is null");
    }
    if (experts.gate_up.parent->memory_kind != MemoryKind::Cpu ||
        experts.down.parent->memory_kind != MemoryKind::Cpu) {
        throw std::invalid_argument("cpu_routed_moe: experts must reside in CPU memory");
    }
    const auto& gu = experts.gate_up.layout;
    const auto& dn = experts.down.layout;
    if (gu.region.count < static_cast<std::uint32_t>(spec.experts) ||
        dn.region.count < static_cast<std::uint32_t>(spec.experts)) {
        throw std::invalid_argument("cpu_routed_moe: weight bank count < spec.experts");
    }
    if (gu.format != spec.ffn.gate_up_qtype || gu.layout != spec.ffn.gate_up_layout ||
        dn.format != spec.ffn.down_qtype || dn.layout != spec.ffn.down_layout) {
        throw std::invalid_argument("cpu_routed_moe: weight bank format/layout disagrees with spec");
    }
    if (gu.region.rows != static_cast<std::uint64_t>(2) * spec.ffn.intermediate ||
        gu.columns != static_cast<std::uint64_t>(spec.ffn.hidden) ||
        dn.region.rows != static_cast<std::uint64_t>(spec.ffn.hidden) ||
        dn.columns != static_cast<std::uint64_t>(spec.ffn.intermediate)) {
        throw std::invalid_argument("cpu_routed_moe: weight bank geometry disagrees with spec");
    }
}

void validate_shared_expert_term(const SharedExpertTerm& term, const SharedExpertSpec& spec,
                                 std::int32_t tokens, std::int32_t device_id) {
    if (term.kind != spec.kind) {
        throw std::invalid_argument("moe: SharedExpertTerm kind disagrees with SharedExpertSpec");
    }
    if (term.kind == SharedExpertKind::None) { return; }
    if (term.gate_up_policy != spec.ffn.gate_up_policy ||
        term.down_policy != spec.ffn.down_policy) {
        throw std::invalid_argument(
            "moe: SharedExpertTerm activation policy disagrees with SharedExpertSpec");
    }
    check_weight_matches_spec(term.weights.gate_up, spec.ffn.gate_up_qtype, spec.ffn.gate_up_layout,
                              2 * spec.ffn.intermediate, spec.ffn.hidden, device_id,
                              "shared_expert gate_up");
    check_weight_matches_spec(term.weights.down, spec.ffn.down_qtype, spec.ffn.down_layout,
                              spec.ffn.hidden, spec.ffn.intermediate, device_id,
                              "shared_expert down");
    if (term.kind == SharedExpertKind::Scaled) {
        if (!is_contiguous_1d(term.coefficients, tokens, DType::FP32)) {
            throw std::invalid_argument(
                "moe: Scaled shared expert requires contiguous FP32 [T] coefficients");
        }
        check_tensor_mem(term.coefficients, true, device_id, "shared_expert coefficients");
    }
}

void validate_moe_io_tensors(const Tensor* x_bf16, std::int32_t hidden, std::int32_t tokens,
                             DType output_dtype, MoeEpilogue epilogue, const Tensor& out,
                             const MoeExecOptions& opts, bool require_device,
                             std::int32_t device_id) {
    validate_moe_output_epilogue(output_dtype, epilogue);
    if (tokens <= 0) {
        throw std::invalid_argument("moe: tokens must be positive");
    }
    if (x_bf16) {
        if (!is_contiguous_2d(*x_bf16, hidden, tokens, DType::BF16)) {
            throw std::invalid_argument("moe: x must be contiguous BF16 [H, T]");
        }
        check_tensor_mem(*x_bf16, require_device, device_id, "moe x");
    }
    if (!is_contiguous_2d(out, hidden, tokens, output_dtype)) {
        throw std::invalid_argument("moe: out shape or dtype disagrees with spec");
    }
    check_tensor_mem(out, require_device, device_id, "moe out");
    if (opts.aux_residual) {
        if (epilogue != MoeEpilogue::AddResidual) {
            throw std::invalid_argument("moe: aux_residual is only valid with MoeEpilogue::AddResidual");
        }
        if (!is_contiguous_2d(*opts.aux_residual, hidden, tokens, output_dtype)) {
            throw std::invalid_argument("moe: aux_residual must match out shape and dtype");
        }
        check_tensor_mem(*opts.aux_residual, require_device, device_id, "moe aux_residual");
    }
    validate_token_validity(opts.validity, tokens, require_device, device_id);
}

} // namespace ninfer::ops::common
