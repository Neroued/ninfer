#include "common/linear/operands.h"
#include "common/base/operands.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {
namespace {

void check_same_device(MemoryKind mk, std::int32_t dev, std::int32_t exec_device,
                       const char* name, const char* op_name) {
    if (!is_device_memory(mk)) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must reside in device memory");
    }
    if (exec_device >= 0 && dev != exec_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " device mismatch");
    }
}

void check_activation_packet_common(const ActivationPacket& x, const Weight& w,
                                    std::int32_t exec_device, const char* op_name) {
    if (x.k <= 0 || x.tokens <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": ActivationPacket has invalid dimensions");
    }
    if (x.k != w.k) {
        throw std::invalid_argument(std::string(op_name) + ": ActivationPacket K mismatch with weight");
    }
    if (x.bf16_view.data != nullptr) {
        validate_bf16_matrix_2d(x.bf16_view, "packet.bf16_view", op_name);
        check_same_device(x.bf16_view.memory_kind, x.bf16_view.device_id, exec_device,
                          "packet.bf16_view", op_name);
        if (x.bf16_view.ne[0] != x.k || x.bf16_view.ne[1] != x.tokens) {
            throw std::invalid_argument(std::string(op_name) + ": packet.bf16_view shape mismatch");
        }
    }
    if (x.opaque_storage.bytes > 0) {
        if (!x.opaque_storage.data) {
            throw std::invalid_argument(std::string(op_name) + ": packet opaque_storage has null data");
        }
        check_same_device(x.opaque_storage.kind, x.opaque_storage.device_id, exec_device,
                          "packet.opaque_storage", op_name);
    }
    if (x.bf16_view.data == nullptr && x.opaque_storage.bytes == 0) {
        throw std::invalid_argument(std::string(op_name) + ": empty ActivationPacket");
    }
}

void check_clamp_limit(float clamp_limit, const char* op_name) {
    if (!std::isfinite(clamp_limit) || clamp_limit < 0.0F) {
        throw std::invalid_argument(std::string(op_name) + ": clamp_limit must be finite and >= 0");
    }
}

} // namespace

std::int32_t validate_split_widths(std::span<const std::int32_t> rows) {
    if (rows.empty() || rows.size() > kMaxLinearSplitSegments) {
        throw std::invalid_argument("linear_split_workspace_capacity_bytes: invalid segment count");
    }
    std::int32_t total = 0;
    for (const auto width : rows) {
        if (width <= 0 || width % 8 || width > INT32_MAX - total) {
            throw std::invalid_argument("linear_split_workspace_capacity_bytes: invalid segment width");
        }
        total += width;
    }
    return total;
}

void validate_token_range(std::int32_t min_tokens, std::int32_t max_tokens, const char* op_name) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument(std::string(op_name) + ": invalid token range [" +
                                    std::to_string(min_tokens) + ", " + std::to_string(max_tokens) +
                                    "]");
    }
}

void validate_bf16_matrix_2d(const Tensor& t, const char* name, const char* op_name) {
    if (!t.data) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " has null data pointer");
    }
    if (t.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must be BF16");
    }
    if (!t.is_contiguous() || t.ne[0] <= 0 || t.ne[1] <= 0 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must be contiguous 2D");
    }
}

void validate_device_weight_2d(const Weight& w, const char* op_name) {
    if (!w.qdata) {
        throw std::invalid_argument(std::string(op_name) + ": weight qdata is null");
    }
    if (!is_device_memory(w.memory_kind)) {
        throw std::invalid_argument(std::string(op_name) + ": weight must reside in device memory");
    }
    if (w.ndim != 0 && w.ndim != 2) {
        throw std::invalid_argument(std::string(op_name) + ": expected 2D weight");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": weight has non-positive dimensions");
    }
    switch (w.qtype) {
    case QType::BF16:
        if (w.layout != QuantLayout::Contiguous) {
            throw std::invalid_argument(std::string(op_name) + ": BF16 weight requires Contiguous layout");
        }
        break;
    case QType::Q4_G64_FP16:
    case QType::Q8_G32_FP16:
        if (w.layout != QuantLayout::RowSplit || !w.scales) {
            throw std::invalid_argument(std::string(op_name) + ": Q4/Q8 weight requires RowSplit layout and scales");
        }
        break;
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        if (w.layout != QuantLayout::RowSplit || !w.scales || !w.qhigh) {
            throw std::invalid_argument(std::string(op_name) + ": Q5/Q6 weight requires RowSplit layout, qhigh, and scales");
        }
        break;
    case QType::FP8_E4M3FN_ROW_BF16:
        if (w.layout != QuantLayout::RowScale || !w.scales) {
            throw std::invalid_argument(std::string(op_name) + ": FP8_ROW weight requires RowScale layout and scales");
        }
        break;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        if (w.layout != QuantLayout::BlockScaleM128K128 || !w.scales) {
            throw std::invalid_argument(std::string(op_name) + ": FP8_BLOCK128 weight requires BlockScaleM128K128 layout and scales");
        }
        break;
    case QType::MXFP8:
        if (w.layout != QuantLayout::RowGroupScale || !w.scales) {
            throw std::invalid_argument(std::string(op_name) + ": MXFP8 weight requires RowGroupScale layout and scales");
        }
        break;
    case QType::FP4_E2M1_G256_FP32:
        if (w.layout != QuantLayout::RowGroupScale || !w.scales || (w.k % 256) != 0) {
            throw std::invalid_argument(
                std::string(op_name) +
                ": FP4_E2M1_G256_FP32 weight requires RowGroupScale layout, scales, and K%256==0");
        }
        break;
    case QType::INT8_ROW_FP32:
        if (w.layout != QuantLayout::RowScale || !w.scales) {
            throw std::invalid_argument(std::string(op_name) + ": INT8_ROW_FP32 weight requires RowScale layout and scales");
        }
        break;
    case QType::INT4_ROW_FP32:
        if (w.layout != QuantLayout::RowScale || !w.scales || (w.k % 2) != 0) {
            throw std::invalid_argument(std::string(op_name) + ": INT4_ROW_FP32 weight requires RowScale layout, scales, and K%2==0");
        }
        break;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (w.layout != QuantLayout::BlockScaleK16M128x4 || !w.scales) {
            throw std::invalid_argument(std::string(op_name) + ": NVFP4 weight requires BlockScaleK16M128x4 layout and scales");
        }
        if (!std::isfinite(w.weight_scale) || w.weight_scale <= 0.0F) {
            throw std::invalid_argument(std::string(op_name) + ": NVFP4 weight_scale must be finite and > 0");
        }
        break;
    default:
        throw std::invalid_argument(std::string(op_name) + ": unsupported weight QType");
    }
}

void validate_device_weight_3d_raw(const Weight& w, const char* op_name) {
    if (!w.qdata) {
        throw std::invalid_argument(std::string(op_name) + ": weight qdata is null");
    }
    if (!is_device_memory(w.memory_kind)) {
        throw std::invalid_argument(std::string(op_name) + ": weight must reside in device memory");
    }
    if (w.ndim != 3) {
        throw std::invalid_argument(std::string(op_name) + ": requires raw 3D Weight (ndim == 3)");
    }
    if (w.prepared.storage_tag != 0U) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": requires unprepared raw 3D Weight (storage_tag == 0)");
    }
    if (w.shape[0] <= 0 || w.shape[1] <= 0 || w.shape[2] <= 0 || w.n != w.shape[1] ||
        w.k != w.shape[2] || w.padded_shape[0] != w.shape[0] || w.padded_shape[1] != w.shape[1] ||
        w.padded_shape[2] != w.shape[2]) {
        throw std::invalid_argument(std::string(op_name) + ": invalid 3D weight shape geometry");
    }
    switch (w.qtype) {
    case QType::BF16:
        if (w.layout != QuantLayout::Contiguous) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": BF16 3D weight requires Contiguous layout");
        }
        break;
    case QType::FP8_E4M3FN_ROW_BF16:
        if (w.layout != QuantLayout::RowScale || !w.scales) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": FP8_ROW 3D weight requires RowScale layout and scales");
        }
        break;
    case QType::MXFP8:
        if (w.layout != QuantLayout::RowGroupScale || !w.scales || (w.k % 32) != 0) {
            throw std::invalid_argument(
                std::string(op_name) +
                ": MXFP8 3D weight requires RowGroupScale layout, scales, and K%32==0");
        }
        break;
    default:
        throw std::invalid_argument(std::string(op_name) + ": unsupported 3D weight QType");
    }
}

void validate_grouped_linear_workspace_args(QType qtype, QuantLayout layout, std::int32_t groups,
                                            std::int32_t n_per_group, std::int32_t k_per_group,
                                            ActivationPolicy policy, std::int32_t min_tokens,
                                            std::int32_t max_tokens) {
    constexpr const char* kOp = "grouped_linear_workspace_capacity_bytes";
    if (groups <= 0 || n_per_group <= 0 || k_per_group <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": groups, N_g, K_g must be positive");
    }
    validate_token_range(min_tokens, max_tokens, kOp);
    if (policy != ActivationPolicy::A16Only && policy != ActivationPolicy::AllowA8 &&
        policy != ActivationPolicy::AllowA4) {
        throw std::invalid_argument(std::string(kOp) + ": invalid ActivationPolicy");
    }
    const bool valid_fmt =
        (qtype == QType::BF16 && layout == QuantLayout::Contiguous) ||
        (qtype == QType::FP8_E4M3FN_ROW_BF16 && layout == QuantLayout::RowScale) ||
        (qtype == QType::MXFP8 && layout == QuantLayout::RowGroupScale && (k_per_group % 32) == 0);
    if (!valid_fmt) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported grouped_linear QType/layout");
    }
}

void validate_grouped_linear_operands(const Tensor& x, const Weight& w, const Tensor& out,
                                      std::int32_t exec_device) {
    constexpr const char* kOp = "grouped_linear";
    validate_device_weight_3d_raw(w, kOp);
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", kOp);
    if (x.data == nullptr && out.data == nullptr) { return; }
    if (x.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("grouped_linear: x and out must both be empty or both be bound");
    }
    const std::int32_t g   = w.shape[0];
    const std::int32_t n_g = w.shape[1];
    const std::int32_t k_g = w.shape[2];
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    if (x.ne[0] != k_g || x.ne[1] != g || x.ne[2] <= 0 || x.ne[3] != 1 || out.ne[0] != n_g ||
        out.ne[1] != g || out.ne[2] != x.ne[2] || out.ne[3] != 1) {
        throw std::invalid_argument(
            "grouped_linear: expected x [K_g, G, T] and out [N_g, G, T] matching 3D weight");
    }
    check_disjoint(out, x, "out and x", kOp);
}

void validate_grouped_linear_packet_operands(const ActivationPacket& x, const Weight& w,
                                             const Tensor& out, std::int32_t exec_device) {
    constexpr const char* kOp = "grouped_linear";
    validate_device_weight_3d_raw(w, kOp);
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", kOp);
    const std::int32_t g   = w.shape[0];
    const std::int32_t n_g = w.shape[1];
    const std::int32_t k_g = w.shape[2];
    if (x.tokens == 0 && out.data == nullptr) {
        if (x.k != 0 && x.k != k_g) {
            throw std::invalid_argument("grouped_linear: empty packet k mismatch");
        }
        return;
    }
    if (out.data == nullptr) {
        throw std::invalid_argument("grouped_linear: non-empty packet requires bound out tensor");
    }
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    if (out.ne[0] != n_g || out.ne[1] != g || out.ne[2] <= 0 || out.ne[3] != 1) {
        throw std::invalid_argument(
            "grouped_linear: out must be BF16 [N_g, G, T] matching 3D weight");
    }
    const std::int64_t expected_tokens =
        static_cast<std::int64_t>(g) * static_cast<std::int64_t>(out.ne[2]);
    if (x.k != k_g || static_cast<std::int64_t>(x.tokens) != expected_tokens) {
        throw std::invalid_argument(
            "grouped_linear: ActivationPacket requires k == K_g and tokens == G * T");
    }
    check_activation_packet_common(x, w, exec_device, kOp);
    if (x.bf16_view.data != nullptr) {
        check_disjoint(out, x.bf16_view, "out and packet.bf16_view", kOp);
    }
    if (x.opaque_storage.bytes > 0 &&
        ranges_overlap(out.data, tensor_span_bytes(out), x.opaque_storage.data,
                       x.opaque_storage.bytes)) {
        throw std::invalid_argument("grouped_linear: out must not overlap packet.opaque_storage");
    }
}

void validate_optional_bias(const Tensor* bias, std::int32_t expected_rows,
                            MemoryKind expected_memory, std::int32_t expected_device,
                            const char* op_name) {
    if (!bias) { return; }
    if (!bias->data || bias->dtype != DType::BF16 || !bias->is_contiguous() ||
        bias->ne[0] != expected_rows || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": bias must be contiguous BF16 [N]");
    }
    if (bias->memory_kind != expected_memory || bias->device_id != expected_device) {
        throw std::invalid_argument(std::string(op_name) + ": bias device/memory_kind mismatch");
    }
}

void validate_linear_operands(const Tensor& x, const Weight& w, const Tensor& out,
                              const LinearEpilogue& epilogue, std::int32_t exec_device) {
    validate_bf16_matrix_2d(x, "x", "linear");
    validate_bf16_matrix_2d(out, "out", "linear");
    validate_device_weight_2d(w, "linear");
    check_same_device(x.memory_kind, x.device_id, exec_device, "x", "linear");
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", "linear");
    check_same_device(out.memory_kind, out.device_id, exec_device, "out", "linear");
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: shape mismatch between x, w, and out");
    }
    if (out.data == x.data) {
        throw std::invalid_argument("linear: out must not alias x");
    }
    validate_optional_bias(epilogue.bias, w.n, out.memory_kind, out.device_id, "linear");
    if (epilogue.residual) {
        validate_bf16_matrix_2d(*epilogue.residual, "residual", "linear");
        check_same_device(epilogue.residual->memory_kind, epilogue.residual->device_id,
                          exec_device, "residual", "linear");
        if (epilogue.residual->ne[0] != w.n || epilogue.residual->ne[1] != x.ne[1]) {
            throw std::invalid_argument("linear: residual shape mismatch");
        }
    }
}

void validate_linear_pair_operands(const Tensor& x0, const Tensor& x1,
                                   const Weight& w0, const Weight& w1,
                                   const Tensor& y0, const Tensor& y1,
                                   const LinearEpilogue& ep0, const LinearEpilogue& ep1,
                                   std::int32_t exec_device) {
    validate_linear_operands(x0, w0, y0, ep0, exec_device);
    validate_linear_operands(x1, w1, y1, ep1, exec_device);
    if (w0.n != w1.n || w0.k != w1.k || w0.qtype != w1.qtype || w0.layout != w1.layout ||
        x0.ne[1] != x1.ne[1]) {
        throw std::invalid_argument("linear_pair: weight geometry, format and token count must match");
    }
    constexpr auto op = "linear_pair";
    check_disjoint(y0, y1, "outputs", op);
    auto check_output = [&](const Tensor& y, const LinearEpilogue& own, const LinearEpilogue& other) {
        check_disjoint(y, x0, "output and first input", op);
        check_disjoint(y, x1, "output and second input", op);
        for (const auto* w : {&w0, &w1}) {
            // Packed weights include any scale and high planes in the parent payload.
            const auto* start = w->payload ? w->payload : w->qdata;
            const auto bytes = w->payload_bytes ? w->payload_bytes :
                static_cast<std::size_t>(w->n) * w->k * sizeof(std::uint16_t);
            if (ranges_overlap(y.data, tensor_span_bytes(y), start, bytes)) {
                throw std::invalid_argument("linear_pair: output overlaps weight storage");
            }
        }
        if (own.bias) { check_disjoint(y, *own.bias, "output and bias", op); }
        if (other.bias) { check_disjoint(y, *other.bias, "output and other bias", op); }
        if (own.residual) { check_disjoint_or_exact_alias(y, *own.residual, "output and residual", op); }
        if (other.residual) { check_disjoint(y, *other.residual, "output and other residual", op); }
    };
    check_output(y0, ep0, ep1);
    check_output(y1, ep1, ep0);
}

void validate_linear_packet_operands(const ActivationPacket& x, const Weight& w, const Tensor& out,
                                     const LinearEpilogue& epilogue, std::int32_t exec_device) {
    validate_bf16_matrix_2d(out, "out", "linear");
    validate_device_weight_2d(w, "linear");
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", "linear");
    check_same_device(out.memory_kind, out.device_id, exec_device, "out", "linear");
    check_activation_packet_common(x, w, exec_device, "linear");
    if (out.ne[0] != w.n || out.ne[1] != x.tokens) {
        throw std::invalid_argument("linear: out shape mismatch with packet/weight");
    }
    if (x.bf16_view.data && out.data == x.bf16_view.data) {
        throw std::invalid_argument("linear: out must not alias packet.bf16_view");
    }
    validate_optional_bias(epilogue.bias, w.n, out.memory_kind, out.device_id, "linear");
    if (epilogue.residual) {
        validate_bf16_matrix_2d(*epilogue.residual, "residual", "linear");
        check_same_device(epilogue.residual->memory_kind, epilogue.residual->device_id,
                          exec_device, "residual", "linear");
        if (epilogue.residual->ne[0] != w.n || epilogue.residual->ne[1] != x.tokens) {
            throw std::invalid_argument("linear: residual shape mismatch");
        }
    }
}

LinearSplitPlan validate_linear_split_operands(const Tensor& x, const Weight& w,
                                               std::span<const SplitOutputSlice> outputs,
                                               const Tensor* bias, std::int32_t exec_device) {
    validate_bf16_matrix_2d(x, "x", "linear_split");
    validate_device_weight_2d(w, "linear_split");
    check_same_device(x.memory_kind, x.device_id, exec_device, "x", "linear_split");
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", "linear_split");
    if (x.ne[0] != w.k) {
        throw std::invalid_argument("linear_split: x.ne[0] != w.k");
    }
    validate_optional_bias(bias, w.n, x.memory_kind, x.device_id, "linear_split");
    return validate_split_outputs(outputs, w.n, x.ne[1], x.memory_kind, x.device_id, x.data);
}

LinearSplitPlan validate_linear_split_packet_operands(const ActivationPacket& x, const Weight& w,
                                                      std::span<const SplitOutputSlice> outputs,
                                                      const Tensor* bias,
                                                      std::int32_t exec_device) {
    validate_device_weight_2d(w, "linear_split");
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", "linear_split");
    check_activation_packet_common(x, w, exec_device, "linear_split");
    validate_optional_bias(bias, w.n, w.memory_kind, w.device_id, "linear_split");
    return validate_split_outputs(outputs, w.n, x.tokens, w.memory_kind, w.device_id,
                                  x.bf16_view.data);
}

void validate_linear_swiglu_operands(const Tensor& x, const Weight& gate_up_w, const Tensor& out,
                                     const Tensor* bias, float clamp_limit,
                                     std::int32_t exec_device) {
    validate_bf16_matrix_2d(x, "x", "linear_swiglu");
    validate_bf16_matrix_2d(out, "out", "linear_swiglu");
    validate_device_weight_2d(gate_up_w, "linear_swiglu");
    check_same_device(x.memory_kind, x.device_id, exec_device, "x", "linear_swiglu");
    check_same_device(gate_up_w.memory_kind, gate_up_w.device_id, exec_device, "gate_up_w",
                      "linear_swiglu");
    check_same_device(out.memory_kind, out.device_id, exec_device, "out", "linear_swiglu");
    check_clamp_limit(clamp_limit, "linear_swiglu");
    if ((gate_up_w.n & 1) != 0) {
        throw std::invalid_argument("linear_swiglu: gate_up_w.n must be even");
    }
    if (x.ne[0] != gate_up_w.k || out.ne[0] != gate_up_w.n / 2 || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear_swiglu: shape mismatch");
    }
    if (out.data == x.data) {
        throw std::invalid_argument("linear_swiglu: out must not alias x");
    }
    validate_optional_bias(bias, gate_up_w.n, out.memory_kind, out.device_id, "linear_swiglu");
}

void validate_linear_swiglu_packet_operands(const ActivationPacket& x, const Weight& gate_up_w,
                                            const Tensor& out, const Tensor* bias,
                                            float clamp_limit, std::int32_t exec_device) {
    validate_bf16_matrix_2d(out, "out", "linear_swiglu");
    validate_device_weight_2d(gate_up_w, "linear_swiglu");
    check_same_device(gate_up_w.memory_kind, gate_up_w.device_id, exec_device, "gate_up_w",
                      "linear_swiglu");
    check_same_device(out.memory_kind, out.device_id, exec_device, "out", "linear_swiglu");
    check_activation_packet_common(x, gate_up_w, exec_device, "linear_swiglu");
    check_clamp_limit(clamp_limit, "linear_swiglu");
    if ((gate_up_w.n & 1) != 0) {
        throw std::invalid_argument("linear_swiglu: gate_up_w.n must be even");
    }
    if (out.ne[0] != gate_up_w.n / 2 || out.ne[1] != x.tokens) {
        throw std::invalid_argument("linear_swiglu: out shape mismatch");
    }
    validate_optional_bias(bias, gate_up_w.n, out.memory_kind, out.device_id, "linear_swiglu");
}

namespace {
void validate_swiglu_out_packet(const ActivationPacketPlan& out_plan,
                                const ActivationPacket& out_packet, std::int32_t half_n,
                                std::int32_t tokens, std::int32_t exec_device,
                                const char* op_name) {
    if (out_packet.k != 0 && out_packet.k != half_n) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": out_packet.k does not match gate_up_w.n/2");
    }
    if (out_packet.tokens != 0 && out_packet.tokens != tokens) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": out_packet.tokens does not match input tokens");
    }
    if (out_packet.opaque_storage.data != nullptr) {
        if (out_packet.opaque_storage.kind != MemoryKind::Device ||
            out_packet.opaque_storage.device_id != exec_device) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": out_packet opaque_storage device mismatch");
        }
    }
    if (out_packet.bf16_view.data != nullptr) {
        validate_bf16_matrix_2d(out_packet.bf16_view, "out_packet.bf16_view", op_name);
        if (out_packet.bf16_view.ne[0] != half_n || out_packet.bf16_view.ne[1] != tokens ||
            out_packet.bf16_view.device_id != exec_device) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": out_packet.bf16_view shape/device mismatch");
        }
    } else if (out_plan.requires_bf16 && out_plan.aliases_bf16 &&
               !out_packet.opaque_storage.data) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": aliased BF16 out_packet requires bf16_view");
    }
}
} // namespace

void validate_linear_swiglu_to_packet_operands(const Tensor& x, const Weight& gate_up_w,
                                               const ActivationPacketPlan& out_plan,
                                               const ActivationPacket& out_packet,
                                               const Tensor* bias, float clamp_limit,
                                               std::int32_t exec_device) {
    constexpr const char* kOp = "linear_swiglu_to_packet";
    validate_bf16_matrix_2d(x, "x", kOp);
    validate_device_weight_2d(gate_up_w, kOp);
    if (x.device_id != exec_device || gate_up_w.device_id != exec_device) {
        throw std::invalid_argument("linear_swiglu_to_packet: device mismatch");
    }
    if ((gate_up_w.n & 1) != 0) {
        throw std::invalid_argument("linear_swiglu_to_packet: gate_up_w.n must be even");
    }
    if (x.ne[0] != gate_up_w.k) {
        throw std::invalid_argument("linear_swiglu_to_packet: x.ne[0] != gate_up_w.k");
    }
    if (!std::isfinite(clamp_limit) || clamp_limit < 0.0F) {
        throw std::invalid_argument("linear_swiglu_to_packet: clamp_limit must be finite and >= 0");
    }
    validate_optional_bias(bias, gate_up_w.n, MemoryKind::Device, exec_device, kOp);
    validate_swiglu_out_packet(out_plan, out_packet, gate_up_w.n / 2, x.ne[1], exec_device, kOp);
}

void validate_linear_swiglu_packet_to_packet_operands(const ActivationPacket& x,
                                                      const Weight& gate_up_w,
                                                      const ActivationPacketPlan& out_plan,
                                                      const ActivationPacket& out_packet,
                                                      const Tensor* bias, float clamp_limit,
                                                      std::int32_t exec_device) {
    constexpr const char* kOp = "linear_swiglu_to_packet";
    validate_device_weight_2d(gate_up_w, kOp);
    if (gate_up_w.device_id != exec_device) {
        throw std::invalid_argument("linear_swiglu_to_packet: weight device mismatch");
    }
    if ((gate_up_w.n & 1) != 0) {
        throw std::invalid_argument("linear_swiglu_to_packet: gate_up_w.n must be even");
    }
    if (x.k != gate_up_w.k || x.tokens <= 0) {
        throw std::invalid_argument("linear_swiglu_to_packet: input packet geometry mismatch");
    }
    if (x.bf16_view.data != nullptr) {
        validate_bf16_matrix_2d(x.bf16_view, "x.bf16_view", kOp);
        if (x.bf16_view.device_id != exec_device || x.bf16_view.ne[0] != x.k ||
            x.bf16_view.ne[1] != x.tokens) {
            throw std::invalid_argument("linear_swiglu_to_packet: x.bf16_view mismatch");
        }
    }
    if (!std::isfinite(clamp_limit) || clamp_limit < 0.0F) {
        throw std::invalid_argument("linear_swiglu_to_packet: clamp_limit must be finite and >= 0");
    }
    validate_optional_bias(bias, gate_up_w.n, MemoryKind::Device, exec_device, kOp);
    validate_swiglu_out_packet(out_plan, out_packet, gate_up_w.n / 2, x.tokens, exec_device, kOp);
}

void validate_candidate_spec(const CandidateSpec& spec, std::int32_t n,
                             MemoryKind expected_memory, std::int32_t expected_device,
                             bool require_device_map) {
    if (n <= 0) {
        throw std::invalid_argument("linear_candidates: weight rows n must be > 0");
    }
    switch (spec.kind) {
    case CandidateKind::Top1:
    case CandidateKind::Top1WithLse:
        if (spec.k != 1) {
            throw std::invalid_argument("linear_candidates: Top1/Top1WithLse requires spec.k == 1");
        }
        break;
    case CandidateKind::TopK:
        if (spec.k <= 0 || spec.k > 64 || spec.k > n) {
            throw std::invalid_argument("linear_candidates: TopK requires 1 <= spec.k <= min(64, n)");
        }
        break;
    default:
        throw std::invalid_argument("linear_candidates: unknown CandidateKind");
    }
    if (spec.row_to_global_ids) {
        const auto& m = *spec.row_to_global_ids;
        if (!m.data || m.dtype != DType::I32 || !m.is_contiguous() || m.ne[0] != n ||
            m.ne[1] != 1 || m.ne[2] != 1 || m.ne[3] != 1) {
            throw std::invalid_argument("linear_candidates: row_to_global_ids must be contiguous I32 [N]");
        }
        if (require_device_map &&
            (m.memory_kind != expected_memory || m.device_id != expected_device)) {
            throw std::invalid_argument("linear_candidates: row_to_global_ids device mismatch");
        }
    } else {
        if (spec.token_begin < 0) {
            throw std::invalid_argument("linear_candidates: token_begin must be >= 0");
        }
        const std::int32_t domain = spec.token_domain == 0 ? (spec.token_begin + n) : spec.token_domain;
        if (domain <= spec.token_begin) {
            throw std::invalid_argument("linear_candidates: token_domain must be > token_begin");
        }
    }
}

static std::int32_t candidate_out_rows(const CandidateSpec& spec) {
    switch (spec.kind) {
    case CandidateKind::Top1: return 1;
    case CandidateKind::Top1WithLse: return 2;
    case CandidateKind::TopK: return spec.k;
    }
    return 0;
}

void validate_linear_candidates_operands(const Tensor& x, const Weight& w, const Tensor& out_keys,
                                         const CandidateSpec& spec, const Tensor* bias,
                                         std::int32_t exec_device) {
    validate_bf16_matrix_2d(x, "x", "linear_candidates");
    validate_device_weight_2d(w, "linear_candidates");
    check_same_device(x.memory_kind, x.device_id, exec_device, "x", "linear_candidates");
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", "linear_candidates");
    if (!out_keys.data || out_keys.dtype != DType::I64 || !out_keys.is_contiguous() ||
        out_keys.ne[2] != 1 || out_keys.ne[3] != 1) {
        throw std::invalid_argument("linear_candidates: out_keys must be contiguous I64 2D");
    }
    check_same_device(out_keys.memory_kind, out_keys.device_id, exec_device, "out_keys",
                      "linear_candidates");
    validate_candidate_spec(spec, w.n, out_keys.memory_kind, out_keys.device_id, true);
    if (x.ne[0] != w.k || out_keys.ne[0] != candidate_out_rows(spec) || out_keys.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear_candidates: shape mismatch");
    }
    validate_optional_bias(bias, w.n, out_keys.memory_kind, out_keys.device_id,
                           "linear_candidates");
}

void validate_linear_candidates_packet_operands(const ActivationPacket& x, const Weight& w,
                                                const Tensor& out_keys, const CandidateSpec& spec,
                                                const Tensor* bias, std::int32_t exec_device) {
    validate_device_weight_2d(w, "linear_candidates");
    check_same_device(w.memory_kind, w.device_id, exec_device, "w", "linear_candidates");
    check_activation_packet_common(x, w, exec_device, "linear_candidates");
    if (!out_keys.data || out_keys.dtype != DType::I64 || !out_keys.is_contiguous() ||
        out_keys.ne[2] != 1 || out_keys.ne[3] != 1) {
        throw std::invalid_argument("linear_candidates: out_keys must be contiguous I64 2D");
    }
    check_same_device(out_keys.memory_kind, out_keys.device_id, exec_device, "out_keys",
                      "linear_candidates");
    validate_candidate_spec(spec, w.n, out_keys.memory_kind, out_keys.device_id, true);
    if (out_keys.ne[0] != candidate_out_rows(spec) || out_keys.ne[1] != x.tokens) {
        throw std::invalid_argument("linear_candidates: shape mismatch");
    }
    validate_optional_bias(bias, w.n, out_keys.memory_kind, out_keys.device_id,
                           "linear_candidates");
}

} // namespace ninfer::ops::common
