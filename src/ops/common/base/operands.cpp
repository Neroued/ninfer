#include "common/base/operands.h"
#include "ninfer/ops/rope.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common {

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b,
                    std::size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) { return false; }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

std::int64_t tensor_numel(const Tensor& t) noexcept {
    if (t.ne[0] <= 0 || t.ne[1] <= 0 || t.ne[2] <= 0 || t.ne[3] <= 0) { return 0; }
    return static_cast<std::int64_t>(t.ne[0]) * t.ne[1] * t.ne[2] * t.ne[3];
}

std::int64_t tensor_outer_rows(const Tensor& t) noexcept {
    if (t.ne[1] <= 0 || t.ne[2] <= 0 || t.ne[3] <= 0) { return 0; }
    return static_cast<std::int64_t>(t.ne[1]) * t.ne[2] * t.ne[3];
}

std::size_t tensor_span_bytes(const Tensor& t) noexcept {
    if (tensor_numel(t) == 0) { return 0; }
    const std::size_t es = dtype_size(t.dtype);
    std::size_t max_off  = 0;
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] > 1) { max_off += static_cast<std::size_t>(t.ne[i] - 1) * t.nb[i]; }
    }
    return max_off + es;
}

bool tensors_overlap(const Tensor& a, const Tensor& b) noexcept {
    return ranges_overlap(a.data, tensor_span_bytes(a), b.data, tensor_span_bytes(b));
}

bool tensors_exact_alias(const Tensor& a, const Tensor& b) noexcept {
    return a.data == b.data && a.dtype == b.dtype && same_shape(a, b) && a.nb[0] == b.nb[0] &&
           a.nb[1] == b.nb[1] && a.nb[2] == b.nb[2] && a.nb[3] == b.nb[3];
}

bool same_shape(const Tensor& a, const Tensor& b) noexcept {
    return a.ne[0] == b.ne[0] && a.ne[1] == b.ne[1] && a.ne[2] == b.ne[2] && a.ne[3] == b.ne[3];
}

bool is_aligned_ptr(const void* p, std::size_t align) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & (align - 1)) == 0;
}

void check_device_tensor(const Tensor& t, const char* name, std::int32_t exec_device,
                         const char* op_name, bool allow_empty) {
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] < 0) {
            throw std::invalid_argument(std::string(op_name) + ": " + name + " has negative extent");
        }
    }
    const std::int64_t n = tensor_numel(t);
    if (n == 0) {
        if (!allow_empty) {
            throw std::invalid_argument(std::string(op_name) + ": " + name + " must be non-empty");
        }
        return;
    }
    if (!t.data) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " has null data");
    }
    if (!is_device_memory(t.memory_kind)) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must be in device memory");
    }
    if (exec_device >= 0 && t.device_id != exec_device) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " device mismatch");
    }
}

void check_contiguous_dtype(const Tensor& t, DType expected, const char* name,
                            std::int32_t exec_device, const char* op_name, bool allow_empty) {
    if (t.dtype != expected) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " has wrong dtype");
    }
    check_device_tensor(t, name, exec_device, op_name, allow_empty);
    if (tensor_numel(t) > 0 && !t.is_contiguous()) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must be contiguous");
    }
}

void check_positive_finite(float v, const char* name, const char* op_name) {
    if (!std::isfinite(v) || v <= 0.0F) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must be finite and > 0");
    }
}

void check_nonneg_finite(float v, const char* name, const char* op_name) {
    if (!std::isfinite(v) || v < 0.0F) {
        throw std::invalid_argument(std::string(op_name) + ": " + name + " must be finite and >= 0");
    }
}

void check_disjoint(const Tensor& a, const Tensor& b, const char* names, const char* op_name) {
    if (tensors_overlap(a, b)) {
        throw std::invalid_argument(std::string(op_name) + ": " + names + " must not overlap");
    }
}

void check_disjoint_or_exact_alias(const Tensor& a, const Tensor& b, const char* names,
                                   const char* op_name) {
    if (tensors_overlap(a, b) && !tensors_exact_alias(a, b)) {
        throw std::invalid_argument(std::string(op_name) + ": " + names + " partially overlap");
    }
}

void validate_residual_add(const Tensor& y, const Tensor& x, float scale,
                           std::int32_t exec_device) {
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("residual_add: scale must be finite");
    }
    check_contiguous_dtype(y, DType::BF16, "y", exec_device, "residual_add");
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "residual_add");
    if (!same_shape(y, x)) {
        throw std::invalid_argument("residual_add: shape mismatch");
    }
    check_disjoint(y, x, "y and x", "residual_add");
}

void validate_scaled_residual_add(const Tensor& residual, const Tensor& update, const Tensor& gamma,
                                  const Tensor& residual_out, std::int32_t exec_device) {
    if (gamma.dtype != DType::BF16 && gamma.dtype != DType::FP32) {
        throw std::invalid_argument("scaled_residual_add: gamma must be BF16 or FP32");
    }
    check_device_tensor(gamma, "gamma", exec_device, "scaled_residual_add", false);
    if (!gamma.is_contiguous() || gamma.ne[1] != 1 || gamma.ne[2] != 1 || gamma.ne[3] != 1) {
        throw std::invalid_argument("scaled_residual_add: gamma must be contiguous 1D [D]");
    }
    check_contiguous_dtype(residual, DType::BF16, "residual", exec_device, "scaled_residual_add");
    check_contiguous_dtype(update, DType::BF16, "update", exec_device, "scaled_residual_add");
    check_contiguous_dtype(residual_out, DType::BF16, "residual_out", exec_device,
                           "scaled_residual_add");
    if (!same_shape(residual, update) || !same_shape(residual, residual_out)) {
        throw std::invalid_argument("scaled_residual_add: shape mismatch");
    }
    if (residual.ne[0] != gamma.ne[0]) {
        throw std::invalid_argument("scaled_residual_add: gamma length must match ne[0]");
    }
    check_disjoint_or_exact_alias(residual_out, residual, "residual_out and residual",
                                  "scaled_residual_add");
    check_disjoint(residual_out, update, "residual_out and update", "scaled_residual_add");
    check_disjoint(residual_out, gamma, "residual_out and gamma", "scaled_residual_add");
}

void validate_add_bias(const Tensor& bias, const Tensor& x, std::int32_t exec_device) {
    check_contiguous_dtype(bias, DType::BF16, "bias", exec_device, "add_bias");
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "add_bias");
    if (bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1 || bias.ne[0] != x.ne[0]) {
        throw std::invalid_argument("add_bias: bias must be 1D [x.ne[0]]");
    }
    check_disjoint(bias, x, "bias and x", "add_bias");
}

void validate_silu_mul(const Tensor& gate, const Tensor& up, const Tensor& out, float clamp_limit,
                       std::int32_t exec_device) {
    check_nonneg_finite(clamp_limit, "clamp_limit", "silu_mul");
    if (gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("silu_mul: gate, up, and out must be BF16");
    }
    check_device_tensor(gate, "gate", exec_device, "silu_mul");
    check_device_tensor(up, "up", exec_device, "silu_mul");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, "silu_mul");
    if (!same_shape(gate, up) || !same_shape(gate, out)) {
        throw std::invalid_argument("silu_mul: shape mismatch");
    }
    check_disjoint(out, gate, "out and gate", "silu_mul");
    check_disjoint(out, up, "out and up", "silu_mul");
}

void validate_sigmoid_mul(const Tensor& gate, const Tensor& x, std::int32_t exec_device) {
    check_contiguous_dtype(gate, DType::BF16, "gate", exec_device, "sigmoid_mul");
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "sigmoid_mul");
    if (!same_shape(gate, x)) {
        throw std::invalid_argument("sigmoid_mul: shape mismatch");
    }
    check_disjoint(gate, x, "gate and x", "sigmoid_mul");
}

void validate_gelu(const Tensor& x, const Tensor& out, std::int32_t exec_device) {
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "gelu");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, "gelu");
    if (!same_shape(x, out)) {
        throw std::invalid_argument("gelu: shape mismatch");
    }
    check_disjoint_or_exact_alias(x, out, "x and out", "gelu");
}

void validate_relu(const Tensor& x, const Tensor& out, std::int32_t exec_device) {
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "relu");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, "relu");
    if (!same_shape(x, out)) {
        throw std::invalid_argument("relu: shape mismatch");
    }
    check_disjoint_or_exact_alias(x, out, "x and out", "relu");
}

void validate_logit_softcap(const Tensor& x, float softcap, const Tensor& out,
                            std::int32_t exec_device) {
    check_positive_finite(softcap, "softcap", "logit_softcap");
    if ((x.dtype != DType::BF16 && x.dtype != DType::FP32) || x.dtype != out.dtype) {
        throw std::invalid_argument("logit_softcap: x and out must both be BF16 or both be FP32");
    }
    check_contiguous_dtype(x, x.dtype, "x", exec_device, "logit_softcap");
    check_contiguous_dtype(out, out.dtype, "out", exec_device, "logit_softcap");
    if (!same_shape(x, out)) {
        throw std::invalid_argument("logit_softcap: shape mismatch");
    }
    check_disjoint_or_exact_alias(x, out, "x and out", "logit_softcap");
}

void validate_cast(const Tensor& src, const Tensor& dst, std::int32_t exec_device) {
    auto is_float_dt = [](DType dt) {
        return dt == DType::FP32 || dt == DType::BF16 || dt == DType::FP16;
    };
    if (!is_float_dt(src.dtype) || !is_float_dt(dst.dtype)) {
        throw std::invalid_argument("cast: only FP32, BF16, and FP16 are supported");
    }
    check_contiguous_dtype(src, src.dtype, "src", exec_device, "cast");
    check_contiguous_dtype(dst, dst.dtype, "dst", exec_device, "cast");
    if (!same_shape(src, dst)) {
        throw std::invalid_argument("cast: shape mismatch");
    }
    check_disjoint(src, dst, "src and dst", "cast");
}

void validate_sum_contributions(std::span<const Tensor> contributions, const Tensor* residual,
                                const Tensor& destination, const Tensor& valid_columns,
                                std::int32_t tokens_per_row, std::int32_t exec_device) {
    if (contributions.empty() || contributions.size() > 4) {
        throw std::invalid_argument("sum_contributions: requires 1..4 contributions");
    }
    check_contiguous_dtype(destination, DType::BF16, "destination", exec_device,
                           "sum_contributions", false);
    for (const auto& c : contributions) {
        check_contiguous_dtype(c, DType::FP32, "contribution", exec_device, "sum_contributions",
                               false);
        if (!same_shape(c, destination)) {
            throw std::invalid_argument("sum_contributions: contribution shape mismatch");
        }
        check_disjoint(c, destination, "contribution and destination", "sum_contributions");
    }
    if (residual != nullptr) {
        check_contiguous_dtype(*residual, DType::BF16, "residual", exec_device,
                               "sum_contributions", false);
        if (!same_shape(*residual, destination)) {
            throw std::invalid_argument("sum_contributions: residual shape mismatch");
        }
        check_disjoint_or_exact_alias(*residual, destination, "residual and destination",
                                      "sum_contributions");
    }
    if (valid_columns.data != nullptr && tensor_numel(valid_columns) > 0) {
        check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", exec_device,
                               "sum_contributions", false);
        if (valid_columns.ne[1] != 1 || valid_columns.ne[2] != 1 || valid_columns.ne[3] != 1) {
            throw std::invalid_argument("sum_contributions: valid_columns must be 1D [P]");
        }
        if (tokens_per_row <= 0 ||
            tensor_outer_rows(destination) !=
                static_cast<std::int64_t>(valid_columns.ne[0]) * tokens_per_row) {
            throw std::invalid_argument(
                "sum_contributions: trailing token count must equal valid_columns.ne[0] * tokens_per_row");
        }
        check_disjoint(valid_columns, destination, "valid_columns and destination",
                       "sum_contributions");
    }
}

void validate_embedding(const Tensor& ids, const Weight& table, const Tensor& out,
                        const EmbeddingOptions& opts, std::int32_t exec_device) {
    if (!std::isfinite(opts.scale)) {
        throw std::invalid_argument("embedding: scale must be finite");
    }
    if (!table.qdata || !is_device_memory(table.memory_kind) ||
        (exec_device >= 0 && table.device_id != exec_device) || table.n <= 0 || table.k <= 0) {
        throw std::invalid_argument("embedding: invalid table weight");
    }
    const bool supported_qtype =
        (table.qtype == QType::BF16 && table.layout == QuantLayout::Contiguous) ||
        (table.qtype == QType::Q8_G32_FP16 && table.layout == QuantLayout::RowSplit && table.scales &&
         (table.k % 32) == 0) ||
        (table.qtype == QType::Q6_G64_FP16 && table.layout == QuantLayout::RowSplit && table.qhigh &&
         table.scales && (table.k % 64) == 0) ||
        (table.qtype == QType::FP8_E4M3FN_ROW_BF16 && table.layout == QuantLayout::RowScale &&
         table.scales) ||
        (table.qtype == QType::INT8_ROW_FP32 && table.layout == QuantLayout::RowScale &&
         table.scales);
    if (!supported_qtype) {
        throw std::invalid_argument("embedding: unsupported table QType/layout or alignment");
    }
    check_contiguous_dtype(ids, DType::I32, "ids", exec_device, "embedding");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, "embedding");
    if (ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
        throw std::invalid_argument("embedding: ids must be 1D [T]");
    }
    if (out.ne[0] != table.k || out.ne[1] != ids.ne[0] || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("embedding: out shape must be [D, T]");
    }
    check_disjoint(ids, out, "ids and out", "embedding");
    if (tensor_numel(out) > 0 &&
        ranges_overlap(out.data, tensor_span_bytes(out), table.payload, table.payload_bytes)) {
        throw std::invalid_argument("embedding: out must not overlap table");
    }
}

void validate_embedding_interpolate_add(const Tensor& table, const Tensor& indices,
                                        const Tensor& weights, const Tensor& x,
                                        std::int32_t exec_device) {
    check_contiguous_dtype(table, DType::BF16, "table", exec_device, "embedding_interpolate_add");
    check_contiguous_dtype(indices, DType::I32, "indices", exec_device, "embedding_interpolate_add");
    check_contiguous_dtype(weights, DType::FP32, "weights", exec_device, "embedding_interpolate_add");
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "embedding_interpolate_add");
    if (table.ne[2] != 1 || table.ne[3] != 1 || x.ne[2] != 1 || x.ne[3] != 1 ||
        indices.ne[2] != 1 || indices.ne[3] != 1 || weights.ne[2] != 1 || weights.ne[3] != 1) {
        throw std::invalid_argument("embedding_interpolate_add: operands must be 2D");
    }
    if (indices.ne[0] != 4 || weights.ne[0] != 4 || x.ne[0] != table.ne[0] ||
        indices.ne[1] != x.ne[1] || weights.ne[1] != x.ne[1]) {
        throw std::invalid_argument("embedding_interpolate_add: shape mismatch");
    }
    check_disjoint(x, table, "x and table", "embedding_interpolate_add");
    check_disjoint(x, indices, "x and indices", "embedding_interpolate_add");
    check_disjoint(x, weights, "x and weights", "embedding_interpolate_add");
}

void validate_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* out, const Tensor* gate,
                      const RmsNormOptions& opts, std::int32_t exec_device, const char* op_name) {
    check_positive_finite(opts.epsilon, "epsilon", op_name);
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, op_name);
    if (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(op_name) + ": weight must be BF16 or FP32");
    }
    check_device_tensor(weight, "weight", exec_device, op_name, x.ne[0] == 0);
    if (tensor_numel(weight) > 0 && !weight.is_contiguous()) {
        throw std::invalid_argument(std::string(op_name) + ": weight must be contiguous");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": weight must be 1D [x.ne[0]]");
    }
    if (out != nullptr) {
        check_contiguous_dtype(*out, DType::BF16, "out", exec_device, op_name);
        if (!same_shape(x, *out)) {
            throw std::invalid_argument(std::string(op_name) + ": out shape mismatch");
        }
        check_disjoint(*out, x, "out and x", op_name);
    }
    if (gate != nullptr) {
        check_contiguous_dtype(*gate, DType::BF16, "gate", exec_device, op_name);
        if (!same_shape(x, *gate)) {
            throw std::invalid_argument(std::string(op_name) + ": gate shape mismatch");
        }
        if (out != nullptr) { check_disjoint(*out, *gate, "out and gate", op_name); }
    }
    if ((opts.residual != nullptr) != (opts.residual_out != nullptr)) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": residual and residual_out must be provided together");
    }
    if (opts.residual != nullptr) {
        check_contiguous_dtype(*opts.residual, DType::BF16, "residual", exec_device, op_name);
        check_contiguous_dtype(*opts.residual_out, DType::BF16, "residual_out", exec_device,
                               op_name);
        if (!same_shape(x, *opts.residual) || !same_shape(x, *opts.residual_out)) {
            throw std::invalid_argument(std::string(op_name) + ": residual shape mismatch");
        }
        check_disjoint_or_exact_alias(*opts.residual_out, *opts.residual,
                                      "residual_out and residual", op_name);
        check_disjoint_or_exact_alias(*opts.residual_out, x, "residual_out and x", op_name);
        if (gate) { check_disjoint(*opts.residual_out, *gate, "residual_out and gate", op_name); }
        if (out != nullptr) {
            check_disjoint(*out, *opts.residual_out, "out and residual_out", op_name);
            check_disjoint(*out, *opts.residual, "out and residual", op_name);
        }
    }
    if (opts.inv_rms_out != nullptr) {
        check_contiguous_dtype(*opts.inv_rms_out, DType::FP32, "inv_rms_out", exec_device, op_name);
        if (opts.inv_rms_out->ne[0] != x.ne[1] || opts.inv_rms_out->ne[1] != x.ne[2] ||
            opts.inv_rms_out->ne[2] != x.ne[3] || opts.inv_rms_out->ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": inv_rms_out shape must be [x.ne[1], x.ne[2], x.ne[3]]");
        }
        check_disjoint(*opts.inv_rms_out, x, "inv_rms_out and x", op_name);
        if (gate) { check_disjoint(*opts.inv_rms_out, *gate, "inv_rms_out and gate", op_name); }
        if (opts.residual) {
            check_disjoint(*opts.inv_rms_out, *opts.residual, "inv_rms_out and residual", op_name);
            check_disjoint(*opts.inv_rms_out, *opts.residual_out,
                           "inv_rms_out and residual_out", op_name);
        }
        if (out != nullptr) {
            check_disjoint(*opts.inv_rms_out, *out, "inv_rms_out and out", op_name);
        }
    }
}

void validate_layer_norm(const Tensor& x, const Tensor& weight, const Tensor* bias,
                         const Tensor& out, const LayerNormOptions& opts,
                         std::int32_t exec_device) {
    check_positive_finite(opts.epsilon, "epsilon", "layer_norm");
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "layer_norm");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, "layer_norm");
    if (!same_shape(x, out)) {
        throw std::invalid_argument("layer_norm: x and out shape mismatch");
    }
    if (weight.dtype != DType::BF16 && weight.dtype != DType::FP32) {
        throw std::invalid_argument("layer_norm: weight must be BF16 or FP32");
    }
    check_device_tensor(weight, "weight", exec_device, "layer_norm", x.ne[0] == 0);
    if (tensor_numel(weight) > 0 && !weight.is_contiguous()) {
        throw std::invalid_argument("layer_norm: weight must be contiguous");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("layer_norm: weight must be 1D [x.ne[0]]");
    }
    check_disjoint(out, x, "out and x", "layer_norm");
    if (bias != nullptr) {
        if (bias->dtype != DType::BF16 && bias->dtype != DType::FP32) {
            throw std::invalid_argument("layer_norm: bias must be BF16 or FP32");
        }
        check_device_tensor(*bias, "bias", exec_device, "layer_norm", x.ne[0] == 0);
        if (tensor_numel(*bias) > 0 && !bias->is_contiguous()) {
            throw std::invalid_argument("layer_norm: bias must be contiguous");
        }
        if (bias->ne[0] != x.ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            throw std::invalid_argument("layer_norm: bias must be 1D [x.ne[0]]");
        }
    }
    if ((opts.residual != nullptr) != (opts.residual_out != nullptr)) {
        throw std::invalid_argument("layer_norm: residual and residual_out must be paired");
    }
    if (opts.residual != nullptr) {
        check_contiguous_dtype(*opts.residual, DType::BF16, "residual", exec_device, "layer_norm");
        check_contiguous_dtype(*opts.residual_out, DType::BF16, "residual_out", exec_device,
                               "layer_norm");
        if (!same_shape(x, *opts.residual) || !same_shape(x, *opts.residual_out)) {
            throw std::invalid_argument("layer_norm: residual shape mismatch");
        }
        check_disjoint_or_exact_alias(*opts.residual_out, *opts.residual,
                                      "residual_out and residual", "layer_norm");
        check_disjoint(*opts.residual_out, x, "residual_out and x", "layer_norm");
        check_disjoint(out, *opts.residual, "out and residual", "layer_norm");
        check_disjoint(out, *opts.residual_out, "out and residual_out", "layer_norm");
        if (opts.residual_gamma != nullptr) {
            if (opts.residual_gamma->dtype != DType::BF16 &&
                opts.residual_gamma->dtype != DType::FP32) {
                throw std::invalid_argument("layer_norm: residual_gamma must be BF16 or FP32");
            }
            check_device_tensor(*opts.residual_gamma, "residual_gamma", exec_device, "layer_norm",
                                x.ne[0] == 0);
            if (opts.residual_gamma->ne[0] != x.ne[0] || opts.residual_gamma->ne[1] != 1 ||
                opts.residual_gamma->ne[2] != 1 || opts.residual_gamma->ne[3] != 1) {
                throw std::invalid_argument("layer_norm: residual_gamma must be 1D [x.ne[0]]");
            }
        }
    }
}

void validate_l2norm(const Tensor& x, float epsilon, const Tensor& out, std::int32_t exec_device) {
    check_positive_finite(epsilon, "epsilon", "l2norm");
    check_contiguous_dtype(x, DType::BF16, "x", exec_device, "l2norm");
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, "l2norm");
    if (!same_shape(x, out)) {
        throw std::invalid_argument("l2norm: shape mismatch");
    }
    check_disjoint(x, out, "x and out", "l2norm");
}

bool is_indexing_dtype(DType dt) noexcept {
    switch (dt) {
    case DType::BF16:
    case DType::FP16:
    case DType::FP32:
    case DType::FP8_E4M3FN:
    case DType::I32:
    case DType::I64:
        return true;
    default:
        return false;
    }
}

void validate_state_image_batch(const StateImageBatchView& state, const StateFieldSlice& field,
                                std::uint32_t layer, std::int32_t expected_batch,
                                std::size_t expected_elem_bytes, std::int32_t exec_device,
                                const char* op_name) {
    if (!state.arena_base.data || state.arena_base.bytes == 0 ||
        !is_device_memory(state.arena_base.kind) ||
        (exec_device >= 0 && state.arena_base.device_id != exec_device)) {
        throw std::invalid_argument(std::string(op_name) + ": invalid StateImage arena_base");
    }
    if (state.num_seqs != expected_batch || state.num_seqs <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": StateImage num_seqs mismatch");
    }
    if (layer >= field.layers || field.per_layer_bytes < expected_elem_bytes) {
        throw std::invalid_argument(std::string(op_name) + ": StateFieldSlice layer/bytes invalid");
    }
    const std::size_t field_end =
        field.offset_bytes + static_cast<std::size_t>(layer) * field.layer_stride_bytes +
        expected_elem_bytes;
    if (state.image_bytes > 0 && field_end > state.image_bytes) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": StateFieldSlice exceeds StateImage image_bytes");
    }
}

void validate_vision_unfold_3x3(const Tensor& patch_hidden, const Tensor& grid_hw,
                                const Tensor& out, std::int32_t exec_device) {
    constexpr const char* kOp = "vision_unfold_3x3";
    const bool all_empty =
        (patch_hidden.data == nullptr && grid_hw.data == nullptr && out.data == nullptr);
    const bool any_empty =
        (patch_hidden.data == nullptr || grid_hw.data == nullptr || out.data == nullptr);
    if (all_empty) { return; }
    if (any_empty) {
        throw std::invalid_argument(
            "vision_unfold_3x3: empty image/patch/output tensors must all be empty or all be bound");
    }
    check_contiguous_dtype(patch_hidden, DType::BF16, "patch_hidden", exec_device, kOp, false);
    check_contiguous_dtype(grid_hw, DType::I32, "grid_hw", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    if (patch_hidden.ne[0] <= 0 || patch_hidden.ne[1] <= 0 || patch_hidden.ne[2] != 1 ||
        patch_hidden.ne[3] != 1) {
        throw std::invalid_argument("vision_unfold_3x3: patch_hidden must be 2D [C, total_patches]");
    }
    if (grid_hw.ne[0] != 2 || grid_hw.ne[1] <= 0 || grid_hw.ne[2] != 1 || grid_hw.ne[3] != 1) {
        throw std::invalid_argument("vision_unfold_3x3: grid_hw must be 2D I32 [2, num_images]");
    }
    if (static_cast<std::int64_t>(out.ne[0]) != static_cast<std::int64_t>(patch_hidden.ne[0]) * 9 ||
        out.ne[1] <= 0 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument(
            "vision_unfold_3x3: out must be 2D BF16 [9 * C, total_out_tokens]");
    }
    check_disjoint(out, patch_hidden, "out and patch_hidden", kOp);
    check_disjoint(out, grid_hw, "out and grid_hw", kOp);
}

void validate_mean_pool_columns(const Tensor& source, std::int32_t group_size, const Tensor& out,
                                std::int32_t exec_device) {
    constexpr const char* kOp = "mean_pool_columns";
    check_contiguous_dtype(source, DType::BF16, "source", exec_device, kOp, false);
    check_contiguous_dtype(out, DType::BF16, "out", exec_device, kOp, false);
    if (group_size <= 0 || source.ne[0] <= 0 || source.ne[1] <= 0 || source.ne[2] != 1 ||
        source.ne[3] != 1 || out.ne[0] != source.ne[0] || out.ne[1] <= 0 || out.ne[2] != 1 ||
        out.ne[3] != 1 || out.ne[1] != source.ne[1] / group_size) {
        throw std::invalid_argument(
            "mean_pool_columns: requires 2D BF16 source [D, T_in], positive group_size, and out [D, T_in / group_size]");
    }
    check_disjoint(source, out, "source and out", kOp);
}

void validate_conv1d(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const Tensor& out, const Conv1dOptions& opts, std::int32_t exec_device) {
    constexpr const char* kOp = "conv1d";
    if (opts.stride <= 0 || opts.dilation <= 0 || opts.pad_left < 0 || opts.pad_right < 0) {
        throw std::invalid_argument("conv1d: stride and dilation must be > 0 and padding >= 0");
    }
    if (input.dtype != DType::BF16 && input.dtype != DType::FP32) {
        throw std::invalid_argument("conv1d: input dtype must be BF16 or FP32");
    }
    const DType dt = input.dtype;
    check_contiguous_dtype(input, dt, "input", exec_device, kOp, false);
    check_contiguous_dtype(weight, dt, "weight", exec_device, kOp, false);
    check_contiguous_dtype(out, dt, "out", exec_device, kOp, false);
    if (input.ne[2] != 1 || input.ne[3] != 1 || input.ne[0] <= 0 || input.ne[1] <= 0) {
        throw std::invalid_argument("conv1d: input must be 2D [C_in, T_in] with positive extents");
    }
    if (weight.ne[3] != 1 || weight.ne[0] <= 0 || weight.ne[1] <= 0 || weight.ne[2] <= 0) {
        throw std::invalid_argument("conv1d: weight must be 3D [K, C_in, C_out]");
    }
    const std::int32_t c_in  = input.ne[0];
    const std::int32_t t_in  = input.ne[1];
    const std::int32_t k     = weight.ne[0];
    const std::int32_t c_out = weight.ne[2];
    if (weight.ne[1] != c_in) {
        throw std::invalid_argument("conv1d: weight.ne[1] must match input C_in");
    }
    const std::int64_t eff_k = static_cast<std::int64_t>(opts.dilation) * (k - 1) + 1;
    const std::int64_t span  = static_cast<std::int64_t>(t_in) + opts.pad_left + opts.pad_right;
    if (span < eff_k) {
        throw std::invalid_argument("conv1d: padded input shorter than effective kernel width");
    }
    const std::int64_t expected_t_out = (span - eff_k) / opts.stride + 1;
    if (out.ne[0] != c_out || out.ne[1] != expected_t_out || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("conv1d: out shape must be [C_out, T_out]");
    }
    if (bias.data != nullptr) {
        check_contiguous_dtype(bias, dt, "bias", exec_device, kOp, false);
        if (bias.ne[0] != c_out || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
            throw std::invalid_argument("conv1d: bias shape must be [C_out]");
        }
        check_disjoint(bias, out, "bias and out", kOp);
    }
    check_disjoint(input, out, "input and out", kOp);
    check_disjoint(weight, out, "weight and out", kOp);
}

} // namespace ninfer::ops::common
