#include "ops/common/testing/base/reference.h"

#include <algorithm>
#include <cmath>

namespace ninfer::ops::common {
namespace {

inline double silu_f64(double v) noexcept {
    const double e = std::exp(-std::abs(v));
    return v >= 0.0 ? v / (1.0 + e) : (v * e) / (1.0 + e);
}

inline double sigmoid_f64(double v) noexcept {
    const double e = std::exp(-std::abs(v));
    return v >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

} // namespace

void reference_residual_add_f64(std::span<const std::uint16_t> y, std::span<const std::uint16_t> x,
                                float scale, std::vector<double>& out_f64) {
    out_f64.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out_f64[i] = static_cast<double>(bf16_bits_to_float(x[i])) +
                     static_cast<double>(scale) * static_cast<double>(bf16_bits_to_float(y[i]));
    }
}

void reference_silu_mul_f64(std::span<const std::uint16_t> gate, std::span<const std::uint16_t> up,
                            float clamp_limit, std::vector<double>& out_f64) {
    out_f64.resize(gate.size());
    for (std::size_t i = 0; i < gate.size(); ++i) {
        double g = static_cast<double>(bf16_bits_to_float(gate[i]));
        double u = static_cast<double>(bf16_bits_to_float(up[i]));
        if (clamp_limit > 0.0F) {
            const double lim = static_cast<double>(clamp_limit);
            g                = std::min(g, lim);
            u                = std::clamp(u, -lim, lim);
        }
        out_f64[i] = silu_f64(g) * u;
    }
}

void reference_sigmoid_mul_f64(std::span<const std::uint16_t> gate,
                               std::span<const std::uint16_t> x, std::vector<double>& out_f64) {
    out_f64.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out_f64[i] = static_cast<double>(bf16_bits_to_float(x[i])) *
                     sigmoid_f64(static_cast<double>(bf16_bits_to_float(gate[i])));
    }
}

void reference_gelu_f64(std::span<const std::uint16_t> x, GeluMode mode,
                        std::vector<double>& out_f64) {
    out_f64.resize(x.size());
    constexpr double kInvSqrt2    = 0.70710678118654752440;
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double z = static_cast<double>(bf16_bits_to_float(x[i]));
        if (mode == GeluMode::Exact) {
            out_f64[i] = 0.5 * z * (1.0 + std::erf(z * kInvSqrt2));
        } else {
            out_f64[i] = 0.5 * z * (1.0 + std::tanh(kSqrt2OverPi * (z + 0.044715 * z * z * z)));
        }
    }
}

void reference_logit_softcap_f64(std::span<const double> x, float softcap,
                                 std::vector<double>& out_f64) {
    out_f64.resize(x.size());
    const double s = static_cast<double>(softcap);
    for (std::size_t i = 0; i < x.size(); ++i) { out_f64[i] = s * std::tanh(x[i] / s); }
}

void reference_rmsnorm_f64(std::span<const std::uint16_t> x, std::span<const double> weight,
                           std::int32_t d, std::int64_t rows, float eps, bool unit_offset,
                           std::span<const std::uint16_t> residual,
                           std::span<const std::uint16_t> gate, bool has_gate,
                           NormGateKind gate_kind, std::vector<double>& out_f64,
                           std::vector<double>* residual_out_f64,
                           std::vector<double>* inv_rms_f64) {
    out_f64.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(d));
    if (residual_out_f64) { residual_out_f64->resize(out_f64.size()); }
    if (inv_rms_f64) { inv_rms_f64->resize(static_cast<std::size_t>(rows)); }
    const bool has_res = !residual.empty();
    std::vector<double> row_vals(static_cast<std::size_t>(d));
    for (std::int64_t r = 0; r < rows; ++r) {
        double sum_sq          = 0.0;
        const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(d);
        for (std::int32_t i = 0; i < d; ++i) {
            double v = static_cast<double>(bf16_bits_to_float(x[base + i]));
            if (has_res) {
                const float sum_f =
                    bf16_bits_to_float(x[base + i]) + bf16_bits_to_float(residual[base + i]);
                v = static_cast<double>(bf16_bits_to_float(float_to_bf16_bits_rn(sum_f)));
                if (residual_out_f64) { (*residual_out_f64)[base + i] = v; }
            }
            row_vals[static_cast<std::size_t>(i)] = v;
            sum_sq += v * v;
        }
        const double inv =
            1.0 / std::sqrt(sum_sq / static_cast<double>(d) + static_cast<double>(eps));
        if (inv_rms_f64) { (*inv_rms_f64)[static_cast<std::size_t>(r)] = inv; }
        for (std::int32_t i = 0; i < d; ++i) {
            const double g = unit_offset ? (1.0 + weight[static_cast<std::size_t>(i)])
                                         : weight[static_cast<std::size_t>(i)];
            double y = row_vals[static_cast<std::size_t>(i)] * inv * g;
            if (has_gate) {
                const double zv = static_cast<double>(bf16_bits_to_float(gate[base + i]));
                y *= (gate_kind == NormGateKind::SiLU ? silu_f64(zv) : sigmoid_f64(zv));
            }
            out_f64[base + i] = y;
        }
    }
}

void reference_layer_norm_f64(std::span<const std::uint16_t> x, std::span<const double> weight,
                              std::span<const double> bias, std::int32_t d, std::int64_t rows,
                              float eps, std::span<const std::uint16_t> residual,
                              std::span<const double> residual_gamma, std::vector<double>& out_f64,
                              std::vector<double>* residual_out_f64) {
    out_f64.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(d));
    if (residual_out_f64) { residual_out_f64->resize(out_f64.size()); }
    const bool has_res = !residual.empty();
    const bool has_gam = !residual_gamma.empty();
    std::vector<double> row_vals(static_cast<std::size_t>(d));
    for (std::int64_t r = 0; r < rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(d);
        double mean            = 0.0;
        for (std::int32_t i = 0; i < d; ++i) {
            double v = static_cast<double>(bf16_bits_to_float(x[base + i]));
            if (has_res) {
                float upd = bf16_bits_to_float(x[base + i]);
                if (has_gam) {
                    upd = bf16_bits_to_float(float_to_bf16_bits_rn(
                        upd * static_cast<float>(residual_gamma[static_cast<std::size_t>(i)])));
                }
                const float rsum = bf16_bits_to_float(residual[base + i]) + upd;
                v = static_cast<double>(bf16_bits_to_float(float_to_bf16_bits_rn(rsum)));
                if (residual_out_f64) { (*residual_out_f64)[base + i] = v; }
            }
            row_vals[static_cast<std::size_t>(i)] = v;
            mean += v;
        }
        mean /= static_cast<double>(d);
        double var = 0.0;
        for (std::int32_t i = 0; i < d; ++i) {
            const double diff = row_vals[static_cast<std::size_t>(i)] - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(d);
        const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
        for (std::int32_t i = 0; i < d; ++i) {
            double y = (row_vals[static_cast<std::size_t>(i)] - mean) * inv *
                       weight[static_cast<std::size_t>(i)];
            if (!bias.empty()) { y += bias[static_cast<std::size_t>(i)]; }
            out_f64[base + i] = y;
        }
    }
}

void reference_l2norm_f64(std::span<const std::uint16_t> x, std::int32_t d, std::int64_t rows,
                          float eps, std::vector<double>& out_f64) {
    out_f64.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(d));
    for (std::int64_t r = 0; r < rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(d);
        double sum_sq          = 0.0;
        for (std::int32_t i = 0; i < d; ++i) {
            const double v = static_cast<double>(bf16_bits_to_float(x[base + i]));
            sum_sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum_sq + static_cast<double>(eps));
        for (std::int32_t i = 0; i < d; ++i) {
            out_f64[base + i] = static_cast<double>(bf16_bits_to_float(x[base + i])) * inv;
        }
    }
}

} // namespace ninfer::ops::common
