#include "ops/common/testing/linear_attention/reference.h"
#include "ops/common/testing/linear/reference.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ninfer::ops::common {

namespace {

double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double silu_f64(double x) noexcept { return x * sigmoid_f64(x); }

double softplus_f64(double x) noexcept {
    if (x > 40.0) { return x; }
    if (x < -40.0) { return std::exp(x); }
    return std::log1p(std::exp(x));
}

double round_to_state_dtype(double v, DType state_dtype) noexcept {
    if (state_dtype == DType::BF16) {
        return static_cast<double>(bf16_bits_to_float(float_to_bf16_bits_rn(static_cast<float>(v))));
    }
    return static_cast<double>(static_cast<float>(v));
}

void l2_normalize_f64(std::vector<double>& vec, double eps) noexcept {
    double sum_sq = 0.0;
    for (double v : vec) { sum_sq += v * v; }
    const double inv = 1.0 / std::sqrt(sum_sq + eps);
    for (double& v : vec) { v *= inv; }
}

} // namespace

void reference_causal_conv1d_f64(std::span<const std::uint16_t> x_bf16,
                                 std::span<const double> weight_f64,
                                 std::span<const std::uint16_t> state_in_bf16,
                                 std::int32_t channels, std::int32_t tokens, std::int32_t width,
                                 bool apply_silu, std::vector<std::uint16_t>& state_out_bf16,
                                 std::vector<double>& out_f64) {
    const std::int32_t hist = width - 1;
    state_out_bf16.assign(static_cast<std::size_t>(channels) * hist, 0U);
    out_f64.assign(static_cast<std::size_t>(channels) * tokens, 0.0);

    for (std::int32_t c = 0; c < channels; ++c) {
        auto get_u_bits = [&](std::int32_t idx) -> std::uint16_t {
            if (idx < 0) {
                if (state_in_bf16.empty()) { return 0U; }
                return state_in_bf16[static_cast<std::size_t>(idx + hist) * channels + c];
            }
            return x_bf16[static_cast<std::size_t>(idx) * channels + c];
        };
        for (std::int32_t t = 0; t < tokens; ++t) {
            double acc = 0.0;
            for (std::int32_t j = 0; j < width; ++j) {
                const double w = weight_f64[static_cast<std::size_t>(j) * channels + c];
                const double u = static_cast<double>(bf16_bits_to_float(get_u_bits(t - hist + j)));
                acc += w * u;
            }
            out_f64[static_cast<std::size_t>(t) * channels + c] =
                apply_silu ? silu_f64(acc) : acc;
        }
        for (std::int32_t j = 0; j < hist; ++j) {
            state_out_bf16[static_cast<std::size_t>(j) * channels + c] =
                get_u_bits(tokens - hist + j);
        }
    }
}

void reference_gdn_sequence_f64(std::span<const std::uint16_t> q_bf16,
                                std::span<const std::uint16_t> k_bf16,
                                std::span<const std::uint16_t> v_bf16,
                                std::span<const float> g_f32, std::span<const float> beta_f32,
                                LinearAttentionGeometry geom, std::int32_t tokens, float scale,
                                bool normalize_qk, DType state_dtype,
                                std::span<const double> state_in_f64,
                                std::vector<double>& state_out_f64, std::vector<double>& out_f64) {
    const std::int32_t dk    = geom.key_dim;
    const std::int32_t dv    = geom.value_dim;
    const std::int32_t hqk   = geom.qk_heads;
    const std::int32_t hv    = geom.value_heads;
    const std::int32_t group = hv / hqk;
    const std::size_t state_numel =
        static_cast<std::size_t>(dk) * static_cast<std::size_t>(dv) * static_cast<std::size_t>(hv);
    state_out_f64.assign(state_numel, 0.0);
    if (!state_in_f64.empty()) {
        for (std::size_t i = 0; i < state_numel; ++i) { state_out_f64[i] = state_in_f64[i]; }
    }
    out_f64.assign(static_cast<std::size_t>(dv) * hv * tokens, 0.0);

    std::vector<double> q_vec(static_cast<std::size_t>(dk));
    std::vector<double> k_vec(static_cast<std::size_t>(dk));
    const double dscale = static_cast<double>(scale);

    for (std::int32_t h = 0; h < hv; ++h) {
        const std::int32_t qh = h / group;
        double* s_h           = state_out_f64.data() + static_cast<std::size_t>(h) * dv * dk;
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t qk_off = (static_cast<std::size_t>(t) * hqk + qh) * dk;
            const std::size_t v_off  = (static_cast<std::size_t>(t) * hv + h) * dv;
            const std::size_t gb_off = static_cast<std::size_t>(t) * hv + h;
            for (std::int32_t i = 0; i < dk; ++i) {
                q_vec[i] = static_cast<double>(bf16_bits_to_float(q_bf16[qk_off + i]));
                k_vec[i] = static_cast<double>(bf16_bits_to_float(k_bf16[qk_off + i]));
            }
            if (normalize_qk) {
                l2_normalize_f64(q_vec, 1.0e-6);
                l2_normalize_f64(k_vec, 1.0e-6);
            }
            const double alpha = std::exp(static_cast<double>(g_f32[gb_off]));
            const double beta  = static_cast<double>(beta_f32[gb_off]);

            for (std::int32_t r = 0; r < dv; ++r) {
                double* row = s_h + static_cast<std::size_t>(r) * dk;
                double pred = 0.0;
                for (std::int32_t c = 0; c < dk; ++c) { pred += row[c] * k_vec[c]; }
                const double val   = static_cast<double>(bf16_bits_to_float(v_bf16[v_off + r]));
                const double delta = beta * (val - alpha * pred);
                double o_val       = 0.0;
                for (std::int32_t c = 0; c < dk; ++c) {
                    row[c] = alpha * row[c] + delta * k_vec[c];
                    o_val += row[c] * q_vec[c];
                }
                out_f64[v_off + r] = dscale * o_val;
            }
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(dv) * dk; ++i) {
            s_h[i] = round_to_state_dtype(s_h[i], state_dtype);
        }
    }
}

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
                                std::vector<double>& state_out_f64, std::vector<double>& out_f64) {
    const std::int32_t dk    = geom.key_dim;
    const std::int32_t dv    = geom.value_dim;
    const std::int32_t hqk   = geom.qk_heads;
    const std::int32_t hv    = geom.value_heads;
    const std::int32_t group = hv / hqk;
    const std::size_t state_numel =
        static_cast<std::size_t>(dk) * static_cast<std::size_t>(dv) * static_cast<std::size_t>(hv);
    state_out_f64.assign(state_numel, 0.0);
    if (!state_in_f64.empty()) {
        for (std::size_t i = 0; i < state_numel; ++i) { state_out_f64[i] = state_in_f64[i]; }
    }
    out_f64.assign(static_cast<std::size_t>(dv) * hv * tokens, 0.0);

    std::vector<double> q_vec(static_cast<std::size_t>(dk));
    std::vector<double> k_vec(static_cast<std::size_t>(dk));
    std::vector<double> alpha_vec(static_cast<std::size_t>(dk));
    const double dscale = static_cast<double>(scale);
    const double dlb    = static_cast<double>(lower_bound);

    for (std::int32_t h = 0; h < hv; ++h) {
        const std::int32_t qh = h / group;
        const double a_h      = std::exp(static_cast<double>(a_log_f32[h]));
        double* s_h           = state_out_f64.data() + static_cast<std::size_t>(h) * dv * dk;
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t qk_off = (static_cast<std::size_t>(t) * hqk + qh) * dk;
            const std::size_t v_off  = (static_cast<std::size_t>(t) * hv + h) * dv;
            const std::size_t g_off  = (static_cast<std::size_t>(t) * hv + h) * dk;
            const std::size_t b_off  = static_cast<std::size_t>(t) * hv + h;
            for (std::int32_t c = 0; c < dk; ++c) {
                q_vec[c] = static_cast<double>(bf16_bits_to_float(q_bf16[qk_off + c]));
                k_vec[c] = static_cast<double>(bf16_bits_to_float(k_bf16[qk_off + c]));
                const double raw_g = static_cast<double>(bf16_bits_to_float(g_bf16[g_off + c]));
                const double bias  = static_cast<double>(dt_bias_f32[static_cast<std::size_t>(h) * dk + c]);
                alpha_vec[c]       = std::exp(dlb * sigmoid_f64(a_h * (raw_g + bias)));
            }
            if (normalize_qk) {
                l2_normalize_f64(q_vec, 1.0e-6);
                l2_normalize_f64(k_vec, 1.0e-6);
            }
            const double beta =
                sigmoid_f64(static_cast<double>(bf16_bits_to_float(beta_bf16[b_off])));

            for (std::int32_t r = 0; r < dv; ++r) {
                double* row = s_h + static_cast<std::size_t>(r) * dk;
                double pred = 0.0;
                for (std::int32_t c = 0; c < dk; ++c) {
                    row[c] *= alpha_vec[c];
                    pred += row[c] * k_vec[c];
                }
                const double val   = static_cast<double>(bf16_bits_to_float(v_bf16[v_off + r]));
                const double delta = beta * (val - pred);
                double o_val       = 0.0;
                for (std::int32_t c = 0; c < dk; ++c) {
                    row[c] += delta * k_vec[c];
                    o_val += row[c] * q_vec[c];
                }
                out_f64[v_off + r] = dscale * o_val;
            }
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(dv) * dk; ++i) {
            s_h[i] = round_to_state_dtype(s_h[i], state_dtype);
        }
    }
}

void reference_gdn_control_f64(std::span<const std::uint16_t> a_bf16,
                               std::span<const std::uint16_t> b_bf16,
                               std::span<const float> a_log_f32,
                               std::span<const float> dt_bias_f32, std::int32_t heads,
                               std::int32_t tokens, std::vector<double>& g_f64,
                               std::vector<double>& beta_f64) {
    const std::size_t n = static_cast<std::size_t>(heads) * tokens;
    g_f64.assign(n, 0.0);
    beta_f64.assign(n, 0.0);
    for (std::int32_t m = 0; m < tokens; ++m) {
        for (std::int32_t h = 0; h < heads; ++h) {
            const std::size_t idx = static_cast<std::size_t>(m) * heads + h;
            const double av       = static_cast<double>(bf16_bits_to_float(a_bf16[idx]));
            const double bv       = static_cast<double>(bf16_bits_to_float(b_bf16[idx]));
            const double al       = static_cast<double>(a_log_f32[h]);
            const double db       = static_cast<double>(dt_bias_f32[h]);
            g_f64[idx]            = -std::exp(al) * softplus_f64(av + db);
            beta_f64[idx]         = sigmoid_f64(bv);
        }
    }
}

void reference_gdn_control_proj_f64(std::span<const std::uint16_t> x_bf16,
                                    std::span<const std::uint16_t> norm_weight_bf16, float epsilon,
                                    bool unit_offset, std::span<const std::uint16_t> a_weight_bf16,
                                    std::span<const std::uint16_t> b_weight_bf16,
                                    std::span<const float> a_log_f32,
                                    std::span<const float> dt_bias_f32, std::int32_t heads,
                                    std::int32_t hidden_dim, std::int32_t tokens,
                                    std::vector<double>* normalized_out_f64,
                                    std::vector<double>& g_f64, std::vector<double>& beta_f64) {
    const std::size_t ctrl_n = static_cast<std::size_t>(heads) * tokens;
    g_f64.assign(ctrl_n, 0.0);
    beta_f64.assign(ctrl_n, 0.0);
    const bool with_norm = !norm_weight_bf16.empty();
    if (normalized_out_f64 != nullptr) {
        normalized_out_f64->assign(static_cast<std::size_t>(hidden_dim) * tokens, 0.0);
    }
    std::vector<double> n_vec(static_cast<std::size_t>(hidden_dim));
    for (std::int32_t m = 0; m < tokens; ++m) {
        const std::size_t x_off = static_cast<std::size_t>(m) * hidden_dim;
        if (with_norm) {
            double sum_sq = 0.0;
            for (std::int32_t k = 0; k < hidden_dim; ++k) {
                const double v = static_cast<double>(bf16_bits_to_float(x_bf16[x_off + k]));
                sum_sq += v * v;
            }
            const double inv =
                1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_dim) + static_cast<double>(epsilon));
            for (std::int32_t k = 0; k < hidden_dim; ++k) {
                const double v = static_cast<double>(bf16_bits_to_float(x_bf16[x_off + k]));
                const double w = static_cast<double>(bf16_bits_to_float(norm_weight_bf16[k]));
                n_vec[k]       = v * inv * (unit_offset ? (1.0 + w) : w);
                if (normalized_out_f64 != nullptr) { (*normalized_out_f64)[x_off + k] = n_vec[k]; }
            }
        } else {
            for (std::int32_t k = 0; k < hidden_dim; ++k) {
                n_vec[k] = static_cast<double>(bf16_bits_to_float(x_bf16[x_off + k]));
            }
        }
        for (std::int32_t h = 0; h < heads; ++h) {
            double acc_a = 0.0;
            double acc_b = 0.0;
            const std::size_t w_off = static_cast<std::size_t>(h) * hidden_dim;
            for (std::int32_t k = 0; k < hidden_dim; ++k) {
                acc_a += static_cast<double>(bf16_bits_to_float(a_weight_bf16[w_off + k])) * n_vec[k];
                acc_b += static_cast<double>(bf16_bits_to_float(b_weight_bf16[w_off + k])) * n_vec[k];
            }
            const std::size_t idx = static_cast<std::size_t>(m) * heads + h;
            g_f64[idx]    = -std::exp(static_cast<double>(a_log_f32[h])) *
                            softplus_f64(acc_a + static_cast<double>(dt_bias_f32[h]));
            beta_f64[idx] = sigmoid_f64(acc_b);
        }
    }
}

} // namespace ninfer::ops::common
