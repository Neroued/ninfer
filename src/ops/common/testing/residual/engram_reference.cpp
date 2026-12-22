#include "common/testing/residual/engram_reference.h"
#include "common/testing/linear/reference.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops::common {

void reference_engram_mxfp8_dequant_f64(std::span<const std::uint8_t> packed_rows,
                                        std::int32_t tokens, std::int32_t num_hash_cols,
                                        std::int32_t row_dim, std::vector<double>& out_f64) {
    if (tokens < 0 || num_hash_cols <= 0 || row_dim <= 0 ||
        (row_dim % kEngramMxfp8GroupSize) != 0) {
        throw std::invalid_argument("reference_engram_mxfp8_dequant_f64: invalid dimensions");
    }
    const std::size_t groups_per_row = static_cast<std::size_t>(row_dim / kEngramMxfp8GroupSize);
    const std::size_t row_bytes      = static_cast<std::size_t>(row_dim) + groups_per_row;
    const std::size_t total_rows =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(num_hash_cols);
    if (packed_rows.size() != total_rows * row_bytes) {
        throw std::invalid_argument("reference_engram_mxfp8_dequant_f64: packed_rows size mismatch");
    }
    out_f64.resize(total_rows * static_cast<std::size_t>(row_dim));
    for (std::size_t r = 0; r < total_rows; ++r) {
        const std::uint8_t* codes  = packed_rows.data() + r * row_bytes;
        const std::uint8_t* scales = codes + static_cast<std::size_t>(row_dim);
        double* dst                = out_f64.data() + r * static_cast<std::size_t>(row_dim);
        for (std::size_t g = 0; g < groups_per_row; ++g) {
            const double s = static_cast<double>(ue8m0_to_float(scales[g]));
            for (std::int32_t j = 0; j < kEngramMxfp8GroupSize; ++j) {
                const std::size_t idx =
                    g * static_cast<std::size_t>(kEngramMxfp8GroupSize) + static_cast<std::size_t>(j);
                dst[idx] = static_cast<double>(fp8_e4m3fn_to_float(codes[idx])) * s;
            }
        }
    }
}

void reference_engram_gated_residual_f64(
    std::span<const std::uint16_t> key_bf16, std::span<const std::uint16_t> value_bf16,
    std::span<const double> qk_weight, std::span<const std::uint16_t> residual_bf16,
    std::span<const std::uint8_t> active_mask, std::int32_t hidden, std::int32_t streams,
    std::int32_t tokens, EngramGateParams params, std::vector<double>& out_f64,
    std::vector<std::uint16_t>* out_bf16) {
    const auto H = static_cast<std::size_t>(hidden);
    const auto S = static_cast<std::size_t>(streams);
    const auto T = static_cast<std::size_t>(tokens);
    out_f64.resize(T * S * H);
    if (out_bf16) { out_bf16->resize(T * S * H); }
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(H));

    for (std::size_t t = 0; t < T; ++t) {
        const bool active = active_mask.empty() || active_mask[t] != 0U;
        for (std::size_t s = 0; s < S; ++s) {
            const std::size_t base = (t * S + s) * H;
            if (!active) {
                for (std::size_t d = 0; d < H; ++d) {
                    const std::uint16_t raw = residual_bf16[base + d];
                    out_f64[base + d]       = static_cast<double>(bf16_bits_to_float(raw));
                    if (out_bf16) { (*out_bf16)[base + d] = raw; }
                }
                continue;
            }
            double h_sq = 0.0;
            double k_sq = 0.0;
            double dot  = 0.0;
            for (std::size_t d = 0; d < H; ++d) {
                const double hv = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d]));
                const double kv = static_cast<double>(bf16_bits_to_float(key_bf16[base + d]));
                const double wv = qk_weight[s * H + d];
                h_sq += hv * hv;
                k_sq += kv * kv;
                dot += hv * wv * kv;
            }
            const double rstd =
                (1.0 / std::sqrt(h_sq / static_cast<double>(H) + static_cast<double>(params.norm_epsilon))) *
                (1.0 / std::sqrt(k_sq / static_cast<double>(H) + static_cast<double>(params.norm_epsilon)));
            const double scaled_dot = dot * rstd * inv_sqrt_h;
            const double mag =
                std::sqrt(std::max(std::abs(scaled_dot), static_cast<double>(params.dot_clamp_min)));
            const double signed_sqrt = std::copysign(mag, scaled_dot);
            const double gate        = 1.0 / (1.0 + std::exp(-signed_sqrt));
            for (std::size_t d = 0; d < H; ++d) {
                const double hv = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d]));
                const double vv = static_cast<double>(bf16_bits_to_float(value_bf16[t * H + d]));
                const double y  = hv + gate * vv;
                out_f64[base + d] = y;
                if (out_bf16) { (*out_bf16)[base + d] = float_to_bf16_bits_rn(static_cast<float>(y)); }
            }
        }
    }
}

} // namespace ninfer::ops::common
