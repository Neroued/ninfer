#include "common/testing/linear/reference.h"

#include "common/numeric/math.h"
#include "common/quant/nvfp4.h"
#include "common/testing/parallel_for.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::common {

float bf16_bits_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    return std::bit_cast<float>(u);
}

std::uint16_t float_to_bf16_bits_rn(float value) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(value);
    if ((u & 0x7f800000U) == 0x7f800000U && (u & 0x007fffffU) != 0U) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    }
    const std::uint32_t lsb      = (u >> 16) & 1U;
    const std::uint32_t rounding = 0x7fffU + lsb;
    return static_cast<std::uint16_t>((u + rounding) >> 16);
}

float fp16_bits_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 15) << 31;
    const std::uint32_t exp  = (bits >> 10) & 0x1fU;
    const std::uint32_t frac = bits & 0x3ffU;
    if (exp == 0) {
        if (frac == 0) { return std::bit_cast<float>(sign); }
        float v = static_cast<float>(frac) * std::ldexp(1.0F, -24);
        return sign ? -v : v;
    }
    if (exp == 31) {
        const std::uint32_t u = sign | 0x7f800000U | (frac << 13);
        return std::bit_cast<float>(u);
    }
    const std::uint32_t u = sign | ((exp + 112U) << 23) | (frac << 13);
    return std::bit_cast<float>(u);
}

float fp8_e4m3fn_to_float(std::uint8_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 7) << 31;
    const std::uint32_t exp  = (bits >> 3) & 0x0fU;
    const std::uint32_t mant = bits & 0x07U;
    if (exp == 0) {
        if (mant == 0) { return std::bit_cast<float>(sign); }
        float v = static_cast<float>(mant) * std::ldexp(1.0F, -9);
        return sign ? -v : v;
    }
    if (exp == 15 && mant == 7) { return std::numeric_limits<float>::quiet_NaN(); }
    const std::uint32_t f32_exp = (exp + 120U) << 23;
    const std::uint32_t f32_man = mant << 20;
    return std::bit_cast<float>(sign | f32_exp | f32_man);
}

float fp4_e2m1_to_float(std::uint8_t nibble) noexcept {
    static constexpr float kMag[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float v = kMag[nibble & 0x07U];
    return (nibble & 0x08U) ? -v : v;
}

float ue8m0_to_float(std::uint8_t bits) noexcept {
    const std::uint32_t u = bits ? (static_cast<std::uint32_t>(bits) << 23) : 0x00400000U;
    return std::bit_cast<float>(u);
}

void decode_weight_row_f64(const HostWeightView& w, std::int32_t row, double* dst) {
    if (row < 0 || row >= w.n) {
        throw std::out_of_range("decode_weight_row_f64: row out of range");
    }
    const std::int32_t k = w.k;
    switch (w.qtype) {
    case QType::BF16: {
        const auto* src =
            static_cast<const std::uint16_t*>(w.qdata) + static_cast<std::int64_t>(row) * k;
        for (std::int32_t col = 0; col < k; ++col) {
            dst[col] = static_cast<double>(bf16_bits_to_float(src[col]));
        }
        return;
    }
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::Q8_G32_FP16: {
        const std::int32_t gsz    = (w.qtype == QType::Q8_G32_FP16) ? 32 : 64;
        const std::int32_t pad_k  = w.padded_k > 0 ? w.padded_k : round_up(k, gsz);
        const std::int32_t groups = pad_k / gsz;
        const auto* codes         = static_cast<const std::uint8_t*>(w.qdata);
        const auto* high          = static_cast<const std::uint8_t*>(w.qhigh);
        const auto* scales        = static_cast<const std::uint16_t*>(w.scales);
        for (std::int32_t g = 0; g < groups; ++g) {
            const std::int64_t gi = static_cast<std::int64_t>(row) * groups + g;
            const double scale    = static_cast<double>(fp16_bits_to_float(scales[gi]));
            const auto* cg        = codes + gi * 32;
            const std::int32_t c0 = g * gsz;
            const std::int32_t cn = std::min(gsz, k - c0);
            if (w.qtype == QType::Q8_G32_FP16) {
                for (std::int32_t j = 0; j < cn; ++j) {
                    dst[c0 + j] = static_cast<double>(static_cast<std::int8_t>(cg[j])) * scale;
                }
            } else if (w.qtype == QType::Q4_G64_FP16) {
                for (std::int32_t j = 0; j < cn; ++j) {
                    const std::uint32_t lo = (cg[j >> 1] >> ((j & 1) * 4)) & 0x0fU;
                    const int q = (lo >= 8U) ? static_cast<int>(lo) - 16 : static_cast<int>(lo);
                    dst[c0 + j] = static_cast<double>(q) * scale;
                }
            } else if (w.qtype == QType::Q5_G64_FP16) {
                const auto* hg = high + gi * 8;
                for (std::int32_t j = 0; j < cn; ++j) {
                    const std::uint32_t lo = (cg[j >> 1] >> ((j & 1) * 4)) & 0x0fU;
                    const std::uint32_t hi = (hg[j >> 3] >> (j & 7)) & 0x01U;
                    const std::uint32_t v  = lo | (hi << 4);
                    const int q = (v >= 16U) ? static_cast<int>(v) - 32 : static_cast<int>(v);
                    dst[c0 + j] = static_cast<double>(q) * scale;
                }
            } else {
                const auto* hg = high + gi * 16;
                for (std::int32_t j = 0; j < cn; ++j) {
                    const std::uint32_t lo = (cg[j >> 1] >> ((j & 1) * 4)) & 0x0fU;
                    const std::uint32_t hi = (hg[j >> 2] >> ((j & 3) * 2)) & 0x03U;
                    const std::uint32_t v  = lo | (hi << 4);
                    const int q = (v >= 32U) ? static_cast<int>(v) - 64 : static_cast<int>(v);
                    dst[c0 + j] = static_cast<double>(q) * scale;
                }
            }
        }
        return;
    }
    case QType::FP8_E4M3FN_ROW_BF16: {
        const auto* codes =
            static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row) * k;
        const auto* scales = static_cast<const std::uint16_t*>(w.scales);
        const double s     = static_cast<double>(bf16_bits_to_float(scales[row]));
        for (std::int32_t col = 0; col < k; ++col) {
            dst[col] = static_cast<double>(fp8_e4m3fn_to_float(codes[col])) * s;
        }
        return;
    }
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: {
        const auto* codes =
            static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row) * k;
        const std::int32_t k_blks = div_up(k, 128);
        const std::int32_t r_blk  = row / 128;
        for (std::int32_t col = 0; col < k; ++col) {
            const std::int64_t si = static_cast<std::int64_t>(r_blk) * k_blks + (col / 128);
            const double s        = (w.qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32)
                                        ? static_cast<double>(static_cast<const float*>(w.scales)[si])
                                        : static_cast<double>(bf16_bits_to_float(
                                              static_cast<const std::uint16_t*>(w.scales)[si]));
            dst[col] = static_cast<double>(fp8_e4m3fn_to_float(codes[col])) * s;
        }
        return;
    }
    case QType::MXFP8: {
        const auto* codes =
            static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row) * k;
        const std::int32_t groups = k / 32;
        const auto* scales =
            static_cast<const std::uint8_t*>(w.scales) + static_cast<std::int64_t>(row) * groups;
        for (std::int32_t col = 0; col < k; ++col) {
            const double s = static_cast<double>(ue8m0_to_float(scales[col >> 5]));
            dst[col]       = static_cast<double>(fp8_e4m3fn_to_float(codes[col])) * s;
        }
        return;
    }
    case QType::NVFP4:
    case QType::NVFP4_MUL: {
        const auto* codes =
            static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row) * (k / 2);
        const auto* scales = static_cast<const std::uint8_t*>(w.scales);
        const double alpha = (w.qtype == QType::NVFP4_MUL)
                                 ? static_cast<double>(w.weight_scale)
                                 : (1.0 / static_cast<double>(w.weight_scale));
        const std::int32_t k64 = k / 64;
        for (std::int32_t col = 0; col < k; ++col) {
            const std::uint8_t byte   = codes[col >> 1];
            const std::uint8_t nibble = (col & 1) ? static_cast<std::uint8_t>(byte >> 4)
                                                  : static_cast<std::uint8_t>(byte & 0x0fU);
            const std::int32_t group = col >> 4;
            const std::int64_t s_off =
                (static_cast<std::int64_t>(row / 128) * k64 + (group / 4)) * 512 +
                (row % 32) * 16 + ((row % 128) / 32) * 4 + (group % 4);
            const double s = static_cast<double>(fp8_e4m3fn_to_float(scales[s_off]));
            dst[col]       = static_cast<double>(fp4_e2m1_to_float(nibble)) * s * alpha;
        }
        return;
    }
    case QType::FP4_E2M1_G256_FP32: {
        const auto* codes         = static_cast<const std::uint8_t*>(w.qdata);
        const auto* scales        = static_cast<const float*>(w.scales);
        const std::int32_t groups = k / 256;
        const auto* rcodes        = codes + static_cast<std::int64_t>(row) * (k / 2);
        const auto* rscales       = scales + static_cast<std::int64_t>(row) * groups;
        for (std::int32_t col = 0; col < k; ++col) {
            const std::uint8_t byte   = rcodes[col >> 1];
            const std::uint8_t nibble = (col & 1) ? static_cast<std::uint8_t>(byte >> 4)
                                                  : static_cast<std::uint8_t>(byte & 0x0fU);
            dst[col] = static_cast<double>(fp4_e2m1_to_float(nibble)) *
                       static_cast<double>(rscales[col >> 8]);
        }
        return;
    }
    case QType::INT8_ROW_FP32: {
        const auto* codes =
            static_cast<const std::int8_t*>(w.qdata) + static_cast<std::int64_t>(row) * k;
        const double s = static_cast<double>(static_cast<const float*>(w.scales)[row]);
        for (std::int32_t col = 0; col < k; ++col) {
            dst[col] = static_cast<double>(codes[col]) * s;
        }
        return;
    }
    case QType::INT4_ROW_FP32: {
        const auto* codes =
            static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row) * (k / 2);
        const double s = static_cast<double>(static_cast<const float*>(w.scales)[row]);
        for (std::int32_t col = 0; col < k; ++col) {
            const std::uint8_t byte = codes[col >> 1];
            const std::uint32_t nib = (col & 1) ? (byte >> 4) : (byte & 0x0fU);
            const int q             = (nib >= 8U) ? static_cast<int>(nib) - 16 : static_cast<int>(nib);
            dst[col]                = static_cast<double>(q) * s;
        }
        return;
    }
    default: throw std::invalid_argument("decode_weight_row_f64: unsupported QType");
    }
}

void reference_linear_f64(const HostWeightView& w, const std::uint16_t* x_bf16,
                          std::int32_t tokens, const std::uint16_t* bias_bf16,
                          const std::uint16_t* residual_bf16,
                          std::span<const std::int32_t> rows_to_eval,
                          std::vector<double>& out_f64) {
    const std::size_t out_rows =
        rows_to_eval.empty() ? static_cast<std::size_t>(w.n) : rows_to_eval.size();
    out_f64.assign(out_rows * static_cast<std::size_t>(tokens), 0.0);

    std::vector<double> x_f64(static_cast<std::size_t>(w.k) * static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < w.k; ++c) {
            x_f64[static_cast<std::size_t>(t) * w.k + c] = static_cast<double>(
                bf16_bits_to_float(x_bf16[static_cast<std::size_t>(t) * w.k + c]));
        }
    }

    const std::size_t work =
        out_rows * static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.k);
    parallel_for_range(out_rows, work, [&](std::size_t begin, std::size_t end) {
        std::vector<double> w_row(static_cast<std::size_t>(w.k));
        for (std::size_t idx = begin; idx < end; ++idx) {
            const std::int32_t row =
                rows_to_eval.empty() ? static_cast<std::int32_t>(idx) : rows_to_eval[idx];
            decode_weight_row_f64(w, row, w_row.data());
            const double b =
                bias_bf16 ? static_cast<double>(bf16_bits_to_float(bias_bf16[row])) : 0.0;
            for (std::int32_t t = 0; t < tokens; ++t) {
                const double* xt = x_f64.data() + static_cast<std::size_t>(t) * w.k;
                double acc       = 0.0;
                for (std::int32_t c = 0; c < w.k; ++c) { acc += w_row[c] * xt[c]; }
                acc += b;
                if (residual_bf16) {
                    acc += static_cast<double>(bf16_bits_to_float(
                        residual_bf16[static_cast<std::size_t>(t) * w.n + row]));
                }
                out_f64[static_cast<std::size_t>(t) * out_rows + idx] = acc;
            }
        }
    });
}

void reference_linear_swiglu_f64(const HostWeightView& w, const std::uint16_t* x_bf16,
                                 std::int32_t tokens, const std::uint16_t* bias_bf16,
                                 float clamp_limit, std::span<const std::int32_t> rows_to_eval,
                                 std::vector<double>& out_f64) {
    if ((w.n & 1) != 0) {
        throw std::invalid_argument("reference_linear_swiglu_f64: w.n must be even");
    }
    const std::int32_t half_n = w.n / 2;
    const std::size_t out_rows =
        rows_to_eval.empty() ? static_cast<std::size_t>(half_n) : rows_to_eval.size();
    out_f64.assign(out_rows * static_cast<std::size_t>(tokens), 0.0);

    std::vector<double> x_f64(static_cast<std::size_t>(w.k) * static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < w.k; ++c) {
            x_f64[static_cast<std::size_t>(t) * w.k + c] = static_cast<double>(
                bf16_bits_to_float(x_bf16[static_cast<std::size_t>(t) * w.k + c]));
        }
    }

    const double lim = static_cast<double>(clamp_limit);
    const std::size_t work =
        out_rows * static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.k) * 2U;
    parallel_for_range(out_rows, work, [&](std::size_t begin, std::size_t end) {
        std::vector<double> g_row(static_cast<std::size_t>(w.k));
        std::vector<double> u_row(static_cast<std::size_t>(w.k));
        for (std::size_t idx = begin; idx < end; ++idx) {
            const std::int32_t row =
                rows_to_eval.empty() ? static_cast<std::int32_t>(idx) : rows_to_eval[idx];
            decode_weight_row_f64(w, row, g_row.data());
            decode_weight_row_f64(w, row + half_n, u_row.data());
            const double bg =
                bias_bf16 ? static_cast<double>(bf16_bits_to_float(bias_bf16[row])) : 0.0;
            const double bu =
                bias_bf16 ? static_cast<double>(bf16_bits_to_float(bias_bf16[row + half_n])) : 0.0;
            for (std::int32_t t = 0; t < tokens; ++t) {
                const double* xt = x_f64.data() + static_cast<std::size_t>(t) * w.k;
                double g = 0.0, u = 0.0;
                for (std::int32_t c = 0; c < w.k; ++c) {
                    g += g_row[c] * xt[c];
                    u += u_row[c] * xt[c];
                }
                g += bg;
                u += bu;
                if (lim > 0.0) {
                    g = std::min(g, lim);
                    u = std::clamp(u, -lim, lim);
                }
                const double silu = g >= 0.0 ? g / (1.0 + std::exp(-g))
                                             : (g * std::exp(g)) / (1.0 + std::exp(g));
                out_f64[static_cast<std::size_t>(t) * out_rows + idx] = silu * u;
            }
        }
    });
}

void reference_linear_candidates_f64(const HostWeightView& w, const std::uint16_t* x_bf16,
                                     std::int32_t tokens, const std::uint16_t* bias_bf16,
                                     const CandidateSpec& spec,
                                     const std::int32_t* host_row_to_global_ids,
                                     std::vector<std::int64_t>& out_keys) {
    std::vector<double> scores_f64;
    reference_linear_f64(w, x_bf16, tokens, bias_bf16, nullptr, {}, scores_f64);

    const std::int32_t out_rows = (spec.kind == CandidateKind::Top1)          ? 1
                                  : (spec.kind == CandidateKind::Top1WithLse) ? 2
                                                                              : spec.k;
    out_keys.assign(static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(tokens), 0);

    const std::int32_t domain =
        spec.token_domain == 0 ? (spec.token_begin + w.n) : spec.token_domain;

    std::vector<std::uint64_t> row_keys;
    row_keys.reserve(static_cast<std::size_t>(w.n));

    for (std::int32_t t = 0; t < tokens; ++t) {
        row_keys.clear();
        double max_score = -std::numeric_limits<double>::infinity();
        for (std::int32_t r = 0; r < w.n; ++r) {
            const std::int32_t gid =
                host_row_to_global_ids ? host_row_to_global_ids[r] : (spec.token_begin + r);
            if (!host_row_to_global_ids && gid >= domain) { continue; }
            if (gid == INT_MAX) { continue; }
            const double sd = scores_f64[static_cast<std::size_t>(t) * w.n + r];
            const float sf  = static_cast<float>(sd);
            if (sd > max_score) { max_score = sd; }
            row_keys.push_back(pack_candidate_order_key(sf, gid));
        }

        const std::size_t take = std::min<std::size_t>(
            static_cast<std::size_t>(spec.kind == CandidateKind::TopK ? spec.k : 1),
            row_keys.size());
        std::partial_sort(row_keys.begin(), row_keys.begin() + static_cast<std::ptrdiff_t>(take),
                          row_keys.end(), std::greater<std::uint64_t>{});

        auto* dst = out_keys.data() + static_cast<std::size_t>(t) * out_rows;
        if (spec.kind == CandidateKind::Top1) {
            dst[0] = take > 0 ? static_cast<std::int64_t>(row_keys[0]) : 0;
        } else if (spec.kind == CandidateKind::Top1WithLse) {
            dst[0] = take > 0 ? static_cast<std::int64_t>(row_keys[0]) : 0;
            double sum_exp = 0.0;
            if (std::isfinite(max_score)) {
                for (std::int32_t r = 0; r < w.n; ++r) {
                    const std::int32_t gid =
                        host_row_to_global_ids ? host_row_to_global_ids[r] : (spec.token_begin + r);
                    if (!host_row_to_global_ids && gid >= domain) { continue; }
                    if (gid == INT_MAX) { continue; }
                    const double sd = scores_f64[static_cast<std::size_t>(t) * w.n + r];
                    if (!std::isnan(sd)) { sum_exp += std::exp(sd - max_score); }
                }
            }
            const double lse = std::isfinite(max_score) ? (max_score + std::log(sum_exp))
                                                        : max_score;
            dst[1] = std::bit_cast<std::int64_t>(lse);
        } else {
            for (std::size_t i = 0; i < static_cast<std::size_t>(spec.k); ++i) {
                dst[i] = i < take ? static_cast<std::int64_t>(row_keys[i]) : 0;
            }
        }
    }
}

void reference_grouped_linear_f64(const HostWeightView& w_group0, std::int32_t groups,
                                  const std::uint16_t* x_bf16, std::int32_t tokens,
                                  std::vector<double>& out_f64) {
    if (groups <= 0 || w_group0.n <= 0 || w_group0.k <= 0 || tokens < 0) {
        throw std::invalid_argument("reference_grouped_linear_f64: invalid dimensions");
    }
    const std::int32_t n_g = w_group0.n;
    const std::int32_t k_g = w_group0.k;
    out_f64.assign(static_cast<std::size_t>(n_g) * static_cast<std::size_t>(groups) *
                       static_cast<std::size_t>(tokens),
                   0.0);
    if (tokens == 0) { return; }

    std::size_t code_group_bytes  = 0;
    std::size_t scale_group_bytes = 0;
    if (w_group0.qtype == QType::BF16 && w_group0.layout == QuantLayout::Contiguous) {
        code_group_bytes = static_cast<std::size_t>(n_g) * static_cast<std::size_t>(k_g) * 2ULL;
    } else if (w_group0.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
               w_group0.layout == QuantLayout::RowScale) {
        code_group_bytes  = static_cast<std::size_t>(n_g) * static_cast<std::size_t>(k_g);
        scale_group_bytes = static_cast<std::size_t>(n_g) * 2ULL;
    } else if (w_group0.qtype == QType::MXFP8 && w_group0.layout == QuantLayout::RowGroupScale &&
               (k_g % 32) == 0) {
        code_group_bytes  = static_cast<std::size_t>(n_g) * static_cast<std::size_t>(k_g);
        scale_group_bytes = static_cast<std::size_t>(n_g) * static_cast<std::size_t>(k_g / 32);
    } else {
        throw std::invalid_argument("reference_grouped_linear_f64: unsupported QType/layout");
    }

    const std::size_t total_rows = static_cast<std::size_t>(groups) * static_cast<std::size_t>(n_g);
    const std::size_t work =
        total_rows * static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k_g);
    parallel_for_range(total_rows, work, [&](std::size_t begin, std::size_t end) {
        std::vector<double> w_row(static_cast<std::size_t>(k_g));
        for (std::size_t gr = begin; gr < end; ++gr) {
            const std::int32_t g   = static_cast<std::int32_t>(gr / static_cast<std::size_t>(n_g));
            const std::int32_t row = static_cast<std::int32_t>(gr % static_cast<std::size_t>(n_g));
            HostWeightView wg      = w_group0;
            wg.qdata               = static_cast<const std::uint8_t*>(w_group0.qdata) +
                       static_cast<std::size_t>(g) * code_group_bytes;
            if (w_group0.scales != nullptr && scale_group_bytes > 0) {
                wg.scales = static_cast<const std::uint8_t*>(w_group0.scales) +
                            static_cast<std::size_t>(g) * scale_group_bytes;
            }
            decode_weight_row_f64(wg, row, w_row.data());
            for (std::int32_t t = 0; t < tokens; ++t) {
                const std::size_t col =
                    static_cast<std::size_t>(t) * static_cast<std::size_t>(groups) +
                    static_cast<std::size_t>(g);
                const std::uint16_t* xt = x_bf16 + col * static_cast<std::size_t>(k_g);
                double acc              = 0.0;
                for (std::int32_t c = 0; c < k_g; ++c) {
                    acc += w_row[static_cast<std::size_t>(c)] *
                           static_cast<double>(bf16_bits_to_float(xt[c]));
                }
                out_f64[col * static_cast<std::size_t>(n_g) + static_cast<std::size_t>(row)] = acc;
            }
        }
    });
}

} // namespace ninfer::ops::common
