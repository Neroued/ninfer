#include "common/testing/residual/reference.h"

#include "ninfer/core/weight_view.h"
#include "common/residual/operands.h"
#include "common/testing/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops::common {
namespace {

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
double silu_f64(double x) noexcept { return x * sigmoid_f64(x); }

} // namespace

void reference_hc_expand_norm_f64(std::span<const std::uint16_t> embedding_bf16,
                                  std::span<const std::uint16_t> norm_weight_bf16, std::int32_t H,
                                  std::int32_t M, float epsilon,
                                  std::vector<std::uint16_t>& residual_bf16_out,
                                  std::vector<double>& normalized_f64_out) {
    const std::size_t total = static_cast<std::size_t>(H) * kHcStreams * static_cast<std::size_t>(M);
    residual_bf16_out.resize(total);
    normalized_f64_out.resize(total);
    for (std::int32_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (std::int32_t d = 0; d < H; ++d) {
            const double v = static_cast<double>(bf16_bits_to_float(embedding_bf16[static_cast<std::size_t>(m) * H + d]));
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(epsilon));
        for (std::int32_t s = 0; s < kHcStreams; ++s) {
            for (std::int32_t d = 0; d < H; ++d) {
                const std::uint16_t word = embedding_bf16[static_cast<std::size_t>(m) * H + d];
                const std::size_t idx =
                    (static_cast<std::size_t>(m) * kHcStreams + static_cast<std::size_t>(s)) * H + d;
                residual_bf16_out[idx] = word;
                const double w =
                    static_cast<double>(bf16_bits_to_float(norm_weight_bf16[static_cast<std::size_t>(s) * H + d]));
                normalized_f64_out[idx] =
                    static_cast<double>(bf16_bits_to_float(word)) * (1.0 + w) * inv;
            }
        }
    }
}

void reference_hc_grouped_rmsnorm_f64(std::span<const std::uint16_t> residual_bf16,
                                      std::span<const std::uint16_t> norm_weight_bf16,
                                      std::int32_t H, std::int32_t M, float epsilon,
                                      std::vector<double>& normalized_f64_out) {
    const std::size_t total = static_cast<std::size_t>(H) * kHcStreams * static_cast<std::size_t>(M);
    normalized_f64_out.resize(total);
    for (std::int32_t m = 0; m < M; ++m) {
        for (std::int32_t s = 0; s < kHcStreams; ++s) {
            const std::size_t base =
                (static_cast<std::size_t>(m) * kHcStreams + static_cast<std::size_t>(s)) * H;
            double ss = 0.0;
            for (std::int32_t d = 0; d < H; ++d) {
                const double v = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d]));
                ss += v * v;
            }
            const double inv =
                1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(epsilon));
            for (std::int32_t d = 0; d < H; ++d) {
                const double v = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d]));
                const double w =
                    static_cast<double>(bf16_bits_to_float(norm_weight_bf16[static_cast<std::size_t>(s) * H + d]));
                normalized_f64_out[base + d] = v * (1.0 + w) * inv;
            }
        }
    }
}

void reference_hc_combine_f64(std::span<const std::uint16_t> residual_bf16,
                              std::span<const std::uint16_t> block_output_bf16,
                              std::span<const float> injection_f32, std::int32_t H, std::int32_t M,
                              std::vector<std::uint16_t>& updated_residual_bf16_out) {
    const std::size_t total = static_cast<std::size_t>(H) * kHcStreams * static_cast<std::size_t>(M);
    updated_residual_bf16_out.resize(total);
    for (std::int32_t m = 0; m < M; ++m) {
        for (std::int32_t s = 0; s < kHcStreams; ++s) {
            const double alpha = injection_f32.empty()
                                     ? 1.0
                                     : static_cast<double>(injection_f32[static_cast<std::size_t>(m) * kHcStreams + s]);
            const std::size_t base =
                (static_cast<std::size_t>(m) * kHcStreams + static_cast<std::size_t>(s)) * H;
            for (std::int32_t d = 0; d < H; ++d) {
                const double r = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d]));
                const double b = static_cast<double>(
                    bf16_bits_to_float(block_output_bf16[static_cast<std::size_t>(m) * H + d]));
                updated_residual_bf16_out[base + d] =
                    float_to_bf16_bits_rn(static_cast<float>(r + alpha * b));
            }
        }
    }
}

void reference_hc_stream_mean_f64(std::span<const std::uint16_t> residual_bf16, std::int32_t H,
                                  std::int32_t M, std::vector<double>& out_f64) {
    out_f64.resize(static_cast<std::size_t>(H) * static_cast<std::size_t>(M));
    for (std::int32_t m = 0; m < M; ++m) {
        for (std::int32_t d = 0; d < H; ++d) {
            double acc = 0.0;
            for (std::int32_t s = 0; s < kHcStreams; ++s) {
                acc += static_cast<double>(bf16_bits_to_float(
                    residual_bf16[(static_cast<std::size_t>(m) * kHcStreams + s) * H + d]));
            }
            out_f64[static_cast<std::size_t>(m) * H + d] = acc * 0.25;
        }
    }
}

void reference_hc_mix_f64(std::span<const std::uint16_t> normalized_bf16, const HostWeightView& w_down,
                          const HostWeightView& w_up,
                          std::int32_t H, std::int32_t M, std::vector<double>& x_out_f64) {
    const std::int32_t D = H * kHcStreams;
    const std::int32_t R = w_down.n;

    // 1. u = SiLU(0.25 * W_down @ z)
    std::vector<std::int32_t> down_rows(static_cast<std::size_t>(R));
    for (std::int32_t r = 0; r < R; ++r) { down_rows[static_cast<std::size_t>(r)] = r; }
    std::vector<double> down_f64;
    reference_linear_f64(w_down, normalized_bf16.data(), M, nullptr, nullptr, down_rows, down_f64);
    std::vector<double> u_f64(static_cast<std::size_t>(R) * static_cast<std::size_t>(M));
    for (std::size_t i = 0; i < u_f64.size(); ++i) { u_f64[i] = silu_f64(0.25 * down_f64[i]); }

    // 2. up = W_up @ u  (exact FP64 contraction without intermediate BF16 rounding of u)
    x_out_f64.assign(static_cast<std::size_t>(H) * static_cast<std::size_t>(M), 0.0);
    const std::size_t up_work = static_cast<std::size_t>(kHcStreams) * static_cast<std::size_t>(H) *
                                static_cast<std::size_t>(M) * static_cast<std::size_t>(R);
    parallel_for_range(static_cast<std::size_t>(H), up_work, [&](std::size_t d_begin, std::size_t d_end) {
        std::vector<double> up_row(static_cast<std::size_t>(R));
        for (std::size_t du = d_begin; du < d_end; ++du) {
            const auto d = static_cast<std::int32_t>(du);
            for (std::int32_t s = 0; s < kHcStreams; ++s) {
                decode_weight_row_f64(w_up, s * H + d, up_row.data());
                for (std::int32_t m = 0; m < M; ++m) {
                    const double* um = u_f64.data() + static_cast<std::size_t>(m) * R;
                    double dot       = 0.0;
                    for (std::int32_t r = 0; r < R; ++r) {
                        dot += up_row[static_cast<std::size_t>(r)] * um[r];
                    }
                    const double g = sigmoid_f64(dot);
                    const double z = static_cast<double>(bf16_bits_to_float(
                        normalized_bf16[static_cast<std::size_t>(m) * D + s * H + d]));
                    x_out_f64[static_cast<std::size_t>(m) * H + d] += 0.25 * z * g;
                }
            }
        }
    });
}

void reference_hc_mix_f64(std::span<const std::uint16_t> normalized_bf16, const HostWeightView& w_down,
                          const HostWeightView& w_up, const HostWeightView& w_inject,
                          std::int32_t H, std::int32_t M, std::vector<double>& x_out_f64,
                          std::vector<double>& injection_out_f64) {
    reference_hc_mix_f64(normalized_bf16, w_down, w_up, H, M, x_out_f64);
    // 3. injection = 2.0 * sigmoid(0.25 * W_inject @ z)
    std::vector<std::int32_t> inj_rows{0, 1, 2, 3};
    std::vector<double> inj_raw;
    reference_linear_f64(w_inject, normalized_bf16.data(), M, nullptr, nullptr, inj_rows, inj_raw);
    injection_out_f64.resize(static_cast<std::size_t>(kHcStreams) * static_cast<std::size_t>(M));
    for (std::size_t i = 0; i < injection_out_f64.size(); ++i) {
        injection_out_f64[i] = 2.0 * sigmoid_f64(0.25 * inj_raw[i]);
    }
}

static std::vector<std::uint16_t> combine_normalized(std::span<const std::uint16_t> residual_bf16,
                                  std::span<const std::uint16_t> block_output_bf16,
                                  std::span<const float> injection_f32,
                                  std::span<const std::uint16_t> next_norm_weight_bf16,
                                  float epsilon,
                                  std::int32_t H, std::int32_t M,
                                  std::vector<std::uint16_t>& updated_residual_bf16_out) {
    reference_hc_combine_f64(residual_bf16, block_output_bf16, injection_f32, H, M,
                             updated_residual_bf16_out);
    std::vector<double> norm_f64;
    reference_hc_grouped_rmsnorm_f64(updated_residual_bf16_out, next_norm_weight_bf16, H, M,
                                     epsilon, norm_f64);
    std::vector<std::uint16_t> norm_bf16(norm_f64.size());
    for (std::size_t i = 0; i < norm_f64.size(); ++i) {
        norm_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(norm_f64[i]));
    }
    return norm_bf16;
}

void reference_hc_combine_mix_f64(std::span<const std::uint16_t> residual_bf16,
                                  std::span<const std::uint16_t> block_output_bf16,
                                  std::span<const float> injection_f32,
                                  std::span<const std::uint16_t> next_norm_weight_bf16,
                                  float epsilon, const HostWeightView& w_down,
                                  const HostWeightView& w_up,
                                  std::int32_t H, std::int32_t M,
                                  std::vector<std::uint16_t>& updated_residual_bf16_out,
                                  std::vector<double>& x_out_f64) {
    const auto norm_bf16 = combine_normalized(residual_bf16, block_output_bf16, injection_f32,
                                               next_norm_weight_bf16, epsilon, H, M,
                                               updated_residual_bf16_out);
    reference_hc_mix_f64(norm_bf16, w_down, w_up, H, M, x_out_f64);
}

void reference_hc_combine_mix_f64(std::span<const std::uint16_t> residual_bf16,
                                  std::span<const std::uint16_t> block_output_bf16,
                                  std::span<const float> injection_f32,
                                  std::span<const std::uint16_t> next_norm_weight_bf16,
                                  float epsilon, const HostWeightView& w_down,
                                  const HostWeightView& w_up, const HostWeightView& w_inject,
                                  std::int32_t H, std::int32_t M,
                                  std::vector<std::uint16_t>& updated_residual_bf16_out,
                                  std::vector<double>& x_out_f64,
                                  std::vector<double>& next_injection_out_f64) {
    const auto norm_bf16 = combine_normalized(residual_bf16, block_output_bf16, injection_f32,
                                               next_norm_weight_bf16, epsilon, H, M,
                                               updated_residual_bf16_out);
    reference_hc_mix_f64(norm_bf16, w_down, w_up, w_inject, H, M, x_out_f64,
                         next_injection_out_f64);
}

void reference_ngram_embedding_lookup(std::span<const std::int32_t> token_ids,
                                      std::span<const std::int32_t> valid_columns,
                                      std::span<const std::int32_t> before_tails, std::int32_t T,
                                      std::int32_t B, const NgramHashParameters& hash,
                                      std::int32_t eos, std::span<const HostPleShard> shards,
                                      std::vector<std::uint16_t>& embedding_bf16_out) {
    const std::int32_t W = static_cast<std::int32_t>(shards[0].width);
    const std::int32_t H = W * kPleNgramHeads;
    embedding_bf16_out.assign(
        static_cast<std::size_t>(H) * static_cast<std::size_t>(T) * static_cast<std::size_t>(B), 0);

    std::vector<WeightGeometry> geoms;
    geoms.reserve(shards.size());
    for (const auto& sh : shards) {
        const std::uint64_t shape[2]{sh.rows, sh.width};
        geoms.push_back(weight_geometry(sh.format, sh.layout, shape));
    }

    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t n = valid_columns[static_cast<std::size_t>(b)];
        for (std::int32_t t = 0; t < n; ++t) {
            const std::int32_t x = token_ids[static_cast<std::size_t>(b) * T + t];
            const std::int32_t p = (t >= 1) ? token_ids[static_cast<std::size_t>(b) * T + (t - 1)]
                                            : before_tails[static_cast<std::size_t>(b) * 2 + 1];
            const std::int32_t o = (t >= 2) ? token_ids[static_cast<std::size_t>(b) * T + (t - 2)]
                                   : (t == 1) ? before_tails[static_cast<std::size_t>(b) * 2 + 1]
                                              : before_tails[static_cast<std::size_t>(b) * 2 + 0];
            for (std::int32_t h = 0; h < kPleNgramHeads; ++h) {
                const std::uint32_t row = ngram_hash_row(x, p, o, h, hash, eos);
                std::uint16_t* dst = embedding_bf16_out.data() +
                                     (static_cast<std::size_t>(b) * T + t) * H + h * W;
                for (std::size_t si = 0; si < shards.size(); ++si) {
                    const auto& sh = shards[si];
                    if (row < sh.row_begin || row >= sh.row_begin + sh.rows) { continue; }
                    const std::uint32_t lrow = row - sh.row_begin;
                    const auto& g            = geoms[si];
                    if (sh.format == QType::NF4_G16_E4M3FN) {
                        const auto off = weight_paged_row_offset(g, lrow);
                        decode_nf4_row(
                            std::span<const std::byte>(
                                reinterpret_cast<const std::byte*>(sh.data.data() + off),
                                g.row_bytes),
                            *sh.nf4_lut, std::span<std::uint16_t>(dst, static_cast<std::size_t>(W)));
                    } else if (sh.format == QType::Q8_G32_FP16 &&
                               sh.layout == QuantLayout::RowPagedG32_4K) {
                        const auto off = weight_paged_row_offset(g, lrow);
                        const auto* codes =
                            reinterpret_cast<const std::int8_t*>(sh.data.data() + off);
                        const auto* scales = reinterpret_cast<const std::uint16_t*>(
                            sh.data.data() + off + g.code_bytes_per_row);
                        for (std::int32_t d = 0; d < W; ++d) {
                            const float sc = fp16_bits_to_float(scales[d / 32]);
                            dst[d] = float_to_bf16_bits_rn(static_cast<float>(codes[d]) * sc);
                        }
                    } else if (sh.format == QType::Q8_G32_FP16 &&
                               sh.layout == QuantLayout::RowSplit) {
                        const auto* codes = reinterpret_cast<const std::int8_t*>(
                            sh.data.data() + static_cast<std::size_t>(lrow) * g.code_bytes_per_row);
                        const auto* scales = reinterpret_cast<const std::uint16_t*>(
                            sh.data.data() + g.scale_offset +
                            static_cast<std::size_t>(lrow) * g.scale_row_bytes);
                        for (std::int32_t d = 0; d < W; ++d) {
                            const float sc = fp16_bits_to_float(scales[d / 32]);
                            dst[d] = float_to_bf16_bits_rn(static_cast<float>(codes[d]) * sc);
                        }
                    } else if (sh.format == QType::BF16 && sh.layout == QuantLayout::Contiguous) {
                        const auto* src = reinterpret_cast<const std::uint16_t*>(
                            sh.data.data() + static_cast<std::size_t>(lrow) * W * 2U);
                        std::memcpy(dst, src, static_cast<std::size_t>(W) * 2U);
                    }
                    break;
                }
            }
        }
    }
}

void reference_ple_gate_conv_add_f64(std::span<const std::uint16_t> proj_key_bf16,
                                     std::span<const std::uint16_t> proj_val_bf16,
                                     std::span<const std::uint16_t> residual_bf16,
                                     std::span<const std::uint16_t> norm_key_bf16,
                                     std::span<const std::uint16_t> norm_query_bf16,
                                     std::span<const std::uint16_t> norm_conv_bf16,
                                     std::span<const std::uint16_t> kernel_bf16,
                                     std::span<const std::uint16_t> before_history_bf16,
                                     std::span<const std::int32_t> valid_columns, std::int32_t H,
                                     std::int32_t T, std::int32_t B, float epsilon,
                                     std::span<const std::uint16_t> next_hc_norm_weight,
                                     float next_hc_epsilon,
                                     std::vector<std::uint16_t>& gated_bf16_out,
                                     std::vector<std::uint16_t>& conv_input_bf16_out,
                                     std::vector<std::uint16_t>& updated_residual_bf16_out,
                                     std::vector<double>* normalized_f64_out,
                                     std::vector<std::uint16_t>* after_history_bf16_out) {
    const std::int32_t D = H * kPleStreams;
    const std::size_t total =
        static_cast<std::size_t>(D) * static_cast<std::size_t>(T) * static_cast<std::size_t>(B);
    gated_bf16_out.assign(total, 0);
    conv_input_bf16_out.assign(total, 0);
    updated_residual_bf16_out.assign(total, 0);
    if (normalized_f64_out != nullptr) { normalized_f64_out->assign(total, 0.0); }

    std::vector<double> k_norm(static_cast<std::size_t>(H));
    std::vector<double> q_norm(static_cast<std::size_t>(H));

    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t n = valid_columns[static_cast<std::size_t>(b)];
        for (std::int32_t t = 0; t < n; ++t) {
            const std::size_t tb = static_cast<std::size_t>(b) * T + t;
            for (std::int32_t s = 0; s < kPleStreams; ++s) {
                const std::size_t base = tb * D + static_cast<std::size_t>(s) * H;
                double ssk = 0.0, ssq = 0.0;
                for (std::int32_t d = 0; d < H; ++d) {
                    const double kv = static_cast<double>(bf16_bits_to_float(proj_key_bf16[base + d]));
                    const double qv = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d]));
                    ssk += kv * kv;
                    ssq += qv * qv;
                }
                const double inv_k = 1.0 / std::sqrt(ssk / H + static_cast<double>(epsilon));
                const double inv_q = 1.0 / std::sqrt(ssq / H + static_cast<double>(epsilon));
                double dot         = 0.0;
                for (std::int32_t d = 0; d < H; ++d) {
                    const double wk = static_cast<double>(
                        bf16_bits_to_float(norm_key_bf16[static_cast<std::size_t>(s) * H + d]));
                    const double wq = static_cast<double>(
                        bf16_bits_to_float(norm_query_bf16[static_cast<std::size_t>(s) * H + d]));
                    k_norm[d] = static_cast<double>(bf16_bits_to_float(proj_key_bf16[base + d])) *
                                (1.0 + wk) * inv_k;
                    q_norm[d] = static_cast<double>(bf16_bits_to_float(residual_bf16[base + d])) *
                                (1.0 + wq) * inv_q;
                    dot += k_norm[d] * q_norm[d];
                }
                const double a_s = dot / std::sqrt(static_cast<double>(H));
                const double sgn = (a_s > 0.0) ? 1.0 : ((a_s < 0.0) ? -1.0 : 0.0);
                const double v_s = sgn * std::sqrt(std::max(std::abs(a_s), 1e-6));
                const double g_s = sigmoid_f64(v_s);
                double ssu       = 0.0;
                for (std::int32_t d = 0; d < H; ++d) {
                    const double val = static_cast<double>(bf16_bits_to_float(proj_val_bf16[tb * H + d]));
                    const std::uint16_t u_w = float_to_bf16_bits_rn(static_cast<float>(g_s * val));
                    gated_bf16_out[base + d] = u_w;
                    const double uf          = static_cast<double>(bf16_bits_to_float(u_w));
                    ssu += uf * uf;
                }
                const double inv_u = 1.0 / std::sqrt(ssu / H + static_cast<double>(epsilon));
                for (std::int32_t d = 0; d < H; ++d) {
                    const double uf = static_cast<double>(bf16_bits_to_float(gated_bf16_out[base + d]));
                    const double wc = static_cast<double>(
                        bf16_bits_to_float(norm_conv_bf16[static_cast<std::size_t>(s) * H + d]));
                    conv_input_bf16_out[base + d] =
                        float_to_bf16_bits_rn(static_cast<float>(uf * (1.0 + wc) * inv_u));
                }
            }
        }

        // Dilated causal conv (dilation=3, 4 taps: t-9, t-6, t-3, t) + SiLU + residual add
        for (std::int32_t t = 0; t < n; ++t) {
            const std::size_t tb = static_cast<std::size_t>(b) * T + t;
            for (std::int32_t c = 0; c < D; ++c) {
                double acc = 0.0;
                for (std::int32_t j = 0; j < kPleConvTaps; ++j) {
                    const std::int32_t k = t - 9 + 3 * j;
                    const std::uint16_t nw =
                        (k < 0)
                            ? before_history_bf16[(static_cast<std::size_t>(b) * kPleConvHistory +
                                                   static_cast<std::size_t>(9 + k)) * D + c]
                            : conv_input_bf16_out[(static_cast<std::size_t>(b) * T + k) * D + c];
                    const double w = static_cast<double>(
                        bf16_bits_to_float(kernel_bf16[static_cast<std::size_t>(j) * D + c]));
                    acc += w * static_cast<double>(bf16_bits_to_float(nw));
                }
                const double res = static_cast<double>(bf16_bits_to_float(residual_bf16[tb * D + c]));
                const double gv  = static_cast<double>(bf16_bits_to_float(gated_bf16_out[tb * D + c]));
                updated_residual_bf16_out[tb * D + c] =
                    float_to_bf16_bits_rn(static_cast<float>(res + gv + silu_f64(acc)));
            }
            if (normalized_f64_out != nullptr && !next_hc_norm_weight.empty()) {
                for (std::int32_t s = 0; s < kPleStreams; ++s) {
                    const std::size_t base = tb * D + static_cast<std::size_t>(s) * H;
                    double ss              = 0.0;
                    for (std::int32_t d = 0; d < H; ++d) {
                        const double y = static_cast<double>(
                            bf16_bits_to_float(updated_residual_bf16_out[base + d]));
                        ss += y * y;
                    }
                    const double inv =
                        1.0 / std::sqrt(ss / H + static_cast<double>(next_hc_epsilon));
                    for (std::int32_t d = 0; d < H; ++d) {
                        const double y = static_cast<double>(
                            bf16_bits_to_float(updated_residual_bf16_out[base + d]));
                        const double w = static_cast<double>(bf16_bits_to_float(
                            next_hc_norm_weight[static_cast<std::size_t>(s) * H + d]));
                        (*normalized_f64_out)[base + d] = y * (1.0 + w) * inv;
                    }
                }
            }
        }
    }

    if (after_history_bf16_out != nullptr) {
        reference_ple_state_extract(before_history_bf16, conv_input_bf16_out, valid_columns, {}, D,
                                    T, B, *after_history_bf16_out);
    }
}

void reference_ple_state_extract(std::span<const std::uint16_t> before_history_bf16,
                                 std::span<const std::uint16_t> record_values_bf16,
                                 std::span<const std::int32_t> accepted_columns,
                                 std::span<const std::int32_t> live_rows, std::int32_t D,
                                 std::int32_t R, std::int32_t B,
                                 std::vector<std::uint16_t>& after_history_bf16_out) {
    after_history_bf16_out.resize(static_cast<std::size_t>(D) * kPleConvHistory *
                                  static_cast<std::size_t>(B));
    for (std::int32_t b = 0; b < B; ++b) {
        if (!live_rows.empty() && live_rows[static_cast<std::size_t>(b)] == 0) { continue; }
        const std::int32_t a = accepted_columns[static_cast<std::size_t>(b)];
        for (std::int32_t j = 0; j < kPleConvHistory; ++j) {
            const std::int32_t k = a - kPleConvHistory + j;
            const std::uint16_t* src =
                (k < 0)
                    ? (before_history_bf16.data() +
                       (static_cast<std::size_t>(b) * kPleConvHistory +
                        static_cast<std::size_t>(kPleConvHistory + k)) * D)
                    : (record_values_bf16.data() + (static_cast<std::size_t>(b) * R + k) * D);
            std::uint16_t* dst =
                after_history_bf16_out.data() +
                (static_cast<std::size_t>(b) * kPleConvHistory + static_cast<std::size_t>(j)) * D;
            std::memcpy(dst, src, static_cast<std::size_t>(D) * 2U);
        }
    }
}

void reference_dynamic_grouped_conv_f64(std::span<const std::uint16_t> x_bf16,
                                        std::span<const std::uint16_t> base_kernel_bf16,
                                        bool base_two_sides,
                                        std::span<const std::uint16_t> delta_bf16,
                                        std::int32_t delta_stride, std::int32_t delta_side_off,
                                        std::span<const std::uint16_t> residual_bf16,
                                        std::span<const std::int32_t> valid_columns,
                                        std::int32_t H, std::int32_t W, std::int32_t B,
                                        std::int32_t group_size, std::int32_t side,
                                        std::vector<double>& out_f64) {
    const std::int32_t G = H / group_size;
    out_f64.assign(
        static_cast<std::size_t>(H) * static_cast<std::size_t>(W) * static_cast<std::size_t>(B),
        0.0);
    const std::size_t base_side_off =
        base_two_sides ? static_cast<std::size_t>(side) * 2 * H : 0U;
    for (std::int32_t b = 0; b < B; ++b) {
        const std::int32_t valid =
            valid_columns.empty() ? W : valid_columns[static_cast<std::size_t>(b)];
        for (std::int32_t i = 0; i < valid; ++i) {
            const std::size_t col = static_cast<std::size_t>(b) * W + i;
            for (std::int32_t h = 0; h < H; ++h) {
                const std::int32_t g = h / group_size;
                const double b0 = static_cast<double>(
                    bf16_bits_to_float(base_kernel_bf16[base_side_off + h]));
                const double b1 = static_cast<double>(
                    bf16_bits_to_float(base_kernel_bf16[base_side_off + H + h]));
                const double d0 = static_cast<double>(bf16_bits_to_float(
                    delta_bf16[col * delta_stride + delta_side_off + g]));
                const double d1 = static_cast<double>(bf16_bits_to_float(
                    delta_bf16[col * delta_stride + delta_side_off + G + g]));
                const double x0 = static_cast<double>(bf16_bits_to_float(x_bf16[col * H + h]));
                double y        = (b0 + d0) * x0;
                if (i > 0) {
                    const double xm1 =
                        static_cast<double>(bf16_bits_to_float(x_bf16[(col - 1) * H + h]));
                    y += (b1 + d1) * xm1;
                }
                if (!residual_bf16.empty()) {
                    y += static_cast<double>(bf16_bits_to_float(residual_bf16[col * H + h]));
                }
                out_f64[col * H + h] = y;
            }
        }
    }
}

} // namespace ninfer::ops::common
