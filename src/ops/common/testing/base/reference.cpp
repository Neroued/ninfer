#include "common/testing/base/reference.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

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

void reference_relu_f64(std::span<const std::uint16_t> x, std::vector<double>& out_f64) {
    out_f64.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double z = static_cast<double>(bf16_bits_to_float(x[i]));
        out_f64[i]     = z < 0.0 ? 0.0 : z;
    }
}

void reference_mean_pool_columns_f64(std::span<const std::uint16_t> source, std::int32_t rows,
                                     std::int32_t cols, std::int32_t group_size,
                                     std::vector<double>& out_f64) {
    if (rows <= 0 || cols <= 0 || group_size <= 0) {
        throw std::invalid_argument("reference_mean_pool_columns_f64: invalid geometry");
    }
    const std::int32_t groups = cols / group_size;
    out_f64.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups));
    for (std::int32_t g = 0; g < groups; ++g) {
        for (std::int32_t r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (std::int32_t k = 0; k < group_size; ++k) {
                const std::size_t src_idx =
                    static_cast<std::size_t>(g * group_size + k) * static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(r);
                acc += static_cast<double>(bf16_bits_to_float(source[src_idx]));
            }
            out_f64[static_cast<std::size_t>(g) * static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(r)] = acc / static_cast<double>(group_size);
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

void reference_rope_1d_f64(std::span<const std::uint16_t> x_bf16,
                           std::span<const std::int32_t> positions, std::int32_t head_dim,
                           std::int32_t heads, const RopeSpec& spec,
                           std::span<const float> inv_freq, std::vector<double>& out_f64) {
    const auto T          = static_cast<std::int32_t>(positions.size());
    const std::int32_t rd = spec.rotary_dim == 0 ? head_dim : spec.rotary_dim;
    const std::int32_t off = spec.rotary_offset;
    const std::int32_t half_r = rd / 2;
    out_f64.resize(x_bf16.size());
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        out_f64[i] = static_cast<double>(bf16_bits_to_float(x_bf16[i]));
    }
    const double log_theta = std::log(static_cast<double>(spec.theta));
    const double att_scale = static_cast<double>(spec.attention_scale);
    for (std::int32_t t = 0; t < T; ++t) {
        const double pos = static_cast<double>(positions[static_cast<std::size_t>(t)]);
        for (std::int32_t pair = 0; pair < half_r; ++pair) {
            const double freq =
                !inv_freq.empty()
                    ? static_cast<double>(inv_freq[static_cast<std::size_t>(pair)])
                    : std::exp(-log_theta * (2.0 * static_cast<double>(pair) / static_cast<double>(rd)));
            const double angle = pos * freq;
            const double c     = std::cos(angle) * att_scale;
            const double s     = (spec.inverse ? -std::sin(angle) : std::sin(angle)) * att_scale;
            const std::int32_t i0 =
                off + (spec.layout == RopeLayout::Interleaved ? (2 * pair) : pair);
            const std::int32_t i1 =
                off + (spec.layout == RopeLayout::Interleaved ? (2 * pair + 1) : (pair + half_r));
            for (std::int32_t h = 0; h < heads; ++h) {
                const std::size_t base =
                    (static_cast<std::size_t>(t) * static_cast<std::size_t>(heads) +
                     static_cast<std::size_t>(h)) *
                    static_cast<std::size_t>(head_dim);
                const double x0 = out_f64[base + static_cast<std::size_t>(i0)];
                const double x1 = out_f64[base + static_cast<std::size_t>(i1)];
                out_f64[base + static_cast<std::size_t>(i0)] = x0 * c - x1 * s;
                out_f64[base + static_cast<std::size_t>(i1)] = x1 * c + x0 * s;
            }
        }
    }
}

void reference_markov_logits_f64(std::span<const double> base_logits,
                                        std::span<const std::uint16_t> markov_embed_bf16,
                                        std::span<const std::uint16_t> markov_head_bf16,
                                        std::int32_t vocab_size, std::int32_t rank,
                                        std::int32_t batch_size, std::vector<double>& out_f64) {
    const auto V = static_cast<std::size_t>(vocab_size);
    const auto R = static_cast<std::size_t>(rank);
    const auto B = static_cast<std::size_t>(batch_size);
    out_f64.resize(B * V);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t v = 0; v < V; ++v) {
            double acc = base_logits[b * V + v];
            for (std::size_t r = 0; r < R; ++r) {
                acc += static_cast<double>(bf16_bits_to_float(markov_head_bf16[v * R + r])) *
                       static_cast<double>(bf16_bits_to_float(markov_embed_bf16[b * R + r]));
            }
            out_f64[b * V + v] = acc;
        }
    }
}

void reference_markov_confidence_head_f64(std::span<const std::uint16_t> hidden_bf16,
                                          std::span<const std::uint16_t> markov_embeds_bf16,
                                          std::span<const double> proj_f64, std::int32_t hidden,
                                          std::int32_t rank, std::int32_t columns,
                                          std::vector<double>& out_f64) {
    const auto H = static_cast<std::size_t>(hidden);
    const auto R = static_cast<std::size_t>(rank);
    const auto C = static_cast<std::size_t>(columns);
    out_f64.resize(C);
    for (std::size_t c = 0; c < C; ++c) {
        double acc = 0.0;
        for (std::size_t i = 0; i < H; ++i) {
            acc += proj_f64[i] * static_cast<double>(bf16_bits_to_float(hidden_bf16[c * H + i]));
        }
        for (std::size_t j = 0; j < R; ++j) {
            acc += proj_f64[H + j] *
                   static_cast<double>(bf16_bits_to_float(markov_embeds_bf16[c * R + j]));
        }
        out_f64[c] = acc;
    }
}

double reference_exact_uniform_f64(std::uint64_t seed, std::int32_t pos, SamplePurpose purpose,
                                    std::uint64_t step_nonce) noexcept {
    // SplitMix64 counter-based hash decoupling (seed, pos, purpose, step_nonce).
    auto mix = [](std::uint64_t z) noexcept {
        z += 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    std::uint64_t h = mix(seed ^ (step_nonce * 0xD6E8FEB86659FD93ULL));
    h               = mix(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(pos)));
    h               = mix(h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(purpose))) << 32));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0); // [0, 1) with 53-bit precision
}

ExactAcceptResult reference_accept_exact_f64(
    std::span<const double> target_probs, std::span<const double> proposal_probs,
    std::span<const std::int32_t> drafts, std::int32_t vocab_size, std::int32_t current_extent,
    std::int32_t base_position, std::uint64_t seed, std::uint64_t step_nonce, bool greedy) {
    ExactAcceptResult res;
    const auto V = static_cast<std::size_t>(vocab_size);
    auto argmax_dist = [&](std::span<const double> dist) -> std::int32_t {
        std::int32_t best = 0;
        for (std::size_t v = 1; v < dist.size(); ++v) {
            if (dist[v] > dist[static_cast<std::size_t>(best)]) {
                best = static_cast<std::int32_t>(v);
            }
        }
        return best;
    };
    auto sample_dist = [&](std::span<const double> dist, double u) -> std::int32_t {
        double cdf = 0.0;
        for (std::size_t v = 0; v < dist.size(); ++v) {
            cdf += dist[v];
            if (u < cdf) { return static_cast<std::int32_t>(v); }
        }
        return static_cast<std::int32_t>(dist.size() - 1);
    };

    for (std::int32_t step = 0; step < current_extent; ++step) {
        const auto p_row = target_probs.subspan(static_cast<std::size_t>(step) * V, V);
        const auto q_row = proposal_probs.subspan(static_cast<std::size_t>(step) * V, V);
        const std::int32_t d = drafts[static_cast<std::size_t>(step)];
        if (greedy) {
            const std::int32_t tok = argmax_dist(p_row);
            if (tok == d) {
                res.licensed_tokens.push_back(d);
            } else {
                res.licensed_tokens.push_back(tok);
                res.licensed_count = static_cast<std::int32_t>(res.licensed_tokens.size());
                res.rejected       = true;
                return res;
            }
            continue;
        }
        const double pd = p_row[static_cast<std::size_t>(d)];
        const double qd = q_row[static_cast<std::size_t>(d)];
        const double accept_prob = qd <= 0.0 ? 0.0 : std::min(1.0, pd / qd);
        const double u_acc = reference_exact_uniform_f64(
            seed, base_position + step, SamplePurpose::SpeculativeAccept, step_nonce);
        if (u_acc < accept_prob) {
            res.licensed_tokens.push_back(d);
        } else {
            std::vector<double> residual(V, 0.0);
            double res_sum = 0.0;
            for (std::size_t v = 0; v < V; ++v) {
                residual[v] = std::max(0.0, p_row[v] - q_row[v]);
                res_sum += residual[v];
            }
            if (res_sum > 0.0) {
                for (double& r : residual) { r /= res_sum; }
            } else {
                residual.assign(p_row.begin(), p_row.end());
            }
            const double u_cor = reference_exact_uniform_f64(
                seed, base_position + step, SamplePurpose::SpeculativeCorrection, step_nonce);
            res.licensed_tokens.push_back(sample_dist(residual, u_cor));
            res.licensed_count = static_cast<std::int32_t>(res.licensed_tokens.size());
            res.rejected       = true;
            return res;
        }
    }

    // All current_extent drafts accepted -> draw bonus token at column current_extent.
    const auto bonus_row = target_probs.subspan(static_cast<std::size_t>(current_extent) * V, V);
    if (greedy) {
        res.licensed_tokens.push_back(argmax_dist(bonus_row));
    } else {
        const double u_bon = reference_exact_uniform_f64(
            seed, base_position + current_extent, SamplePurpose::SpeculativeBonus, step_nonce);
        res.licensed_tokens.push_back(sample_dist(bonus_row, u_bon));
    }
    res.licensed_count = static_cast<std::int32_t>(res.licensed_tokens.size());
    return res;
}

SampleProposalHostResult reference_sample_proposal_f64(
    std::span<const std::uint64_t> gathered_keys, std::int32_t k_in, std::int32_t batch_size,
    std::int32_t ranks, CandidateFormat format, std::span<const SamplingRowDesc> rows,
    std::span<const std::int32_t> base_positions, std::span<const std::uint64_t> step_nonces,
    std::int32_t step_index, std::span<const std::int32_t> live_rows, std::int32_t k_q) {
    const std::int32_t has_lse = (format != CandidateFormat::Keys) ? 1 : 0;
    const std::int32_t cap     = k_in - has_lse;
    if (cap <= 0 || cap > kMarkovProposalCandidates || batch_size <= 0 || ranks <= 0 || ranks > 16 ||
        k_q < cap || step_index < 0) {
        throw std::invalid_argument("reference_sample_proposal_f64: invalid dimensions");
    }
    SampleProposalHostResult res;
    res.drafts.assign(static_cast<std::size_t>(batch_size), 0);
    res.candidate_ids.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(k_q), -1);
    res.proposal_probs.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(k_q), 0.0F);

    for (std::int32_t b = 0; b < batch_size; ++b) {
        if (!live_rows.empty() && live_rows[static_cast<std::size_t>(b)] == 0) { continue; }
        const bool has_cfg        = !rows.empty();
        const SamplingRowDesc cfg = has_cfg ? rows[static_cast<std::size_t>(b)] : SamplingRowDesc{};
        const bool greedy         = !has_cfg || !(cfg.temperature > 0.0F);
        int limit                 = greedy ? 1 : kMarkovProposalCandidates;
        if (!greedy && cfg.top_k > 0 && cfg.top_k < limit) { limit = cfg.top_k; }
        limit = std::min(limit, cap);

        std::vector<std::uint64_t> merged;
        merged.reserve(static_cast<std::size_t>(ranks) * static_cast<std::size_t>(cap));
        for (std::int32_t r = 0; r < ranks; ++r) {
            const std::size_t base =
                (static_cast<std::size_t>(r) * static_cast<std::size_t>(batch_size) +
                 static_cast<std::size_t>(b)) *
                static_cast<std::size_t>(k_in);
            for (std::int32_t i = 0; i < cap; ++i) {
                const std::uint64_t k = gathered_keys[base + static_cast<std::size_t>(i)];
                if (k != 0ULL) { merged.push_back(k); }
            }
        }
        std::sort(merged.begin(), merged.end(), std::greater<std::uint64_t>{});
        const std::int32_t count =
            std::min<std::int32_t>(limit, static_cast<std::int32_t>(merged.size()));
        if (count == 0) {
            res.drafts[static_cast<std::size_t>(b)] = -1;
            continue;
        }

        const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(k_q);
        if (greedy) {
            const std::int32_t tok             = unpack_candidate_id(merged[0]);
            res.drafts[static_cast<std::size_t>(b)] = tok;
            res.candidate_ids[row_off]         = tok;
            res.proposal_probs[row_off]        = 1.0F;
            continue;
        }

        const double inv_temp = 1.0 / static_cast<double>(cfg.temperature);
        const double max_s    = static_cast<double>(unpack_candidate_score(merged[0]));
        std::vector<std::int32_t> ids(static_cast<std::size_t>(count));
        std::vector<double> weights(static_cast<std::size_t>(count));
        std::vector<double> prefix(static_cast<std::size_t>(count));
        double total = 0.0;
        for (std::int32_t i = 0; i < count; ++i) {
            ids[static_cast<std::size_t>(i)] = unpack_candidate_id(merged[static_cast<std::size_t>(i)]);
            const double s                   = static_cast<double>(unpack_candidate_score(merged[static_cast<std::size_t>(i)]));
            const double w                   = std::exp((s - max_s) * inv_temp);
            weights[static_cast<std::size_t>(i)] = w;
            total += w;
            prefix[static_cast<std::size_t>(i)] = total;
        }
        // ParallelFilter prefix truncation matching build_distribution<..., ParallelFilter=true>:
        std::int32_t support = 1;
        for (std::int32_t i = 1; i < count; ++i) {
            const double w    = weights[static_cast<std::size_t>(i)];
            const double prev = prefix[static_cast<std::size_t>(i - 1)];
            const bool keep   = (w >= weights[0] * static_cast<double>(cfg.min_p)) &&
                              (cfg.top_p >= 1.0F || prev < static_cast<double>(cfg.top_p) * total);
            if (!keep) { break; }
            support = i + 1;
        }
        const double kept_sum = prefix[static_cast<std::size_t>(support - 1)];
        std::vector<double> probs(static_cast<std::size_t>(support));
        for (std::int32_t i = 0; i < support; ++i) {
            probs[static_cast<std::size_t>(i)] = weights[static_cast<std::size_t>(i)] / kept_sum;
            res.candidate_ids[row_off + static_cast<std::size_t>(i)] = ids[static_cast<std::size_t>(i)];
            res.proposal_probs[row_off + static_cast<std::size_t>(i)] =
                static_cast<float>(probs[static_cast<std::size_t>(i)]);
        }

        // Token-ID ascending CDF draw (identical to GPU exact_draw):
        const std::uint64_t nonce =
            step_nonces.empty() ? 0ULL : step_nonces[static_cast<std::size_t>(b)];
        const double u = reference_exact_uniform_f64(
            cfg.seed, base_positions[static_cast<std::size_t>(b)] + step_index,
            SamplePurpose::MarkovProposal, nonce);
        std::vector<std::pair<std::int32_t, double>> by_id(static_cast<std::size_t>(support));
        for (std::int32_t i = 0; i < support; ++i) {
            by_id[static_cast<std::size_t>(i)] = {ids[static_cast<std::size_t>(i)],
                                                  probs[static_cast<std::size_t>(i)]};
        }
        std::sort(by_id.begin(), by_id.end(),
                  [](const auto& a, const auto& b_item) { return a.first < b_item.first; });
        double cdf         = 0.0;
        std::int32_t drawn = by_id.back().first;
        for (const auto& [tok, prob] : by_id) {
            cdf += prob;
            if (u < cdf) {
                drawn = tok;
                break;
            }
        }
        res.drafts[static_cast<std::size_t>(b)] = drawn;
    }
    return res;
}

std::vector<std::uint16_t> reference_vision_unfold_3x3_u16(
    std::span<const std::uint16_t> patch_hidden, std::span<const std::int32_t> grid_hw,
    std::int32_t channels) {
    if (channels <= 0 || (grid_hw.size() % 2ULL) != 0ULL) {
        throw std::invalid_argument("reference_vision_unfold_3x3_u16: invalid channels or grid_hw");
    }
    const std::size_t num_images = grid_hw.size() / 2ULL;
    std::size_t total_patches    = 0;
    std::size_t total_out_tokens = 0;
    for (std::size_t img = 0; img < num_images; ++img) {
        const std::int32_t gh = grid_hw[img * 2ULL];
        const std::int32_t gw = grid_hw[img * 2ULL + 1ULL];
        if (gh <= 0 || gw <= 0) {
            throw std::invalid_argument("reference_vision_unfold_3x3_u16: grid_h/grid_w must be >= 1");
        }
        total_patches += static_cast<std::size_t>(gh) * static_cast<std::size_t>(gw);
        total_out_tokens +=
            static_cast<std::size_t>((gh + 2) / 3) * static_cast<std::size_t>((gw + 2) / 3);
    }
    const auto C = static_cast<std::size_t>(channels);
    if (patch_hidden.size() != total_patches * C) {
        throw std::invalid_argument("reference_vision_unfold_3x3_u16: patch_hidden size mismatch");
    }
    std::vector<std::uint16_t> out(total_out_tokens * 9ULL * C, 0U);
    std::size_t in_base  = 0;
    std::size_t out_base = 0;
    for (std::size_t img = 0; img < num_images; ++img) {
        const std::int32_t gh = grid_hw[img * 2ULL];
        const std::int32_t gw = grid_hw[img * 2ULL + 1ULL];
        const std::int32_t oh_n = (gh + 2) / 3;
        const std::int32_t ow_n = (gw + 2) / 3;
        for (std::int32_t oh = 0; oh < oh_n; ++oh) {
            for (std::int32_t ow = 0; ow < ow_n; ++ow) {
                const std::size_t out_tok =
                    out_base + static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow_n) +
                    static_cast<std::size_t>(ow);
                std::uint16_t* dst = out.data() + out_tok * 9ULL * C;
                for (std::int32_t kh = 0; kh < 3; ++kh) {
                    const std::int32_t ih = oh * 3 + kh;
                    for (std::int32_t kw = 0; kw < 3; ++kw) {
                        const std::int32_t iw = ow * 3 + kw;
                        if (ih >= gh || iw >= gw) { continue; }
                        const std::size_t in_tok =
                            in_base + static_cast<std::size_t>(ih) * static_cast<std::size_t>(gw) +
                            static_cast<std::size_t>(iw);
                        const std::uint16_t* src = patch_hidden.data() + in_tok * C;
                        const std::size_t k_off  = static_cast<std::size_t>(kh * 3 + kw);
                        for (std::size_t c = 0; c < C; ++c) {
                            dst[c * 9ULL + k_off] = src[c];
                        }
                    }
                }
            }
        }
        in_base += static_cast<std::size_t>(gh) * static_cast<std::size_t>(gw);
        out_base += static_cast<std::size_t>(oh_n) * static_cast<std::size_t>(ow_n);
    }
    return out;
}

void reference_conv1d_f64(std::span<const double> input, std::span<const double> weight,
                          std::span<const double> bias, std::int32_t c_in, std::int32_t t_in,
                          std::int32_t k_size, std::int32_t c_out, const Conv1dOptions& opts,
                          std::vector<double>& out_f64) {
    const std::int32_t eff_k = opts.dilation * (k_size - 1) + 1;
    const std::int32_t t_out = (t_in + opts.pad_left + opts.pad_right - eff_k) / opts.stride + 1;
    out_f64.assign(static_cast<std::size_t>(c_out) * static_cast<std::size_t>(t_out), 0.0);
    for (std::int32_t t = 0; t < t_out; ++t) {
        const std::int32_t t_base = t * opts.stride - opts.pad_left;
        for (std::int32_t oc = 0; oc < c_out; ++oc) {
            double acc = bias.empty() ? 0.0 : bias[static_cast<std::size_t>(oc)];
            const std::size_t w_oc =
                static_cast<std::size_t>(oc) * static_cast<std::size_t>(c_in) *
                static_cast<std::size_t>(k_size);
            for (std::int32_t k = 0; k < k_size; ++k) {
                const std::int32_t ti = t_base + k * opts.dilation;
                if (ti < 0 || ti >= t_in) { continue; }
                const std::size_t x_col =
                    static_cast<std::size_t>(ti) * static_cast<std::size_t>(c_in);
                for (std::int32_t ic = 0; ic < c_in; ++ic) {
                    acc += input[x_col + static_cast<std::size_t>(ic)] *
                           weight[w_oc + static_cast<std::size_t>(ic) * k_size +
                                  static_cast<std::size_t>(k)];
                }
            }
            out_f64[static_cast<std::size_t>(t) * static_cast<std::size_t>(c_out) +
                    static_cast<std::size_t>(oc)] = acc;
        }
    }
}

} // namespace ninfer::ops::common
