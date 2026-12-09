#include "ops/common/testing/moe/reference.h"

#include "ops/common/moe/bucket_hash.h"
#include "ops/common/quant/csf32.h"
#include "ops/common/quant/nvfp4.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::ops::common {
namespace {

bool is_token_valid_host(std::int32_t t, const std::int32_t* valid_columns,
                         std::int32_t tokens_per_row, std::uint32_t active_tokens) noexcept {
    if (static_cast<std::uint32_t>(t) >= active_tokens) { return false; }
    if (!valid_columns) { return true; }
    const std::int32_t row = t / tokens_per_row;
    const std::int32_t col = t % tokens_per_row;
    return col < valid_columns[row];
}

bool is_expert_selected_host(ExpertSubsetKind kind, const std::uint32_t* mask,
                             std::uint32_t global_token, std::int32_t expert_id) noexcept {
    if (expert_id < 0) { return false; }
    switch (kind) {
    case ExpertSubsetKind::All:
        return true;
    case ExpertSubsetKind::None:
        return false;
    case ExpertSubsetKind::MaskOnes:
        return mask[expert_id] != 0U;
    case ExpertSubsetKind::MaskZeros:
        return mask[expert_id] == 0U;
    case ExpertSubsetKind::BucketMask32: {
        const std::uint32_t b = moe_bucket32(global_token, static_cast<std::uint32_t>(expert_id));
        return ((mask[expert_id] >> b) & 1U) != 0U;
    }
    }
    return false;
}

double sigmoid_f64(double x) noexcept {
    return 1.0 / (1.0 + std::exp(-x));
}

} // namespace

double eval_moe_activation_f64(const MoeActivationSpec& spec, double gate, double up) noexcept {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu:
        return (gate * sigmoid_f64(gate)) * up;
    case MoeActivationKind::ClampedSwiGlu: {
        const double L = static_cast<double>(spec.clamp_limit);
        const double g = std::min(gate, L);
        const double u = std::clamp(up, -L, L);
        return (g * sigmoid_f64(g)) * u;
    }
    case MoeActivationKind::SoftcappedSwiGlu: {
        const double gc = static_cast<double>(spec.gate_softcap);
        const double uc = static_cast<double>(spec.up_softcap);
        const double cg = gc * std::tanh(gate / gc);
        const double cu = uc * std::tanh(up / uc);
        return (cg * sigmoid_f64(gate)) * cu;
    }
    case MoeActivationKind::GeGlu: {
        constexpr double kSqrt2OverPi = 0.79788456080286535588;
        const double inner            = kSqrt2OverPi * (gate + 0.044715 * gate * gate * gate);
        const double gelu             = 0.5 * gate * (1.0 + std::tanh(inner));
        return gelu * up;
    }
    case MoeActivationKind::Relu2: {
        const double r = gate > 0.0 ? gate : 0.0;
        return (r * r) * up;
    }
    }
    return 0.0;
}

void decode_moe_matrix_row_f64(const WeightParent& parent, std::uint64_t matrix_idx,
                               std::int32_t row, double* dst) {
    const auto& g       = parent.geometry;
    const auto rows     = static_cast<std::int32_t>(g.shape[g.shape.size() - 2]);
    const auto k        = static_cast<std::int32_t>(g.shape.back());
    const auto matrices = g.shape.size() == 3 ? g.shape[0] : 1ULL;
    if (matrix_idx >= matrices || row < 0 || row >= rows) {
        throw std::out_of_range("decode_moe_matrix_row_f64: matrix or row out of range");
    }

    if (g.layout == QuantLayout::Csf32) {
        const auto view = csf32_scale_view(parent, matrix_idx);
        const auto cols = static_cast<std::size_t>(k / 16);
        std::vector<std::uint8_t> decoded_scales(static_cast<std::size_t>(rows) * cols);
        csf32_decode_matrix_scales(view, decoded_scales.data());
        const auto* codes = reinterpret_cast<const std::uint8_t*>(
            parent.data + matrix_idx * static_cast<std::uint64_t>(rows) * g.code_bytes_per_row +
            static_cast<std::uint64_t>(row) * g.code_bytes_per_row);
        const double alpha = static_cast<double>(parent.matrix_scales[matrix_idx]);
        for (std::int32_t col = 0; col < k; ++col) {
            const std::uint8_t byte   = codes[col >> 1];
            const std::uint8_t nibble = (col & 1) ? static_cast<std::uint8_t>(byte >> 4)
                                                  : static_cast<std::uint8_t>(byte & 0x0FU);
            const std::uint8_t sb     = decoded_scales[static_cast<std::size_t>(row) * cols + (col >> 4)];
            dst[col] = static_cast<double>(fp4_e2m1_to_float(nibble)) *
                       static_cast<double>(fp8_e4m3fn_to_float(sb)) * alpha;
        }
        return;
    }

    if (g.format == QType::FP8_E4M3FN_BLOCK64X64_BF16) {
        const auto* codes = reinterpret_cast<const std::uint8_t*>(
            parent.data + matrix_idx * static_cast<std::uint64_t>(rows) * g.code_bytes_per_row +
            static_cast<std::uint64_t>(row) * g.code_bytes_per_row);
        const std::uint64_t scale_rows_per_mat = static_cast<std::uint64_t>(rows) / 64;
        const auto* scales = reinterpret_cast<const std::uint16_t*>(
            parent.data + g.scale_offset + matrix_idx * scale_rows_per_mat * g.scale_row_bytes);
        const std::int32_t k_blks = k / 64;
        const std::int32_t r_blk  = row / 64;
        for (std::int32_t col = 0; col < k; ++col) {
            const double s =
                static_cast<double>(bf16_bits_to_float(scales[r_blk * k_blks + (col / 64)]));
            dst[col] = static_cast<double>(fp8_e4m3fn_to_float(codes[col])) * s;
        }
        return;
    }

    // Reuse linear HostWeightView for all remaining formats (BF16, Q4/Q5/Q6/Q8, FP8_ROW,
    // FP8_BLOCK128 BF16/FP32, MXFP8, NVFP4, NVFP4_MUL).
    const std::uint64_t row_off = matrix_idx * static_cast<std::uint64_t>(rows);
    HostWeightView w{};
    w.qtype    = g.format;
    w.layout   = g.layout;
    w.n        = rows;
    w.k        = k;
    w.padded_k = static_cast<std::int32_t>(g.padded_columns);
    w.qdata    = parent.data + row_off * g.code_bytes_per_row;
    if (g.high_bytes) {
        w.qhigh = parent.data + g.high_offset + row_off * g.high_bytes_per_row;
    }
    if (g.scale_bytes) {
        const std::uint64_t scale_rows =
            (static_cast<std::uint64_t>(rows) + g.scale_block_rows - 1) / g.scale_block_rows;
        w.scales = parent.data + g.scale_offset + matrix_idx * scale_rows * g.scale_row_bytes;
    }
    if (g.matrix_scale_count > 0) {
        w.weight_scale = parent.matrix_scales[matrix_idx];
    }
    decode_weight_row_f64(w, row, dst);
}

void reference_route_tokens_f64(const std::uint16_t* x_bf16, std::int32_t tokens,
                                const MoeRoutingSpec& spec, const std::uint16_t* control_bf16,
                                const float* correction_bias, const std::int32_t* valid_columns,
                                std::int32_t tokens_per_row, std::uint32_t active_tokens,
                                std::vector<std::int32_t>& out_ids,
                                std::vector<float>& out_weights,
                                std::vector<float>* out_shared_gate) {
    const std::int32_t H = spec.hidden;
    const std::int32_t E = spec.experts;
    const std::int32_t K = spec.top_k;
    out_ids.assign(static_cast<std::size_t>(tokens) * K, -1);
    out_weights.assign(static_cast<std::size_t>(tokens) * K, 0.0F);
    if (out_shared_gate) {
        out_shared_gate->assign(static_cast<std::size_t>(tokens), 0.0F);
    }

    std::vector<double> logits(static_cast<std::size_t>(E));
    std::vector<std::pair<double, std::int32_t>> scored(static_cast<std::size_t>(E));

    for (std::int32_t t = 0; t < tokens; ++t) {
        if (!is_token_valid_host(t, valid_columns, tokens_per_row, active_tokens)) { continue; }
        const std::uint16_t* xt = x_bf16 + static_cast<std::size_t>(t) * H;
        for (std::int32_t e = 0; e < E; ++e) {
            const std::uint16_t* we = control_bf16 + static_cast<std::size_t>(e) * H;
            double acc              = 0.0;
            for (std::int32_t h = 0; h < H; ++h) {
                acc += static_cast<double>(bf16_bits_to_float(xt[h])) *
                       static_cast<double>(bf16_bits_to_float(we[h]));
            }
            logits[e] = acc;
        }
        if (spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate && out_shared_gate) {
            const std::uint16_t* ws = control_bf16 + static_cast<std::size_t>(E) * H;
            double acc              = 0.0;
            for (std::int32_t h = 0; h < H; ++h) {
                acc += static_cast<double>(bf16_bits_to_float(xt[h])) *
                       static_cast<double>(bf16_bits_to_float(ws[h]));
            }
            (*out_shared_gate)[t] = static_cast<float>(sigmoid_f64(acc));
        }

        auto cmp_desc = [](const std::pair<double, std::int32_t>& a,
                           const std::pair<double, std::int32_t>& b) {
            if (a.first != b.first) { return a.first > b.first; }
            return a.second < b.second;
        };

        if (spec.kind == MoeRoutingKind::TopKSoftmax) {
            for (std::int32_t e = 0; e < E; ++e) { scored[e] = {logits[e], e}; }
            std::partial_sort(scored.begin(), scored.begin() + K, scored.end(), cmp_desc);
            if (spec.renormalize) {
                const double m = scored[0].first;
                double denom   = 0.0;
                for (std::int32_t k = 0; k < K; ++k) { denom += std::exp(scored[k].first - m); }
                for (std::int32_t k = 0; k < K; ++k) {
                    out_ids[t * K + k]     = scored[k].second;
                    out_weights[t * K + k] = static_cast<float>(std::exp(scored[k].first - m) / denom);
                }
            } else {
                double m = logits[0];
                for (std::int32_t e = 1; e < E; ++e) { m = std::max(m, logits[e]); }
                double denom = 0.0;
                for (std::int32_t e = 0; e < E; ++e) { denom += std::exp(logits[e] - m); }
                for (std::int32_t k = 0; k < K; ++k) {
                    out_ids[t * K + k]     = scored[k].second;
                    out_weights[t * K + k] = static_cast<float>(std::exp(scored[k].first - m) / denom);
                }
            }
        } else if (spec.kind == MoeRoutingKind::TopKSigmoid) {
            for (std::int32_t e = 0; e < E; ++e) {
                const double sig = sigmoid_f64(logits[e]);
                const double b   = correction_bias ? static_cast<double>(correction_bias[e]) : 0.0;
                scored[e]        = {sig + b, e};
            }
            std::partial_sort(scored.begin(), scored.begin() + K, scored.end(), cmp_desc);
            double sum = 0.0;
            for (std::int32_t k = 0; k < K; ++k) { sum += sigmoid_f64(logits[scored[k].second]); }
            const double denom = sum + static_cast<double>(spec.normalization_epsilon);
            for (std::int32_t k = 0; k < K; ++k) {
                const std::int32_t id  = scored[k].second;
                out_ids[t * K + k]     = id;
                out_weights[t * K + k] = static_cast<float>(
                    static_cast<double>(spec.scaling_factor) * sigmoid_f64(logits[id]) / denom);
            }
        } else { // GroupLimitedTopK
            const std::int32_t G   = spec.num_groups;
            const std::int32_t Epg = E / G;
            std::vector<std::pair<double, std::int32_t>> group_scores(G);
            for (std::int32_t g = 0; g < G; ++g) {
                double top1 = -std::numeric_limits<double>::infinity();
                double top2 = -std::numeric_limits<double>::infinity();
                for (std::int32_t j = 0; j < Epg; ++j) {
                    const std::int32_t e = g * Epg + j;
                    const double s       = sigmoid_f64(logits[e]) +
                                     (correction_bias ? static_cast<double>(correction_bias[e]) : 0.0);
                    if (s > top1) {
                        top2 = top1;
                        top1 = s;
                    } else if (s > top2) {
                        top2 = s;
                    }
                }
                const double gs = (Epg >= 2) ? (top1 + top2) : top1;
                group_scores[g] = {gs, g};
            }
            std::partial_sort(group_scores.begin(), group_scores.begin() + spec.top_k_groups,
                              group_scores.end(), cmp_desc);
            std::vector<std::pair<double, std::int32_t>> cand;
            cand.reserve(static_cast<std::size_t>(spec.top_k_groups) * Epg);
            for (std::int32_t gi = 0; gi < spec.top_k_groups; ++gi) {
                const std::int32_t g = group_scores[gi].second;
                for (std::int32_t j = 0; j < Epg; ++j) {
                    const std::int32_t e = g * Epg + j;
                    const double s       = sigmoid_f64(logits[e]) +
                                     (correction_bias ? static_cast<double>(correction_bias[e]) : 0.0);
                    cand.emplace_back(s, e);
                }
            }
            std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), cmp_desc);
            double sum = 0.0;
            for (std::int32_t k = 0; k < K; ++k) { sum += sigmoid_f64(logits[cand[k].second]); }
            const double denom = sum + static_cast<double>(spec.normalization_epsilon);
            for (std::int32_t k = 0; k < K; ++k) {
                const std::int32_t id  = cand[k].second;
                out_ids[t * K + k]     = id;
                out_weights[t * K + k] = static_cast<float>(
                    static_cast<double>(spec.scaling_factor) * sigmoid_f64(logits[id]) / denom);
            }
        }
    }
}

void reference_routed_moe_f64(const std::uint16_t* x_bf16, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const HostMoeBankRef& experts,
                              const std::int32_t* route_ids, const float* route_weights,
                              ExpertSubsetKind subset_kind, const std::uint32_t* subset_mask,
                              const HostSharedExpertRef& shared, MoeEpilogue epilogue,
                              const double* residual_f64, const std::int32_t* valid_columns,
                              std::int32_t tokens_per_row, std::uint32_t active_tokens,
                              std::uint32_t global_token_offset, std::vector<double>& out_f64,
                              std::vector<std::uint32_t>* out_hits) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const std::int32_t K = spec.top_k;
    out_f64.assign(static_cast<std::size_t>(tokens) * H, 0.0);
    if (epilogue == MoeEpilogue::AddResidual && residual_f64) {
        std::copy_n(residual_f64, static_cast<std::size_t>(tokens) * H, out_f64.begin());
    }
    if (out_hits) {
        out_hits->assign(static_cast<std::size_t>(spec.experts), 0U);
    }

    std::vector<double> x_row(H);
    std::vector<double> w_row(std::max(H, I));
    std::vector<double> mid(I);

    // 1. Routed expert contributions
    if (subset_kind != ExpertSubsetKind::None) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            if (!is_token_valid_host(t, valid_columns, tokens_per_row, active_tokens)) { continue; }
            for (std::int32_t h = 0; h < H; ++h) {
                x_row[h] = static_cast<double>(bf16_bits_to_float(x_bf16[t * H + h]));
            }
            for (std::int32_t j = 0; j < K; ++j) {
                const std::int32_t e = route_ids[t * K + j];
                if (e < 0) { continue; }
                if (out_hits) { (*out_hits)[e] += 1U; }
                if (!is_expert_selected_host(subset_kind, subset_mask,
                                             global_token_offset + static_cast<std::uint32_t>(t),
                                             e)) {
                    continue;
                }
                const std::uint32_t phys =
                    experts.expert_indices ? experts.expert_indices[e] : static_cast<std::uint32_t>(e);
                if (phys == UINT32_MAX) { continue; }
                const double coeff = static_cast<double>(route_weights[t * K + j]);

                const bool gu_2d = (experts.gate_up_parent->geometry.shape.size() == 2);
                const bool dn_2d = (experts.down_parent->geometry.shape.size() == 2);
                const std::uint64_t gu_m = gu_2d ? 0ULL : static_cast<std::uint64_t>(phys);
                const std::uint64_t dn_m = dn_2d ? 0ULL : static_cast<std::uint64_t>(phys);
                const std::int32_t gu_r0 = gu_2d ? static_cast<std::int32_t>(phys) * (2 * I) : 0;
                const std::int32_t dn_r0 = dn_2d ? static_cast<std::int32_t>(phys) * H : 0;

                for (std::int32_t i = 0; i < I; ++i) {
                    decode_moe_matrix_row_f64(*experts.gate_up_parent, gu_m, gu_r0 + i, w_row.data());
                    double gate = 0.0;
                    for (std::int32_t h = 0; h < H; ++h) { gate += w_row[h] * x_row[h]; }
                    decode_moe_matrix_row_f64(*experts.gate_up_parent, gu_m, gu_r0 + I + i, w_row.data());
                    double up = 0.0;
                    for (std::int32_t h = 0; h < H; ++h) { up += w_row[h] * x_row[h]; }
                    mid[i] = eval_moe_activation_f64(spec.ffn.activation, gate, up);
                }
                for (std::int32_t h = 0; h < H; ++h) {
                    decode_moe_matrix_row_f64(*experts.down_parent, dn_m, dn_r0 + h, w_row.data());
                    double acc = 0.0;
                    for (std::int32_t i = 0; i < I; ++i) { acc += w_row[i] * mid[i]; }
                    out_f64[t * H + h] += coeff * acc;
                }
            }
        }
    }

    // 2. Optional Shared Expert contribution (computed once per active token, even for Subset::None)
    if (shared.kind != SharedExpertKind::None) {
        const auto Is =
            static_cast<std::int32_t>(shared.down->geometry.shape.back());
        std::vector<double> w_sh(std::max(H, Is));
        std::vector<double> mid_sh(Is);
        for (std::int32_t t = 0; t < tokens; ++t) {
            if (!is_token_valid_host(t, valid_columns, tokens_per_row, active_tokens)) { continue; }
            for (std::int32_t h = 0; h < H; ++h) {
                x_row[h] = static_cast<double>(bf16_bits_to_float(x_bf16[t * H + h]));
            }
            const double coeff = (shared.kind == SharedExpertKind::Scaled)
                                     ? static_cast<double>(shared.coefficients[t])
                                     : 1.0;
            for (std::int32_t i = 0; i < Is; ++i) {
                decode_moe_matrix_row_f64(*shared.gate_up, 0, i, w_sh.data());
                double gate = 0.0;
                for (std::int32_t h = 0; h < H; ++h) { gate += w_sh[h] * x_row[h]; }
                decode_moe_matrix_row_f64(*shared.gate_up, 0, Is + i, w_sh.data());
                double up = 0.0;
                for (std::int32_t h = 0; h < H; ++h) { up += w_sh[h] * x_row[h]; }
                mid_sh[i] = eval_moe_activation_f64(shared.activation, gate, up);
            }
            for (std::int32_t h = 0; h < H; ++h) {
                decode_moe_matrix_row_f64(*shared.down, 0, h, w_sh.data());
                double acc = 0.0;
                for (std::int32_t i = 0; i < Is; ++i) { acc += w_sh[i] * mid_sh[i]; }
                out_f64[t * H + h] += coeff * acc;
            }
        }
    }
}

} // namespace ninfer::ops::common
