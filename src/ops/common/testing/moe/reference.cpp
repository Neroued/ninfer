#include "common/testing/moe/reference.h"

#include "ninfer/eplb/types.h"
#include "common/moe/bucket_hash.h"
#include "common/quant/csf32.h"
#include "common/quant/nvfp4.h"
#include "common/testing/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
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
                             std::uint32_t global_token, std::int32_t expert_id,
                             std::uint32_t global_active_tokens) noexcept {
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
    case ExpertSubsetKind::ReplicaGated: {
        const auto meta = mask[expert_id];
        const auto idx  = static_cast<std::uint8_t>(meta);
        if (idx == eplb::kReplicaAbsent) { return false; }
        const auto replicas = static_cast<std::uint8_t>(meta >> 8);
        if (replicas <= 1U) { return true; }
        const auto wake   = eplb::decode_t_wake(static_cast<std::uint16_t>(meta >> 16));
        const auto active = eplb::active_replica_count(global_active_tokens, replicas, wake);
        return idx == (active == 1U ? 0U : moe_bucket32(global_token, expert_id) % active);
    }
    }
    return false;
}

double sigmoid_f64(double x) noexcept {
    return 1.0 / (1.0 + std::exp(-x));
}

double softplus_f64(double x) noexcept {
    return x > 20.0 ? x : std::log1p(std::exp(x));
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
                                std::vector<float>* out_shared_gate,
                                const float* correction_bias_vl,
                                const std::uint8_t* image_token_mask) {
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

        const float* active_bias =
            (image_token_mask && correction_bias_vl && image_token_mask[t] != 0U)
                ? correction_bias_vl
                : correction_bias;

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
                const double b   = active_bias ? static_cast<double>(active_bias[e]) : 0.0;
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
        } else if (spec.kind == MoeRoutingKind::TopKSqrtSoftplus) {
            const double inv_temp = 1.0 / static_cast<double>(spec.gate_temperature);
            std::vector<double> raw_scores(static_cast<std::size_t>(E));
            for (std::int32_t e = 0; e < E; ++e) {
                const double s = std::sqrt(softplus_f64(logits[e] * inv_temp));
                raw_scores[e]  = s;
                const double b = active_bias ? static_cast<double>(active_bias[e]) : 0.0;
                scored[e]      = {s + b, e};
            }
            std::partial_sort(scored.begin(), scored.begin() + K, scored.end(), cmp_desc);
            double sum = 0.0;
            for (std::int32_t k = 0; k < K; ++k) { sum += raw_scores[scored[k].second]; }
            const bool do_norm = spec.renormalize && K > 1;
            const double denom = do_norm ? (sum + static_cast<double>(spec.normalization_epsilon)) : 1.0;
            for (std::int32_t k = 0; k < K; ++k) {
                const std::int32_t id  = scored[k].second;
                out_ids[t * K + k]     = id;
                out_weights[t * K + k] = static_cast<float>(
                    static_cast<double>(spec.scaling_factor) * raw_scores[id] / denom);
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
                                     (active_bias ? static_cast<double>(active_bias[e]) : 0.0);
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
                                     (active_bias ? static_cast<double>(active_bias[e]) : 0.0);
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
                              std::vector<std::uint32_t>* out_hits,
                              std::uint32_t global_active_tokens) {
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

    std::vector<std::int32_t> valid_tokens;
    valid_tokens.reserve(static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        if (is_token_valid_host(t, valid_columns, tokens_per_row, active_tokens)) {
            valid_tokens.push_back(t);
        }
    }
    if (valid_tokens.empty()) { return; }

    std::vector<double> x_f64(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(H), 0.0);
    for (const std::int32_t t : valid_tokens) {
        double* dst = x_f64.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
        const std::uint16_t* src =
            x_bf16 + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
        for (std::int32_t h = 0; h < H; ++h) {
            dst[h] = static_cast<double>(bf16_bits_to_float(src[h]));
        }
    }

    // 1. Routed expert contributions (expert-major: decode each active expert row ONCE,
    //    parallelized across I and H to avoid O(T) repeated weight decoding).
    if (subset_kind != ExpertSubsetKind::None) {
        struct Assignment {
            std::int32_t token;
            double coeff;
        };
        std::map<std::uint32_t, std::vector<Assignment>> by_phys;
        for (const std::int32_t t : valid_tokens) {
            for (std::int32_t j = 0; j < K; ++j) {
                const std::int32_t e = route_ids[t * K + j];
                if (e < 0) { continue; }
                if (out_hits) { (*out_hits)[e] += 1U; }
                if (!is_expert_selected_host(subset_kind, subset_mask,
                                             global_token_offset + static_cast<std::uint32_t>(t),
                                             e, global_active_tokens)) {
                    continue;
                }
                const std::uint32_t phys =
                    experts.expert_indices ? experts.expert_indices[e] : static_cast<std::uint32_t>(e);
                if (phys == UINT32_MAX) { continue; }
                by_phys[phys].push_back(
                    Assignment{t, static_cast<double>(route_weights[t * K + j])});
            }
        }

        const bool gu_2d   = (experts.gate_up_parent->geometry.shape.size() == 2);
        const bool dn_2d   = (experts.down_parent->geometry.shape.size() == 2);
        const bool is_exl3 = (experts.gate_up_parent->geometry.layout == QuantLayout::Exl3TileNMajor ||
                              experts.gate_up_parent->geometry.layout == QuantLayout::Exl3TileKMajor);

        const auto exl3_bits = [](QType qt) -> int {
            if (qt == QType::EXL3_MUL1_B2) return 2;
            if (qt == QType::EXL3_MUL1_B3) return 3;
            if (qt == QType::EXL3_MUL1_B4) return 4;
            throw std::invalid_argument("reference_routed_moe_f64: invalid EXL3 QType");
        };

        for (const auto& [phys, list] : by_phys) {
            const std::size_t cnt    = list.size();
            const std::uint64_t gu_m = gu_2d ? 0ULL : static_cast<std::uint64_t>(phys);
            const std::uint64_t dn_m = dn_2d ? 0ULL : static_cast<std::uint64_t>(phys);
            const std::int32_t gu_r0 = gu_2d ? static_cast<std::int32_t>(phys) * (2 * I) : 0;
            const std::int32_t dn_r0 = dn_2d ? static_cast<std::int32_t>(phys) * H : 0;

            std::vector<double> mid(cnt * static_cast<std::size_t>(I), 0.0);
            if (is_exl3) {
                if (!experts.up_parent) {
                    throw std::invalid_argument(
                        "reference_routed_moe_f64: EXL3 requires separate up_parent");
                }
                const auto decode_exl3_expert = [&](const WeightParent& parent, std::int32_t n_dim,
                                                    std::int32_t k_dim) {
                    const auto& g            = parent.geometry;
                    const int bits           = exl3_bits(g.format);
                    const std::uint64_t cpm  = static_cast<std::uint64_t>(n_dim) *
                                              static_cast<std::uint64_t>(k_dim) *
                                              static_cast<std::uint64_t>(bits) / 8ULL;
                    const auto* trellis = reinterpret_cast<const std::uint16_t*>(
                        parent.data + static_cast<std::uint64_t>(phys) * cpm);
                    const auto* suh = reinterpret_cast<const std::uint16_t*>(
                        parent.data + g.high_offset +
                        static_cast<std::uint64_t>(phys) * static_cast<std::uint64_t>(k_dim) * 2ULL);
                    const auto* svh = reinterpret_cast<const std::uint16_t*>(
                        parent.data + g.scale_offset +
                        static_cast<std::uint64_t>(phys) * static_cast<std::uint64_t>(n_dim) * 2ULL);
                    std::vector<double> kn;
                    decode_exl3_matrix_f64(trellis, suh, svh, k_dim, n_dim, bits, g.layout, kn);
                    return kn;
                };
                const auto w1_kn = decode_exl3_expert(*experts.gate_up_parent, I, H);
                const auto w3_kn = decode_exl3_expert(*experts.up_parent, I, H);
                const auto w2_kn = decode_exl3_expert(*experts.down_parent, H, I);
                const std::size_t gu_work =
                    cnt * static_cast<std::size_t>(I) * static_cast<std::size_t>(H) * 2U;
                parallel_for_range(
                    static_cast<std::size_t>(I), gu_work,
                    [&](std::size_t i_begin, std::size_t i_end) {
                        for (std::size_t iu = i_begin; iu < i_end; ++iu) {
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double* x_row =
                                    x_f64.data() + static_cast<std::size_t>(list[k].token) *
                                                       static_cast<std::size_t>(H);
                                double gate = 0.0;
                                double up   = 0.0;
                                for (std::int32_t h = 0; h < H; ++h) {
                                    const std::size_t idx =
                                        static_cast<std::size_t>(h) * static_cast<std::size_t>(I) +
                                        iu;
                                    gate += w1_kn[idx] * x_row[h];
                                    up += w3_kn[idx] * x_row[h];
                                }
                                mid[k * static_cast<std::size_t>(I) + iu] =
                                    eval_moe_activation_f64(spec.ffn.activation, gate, up);
                            }
                        }
                    });
                const std::size_t dn_work =
                    cnt * static_cast<std::size_t>(H) * static_cast<std::size_t>(I);
                parallel_for_range(
                    static_cast<std::size_t>(H), dn_work,
                    [&](std::size_t h_begin, std::size_t h_end) {
                        for (std::size_t hu = h_begin; hu < h_end; ++hu) {
                            for (std::size_t k = 0; k < cnt; ++k) {
                                const double* m_row = mid.data() + k * static_cast<std::size_t>(I);
                                double acc          = 0.0;
                                for (std::int32_t i = 0; i < I; ++i) {
                                    acc += w2_kn[static_cast<std::size_t>(i) *
                                                     static_cast<std::size_t>(H) +
                                                 hu] *
                                           m_row[i];
                                }
                                out_f64[static_cast<std::size_t>(list[k].token) *
                                            static_cast<std::size_t>(H) +
                                        hu] += list[k].coeff * acc;
                            }
                        }
                    });
                continue;
            }
            const std::size_t gu_work =
                cnt * static_cast<std::size_t>(I) * static_cast<std::size_t>(H) * 2U;
            parallel_for_range(
                static_cast<std::size_t>(I), gu_work, [&](std::size_t i_begin, std::size_t i_end) {
                    std::vector<double> g_row(static_cast<std::size_t>(H));
                    std::vector<double> u_row(static_cast<std::size_t>(H));
                    for (std::size_t iu = i_begin; iu < i_end; ++iu) {
                        const auto i = static_cast<std::int32_t>(iu);
                        decode_moe_matrix_row_f64(*experts.gate_up_parent, gu_m, gu_r0 + i,
                                                  g_row.data());
                        decode_moe_matrix_row_f64(*experts.gate_up_parent, gu_m, gu_r0 + I + i,
                                                  u_row.data());
                        for (std::size_t k = 0; k < cnt; ++k) {
                            const double* x_row =
                                x_f64.data() +
                                static_cast<std::size_t>(list[k].token) * static_cast<std::size_t>(H);
                            double gate = 0.0;
                            double up   = 0.0;
                            for (std::int32_t h = 0; h < H; ++h) {
                                gate += g_row[static_cast<std::size_t>(h)] * x_row[h];
                                up += u_row[static_cast<std::size_t>(h)] * x_row[h];
                            }
                            mid[k * static_cast<std::size_t>(I) + iu] =
                                eval_moe_activation_f64(spec.ffn.activation, gate, up);
                        }
                    }
                });

            const std::size_t dn_work =
                cnt * static_cast<std::size_t>(H) * static_cast<std::size_t>(I);
            parallel_for_range(
                static_cast<std::size_t>(H), dn_work, [&](std::size_t h_begin, std::size_t h_end) {
                    std::vector<double> d_row(static_cast<std::size_t>(I));
                    for (std::size_t hu = h_begin; hu < h_end; ++hu) {
                        const auto h = static_cast<std::int32_t>(hu);
                        decode_moe_matrix_row_f64(*experts.down_parent, dn_m, dn_r0 + h,
                                                  d_row.data());
                        for (std::size_t k = 0; k < cnt; ++k) {
                            const double* m_row = mid.data() + k * static_cast<std::size_t>(I);
                            double acc          = 0.0;
                            for (std::int32_t i = 0; i < I; ++i) {
                                acc += d_row[static_cast<std::size_t>(i)] * m_row[i];
                            }
                            out_f64[static_cast<std::size_t>(list[k].token) *
                                        static_cast<std::size_t>(H) +
                                    hu] += list[k].coeff * acc;
                        }
                    }
                });
        }
    }

    // 2. Optional Shared Expert contribution (computed once per active token, even for Subset::None)
    if (shared.kind != SharedExpertKind::None) {
        const auto Is       = static_cast<std::int32_t>(shared.down->geometry.shape.back());
        const std::size_t cnt = valid_tokens.size();
        std::vector<double> mid_sh(cnt * static_cast<std::size_t>(Is), 0.0);

        const std::size_t gu_work =
            cnt * static_cast<std::size_t>(Is) * static_cast<std::size_t>(H) * 2U;
        parallel_for_range(
            static_cast<std::size_t>(Is), gu_work, [&](std::size_t i_begin, std::size_t i_end) {
                std::vector<double> g_row(static_cast<std::size_t>(H));
                std::vector<double> u_row(static_cast<std::size_t>(H));
                for (std::size_t iu = i_begin; iu < i_end; ++iu) {
                    const auto i = static_cast<std::int32_t>(iu);
                    decode_moe_matrix_row_f64(*shared.gate_up, 0, i, g_row.data());
                    decode_moe_matrix_row_f64(*shared.gate_up, 0, Is + i, u_row.data());
                    for (std::size_t k = 0; k < cnt; ++k) {
                        const double* x_row =
                            x_f64.data() + static_cast<std::size_t>(valid_tokens[k]) *
                                               static_cast<std::size_t>(H);
                        double gate = 0.0;
                        double up   = 0.0;
                        for (std::int32_t h = 0; h < H; ++h) {
                            gate += g_row[static_cast<std::size_t>(h)] * x_row[h];
                            up += u_row[static_cast<std::size_t>(h)] * x_row[h];
                        }
                        mid_sh[k * static_cast<std::size_t>(Is) + iu] =
                            eval_moe_activation_f64(shared.activation, gate, up);
                    }
                }
            });

        const std::size_t dn_work =
            cnt * static_cast<std::size_t>(H) * static_cast<std::size_t>(Is);
        parallel_for_range(
            static_cast<std::size_t>(H), dn_work, [&](std::size_t h_begin, std::size_t h_end) {
                std::vector<double> d_row(static_cast<std::size_t>(Is));
                for (std::size_t hu = h_begin; hu < h_end; ++hu) {
                    const auto h = static_cast<std::int32_t>(hu);
                    decode_moe_matrix_row_f64(*shared.down, 0, h, d_row.data());
                    for (std::size_t k = 0; k < cnt; ++k) {
                        const std::int32_t t = valid_tokens[k];
                        const double coeff   = (shared.kind == SharedExpertKind::Scaled)
                                                   ? static_cast<double>(shared.coefficients[t])
                                                   : 1.0;
                        const double* m_row  = mid_sh.data() + k * static_cast<std::size_t>(Is);
                        double acc           = 0.0;
                        for (std::int32_t i = 0; i < Is; ++i) {
                            acc += d_row[static_cast<std::size_t>(i)] * m_row[i];
                        }
                        out_f64[static_cast<std::size_t>(t) * static_cast<std::size_t>(H) + hu] +=
                            coeff * acc;
                    }
                }
            });
    }
}

float decode_exl3_mul1_code_f32(std::uint16_t code) noexcept {
    // Bit-exact CPU mirror of ExLlamaV3 codebook.cuh decode_3inst<2> (mul1).
    const std::uint32_t x = static_cast<std::uint32_t>(code) * 0x83DCD12DU;
    const std::uint32_t byte_sum =
        (x & 0xFFU) + ((x >> 8) & 0xFFU) + ((x >> 16) & 0xFFU) + ((x >> 24) & 0xFFU);
    const auto h_bits = static_cast<std::uint16_t>(0x6400U + byte_sum);
    const float h     = fp16_bits_to_float(h_bits);
    const float k_inv = fp16_bits_to_float(0x1EEEU);
    const float k_b   = fp16_bits_to_float(0xC931U);
    return std::fma(h, k_inv, k_b);
}

void decode_exl3_mul1_tile_f64(const std::uint16_t* tile_words, int bits, double* out_16x16) {
    if (bits < 1 || bits > 8) {
        throw std::invalid_argument("decode_exl3_mul1_tile_f64: bits must be in [1, 8]");
    }
    const int words_u32 = (bits * 256) / 32;
    std::vector<std::uint32_t> ptr(static_cast<std::size_t>(words_u32));
    for (int w = 0; w < words_u32; ++w) {
        ptr[static_cast<std::size_t>(w)] =
            static_cast<std::uint32_t>(tile_words[2 * w]) |
            (static_cast<std::uint32_t>(tile_words[2 * w + 1]) << 16);
    }
    // Exact bit extraction (exl3_dq.cuh dq<bits,2>) + tensor-core lane->(r,c) unshuffle (reconstruct.cu).
    for (int lane = 0; lane < 32; ++lane) {
        for (int j = 0; j < 8; ++j) {
            const int t_offset = lane * 8 + j;
            const int b0       = t_offset * bits + bits - 16 + 256 * bits;
            const int b1       = b0 + 16;
            const int i0       = b0 / 32;
            const int i1       = (b1 - 1) / 32;
            const int s0       = (i1 + 1) * 32 - b1;
            const std::uint32_t a = ptr[static_cast<std::size_t>(i0 % words_u32)];
            const std::uint32_t b = ptr[static_cast<std::size_t>(i1 % words_u32)];
            const std::uint64_t merged =
                (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
            const auto code = static_cast<std::uint16_t>((merged >> s0) & 0xFFFFU);
            const int r     = ((lane & 3) << 1) + (((j >> 1) & 1) << 3) + (j & 1);
            const int c     = ((lane >> 3) << 1) + ((lane >> 2) & 1) + ((j >> 2) << 3);
            out_16x16[r * 16 + c] = static_cast<double>(decode_exl3_mul1_code_f32(code));
        }
    }
}

void fwht_128_blocks_f64(std::span<double> values) {
    if ((values.size() % 128ULL) != 0ULL) {
        throw std::invalid_argument("fwht_128_blocks_f64: length must be a multiple of 128");
    }
    const double inv_sqrt_128 = 1.0 / std::sqrt(128.0);
    for (std::size_t base = 0; base < values.size(); base += 128ULL) {
        for (std::size_t stride = 1; stride < 128ULL; stride <<= 1) {
            for (std::size_t i = 0; i < 128ULL; i += (stride << 1)) {
                for (std::size_t j = 0; j < stride; ++j) {
                    const double u            = values[base + i + j];
                    const double v            = values[base + i + j + stride];
                    values[base + i + j]          = u + v;
                    values[base + i + j + stride] = u - v;
                }
            }
        }
        for (std::size_t i = 0; i < 128ULL; ++i) { values[base + i] *= inv_sqrt_128; }
    }
}

void decode_exl3_matrix_f64(const std::uint16_t* trellis, const std::uint16_t* suh_fp16,
                            const std::uint16_t* svh_fp16, std::int32_t k_dim, std::int32_t n_dim,
                            int bits, QuantLayout layout, std::vector<double>& out_kn_f64) {
    if (k_dim <= 0 || n_dim <= 0 || (k_dim % 128) != 0 || (n_dim % 128) != 0) {
        throw std::invalid_argument("decode_exl3_matrix_f64: k_dim and n_dim must be multiples of 128");
    }
    if (layout != QuantLayout::Exl3TileKMajor && layout != QuantLayout::Exl3TileNMajor) {
        throw std::invalid_argument("decode_exl3_matrix_f64: invalid EXL3 QuantLayout");
    }
    const auto K        = static_cast<std::size_t>(k_dim);
    const auto N        = static_cast<std::size_t>(n_dim);
    const auto k_tiles  = K / 16ULL;
    const auto n_tiles  = N / 16ULL;
    const auto tile_u16 = static_cast<std::size_t>(16 * bits);
    out_kn_f64.assign(K * N, 0.0);

    double tile[256]{};
    for (std::size_t kt = 0; kt < k_tiles; ++kt) {
        for (std::size_t nt = 0; nt < n_tiles; ++nt) {
            const std::size_t tile_idx =
                (layout == QuantLayout::Exl3TileKMajor) ? (kt * n_tiles + nt) : (nt * k_tiles + kt);
            decode_exl3_mul1_tile_f64(trellis + tile_idx * tile_u16, bits, tile);
            for (std::size_t r = 0; r < 16ULL; ++r) {
                for (std::size_t c = 0; c < 16ULL; ++c) {
                    out_kn_f64[(kt * 16ULL + r) * N + (nt * 16ULL + c)] = tile[r * 16ULL + c];
                }
            }
        }
    }

    // Apply H_128 along N (rows)
    for (std::size_t r = 0; r < K; ++r) {
        fwht_128_blocks_f64(std::span<double>(out_kn_f64.data() + r * N, N));
    }
    // Apply H_128 along K (columns)
    std::vector<double> col_buf(K);
    for (std::size_t c = 0; c < N; ++c) {
        for (std::size_t r = 0; r < K; ++r) { col_buf[r] = out_kn_f64[r * N + c]; }
        fwht_128_blocks_f64(col_buf);
        for (std::size_t r = 0; r < K; ++r) { out_kn_f64[r * N + c] = col_buf[r]; }
    }
    // Apply diag(suh) on K and diag(svh) on N
    for (std::size_t r = 0; r < K; ++r) {
        const double su = suh_fp16 ? static_cast<double>(fp16_bits_to_float(suh_fp16[r])) : 1.0;
        for (std::size_t c = 0; c < N; ++c) {
            const double sv = svh_fp16 ? static_cast<double>(fp16_bits_to_float(svh_fp16[c])) : 1.0;
            out_kn_f64[r * N + c] *= su * sv;
        }
    }
}

} // namespace ninfer::ops::common
