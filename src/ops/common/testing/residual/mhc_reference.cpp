#include "common/testing/residual/mhc_reference.h"
#include "common/testing/linear/reference.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ninfer::ops::common {
namespace {
double parameter(const Tensor& t, int i) {
    if (t.dtype == DType::FP32) return static_cast<const float*>(t.data)[i];
    return bf16_bits_to_float(static_cast<const std::uint16_t*>(t.data)[i]);
}

void normalize(std::span<const double> x, const Tensor& gamma, double eps, double* out) {
    const double sum = std::inner_product(x.begin(), x.end(), x.begin(), 0.);
    const double inv = 1. / std::sqrt(sum / x.size() + eps);
    for (std::size_t i = 0; i < x.size(); ++i)
        out[i] = parameter(gamma, static_cast<int>(i)) * x[i] * inv;
}

void sinkhorn(double* c, int s, double eps, int iterations) {
    for (int i = 0; i < s; ++i) {
        auto* row        = c + i * s;
        const double max = *std::max_element(row, row + s);
        for (int j = 0; j < s; ++j) row[j] = std::exp(row[j] - max);
        const double sum = std::accumulate(row, row + s, 0.);
        for (int j = 0; j < s; ++j) row[j] = row[j] / sum + eps;
    }
    auto balance = [&](int major, int minor) {
        for (int a = 0; a < s; ++a) {
            double sum = eps;
            for (int b = 0; b < s; ++b) sum += c[a * major + b * minor];
            for (int b = 0; b < s; ++b) c[a * major + b * minor] /= sum;
        }
    };
    balance(1, s);
    for (int it = 1; it < iterations; ++it) {
        balance(s, 1);
        balance(1, s);
    }
}
} // namespace

MhcReferencePre reference_mhc_pre_f64(MhcGeometry g, std::span<const std::uint16_t> residual,
                                      const MhcPreWeights& w, const MhcParams& p,
                                      std::span<const float> external_pre_mix) {
    const int s = g.streams, h = g.hidden, k = g.residual_width(), rows = g.projection_rows();
    const std::size_t count = residual.size() / k;
    MhcReferencePre r;
    r.pre.resize(count * s);
    r.post.resize(count * s);
    r.mix.resize(count * s * s);
    r.block_input.resize(count * h);
    std::vector<double> x(k), v(h), z(rows), projection(std::size_t(rows) * k);
    std::transform(static_cast<const std::uint16_t*>(w.projection.qdata),
                   static_cast<const std::uint16_t*>(w.projection.qdata) + projection.size(),
                   projection.begin(), bf16_bits_to_float);
    const bool use_external = !external_pre_mix.empty();
    for (std::size_t m = 0; m < count; ++m) {
        std::transform(residual.data() + m * k, residual.data() + (m + 1) * k, x.begin(),
                       bf16_bits_to_float);
        const double inv =
            1. /
            std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.) / k + p.coeff_epsilon);
        for (int a = 0; a < rows; ++a) {
            const double dot =
                std::inner_product(x.begin(), x.end(), projection.data() + std::size_t(a) * k, 0.);
            z[a] = parameter(w.base, a) + parameter(w.scale, std::min(2, a / s)) * inv * dot;
        }
        std::fill(v.begin(), v.end(), 0.);
        for (int i = 0; i < s; ++i) {
            const double gate = 1. / (1. + std::exp(-z[i])) + p.pre_epsilon;
            r.pre[m * s + i]  = gate;
            r.post[m * s + i] = p.post_multiplier / (1. + std::exp(-z[s + i]));
            const double collapse_w =
                use_external ? static_cast<double>(external_pre_mix[m * s + i]) : gate;
            for (int d = 0; d < h; ++d) v[d] += collapse_w * x[i * h + d];
        }
        if (p.round_pre_collapse_to_bf16) {
            for (int d = 0; d < h; ++d) {
                v[d] = static_cast<double>(
                    bf16_bits_to_float(float_to_bf16_bits_rn(static_cast<float>(v[d]))));
            }
        }
        auto* matrix = r.mix.data() + m * s * s;
        std::copy(z.begin() + 2 * s, z.end(), matrix);
        sinkhorn(matrix, s, p.sinkhorn_epsilon, p.sinkhorn_iters);
        normalize(v, w.gamma, p.branch_epsilon, r.block_input.data() + m * h);
    }
    return r;
}

std::vector<std::uint16_t> reference_mhc_expand(MhcGeometry g, std::span<const std::uint16_t> x) {
    std::vector<std::uint16_t> y(x.size() * g.streams);
    for (std::size_t i = 0; i < y.size(); i += g.hidden)
        std::copy_n(x.data() + (i / g.residual_width()) * g.hidden, g.hidden, y.data() + i);
    return y;
}

MhcReferencePost reference_mhc_post_f64(MhcGeometry g, std::span<const std::uint16_t> residual,
                                        std::span<const std::uint16_t> block,
                                        std::span<const float> q, std::span<const float> c,
                                        const Tensor& gamma, float eps, const Tensor* tap,
                                        std::span<const float> collapse_pre_mix,
                                        bool round_collapse_to_bf16,
                                        std::span<const std::uint16_t> aux) {
    const int s = g.streams, h = g.hidden;
    const bool use_collapse = !collapse_pre_mix.empty();
    MhcReferencePost r;
    r.residual.resize(residual.size());
    r.hidden.resize(block.size());
    r.collapsed_pre_norm.resize(block.size());
    std::vector<double> collapsed(h);
    for (std::size_t m = 0; m < block.size() / h; ++m) {
        for (int d = 0; d < h; ++d) {
            float y = bf16_bits_to_float(block[m * h + d]);
            if (!aux.empty()) y += bf16_bits_to_float(aux[m * h + d]);
            double mean_sum     = 0;
            double weighted_sum = 0;
            float collapse_f32  = 0;
            for (int j = 0; j < s; ++j) {
                double v = double(q[m * s + j]) * y;
                for (int i = 0; i < s; ++i)
                    v += double(c[(m * s + i) * s + j]) *
                         bf16_bits_to_float(residual[(m * s + i) * h + d]);
                auto word                       = float_to_bf16_bits_rn(static_cast<float>(v));
                r.residual[(m * s + j) * h + d] = word;
                const double wf                 = bf16_bits_to_float(word);
                mean_sum += wf;
                if (use_collapse) {
                    const float weight = collapse_pre_mix[m * s + j];
                    weighted_sum += double(weight) * wf;
                    // The exported BF16 rounds the FP32 inner product. An FP64
                    // sum can fall on the other side of an exact BF16 midpoint.
                    collapse_f32 = std::fma(weight, static_cast<float>(wf), collapse_f32);
                }
            }
            const double val = use_collapse ? weighted_sum : (mean_sum / s);
            const auto bf_w = float_to_bf16_bits_rn(use_collapse ? collapse_f32 : static_cast<float>(val));
            r.collapsed_pre_norm[m * h + d] = bf_w;
            collapsed[d] =
                round_collapse_to_bf16 ? static_cast<double>(bf16_bits_to_float(bf_w)) : val;
            if (tap && tap->data) {
                auto* col = static_cast<std::byte*>(tap->data) + (m % tap->ne[1]) * tap->nb[1] +
                            (m / tap->ne[1]) * tap->nb[2];
                reinterpret_cast<std::uint16_t*>(col)[d] =
                    float_to_bf16_bits_rn(static_cast<float>(mean_sum / s));
            }
        }
        normalize(collapsed, gamma, eps, r.hidden.data() + m * h);
    }
    return r;
}
} // namespace ninfer::ops::common
