#include "common/testing/attention/kpool_mla_reference.h"
#include "common/testing/linear/reference.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace ninfer::ops::common {
namespace {
using Word = std::uint16_t;
using Byte = std::uint8_t;
using Vec  = std::vector<double>;

Word bf(double x) { return float_to_bf16_bits_rn(static_cast<float>(x)); }

double f(Word x) { return bf16_bits_to_float(x); }

Word* words(const Tensor& t) { return static_cast<Word*>(t.data); }

int integer(const Tensor& t, int i) { return static_cast<const int*>(t.data)[i]; }

double gain(const Tensor& t, int d) {
    return t.dtype == DType::FP32 ? static_cast<float*>(t.data)[d] : f(words(t)[d]);
}

Word* state(const KpoolTailStateView& t, int b, unsigned layer, int kind, bool source) {
    const auto& a     = t.state;
    const auto& field = kind ? t.raw_gates_field : t.raw_keys_field;
    const auto off =
        static_cast<const std::int64_t*>((source ? a.src_offsets : a.dst_offsets).data)[b];
    if (off < 0) return nullptr;
    return reinterpret_cast<Word*>(a.arena_base.data + off + field.offset_bytes +
                                   field.layer_stride_bytes * layer);
}

Byte* plane(const PagedKvTrackView& t, int row, int position, unsigned l, int k) {
    const auto& p   = t.planes[k];
    const auto page = static_cast<const unsigned*>(
        t.page_table.data)[row * t.max_pages_per_seq + position / t.block_tokens];
    return reinterpret_cast<Byte*>(t.arena_base.data) + std::size_t(page) * 256 + p.offset_bytes +
           l * p.layer_stride_bytes;
}

Byte encode(double x) {
    static const auto levels = []() {
        std::array<double, 127> values{};
        for (int i = 0; i < 127; ++i) values[i] = fp8_e4m3fn_to_float(i);
        return values;
    }();
    const double v = std::abs(x);
    int i          = std::lower_bound(levels.begin(), levels.end(), v) - levels.begin();
    if (i == 127)
        i = 126;
    else if (i &&
             (v - levels[i - 1] < levels[i] - v || (v - levels[i - 1] == levels[i] - v && i % 2)))
        --i;
    return i | (std::signbit(x) ? 128 : 0);
}

void write_row(const PagedKvTrackView& t, int row, int position, unsigned l, int pool,
               const Vec& x) {
    const int dim = x.size(), offset = (position % t.block_tokens) / pool * dim;
    auto* dst = plane(t, row, position, l, 0);
    if (t.planes[0].dtype == DType::BF16) {
        for (int i = 0; i < dim; ++i) reinterpret_cast<Word*>(dst)[offset + i] = bf(x[i]);
    } else {
        auto* scales = plane(t, row, position, l, 1);
        for (int start = 0; start < dim; start += 128) {
            double m = 0;
            for (int j = start; j < start + 128; ++j) m = std::max(m, std::abs(x[j]));
            int e = m ? std::max(-127, int(std::ceil(std::log2(m / 448)))) : 0;
            scales[(offset + start) / 128] = 127 + e;
            for (int j = start; j < start + 128; ++j)
                dst[offset + j] = encode(std::ldexp(x[j], -e));
        }
    }
}

Vec normalize(const Word* x, int n, const Tensor& scale, double eps, const Tensor* bias = nullptr) {
    Vec v(n);
    std::transform(x, x + n, v.begin(), f);
    const double mean = bias ? std::accumulate(v.begin(), v.end(), 0.) / n : 0;
    for (auto& a : v) a -= mean;
    const double inv =
        1 / std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.) / n + eps);
    for (int j = 0; j < n; j++) v[j] = v[j] * inv * gain(scale, j) + (bias ? gain(*bias, j) : 0);
    return v;
}

struct Seq {
    int first, n, live;
};

Seq sequence(KpoolReferenceBatch b, int row) {
    if (!b.cu_seqlens.empty()) {
        const int first = b.cu_seqlens[row], n = b.cu_seqlens[row + 1] - first;
        return {first, n, n};
    }
    const int n = b.positions.size() / b.rows.size();
    return {row * n, n, b.valid.empty() ? n : b.valid[row]};
}
} // namespace

void reference_kpool_prepare_f64(KpoolReferenceBatch batch, const KpoolMlaPrepareInput& i,
                                 const KpoolMlaPrepareParams& p, const KpoolTailStateView& before,
                                 const KpoolTailStateView& after, const PagedKvTrackView& latent,
                                 const PagedKvTrackView& index, unsigned layer,
                                 KpoolRawRecordWriteView records, KpoolMlaPrepareOutput& out) {
    const int pool = p.pool_ape.ne[1];
    for (int b = 0; b < int(batch.rows.size()); ++b) {
        const auto [first, n, live] = sequence(batch, b);
        std::array<Word, 512> keys{}, gates{};
        for (int t = 0; t < n; ++t) {
            const int m = first + t;
            if (i.head_coeff_raw.data)
                for (int h = 0; h < 32; ++h)
                    static_cast<float*>(out.head_coeff.data)[m * 32 + h] =
                        t < live ? f(words(i.head_coeff_raw)[m * 32 + h]) : 0;
            if (i.query_raw.data) {
                auto q = t < live ? normalize(words(i.query_raw) + m * 1536, 1536, p.query_norm,
                                              p.rms_epsilon)
                                  : Vec(1536);
                std::transform(q.begin(), q.end(), words(out.query_lowrank) + m * 1536, bf);
            }
            if (t >= live) continue;
            const int pos = batch.positions[m], r = pos % pool;
            if (!t && r) {
                for (int k = 0; k < 2; ++k)
                    if (auto* old = state(before, b, before.layer_idx, k, true))
                        std::copy_n(old, r * 128, (k ? gates : keys).begin());
            }
            write_row(latent, batch.rows[b], pos, layer, 1,
                      normalize(words(i.latent_raw) + m * 512, 512, p.latent_norm, p.rms_epsilon));
            auto raw = normalize(words(i.index_key_raw) + m * 128, 128, p.index_norm,
                                 p.index_epsilon, &p.index_bias);
            for (int d = 0; d < 128; d++) {
                keys[r * 128 + d]  = bf(raw[d]);
                gates[r * 128 + d] = words(i.pool_gate_raw)[m * 128 + d];
                if (records.raw_keys.data) {
                    const int col = batch.cu_seqlens.empty() ? b * records.raw_keys.ne[1] +
                                                                   integer(records.offsets, b) + t
                                                             : m;
                    words(records.raw_keys)[col * 128 + d]  = keys[r * 128 + d];
                    words(records.raw_gates)[col * 128 + d] = gates[r * 128 + d];
                }
            }
            if (r == pool - 1) {
                Vec pooled(128);
                for (int d = 0; d < 128; ++d) {
                    double logits[4];
                    for (int j = 0; j < pool; ++j)
                        logits[j] = f(gates[j * 128 + d]) + f(words(p.pool_ape)[j * 128 + d]);
                    double max = *std::max_element(logits, logits + pool), sum = 0;
                    for (int j = 0; j < pool; ++j) {
                        const double w = std::exp(logits[j] - max);
                        sum += w;
                        pooled[d] += w * f(keys[j * 128 + d]);
                    }
                    pooled[d] /= sum;
                }
                if (p.index_hadamard && index.planes[0].dtype == DType::FP8_E4M3FN) {
                    Vec rotated(128);
                    for (unsigned j = 0; j < 128; ++j)
                        for (unsigned k = 0; k < 128; ++k)
                            rotated[j] +=
                                (std::popcount(j & k) % 2 ? -1 : 1) * pooled[k] / std::sqrt(128.);
                    pooled.swap(rotated);
                }
                write_row(index, batch.rows[b], pos - r, layer, pool, pooled);
                keys.fill(0);
                gates.fill(0);
            }
        }
        if (live && pool == 4 && !records.raw_keys.data) {
            std::copy_n(keys.begin(), 384, state(after, b, after.layer_idx, 0, false));
            std::copy_n(gates.begin(), 384, state(after, b, after.layer_idx, 1, false));
        }
    }
}

void reference_kpool_extract(const KpoolTailStateView& before, const KpoolRawRecordReadView& r,
                             std::span<const int> accepted, const KpoolTailStateView& after,
                             std::span<const int> live, const RaggedBatchView* ragged) {
    const int layer_axis = ragged && r.raw_keys.ne[2] > 1 ? 2 : 3;
    const int rows       = ragged ? ragged->num_seqs : int(accepted.size());
    for (int b = 0; b < rows; ++b) {
        const int start = ragged ? integer(ragged->cu_seqlens, b) : 0;
        const int n     = ragged ? integer(ragged->cu_seqlens, b + 1) - start : accepted[b];
        if (!n || (!live.empty() && !live[b])) continue;
        const int f = ragged ? integer(ragged->positions, start) : integer(r.base_positions, b);
        for (int l = 0; l < r.raw_keys.ne[layer_axis]; ++l)
            for (int k = 0; k < 2; ++k) {
                const auto& t = k ? r.raw_gates : r.raw_keys;
                std::array<Word, 384> buf{};
                if (auto* old = state(before, b, l, k, true))
                    std::copy_n(old, (f % 4) * 128, buf.begin());
                for (int j = 0; j < n; ++j) {
                    const int slot = (f + j) % 4;
                    if (slot == 3)
                        buf.fill(0);
                    else
                        std::copy_n(words(t) + ((start + j) * t.nb[1] + (ragged ? 0 : b * t.nb[2]) +
                                                l * t.nb[layer_axis]) /
                                                   2,
                                    128, buf.begin() + 128 * slot);
                }
                std::copy(buf.begin(), buf.end(), state(after, b, l, k, false));
            }
    }
}

void reference_kpool_sparse_f64(KpoolReferenceBatch batch, const Tensor& q,
                                const KpoolMlaFactors& factors, const PagedKvTrackView& latent,
                                unsigned layer, const SparseBlockSelection& s,
                                std::span<const int> rows, KpoolMlaGeometry g, double scale,
                                std::span<double> out, std::span<double> lse,
                                std::span<const int> columns, std::span<const int> heads) {
    const int dim = g.latent_dim, pool = g.block_tokens;
    if (!scale) scale = 1 / std::sqrt(g.query_dim);
    auto decode = [&](const Weight& w, int r, double* dst) {
        decode_weight_row_f64({w.qtype, w.layout, w.n, w.k, w.k, w.qdata, nullptr, w.scales}, r,
                              dst);
    };
    for (int b = 0; b < int(batch.rows.size()); ++b) {
        const auto [first, n, live] = sequence(batch, b);
        for (int t = 0; t < n; ++t) {
            const int m = first + t;
            if (!columns.empty() && std::find(columns.begin(), columns.end(), m) == columns.end())
                continue;
            std::vector<int> set;
            if (t < live) {
                const int row = rows.empty() ? m : rows[m];
                const int end =
                    s.selection_end.data ? integer(s.selection_end, row) : batch.positions[m] + 1;
                for (int i = 0; i < integer(s.block_counts, row); ++i) {
                    const int base = pool * integer(s.block_ids, row * g.selected_blocks + i);
                    for (int j = 0; j < pool; ++j) set.push_back(base + j);
                }
                for (int i = end - end % pool; i < end; ++i) set.push_back(i);
            }
            Vec c(set.size() * dim);
            for (std::size_t j = 0; j < set.size(); ++j) {
                const int p = set[j], off = (p % latent.block_tokens) * dim;
                auto* x  = plane(latent, batch.rows[b], p, layer, 0);
                auto* sc = latent.planes[0].dtype == DType::BF16
                               ? nullptr
                               : plane(latent, batch.rows[b], p, layer, 1);
                for (int d = 0; d < dim; ++d)
                    c[j * dim + d] =
                        sc ? fp8_e4m3fn_to_float(x[off + d]) * ue8m0_to_float(sc[(off + d) / 128])
                           : f(reinterpret_cast<Word*>(x)[off + d]);
            }
            for (int h = 0; h < g.query_heads; ++h) {
                if (!heads.empty() && std::find(heads.begin(), heads.end(), h) == heads.end())
                    continue;
                const int idx = m * g.query_heads + h;
                if (set.empty()) {
                    std::fill_n(out.data() + idx * g.value_dim, g.value_dim, 0.);
                    if (!lse.empty()) lse[idx] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                Vec x(dim), w(dim), u(dim), scores(set.size());
                for (int k = 0; k < g.query_dim; ++k) {
                    decode(factors.key_up, h * g.query_dim + k, w.data());
                    for (int d = 0; d < dim; ++d) x[d] += w[d] * f(words(q)[idx * g.query_dim + k]);
                }
                for (std::size_t j = 0; j < set.size(); ++j)
                    scores[j] =
                        scale * std::inner_product(x.begin(), x.end(), c.begin() + j * dim, 0.);
                const double mx = *std::max_element(scores.begin(), scores.end());
                double sum      = 0;
                for (std::size_t j = 0; j < set.size(); ++j) {
                    const double p = std::exp(scores[j] - mx);
                    sum += p;
                    for (int d = 0; d < dim; ++d) u[d] += p * c[j * dim + d];
                }
                if (!lse.empty()) lse[idx] = mx + std::log(sum);
                for (int k = 0; k < g.value_dim; ++k) {
                    decode(factors.value_up, h * g.value_dim + k, w.data());
                    out[idx * g.value_dim + k] =
                        std::inner_product(w.begin(), w.end(), u.begin(), 0.) / sum;
                }
            }
        }
    }
}
} // namespace ninfer::ops::common
