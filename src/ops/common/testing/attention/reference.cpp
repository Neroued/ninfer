#include "common/testing/attention/reference.h"
#include "common/testing/parallel_for.h"

#include "common/quant/nvfp4.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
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

// Exact FP8 E4M3FN encoding matching GPU __nv_cvt_float_to_fp8(__NV_SATFINITE, __NV_E4M3).
std::uint8_t float_to_fp8_e4m3fn_rn(float val) noexcept {
    if (std::isnan(val)) { return 0x7FU; }
    const std::uint8_t sign = std::signbit(val) ? 0x80U : 0x00U;
    const float a           = std::fabs(val);
    if (a >= 448.0F) { return static_cast<std::uint8_t>(sign | 0x7EU); }
    std::uint32_t raw = 0;
    if (a < 0.015625F) {
        const float scaled = a * 512.0F;
        raw                = static_cast<std::uint32_t>(scaled);
        const float frac   = scaled - static_cast<float>(raw);
        if (frac > 0.5F || (frac == 0.5F && (raw & 1U) != 0U)) { ++raw; }
    } else {
        const auto u                = std::bit_cast<std::uint32_t>(a);
        const std::uint32_t exp_fp8 = ((u >> 23) & 0xFFU) - 120U;
        const std::uint32_t mant    = (u >> 20) & 7U;
        raw                         = (exp_fp8 << 3) | mant;
        const std::uint32_t rem     = u & 0xFFFFFU;
        if (rem > 0x80000U || (rem == 0x80000U && (raw & 1U) != 0U)) { ++raw; }
        if (raw > 0x7EU) { raw = 0x7EU; }
    }
    return static_cast<std::uint8_t>(sign | raw);
}

std::uint8_t float_to_fp4_e2m1_rn(float val) noexcept {
    constexpr float kLevels[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const std::uint8_t sign    = std::signbit(val) ? 0x08U : 0x00U;
    const float a              = std::fabs(val);
    std::uint8_t best          = 0;
    float best_diff            = a;
    for (std::uint8_t i = 1; i < 8; ++i) {
        const float diff = std::fabs(a - kLevels[i]);
        if (diff < best_diff || (diff == best_diff && (i & 1U) == 0U && (best & 1U) == 1U)) {
            best_diff = diff;
            best      = i;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

std::uint8_t fp8_ue8m0_scale_cpu(float amax) noexcept {
    if (amax == 0.0F) { return 127U; }
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(amax);
    const int exp = std::max(0, static_cast<int>(bits >> 23) - 8 +
                                    static_cast<int>((bits & 0x7fffffU) > 0x600000U));
    return static_cast<std::uint8_t>(exp);
}

void attend_one_query_row(const double* q_row, std::int32_t head_dim, std::int32_t num_keys,
                          const double* k_rows, const double* v_rows, double scale,
                          double logit_softcap, bool has_sink, double sink_logit,
                          bool apply_inv_hadamard, const std::uint16_t* gate_row,
                          double* out_row, double* out_lse) {
    if (num_keys <= 0) {
        for (std::int32_t d = 0; d < head_dim; ++d) { out_row[d] = 0.0; }
        if (out_lse != nullptr) {
            *out_lse = has_sink ? sink_logit : -std::numeric_limits<double>::infinity();
        }
        return;
    }

    std::vector<double> scores(static_cast<std::size_t>(num_keys));
    double max_s = has_sink ? sink_logit : -std::numeric_limits<double>::infinity();
    for (std::int32_t j = 0; j < num_keys; ++j) {
        const double* kj = k_rows + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
        double dot       = 0.0;
        for (std::int32_t d = 0; d < head_dim; ++d) { dot += q_row[d] * kj[d]; }
        double s = dot * scale;
        if (logit_softcap > 0.0) { s = logit_softcap * std::tanh(s / logit_softcap); }
        scores[static_cast<std::size_t>(j)] = s;
        if (s > max_s) { max_s = s; }
    }

    double sum_exp = has_sink ? std::exp(sink_logit - max_s) : 0.0;
    for (std::int32_t d = 0; d < head_dim; ++d) { out_row[d] = 0.0; }
    for (std::int32_t j = 0; j < num_keys; ++j) {
        const double w = std::exp(scores[static_cast<std::size_t>(j)] - max_s);
        sum_exp += w;
        const double* vj = v_rows + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
        for (std::int32_t d = 0; d < head_dim; ++d) { out_row[d] += w * vj[d]; }
    }

    const double inv_sum = sum_exp > 0.0 ? (1.0 / sum_exp) : 0.0;
    for (std::int32_t d = 0; d < head_dim; ++d) { out_row[d] *= inv_sum; }
    if (apply_inv_hadamard) { reference_hadamard_d256_f64(out_row); }
    if (gate_row != nullptr) {
        for (std::int32_t d = 0; d < head_dim; ++d) {
            out_row[d] *= sigmoid_f64(static_cast<double>(bf16_bits_to_float(gate_row[d])));
        }
    }
    if (out_lse != nullptr) { *out_lse = max_s + std::log(sum_exp); }
}

} // namespace

void reference_hadamard_d256_f64(double* vec256) noexcept {
    for (int span = 1; span < 256; span <<= 1) {
        for (int base = 0; base < 256; base += 2 * span) {
            for (int i = 0; i < span; ++i) {
                const double lo = vec256[base + i];
                const double hi = vec256[base + i + span];
                vec256[base + i]        = lo + hi;
                vec256[base + i + span] = lo - hi;
            }
        }
    }
    constexpr double kScale = 1.0 / 16.0; // 1 / sqrt(256)
    for (int i = 0; i < 256; ++i) { vec256[i] *= kScale; }
}

std::uint16_t float_to_fp16_bits_rn(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::uint32_t exp  = (bits >> 23) & 0xFFU;
    const std::uint32_t frac = bits & 0x7FFFFFU;
    if (exp == 0xFFU) {
        return static_cast<std::uint16_t>(sign | 0x7C00U | (frac ? 0x0200U : 0U));
    }
    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7C00U); }
    if (new_exp <= 0) {
        if (new_exp < -10) { return sign; }
        const std::uint32_t mant  = (frac | 0x800000U);
        const int shift           = 14 - new_exp;
        const std::uint32_t half  = std::uint32_t{1} << (shift - 1);
        const std::uint32_t mask  = (std::uint32_t{1} << shift) - 1U;
        const std::uint32_t rem   = mant & mask;
        std::uint32_t rounded     = mant >> shift;
        if (rem > half || (rem == half && (rounded & 1U) != 0U)) { ++rounded; }
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t rem = frac & 0x1FFFU;
    std::uint32_t mant      = frac >> 13;
    if (rem > 0x1000U || (rem == 0x1000U && (mant & 1U) != 0U)) {
        ++mant;
        if (mant == 0x400U) {
            mant = 0;
            if (new_exp + 1 >= 31) { return static_cast<std::uint16_t>(sign | 0x7C00U); }
            return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>((new_exp + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(new_exp << 10) | mant);
}

void reference_kv_codec_roundtrip_f64(std::span<const std::uint16_t> src_bf16,
                                      context::KvQuantFormat quant, DType unquantized_dtype,
                                      bool apply_hadamard, std::vector<double>& decoded_f64) {
    const std::size_t d = src_bf16.size();
    decoded_f64.resize(d);
    for (std::size_t i = 0; i < d; ++i) {
        decoded_f64[i] = static_cast<double>(bf16_bits_to_float(src_bf16[i]));
    }
    if (apply_hadamard) {
        if (d != 256) { throw std::invalid_argument("reference_kv_codec_roundtrip_f64: Hadamard requires D=256"); }
        reference_hadamard_d256_f64(decoded_f64.data());
    }

    using Q = context::KvQuantFormat;
    if (quant == Q::None) {
        if (unquantized_dtype == DType::FP16) {
            for (std::size_t i = 0; i < d; ++i) {
                const std::uint16_t h = float_to_fp16_bits_rn(static_cast<float>(decoded_f64[i]));
                decoded_f64[i]        = static_cast<double>(fp16_bits_to_float(h));
            }
        } else {
            for (std::size_t i = 0; i < d; ++i) {
                const std::uint16_t b = float_to_bf16_bits_rn(static_cast<float>(decoded_f64[i]));
                decoded_f64[i]        = static_cast<double>(bf16_bits_to_float(b));
            }
        }
        return;
    }

    if (quant == Q::Int8Group64F16) {
        for (std::size_t g = 0; g < d; g += 64) {
            float amax = 0.0F;
            for (std::size_t i = 0; i < 64; ++i) {
                amax = std::max(amax, std::fabs(static_cast<float>(decoded_f64[g + i])));
            }
            const float raw_s     = amax > 0.0F ? (amax / 127.0F) : 0.0F;
            const std::uint16_t h = float_to_fp16_bits_rn(raw_s);
            const float scale     = fp16_bits_to_float(h);
            const float inv_s     = scale > 0.0F ? (1.0F / scale) : 0.0F;
            for (std::size_t i = 0; i < 64; ++i) {
                const float x   = static_cast<float>(decoded_f64[g + i]) * inv_s;
                const int q     = std::clamp(static_cast<int>(std::nearbyint(x)), -127, 127);
                decoded_f64[g + i] = static_cast<double>(q) * static_cast<double>(scale);
            }
        }
        return;
    }

    if (quant == Q::Fp8Group128Ue8m0) {
        for (std::size_t g = 0; g < d; g += 128) {
            float amax = 0.0F;
            for (std::size_t i = 0; i < 128; ++i) {
                amax = std::max(amax, std::fabs(static_cast<float>(decoded_f64[g + i])));
            }
            const std::uint8_t sc = fp8_ue8m0_scale_cpu(amax);
            const float scale     = ue8m0_to_float(sc);
            const float inv_s     = scale > 0.0F ? (1.0F / scale) : 0.0F;
            for (std::size_t i = 0; i < 128; ++i) {
                const std::uint8_t c =
                    float_to_fp8_e4m3fn_rn(static_cast<float>(decoded_f64[g + i]) * inv_s);
                decoded_f64[g + i] =
                    static_cast<double>(fp8_e4m3fn_to_float(c)) * static_cast<double>(scale);
            }
        }
        return;
    }

    if (quant == Q::Nvfp4Group16Ue4m3) {
        for (std::size_t g = 0; g < d; g += 16) {
            float amax = 0.0F;
            for (std::size_t i = 0; i < 16; ++i) {
                amax = std::max(amax, std::fabs(static_cast<float>(decoded_f64[g + i])));
            }
            const std::uint8_t sc =
                amax > 0.0F ? float_to_fp8_e4m3fn_rn(amax / 6.0F) : std::uint8_t{0};
            const float scale = fp8_e4m3fn_to_float(sc);
            const float inv_s = scale > 0.0F ? (1.0F / scale) : 0.0F;
            for (std::size_t i = 0; i < 16; ++i) {
                if (sc == 0U) {
                    decoded_f64[g + i] = 0.0;
                } else {
                    const std::uint8_t nib =
                        float_to_fp4_e2m1_rn(static_cast<float>(decoded_f64[g + i]) * inv_s);
                    decoded_f64[g + i] = static_cast<double>(nvfp4_tables.fp32[sc][nib]);
                }
            }
        }
        return;
    }
    throw std::invalid_argument("reference_kv_codec_roundtrip_f64: unsupported KvQuantFormat");
}

void reference_packed_attention_f64(std::span<const std::uint16_t> q, std::int64_t q_stride,
                                    std::span<const std::uint16_t> k, std::int64_t k_stride,
                                    std::span<const std::uint16_t> v, std::int64_t v_stride,
                                    std::span<const std::int32_t> cu_seqlens,
                                    AttentionHeadGeometry geometry, bool causal,
                                    const ReferenceAttentionModifiers& mods,
                                    std::vector<double>& out_f64, std::vector<double>* lse_f64) {
    const std::int32_t D   = geometry.head_dim;
    const std::int32_t Hq  = geometry.query_heads;
    const std::int32_t G   = geometry.group_size();
    const std::int32_t S   = static_cast<std::int32_t>(cu_seqlens.size()) - 1;
    const std::int32_t T   = cu_seqlens.back();
    const double scale     = mods.scale > 0.0F ? static_cast<double>(mods.scale)
                                               : (1.0 / std::sqrt(static_cast<double>(D)));
    out_f64.assign(static_cast<std::size_t>(D) * static_cast<std::size_t>(Hq) *
                       static_cast<std::size_t>(T),
                   0.0);
    if (lse_f64 != nullptr) {
        lse_f64->assign(static_cast<std::size_t>(Hq) * static_cast<std::size_t>(T), 0.0);
    }

    std::vector<double> q_row(static_cast<std::size_t>(D));
    std::vector<double> k_buf, v_buf;

    for (std::int32_t seg = 0; seg < S; ++seg) {
        const std::int32_t t0  = cu_seqlens[static_cast<std::size_t>(seg)];
        const std::int32_t t1  = cu_seqlens[static_cast<std::size_t>(seg + 1)];
        const std::int32_t len = t1 - t0;
        k_buf.resize(static_cast<std::size_t>(len) * static_cast<std::size_t>(D));
        v_buf.resize(static_cast<std::size_t>(len) * static_cast<std::size_t>(D));

        for (std::int32_t h = 0; h < Hq; ++h) {
            const std::int32_t kvh = h / G;
            for (std::int32_t j = 0; j < len; ++j) {
                const std::int64_t kb = static_cast<std::int64_t>(t0 + j) * k_stride +
                                        static_cast<std::int64_t>(kvh) * D;
                const std::int64_t vb = static_cast<std::int64_t>(t0 + j) * v_stride +
                                        static_cast<std::int64_t>(kvh) * D;
                for (std::int32_t d = 0; d < D; ++d) {
                    k_buf[static_cast<std::size_t>(j) * static_cast<std::size_t>(D) +
                          static_cast<std::size_t>(d)] =
                        static_cast<double>(bf16_bits_to_float(k[static_cast<std::size_t>(kb + d)]));
                    v_buf[static_cast<std::size_t>(j) * static_cast<std::size_t>(D) +
                          static_cast<std::size_t>(d)] =
                        static_cast<double>(bf16_bits_to_float(v[static_cast<std::size_t>(vb + d)]));
                }
            }
            const bool has_sink     = !mods.sinks.empty();
            const double sink_logit = has_sink ? mods.sinks[static_cast<std::size_t>(h)] : 0.0;
            for (std::int32_t i = 0; i < len; ++i) {
                const std::int32_t tok = t0 + i;
                const std::int64_t qb  = static_cast<std::int64_t>(tok) * q_stride +
                                        static_cast<std::int64_t>(h) * D;
                for (std::int32_t d = 0; d < D; ++d) {
                    q_row[static_cast<std::size_t>(d)] =
                        static_cast<double>(bf16_bits_to_float(q[static_cast<std::size_t>(qb + d)]));
                }
                const std::int32_t nkeys =
                    mods.causal_block_size > 0
                        ? std::min(len, ((i / mods.causal_block_size) + 1) * mods.causal_block_size)
                        : (causal ? (i + 1) : len);
                const std::size_t ob     = (static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hq) +
                                        static_cast<std::size_t>(h)) *
                                       static_cast<std::size_t>(D);
                const std::uint16_t* gate_ptr = mods.gate.empty() ? nullptr : (mods.gate.data() + ob);
                double* lse_ptr =
                    lse_f64 != nullptr
                        ? (lse_f64->data() + static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hq) +
                           static_cast<std::size_t>(h))
                        : nullptr;
                attend_one_query_row(q_row.data(), D, nkeys, k_buf.data(), v_buf.data(), scale,
                                     static_cast<double>(mods.logit_softcap), has_sink, sink_logit,
                                     false, gate_ptr, out_f64.data() + ob, lse_ptr);
            }
        }
    }
}

void reference_causal_sequence_f64(std::span<const std::uint16_t> q_seq_bf16,
                                   std::span<const std::int32_t> q_positions,
                                   std::int32_t valid_queries,
                                   std::span<const double> kv_k_decoded,
                                   std::span<const double> kv_v_decoded,
                                   std::int32_t kv_total_len, AttentionHeadGeometry geometry,
                                   std::uint32_t block_tokens, std::uint32_t cp_rank,
                                   std::uint32_t cp_size, const ReferenceAttentionModifiers& mods,
                                   std::vector<double>& out_f64, std::vector<double>* lse_f64) {
    const std::int32_t D   = geometry.head_dim;
    const std::int32_t Hq  = geometry.query_heads;
    const std::int32_t Hkv = geometry.kv_heads;
    const std::int32_t G   = geometry.group_size();
    const std::int32_t W   = static_cast<std::int32_t>(q_positions.size());
    const double scale     = mods.scale > 0.0F ? static_cast<double>(mods.scale)
                                               : (1.0 / std::sqrt(static_cast<double>(D)));
    out_f64.assign(static_cast<std::size_t>(D) * static_cast<std::size_t>(Hq) *
                       static_cast<std::size_t>(W),
                   0.0);
    if (lse_f64 != nullptr) {
        lse_f64->assign(static_cast<std::size_t>(Hq) * static_cast<std::size_t>(W),
                        -std::numeric_limits<double>::infinity());
    }

    const std::size_t causal_work = static_cast<std::size_t>(valid_queries) *
                                    static_cast<std::size_t>(Hq) *
                                    static_cast<std::size_t>(std::max(1, kv_total_len)) *
                                    static_cast<std::size_t>(D);
    parallel_for_range(
        static_cast<std::size_t>(valid_queries), causal_work,
        [&](std::size_t i_begin, std::size_t i_end) {
            std::vector<double> q_row(static_cast<std::size_t>(D));
            std::vector<double> vis_k, vis_v;
            for (std::size_t iu = i_begin; iu < i_end; ++iu) {
                const std::int32_t p_i   = q_positions[iu];
                const std::int32_t k_end = std::min(p_i + 1, kv_total_len);
                std::int32_t k_begin     = 0;
                if (mods.sliding_window > 0U &&
                    p_i + 1 > static_cast<std::int32_t>(mods.sliding_window)) {
                    k_begin = p_i + 1 - static_cast<std::int32_t>(mods.sliding_window);
                }

                for (std::int32_t h = 0; h < Hq; ++h) {
                    const std::int32_t kvh = h / G;
                    const std::size_t qb   = (iu * static_cast<std::size_t>(Hq) +
                                            static_cast<std::size_t>(h)) *
                                           static_cast<std::size_t>(D);
                    for (std::int32_t d = 0; d < D; ++d) {
                        q_row[static_cast<std::size_t>(d)] = static_cast<double>(
                            bf16_bits_to_float(q_seq_bf16[qb + static_cast<std::size_t>(d)]));
                    }
                    if (mods.hadamard_k) { reference_hadamard_d256_f64(q_row.data()); }

                    vis_k.clear();
                    vis_v.clear();
                    for (std::int32_t p = k_begin; p < k_end; ++p) {
                        if (cp_size > 1U) {
                            const std::uint32_t lpage = static_cast<std::uint32_t>(p) / block_tokens;
                            if ((lpage % cp_size) != cp_rank) { continue; }
                        }
                        const std::size_t src =
                            (static_cast<std::size_t>(p) * static_cast<std::size_t>(Hkv) +
                             static_cast<std::size_t>(kvh)) *
                            static_cast<std::size_t>(D);
                        vis_k.insert(vis_k.end(),
                                     kv_k_decoded.begin() + static_cast<std::ptrdiff_t>(src),
                                     kv_k_decoded.begin() +
                                         static_cast<std::ptrdiff_t>(src + static_cast<std::size_t>(D)));
                        vis_v.insert(vis_v.end(),
                                     kv_v_decoded.begin() + static_cast<std::ptrdiff_t>(src),
                                     kv_v_decoded.begin() +
                                         static_cast<std::ptrdiff_t>(src + static_cast<std::size_t>(D)));
                    }
                    const std::int32_t nkeys =
                        static_cast<std::int32_t>(vis_k.size() / static_cast<std::size_t>(D));
                    const bool has_sink     = !mods.sinks.empty();
                    const double sink_logit = has_sink ? mods.sinks[static_cast<std::size_t>(h)] : 0.0;
                    const std::uint16_t* gate_ptr =
                        mods.gate.empty() ? nullptr : (mods.gate.data() + qb);
                    double* lse_ptr =
                        lse_f64 != nullptr
                            ? (lse_f64->data() + iu * static_cast<std::size_t>(Hq) +
                               static_cast<std::size_t>(h))
                            : nullptr;
                    attend_one_query_row(q_row.data(), D, nkeys, vis_k.data(), vis_v.data(), scale,
                                         static_cast<double>(mods.logit_softcap), has_sink,
                                         sink_logit, mods.hadamard_v, gate_ptr, out_f64.data() + qb,
                                         lse_ptr);
                }
            }
        });
}

void reference_context_query_sequence_f64(
    std::span<const std::uint16_t> q_bf16, std::span<const std::uint16_t> qk_bf16,
    std::span<const std::uint16_t> qv_bf16, std::int32_t tokens, std::int32_t valid_columns,
    std::span<const std::uint16_t> ctx_k_bf16, std::span<const std::uint16_t> ctx_v_raw,
    bool ctx_v_is_f16, std::int32_t context_len, AttentionHeadGeometry geometry, bool causal,
    const ReferenceAttentionModifiers& mods, std::vector<double>& out_f64,
    std::vector<double>* lse_f64) {
    const std::int32_t D   = geometry.head_dim;
    const std::int32_t Hq  = geometry.query_heads;
    const std::int32_t Hkv = geometry.kv_heads;
    const std::int32_t G   = geometry.group_size();
    const double scale     = mods.scale > 0.0F ? static_cast<double>(mods.scale)
                                               : (1.0 / std::sqrt(static_cast<double>(D)));
    out_f64.assign(static_cast<std::size_t>(D) * static_cast<std::size_t>(Hq) *
                       static_cast<std::size_t>(tokens),
                   0.0);
    if (lse_f64 != nullptr) {
        lse_f64->assign(static_cast<std::size_t>(Hq) * static_cast<std::size_t>(tokens),
                        -std::numeric_limits<double>::infinity());
    }
    if (valid_columns <= 0) { return; }

    std::vector<double> q_row(static_cast<std::size_t>(D));
    std::vector<double> vis_k, vis_v;
    for (std::int32_t h = 0; h < Hq; ++h) {
        const std::int32_t kvh = h / G;
        const bool has_sink     = !mods.sinks.empty();
        const double sink_logit = has_sink ? mods.sinks[static_cast<std::size_t>(h)] : 0.0;
        for (std::int32_t i = 0; i < valid_columns; ++i) {
            const std::size_t qb =
                (static_cast<std::size_t>(i) * static_cast<std::size_t>(Hq) +
                 static_cast<std::size_t>(h)) *
                static_cast<std::size_t>(D);
            for (std::int32_t d = 0; d < D; ++d) {
                q_row[static_cast<std::size_t>(d)] =
                    static_cast<double>(bf16_bits_to_float(q_bf16[qb + static_cast<std::size_t>(d)]));
            }
            const std::int32_t temp_count = causal ? (i + 1) : valid_columns;
            const std::int32_t total_keys = context_len + temp_count;
            vis_k.resize(static_cast<std::size_t>(total_keys) * static_cast<std::size_t>(D));
            vis_v.resize(static_cast<std::size_t>(total_keys) * static_cast<std::size_t>(D));
            for (std::int32_t p = 0; p < context_len; ++p) {
                const std::size_t sb =
                    (static_cast<std::size_t>(p) * static_cast<std::size_t>(Hkv) +
                     static_cast<std::size_t>(kvh)) *
                    static_cast<std::size_t>(D);
                const std::size_t db = static_cast<std::size_t>(p) * static_cast<std::size_t>(D);
                for (std::int32_t d = 0; d < D; ++d) {
                    vis_k[db + static_cast<std::size_t>(d)] = static_cast<double>(
                        bf16_bits_to_float(ctx_k_bf16[sb + static_cast<std::size_t>(d)]));
                    vis_v[db + static_cast<std::size_t>(d)] = static_cast<double>(
                        ctx_v_is_f16 ? fp16_bits_to_float(ctx_v_raw[sb + static_cast<std::size_t>(d)])
                                     : bf16_bits_to_float(ctx_v_raw[sb + static_cast<std::size_t>(d)]));
                }
            }
            for (std::int32_t j = 0; j < temp_count; ++j) {
                const std::size_t sb =
                    (static_cast<std::size_t>(j) * static_cast<std::size_t>(Hkv) +
                     static_cast<std::size_t>(kvh)) *
                    static_cast<std::size_t>(D);
                const std::size_t db =
                    static_cast<std::size_t>(context_len + j) * static_cast<std::size_t>(D);
                for (std::int32_t d = 0; d < D; ++d) {
                    vis_k[db + static_cast<std::size_t>(d)] = static_cast<double>(
                        bf16_bits_to_float(qk_bf16[sb + static_cast<std::size_t>(d)]));
                    vis_v[db + static_cast<std::size_t>(d)] = static_cast<double>(
                        bf16_bits_to_float(qv_bf16[sb + static_cast<std::size_t>(d)]));
                }
            }
            const std::uint16_t* gate_ptr = mods.gate.empty() ? nullptr : (mods.gate.data() + qb);
            double* lse_ptr =
                lse_f64 != nullptr
                    ? (lse_f64->data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Hq) +
                       static_cast<std::size_t>(h))
                    : nullptr;
            attend_one_query_row(q_row.data(), D, total_keys, vis_k.data(), vis_v.data(), scale,
                                 static_cast<double>(mods.logit_softcap), has_sink, sink_logit,
                                 false, gate_ptr, out_f64.data() + qb, lse_ptr);
        }
    }
}

void reference_cyclic_swa_sequence_f64(
    std::span<const std::uint16_t> q_bf16, std::span<const std::uint16_t> qk_bf16,
    std::span<const std::uint16_t> qv_bf16, std::int32_t tokens, std::int32_t valid_columns,
    std::span<const std::int32_t> positions, std::int32_t context_len, std::uint32_t window,
    CyclicWindowMode mode, std::span<const std::uint16_t> ring_k_bf16,
    std::span<const std::uint16_t> ring_v_raw, bool ring_v_is_f16, std::uint32_t ring_capacity,
    std::uint32_t padded_capacity, AttentionHeadGeometry geometry,
    const ReferenceAttentionModifiers& mods, std::vector<double>& out_f64,
    std::vector<double>* lse_f64) {
    const std::int32_t D   = geometry.head_dim;
    const std::int32_t Hq  = geometry.query_heads;
    const std::int32_t Hkv = geometry.kv_heads;
    const std::int32_t G   = geometry.group_size();
    const double scale     = mods.scale > 0.0F ? static_cast<double>(mods.scale)
                                               : (1.0 / std::sqrt(static_cast<double>(D)));
    out_f64.assign(static_cast<std::size_t>(D) * static_cast<std::size_t>(Hq) *
                       static_cast<std::size_t>(tokens),
                   0.0);
    if (lse_f64 != nullptr) {
        lse_f64->assign(static_cast<std::size_t>(Hq) * static_cast<std::size_t>(tokens),
                        -std::numeric_limits<double>::infinity());
    }
    if (valid_columns <= 0) { return; }

    const std::int32_t L =
        (mode == CyclicWindowMode::BlockWide) ? context_len : positions[0];
    const std::int32_t win = static_cast<std::int32_t>(window);
    const std::int32_t committed_lo = std::max<std::int32_t>(0, L - win);

    std::vector<double> q_row(static_cast<std::size_t>(D));
    std::vector<double> vis_k, vis_v;
    for (std::int32_t h = 0; h < Hq; ++h) {
        const std::int32_t kvh  = h / G;
        const bool has_sink     = !mods.sinks.empty();
        const double sink_logit = has_sink ? mods.sinks[static_cast<std::size_t>(h)] : 0.0;
        for (std::int32_t i = 0; i < valid_columns; ++i) {
            const std::int32_t p_i =
                (mode == CyclicWindowMode::BlockWide) ? (L + i) : positions[static_cast<std::size_t>(i)];
            const std::size_t qb =
                (static_cast<std::size_t>(i) * static_cast<std::size_t>(Hq) +
                 static_cast<std::size_t>(h)) *
                static_cast<std::size_t>(D);
            for (std::int32_t d = 0; d < D; ++d) {
                q_row[static_cast<std::size_t>(d)] =
                    static_cast<double>(bf16_bits_to_float(q_bf16[qb + static_cast<std::size_t>(d)]));
            }

            vis_k.clear();
            vis_v.clear();
            // Committed ring keys in [committed_lo, L)
            for (std::int32_t p_j = committed_lo; p_j < L; ++p_j) {
                bool ok = false;
                if (mode == CyclicWindowMode::BlockWide) {
                    ok = true;
                } else if (mode == CyclicWindowMode::Symmetric) {
                    ok = std::abs(p_j - p_i) < win;
                } else {
                    ok = (p_i - p_j) >= 0 && (p_i - p_j) < win;
                }
                if (!ok) { continue; }
                const std::uint32_t slot = static_cast<std::uint32_t>(p_j) % ring_capacity;
                // Ring layout: [D, padded_capacity, Hkv]
                const std::size_t rb =
                    (static_cast<std::size_t>(kvh) * static_cast<std::size_t>(padded_capacity) +
                     static_cast<std::size_t>(slot)) *
                    static_cast<std::size_t>(D);
                for (std::int32_t d = 0; d < D; ++d) {
                    vis_k.push_back(static_cast<double>(
                        bf16_bits_to_float(ring_k_bf16[rb + static_cast<std::size_t>(d)])));
                    vis_v.push_back(static_cast<double>(
                        ring_v_is_f16
                            ? fp16_bits_to_float(ring_v_raw[rb + static_cast<std::size_t>(d)])
                            : bf16_bits_to_float(ring_v_raw[rb + static_cast<std::size_t>(d)])));
                }
            }
            // Temporary query block keys in [0, V)
            for (std::int32_t j = 0; j < valid_columns; ++j) {
                const std::int32_t p_j = (mode == CyclicWindowMode::BlockWide)
                                             ? (L + j)
                                             : positions[static_cast<std::size_t>(j)];
                bool ok = false;
                if (mode == CyclicWindowMode::BlockWide) {
                    ok = true;
                } else if (mode == CyclicWindowMode::Symmetric) {
                    ok = std::abs(p_j - p_i) < win;
                } else {
                    ok = (p_i - p_j) >= 0 && (p_i - p_j) < win;
                }
                if (!ok) { continue; }
                const std::size_t sb =
                    (static_cast<std::size_t>(j) * static_cast<std::size_t>(Hkv) +
                     static_cast<std::size_t>(kvh)) *
                    static_cast<std::size_t>(D);
                for (std::int32_t d = 0; d < D; ++d) {
                    vis_k.push_back(static_cast<double>(
                        bf16_bits_to_float(qk_bf16[sb + static_cast<std::size_t>(d)])));
                    vis_v.push_back(static_cast<double>(
                        bf16_bits_to_float(qv_bf16[sb + static_cast<std::size_t>(d)])));
                }
            }

            const std::int32_t nkeys =
                static_cast<std::int32_t>(vis_k.size() / static_cast<std::size_t>(D));
            const std::uint16_t* gate_ptr = mods.gate.empty() ? nullptr : (mods.gate.data() + qb);
            double* lse_ptr =
                lse_f64 != nullptr
                    ? (lse_f64->data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Hq) +
                       static_cast<std::size_t>(h))
                    : nullptr;
            attend_one_query_row(q_row.data(), D, nkeys, vis_k.data(), vis_v.data(), scale,
                                 static_cast<double>(mods.logit_softcap), has_sink, sink_logit,
                                 false, gate_ptr, out_f64.data() + qb, lse_ptr);
        }
    }
}

void reference_combine_cp_ranks_f64(std::span<const std::vector<double>> rank_outs,
                                    std::span<const std::vector<double>> rank_lses,
                                    std::int32_t head_dim, std::int32_t num_head_rows,
                                    std::vector<double>& combined_out,
                                    std::vector<double>* combined_lse) {
    const std::size_t ranks = rank_outs.size();
    combined_out.assign(static_cast<std::size_t>(num_head_rows) * static_cast<std::size_t>(head_dim),
                        0.0);
    if (combined_lse != nullptr) {
        combined_lse->assign(static_cast<std::size_t>(num_head_rows),
                             -std::numeric_limits<double>::infinity());
    }
    for (std::int32_t r = 0; r < num_head_rows; ++r) {
        double max_lse = -std::numeric_limits<double>::infinity();
        for (std::size_t p = 0; p < ranks; ++p) {
            max_lse = std::max(max_lse, rank_lses[p][static_cast<std::size_t>(r)]);
        }
        if (!std::isfinite(max_lse)) { continue; }
        double denom = 0.0;
        const std::size_t off =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(head_dim);
        for (std::size_t p = 0; p < ranks; ++p) {
            const double lse = rank_lses[p][static_cast<std::size_t>(r)];
            if (!std::isfinite(lse)) { continue; }
            const double w = std::exp(lse - max_lse);
            denom += w;
            for (std::int32_t d = 0; d < head_dim; ++d) {
                combined_out[off + static_cast<std::size_t>(d)] +=
                    w * rank_outs[p][off + static_cast<std::size_t>(d)];
            }
        }
        const double inv = denom > 0.0 ? (1.0 / denom) : 0.0;
        for (std::int32_t d = 0; d < head_dim; ++d) {
            combined_out[off + static_cast<std::size_t>(d)] *= inv;
        }
        if (combined_lse != nullptr) {
            (*combined_lse)[static_cast<std::size_t>(r)] = max_lse + std::log(denom);
        }
    }
}


namespace {

void apply_offset_rmsnorm_f64(std::span<const std::uint16_t> x_bf16,
                              std::span<const std::uint16_t> w_bf16, float eps,
                              std::vector<double>& out) {
    const std::size_t D = x_bf16.size();
    out.resize(D);
    double ss = 0.0;
    for (std::size_t d = 0; d < D; ++d) {
        const double v = static_cast<double>(bf16_bits_to_float(x_bf16[d]));
        ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
    for (std::size_t d = 0; d < D; ++d) {
        const double v = static_cast<double>(bf16_bits_to_float(x_bf16[d]));
        const double w = static_cast<double>(bf16_bits_to_float(w_bf16[d]));
        out[d]         = v * (1.0 + w) * inv;
    }
}

void apply_mrope_interleaved_64_f64(double* vec, const std::int32_t rho[3], float theta) {
    for (int i = 0; i < 32; ++i) {
        const int axis      = i % 3; // sections [11, 11, 10] interleaved
        const double freq   = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / 64.0);
        const double angle  = static_cast<double>(rho[axis]) * freq;
        const double c      = std::cos(angle);
        const double s      = std::sin(angle);
        const double a      = vec[i];
        const double b      = vec[i + 32];
        vec[i]              = a * c - b * s;
        vec[i + 32]         = b * c + a * s;
    }
}

} // namespace

// Evaluate the defining matrix independently of the warp butterfly. Round
// to E4M3 after normalization and decode with the same power-of-two scale.
static void rotate_and_quantize_index_f64(double* values, bool query) {
    double transformed[128];
    double peak = query ? 1.e-4 : 0.;
    for (unsigned i = 0; i < 128; ++i) {
        double sum = 0.;
        for (unsigned j = 0; j < 128; ++j)
            sum += (std::popcount(i & j) & 1) ? -values[j] : values[j];
        transformed[i] = sum / std::sqrt(128.);
        peak           = std::max(peak, std::abs(transformed[i]));
    }
    if (peak == 0.) return;
    const auto exponent = std::max(-127, static_cast<int>(std::ceil(std::log2(peak / 448.))));
    for (int i = 0; i < 128; ++i) {
        const auto code =
            float_to_fp8_e4m3fn_rn(static_cast<float>(std::ldexp(transformed[i], -exponent)));
        values[i] = std::ldexp(static_cast<double>(fp8_e4m3fn_to_float(code)), exponent);
    }
}

void reference_sparse_block_indexer_f64(std::span<const std::uint16_t> index_query_bf16,
                                        std::span<const double> head_weights_f64,
                                        std::span<const double> index_keys_f64,
                                        std::int32_t position, SparseBlockIndexerGeometry geometry,
                                        std::vector<std::int32_t>& block_ids_out,
                                        std::int32_t& block_count_out,
                                        std::int32_t* selection_end_out) {
    if (selection_end_out) *selection_end_out = position < 0 ? 0 : position + 1;
    const std::int32_t C = (position >= 0) ? ((position + 1) / geometry.block_tokens) : 0;
    block_count_out      = std::min<std::int32_t>(geometry.top_k, C);
    block_ids_out.assign(static_cast<std::size_t>(block_count_out), 0);
    if (C <= geometry.top_k) {
        for (std::int32_t g = 0; g < C; ++g) { block_ids_out[static_cast<std::size_t>(g)] = g; }
        return;
    }
    struct Cand {
        double score;
        std::int32_t g;
    };
    std::vector<Cand> cands(static_cast<std::size_t>(C));
    const std::int32_t D  = geometry.head_dim;
    const std::int32_t HI = geometry.index_heads;
    std::vector<double> query(std::size_t(HI) * D);
    for (std::size_t i = 0; i < query.size(); ++i)
        query[i] = bf16_bits_to_float(index_query_bf16[i]);
    if (geometry.hadamard_keys) {
        if (D != 128) throw std::invalid_argument("H128 index head dimension");
        for (int h = 0; h < HI; ++h) rotate_and_quantize_index_f64(query.data() + h * D, true);
    }
    const std::size_t idx_work =
        static_cast<std::size_t>(C) * static_cast<std::size_t>(HI) * static_cast<std::size_t>(D);
    parallel_for_range(
        static_cast<std::size_t>(C), idx_work, [&](std::size_t g_begin, std::size_t g_end) {
            double key[128];
            for (std::size_t gu = g_begin; gu < g_end; ++gu) {
                const auto g       = static_cast<std::int32_t>(gu);
                const double* kvec = index_keys_f64.data() + gu * static_cast<std::size_t>(D);
                if (geometry.hadamard_keys) {
                    std::copy_n(kvec, D, key);
                    rotate_and_quantize_index_f64(key, false);
                    kvec = key;
                }
                double sum = 0.0;
                for (std::int32_t h = 0; h < HI; ++h) {
                    const double* qvec = query.data() + static_cast<std::size_t>(h) * D;
                    double dot         = 0.0;
                    for (std::int32_t d = 0; d < D; ++d) { dot += qvec[d] * kvec[d]; }
                    const double w = (geometry.weighted && !head_weights_f64.empty())
                                         ? head_weights_f64[static_cast<std::size_t>(h)]
                                         : 1.0;
                    if (dot > 0.0) { sum += w * dot; }
                }
                cands[gu] = {sum, g};
            }
        });
    std::partial_sort(cands.begin(), cands.begin() + block_count_out, cands.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.score != b.score) { return a.score > b.score; }
                          return a.g < b.g;
                      });
    for (std::int32_t i = 0; i < block_count_out; ++i) {
        block_ids_out[static_cast<std::size_t>(i)] = cands[static_cast<std::size_t>(i)].g;
    }
}

void reference_qsa_prepare_sequence_f64(
    std::span<const std::uint16_t> proj_q_bf16, std::span<const std::uint16_t> proj_k_bf16,
    std::span<const std::uint16_t> proj_v_bf16, std::span<const std::uint16_t> proj_iq_bf16,
    std::span<const std::uint16_t> proj_ik_bf16, std::span<const std::uint16_t> q_norm_bf16,
    std::span<const std::uint16_t> k_norm_bf16, std::span<const std::uint16_t> iq_norm_bf16,
    std::span<const std::uint16_t> ik_norm_bf16, std::span<const std::int32_t> rope_pos_3d,
    std::span<const std::uint16_t> tail_raw_keys, std::span<const std::int32_t> tail_first_rope,
    std::int32_t F0, std::int32_t T, std::int32_t Hq, std::int32_t Hkv, float rms_epsilon,
    float rope_theta, std::vector<double>& q_out_f64, std::vector<double>& k_out_f64,
    std::vector<double>& iq_out_f64, std::vector<double>& completed_ik_f64) {
    (void)proj_v_bf16;
    q_out_f64.resize(static_cast<std::size_t>(kQsaHeadDim) * Hq * T);
    k_out_f64.resize(static_cast<std::size_t>(kQsaHeadDim) * Hkv * T);
    iq_out_f64.resize(static_cast<std::size_t>(kQsaIndexHeadDim) * kQsaIndexHeads * T);

    std::vector<double> tmp;
    for (std::int32_t t = 0; t < T; ++t) {
        const std::int32_t rho[3] = {rope_pos_3d[t * 3 + 0], rope_pos_3d[t * 3 + 1],
                                     rope_pos_3d[t * 3 + 2]};
        for (std::int32_t h = 0; h < Hq; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * Hq + h) * kQsaHeadDim;
            apply_offset_rmsnorm_f64(proj_q_bf16.subspan(off, kQsaHeadDim), q_norm_bf16,
                                     rms_epsilon, tmp);
            apply_mrope_interleaved_64_f64(tmp.data(), rho, rope_theta);
            std::copy(tmp.begin(), tmp.end(), q_out_f64.begin() + static_cast<std::ptrdiff_t>(off));
        }
        for (std::int32_t h = 0; h < Hkv; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * Hkv + h) * kQsaHeadDim;
            apply_offset_rmsnorm_f64(proj_k_bf16.subspan(off, kQsaHeadDim), k_norm_bf16,
                                     rms_epsilon, tmp);
            apply_mrope_interleaved_64_f64(tmp.data(), rho, rope_theta);
            std::copy(tmp.begin(), tmp.end(), k_out_f64.begin() + static_cast<std::ptrdiff_t>(off));
        }
        for (std::int32_t h = 0; h < kQsaIndexHeads; ++h) {
            const std::size_t off =
                (static_cast<std::size_t>(t) * kQsaIndexHeads + h) * kQsaIndexHeadDim;
            apply_offset_rmsnorm_f64(proj_iq_bf16.subspan(off, kQsaIndexHeadDim), iq_norm_bf16,
                                     rms_epsilon, tmp);
            apply_mrope_interleaved_64_f64(tmp.data(), rho, rope_theta);
            std::copy(tmp.begin(), tmp.end(),
                      iq_out_f64.begin() + static_cast<std::ptrdiff_t>(off));
        }
    }

    const std::int32_t g_begin = F0 / 4;
    const std::int32_t g_end   = (F0 + T) / 4;
    const std::int32_t nb      = std::max<std::int32_t>(0, g_end - g_begin);
    completed_ik_f64.resize(static_cast<std::size_t>(nb) * kQsaIndexHeadDim);
    std::vector<std::uint16_t> mean_bf16(kQsaIndexHeadDim);
    for (std::int32_t bi = 0; bi < nb; ++bi) {
        const std::int32_t g  = g_begin + bi;
        const std::int32_t p0 = g * 4;
        const std::int32_t rho[3] = {
            (p0 < F0) ? tail_first_rope[0] : rope_pos_3d[(p0 - F0) * 3 + 0],
            (p0 < F0) ? tail_first_rope[1] : rope_pos_3d[(p0 - F0) * 3 + 1],
            (p0 < F0) ? tail_first_rope[2] : rope_pos_3d[(p0 - F0) * 3 + 2],
        };
        for (std::int32_t d = 0; d < kQsaIndexHeadDim; ++d) {
            double acc = 0.0;
            for (std::int32_t j = 0; j < 4; ++j) {
                const std::int32_t p = p0 + j;
                const std::uint16_t w =
                    (p < F0)
                        ? tail_raw_keys[static_cast<std::size_t>(p - (F0 - (F0 % 4))) *
                                            kQsaIndexHeadDim + d]
                        : proj_ik_bf16[static_cast<std::size_t>(p - F0) * kQsaIndexHeadDim + d];
                acc += static_cast<double>(bf16_bits_to_float(w));
            }
            mean_bf16[static_cast<std::size_t>(d)] =
                float_to_bf16_bits_rn(static_cast<float>(acc * 0.25));
        }
        apply_offset_rmsnorm_f64(mean_bf16, ik_norm_bf16, rms_epsilon, tmp);
        apply_mrope_interleaved_64_f64(tmp.data(), rho, rope_theta);
        std::copy(tmp.begin(), tmp.end(),
                  completed_ik_f64.begin() + static_cast<std::ptrdiff_t>(bi) * kQsaIndexHeadDim);
    }
}

void reference_qsa_tail_extract(std::span<const std::uint16_t> before_raw_keys,
                                std::span<const std::int32_t> before_first_rope,
                                std::span<const std::uint16_t> rec_raw_keys,
                                std::span<const std::int32_t> rec_rope_pos, std::int32_t F0,
                                std::int32_t accepted,
                                std::vector<std::uint16_t>& after_raw_keys_out,
                                std::array<std::int32_t, 3>& after_first_rope_out) {
    after_raw_keys_out.assign(kQsaIndexHeadDim * kQsaTailTokens, 0);
    after_first_rope_out = {0, 0, 0};
    const std::int32_t F1 = F0 + accepted;
    const std::int32_t r  = F1 % 4;
    const std::int32_t s  = F1 - r;
    if (r == 0) { return; }
    if (s < F0) {
        after_first_rope_out = {before_first_rope[0], before_first_rope[1], before_first_rope[2]};
    } else {
        const std::int32_t col = s - F0;
        after_first_rope_out   = {rec_rope_pos[col * 3 + 0], rec_rope_pos[col * 3 + 1],
                                  rec_rope_pos[col * 3 + 2]};
    }
    const std::int32_t before_base = F0 - (F0 % 4);
    for (std::int32_t j = 0; j < r; ++j) {
        const std::int32_t p = s + j;
        const std::uint16_t* src =
            (p < F0)
                ? (before_raw_keys.data() + static_cast<std::size_t>(p - before_base) * kQsaIndexHeadDim)
                : (rec_raw_keys.data() + static_cast<std::size_t>(p - F0) * kQsaIndexHeadDim);
        std::copy(src, src + kQsaIndexHeadDim,
                  after_raw_keys_out.begin() + static_cast<std::ptrdiff_t>(j) * kQsaIndexHeadDim);
    }
}

void reference_qsa_sparse_gqa_query_f64(std::span<const std::uint16_t> q_bf16,
                                        std::span<const std::uint16_t> gate_bf16,
                                        std::span<const double> hist_k_f64,
                                        std::span<const double> hist_v_f64, std::int32_t position,
                                        std::span<const std::int32_t> block_ids,
                                        AttentionHeadGeometry geometry, bool hadamard_k,
                                        bool hadamard_v, std::vector<double>& out_f64) {
    const std::int32_t D   = geometry.head_dim;
    const std::int32_t Hq  = geometry.query_heads;
    const std::int32_t Hkv = geometry.kv_heads;
    const std::int32_t G   = Hq / Hkv;
    out_f64.assign(static_cast<std::size_t>(D) * Hq, 0.0);
    if (position < 0) { return; }

    std::vector<std::int32_t> tokens;
    tokens.reserve(block_ids.size() * 4 + 3);
    for (std::int32_t g : block_ids) {
        for (int j = 0; j < 4; ++j) { tokens.push_back(g * 4 + j); }
    }
    const std::int32_t C = (position + 1) / 4;
    for (std::int32_t p = 4 * C; p <= position; ++p) { tokens.push_back(p); }
    if (tokens.empty()) { return; }

    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> q_vec(static_cast<std::size_t>(D));
    std::vector<double> logits(tokens.size());
    std::vector<double> acc(static_cast<std::size_t>(D));

    for (std::int32_t h = 0; h < Hq; ++h) {
        const std::int32_t kvh = h / G;
        for (std::int32_t d = 0; d < D; ++d) {
            q_vec[static_cast<std::size_t>(d)] =
                static_cast<double>(bf16_bits_to_float(q_bf16[static_cast<std::size_t>(h) * D + d]));
        }
        if (hadamard_k && D == 256) { reference_hadamard_d256_f64(q_vec.data()); }

        double max_s = -std::numeric_limits<double>::infinity();
        for (std::size_t ti = 0; ti < tokens.size(); ++ti) {
            const std::size_t koff =
                (static_cast<std::size_t>(tokens[ti]) * Hkv + static_cast<std::size_t>(kvh)) * D;
            double dot = 0.0;
            for (std::int32_t d = 0; d < D; ++d) {
                dot += q_vec[static_cast<std::size_t>(d)] * hist_k_f64[koff + d];
            }
            logits[ti] = dot * scale;
            max_s      = std::max(max_s, logits[ti]);
        }
        double denom = 0.0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (std::size_t ti = 0; ti < tokens.size(); ++ti) {
            const double w = std::exp(logits[ti] - max_s);
            denom += w;
            const std::size_t voff =
                (static_cast<std::size_t>(tokens[ti]) * Hkv + static_cast<std::size_t>(kvh)) * D;
            for (std::int32_t d = 0; d < D; ++d) {
                acc[static_cast<std::size_t>(d)] += w * hist_v_f64[voff + d];
            }
        }
        const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
        for (std::int32_t d = 0; d < D; ++d) { acc[static_cast<std::size_t>(d)] *= inv; }
        if (hadamard_v && D == 256) { reference_hadamard_d256_f64(acc.data()); }
        for (std::int32_t d = 0; d < D; ++d) {
            const double g_val = static_cast<double>(
                bf16_bits_to_float(gate_bf16[static_cast<std::size_t>(h) * D + d]));
            const double sig = 1.0 / (1.0 + std::exp(-g_val));
            out_f64[static_cast<std::size_t>(h) * D + d] = acc[static_cast<std::size_t>(d)] * sig;
        }
    }
}

} // namespace ninfer::ops::common
