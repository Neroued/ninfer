#include "common/testing/attention/csa2_reference.h"
#include "common/testing/linear/reference.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::common {
namespace {

std::uint8_t encode_fp8_e4m3fn(double x) noexcept {
    static const auto levels = []() {
        std::array<double, 127> v{};
        for (int i = 0; i < 127; ++i) { v[static_cast<std::size_t>(i)] = fp8_e4m3fn_to_float(static_cast<std::uint8_t>(i)); }
        return v;
    }();
    const double v = std::clamp(std::abs(x), 0.0, 448.0);
    int i          = static_cast<int>(std::lower_bound(levels.begin(), levels.end(), v) - levels.begin());
    if (i == 127) {
        i = 126;
    } else if (i > 0) {
        const double dl = v - levels[static_cast<std::size_t>(i - 1)];
        const double dr = levels[static_cast<std::size_t>(i)] - v;
        if (dl < dr || (dl == dr && (i & 1) != 0)) { --i; }
    }
    return static_cast<std::uint8_t>(i | (std::signbit(x) ? 0x80 : 0));
}

std::uint8_t encode_fp4_e2m1(double x) noexcept {
    static constexpr std::array<double, 8> levels = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v                                = std::clamp(std::abs(x), 0.0, 6.0);
    int i = static_cast<int>(std::lower_bound(levels.begin(), levels.end(), v) - levels.begin());
    if (i == 8) {
        i = 7;
    } else if (i > 0) {
        const double dl = v - levels[static_cast<std::size_t>(i - 1)];
        const double dr = levels[static_cast<std::size_t>(i)] - v;
        if (dl < dr || (dl == dr && (i & 1) != 0)) { --i; }
    }
    return static_cast<std::uint8_t>(i | (std::signbit(x) ? 0x8 : 0));
}

std::uint8_t fast_round_scale_ue8m0(double amax, double max_inv) noexcept {
    const float prod         = static_cast<float>(amax * max_inv);
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(prod);
    const int exp_x          = static_cast<int>((bits >> 23) & 0xFFU);
    const bool has_man       = (bits & ((1U << 23) - 1U)) != 0U;
    const int biased         = std::clamp(exp_x + (has_man ? 1 : 0), 0, 254);
    return static_cast<std::uint8_t>(biased);
}

} // namespace

void csa2_quantize_fp8_ue8m0(std::span<const double> src, std::int32_t group_size,
                             std::span<std::uint8_t> dst_codes,
                             std::span<std::uint8_t> dst_scales) {
    if (group_size <= 0 || (src.size() % static_cast<std::size_t>(group_size)) != 0) {
        throw std::invalid_argument("csa2_quantize_fp8_ue8m0: invalid group_size");
    }
    const std::size_t groups = src.size() / static_cast<std::size_t>(group_size);
    if (dst_codes.size() != src.size() || dst_scales.size() != groups) {
        throw std::invalid_argument("csa2_quantize_fp8_ue8m0: buffer size mismatch");
    }
    for (std::size_t g = 0; g < groups; ++g) {
        double amax = 1e-4; // Matches inference/kernel.py:76
        for (std::int32_t j = 0; j < group_size; ++j) {
            amax = std::max(amax, std::abs(src[g * static_cast<std::size_t>(group_size) + static_cast<std::size_t>(j)]));
        }
        const std::uint8_t sb = fast_round_scale_ue8m0(amax, 1.0 / 448.0);
        const double scale    = static_cast<double>(ue8m0_to_float(sb));
        dst_scales[g]         = sb;
        for (std::int32_t j = 0; j < group_size; ++j) {
            const std::size_t idx = g * static_cast<std::size_t>(group_size) + static_cast<std::size_t>(j);
            dst_codes[idx]        = encode_fp8_e4m3fn(src[idx] / scale);
        }
    }
}

void csa2_dequantize_fp8_ue8m0(std::span<const std::uint8_t> codes,
                               std::span<const std::uint8_t> scales, std::int32_t group_size,
                               std::span<double> dst) {
    const std::size_t groups = codes.size() / static_cast<std::size_t>(group_size);
    for (std::size_t g = 0; g < groups; ++g) {
        const double s = static_cast<double>(ue8m0_to_float(scales[g]));
        for (std::int32_t j = 0; j < group_size; ++j) {
            const std::size_t idx = g * static_cast<std::size_t>(group_size) + static_cast<std::size_t>(j);
            dst[idx]              = static_cast<double>(fp8_e4m3fn_to_float(codes[idx])) * s;
        }
    }
}

void csa2_quantize_nvfp4_e4m3(std::span<const double> src, std::span<std::uint8_t> dst_codes_packed,
                              std::span<std::uint8_t> dst_scales_e4m3) {
    constexpr std::size_t kGroup = 16;
    if ((src.size() % kGroup) != 0) {
        throw std::invalid_argument("csa2_quantize_nvfp4_e4m3: length must be multiple of 16");
    }
    const std::size_t groups = src.size() / kGroup;
    if (dst_codes_packed.size() != src.size() / 2 || dst_scales_e4m3.size() != groups) {
        throw std::invalid_argument("csa2_quantize_nvfp4_e4m3: buffer size mismatch");
    }
    constexpr double kMinAmax = 6.0 / 512.0; // 6 * 2^-9 per inference/kernel.py:162
    for (std::size_t g = 0; g < groups; ++g) {
        double amax = kMinAmax;
        for (std::size_t j = 0; j < kGroup; ++j) {
            amax = std::max(amax, std::abs(src[g * kGroup + j]));
        }
        const std::uint8_t sb = encode_fp8_e4m3fn(amax / 6.0);
        const double scale    = static_cast<double>(fp8_e4m3fn_to_float(sb));
        dst_scales_e4m3[g]    = sb;
        for (std::size_t j = 0; j < kGroup; j += 2) {
            const std::uint8_t lo = encode_fp4_e2m1(src[g * kGroup + j] / scale);
            const std::uint8_t hi = encode_fp4_e2m1(src[g * kGroup + j + 1] / scale);
            dst_codes_packed[(g * kGroup + j) / 2] = static_cast<std::uint8_t>((hi << 4) | (lo & 0x0FU));
        }
    }
}

void csa2_dequantize_nvfp4_e4m3(std::span<const std::uint8_t> codes_packed,
                                std::span<const std::uint8_t> scales_e4m3, std::span<double> dst) {
    constexpr std::size_t kGroup = 16;
    const std::size_t groups     = dst.size() / kGroup;
    for (std::size_t g = 0; g < groups; ++g) {
        const double s = static_cast<double>(fp8_e4m3fn_to_float(scales_e4m3[g]));
        for (std::size_t j = 0; j < kGroup; ++j) {
            const std::size_t idx   = g * kGroup + j;
            const std::uint8_t byte = codes_packed[idx >> 1];
            const std::uint8_t nib  = (idx & 1U) ? static_cast<std::uint8_t>(byte >> 4)
                                                 : static_cast<std::uint8_t>(byte & 0x0FU);
            dst[idx]                = static_cast<double>(fp4_e2m1_to_float(nib)) * s;
        }
    }
}

void csa2_quantize_mxfp4_ue8m0(std::span<const double> src,
                               std::span<std::uint8_t> dst_codes_packed,
                               std::span<std::uint8_t> dst_scales_ue8m0) {
    constexpr std::size_t kGroup = 32;
    if ((src.size() % kGroup) != 0) {
        throw std::invalid_argument("csa2_quantize_mxfp4_ue8m0: length must be multiple of 32");
    }
    const std::size_t groups = src.size() / kGroup;
    if (dst_codes_packed.size() != src.size() / 2 || dst_scales_ue8m0.size() != groups) {
        throw std::invalid_argument("csa2_quantize_mxfp4_ue8m0: buffer size mismatch");
    }
    const double kMinAmax = std::ldexp(6.0, -126); // 6 * 2^-126 per inference/kernel.py:165
    for (std::size_t g = 0; g < groups; ++g) {
        double amax = kMinAmax;
        for (std::size_t j = 0; j < kGroup; ++j) {
            amax = std::max(amax, std::abs(src[g * kGroup + j]));
        }
        const std::uint8_t sb = fast_round_scale_ue8m0(amax, 1.0 / 6.0);
        const double scale    = static_cast<double>(ue8m0_to_float(sb));
        dst_scales_ue8m0[g]   = sb;
        for (std::size_t j = 0; j < kGroup; j += 2) {
            const std::uint8_t lo = encode_fp4_e2m1(src[g * kGroup + j] / scale);
            const std::uint8_t hi = encode_fp4_e2m1(src[g * kGroup + j + 1] / scale);
            dst_codes_packed[(g * kGroup + j) / 2] = static_cast<std::uint8_t>((hi << 4) | (lo & 0x0FU));
        }
    }
}

void csa2_dequantize_mxfp4_ue8m0(std::span<const std::uint8_t> codes_packed,
                                 std::span<const std::uint8_t> scales_ue8m0,
                                 std::span<double> dst) {
    constexpr std::size_t kGroup = 32;
    const std::size_t groups     = dst.size() / kGroup;
    for (std::size_t g = 0; g < groups; ++g) {
        const double s = static_cast<double>(ue8m0_to_float(scales_ue8m0[g]));
        for (std::size_t j = 0; j < kGroup; ++j) {
            const std::size_t idx   = g * kGroup + j;
            const std::uint8_t byte = codes_packed[idx >> 1];
            const std::uint8_t nib  = (idx & 1U) ? static_cast<std::uint8_t>(byte >> 4)
                                                 : static_cast<std::uint8_t>(byte & 0x0FU);
            dst[idx]                = static_cast<double>(fp4_e2m1_to_float(nib)) * s;
        }
    }
}

void csa2_quantize_fp8_pertoken_f32(std::span<const double> src,
                                    std::span<std::uint8_t> dst_codes, float& dst_scale) {
    if (src.empty() || dst_codes.size() != src.size()) {
        throw std::invalid_argument("csa2_quantize_fp8_pertoken_f32: buffer size mismatch");
    }
    double amax = 1e-4;
    for (const double x : src) { amax = std::max(amax, std::abs(x)); }
    const float scale     = static_cast<float>(amax / 448.0);
    const double inv      = 1.0 / static_cast<double>(scale);
    dst_scale             = scale;
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst_codes[i] = encode_fp8_e4m3fn(src[i] * inv);
    }
}

void csa2_dequantize_fp8_pertoken_f32(std::span<const std::uint8_t> codes, float scale,
                                      std::span<double> dst) {
    if (codes.size() != dst.size()) {
        throw std::invalid_argument("csa2_dequantize_fp8_pertoken_f32: buffer size mismatch");
    }
    const double s = static_cast<double>(scale);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        dst[i] = static_cast<double>(fp8_e4m3fn_to_float(codes[i])) * s;
    }
}

void csa2_quantize_fp8_static(std::span<const double> src, float static_scale,
                              std::span<std::uint8_t> dst_codes) {
    if (src.empty() || dst_codes.size() != src.size() || !std::isfinite(static_scale) ||
        static_scale <= 0.0F) {
        throw std::invalid_argument("csa2_quantize_fp8_static: invalid arguments");
    }
    const double inv = 1.0 / static_cast<double>(static_scale);
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst_codes[i] = encode_fp8_e4m3fn(src[i] * inv);
    }
}

void csa2_dequantize_fp8_static(std::span<const std::uint8_t> codes, float static_scale,
                                std::span<double> dst) {
    if (codes.size() != dst.size() || !std::isfinite(static_scale) || static_scale <= 0.0F) {
        throw std::invalid_argument("csa2_dequantize_fp8_static: invalid arguments");
    }
    const double s = static_cast<double>(static_scale);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        dst[i] = static_cast<double>(fp8_e4m3fn_to_float(codes[i])) * s;
    }
}

void csa2_encode_swa_slot(std::span<const double> src, context::KvQuantFormat quant,
                          std::span<std::uint8_t> dst_slot) {
    const std::size_t d = src.size();
    if (quant == context::KvQuantFormat::None) {
        if (dst_slot.size() != d * 2ULL) {
            throw std::invalid_argument("csa2_encode_swa_slot: BF16 slot size mismatch");
        }
        for (std::size_t i = 0; i < d; ++i) {
            const std::uint16_t bits = float_to_bf16_bits_rn(static_cast<float>(src[i]));
            std::memcpy(dst_slot.data() + i * 2ULL, &bits, 2ULL);
        }
    } else if (quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        csa2_quantize_fp8_ue8m0(src, 128, dst_slot.subspan(0, d), dst_slot.subspan(d, d / 128ULL));
    } else if (quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
        csa2_quantize_fp8_ue8m0(src, 32, dst_slot.subspan(0, d), dst_slot.subspan(d, d / 32ULL));
    } else if (quant == context::KvQuantFormat::Fp8PerTokenFp32) {
        if (dst_slot.size() != d + sizeof(float)) {
            throw std::invalid_argument("csa2_encode_swa_slot: Fp8PerTokenFp32 slot size mismatch");
        }
        float scale = 0.0F;
        csa2_quantize_fp8_pertoken_f32(src, dst_slot.subspan(0, d), scale);
        std::memcpy(dst_slot.data() + d, &scale, sizeof(float));
    } else {
        throw std::invalid_argument("csa2_encode_swa_slot: unsupported SWA KvQuantFormat");
    }
}

void csa2_decode_swa_slot(std::span<const std::uint8_t> src_slot, std::int32_t head_dim,
                          context::KvQuantFormat quant, std::span<double> dst) {
    const auto d = static_cast<std::size_t>(head_dim);
    if (quant == context::KvQuantFormat::None) {
        for (std::size_t i = 0; i < d; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src_slot.data() + i * 2ULL, 2ULL);
            dst[i] = static_cast<double>(bf16_bits_to_float(bits));
        }
    } else if (quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        csa2_dequantize_fp8_ue8m0(src_slot.subspan(0, d), src_slot.subspan(d, d / 128ULL), 128, dst);
    } else if (quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
        csa2_dequantize_fp8_ue8m0(src_slot.subspan(0, d), src_slot.subspan(d, d / 32ULL), 32, dst);
    } else if (quant == context::KvQuantFormat::Fp8PerTokenFp32) {
        float scale = 0.0F;
        std::memcpy(&scale, src_slot.data() + d, sizeof(float));
        csa2_dequantize_fp8_pertoken_f32(src_slot.subspan(0, d), scale, dst);
    } else {
        throw std::invalid_argument("csa2_decode_swa_slot: unsupported SWA KvQuantFormat");
    }
}

void csa2_encode_swa_ring_slot(std::span<const double> src, std::int32_t head_dim,
                               std::int32_t local_slots, std::int32_t slot_idx,
                               context::KvQuantFormat quant, std::span<std::uint8_t> ring_bytes) {
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant = quant;
    if (Csa2KvFormat::swa_is_planar(quant)) {
        const auto d          = static_cast<std::size_t>(head_dim);
        const std::size_t sof = fmt.swa_ring_scale_offset_bytes(head_dim, local_slots);
        float scale           = 0.0F;
        csa2_quantize_fp8_pertoken_f32(src, ring_bytes.subspan(static_cast<std::size_t>(slot_idx) * d, d),
                                       scale);
        std::memcpy(ring_bytes.data() + sof + static_cast<std::size_t>(slot_idx) * sizeof(float),
                    &scale, sizeof(float));
    } else {
        const std::size_t sb = fmt.swa_slot_bytes(head_dim);
        csa2_encode_swa_slot(src, quant,
                             ring_bytes.subspan(static_cast<std::size_t>(slot_idx) * sb, sb));
    }
}

void csa2_decode_swa_ring_slot(std::span<const std::uint8_t> ring_bytes, std::int32_t head_dim,
                               std::int32_t local_slots, std::int32_t slot_idx,
                               context::KvQuantFormat quant, std::span<double> dst) {
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant = quant;
    if (Csa2KvFormat::swa_is_planar(quant)) {
        const auto d          = static_cast<std::size_t>(head_dim);
        const std::size_t sof = fmt.swa_ring_scale_offset_bytes(head_dim, local_slots);
        float scale           = 0.0F;
        std::memcpy(&scale,
                    ring_bytes.data() + sof + static_cast<std::size_t>(slot_idx) * sizeof(float),
                    sizeof(float));
        csa2_dequantize_fp8_pertoken_f32(
            ring_bytes.subspan(static_cast<std::size_t>(slot_idx) * d, d), scale, dst);
    } else {
        const std::size_t sb = fmt.swa_slot_bytes(head_dim);
        csa2_decode_swa_slot(ring_bytes.subspan(static_cast<std::size_t>(slot_idx) * sb, sb),
                             head_dim, quant, dst);
    }
}

void reference_csa2_swa_commit_host(std::span<const std::uint8_t> before_ring,
                                    std::span<const std::uint8_t> temp_swa,
                                    std::span<const std::int32_t> positions,
                                    std::int32_t accepted_tokens, std::int32_t swa_ring_slots,
                                    std::size_t slot_bytes, std::uint32_t cp_rank,
                                    std::uint32_t cp_size, std::span<std::uint8_t> after_ring) {
    Csa2Geometry g{};
    g.swa_ring_slots               = swa_ring_slots;
    const std::int32_t local_slots = g.local_swa_ring_slots(cp_size);
    const std::size_t ring_bytes   = static_cast<std::size_t>(local_slots) * slot_bytes;
    if (before_ring.size() != ring_bytes || after_ring.size() != ring_bytes) {
        throw std::invalid_argument("reference_csa2_swa_commit_host: ring size mismatch");
    }
    if (after_ring.data() != before_ring.data()) {
        std::copy(before_ring.begin(), before_ring.end(), after_ring.begin());
    }
    const std::int32_t n = std::min<std::int32_t>(accepted_tokens, static_cast<std::int32_t>(positions.size()));
    for (std::int32_t t = 0; t < n; ++t) {
        const std::int32_t pos = positions[static_cast<std::size_t>(t)];
        if (pos < 0 || Csa2Geometry::swa_owner_rank(pos, cp_size) != cp_rank) { continue; }
        const std::int32_t slot = g.swa_local_slot(pos, cp_size);
        std::copy_n(temp_swa.data() + static_cast<std::size_t>(t) * slot_bytes, slot_bytes,
                    after_ring.data() + static_cast<std::size_t>(slot) * slot_bytes);
    }
}

void reference_csa2_swa_commit_planar_host(std::span<const std::uint8_t> before_ring,
                                           std::span<const std::uint8_t> temp_swa_codes,
                                           std::span<const float> temp_swa_scales,
                                           std::span<const std::int32_t> positions,
                                           std::int32_t accepted_tokens,
                                           std::int32_t swa_ring_slots, std::int32_t head_dim,
                                           std::uint32_t cp_rank, std::uint32_t cp_size,
                                           std::span<std::uint8_t> after_ring) {
    Csa2Geometry g{};
    g.swa_ring_slots               = swa_ring_slots;
    const std::int32_t local_slots = g.local_swa_ring_slots(cp_size);
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant              = context::KvQuantFormat::Fp8PerTokenFp32;
    const std::size_t ring_bytes  = fmt.swa_layer_bytes(head_dim, local_slots);
    const std::size_t scale_off   = fmt.swa_ring_scale_offset_bytes(head_dim, local_slots);
    const auto d                  = static_cast<std::size_t>(head_dim);
    if (before_ring.size() != ring_bytes || after_ring.size() != ring_bytes) {
        throw std::invalid_argument("reference_csa2_swa_commit_planar_host: ring size mismatch");
    }
    if (after_ring.data() != before_ring.data()) {
        std::copy(before_ring.begin(), before_ring.end(), after_ring.begin());
    }
    const std::int32_t n =
        std::min<std::int32_t>(accepted_tokens, static_cast<std::int32_t>(positions.size()));
    for (std::int32_t t = 0; t < n; ++t) {
        const std::int32_t pos = positions[static_cast<std::size_t>(t)];
        if (pos < 0 || Csa2Geometry::swa_owner_rank(pos, cp_size) != cp_rank) { continue; }
        const std::int32_t slot = g.swa_local_slot(pos, cp_size);
        std::copy_n(temp_swa_codes.data() + static_cast<std::size_t>(t) * d, d,
                    after_ring.data() + static_cast<std::size_t>(slot) * d);
        const float sc = temp_swa_scales[static_cast<std::size_t>(t)];
        std::memcpy(after_ring.data() + scale_off +
                        static_cast<std::size_t>(slot) * sizeof(float),
                    &sc, sizeof(float));
    }
}

Csa2CompressHostResult reference_csa2_compress_host(
    std::span<const float> wkv_raw_f32, std::span<const float> wgate_raw_f32,
    std::span<const double> latent_norm, float norm_epsilon, std::int32_t head_dim,
    std::int32_t compress_ratio, std::int32_t start_pos, std::int32_t seq_len,
    std::vector<float>& ca_kv_state, std::vector<float>& ca_score_state, std::int32_t ca_slots,
    bool is_ragged) {
    Csa2CompressHostResult res;
    if (compress_ratio <= 0 || head_dim <= 0 || seq_len < 0) {
        throw std::invalid_argument("reference_csa2_compress_host: invalid geometry");
    }
    const auto D = static_cast<std::size_t>(head_dim);
    auto emit_normed = [&](std::span<const std::uint16_t> pre_bf16, std::int32_t origin_pos) {
        double sum_sq = 0.0;
        for (std::size_t d = 0; d < D; ++d) {
            const double v = static_cast<double>(bf16_bits_to_float(pre_bf16[d]));
            sum_sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(norm_epsilon));
        for (std::size_t d = 0; d < D; ++d) {
            const double v = static_cast<double>(bf16_bits_to_float(pre_bf16[d])) * inv * latent_norm[d];
            res.unrotated_latents_bf16.push_back(float_to_bf16_bits_rn(static_cast<float>(v)));
        }
        res.group_origin_positions.push_back(origin_pos);
    };

    std::vector<std::uint16_t> pre_bf16(D);
    if (compress_ratio == 1) {
        for (std::int32_t t = 0; t < seq_len; ++t) {
            for (std::size_t d = 0; d < D; ++d) {
                pre_bf16[d] = float_to_bf16_bits_rn(wkv_raw_f32[static_cast<std::size_t>(t) * D + d]);
            }
            emit_normed(pre_bf16, start_pos + t);
        }
        return res;
    }

    if (compress_ratio != 2) {
        throw std::invalid_argument("reference_csa2_compress_host: only compress_ratio 1 or 2 supported");
    }
    if (ca_slots < compress_ratio || !std::has_single_bit(static_cast<std::uint32_t>(ca_slots))) {
        throw std::invalid_argument(
            "reference_csa2_compress_host: ca_slots must be a power of two >= compress_ratio");
    }
    const std::size_t state_elems = static_cast<std::size_t>(ca_slots) * D;
    if (ca_kv_state.size() < state_elems) { ca_kv_state.assign(state_elems, 0.0F); }
    if (ca_score_state.size() < state_elems) {
        ca_score_state.assign(state_elems, -std::numeric_limits<float>::infinity());
    }
    const std::int32_t slot_mask = ca_slots - 1;
    for (std::int32_t t = 0; t < seq_len; ++t) {
        const std::int32_t pos  = start_pos + t;
        const std::int32_t slot = (pos >> 1) & slot_mask;
        if ((pos & 1) == 0) {
            const bool write_state = !is_ragged || (t == seq_len - 1);
            if (write_state) {
                for (std::size_t d = 0; d < D; ++d) {
                    ca_kv_state[static_cast<std::size_t>(slot) * D + d] =
                        wkv_raw_f32[static_cast<std::size_t>(t) * D + d];
                    ca_score_state[static_cast<std::size_t>(slot) * D + d] =
                        wgate_raw_f32[static_cast<std::size_t>(t) * D + d];
                }
            }
        } else {
            for (std::size_t d = 0; d < D; ++d) {
                const double left_kv =
                    (t == 0) ? static_cast<double>(ca_kv_state[static_cast<std::size_t>(slot) * D + d])
                             : static_cast<double>(wkv_raw_f32[static_cast<std::size_t>(t - 1) * D + d]);
                const double left_s =
                    (t == 0) ? static_cast<double>(ca_score_state[static_cast<std::size_t>(slot) * D + d])
                             : static_cast<double>(wgate_raw_f32[static_cast<std::size_t>(t - 1) * D + d]);
                const double right_kv = static_cast<double>(wkv_raw_f32[static_cast<std::size_t>(t) * D + d]);
                const double right_s  = static_cast<double>(wgate_raw_f32[static_cast<std::size_t>(t) * D + d]);
                const double max_s    = std::max(left_s, right_s);
                const double wl       = std::exp(left_s - max_s);
                const double wr       = std::exp(right_s - max_s);
                pre_bf16[d] = float_to_bf16_bits_rn(
                    static_cast<float>((wl * left_kv + wr * right_kv) / (wl + wr)));
            }
            emit_normed(pre_bf16, pos - 1);
        }
    }
    return res;
}

Csa2IndexerHostResult reference_csa2_sparse_indexer_f64(
    std::span<const double> index_q, std::span<const double> head_weights,
    std::span<const double> index_k, std::span<const std::int32_t> query_positions,
    Csa2IndexerGeometry g, bool is_candidate_source,
    std::span<const std::int32_t> candidates_in_ids,
    std::span<const std::int32_t> candidates_in_counts,
    std::span<const std::uint8_t> slot_owned_mask) {
    if (!g.valid()) { throw std::invalid_argument("reference_csa2_sparse_indexer_f64: invalid geometry"); }
    const auto Q       = static_cast<std::int32_t>(query_positions.size());
    const auto K_len   = static_cast<std::int32_t>(index_k.size() / static_cast<std::size_t>(g.head_dim));
    const double scale = g.score_scale > 0.0F
                             ? static_cast<double>(g.score_scale)
                             : 1.0 / std::sqrt(static_cast<double>(g.head_dim) *
                                               static_cast<double>(g.index_heads));

    Csa2IndexerHostResult out;
    out.slot_ids.assign(static_cast<std::size_t>(Q) * static_cast<std::size_t>(g.top_k), -1);
    out.slot_counts.assign(static_cast<std::size_t>(Q), 0);
    out.slot_keys.assign(static_cast<std::size_t>(Q) * static_cast<std::size_t>(g.top_k), 0ULL);
    if (is_candidate_source && g.candidate_topk_blocks > 0) {
        out.cand_block_ids.assign(
            static_cast<std::size_t>(Q) * static_cast<std::size_t>(g.candidate_topk_blocks), -1);
        out.cand_counts.assign(static_cast<std::size_t>(Q), 0);
        out.cand_keys.assign(
            static_cast<std::size_t>(Q) * static_cast<std::size_t>(g.candidate_topk_blocks), 0ULL);
    }

    const bool has_cand_in = !candidates_in_ids.empty() && g.candidate_block_size > 0;
    const auto cand_stride = has_cand_in ? static_cast<std::int32_t>(candidates_in_ids.size() / static_cast<std::size_t>(Q)) : 0;

    for (std::int32_t q = 0; q < Q; ++q) {
        const std::int32_t pos = query_positions[static_cast<std::size_t>(q)];
        const std::int32_t Cq  = pos >= 0 ? ((pos + 1) / g.compress_ratio) : 0;
        const std::int32_t vis = std::min(Cq, K_len);
        if (vis <= 0) { continue; }

        std::vector<std::uint8_t> allowed_slot(static_cast<std::size_t>(vis), 1U);
        if (has_cand_in) {
            std::fill(allowed_slot.begin(), allowed_slot.end(), 0U);
            const std::int32_t nc = candidates_in_counts[static_cast<std::size_t>(q)];
            for (std::int32_t bi = 0; bi < nc; ++bi) {
                const std::int32_t blk = candidates_in_ids[static_cast<std::size_t>(q) * static_cast<std::size_t>(cand_stride) + static_cast<std::size_t>(bi)];
                if (blk < 0) { continue; }
                const std::int32_t s0 = blk * g.candidate_block_size;
                const std::int32_t s1 = std::min(vis, s0 + g.candidate_block_size);
                for (std::int32_t s = s0; s < s1; ++s) { allowed_slot[static_cast<std::size_t>(s)] = 1U; }
            }
        }

        std::vector<std::pair<double, std::int32_t>> slot_scores;
        slot_scores.reserve(static_cast<std::size_t>(vis));
        std::vector<double> dense_scores(static_cast<std::size_t>(vis),
                                         -std::numeric_limits<double>::infinity());

        for (std::int32_t j = 0; j < vis; ++j) {
            if (!allowed_slot[static_cast<std::size_t>(j)]) { continue; }
            if (!slot_owned_mask.empty() && !slot_owned_mask[static_cast<std::size_t>(j)]) { continue; }
            double total = 0.0;
            for (std::int32_t h = 0; h < g.index_heads; ++h) {
                const std::size_t q_off =
                    (static_cast<std::size_t>(q) * static_cast<std::size_t>(g.index_heads) +
                     static_cast<std::size_t>(h)) *
                    static_cast<std::size_t>(g.head_dim);
                const std::size_t k_off =
                    static_cast<std::size_t>(j) * static_cast<std::size_t>(g.head_dim);
                double dot = 0.0;
                for (std::int32_t d = 0; d < g.head_dim; ++d) {
                    dot += index_q[q_off + static_cast<std::size_t>(d)] *
                           index_k[k_off + static_cast<std::size_t>(d)];
                }
                const double w =
                    head_weights[static_cast<std::size_t>(q) * static_cast<std::size_t>(g.index_heads) +
                                 static_cast<std::size_t>(h)] *
                    scale;
                total += w * std::max(0.0, dot);
            }
            dense_scores[static_cast<std::size_t>(j)] = total;
            slot_scores.emplace_back(total, j);
        }

        auto cmp_desc = [](const std::pair<double, std::int32_t>& a,
                           const std::pair<double, std::int32_t>& b) {
            if (a.first != b.first) { return a.first > b.first; }
            return a.second < b.second;
        };

        // Level-1 candidate block selection (L20): pin last block = floor((Cq - 1) / B_c) to +inf
        // ONLY in block scores, leaving per-slot dense_scores untouched for top-512!
        if (is_candidate_source && g.candidate_topk_blocks > 0) {
            const std::int32_t B_c        = g.candidate_block_size;
            const std::int32_t num_blocks = (vis + B_c - 1) / B_c;
            const std::int32_t pin_blk    = Csa2Geometry::pinned_candidate_block(Cq, B_c);
            std::vector<std::pair<double, std::int32_t>> blk_scores;
            blk_scores.reserve(static_cast<std::size_t>(num_blocks));
            for (std::int32_t b = 0; b < num_blocks; ++b) {
                double best   = -std::numeric_limits<double>::infinity();
                bool any_here = false;
                const std::int32_t s0 = b * B_c;
                const std::int32_t s1 = std::min(vis, s0 + B_c);
                for (std::int32_t s = s0; s < s1; ++s) {
                    if (!slot_owned_mask.empty() && !slot_owned_mask[static_cast<std::size_t>(s)]) {
                        continue;
                    }
                    any_here = true;
                    best     = std::max(best, dense_scores[static_cast<std::size_t>(s)]);
                }
                if (!any_here) { continue; }
                if (b == pin_blk) { best = std::numeric_limits<double>::infinity(); }
                blk_scores.emplace_back(best, b);
            }
            const std::int32_t k_blk =
                std::min<std::int32_t>(g.candidate_topk_blocks, static_cast<std::int32_t>(blk_scores.size()));
            std::partial_sort(blk_scores.begin(), blk_scores.begin() + k_blk, blk_scores.end(), cmp_desc);
            out.cand_counts[static_cast<std::size_t>(q)] = k_blk;
            std::vector<std::int32_t> sorted_blks(static_cast<std::size_t>(k_blk));
            for (std::int32_t i = 0; i < k_blk; ++i) {
                sorted_blks[static_cast<std::size_t>(i)] = blk_scores[static_cast<std::size_t>(i)].second;
                out.cand_keys[static_cast<std::size_t>(q) * static_cast<std::size_t>(g.candidate_topk_blocks) +
                              static_cast<std::size_t>(i)] =
                    pack_candidate_order_key(static_cast<float>(blk_scores[static_cast<std::size_t>(i)].first),
                                             blk_scores[static_cast<std::size_t>(i)].second);
            }
            std::sort(sorted_blks.begin(), sorted_blks.end());
            for (std::int32_t i = 0; i < k_blk; ++i) {
                out.cand_block_ids[static_cast<std::size_t>(q) * static_cast<std::size_t>(g.candidate_topk_blocks) +
                                   static_cast<std::size_t>(i)] = sorted_blks[static_cast<std::size_t>(i)];
            }
        }

        const std::int32_t k_slots =
            std::min<std::int32_t>(g.top_k, static_cast<std::int32_t>(slot_scores.size()));
        std::partial_sort(slot_scores.begin(), slot_scores.begin() + k_slots, slot_scores.end(), cmp_desc);
        out.slot_counts[static_cast<std::size_t>(q)] = k_slots;
        std::vector<std::int32_t> sorted_slots(static_cast<std::size_t>(k_slots));
        for (std::int32_t i = 0; i < k_slots; ++i) {
            sorted_slots[static_cast<std::size_t>(i)] = slot_scores[static_cast<std::size_t>(i)].second;
            out.slot_keys[static_cast<std::size_t>(q) * static_cast<std::size_t>(g.top_k) +
                          static_cast<std::size_t>(i)] =
                pack_candidate_order_key(static_cast<float>(slot_scores[static_cast<std::size_t>(i)].first),
                                         slot_scores[static_cast<std::size_t>(i)].second);
        }
        std::sort(sorted_slots.begin(), sorted_slots.end());
        for (std::int32_t i = 0; i < k_slots; ++i) {
            out.slot_ids[static_cast<std::size_t>(q) * static_cast<std::size_t>(g.top_k) +
                         static_cast<std::size_t>(i)] = sorted_slots[static_cast<std::size_t>(i)];
        }
    }
    return out;
}

void reference_csa2_candidate_block_merge(std::span<const std::uint64_t> gathered_keys,
                                          std::int32_t num_queries, std::int32_t topk_blocks,
                                          std::uint32_t cp_size,
                                          std::vector<std::int32_t>& out_block_ids,
                                          std::vector<std::int32_t>& out_counts) {
    out_block_ids.assign(static_cast<std::size_t>(num_queries) * static_cast<std::size_t>(topk_blocks), -1);
    out_counts.assign(static_cast<std::size_t>(num_queries), 0);
    for (std::int32_t q = 0; q < num_queries; ++q) {
        std::vector<std::uint64_t> keys;
        keys.reserve(static_cast<std::size_t>(topk_blocks) * cp_size);
        for (std::uint32_t r = 0; r < cp_size; ++r) {
            const std::size_t base =
                (static_cast<std::size_t>(r) * static_cast<std::size_t>(num_queries) +
                 static_cast<std::size_t>(q)) *
                static_cast<std::size_t>(topk_blocks);
            for (std::int32_t i = 0; i < topk_blocks; ++i) {
                const std::uint64_t k = gathered_keys[base + static_cast<std::size_t>(i)];
                if (k != 0ULL) { keys.push_back(k); }
            }
        }
        std::sort(keys.begin(), keys.end(), std::greater<std::uint64_t>{});
        // Deduplicate by block_id keeping highest score (needed if a block spans pages across CP ranks).
        std::vector<std::int32_t> kept;
        kept.reserve(static_cast<std::size_t>(topk_blocks));
        for (const auto k : keys) {
            const std::int32_t id = unpack_candidate_id(k);
            if (std::find(kept.begin(), kept.end(), id) != kept.end()) { continue; }
            kept.push_back(id);
            if (static_cast<std::int32_t>(kept.size()) == topk_blocks) { break; }
        }
        std::sort(kept.begin(), kept.end());
        out_counts[static_cast<std::size_t>(q)] = static_cast<std::int32_t>(kept.size());
        for (std::size_t i = 0; i < kept.size(); ++i) {
            out_block_ids[static_cast<std::size_t>(q) * static_cast<std::size_t>(topk_blocks) + i] = kept[i];
        }
    }
}

void reference_csa2_index_topk_merge(std::span<const std::uint64_t> gathered_keys,
                                     std::int32_t num_queries, std::int32_t top_k,
                                     std::uint32_t slots_per_page, std::uint32_t cp_rank,
                                     std::uint32_t cp_size,
                                     std::vector<std::int32_t>& out_slot_ids,
                                     std::vector<std::int32_t>& out_counts) {
    out_slot_ids.assign(static_cast<std::size_t>(num_queries) * static_cast<std::size_t>(top_k), -1);
    out_counts.assign(static_cast<std::size_t>(num_queries), 0);
    for (std::int32_t q = 0; q < num_queries; ++q) {
        std::vector<std::uint64_t> keys;
        keys.reserve(static_cast<std::size_t>(top_k) * cp_size);
        for (std::uint32_t r = 0; r < cp_size; ++r) {
            const std::size_t base =
                (static_cast<std::size_t>(r) * static_cast<std::size_t>(num_queries) +
                 static_cast<std::size_t>(q)) *
                static_cast<std::size_t>(top_k);
            for (std::int32_t i = 0; i < top_k; ++i) {
                const std::uint64_t k = gathered_keys[base + static_cast<std::size_t>(i)];
                if (k != 0ULL) { keys.push_back(k); }
            }
        }
        const std::size_t take = std::min<std::size_t>(static_cast<std::size_t>(top_k), keys.size());
        std::partial_sort(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(take), keys.end(),
                          std::greater<std::uint64_t>{});
        std::vector<std::int32_t> local;
        local.reserve(take);
        for (std::size_t i = 0; i < take; ++i) {
            const std::int32_t slot = unpack_candidate_id(keys[i]);
            const std::uint32_t page_owner =
                (static_cast<std::uint32_t>(slot) / slots_per_page) % cp_size;
            if (page_owner == cp_rank) { local.push_back(slot); }
        }
        std::sort(local.begin(), local.end());
        out_counts[static_cast<std::size_t>(q)] = static_cast<std::int32_t>(local.size());
        for (std::size_t i = 0; i < local.size(); ++i) {
            out_slot_ids[static_cast<std::size_t>(q) * static_cast<std::size_t>(top_k) + i] = local[i];
        }
    }
}

void reference_csa2_attention_seq_f64(
    std::span<const double> query_f64, std::span<const std::uint8_t> before_swa_ring,
    std::int32_t before_frontier, std::span<const std::uint8_t> temp_swa,
    std::span<const std::int32_t> query_positions, std::span<const double> compressed_kv_f64,
    std::span<const std::int32_t> selected_slots, std::span<const std::int32_t> selected_counts,
    std::span<const double> attn_sink_f64, std::int32_t swa_valid_floor,
    bool bidirectional_temp_kv, Csa2Geometry g, context::KvQuantFormat swa_quant,
    std::uint32_t cp_rank, std::uint32_t cp_size, double scale, std::vector<double>& out_f64,
    std::vector<double>& lse_f64, const RopeSpec* inverse_rope,
    std::span<const float> inverse_rope_inv_freq, std::span<const float> temp_swa_scales) {
    const auto Q          = static_cast<std::int32_t>(query_positions.size());
    const auto Hq         = g.query_heads;
    const auto D          = g.head_dim;
    const double sm_scale = scale > 0.0 ? scale : (1.0 / std::sqrt(static_cast<double>(D)));
    Csa2KvFormat fmt{};
    fmt.swa_kv_quant              = swa_quant;
    const bool is_planar          = Csa2KvFormat::swa_is_planar(swa_quant);
    const std::size_t row_b       = fmt.swa_code_row_bytes(D);
    const std::int32_t local_slts = g.local_swa_ring_slots(cp_size);
    const std::int32_t topk_str = !selected_slots.empty() && Q > 0
                                      ? static_cast<std::int32_t>(selected_slots.size() / static_cast<std::size_t>(Q))
                                      : 0;

    out_f64.assign(static_cast<std::size_t>(Q) * static_cast<std::size_t>(Hq) * static_cast<std::size_t>(D), 0.0);
    lse_f64.assign(static_cast<std::size_t>(Q) * static_cast<std::size_t>(Hq),
                   -std::numeric_limits<double>::infinity());

    std::vector<double> kv_vec(static_cast<std::size_t>(D));
    for (std::int32_t q = 0; q < Q; ++q) {
        const std::int32_t qpos = query_positions[static_cast<std::size_t>(q)];
        if (qpos < 0) { continue; }

        // Gather all visible KV vectors (NO deduplication between SWA and compressed slots!).
        std::vector<std::vector<double>> keys_vals;

        // 1. SWA keys from before_swa_ring [lo_hist, hi_hist) owned by cp_rank
        const std::int32_t hist_end = std::min(before_frontier, qpos + 1);
        const std::int32_t win_lo =
            bidirectional_temp_kv
                ? std::max(swa_valid_floor, std::max(0, before_frontier - g.window_size))
                : std::max(swa_valid_floor, std::max(0, qpos - g.window_size + 1));
        for (std::int32_t p = win_lo; p < hist_end; ++p) {
            if (Csa2Geometry::swa_owner_rank(p, cp_size) != cp_rank) { continue; }
            const std::int32_t lslot = g.swa_local_slot(p, cp_size);
            csa2_decode_swa_ring_slot(before_swa_ring, D, local_slts, lslot, swa_quant, kv_vec);
            keys_vals.push_back(kv_vec);
        }

        // 2. SWA keys from temp_swa (current step)
        for (std::int32_t t = 0; t < Q; ++t) {
            const std::int32_t tpos = query_positions[static_cast<std::size_t>(t)];
            if (tpos < before_frontier || Csa2Geometry::swa_owner_rank(tpos, cp_size) != cp_rank) {
                continue;
            }
            if (!bidirectional_temp_kv) {
                if (tpos < win_lo || tpos > qpos) { continue; }
            }
            if (is_planar) {
                csa2_dequantize_fp8_pertoken_f32(
                    temp_swa.subspan(static_cast<std::size_t>(t) * row_b, row_b),
                    temp_swa_scales[static_cast<std::size_t>(t)], kv_vec);
            } else {
                csa2_decode_swa_slot(temp_swa.subspan(static_cast<std::size_t>(t) * row_b, row_b),
                                     D, swa_quant, kv_vec);
            }
            keys_vals.push_back(kv_vec);
        }

        // 3. Compressed KV keys from selected_slots (already filtered to this cp_rank)
        if (g.compress_ratio > 0 && !selected_slots.empty() && !compressed_kv_f64.empty()) {
            const std::int32_t ns = selected_counts[static_cast<std::size_t>(q)];
            for (std::int32_t i = 0; i < ns; ++i) {
                const std::int32_t slot =
                    selected_slots[static_cast<std::size_t>(q) * static_cast<std::size_t>(topk_str) +
                                   static_cast<std::size_t>(i)];
                if (slot < 0) { continue; }
                const std::size_t off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(D);
                kv_vec.assign(compressed_kv_f64.begin() + static_cast<std::ptrdiff_t>(off),
                              compressed_kv_f64.begin() + static_cast<std::ptrdiff_t>(off + static_cast<std::size_t>(D)));
                keys_vals.push_back(kv_vec);
            }
        }

        const bool has_sink = !attn_sink_f64.empty();
        if (keys_vals.empty() && !has_sink) { continue; }

        for (std::int32_t h = 0; h < Hq; ++h) {
            const std::size_t q_off =
                (static_cast<std::size_t>(q) * static_cast<std::size_t>(Hq) +
                 static_cast<std::size_t>(h)) *
                static_cast<std::size_t>(D);
            double max_logit = has_sink ? attn_sink_f64[static_cast<std::size_t>(h)]
                                        : -std::numeric_limits<double>::infinity();
            std::vector<double> logits(keys_vals.size());
            for (std::size_t k = 0; k < keys_vals.size(); ++k) {
                double dot = 0.0;
                for (std::int32_t d = 0; d < D; ++d) {
                    dot += query_f64[q_off + static_cast<std::size_t>(d)] * keys_vals[k][static_cast<std::size_t>(d)];
                }
                logits[k] = dot * sm_scale;
                max_logit = std::max(max_logit, logits[k]);
            }
            double sum_exp = has_sink ? std::exp(attn_sink_f64[static_cast<std::size_t>(h)] - max_logit) : 0.0;
            std::vector<double> acc(static_cast<std::size_t>(D), 0.0);
            for (std::size_t k = 0; k < keys_vals.size(); ++k) {
                const double w = std::exp(logits[k] - max_logit);
                sum_exp += w;
                for (std::int32_t d = 0; d < D; ++d) {
                    acc[static_cast<std::size_t>(d)] += w * keys_vals[k][static_cast<std::size_t>(d)];
                }
            }
            const std::size_t lse_idx =
                static_cast<std::size_t>(q) * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(h);
            lse_f64[lse_idx] = max_logit + std::log(sum_exp);
            for (std::int32_t d = 0; d < D; ++d) {
                out_f64[q_off + static_cast<std::size_t>(d)] = acc[static_cast<std::size_t>(d)] / sum_exp;
            }
            if (inverse_rope != nullptr) {
                const std::int32_t rdim =
                    inverse_rope->rotary_dim == 0 ? D : inverse_rope->rotary_dim;
                const std::int32_t half_r = rdim / 2;
                const double log_theta    = std::log(static_cast<double>(inverse_rope->theta));
                const double att_s        = static_cast<double>(inverse_rope->attention_scale);
                for (std::int32_t pair = 0; pair < half_r; ++pair) {
                    const double freq =
                        !inverse_rope_inv_freq.empty()
                            ? static_cast<double>(inverse_rope_inv_freq[static_cast<std::size_t>(pair)])
                            : std::exp(-log_theta * (2.0 * static_cast<double>(pair) /
                                                     static_cast<double>(rdim)));
                    const double ang = static_cast<double>(qpos) * freq;
                    const double cs  = std::cos(ang) * att_s;
                    const double sn =
                        (inverse_rope->inverse ? -std::sin(ang) : std::sin(ang)) * att_s;
                    const std::int32_t i0 =
                        inverse_rope->rotary_offset +
                        (inverse_rope->layout == RopeLayout::Interleaved ? 2 * pair : pair);
                    const std::int32_t i1 =
                        inverse_rope->rotary_offset +
                        (inverse_rope->layout == RopeLayout::Interleaved ? 2 * pair + 1
                                                                         : pair + half_r);
                    const double x0 = out_f64[q_off + static_cast<std::size_t>(i0)];
                    const double x1 = out_f64[q_off + static_cast<std::size_t>(i1)];
                    out_f64[q_off + static_cast<std::size_t>(i0)] = x0 * cs - x1 * sn;
                    out_f64[q_off + static_cast<std::size_t>(i1)] = x1 * cs + x0 * sn;
                }
            }
        }
    }
}

} // namespace ninfer::ops::common
