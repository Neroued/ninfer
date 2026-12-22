#pragma once

#include "ninfer/core/weight_bank.h"
#include "ninfer/core/weight_view.h"
#include "common/quant/csf32.h"
#include "common/quant/nvfp4.h"
#include "common/testing/linear/reference.h"
#include "common/testing/parallel_for.h"
#include "common/testing/prng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::common {

// Pure-CPU float -> FP16 IEEE-754 bits helper (normal/zero range used by synthetic scales).
[[nodiscard]] inline std::uint16_t float_to_fp16_bits_host(float v) noexcept {
    if (v == 0.0F) { return 0; }
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000U;
    int exp                  = static_cast<int>((u >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant       = u & 0x007FFFFFU;
    if (exp <= 0) { return static_cast<std::uint16_t>(sign); }
    if (exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7BFFU); }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

// Pure-CPU float -> FP8 E4M3FN byte helper (O(1) RNE finite sat, positive or signed).
[[nodiscard]] inline std::uint8_t float_to_fp8_e4m3fn_host(float v) noexcept {
    if (v == 0.0F) { return 0; }
    const bool neg    = v < 0.0F;
    const float av    = std::min(std::fabs(v), 448.0F);
    std::uint32_t raw = 0;
    if (av < 0.015625F) {
        const float scaled = av * 512.0F;
        raw                = static_cast<std::uint32_t>(scaled);
        const float frac   = scaled - static_cast<float>(raw);
        if (frac > 0.5F || (frac == 0.5F && (raw & 1U) != 0U)) { ++raw; }
    } else {
        std::uint32_t u = 0;
        std::memcpy(&u, &av, 4);
        const std::uint32_t exp_fp8 = ((u >> 23) & 0xFFU) - 120U;
        const std::uint32_t mant    = (u >> 20) & 7U;
        raw                         = (exp_fp8 << 3) | mant;
        const std::uint32_t rem     = u & 0xFFFFFU;
        if (rem > 0x80000U || (rem == 0x80000U && (raw & 1U) != 0U)) { ++raw; }
        if (raw > 0x7EU) { raw = 0x7EU; }
    }
    return static_cast<std::uint8_t>(raw | (neg ? 0x80U : 0x00U));
}

[[nodiscard]] inline std::uint8_t float_to_fp4_e2m1_host(float v) noexcept {
    static constexpr float kVals[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const std::uint8_t sign         = v < 0.0F ? 0x08U : 0x00U;
    const float av                  = std::fabs(v);
    std::uint8_t best               = 0;
    float best_err                  = std::fabs(av - kVals[0]);
    for (std::uint8_t i = 1; i < 8; ++i) {
        const float err = std::fabs(av - kVals[i]);
        if (err < best_err) {
            best_err = err;
            best     = i;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

// Owns aligned host backing storage and metadata for a synthetic 2D or 3D WeightParent.
struct SyntheticWeightBank {
    std::vector<std::byte> storage;
    std::vector<float> matrix_scales;
    WeightParent parent{};
    WeightBankLayout bank_layout{};
    WeightBankView bank_view{};
    Weight single_weight{};

    void bind_views(std::uint64_t matrices, std::uint64_t rows) {
        parent.memory_kind   = MemoryKind::Cpu;
        parent.device_id     = -1;
        parent.data          = storage.data();
        parent.matrix_scales = matrix_scales;
        if (matrices >= 1) {
            WeightBankRegion reg{};
            reg.row_begin  = 0;
            reg.rows       = rows;
            reg.row_stride = rows;
            reg.count      = static_cast<std::uint32_t>(matrices);
            bank_layout    = describe_weight_bank(parent.geometry, reg);
            bank_view      = bind_weight_bank(parent, bank_layout);
        }
        if (matrices == 1) {
            WeightView wv;
            wv.shape = {rows, parent.geometry.shape.back()};
            wv.parts = {{&parent, 0, parent.geometry.elements}};
            single_weight = native_weight(wv, 1.0F);
        }
    }
};

// Synthesizes a valid quantized bank [matrices, rows, cols] (or 2D [rows, cols] if matrices == 1
// and layout requires 2D such as RowScale/RowSplit/BlockScaleK16M128x4).
inline SyntheticWeightBank make_synthetic_moe_bank(QType format, QuantLayout layout,
                                                   std::uint64_t matrices, std::uint64_t rows,
                                                   std::uint64_t cols, std::uint64_t seed,
                                                   float weight_amp = 0.25F) {
    SyntheticWeightBank out;
    std::uint64_t rng_seq = 0;
    auto rand_signed = [&]() -> float {
        return test_util::uniform_f32(rng_seq++, seed, -weight_amp, weight_amp);
    };

    const bool use_2d_shape =
        (matrices == 1) &&
        (layout == QuantLayout::RowScale || layout == QuantLayout::BlockScaleK16M128x4 ||
         layout == QuantLayout::RowSplit);
    std::vector<std::uint64_t> shape;
    if (use_2d_shape) {
        shape = {rows, cols};
    } else if (layout == QuantLayout::RowSplit || layout == QuantLayout::RowScale) {
        // RowSplit/RowScale store 2D [matrices * rows, cols] in weight_storage_geometry.
        shape = {matrices * rows, cols};
    } else {
        shape = {matrices, rows, cols};
    }

    if (layout == QuantLayout::Csf32) {
        const std::uint64_t scols = cols / 16;
        std::vector<std::uint8_t> raw_scales(matrices * rows * scols);
        std::vector<std::uint8_t> raw_codes(matrices * rows * (cols / 2));
        out.matrix_scales.resize(matrices);
        for (std::uint64_t m = 0; m < matrices; ++m) {
            out.matrix_scales[m] = 0.04F + 0.01F * static_cast<float>((m % 5) + 1);
        }
        const std::uint64_t total_rows = matrices * rows;
        parallel_for_range(
            static_cast<std::size_t>(total_rows),
            static_cast<std::size_t>(total_rows * cols),
            [&](std::size_t r_begin, std::size_t r_end) {
                for (std::size_t mr = r_begin; mr < r_end; ++mr) {
                    const std::uint64_t m = mr / rows;
                    const std::uint64_t r = mr % rows;
                    for (std::uint64_t g = 0; g < scols; ++g) {
                        const std::uint64_t gidx = mr * scols + g;
                        const std::uint64_t h0 =
                            test_util::splitmix64((gidx * 2U) ^ (seed * 0x9e3779b97f4a7c15ULL));
                        const std::uint64_t h1 =
                            test_util::splitmix64((gidx * 2U + 1U) ^ (seed * 0x9e3779b97f4a7c15ULL));
                        const bool outlier = ((h0 & 63U) == 0U);
                        const std::uint8_t base_s =
                            static_cast<std::uint8_t>(48 + ((r + m * 3) % 12));
                        const std::uint8_t s =
                            outlier ? static_cast<std::uint8_t>(base_s + 22)
                                    : static_cast<std::uint8_t>(base_s + (h1 % 10));
                        raw_scales[gidx] = s;
                        for (std::uint64_t j = 0; j < 16; j += 2) {
                            const std::uint64_t e0 = mr * cols + g * 16 + j;
                            const std::uint8_t n0  = float_to_fp4_e2m1_host(
                                test_util::uniform_f32(e0, seed, -weight_amp, weight_amp) * 12.0F);
                            const std::uint8_t n1 = float_to_fp4_e2m1_host(
                                test_util::uniform_f32(e0 + 1, seed, -weight_amp, weight_amp) *
                                12.0F);
                            raw_codes[mr * (cols / 2) + g * 8 + (j / 2)] =
                                static_cast<std::uint8_t>(n0 | (n1 << 4));
                        }
                    }
                }
            });
        const auto enc = csf32_encode_bank_scales(matrices, rows, cols, raw_scales.data());
        WeightLayoutParameters params{};
        params.exception_count = enc.exceptions.size();
        out.parent.geometry    = weight_geometry(format, layout, shape, params);
        out.storage.assign(out.parent.geometry.bytes, std::byte{0});
        const auto& g = out.parent.geometry;
        std::memcpy(out.storage.data(), raw_codes.data(), raw_codes.size());
        std::memcpy(out.storage.data() + g.matrix_scale_offset, out.matrix_scales.data(),
                    out.matrix_scales.size() * sizeof(float));
        std::memcpy(out.storage.data() + g.csf.bases_offset, enc.bases.data(), enc.bases.size());
        std::memcpy(out.storage.data() + g.csf.nibbles_offset, enc.nibbles.data(),
                    enc.nibbles.size());
        std::memcpy(out.storage.data() + g.csf.offsets_offset, enc.offsets.data(),
                    enc.offsets.size() * sizeof(std::uint16_t));
        std::memcpy(out.storage.data() + g.csf.page_bases_offset, enc.page_bases.data(),
                    enc.page_bases.size() * sizeof(std::uint32_t));
        if (!enc.exceptions.empty()) {
            std::memcpy(out.storage.data() + g.csf.exceptions_offset, enc.exceptions.data(),
                        enc.exceptions.size() * sizeof(std::uint16_t));
        }
        out.bind_views(matrices, rows);
        return out;
    }

    out.parent.geometry = weight_geometry(format, layout, shape);
    const auto& g       = out.parent.geometry;
    out.storage.assign(g.bytes, std::byte{0});

    if (format == QType::BF16) {
        auto* dst = reinterpret_cast<std::uint16_t*>(out.storage.data());
        parallel_for_range(
            static_cast<std::size_t>(g.elements), static_cast<std::size_t>(g.elements),
            [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    dst[i] = float_to_bf16_bits_rn(
                        test_util::uniform_f32(i, seed, -weight_amp, weight_amp));
                }
            });
    } else if (format == QType::NVFP4 || format == QType::NVFP4_MUL) {
        out.matrix_scales.resize(matrices);
        const std::uint64_t scols   = cols / 16;
        const std::uint64_t s_mat_b = rows * g.scale_row_bytes;
        const std::uint64_t c_mat_b = rows * g.code_bytes_per_row;
        for (std::uint64_t m = 0; m < matrices; ++m) {
            out.matrix_scales[m] = (format == QType::NVFP4)
                                       ? (8.0F + 2.0F * static_cast<float>(m % 4))
                                       : (0.05F + 0.015F * static_cast<float>((m % 4) + 1));
        }
        const std::uint64_t total_rows = matrices * rows;
        parallel_for_range(
            static_cast<std::size_t>(total_rows),
            static_cast<std::size_t>(total_rows * cols),
            [&](std::size_t r_begin, std::size_t r_end) {
                for (std::size_t mr = r_begin; mr < r_end; ++mr) {
                    const std::uint64_t m = mr / rows;
                    const std::uint64_t r = mr % rows;
                    auto* c_dst = reinterpret_cast<std::uint8_t*>(out.storage.data() + m * c_mat_b);
                    auto* s_dst = reinterpret_cast<std::uint8_t*>(
                        out.storage.data() + g.scale_offset + m * s_mat_b);
                    for (std::uint64_t grp = 0; grp < scols; ++grp) {
                        const std::uint8_t sb = float_to_fp8_e4m3fn_host(
                            0.5F + 0.25F * static_cast<float>((r + grp) % 4));
                        s_dst[nvfp4_scale_byte_offset(static_cast<int>(r), static_cast<int>(grp),
                                                      static_cast<int>(cols))] = sb;
                        for (std::uint64_t j = 0; j < 16; j += 2) {
                            const std::uint64_t e0 = mr * cols + grp * 16 + j;
                            const std::uint8_t n0  = float_to_fp4_e2m1_host(
                                test_util::uniform_f32(e0, seed, -weight_amp, weight_amp) * 16.0F);
                            const std::uint8_t n1 = float_to_fp4_e2m1_host(
                                test_util::uniform_f32(e0 + 1, seed, -weight_amp, weight_amp) *
                                16.0F);
                            c_dst[r * (cols / 2) + grp * 8 + (j / 2)] =
                                static_cast<std::uint8_t>(n0 | (n1 << 4));
                        }
                    }
                }
            });
        std::memcpy(out.storage.data() + g.matrix_scale_offset, out.matrix_scales.data(),
                    out.matrix_scales.size() * sizeof(float));
    } else if (format == QType::FP8_E4M3FN_BLOCK128X128_BF16 ||
               format == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
               format == QType::FP8_E4M3FN_BLOCK64X64_BF16) {
        const std::uint64_t blk =
            (format == QType::FP8_E4M3FN_BLOCK64X64_BF16) ? 64ULL : 128ULL;
        const bool fp32_s = (format == QType::FP8_E4M3FN_BLOCK128X128_FP32);
        auto* c_dst       = reinterpret_cast<std::uint8_t*>(out.storage.data());
        parallel_for_range(
            static_cast<std::size_t>(g.elements), static_cast<std::size_t>(g.elements) * 4U,
            [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    c_dst[i] = float_to_fp8_e4m3fn_host(
                        test_util::uniform_f32(i, seed, -weight_amp, weight_amp) * 4.0F);
                }
            });
        const std::uint64_t s_rows = (rows + blk - 1) / blk;
        const std::uint64_t s_cols = cols / blk;
        const std::uint64_t total  = matrices * s_rows * s_cols;
        if (fp32_s) {
            auto* s_dst = reinterpret_cast<float*>(out.storage.data() + g.scale_offset);
            for (std::uint64_t i = 0; i < total; ++i) {
                s_dst[i] = 0.08F + 0.03F * static_cast<float>(i % 5);
            }
        } else {
            auto* s_dst = reinterpret_cast<std::uint16_t*>(out.storage.data() + g.scale_offset);
            for (std::uint64_t i = 0; i < total; ++i) {
                s_dst[i] = float_to_bf16_bits_rn(0.08F + 0.03F * static_cast<float>(i % 5));
            }
        }
    } else if (format == QType::FP8_E4M3FN_ROW_BF16) {
        auto* c_dst = reinterpret_cast<std::uint8_t*>(out.storage.data());
        parallel_for_range(
            static_cast<std::size_t>(g.elements), static_cast<std::size_t>(g.elements) * 4U,
            [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    c_dst[i] = float_to_fp8_e4m3fn_host(
                        test_util::uniform_f32(i, seed, -weight_amp, weight_amp) * 4.0F);
                }
            });
        auto* s_dst = reinterpret_cast<std::uint16_t*>(out.storage.data() + g.scale_offset);
        for (std::uint64_t r = 0; r < matrices * rows; ++r) {
            s_dst[r] = float_to_bf16_bits_rn(0.08F + 0.02F * static_cast<float>(r % 7));
        }
    } else if (format == QType::MXFP8) {
        auto* c_dst = reinterpret_cast<std::uint8_t*>(out.storage.data());
        parallel_for_range(
            static_cast<std::size_t>(g.elements), static_cast<std::size_t>(g.elements) * 4U,
            [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) {
                    c_dst[i] = float_to_fp8_e4m3fn_host(
                        test_util::uniform_f32(i, seed, -weight_amp, weight_amp) * 4.0F);
                }
            });
        auto* s_dst = reinterpret_cast<std::uint8_t*>(out.storage.data() + g.scale_offset);
        const std::uint64_t total_groups = matrices * rows * (cols / 32);
        for (std::uint64_t i = 0; i < total_groups; ++i) {
            // UE8M0 exponents around 2^-3 .. 2^-1 (124..126)
            s_dst[i] = static_cast<std::uint8_t>(124 + (i % 3));
        }
    } else if (format == QType::FP4_E2M1_G256_FP32) {
        auto* c_dst = reinterpret_cast<std::uint8_t*>(out.storage.data());
        for (std::uint64_t i = 0; i < g.code_bytes; ++i) {
            const std::uint8_t n0 = float_to_fp4_e2m1_host(rand_signed() * 6.0F);
            const std::uint8_t n1 = float_to_fp4_e2m1_host(rand_signed() * 6.0F);
            c_dst[i]              = static_cast<std::uint8_t>(n0 | (n1 << 4));
        }
        auto* s_dst = reinterpret_cast<float*>(out.storage.data() + g.scale_offset);
        const std::uint64_t total_groups = matrices * rows * (cols / 256);
        for (std::uint64_t i = 0; i < total_groups; ++i) {
            s_dst[i] = 0.06F + 0.02F * static_cast<float>(i % 7);
        }
    } else if (format == QType::INT4_ROW_FP32) {
        auto* c_dst = reinterpret_cast<std::uint8_t*>(out.storage.data());
        for (std::uint64_t i = 0; i < g.code_bytes; ++i) {
            const int v0 = std::clamp(static_cast<int>(std::lround(rand_signed() * 7.0F)), -8, 7);
            const int v1 = std::clamp(static_cast<int>(std::lround(rand_signed() * 7.0F)), -8, 7);
            c_dst[i]     = static_cast<std::uint8_t>((v0 & 0x0F) | ((v1 & 0x0F) << 4));
        }
        auto* s_dst = reinterpret_cast<float*>(out.storage.data() + g.scale_offset);
        for (std::uint64_t r = 0; r < matrices * rows; ++r) {
            s_dst[r] = 0.04F + 0.015F * static_cast<float>(r % 7);
        }
    } else if (format == QType::Q4_G64_FP16 || format == QType::Q5_G64_FP16 ||
               format == QType::Q6_G64_FP16 || format == QType::Q8_G32_FP16) {
        const std::uint64_t gsz    = (format == QType::Q8_G32_FP16) ? 32ULL : 64ULL;
        const std::uint64_t groups = g.padded_columns / gsz;
        const std::uint64_t nrows  = matrices * rows;
        auto* c_dst                = reinterpret_cast<std::uint8_t*>(out.storage.data());
        auto* h_dst                = g.high_bytes
                                         ? reinterpret_cast<std::uint8_t*>(out.storage.data() + g.high_offset)
                                         : nullptr;
        auto* s_dst = reinterpret_cast<std::uint16_t*>(out.storage.data() + g.scale_offset);
        for (std::uint64_t r = 0; r < nrows; ++r) {
            for (std::uint64_t grp = 0; grp < groups; ++grp) {
                const std::uint64_t gi = r * groups + grp;
                const float scale      = (format == QType::Q8_G32_FP16) ? 0.004F
                                         : (format == QType::Q6_G64_FP16) ? 0.012F
                                         : (format == QType::Q5_G64_FP16) ? 0.025F
                                                                          : 0.045F;
                s_dst[gi]              = float_to_fp16_bits_host(scale);
                auto* cg               = c_dst + gi * 32;
                if (format == QType::Q8_G32_FP16) {
                    for (std::uint64_t j = 0; j < 32; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lround(rand_signed() / scale)),
                                                 -127, 127);
                        cg[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                } else if (format == QType::Q4_G64_FP16) {
                    for (std::uint64_t j = 0; j < 64; j += 2) {
                        const int q0 = std::clamp(static_cast<int>(std::lround(rand_signed() / scale)), -8, 7);
                        const int q1 = std::clamp(static_cast<int>(std::lround(rand_signed() / scale)), -8, 7);
                        cg[j / 2]    = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                } else if (format == QType::Q5_G64_FP16) {
                    auto* hg = h_dst + gi * 8;
                    std::memset(hg, 0, 8);
                    for (std::uint64_t j = 0; j < 64; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lround(rand_signed() / scale)), -16, 15);
                        const std::uint32_t u = static_cast<std::uint32_t>(q) & 0x1FU;
                        if ((j & 1U) == 0U) {
                            cg[j / 2] = static_cast<std::uint8_t>(u & 0x0FU);
                        } else {
                            cg[j / 2] = static_cast<std::uint8_t>(cg[j / 2] | ((u & 0x0FU) << 4));
                        }
                        if (u & 0x10U) { hg[j / 8] |= static_cast<std::uint8_t>(1U << (j & 7U)); }
                    }
                } else {
                    auto* hg = h_dst + gi * 16;
                    std::memset(hg, 0, 16);
                    for (std::uint64_t j = 0; j < 64; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lround(rand_signed() / scale)), -32, 31);
                        const std::uint32_t u = static_cast<std::uint32_t>(q) & 0x3FU;
                        if ((j & 1U) == 0U) {
                            cg[j / 2] = static_cast<std::uint8_t>(u & 0x0FU);
                        } else {
                            cg[j / 2] = static_cast<std::uint8_t>(cg[j / 2] | ((u & 0x0FU) << 4));
                        }
                        hg[j / 4] |= static_cast<std::uint8_t>(((u >> 4) & 0x03U) << ((j & 3U) * 2));
                    }
                }
            }
        }
    } else {
        throw std::invalid_argument("make_synthetic_moe_bank: unsupported QType");
    }

    out.bind_views(matrices, rows);
    return out;
}

} // namespace ninfer::ops::common
