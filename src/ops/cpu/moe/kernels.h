#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/ops/moe/types.h"
#include "common/quant/csf32.h"
#include "common/quant/nvfp4.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::ops::cpu_moe {

enum class CpuSimdTier : std::uint8_t {
    Scalar     = 0,
    Avx2       = 1,
    Avx512     = 2,
    Avx512Bf16 = 3,
};

struct CpuMoeMatrixView {
    QType qtype                = QType::BF16;
    QuantLayout layout         = QuantLayout::Contiguous;
    std::int32_t rows          = 0;
    std::int32_t cols          = 0;
    std::int32_t padded_cols   = 0;
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* high   = nullptr;
    const std::uint8_t* scales = nullptr;
    float matrix_scale         = 1.0F;
    Csf32ScaleView csf{};
};

inline float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) >> 15) & 1U;
    const std::uint32_t exp  = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
    const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x3FFU;
    std::uint32_t bits       = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign << 31;
        } else {
            int e          = -14;
            std::uint32_t m = mant;
            while ((m & 0x400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFU;
            bits = (sign << 31) | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = (sign << 31) | 0x7F800000U | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112U) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

inline float ue8m0_to_f32(std::uint8_t e) noexcept {
    if (e == 0xFFU) { return 0.0F; }
    if (e == 0U) { return std::bit_cast<float>(0x00400000U); } // 2^-127 subnormal
    return std::bit_cast<float>(static_cast<std::uint32_t>(e) << 23);
}

inline const std::array<float, 256>& fp8_e4m3fn_lut() noexcept {
    static const std::array<float, 256> kLut = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            const float sign = (i & 0x80) ? -1.0F : 1.0F;
            const int exp    = (i >> 3) & 0x0F;
            const int man    = i & 0x07;
            if (exp == 0) {
                t[i] = sign * std::ldexp(static_cast<float>(man), -9);
            } else if (exp == 15 && man == 7) {
                t[i] = 0.0F;
            } else {
                t[i] = sign * std::ldexp(1.0F + static_cast<float>(man) * 0.125F, exp - 7);
            }
        }
        return t;
    }();
    return kLut;
}

inline bool is_fp8_family_qtype(QType q) noexcept {
    return q == QType::FP8_E4M3FN_BLOCK128X128_BF16 || q == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
           q == QType::FP8_E4M3FN_BLOCK64X64_BF16 || q == QType::MXFP8;
}

inline int fp8_group_size(QType q, int K) noexcept {
    switch (q) {
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: return 128;
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:   return 64;
    case QType::MXFP8:                        return 32;
    default:                                  return K;
    }
}

inline float fp8_group_scale(const CpuMoeMatrixView& mat, int row, int g, int k_blks) noexcept {
    switch (mat.qtype) {
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: {
        const auto* sc = reinterpret_cast<const std::uint16_t*>(mat.scales);
        return bf16_to_f32(sc[static_cast<std::int64_t>(row / 128) * k_blks + g]);
    }
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: {
        const auto* sc = reinterpret_cast<const float*>(mat.scales);
        return sc[static_cast<std::int64_t>(row / 128) * k_blks + g];
    }
    case QType::FP8_E4M3FN_BLOCK64X64_BF16: {
        const auto* sc = reinterpret_cast<const std::uint16_t*>(mat.scales);
        return bf16_to_f32(sc[static_cast<std::int64_t>(row / 64) * k_blks + g]);
    }
    case QType::MXFP8:
        return ue8m0_to_f32(mat.scales[static_cast<std::int64_t>(row) * k_blks + g]);
    default:
        return 1.0F;
    }
}

inline float eval_act_f32(const MoeActivationSpec& spec, float gate, float up) noexcept {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu: {
        const float sig = 1.0F / (1.0F + std::exp(-gate));
        return (gate * sig) * up;
    }
    case MoeActivationKind::ClampedSwiGlu: {
        const float L   = spec.clamp_limit;
        const float g   = std::min(gate, L);
        const float u   = std::clamp(up, -L, L);
        const float sig = 1.0F / (1.0F + std::exp(-g));
        return (g * sig) * u;
    }
    case MoeActivationKind::SoftcappedSwiGlu: {
        const float cg = spec.gate_softcap;
        const float cu = spec.up_softcap;
        const float g  = cg * std::tanh(gate / cg);
        const float u  = cu * std::tanh(up / cu);
        const float s  = 1.0F / (1.0F + std::exp(-gate));
        return (g * s) * u;
    }
    case MoeActivationKind::GeGlu: {
        constexpr float kSqrt2OverPi = 0.7978845608028654F;
        constexpr float kCoeff       = 0.044715F;
        const float inner            = kSqrt2OverPi * (gate + kCoeff * gate * gate * gate);
        const float gelu             = 0.5F * gate * (1.0F + std::tanh(inner));
        return gelu * up;
    }
    case MoeActivationKind::Relu2: {
        const float r = gate > 0.0F ? gate : 0.0F;
        return (r * r) * up;
    }
    }
    return 0.0F;
}

using DotGateUpFn = void (*)(const CpuMoeMatrixView& mat, const float* const* x_cols, int cols,
                             int row0, int row_end, int intermediate, const MoeActivationSpec& act,
                             float* const* mid_cols) noexcept;

using DotGateUpBf16Fn = void (*)(const CpuMoeMatrixView& mat, const std::uint16_t* const* x_bf16,
                                 const float* const* x_f32, const std::uint8_t* bf16_safe, int cols,
                                 int row0, int row_end, int intermediate,
                                 const MoeActivationSpec& act, float* const* mid_cols) noexcept;

using CheckBf16SafeFn = bool (*)(const std::uint16_t* x_bf16, int hidden, QType qtype) noexcept;

using DotDownFn = void (*)(const CpuMoeMatrixView& mat, const float* const* mid_cols, int cols,
                           int row0, int row_end, const float* route_w,
                           float* const* acc_cols) noexcept;

struct CpuMoeKernelTable {
    DotGateUpFn gate_up          = nullptr;
    DotGateUpBf16Fn gate_up_bf16 = nullptr;
    CheckBf16SafeFn bf16_safe    = nullptr;
    DotDownFn down               = nullptr;
};

[[nodiscard]] CpuMoeKernelTable scalar_kernel_table() noexcept;
#if defined(__x86_64__) || defined(_M_X64)
[[nodiscard]] CpuMoeKernelTable avx2_kernel_table() noexcept;
[[nodiscard]] CpuMoeKernelTable avx512_kernel_table() noexcept;
[[nodiscard]] CpuMoeKernelTable avx512_bf16_kernel_table() noexcept;
#endif

} // namespace ninfer::ops::cpu_moe
