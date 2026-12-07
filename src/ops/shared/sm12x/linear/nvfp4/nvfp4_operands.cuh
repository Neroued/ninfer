#pragma once

#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::nvfp4 {

struct Nvfp4A16Operands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    int rows, k, tokens;
    float alpha;
};

struct Nvfp4A4Operands {
    const std::uint8_t* x;
    const std::uint8_t* x_scales;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    int rows, k, tokens;
    float alpha;
    Nvfp4ScaleLayout scale_layout;
};

template <class Schedule, class Operands>
inline void validate_nvfp4_operands(const Operands& p) {
    const auto aligned = [](const void* v, int alignment) {
        return v && (reinterpret_cast<std::uintptr_t>(v) % alignment) == 0;
    };
    if (p.rows <= 0 || (p.rows % 128) != 0 || p.k <= 0 || (p.k % 64) != 0 || p.tokens <= 0 ||
        !aligned(p.x, 16) || !aligned(p.codes, 16) || !aligned(p.scales, 16) ||
        !std::isfinite(p.alpha) || p.alpha <= 0.0F) {
        throw std::invalid_argument(
            "NVFP4 kernels require N % 128 == 0, K % 64 == 0, positive alpha, and 16B alignment");
    }
    if constexpr (requires { p.x_scales; }) {
        if (!aligned(p.x_scales, 16)) {
            throw std::invalid_argument("NVFP4 A4 scales require 16-byte alignment");
        }
    }
    if constexpr (Schedule::kStaticK > 0) {
        if (p.k != Schedule::kStaticK) {
            throw std::invalid_argument("NVFP4 static K mismatch");
        }
    }
}

template <class Fn>
inline void with_nvfp4_output_epilogue(const Nvfp4LaunchArgs& a, Fn&& fn) {
    if (a.is_split) {
        SplitBf16Output out{a.split};
        if (a.bias != nullptr) {
            fn(out, BiasEpilogue{a.bias});
        } else {
            fn(out, IdentityEpilogue{});
        }
        return;
    }
    ContiguousBf16Output out{a.out, a.m};
    if (a.bias != nullptr && a.residual != nullptr) {
        fn(out, BiasResidualEpilogue{a.bias, a.residual, a.residual_ld});
    } else if (a.bias != nullptr) {
        fn(out, BiasEpilogue{a.bias});
    } else if (a.residual != nullptr) {
        fn(out, ResidualEpilogue{a.residual, a.residual_ld});
    } else {
        fn(out, IdentityEpilogue{});
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
