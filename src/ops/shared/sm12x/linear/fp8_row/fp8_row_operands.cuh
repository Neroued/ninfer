#pragma once

#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::fp8_row {

struct Fp8A16Operands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const __nv_bfloat16* scales;
    int rows, k, tokens;
};

struct Fp8A8Operands {
    const std::uint8_t* x;
    const float* x_scales;
    const std::uint8_t* codes;
    const __nv_bfloat16* scales;
    int rows, k, tokens;
};

template <class Schedule, class Operands>
inline void validate_fp8_operands(const Operands& p) {
    const auto aligned = [](const void* v, int alignment) {
        return v && reinterpret_cast<std::uintptr_t>(v) % alignment == 0;
    };
    if (p.rows <= 0 || p.k <= 0 || p.tokens <= 0 || p.k % 32 || !aligned(p.x, 16) ||
        !aligned(p.codes, 16) || !aligned(p.scales, 2)) {
        throw std::invalid_argument("FP8 templates require positive N/K/T and aligned operands");
    }
    if constexpr (requires { p.x_scales; }) {
        if (!aligned(p.x_scales, 4) || !aligned(p.scales, 4)) {
            throw std::invalid_argument("FP8 A8 requires scales aligned to four bytes");
        }
    }
    if constexpr (Schedule::kStaticK > 0) {
        if (p.k != Schedule::kStaticK) {
            throw std::invalid_argument("FP8 template static K does not match operands");
        }
    }
}

template <class Fn>
inline void with_fp8_row_output_epilogue(const Fp8RowLaunchArgs& a, Fn&& fn) {
    auto dispatch_ep = [&](auto output) {
        if (a.bias && a.residual) {
            fn(output, BiasResidualEpilogue{a.bias, a.residual, a.residual_ld});
        } else if (a.bias) {
            fn(output, BiasEpilogue{a.bias});
        } else if (a.residual) {
            fn(output, ResidualEpilogue{a.residual, a.residual_ld});
        } else {
            fn(output, IdentityEpilogue{});
        }
    };
    if (a.is_split) {
        dispatch_ep(SplitBf16Output{a.split});
    } else {
        dispatch_ep(ContiguousBf16Output{a.out, a.m});
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
