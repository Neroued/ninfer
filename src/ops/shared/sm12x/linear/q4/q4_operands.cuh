#pragma once

#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/q4/q4_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::q4 {

struct Q4LinearOperands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t padded_k;
};

inline void validate_q4_operands(const Q4LinearOperands& operands) {
    const auto aligned = [](const void* pointer, std::uintptr_t alignment) {
        return pointer && (reinterpret_cast<std::uintptr_t>(pointer) % alignment) == 0;
    };
    if (operands.rows <= 0 || operands.tokens <= 0 || operands.k <= 0 || operands.k % 128 != 0 ||
        operands.padded_k < operands.k || operands.padded_k % 128 != 0) {
        throw std::invalid_argument(
            "Q4 templates require positive N/T and K/padded K aligned to 128");
    }
    if (!aligned(operands.x, 16) || !aligned(operands.codes, 16) || !aligned(operands.scales, 4)) {
        throw std::invalid_argument("Q4 templates require aligned activation and weight planes");
    }
}

template <class Fn>
inline void with_q4_output_epilogue(const Q4LaunchArgs& a, Fn&& fn) {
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
        dispatch_ep(ContiguousBf16Output{a.out, a.rows});
    }
}

} // namespace ninfer::ops::sm12x::q4
