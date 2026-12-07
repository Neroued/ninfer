#pragma once

#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::fp8_block {

template <class Input = __nv_bfloat16>
struct Fp8BlockA16Operands {
    static_assert(std::is_same_v<Input, __nv_bfloat16> || std::is_same_v<Input, float>);
    using InputType = Input;
    using ScaleType = float;
    const Input* x;
    const std::uint8_t* codes;
    const float* scales;
    int rows, k, tokens;
};

template <class Fn>
inline void with_fp8_block_output_epilogue(const Fp8BlockLaunchArgs& a, Fn&& fn) {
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

} // namespace ninfer::ops::sm12x::fp8_block
