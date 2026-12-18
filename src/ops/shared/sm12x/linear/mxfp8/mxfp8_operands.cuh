#pragma once

#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sm12x::mxfp8 {

// Zero-overhead single-segment split output tag. Every CTA tile is guaranteed by
// routing (boundary_gcd % bm == 0) to reside inside a single segment, resolved
// once per CTA via SingleSegTileBind{}(plan, row0).
struct Mxfp8SingleSegOutput {
    common::LinearSplitPlan plan{};

    __device__ __forceinline__ ContiguousBf16Output bind(int row0) const {
        return SingleSegTileBind{}(plan, row0);
    }
};

template <class Input = __nv_bfloat16>
struct Mxfp8A16Operands {
    static_assert(std::is_same_v<Input, __nv_bfloat16> || std::is_same_v<Input, float>);
    using InputType = Input;
    using ScaleType = std::uint8_t;
    const Input* x;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    int rows, k, tokens;
};

struct Mxfp8A8Operands {
    const std::uint8_t* x;
    const std::uint8_t* x_scales;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    int rows, k, tokens;
};

template <class Fn>
inline void with_mxfp8_output_epilogue(const Mxfp8LaunchArgs& a, Fn&& fn) {
    if (a.is_split) {
        if (a.residual != nullptr) {
            throw std::invalid_argument("MXFP8 linear_split does not support residual epilogue");
        }
        const Mxfp8SingleSegOutput output{a.split};
        if (a.bias) {
            fn(output, BiasEpilogue{a.bias});
        } else {
            fn(output, IdentityEpilogue{});
        }
        return;
    }
    const ContiguousBf16Output output{a.out, a.m};
    if (a.bias && a.residual) {
        fn(output, BiasResidualEpilogue{a.bias, a.residual, a.residual_ld});
    } else if (a.bias) {
        fn(output, BiasEpilogue{a.bias});
    } else if (a.residual) {
        fn(output, ResidualEpilogue{a.residual, a.residual_ld});
    } else {
        fn(output, IdentityEpilogue{});
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
