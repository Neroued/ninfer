#pragma once

#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::nvfp4 {

// Zero-overhead single-segment split output tag. Every CTA tile is guaranteed by
// routing (boundary_gcd % split_row_granularity == 0) to reside inside a single
// 16B-aligned segment, resolved once per CTA via SingleSegTileBind{}(plan, row0).
struct SingleSegBf16Output {
    common::LinearSplitPlan plan{};
};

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
    if (p.rows <= 0 || (p.rows % 128) != 0 || p.k <= 0 || (p.k % 64) != 0 || p.tokens <= 0) {
        throw std::invalid_argument("NVFP4 kernels require N % 128 == 0 and K % 64 == 0");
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
        if (a.residual != nullptr) {
            throw std::invalid_argument("NVFP4 linear_split does not support residual epilogue");
        }
        const SingleSegBf16Output out{a.split};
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
