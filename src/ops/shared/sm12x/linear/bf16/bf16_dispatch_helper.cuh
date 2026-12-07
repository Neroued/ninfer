#pragma once

#include "ops/shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "ops/shared/sm12x/linear/epilogue/epilogue.cuh"

namespace ninfer::ops::sm12x::bf16 {

template <class Fn>
inline void with_bf16_output_epilogue(const Bf16LaunchArgs& a, Fn&& fn) {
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

} // namespace ninfer::ops::sm12x::bf16
