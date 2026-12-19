#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q4/q4_mma_launch.cuh"
#include "shared/sm12x/linear/q4/q4_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q4 {
namespace {

using Mma64x64K64 =
    Q4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                     Q4ScaleLoad::Pair32>;
using Mma64x128K64 =
    Q4A16MmaSchedule<64, 128, 64, 64, 32, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                     Q4ScaleLoad::Pair32>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kMmaVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S>
sm12x::OccLadder probe_mma_occ() {
    return sm12x::probe_occ_ladder(kMmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q4_a16_mma_kernel<S, Full, ContiguousBf16Output, BiasEpilogue, Full,
                                              false>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q4_a16_mma_kernel<S, Full, ContiguousBf16Output, ResidualEpilogue, Full,
                                              false>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q4_a16_mma_kernel<S, Full, SingleSegBf16Output, IdentityEpilogue, Full,
                                              false>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q4_a16_mma_kernel<S, Full, ContiguousBf16Output, IdentityEpilogue, Full,
                                              false>),
                        S::kThreads, 0};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q4_mma(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_mma<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ4Mma_64x64_K64: return go.template operator()<Mma64x64K64>();
    case kQ4Mma_64x128_K64: return go.template operator()<Mma64x128K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q4_mma_occ(std::uint32_t id) {
    switch (id) {
    case kQ4Mma_64x64_K64: return probe_mma_occ<Mma64x64K64>();
    case kQ4Mma_64x128_K64: return probe_mma_occ<Mma64x128K64>();
    default:
        throw std::logic_error("probe_q4_mma_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q4
