#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q6/q6_mma_launch.cuh"
#include "shared/sm12x/linear/q6/q6_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q6 {
namespace {

using Mma32x32K64  = Q6A16MmaSchedule<32, 32, 64, 16, 16, 2, 2, Q6MmaFragmentPipeline::Serial,
                                      Cache::cg, Cache::cg, Q6ScaleLoad::Pair32>;
using Mma64x128K64 = Q6A16MmaSchedule<64, 128, 64, 64, 32, 2, 2, Q6MmaFragmentPipeline::Serial,
                                      Cache::cg, Cache::cg, Q6ScaleLoad::Pair32>;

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
    return sm12x::probe_occ_ladder(
        kMmaVariants, kUnboundedK, [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
            auto pick = [&]<bool Full>() -> const void* {
                switch (v.epilogue) {
                case common::EpilogueMask::Bias:
                    return reinterpret_cast<const void*>(
                        q6_a16_mma_kernel<S, Full, ContiguousBf16Output, BiasEpilogue, false>);
                case common::EpilogueMask::Residual:
                    return reinterpret_cast<const void*>(
                        q6_a16_mma_kernel<S, Full, ContiguousBf16Output, ResidualEpilogue, false>);
                case common::EpilogueMask::SingleSegSplit:
                    return reinterpret_cast<const void*>(
                        q6_a16_mma_kernel<S, Full, Q6SingleSegOutput, IdentityEpilogue, false>);
                default:
                    return reinterpret_cast<const void*>(
                        q6_a16_mma_kernel<S, Full, ContiguousBf16Output, IdentityEpilogue, false>);
                }
            };
            const void* fn = v.full ? pick.template operator()<true>()
                                    : pick.template operator()<false>();
            return {fn, S::kThreads, 0};
        });
}

} // namespace

bool dispatch_q6_mma(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_mma<S>(ops, out, ep, a.stream, a.raster);
        });
        return true;
    };
    switch (id) {
    case kQ6Mma_32x32_K64:  return go.template operator()<Mma32x32K64>();
    case kQ6Mma_64x128_K64: return go.template operator()<Mma64x128K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q6_mma_occ(std::uint32_t id) {
    switch (id) {
    case kQ6Mma_32x32_K64:  return probe_mma_occ<Mma32x32K64>();
    case kQ6Mma_64x128_K64: return probe_mma_occ<Mma64x128K64>();
    default:
        throw std::logic_error("q6 mma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q6
