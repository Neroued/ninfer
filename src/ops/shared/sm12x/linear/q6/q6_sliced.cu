#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q6/q6_module_internal.h"
#include "shared/sm12x/linear/q6/q6_sliced_k_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q6 {
namespace {

using Sliced16x8W4     = Q6A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced16x16W4    = Q6A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced16x24W4    = Q6A16SlicedKMmaSchedule<16, 24, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced16x32W4    = Q6A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x16W4    = Q6A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x16W4S1  = Q6A16SlicedKMmaSchedule<32, 16, 4, 1, Cache::cg, Cache::ca, 4>;
using Sliced32x24W4S1  = Q6A16SlicedKMmaSchedule<32, 24, 4, 1, Cache::cg, Cache::ca, 3>;
using Sliced32x32W4S1  = Q6A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>;
using Sliced32x32W4S2  = Q6A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x64W2S1  = Q6A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 16> kSlicedVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S>
sm12x::OccLadder probe_sliced_occ() {
    using Rows = Q6IdentityRows<S::kBlockRows>;
    return sm12x::probe_occ_ladder(
        kSlicedVariants, kUnboundedK, [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
            auto pick = [&]<bool Full>() -> const void* {
                if (v.split == common::SplitKMode::Uniform) {
                    return reinterpret_cast<const void*>(
                        q6_a16_sliced_k_mma_kernel<S, Full, Q6SlicedNullTag, Q6SlicedNullTag, Rows,
                                                   true>);
                }
                switch (v.epilogue) {
                case common::EpilogueMask::Bias:
                    return reinterpret_cast<const void*>(
                        q6_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output, BiasEpilogue,
                                                   Rows, false>);
                case common::EpilogueMask::Residual:
                    return reinterpret_cast<const void*>(
                        q6_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output, ResidualEpilogue,
                                                   Rows, false>);
                case common::EpilogueMask::SingleSegSplit:
                    return reinterpret_cast<const void*>(
                        q6_a16_sliced_k_mma_kernel<S, Full, Q6SingleSegOutput, IdentityEpilogue,
                                                   Rows, false>);
                default:
                    return reinterpret_cast<const void*>(
                        q6_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output, IdentityEpilogue,
                                                   Rows, false>);
                }
            };
            const void* fn = v.full ? pick.template operator()<true>()
                                    : pick.template operator()<false>();
            return {fn, S::kThreads, 0};
        });
}

} // namespace

bool dispatch_q6_sliced(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_sliced_k_mma<S>(ops, out, ep, a.stream, {}, a.split_partials, &a.sched);
        });
        return true;
    };
    switch (id) {
    case kQ6Sliced_16x8_W4:     return go.template operator()<Sliced16x8W4>();
    case kQ6Sliced_16x16_W4:    return go.template operator()<Sliced16x16W4>();
    case kQ6Sliced_16x24_W4:    return go.template operator()<Sliced16x24W4>();
    case kQ6Sliced_16x32_W4:    return go.template operator()<Sliced16x32W4>();
    case kQ6Sliced_32x16_W4:    return go.template operator()<Sliced32x16W4>();
    case kQ6Sliced_32x16_W4_S1: return go.template operator()<Sliced32x16W4S1>();
    case kQ6Sliced_32x24_W4_S1: return go.template operator()<Sliced32x24W4S1>();
    case kQ6Sliced_32x32_W4_S1: return go.template operator()<Sliced32x32W4S1>();
    case kQ6Sliced_32x32_W4_S2: return go.template operator()<Sliced32x32W4S2>();
    case kQ6Sliced_32x64_W2_S1: return go.template operator()<Sliced32x64W2S1>();
    default: return false;
    }
}

sm12x::OccLadder probe_q6_sliced_occ(std::uint32_t id) {
    switch (id) {
    case kQ6Sliced_16x8_W4:     return probe_sliced_occ<Sliced16x8W4>();
    case kQ6Sliced_16x16_W4:    return probe_sliced_occ<Sliced16x16W4>();
    case kQ6Sliced_16x24_W4:    return probe_sliced_occ<Sliced16x24W4>();
    case kQ6Sliced_16x32_W4:    return probe_sliced_occ<Sliced16x32W4>();
    case kQ6Sliced_32x16_W4:    return probe_sliced_occ<Sliced32x16W4>();
    case kQ6Sliced_32x16_W4_S1: return probe_sliced_occ<Sliced32x16W4S1>();
    case kQ6Sliced_32x24_W4_S1: return probe_sliced_occ<Sliced32x24W4S1>();
    case kQ6Sliced_32x32_W4_S1: return probe_sliced_occ<Sliced32x32W4S1>();
    case kQ6Sliced_32x32_W4_S2: return probe_sliced_occ<Sliced32x32W4S2>();
    case kQ6Sliced_32x64_W2_S1: return probe_sliced_occ<Sliced32x64W2S1>();
    default:
        throw std::logic_error("q6 sliced occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q6
