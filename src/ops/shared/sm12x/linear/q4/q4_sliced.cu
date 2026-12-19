#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q4/q4_module_internal.h"
#include "shared/sm12x/linear/q4/q4_sliced_k_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q4 {
namespace {

using Sliced16x8W4    = Q4A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced16x16W2   = Q4A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>;
using Sliced16x16W4   = Q4A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced16x16W8   = Q4A16SlicedKMmaSchedule<16, 16, 8, 1, Cache::cg, Cache::ca, 2>;
using Sliced16x32W4   = Q4A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x8W4    = Q4A16SlicedKMmaSchedule<32, 8, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x16W4   = Q4A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x16W4S1 = Q4A16SlicedKMmaSchedule<32, 16, 4, 1, Cache::cg, Cache::ca, 2>;
using Sliced32x32W2   = Q4A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x32W4   = Q4A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>;
using Sliced32x32W4S1 = Q4A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>;
using Sliced32x64W2   = Q4A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 10> kSlicedVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
}};

template <class S>
sm12x::OccLadder probe_sliced_occ() {
    using Rows = Q4IdentityRows<S::kBlockRows>;
    return sm12x::probe_occ_ladder(kSlicedVariants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.split == common::SplitKMode::Uniform) {
            const void* fn =
                v.full ? reinterpret_cast<const void*>(
                             q4_a16_sliced_k_mma_kernel<S, true, true, Q4SlicedNullTag,
                                                        Q4SlicedNullTag, Rows, true>)
                       : reinterpret_cast<const void*>(
                             q4_a16_sliced_k_mma_kernel<S, false, false, Q4SlicedNullTag,
                                                        Q4SlicedNullTag, Rows, true>);
            return std::tuple<const void*, int, int>{fn, S::kThreads, 0};
        }
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q4_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output,
                                                       BiasEpilogue, Rows, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q4_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output,
                                                       ResidualEpilogue, Rows, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q4_a16_sliced_k_mma_kernel<S, Full, Full, SingleSegBf16Output,
                                                       IdentityEpilogue, Rows, false>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q4_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output,
                                                       IdentityEpilogue, Rows, false>),
                        S::kThreads, 0};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q4_sliced(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_sliced_k_mma<S>(ops, out, ep, a.stream, {}, a.split_partials, &a.sched);
        });
        return true;
    };
    switch (id) {
    case kQ4Sliced_16x8_W4: return go.template operator()<Sliced16x8W4>();
    case kQ4Sliced_16x16_W2: return go.template operator()<Sliced16x16W2>();
    case kQ4Sliced_16x16_W4: return go.template operator()<Sliced16x16W4>();
    case kQ4Sliced_16x16_W8: return go.template operator()<Sliced16x16W8>();
    case kQ4Sliced_16x32_W4: return go.template operator()<Sliced16x32W4>();
    case kQ4Sliced_32x8_W4: return go.template operator()<Sliced32x8W4>();
    case kQ4Sliced_32x16_W4: return go.template operator()<Sliced32x16W4>();
    case kQ4Sliced_32x16_W4_S1: return go.template operator()<Sliced32x16W4S1>();
    case kQ4Sliced_32x32_W2: return go.template operator()<Sliced32x32W2>();
    case kQ4Sliced_32x32_W4: return go.template operator()<Sliced32x32W4>();
    case kQ4Sliced_32x32_W4_S1: return go.template operator()<Sliced32x32W4S1>();
    case kQ4Sliced_32x64_W2: return go.template operator()<Sliced32x64W2>();
    default: return false;
    }
}

sm12x::OccLadder probe_q4_sliced_occ(std::uint32_t id) {
    switch (id) {
    case kQ4Sliced_16x8_W4: return probe_sliced_occ<Sliced16x8W4>();
    case kQ4Sliced_16x16_W2: return probe_sliced_occ<Sliced16x16W2>();
    case kQ4Sliced_16x16_W4: return probe_sliced_occ<Sliced16x16W4>();
    case kQ4Sliced_16x16_W8: return probe_sliced_occ<Sliced16x16W8>();
    case kQ4Sliced_16x32_W4: return probe_sliced_occ<Sliced16x32W4>();
    case kQ4Sliced_32x8_W4: return probe_sliced_occ<Sliced32x8W4>();
    case kQ4Sliced_32x16_W4: return probe_sliced_occ<Sliced32x16W4>();
    case kQ4Sliced_32x16_W4_S1: return probe_sliced_occ<Sliced32x16W4S1>();
    case kQ4Sliced_32x32_W2: return probe_sliced_occ<Sliced32x32W2>();
    case kQ4Sliced_32x32_W4: return probe_sliced_occ<Sliced32x32W4>();
    case kQ4Sliced_32x32_W4_S1: return probe_sliced_occ<Sliced32x32W4S1>();
    case kQ4Sliced_32x64_W2: return probe_sliced_occ<Sliced32x64W2>();
    default:
        throw std::logic_error("probe_q4_sliced_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q4
