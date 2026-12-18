#include "shared/sm12x/linear/q5/q5_module_internal.h"
#include "shared/sm12x/linear/q5/q5_sliced_k_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q5 {
namespace {

using Sk16x8W4     = Q5A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>;
using Sk16x16W2    = Q5A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>;
using Sk16x16W4    = Q5A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using Sk16x24W4    = Q5A16SlicedKMmaSchedule<16, 24, 4, 2, Cache::cg, Cache::ca, 2>;
using Sk16x32W4    = Q5A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>;
using Sk32x16W4    = Q5A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using Sk32x24W4Pw  = Q5A16SlicedKMmaSchedule<32, 24, 4, 2, Cache::cg, Cache::ca, 2, 0, 24,
                                             Q5SlicedKReduction::Pairwise>;
using Sk32x32W2    = Q5A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>;
using Sk32x32W4S1  = Q5A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>;
using Sk32x32W4S2  = Q5A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>;
using Sk32x64W2S1  = Q5A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 24> kSlicedVariants = [] {
    std::array<sm12x::Variant, 24> out{};
    std::size_t idx = 0;
    for (bool full : {true, false}) {
        for (auto sk : {common::SplitKMode::None, common::SplitKMode::Uniform,
                        common::SplitKMode::TailWave}) {
            for (auto ep : {common::EpilogueMask::Pure, common::EpilogueMask::Bias,
                            common::EpilogueMask::Residual, common::EpilogueMask::SingleSegSplit}) {
                out[idx++] = {full, sk, ep, false, false};
            }
        }
    }
    return out;
}();

template <class S>
sm12x::OccLadder probe_sliced_occ() {
    using Rows = Q5IdentityRows<S::kBlockRows>;
    return sm12x::probe_occ_ladder(kSlicedVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.split == common::SplitKMode::Uniform) {
                return {reinterpret_cast<const void*>(
                            q5_a16_sliced_k_mma_kernel<S, Full, Full, Q5SlicedNullTag,
                                                       Q5SlicedNullTag, Rows,
                                                       Q5SlicedSplitMode::Uniform>),
                        S::kThreads, 0};
            }
            auto resolve_ep = [&]<Q5SlicedSplitMode Mode>() -> std::tuple<const void*, int, int> {
                switch (v.epilogue) {
                case common::EpilogueMask::Bias:
                    return {reinterpret_cast<const void*>(
                                q5_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output,
                                                           BiasEpilogue, Rows, Mode>),
                            S::kThreads, 0};
                case common::EpilogueMask::Residual:
                    return {reinterpret_cast<const void*>(
                                q5_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output,
                                                           ResidualEpilogue, Rows, Mode>),
                            S::kThreads, 0};
                case common::EpilogueMask::SingleSegSplit:
                    return {reinterpret_cast<const void*>(
                                q5_a16_sliced_k_mma_kernel<S, Full, Full, Q5SingleSegOutput,
                                                           IdentityEpilogue, Rows, Mode>),
                            S::kThreads, 0};
                default:
                    return {reinterpret_cast<const void*>(
                                q5_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output,
                                                           IdentityEpilogue, Rows, Mode>),
                            S::kThreads, 0};
                }
            };
            return v.split == common::SplitKMode::TailWave
                       ? resolve_ep.template operator()<Q5SlicedSplitMode::TailWave>()
                       : resolve_ep.template operator()<Q5SlicedSplitMode::None>();
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

} // namespace

bool dispatch_q5_sliced(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_sliced_k_mma<S>(ops, out, ep, a.stream, {}, a.split_partials, &a.sched);
        });
        return true;
    };
    switch (id) {
    case kQ5Sliced_16x8_W4:     return go.template operator()<Sk16x8W4>();
    case kQ5Sliced_16x16_W2:    return go.template operator()<Sk16x16W2>();
    case kQ5Sliced_16x16_W4:    return go.template operator()<Sk16x16W4>();
    case kQ5Sliced_16x24_W4:    return go.template operator()<Sk16x24W4>();
    case kQ5Sliced_16x32_W4:    return go.template operator()<Sk16x32W4>();
    case kQ5Sliced_32x16_W4:    return go.template operator()<Sk32x16W4>();
    case kQ5Sliced_32x24_W4_PW: return go.template operator()<Sk32x24W4Pw>();
    case kQ5Sliced_32x32_W2:    return go.template operator()<Sk32x32W2>();
    case kQ5Sliced_32x32_W4_S1: return go.template operator()<Sk32x32W4S1>();
    case kQ5Sliced_32x32_W4_S2: return go.template operator()<Sk32x32W4S2>();
    case kQ5Sliced_32x64_W2_S1: return go.template operator()<Sk32x64W2S1>();
    default: return false;
    }
}

sm12x::OccLadder probe_q5_sliced_occ(std::uint32_t id) {
    switch (id) {
    case kQ5Sliced_16x8_W4:     return probe_sliced_occ<Sk16x8W4>();
    case kQ5Sliced_16x16_W2:    return probe_sliced_occ<Sk16x16W2>();
    case kQ5Sliced_16x16_W4:    return probe_sliced_occ<Sk16x16W4>();
    case kQ5Sliced_16x24_W4:    return probe_sliced_occ<Sk16x24W4>();
    case kQ5Sliced_16x32_W4:    return probe_sliced_occ<Sk16x32W4>();
    case kQ5Sliced_32x16_W4:    return probe_sliced_occ<Sk32x16W4>();
    case kQ5Sliced_32x24_W4_PW: return probe_sliced_occ<Sk32x24W4Pw>();
    case kQ5Sliced_32x32_W2:    return probe_sliced_occ<Sk32x32W2>();
    case kQ5Sliced_32x32_W4_S1: return probe_sliced_occ<Sk32x32W4S1>();
    case kQ5Sliced_32x32_W4_S2: return probe_sliced_occ<Sk32x32W4S2>();
    case kQ5Sliced_32x64_W2_S1: return probe_sliced_occ<Sk32x64W2S1>();
    default:
        throw std::logic_error("probe_q5_sliced_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q5
