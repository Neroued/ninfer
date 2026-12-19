#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q6/q6_a16_direct_simt.cuh"
#include "shared/sm12x/linear/q6/q6_module_internal.h"
#include "shared/sm12x/linear/q6/q6_simt_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q6 {
namespace {

using SimtR8T4     = Q6A16SimtSchedule<8, 4, 1, 16, 2, Cache::ca, 1>;
using DirectR1T1W4 = Q6DirectSimtSchedule<1, 1, 4, 8>;
using DirectR2T1W4 = Q6DirectSimtSchedule<2, 1, 4, 8>;
using DirectR4T1W4 = Q6DirectSimtSchedule<4, 1, 4, 6>;
using DirectR2T2W4 = Q6DirectSimtSchedule<2, 2, 4, 8>;
using DirectR4T2W4 = Q6DirectSimtSchedule<4, 2, 4, 6>;
using DirectR4T4W4 = Q6DirectSimtSchedule<4, 4, 4, 4>;
using DirectR4T8W4 = Q6DirectSimtSchedule<4, 8, 4, 4>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kSingleTokVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

constexpr std::array<sm12x::Variant, 8> kMultiTokVariants{{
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
sm12x::OccLadder probe_direct_occ() {
    auto resolve = [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
        auto pick = [&]<bool Full>() -> const void* {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return reinterpret_cast<const void*>(
                    q6_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                              BiasEpilogue, false>);
            case common::EpilogueMask::Residual:
                return reinterpret_cast<const void*>(
                    q6_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                              ResidualEpilogue, false>);
            case common::EpilogueMask::SingleSegSplit:
                return reinterpret_cast<const void*>(
                    q6_a16_direct_simt_kernel<S, Full, Full, Full, Q6SingleSegOutput,
                                              IdentityEpilogue, false>);
            default:
                return reinterpret_cast<const void*>(
                    q6_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                              IdentityEpilogue, false>);
            }
        };
        const void* fn = v.full && !v.partial_k ? pick.template operator()<true>()
                                : pick.template operator()<false>();
        return {fn, S::kThreads, 0};
    };
    if constexpr (S::kBlockRows == 1 && S::kBlockTokens == 1) {
        return sm12x::probe_direct_ladder<S>(kSingleTokVariants, kUnboundedK, resolve);
    } else {
        return sm12x::probe_direct_ladder<S>(kMultiTokVariants, kUnboundedK, resolve);
    }
}

template <class S>
sm12x::OccLadder probe_simt_occ() {
    return sm12x::probe_occ_ladder(
        kMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
            const void* fn = nullptr;
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                fn = reinterpret_cast<const void*>(
                    q6_a16_simt_kernel<S, ContiguousBf16Output, BiasEpilogue, false>);
                break;
            case common::EpilogueMask::Residual:
                fn = reinterpret_cast<const void*>(
                    q6_a16_simt_kernel<S, ContiguousBf16Output, ResidualEpilogue, false>);
                break;
            case common::EpilogueMask::SingleSegSplit:
                fn = reinterpret_cast<const void*>(
                    q6_a16_simt_kernel<S, Q6SingleSegOutput, IdentityEpilogue, false>);
                break;
            default:
                fn = reinterpret_cast<const void*>(
                    q6_a16_simt_kernel<S, ContiguousBf16Output, IdentityEpilogue, false>);
                break;
            }
            return {fn, S::kThreads, 0};
        });
}

} // namespace

bool dispatch_q6_small(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_direct = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_direct_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ6Simt_R8_T4:      return go_simt.template operator()<SimtR8T4>();
    case kQ6Direct_R1_T1_W4: return go_direct.template operator()<DirectR1T1W4>();
    case kQ6Direct_R2_T1_W4: return go_direct.template operator()<DirectR2T1W4>();
    case kQ6Direct_R4_T1_W4: return go_direct.template operator()<DirectR4T1W4>();
    case kQ6Direct_R2_T2_W4: return go_direct.template operator()<DirectR2T2W4>();
    case kQ6Direct_R4_T2_W4: return go_direct.template operator()<DirectR4T2W4>();
    case kQ6Direct_R4_T4_W4: return go_direct.template operator()<DirectR4T4W4>();
    case kQ6Direct_R4_T8_W4: return go_direct.template operator()<DirectR4T8W4>();
    default: return false;
    }
}

sm12x::OccLadder probe_q6_small_occ(std::uint32_t id) {
    switch (id) {
    case kQ6Simt_R8_T4:      return probe_simt_occ<SimtR8T4>();
    case kQ6Direct_R1_T1_W4: return probe_direct_occ<DirectR1T1W4>();
    case kQ6Direct_R2_T1_W4: return probe_direct_occ<DirectR2T1W4>();
    case kQ6Direct_R4_T1_W4: return probe_direct_occ<DirectR4T1W4>();
    case kQ6Direct_R2_T2_W4: return probe_direct_occ<DirectR2T2W4>();
    case kQ6Direct_R4_T2_W4: return probe_direct_occ<DirectR4T2W4>();
    case kQ6Direct_R4_T4_W4: return probe_direct_occ<DirectR4T4W4>();
    case kQ6Direct_R4_T8_W4: return probe_direct_occ<DirectR4T8W4>();
    default:
        throw std::logic_error("q6 small occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q6
