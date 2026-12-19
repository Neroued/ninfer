#include "shared/sm12x/linear/q5/q5_module_internal.h"
#include "shared/sm12x/linear/q5/q5_simt_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q5 {
namespace {

using DirectR1T1W4 = Q5A16DirectSimtSchedule<1, 1, 4, 4, 10>;
using DirectR1T2W4 = Q5A16DirectSimtSchedule<1, 2, 4, 4, 10>;
using DirectR1T2W2 = Q5A16DirectSimtSchedule<1, 2, 2, 8, 16>;
using DirectR1T3W4 = Q5A16DirectSimtSchedule<1, 3, 4, 4, 10>;
using DirectR1T3W2 = Q5A16DirectSimtSchedule<1, 3, 2, 8, 16>;
using DirectR2T4W2 = Q5A16DirectSimtSchedule<2, 4, 2, 8, 4>;
using DirectR2T4W4 = Q5A16DirectSimtSchedule<2, 4, 4, 4, 4>;

using RegR2T1W4 = Q5RegDirectSimtSchedule<2, 1, 4, 8>;
using RegR4T1W4 = Q5RegDirectSimtSchedule<4, 1, 4, 6>;
using RegR4T2W4 = Q5RegDirectSimtSchedule<4, 2, 4, 6>;
using RegR4T4W4 = Q5RegDirectSimtSchedule<4, 4, 4, 4>;
using RegR4T8W4 = Q5RegDirectSimtSchedule<4, 8, 4, 4>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kSmallVariants{{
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
    return sm12x::probe_direct_ladder<S>(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool FullK, bool FullTokens>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q5_a16_direct_simt_kernel<S, FullK, FullTokens, ContiguousBf16Output,
                                                      BiasEpilogue>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q5_a16_direct_simt_kernel<S, FullK, FullTokens, ContiguousBf16Output,
                                                      ResidualEpilogue>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q5_a16_direct_simt_kernel<S, FullK, FullTokens, Q5SingleSegOutput,
                                                      IdentityEpilogue>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q5_a16_direct_simt_kernel<S, FullK, FullTokens, ContiguousBf16Output,
                                                      IdentityEpilogue>),
                        S::kThreads, 0};
            }
        };
        if (v.partial_k)
            return v.full ? resolve.template operator()<false, true>()
                          : resolve.template operator()<false, false>();
        return v.full ? resolve.template operator()<true, true>()
                      : resolve.template operator()<true, false>();
    });
}

template <class S>
sm12x::OccLadder probe_reg_direct_occ() {
    return sm12x::probe_direct_ladder<S>(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q5_a16_reg_direct_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                                     BiasEpilogue, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q5_a16_reg_direct_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                                     ResidualEpilogue, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q5_a16_reg_direct_kernel<S, Full, Full, Full, Q5SingleSegOutput,
                                                     IdentityEpilogue, false>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q5_a16_reg_direct_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                                     IdentityEpilogue, false>),
                        S::kThreads, 0};
            }
        };
        return v.full && !v.partial_k ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

} // namespace

bool dispatch_q5_small(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_reg_direct = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_reg_direct<S, false>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_direct_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ5Direct_R1_T1_W4: return go_direct.template operator()<DirectR1T1W4>();
    case kQ5Direct_R1_T2_W4: return go_direct.template operator()<DirectR1T2W4>();
    case kQ5Direct_R1_T2_W2: return go_direct.template operator()<DirectR1T2W2>();
    case kQ5Direct_R1_T3_W4: return go_direct.template operator()<DirectR1T3W4>();
    case kQ5Direct_R1_T3_W2: return go_direct.template operator()<DirectR1T3W2>();
    case kQ5Direct_R2_T4_W2: return go_direct.template operator()<DirectR2T4W2>();
    case kQ5Direct_R2_T4_W4: return go_direct.template operator()<DirectR2T4W4>();
    case kQ5Direct_R2_T1_W4: return go_reg_direct.template operator()<RegR2T1W4>();
    case kQ5Direct_R4_T2_W4: return go_reg_direct.template operator()<RegR4T2W4>();
    case kQ5Direct_R4_T4_W4: return go_reg_direct.template operator()<RegR4T4W4>();
    case kQ5Direct_R4_T1_W4: return go_reg_direct.template operator()<RegR4T1W4>();
    case kQ5Direct_R4_T8_W4: return go_reg_direct.template operator()<RegR4T8W4>();
    default: return false;
    }
}

sm12x::OccLadder probe_q5_small_occ(std::uint32_t id) {
    switch (id) {
    case kQ5Direct_R1_T1_W4: return probe_direct_occ<DirectR1T1W4>();
    case kQ5Direct_R1_T2_W4: return probe_direct_occ<DirectR1T2W4>();
    case kQ5Direct_R1_T2_W2: return probe_direct_occ<DirectR1T2W2>();
    case kQ5Direct_R1_T3_W4: return probe_direct_occ<DirectR1T3W4>();
    case kQ5Direct_R1_T3_W2: return probe_direct_occ<DirectR1T3W2>();
    case kQ5Direct_R2_T4_W2: return probe_direct_occ<DirectR2T4W2>();
    case kQ5Direct_R2_T4_W4: return probe_direct_occ<DirectR2T4W4>();
    case kQ5Direct_R2_T1_W4: return probe_reg_direct_occ<RegR2T1W4>();
    case kQ5Direct_R4_T2_W4: return probe_reg_direct_occ<RegR4T2W4>();
    case kQ5Direct_R4_T4_W4: return probe_reg_direct_occ<RegR4T4W4>();
    case kQ5Direct_R4_T1_W4: return probe_reg_direct_occ<RegR4T1W4>();
    case kQ5Direct_R4_T8_W4: return probe_reg_direct_occ<RegR4T8W4>();
    default:
        throw std::logic_error("probe_q5_small_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q5
