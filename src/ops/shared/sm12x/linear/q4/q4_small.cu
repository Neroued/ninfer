#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q4/q4_a16_direct_simt.cuh"
#include "shared/sm12x/linear/q4/q4_gemv_launch.cuh"
#include "shared/sm12x/linear/q4/q4_module_internal.h"
#include "shared/sm12x/linear/q4/q4_simt_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q4 {
namespace {

using GemvR4W1 = Q4A16GemvSchedule<4, 1, 16, 1, Q4GemvActivationAccess::Direct,
                                   Q4GemvLaneMapping::PackedWord8, Q4GemvDecodeMode::Fp16Mantissa,
                                   Q4GemvCodeTransfer::AsyncVector16,
                                   Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>;
using GemvR4W4 = Q4A16GemvSchedule<4, 4, 8, 2, Q4GemvActivationAccess::Direct,
                                   Q4GemvLaneMapping::PackedWord8, Q4GemvDecodeMode::Fp16Mantissa,
                                   Q4GemvCodeTransfer::AsyncVector16,
                                   Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>;

using DirectR1T1W4 = Q4DirectSimtSchedule<1, 1, 4, 8>;
using DirectR2T1W4 = Q4DirectSimtSchedule<2, 1, 4, 8>;
using DirectR2T2W4 = Q4DirectSimtSchedule<2, 2, 4, 8>;
using DirectR4T2W4 = Q4DirectSimtSchedule<4, 2, 4, 6>;
using DirectR4T4W4 = Q4DirectSimtSchedule<4, 4, 4, 4>;
using DirectR4T1W4 = Q4DirectSimtSchedule<4, 1, 4, 6>;
using DirectR4T8W4 = Q4DirectSimtSchedule<4, 8, 4, 4>;

using SimtR4T2W2 = Q4A16SimtSchedule<4, 2, 2, 16, 2, Cache::ca, 1>;
using SimtR4T3W2 = Q4A16SimtSchedule<4, 3, 2, 16, 2, Cache::ca, 1>;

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
sm12x::OccLadder probe_gemv_occ() {
    return sm12x::probe_occ_ladder(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(
                    q4_a16_gemv_kernel<S, ContiguousBf16Output, BiasEpilogue, false, false, false>),
                S::kThreads, 0};
        case common::EpilogueMask::Residual:
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(
                    q4_a16_gemv_kernel<S, ContiguousBf16Output, ResidualEpilogue, false, false,
                                       false>),
                S::kThreads, 0};
        case common::EpilogueMask::SingleSegSplit:
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(
                    q4_a16_gemv_kernel<S, SingleSegBf16Output, IdentityEpilogue, false, false,
                                       false>),
                S::kThreads, 0};
        default:
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(
                    q4_a16_gemv_kernel<S, ContiguousBf16Output, IdentityEpilogue, false, false,
                                       false>),
                S::kThreads, 0};
        }
    });
}

template <class S>
sm12x::OccLadder probe_direct_occ() {
    return sm12x::probe_direct_ladder<S>(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q4_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                                      BiasEpilogue, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q4_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                                      ResidualEpilogue, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q4_a16_direct_simt_kernel<S, Full, Full, Full, SingleSegBf16Output,
                                                      IdentityEpilogue, false>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q4_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                                      IdentityEpilogue, false>),
                        S::kThreads, 0};
            }
        };
        return v.full && !v.partial_k ? res.template operator()<true>() : res.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_simt_occ() {
    return sm12x::probe_occ_ladder(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q4_a16_simt_kernel<S, Full, Full, ContiguousBf16Output, BiasEpilogue,
                                               false, false, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q4_a16_simt_kernel<S, Full, Full, ContiguousBf16Output,
                                               ResidualEpilogue, false, false, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q4_a16_simt_kernel<S, Full, Full, SingleSegBf16Output,
                                               IdentityEpilogue, false, false, false>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q4_a16_simt_kernel<S, Full, Full, ContiguousBf16Output,
                                               IdentityEpilogue, false, false, false>),
                        S::kThreads, 0};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q4_small(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_gemv = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_gemv<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_direct_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ4Gemv_R4_W1: return go_gemv.template operator()<GemvR4W1>();
    case kQ4Gemv_R4_W4: return go_gemv.template operator()<GemvR4W4>();
    case kQ4Direct_R1_T1_W4: return go_direct.template operator()<DirectR1T1W4>();
    case kQ4Direct_R2_T1_W4: return go_direct.template operator()<DirectR2T1W4>();
    case kQ4Direct_R2_T2_W4: return go_direct.template operator()<DirectR2T2W4>();
    case kQ4Direct_R4_T2_W4: return go_direct.template operator()<DirectR4T2W4>();
    case kQ4Direct_R4_T4_W4: return go_direct.template operator()<DirectR4T4W4>();
    case kQ4Direct_R4_T1_W4: return go_direct.template operator()<DirectR4T1W4>();
    case kQ4Direct_R4_T8_W4: return go_direct.template operator()<DirectR4T8W4>();
    case kQ4Simt_R4_T2_W2: return go_simt.template operator()<SimtR4T2W2>();
    case kQ4Simt_R4_T3_W2: return go_simt.template operator()<SimtR4T3W2>();
    default: return false;
    }
}

sm12x::OccLadder probe_q4_small_occ(std::uint32_t id) {
    switch (id) {
    case kQ4Gemv_R4_W1: return probe_gemv_occ<GemvR4W1>();
    case kQ4Gemv_R4_W4: return probe_gemv_occ<GemvR4W4>();
    case kQ4Direct_R1_T1_W4: return probe_direct_occ<DirectR1T1W4>();
    case kQ4Direct_R2_T1_W4: return probe_direct_occ<DirectR2T1W4>();
    case kQ4Direct_R2_T2_W4: return probe_direct_occ<DirectR2T2W4>();
    case kQ4Direct_R4_T2_W4: return probe_direct_occ<DirectR4T2W4>();
    case kQ4Direct_R4_T4_W4: return probe_direct_occ<DirectR4T4W4>();
    case kQ4Direct_R4_T1_W4: return probe_direct_occ<DirectR4T1W4>();
    case kQ4Direct_R4_T8_W4: return probe_direct_occ<DirectR4T8W4>();
    case kQ4Simt_R4_T2_W2: return probe_simt_occ<SimtR4T2W2>();
    case kQ4Simt_R4_T3_W2: return probe_simt_occ<SimtR4T3W2>();
    default:
        throw std::logic_error("probe_q4_small_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q4
