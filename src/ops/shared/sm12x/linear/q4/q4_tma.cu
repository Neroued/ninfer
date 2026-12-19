#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q4/q4_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q4/q4_module_internal.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q4 {
namespace {

using TmaPref_32x24_K128  = Q4A16TmaPrefetchSchedule<32, 24, 16, 8, 3, 0, 1, 16, 4, 1, 128, 2>;
using TmaPref_32x32_K128  = Q4A16TmaPrefetchSchedule<32, 32, 32, 8, 3, 0, 1, 16, 4, 1, 128, 2>;
using TmaPref_32x48_K128  = Q4A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 0, 1, 16, 4, 1, 128, 2>;
using TmaPref_32x64_K64   = Q4A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 0, 2, 16, 4, 1, 64, 2>;
using TmaPref_32x128_K64  = Q4A16TmaPrefetchSchedule<32, 128, 32, 16, 2, 0, 2, 16, 4, 1, 64, 2>;
using TmaPref_64x64_K128  = Q4A16TmaPrefetchSchedule<64, 64, 32, 16, 2, 0, 1, 16, 4, 1, 128, 1>;
using TmaPref_64x96_K128  = Q4A16TmaPrefetchSchedule<64, 96, 32, 24, 2, 0, 1, 16, 4, 1, 128, 1>;
using TmaPref_64x128_K64  = Q4A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 1, 16, 4, 1, 64, 2>;
using TmaPref_128x96_K64  = Q4A16TmaPrefetchSchedule<128, 96, 64, 24, 2, 0, 1, 16, 4, 1, 64, 1>;
using TmaPref_64x256_K64  = Q4A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 0, 1, 64, 4, 1, 64, 1>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 18> kTmaSplitVariants{{
    // SplitKMode::None
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    // SplitKMode::Uniform (epilogue & split_output handled by separate reduce kernel)
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    // SplitKMode::TailWave (full tiles write directly through output/epilogue)
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S>
sm12x::OccLadder probe_tma_pref_occ() {
    return sm12x::probe_occ_ladder(kTmaSplitVariants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.split == common::SplitKMode::Uniform) {
            const void* fn =
                v.full ? reinterpret_cast<const void*>(
                             q4_a16_tma_prefetch_kernel<S, true, Q4SplitKNullTag, Q4SplitKNullTag,
                                                        common::SplitKMode::Uniform, false>)
                       : reinterpret_cast<const void*>(
                             q4_a16_tma_prefetch_kernel<S, false, Q4SplitKNullTag, Q4SplitKNullTag,
                                                        common::SplitKMode::Uniform, false>);
            return std::tuple<const void*, int, int>{fn, S::kThreads,
                                                     sizeof(Q4A16TmaPrefetchStorage<S>)};
        }
        auto res = [&]<bool Full, common::SplitKMode Mode>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias: {
                using Ep = CtaWarpStoreAdapter<BiasEpilogue, true>;
                return {reinterpret_cast<const void*>(
                            q4_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep, Mode,
                                                       false>),
                        S::kThreads, q4_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::Residual: {
                using Ep = CtaWarpStoreAdapter<ResidualEpilogue, true>;
                return {reinterpret_cast<const void*>(
                            q4_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep, Mode,
                                                       false>),
                        S::kThreads, q4_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::SingleSegSplit: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue, true>;
                return {reinterpret_cast<const void*>(
                            q4_a16_tma_prefetch_kernel<S, Full, SingleSegBf16Output, Ep, Mode,
                                                       false>),
                        S::kThreads, q4_mma_shared_bytes<S, Ep, SingleSegBf16Output>};
            }
            default: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue, true>;
                return {reinterpret_cast<const void*>(
                            q4_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep, Mode,
                                                       false>),
                        S::kThreads, q4_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            }
        };
        auto dispatch_mode = [&]<common::SplitKMode Mode>() {
            return v.full ? res.template operator()<true, Mode>()
                          : res.template operator()<false, Mode>();
        };
        return (v.split == common::SplitKMode::TailWave)
                   ? dispatch_mode.template operator()<common::SplitKMode::TailWave>()
                   : dispatch_mode.template operator()<common::SplitKMode::None>();
    });
}

} // namespace

bool dispatch_q4_tma(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_tma_prefetch<S, false>(
                ops, out, make_cta_warp_store<true>(ep), a.device_id, a.stream,
                static_cast<int>(a.raster.order), std::max<int>(1, a.raster.group_size),
                a.split_partials, &a.sched, ep);
        });
        return true;
    };
    switch (id) {
    case kQ4TmaPref_32x24_K128: return go.template operator()<TmaPref_32x24_K128>();
    case kQ4TmaPref_32x32_K128: return go.template operator()<TmaPref_32x32_K128>();
    case kQ4TmaPref_32x48_K128: return go.template operator()<TmaPref_32x48_K128>();
    case kQ4TmaPref_32x64_K64: return go.template operator()<TmaPref_32x64_K64>();
    case kQ4TmaPref_32x128_K64: return go.template operator()<TmaPref_32x128_K64>();
    case kQ4TmaPref_64x64_K128: return go.template operator()<TmaPref_64x64_K128>();
    case kQ4TmaPref_64x96_K128: return go.template operator()<TmaPref_64x96_K128>();
    case kQ4TmaPref_64x128_K64: return go.template operator()<TmaPref_64x128_K64>();
    case kQ4TmaPref_128x96_K64: return go.template operator()<TmaPref_128x96_K64>();
    case kQ4TmaPref_64x256_K64_R64: return go.template operator()<TmaPref_64x256_K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q4_tma_occ(std::uint32_t id) {
    switch (id) {
    case kQ4TmaPref_32x24_K128: return probe_tma_pref_occ<TmaPref_32x24_K128>();
    case kQ4TmaPref_32x32_K128: return probe_tma_pref_occ<TmaPref_32x32_K128>();
    case kQ4TmaPref_32x48_K128: return probe_tma_pref_occ<TmaPref_32x48_K128>();
    case kQ4TmaPref_32x64_K64: return probe_tma_pref_occ<TmaPref_32x64_K64>();
    case kQ4TmaPref_32x128_K64: return probe_tma_pref_occ<TmaPref_32x128_K64>();
    case kQ4TmaPref_64x64_K128: return probe_tma_pref_occ<TmaPref_64x64_K128>();
    case kQ4TmaPref_64x96_K128: return probe_tma_pref_occ<TmaPref_64x96_K128>();
    case kQ4TmaPref_64x128_K64: return probe_tma_pref_occ<TmaPref_64x128_K64>();
    case kQ4TmaPref_128x96_K64: return probe_tma_pref_occ<TmaPref_128x96_K64>();
    case kQ4TmaPref_64x256_K64_R64: return probe_tma_pref_occ<TmaPref_64x256_K64>();
    default:
        throw std::logic_error("probe_q4_tma_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q4
