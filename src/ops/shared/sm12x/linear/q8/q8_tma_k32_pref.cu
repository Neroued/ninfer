#include "shared/sm12x/linear/q8/q8_a16_tma_k32.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q8/q8_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q8 {
namespace {

using TmaK32_128x128_Bias  = Q8A16TmaK32Schedule<8, 0, true>;
using TmaK32Pref_128x128   = Q8A16TmaK32PrefetchSchedule<8, 0, true, 4, 1, 4>;
using TmaPref_64x128_K64G2 = Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 2, 8, 4>;
using TmaPref_32x64_K64    = Q8A16TmaPrefetchSchedule<32, 64, 32, 16, 4, 0>;
using TmaPref_64x96_K64G2  = Q8A16TmaPrefetchSchedule<64, 96, 64, 24, 1, 0, 2>;
using TmaPref_64x128_K64   = Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0>;
using TmaPref_32x128_K64   = Q8A16TmaPrefetchSchedule<32, 128, 32, 16, 2, 0>;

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
sm12x::OccLadder probe_tma_k32_occ() {
    using Rows = Q8MmaIdentityRows<S>;
    return sm12x::probe_occ_ladder(kTmaSplitVariants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.split == common::SplitKMode::Uniform) {
            const void* fn =
                v.full ? reinterpret_cast<const void*>(
                             q8_a16_tma_k32_kernel<S, true, Q8SplitKNullTag, Q8SplitKNullTag, Rows,
                                                   common::SplitKMode::Uniform>)
                       : reinterpret_cast<const void*>(
                             q8_a16_tma_k32_kernel<S, false, Q8SplitKNullTag, Q8SplitKNullTag, Rows,
                                                   common::SplitKMode::Uniform>);
            return std::tuple<const void*, int, int>{fn, S::kThreads, S::kSharedBytes};
        }
        auto res = [&]<bool Full, common::SplitKMode Mode>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias: {
                using Ep = CtaWarpStoreAdapter<BiasEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_k32_kernel<S, Full, ContiguousBf16Output, Ep, Rows, Mode>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::Residual: {
                using Ep = CtaWarpStoreAdapter<ResidualEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_k32_kernel<S, Full, ContiguousBf16Output, Ep, Rows, Mode>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::SingleSegSplit: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_k32_kernel<S, Full, SingleSegBf16Output, Ep, Rows, Mode>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, SingleSegBf16Output>};
            }
            default: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_k32_kernel<S, Full, ContiguousBf16Output, Ep, Rows, Mode>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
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

template <class S>
sm12x::OccLadder probe_tma_pref_occ() {
    using Rows = Q8MmaIdentityRows<S>;
    return sm12x::probe_occ_ladder(kTmaSplitVariants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.split == common::SplitKMode::Uniform) {
            const void* fn =
                v.full ? reinterpret_cast<const void*>(
                             q8_a16_tma_prefetch_kernel<S, true, Q8SplitKNullTag, Q8SplitKNullTag,
                                                        common::SplitKMode::Uniform, Rows>)
                       : reinterpret_cast<const void*>(
                             q8_a16_tma_prefetch_kernel<S, false, Q8SplitKNullTag, Q8SplitKNullTag,
                                                        common::SplitKMode::Uniform, Rows>);
            return std::tuple<const void*, int, int>{fn, S::kThreads,
                                                     sizeof(Q8A16TmaPrefetchStorage<S>)};
        }
        auto res = [&]<bool Full, common::SplitKMode Mode>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias: {
                using Ep = CtaWarpStoreAdapter<BiasEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep, Mode,
                                                       Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::Residual: {
                using Ep = CtaWarpStoreAdapter<ResidualEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep, Mode,
                                                       Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::SingleSegSplit: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_prefetch_kernel<S, Full, SingleSegBf16Output, Ep, Mode,
                                                       Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, SingleSegBf16Output>};
            }
            default: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep, Mode,
                                                       Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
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

bool dispatch_q8_tma_k32_pref(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_k32 = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_q8_a16_tma_k32<S>(ops, out, CtaWarpStoreAdapter{ep}, a.device_id, a.stream,
                                     static_cast<int>(a.raster.order),
                                     std::max<int>(1, a.raster.group_size), a.split_partials,
                                     &a.sched, ep);
        });
        return true;
    };
    auto go_pref = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_q8_a16_tma_prefetch<S>(ops, out, CtaWarpStoreAdapter{ep}, a.device_id, a.stream,
                                          static_cast<int>(a.raster.order),
                                          std::max<int>(1, a.raster.group_size), a.split_partials,
                                          &a.sched, ep);
        });
        return true;
    };
    switch (id) {
    case kQ8TmaK32_128x128_R8_Bias: return go_k32.template operator()<TmaK32_128x128_Bias>();
    case kQ8TmaK32Pref_128x128_R8: return go_k32.template operator()<TmaK32Pref_128x128>();
    case kQ8TmaPref_64x128_K64_G2: return go_pref.template operator()<TmaPref_64x128_K64G2>();
    case kQ8TmaPref_32x64_K64: return go_pref.template operator()<TmaPref_32x64_K64>();
    case kQ8TmaPref_64x96_K64_G2: return go_pref.template operator()<TmaPref_64x96_K64G2>();
    case kQ8TmaPref_64x128_K64: return go_pref.template operator()<TmaPref_64x128_K64>();
    case kQ8TmaPref_32x128_K64: return go_pref.template operator()<TmaPref_32x128_K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q8_tma_k32_pref_occ(std::uint32_t id) {
    switch (id) {
    case kQ8TmaK32_128x128_R8_Bias: return probe_tma_k32_occ<TmaK32_128x128_Bias>();
    case kQ8TmaK32Pref_128x128_R8: return probe_tma_k32_occ<TmaK32Pref_128x128>();
    case kQ8TmaPref_64x128_K64_G2: return probe_tma_pref_occ<TmaPref_64x128_K64G2>();
    case kQ8TmaPref_32x64_K64: return probe_tma_pref_occ<TmaPref_32x64_K64>();
    case kQ8TmaPref_64x96_K64_G2: return probe_tma_pref_occ<TmaPref_64x96_K64G2>();
    case kQ8TmaPref_64x128_K64: return probe_tma_pref_occ<TmaPref_64x128_K64>();
    case kQ8TmaPref_32x128_K64: return probe_tma_pref_occ<TmaPref_32x128_K64>();
    default:
        throw std::logic_error("probe_q8_tma_k32_pref_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q8
