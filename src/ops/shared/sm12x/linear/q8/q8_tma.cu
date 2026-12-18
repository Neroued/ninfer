#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"
#include "shared/sm12x/linear/q8/q8_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q8 {
namespace {

using Tma32x64K128 = Q8A16TmaMmaSchedule<32, 64, 16, 16, 2, 0, 0, 128>;
using Tma64x32K64  = Q8A16TmaMmaSchedule<64, 32, 32, 16, 3, 8, 0, 64, true, true, true, true>;
using Tma64x64K64  = Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 0, 64, false, true, true>;
using Tma64x64K128 = Q8A16TmaMmaSchedule<64, 64, 32, 32, 1, 8, 0, 128, true, true, true>;
using Tma64x96K64  = Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 0, 64, false, true, true>;
using Tma64x128K64 = Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 0, 64, true, true, true>;
using Tma128x64K64 = Q8A16TmaMmaSchedule<128, 64, 64, 16, 2, 8, 0, 64, true, true, true>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kTmaVariants{{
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
sm12x::OccLadder probe_tma_occ() {
    using Rows = Q8MmaIdentityRows<S>;
    return sm12x::probe_occ_ladder(kTmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias: {
                using Ep = CtaWarpStoreAdapter<BiasEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::Residual: {
                using Ep = CtaWarpStoreAdapter<ResidualEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            case common::EpilogueMask::SingleSegSplit: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_mma_kernel<S, Full, SingleSegBf16Output, Ep, Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, SingleSegBf16Output>};
            }
            default: {
                using Ep = CtaWarpStoreAdapter<IdentityEpilogue>;
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q8_tma(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_q8_a16_tma_mma<S>(ops, out, CtaWarpStoreAdapter{ep}, a.device_id, a.stream, 0,
                                     static_cast<int>(a.raster.order),
                                     std::max<int>(1, a.raster.group_size));
        });
        return true;
    };
    switch (id) {
    case kQ8Tma_32x64_K128: return go.template operator()<Tma32x64K128>();
    case kQ8Tma_64x32_K64: return go.template operator()<Tma64x32K64>();
    case kQ8Tma_64x64_K64: return go.template operator()<Tma64x64K64>();
    case kQ8Tma_64x64_K128: return go.template operator()<Tma64x64K128>();
    case kQ8Tma_64x96_K64: return go.template operator()<Tma64x96K64>();
    case kQ8Tma_64x128_K64: return go.template operator()<Tma64x128K64>();
    case kQ8Tma_128x64_K64: return go.template operator()<Tma128x64K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q8_tma_occ(std::uint32_t id) {
    switch (id) {
    case kQ8Tma_32x64_K128: return probe_tma_occ<Tma32x64K128>();
    case kQ8Tma_64x32_K64: return probe_tma_occ<Tma64x32K64>();
    case kQ8Tma_64x64_K64: return probe_tma_occ<Tma64x64K64>();
    case kQ8Tma_64x64_K128: return probe_tma_occ<Tma64x64K128>();
    case kQ8Tma_64x96_K64: return probe_tma_occ<Tma64x96K64>();
    case kQ8Tma_64x128_K64: return probe_tma_occ<Tma64x128K64>();
    case kQ8Tma_128x64_K64: return probe_tma_occ<Tma128x64K64>();
    default:
        throw std::logic_error("probe_q8_tma_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q8
