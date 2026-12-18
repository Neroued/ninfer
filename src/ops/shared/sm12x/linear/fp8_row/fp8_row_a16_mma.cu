#include "shared/sm12x/linear/fp8_row/fp8_row_module_internal.h"
#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::fp8_row {

namespace {

using Mma32x32K64  = Fp8A16MmaSchedule<32, 32, 64, 16, 16, 2, 2>;
using Mma32x64K128 = Fp8A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>;
using Mma64x32K128 = Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>;
using Mma64x64K64  = Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>;
using Mma64x64K128 = Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>;
using Mma64x96K64  = Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using Mma64x96K128 = Fp8A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>;
using Mma64x128K64 = Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;
using Mma128x64K64 = Fp8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>;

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
sm12x::OccLadder probe_a16_mma_occ() {
    return sm12x::probe_occ_ladder(kMmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve_ep = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            fp8_a16_mma_kernel<S, Full, ContiguousBf16Output, BiasEpilogue,
                                               Fp8IdentityRows, false>),
                        S::kThreads, linear_mma_shared_bytes<S, BiasEpilogue>};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            fp8_a16_mma_kernel<S, Full, ContiguousBf16Output, ResidualEpilogue,
                                               Fp8IdentityRows, false>),
                        S::kThreads, linear_mma_shared_bytes<S, ResidualEpilogue>};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            fp8_a16_mma_kernel<S, Full, SingleSegBf16Output, IdentityEpilogue,
                                               Fp8IdentityRows, false>),
                        S::kThreads, linear_mma_shared_bytes<S, IdentityEpilogue>};
            default:
                return {reinterpret_cast<const void*>(
                            fp8_a16_mma_kernel<S, Full, ContiguousBf16Output, IdentityEpilogue,
                                               Fp8IdentityRows, false>),
                        S::kThreads, linear_mma_shared_bytes<S, IdentityEpilogue>};
            }
        };
        return v.full ? resolve_ep.template operator()<true>()
                      : resolve_ep.template operator()<false>();
    });
}

} // namespace

bool dispatch_fp8_row_a16_mma(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    const Fp8A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n};
    auto go = [&]<class S, bool AllowPred = false>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_mma<S, decltype(out), decltype(ep), Fp8IdentityRows, AllowPred>(
                ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA16Mma_32x32_K64:  return go.template operator()<Mma32x32K64, true>();
    case kFp8RowA16Mma_32x64_K128: return go.template operator()<Mma32x64K128>();
    case kFp8RowA16Mma_64x32_K128: return go.template operator()<Mma64x32K128>();
    case kFp8RowA16Mma_64x64_K64:  return go.template operator()<Mma64x64K64>();
    case kFp8RowA16Mma_64x64_K128: return go.template operator()<Mma64x64K128>();
    case kFp8RowA16Mma_64x96_K64:  return go.template operator()<Mma64x96K64>();
    case kFp8RowA16Mma_64x96_K128: return go.template operator()<Mma64x96K128>();
    case kFp8RowA16Mma_64x128_K64: return go.template operator()<Mma64x128K64>();
    case kFp8RowA16Mma_128x64_K64: return go.template operator()<Mma128x64K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_fp8_row_a16_mma_occ(std::uint32_t id) {
    switch (id) {
    case kFp8RowA16Mma_32x32_K64:  return probe_a16_mma_occ<Mma32x32K64>();
    case kFp8RowA16Mma_32x64_K128: return probe_a16_mma_occ<Mma32x64K128>();
    case kFp8RowA16Mma_64x32_K128: return probe_a16_mma_occ<Mma64x32K128>();
    case kFp8RowA16Mma_64x64_K64:  return probe_a16_mma_occ<Mma64x64K64>();
    case kFp8RowA16Mma_64x64_K128: return probe_a16_mma_occ<Mma64x64K128>();
    case kFp8RowA16Mma_64x96_K64:  return probe_a16_mma_occ<Mma64x96K64>();
    case kFp8RowA16Mma_64x96_K128: return probe_a16_mma_occ<Mma64x96K128>();
    case kFp8RowA16Mma_64x128_K64: return probe_a16_mma_occ<Mma64x128K64>();
    case kFp8RowA16Mma_128x64_K64: return probe_a16_mma_occ<Mma128x64K64>();
    default:
        throw std::logic_error("fp8_row a16_mma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
