#include "shared/sm12x/linear/fp8_row/fp8_row_module_internal.h"
#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::fp8_row {

namespace {

using A8MmaT32R64K64 =
    Fp8A8MmaSchedule<32, 64, 64, 1, 2, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                     Fp8MmaRaster::TokenFast>;
using A8MmaT64R128K128 =
    Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kA8MmaVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S, class Ep>
inline constexpr int kA8MmaDynBytes =
    (linear_mma_shared_bytes<S, Ep> > 48 * 1024) ? linear_mma_shared_bytes<S, Ep> : 0;

template <class S>
sm12x::OccLadder probe_a8_mma_occ() {
    return sm12x::probe_occ_ladder(kA8MmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve_ep = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            fp8_a8_mma_kernel<S, Full, BiasEpilogue, ContiguousBf16Output,
                                              Fp8IdentityRows>),
                        S::kThreads, kA8MmaDynBytes<S, BiasEpilogue>};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            fp8_a8_mma_kernel<S, Full, ResidualEpilogue, ContiguousBf16Output,
                                              Fp8IdentityRows>),
                        S::kThreads, kA8MmaDynBytes<S, ResidualEpilogue>};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            fp8_a8_mma_kernel<S, Full, IdentityEpilogue, SingleSegBf16Output,
                                              Fp8IdentityRows>),
                        S::kThreads, kA8MmaDynBytes<S, IdentityEpilogue>};
            default:
                return {reinterpret_cast<const void*>(
                            fp8_a8_mma_kernel<S, Full, IdentityEpilogue, ContiguousBf16Output,
                                              Fp8IdentityRows>),
                        S::kThreads, kA8MmaDynBytes<S, IdentityEpilogue>};
            }
        };
        return v.full ? resolve_ep.template operator()<true>()
                      : resolve_ep.template operator()<false>();
    });
}

} // namespace

bool dispatch_fp8_row_a8_mma(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    auto go = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a8_mma<S>(ops, out, ep, a.device_id, a.stream, Fp8IdentityRows{}, join_pdl);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA8Mma_T32_R64_K64:   return go.template operator()<A8MmaT32R64K64>();
    case kFp8RowA8Mma_T64_R128_K128: return go.template operator()<A8MmaT64R128K128>();
    default: return false;
    }
}

sm12x::OccLadder probe_fp8_row_a8_mma_occ(std::uint32_t id) {
    switch (id) {
    case kFp8RowA8Mma_T32_R64_K64:   return probe_a8_mma_occ<A8MmaT32R64K64>();
    case kFp8RowA8Mma_T64_R128_K128: return probe_a8_mma_occ<A8MmaT64R128K128>();
    default:
        throw std::logic_error("fp8_row a8_mma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
