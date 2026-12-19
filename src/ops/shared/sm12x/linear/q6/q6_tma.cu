#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q6/q6_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q6/q6_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q6 {
namespace {

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 24> kTmaVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::Uniform, common::EpilogueMask::SingleSegSplit, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::Uniform, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S>
sm12x::OccLadder probe_tma_occ() {
    return sm12x::probe_occ_ladder(
        kTmaVariants, kUnboundedK, [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
            auto pick = [&]<bool Full>() -> const void* {
                if (v.split == common::SplitKMode::Uniform) {
                    return reinterpret_cast<const void*>(
                        q6_a16_tma_prefetch_kernel<S, Full, true, Q6TmaNullTag, Q6TmaNullTag,
                                                   false>);
                }
                switch (v.epilogue) {
                case common::EpilogueMask::Bias:
                    return reinterpret_cast<const void*>(
                        q6_a16_tma_prefetch_kernel<S, Full, false, ContiguousBf16Output,
                                                   CtaWarpStoreAdapter<BiasEpilogue, true>, false>);
                case common::EpilogueMask::Residual:
                    return reinterpret_cast<const void*>(
                        q6_a16_tma_prefetch_kernel<S, Full, false, ContiguousBf16Output,
                                                   CtaWarpStoreAdapter<ResidualEpilogue, true>,
                                                   false>);
                case common::EpilogueMask::SingleSegSplit:
                    return reinterpret_cast<const void*>(
                        q6_a16_tma_prefetch_kernel<S, Full, false, Q6SingleSegOutput,
                                                   CtaWarpStoreAdapter<IdentityEpilogue, true>,
                                                   false>);
                default:
                    return reinterpret_cast<const void*>(
                        q6_a16_tma_prefetch_kernel<S, Full, false, ContiguousBf16Output,
                                                   CtaWarpStoreAdapter<IdentityEpilogue, true>,
                                                   false>);
                }
            };
            const void* fn = v.full ? pick.template operator()<true>()
                                    : pick.template operator()<false>();
            return {fn, S::kThreads, S::kSharedBytes};
        });
}

} // namespace

bool dispatch_q6_tma(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_tma_prefetch<S>(ops, out, ep, a.split_partials, a.sched, a.device_id,
                                          a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ6TmaPref_32x32_K128:  return go.template operator()<Q6TmaSched_32x32_K128>();
    case kQ6TmaPref_32x40_K128:  return go.template operator()<Q6TmaSched_32x40_K128>();
    case kQ6TmaPref_32x48_K128:  return go.template operator()<Q6TmaSched_32x48_K128>();
    case kQ6TmaPref_32x56_K128:  return go.template operator()<Q6TmaSched_32x56_K128>();
    case kQ6TmaPref_32x64_K64:   return go.template operator()<Q6TmaSched_32x64_K64>();
    case kQ6TmaPref_32x128_K64:  return go.template operator()<Q6TmaSched_32x128_K64>();
    case kQ6TmaPref_64x32_K128:  return go.template operator()<Q6TmaSched_64x32_K128>();
    case kQ6TmaPref_64x40_K128:  return go.template operator()<Q6TmaSched_64x40_K128>();
    case kQ6TmaPref_64x48_K128:  return go.template operator()<Q6TmaSched_64x48_K128>();
    case kQ6TmaPref_64x56_K128:  return go.template operator()<Q6TmaSched_64x56_K128>();
    case kQ6TmaPref_64x64_K128:  return go.template operator()<Q6TmaSched_64x64_K128>();
    case kQ6TmaPref_64x96_K64:   return go.template operator()<Q6TmaSched_64x96_K64>();
    case kQ6TmaPref_64x128_K64:  return go.template operator()<Q6TmaSched_64x128_K64>();
    case kQ6TmaPref_64x256_K64:  return go.template operator()<Q6TmaSched_64x256_K64>();
    case kQ6TmaPref_128x128_K64: return go.template operator()<Q6TmaSched_128x128_K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q6_tma_occ(std::uint32_t id) {
    switch (id) {
    case kQ6TmaPref_32x32_K128:  return probe_tma_occ<Q6TmaSched_32x32_K128>();
    case kQ6TmaPref_32x40_K128:  return probe_tma_occ<Q6TmaSched_32x40_K128>();
    case kQ6TmaPref_32x48_K128:  return probe_tma_occ<Q6TmaSched_32x48_K128>();
    case kQ6TmaPref_32x56_K128:  return probe_tma_occ<Q6TmaSched_32x56_K128>();
    case kQ6TmaPref_32x64_K64:   return probe_tma_occ<Q6TmaSched_32x64_K64>();
    case kQ6TmaPref_32x128_K64:  return probe_tma_occ<Q6TmaSched_32x128_K64>();
    case kQ6TmaPref_64x32_K128:  return probe_tma_occ<Q6TmaSched_64x32_K128>();
    case kQ6TmaPref_64x40_K128:  return probe_tma_occ<Q6TmaSched_64x40_K128>();
    case kQ6TmaPref_64x48_K128:  return probe_tma_occ<Q6TmaSched_64x48_K128>();
    case kQ6TmaPref_64x56_K128:  return probe_tma_occ<Q6TmaSched_64x56_K128>();
    case kQ6TmaPref_64x64_K128:  return probe_tma_occ<Q6TmaSched_64x64_K128>();
    case kQ6TmaPref_64x96_K64:   return probe_tma_occ<Q6TmaSched_64x96_K64>();
    case kQ6TmaPref_64x128_K64:  return probe_tma_occ<Q6TmaSched_64x128_K64>();
    case kQ6TmaPref_64x256_K64:  return probe_tma_occ<Q6TmaSched_64x256_K64>();
    case kQ6TmaPref_128x128_K64: return probe_tma_occ<Q6TmaSched_128x128_K64>();
    default:
        throw std::logic_error("q6 tma occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q6
