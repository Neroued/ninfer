#include "shared/sm12x/linear/q5/q5_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q5/q5_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q5 {
namespace {

// Narrow-M (BM=32) tiles: CodeGroup=2 K128 bundled codes+high, IS=2 double-buffered X, PhaseStride=1
using Tma32x32K64   = Q5A16TmaPrefetchSchedule<32, 32, 16, 16, 4, 64, 2, 2>;
using Tma32x48K64   = Q5A16TmaPrefetchSchedule<32, 48, 16, 16, 4, 64, 2, 2>;
using Tma32x64K64   = Q5A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 64, 2, 2>;
using Tma32x128K64  = Q5A16TmaPrefetchSchedule<32, 128, 32, 16, 2, 64, 2, 2>;

// Medium-M (BM=64) tiles: transition zone T=24..48 and mid-to-large T=64..1024+
using Tma64x32K64   = Q5A16TmaPrefetchSchedule<64, 32, 32, 16, 3, 64, 2, 2>;
using Tma64x48K64   = Q5A16TmaPrefetchSchedule<64, 48, 32, 16, 3, 64, 2, 2>;
using Tma64x64K128  = Q5A16TmaPrefetchSchedule<64, 64, 32, 16, 2, 128, 1, 1>;
using Tma64x96K64   = Q5A16TmaPrefetchSchedule<64, 96, 32, 24, 2, 64, 2, 2>;
using Tma64x128K64  = Q5A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 64, 2, 1>;
using Tma64x256K64  = Q5A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 64, 1, 1, 2, 0, false, false>;

// Wide-M (BM=128) tile: occ=2 with 0 spill (PreloadB=false)
using Tma128x96K64  = Q5A16TmaPrefetchSchedule<128, 96, 64, 24, 2, 64, 1, 1, 2, 1, false, false>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 24> kTmaVariants = [] {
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
sm12x::OccLadder probe_tma_occ() {
    using IdEp  = CtaWarpStoreAdapter<IdentityEpilogue, true>;
    using BiEp  = CtaWarpStoreAdapter<BiasEpilogue, true>;
    using ResEp = CtaWarpStoreAdapter<ResidualEpilogue, true>;
    return sm12x::probe_occ_ladder(kTmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.split == common::SplitKMode::Uniform) {
                return {reinterpret_cast<const void*>(
                            q5_a16_tma_prefetch_kernel<S, Full, Q5TmaSplitMode::Uniform,
                                                       Q5NullSplitKTag, Q5NullSplitKTag, false>),
                        S::kThreads, S::kSharedBytes};
            }
            auto resolve_ep = [&]<Q5TmaSplitMode Mode>() -> std::tuple<const void*, int, int> {
                switch (v.epilogue) {
                case common::EpilogueMask::Bias:
                    return {reinterpret_cast<const void*>(
                                q5_a16_tma_prefetch_kernel<S, Full, Mode, ContiguousBf16Output,
                                                           BiEp, false>),
                            S::kThreads,
                            q5_tma_shared_bytes<S, ContiguousBf16Output, BiEp, false>};
                case common::EpilogueMask::Residual:
                    return {reinterpret_cast<const void*>(
                                q5_a16_tma_prefetch_kernel<S, Full, Mode, ContiguousBf16Output,
                                                           ResEp, false>),
                            S::kThreads,
                            q5_tma_shared_bytes<S, ContiguousBf16Output, ResEp, false>};
                case common::EpilogueMask::SingleSegSplit:
                    return {reinterpret_cast<const void*>(
                                q5_a16_tma_prefetch_kernel<S, Full, Mode, Q5SingleSegOutput, IdEp,
                                                           false>),
                            S::kThreads, q5_tma_shared_bytes<S, Q5SingleSegOutput, IdEp, false>};
                default:
                    return {reinterpret_cast<const void*>(
                                q5_a16_tma_prefetch_kernel<S, Full, Mode, ContiguousBf16Output,
                                                           IdEp, false>),
                            S::kThreads,
                            q5_tma_shared_bytes<S, ContiguousBf16Output, IdEp, false>};
                }
            };
            return v.split == common::SplitKMode::TailWave
                       ? resolve_ep.template operator()<Q5TmaSplitMode::TailWave>()
                       : resolve_ep.template operator()<Q5TmaSplitMode::None>();
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

} // namespace

bool dispatch_q5_tma(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_tma_prefetch<S>(ops, out, ep, a.split_partials, a.sched, a.device_id,
                                          a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ5TmaPref_32x32_K64:   return go.template operator()<Tma32x32K64>();
    case kQ5TmaPref_32x48_K64:   return go.template operator()<Tma32x48K64>();
    case kQ5TmaPref_32x64_K64:   return go.template operator()<Tma32x64K64>();
    case kQ5TmaPref_32x128_K64:  return go.template operator()<Tma32x128K64>();
    case kQ5TmaPref_64x32_K64:   return go.template operator()<Tma64x32K64>();
    case kQ5TmaPref_64x48_K64:   return go.template operator()<Tma64x48K64>();
    case kQ5TmaPref_64x64_K128:  return go.template operator()<Tma64x64K128>();
    case kQ5TmaPref_64x96_K64:   return go.template operator()<Tma64x96K64>();
    case kQ5TmaPref_64x128_K64:  return go.template operator()<Tma64x128K64>();
    case kQ5TmaPref_64x256_K64:  return go.template operator()<Tma64x256K64>();
    case kQ5TmaPref_128x96_K64:  return go.template operator()<Tma128x96K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q5_tma_occ(std::uint32_t id) {
    switch (id) {
    case kQ5TmaPref_32x32_K64:   return probe_tma_occ<Tma32x32K64>();
    case kQ5TmaPref_32x48_K64:   return probe_tma_occ<Tma32x48K64>();
    case kQ5TmaPref_32x64_K64:   return probe_tma_occ<Tma32x64K64>();
    case kQ5TmaPref_32x128_K64:  return probe_tma_occ<Tma32x128K64>();
    case kQ5TmaPref_64x32_K64:   return probe_tma_occ<Tma64x32K64>();
    case kQ5TmaPref_64x48_K64:   return probe_tma_occ<Tma64x48K64>();
    case kQ5TmaPref_64x64_K128:  return probe_tma_occ<Tma64x64K128>();
    case kQ5TmaPref_64x96_K64:   return probe_tma_occ<Tma64x96K64>();
    case kQ5TmaPref_64x128_K64:  return probe_tma_occ<Tma64x128K64>();
    case kQ5TmaPref_64x256_K64:  return probe_tma_occ<Tma64x256K64>();
    case kQ5TmaPref_128x96_K64:  return probe_tma_occ<Tma128x96K64>();
    default:
        throw std::logic_error("probe_q5_tma_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q5
