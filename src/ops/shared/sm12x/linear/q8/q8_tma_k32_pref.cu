#include "ops/shared/sm12x/linear/q8/q8_a16_tma_k32.cuh"
#include "ops/shared/sm12x/linear/q8/q8_a16_tma_prefetch.cuh"

namespace ninfer::ops::sm12x::q8 {

bool dispatch_q8_tma_k32_pref(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_k32 = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_q8_a16_tma_k32<S>(ops, out, CtaWarpStoreAdapter{ep}, a.stream,
                                     static_cast<int>(a.raster.order),
                                     std::max<int>(1, a.raster.group_size), a.split_partials,
                                     &a.sched, ep);
        });
        return true;
    };
    auto go_pref = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_q8_a16_tma_prefetch<S>(ops, out, CtaWarpStoreAdapter{ep}, a.stream,
                                          static_cast<int>(a.raster.order),
                                          std::max<int>(1, a.raster.group_size),
                                          a.split_partials, &a.sched, ep);
        });
        return true;
    };
    switch (id) {
    case kQ8TmaK32_128x128_R8:
        return go_k32.template operator()<Q8A16TmaK32Schedule<8, 0, false>>();
    case kQ8TmaK32_128x128_R8_Bias:
        return go_k32.template operator()<Q8A16TmaK32Schedule<8, 0, true>>();
    case kQ8TmaK32_128x128_R16_Bias:
        return go_k32.template operator()<Q8A16TmaK32Schedule<16, 0, true>>();
    case kQ8TmaK32Pref_128x128_R8:
        return go_k32.template operator()<Q8A16TmaK32PrefetchSchedule<8, 0, true, 4, 1, 4>>();
    case kQ8TmaPref_64x128_K64_G2:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 2, 8, 4>>();
    case kQ8TmaPref_32x64_K64:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<32, 64, 32, 16, 4, 0>>();
    case kQ8TmaPref_64x96_K64_G2:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<64, 96, 64, 24, 1, 0, 2>>();
    case kQ8TmaPref_64x128_K64:
        return go_pref.template operator()<Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q8
