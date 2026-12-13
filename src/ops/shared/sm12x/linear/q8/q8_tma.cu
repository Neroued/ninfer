#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"

namespace ninfer::ops::sm12x::q8 {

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
    case kQ8Tma_32x64_K128:
        return go.template operator()<Q8A16TmaMmaSchedule<32, 64, 16, 16, 2, 0, 0, 128>>();
    case kQ8Tma_64x32_K64:
        return go.template operator()<Q8A16TmaMmaSchedule<64, 32, 32, 16, 3, 8, 0, 64, true, true, true, true>>();
    case kQ8Tma_64x64_K64:
        return go.template operator()<Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 0, 64, false, false, true>>();
    case kQ8Tma_64x64_K128:
        return go.template operator()<Q8A16TmaMmaSchedule<64, 64, 32, 32, 1, 8, 0, 128, true, true, true>>();
    case kQ8Tma_64x96_K64:
        return go.template operator()<Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 0, 64, false, false, true>>();
    case kQ8Tma_64x128_K64:
        return go.template operator()<Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 0, 64, true, true, true>>();
    case kQ8Tma_64x128_K128:
        return go.template operator()<Q8A16TmaMmaSchedule<64, 128, 32, 32, 1, 8, 0, 128, true, true, true>>();
    case kQ8Tma_128x64_K64:
        return go.template operator()<Q8A16TmaMmaSchedule<128, 64, 64, 16, 2, 8, 0, 64, true, true, true>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q8
