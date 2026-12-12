#include "shared/sm12x/linear/q4/q4_sliced_k_launch.cuh"

namespace ninfer::ops::sm12x::q4 {

bool dispatch_q4_sliced(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_sliced_k_mma<S>(ops, out, ep, a.stream, {}, a.split_partials, &a.sched);
        });
        return true;
    };
    switch (id) {
    case kQ4Sliced_16x8_W4:   return go.template operator()<Q4A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x8_W8:   return go.template operator()<Q4A16SlicedKMmaSchedule<16, 8, 8, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x16_W2:  return go.template operator()<Q4A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x16_W4:  return go.template operator()<Q4A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x16_W8:  return go.template operator()<Q4A16SlicedKMmaSchedule<16, 16, 8, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x24_W8:  return go.template operator()<Q4A16SlicedKMmaSchedule<16, 24, 8, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x32_W4:  return go.template operator()<Q4A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x8_W4:   return go.template operator()<Q4A16SlicedKMmaSchedule<32, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x16_W4:  return go.template operator()<Q4A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x32_W2:  return go.template operator()<Q4A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x32_W4:  return go.template operator()<Q4A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x64_W2:    return go.template operator()<Q4A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x16_W4_S1: return go.template operator()<Q4A16SlicedKMmaSchedule<32, 16, 4, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x32_W4_S1: return go.template operator()<Q4A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q4
