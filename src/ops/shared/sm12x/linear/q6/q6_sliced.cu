#include "ops/shared/sm12x/linear/q6/q6_sliced_k_launch.cuh"

namespace ninfer::ops::sm12x::q6 {

bool dispatch_q6_sliced(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_sliced_k_mma<S>(ops, out, ep, a.stream, {}, a.split_partials, &a.sched);
        });
        return true;
    };
    switch (id) {
    case kQ6Sliced_16x8_W4:     return go.template operator()<Q6A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ6Sliced_16x24_W4:    return go.template operator()<Q6A16SlicedKMmaSchedule<16, 24, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ6Sliced_16x32_W4:    return go.template operator()<Q6A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ6Sliced_32x16_W4:    return go.template operator()<Q6A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ6Sliced_32x32_W4_S1: return go.template operator()<Q6A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>>();
    case kQ6Sliced_32x32_W4_S2: return go.template operator()<Q6A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ6Sliced_32x64_W2_S1: return go.template operator()<Q6A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q6
