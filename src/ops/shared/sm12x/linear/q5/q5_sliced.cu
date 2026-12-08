#include "ops/shared/sm12x/linear/q5/q5_sliced_k_launch.cuh"

namespace ninfer::ops::sm12x::q5 {

bool dispatch_q5_sliced(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_sliced_k_mma<S>(ops, out, ep, a.stream, {}, a.split_partials, &a.sched);
        });
        return true;
    };
    switch (id) {
    case kQ5Sliced_16x8_W4:     return go.template operator()<Q5A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x16_W2:    return go.template operator()<Q5A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x16_W4:    return go.template operator()<Q5A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x24_W4:    return go.template operator()<Q5A16SlicedKMmaSchedule<16, 24, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x32_W4:    return go.template operator()<Q5A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x16_W4:    return go.template operator()<Q5A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x24_W4_PW: return go.template operator()<Q5A16SlicedKMmaSchedule<32, 24, 4, 2, Cache::cg, Cache::ca, 2, 0, 24, Q5SlicedKReduction::Pairwise>>();
    case kQ5Sliced_32x32_W2:    return go.template operator()<Q5A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x32_W4_S1: return go.template operator()<Q5A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x32_W4_S2: return go.template operator()<Q5A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x64_W2_S1: return go.template operator()<Q5A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x64_W2_S2: return go.template operator()<Q5A16SlicedKMmaSchedule<32, 64, 2, 2, Cache::cg, Cache::ca, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q5
