#include "shared/sm12x/linear/q5/q5_a16_tma_prefetch.cuh"

namespace ninfer::ops::sm12x::q5 {

bool dispatch_q5_tma(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_tma_prefetch<S>(ops, out, ep, a.split_partials, a.sched, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ5TmaPref_32x32_K128:
        return go.template operator()<Q5A16TmaPrefetchSchedule<32, 32, 32, 8, 3, 0, 1, 16, 4, 1, 128>>();
    case kQ5TmaPref_32x48_K128:
        return go.template operator()<Q5A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 0, 1, 16, 4, 1, 128>>();
    case kQ5TmaPref_32x64_K64:
        return go.template operator()<Q5A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 0>>();
    case kQ5TmaPref_64x64_K128:
        return go.template operator()<Q5A16TmaPrefetchSchedule<64, 64, 32, 16, 2, 0, 1, 16, 4, 1, 128, 1>>();
    case kQ5TmaPref_64x96_K128:
        return go.template operator()<Q5A16TmaPrefetchSchedule<64, 96, 32, 24, 2, 0, 1, 16, 4, 1, 128, 1>>();
    case kQ5TmaPref_64x128_K64:
        return go.template operator()<Q5A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 1>>();
    case kQ5TmaPref_128x96_K64:
        return go.template operator()<Q5A16TmaPrefetchSchedule<128, 96, 64, 24, 2, 0, 1, 16, 4, 1, 64, 1>>();
    case kQ5TmaPref_64x256_K64_R16:
        return go.template operator()<Q5A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 0, 1, 16, 4, 1, 64, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q5
