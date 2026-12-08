#include "ops/shared/sm12x/linear/q5/q5_mma_launch.cuh"

namespace ninfer::ops::sm12x::q5 {

bool dispatch_q5_mma(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_mma<S>(ops, out, ep, a.stream, a.raster);
        });
        return true;
    };
    switch (id) {
    case kQ5Mma_32x32_K64:
        return go.template operator()<Q5A16MmaSchedule<32, 32, 64, 16, 16, 2, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32>>();
    case kQ5Mma_32x32_K128:
        return go.template operator()<Q5A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32, 2>>();
    case kQ5Mma_32x128_K64:
        return go.template operator()<Q5A16MmaSchedule<32, 128, 64, 16, 32, 2, 2, Q5MmaFragmentPipeline::PingPong, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32>>();
    case kQ5Mma_64x96_K128:
        return go.template operator()<Q5A16MmaSchedule<64, 96, 128, 32, 32, 1, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32, 1>>();
    case kQ5Mma_64x128_K64:
        return go.template operator()<Q5A16MmaSchedule<64, 128, 64, 64, 32, 2, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q5
