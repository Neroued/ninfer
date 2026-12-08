#include "ops/shared/sm12x/linear/q6/q6_mma_launch.cuh"

namespace ninfer::ops::sm12x::q6 {

bool dispatch_q6_mma(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_mma<S>(ops, out, ep, a.stream, a.raster);
        });
        return true;
    };
    switch (id) {
    case kQ6Mma_32x32_K64:
        return go.template operator()<Q6A16MmaSchedule<32, 32, 64, 16, 16, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32>>();
    case kQ6Mma_64x40_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 40, 128, 32, 8, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x48_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 48, 128, 16, 16, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x56_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 56, 128, 32, 8, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x64_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 64, 128, 16, 16, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x72_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 72, 128, 32, 24, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x80_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 80, 128, 16, 40, 1, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x96_K128:
        return go.template operator()<Q6A16MmaSchedule<64, 96, 128, 16, 48, 1, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>>();
    case kQ6Mma_64x112_K64:
        return go.template operator()<Q6A16MmaSchedule<64, 112, 64, 64, 16, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32>>();
    case kQ6Mma_64x128_K64:
        return go.template operator()<Q6A16MmaSchedule<64, 128, 64, 64, 32, 2, 2, Q6MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q6ScaleLoad::Pair32>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q6
