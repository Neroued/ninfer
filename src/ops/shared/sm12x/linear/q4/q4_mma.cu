#include "ops/shared/sm12x/linear/q4/q4_mma_launch.cuh"

namespace ninfer::ops::sm12x::q4 {

bool dispatch_q4_mma(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_mma<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ4Mma_32x32_K64:
        return go.template operator()<Q4A16MmaSchedule<32, 32, 64, 16, 16, 3, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_32x32_K128:
        return go.template operator()<Q4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 2>>();
    case kQ4Mma_32x64_K64:
        return go.template operator()<Q4A16MmaSchedule<32, 64, 64, 16, 32, 3, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_32x128_K64:
        return go.template operator()<Q4A16MmaSchedule<32, 128, 64, 32, 32, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 2>>();
    case kQ4Mma_64x48_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 48, 64, 16, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x64_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x64_K128:
        return go.template operator()<Q4A16MmaSchedule<64, 64, 128, 16, 32, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 1>>();
    case kQ4Mma_64x72_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 72, 64, 32, 24, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x80_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 80, 64, 16, 40, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x96_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 96, 64, 32, 16, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x112_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 112, 64, 32, 16, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x128_K64:
        return go.template operator()<Q4A16MmaSchedule<64, 128, 64, 64, 32, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q4
