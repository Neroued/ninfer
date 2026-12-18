#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_mma.cuh"

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_a16_mma(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                    int dev, cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            nvfp4_a16_mma_kernel<Schedule, true, Output, Epilogue, Nvfp4IdentityRows>,
            Schedule::kThreads, linear_mma_shared_bytes<Schedule, Epilogue>)) {
        return;
    }
    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("NVFP4 A16 MMA requires aligned rows and K");
    }
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
        auto run = [&]<bool Full>() {
            constexpr auto kernel =
                nvfp4_a16_mma_kernel<Schedule, Full, Output, Epilogue, Nvfp4IdentityRows>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel, true>(dev);
            kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), stream>>>(
                p.x, p.codes, p.scales, p.alpha, output, epilogue, Nvfp4IdentityRows{}, p.rows, p.k,
                offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if ((count % Schedule::kBlockTokens) == 0) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    });
}

} // namespace

bool dispatch_nvfp4_a16_mma(std::uint32_t id, const Nvfp4LaunchArgs& a) {
    const Nvfp4A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n, a.alpha};
    auto go = [&]<class S>() {
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_a16_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kNvfp4A16Mma_32x32_K64:
        return go.template operator()<Nvfp4A16MmaSchedule<32, 32, 64, 16, 16, 2, 2>>();
    case kNvfp4A16Mma_32x32_K128_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>>();
    case kNvfp4A16Mma_32x64_K128:
        return go.template operator()<Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>();
    case kNvfp4A16Mma_64x24_K128_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 24, 128, 16, 24, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>>();
    case kNvfp4A16Mma_64x32_K128_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 32, 128, 16, 32, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x64_K64:
        // Complete K strips stream rows independently. Grouping eight
        // row tiles here serializes repeated reads of the same weight band.
        if (a.k == 4096 && !a.is_split && !a.bias && !a.residual) {
            using Tile = Nvfp4A16MmaSchedule<64, 64, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
                Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>;
            launch_a16_mma<Nvfp4ScheduleInstance<Tile, 4096>>(
                ops, ContiguousBf16Output{a.out, a.m}, IdentityEpilogue{}, a.device_id, a.stream);
            return true;
        }
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 64, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x64_K128_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 64, 128, 16, 32, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x96_K64_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 96, 64, 16, 96, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x128_K64_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 128, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>>();
    case kNvfp4A16Mma_64x128_K64_RG8:
        return go.template operator()<Nvfp4A16MmaSchedule<
            64, 128, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_128x128_K64_RegW:
        return go.template operator()<Nvfp4A16MmaSchedule<
            128, 128, 64, 32, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, false>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
