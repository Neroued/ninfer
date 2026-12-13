#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/q8/q8_a16_mma.cuh"

namespace ninfer::ops::sm12x::q8 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_mma(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                int dev, cudaStream_t stream) {
    using RowPolicy = Q8MmaIdentityRows<Schedule>;
    if (sm12x::maybe_capture_occ(
            q8_a16_mma_kernel<Schedule, true, true, Output, Epilogue, RowPolicy>,
            Schedule::kThreads, linear_mma_shared_bytes<Schedule, Epilogue>)) {
        return;
    }
    validate_q8_operands(operands);
    if (operands.k % 8 != 0 || operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q8 MMA requires K % 8 == 0 and padded K % BlockK == 0");
    }
    using RowPolicy = Q8MmaIdentityRows<Schedule>;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows, Schedule::kBlockRows),
                            common::div_up(count, Schedule::kBlockTokens));
            const auto launch = [&]<bool Full, bool FullK>() {
                constexpr auto kernel =
                    q8_a16_mma_kernel<Schedule, Full, FullK, Output, Epilogue, RowPolicy>;
                const int shared =
                    common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(
                    operands, output, epilogue, RowPolicy{}, offset, count);
                CUDA_CHECK(cudaGetLastError());
            };
            if (!Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                count % Schedule::kBlockTokens == 0 && operands.k == operands.padded_k &&
                operands.padded_k % 256 == 0) {
                launch.template operator()<true, true>();
            } else if (operands.k == operands.padded_k) {
                launch.template operator()<false, true>();
            } else {
                launch.template operator()<false, false>();
            }
        });
}

} // namespace

bool dispatch_q8_mma(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ8Mma_Fallback_Pred:
        return go.template operator()<Q8A16MmaSchedule<
            32, 32, 64, 16, 16, 2, 2, Q8MmaFragmentPipeline::PingPong,
            Cache::cg, Cache::cg, Cache::ca, true>>();
    case kQ8Mma_32x32_K128:
        return go.template operator()<Q8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>>();
    case kQ8Mma_32x64_K64:
        return go.template operator()<Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>>();
    case kQ8Mma_48x64_K64:
        return go.template operator()<Q8A16MmaSchedule<48, 64, 64, 48, 16, 2, 3>>();
    case kQ8Mma_64x48_K128:
        return go.template operator()<Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>>();
    case kQ8Mma_64x64_K128:
        return go.template operator()<Q8A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>();
    case kQ8Mma_64x96_K64:
        return go.template operator()<Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>();
    case kQ8Mma_64x128_K64:
        return go.template operator()<Q8A16MmaSchedule<
            64, 128, 64, 64, 16, 2, 2, Q8MmaFragmentPipeline::PingPong,
            Cache::cg, Cache::cg, Cache::cg>>();
    case kQ8Mma_128x64_K64:
        return go.template operator()<Q8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>();
    case kQ8Mma_128x80_K64:
        return go.template operator()<Q8A16MmaSchedule<128, 80, 64, 64, 16, 2, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q8
