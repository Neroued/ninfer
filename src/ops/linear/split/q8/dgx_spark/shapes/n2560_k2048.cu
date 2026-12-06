#include "ops/linear/split/dispatch.h"
#include "ops/linear/split/q8/dgx_spark/launch.cuh"
#include "ops/linear/kernels/q8/q8_a16_tma_k32.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {
constexpr int kInputRows = 2048, kQuery = 2048, kKv = 256;

template <int Columns, int Warps>
using Sliced = Q8A16SlicedKMmaSchedule<Columns, Warps, 2, 2, Q8ScaleAccess::Shared, Cache::ca,
                                       Cache::cg, Q8ActivationStage::PaddedZero, kInputRows>;

void launch_split(const Tensor& x, Weights weights, std::span<const Tensor> outputs, MemoryArena* workspace,
                  cudaStream_t stream) {
    const auto p = q8_linear_operands(x, weights.first);
    if ((p.tokens > 8 && p.tokens <= 32) || (p.tokens > 96 && p.tokens <= 256))
        return kQ8SplitN2560K2048.launch(x, weights, outputs, workspace, stream);
    const LinearBf16SegmentedOutput<kQuery, kKv, kKv> output{
        static_cast<__nv_bfloat16*>(outputs[0].data), static_cast<__nv_bfloat16*>(outputs[1].data),
        static_cast<__nv_bfloat16*>(outputs[2].data)};
    const Q8A16OutputLaunch routes{p, output, stream};
    if (p.tokens == 1) return routes.gemv<Q8A16GemvSchedule<4, 4, 2, kInputRows>>();
    if (p.tokens <= 8) return routes.sliced<Sliced<8, 8>>();
    if (p.tokens <= 96) {
        using Schedule =
            Q8A16TmaMmaSchedule<32, 64, 32, 16, 2, 8, kInputRows, 64, true, true, true>;
        return launch_q8_a16_tma_mma<Schedule>(p, output, LinearIdentityEpilogue{}, stream);
    }
    launch_q8_a16_tma_k32<Q8A16TmaK32PrefetchSchedule<10, kInputRows, true>>(
        p, output, LinearIdentityEpilogue{}, stream);
}
} // namespace

extern const SplitShape kSparkQ8SplitN2560K2048{kQuery + 2 * kKv, kInputRows,
                                                kSplitRows<kQuery, kKv, kKv>, launch_split};
} // namespace ninfer::ops::detail::linear_split
