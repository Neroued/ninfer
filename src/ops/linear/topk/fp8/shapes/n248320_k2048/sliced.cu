#include "ops/linear/topk/fp8/kernel/sliced.cuh"
#include "core/platform.h"

#if NINFER_TARGET_SPARK
#    include "ops/linear/topk/epilogue.cuh"
#    include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#endif

namespace ninfer::ops::detail {
#if NINFER_TARGET_SPARK
namespace {
struct GemvTopKOutput : TopKHeadOutput {
    __device__ void store(int row, int token, float score) const {
        publish(row / kLinearTopKDirectRows, token, row % kLinearTopKDirectRows,
                key(score, row, kLinearTopKFullRows));
    }
};

void launch_gemv(const Tensor& x, const Weight& w, const Tensor*,
                 const LinearTopKWorkspace& scratch, cudaStream_t stream) {
    using S =
        Fp8ScheduleInstance<Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Streaming, 2, 2>, 2048>;
    const GemvTopKOutput out{{static_cast<std::uint64_t*>(scratch.partial_keys.data), nullptr,
                              scratch.producer_groups, 0, kLinearTopKFullValidRows}};
    launch_fp8_a16_gemv<S>(fp8_a16_operands(x, w), out, LinearIdentityEpilogue{}, stream);
}
} // namespace
#endif

LinearTopKPlan select_topk_fp8_n248320_k2048_sliced(int columns) {
#if NINFER_TARGET_SPARK
    if (columns == 1) return {launch_gemv, kLinearTopKDirectRows};
#endif
    if (columns <= 8) return {launch_fp8_topk_sliced<2048, 8>, kLinearTopKGroupedRows};
    if (columns <= 16) return {launch_fp8_topk_sliced<2048, 16>, kLinearTopKGroupedRows};
    return {launch_fp8_topk_sliced<2048, 24>, kLinearTopKGroupedRows};
}

} // namespace ninfer::ops::detail
