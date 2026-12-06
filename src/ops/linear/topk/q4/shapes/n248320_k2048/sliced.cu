#include "ops/linear/topk/q4/kernel/sliced.cuh"
#include "core/platform.h"

#if NINFER_TARGET_SPARK
#    include "ops/linear/kernels/q4/q4_gemv_launch.cuh"
#endif

namespace ninfer::ops::detail {
namespace {

#if NINFER_TARGET_SPARK
void launch_gemv(const Tensor& hidden, const Weight& head, const Tensor*,
                 const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    using Schedule =
        Q4A16GemvSchedule<4, 4, 8, 2, Q4GemvActivationAccess::Direct,
                          Q4GemvLaneMapping::PackedWord8, Q4GemvDecodeMode::Fp16Mantissa,
                          Q4GemvCodeTransfer::AsyncVector16, Q4GemvScaleAccess::SharedPair32,
                          Cache::ca, 32, 1>;
    const Q4TopKOutput output{static_cast<std::uint64_t*>(workspace.partial_keys.data), nullptr,
                              workspace.producer_groups, kLinearTopKFullValidRows};
    launch_q4_a16_gemv<Schedule>(q4_linear_operands(hidden, head), output, LinearIdentityEpilogue{},
                                 stream);
}
#endif
} // namespace

LinearTopKPlan select_topk_q4_n248320_k2048_sliced(int columns) {
#if NINFER_TARGET_SPARK
    if (columns == 1) return {launch_gemv, kLinearTopKDirectRows};
#endif
    if (columns <= 8)
        return {launch_q4_topk_grouped<2048, 8, kLinearTopKFullValidRows>, kLinearTopKGroupedRows};
    return {launch_q4_topk_grouped<2048, 16, kLinearTopKFullValidRows>, kLinearTopKGroupedRows};
}

} // namespace ninfer::ops::detail
