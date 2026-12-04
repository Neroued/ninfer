#include "ops/linear/topk/q4/kernel/sliced.cuh"

namespace ninfer::ops::detail {
namespace {

template <int Capacity>
void launch_sliced(const Tensor& hidden, const Weight& head, const Tensor*,
                   const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    using Schedule = Q4A16SlicedKMmaSchedule<16, Capacity, 8, 1, Cache::cg, Cache::ca, 6, 2048>;
    const Q4TopKOutput output{static_cast<std::uint64_t*>(workspace.partial_keys.data), nullptr,
                              workspace.producer_groups, kLinearTopKFullValidRows};
    launch_q4_a16_sliced_k_mma<Schedule>(q4_linear_operands(hidden, head), output,
                                         LinearIdentityEpilogue{}, stream);
}

} // namespace

LinearTopKProducer select_topk_q4_n248320_k2048_sliced(int columns) {
    return columns <= 8 ? launch_sliced<8> : launch_sliced<16>;
}

} // namespace ninfer::ops::detail
