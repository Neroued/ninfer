#include "cuda_bridge.h"
#include "shared/sm12x/attention/context_swa/context_query_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_cyclic_swa_symmetric(const ContextSwaLaunchArgs& args,
                                 const CyclicRingDeviceDesc& ring, cudaStream_t stream) {
    const PagedKvDeviceDesc empty_paged{};
    dispatch_context_swa_split<false, ContextSwaVis::CyclicSymmetric>(args, empty_paged, ring,
                                                                      stream);
}

} // namespace ninfer::ops::sm12x_attn
