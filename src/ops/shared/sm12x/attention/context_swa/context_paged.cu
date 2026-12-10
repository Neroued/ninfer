#include "cuda_bridge.h"
#include "shared/sm12x/attention/context_swa/context_query_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_context_paged_attention(const ContextSwaLaunchArgs& args,
                                    const PagedKvDeviceDesc& paged, bool causal,
                                    cudaStream_t stream) {
    const CyclicRingDeviceDesc empty_ring{};
    if (causal) {
        dispatch_context_swa_split<true, ContextSwaVis::PagedFullCausal>(args, paged, empty_ring,
                                                                         stream);
    } else {
        dispatch_context_swa_split<true, ContextSwaVis::PagedFullNonCausal>(args, paged, empty_ring,
                                                                            stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
