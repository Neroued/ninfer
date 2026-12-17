#include "cuda_bridge.h"
#include "shared/sm12x/attention/context_swa/context_query_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_cyclic_swa_symmetric(const ContextSwaLaunchArgs& args,
                                 const CyclicRingDeviceDesc& ring, cudaStream_t stream) {
    const PagedKvDeviceDesc empty_paged{};
    // A full four-warp query tile already exposes one CTA per KV head.
    // At large batch, avoid repeating Q reads and reducing FP32 partials.
    auto launch = args;
    if (args.split.uses_partials && !args.split_plan && args.geom.head_dim == 128 &&
        args.geom.group_size() == 4 && args.tokens == 16 && args.batch * args.geom.kv_heads >= 64 &&
        args.mod.logit_softcap == 0.0F && !args.mod.sinks && !args.mod.output_gate) {
        launch.split.pool_splits   = args.batch;
        launch.split.uses_partials = false;
    }
    dispatch_context_swa_split<false, ContextSwaVis::CyclicSymmetric>(launch, empty_paged, ring,
                                                                      stream);
}

} // namespace ninfer::ops::sm12x_attn
