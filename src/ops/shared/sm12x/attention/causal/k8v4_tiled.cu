#include "cuda_bridge.h"
#include "shared/sm12x/attention/causal/mxfp8_tiled.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_k8v4_tiled(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.geom.head_dim == 256) {
        launch_causal_mxfp8_tiled_impl<true>(args, stream);
        return;
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
