#include "ops/shared/sm12x/attention/causal/tiled_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_nvfp4_tiled(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.geom.head_dim == 256) {
        launch_causal_tiled_impl<common::KvCodecKind::Nvfp4G16, 256>(args, stream);
        return;
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
