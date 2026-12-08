#include "ops/shared/sm12x/attention/causal/tiled_mma.cuh"
#include "ops/shared/sm12x/attention/causal/tiled_mma_mxfp8.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_fp8_tiled(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.geom.head_dim == 256) {
        launch_causal_mxfp8_tiled_impl<false>(args, stream);
        return;
    }
    if (args.geom.head_dim == 128) {
        launch_causal_tiled_impl<common::KvCodecKind::Fp8G128, 128>(args, stream);
        return;
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
