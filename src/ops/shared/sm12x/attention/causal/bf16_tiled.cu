#include "ops/shared/sm12x/attention/causal/tiled_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_bf16_tiled(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.codec == common::KvCodecKind::Bf16F16) {
        if (args.geom.head_dim == 256) {
            launch_causal_tiled_impl<common::KvCodecKind::Bf16F16, 256>(args, stream);
            return;
        }
        if (args.geom.head_dim == 128) {
            launch_causal_tiled_impl<common::KvCodecKind::Bf16F16, 128>(args, stream);
            return;
        }
    } else {
        if (args.geom.head_dim == 256) {
            launch_causal_tiled_impl<common::KvCodecKind::Bf16Bf16, 256>(args, stream);
            return;
        }
        if (args.geom.head_dim == 128) {
            launch_causal_tiled_impl<common::KvCodecKind::Bf16Bf16, 128>(args, stream);
            return;
        }
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
