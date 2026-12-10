#include "cuda_bridge.h"
#include "shared/sm12x/attention/causal/bf16_tiled.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_bf16_tiled(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const bool f16 = (args.codec == common::KvCodecKind::Bf16F16);
    if (args.geom.head_dim == 256) {
        if (f16) { launch_bf16_tiled_for_d<256, true>(args, stream); }
        else { launch_bf16_tiled_for_d<256, false>(args, stream); }
        return;
    }
    if (args.geom.head_dim == 128) {
        if (f16) { launch_bf16_tiled_for_d<128, true>(args, stream); }
        else { launch_bf16_tiled_for_d<128, false>(args, stream); }
        return;
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
