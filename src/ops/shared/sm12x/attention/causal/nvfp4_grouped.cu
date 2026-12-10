#include "cuda_bridge.h"
#include "shared/sm12x/attention/causal/nvfp4_grouped.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_nvfp4_grouped(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int g = args.geom.group_size();
    if (args.geom.head_dim == 256) {
        if (g == 4) { launch_nvfp4_grouped_for_g<4>(args, stream); return; }
        if (g == 6) { launch_nvfp4_grouped_for_g<6>(args, stream); return; }
        if (g == 8) { launch_nvfp4_grouped_for_g<8>(args, stream); return; }
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
