#include "cuda_bridge.h"
#include "shared/sm12x/attention/causal/bf16_grouped.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_bf16_grouped(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int g    = args.geom.group_size();
    const bool f16 = (args.codec == common::KvCodecKind::Bf16F16);
    auto run       = [&]<bool F16>() {
        if (args.geom.head_dim == 256) {
            if (g == 4) { launch_bf16_grouped_for_dg<256, 4, F16>(args, stream); return; }
            if (g == 6) { launch_bf16_grouped_for_dg<256, 6, F16>(args, stream); return; }
            if (g == 8) { launch_bf16_grouped_for_dg<256, 8, F16>(args, stream); return; }
        } else if (args.geom.head_dim == 128) {
            if (g == 1) { launch_bf16_grouped_for_dg<128, 1, F16>(args, stream); return; }
            if (g == 2) { launch_bf16_grouped_for_dg<128, 2, F16>(args, stream); return; }
            if (g == 4) { launch_bf16_grouped_for_dg<128, 4, F16>(args, stream); return; }
            if (g == 8) { launch_bf16_grouped_for_dg<128, 8, F16>(args, stream); return; }
        }
        launch_causal_general_batched(args, stream);
    };
    if (f16) { run.template operator()<true>(); }
    else { run.template operator()<false>(); }
}

} // namespace ninfer::ops::sm12x_attn
