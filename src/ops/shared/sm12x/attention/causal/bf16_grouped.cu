#include "ops/shared/sm12x/attention/causal/grouped_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_bf16_grouped(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int g    = args.geom.group_size();
    const bool f16 = (args.codec == common::KvCodecKind::Bf16F16);
    auto run = [&]<common::KvCodecKind C>() {
        if (args.geom.head_dim == 256) {
            if (g == 4) { launch_causal_grouped_for_dg<C, 256, 4>(args, stream); return; }
            if (g == 6) { launch_causal_grouped_for_dg<C, 256, 6>(args, stream); return; }
            if (g == 8) { launch_causal_grouped_for_dg<C, 256, 8>(args, stream); return; }
        } else if (args.geom.head_dim == 128) {
            if (g == 1) { launch_causal_grouped_for_dg<C, 128, 1>(args, stream); return; }
            if (g == 2) { launch_causal_grouped_for_dg<C, 128, 2>(args, stream); return; }
            if (g == 4) { launch_causal_grouped_for_dg<C, 128, 4>(args, stream); return; }
            if (g == 8) { launch_causal_grouped_for_dg<C, 128, 8>(args, stream); return; }
        }
        launch_causal_general_batched(args, stream);
    };
    if (f16) { run.template operator()<common::KvCodecKind::Bf16F16>(); }
    else { run.template operator()<common::KvCodecKind::Bf16Bf16>(); }
}

} // namespace ninfer::ops::sm12x_attn
