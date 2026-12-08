#include "ops/shared/sm12x/attention/causal/grouped_mma.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_causal_fp8_grouped(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int g = args.geom.group_size();
    if (args.geom.head_dim == 256) {
        if (g == 4) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 256, 4>(args, stream); return; }
        if (g == 6) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 256, 6>(args, stream); return; }
        if (g == 8) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 256, 8>(args, stream); return; }
    } else if (args.geom.head_dim == 128) {
        if (g == 1) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 128, 1>(args, stream); return; }
        if (g == 2) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 128, 2>(args, stream); return; }
        if (g == 4) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 128, 4>(args, stream); return; }
        if (g == 8) { launch_causal_grouped_for_dg<common::KvCodecKind::Fp8G128, 128, 8>(args, stream); return; }
    }
    launch_causal_general_batched(args, stream);
}

} // namespace ninfer::ops::sm12x_attn
