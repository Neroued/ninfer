#pragma once

#include "shared/sm12x/moe/routing/launch.h"

namespace ninfer::ops::sm12x::moe {

// The shared workspace planner budgets four FP32 partials per expert for
// at most 16 tokens. Reserve them only when projection and selection agree
// on an intra-token K reduction.
inline constexpr int kDecodePartitions = 4;

inline int sqrt_entries_per_lane(const MoeRoutingSpec& spec) {
    if (spec.kind != MoeRoutingKind::TopKSqrtSoftplus) { return 0; }
    if (spec.experts == 12 * 32 && spec.top_k == 6) { return 12; }
    if (spec.experts == 4 * 32 && spec.top_k == 3) { return 4; }
    return 0;
}

inline int decode_partitions(const MoeRoutingSpec& spec, int tokens) {
    return tokens <= 16 && spec.hidden % 32 == 0 && sqrt_entries_per_lane(spec) ? kDecodePartitions
                                                                                : 1;
}

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const MoeRoutingInputs& weights, std::int32_t* out_ids, float* out_weights,
                         float* out_shared_gate, DeviceValidity validity, const void* read_ahead,
                         std::size_t read_ahead_bytes, float* scratch_scores, int sm_count,
                         bool trigger_pdl, bool compact, int dev, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
