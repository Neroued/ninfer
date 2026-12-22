#pragma once

#include "shared/sm12x/moe/routing/launch.h"

namespace ninfer::ops::sm12x::moe {

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const MoeRoutingInputs& weights, std::int32_t* out_ids, float* out_weights,
                         float* out_shared_gate, DeviceValidity validity, const void* read_ahead,
                         std::size_t read_ahead_bytes, float* scratch_scores, int sm_count,
                         bool trigger_pdl, bool compact, int dev, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
