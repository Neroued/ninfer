#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "common/moe/planner.h"
#include "shared/sm12x/moe/core/expert_access.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const __nv_bfloat16* control, const float* correction_bias,
                         std::int32_t* out_ids, float* out_weights, float* out_shared_gate,
                         DeviceValidity validity, const void* read_ahead,
                         std::size_t read_ahead_bytes, float* scratch_scores, int sm_count,
                         bool trigger_pdl, bool compact, int dev, cudaStream_t stream);

void launch_pack_token_packet(const __nv_bfloat16* x, const std::int32_t* route_ids,
                              const float* route_weights, std::int32_t tokens,
                              std::int32_t hidden, std::int32_t top_k,
                              const common::MoeTokenPacketLayout& layout,
                              float nvfp4_input_scale, DeviceValidity validity,
                              std::byte* out_packets, cudaStream_t stream);

// Unpacks routes (ids + weights) and optionally dequantizes/copies activations to BF16 [H, T]
// or slices pre-quantized codes/scales directly into contiguous buffers for A8/A4 consumers.
void launch_unpack_token_packet(const std::byte* packets, std::int32_t tokens,
                                std::int32_t hidden, std::int32_t top_k,
                                const common::MoeTokenPacketLayout& layout,
                                float nvfp4_input_scale, std::int32_t* out_ids,
                                float* out_weights, __nv_bfloat16* out_x_bf16,
                                std::uint8_t* out_qcodes, void* out_qscales,
                                cudaStream_t stream);

} // namespace ninfer::ops::sm12x::moe
