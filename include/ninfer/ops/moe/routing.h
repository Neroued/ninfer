#pragma once

#include "ninfer/ops/moe/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

struct MoeRoutingInputs {
    Weight control;              // BF16 [E, H], or [E + 1, H] when TopKSoftmax && has_shared_gate
    Tensor correction_bias;      // FP32 [E] for TopKSigmoid / GroupLimitedTopK / TopKSqrtSoftplus; empty for TopKSoftmax
    Tensor correction_bias_vl{}; // Optional Device FP32 [E] selection bias for image tokens (used when image_token_mask[t] != 0)
    Tensor image_token_mask{};   // Optional Device U8 or BOOL [T]; selects correction_bias_vl on non-zero entries
};

// Startup workspace sizing over inclusive [min_tokens, max_tokens].
// Throws on invalid or unsupported routing specs.
[[nodiscard]] std::size_t
route_tokens_workspace_capacity_bytes(const MoeRoutingSpec& spec,
                                      std::int32_t min_tokens, std::int32_t max_tokens);

// Computes top-k expert routes (descending score, tie-break by lower global expert ID) without
// an intermediate BF16 logit rounding boundary. When spec.has_shared_gate is true, also writes
// shared_coefficients (Device FP32 [T]) = sigmoid(control[E] * x).
void route_tokens(const Tensor& x, const MoeRoutingSpec& spec, const MoeRoutingInputs& weights,
                  ExpertRoutes& routes, Tensor* shared_coefficients,
                  WorkspaceArena& workspace, const ExecutionView& exec,
                  const MoeExecOptions& opts = {});

// === Opaque Token + Route Pre-Quantized Packet Protocol ===
// Supports 1->N local reuse and zero-format-leakage EP PackedAgRs wire transport.
// Communication layers treat opaque_storage purely as a contiguous byte span of
// bytes_per_token * tokens (64-byte aligned per token).
struct MoeTokenPacketPlan {
    std::size_t bytes_per_token       = 0;
    std::size_t prepare_scratch_bytes = 0;
    std::uint64_t opaque_encoding_tag = 0;
};

struct MoeTokenPacket {
    MemorySpan opaque_storage;
    std::size_t bytes_per_token       = 0;
    std::uint64_t opaque_encoding_tag = 0;
    std::int32_t hidden               = 0;
    std::int32_t top_k                = 0;
    std::int32_t tokens               = 0;
};

[[nodiscard]] MoeTokenPacketPlan
plan_moe_token_packet(const MoeRoutingSpec& routing, const RoutedMoeSpec& consumer,
                      std::int32_t min_tokens, std::int32_t max_tokens);

// Fuses token routing with target-optimal activation quantization into a compact per-token packet.
// Inactive tokens (per opts.validity) or all-NaN router logits emit expert IDs = -1, weight = 0,
// and shared_coefficients = 0 (guaranteeing output domain {-1} U [0, E)).
void route_and_pack_tokens(const Tensor& x, const MoeRoutingSpec& routing,
                           const MoeRoutingInputs& weights, const MoeTokenPacketPlan& plan,
                           MoeTokenPacket& out_packet, Tensor* shared_coefficients,
                           WorkspaceArena& workspace, const ExecutionView& exec,
                           const MoeExecOptions& opts = {});

} // namespace ninfer::ops
