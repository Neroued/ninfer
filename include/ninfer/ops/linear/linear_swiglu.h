#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// Fused gate+up projection with SwiGLU:
//   clamp_limit == 0.0f: SiLU(gate) * up
//   clamp_limit >  0.0f: SiLU(min(gate, L)) * clamp(up, -L, L)
// Weight `gate_up_w` has shape [2 * M, K] (gate in [0, M), up in [M, 2M)).
// Gate and up FP32 accumulators feed SwiGLU directly without an intermediate BF16 rounding
// boundary whenever a fused route applies.
[[nodiscard]] std::size_t
linear_swiglu_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                       std::int32_t gate_up_rows, std::int32_t k,
                                       ActivationPolicy policy,
                                       std::int32_t min_tokens, std::int32_t max_tokens,
                                       bool has_bias = false);

void linear_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out,
                   ActivationPolicy policy, WorkspaceArena& workspace,
                   const ExecutionView& exec, const Tensor* bias = nullptr,
                   float clamp_limit = 0.0F);

void linear_swiglu(const ActivationPacket& x, const Weight& gate_up_w, Tensor& out,
                   ActivationPolicy policy, WorkspaceArena& workspace,
                   const ExecutionView& exec, const Tensor* bias = nullptr,
                   float clamp_limit = 0.0F);

// Fused gate+up SwiGLU writing directly into a pre-planned downstream ActivationPacket
// (eliminating intermediate [M, T] BF16 roundtrip + standalone activation quantization
// for CTA-local quantized packet formats such as NVFP4 and MXFP8).
[[nodiscard]] std::size_t
linear_swiglu_to_packet_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                 std::int32_t gate_up_rows, std::int32_t k,
                                                 const ActivationPacketPlan& out_plan,
                                                 ActivationPolicy policy,
                                                 std::int32_t min_tokens, std::int32_t max_tokens,
                                                 bool has_bias = false);

void linear_swiglu_to_packet(const Tensor& x, const Weight& gate_up_w,
                             const ActivationPacketPlan& out_plan, ActivationPacket& out_packet,
                             ActivationPolicy policy, WorkspaceArena& workspace,
                             const ExecutionView& exec, const Tensor* bias = nullptr,
                             float clamp_limit = 0.0F);

void linear_swiglu_to_packet(const ActivationPacket& x, const Weight& gate_up_w,
                             const ActivationPacketPlan& out_plan, ActivationPacket& out_packet,
                             ActivationPolicy policy, WorkspaceArena& workspace,
                             const ExecutionView& exec, const Tensor* bias = nullptr,
                             float clamp_limit = 0.0F);

} // namespace ninfer::ops
