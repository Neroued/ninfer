#pragma once

#include "shared/sm12x/linear/core/sm12x_dispatch.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::detail {

void launch_engine_kernel(const TargetLinearConfig& cfg, const KernelDescriptor& desc,
                          const common::SplitKPlan& sk, const common::RasterPlan& rast,
                          const __nv_bfloat16* x_bf16, const ActivationPacket* pkt,
                          const Weight& w, __nv_bfloat16* out, bool is_split,
                          const common::LinearSplitPlan& split_plan, const __nv_bfloat16* bias,
                          const __nv_bfloat16* residual, std::int32_t residual_ld, std::int32_t n,
                          WorkspaceArena& workspace, const ExecutionView& exec);

void execute_linear_common(const TargetLinearConfig& cfg, const __nv_bfloat16* x_bf16,
                           const ActivationPacket* pkt, const Weight& w, __nv_bfloat16* out,
                           bool is_split, const common::LinearSplitPlan& split_plan,
                           const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                           std::int32_t residual_ld, std::int32_t t, ActivationPolicy policy,
                           WorkspaceArena& workspace, const ExecutionView& exec);

bool try_execute_fused_swiglu(const TargetLinearConfig& cfg, const __nv_bfloat16* x_bf16,
                              const ActivationPacket* in_pkt, const Weight& gate_up_w,
                              __nv_bfloat16* out_bf16, const SwiGluPacketDesc* out_pkt,
                              std::int32_t t, ActivationPolicy policy, WorkspaceArena& workspace,
                              const ExecutionView& exec, const Tensor* bias, float clamp_limit);

void execute_linear_swiglu_to_packet_common(const TargetLinearConfig& cfg,
                                            const __nv_bfloat16* x_bf16,
                                            const ActivationPacket* in_pkt,
                                            const Weight& gate_up_w,
                                            const ActivationPacketPlan& out_plan,
                                            ActivationPacket& out_packet, std::int32_t t,
                                            ActivationPolicy policy, WorkspaceArena& workspace,
                                            const ExecutionView& exec, const Tensor* bias,
                                            float clamp_limit);

} // namespace ninfer::ops::sm12x::detail
