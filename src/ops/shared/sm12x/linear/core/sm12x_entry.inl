// Shared SM12x L1 target entry point implementation.
// Target entry.cpp files include their local hw_profile.h, pools.h, and
// route_tables.h before including this file.

#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ops/shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "ops/shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "ops/shared/sm12x/linear/q8/q8_pool.cuh"
#include "ops/shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"
#include "ops/shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"
#include "ops/shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"
#include "ops/shared/sm12x/linear/q4/q4_pool.cuh"
#include "ops/shared/sm12x/linear/q5/q5_pool.cuh"
#include "ops/shared/sm12x/linear/q6/q6_pool.cuh"
#include "ops/common/linear/pool_diagnostics.h"
#include "ops/shared/sm12x/linear/core/sm12x_dispatch.h"

namespace ninfer::ops {
namespace {

const sm12x::TargetLinearConfig& target_config() noexcept {
    static const sm12x::TargetLinearConfig kCfg{
        .hw              = target_linear::kHardwareProfile,
        .bf16_pool       = target_linear::calibrated_pool<1>(sm12x::bf16::default_bf16_descriptors()),
        .nvfp4_pool      = target_linear::calibrated_pool<2>(sm12x::nvfp4::default_nvfp4_descriptors()),
        .q8_pool         = target_linear::calibrated_pool<3>(sm12x::q8::default_q8_descriptors()),
        .fp8_row_pool    = target_linear::calibrated_pool<4>(sm12x::fp8_row::default_fp8_row_descriptors()),
        .q4_pool         = target_linear::calibrated_pool<5>(sm12x::q4::default_q4_descriptors()),
        .q5_pool         = target_linear::calibrated_pool<6>(sm12x::q5::default_q5_descriptors()),
        .q6_pool         = target_linear::calibrated_pool<7>(sm12x::q6::default_q6_descriptors()),
        .mxfp8_pool      = target_linear::calibrated_pool<8>(sm12x::mxfp8::default_mxfp8_descriptors()),
        .fp8_block_pool  = target_linear::calibrated_pool<9>(sm12x::fp8_block::default_fp8_block_descriptors()),
        .tier2_routes    = target_linear::tier2_routes(),
    };
    return kCfg;
}

} // namespace

ActivationPacketPlan plan_activation_packet(std::span<const ActivationConsumerDesc> consumers,
                                            std::int32_t min_tokens, std::int32_t max_tokens,
                                            ActivationPacketPlanOptions opts) {
    return sm12x::sm12x_plan_activation_packet(target_config(), consumers, min_tokens, max_tokens,
                                               opts);
}

void prepare_activation_packet(const Tensor& x, const ActivationPacketPlan& plan,
                               ActivationPacket& out, WorkspaceArena& scratch,
                               const ExecutionView& exec) {
    sm12x::sm12x_prepare_activation_packet(target_config(), x, plan, out, scratch, exec);
}

std::size_t linear_workspace_capacity_bytes(QType qtype, QuantLayout layout, std::int32_t n,
                                            std::int32_t k, ActivationPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens,
                                            bool has_bias, bool has_residual) {
    return sm12x::sm12x_linear_workspace_bytes(target_config(), qtype, layout, n, k, policy,
                                               min_tokens, max_tokens, has_bias, has_residual);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, ActivationPolicy policy,
            WorkspaceArena& workspace, const ExecutionView& exec, LinearEpilogue epilogue) {
    sm12x::sm12x_linear(target_config(), x, w, out, policy, workspace, exec, epilogue);
}

void linear(const ActivationPacket& x, const Weight& w, Tensor& out, ActivationPolicy policy,
            WorkspaceArena& workspace, const ExecutionView& exec, LinearEpilogue epilogue) {
    sm12x::sm12x_linear_packet(target_config(), x, w, out, policy, workspace, exec, epilogue);
}

std::size_t linear_split_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                  std::span<const std::int32_t> segment_rows,
                                                  std::int32_t k, ActivationPolicy policy,
                                                  std::int32_t min_tokens, std::int32_t max_tokens,
                                                  bool has_bias) {
    return sm12x::sm12x_linear_split_workspace_bytes(target_config(), qtype, layout, segment_rows,
                                                     k, policy, min_tokens, max_tokens, has_bias);
}

void linear_split(const Tensor& x, const Weight& w, std::span<const SplitOutputSlice> outputs,
                  ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                  const Tensor* bias) {
    sm12x::sm12x_linear_split(target_config(), x, w, outputs, policy, workspace, exec, bias);
}

void linear_split(const ActivationPacket& x, const Weight& w,
                  std::span<const SplitOutputSlice> outputs, ActivationPolicy policy,
                  WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    sm12x::sm12x_linear_split_packet(target_config(), x, w, outputs, policy, workspace, exec, bias);
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                   std::int32_t gate_up_rows, std::int32_t k,
                                                   ActivationPolicy policy, std::int32_t min_tokens,
                                                   std::int32_t max_tokens, bool has_bias) {
    return sm12x::sm12x_linear_swiglu_workspace_bytes(target_config(), qtype, layout, gate_up_rows,
                                                      k, policy, min_tokens, max_tokens, has_bias);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out, ActivationPolicy policy,
                   WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias,
                   float clamp_limit) {
    sm12x::sm12x_linear_swiglu(target_config(), x, gate_up_w, out, policy, workspace, exec, bias,
                               clamp_limit);
}

void linear_swiglu(const ActivationPacket& x, const Weight& gate_up_w, Tensor& out,
                   ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                   const Tensor* bias, float clamp_limit) {
    sm12x::sm12x_linear_swiglu_packet(target_config(), x, gate_up_w, out, policy, workspace, exec,
                                      bias, clamp_limit);
}

std::size_t linear_swiglu_to_packet_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t gate_up_rows, std::int32_t k,
    const ActivationPacketPlan& out_plan, ActivationPolicy policy, std::int32_t min_tokens,
    std::int32_t max_tokens, bool has_bias) {
    return sm12x::sm12x_linear_swiglu_to_packet_workspace_bytes(
        target_config(), qtype, layout, gate_up_rows, k, out_plan, policy, min_tokens, max_tokens,
        has_bias);
}

void linear_swiglu_to_packet(const Tensor& x, const Weight& gate_up_w,
                             const ActivationPacketPlan& out_plan, ActivationPacket& out_packet,
                             ActivationPolicy policy, WorkspaceArena& workspace,
                             const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    sm12x::sm12x_linear_swiglu_to_packet(target_config(), x, gate_up_w, out_plan, out_packet,
                                         policy, workspace, exec, bias, clamp_limit);
}

void linear_swiglu_to_packet(const ActivationPacket& x, const Weight& gate_up_w,
                             const ActivationPacketPlan& out_plan, ActivationPacket& out_packet,
                             ActivationPolicy policy, WorkspaceArena& workspace,
                             const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    sm12x::sm12x_linear_swiglu_packet_to_packet(target_config(), x, gate_up_w, out_plan, out_packet,
                                                policy, workspace, exec, bias, clamp_limit);
}

std::size_t linear_candidates_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                       std::int32_t n, std::int32_t k,
                                                       const CandidateSpec& spec,
                                                       ActivationPolicy policy,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens, bool has_bias) {
    return sm12x::sm12x_linear_candidates_workspace_bytes(target_config(), qtype, layout, n, k,
                                                          spec, policy, min_tokens, max_tokens,
                                                          has_bias);
}

void linear_candidates(const Tensor& x, const Weight& w, Tensor& out_keys,
                       const CandidateSpec& spec, ActivationPolicy policy,
                       WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    sm12x::sm12x_linear_candidates(target_config(), x, w, out_keys, spec, policy, workspace, exec,
                                   bias);
}

void linear_candidates(const ActivationPacket& x, const Weight& w, Tensor& out_keys,
                       const CandidateSpec& spec, ActivationPolicy policy,
                       WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    sm12x::sm12x_linear_candidates_packet(target_config(), x, w, out_keys, spec, policy, workspace,
                                          exec, bias);
}

namespace common::tuning {

std::vector<PoolCandidateInfo> inspect_linear_pool(QType qtype, QuantLayout layout, std::int32_t n,
                                                   std::int32_t k, std::int32_t tokens,
                                                   ActivationPolicy policy, bool has_bias,
                                                   bool has_residual) {
    return sm12x::sm12x_inspect_linear_pool(target_config(), qtype, layout, n, k, tokens, policy, has_bias,
                                     has_residual);
}

void launch_linear_pool_candidate(std::uint32_t kernel_id, const common::SplitKPlan& split_k,
                                  const common::RasterPlan& raster, const Tensor& x,
                                  const Weight& w, Tensor& out, ActivationPolicy policy,
                                  WorkspaceArena& workspace, const ExecutionView& exec,
                                  LinearEpilogue epilogue) {
    sm12x::sm12x_launch_linear_pool_candidate(target_config(), kernel_id, split_k, raster, x, w, out,
                                       policy, workspace, exec, epilogue);
}

} // namespace common::tuning

} // namespace ninfer::ops
