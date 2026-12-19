// Shared SM12x L1 target entry point implementation.
// Target entry.cpp files include their local hw_profile.h and pools.h
// before including this file.

#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "shared/sm12x/linear/candidates/candidates_pool.cuh"
#include "common/linear/pool_diagnostics.h"
#include "shared/sm12x/linear/core/sm12x_dispatch.h"

namespace ninfer::ops {
namespace {

const sm12x::TargetLinearConfig& target_config() {
    using namespace target_linear;
    static const sm12x::TargetLinearConfig config{
        .hw                = common::target_chip_profile(),
        .path_measurements = path_measurements,
        .swiglu_post       = scaled_aux(kSwigluPost, common::target_chip_profile()),
        .candidates_occ    = sm12x::candidates::probe_candidates_pool_occ(0),
        .bf16              = sm12x::bind_target_module(QType::BF16, k_bf16, k_bf16_swiglu),
        .fp8_row =
            sm12x::bind_target_module(QType::FP8_E4M3FN_ROW_BF16, k_fp8_row, k_fp8_row_swiglu),
        .fp8_block = sm12x::bind_target_module(QType::FP8_E4M3FN_BLOCK128X128_FP32, k_fp8_block,
                                               k_fp8_block_swiglu),
        .nvfp4     = sm12x::bind_target_module(QType::NVFP4, k_nvfp4, k_nvfp4_swiglu),
        .mxfp8     = sm12x::bind_target_module(QType::MXFP8, k_mxfp8, k_mxfp8_swiglu),
        .q4        = sm12x::bind_target_module(QType::Q4_G64_FP16, k_q4, k_q4_swiglu),
        .q5        = sm12x::bind_target_module(QType::Q5_G64_FP16, k_q5, k_q5_swiglu),
        .q6        = sm12x::bind_target_module(QType::Q6_G64_FP16, k_q6, k_q6_swiglu),
        .q8        = sm12x::bind_target_module(QType::Q8_G32_FP16, k_q8, k_q8_swiglu),
    };
    return config;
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

std::size_t linear_pair_workspace_capacity_bytes(QType qtype, QuantLayout layout, std::int32_t n,
                                                 std::int32_t k, ActivationPolicy policy,
                                                 std::int32_t min_tokens, std::int32_t max_tokens,
                                                 bool has_bias, bool has_residual) {
    // Both lanes have the same geometry and use the same stream. The
    // non-fused path releases the first scope before allocating the next.
    return linear_workspace_capacity_bytes(qtype, layout, n, k, policy, min_tokens, max_tokens,
                                           has_bias, has_residual);
}

void linear_pair(const Tensor& first_input, const Tensor& second_input, const Weight& first_weight,
                 const Weight& second_weight, Tensor& first_out, Tensor& second_out,
                 ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                 LinearEpilogue first_epilogue, LinearEpilogue second_epilogue) {
    sm12x::sm12x_linear_pair(target_config(), first_input, second_input, first_weight,
                             second_weight, first_out, second_out, policy, workspace, exec,
                             first_epilogue, second_epilogue);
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
    return sm12x::sm12x_linear_swiglu_to_packet_workspace_bytes(target_config(), qtype, layout,
                                                                gate_up_rows, k, out_plan, policy,
                                                                min_tokens, max_tokens, has_bias);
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

std::size_t linear_candidates_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k, const CandidateSpec& spec,
    ActivationPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens, bool has_bias) {
    return sm12x::sm12x_linear_candidates_workspace_bytes(
        target_config(), qtype, layout, n, k, spec, policy, min_tokens, max_tokens, has_bias);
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

std::vector<PoolDescriptorInfo> dump_linear_pool_descriptors() {
    return sm12x::sm12x_dump_linear_pool_descriptors(target_config());
}

std::vector<PoolCandidateInfo>
inspect_linear_pool(QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k,
                    std::int32_t tokens, ActivationPolicy policy, bool has_bias, bool has_residual,
                    bool prequantized, ProjectionKind kind, bool has_bf16_input,
                    std::int32_t split_bm_gcd, ScaleLayout packet_layout,
                    std::size_t workspace_limit) {
    return sm12x::sm12x_inspect_linear_pool(target_config(), qtype, layout, n, k, tokens, policy,
                                            has_bias, has_residual, prequantized, kind,
                                            has_bf16_input, split_bm_gcd, packet_layout,
                                            workspace_limit);
}

void launch_linear_pool_candidate(std::uint32_t kernel_id, const common::SplitKPlan& split_k,
                                  const common::RasterPlan& raster, const Tensor& x,
                                  const Weight& w, Tensor& out, ActivationPolicy policy,
                                  WorkspaceArena& workspace, const ExecutionView& exec,
                                  LinearEpilogue epilogue,
                                  const ActivationPacket* prequantized_packet) {
    sm12x::sm12x_launch_linear_pool_candidate(target_config(), kernel_id, split_k, raster, x, w,
                                              out, policy, workspace, exec, epilogue,
                                              prequantized_packet);
}

void launch_derived_pool_candidate(const PoolCandidateInfo& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, std::span<const SplitOutputSlice> split,
                                   ActivationPolicy policy, WorkspaceArena& workspace,
                                   const ExecutionView& exec, const Tensor* bias,
                                   float clamp_limit) {
    sm12x::sm12x_launch_derived_pool_candidate(target_config(), plan, x, w, out, split, policy,
                                               workspace, exec, bias, clamp_limit);
}

} // namespace common::tuning

} // namespace ninfer::ops
