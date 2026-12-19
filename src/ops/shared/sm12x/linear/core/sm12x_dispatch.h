#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/pool_diagnostics.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "shared/sm12x/linear/core/cost_model_v2.h"

#include "shared/sm12x/linear/core/registry.h"
#include "shared/sm12x/linear/candidates/candidates_cost.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops::sm12x {

struct BoundKernel {
    const KernelEntry* entry;
    OccLadder occupancy;
    common::KernelCalibV2 calibration;
};

struct BoundModule {
    std::vector<BoundKernel> linear, swiglu;
};

BoundModule bind_target_module(QType qtype, std::span<const common::KernelCalibV2> calibration,
                               std::span<const common::KernelCalibV2> swiglu_calibration);

struct TargetLinearConfig {
    common::ChipHardwareProfile hw{};
    v2::PathMeasurements (*path_measurements)(QType, common::ScaleLayout,
                                              const common::ChipHardwareProfile&);
    common::AuxKernelCostModel swiglu_post;
    std::vector<candidates::CandidatesOccInfo> candidates_occ;
    BoundModule bf16, fp8_row, fp8_block, nvfp4, mxfp8, q4, q5, q6, q8;
};

ActivationPacketPlan sm12x_plan_activation_packet(const TargetLinearConfig& cfg,
                                                  std::span<const ActivationConsumerDesc> consumers,
                                                  std::int32_t min_tokens, std::int32_t max_tokens,
                                                  ActivationPacketPlanOptions opts);

void sm12x_prepare_activation_packet(const TargetLinearConfig& cfg, const Tensor& x,
                                     const ActivationPacketPlan& plan, ActivationPacket& out,
                                     WorkspaceArena& scratch, const ExecutionView& exec);

std::size_t sm12x_linear_workspace_bytes(
    const TargetLinearConfig& cfg, QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k,
    ActivationPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens, bool has_bias,
    bool has_residual, common::ProjectionKind kind = common::ProjectionKind::Linear,
    int split_bm_gcd = 0, bool has_bf16_input = true);

void sm12x_linear(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w, Tensor& out,
                  ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                  LinearEpilogue epilogue);

void sm12x_linear_pair(const TargetLinearConfig& cfg, const Tensor& x0, const Tensor& x1,
                       const Weight& w0, const Weight& w1, Tensor& y0, Tensor& y1,
                       ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                       LinearEpilogue ep0, LinearEpilogue ep1);

void sm12x_linear_packet(const TargetLinearConfig& cfg, const ActivationPacket& x, const Weight& w,
                         Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                         const ExecutionView& exec, LinearEpilogue epilogue);

std::size_t sm12x_linear_split_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                               QuantLayout layout,
                                               std::span<const std::int32_t> segment_rows,
                                               std::int32_t k, ActivationPolicy policy,
                                               std::int32_t min_tokens, std::int32_t max_tokens,
                                               bool has_bias);

void sm12x_linear_split(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w,
                        std::span<const SplitOutputSlice> outputs, ActivationPolicy policy,
                        WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias);

void sm12x_linear_split_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                               const Weight& w, std::span<const SplitOutputSlice> outputs,
                               ActivationPolicy policy, WorkspaceArena& workspace,
                               const ExecutionView& exec, const Tensor* bias);

std::size_t sm12x_linear_swiglu_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                                QuantLayout layout, std::int32_t gate_up_rows,
                                                std::int32_t k, ActivationPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens,
                                                bool has_bias);

void sm12x_linear_swiglu(const TargetLinearConfig& cfg, const Tensor& x, const Weight& gate_up_w,
                         Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                         const ExecutionView& exec, const Tensor* bias, float clamp_limit);

void sm12x_linear_swiglu_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                const Weight& gate_up_w, Tensor& out, ActivationPolicy policy,
                                WorkspaceArena& workspace, const ExecutionView& exec,
                                const Tensor* bias, float clamp_limit);

std::size_t sm12x_linear_swiglu_to_packet_workspace_bytes(
    const TargetLinearConfig& cfg, QType qtype, QuantLayout layout, std::int32_t gate_up_rows,
    std::int32_t k, const ActivationPacketPlan& out_plan, ActivationPolicy policy,
    std::int32_t min_tokens, std::int32_t max_tokens, bool has_bias);

void sm12x_linear_swiglu_to_packet(const TargetLinearConfig& cfg, const Tensor& x,
                                   const Weight& gate_up_w, const ActivationPacketPlan& out_plan,
                                   ActivationPacket& out_packet, ActivationPolicy policy,
                                   WorkspaceArena& workspace, const ExecutionView& exec,
                                   const Tensor* bias, float clamp_limit);

void sm12x_linear_swiglu_packet_to_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                          const Weight& gate_up_w,
                                          const ActivationPacketPlan& out_plan,
                                          ActivationPacket& out_packet, ActivationPolicy policy,
                                          WorkspaceArena& workspace, const ExecutionView& exec,
                                          const Tensor* bias, float clamp_limit);

std::size_t sm12x_linear_candidates_workspace_bytes(const TargetLinearConfig& cfg, QType qtype,
                                                    QuantLayout layout, std::int32_t n,
                                                    std::int32_t k, const CandidateSpec& spec,
                                                    ActivationPolicy policy,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens, bool has_bias);

void sm12x_linear_candidates(const TargetLinearConfig& cfg, const Tensor& x, const Weight& w,
                             Tensor& out_keys, const CandidateSpec& spec, ActivationPolicy policy,
                             WorkspaceArena& workspace, const ExecutionView& exec,
                             const Tensor* bias);

void sm12x_linear_candidates_packet(const TargetLinearConfig& cfg, const ActivationPacket& x,
                                    const Weight& w, Tensor& out_keys, const CandidateSpec& spec,
                                    ActivationPolicy policy, WorkspaceArena& workspace,
                                    const ExecutionView& exec, const Tensor* bias);


// Tuning hooks for bench/ops/linear --sweep-pool
std::vector<common::tuning::PoolDescriptorInfo>
sm12x_dump_linear_pool_descriptors(const TargetLinearConfig& cfg);

std::vector<common::tuning::PoolCandidateInfo>
sm12x_inspect_linear_pool(const TargetLinearConfig& cfg, QType qtype, QuantLayout layout,
                          std::int32_t n, std::int32_t k, std::int32_t tokens,
                          ActivationPolicy policy, bool has_bias, bool has_residual,
                          bool prequantized, common::ProjectionKind kind, bool has_bf16_input,
                          std::int32_t split_bm_gcd, common::ScaleLayout packet_layout,
                          std::size_t workspace_limit);

void sm12x_launch_linear_pool_candidate(const TargetLinearConfig& cfg, std::uint32_t kernel_id,
                                        const common::SplitKPlan& split_k,
                                        const common::RasterPlan& raster, const Tensor& x,
                                        const Weight& w, Tensor& out, ActivationPolicy policy,
                                        WorkspaceArena& workspace, const ExecutionView& exec,
                                        LinearEpilogue epilogue,
                                        const ActivationPacket* prequantized_packet = nullptr);

void sm12x_launch_derived_pool_candidate(const TargetLinearConfig& cfg,
                                   const common::tuning::PoolCandidateInfo& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, std::span<const SplitOutputSlice> split,
                                   ActivationPolicy policy, WorkspaceArena& workspace,
                                   const ExecutionView& exec, const Tensor* bias, float clamp_limit);

} // namespace ninfer::ops::sm12x
