#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "common/linear/routing_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::ops::common::tuning {

struct PoolCandidateInfo {
    std::uint32_t kernel_id = 0;
    std::string name;
    std::string archetype;
    common::ActivationPath act_path = common::ActivationPath::A16;
    std::int32_t bm = 0, bn = 0, bk = 0, min_blocks = 1, warps_per_cta = 0;
    double est_us = 0.0;
    common::SplitKCapability split_k_cap = common::SplitKCapability::None;
    common::SplitKPlan split_k{};
    common::RasterPlan raster{};
    std::size_t workspace_bytes = 0;
    bool selected_by_heuristic  = false;
    KernelMeta meta{};
    std::int32_t split_row_granularity = 0, dynamic_smem_bytes = 0, real_occ = 0;
    ScaleLayout scale_layout = ScaleLayout::None;
    EpilogueMask epilogue_mask = EpilogueMask::None;
    bool uses_group_w_ratios = false;
};

struct PoolDescriptorInfo {
    std::string qtype_name;
    std::uint32_t kernel_id = 0;
    std::string name;
    std::string archetype;
    common::ActivationPath act_path = common::ActivationPath::A16;
    std::int32_t bm = 0, bn = 0, bk = 0, k_warps = 1, min_blocks = 1, warps_per_cta = 0;
    std::int32_t align_m = 1, align_k = 1, min_k = 0, max_k = 0, min_tokens = 1, max_tokens = 0;
    common::SplitKCapability split_k_cap = common::SplitKCapability::None;
    bool internal_tail_split_k = false;
    std::int32_t fixed_split_k = 1;
    bool fused_quantize        = false;
    bool single_k_step         = false;
    bool supports_swiglu       = false;
    bool supports_swiglu_pkt   = false;
    std::int32_t split_row_granularity = 0, dynamic_smem_bytes = 0, real_occ = 0;
    ScaleLayout scale_layout = ScaleLayout::None;
    EpilogueMask epilogue_mask = EpilogueMask::None;
    bool uses_group_w_ratios = false;
};

// Target-implemented hooks for bench/ops/linear --sweep-pool and tests/ops/linear/test_linear_pool.
std::vector<PoolDescriptorInfo> dump_linear_pool_descriptors();

std::vector<PoolCandidateInfo>
inspect_linear_pool(QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k,
                    std::int32_t tokens, ActivationPolicy policy, bool has_bias = false,
                    bool has_residual = false, bool prequantized = false,
                    ProjectionKind kind = ProjectionKind::Linear, bool has_bf16_input = true,
                    std::int32_t split_bm_gcd = 0, ScaleLayout packet_layout = ScaleLayout::None,
                    std::size_t workspace_limit = SIZE_MAX);

void launch_linear_pool_candidate(std::uint32_t kernel_id, const common::SplitKPlan& split_k,
                                  const common::RasterPlan& raster, const Tensor& x,
                                  const Weight& w, Tensor& out, ActivationPolicy policy,
                                  WorkspaceArena& workspace, const ExecutionView& exec,
                                  LinearEpilogue epilogue = {},
                                  const ActivationPacket* prequantized_packet = nullptr);

// Empty split selects the SwiGLU output. Use a plan from the corresponding pool.
void launch_derived_pool_candidate(const PoolCandidateInfo& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, std::span<const SplitOutputSlice> split,
                                   ActivationPolicy policy, WorkspaceArena& workspace,
                                   const ExecutionView& exec, const Tensor* bias, float clamp_limit);

} // namespace ninfer::ops::common::tuning
