#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ops/common/linear/cost_model.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::ops::common::tuning {

inline std::atomic<bool>& tier3_only_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void set_tier3_only(bool enabled) noexcept {
    tier3_only_flag().store(enabled, std::memory_order_relaxed);
}

[[nodiscard]] inline bool is_tier3_only() noexcept {
    return tier3_only_flag().load(std::memory_order_relaxed);
}

struct PoolCandidateInfo {
    std::uint32_t kernel_id = 0;
    std::string name;
    common::KernelArchetype archetype = common::KernelArchetype::TmaMma;
    common::ActivationPath act_path   = common::ActivationPath::A16;
    std::int32_t bm = 0, bn = 0, bk = 0, min_blocks = 1;
    double est_us = 0.0;
    common::SplitKCapability split_k_cap = common::SplitKCapability::None;
    common::SplitKPlan split_k{};
    common::RasterPlan raster{};
    std::size_t workspace_bytes = 0;
    bool selected_by_heuristic  = false;
};

// Target-implemented hooks for bench/ops/linear --sweep-pool and --tune.
std::vector<PoolCandidateInfo>
inspect_linear_pool(QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k,
                    std::int32_t tokens, ActivationPolicy policy, bool has_bias = false,
                    bool has_residual = false);

void launch_linear_pool_candidate(std::uint32_t kernel_id, const common::SplitKPlan& split_k,
                                  const common::RasterPlan& raster, const Tensor& x,
                                  const Weight& w, Tensor& out, ActivationPolicy policy,
                                  WorkspaceArena& workspace, const ExecutionView& exec,
                                  LinearEpilogue epilogue = {});

} // namespace ninfer::ops::common::tuning
