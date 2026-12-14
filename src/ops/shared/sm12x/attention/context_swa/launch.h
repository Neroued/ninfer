#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/sliding_window.h"
#include "common/attention/operands.h"
#include "common/attention/planner.h"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

// SM12x-owned single source of truth for Tier-1 ContextQ / Cyclic-SWA MMA instantiations.
[[nodiscard]] inline constexpr bool sm12x_has_tier1_context_swa_mma(
    AttentionHeadGeometry g) noexcept {
    if (!g.valid()) { return false; }
    const std::int32_t grp = g.group_size();
    return g.head_dim == 128 && (grp == 3 || grp == 4 || grp == 8);
}

struct ContextSwaPartialView {
    float* acc = nullptr;
    float* m   = nullptr;
    float* l   = nullptr;
};

struct ContextSwaLaunchArgs {
    const __nv_bfloat16* q       = nullptr;
    const __nv_bfloat16* query_k = nullptr;
    const __nv_bfloat16* query_v = nullptr;
    const std::int32_t* anchor   = nullptr; // context_lengths [B] OR positions [T, B]
    const std::int32_t* valid    = nullptr; // valid_columns [B]
    const std::int32_t* tbl_rows = nullptr; // table_rows [B] (paged only)
    __nv_bfloat16* out           = nullptr;
    AttentionHeadGeometry geom{};
    std::int32_t tokens          = 0;
    std::int32_t batch           = 0;
    std::uint32_t window         = 0;
    bool anchor_is_positions     = false;
    common::PersistentSplitConfig split{};
    ContextSwaPartialView partials{};
    DeviceMathModifiers mod{};
    common::SplitPoolHeader* split_plan = nullptr;
};

void launch_split_pool(const ContextSwaLaunchArgs& args, cudaStream_t stream);

void launch_context_paged_attention(const ContextSwaLaunchArgs& args,
                                    const PagedKvDeviceDesc& paged, bool causal,
                                    cudaStream_t stream);

void launch_cyclic_swa_symmetric(const ContextSwaLaunchArgs& args,
                                 const CyclicRingDeviceDesc& ring, cudaStream_t stream);

void launch_cyclic_swa_causal(const ContextSwaLaunchArgs& args,
                              const CyclicRingDeviceDesc& ring, cudaStream_t stream);

void launch_cyclic_swa_blockwide(const ContextSwaLaunchArgs& args,
                                 const CyclicRingDeviceDesc& ring, cudaStream_t stream);

void launch_context_swa_reduce(const ContextSwaLaunchArgs& args, std::int32_t q_tiles_per_head,
                               std::int32_t rows_per_qtile, bool log2_max, cudaStream_t stream);

} // namespace ninfer::ops::sm12x_attn
