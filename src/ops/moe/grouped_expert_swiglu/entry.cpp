#include "core/nvtx.h"
#include "core/platform.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/kernels/cuda/block_scaled/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/workspace.h"
#include "ops/moe/operands.h"

#include <stdexcept>

namespace ninfer::ops {
namespace {
namespace block_scaled = detail::moe_cuda::block_scaled;

block_scaled::Plan select_compact_plan(const RoutedSwiGLUProfile& profile, int grouped_tokens) {
    detail::validate_expert_profile(profile);
    if (profile.ffn.hidden != block_scaled::kHidden || profile.experts != block_scaled::kExperts)
        throw std::invalid_argument("grouped_expert_swiglu: unregistered expert geometry");
    if (profile.ffn.intermediate != 640 &&
        !(NINFER_TARGET_SPARK && profile.ffn.intermediate == 320))
        throw std::invalid_argument("grouped_expert_swiglu: unregistered intermediate dimension");
    if (profile.ffn.down_type != QType::NVFP4 &&
        profile.ffn.down_type != QType::FP8_E4M3FN_BLOCK128X128_BF16 &&
        !(NINFER_TARGET_SPARK && profile.ffn.down_type == QType::FP8_E4M3FN_BLOCK64X64_BF16))
        throw std::invalid_argument("grouped_expert_swiglu: requires block-scaled NVFP4 or FP8");

    block_scaled::Plan plan;
    plan.format       = profile.ffn.down_type;
    plan.intermediate = profile.ffn.intermediate;
    const int cols    = grouped_tokens <= 32 ? 8 : grouped_tokens <= 128 ? 32 : 64;
    plan.gate_columns = cols;
    plan.down_columns = cols;
    plan.atomic_output = false;
    plan.queued_ctas_per_sm = 4;
    plan.nvfp4.pipeline     = block_scaled::Nvfp4Pipeline::K128;
    plan.nvfp4.cache        = block_scaled::Nvfp4CachePolicy::Cached;
    plan.nvfp4.down_row_window = 0;
    return plan;
}

std::size_t compact_bytes(const RoutedSwiGLUProfile& profile, DType output_type,
                          std::int32_t grouped_tokens) {
    if (grouped_tokens < 0)
        throw std::invalid_argument("grouped_expert_swiglu: negative grouped token count");
    if (output_type != DType::BF16 && output_type != DType::FP32)
        throw std::invalid_argument("grouped_expert_swiglu: output must be BF16 or FP32");
    if (grouped_tokens == 0) {
        (void)select_compact_plan(profile, 1);
        return 0;
    }
    const auto plan = select_compact_plan(profile, grouped_tokens);
    WorkspaceLayoutBuilder layout;
    (void)block_scaled::allocate_compact(layout, plan, grouped_tokens, output_type == DType::FP32);
    return layout.peak_bytes(1);
}

void validate_group_vector(const Tensor& t, std::int32_t expected_len, Device device,
                           const char* name) {
    if (!t.data || t.dtype != DType::I32 || t.device != device || !t.is_contiguous() ||
        t.ne[0] != expected_len || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1)
        throw std::invalid_argument(std::string("grouped_expert_swiglu: invalid ") + name);
}
} // namespace

std::size_t grouped_expert_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                           DType output_type,
                                                           std::int32_t max_grouped_tokens) {
    if (max_grouped_tokens <= 0) return compact_bytes(profile, output_type, max_grouped_tokens);
    std::size_t peak = compact_bytes(profile, output_type, max_grouped_tokens);
    // Check tile-transition boundaries (32, 128) where job count formula changes.
    for (int boundary : {32, 128})
        if (boundary < max_grouped_tokens)
            peak = std::max(peak, compact_bytes(profile, output_type, boundary));
    return peak;
}

void grouped_expert_swiglu(const Tensor& x_packed, const RoutedSwiGLUProfile& profile,
                           const CudaSwiGLUExperts& experts, const CompactExpertGroups& groups,
                           Tensor& y_packed, MemoryArena& workspace, CudaExecutionView execution) {
    // M == 0 is a legal zero-cost no-op (safe under ZeroSource with empty Tensor or unmapped ptr).
    if (!x_packed.data || x_packed.ne[1] == 0) {
        (void)select_compact_plan(profile, 1);
        if (y_packed.data && y_packed.ne[1] != 0)
            throw std::invalid_argument("grouped_expert_swiglu: y_packed token count differs from 0");
        return;
    }
    if (y_packed.dtype != DType::BF16 && y_packed.dtype != DType::FP32)
        throw std::invalid_argument("grouped_expert_swiglu: output must be BF16 or FP32");

    const int m     = x_packed.ne[1];
    const auto plan = select_compact_plan(profile, m);
    detail::MoeOperands operands("grouped_expert_swiglu", execution);
    const int checked_m = operands.input(x_packed, profile.ffn.hidden);
    if (checked_m != m) throw std::invalid_argument("grouped_expert_swiglu: invalid x_packed");
    operands.output(y_packed, profile.ffn.hidden, m, MoeEpilogue::Write);
    operands.experts(experts, profile);
    validate_group_vector(groups.counts, profile.experts, execution.device(), "counts");
    validate_group_vector(groups.offsets, profile.experts + 1, execution.device(), "offsets");

    auto scope         = workspace.scope();
    const auto bytes   = compact_bytes(profile, y_packed.dtype, m);
    MemoryArena scratch(bytes ? workspace.alloc_bytes(bytes)
                              : MemorySpan{nullptr, 0, workspace.device()});
    operands.workspace(scratch.storage());
    operands.finish();

    nvtx::ScopedRange range(nvtx::Name::RoutedSwiGLU, nvtx::Category::Moe, m);
    const auto storage =
        block_scaled::allocate_compact(scratch, plan, m, y_packed.dtype == DType::FP32);
    block_scaled::launch_compact_grouped(x_packed, experts, groups.counts, groups.offsets, y_packed,
                                         plan, storage, execution);
}

} // namespace ninfer::ops
