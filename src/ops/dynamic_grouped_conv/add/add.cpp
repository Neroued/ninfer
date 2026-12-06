#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ops/dynamic_grouped_conv/add/launch.h"
#include "core/platform.h"

namespace ninfer::ops::detail::dynamic_grouped_conv::add {
namespace {
Plan select_plan(int hidden, [[maybe_unused]] int input_rows, int width, int batch) {
    const int columns = width * batch;
#if NINFER_TARGET_SPARK
    if (hidden == 2048 && input_rows == 2048 && columns <= 16)
        return {Projection::SparkFused, 0, 0};
    if (hidden == 2048 && ((columns > 64 && columns <= 128) || columns > 192))
        return {Projection::SparkTma, 0, std::size_t(hidden) * columns * sizeof(std::uint16_t)};
#endif
    return {columns <= 88 ? Projection::TiledMma : Projection::MmaK128, (columns - 1) / 8,
            std::size_t(hidden) * columns * sizeof(std::uint16_t)};
}
} // namespace
} // namespace ninfer::ops::detail::dynamic_grouped_conv::add

namespace ninfer::ops {
namespace dc = detail::dynamic_grouped_conv;

std::size_t linear_dynamic_grouped_conv_add_workspace_capacity_bytes(int hidden, int input_rows,
                                                                     int min_width, int max_width,
                                                                     int min_batch, int max_batch) {
    dc::validate_interval(min_width, max_width, min_batch, max_batch, dc::kAddOp);
    dc::validate_add_geometry(hidden, input_rows);
    // Fused tiles use zero scratch. The remaining routes use one BF16 projection.
    return dc::add::select_plan(hidden, input_rows, max_width, max_batch).workspace_bytes;
}

void linear_dynamic_grouped_conv_add(const Tensor& x, const Weight& projection,
                                     const Tensor& base_kernel, const Tensor& finish_delta,
                                     Tensor& residual, MemoryArena& workspace,
                                     CudaExecutionView execution) {
    const auto stream = execution.stream();
    dc::validate_add(x, projection, base_kernel, finish_delta, residual, workspace, execution);
    const auto plan = dc::add::select_plan(residual.ne[0], x.ne[0], x.ne[1], x.ne[2]);
    auto scope      = workspace.scope();
    Tensor projected;
    if (plan.workspace_bytes != 0)
        projected = Tensor(workspace.alloc_bytes(plan.workspace_bytes), DType::BF16,
                           {residual.ne[0], x.ne[1], x.ne[2]});
#if NINFER_TARGET_SPARK
    if (plan.projection == dc::add::Projection::SparkFused ||
        plan.projection == dc::add::Projection::SparkTma)
        return dc::add::launch_spark(plan, x, projection, base_kernel, finish_delta, residual,
                                     projected, stream);
#endif
    dc::add::launch(plan, x, projection, base_kernel, finish_delta, residual, projected, stream);
}
} // namespace ninfer::ops
