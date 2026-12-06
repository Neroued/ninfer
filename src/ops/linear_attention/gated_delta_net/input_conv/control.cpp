#include "ninfer/ops/gdn_input_conv.h"
#include "ops/linear_attention/gated_delta_net/control/execute.h"
#include "ops/linear_attention/gated_delta_net/input_conv/execute.h"
#include "ops/linear_attention/gated_delta_net/input_conv/workspace.h"
#include "ops/common/host/operands.h"
#include "core/platform.h"
#if NINFER_TARGET_RTX5090
#    include "ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/control_launch.h"
#endif

namespace ninfer::ops {
namespace input = detail::gdn_input;
namespace ctrl  = detail::gdn_control;

std::size_t gdn_input_proj_conv_control_workspace_capacity_bytes(const ProjectionProfile& weights,
                                                                 const ProjectionProfile& control,
                                                                 int batch, int first, int last) {
    const auto input_weights   = input::describe_profile(weights);
    const auto control_weights = ctrl::describe_profile(control);
    if (control_weights.input_rows != input_weights.geometry.input_rows)
        throw std::invalid_argument(
            "GDN input and control projections require the same input width");
    input::validate_batch_interval(input::Publication::Snapshot, batch, first, last);
    std::size_t need = 0;
    if (first == 1)
        need = input::convolution_capacity(input_weights, input::Publication::Update, batch, 1, 1);
    if (last >= 2)
        need = std::max(need, input::convolution_capacity(input_weights, input::Publication::Record,
                                                          batch, std::max(2, first), last));
    return std::max(need, ctrl::capacity(control_weights, false, batch * first, batch * last));
}

void gdn_input_proj_conv_control(const Tensor& x, const ProjectionWeights& weights,
                                 const Tensor& conv, ConstStateFieldView source,
                                 GdnConvDestination destination, const Tensor& valid,
                                 GdnConvOutputs out, GdnConvControl control, MemoryArena& workspace,
                                 CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gdn_input_proj_conv_control";
    operand::device(workspace.device(), execution.device(), op, "workspace");
    const auto input_weights   = input::describe_weights(weights);
    const auto control_weights = ctrl::describe_weights(control.weights);
    input::validate_weights(input_weights);
    ctrl::validate_weights(control_weights);
    auto* dst                = std::get_if<StateFieldView>(&destination);
    auto& destination_tensor = dst ? dst->records.byte_offsets : std::get<Tensor>(destination);
    const auto publication   = dst ? input::Publication::Update : input::Publication::Record;
    const auto batch = input::validate_convolution(x, input_weights, conv, source, valid, out,
                                                   publication, destination_tensor);
    if (dst)
        input::validate_update_destination(*dst, input_weights.geometry.channels(), batch,
                                           execution.device());
    const auto flat = x.view({input_weights.geometry.input_rows, batch.columns()});
    ctrl::validate_projection(flat, control_weights, control.a_log, control.dt_bias, control.out);
    const auto plan = input::select_conv_plan(input_weights, batch);
    const auto control_plan =
        ctrl::select_projection_plan(control_weights.geometry, batch.columns());
    const auto bytes =
        std::max(input::workspace_bytes(input_weights, plan.projection, batch.columns(),
                                        dst && plan.materialized()),
                 ctrl::workspace_bytes(control_weights.geometry, control_plan, batch.columns()));
    const std::array<const Tensor*, 13> tensors{&x,
                                                &conv,
                                                &source.records.byte_offsets,
                                                &valid,
                                                &destination_tensor,
                                                &out.query,
                                                &out.key,
                                                &out.value,
                                                &out.z,
                                                &control.a_log,
                                                &control.dt_bias,
                                                &control.out.g,
                                                &control.out.beta};
    {
        auto scope         = workspace.scope();
        const auto scratch = bytes ? workspace.alloc_bytes(bytes, 256) : MemorySpan{};
        input::validate_storage(input_weights, tensors, execution, scratch,
                                &source.records.byte_offsets, dst ? &destination_tensor : nullptr);
        ctrl::validate_storage(&control_weights, {}, execution, scratch);
        for (auto* weight : {control_weights.first, control_weights.second}) {
            if (!weight) continue;
            const auto r = ctrl::weight_storage(*weight);
            for (const auto* tensor : tensors) {
                if (tensor->data && operand::overlaps(operand::blocks(*tensor, op), r))
                    throw std::invalid_argument("GDN convolution operand overlaps control weights");
            }
            for (auto* other : {input_weights.first, input_weights.second})
                if (other)
                    operand::disjoint(r, operand::range(other->payload, other->payload_bytes, op),
                                      op);
        }
    }
#if NINFER_TARGET_RTX5090
    if (plan.kernel == input::ConvKernel::Fp8Fused && input_weights.geometry.input_rows == 2048)
        return detail::gdn_fp8_n12288_k2048::launch_control(
            x, *input_weights.first, conv, source, destination, valid, out, *control_weights.first,
            control, execution.stream());
#endif
    {
        auto scope         = workspace.scope();
        const auto scratch = ctrl::allocate_workspace(workspace, control_weights.geometry,
                                                      control_plan, batch.columns());
        ctrl::execute_projection(flat, control_weights, control.a_log, control.dt_bias, control.out,
                                 control_plan, scratch, execution);
    }
    auto scope         = workspace.scope();
    const auto scratch = input::allocate_workspace(workspace, input_weights, plan.projection,
                                                   batch.columns(), dst && plan.materialized());
    if (dst) {
        const input::HistoryDestination publish{
            dst->records.storage.data, static_cast<const std::int64_t*>(destination_tensor.data),
            nullptr, dst->field.tensor.region.offset, 0};
        input::launch_snapshot(x, input_weights, conv, source, publish, valid, out, batch, plan,
                               scratch, execution.stream());
    } else
        input::launch_record(x, input_weights, conv, source, valid, out, destination_tensor, batch,
                             plan, scratch, execution.stream());
}

} // namespace ninfer::ops
