#pragma once

#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_proj.h"

#include <variant>

namespace ninfer::ops {

struct GdnConvControl {
    const ProjectionWeights& weights;
    Tensor a_log, dt_bias;
    GdnControlOutputs out;
};

// A state destination selects the single-token update. A BF16 record tensor selects
// the verify window. Each follows the corresponding gdn_input_proj_conv contract.
// Control projection consumes the same x flattened to [K,T*B] and writes every physical
// column, including masked convolution columns. Control operands must be disjoint from
// convolution operands except for the shared input. Both projections borrow one arena.
using GdnConvDestination = std::variant<StateFieldView, Tensor>;
void gdn_input_proj_conv_control(const Tensor& x, const ProjectionWeights& weights,
                                 const Tensor& conv_weight, ConstStateFieldView source,
                                 GdnConvDestination destination, const Tensor& valid_columns,
                                 GdnConvOutputs outputs, GdnConvControl control,
                                 MemoryArena& workspace, CudaExecutionView execution);

// Update has T=1. Record has T>=2. Intervals may include both forms.
std::size_t gdn_input_proj_conv_control_workspace_capacity_bytes(const ProjectionProfile& weights,
                                                                 const ProjectionProfile& control,
                                                                 std::int32_t batch,
                                                                 std::int32_t first,
                                                                 std::int32_t last);

} // namespace ninfer::ops
