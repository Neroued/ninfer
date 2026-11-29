#pragma once

#include "ninfer/ops/moe.h"

namespace ninfer::models::moe {

// Resident parameters for top-k softmax routed SwiGLU + sigmoid-gated shared SwiGLU layers.
struct Parameters {
    ops::MoeProfile profile;
    Weight control;
    ops::SwiGLUWeights shared;
    ExpertBankId bank;
    ops::ExpertActivationCalibration activation_calibration;
    ExpertBankDeviceView resident;
    ops::ExpertSubset subset;
};

[[nodiscard]] inline std::size_t
softmax_workspace_bytes(const ops::MoeProfile& profile, ops::MoeEpilogue epilogue,
                        std::int32_t first, std::int32_t last,
                        ops::ExpertSubsetKind subset = ops::ExpertSubsetKind::All) {
    return ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(profile, subset, epilogue, first,
                                                                 last);
}

// BF16 [H,T] output. Write overwrites it; AddResidual adds to its existing value.
// Preserves the fused topk_softmax_swiglu_moe Op and supports CUDA Graph capture/replay.
inline void execute_softmax(const Tensor& hidden, const Parameters& parameters,
                            const ExpertBankDeviceView& experts, ops::MoeEpilogue epilogue,
                            Tensor& output, ops::MoeTokenValidity validity, MemoryArena& workspace,
                            CudaExecutionView execution, const ops::MoeExecutionHints& hints = {}) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    const auto storage = workspace.alloc_bytes(softmax_workspace_bytes(
        parameters.profile, epilogue, columns, columns, parameters.subset.kind));
    MemoryArena scratch(storage);
    const ops::MoeWeights weights{
        parameters.control, {experts, parameters.activation_calibration}, parameters.shared};
    ops::topk_softmax_swiglu_moe(hidden, parameters.profile, weights, parameters.subset, epilogue,
                                 output, validity, scratch, execution, hints);
}

} // namespace ninfer::models::moe
