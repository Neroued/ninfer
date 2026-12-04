#include "models/qwen4/execution/ffn.h"
#include "ninfer/ops/linear_swiglu.h"
#include "core/layout.h"

namespace ninfer::models::qwen4::execution {
void feed_forward(const Tensor& input, const BlockParameters& layer, Tensor& output,
                  ops::MoeTokenValidity valid, MemoryArena& arena, CudaExecutionView cuda) {
    auto scope = arena.scope();
    if (const auto* dense = std::get_if<ops::SwiGLUWeights>(&layer.ffn)) {
        auto product = arena.alloc(DType::BF16, {dense->down.weight.k, input.ne[1]});
        {
            auto scratch = arena.scope();
            ops::linear_swiglu(input, dense->gate_up.weight, product, dense->gate_up.policy, arena,
                               cuda);
        }
        ops::linear(product, dense->down.weight, output, dense->down.policy, arena, cuda);
    } else {
        const auto& m = std::get<moe::Parameters>(layer.ffn);
        moe::execute(input, m, m.resident, ops::MoeEpilogue::Write, output, valid, arena, cuda);
    }
}

std::size_t feed_forward_workspace_bytes(const BlockProfile& layer, int first, int last) {
    if (const auto* dense = std::get_if<DenseFfnProfile>(&layer.ffn)) {
        const auto& gate = dense->gate_up;
        const auto& down = dense->down;
        WorkspaceLayoutBuilder workspace;
        (void)workspace.alloc(DType::BF16, {down.k, last});
        (void)workspace.alloc_bytes(
            std::max(ops::linear_swiglu_workspace_capacity_bytes(gate.qtype, gate.n, gate.k,
                                                                 gate.policy, first, last),
                     ops::linear_workspace_capacity_bytes(down.qtype, down.n, down.k, down.policy,
                                                          first, last)));
        return workspace.peak_bytes();
    }
    const auto& m = std::get<MoeProfile>(layer.ffn);
    return moe::workspace_bytes(m.math, ops::MoeEpilogue::Write, first, last, m.subset);
}
} // namespace ninfer::models::qwen4::execution
