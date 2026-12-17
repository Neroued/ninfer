#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

struct LinearEpilogue {
    const Tensor* bias     = nullptr; // Optional BF16 [N]
    const Tensor* residual = nullptr; // Optional BF16 [N, T]; may exact-alias `out` for in-place +=
};

// Startup workspace query over inclusive [min_tokens, max_tokens].
// Throws on invalid or unsupported (qtype, layout, policy, alignment) combinations.
[[nodiscard]] std::size_t
linear_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                std::int32_t n, std::int32_t k,
                                ActivationPolicy policy,
                                std::int32_t min_tokens, std::int32_t max_tokens,
                                bool has_bias = false, bool has_residual = false);

// Standard BF16 input entry: out = W * x [+ bias] [+ residual].
void linear(const Tensor& x, const Weight& w, Tensor& out,
            ActivationPolicy policy, WorkspaceArena& workspace,
            const ExecutionView& exec, LinearEpilogue epilogue = {});

// Two independent projections with matching N, K, token count, weight type
// and layout. Inputs and weights may be shared. Outputs must be disjoint
// from each other and all reads except their own exact residual alias.
// Specify each workspace flag if either projection uses that epilogue.
[[nodiscard]] std::size_t linear_pair_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k, ActivationPolicy policy,
    std::int32_t min_tokens, std::int32_t max_tokens, bool has_bias = false, bool has_residual = false);

void linear_pair(const Tensor& first_input, const Tensor& second_input,
                 const Weight& first_weight, const Weight& second_weight,
                 Tensor& first_out, Tensor& second_out, ActivationPolicy policy,
                 WorkspaceArena& workspace, const ExecutionView& exec,
                 LinearEpilogue first_epilogue = {}, LinearEpilogue second_epilogue = {});

// Pre-quantized ActivationPacket entry for 1->N fan-out reuse.
void linear(const ActivationPacket& x, const Weight& w, Tensor& out,
            ActivationPolicy policy, WorkspaceArena& workspace,
            const ExecutionView& exec, LinearEpilogue epilogue = {});

} // namespace ninfer::ops
