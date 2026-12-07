#pragma once

#include "ninfer/artifact/materializer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>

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

// Pre-quantized ActivationPacket entry for 1->N fan-out reuse.
void linear(const ActivationPacket& x, const Weight& w, Tensor& out,
            ActivationPolicy policy, WorkspaceArena& workspace,
            const ExecutionView& exec, LinearEpilogue epilogue = {});

// Target-owned startup weight storage preparer (in-place repack/swizzle if needed, else no-op).
[[nodiscard]] std::unique_ptr<artifact::WeightStoragePreparer> make_linear_weight_preparer();

} // namespace ninfer::ops
