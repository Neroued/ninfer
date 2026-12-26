#include "ninfer/ops/linear/grouped_linear.h"

#include "common/linear/operands.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"

#include <stdexcept>

namespace ninfer::ops {

std::size_t grouped_linear_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t groups, std::int32_t n_per_group,
    std::int32_t k_per_group, ActivationPolicy policy, std::int32_t min_tokens,
    std::int32_t max_tokens) {
    common::validate_grouped_linear_workspace_args(qtype, layout, groups, n_per_group, k_per_group,
                                                   policy, min_tokens, max_tokens);
    throw std::runtime_error("grouped_linear_workspace_capacity_bytes: not yet implemented on sm12x");
}

void grouped_linear(const Tensor& x, const Weight& w, Tensor& out, ActivationPolicy policy,
                    WorkspaceArena& workspace, const ExecutionView& exec) {
    (void)policy;
    (void)workspace;
    if (!exec.valid()) { throw std::invalid_argument("grouped_linear: invalid ExecutionView"); }
    common::validate_grouped_linear_operands(x, w, out, exec.device_id());
    if (x.data == nullptr) { return; }
    throw std::runtime_error("grouped_linear: not yet implemented on sm12x");
}

void grouped_linear(const ActivationPacket& x, const Weight& w, Tensor& out,
                    ActivationPolicy policy, WorkspaceArena& workspace,
                    const ExecutionView& exec) {
    (void)policy;
    (void)workspace;
    if (!exec.valid()) { throw std::invalid_argument("grouped_linear: invalid ExecutionView"); }
    common::validate_grouped_linear_packet_operands(x, w, out, exec.device_id());
    if (x.tokens == 0 || out.data == nullptr) { return; }
    throw std::runtime_error("grouped_linear(packet): not yet implemented on sm12x");
}

} // namespace ninfer::ops
