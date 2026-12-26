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

// ============================================================================
// grouped_linear — G-group block-diagonal batched projection
//   For each group g in [0, G) and token t in [0, T):
//     out[:, g, t] = W[g] @ x[:, g, t]
//   Consumes contiguous [K_g, G, T] directly (zero intermediate transpose) and
//   produces contiguous [N_g, G, T] (directly viewable as [N_g * G, T]).
//
//   Storage & shape invariants:
//     - w:   Raw 3D Device Weight (ndim == 3, prepared.storage_tag == 0),
//            shape = {G, N_g, K_g}, n = N_g, k = K_g, constant stride across G:
//              * BF16 Contiguous:              codes [G, N_g, K_g]
//              * FP8_E4M3FN_ROW_BF16 RowScale: codes [G, N_g, K_g], scales BF16 [G, N_g]
//              * MXFP8 RowGroupScale:          codes [G, N_g, K_g], scales UE8M0 [G, N_g, K_g/32]
//     - x:   Contiguous Device BF16 [K_g, G, T], or ActivationPacket with
//            k == K_g and tokens == G * T (column index = t * G + g).
//     - out: Contiguous Device BF16 [N_g, G, T]; must not alias x.
//     - T == 0 is a safe no-op.
// ============================================================================

[[nodiscard]] std::size_t grouped_linear_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t groups, std::int32_t n_per_group,
    std::int32_t k_per_group, ActivationPolicy policy, std::int32_t min_tokens,
    std::int32_t max_tokens);

void grouped_linear(const Tensor& x, const Weight& w, Tensor& out, ActivationPolicy policy,
                    WorkspaceArena& workspace, const ExecutionView& exec);

void grouped_linear(const ActivationPacket& x, const Weight& w, Tensor& out,
                    ActivationPolicy policy, WorkspaceArena& workspace,
                    const ExecutionView& exec);

} // namespace ninfer::ops
