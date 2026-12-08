#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

enum class CandidateKind : std::uint8_t {
    Top1        = 0, // out_keys: I64 [1, T]
    Top1WithLse = 1, // out_keys: I64 [2, T] (row 0 = top1 order key, row 1 = bit_cast<int64>(double lse))
    TopK        = 2, // out_keys: I64 [k, T], descending by (score desc, global_id asc)
};

struct CandidateSpec {
    CandidateKind kind              = CandidateKind::Top1;
    std::int32_t k                  = 1;
    std::int32_t token_begin        = 0;
    std::int32_t token_domain       = 0; // 0 means default = w.n when row_to_global_ids == nullptr
    const Tensor* row_to_global_ids = nullptr; // Optional I32 [N] mapping local row -> global token ID
};

[[nodiscard]] std::size_t
linear_candidates_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                           std::int32_t n, std::int32_t k,
                                           const CandidateSpec& spec,
                                           ActivationPolicy policy,
                                           std::int32_t min_tokens, std::int32_t max_tokens,
                                           bool has_bias = false);

void linear_candidates(const Tensor& x, const Weight& w, Tensor& out_keys,
                       const CandidateSpec& spec, ActivationPolicy policy,
                       WorkspaceArena& workspace, const ExecutionView& exec,
                       const Tensor* bias = nullptr);

void linear_candidates(const ActivationPacket& x, const Weight& w, Tensor& out_keys,
                       const CandidateSpec& spec, ActivationPolicy policy,
                       WorkspaceArena& workspace, const ExecutionView& exec,
                       const Tensor* bias = nullptr);

} // namespace ninfer::ops
