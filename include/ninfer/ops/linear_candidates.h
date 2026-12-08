#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"

#include <bit>
#include <climits>
#include <cmath>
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

// Lossless descending-score, ascending-ID 64-bit order key (larger uint64 = better candidate).
[[nodiscard]] inline std::uint64_t pack_candidate_order_key(float score, std::int32_t global_id) noexcept {
    if (global_id == INT_MAX) { return 0; }
    if (std::isnan(score)) { return 0; }
    if (score == 0.0F) { score = 0.0F; }
    const std::uint32_t bits    = std::bit_cast<std::uint32_t>(score);
    const std::uint32_t ordered = (bits & 0x80000000U) != 0U ? ~bits : (bits ^ 0x80000000U);
    return (static_cast<std::uint64_t>(ordered) << 32) |
           static_cast<std::uint32_t>(0xffffffffU - static_cast<std::uint32_t>(global_id));
}

[[nodiscard]] inline float unpack_candidate_score(std::uint64_t key) noexcept {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t bits =
        (ordered & 0x80000000U) != 0U ? (ordered ^ 0x80000000U) : ~ordered;
    return std::bit_cast<float>(bits);
}

[[nodiscard]] inline std::int32_t unpack_candidate_id(std::uint64_t key) noexcept {
    if (key == 0) { return INT_MAX; }
    return static_cast<std::int32_t>(0xffffffffU - static_cast<std::uint32_t>(key));
}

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
