#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

enum class ActivationPolicy : std::uint8_t {
    A16Only = 0,
    AllowA8 = 1,
    AllowA4 = 2,
};

struct ActivationConsumerDesc {
    QType weight_qtype        = QType::BF16;
    QuantLayout weight_layout = QuantLayout::Contiguous;
    ActivationPolicy policy   = ActivationPolicy::A16Only;
    std::int32_t k            = 0;
    float activation_scale    = 1.0F;
    std::int32_t n            = 0; // Optional consumer rows (0 = unknown; set > 0 to prove no A16 fallback)
};

struct ActivationPacketPlanOptions {
    bool allow_alias_bf16 = true;
    bool require_bf16     = false;
};

struct ActivationPacketPlan {
    std::size_t packet_bytes          = 0;
    std::size_t prepare_scratch_bytes = 0;
    std::uint64_t opaque_encoding_tag = 0;
    bool aliases_bf16                 = false;
    bool requires_bf16                = true;
    bool supports_direct_epilogue     = false;
};

// Startup-only planning: computes opaque storage budget for 1->N fan-out consumers over
// inclusive [min_tokens, max_tokens]. Sets requires_bf16 = false when every consumer is
// proven to execute directly from opaque_storage without BF16 fallback (enabling fused
// rmsnorm_to_packet / silu_mul_to_packet producers to skip BF16 HBM writeback).
[[nodiscard]] ActivationPacketPlan
plan_activation_packet(std::span<const ActivationConsumerDesc> consumers,
                       std::int32_t min_tokens, std::int32_t max_tokens,
                       ActivationPacketPlanOptions opts = {});

// Non-owning handle bound to caller-owned ExecutionArena / WorkspaceArena backing.
// bf16_view may be empty when plan.requires_bf16 == false and a fused producer populates opaque_storage.
struct ActivationPacket {
    Tensor bf16_view;
    MemorySpan opaque_storage;
    std::uint64_t opaque_encoding_tag = 0;
    std::int32_t k                    = 0;
    std::int32_t tokens               = 0;
};

// Quantizes/packs BF16 x [K, T] once for all planned consumers. No-op when packet_bytes == 0.
void prepare_activation_packet(const Tensor& x, const ActivationPacketPlan& plan,
                               ActivationPacket& out, WorkspaceArena& scratch,
                               const ExecutionView& exec);

} // namespace ninfer::ops
