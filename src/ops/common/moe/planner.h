#pragma once

#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "common/target_hardware.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

// Private opaque encoding tags for MoeTokenPacket (never leaked to public headers).
inline constexpr std::uint64_t kMoePacketTagBf16        = 0x4D4F455F42463136ULL;
inline constexpr std::uint64_t kMoePacketTagFp8Group128 = 0x4D4F455F46503831ULL;
inline constexpr std::uint64_t kMoePacketTagMxfp8       = 0x4D4F455F4D584638ULL;
inline constexpr std::uint64_t kMoePacketTagNvfp4       = 0x4D4F455F4E563431ULL;
inline constexpr std::uint64_t kMoePacketTagFp8Row      = 0x4D4F455F46503852ULL;
inline constexpr std::uint64_t kMoePacketTagInt8Row     = 0x4D4F455F49385257ULL;

// Both projections share one activation path. A stricter policy on either
// one must also govern packet production and intermediate scratch sizing.
[[nodiscard]] bool moe_requires_a16(const MoeFfnSpec& ffn) noexcept;

// Sorted A4 input is either gathered for TMA or quantized directly per assignment.
[[nodiscard]] constexpr std::size_t nvfp4_sorted_scale_stride(std::size_t hidden) noexcept {
    return ((hidden + 15) / 16 + 15) & ~std::size_t{15};
}

inline constexpr int kIntSharedOverlapMaxTokens = 4;

struct MoeTokenPacketLayout {
    std::uint64_t tag       = kMoePacketTagBf16;
    std::size_t act_offset  = 0;
    std::size_t act_bytes   = 0;
    std::size_t scale_offset = 0;
    std::size_t scale_bytes  = 0;
    std::size_t weight_offset = 0; // FP32 [K]
    std::size_t id_offset     = 0; // I32  [K]
    std::size_t bytes_per_token = 0; // 64B aligned
};

[[nodiscard]] MoeTokenPacketLayout
compute_moe_token_packet_layout(std::int32_t hidden, std::int32_t top_k, std::uint64_t tag) noexcept;

[[nodiscard]] std::uint64_t select_moe_token_packet_tag(const RoutedMoeSpec& consumer) noexcept;

// Pure-CPU exact workspace sizing helpers covering inclusive [min_tokens, max_tokens].
[[nodiscard]] std::size_t
plan_route_tokens_workspace_bytes(const MoeRoutingSpec& spec,
                                  std::int32_t min_tokens, std::int32_t max_tokens);

[[nodiscard]] MoeTokenPacketPlan
plan_moe_token_packet_with_tag(const MoeRoutingSpec& routing, const RoutedMoeSpec& consumer,
                               std::uint64_t tag, std::int32_t min_tokens,
                               std::int32_t max_tokens);

[[nodiscard]] MoeTokenPacketPlan
plan_moe_token_packet_common(const MoeRoutingSpec& routing, const RoutedMoeSpec& consumer,
                             std::int32_t min_tokens, std::int32_t max_tokens);

[[nodiscard]] std::size_t
plan_routed_moe_workspace_bytes(const RoutedMoeSpec& spec, const SharedExpertSpec& shared,
                                ExpertSubsetKind subset, DType output_dtype, MoeEpilogue epilogue,
                                std::int32_t min_tokens, std::int32_t max_tokens,
                                const ChipHardwareProfile& hw);

[[nodiscard]] std::size_t
plan_fused_moe_workspace_bytes(const FusedMoeSpec& spec, ExpertSubsetKind subset,
                               DType output_dtype, MoeEpilogue epilogue,
                               std::int32_t min_tokens, std::int32_t max_tokens,
                               const ChipHardwareProfile& hw);

[[nodiscard]] std::size_t
plan_cpu_routed_moe_workspace_bytes(const RoutedMoeSpec& spec, ExpertSubsetKind subset,
                                    std::int32_t min_tokens, std::int32_t max_tokens);

} // namespace ninfer::ops::common
