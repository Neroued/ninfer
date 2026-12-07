#pragma once

#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"
#include "ops/common/linear/cost_model.h"

#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x {

enum class LinearOpKind : std::uint8_t {
    Linear     = 0,
    Split      = 1,
    SwiGLU     = 2,
    Candidates = 3,
};

// Tier 2: Zero-new-kernel data-driven Shape -> Generic Pool KernelId override entry.
struct Tier2RouteEntry {
    LinearOpKind op          = LinearOpKind::Linear;
    QType qtype              = QType::BF16;
    ActivationPolicy policy  = ActivationPolicy::A16Only;
    std::int32_t m           = 0; // weight rows N
    std::int32_t k           = 0;
    std::int32_t min_tokens  = 1;
    std::int32_t max_tokens  = 0;
    std::uint32_t kernel_id  = 0;
    common::SplitKMode sk    = common::SplitKMode::None;
    std::int32_t sk_splits   = 1;
    common::RasterOrder rast = common::RasterOrder::TokenFast;
    std::int32_t rast_group  = 1;
};

struct TargetLinearConfig {
    common::TargetHardwareProfile hw{};
    std::span<const common::KernelDescriptor> bf16_pool{};
    std::span<const common::KernelDescriptor> nvfp4_pool{};
    std::span<const common::KernelDescriptor> q8_pool{};
    std::span<const common::KernelDescriptor> fp8_row_pool{};
    std::span<const common::KernelDescriptor> q4_pool{};
    std::span<const common::KernelDescriptor> q5_pool{};
    std::span<const common::KernelDescriptor> q6_pool{};
    std::span<const common::KernelDescriptor> mxfp8_pool{};
    std::span<const common::KernelDescriptor> fp8_block_pool{};
    std::span<const Tier2RouteEntry> tier2_routes{};
};

[[nodiscard]] inline const Tier2RouteEntry*
lookup_tier2_route(std::span<const Tier2RouteEntry> routes, LinearOpKind op, QType qtype,
                   ActivationPolicy policy, std::int32_t m, std::int32_t k,
                   std::int32_t tokens) noexcept {
    const Tier2RouteEntry* fallback = nullptr;
    for (const auto& r : routes) {
        if (r.qtype == qtype && r.policy == policy && r.m == m && r.k == k &&
            tokens >= r.min_tokens && tokens <= r.max_tokens) {
            if (r.op == op) { return &r; }
            if (op == LinearOpKind::Split && r.op == LinearOpKind::Linear && !fallback) {
                fallback = &r;
            }
        }
    }
    return fallback;
}

} // namespace ninfer::ops::sm12x
