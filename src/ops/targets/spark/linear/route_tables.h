#pragma once

#include "ops/shared/sm12x/linear/core/sm12x_dispatch.h"

#include <array>
#include <span>

namespace ninfer::ops::target_linear {

// Pure Tier-3 physics-calibrated dispatch covers all precisions on DGX Spark
// without per-point [T, T] Tier-2 route overrides.
inline constexpr std::array<sm12x::Tier2RouteEntry, 0> kTier2Routes{};

[[nodiscard]] inline std::span<const sm12x::Tier2RouteEntry> tier2_routes() noexcept {
    return kTier2Routes;
}

} // namespace ninfer::ops::target_linear
