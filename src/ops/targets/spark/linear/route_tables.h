#pragma once

#include "ops/shared/sm12x/linear/core/tier2_table.h"

#include <array>
#include <span>

namespace ninfer::ops::target_linear {

// Populated empirically in Phase 4 from --tune sweeps where a specific shape gains >2% over Tier 3.
inline std::span<const sm12x::Tier2RouteEntry> tier2_routes() noexcept {
    return {};
}

} // namespace ninfer::ops::target_linear
