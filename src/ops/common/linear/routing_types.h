#pragma once

#include "ninfer/ops/activation_packet.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::ops::common {

enum class ProjectionKind : std::uint8_t { Linear, Split, SwiGlu };

enum class SplitKCapability : std::uint8_t {
    None     = 0,
    Uniform  = 1,
    TailWave = 2,
    Both     = 3,
};

enum class SplitKMode : std::uint8_t {
    None     = 0,
    Uniform  = 1,
    TailWave = 2,
};

enum class ActivationPath : std::uint8_t {
    A16 = 0,
    A8  = 1,
    A4  = 2,
};

enum class RasterOrder : std::uint8_t {
    RowFast       = 0,
    TokenFast     = 1,
    GroupedRows   = 2,
    GroupedTokens = 3,
};

struct SplitKPlan {
    SplitKMode mode         = SplitKMode::None;
    std::int32_t splits     = 1; // Uniform split count
    std::int32_t full_tiles = 0; // TailWave: non-split leading tiles
    std::int32_t tail_tiles = 0; // TailWave: tail tiles that split K
    std::int32_t split_ctas = 0; // TailWave: total CTAs launched for tail_tiles
};

struct RasterPlan {
    RasterOrder order       = RasterOrder::TokenFast;
    std::int32_t group_size = 1;
};

struct RouteDecision {
    bool found               = false;
    std::size_t kernel_index = 0;
    std::uint32_t kernel_id  = 0;
    double est_us            = std::numeric_limits<double>::infinity();
    SplitKPlan split_k{};
    RasterPlan raster{};
};

[[nodiscard]] inline bool policy_allows_path(ActivationPolicy policy,
                                             ActivationPath path) noexcept {
    switch (path) {
    case ActivationPath::A16: return true;
    case ActivationPath::A8:
        return policy == ActivationPolicy::AllowA8 || policy == ActivationPolicy::AllowA4;
    case ActivationPath::A4: return policy == ActivationPolicy::AllowA4;
    }
    return false;
}

} // namespace ninfer::ops::common
