#pragma once

#include "models/common/frontend/digest.h"
#include "models/common/frontend/media.h"
#include "ninfer/types.h"

#include <span>

namespace ninfer::models::frontend {

struct MediaInputIdentity {
    VisionItem item;
    // Binds preprocessing parameters and the realized patch representation, independently of rank.
    Sha256Digest preparation_digest{};
};

// Positions are token ordinals. Views borrow immutable input; placement and cache policy are
// absent.
struct InputPrefixView {
    std::span<const TokenId> tokens;
    std::span<const MediaInputIdentity> media;
};

[[nodiscard]] bool complete_input_frontier(InputPrefixView input, std::size_t frontier);

} // namespace ninfer::models::frontend
