#pragma once

#include "models/common/parallel.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::models::moe {

// Balanced, model-agnostic EP dispatch policy supporting:
//  - Pure DP+EP (adp=1, tp=1)
//  - Coupled TP+DP+EP (adp=1, tp>1): partitions tokens evenly across TP lanes so each token is
//    dispatched by exactly one TP owner (ZERO redundant Broadcast, ZERO duplicate dispatch!)
//  - Coupled TP+ADP+DP+EP (adp=tp, e.g. dp4+tp2+adp2+ep8 / dp8+tp2+adp2+ep16): each ADP lane
//    already owns its distinct token slice directly (100% zero-Broadcast, zero duplicate dispatch)
//  - Uniform EP AND asymmetric hot-expert replication via ExpertPlacementTable (locality-first
//    selection + deterministic load-balanced spreading across replicated peers).
class MoeDispatchPolicy {
public:
    struct RankGeometry {
        std::uint32_t tp_rank  = 0, tp_size = 1;
        std::uint32_t adp_rank = 0, adp_size = 1;
        std::uint32_t ep_rank  = 0, ep_size = 1;
        std::uint32_t dp_rank  = 0, dp_size = 1;
    };

    struct OwnedTokenSlice {
        std::uint32_t begin = 0;
        std::uint32_t count = 0;
    };

    MoeDispatchPolicy(RankGeometry geom, ExpertPlacementTable placement)
        : geom_(geom), placement_(std::move(placement)) {
        if (!geom_.tp_size || geom_.tp_rank >= geom_.tp_size || !geom_.adp_size ||
            geom_.adp_rank >= geom_.adp_size || !geom_.ep_size || geom_.ep_rank >= geom_.ep_size ||
            !geom_.dp_size || geom_.dp_rank >= geom_.dp_size)
            throw std::invalid_argument("invalid MoeDispatchPolicy rank geometry");
        if (geom_.adp_size > geom_.tp_size || geom_.tp_size % geom_.adp_size != 0)
            throw std::invalid_argument("ADP size must divide TP size");
        validate_expert_placement(placement_);
        if (placement_.ep_size != geom_.ep_size)
            throw std::invalid_argument("ExpertPlacementTable EP size differs from rank geometry");
    }

    [[nodiscard]] const RankGeometry& geometry() const noexcept { return geom_; }
    [[nodiscard]] const ExpertPlacementTable& placement() const noexcept { return placement_; }

    // Sub-slice of local replica tokens owned by this rank for EP dispatch.
    // When adp_size == tp_size (each rank has its own ADP batch), every rank owns [0, tokens).
    // When adp_size < tp_size (TP ranks share identical hidden states), each TP lane within an
    // ADP group owns a balanced contiguous slice so no token is ever dispatched twice.
    [[nodiscard]] OwnedTokenSlice owned_tokens(std::uint32_t local_tokens) const noexcept {
        if (local_tokens == 0) return {0, 0};
        const std::uint32_t shared_lanes = geom_.tp_size / geom_.adp_size;
        if (shared_lanes <= 1) return {0, local_tokens};
        const std::uint32_t lane  = geom_.tp_rank % shared_lanes;
        const std::uint32_t base  = local_tokens / shared_lanes;
        const std::uint32_t rem   = local_tokens % shared_lanes;
        const std::uint32_t begin = lane * base + std::min(lane, rem);
        const std::uint32_t count = base + (lane < rem ? 1U : 0U);
        return {begin, count};
    }

    // Builds the single-owner expert lookup table [E] for uniform/locality-first GPU dispatch.
    // For single-owner placements, table[e] is exact; for hot-replicated placements, picks local
    // if resident, else deterministic spread by (e + ep_rank).
    [[nodiscard]] std::vector<std::int32_t> build_primary_owner_table() const {
        std::vector<std::int32_t> table(placement_.expert_count, -1);
        for (const auto& entry : placement_.entries) {
            const auto e         = entry.logical_expert;
            const auto& owners   = entry.ep_ranks;
            std::uint32_t chosen = owners[(std::uint64_t(e) + geom_.ep_rank) % owners.size()];
            for (auto owner : owners)
                if (owner == geom_.ep_rank) {
                    chosen = geom_.ep_rank;
                    break;
                }
            table[e] = static_cast<std::int32_t>(chosen);
        }
        return table;
    }

private:
    RankGeometry geom_;
    ExpertPlacementTable placement_;
};

} // namespace ninfer::models::moe
