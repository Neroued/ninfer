#pragma once

#include "models/common/parallel.h"

#include <algorithm>
#include <cstdint>
#include <span>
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

    struct DispatchStats {
        std::uint64_t owned_tokens            = 0;
        std::uint64_t total_routes            = 0;
        std::uint64_t unique_peer_tokens      = 0;
        std::uint64_t local_routes            = 0;
        std::uint64_t remote_routes           = 0;
        std::uint64_t dummy_bytes             = 0;
        std::uint64_t effective_payload_bytes = 0;
        std::vector<std::uint32_t> unique_tokens_per_peer;
        std::vector<std::uint32_t> routes_per_peer;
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

    // Selects target EP rank for (token_index, global_expert).
    // Locality-first: if the expert is resident on this rank, always route locally (zero wire).
    // Otherwise deterministically balance across candidate replicas by (token_index + ep_rank).
    [[nodiscard]] std::uint32_t target_ep_rank(std::uint32_t token_index,
                                               std::int32_t global_expert) const {
        if (global_expert < 0 ||
            static_cast<std::uint32_t>(global_expert) >= placement_.expert_count)
            throw std::out_of_range("expert ID out of range in MoeDispatchPolicy");
        const auto& owners = placement_.entries[static_cast<std::size_t>(global_expert)].ep_ranks;
        if (owners.size() == 1) return owners[0];
        for (auto owner : owners)
            if (owner == geom_.ep_rank) return geom_.ep_rank;
        return owners[(std::uint64_t(token_index) + geom_.ep_rank) % owners.size()];
    }

    // Builds the single-owner expert lookup table [E] for uniform/locality-first GPU dispatch.
    // For single-owner placements, table[e] is exact; for hot-replicated placements, picks local
    // if resident, else deterministic spread by (e + ep_rank).
    [[nodiscard]] std::vector<std::int32_t> build_primary_owner_table() const {
        std::vector<std::int32_t> table(placement_.expert_count, -1);
        for (std::uint32_t e = 0; e < placement_.expert_count; ++e) {
            const auto& owners = placement_.entries[e].ep_ranks;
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

    // Plans deduplicated per-peer dispatch statistics for [T, K] route IDs (row-major [T][K]).
    // Zero-token (ZeroSource) calls return zero routes and zero bytes without touching route_ids.
    [[nodiscard]] DispatchStats plan_dispatch(std::uint32_t local_tokens, std::uint32_t top_k,
                                              std::span<const std::int32_t> route_ids,
                                              std::size_t bytes_per_token,
                                              std::size_t bytes_per_route = 12) const {
        DispatchStats stats;
        stats.unique_tokens_per_peer.assign(geom_.ep_size, 0);
        stats.routes_per_peer.assign(geom_.ep_size, 0);
        const auto slice   = owned_tokens(local_tokens);
        stats.owned_tokens = slice.count;
        if (slice.count == 0) return stats;
        if (route_ids.size() < std::size_t(local_tokens) * top_k)
            throw std::invalid_argument("route_ids shorter than local_tokens * top_k");

        std::vector<std::uint8_t> peer_seen(geom_.ep_size, 0);
        for (std::uint32_t t = slice.begin; t < slice.begin + slice.count; ++t) {
            std::fill(peer_seen.begin(), peer_seen.end(), 0);
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const auto e = route_ids[std::size_t(t) * top_k + k];
                if (e < 0) continue;
                const auto peer = target_ep_rank(t, e);
                ++stats.total_routes;
                ++stats.routes_per_peer[peer];
                if (peer == geom_.ep_rank) {
                    ++stats.local_routes;
                } else {
                    ++stats.remote_routes;
                    if (!peer_seen[peer]) {
                        peer_seen[peer] = 1;
                        ++stats.unique_tokens_per_peer[peer];
                        ++stats.unique_peer_tokens;
                    }
                }
            }
        }
        for (std::uint32_t p = 0; p < geom_.ep_size; ++p) {
            if (p == geom_.ep_rank) continue;
            if (stats.unique_tokens_per_peer[p] > 0) {
                stats.effective_payload_bytes +=
                    std::size_t(stats.unique_tokens_per_peer[p]) * bytes_per_token +
                    std::size_t(stats.routes_per_peer[p]) * bytes_per_route;
            }
        }
        stats.dummy_bytes = 0; // Variable-length A2A never pads zero-count peers!
        return stats;
    }

private:
    RankGeometry geom_;
    ExpertPlacementTable placement_;
};

} // namespace ninfer::models::moe
