#pragma once

#include "common/ngram/table.h"
#include "ninfer/model/registry.h"

namespace ninfer::models::common::ngram {

inline constexpr std::uint32_t kFlightSlots = 3;

struct PlacementBudget {
    std::size_t device_bytes        = 0;
    std::size_t node_host_bytes     = 0;
    std::size_t per_rank_host_bytes = 0;
    std::size_t local_weight_bytes  = 0; // Already aligned by the weight planner.
    std::size_t shared_table_bytes  = 0;
    std::uint32_t node_ranks        = 1;
    std::uint32_t max_tokens        = 0;
    bool shared_physical_memory     = false;
    bool offload_moe_experts        = false;
    DiskOptions disk{};
};

struct PlacementDecision {
    model::NgramPlacement placement;
    std::size_t device_weight_bytes;
    std::size_t device_staging_bytes;
    std::size_t node_shared_host_bytes;
    std::size_t per_rank_host_aux_bytes;
};

// Pass all participating ranks' budgets to select a common feasible placement.
// Return the local rank's reservation. Zero weight/table bytes mean unavailable.
[[nodiscard]] PlacementDecision resolve_ngram_placement(const NgramHasher&, model::NgramPlacement,
                                                        std::span<const PlacementBudget> stage,
                                                        std::uint32_t rank = 0);

} // namespace ninfer::models::common::ngram
