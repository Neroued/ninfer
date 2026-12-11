#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace ninfer::models::common {

struct LocalNodeRankInfo {
    std::uint32_t local_ranks_on_node = 1;
    bool node_contains_rank0          = true;
};

// Deterministically counts how many ranks share this rank's physical node_id
// and whether rank 0 (owner of CPU media_cache) resides on this node.
[[nodiscard]] LocalNodeRankInfo compute_local_node_rank_info(const model::ExecutionTopology& topo,
                                                             model::RankId rank) noexcept;

// Computes the true physical minimum viable Zone 3 Device arena size from CompiledContextSchema
// and warmup scratch requirements (replaces hardcoded 8 MiB / fake 10-state floors).
[[nodiscard]] std::size_t
compute_min_viable_zone3_bytes(const context::CompiledContextSchema& schema,
                               std::size_t warmup_scratch_bytes) noexcept;

// Synchronizes Zone 3 Device & Host arena sizes across all ranks in a single rendezvous exchange
// (min across world_size so rank 0's EngineCore ContextStore stays within every rank's backing).
void sync_zone3_budgets_across_ranks(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     std::size_t& zone3_device_bytes,
                                     std::size_t& zone3_host_bytes);

struct ContextCapacitySummary {
    std::size_t zone3_device_bytes                = 0;
    std::size_t zone3_host_bytes                  = 0;
    std::size_t per_block_device_bytes            = 0;
    std::size_t state_slab_bytes                  = 0;
    std::uint32_t block_tokens                    = 0;
    std::uint32_t cp_size                         = 1;
    std::uint32_t reference_active_states         = 0;
    std::uint32_t kv_capacity_tokens_peak         = 0;
    std::uint32_t kv_capacity_tokens_at_max_batch = 0;
    std::uint32_t max_state_slots_peak            = 0;
    std::uint32_t max_physical_context_tokens     = 0;
    std::uint32_t effective_max_context_tokens    = 0;
    bool max_context_auto_clamped                 = false;

    [[nodiscard]] std::string format_capacity() const;
};

// Computes honest Unified Pool capacity metrics, enforces --min-kv-tokens SLA guard,
// and resolves/validates --max-context (auto clamp or explicit fail-fast).
[[nodiscard]] ContextCapacitySummary resolve_context_capacity_and_validate(
    const context::CompiledContextSchema& schema, std::size_t zone3_device_bytes,
    std::size_t zone3_host_bytes, std::uint32_t cp_size, std::uint32_t max_batch_size,
    std::uint32_t requested_max_context, std::uint32_t model_max_position_embeddings,
    std::uint32_t min_kv_tokens);

} // namespace ninfer::models::common
