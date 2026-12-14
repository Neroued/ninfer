#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::common {

struct LocalNodeRankInfo {
    std::uint32_t local_ranks_on_node = 1;
    bool node_contains_rank0          = true;
};

// Deterministically counts how many ranks share this rank's physical node_id
// and whether rank 0 (owner of CPU media_cache) resides on this node.
[[nodiscard]] LocalNodeRankInfo compute_local_node_rank_info(const model::ExecutionTopology& topo,
                                                             model::RankId rank) noexcept;

// One live state plus the copy-on-write / overlap destination on stateful models.
inline constexpr std::uint32_t kSingleSequenceStateSlabs = 2U;

// Empty-arena demand on the busiest CP rank, with each resident pool grown in whole slabs.
[[nodiscard]] std::size_t zone3_bytes_for_blocks(const context::CompiledContextSchema& schema,
                                                 std::uint32_t blocks, std::uint32_t cp_size,
                                                 std::uint32_t state_reserve_slabs) noexcept;

[[nodiscard]] std::uint32_t max_feasible_blocks(std::size_t device_arena_bytes,
                                                const context::CompiledContextSchema& schema,
                                                std::uint32_t cp_size,
                                                std::uint32_t state_reserve_slabs) noexcept;

// Scratch and live context use the same backing at different times.
[[nodiscard]] std::size_t
compute_min_viable_zone3_bytes(const context::CompiledContextSchema& schema,
                               std::size_t warmup_scratch_bytes) noexcept;

// Space to hold back when sizing optional device pools. The final capacity check
// uses the schema recompiled for the actual synchronized arena.
[[nodiscard]] std::size_t requested_zone3_bytes(const context::CompiledContextSchema& schema,
                                                std::uint32_t cp_size,
                                                const model::ModelLoadOptions& config) noexcept;

// Synchronizes Zone 3 Device & Host arena sizes across all ranks in a single rendezvous exchange
// (min across world_size so rank 0's EngineCore ContextStore stays within every rank's backing).
void sync_zone3_budgets_across_ranks(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     std::size_t& zone3_device_bytes,
                                     std::size_t& zone3_host_bytes);

struct GraphCaptureInputs {
    const model::ModelLoadOptions& config;
    const model::ExecutionTopology& topology;
    std::uint32_t local_layers;
    bool owns_lm_head;
    std::span<const std::uint32_t> decode_buckets;
    std::uint32_t max_graph_executables = 0U;
};

struct GraphCapturePlan {
    struct Batch {
        std::uint32_t bucket;
        std::uint32_t verify_width;
        bool split_ple;
        bool masked_fold;
    };

    struct Ragged {
        std::uint32_t tokens;
        bool mrope;
    };

    // One command can capture multiple keys (shared body, several heads), or replay
    // a shared prefix to capture the next upload slot. Charge each retained key once.
    GraphCaptureMemorySpec memory;
    std::vector<Batch> batches;
    std::vector<Ragged> ragged;
    bool warmup_extra_heads = true;
};

// Pure-CPU decode & ragged graph bucket builders.
[[nodiscard]] std::vector<std::uint32_t> make_fine_graph_buckets(std::uint32_t max_batch);
[[nodiscard]] std::vector<std::uint32_t> make_offload_graph_buckets(std::uint32_t max_batch);
[[nodiscard]] std::vector<std::uint32_t> make_ragged_token_buckets(std::uint32_t max_prefill_tokens);
[[nodiscard]] std::uint32_t select_ragged_token_bucket(std::uint32_t tokens,
                                                       std::uint32_t max_prefill_tokens) noexcept;

// Selects rank-invariant decode graph buckets honoring a device graph-executable budget.
// When max_graph_executables == 0 or fine buckets fit in budget, returns fine buckets;
// otherwise steps down to power-of-two buckets so hot working sets stay resident.
[[nodiscard]] std::vector<std::uint32_t> select_qwen35_graph_buckets(
    const model::ModelLoadOptions& config, const model::ExecutionTopology& topology,
    std::uint32_t local_layers, std::uint32_t max_graph_executables,
    std::span<const std::uint32_t> ragged_buckets, bool has_vision);
[[nodiscard]] std::vector<std::uint32_t> select_qwen4_graph_buckets(
    const model::ModelLoadOptions& config, const model::ExecutionTopology& topology,
    std::uint32_t local_layers, std::uint32_t max_graph_executables,
    model::PlePlacement placement, bool has_ple, std::uint32_t upload_slots);

[[nodiscard]] GraphCapturePlan plan_qwen35_graphs(const GraphCaptureInputs& inputs,
                                                  std::span<const std::uint32_t> ragged_buckets,
                                                  bool has_vision);
[[nodiscard]] GraphCapturePlan plan_qwen4_graphs(const GraphCaptureInputs& inputs,
                                                 model::PlePlacement placement, bool owns_ple,
                                                 std::uint32_t upload_slots);

struct ContextCapacitySummary {
    std::size_t zone3_device_bytes                = 0;
    std::size_t zone3_host_bytes                  = 0;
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
