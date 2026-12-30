#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::common {

struct LocalNodeRankInfo {
    std::uint32_t local_ranks_on_node = 1;
    std::uint32_t node_ordinal        = 0;
    std::uint32_t local_rank_index    = 0;
};

// Deterministically counts how many ranks share this rank's physical node_id.
[[nodiscard]] LocalNodeRankInfo compute_local_node_rank_info(const model::ExecutionTopology& topo,
                                                             model::RankId rank) noexcept;

// One live state plus the copy-on-write / overlap destination on stateful models.
inline constexpr std::uint32_t kSingleSequenceStateSlabs = 2U;

// Empty-arena demand on the busiest CP rank, with each resident pool grown in whole slabs.
[[nodiscard]] std::size_t zone3_bytes_for_blocks(const context::CompiledContextSchema& schema,
                                                 std::uint32_t blocks, std::uint32_t cp_size,
                                                 std::uint32_t state_reserve_slots) noexcept;

[[nodiscard]] std::uint32_t max_feasible_blocks(std::size_t device_arena_bytes,
                                                const context::CompiledContextSchema& schema,
                                                std::uint32_t cp_size,
                                                std::uint32_t state_reserve_slots) noexcept;

// Scratch and live context use the same backing at different times.
[[nodiscard]] std::size_t
compute_min_viable_zone3_bytes(const context::CompiledContextSchema& schema,
                               std::size_t warmup_scratch_bytes) noexcept;

// Space to hold back when sizing optional device pools. The final capacity check
// uses the schema recompiled for the actual synchronized arena.
[[nodiscard]] std::size_t requested_zone3_bytes(const context::CompiledContextSchema& schema,
                                                std::uint32_t cp_size,
                                                const model::ModelLoadOptions& config) noexcept;

[[nodiscard]] std::vector<std::byte> encode_node_memory_proposal(const NodeRankMemoryProposal& proposal);
[[nodiscard]] NodeRankMemoryProposal decode_node_memory_proposal(std::span<const std::byte> bytes);

// Sample after all local ranks have finished their fixed allocations.
[[nodiscard]] Zone3PlanResult sync_node_pool_budgets(
    const model::ModelLoadOptions::EndpointExchangeFn& exchange, const LocalNodeRankInfo& local,
    StartupMemoryPlanner& planner, const Zone3PlanRequest& request,
    const std::function<DeviceMemorySnapshot()>& sample);

// Synchronizes Zone 3 Device & Host arena sizes across all ranks in a single rendezvous exchange
// (min across world_size so rank 0's EngineCore ContextStore stays within every rank's backing).
void sync_zone3_budgets_across_ranks(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     std::size_t& zone3_device_bytes,
                                     std::size_t& zone3_host_bytes,
                                     std::uint32_t& max_vision_unit_tokens);

// Returns the current size for explicit budgets, small deficits or a completed retry.
[[nodiscard]] std::size_t calibrated_zone3_bytes(const model::ModelLoadOptions& config,
                                                 const model::ExecutionTopology& topology,
                                                 std::size_t current, std::size_t minimum,
                                                 std::size_t deficit, bool rebalanced);

[[nodiscard]] std::uint64_t total_planned_graphs(const GraphCaptureMemorySpec& spec) noexcept;

inline constexpr std::uint32_t kInlineHostMaxTokens = 64U;

[[nodiscard]] inline bool fuse_inline_ngram_head(bool pipeline, bool coupled, bool owns_lm_head,
                                               const DeviceProperties& device) noexcept {
    return !pipeline && !coupled && owns_lm_head && !device.prefer_eager_light_heads;
}

// All stages use the same capabilities, placement and maximum segment count for bucket
// selection. Local memory plans use the segment count of the executing stage.
struct GraphCapturePolicy {
    bool segmented_offload                = false;
    bool zero_source_vocab_verify         = false;
    bool zero_source_ep_mtp_head          = false;
    bool zero_source_vtp_proposal         = false;
    bool zero_source_ep_proposal          = false;
    bool inline_spec_decision             = false;
    bool proposal_requires_head           = false;
    bool pipeline_unified_decision        = false;
    // A Host table can supply the entire padded Verify batch to a single target graph.
    bool inline_host_verify               = false;
    model::NgramPlacement ngram_placement = model::NgramPlacement::Device;
    bool has_ngram_table                  = false;
    // The stage has one segment if its only table is at the stage entry.
    std::uint32_t ngram_split_segments    = 2U;
};

struct GraphCaptureInputs {
    const model::ModelLoadOptions& config;
    const model::ExecutionTopology& topology;
    std::uint32_t local_layers;
    bool owns_lm_head;
    std::span<const std::uint32_t> decode_buckets;
    const DeviceProperties& device = {};
    bool owns_ngram_table = false; // Local capture only, never used to select buckets.
};

struct GraphCapturePlan {
    struct Batch {
        std::uint32_t bucket;
        std::uint32_t verify_width;
        bool zero_source;
    };

    // A batch can capture both inline and deferred decisions. Charge each key once.
    GraphCaptureMemorySpec memory;
    std::vector<Batch> batches;
};

[[nodiscard]] std::vector<std::uint32_t>
planned_spec_verify_widths(std::uint32_t bucket, std::uint32_t max_draft_tokens,
                           const DeviceProperties& device);
[[nodiscard]] std::uint32_t
select_graph_verify_width(std::uint32_t req_width, std::uint32_t bucket,
                          std::uint32_t max_draft_tokens, const DeviceProperties& device) noexcept;

[[nodiscard]] std::vector<std::uint32_t> make_fine_graph_buckets(std::uint32_t max_batch);
[[nodiscard]] std::vector<std::uint32_t> make_offload_graph_buckets(std::uint32_t max_batch);

// Keep the widest rank-invariant grid that fits the executable budget, retaining both endpoints.
[[nodiscard]] std::vector<std::uint32_t>
select_graph_buckets(const model::ModelLoadOptions& config,
                     const model::ExecutionTopology& topology, std::uint32_t local_layers,
                     const DeviceProperties& device, const GraphCapturePolicy& policy);

[[nodiscard]] GraphCapturePlan plan_batched_graphs(const GraphCaptureInputs& inputs,
                                                   const GraphCapturePolicy& policy);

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
