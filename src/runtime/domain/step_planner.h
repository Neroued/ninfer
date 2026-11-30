#pragma once

#include "runtime/domain/step_contract.h"

#include <cstdint>
#include <optional>
#include <span>

namespace ninfer::runtime::domain {

struct DomainPlannerConfig {
    std::uint32_t replica_count = 1;
    std::uint32_t pp_size       = 1;
    bool coupled_ep             = false;
    bool coupled_mtp_ep         = false;
    bool coupled_vocab          = false;

    // Maximum allowed `max_active_rows / min_active_rows` skew before switching a coupled Decode
    // Graph step to Eager+MTP so all active replicas still progress together without ping-pong.
    // <= 0.0 or +inf disables skew-induced Eager fallback (Graph-first mode).
    double graph_pad_skew_threshold = 4.0;

    // Bounded Prefill chunk budget when a Prefill replica meets Decode replicas at the
    // variable-length DistributedMoeBackend (prevents blind max(extents) Decode latency spikes).
    std::uint32_t cross_replica_prefill_budget = 512;

    // Bidirectional fairness guarantees:
    //  - After `max_consecutive_prefill_steps` steps containing Prefill while Decode is runnable,
    //    force at least 1 pure Decode step -> guarantees Decode starvation == 0.
    //  - After `max_prefill_wait_steps` consecutive pure Decode steps while Prefill is waiting,
    //    admit Prefill (hybrid or alternating) -> guarantees bounded Prefill wait.
    std::uint32_t max_consecutive_prefill_steps = 1;
    std::uint32_t max_prefill_wait_steps        = 4;

    // Enables cross-replica hybrid steps (each replica still runs strictly native Prefill OR
    // native Decode locally; never merges Prefill+Decode inside a single replica).
    // Set false in Graph-first mode to guarantee 100% CUDA Graph Decode coverage.
    bool allow_cross_replica_hybrid_moe = true;

    // Enables Single-Graph Double-Slot Depth=1 Decode async lookahead eligibility marking.
    bool enable_decode_lookahead = false;
};

struct DomainPlannerStats {
    std::uint64_t total_steps              = 0;
    std::uint64_t pure_decode_steps        = 0;
    std::uint64_t pure_prefill_steps       = 0;
    std::uint64_t hybrid_steps             = 0;
    std::uint64_t control_steps            = 0;
    std::uint64_t graph_decode_steps       = 0;
    std::uint64_t eager_decode_steps       = 0;
    // Count of replica-steps where a replica with local runnable work was forced into ZeroSource
    // (must remain near 0% for heterogeneous workloads -> ping-pong elimination metric).
    std::uint64_t forced_zero_source_with_work = 0;
    std::uint64_t total_active_replica_slots   = 0;
    std::uint32_t max_consecutive_decode_starvation = 0;
    std::uint32_t max_consecutive_prefill_wait      = 0;
};

// First-class domain step coordinator implementing `collect_offers -> plan_step -> materialize`.
// Platform-independent and model-agnostic; completely replaces the abandoned CollectiveExecutor.
class DomainStepPlanner {
public:
    explicit DomainStepPlanner(DomainPlannerConfig config = {});

    [[nodiscard]] const DomainPlannerConfig& config() const noexcept { return config_; }
    [[nodiscard]] const DomainPlannerStats& stats() const noexcept { return stats_; }

    // Deterministically plans the next execution step for all replicas in this domain without
    // modifying any ReplicaStateOwner. Returns nullopt when no step can start right now.
    [[nodiscard]] std::optional<DomainStepPlan>
    plan_step(std::span<const ReplicaStepOffer> offers);

    // Helper exposed for unit tests and stage planning: splits a single replica's Decode or
    // Prefill offer into `>= PP` sequence-disjoint (or aligned micro-chunk) micro-batches.
    [[nodiscard]] static std::vector<MicroBatchSlice>
    split_decode_micro_batches(const DecodeOffer& offer, std::uint32_t target_flights);

    [[nodiscard]] static std::vector<MicroBatchSlice>
    split_prefill_micro_batches(const PrefillOffer& offer, std::uint32_t target_flights,
                                std::uint32_t token_budget_cap);

private:
    [[nodiscard]] std::optional<DomainStepPlan>
    plan_decoupled(const ReplicaStepOffer& offer);

    [[nodiscard]] std::optional<DomainStepPlan>
    plan_coupled(std::span<const ReplicaStepOffer> offers);

    void update_fairness_and_stats(const DomainStepPlan& plan,
                                   std::span<const ReplicaStepOffer> offers);

    DomainPlannerConfig config_;
    DomainPlannerStats stats_;
    std::uint64_t next_step_id_                    = 1;
    std::uint32_t consecutive_exclusive_prefills_  = 0;
    std::uint32_t consecutive_decode_steps_        = 0;
    std::uint32_t current_decode_starvation_       = 0;
    std::uint32_t current_prefill_wait_            = 0;
};

} // namespace ninfer::runtime::domain
