#pragma once

#include "ninfer/engine/config.h"
#include "ninfer/model/contract.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::engine {

inline constexpr std::uint32_t kAdaptiveSpecBatchLimit = 4U;

struct AdaptiveSpecState {
    double ewma_accept_rate      = 0.70;
    std::uint32_t current_budget = 0;
    std::uint32_t max_budget     = 0;

    std::uint32_t non_spec_steps = 0;

    void observe_non_spec_step(const SpeculativePolicy& policy) noexcept;
    void reset(std::uint32_t max_draft_tokens) noexcept;
    void observe(std::uint32_t proposed, std::uint32_t accepted,
                 const SpeculativePolicy& policy) noexcept;
};

struct SchedulableSeq {
    model::RequestId request_id     = 0;
    context::SequenceId seq_id      = 0;
    std::uint64_t arrival_ns        = 0;
    std::uint32_t computed_tokens   = 0;
    std::uint32_t total_tokens      = 0;
    std::uint32_t max_output_tokens = 0;
    std::uint32_t generated_tokens  = 0;
    context::TableRow table_row     = context::kInvalidIndex;
    std::uint32_t draft_budget      = 0;
    std::uint32_t max_draft_budget  = 0; // Zero for imports without draft context.
    bool high_priority_recovery     = false;
    bool has_grammar                = false;
    // Explicit decode-readiness separated from physical 0-based KV frontier (computed_tokens).
    bool indivisible_prefill        = false;
    bool is_decode_ready            = false;
    // Non-zero when ExactBoundedReplay must reconstruct state over [computed - replay, computed).
    std::uint32_t replay_tokens     = 0;
    // Next planned Prefill checkpoint token boundary (aligned to k * block_tokens; 0 = none).
    std::uint32_t next_capture_token = 0;
    std::span<const model::MultimodalSliceRef> multimodal_slices{};


    [[nodiscard]] std::uint32_t prefill_chunk(std::uint32_t budget) const noexcept {
        if (indivisible_prefill && budget < remaining_prefill()) return 0;
        const auto begin = computed_tokens - replay_tokens;
        auto end = begin + std::min(budget, remaining_prefill());
        if (!replay_tokens && next_capture_token > begin) end = std::min(end, next_capture_token);
        if (multimodal_slices.empty()) return end - begin;
        return vision_chunk(begin, end, budget);
    }

private:
    [[nodiscard]] std::uint32_t vision_chunk(std::uint32_t begin, std::uint32_t end,
                                              std::uint32_t budget) const noexcept;

public:
    [[nodiscard]] constexpr bool needs_prefill() const noexcept {
        return !is_decode_ready && (computed_tokens < total_tokens || replay_tokens > 0);
    }

    [[nodiscard]] constexpr std::uint32_t remaining_prefill() const noexcept {
        if (replay_tokens > 0) return replay_tokens;
        return total_tokens > computed_tokens ? total_tokens - computed_tokens : 0;
    }
};

struct ReplicaOffer {
    std::uint32_t replica_id        = 0;
    std::uint32_t free_flight_slots = 0;
    bool can_accept_prefill         = true;
    bool can_accept_decode          = true;
    bool speculative_enabled        = false;
    bool decode_overlap_enabled     = true;
    bool has_constrained_decode     = false;
    bool has_waiting_prefill        = false;
    std::uint32_t prefill_budget    = 0;
    std::uint32_t pp_size           = 1;
    std::uint32_t block_tokens      = 64;
    std::uint64_t in_flight_prefill_tokens = 0;
    std::vector<SchedulableSeq> decode_candidates{};
    std::vector<SchedulableSeq> prefill_candidates{};

    [[nodiscard]] bool has_work() const noexcept {
        return (!decode_candidates.empty() && can_accept_decode) ||
               (!prefill_candidates.empty() && can_accept_prefill);
    }
};

class StepScheduler {
public:
    explicit StepScheduler(SchedulerPolicy policy) noexcept : policy_(policy) {}

    [[nodiscard]] const SchedulerPolicy& policy() const noexcept { return policy_; }

    void set_policy(SchedulerPolicy policy) noexcept { policy_ = policy; }

    [[nodiscard]] ReplicaOffer
    build_offer(std::uint32_t replica_id, std::uint32_t free_flight_slots, ServingRole role,
                bool prefill_frozen, bool enable_decode_overlap,
                std::span<const SchedulableSeq> active_seqs, const model::ModelSpec& model_spec,
                std::uint64_t now_ns, std::uint32_t pp_size = 1,
                std::uint32_t block_tokens = 64,
                std::uint64_t in_flight_prefill_tokens = 0,
                bool pp_steady_saturated = false) const;

    [[nodiscard]] static std::uint32_t
    select_graph_bucket(std::uint32_t rows, std::span<const std::uint32_t> buckets) noexcept;

private:
    SchedulerPolicy policy_;
};

class DomainPlanner {
public:
    DomainPlanner() = default;

    [[nodiscard]] std::optional<model::CollectiveEnvelope>
    plan_step(model::StepId step_id, std::uint32_t flight_slot,
              std::span<const ReplicaOffer> offers, const model::ModelSpec& model_spec,
              const SchedulerPolicy& policy, std::uint64_t weight_epoch, bool coupled_domain);

    [[nodiscard]] std::uint32_t consecutive_prefill_steps() const noexcept {
        return consecutive_prefill_steps_;
    }

    [[nodiscard]] std::uint32_t prefill_wait_steps() const noexcept { return prefill_wait_steps_; }

    [[nodiscard]] std::uint32_t
    effective_prefill_wait_steps(const SchedulerPolicy& policy) const noexcept;

private:
    std::uint32_t consecutive_prefill_steps_ = 0;
    std::uint32_t prefill_wait_steps_        = 0;
    std::uint32_t required_decode_steps_     = 0;
    std::vector<std::uint32_t> replica_prefill_wait_steps_{};
    std::vector<std::uint32_t> replica_required_decode_steps_{};
};

} // namespace ninfer::engine
