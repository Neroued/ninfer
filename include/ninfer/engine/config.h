#pragma once

#include "ninfer/context/store.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/topology.h"
#include "ninfer/text/constraint.h"
#include "ninfer/text/grammar.h"
#include "ninfer/core/small_vector.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::engine {

enum class OrderPolicy : std::uint8_t {
    Fcfs,
    SrptAging,
};

enum class BudgetPolicy : std::uint8_t {
    Fixed,
    WaveAdaptive,
    ItlSloGuard,
};

enum class BatchShapePolicy : std::uint8_t {
    GraphBucketFirst,
    MixedPacked,
};

struct SpeculativePolicy {
    bool enabled                   = false;
    std::uint32_t max_draft_tokens = 0;
    double ewma_alpha              = 0.25;
    double min_accept_to_expand    = 0.45;
    double max_accept_to_shrink    = 0.20;
};

struct SchedulerPolicy {
    OrderPolicy order            = OrderPolicy::Fcfs;
    BudgetPolicy budget          = BudgetPolicy::Fixed;
    BatchShapePolicy batch_shape = BatchShapePolicy::GraphBucketFirst;
    SpeculativePolicy speculative{};
    std::uint32_t max_prefill_tokens_per_step   = 4096;
    std::uint32_t itl_prefill_chunk_cap         = 512;
    std::uint32_t domain_hybrid_prefill_cap     = 1024;
    std::uint32_t max_batch_size                = 64;
    std::uint32_t max_consecutive_prefill_steps = 4;
    std::uint32_t max_prefill_wait_steps        = 8;
    std::uint64_t srpt_aging_ns_per_token       = 500'000ULL;
    bool allow_coupled_hybrid_steps             = true;
};

struct EngineConfig {
    model::ExecutionTopology topology{};
    std::uint32_t domain_id = 0;
    model::ModelSpec model_spec{};
    context::ContextStoreConfig context_config{};
    ServingRole initial_role = ServingRole::Unified;
    SchedulerPolicy scheduler{};
    std::uint64_t stall_timeout_ns           = 30'000'000'000ULL;
    bool enable_prefix_cache                 = true;
    bool enable_decode_overlap               = true;
    std::uint32_t checkpoint_interval_blocks = 1;
};

struct RequestSpec {
    model::RequestId request_id = 0;
    std::uint64_t namespace_id  = 0;
    std::vector<TokenId> prompt_tokens{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::vector<model::MultimodalSliceRef> multimodal_slices{};
    model::MRopeDelta mrope{};
    std::uint32_t max_output_tokens = 128;
    model::SamplingConfig sampling{};
    std::uint64_t lora_id = 0;
    std::optional<OutputConstraint> constraint{};
    std::string reasoning_close{};
    std::string continuation{};
    // Optional pre-compiled GrammarSession from frontend_pool (zero duplicate compilation).
    std::unique_ptr<text::GrammarSession> grammar_session{};
    std::optional<std::uint32_t> target_replica_id{};
    std::uint64_t arrival_ns = 0;
    bool imported_from_pd               = false;
    std::vector<context::NodeId> pd_imported_nodes{};
    // Verified KV token frontier covered by completed destination PD import (0 = recompute all).
    std::uint32_t pd_imported_tokens    = 0;
    // First token sampled by Prefill (kept outside prompt_len so D computes its KV at prompt_len
    // and preserves exact prompt/completion usage, EOS, and max_tokens=1 semantics).
    std::optional<TokenId> pd_first_token{};
};

enum class RequestPhase : std::uint8_t {
    Queued,
    PreemptedRecovery,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
    Failed,
};

enum class FinishReason : std::uint8_t {
    None,
    Eos,
    Length,
    Cancelled,
    PrefillExported,
    Error,
};

struct RequestDeltaEvent {
    model::RequestId request_id = 0;
    SmallVector<TokenId, 8> new_tokens{};
    std::vector<model::TokenLogprob> token_logprobs{};
    bool finished              = false;
    FinishReason finish_reason = FinishReason::None;
    std::string error{};
};

struct RequestStatusView {
    model::RequestId request_id    = 0;
    std::uint32_t replica_id       = 0;
    RequestPhase phase             = RequestPhase::Queued;
    FinishReason finish_reason     = FinishReason::None;
    std::uint32_t prompt_tokens    = 0;
    std::uint32_t computed_tokens  = 0;
    std::uint32_t generated_tokens = 0;
    std::uint32_t preemption_count = 0;
    bool high_priority_recovery    = false;
};

// Bottleneck-replica KV pressure summary (never masks skew via cross-replica averaging).
struct KvPressureSummary {
    double peak_utilization             = 0.0;
    std::uint32_t bottleneck_replica_id = 0;
    std::uint64_t min_avail_tokens      = 0;
    std::size_t total_usable_bytes      = 0;
    std::size_t total_live_bytes        = 0;
    std::size_t total_avail_bytes       = 0;
    std::size_t total_evictable_bytes         = 0;
    std::size_t total_retiring_bytes          = 0;
    std::size_t total_host_direct_avail_bytes = 0;
};

struct EngineStats {
    std::uint64_t steps_submitted             = 0;
    std::uint64_t steps_completed             = 0;
    std::uint64_t optimistic_rollbacks        = 0;
    std::uint64_t speculative_drafts_proposed = 0;
    std::uint64_t speculative_drafts_accepted = 0;
    std::uint64_t preemptions                 = 0;
    std::uint64_t hybrid_domain_steps         = 0;
    std::uint64_t zero_source_commands        = 0;
    std::uint64_t computed_prefill_tokens     = 0;
    std::uint64_t committed_decode_tokens     = 0;
    std::uint64_t reused_prompt_tokens        = 0;
    std::uint64_t decode_rounds               = 0;
    std::uint64_t weight_epoch                = 0;
    bool healthy                              = true;
};

class StepObserver {
public:
    virtual ~StepObserver() = default;

    virtual void on_step_submitted(const model::CollectiveEnvelope& envelope) { (void)envelope; }

    virtual void on_step_completed(const model::StepOutcome& outcome) { (void)outcome; }

    virtual void on_preempt(model::RequestId request_id, std::uint32_t replica_id) {
        (void)request_id;
        (void)replica_id;
    }

    virtual void on_role_switched(ServingRole old_role, ServingRole new_role) {
        (void)old_role;
        (void)new_role;
    }

    virtual void on_stall(model::StepId oldest_step_id, std::uint64_t elapsed_ns) {
        (void)oldest_step_id;
        (void)elapsed_ns;
    }
};

} // namespace ninfer::engine
