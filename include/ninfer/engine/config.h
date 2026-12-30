#pragma once

#include "ninfer/context/store.h"
#include "ninfer/core/small_vector.h"
#include "ninfer/obs/types.h"
#include "ninfer/engine/vision_transfer.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/model/topology.h"
#include "ninfer/text/constraint.h"
#include "ninfer/text/grammar.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::engine {

enum class OrderPolicy : std::uint8_t {
    Fcfs,
    SrptAging,
    Auto, // Fcfs on a single stage, pipeline_order on PP.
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

enum class CoupledStepMode : std::uint8_t {
    Homogeneous,
    AdaptiveHybrid,
};

struct SpeculativePolicy {
    bool enabled                   = false;
    std::uint32_t max_draft_tokens = 0;
    double ewma_alpha              = 0.25;
    double min_accept_to_expand    = 0.45;
    double max_accept_to_shrink    = 0.20;
    std::uint32_t probe_interval_steps = 16;
    // Allow another proposal after all token authorities have replied. The
    // previous flight still owns its slot and retirement fences.
    bool overlap_retirement = true;
};

struct SchedulerPolicy {
    OrderPolicy order            = OrderPolicy::Auto;
    BudgetPolicy budget          = BudgetPolicy::Fixed;
    BatchShapePolicy batch_shape = BatchShapePolicy::GraphBucketFirst;
    SpeculativePolicy speculative{};
    std::uint32_t max_prefill_tokens_per_step   = 4096;
    // Minimum adaptive PP Prefill micro-batch quantum (block-aligned; 0 disables down-sizing).
    std::uint32_t min_pp_chunk_tokens           = 512;
    std::uint32_t itl_prefill_chunk_cap               = 1024;
    std::uint32_t domain_hybrid_prefill_cap           = 1024;
    std::uint32_t max_batch_size                      = 64;
    std::uint32_t max_consecutive_prefill_steps       = 4;
    std::uint32_t coupled_prefill_steps_when_decoding = 1;
    std::uint32_t max_prefill_wait_steps              = 1;
    // One Decode step per Prefill quantum, bounded below by max_prefill_wait_steps.
    // A zero quantum keeps the fixed step cadence.
    std::uint32_t prefill_decode_credit_tokens        = 1024;
    std::uint32_t max_prefill_decode_credit_steps     = 4;
    std::uint64_t srpt_aging_ns_per_token             = 500'000ULL;
    CoupledStepMode coupled_step_mode                 = CoupledStepMode::Homogeneous;
    OrderPolicy pipeline_order                       = OrderPolicy::SrptAging;
    // Fixed cost of one pipeline stage per microbatch, in equivalent Prefill tokens.
    std::uint32_t pp_stage_overhead_tokens           = 1024;
};

struct SemanticCacheBoundary {
    std::uint32_t token_offset = 0;
    bool is_system_or_tools_end = false;
};

struct HybridCachePolicyConfig {
    // 0 = auto-derived from physical state_slot_bytes / kv_block_bytes * 0.5 clamped [16, 64].
    std::uint32_t sparse_stride_blocks    = 0;
    // Adaptive rolling Turn-Tail anchor during Decode/Spec (0 = disabled).
    // Captures latest complete block every N blocks when cached state stays below budget ratio,
    // replacing previous temporary rolling slot (<=1 extra slot/active sequence).
    std::uint32_t rolling_tail_blocks     = 4;
    double rolling_state_budget_ratio     = 0.35;
    // Dual-watermark async Host write-back demotion (active only when host_arena_bytes > 0).
    double demote_high_watermark          = 0.78;
    double demote_low_watermark           = 0.65;
    double demote_urgent_drop_watermark   = 0.90;
    std::uint32_t max_inflight_demotions  = 2;
    std::size_t demote_batch_max_bytes    = std::size_t{160} << 20;
    std::size_t demote_kv_batch_blocks    = 32;
    // Cost-aware async Host promote gating (online EWMA H2D speed).
    std::uint32_t min_host_promote_tokens = 256;
    double max_promoting_arena_ratio      = 0.25;
    double promote_benefit_margin         = 0.70;
    double initial_h2d_bytes_per_ms       = 25.0 * 1024.0 * 1024.0;
    double initial_prefill_tokens_per_ms  = 4.0;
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
    std::uint32_t bridge_pool_slots          = 16;
    std::uint64_t pd_export_lease_ttl_ms     = 30000;
    bool enable_decode_overlap               = true;
    bool enable_step_timing                  = false;
    // 0 = smart HybridCachePolicyConfig (recommended); >0 overrides sparse stride explicitly.
    std::uint32_t checkpoint_interval_blocks = 0;
    HybridCachePolicyConfig cache_policy{};
    // Direct admission backpressure bounds (0 = disabled / unlimited).
    std::size_t max_pending_requests      = 0;
    std::size_t max_pending_prompt_tokens = 0;
    std::uint64_t pending_queue_timeout_ns = 0;
    VisionTransfer* vision_transfer = nullptr; // Borrowed from the distributed driver
    model::VisionMaterializer* vision_materializer = nullptr; // Borrowed from the model instance
};

struct RequestSpec {
    model::RequestId request_id = 0;
    std::uint64_t namespace_id  = 0;
    std::vector<TokenId> prompt_tokens{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::vector<SemanticCacheBoundary> semantic_boundaries{};
    std::optional<std::uint32_t> rewrite_recovery_frontier{};
    std::vector<model::MultimodalSliceRef> multimodal_slices{};
    model::MRopeDelta mrope{};
    std::shared_ptr<void> multimodal_host_guard{};
    std::shared_ptr<const model::VisionRegistration> vision_registration;
    std::uint32_t max_output_tokens = 128;
    model::SamplingConfig sampling{};
    std::uint64_t lora_id = 0;
    std::optional<text::OutputConstraint> constraint{};
    std::string reasoning_close{};
    std::string continuation{};
    // Optional pre-compiled GrammarSession from frontend_pool (zero duplicate compilation).
    std::unique_ptr<text::GrammarSession> grammar_session{};
    std::optional<std::uint32_t> target_replica_id{};
    std::uint64_t arrival_ns = 0;
    bool require_exact_swa              = false;
    bool imported_from_pd               = false;
    std::vector<context::NodeId> pd_imported_nodes{};
    // Verified KV token frontier covered by completed destination PD import (0 = recompute all).
    std::uint32_t pd_imported_tokens    = 0;
    // First token sampled by Prefill (kept outside prompt_len so D computes its KV at prompt_len
    // and preserves exact prompt/completion usage, EOS, and max_tokens=1 semantics).
    std::optional<TokenId> pd_first_token{};
    // Absolute local steady-clock deadline, stamped on receipt before asynchronous setup.
    std::optional<std::uint64_t> pd_lease_deadline_ns = std::nullopt;
    std::optional<std::uint32_t> thinking_budget{};
    std::vector<TokenId> reasoning_close_tokens{};
    // Capture per-decode-step post-norm BF16 hidden states (used by native TTS conditioning).
    bool capture_hidden_states = false;
};

enum class RequestPhase : std::uint8_t {
    Queued,
    Promoting,
    PreparingVision,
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

struct BridgeSlot {
    std::uint32_t slot_id      = context::kInvalidIndex;
    std::uint64_t generation   = 0;
    std::uint64_t arena_offset = context::kInvalidByteOffset;

    [[nodiscard]] bool valid() const noexcept { return slot_id != context::kInvalidIndex; }
};

struct ExportedPrefillContext {
    BridgeSlot bridge{};
    std::uint64_t export_lease_id    = 0;
    std::vector<std::uint64_t> cp_lease_ids{};
    std::uint32_t replica_idx        = 0;
    std::uint64_t ttl_ms             = 30000;
    model::PdContextManifest manifest{};
    model::MRopeDelta mrope{};
    std::vector<TokenId> expanded_prompt_tokens{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::vector<SemanticCacheBoundary> semantic_boundaries{};
    std::optional<std::uint32_t> rewrite_recovery_frontier{};
    std::optional<TokenId> first_token{};
    std::optional<model::TokenLogprob> first_token_logprob{};
};

struct RequestExecutionMetrics {
    std::uint32_t replica_id              = 0;
    std::uint32_t computed_prefill_tokens = 0;
    std::uint32_t decode_rounds           = 0;
    std::uint32_t speculative_rounds      = 0;
    std::uint32_t drafted_tokens          = 0;
    std::uint32_t accepted_tokens         = 0;
    std::uint32_t fallback_steps          = 0;
    std::uint32_t preemptions             = 0;
    std::uint32_t host_restores           = 0;
    std::uint64_t arrival_ns              = 0;
    std::uint64_t first_scheduled_ns      = 0;
    std::uint64_t prefill_done_ns         = 0;
    std::uint64_t first_token_ns          = 0;
    std::uint64_t finished_ns             = 0;
};

struct RequestDeltaEvent {
    model::RequestId request_id        = 0;
    SmallVector<TokenId, 8> new_tokens{};
    std::vector<model::TokenLogprob> token_logprobs{};
    // Optional post-final_norm BF16 hidden state for the decode step's input token.
    std::vector<std::uint16_t> input_hidden_bf16{};
    std::uint32_t cached_prompt_tokens = 0;
    bool finished                      = false;
    FinishReason finish_reason         = FinishReason::None;
    std::string error{};
    std::optional<ExportedPrefillContext> exported_prefill{};
    // Populated exclusively when finished == true.
    std::optional<RequestExecutionMetrics> metrics{};
    // Emitted once when a queued request is admitted into active prefill.
    bool admitted = false;
    // Authoritative expanded prompt token count when known.
    std::uint32_t prompt_tokens = 0;
    std::optional<RequestErrorKind> error_kind{};
};

struct RequestStatusView {
    model::RequestId request_id        = 0;
    std::uint32_t replica_id           = 0;
    RequestPhase phase                 = RequestPhase::Queued;
    FinishReason finish_reason         = FinishReason::None;
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t cached_prompt_tokens = 0;
    std::uint32_t computed_tokens      = 0;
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
    std::size_t total_host_usable_bytes       = 0;
    std::size_t total_host_avail_bytes        = 0;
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
    std::uint64_t decode_steps                = 0;
    std::uint64_t decode_row_rounds           = 0;
    std::uint64_t spec_fallback_steps         = 0;
    std::uint64_t spec_row_rounds             = 0;
    std::array<std::uint64_t, obs::kMaxSpecPositions> spec_attempted_per_pos{};
    std::array<std::uint64_t, obs::kMaxSpecPositions> spec_accepted_per_pos{};
    std::uint64_t weight_epoch                  = 0;
    std::uint64_t checkpoints_published         = 0;
    std::uint64_t overlap_checkpoints_captured  = 0;
    std::uint64_t spec_checkpoints_captured     = 0;
    std::uint64_t rolling_tail_captures         = 0;
    std::uint64_t host_demotions_started        = 0;
    std::uint64_t host_demotions_completed      = 0;
    std::uint64_t host_promotions_started       = 0;
    std::uint64_t host_promotions_completed     = 0;
    std::uint64_t host_promotions_coalesced     = 0;
    std::uint64_t host_promotions_skipped_cost  = 0;
    std::uint64_t queued_requests               = 0;
    std::uint64_t queued_prefill_tokens         = 0;
    std::uint64_t active_requests               = 0;
    std::uint64_t prefilling_requests           = 0;
    std::uint64_t decoding_requests             = 0;
    std::uint64_t promoting_requests            = 0;
    bool healthy                                = true;
};

class StepObserver {
public:
    virtual ~StepObserver() = default;

    virtual void on_step_submitted(const model::CollectiveEnvelope& envelope) { (void)envelope; }

    virtual void on_step_completed(const model::StepOutcome& outcome) { (void)outcome; }

    virtual void on_step_committed(const obs::StepCommitRecord& record) { (void)record; }

    virtual void on_engine_idle() noexcept {}

    // Runs on the commit thread, so observers can reset their timing window safely.
    virtual void on_step_timing_changed(bool enabled) { (void)enabled; }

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
