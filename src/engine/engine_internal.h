#pragma once

#include "flat_map.h"
#include "ninfer/core/log.h"
#include "ninfer/engine/engine.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::engine {

// Public leases cross replicas, export APIs and runtime lifetimes in this process.
inline std::uint64_t allocate_external_lease_id() noexcept {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

inline constexpr std::size_t kMaxCompletedHistory = 4096;

[[nodiscard]] inline std::uint32_t ceil_blocks(std::uint32_t tokens,
                                               std::uint32_t block_tokens) noexcept {
    if (block_tokens == 0 || tokens == 0) return 0;
    return (tokens + block_tokens - 1U) / block_tokens;
}

[[nodiscard]] inline std::uint32_t align_vision_tokens(std::uint32_t tokens,
                                                       std::uint32_t block_tokens) noexcept {
    if (tokens == 0) return 0;
    const std::uint32_t bt = std::max<std::uint32_t>(1U, block_tokens);
    return ((tokens + bt - 1U) / bt) * bt;
}

[[nodiscard]] inline Hash128 slice_vision_key(const model::MultimodalSliceRef& sl) noexcept {
    if (sl.cache_key.lo != 0 || sl.cache_key.hi != 0) return sl.cache_key;
    return Hash128{sl.media_handle, static_cast<std::uint64_t>(sl.temporal_index)};
}

[[nodiscard]] inline bool is_eos_token(TokenId tok, const model::ModelSpec& spec,
                                       const model::SamplingConfig& sampling,
                                       std::uint32_t generated_before = UINT32_MAX) noexcept {
    if (sampling.ignore_eos) return false;
    if (generated_before < sampling.min_tokens) return false;
    if (std::ranges::find(spec.eos_token_ids, tok) != spec.eos_token_ids.end()) return true;
    return std::ranges::find(sampling.stop_token_ids, tok) != sampling.stop_token_ids.end();
}

inline void append_step_patch(context::ContextStepPatch& dst,
                              const context::ContextStepPatch& src) {
    dst.device_page_writes.insert(dst.device_page_writes.end(), src.device_page_writes.begin(),
                                  src.device_page_writes.end());
    dst.host_page_writes.insert(dst.host_page_writes.end(), src.host_page_writes.begin(),
                                src.host_page_writes.end());
    dst.state_bindings.insert(dst.state_bindings.end(), src.state_bindings.begin(),
                              src.state_bindings.end());
    dst.record_ops.insert(dst.record_ops.end(), src.record_ops.begin(), src.record_ops.end());
}

void recompute_collective_geometry(model::CollectiveEnvelope& env, bool coupled_domain) noexcept;

struct PlannedCapture {
    std::uint32_t block_index    = 0;
    context::CheckpointTier tier = context::CheckpointTier::SparseStride;
};

struct PendingOverlapFreeze {
    model::StepId freeze_step_id = 0; // step k+1 id that froze step k's source slot
    std::uint32_t target_block   = 0;
    context::CheckpointTier tier = context::CheckpointTier::TurnAnchor;
    bool is_rolling              = false;
};

struct PendingSpecCapture {
    model::StepId step_id        = 0;
    std::uint32_t target_block   = 0;
    std::uint32_t cap_tokens     = 0;
    context::CheckpointTier tier = context::CheckpointTier::TurnAnchor;
    bool is_rolling              = false;
};

struct ActiveHostTransfer {
    std::uint64_t transfer_id    = 0;
    bool is_promote              = false;
    std::uint32_t replica_idx    = 0;
    std::vector<ShardMigration> migration_ids{};
    std::size_t total_bytes      = 0;
    bool drop_device_on_complete = false;
};

struct EngineCore::Impl {
    struct RequestRecord {
        model::RequestId id                 = 0;
        std::uint32_t replica_id            = 0;
        std::uint32_t local_replica_idx     = 0;
        context::SequenceId seq_id          = context::kInvalidId;
        SmallVector<context::SequenceId, 4> cp_seq_ids{};
        SmallVector<std::uint32_t, 4> growth_base{};
        std::uint64_t namespace_id          = 0;
        std::uint64_t arrival_ns            = 0;
        std::vector<TokenId> tokens;
        std::uint32_t prompt_len            = 0;
        std::uint32_t cached_prompt_tokens  = 0;
        std::vector<context::MultimodalTag> mm_tags;
        std::vector<model::MultimodalSliceRef> multimodal_slices;
        std::vector<SemanticCacheBoundary> semantic_boundaries;
        std::optional<std::uint32_t> rewrite_recovery_frontier;
        FlatMap<std::size_t, Hash128> pinned_vision_slices;
        model::MRopeDelta mrope{};
        std::shared_ptr<void> multimodal_host_guard{};
        std::shared_ptr<void> vision_replay_guard{};
        bool penalties_reset_pending        = true;
        std::uint32_t max_output_tokens     = 0;
        model::SamplingConfig sampling{};
        std::uint64_t lora_id               = 0;
        std::uint32_t kv_computed_tokens    = 0;
        // Launch frontier (always >= kv_computed_tokens; advances ahead on PP > 1 multi-chunk prefill).
        std::uint32_t kv_scheduled_tokens   = 0;
        std::uint32_t replay_tokens_pending = 0;
        std::uint32_t published_blocks      = 0;
        context::PrefixKey last_prefix_key{};
        // Immutable prompt hashes survive admission retries and asynchronous promotion.
        std::vector<context::PrefixKey> prefix_keys;
        std::uint64_t prefix_namespace = 0;
        std::optional<std::uint64_t> blocked_admission_epoch;
        context::TableRow table_row         = context::kInvalidIndex;
        std::uint32_t preemption_count        = 0;
        std::uint32_t computed_prefill_tokens = 0;
        std::uint32_t decode_rounds           = 0;
        std::uint32_t speculative_rounds      = 0;
        std::uint32_t drafted_tokens          = 0;
        std::uint32_t accepted_tokens         = 0;
        std::uint32_t fallback_steps          = 0;
        std::uint32_t host_restores           = 0;
        std::uint64_t first_scheduled_ns      = 0;
        std::uint64_t prefill_done_ns         = 0;
        std::uint64_t first_token_ns          = 0;
        bool high_priority_recovery           = false;
        bool admitted = false;
        bool cancel_requested               = false;
        bool imported_from_pd               = false;
        std::uint32_t pd_imported_tokens    = 0;
        std::optional<TokenId> pd_first_token{};
        std::optional<model::TokenLogprob> pd_first_token_logprob{};
        RequestPhase phase                  = RequestPhase::Queued;
        FinishReason finish_reason          = FinishReason::None;
        std::string error;
        std::unique_ptr<text::GrammarSession> grammar;
        AdaptiveSpecState spec_state{};
        std::uint32_t in_flight_count       = 0;
        model::StepId deferred_release_fence = 0;
        const char* pending_grammar_error = nullptr;

        // try_accept rolls back tentative matcher and state on every failure.
        [[nodiscard]] const char* try_grammar_token(TokenId token) noexcept {
            if (!grammar) return nullptr;
            switch (grammar->try_accept(token)) {
            case text::GrammarAcceptStatus::Ok: return nullptr;
            case text::GrammarAcceptStatus::Terminated:
                return "Grammar matcher already terminated";
            case text::GrammarAcceptStatus::StateViolation:
                return "Selected token violates grammar state";
            case text::GrammarAcceptStatus::GrammarViolation:
                return "Selected token violates grammar";
            }
            return "Grammar acceptance failed";
        }

        // Hybrid cache capture plan & in-flight capture bookkeeping:
        std::vector<PlannedCapture> capture_plan{};
        std::size_t next_capture_idx        = 0;
        std::uint32_t last_ckpt_blocks      = 0; // Block count (1-based) of most recent checkpoint
        std::optional<std::uint32_t> rolling_tail_block;
        SmallVector<PendingOverlapFreeze, 4> pending_state_freezes{};
        std::optional<PendingSpecCapture> pending_spec_capture{};

        // Async Host Promoting wait set (non-empty only while phase == RequestPhase::Promoting).
        FlatSet<ShardMigration> waiting_migrations{};

        [[nodiscard]] context::SequenceId sequence(std::size_t cp) const noexcept {
            return cp ? cp_seq_ids[cp - 1] : seq_id;
        }

        [[nodiscard]] std::uint32_t total_tokens() const noexcept {
            return static_cast<std::uint32_t>(tokens.size());
        }

        // A partial import replays the missing prompt suffix. The P token remains
        // the input of the first decode and must not be prefetched or sampled twice.
        [[nodiscard]] std::uint32_t prefill_end() const noexcept {
            return imported_from_pd ? prompt_len : total_tokens();
        }

        [[nodiscard]] std::uint32_t generated_count() const noexcept {
            return tokens.size() > prompt_len
                       ? static_cast<std::uint32_t>(tokens.size() - prompt_len)
                       : 0U;
        }
    };

    struct ReplicaState {
        struct ActiveVisionPin {
            std::uint32_t refcount       = 0;
            std::uint32_t aligned_tokens = 0;
        };
        ReplicaState()                                   = default;
        ReplicaState(const ReplicaState&)                = delete;
        ReplicaState& operator=(const ReplicaState&)     = delete;
        ReplicaState(ReplicaState&&) noexcept            = default;
        ReplicaState& operator=(ReplicaState&&) noexcept = default;

        std::uint32_t replica_id = 0;
        std::vector<std::unique_ptr<context::ContextStore>> cp_stores;
        context::ContextStore* store = nullptr; // Non-owning shortcut to cp_stores[0]
        context::CompletedEpochs completed_epochs{};
        context::ContextStepPatch pending_patch;
        std::vector<context::ContextStepPatch> cp_pending_patches;
        std::deque<model::RequestId> recovery_queue;
        std::deque<model::RequestId> pending_queue;
        std::vector<model::RequestId> promoting_ids;
        std::vector<model::RequestId> active_ids;
        FlatMap<Hash128, ActiveVisionPin> active_vision_pins;
        std::uint32_t active_vision_tokens = 0;
        std::vector<Hash128> pending_vision_releases;
        bool prefill_frozen                = false;

        // Per-replica Host Tier async state:
        // Migration IDs are local to this replica's store.
        FlatMap<ShardMigration, std::vector<model::RequestId>> migration_waiters;
        bool demote_active                   = false;
        std::uint32_t inflight_demotions     = 0;
        std::uint32_t inflight_promotions    = 0;
        std::size_t promoting_reserved_bytes = 0;
        std::uint32_t active_rolling_slots   = 0;

        context::ContextStepPatch& patch(std::size_t cp) {
            return cp ? cp_pending_patches[cp] : pending_patch;
        }

        [[nodiscard]] std::uint64_t allocation_epoch() const noexcept {
            std::uint64_t epoch = 0;
            for (const auto& shard : cp_stores) epoch += shard->allocation_epoch();
            return epoch;
        }
    };

    EngineConfig config;
    model::ExecutionBackend& backend;
    text::GrammarCompiler* grammar_compiler = nullptr;
    StepObserver* observer                  = nullptr;
    TaskPool* grammar_pool                  = nullptr;

    StepScheduler scheduler;
    DomainPlanner domain_planner;
    FlightWindow flight_window;
    StallWatchdog watchdog;
    bool backend_fatal = false;
    std::string fatal_error_msg;

    ServingRole role = ServingRole::Unified;
    std::optional<ServingRole> pending_role;
    bool paused                       = false;
    bool drain_for_import             = false;
    bool coupled_domain               = false;
    std::uint32_t pp_size             = 1;
    std::uint32_t block_tokens        = 64;
    std::uint32_t effective_max_batch = 64;
    bool has_durable_fixed_state      = false;
    bool use_speculative              = false;

    std::vector<ReplicaState> replicas;
    FlatMap<std::uint32_t, std::uint32_t> replica_id_to_local;
    FlatMap<model::RequestId, RequestRecord> requests;
    std::deque<model::RequestId> completed_order;
    FlatMap<model::RequestId, RequestStatusView> completed_history;
    FlatMap<model::RequestId, const model::SequenceStepOutput*> scratch_out_map;
    std::deque<model::DecisionNeeded> pending_head_decisions;
    std::vector<RequestDeltaEvent> events;

    std::uint64_t next_request_id    = 1;
    model::StepId next_step_id       = 1;
    model::StepId last_submitted_step = 0;
    std::uint32_t rr_replica_cursor  = 0;
    std::uint64_t eplb_epoch         = 0;
    std::uint64_t weight_epoch       = 0;
    context::CompletedEpochs completed_epochs{};
    EngineStats stats{};

    // Host Tier async transfer queue + online EWMA bandwidth estimator.
    std::uint64_t next_host_transfer_id = 1;
    std::vector<PendingHostTransfer> outgoing_host_transfers;
    FlatMap<std::uint64_t, ActiveHostTransfer> active_host_transfers;
    double ewma_h2d_bytes_per_ms      = 25.0 * 1024.0 * 1024.0;
    double ewma_prefill_tokens_per_ms = 4.0;

    Impl(EngineConfig cfg, model::ExecutionBackend& be, text::GrammarCompiler* gc,
         StepObserver* obs, TaskPool* gpool);

    // Core helpers (engine_core.cpp):
    static std::uint32_t resolve_pp_size(const EngineConfig& cfg) noexcept {
        return std::max(1U, cfg.topology.config.pp_size);
    }
    static void advance_all_cp_epochs(ReplicaState& rep) noexcept;
    [[nodiscard]] std::uint32_t choose_replica(const RequestSpec& spec) const;
    void remove_active_id(ReplicaState& rep, model::RequestId id) noexcept;
    void remove_promoting_id(ReplicaState& rep, model::RequestId id) noexcept;
    [[nodiscard]] context::RetirementFence
    current_compute_fence(model::StepId step_id) const noexcept;
    [[nodiscard]] model::StepId safe_fence_for_replica(std::uint32_t replica_id) const noexcept;
    [[nodiscard]] RequestStatusView make_status_view(const RequestRecord& r) const noexcept;
    void record_completed_status(const RequestRecord& r);
    void finalize_deferred_sequence_release(ReplicaState& rep, RequestRecord& req);
    void enter_fatal_state(std::string reason);
    [[nodiscard]] std::optional<ExportedPrefillContext> export_prefill_sequence(ReplicaState& rep, RequestRecord& req);
    std::uint64_t cycle_time_ns              = 0;
    std::uint64_t last_observed_preemptions = 0;
    std::size_t pending_count = 0;
    std::size_t pending_prompt_tokens = 0;

    void leave_pending(RequestRecord& req) {
        --pending_count;
        pending_prompt_tokens -= req.prompt_len;
    }
    void expire_pending();
    void finish_request_by_id(model::RequestId req_id, FinishReason reason,
                              model::StepId fence_step, std::string error_msg = {},
                              std::optional<RequestErrorKind> error_kind = {});
    [[nodiscard]] static bool patch_has_gpu_ops(const context::ContextStepPatch& p) noexcept;
    [[nodiscard]] static bool patch_has_relocation_ops(const context::ContextStepPatch& p) noexcept;
    [[nodiscard]] static bool
    envelope_has_maintenance_ops(const model::CollectiveEnvelope& env) noexcept;
    void dispatch_decision_batch(const model::DecisionNeeded& needed);
    bool flush_pending_head_decisions();
    bool poll_and_process_outcomes(std::uint64_t now_ns);
    void handle_discarded_flight(const InFlightStep& flight);
    void handle_committed_flight(const InFlightStep& flight, std::uint64_t now_ns);
    void maybe_complete_role_switch();
    bool prepare_and_launch_envelope(model::CollectiveEnvelope env, bool is_overlap_second,
                                     std::uint64_t now_ns);
    [[nodiscard]] std::uint32_t
    count_envelope_pending_decisions(const model::CollectiveEnvelope& env) const noexcept;
    [[nodiscard]] bool
    envelope_will_pause_for_decision(const model::CollectiveEnvelope& env) const noexcept;
    [[nodiscard]] std::uint32_t
    limit_vision_window(const RequestRecord& req, std::uint32_t begin, std::uint32_t end,
                        const FlatMap<Hash128, ReplicaState::ActiveVisionPin>& pins,
                        FlatSet<Hash128>& reserved, std::uint32_t& available) const;
    void populate_ple_lookahead(const ReplicaState& rep, const RequestRecord& req,
                                model::SequenceStepWork& work) const;
    void fit_vision_window(const ReplicaState& rep, ReplicaOffer& offer) const;
    bool launch_maintenance(std::uint64_t now_ns);
    bool try_submit_next_step(std::uint64_t now_ns, bool* out_pure_prefill = nullptr);

    // Admission, vision pins, preemption & promoting (engine_admission.cpp):
    void release_req_vision_slice(ReplicaState& rep, RequestRecord& req, std::size_t slice_idx,
                                  bool emit_release);
    void release_all_req_vision_pins(ReplicaState& rep, RequestRecord& req,
                                     bool emit_release = true);
    void release_consumed_req_vision_pins(ReplicaState& rep, RequestRecord& req,
                                          std::uint32_t through);
    void rollback_growth(ReplicaState& rep, RequestRecord& req, model::StepCommand* cmd = nullptr);
    enum class TailAllocation { Ready, Deferred, Exhausted };
    TailAllocation ensure_tail_blocks(ReplicaState& rep, RequestRecord& req,
                                      std::uint32_t target_blocks, bool optimistic,
                                      context::ContextStepPatch* dst_patch           = nullptr,
                                      std::vector<context::ContextStepPatch>* dst_cp = nullptr);
    std::optional<model::RequestId>
    try_preempt_victim(ReplicaState& rep, model::RequestId protected_id,
                       const FlatSet<model::RequestId>* protected_batch = nullptr,
                       model::StepId min_fence_step                     = 0);
    void detach_for_recovery(ReplicaState& rep, RequestRecord& req, model::StepId fence);
    void release_sequences(ReplicaState& rep, RequestRecord& req, context::RetirementFence fence);
    using ShardMatches = SmallVector<context::PrefixMatch, 1>;
    [[nodiscard]] ShardMatches match_shards(const ReplicaState& rep,
                                            std::span<const context::PrefixKey> keys,
                                            bool allow_host) const;
    bool start_async_promote_for_request(ReplicaState& rep, RequestRecord& req,
                                         const ShardMatches& matches);
    bool finish_if_import_terminated(RequestRecord& req);
    bool admit_one_from_queue(ReplicaState& rep, std::deque<model::RequestId>& q);
    void admit_requests();

    // Hybrid cache policy, 4-path exact capture & Host Tier controller (engine_cache_policy.cpp):
    [[nodiscard]] std::uint32_t effective_sparse_stride_blocks(const ReplicaState& rep) const noexcept;
    void build_capture_plan(const ReplicaState& rep, RequestRecord& req,
                            const context::PrefixMatch& match) const;
    [[nodiscard]] std::uint32_t
    next_prefill_capture_token(const RequestRecord& req, std::uint32_t from_tokens) const noexcept;
    [[nodiscard]] std::optional<context::CheckpointTier>
    planned_capture_tier_at_token(const RequestRecord& req,
                                  std::uint32_t token_boundary) const noexcept;
    [[nodiscard]] std::optional<std::pair<context::CheckpointTier, bool>>
    should_capture_decode_block(const ReplicaState& rep, const RequestRecord& req,
                                std::uint32_t block_index) const noexcept;
    void record_checkpoint_published(ReplicaState& rep, RequestRecord& req,
                                     std::uint32_t block_index,
                                     bool is_rolling, context::RetirementFence fence);
    void publish_completed_blocks(ReplicaState& rep, RequestRecord& req,
                                  model::StepId committed_step_id);
    void capture_eos_checkpoint_if_aligned(ReplicaState& rep, RequestRecord& req,
                                           context::RetirementFence fence);
    void clear_rolling_tail_on_release(ReplicaState& rep, RequestRecord& req,
                                       bool preserve_as_durable, context::RetirementFence fence);
    [[nodiscard]] bool should_use_host_match(const ReplicaState& rep,
                                             const context::PrefixMatch& match) const noexcept;
    void maybe_schedule_host_demotions();
    void handle_host_transfer_completed(std::uint64_t transfer_id, bool ok,
                                        std::uint64_t elapsed_ns);
};

} // namespace ninfer::engine
