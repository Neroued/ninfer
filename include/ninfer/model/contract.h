#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/types.h"
#include "ninfer/obs/types.h"
#include "ninfer/eplb/types.h"
#include "ninfer/model/pd_transfer.h"
#include "ninfer/model/remap.h"
#include "ninfer/core/small_vector.h"
#include "ninfer/hash.h"
#include "ninfer/sampling_defaults.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::model {

using RequestId = std::uint64_t;
using StepId    = std::uint64_t;

enum class StepMode : std::uint8_t {
    Idle,
    Prefill,
    Decode,
    SpeculativeVerify,
    ZeroSource,
};

enum class SequenceWorkKind : std::uint8_t {
    Prefill,
    Decode,
    SpecVerify,
};

enum class VocabMode : std::uint8_t {
    GreedyTop1,
    StochasticTopK,
    FullLogits,
};

struct SamplingConfig {
    float temperature               = 0.0f;
    std::int32_t top_k              = 0;
    float top_p                     = 1.0f;
    float min_p                     = 0.0f;
    float presence_penalty          = 0.0f;
    float frequency_penalty         = 0.0f;
    float repetition_penalty        = 1.0f;
    std::uint64_t seed              = 0;
    std::uint32_t sampling_position = 0;
    std::vector<TokenId> stop_token_ids{};
    bool ignore_eos                 = false;
    std::uint32_t min_tokens        = 0;
    bool return_logprobs            = false;
    std::uint32_t top_logprobs      = 0;
};

struct MultimodalSliceRef {
    std::uint64_t media_handle    = 0;
    Hash128 cache_key{};               // Content+modality+options+temporal key for Stage-0 VisionOutputPool
    std::uint32_t temporal_index  = 0; // Frame-pair / slice / audio-segment index inside media item
    std::uint32_t token_position  = 0;
    std::uint32_t token_count     = 0;
    std::uint32_t grid_t          = 0;
    std::uint32_t grid_h          = 0;
    std::uint32_t grid_w          = 0;
    std::uint32_t unit_offset     = 0; // Sub-slice start within underlying unit (for chunked audio)
    std::uint32_t unit_token_count = 0; // Full unit feature count when > 0 (0 => equals token_count)

    [[nodiscard]] Hash128 unit_key() const noexcept {
        return cache_key == Hash128{} ? Hash128{media_handle, temporal_index} : cache_key;
    }

    friend constexpr bool operator==(MultimodalSliceRef, MultimodalSliceRef) noexcept = default;
};

struct MRopeDelta {
    std::int32_t t_delta                 = 0;
    std::int32_t h_delta                 = 0;
    std::int32_t w_delta                 = 0;
    bool enabled                         = false;
    std::uint64_t host_positions_handle  = 0;

    friend constexpr bool operator==(MRopeDelta, MRopeDelta) noexcept = default;
};

struct ModelSpec {
    context::CompiledContextSchema context_schema;
    std::uint32_t vocab_size = 0;
    std::vector<TokenId> eos_token_ids;
    std::uint32_t max_context_tokens = 4096;
    std::uint32_t max_batch_size     = 64;
    std::uint32_t max_draft_tokens   = 0;
    // Sorted ascending device graph batch buckets (empty = eager only).
    std::vector<std::uint32_t> graph_buckets;
    // Single-unit activation limit (0 = text-only / unbounded).
    std::uint32_t max_vision_unit_tokens = 0;
    std::uint32_t ngram_history_tokens   = 0;
    ModelSamplingDefaults sampling_defaults{};
    // Split-layer prefill. Zero tail selects the schema receptive field + verify width.
    std::uint32_t decoder_tail_tokens = 0;
    std::uint32_t decoder_start_layer = 20;
    PdHandoffMode pd_handoff_mode     = PdHandoffMode::FullState;
    std::size_t bridge_row_bytes      = 0;
    bool supports_exact_swa           = true;
    bool seeds_draft_context          = false;

    [[nodiscard]] std::uint32_t tail_tokens() const noexcept {
        return decoder_tail_tokens ? decoder_tail_tokens
                                   : context_schema.exact_replay_tokens + max_draft_tokens + 1U;
    }
};

struct NgramLookaheadRange {
    std::uint32_t token_offset = 0; // Start position of the predicted next prefill/replay window
    std::uint32_t token_count  = 0; // 0 = no lookahead hint
    // The same left-padded history as a work row at token_offset, followed by
    // token_count predicted tokens [token_offset .. token_offset + token_count).
    std::vector<TokenId> token_ids{};
};

struct SequenceStepWork {
    RequestId request_id            = 0;
    context::SequenceId seq_id      = 0;
    SequenceWorkKind kind           = SequenceWorkKind::Prefill;
    std::uint32_t token_offset      = 0; // Start position in prompt/sequence
    std::uint32_t token_count       = 0; // Tokens processed in this step
    std::uint32_t draft_budget    = 0; // Speculative drafts proposed (0 for ordinary)
    context::TableRow table_row   = context::kInvalidIndex;
    std::uint64_t src_state_offset = context::kInvalidByteOffset;
    std::uint64_t dst_state_offset = context::kInvalidByteOffset;
    bool zero_init_state          = false;
    bool sample                   = true;
    bool use_gpu_prev_token         = false;
    bool has_grammar_mask           = false;
    bool reset_penalties            = false;
    std::uint32_t min_tokens_remaining = 0;
    SamplingConfig sampling{};
    std::uint64_t lora_id           = 0;
    std::vector<TokenId> input_tokens;
    std::vector<TokenId> draft_tokens;          // Populated in SpeculativeVerify stage
    std::uint32_t grammar_mask_word_begin = 0;  // 0 = full vocab; >0 = pre-sharded word offset
    std::vector<std::uint32_t> grammar_mask;    // Optional packed bitmask for K+1 positions
    // Prompt membership on a repetition-penalty reset. Bit v - word_begin * 32
    // is set iff token v occurred in the prompt, including cached prefixes.
    std::uint32_t prompt_bitmap_word_begin = 0;
    std::vector<std::uint32_t> prompt_bitmap;
    std::vector<MultimodalSliceRef> multimodal_slices;
    MRopeDelta mrope{};
    // H = ModelSpec::ngram_history_tokens raw IDs before token_offset, padded left with -1.
    std::vector<TokenId> ngram_history_ids;
    // Optional next-window ngram prefetch hint (non-empty when token_count > 0).
    NgramLookaheadRange ngram_lookahead{};
    // On reset_penalties, rebuild the row from all committed output tokens (including
    // a PD first token). Empty means clear only. Prompt/replay tokens never count.
    std::span<const TokenId> generated_tokens{};
    // Envelopes may outlive the request and are copied for asynchronous execution.
    std::shared_ptr<const std::vector<TokenId>> generated_tokens_owner{};

    std::uint32_t start_layer             = 0;
    std::uint32_t decoder_start_pos       = 0;
    std::uint32_t encoder_swa_valid_floor = 0;
    std::uint32_t decoder_swa_valid_floor = 0;
    std::uint32_t dspark_swa_valid_floor  = 0;
    bool require_exact_swa                = false;
    bool is_kv_readonly_replay            = false;
    bool capture_hidden_state             = false;
    TailImageMask tail_image_mask{};
    std::uint64_t bridge_arena_offset = context::kInvalidByteOffset;

    void own_generated_tokens(std::vector<TokenId> history) {
        generated_tokens_owner = std::make_shared<const std::vector<TokenId>>(std::move(history));
        generated_tokens       = *generated_tokens_owner;
    }
};

// Collective geometry agreed across all ranks in a coupled domain to prevent graph deadlock.
struct CollectiveGeometry {
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t verify_width      = 1;
    std::uint32_t vocab_slot_cols   = 0;
    VocabMode vocab_mode            = VocabMode::GreedyTop1;

    std::uint32_t encoder_domain_max_tokens = 0;
    std::uint32_t decoder_domain_max_tokens = 0;

    friend constexpr bool operator==(CollectiveGeometry, CollectiveGeometry) noexcept = default;
};

struct SpecCaptureTarget {
    std::uint32_t work_index         = 0; // Index into StepCommand::work[]
    std::uint32_t cap_cols           = 0; // ReplaySSM fold width in [1, W - 1]
    std::uint64_t src_state_offset   = context::kInvalidByteOffset;
    std::uint64_t live_state_offset  = context::kInvalidByteOffset; // Post-step live dst state offset
    std::uint64_t dst_state_offset   = context::kInvalidByteOffset;
    std::uint32_t target_block_index = 0; // Logical block index being captured
    context::CheckpointTier tier     = context::CheckpointTier::TurnAnchor;
};

struct StepCommand {
    StepId step_id            = 0;
    std::uint32_t flight_slot = 0;
    std::uint32_t replica_id  = 0;
    std::uint32_t microbatch_id = 0;
    std::uint32_t pp_stage      = 0;
    StepMode mode               = StepMode::Idle;
    // Domain-wide decode participation flag shared by Decode, Prefill, and ZeroSource peers.
    bool is_decode_step             = false;
    bool use_graph                  = false;
    std::uint32_t graph_bucket_rows = 0;
    // True when Overlap Depth=1 Decode runs BodyGraph + HeadDecisionGraph split for grammar masks.
    bool split_head_decision   = false;
    std::uint32_t verify_width = 1;
    CollectiveGeometry collective{};
    std::uint64_t weight_epoch = 0;
    std::vector<SequenceStepWork> work;
    context::ContextStepPatch context_patch{};
    // Optional ReplaySSM cross-boundary checkpoint fold targets (empty on >99% of steps).
    std::vector<SpecCaptureTarget> spec_capture_targets{};
    // Per-CP-rank ContextStepPatch when cp_size > 1 (empty for cp_size == 1; index 0 mirrors context_patch).
    std::vector<context::ContextStepPatch> cp_context_patches{};

    // A zero-source replica participates in a split head, but never proposes drafts.
    [[nodiscard]] bool needs_local_decision() const noexcept {
        if (mode == StepMode::Idle) return false;
        if (split_head_decision) return true;
        if (mode != StepMode::SpeculativeVerify) return false;
        for (const auto& row : work) {
            if (row.has_grammar_mask || !row.grammar_mask.empty()) return true;
        }
        return false;
    }
};

// Synchronized collective step payload for one ExecutionDomain (1..M coupled replicas).
// Every coupled replica receives a command (with StepMode::ZeroSource when locally idle).
struct CollectiveEnvelope {
    StepId step_id            = 0;
    std::uint32_t flight_slot = 0;
    bool is_hybrid_step       = false;
    std::vector<StepCommand> replica_commands;
    std::uint32_t global_active_tokens = 0;
    std::vector<eplb::EplbStepDirective> eplb_directives{};
};

// Async two-phase decision handshake between GPU backend and CPU scheduler/grammar engine.
enum class DecisionStage : std::uint8_t {
    DraftProposal, // Backend proposed speculative draft tokens; awaits CPU grammar masks
    HeadSampling,  // Backend finished BodyGraph; awaits CPU grammar mask for HeadDecisionGraph
};

struct SequenceDecisionRequest {
    RequestId request_id       = 0;
    context::SequenceId seq_id = 0;
    std::vector<TokenId> proposed_drafts;
};

struct DecisionNeeded {
    StepId step_id            = 0;
    std::uint32_t flight_slot = 0;
    std::uint32_t replica_id  = 0;
    DecisionStage stage       = DecisionStage::HeadSampling;
    std::vector<SequenceDecisionRequest> requests;
};

struct SequenceDecisionInput {
    RequestId request_id       = 0;
    context::SequenceId seq_id = 0;
    bool mask_active           = false;
    bool dead_end              = false;
    // True when approved_drafts was truncated because proposed_drafts[approved_drafts.size()]
    // violated the grammar. Stochastic DFlash2 must apply rejection residual max(P - Q, 0) on
    // that final reachable column instead of an unconditional bonus draw.
    bool grammar_rejected_proposal = false;
    std::vector<TokenId> approved_drafts;
    std::uint32_t grammar_mask_word_begin = 0; // 0 = full vocab; >0 = pre-sharded word offset
    std::vector<std::uint32_t> grammar_mask;
};

struct DecisionBatch {
    StepId step_id            = 0;
    std::uint32_t flight_slot = 0;
    std::uint32_t replica_id  = 0;
    DecisionStage stage       = DecisionStage::HeadSampling;
    // True when an optimistic SplitHead step was invalidated by step k (EOS/cancel): skip HeadGraph.
    bool abort_discard        = false;
    std::vector<SequenceDecisionInput> inputs;
};

struct TokenLogprob {
    TokenId token_id = 0;
    float logprob    = 0.0f;
    std::vector<std::pair<TokenId, float>> top_logprobs{};
};

struct SequenceStepOutput {
    RequestId request_id       = 0;
    context::SequenceId seq_id = 0;
    SmallVector<TokenId, 8> generated_tokens{};
    std::uint32_t proposed_drafts = 0;
    std::uint32_t accepted_drafts = 0;
    bool hit_eos                  = false;
    std::optional<float> target_top1_prob;
    // Per-generated-token exact tau=1.0 logprobs (1-to-1 with generated_tokens when return_logprobs=true).
    std::vector<TokenLogprob> token_logprobs{};
    // Optional post-final_norm BF16 hidden vector [hidden_size] for the input token of a decode step.
    std::vector<std::uint16_t> input_hidden_bf16{};
};

struct StepOutcome {
    StepId step_id             = 0;
    std::uint32_t flight_slot  = 0;
    std::uint32_t replica_id   = 0;
    std::uint64_t completed_ns = 0;
    // Host-visible sampled tokens vs full GPU device retirement for safe KV/slot reclamation.
    bool tokens_ready   = true;
    bool device_retired = true;
    context::CompletedEpochs completed_epochs{};
    std::vector<SequenceStepOutput> outputs;
    std::string error;
    obs::StepTimingBreakdown timing{};
    eplb::EplbAckState eplb_ack{};

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

// Narrow non-template execution boundary between L4 EngineCore and L2/L1 execution drivers.
class ExecutionBackend {
public:
    virtual ~ExecutionBackend() = default;

    // Optional hook invoked once when the EngineRuntime real-time thread starts so device-backed
    // implementations can bind their configured execution device ordinal on that thread.
    virtual void on_execution_thread_start() {}

    // Enables or disables optional per-step host/GPU timing instrumentation (off by default).
    virtual void set_step_timing_enabled(bool enabled) { (void)enabled; }
    [[nodiscard]] virtual bool step_timing_enabled() const noexcept { return false; }

    // Non-blocking domain-wide launch of one collective step envelope.
    virtual void submit_envelope(const CollectiveEnvelope& envelope) = 0;

    // Non-blocking poll for two-phase CPU decisions (speculative draft masks / split head masks).
    [[nodiscard]] virtual std::vector<DecisionNeeded> poll_decisions(std::uint64_t now_ns) {
        (void)now_ns;
        return {};
    }

    // Non-blocking delivery of CPU decision inputs (grammar masks / approved drafts) to backend.
    virtual void submit_decisions(const DecisionBatch& batch) { (void)batch; }

    // Non-blocking poll of completed replica outcomes.
    [[nodiscard]] virtual std::vector<StepOutcome> poll_outcomes(std::uint64_t now_ns) = 0;

    // Called during pause_drain() -> refit_weights() -> resume() while no flights are in progress.
    virtual void on_refit_weights(std::uint64_t new_weight_epoch) { (void)new_weight_epoch; }

    // Called once a sequence is permanently retired and its GPU-side auxiliary state can be freed.
    virtual void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) {
        (void)replica_id;
        (void)seq_id;
    }

    // Two-phase shutdown hook: retire outbound EPLB reads and close peer IPC imports before
    // any rank destroys its exported weight transfer arena.
    virtual void quiesce_eplb_transfers() noexcept {}

    // Non-blocking Device <-> HostPinned arena DMA on an independent transfer stream.
    // Multi-GPU drivers fan out symmetrically to all ranks and report completion only
    // once every rank finishes DMA. Returns false if no host arena / DMA lane is available.
    [[nodiscard]] virtual bool submit_arena_transfer(std::uint64_t transfer_id,
                                                     std::span<const context::TransferCopy> copies,
                                                     std::uint32_t replica_id = 0) {
        (void)transfer_id;
        (void)copies;
        (void)replica_id;
        return false;
    }

    [[nodiscard]] virtual std::vector<std::uint64_t> poll_arena_transfers() { return {}; }

    // Narrow PD Disaggregation data-plane hooks (implemented by GpuExecutionBackend &
    // DistributedExecutionDriver; no-op defaults preserve pure-CPU unit test backends).
    [[nodiscard]] virtual std::optional<PdInstanceLayout> pd_instance_layout() const {
        return std::nullopt;
    }

    [[nodiscard]] virtual std::vector<std::byte> pd_transport_caps() const { return {}; }
    [[nodiscard]] virtual std::string pd_select_preferred_backend(
        context::StorageTier, std::span<const std::byte>, std::span<const std::string>) const {
        return {};
    }
    virtual void pd_abort_pending_offer(std::uint32_t, const PdPeerHandle&, context::StorageTier) {}

    [[nodiscard]] virtual std::vector<std::byte>
    pd_prepare_connect_offer(std::uint32_t /*local_rank*/, const PdPeerHandle& /*local_peer*/,
                             const PdPeerHandle& /*remote_peer*/, context::StorageTier /*tier*/,
                             std::string_view /*backend_filter*/ = {}) {
        throw std::runtime_error("ExecutionBackend does not support PD data plane");
    }

    [[nodiscard]] virtual std::vector<std::byte>
    pd_accept_peer(std::uint32_t /*local_rank*/, const PdPeerHandle& /*local_peer*/,
                   const PdPeerHandle& /*remote_peer*/, context::StorageTier /*tier*/,
                   std::span<const std::byte> /*client_offer*/) {
        throw std::runtime_error("ExecutionBackend does not support PD data plane");
    }

    virtual std::string
    pd_connect_peer(std::uint32_t /*local_rank*/, const PdPeerHandle& /*local_peer*/,
                    const PdPeerHandle& /*remote_peer*/, context::StorageTier /*tier*/,
                    std::span<const std::byte> /*server_answer*/) {
        throw std::runtime_error("ExecutionBackend does not support PD data plane");
    }

    virtual void pd_prepare_connect_offers(std::span<PdHandshake> batch) {
        for (auto& h : batch)
            h.blob = pd_prepare_connect_offer(h.local_rank, h.local, h.remote, h.tier, h.backend_filter);
    }
    virtual void pd_accept_peers(std::span<PdHandshake> batch) {
        for (auto& h : batch)
            h.blob = pd_accept_peer(h.local_rank, h.local, h.remote, h.tier, h.blob);
    }
    virtual void pd_connect_peers(std::span<PdHandshake> batch) {
        for (auto& h : batch)
            h.backend_filter = pd_connect_peer(h.local_rank, h.local, h.remote, h.tier, h.blob);
    }

    [[nodiscard]] virtual bool pd_is_peer_connected(std::uint32_t /*local_rank*/,
                                                    const PdPeerHandle& /*remote_peer*/,
                                                    context::StorageTier /*tier*/) const {
        return false;
    }

    [[nodiscard]] virtual bool submit_pd_transfer(std::uint64_t /*transfer_id*/,
                                                  std::span<const PdRankTransferJob> /*jobs*/) {
        return false;
    }

    [[nodiscard]] virtual std::vector<PdTransferResult> poll_pd_transfers() { return {}; }

    virtual void pd_disconnect_peer(const PdPeerHandle& /*remote_peer*/,
                                    std::uint32_t /*deadline_ms*/) {}

    [[nodiscard]] virtual InboundDrainStatus
    pd_disconnect_inbound(std::uint64_t /*instance_id*/, std::uint64_t /*incarnation_epoch*/) {
        return InboundDrainStatus::Drained;
    }
};

} // namespace ninfer::model
