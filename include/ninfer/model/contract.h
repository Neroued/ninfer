#pragma once

#include "ninfer/context/schema.h"
#include "ninfer/context/types.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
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

struct ModelSpec {
    context::CompiledContextSchema context_schema;
    std::uint32_t vocab_size = 0;
    std::vector<TokenId> eos_token_ids;
    std::uint32_t max_context_tokens = 4096;
    std::uint32_t max_batch_size     = 64;
    std::uint32_t max_draft_tokens   = 0;
    bool decode_overlap_supported    = true;
    // Sorted ascending CUDA/CoreX graph batch buckets (empty = eager only).
    std::vector<std::uint32_t> graph_buckets;
};

struct SequenceStepWork {
    RequestId request_id            = 0;
    context::SequenceId seq_id      = 0;
    std::uint32_t token_offset      = 0; // Start position in prompt/sequence
    std::uint32_t token_count       = 0; // Tokens processed in this step
    std::uint32_t draft_budget      = 0; // Speculative drafts proposed (0 for ordinary)
    std::uint32_t active_state_slot = 0; // 0 or 1 for Overlap Depth=1 double slot
    bool has_grammar_mask           = false;
    std::vector<TokenId> input_tokens;
    std::vector<TokenId> draft_tokens;       // Populated in SpeculativeVerify stage
    std::vector<std::uint32_t> grammar_mask; // Optional packed bitmask for K+1 positions
};

// Collective geometry agreed across all ranks in a coupled domain to prevent CUDA Graph deadlock.
struct CollectiveGeometry {
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t verify_width      = 1;
    std::uint32_t mtp_rounds        = 0;
    std::uint32_t vocab_slot_cols   = 0;

    friend constexpr bool operator==(CollectiveGeometry, CollectiveGeometry) noexcept = default;
};

struct StepCommand {
    StepId step_id            = 0;
    std::uint32_t flight_slot = 0;
    std::uint32_t replica_id  = 0;
    StepMode mode             = StepMode::Idle;
    // Domain-wide decode participation flag shared by Decode, Prefill, and ZeroSource peers.
    bool is_decode_step             = false;
    bool use_graph                  = false;
    std::uint32_t graph_bucket_rows = 0;
    // True when Overlap Depth=1 Decode runs BodyGraph + HeadDecisionGraph split for grammar masks.
    bool split_head_decision   = false;
    std::uint32_t verify_width = 1;
    CollectiveGeometry collective{};
    std::uint64_t eplb_epoch   = 0;
    std::uint64_t weight_epoch = 0;
    std::vector<SequenceStepWork> work;
};

// Synchronized collective step payload for one ExecutionDomain (1..M coupled replicas).
// Every coupled replica receives a command (with StepMode::ZeroSource when locally idle).
struct CollectiveEnvelope {
    StepId step_id            = 0;
    std::uint32_t flight_slot = 0;
    bool is_hybrid_step       = false;
    std::vector<StepCommand> replica_commands;
};

struct SequenceStepOutput {
    RequestId request_id       = 0;
    context::SequenceId seq_id = 0;
    std::vector<TokenId> generated_tokens;
    std::uint32_t proposed_drafts = 0;
    std::uint32_t accepted_drafts = 0;
    bool hit_eos                  = false;
    std::optional<float> target_top1_prob;
};

struct StepOutcome {
    StepId step_id             = 0;
    std::uint32_t flight_slot  = 0;
    std::uint32_t replica_id   = 0;
    std::uint64_t completed_ns = 0;
    context::CompletedEpochs completed_epochs{};
    std::vector<SequenceStepOutput> outputs;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

// Narrow non-template execution boundary between L4 EngineCore and L2/L1 execution drivers.
class ExecutionBackend {
public:
    virtual ~ExecutionBackend() = default;

    // Optional Stage 1 draft proposal for speculative decoding (default returns empty proposals).
    [[nodiscard]] virtual std::vector<std::vector<TokenId>>
    propose_drafts(std::uint32_t replica_id, std::span<const SequenceStepWork> work) {
        (void)replica_id;
        return std::vector<std::vector<TokenId>>(work.size());
    }

    // Non-blocking launch of one collective step envelope.
    virtual void submit_envelope(const CollectiveEnvelope& envelope) = 0;

    // Non-blocking poll of completed replica outcomes.
    [[nodiscard]] virtual std::vector<StepOutcome> poll_outcomes(std::uint64_t now_ns) = 0;

    // Called during pause_drain() -> refit_weights() -> resume() while no flights are in progress.
    virtual void on_refit_weights(std::uint64_t new_weight_epoch) { (void)new_weight_epoch; }
};

} // namespace ninfer::model
