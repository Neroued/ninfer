#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

inline constexpr std::int32_t kSamplerCandidateCap         = 20;
inline constexpr std::int32_t kSparseSpeculativeCandidates = 16;

// Counter-based RNG subkey. Distinct purposes keep draws at the same logical position separate.
enum class SamplePurpose : std::int32_t {
    Prefill               = 0,
    Decode                = 1,
    SpeculativeAccept     = 2,
    SpeculativeCorrection = 3,
    SpeculativeBonus      = 4,
    DFlashProposal        = 5,
    MarkovProposal        = 6,
};

// Bit-packed vocabulary grammar mask (1 bit = allowed, 0 = masked out).
// words == nullptr disables masking.
// vocab_begin == 0 indexes global token IDs; setting vocab_begin == shard token_begin enables
// zero-copy shard-local XGrammar bitsets in VocabTP shards without full-vocab mask replication.
struct SamplingMask {
    const std::uint32_t* words = nullptr;
    std::int32_t stride        = 0; // uint32 words per column t
    std::int32_t vocab_begin   = 0; // global ID represented by bit 0 of words[t * stride]
};

// Device-resident per-request sampling parameters.
// token_counts is an optional Device I32 [token_domain] committed token occurrence-count array.
// It is a row of a 16-byte-aligned table with a token_domain element stride.
struct SamplingConfig {
    static constexpr std::int32_t kMaxBannedTokens = 8;

    float temperature                = 0.0F; // <= 0 => greedy argmax over allowed tokens
    std::int32_t top_k               = kSamplerCandidateCap; // capped at kSamplerCandidateCap
    float top_p                      = 1.0F; // >= 1 => disabled
    float min_p                      = 0.0F; // <= 0 => disabled
    float presence_penalty           = 0.0F;
    float frequency_penalty          = 0.0F;
    float repetition_penalty         = 1.0F; // 1.0 => disabled; HF/vLLM sign-aware scaling on count > 0
    unsigned long long seed          = 0;
    const std::int32_t* token_counts = nullptr;
    SamplingMask mask{};
    std::int32_t logprob_top_k       = 0; // [0, kSamplerCandidateCap], active with KeysWithLogprobLse
    std::int32_t min_tokens_remaining = 0; // forbid banned_tokens on verify/decode column t < remaining
    std::int32_t num_banned_tokens    = 0;
    std::int32_t banned_tokens[kMaxBannedTokens]{};
    // Sparse verification only. A rejected draft at current_extent still has a proposal Q.
    bool reject_at_extent = false;
};

// Candidate records use views.h pack_candidate_order_key (I64 storage, unsigned 64-bit order).
// KeysWithLse appends 1 trailing I64 word per column holding the FP32 bits of
// log(sum exp((adjusted_score - shard_max) / tau)) in its low 32 bits (high 32 bits zero).
// KeysWithLogprobLse computes the trailing relative LSE at unit temperature (tau = 1.0F) over
// the full allowed vocabulary and retains max(sampling_cap, logprob_top_k) sorted candidates.
enum class CandidateFormat : std::uint8_t {
    Keys,
    KeysWithLse,
    KeysWithLogprobLse,
};

// Optional GPU logprob outputs (OpenAI / vLLM standard tau = 1.0 full-vocabulary log-softmax).
// Leave all tensors empty to disable. Requires CandidateFormat::KeysWithLogprobLse candidates.
// Shapes:
//   sample_vocabulary_candidates:
//     sampled_logprobs: Device FP32 [B]
//     top_token_ids:    optional Device I32  [K_lp, B] (K_lp in [1, kSamplerCandidateCap])
//     top_logprobs:     optional Device FP32 [K_lp, B]
//   accept_vocabulary_candidates / accept_vocabulary_candidates_sparse (W = D + 1):
//     sampled_logprobs: Device FP32 [W, B]
//     top_token_ids:    optional Device I32  [K_lp, W, B]
//     top_logprobs:     optional Device FP32 [K_lp, W, B]
struct LogprobOutputs {
    Tensor sampled_logprobs{};
    Tensor top_token_ids{};
    Tensor top_logprobs{};

    [[nodiscard]] bool enabled() const noexcept {
        return sampled_logprobs.data != nullptr || top_token_ids.data != nullptr ||
               top_logprobs.data != nullptr;
    }
};

[[nodiscard]] std::size_t vocabulary_candidates_workspace_capacity_bytes(
    std::int32_t physical_rows, std::int64_t max_columns, std::int32_t candidates,
    CandidateFormat format = CandidateFormat::Keys);

// Sole O(V) vocabulary reduction Op.
// logits: contiguous Device BF16 or FP32 [V, T, B]; local row v has global ID token_begin + v.
// configs: nullptr (raw greedy K=1, no mask/penalties) or Device SamplingConfig[B].
// valid_columns: empty (all T active) or Device I32 [B] in [0, T].
// drafts: empty or strided Device I32 [D, B] supplying penalty overlay drafts[0:t, b].
// out: contiguous Device I64 [K + (KeysWithLse ? 1 : 0), T, B], K in {1, 20}.
void vocabulary_candidates(const Tensor& logits, std::int32_t token_begin,
                           std::int32_t token_domain, const SamplingConfig* configs,
                           const Tensor& valid_columns, const Tensor& drafts,
                           CandidateFormat format, Tensor& out, WorkspaceArena& workspace,
                           const ExecutionView& exec);

// Sample 1 global token ID per row from gathered disjoint candidate lists I64 [W, 1, B, R] (R=1..16).
// top1_probabilities: optional Device FP32 [B] (requires KeysWithLse input when non-empty).
// live_rows: optional Device I32 [B] (0/1). Inactive rows write 0 without reading inputs.
void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, SamplePurpose purpose,
                                  Tensor& output, Tensor top1_probabilities,
                                  const Tensor& live_rows, const ExecutionView& exec);

void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, SamplePurpose purpose,
                                  Tensor& output, const LogprobOutputs& logprobs,
                                  const Tensor& live_rows, const ExecutionView& exec);

// Greedy-draft speculative acceptance from gathered keys I64 [K, W, B, R] (W=2..32, R=1..16).
void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const Tensor& live_rows,
                                  const ExecutionView& exec);

void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const LogprobOutputs& logprobs,
                                  const Tensor& live_rows, const ExecutionView& exec);

// Sparse-proposal speculative acceptance (DFlash2 / top-16 conditional proposal q).
// For stochastic rows with reject_at_extent, current_extent < D and the final reachable
// column draws from normalized (P-Q)+ using Q[current_extent]. Otherwise it is a bonus.
void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const Tensor& live_rows,
                                         const ExecutionView& exec);

void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const LogprobOutputs& logprobs,
                                         const Tensor& live_rows, const ExecutionView& exec);

// DFlash2 conditional path reranker + sampler (16 candidates x K steps).
// Both replicated codebooks are [rows, 256] Weights with matching format and row
// count, rows >= token_domain. BF16 uses Contiguous. Q8_G32_FP16 uses RowSplit
// with signed int8 codes and a signed FP16 scale per 32 consecutive features.
// The edge score is unary + sum_r hidden[r] * predecessor[previous,r] *
// successor[candidate,r], with Q8 codes multiplied by their scales in FP32.
// Anchors and valid candidate IDs must be in [0, token_domain). Codebook data
// and projected_hidden (BF16 [256, K, B]) require 16-byte alignment, Q8 scales
// require 4-byte alignment. Reserve the capacity below for the full K/B range.
// The workspace is call-scoped and must be disjoint from inputs and outputs.
enum class CandidateSelectorInput : std::uint8_t {
    Candidates,
    GatheredKeys,
};

[[nodiscard]] std::size_t candidate_selector_path_workspace_capacity_bytes(
    CandidateSelectorInput input, std::int32_t min_steps, std::int32_t max_steps,
    std::int32_t min_batch, std::int32_t max_batch);

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec);

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec);

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows,
                             WorkspaceArena& workspace, const ExecutionView& exec);

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows,
                             WorkspaceArena& workspace, const ExecutionView& exec);

// Committed token count updates for presence / frequency penalties.
void increment_token_counts(const Tensor& token_ids, Tensor& token_counts,
                            const ExecutionView& exec);

void increment_token_counts_batch(const Tensor& token_ids, const Tensor& valid_columns,
                                  const Tensor& slots, Tensor& token_counts,
                                  const ExecutionView& exec);

// ============================================================================
// Markov Draft Head & Exact Speculative Rejection Sampling
// ============================================================================

// Workspace sizing for markov_logits_candidates over [1, max_batch] rows.
[[nodiscard]] std::size_t markov_logits_candidates_workspace_capacity_bytes(
    std::int32_t physical_rows, std::int32_t max_batch, std::int32_t candidates,
    CandidateFormat format = CandidateFormat::Keys);

// Fused base_logits + markov_head @ markov_embed -> top-K candidate keys (+ optional LSE).
// VocabTP-ready: local row v in [0, V_local) carries global token ID token_begin + v.
//   base_logits:   contiguous Device BF16 or FP32 [V_local, B]
//   markov_embed:  contiguous Device BF16 [rank, B] (from embedding lookup of previous token)
//   markov_head:   Device Weight BF16 Contiguous [V_local, rank]
//   configs:       nullptr (greedy K=1) or Device SamplingConfig[B]
//   drafts:        empty or Device I32 [D, B] supplying penalty overlay drafts[0:step_index, b]
//   step_index:    current draft step in [0, D] for penalty overlay (0 when drafts empty)
//   live_rows:     optional Device I32 [B] (0/1); inactive rows emit empty sentinel keys
//   out:           contiguous Device I64 [K + (has_lse ? 1 : 0), 1, B], K in {1, 20}
void markov_logits_candidates(const Tensor& base_logits, const Tensor& markov_embed,
                              const Weight& markov_head, std::int32_t token_begin,
                              std::int32_t token_domain, const SamplingConfig* configs,
                              const Tensor& drafts, std::int32_t step_index,
                              const Tensor& live_rows, CandidateFormat format, Tensor& out,
                              WorkspaceArena& workspace, const ExecutionView& exec);

// Fused embedding-lookup overload of markov_logits_candidates (zero extra workspace, Graph-safe):
//   Looks up prev_tokens[b] in markov_embed_table[V_full, rank] inside the projection kernel,
//   eliminating per-step embedding_lookup launches, and optionally writes gathered embeddings to
//   markov_embed_out for downstream markov_confidence_head.
//   prev_tokens:        Device I32 [B] (supports 1D strided views with nb[0] % 4 == 0, e.g. drafts[step-1, :])
//   markov_embed_table: Device Weight BF16 Contiguous [V_full, rank] (ndim == 2, n >= token_domain)
//   markov_embed_out:   optional (nullptr or empty Tensor skips writeback) Device BF16 [rank, B];
//                       inactive rows (live_rows[b] == 0) write 0 without dereferencing prev_tokens[b].
void markov_logits_candidates(const Tensor& base_logits, const Tensor& prev_tokens,
                              const Weight& markov_embed_table, const Weight& markov_head,
                              std::int32_t token_begin, std::int32_t token_domain,
                              const SamplingConfig* configs, const Tensor& drafts,
                              std::int32_t step_index, const Tensor& live_rows,
                              CandidateFormat format, Tensor& out, Tensor* markov_embed_out,
                              WorkspaceArena& workspace, const ExecutionView& exec);

// Sample 1 draft token and record the exact normalized proposal distribution Q at step `step_index`
// from VTP-gathered candidate keys I64 [K_in, 1, B, R] (R = 1..16). Uses the identical ParallelFilter
// (temperature / top_k / top_p / min_p), 53-bit exact_uniform(seed, nonce, base_positions[b] + step_index,
// SamplePurpose::MarkovProposal), and token-order CDF draw as accept_vocabulary_candidates_exact.
//   keys:                   Device I64 [K_in, 1, B, R] (K_in = cap + (format != CandidateFormat::Keys))
//   format:                 CandidateFormat of keys (Keys avoids full-vocab LSE on draft steps)
//   configs:                nullptr (greedy argmax, Q = 1.0 on argmax) or Device SamplingConfig[B]
//   base_positions:         Device I32 [B]
//   step_nonces:            optional Device U64 [B] (empty => 0)
//   step_index:             current draft step in [0, D)
//   live_rows:              optional Device I32 [B] (0/1); inactive rows write 0 / -1 / 0.0f
//   drafts:                 Device I32 [D, B] (writes drafts[step_index, b] in-place)
//   proposal_candidate_ids: Device I32 [K_q, D, B] (writes [:, step_index, b]; unused entries = -1)
//   proposal_probs:         Device FP32 [K_q, D, B] (writes [:, step_index, b]; unused entries = 0.0f)
void sample_proposal_candidates(const Tensor& keys, CandidateFormat format,
                                const SamplingConfig* configs, const Tensor& base_positions,
                                const Tensor& step_nonces, std::int32_t step_index,
                                const Tensor& live_rows, Tensor& drafts,
                                Tensor& proposal_candidate_ids, Tensor& proposal_probs,
                                const ExecutionView& exec);

// Markov pre-norm confidence head (zero workspace, Graph-safe):
//   out_confidence[c] = sum_i FP32(proj[i]) * FP32(hidden[i, c])
//                     + sum_j FP32(proj[H + j]) * FP32(markov_embeds[j, c])
//   hidden:         contiguous Device BF16 [H, K, B] (or [H, N]) — MUST be pre-post_norm collapsed state
//   markov_embeds:  contiguous Device BF16 [rank, K, B] (or [rank, N]) matching outer shape of hidden
//   proj:           contiguous Device FP32 or BF16 [H + rank]
//   out_confidence: contiguous Device FP32 [K, B] (or [N])
void markov_confidence_head(const Tensor& hidden, const Tensor& markov_embeds, const Tensor& proj,
                            Tensor& out_confidence, const ExecutionView& exec);

// Exact lossless speculative rejection sampling for arbitrary proposal distribution Q with
// counter-based RNG decoupling via step_nonces (prevents RNG draw reuse after rejected steps).
//   keys:                   Device I64 [K_t, W, B, R] (W = D + 1, R = 1..16)
//   drafts:                 Device I32 [D, B]
//   proposal_candidate_ids: Device I32 [K_q, D, B] (support token IDs for Q; -1 for empty entries)
//   proposal_probs:         Device FP32 [K_q, D, B] (normalized probabilities Q over proposal support)
//   current_extents:        Device I32 [B] in [0, D]
//   base_positions:         Device I32 [B]
//   step_nonces:            optional Device U64 [B] mixed into RNG subkey per verify step (empty => 0)
//   licensed_tokens:        Device I32 [W, B]
//   licensed_counts:        Device I32 [B] in [1, W]
//   live_rows:              optional Device I32 [B] (0/1)
void accept_vocabulary_candidates_exact(const Tensor& keys, const SamplingConfig* configs,
                                        const Tensor& drafts, const Tensor& proposal_candidate_ids,
                                        const Tensor& proposal_probs, const Tensor& current_extents,
                                        const Tensor& base_positions, const Tensor& step_nonces,
                                        Tensor& licensed_tokens, Tensor& licensed_counts,
                                        const LogprobOutputs& logprobs, const Tensor& live_rows,
                                        const ExecutionView& exec);

// ============================================================================
// Unified Pointer-Free Sampling Pipeline & VTP-Sharded Penalties
// ============================================================================

inline constexpr std::int32_t kUnifiedShardSummaryCap   = 64;
inline constexpr std::int32_t kMaxTopLogprobs           = 20;
inline constexpr std::int32_t kMarkovProposalCandidates = 20;

// Pure POD per-row sampling descriptor. Zero device pointers -> trivially relocatable,
// cross-replica portable, and single-Graph safe across arbitrary mixed-parameter batches.
struct alignas(16) SamplingRowDesc {
    static constexpr std::int32_t kMaxBannedTokens = 8;

    static constexpr std::uint32_t kFlagWantLogprobs   = 1U << 0; // Compute exact tau=1.0 log_Z & logprobs
    static constexpr std::uint32_t kFlagHasMask        = 1U << 1; // mask_slot >= 0 active in mask table
    static constexpr std::uint32_t kFlagHasOutputPen   = 1U << 2; // Any output penalty (pres/freq/rep) active
    static constexpr std::uint32_t kFlagHasFreqPen     = 1U << 3; // frequency_penalty != 0 (conditional uint16)
    static constexpr std::uint32_t kFlagHasRepPen      = 1U << 4; // repetition_penalty != 1.0 (prompt|output)
    static constexpr std::uint32_t kFlagRejectAtExtent = 1U << 5; // Grammar-truncated residual at current_extent
    static constexpr std::uint32_t kFlagTop1Prob       = 1U << 6; // Emit target top1 probability

    float temperature                 = 0.0F; // <= 0 => greedy argmax over allowed tokens
    std::int32_t top_k                = 0;    // 0 => disabled (full vocab); > 0 => exact requested top_k
    float top_p                       = 1.0F; // >= 1 => disabled
    float min_p                       = 0.0F; // <= 0 => disabled
    float presence_penalty            = 0.0F; // OpenAI/vLLM: generated output tokens only
    float frequency_penalty           = 0.0F; // OpenAI/vLLM: generated output tokens only
    float repetition_penalty          = 1.0F; // HF/vLLM/SGLang: prompt_bits | output_bits
    std::uint32_t flags               = 0U;
    std::uint64_t seed                = 0ULL;
    std::int32_t penalty_slot         = -1;   // Slot in ShardedPenaltyTable [0, max_slots), -1 => none
    std::int32_t mask_slot            = -1;   // Base column index in ShardedGrammarMaskTable, -1 => unmasked
    std::int32_t logprob_top_k        = 0;    // [0, kMaxTopLogprobs]
    std::int32_t min_tokens_remaining = 0;    // Forbid banned_tokens on verify/decode col t < remaining
    std::int32_t num_banned_tokens    = 0;    // [0, kMaxBannedTokens]
    std::int32_t reserved_            = 0;    // Explicit alignment padding
    std::int32_t banned_tokens[kMaxBannedTokens]{};

    [[nodiscard]] constexpr bool is_pure_greedy_fast() const noexcept {
        return !(temperature > 0.0F) &&
               (flags & (kFlagWantLogprobs | kFlagHasMask | kFlagHasOutputPen | kFlagHasRepPen |
                         kFlagTop1Prob)) == 0U &&
               min_tokens_remaining <= 0;
    }

    [[nodiscard]] constexpr bool is_unclipped_stochastic() const noexcept {
        return (temperature > 0.0F) && (top_k <= 0) && (top_p >= 1.0F) && (min_p <= 0.0F);
    }
};
static_assert(sizeof(SamplingRowDesc) == 96);
static_assert(alignof(SamplingRowDesc) == 16);
static_assert(std::is_trivially_copyable_v<SamplingRowDesc>);

// Non-owning view into rank-local VTP-sharded penalty state covering [shard_begin, shard_begin + shard_rows).
// Serves all R peer replicas in the local VTP group via slot = peer_idx * max_seqs_per_replica + table_row.
// All three planes are optional when unused; when a row sets kFlagHasOutputPen/kFlagHasFreqPen/kFlagHasRepPen,
// the corresponding required plane must be bound and penalty_slot must be in [0, max_slots).
struct ShardedPenaltyTable {
    std::uint32_t* output_bits   = nullptr; // Device U32 [shard_words, max_slots] (1 bit/token, 0.125 B/elem)
    std::uint32_t* prompt_bits   = nullptr; // Device U32 [shard_words, max_slots] (read iff kFlagHasRepPen)
    std::uint16_t* output_counts = nullptr; // Device U16 [shard_rows,  max_slots] (read iff kFlagHasFreqPen & bit=1)
    std::int32_t shard_begin     = 0;       // Global token ID for local row 0 (32-aligned when VTP > 1)
    std::int32_t shard_rows      = 0;       // V_local
    std::int32_t shard_words     = 0;       // ceil(shard_rows / 32)
    std::int32_t max_slots       = 0;       // R * max_active_seqs
    std::int32_t device_id       = -1;

    [[nodiscard]] constexpr bool empty() const noexcept {
        return output_bits == nullptr && prompt_bits == nullptr && output_counts == nullptr;
    }
};

// Non-owning view into rank-local compact VTP-sharded grammar masks.
// Column c of a masked row (mask_slot >= 0) lives at words[(mask_slot + c) * stride_words].
// Bit (v - vocab_origin) == 1 => allowed, 0 => masked out.
struct ShardedGrammarMaskTable {
    const std::uint32_t* words = nullptr; // Device U32 [stride_words, total_cols]
    std::int32_t stride_words  = 0;       // ceil(shard_rows / 32)
    std::int32_t vocab_origin  = 0;       // Global token ID represented by bit 0
    std::int32_t total_cols    = 0;       // Capacity guard in columns
    std::int32_t device_id     = -1;

    [[nodiscard]] constexpr bool empty() const noexcept { return words == nullptr; }
};

// Single-round VTP shard summary (544 B/col == 68 I64 words, 16-byte aligned).
// Stored in contiguous Device I64 Tensors with inner dim kShardSummaryI64Words for direct collective transport.
struct alignas(16) ShardSummary {
    static constexpr std::int32_t kCap = kUnifiedShardSummaryCap; // 64

    std::uint64_t keys[kCap];   // 512 B: descending (ordered_f32_score << 32) | (~global_id), 0 = empty
    float max_temp;             //   4 B: max(adj_score / T) over allowed shard tokens (-inf if empty)
    float sum_temp;             //   4 B: sum exp(adj_score / T - max_temp) over allowed shard tokens
    float max_unit;             //   4 B: max(adj_score) over allowed shard tokens (valid iff kFlagWantLogprobs)
    float sum_unit;             //   4 B: sum exp(adj_score - max_unit) over allowed shard tokens
    float draft_score;          //   4 B: adj_score of drafts[col, b] if in shard and allowed, else -inf
    float gumbel_max;           //   4 B: max(adj_score / T + Gumbel) iff is_unclipped_stochastic(), else -inf
    std::int32_t gumbel_id;     //   4 B: global token ID achieving gumbel_max (-1 if clipped/empty)
    std::int32_t allowed_count; //   4 B: count of allowed tokens in shard (0 across all shards => dead-end)
};
inline constexpr std::int32_t kShardSummaryI64Words =
    static_cast<std::int32_t>(sizeof(ShardSummary) / sizeof(std::int64_t));
static_assert(sizeof(ShardSummary) == 544);
static_assert(kShardSummaryI64Words == 68);
static_assert(alignof(ShardSummary) == 16);
static_assert(std::is_trivially_copyable_v<ShardSummary>);

// Workspace sizing for vocab_reduce_shards over [1, max_columns] columns.
[[nodiscard]] std::size_t vocab_reduce_shards_workspace_bytes(std::int32_t shard_rows,
                                                              std::int64_t max_columns);

// Sole O(V_local) vocabulary reduction Op (single Graph, per-row adaptive).
// Canonical penalty/mask order:
//   repetition_penalty (prompt_bits | output_bits | drafts[0:t])
//   -> presence_penalty (output_bits | drafts[0:t])
//   -> frequency_penalty (output_counts + drafts[0:t] count)
//   -> grammar_mask & banned_tokens (t < min_tokens_remaining)
//   -> record tau=1.0 (max_unit, sum_unit) for logprobs
//   -> record tau=T (max_temp, sum_temp), Top-64 keys, exact draft_score, and unclipped gumbel_winner.
// Shapes:
//   logits:            contiguous Device BF16 or FP32 [V_local, W, B_eff]
//   rows:              Device SamplingRowDesc[B_eff] (non-null, 16-byte aligned)
//   valid_columns:     empty (all W active) or contiguous Device I32 [B_eff] in [0, W]
//   drafts:            empty or strided Device I32 [D, B_eff] (nb[0] == 4); overlay drafts[0:min(t,D), b]
//                      and draft_score lookup for drafts[t, b] when t < D
//   logical_positions: empty (0) or contiguous Device I32 [B_eff] (base position; column t uses pos + t)
//   step_nonces:       empty (0) or contiguous Device U64 [B_eff]
//   out_summaries:     contiguous Device I64 [kShardSummaryI64Words, W, B_eff]
void vocab_reduce_shards(const Tensor& logits, std::int32_t token_begin, std::int32_t token_domain,
                         const SamplingRowDesc* rows, const Tensor& valid_columns,
                         const Tensor& drafts, const Tensor& logical_positions,
                         const Tensor& step_nonces, SamplePurpose purpose,
                         const ShardedPenaltyTable& penalties, const ShardedGrammarMaskTable& masks,
                         Tensor& out_summaries, WorkspaceArena& workspace,
                         const ExecutionView& exec);

// Single-token sampling from R=1..16 gathered ShardSummaries.
// Shapes:
//   summaries:          contiguous Device I64 [kShardSummaryI64Words, 1, B, R] (R in [1, 16])
//   rows:               Device SamplingRowDesc[B]
//   logical_positions:  contiguous Device I32 [B]
//   step_nonces:        empty (0) or contiguous Device U64 [B]
//   out_tokens:         contiguous Device I32 [B]
//   top1_probabilities: empty or contiguous Device FP32 [B] (written when kFlagTop1Prob set)
//   logprobs:           optional LogprobOutputs (written per-row when kFlagWantLogprobs set)
//   live_rows:          empty or contiguous Device I32 [B] (0/1; inactive rows write 0 and tail_flag=0)
//   tail_flags_out:     empty (VTP > 1) or contiguous Device U8 [B] (VTP == 1: 1 => needs local_exact_tail)
// Guardrail: never spills top_p < 1 residual mass into unclipped gumbel_winner. When VTP > 1 and
// top_k > 64 or mass(Top-64) < top_p, safely renormalizes inside global exact Top-64.
void sample_from_summaries(const Tensor& summaries, const SamplingRowDesc* rows,
                           const Tensor& logical_positions, const Tensor& step_nonces,
                           SamplePurpose purpose, Tensor& out_tokens, Tensor top1_probabilities,
                           const LogprobOutputs& logprobs, const Tensor& live_rows,
                           Tensor tail_flags_out, const ExecutionView& exec);

// Graph-resident exact local tail sampler for VTP == 1.
// Immediate no-op (< 1 us) for all rows where tail_flags[b] == 0.
// When tail_flags[b] == 1, runs exact local Radix/Pivot over logits[:, 0, b] to compute exact
// top_k / min_p / top_p cutoff over the full vocabulary and updates out_tokens[b] & logprobs[b].
void local_exact_tail_sample(const Tensor& logits, std::int32_t token_begin,
                             std::int32_t token_domain, const SamplingRowDesc* rows,
                             const Tensor& logical_positions, const Tensor& step_nonces,
                             SamplePurpose purpose, const ShardedPenaltyTable& penalties,
                             const ShardedGrammarMaskTable& masks, const Tensor& summaries,
                             const Tensor& tail_flags, Tensor& out_tokens,
                             const LogprobOutputs& logprobs, const ExecutionView& exec);

// Unified lossless speculative verification & acceptance (unifies greedy-draft MTP, sparse DFlash2,
// and exact-proposal Markov into a single (P, Q) rejection sampler).
// Shapes:
//   summaries:              contiguous Device I64 [kShardSummaryI64Words, W, B, R] (W = D + 1 in [2, 32], R in [1, 16])
//   rows:                   Device SamplingRowDesc[B]
//   drafts:                 strided Device I32 [D, B] (nb[0] == 4)
//   proposal_candidate_ids: empty => greedy-draft point-mass Q = delta(draft) (MTP)
//                           or contiguous Device I32 [K_q, D, B] (K_q in [1, 64]; -1 = empty slot)
//   proposal_probs:         empty (when proposal_candidate_ids empty) or contiguous Device FP32 [K_q, D, B]
//   current_extents:        contiguous Device I32 [B] in [0, D]
//   base_positions:         contiguous Device I32 [B]
//   step_nonces:            empty (0) or contiguous Device U64 [B]
//   licensed_tokens:        contiguous Device I32 [W, B]
//   licensed_counts:        contiguous Device I32 [B] in [1, W] (0 for inactive rows)
//   logprobs:               optional LogprobOutputs (written per-row when kFlagWantLogprobs set)
//   live_rows:              empty or contiguous Device I32 [B] (0/1)
//   tail_flags_out:         empty (VTP > 1) or contiguous Device U8 [W, B] (VTP == 1: 1 => needs local_exact_tail)
void verify_accept_from_summaries(const Tensor& summaries, const SamplingRowDesc* rows,
                                  const Tensor& drafts, const Tensor& proposal_candidate_ids,
                                  const Tensor& proposal_probs, const Tensor& current_extents,
                                  const Tensor& base_positions, const Tensor& step_nonces,
                                  Tensor& licensed_tokens, Tensor& licensed_counts,
                                  const LogprobOutputs& logprobs, const Tensor& live_rows,
                                  Tensor tail_flags_out, const ExecutionView& exec);

// Graph-resident exact local tail speculative verifier for VTP == 1.
// Immediate no-op (< 1 us) for all rows where tail_flags[0..extent, b] are all 0.
// For any row with a flagged column, recomputes exact tail columns over logits[:, c, b] via
// local Radix/Pivot (preserving exact (P - Q)+ residual and logprobs) and re-reduces the row prefix.
void local_exact_tail_verify(const Tensor& logits, std::int32_t token_begin,
                             std::int32_t token_domain, const SamplingRowDesc* rows,
                             const Tensor& drafts, const Tensor& proposal_candidate_ids,
                             const Tensor& proposal_probs, const Tensor& current_extents,
                             const Tensor& base_positions, const Tensor& step_nonces,
                             const ShardedPenaltyTable& penalties,
                             const ShardedGrammarMaskTable& masks, const Tensor& summaries,
                             const Tensor& tail_flags, Tensor& licensed_tokens,
                             Tensor& licensed_counts, const LogprobOutputs& logprobs,
                             const ExecutionView& exec);

// Seed sharded output_bits + saturating uint16 output_counts for one penalty_slot from shard-filtered
// local token IDs (used on preemption recompute / PD handoff). Each ID must be in [0, shard_rows).
void seed_sharded_output_penalties(const Tensor& local_token_ids, std::int32_t penalty_slot,
                                   const ShardedPenaltyTable& penalties, const ExecutionView& exec);

// Pointer-free SamplingRowDesc + ShardedGrammarMaskTable overloads for draft/proposal ops.
void markov_logits_candidates(const Tensor& base_logits, const Tensor& markov_embed,
                              const Weight& markov_head, std::int32_t token_begin,
                              std::int32_t token_domain, const SamplingRowDesc* rows,
                              const ShardedGrammarMaskTable& masks, const Tensor& drafts,
                              std::int32_t step_index, const Tensor& live_rows,
                              CandidateFormat format, Tensor& out, WorkspaceArena& workspace,
                              const ExecutionView& exec);

void markov_logits_candidates(const Tensor& base_logits, const Tensor& prev_tokens,
                              const Weight& markov_embed_table, const Weight& markov_head,
                              std::int32_t token_begin, std::int32_t token_domain,
                              const SamplingRowDesc* rows, const ShardedGrammarMaskTable& masks,
                              const Tensor& drafts, std::int32_t step_index,
                              const Tensor& live_rows, CandidateFormat format, Tensor& out,
                              Tensor* markov_embed_out, WorkspaceArena& workspace,
                              const ExecutionView& exec);

void sample_proposal_candidates(const Tensor& keys, CandidateFormat format,
                                const SamplingRowDesc* rows, const Tensor& base_positions,
                                const Tensor& step_nonces, std::int32_t step_index,
                                const Tensor& live_rows, Tensor& drafts,
                                Tensor& proposal_candidate_ids, Tensor& proposal_probs,
                                const ExecutionView& exec);

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingRowDesc* rows, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec);

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingRowDesc* rows,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec);

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingRowDesc* rows, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows,
                             WorkspaceArena& workspace, const ExecutionView& exec);

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingRowDesc* rows,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows,
                             WorkspaceArena& workspace, const ExecutionView& exec);

} // namespace ninfer::ops
