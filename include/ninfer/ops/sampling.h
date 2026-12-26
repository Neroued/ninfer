#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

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

} // namespace ninfer::ops
