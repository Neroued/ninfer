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

inline constexpr std::int32_t kSparseSpeculativeCandidates = 16;
inline constexpr std::int32_t kUnifiedShardSummaryCap      = 64;
inline constexpr std::int32_t kMaxTopLogprobs              = 20;
inline constexpr std::int32_t kMarkovProposalCandidates    = 20;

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
// Leave all tensors empty to disable.
// Shapes:
//   sample_from_summaries / local_exact_tail_sample:
//     sampled_logprobs: Device FP32 [B]
//     top_token_ids:    optional Device I32  [K_lp, B] (K_lp in [1, kMaxTopLogprobs])
//     top_logprobs:     optional Device FP32 [K_lp, B]
//   verify_accept_from_summaries / local_exact_tail_verify (W = D + 1):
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

// ============================================================================
// Unified Pointer-Free Sampling Pipeline & VTP-Sharded Penalties
// ============================================================================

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
    std::int32_t shard_begin     = 0;       // Global token ID for local row 0 (arbitrary offset; bitmaps are shard-local)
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
// Immediate no-op for all rows where tail_flags[b] == 0.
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
// Immediate no-op for all rows where tail_flags[0..extent, b] are all 0.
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

// ============================================================================
// Draft / Proposal Head Operators (Pointer-Free)
// ============================================================================

// Reduce R=1..16 disjoint Top-1 candidate keys I64 [1, 1, B, R] (produced by
// linear_candidates(CandidateKind::Top1) on MTP / DFlash1 draft heads) into global token IDs I32 [B].
// live_rows: empty or contiguous Device I32 [B] (0/1; inactive rows write 0 without reading keys).
void reduce_top1_candidates(const Tensor& candidates, const Tensor& live_rows, Tensor& output,
                            const ExecutionView& exec);

// DFlash2 conditional path reranker + sampler (16 candidates x K steps).
// Both replicated codebooks are [rows, 256] Weights with matching format and row
// count, rows >= token_domain. BF16 uses Contiguous. Q8_G32_FP16 uses RowSplit
// with signed int8 codes and a signed FP16 scale per 32 consecutive features.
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

// Markov Draft Head (DSpark)
// base_logits is a 2D [V_local, B] BF16/FP32 device tensor with contiguous dim 0 (nb[0] ==
// elem_bytes) and optional column stride (batch <= 1 || (nb[1] >= V_local * elem_bytes &&
// nb[1] % elem_bytes == 0)), allowing zero-copy strided step slices over [V_local, K, B].
[[nodiscard]] std::size_t markov_logits_candidates_workspace_capacity_bytes(
    std::int32_t physical_rows, std::int32_t max_batch, std::int32_t candidates,
    CandidateFormat format = CandidateFormat::Keys);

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

// step_drafts_out: empty or contiguous Device I32 [B] receiving the drawn token for step_index
// (0 for inactive rows, -1 for empty support), mirroring drafts[step_index, :].
void sample_proposal_candidates(const Tensor& keys, CandidateFormat format,
                                const SamplingRowDesc* rows, const Tensor& base_positions,
                                const Tensor& step_nonces, std::int32_t step_index,
                                const Tensor& live_rows, Tensor& drafts,
                                Tensor& proposal_candidate_ids, Tensor& proposal_probs,
                                Tensor step_drafts_out, const ExecutionView& exec);

void markov_confidence_head(const Tensor& hidden, const Tensor& markov_embeds, const Tensor& proj,
                            Tensor& out_confidence, const ExecutionView& exec);

} // namespace ninfer::ops
