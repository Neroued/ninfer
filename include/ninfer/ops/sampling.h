#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Counter-based RNG subkey. Distinct purposes keep draws at the same logical position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDFlash2Proposal       = 5,
};

// Borrowed round operand. Positions are contiguous packed vocabulary masks; null disables it.
// Empty support is permitted only where the consuming Op defines it. Speculative acceptance
// requires a legal token at each consumed position; callers carry dead-end status separately
// and supply safe filler for dead/unreachable positions.
struct SamplingMask {
    const std::uint32_t* words = nullptr;
    std::int32_t stride        = 0;
};

// Device-resident sampling parameters and operands. token_counts is an optional device I32
// [token_domain] committed generated-token occurrence-count array used by both penalties.
struct SamplingConfig {
    float temperature       = 0.0f; // <= 0 => greedy argmax over allowed tokens
    std::int32_t top_k      = 20;   // runtime contract is [1,20]; Op defensively caps otherwise
    float top_p             = 1.0f; // >= 1 => disabled
    float min_p             = 0.0f; // <= 0 => disabled
    float presence_penalty  = 0.0f;
    float frequency_penalty = 0.0f;
    unsigned long long seed = 0;
    const std::int32_t* token_counts = nullptr; // device [token_domain] i32, or null
    SamplingMask mask;
};

// Candidate words are stored as I64 but ordered and communicated as unsigned 64-bit integers.
// For finite adjusted score x (signed zero canonicalized), let b be its FP32 bits and
// u = signbit(b) ? ~b : (b ^ 0x80000000). The key is (U64(u)<<32) | (UINT_MAX-global_id).
// Larger keys win; equal scores prefer the smaller ID. Zero denotes no candidate.
// MAX combines greedy keys; concatenating sorted Top-20 lists preserves global Top-20.
// KeysWithLse appends one trailing word per column holding the FP32 bits of
// log(sum exp((adjusted_score - shard_max) / tau)) in its low 32 bits (high 32 bits zero),
// where tau is the positive configured temperature or one.
enum class CandidateFormat : std::uint8_t {
    Keys,
    KeysWithLse,
};

// Caller-owned transient capacity for vocabulary_candidates() over all column counts in
// [1, max_columns]. candidates must be 1 or 20. Invalid profiles throw; a legal single-tile
// route returns zero.
[[nodiscard]] std::size_t vocabulary_candidates_workspace_capacity_bytes(
    std::int32_t physical_rows, std::int64_t max_columns, std::int32_t candidates,
    CandidateFormat format = CandidateFormat::Keys);

/**
 * Sole O(V) vocabulary reduction Op. Selects local vocabulary candidates from contiguous BF16
 * logits [V,T,B]. Local row v has global ID token_begin+v; only IDs < token_domain participate.
 * token_begin>=0, token_domain>0, V,T,B>0.
 *
 * Output `out` is contiguous I64 [W,T,B], where W = K + (format == KeysWithLse ? 1 : 0) and
 * K is 1 or 20.
 *
 * `configs` is either nullptr (raw greedy mode: requires K=1 and empty `drafts`, applies no
 * penalties or mask, and uses tau=1 for KeysWithLse) or Device SamplingConfig[B] (whose counts
 * and masks retain GLOBAL vocabulary indexing and remain read-only). When `configs` is non-null,
 * K=1 promises greedy configs; K=20 supports mixed greedy and stochastic rows (a greedy row
 * emits only its best key). Adjusted scores use:
 *
 *   adjusted_v = float(logits[v,t,b])
 *                - presence_penalty * (c_v > 0)
 *                - frequency_penalty * c_v
 *
 * where c_v = token_counts[v] (or 0 if null) plus occurrences of v in drafts[0:t,b].
 * Mask positions use column t regardless of whether drafts are present.
 *
 * `valid_columns` is empty for dense execution (all T columns active) or contiguous Device
 * I32 [B] with 0<=n[b]<=T. Only t<n[b] is consumed. Optional `drafts` is empty or strided
 * Device I32 [D,B] (D>=1, positive aligned non-overlapping strides) supplying the penalty
 * overlay drafts[0:t,b] for column t (n[b]<=min(T,D+1)). Missing candidates, locally empty
 * masks, padding IDs and inactive columns produce zero words. Inactive columns read neither
 * logits, configs, draft values nor referenced mask/count storage.
 *
 * All tensors belong to execution.device(); `out` overlaps no input, config or referenced
 * storage. Workspace is caller-owned, disjoint from operands, and sized for at least T*B
 * columns. No persistent state is modified.
 */
void vocabulary_candidates(const Tensor& logits, std::int32_t token_begin,
                           std::int32_t token_domain, const SamplingConfig* configs,
                           const Tensor& valid_columns, const Tensor& drafts,
                           CandidateFormat format, Tensor& out, MemoryArena& workspace,
                           CudaExecutionView execution);

/**
 * Sample one global token ID per request row from gathered disjoint vocabulary candidates
 * `candidates` I64 [W,1,B,R], R=1..16, B>=1, where W = K + (top1_probabilities.data ? 1 : 0)
 * and K is 1 or 20. Each rank list is descending and zero-padded.
 *
 * `configs` is either nullptr (raw greedy mode: requires K=1, ignores `logical_positions` and
 * `purpose`, uses tau=1 for probability readout) or Device SamplingConfig[B]. For non-null
 * `configs`, `logical_positions` is contiguous Device I32 [B], K=1 promises greedy configs,
 * and stochastic rows apply global Top-K (capped at 20), min_p, top_p, renormalization, and
 * counter-based RNG key (configs[b].seed, logical_positions[b], purpose).
 *
 * Output `output` is contiguous Device I32 [B] holding the global ID, or -1 when all ranks
 * have empty support. When `top1_probabilities` is non-empty, it must be contiguous Device
 * FP32 [B] and receives the full-domain pre-filter top-1 softmax probability (or 0 for inactive
 * rows or empty global support); when empty, Keys-only records are consumed.
 *
 * `live_rows` is empty for dense rows or contiguous Device I32 [B] with values 0/1. An inactive
 * row writes zero to `output` (and `top1_probabilities` if present) without reading candidates,
 * configs or positions. Outputs are disjoint from each other and from all inputs/configs.
 * No workspace or hidden allocation.
 */
void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, std::int32_t purpose,
                                  Tensor& output, Tensor top1_probabilities,
                                  const Tensor& live_rows, CudaExecutionView execution);

/**
 * Greedy-draft speculative acceptance from gathered keys I64 [K,W,B,R]. W=2..16; K in {1,20},
 * R=1..16, B>=1. `drafts` is strided Device I32 [D,B], D>=1 (positive aligned non-overlapping
 * strides). Live `current_extents` are contiguous Device I32 [B] in [0,min(W-1,D)]. Only
 * columns 0..current_extents[b] are consumed; candidates already include each column's
 * preceding draft penalty overlay.
 *
 * Greedy rows accept matching target IDs. Stochastic rows use the one-hot proposal law:
 * accept draft j with probability p_j(draft_j), sample normalized p_j with draft_j removed
 * on first rejection, otherwise sample the bonus column. RNG uses base_positions[b]+j+1 with
 * kSamplePurposeSpeculative{Accept,Correction,Bonus}. Each consumed column must have nonempty
 * global support.
 *
 * Writes contiguous I32 `licensed_tokens` [W,B] (accepted prefix, correction/bonus, then zeros)
 * and `licensed_counts` [B] (= accepted + 1). `live_rows` is empty or contiguous I32 [B] (0/1);
 * inactive rows write zeros without reading inputs. Outputs are disjoint and overlap no inputs
 * or configs. No workspace, allocation or persistent state effects.
 */
void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const Tensor& live_rows,
                                  CudaExecutionView execution);

/**
 * Sparse-proposal acceptance from gathered target keys I64 [K,W,B,R], following the
 * key/filter/storage contract of accept_vocabulary_candidates. `candidate_ids` I32 [16,D,B]
 * and `proposal_q` FP32 [16,D,B] (D=1..15) describe the conditional proposal distribution
 * actually used for each draft prefix. The 16 candidates are contiguous; each tensor has
 * independent positive, aligned, non-overlapping column and row strides.
 *
 * For positive-temperature rows: accept with min(1, p(draft)/q(draft)), and on first rejection
 * draw from normalize(max(p-q, 0)) aligned by global ID (falling back to p if FP32 rounding
 * leaves zero residual mass). Full acceptance draws the bonus from p. Greedy rows ignore IDs/q
 * and accept matching target IDs. Only columns <= current_extents[b] participate, and IDs/q are
 * read only for positive-temperature columns < current_extents[b]. No workspace or allocation.
 */
void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const Tensor& live_rows,
                                         CudaExecutionView execution);

// Adds every id in the contiguous non-empty I32 token_ids vector to the contiguous I32
// [token_domain] committed count array. IDs must be in [0,token_domain).
void increment_token_counts(const Tensor& token_ids, Tensor& token_counts,
                            CudaExecutionView execution);

// Adds the first valid_columns[b] IDs from I32 token_ids [T,B] to count slot slots[b] in
// I32 token_counts [V,S]. T,V,S,B>0; valid_columns/slots are contiguous I32 [B].
// 0<=valid_columns[b]<=T; live rows have slots[b] in [0,S). IDs are in [0,V), and counts
// remain representable in I32. A zero-length row reads neither IDs nor its slot. Repeated IDs
// or slots add all occurrences atomically. Inputs are contiguous; counts has contiguous
// vocabulary entries and a non-overlapping, naturally aligned slot stride. All storage belongs
// to execution.device(); counts overlaps no input. No workspace or allocation.
void increment_token_counts_batch(const Tensor& token_ids, const Tensor& valid_columns,
                                  const Tensor& slots, Tensor& token_counts,
                                  CudaExecutionView execution);

} // namespace ninfer::ops
