#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

struct SamplingConfig;
struct SamplingRowDesc;
struct ShardedPenaltyTable;

struct CausalPairInputs {
    Tensor hidden;          // BF16 [D, W, B], 16B-aligned columns, D % 8 == 0
    Tensor previous_hidden; // BF16 [D, B]
    Tensor ids;             // I32 [W, B]
    Tensor positions;       // I32 [W, B]
    Tensor rope;            // Optional I32 [W, A, B], A in {1, 3}
    Tensor previous_rope;   // Optional I32 [A, B]
    Tensor prefix;          // Contiguous I32 [B]
    Tensor skip_first;      // Contiguous I32 [B] in {0, 1}
    Tensor rows;            // Optional contiguous I32 [C] in {-1} U [0, B)
};

struct CausalPairOutputs {
    Tensor hidden;    // BF16 [D, P, C]
    Tensor ids;       // I32 [P, C]
    Tensor positions; // I32 [P, C]
    Tensor lengths;   // Contiguous I32 [C]
    Tensor rope;      // Optional I32 [P, A, C]
};

void prepare_causal_pairs(const CausalPairInputs& input, const CausalPairOutputs& output,
                          const ExecutionView& exec);

struct RaggedCausalPairInputs {
    RaggedBatchView ragged{}; // cu_seqlens I32 [S_in + 1], num_seqs = S_in, total_tokens = N_in
    Tensor hidden;            // BF16 [D, N_in]
    Tensor previous_hidden;   // BF16 [D, B_prev]
    Tensor ids;               // I32 [N_in]
    Tensor positions;         // I32 [N_in]
    Tensor rope;              // Optional I32 [N_in, A], A in {1, 3}
    Tensor previous_rope;     // Optional I32 [A, B_prev]
    Tensor input_segments;    // Optional I32 [S_out] in [0, S_in)
    Tensor previous_rows;     // Optional I32 [S_out] in [0, B_prev)
    Tensor skip_first;        // Contiguous I32 [S_out] in {0, 1}
};

struct RaggedCausalPairOutputs {
    RaggedBatchView ragged{}; // cu_seqlens I32 [S_out + 1], num_seqs = S_out, total_tokens = N_out
    Tensor hidden;            // BF16 [D, N_out]
    Tensor ids;               // I32 [N_out]
    Tensor positions;         // I32 [N_out]
    Tensor rope;              // Optional I32 [N_out, A]
};

void prepare_causal_pairs(const RaggedCausalPairInputs& input,
                          const RaggedCausalPairOutputs& output, const ExecutionView& exec);

// Speculative target verification input preparation (arbitrary dynamic width W >= 2, D >= 1).
void prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                           const Tensor& base_positions, const Tensor& current_extents,
                           Tensor& verify_ids, Tensor& positions, const ExecutionView& exec);

void prepare_verify_ids(const Tensor& anchors, const Tensor& drafts, const Tensor& current_extents,
                        Tensor& verify_ids, const ExecutionView& exec);

// Autoregressive speculative round state advancement (supports arbitrary speculative depth K >= 1).
void prepare_autoregressive_round(const Tensor& verify_ids, const Tensor& next_anchors,
                                  const Tensor& accepted, const Tensor& updated_frontiers,
                                  const Tensor& remaining_budgets, const Tensor& licensed_counts,
                                  const Tensor& rope_deltas, Tensor& alignment_ids,
                                  Tensor& next_extents, Tensor& ar_positions,
                                  Tensor& ar_rope_positions, Tensor& ar_valid_columns,
                                  std::int32_t max_context, const ExecutionView& exec);

// Anchor-and-mask query block preparation (arbitrary width W >= 1, B >= 1).
void prepare_masked_block(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                          std::int32_t mask_id, Tensor& ids, Tensor& positions,
                          const ExecutionView& exec);

// Compact lane-owned BF16 prefix extraction with safe tail zeroing & position repeat.
void prepare_ragged_prefix(const Tensor& source, const Tensor& lanes, const Tensor& starts,
                           const Tensor& ends, Tensor& destination, Tensor& positions,
                           Tensor& counts, const ExecutionView& exec);

// Single-Graph double-slot lookahead cursor (Depth = 1) for Overlap=1 DecodeGraphSuite.
// Lives at a fixed Device address so ONE cudaGraphExec_t serves both even and odd steps.
struct alignas(16) LookaheadDeviceControl {
    std::uint32_t cursor       = 0; // Active slot in {0, 1}
    std::uint32_t step_counter = 0; // Monotonic published step counter
    std::uint32_t batch_rows   = 0;
    std::uint32_t max_context  = 0;
};
static_assert(sizeof(LookaheadDeviceControl) == 16);

void device_lookahead_init(LookaheadDeviceControl* ctrl, const std::int64_t* state_slot_a,
                           const std::int64_t* state_slot_b, std::int64_t* state_src_offsets,
                           std::int64_t* state_dst_offsets, std::uint32_t batch_rows,
                           std::uint32_t max_context, const ExecutionView& exec);

void device_lookahead_publish_and_advance(
    LookaheadDeviceControl* ctrl, const std::int32_t* sampled_ids, const std::int32_t* live_rows,
    const std::int64_t* state_slot_a, const std::int64_t* state_slot_b, std::int32_t* input_ids,
    std::int32_t* positions, std::int32_t* rope_positions, std::uint32_t rope_axes,
    std::int64_t* state_src_offsets, std::int64_t* state_dst_offsets, std::int32_t* egress_ids,
    std::uint32_t* egress_steps, std::uint32_t batch_rows, const ExecutionView& exec);


// Graph-safe Overlap=1 input resolution:
//   out_tokens[b] = use_gpu_prev[b] ? last_tokens_by_row[table_rows[b]] : host_tokens[b]
void resolve_prev_tokens(const Tensor& host_tokens, const Tensor& last_tokens_by_row,
                         const Tensor& table_rows, const Tensor& use_gpu_prev, Tensor& out_tokens,
                         const ExecutionView& exec);

// Graph-safe step token commit (Decode W=1 or SpeculativeVerify W>=2):
//   For each live row b (live_rows[b] != 0):
//     cnt = licensed_counts.data ? licensed_counts[b] : 1
//     last_tokens_by_row[table_rows[b]] = licensed_tokens[cnt - 1, b]
//     optional commit_col_out[b]   = cnt - 1 (inactive => -1)
//     optional accept_count_out[b] = max(0, cnt - 1) (inactive => 0)
//     optional token_counts[tok, table_rows[b]] += 1 for j in [0, cnt)
// When count_rows is supplied, update only rows with a bound penalty histogram.
void commit_row_tokens(const Tensor& licensed_tokens, const Tensor& licensed_counts,
                       const Tensor& table_rows, const Tensor& live_rows,
                       Tensor& last_tokens_by_row, Tensor token_counts, Tensor commit_col_out,
                       Tensor accept_count_out, const ExecutionView& exec,
                       const SamplingConfig* count_rows = nullptr);

// Graph-safe unified token commit + sharded penalty update (or cross-replica commit pack).
//   licensed_tokens:    contiguous Device I32 [W, B] (or [B] for W = 1)
//   licensed_counts:    empty (W = 1 => cnt = 1) or contiguous Device I32 [B] in [1, W]
//   table_rows:         contiguous Device I32 [B]
//   live_rows:          empty or contiguous Device I32 [B] (0/1)
//   rows:               optional Device SamplingRowDesc[B] (reads penalty_slot & kFlagHasOutputPen)
//   last_tokens_by_row: contiguous Device I32 [max_seqs]
//   penalties:          rank-local ShardedPenaltyTable (updated locally iff commit_record_out is empty)
//   commit_col_out:     optional Device I32 [B] (cnt - 1, inactive => -1)
//   accept_count_out:   optional Device I32 [B] (max(0, cnt - 1), inactive => 0)
//   commit_record_out:  optional Device I32 [W + 2, B] for VTP_replicas > 1 AllGather:
//                       record[:, b] = {tok[0..W-1], live ? cnt : 0, (has_pen ? penalty_slot : -1)}
//                       When non-empty, local penalties are deferred to update_sharded_penalties_from_gathered
//                       after AllGather so every rank updates all R peers uniformly without double-counting.
void commit_tokens_and_penalties(const Tensor& licensed_tokens, const Tensor& licensed_counts,
                                 const Tensor& table_rows, const Tensor& live_rows,
                                 const SamplingRowDesc* rows, Tensor& last_tokens_by_row,
                                 const ShardedPenaltyTable& penalties, Tensor commit_col_out,
                                 Tensor accept_count_out, Tensor commit_record_out,
                                 const ExecutionView& exec);

// Graph-safe cross-replica sharded penalty update after AllGather(commit_records).
//   gathered_records: contiguous Device I32 [W + 2, B, R] or [W + 2, B * R]
//   For each record with cnt > 0 and penalty_slot >= 0, sets penalties.output_bits[slot, lv] and
//   saturate-increments penalties.output_counts[slot, lv] (up to 65535) for each token in
//   [penalties.shard_begin, penalties.shard_begin + penalties.shard_rows).
void update_sharded_penalties_from_gathered(const Tensor& gathered_records,
                                            const ShardedPenaltyTable& penalties,
                                            const ExecutionView& exec);

} // namespace ninfer::ops
