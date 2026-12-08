#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>

namespace ninfer {
class ExecutionView;
class WorkspaceArena;
} // namespace ninfer

namespace ninfer::ops {

// Exact target-token log-probabilities for each column c in [0, C):
//   output[c] = logits[target_ids[c], c] - log(sum_{r=0..valid_rows-1} exp(logits[r, c]))
// logits: contiguous Device BF16 or FP32 [physical_rows, C], 1 <= valid_rows <= physical_rows.
// target_ids: contiguous Device I32 [C] in [0, valid_rows).
// output: contiguous Device FP32 [C], disjoint from inputs.
void target_logprobs(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                     Tensor& output, const ExecutionView& exec);

// Workspace capacity for vocabulary_logprob_stats over 1..max_columns columns.
[[nodiscard]] std::size_t
vocabulary_logprob_stats_workspace_capacity_bytes(std::int32_t physical_rows,
                                                  std::int32_t max_columns);

// Shard-local sufficient statistics for distributed VocabTP target log-probabilities.
// logits: contiguous Device BF16 or FP32 [V, C]; local row v has global ID token_begin + v;
// only IDs < token_domain participate.
// target_ids: contiguous Device I32 [C] in [0, token_domain).
// stats: contiguous Device FP32 [3, C] = {max_logit, sum_exp_shifted, target_logit_if_owned_else_0}.
// Empty partition (token_begin >= token_domain) writes (-inf, 0, 0).
void vocabulary_logprob_stats(const Tensor& logits, const Tensor& target_ids,
                              std::int32_t token_begin, std::int32_t token_domain, Tensor& stats,
                              WorkspaceArena& workspace, const ExecutionView& exec);

// Combine gathered shard stats FP32 [3, C, R] (R in [1, 16]) into exact full-vocabulary FP32
// log-probabilities [C]: sum_r a_r - M - log(sum_r s_r * exp(m_r - M)), M = max_r m_r.
void reduce_vocabulary_logprobs(const Tensor& stats, Tensor& output, const ExecutionView& exec);

} // namespace ninfer::ops
