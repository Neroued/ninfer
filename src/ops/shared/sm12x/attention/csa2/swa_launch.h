#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/csa2.h"

namespace ninfer::ops::sm12x_attn::csa2 {

void run_swa_prepare_batched(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                             const RopeSpec& rope_spec, const Tensor& positions,
                             const Tensor& valid_columns, Csa2TempSwaBuffer& temp_swa,
                             const ExecutionView& exec);

void run_swa_prepare_ragged(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                            const RopeSpec& rope_spec, const RaggedBatchView& batch,
                            Csa2TempSwaBuffer& temp_swa, const ExecutionView& exec);

void run_swa_commit_batched(const Csa2SwaRingStateView& before_swa,
                            const Csa2TempSwaBuffer& temp_swa, const Tensor& positions,
                            const Tensor& accepted_columns, const Tensor& live_rows,
                            const Csa2SwaRingStateView& after_swa, const ExecutionView& exec);

void run_swa_commit_ragged(const Csa2SwaRingStateView& before_swa,
                           const Csa2TempSwaBuffer& temp_swa, const RaggedBatchView& batch,
                           const Csa2SwaRingStateView& after_swa, const ExecutionView& exec);

} // namespace ninfer::ops::sm12x_attn::csa2
