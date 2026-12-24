#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/csa2.h"

namespace ninfer::ops::sm12x_attn::csa2 {

void run_csa2_attention_batched(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                                const Csa2TempSwaBuffer& temp_swa,
                                const Csa2CompressedTrackBinding* compressed_track,
                                const Csa2IndexerSelection* selected, const Tensor& positions,
                                const Tensor& valid_columns, const Tensor& table_rows,
                                Csa2Geometry geometry, const Csa2KvFormat& kv_format,
                                WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                                Csa2AttentionOptions opts, int sm_count);

void run_csa2_attention_ragged(const Tensor& query, const Csa2SwaRingStateView& before_swa,
                               const Csa2TempSwaBuffer& temp_swa,
                               const Csa2CompressedTrackBinding* compressed_track,
                               const Csa2IndexerSelection* selected, const RaggedBatchView& batch,
                               Csa2Geometry geometry, const Csa2KvFormat& kv_format,
                               WorkspaceArena& workspace, Tensor& out, const ExecutionView& exec,
                               Csa2AttentionOptions opts, int sm_count);

} // namespace ninfer::ops::sm12x_attn::csa2
