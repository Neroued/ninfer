#pragma once

#include "qwen4/execution/text.h"

namespace ninfer::models::qwen4 {

// The main stack and MTP have distinct paged tracks and tail fields.
struct QsaCache {
    ops::PagedKvTrackView kv, index;
    ops::QsaTailStateView tail;
    std::uint32_t layer = 0;
};

[[nodiscard]] std::size_t qsa_workspace_bytes(const TextConfig&, const QsaLayerWeights&,
                                              ops::AttentionKvFormat, int tokens, int batch);

// Supplying records writes only KV and replay data. Otherwise publish the new tail.
// History only computes K/V/index K, without selection, attention or output projection.
void run_qsa(const TextConfig&, const QsaLayerWeights&, const Tensor& input, const TextBatch&,
             const QsaCache&, ops::QsaRawRecordWriteView records, comm::CollectiveGroup* attn_tp,
             Tensor output, WorkspaceArena&, const ExecutionView&);
void run_qsa_history(const TextConfig&, const QsaLayerWeights&, const Tensor& input,
                     const TextBatch&, const QsaCache&, ops::QsaRawRecordWriteView records,
                     WorkspaceArena&, const ExecutionView&);

void fold_qsa(const ops::QsaTailStateView&, const ops::QsaRawRecordWriteView&,
              const Tensor& base_positions, const Tensor& valid_columns,
              const Tensor& commit_columns, const ExecutionView&);

} // namespace ninfer::models::qwen4
