#pragma once

#include "qwen4/execution/text.h"

namespace ninfer::models::qwen4 {

[[nodiscard]] std::size_t ple_workspace_bytes(const TextConfig&, const PleLayerWeights&, int tokens,
                                              int batch);

void run_ple(const TextConfig&, const Qwen4ContextLayout&, const PleLayerWeights&,
             const HcWeights& next, const TextBatch&, const ops::StateImageBatchView&,
             const Tensor& ids, const Tensor& embedding, const ParallelCommBindings&,
             const ops::PleConvRecordWindowView* records, ResidualContinuation&, WorkspaceArena&,
             const ExecutionView&);

void fold_ple(const TextConfig&, const Qwen4ContextLayout&, const ops::StateImageBatchView&,
              const Qwen4ReplayRecords&, const Tensor& commit_columns, const ExecutionView&);

} // namespace ninfer::models::qwen4
