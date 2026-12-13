#pragma once

#include "qwen4/execution/text.h"

namespace ninfer::models::qwen4 {

[[nodiscard]] ops::LinearAttentionGeometry gdn_geometry(const TextConfig&,
                                                        const Qwen4ContextLayout&);
[[nodiscard]] std::size_t gdn_workspace_bytes(const TextConfig&, const Qwen4ContextLayout&,
                                              const GdnLayerWeights&, int tokens, int batch);

void run_gdn(const TextConfig&, const Qwen4ContextLayout&, const GdnLayerWeights&,
             const Tensor& input, const TextBatch&, const ops::StateImageBatchView&,
             std::uint32_t layer, const ops::LinearReplayRecordView* records,
             comm::CollectiveGroup* group, Tensor output, WorkspaceArena&, const ExecutionView&);

void fold_gdn(const Qwen4ContextLayout&, const ops::LinearReplayRecordView&,
              const ops::StateImageBatchView&, const Tensor& commit_columns, const ExecutionView&);

} // namespace ninfer::models::qwen4
