#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/residual/ple.h"
#include "common/residual/operands.h"
#include "common/target_hardware.h"

#include <cuda_runtime.h>
#include <span>

namespace ninfer::ops::sm12x::residual::ple {

void launch_ngram_embedding_lookup(const Tensor& token_ids, const Tensor* valid_columns,
                                   const RaggedBatchView* ragged, const PleTokenTailView& before,
                                   const NgramHashParameters& hash, std::int32_t eos,
                                   std::span<const PleTableShard> shards, Tensor& embedding,
                                   const common::ValidatedPleLookupOperands& v,
                                   const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_ple_gate(const PleProjectionView& projected, const Tensor& residual,
                     const PleGateParameters& parameters, const Tensor* valid_columns,
                     const RaggedBatchView* ragged, const Tensor& record_values,
                     const Tensor* record_offsets, Tensor& gated_value,
                     const common::ValidatedPleGateOperands& v,
                     const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                         const Tensor* valid_columns, const RaggedBatchView* ragged,
                         const PleConvStateView& before, const Tensor& current_values,
                         const Tensor* current_offsets, Tensor& updated_residual,
                         const PleConvNormOutput* norm,
                         const common::ValidatedPleConvOperands& v,
                         const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                              const PleGateParameters& parameters, const Tensor& kernel,
                              const Tensor& valid_columns, const PleConvStateView& before,
                              const PleConvRecordWindowView* record_dest,
                              const PleConvStateView* state_after, const Tensor* live_rows,
                              Tensor& updated_residual, const PleConvNormOutput* norm,
                              WorkspaceArena& workspace,
                              const common::ValidatedPleConvOperands& v,
                              const common::ChipHardwareProfile& hw, cudaStream_t stream);

void launch_ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                              const Tensor* accepted_columns, const RaggedBatchView* ragged,
                              const PleConvStateView& after, const Tensor* live_rows,
                              const common::ValidatedPleExtractOperands& v, cudaStream_t stream);

void launch_ple_token_tail_extract(const Tensor& token_ids, const Tensor& columns,
                                   const PleTokenTailView& before, std::int32_t eos,
                                   const PleTokenTailView& after, const Tensor* live_rows,
                                   const common::PleTokenTailExtractShape& shape, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::residual::ple
