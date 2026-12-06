#pragma once

#include "models/qwen4/execution/batch.h"
#include "models/qwen4/execution/parameters.h"

namespace ninfer::models::qwen4::execution {

void ple(const Tensor& embedding, const TextConfig& c, const PleParameters&, const BatchView&,
         const ops::PleConvStateView& before, std::optional<ops::PleConvStateView> after,
         ops::PleConvRecordWindowView records, const HcParameters& next, Tensor& residual,
         Tensor& normalized, MemoryArena&, CudaExecutionView,
         const PackedPrefillState* packed = nullptr);

} // namespace ninfer::models::qwen4::execution
