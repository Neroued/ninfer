#pragma once

#include "models/qwen4/execution/parameters.h"

namespace ninfer::models::qwen4::execution {
void feed_forward(const Tensor&, const BlockParameters&, Tensor&, ops::MoeTokenValidity,
                  MemoryArena&, CudaExecutionView);
[[nodiscard]] std::size_t feed_forward_workspace_bytes(const BlockProfile&, int first, int last);
} // namespace ninfer::models::qwen4::execution
