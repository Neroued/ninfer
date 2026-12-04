#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

[[nodiscard]] bool fp8_linear_uses_a8(std::int32_t output_rows, std::int32_t input_rows,
                                      LinearPolicy policy, std::int32_t min_tokens,
                                      std::int32_t max_tokens);

[[nodiscard]] std::size_t fp8_linear_partial_capacity_bytes(std::int32_t output_rows,
                                                            std::int32_t input_rows,
                                                            LinearPolicy policy,
                                                            std::int32_t min_tokens,
                                                            std::int32_t max_tokens);

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  MemoryArena* workspace, cudaStream_t stream);

void fp8_dispatch_prequantized(std::int32_t tokens, const Weight& weight, Tensor& out,
                               LinearPolicy policy, Fp8A8Workspace scratch, cudaStream_t stream);

} // namespace ninfer::ops::detail
