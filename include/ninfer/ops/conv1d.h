#pragma once

#include "ninfer/core/tensor.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

struct Conv1dOptions {
    std::int32_t stride    = 1;
    std::int32_t pad_left  = 0;
    std::int32_t pad_right = 0;
    std::int32_t dilation  = 1;
};

// General dense 1D convolution with optional bias and asymmetric zero padding.
// Supports DType::BF16 and DType::FP32 (all non-empty tensors must share the same dtype).
//
// Column-major tensor shapes (matches PyTorch Conv1d weights with zero transpose):
//   input:  contiguous Device [C_in, T_in]
//   weight: contiguous Device [K, C_in, C_out]  (PyTorch [C_out, C_in, K])
//   bias:   empty or contiguous Device [C_out]
//   out:    contiguous Device [C_out, T_out]    (disjoint from input)
// where T_out = (T_in + pad_left + pad_right - dilation * (K - 1) - 1) / stride + 1.
void conv1d(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
            const Conv1dOptions& opts, const ExecutionView& exec);

} // namespace ninfer::ops
