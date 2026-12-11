#pragma once

#include "ninfer/core/tensor.h"

#include <cstdint>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::ops {

// ============================================================================
// Dynamic Grouped Two-Tap Convolution (DFlash2 attention_conv / mlp_conv)
//   For h = group_size * g + j, i in [0, W), b in [0, B), G = H / group_size:
//     y[h, i, b] = (base_kernel[h, 0, side] + delta[side_off + 0*G + g, i, b]) * x[h, i, b]
//                + I(i > 0) * (base_kernel[h, 1, side] + delta[side_off + 1*G + g, i, b]) * x[h, i-1, b]
//     out[h, i, b] = RN_BF16(y[h, i, b] + (residual ? residual[h, i, b] : 0))
//   Supports arbitrary H % group_size == 0, W >= 1, B >= 1, combined [4*G, W*B] or
//   pre-sliced [2*G, W*B] delta, optional residual (may exact-alias out), valid_columns,
//   PDL hardware overlap, 0 workspace, and CUDA Graph capture.
// ============================================================================
struct DynamicGroupedConvOptions {
    std::int32_t group_size     = 16;
    std::int32_t side           = 0;       // 0 = input side, 1 = output side
    const Tensor* residual      = nullptr; // Optional BF16 [H, W, B] (may exact-alias out)
    const Tensor* valid_columns = nullptr; // Optional Device I32 [B]
    bool pdl_dependent          = false;
};

void dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                          Tensor& out, const ExecutionView& exec,
                          DynamicGroupedConvOptions opts = {});

} // namespace ninfer::ops
