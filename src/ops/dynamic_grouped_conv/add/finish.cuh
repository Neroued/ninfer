#pragma once

#include "ops/dynamic_grouped_conv/operands.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail::dynamic_grouped_conv::add {

template <int Hidden>
__device__ __forceinline__ void finish_value(int row, int col, int width, float current,
                                             float previous, const __nv_bfloat16* base,
                                             const __nv_bfloat16* delta, __nv_bfloat16* residual) {
    constexpr int groups = Hidden / kGroupWidth;
    const auto index     = std::int64_t(col) * Hidden + row;
    const auto di        = std::int64_t(col) * kTaps * groups + row / kGroupWidth;
    float value = fmaf(__bfloat162float(base[2 * Hidden + row]) + __bfloat162float(delta[di]),
                       current, __bfloat162float(residual[index]));
    if (col % width != 0)
        value =
            fmaf(__bfloat162float(base[3 * Hidden + row]) + __bfloat162float(delta[di + groups]),
                 previous, value);
    residual[index] = __float2bfloat16_rn(value);
}

} // namespace ninfer::ops::detail::dynamic_grouped_conv::add
