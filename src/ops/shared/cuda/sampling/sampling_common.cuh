#pragma once

#include "common/base/operands.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/sampling.h"

#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sampling_detail {

__device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float scaled_score_difference(float value, float maximum,
                                                         float temperature) {
    const float diff = value - maximum;
    if (diff == -CUDART_INF_F && isfinite(value)) {
        return static_cast<float>((static_cast<double>(value) - static_cast<double>(maximum)) /
                                  static_cast<double>(temperature));
    }
    return diff / temperature;
}

inline void check_live_rows(const Tensor& live, int batch, std::int32_t dev, const char* op) {
    if (!live.data) { return; }
    common::check_contiguous_dtype(live, DType::I32, "live_rows", dev, op, false);
    if (live.ne[0] != batch || live.numel() != batch) {
        throw std::invalid_argument(std::string(op) + ": live_rows shape mismatch");
    }
}

} // namespace ninfer::ops::sampling_detail
