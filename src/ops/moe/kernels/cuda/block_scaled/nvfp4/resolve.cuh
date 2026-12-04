#pragma once

#include "core/weight_bank.h"

namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4 {

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float divisor;
};

template <bool Mapped = false>
__device__ __forceinline__ Matrix resolve(const ExpertMatrixDeviceView& matrix, int expert) {
    unsigned slot = expert;
    if constexpr (Mapped) {
        if (matrix.expert_indices) slot = matrix.expert_indices[expert];
        if (slot == UINT32_MAX) return {};
    }
    const auto offset = matrix.offsets ? matrix.offsets[expert] : 0;
    if constexpr (Mapped) {
        if (offset == kExpertAbsentOffset) return {};
    }
    return {reinterpret_cast<const std::uint8_t*>(matrix.codes) +
                (matrix.offsets ? offset : slot * matrix.code_stride),
            reinterpret_cast<const std::uint8_t*>(matrix.scales) +
                (matrix.offsets ? offset : slot * matrix.scale_stride),
            matrix.matrix_scales[slot * matrix.matrix_scale_stride]};
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4
