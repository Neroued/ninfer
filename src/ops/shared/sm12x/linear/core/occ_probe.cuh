#pragma once

#include "cuda_bridge.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x {

struct HwOccInfo {
    std::int32_t max_blocks_per_sm = 0;
    std::int32_t warps_per_cta     = 0;
    std::int32_t dynamic_smem      = 0;
};

template <class KernelFn>
[[nodiscard]] inline HwOccInfo query_cuda_kernel_occ(KernelFn kernel, int threads,
                                                     int dynamic_smem) noexcept {
    if (dynamic_smem > 48 * 1024) {
        (void)cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   dynamic_smem);
    }
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, kernel, threads, static_cast<std::size_t>(dynamic_smem)) != cudaSuccess ||
        occ <= 0) {
        occ = 1;
    }
    return HwOccInfo{
        .max_blocks_per_sm = std::clamp<std::int32_t>(occ, 1, 16),
        .warps_per_cta     = std::max<std::int32_t>(1, threads / 32),
        .dynamic_smem      = std::max<std::int32_t>(0, dynamic_smem),
    };
}

} // namespace ninfer::ops::sm12x
