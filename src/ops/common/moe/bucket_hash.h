#pragma once

#include <cstdint>

namespace ninfer::ops::common {

// Full-avalanche bijective Murmur3 finalizer shared bit-for-bit across CPU reference,
// L2 EPLB bucket partitioner, and all GPU kernels (CUDA SM12x / SM90 / SM100 / ivcore30).
// Immune to power-of-2 token strides (e.g. MTP5 W=6, DFlash2 W=4/8/16).
#if defined(__CUDACC__)
__host__ __device__
#endif
    [[nodiscard]] constexpr std::uint32_t
    moe_bucket32(std::uint32_t global_token, std::uint32_t expert_id) noexcept {
    std::uint32_t h = global_token * 0x9e3779b1U ^ expert_id * 0x85ebca77U;
    h ^= h >> 16;
    h *= 0x7feb352dU;
    h ^= h >> 15;
    h *= 0x846ca68bU;
    h ^= h >> 16;
    return h & 31U;
}

} // namespace ninfer::ops::common
