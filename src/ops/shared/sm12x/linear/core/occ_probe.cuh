#pragma once

#include "cuda_bridge.h"
#include "shared/sm12x/linear/core/registry.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x {

// Initialization only. Resolve the actual function for each reachable variant
// independently, including the small-K steps below the shared memory cliff.
template<class Resolve>
OccLadder probe_occ_ladder(std::span<const Variant> variants, std::span<const int> k_steps,
                            Resolve resolve) {
    OccLadder ladder;
    for (auto v : variants) {
        for (int k : k_steps) {
            const auto [kernel, threads, smem] = resolve(v,k);
            cudaFuncAttributes attr{};
            CUDA_CHECK(cudaFuncGetAttributes(&attr,kernel));
            if (smem > 48*1024) {
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            }
            int blocks = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,threads,smem));
            ladder.steps.push_back({v,k,blocks,static_cast<int>(attr.sharedSizeBytes),smem});
        }
    }
    return ladder;
}

// Direct dot products may specialize the final K tile independently of T.
// Bind both launch variants once, using the same K step as the kernel.
template<class Schedule, std::size_t N, class Resolve>
OccLadder probe_direct_ladder(const std::array<Variant, N>& base, std::span<const int> k_steps,
                              Resolve resolve) {
    std::array<Variant, 2 * N> variants{};
    for (std::size_t i = 0; i < N; ++i) {
        variants[i] = variants[i + N] = base[i];
        variants[i + N].partial_k = true;
    }
    auto ladder = probe_occ_ladder(variants, k_steps, resolve);
    ladder.k_tile = Schedule::kBlockK;
    return ladder;
}

struct HwOccInfo {
    std::int32_t max_blocks_per_sm = 0;
    std::int32_t warps_per_cta     = 0;
    std::int32_t dynamic_smem      = 0;
    bool probed                    = false;
};

// Single definition lives in sm12x_launch.cpp (no cross-TU inline thread_local quirks).
HwOccInfo*& tls_occ_probe() noexcept;

struct OccProbeScope {
    HwOccInfo* prev = nullptr;
    explicit OccProbeScope(HwOccInfo* dst) noexcept : prev(tls_occ_probe()) {
        tls_occ_probe() = dst;
    }
    ~OccProbeScope() noexcept { tls_occ_probe() = prev; }
    OccProbeScope(const OccProbeScope&)            = delete;
    OccProbeScope& operator=(const OccProbeScope&) = delete;
};

[[nodiscard]] inline bool occ_probe_active() noexcept {
    return tls_occ_probe() != nullptr;
}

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
        .probed            = true,
    };
}

template <class KernelFn>
[[nodiscard]] inline bool maybe_capture_occ(KernelFn kernel, int threads,
                                            int dynamic_smem) noexcept {
    if (HwOccInfo* dst = tls_occ_probe()) [[unlikely]] {
        *dst = query_cuda_kernel_occ(kernel, threads, dynamic_smem);
        return true;
    }
    return false;
}

} // namespace ninfer::ops::sm12x
