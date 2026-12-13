#pragma once

#include "cuda_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace ninfer::ops::common {

// AlwaysDynamic is for kernels that declare extern shared storage at every size.
// Their static shared storage also counts against the default limit, so explicitly
// admit the requested dynamic capacity even when it alone fits within 48 KiB.
template <int Bytes, auto Kernel, bool AlwaysDynamic = false, bool MaxCarveout = false>
int prepare_shared(int dev) {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 48 * 1024 || (AlwaysDynamic && Bytes > 0)) {
        static std::atomic<std::uint64_t> configured_mask{0};
        const auto bit = static_cast<unsigned>(dev) < 64U ? std::uint64_t{1} << dev : 0;
        if ((configured_mask.load(std::memory_order_acquire) & bit) == 0) {
            static std::mutex configure;
            const std::lock_guard lock(configure);
            if ((configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
                CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
                if constexpr (MaxCarveout) {
                    CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    cudaSharedmemCarveoutMaxShared));
                }
                configured_mask.fetch_or(bit, std::memory_order_release);
            }
        }
        return Bytes;
    } else {
        return AlwaysDynamic ? Bytes : 0;
    }
}

inline int cached_sm_count(int dev) {
    if (static_cast<unsigned>(dev) < 64U) {
        static std::atomic<int> sm_counts[64]{};
        int count = sm_counts[dev].load(std::memory_order_relaxed);
        if (count > 0) { return count; }
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev));
        sm_counts[dev].store(count, std::memory_order_relaxed);
        return count;
    }
    int count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev));
    return count;
}

// Slice only when the selected kernel would exceed grid.y; this is not model chunking.
inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    if (tokens <= 0 || columns_per_block <= 0) {
        throw std::invalid_argument("token slicing requires positive dimensions");
    }
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset         = 0;
    while (offset < tokens) {
        const std::int32_t count = static_cast<std::int32_t>(
            std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

} // namespace ninfer::ops::common
