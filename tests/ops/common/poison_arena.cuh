#pragma once

#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::test_poison {

inline constexpr std::uint16_t kBf16QuietNaN = 0x7FC0U;
inline constexpr std::uint32_t kF32QuietNaN  = 0x7FC00000U;
inline constexpr std::uint8_t kU8AllOnes     = 0xFFU;

namespace detail {

__global__ inline void fill_u16_pattern_kernel(std::uint16_t* dst, std::size_t count,
                                               std::uint16_t pattern) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = pattern;
    }
}

__global__ inline void fill_u32_pattern_kernel(std::uint32_t* dst, std::size_t count,
                                               std::uint32_t pattern) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = pattern;
    }
}

inline unsigned int launch_blocks(std::size_t count) noexcept {
    constexpr unsigned int kMaxBlocks = 4096U;
    const std::size_t needed          = (count + 255U) / 256U;
    return static_cast<unsigned int>(needed < kMaxBlocks ? needed : kMaxBlocks);
}

} // namespace detail

inline void poison_bf16_qnan(void* dev_ptr, std::size_t bytes, cudaStream_t stream = nullptr) {
    if (dev_ptr == nullptr || bytes == 0U) { return; }
    if ((bytes % sizeof(std::uint16_t)) != 0U) {
        throw std::invalid_argument("poison_bf16_qnan: byte count must be a multiple of 2");
    }
    const std::size_t count = bytes / sizeof(std::uint16_t);
    detail::fill_u16_pattern_kernel<<<detail::launch_blocks(count), 256U, 0, stream>>>(
        static_cast<std::uint16_t*>(dev_ptr), count, kBf16QuietNaN);
    CUDA_CHECK(cudaGetLastError());
}

inline void poison_bf16_qnan(DeviceBuffer& buf, cudaStream_t stream = nullptr) {
    poison_bf16_qnan(buf.data(), buf.size(), stream);
}

inline void poison_bf16_qnan(MemorySpan span, cudaStream_t stream = nullptr) {
    poison_bf16_qnan(span.data, span.bytes, stream);
}

inline void poison_f32_qnan(void* dev_ptr, std::size_t bytes, cudaStream_t stream = nullptr) {
    if (dev_ptr == nullptr || bytes == 0U) { return; }
    if ((bytes % sizeof(std::uint32_t)) != 0U) {
        throw std::invalid_argument("poison_f32_qnan: byte count must be a multiple of 4");
    }
    const std::size_t count = bytes / sizeof(std::uint32_t);
    detail::fill_u32_pattern_kernel<<<detail::launch_blocks(count), 256U, 0, stream>>>(
        static_cast<std::uint32_t*>(dev_ptr), count, kF32QuietNaN);
    CUDA_CHECK(cudaGetLastError());
}

inline void poison_f32_qnan(DeviceBuffer& buf, cudaStream_t stream = nullptr) {
    poison_f32_qnan(buf.data(), buf.size(), stream);
}

inline void poison_f32_qnan(MemorySpan span, cudaStream_t stream = nullptr) {
    poison_f32_qnan(span.data, span.bytes, stream);
}

inline void poison_u8_ff(void* dev_ptr, std::size_t bytes, cudaStream_t stream = nullptr) {
    if (dev_ptr == nullptr || bytes == 0U) { return; }
    CUDA_CHECK(cudaMemsetAsync(dev_ptr, static_cast<int>(kU8AllOnes), bytes, stream));
}

inline void poison_u8_ff(DeviceBuffer& buf, cudaStream_t stream = nullptr) {
    poison_u8_ff(buf.data(), buf.size(), stream);
}

inline void poison_u8_ff(MemorySpan span, cudaStream_t stream = nullptr) {
    poison_u8_ff(span.data, span.bytes, stream);
}

} // namespace ninfer::test_poison
