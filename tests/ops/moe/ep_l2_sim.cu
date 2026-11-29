#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ninfer::test::moe_ep {

namespace {

__global__ void sim_varlen_copy_kernel(const std::byte* src_base,
                                       const std::uint64_t* src_offset_dev, std::byte* dst_base,
                                       const std::uint64_t* src_bytes_dev,
                                       std::uint64_t* dst_bytes_dev) {
    const std::uint64_t bytes = *src_bytes_dev;
    if (blockIdx.x == 0 && threadIdx.x == 0 && dst_bytes_dev) *dst_bytes_dev = bytes;
    if (bytes == 0) return;
    const std::byte* src = src_base + (src_offset_dev ? *src_offset_dev : 0U);
    const std::size_t idx    = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < bytes; i += stride) dst_base[i] = src[i];
}

} // namespace

void launch_sim_varlen_copy(const void* src_base, const std::uint64_t* src_offset_dev,
                            void* dst_base, const std::uint64_t* src_bytes_dev,
                            std::uint64_t* dst_bytes_dev, cudaStream_t stream) {
    sim_varlen_copy_kernel<<<32, 256, 0, stream>>>(
        static_cast<const std::byte*>(src_base), src_offset_dev,
        static_cast<std::byte*>(dst_base), src_bytes_dev, dst_bytes_dev);
}

} // namespace ninfer::test::moe_ep
