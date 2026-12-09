#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace ninfer::pdl {

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream            = nullptr;

    // Callers pass grid/block extents as plain int or unsigned; aggregate
    // initialization into dim3/unsigned members is a narrowing conversion that
    // MSVC rejects (C2397/C2398). Mixed arithmetic overloads absorb the caller
    // side expressions without touching call sites.
    constexpr LaunchConfig(dim3 g, dim3 b, std::size_t smem, cudaStream_t s) noexcept
        : grid(g), block(b), dynamic_smem_bytes(smem), stream(s) {}
    constexpr LaunchConfig(int g, int b, std::size_t smem, cudaStream_t s) noexcept
        : grid(static_cast<unsigned>(g)), block(static_cast<unsigned>(b)), dynamic_smem_bytes(smem),
          stream(s) {}
    constexpr LaunchConfig(unsigned g, unsigned b, std::size_t smem, cudaStream_t s) noexcept
        : grid(g), block(b), dynamic_smem_bytes(smem), stream(s) {}
    constexpr LaunchConfig(int g, unsigned b, std::size_t smem, cudaStream_t s) noexcept
        : grid(static_cast<unsigned>(g)), block(b), dynamic_smem_bytes(smem), stream(s) {}
    constexpr LaunchConfig(unsigned g, int b, std::size_t smem, cudaStream_t s) noexcept
        : grid(g), block(static_cast<unsigned>(b)), dynamic_smem_bytes(smem), stream(s) {}
    constexpr LaunchConfig(int g, dim3 b, std::size_t smem, cudaStream_t s) noexcept
        : grid(static_cast<unsigned>(g)), block(b), dynamic_smem_bytes(smem), stream(s) {}
    constexpr LaunchConfig(dim3 g, int b, std::size_t smem, cudaStream_t s) noexcept
        : grid(g), block(static_cast<unsigned>(b)), dynamic_smem_bytes(smem), stream(s) {}
    constexpr LaunchConfig()            = default;
    constexpr LaunchConfig(const LaunchConfig&)            = default;
    constexpr LaunchConfig& operator=(const LaunchConfig&) = default;
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream. Every consumer control path that reads producer output must first call
// wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t config{};
    config.gridDim          = launch.grid;
    config.blockDim         = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream           = launch.stream;
    config.attrs            = &attribute;
    config.numAttrs         = 1;

    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but
// does not make producer writes visible to the consumer.
__device__ __forceinline__ void trigger_dependents() { cudaTriggerProgrammaticLaunchCompletion(); }

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() { cudaGridDependencySynchronize(); }

} // namespace ninfer::pdl
