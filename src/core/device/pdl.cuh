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
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream when target PDL is enabled, or as a standard stream-ordered launch
// otherwise. Every consumer control path that reads producer output must first call
// wait_for_dependencies().
//
// Memory-qualification invariant for PDL consumer kernels:
//   - Never qualify pointers to producer-written buffers with `__restrict__`, and never read them
//     through `__ldg()` / `common::load_ldg()`. Those emit non-coherent `ld.global.nc`
//     (`LDG.E.CONSTANT`), whose PTX ISA contract asserts grid-lifetime immutability; `ptxas`
//     may legally hoist `LDG.E.CONSTANT` (and dependent pure arithmetic) ahead of `ACQBULK`
//     (`griddepcontrol.wait`), reading stale producer buffers under CUDA Graph programmatic edges.
//   - Truly static weights and inputs finalized before the PDL chain should keep `const __restrict__`
//     / `load_ldg()` so prologue prefetching continues to overlap ahead of `wait_for_dependencies()`.
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
#if defined(NINFER_HAS_PDL) && NINFER_HAS_PDL && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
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
#else
    kernel<<<launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream>>>(
        std::forward<CallArgs>(args)...);
    return cudaGetLastError();
#endif
}

__device__ __forceinline__ void trigger_dependents() {
#if defined(NINFER_HAS_PDL) && NINFER_HAS_PDL && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void wait_for_dependencies() {
#if defined(NINFER_HAS_PDL) && NINFER_HAS_PDL && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

} // namespace ninfer::pdl
