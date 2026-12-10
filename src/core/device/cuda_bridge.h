#pragma once

#include "ninfer/core/device.h"

#include <cuda_runtime.h>

namespace ninfer {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)

[[nodiscard]] inline cudaStream_t cuda_stream_of(const ExecutionView& view) noexcept {
    return static_cast<cudaStream_t>(view.native_stream());
}

[[nodiscard]] inline cudaStream_t cuda_stream_of(const DeviceStream& stream) noexcept {
    return static_cast<cudaStream_t>(stream.native_stream());
}

[[nodiscard]] inline cudaStream_t
cuda_stream_of(const DeviceContext& ctx, StreamDomain domain = StreamDomain::Compute) {
    return static_cast<cudaStream_t>(ctx.native_stream(domain));
}

[[nodiscard]] inline cudaEvent_t cuda_event_of(const CompletionEvent& ev) noexcept {
    return static_cast<cudaEvent_t>(ev.native_event());
}

} // namespace ninfer
