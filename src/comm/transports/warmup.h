#pragma once

#include "cuda_bridge.h"
#include "ninfer/comm/collective.h"

#include <chrono>
#include <thread>

namespace ninfer::comm::detail {

// Abort before unwinding the caller's scratch buffers. A synchronizing free of a buffer
// behind an unmatched collective would otherwise block the very path that wakes the GPU.
template <class Enqueue>
void warmup_collectives(CollectiveGroup& group, cudaStream_t stream,
                        const std::shared_ptr<std::atomic<bool>>& stop, Enqueue enqueue) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    cudaEvent_t done{};
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    try {
        enqueue();
        CUDA_CHECK(cudaEventRecord(done, stream));
        for (;;) {
            const auto status = cudaEventQuery(done);
            group.check();
            if (stop && stop->load(std::memory_order_acquire)) {
                throw std::runtime_error("Collective warmup stopped");
            }
            if (status != cudaErrorNotReady) {
                CUDA_CHECK(status);
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Collective warmup timed out");
            }
            std::this_thread::yield();
        }
    } catch (...) {
        group.abort();
        (void)cudaEventDestroy(done);
        throw;
    }
    CUDA_CHECK(cudaEventDestroy(done));
}

} // namespace ninfer::comm::detail
