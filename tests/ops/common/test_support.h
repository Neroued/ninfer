#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ops/common/testing/linear/reference.h"
#include "ops/common/testing/prng.h"

#include <cuda_runtime.h>
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops::test_util {

// Synchronous H2D copy & memset ordered before kernels on non-blocking ExecutionView streams.
// Plain cudaMemcpy(H2D) from pageable memory returns after staging while DMA completes on stream 0,
// which does NOT synchronize with cudaStreamNonBlocking!
inline void h2d_sync(void* dst, const void* src, std::size_t bytes) {
    if (bytes == 0) { return; }
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

inline void memset_sync(void* dst, int value, std::size_t bytes) {
    if (bytes == 0) { return; }
    CUDA_CHECK(cudaMemset(dst, value, bytes));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

inline std::vector<std::uint16_t> make_host_bf16(std::size_t count, std::uint64_t seed,
                                                 float scale = 0.5F) {
    std::vector<std::uint16_t> v(count);
    for (std::size_t i = 0; i < count; ++i) {
        v[i] = common::float_to_bf16_bits_rn(uniform_f32(i, seed, -scale, scale));
    }
    return v;
}

inline std::vector<float> make_host_f32(std::size_t count, std::uint64_t seed,
                                        float scale = 0.5F) {
    std::vector<float> v(count);
    for (std::size_t i = 0; i < count; ++i) {
        v[i] = uniform_f32(i, seed, -scale, scale);
    }
    return v;
}

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

inline ErrorStats compare_bf16_vs_f64(const std::vector<std::uint16_t>& got,
                                      const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double max_abs         = 0.0;
    double diff_sq         = 0.0;
    double ref_sq          = 0.0;
    std::size_t non_finite = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(common::bf16_bits_to_float(got[i]));
        if (!std::isfinite(g)) {
            ++non_finite;
            continue;
        }
        const double r = ref[i];
        const double d = std::abs(g - r);
        max_abs        = std::max(max_abs, d);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    REQUIRE(non_finite == 0);
    const double rel = ref_sq > 1e-12 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return {max_abs, rel};
}

inline ErrorStats compare_f32_vs_f64(const std::vector<float>& got,
                                     const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double max_abs         = 0.0;
    double diff_sq         = 0.0;
    double ref_sq          = 0.0;
    std::size_t non_finite = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(g)) {
            ++non_finite;
            continue;
        }
        const double r = ref[i];
        const double d = std::abs(g - r);
        max_abs        = std::max(max_abs, d);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    REQUIRE(non_finite == 0);
    const double rel = ref_sq > 1e-12 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return {max_abs, rel};
}

struct CanaryDeviceBuffer {
    static constexpr std::size_t kGuardBytes = 4096;
    static constexpr std::uint8_t kPoison    = 0xA5U;
    DeviceBuffer backing;
    std::size_t payload_bytes = 0;

    CanaryDeviceBuffer(std::int32_t dev_id, std::size_t bytes)
        : backing(dev_id, bytes + 2 * kGuardBytes), payload_bytes(bytes) {
        CUDA_CHECK(cudaMemset(backing.data(), kPoison, bytes + 2 * kGuardBytes));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    MemorySpan span() noexcept {
        return backing.span().subspan(kGuardBytes, payload_bytes);
    }

    bool verify_guards() const {
        std::vector<std::uint8_t> pre(kGuardBytes), post(kGuardBytes);
        const auto* base = reinterpret_cast<const std::uint8_t*>(backing.data());
        CUDA_CHECK(cudaMemcpy(pre.data(), base, kGuardBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(post.data(), base + kGuardBytes + payload_bytes, kGuardBytes,
                              cudaMemcpyDeviceToHost));
        for (auto v : pre) {
            if (v != kPoison) { return false; }
        }
        for (auto v : post) {
            if (v != kPoison) { return false; }
        }
        return true;
    }
};

template <class LaunchFn>
inline void capture_and_replay_graph(cudaStream_t stream, LaunchFn&& fn) {
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    fn();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

} // namespace ninfer::ops::test_util
