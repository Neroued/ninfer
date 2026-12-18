#pragma once

#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "common/target_hardware.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::bench {

[[maybe_unused]] static __global__ void fill_bf16_uniform_kernel(__nv_bfloat16* __restrict__ dst, std::size_t n,
                                                std::uint64_t seed, float lo, float hi) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t x = (i ^ (seed * 0x9e3779b97f4a7c15ULL)) + 0x9e3779b97f4a7c15ULL;
        x               = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x               = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x               = x ^ (x >> 31);
        const float u   = static_cast<float>(x >> 40) * (1.0F / 16777216.0F);
        dst[i]          = __float2bfloat16_rn(lo + (hi - lo) * u);
    }
}

[[maybe_unused]] static __global__ void fill_f32_uniform_kernel(float* __restrict__ dst, std::size_t n,
                                               std::uint64_t seed, float lo, float hi) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint64_t x = (i ^ (seed * 0x9e3779b97f4a7c15ULL)) + 0x9e3779b97f4a7c15ULL;
        x               = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x               = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x               = x ^ (x >> 31);
        const float u   = static_cast<float>(x >> 40) * (1.0F / 16777216.0F);
        dst[i]          = lo + (hi - lo) * u;
    }
}

static __global__ void l2_flush_read_kernel(const uint4* __restrict__ buf, std::size_t n,
                                            uint4* __restrict__ sink) {
    uint4 acc{0, 0, 0, 0};
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = buf[i];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    // Warp-size agnostic block XOR reduction (portable across 32-lane and 64-lane GPUs).
    __shared__ uint4 sm_buf[256];
    sm_buf[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const uint4 o = sm_buf[threadIdx.x + stride];
            sm_buf[threadIdx.x].x ^= o.x;
            sm_buf[threadIdx.x].y ^= o.y;
            sm_buf[threadIdx.x].z ^= o.z;
            sm_buf[threadIdx.x].w ^= o.w;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { sink[blockIdx.x] = sm_buf[0]; }
}

static __global__ void graph_gap_noop_kernel(std::uint32_t* __restrict__ sink, std::uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { *sink = val; }
}

struct TimingStats {
    double median_us = 0.0;
    double min_us    = 0.0;
    double p95_us    = 0.0;
};

struct HardwareRoofline {
    const char* name          = "unknown";
    double dram_spec_gbs      = 0.0;
    double sustained_read_gbs = 0.0;
    double bf16_f32_tflops    = 0.0;
    double fp8_f16_tflops     = 0.0;
    double fp8_f32_tflops     = 0.0;
    double mxfp8_f32_tflops   = 0.0;
    double nvfp4_f32_tflops   = 0.0;
    double int8_tflops        = 0.0;
};

inline HardwareRoofline detect_roofline(const DeviceContext& dev) {
    const auto& hw = common::target_chip_profile(dev.device_id());
    return HardwareRoofline{
        .name               = hw.name,
        .dram_spec_gbs      = hw.dram_spec_gbps > 0.0 ? hw.dram_spec_gbps : hw.hbm_bw_gbps,
        .sustained_read_gbs = hw.hbm_bw_gbps,
        .bf16_f32_tflops    = hw.bf16_tflops,
        .fp8_f16_tflops     = hw.fp8_tflops,
        .fp8_f32_tflops     = hw.fp8_tflops,
        .mxfp8_f32_tflops   = hw.mxfp8_tflops,
        .nvfp4_f32_tflops   = hw.fp4_tflops,
        .int8_tflops        = hw.int8_tflops,
    };
}

inline void wake_gpu_clocks(const DeviceContext& dev, std::uint64_t* flush_ptr,
                            std::size_t flush_bytes) {
    if (!flush_ptr || flush_bytes < 64) { return; }
    const auto wake_stream = ninfer::cuda_stream_of(dev.compute_view());
    constexpr std::size_t kSinkVecs = 1024;
    if (flush_bytes <= kSinkVecs * sizeof(uint4)) { return; }
    const auto* vec_base   = reinterpret_cast<const uint4*>(flush_ptr) + kSinkVecs;
    auto* sink             = reinterpret_cast<uint4*>(flush_ptr);
    const std::size_t vecs = (flush_bytes / sizeof(uint4)) - kSinkVecs;
    const auto t_start = std::chrono::steady_clock::now();
    do {
        for (int wi = 0; wi < 32; ++wi) {
            l2_flush_read_kernel<<<1024, 256, 0, wake_stream>>>(vec_base, vecs, sink);
        }
        CUDA_CHECK(cudaStreamSynchronize(wake_stream));
    } while (std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t_start)
                 .count() < 350);
}

template <class LaunchFn>
inline TimingStats measure_op(const DeviceContext& dev, bool use_graph, bool cold_cache,
                              int warmup, int repeat, std::size_t flush_bytes,
                              std::uint64_t* flush_buf, LaunchFn&& fn) {
    const auto stream          = ninfer::cuda_stream_of(dev.compute_view());
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    if (use_graph) {
        fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    }

    auto run_once = [&]() {
        if (use_graph) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        } else {
            fn();
        }
    };

    auto flush_l2 = [&]() {
        if (!cold_cache || !flush_buf || flush_bytes < 64) { return; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (const auto _l2_err = cudaCtxResetPersistingL2Cache(); _l2_err != cudaSuccess && _l2_err != cudaErrorNotSupported) { CUDA_CHECK(_l2_err); } else if (_l2_err == cudaErrorNotSupported) { (void)cudaGetLastError(); }
        constexpr std::size_t kSinkVecs = 1024;
        if (flush_bytes <= kSinkVecs * sizeof(uint4)) { return; }
        const auto* vec_base   = reinterpret_cast<const uint4*>(flush_buf) + kSinkVecs;
        auto* sink             = reinterpret_cast<uint4*>(flush_buf);
        const std::size_t vecs = (flush_bytes / sizeof(uint4)) - kSinkVecs;
        l2_flush_read_kernel<<<1024, 256, 0, stream>>>(vec_base, vecs, sink);
    };

    for (int i = 0; i < std::max(warmup, 3); ++i) {
        flush_l2();
        run_once();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeat));

    for (int i = 0; i < repeat; ++i) {
        flush_l2();
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        run_once();
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    if (graph_exec) { CUDA_CHECK(cudaGraphExecDestroy(graph_exec)); }
    if (graph) { CUDA_CHECK(cudaGraphDestroy(graph)); }

    std::sort(samples.begin(), samples.end());
    TimingStats s{};
    s.min_us    = samples.front();
    s.median_us = samples[samples.size() / 2];
    s.p95_us    = samples[std::min(samples.size() - 1, (samples.size() * 95) / 100)];
    return s;
}

template <class IndexedLaunchFn>
inline TimingStats measure_op_body_indexed(const DeviceContext& dev, bool use_graph, bool cold_cache,
                                           int warmup, int repeat, std::size_t flush_bytes,
                                           std::uint64_t* flush_buf, int graph_batch,
                                           IndexedLaunchFn&& fn) {
    const int batch = std::max(1, graph_batch);
    if (!use_graph) {
        return measure_op(dev, false, cold_cache, warmup, repeat, flush_bytes, flush_buf,
                          [&]() { fn(0); });
    }
    const auto stream          = ninfer::cuda_stream_of(dev.compute_view());
    cudaEvent_t ev_start       = nullptr;
    cudaEvent_t ev_stop        = nullptr;
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // One uncaptured warmup run so any lazy driver/plan init is done before capture.
    fn(0);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK(cudaEventRecordWithFlags(ev_start, stream, cudaEventRecordExternal));
    for (int b = 0; b < batch; ++b) { fn(b); }
    CUDA_CHECK(cudaEventRecordWithFlags(ev_stop, stream, cudaEventRecordExternal));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    auto flush_l2 = [&]() {
        if (!cold_cache || !flush_buf || flush_bytes < 64) { return; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (const auto _l2_err = cudaCtxResetPersistingL2Cache();
            _l2_err != cudaSuccess && _l2_err != cudaErrorNotSupported) {
            CUDA_CHECK(_l2_err);
        } else if (_l2_err == cudaErrorNotSupported) {
            (void)cudaGetLastError();
        }
        constexpr std::size_t kSinkVecs = 1024;
        if (flush_bytes <= kSinkVecs * sizeof(uint4)) { return; }
        const auto* vec_base   = reinterpret_cast<const uint4*>(flush_buf) + kSinkVecs;
        auto* sink             = reinterpret_cast<uint4*>(flush_buf);
        const std::size_t vecs = (flush_bytes / sizeof(uint4)) - kSinkVecs;
        l2_flush_read_kernel<<<1024, 256, 0, stream>>>(vec_base, vecs, sink);
    };

    for (int i = 0; i < std::max(warmup, 3); ++i) {
        flush_l2();
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeat));
    for (int i = 0; i < repeat; ++i) {
        flush_l2();
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(batch));
    }

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    std::sort(samples.begin(), samples.end());
    TimingStats s{};
    s.min_us    = samples.front();
    s.median_us = samples[samples.size() / 2];
    s.p95_us    = samples[std::min(samples.size() - 1, (samples.size() * 95) / 100)];
    return s;
}

template <class LaunchFn>
inline TimingStats measure_op_body(const DeviceContext& dev, bool use_graph, bool cold_cache,
                                   int warmup, int repeat, std::size_t flush_bytes,
                                   std::uint64_t* flush_buf, LaunchFn&& fn,
                                   int graph_batch = 1) {
    if (cold_cache && graph_batch > 1) {
        throw std::invalid_argument(
            "measure_op_body: cold_cache=true with graph_batch>1 reuses identical buffers in L2; "
            "use graph_batch=1 for per-call L2 eviction or measure_op_body_indexed with full buffer rotation");
    }
    return measure_op_body_indexed(dev, use_graph, cold_cache, warmup, repeat, flush_bytes,
                                   flush_buf, graph_batch, [&](int) { fn(); });
}

inline double measure_graph_kernel_gap_us(const DeviceContext& dev, int chain_len = 256) {
    DeviceBuffer sink_buf(dev.device_id(), sizeof(std::uint32_t));
    auto* sink = reinterpret_cast<std::uint32_t*>(sink_buf.data());
    const auto stream = ninfer::cuda_stream_of(dev.compute_view());
    const auto st = measure_op_body_indexed(
        dev, true, false, 5, 20, 0, nullptr, chain_len,
        [&](int b) { graph_gap_noop_kernel<<<1, 32, 0, stream>>>(sink, static_cast<std::uint32_t>(b)); });
    return st.median_us;
}

inline std::vector<std::int32_t> parse_tokens(const std::string& s) {
    if (s == "dense") {
        return {1,  2,  3,  4,  5,  6,  7,  8,  10, 12, 16,  20,  24,  32,  40, 48,
                56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 512, 768, 1024};
    }
    if (s == "decode") {
        return {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    }
    if (s == "full") {
        std::vector<std::int32_t> out;
        for (int t = 1; t <= 32; ++t) out.push_back(t);
        for (int t :
             {40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 512, 768, 1024}) {
            out.push_back(t);
        }
        return out;
    }
    std::vector<std::int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(std::stoi(item)); }
    }
    return out;
}

} // namespace ninfer::ops::bench
