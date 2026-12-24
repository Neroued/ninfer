#pragma once

#include "bench_audit.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "common/target_hardware.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::ops::bench {

[[maybe_unused]] static __global__ void
fill_bf16_uniform_kernel(__nv_bfloat16* __restrict__ dst, std::size_t n, std::uint64_t seed,
                         float lo, float hi) {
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

[[maybe_unused]] static __global__ void
fill_f32_uniform_kernel(float* __restrict__ dst, std::size_t n, std::uint64_t seed, float lo,
                        float hi) {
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

// Stream coalesced vectors with independent accumulators. The direct probe uses a
// block checksum. Eviction only needs one observable store per warp.
inline constexpr unsigned kReadThreads = 256;

template <bool WarpSink = false>
static __global__ void l2_flush_read_kernel(const uint4* __restrict__ buf, std::size_t n,
                                            unsigned* __restrict__ sink) {
    const unsigned tid = threadIdx.x;
    const unsigned g = blockIdx.x * kReadThreads + tid;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kReadThreads;
    uint4 acc{};
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * kReadThreads;
    for (; i + 7 * stride + kReadThreads <= n; i += 8 * stride) {
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const auto v = buf[i + j * stride + tid];
            acc.x ^= v.x;
            acc.y ^= v.y;
            acc.z ^= v.z;
            acc.w ^= v.w;
        }
    }
    for (; i + tid < n; i += stride) {
        const auto v = buf[i + tid];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    unsigned sum = acc.x ^ acc.y ^ acc.z ^ acc.w;
    for (int offset = warpSize / 2; offset; offset >>= 1) {
        sum ^= __shfl_xor_sync(0xffffffffU, sum, offset, warpSize);
    }
    if constexpr (WarpSink) {
        if (!(tid % warpSize)) sink[g / warpSize] = sum;
    } else {
        __shared__ unsigned partial[kReadThreads / 32];
        if (!(tid % warpSize)) partial[tid / warpSize] = sum;
        __syncthreads();
        if (tid == 0) {
            for (unsigned w = 1; w < kReadThreads / warpSize; ++w) sum ^= partial[w];
            sink[blockIdx.x] = sum;
        }
    }
}

// Portable register-only clock conditioning kernel (touches neither inputs nor L2 flush buffer).
static __global__ void condition_clocks_kernel(std::uint64_t target_cycles,
                                               float* __restrict__ sink) {
    const auto start = static_cast<std::uint64_t>(clock64());
    float x          = static_cast<float>(threadIdx.x + 1U);
    while (static_cast<std::uint64_t>(clock64()) - start < target_cycles) {
#pragma unroll
        for (int i = 0; i < 16; ++i) { x = fmaf(x, 1.000001F, 0.000001F); }
    }
    if (sink && blockIdx.x == 0 && threadIdx.x == 0 && x == -1.0F) { *sink = x; }
}

static __global__ void graph_gap_noop_kernel(std::uint32_t* __restrict__ sink, std::uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { *sink = val; }
}

struct NoopRestore {
    void operator()() const noexcept {}
};

// Authoritative RAII L2 eviction & live-bandwidth calibration context shared across all bench/ops/.
class L2FlushContext {
public:
    static constexpr std::size_t kMinUsableBytes     = 1025ULL * sizeof(uint4);
    static constexpr std::size_t kHostCacheEvictBytes = 128ULL << 20;

    explicit L2FlushContext(const DeviceContext& dev, std::size_t requested_bytes = 0)
        : device_id_(dev.device_id()), sm_count_(std::max(1, dev.multiprocessor_count())) {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_id_) != cudaSuccess) {
            (void)cudaGetLastError();
            integrated = 0;
        }
        integrated_ = (integrated != 0);

        int attr_l2 = 0;
        if (cudaDeviceGetAttribute(&attr_l2, cudaDevAttrL2CacheSize, device_id_) != cudaSuccess) {
            (void)cudaGetLastError();
            attr_l2 = 0;
        }
        int clk_khz = 0;
        if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, device_id_) != cudaSuccess) {
            (void)cudaGetLastError();
            clk_khz = 1500000;
        }
        clock_khz_ = clk_khz > 0 ? static_cast<std::uint64_t>(clk_khz) : 1500000ULL;

        const auto& prof            = common::target_chip_profile(device_id_);
        const std::size_t dev_l2    = std::max<std::size_t>(
            attr_l2 > 0 ? static_cast<std::size_t>(attr_l2) : 0ULL, prof.l2_bytes);
        plan_ = plan_l2_flush(dev_l2, requested_bytes);
        if (plan_.flush_bytes < kMinUsableBytes) {
            throw std::invalid_argument(
                "L2FlushContext: requested flush_bytes is smaller than minimum usable buffer size");
        }
        if (plan_.under_recommended) {
            std::fprintf(stderr,
                         "[WARN] L2FlushContext: flush=%zu MiB (%.2fx of %.1f MiB L2) < 2.0x L2; "
                         "LLC eviction may be incomplete.\n",
                         plan_.flush_bytes >> 20, plan_.l2_multiplier,
                         static_cast<double>(plan_.device_l2_bytes) / (1024.0 * 1024.0));
        }
        const auto vecs = plan_.flush_bytes / sizeof(uint4);
        blocks_ = static_cast<unsigned>(std::min<std::size_t>(
            (vecs + 32 * kReadThreads - 1) / (32 * kReadThreads), 256U * sm_count_));
        buf_ = DeviceBuffer(device_id_, plan_.flush_bytes);
        sink_ = DeviceBuffer(device_id_, blocks_ * (kReadThreads / 32) * sizeof(unsigned));
        const auto stream = ninfer::cuda_stream_of(dev.compute_view());
        fill_f32_uniform_kernel<<<1024, 256, 0, stream>>>(
            reinterpret_cast<float*>(buf_.data()), plan_.flush_bytes / sizeof(float),
            0x4c324576ULL, -1.0F, 1.0F);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    [[nodiscard]] const FlushPlan& plan() const noexcept { return plan_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return plan_.flush_bytes; }
    [[nodiscard]] std::size_t device_l2_bytes() const noexcept { return plan_.device_l2_bytes; }
    [[nodiscard]] double l2_multiplier() const noexcept { return plan_.l2_multiplier; }
    [[nodiscard]] double live_read_gbs() const noexcept { return live_read_gbs_; }
    [[nodiscard]] int sm_count() const noexcept { return sm_count_; }

    void validate_ready() const {
        validate_cold_flush_storage(buf_.data(), plan_.flush_bytes, kMinUsableBytes);
    }

    // On unified-memory integrated GPUs (e.g., GB10 / DGX Spark), freshly uploaded or initialized
    // <=32 MiB buffers can stay warm in coherent CPU/system caches even after GPU L2 eviction.
    // Sweep a 128 MiB host buffer once per shape before warmup/sampling (no-op on discrete GPUs).
    void evict_host_cache_once() const {
        if (!integrated_) { return; }
        constexpr std::size_t kWords = kHostCacheEvictBytes / sizeof(std::uint64_t);
        if (host_evict_.empty()) { host_evict_.resize(kWords, 0ULL); }
        volatile std::uint64_t* vp = host_evict_.data();
        std::uint64_t acc          = host_evict_sink_ + 1ULL;
        for (std::size_t i = 0; i < kWords; i += 8) {
            const std::uint64_t v = vp[i] + acc;
            vp[i]                 = v;
            acc ^= v;
        }
        host_evict_sink_ = acc;
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }

    // Evicts LLC (both persisting lines and regular lines). Never silently no-ops.
    void evict(cudaStream_t stream) const {
        validate_ready();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (const auto err = cudaCtxResetPersistingL2Cache();
            err != cudaSuccess && err != cudaErrorNotSupported) {
            CUDA_CHECK(err);
        } else if (err == cudaErrorNotSupported) {
            (void)cudaGetLastError();
        }
        read_all(stream);
        CUDA_CHECK(cudaGetLastError());
    }

    void condition_clocks(cudaStream_t stream, std::uint32_t us) const {
        if (us == 0U) { return; }
        const std::uint64_t cycles = (clock_khz_ * static_cast<std::uint64_t>(us)) / 1000ULL;
        const unsigned blocks      = static_cast<unsigned>(std::max(1, sm_count_ * 2));
        condition_clocks_kernel<<<blocks, 256, 0, stream>>>(cycles, nullptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // Wakes GPU clocks out of idle P-states AND calibrates live sustained DRAM read bandwidth on
    // this exact GPU at its current clock / overclock state (reusing the wake sweep at ~0 extra cost).
    double wake_clocks(const DeviceContext& dev, int min_ms = 350) {
        validate_ready();
        const auto wake_stream = ninfer::cuda_stream_of(dev.compute_view());
        const auto t_start     = std::chrono::steady_clock::now();
        do {
            for (int wi = 0; wi < 16; ++wi) {
                read_all(wake_stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(wake_stream));
        } while (std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t_start)
                     .count() < min_ms);

        // Only calibrate live DRAM read bandwidth when the flush buffer exceeds 2x LLC;
        // a smaller explicit override fits in LLC and would measure cache bandwidth instead.
        if (plan_.under_recommended) {
            live_read_gbs_ = 0.0;
            return live_read_gbs_;
        }

        return calibrate_read(buf_, wake_stream);
    }

    // A benchmark may already have a larger, non-compressible streaming operand.
    // Calibrate on that footprint without resizing or warming the eviction buffer.
    double calibrate_read(const DeviceBuffer& input, cudaStream_t stream) {
        if (input.size() < 2 * plan_.device_l2_bytes) {
            throw std::invalid_argument("read calibration requires at least twice the LLC capacity");
        }
        // Back-to-back full sweeps amortize event/launch latency.
        cudaEvent_t ev_a = nullptr, ev_b = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev_a));
        CUDA_CHECK(cudaEventCreate(&ev_b));
        constexpr int kCalibPasses = 5;
        constexpr int kSweeps = 4;
        std::vector<double> pass_gbs;
        pass_gbs.reserve(kCalibPasses);
        const double read_bytes =
            kSweeps * static_cast<double>(input.size() / sizeof(uint4) * sizeof(uint4));
        for (int p = 0; p < kCalibPasses; ++p) {
            CUDA_CHECK(cudaEventRecord(ev_a, stream));
            for (int j = 0; j < kSweeps; ++j) read_all(stream, input);
            CUDA_CHECK(cudaEventRecord(ev_b, stream));
            CUDA_CHECK(cudaEventSynchronize(ev_b));
            float ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_a, ev_b));
            if (ms > 0.0F) { pass_gbs.push_back((read_bytes / 1e9) / (static_cast<double>(ms) * 1e-3)); }
        }
        CUDA_CHECK(cudaEventDestroy(ev_a));
        CUDA_CHECK(cudaEventDestroy(ev_b));
        if (!pass_gbs.empty()) {
            std::sort(pass_gbs.begin(), pass_gbs.end());
            live_read_gbs_ = pass_gbs[pass_gbs.size() / 2];
        }
        return live_read_gbs_;
    }

private:
    int device_id_            = 0;
    int sm_count_             = 1;
    std::uint64_t clock_khz_  = 1500000ULL;
    FlushPlan plan_{};
    void read_all(cudaStream_t stream) const { read_all(stream, buf_); }
    void read_all(cudaStream_t stream, const DeviceBuffer& input) const {
        l2_flush_read_kernel<true><<<blocks_, kReadThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(input.data()), input.size() / sizeof(uint4),
            reinterpret_cast<unsigned*>(sink_.data()));
    }

    unsigned blocks_ = 0;
    mutable DeviceBuffer buf_, sink_;
    double live_read_gbs_                         = 0.0;
    bool integrated_                              = false;
    mutable std::vector<std::uint64_t> host_evict_;
    mutable std::uint64_t host_evict_sink_        = 0;
};

[[nodiscard]] inline HardwareRoofline detect_roofline(const DeviceContext& dev,
                                                      const L2FlushContext* flush = nullptr) {
    const auto& hw = common::target_chip_profile(dev.device_id());
    return HardwareRoofline{
        .name                = hw.name,
        .l2_bytes            = flush ? flush->device_l2_bytes() : hw.l2_bytes,
        .dram_spec_gbs       = hw.dram_spec_gbps > 0.0 ? hw.dram_spec_gbps : hw.hbm_bw_gbps,
        .sustained_read_gbs  = hw.hbm_bw_gbps,
        .sustained_write_gbs = hw.hbm_write_bw_gbps,
        .live_read_gbs       = flush ? flush->live_read_gbs() : 0.0,
        .bf16_f32_tflops     = hw.bf16_tflops,
        .fp8_f16_tflops      = hw.fp8_tflops,
        .fp8_f32_tflops      = hw.fp8_tflops,
        .mxfp8_f32_tflops    = hw.mxfp8_tflops,
        .nvfp4_f32_tflops    = hw.fp4_tflops,
        .int8_tflops         = hw.int8_tflops,
    };
}

// Reusable single-capture Graph runner supporting cross-parameter replay (e.g. L=512..1M) and
// interleaved ABBA sampling without bypassing L2FlushContext.
class CapturedGraphRunner {
public:
    CapturedGraphRunner() = default;
    CapturedGraphRunner(const CapturedGraphRunner&) = delete;
    CapturedGraphRunner& operator=(const CapturedGraphRunner&) = delete;

    CapturedGraphRunner(CapturedGraphRunner&& other) noexcept
        : stream_(other.stream_), cfg_(other.cfg_),
          ev_start_(std::exchange(other.ev_start_, nullptr)),
          ev_stop_(std::exchange(other.ev_stop_, nullptr)),
          graph_(std::exchange(other.graph_, nullptr)),
          graph_exec_(std::exchange(other.graph_exec_, nullptr)),
          kernel_nodes_(other.kernel_nodes_), replicas_(std::move(other.replicas_)) {}

    CapturedGraphRunner& operator=(CapturedGraphRunner&& other) noexcept {
        if (this != &other) {
            destroy();
            stream_       = other.stream_;
            cfg_          = other.cfg_;
            ev_start_     = std::exchange(other.ev_start_, nullptr);
            ev_stop_      = std::exchange(other.ev_stop_, nullptr);
            graph_        = std::exchange(other.graph_, nullptr);
            graph_exec_   = std::exchange(other.graph_exec_, nullptr);
            kernel_nodes_ = other.kernel_nodes_;
            replicas_     = std::move(other.replicas_);
        }
        return *this;
    }

    ~CapturedGraphRunner() { destroy(); }

    // Reuse the primed buffers across independent captures. Each instance
    // owns its own timing events and executable graph.
    template <class LaunchFn>
    [[nodiscard]] static CapturedGraphRunner capture_replicas(const DeviceContext& dev,
                                                              const MeasureConfig& cfg,
                                                              LaunchFn&& launch, int count) {
        auto first = capture(dev, cfg, launch);
        for (int i = 1; i < count; ++i) first.replicas_.push_back(capture(dev, cfg, launch, false));
        return first;
    }

    [[nodiscard]] const CapturedGraphRunner& replica(int i) const {
        return i == 0 ? *this : replicas_[i - 1];
    }

    template <class LaunchFn>
    [[nodiscard]] static CapturedGraphRunner capture(const DeviceContext& dev,
                                                     const MeasureConfig& cfg, LaunchFn&& launch,
                                                     bool prime = true) {
        validate_unindexed_measure_config(cfg);
        if (cfg.timing == TimingMode::Eager) {
            throw std::invalid_argument(
                "CapturedGraphRunner::capture requires TimingMode::GraphBody or GraphLaunch");
        }
        CapturedGraphRunner r;
        r.stream_ = ninfer::cuda_stream_of(dev.compute_view());
        r.cfg_    = cfg;
        CUDA_CHECK(cudaEventCreate(&r.ev_start_));
        CUDA_CHECK(cudaEventCreate(&r.ev_stop_));

        // Uncaptured prime run so lazy plan/driver init finishes prior to capture.
        if (prime) {
            launch();
            CUDA_CHECK(cudaStreamSynchronize(r.stream_));
        }

        CUDA_CHECK(cudaStreamBeginCapture(r.stream_, cudaStreamCaptureModeThreadLocal));
        if (cfg.timing == TimingMode::GraphBody) {
            CUDA_CHECK(cudaEventRecordWithFlags(r.ev_start_, r.stream_, cudaEventRecordExternal));
        }
        for (int b = 0; b < cfg.calls_per_sample; ++b) { launch(); }
        if (cfg.timing == TimingMode::GraphBody) {
            CUDA_CHECK(cudaEventRecordWithFlags(r.ev_stop_, r.stream_, cudaEventRecordExternal));
        }
        CUDA_CHECK(cudaStreamEndCapture(r.stream_, &r.graph_));
        std::size_t total_nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(r.graph_, nullptr, &total_nodes));
        r.kernel_nodes_ = (cfg.timing == TimingMode::GraphBody && total_nodes >= 2)
                              ? (total_nodes - 2)
                              : total_nodes;
        CUDA_CHECK(cudaGraphInstantiate(&r.graph_exec_, r.graph_, nullptr, nullptr, 0));
        return r;
    }

    template <class RestoreFn = NoopRestore>
    [[nodiscard]] double sample_once(const L2FlushContext& flush, RestoreFn&& restore = {}) const {
        if (cfg_.cache == CacheProtocol::ColdPerCall) { flush.validate_ready(); }
        restore();
        if (cfg_.condition_us > 0U) { flush.condition_clocks(stream_, cfg_.condition_us); }
        if (cfg_.cache == CacheProtocol::ColdPerCall) { flush.evict(stream_); }

        if (cfg_.timing == TimingMode::GraphBody) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
        } else {
            CUDA_CHECK(cudaEventRecord(ev_start_, stream_));
            CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
            CUDA_CHECK(cudaEventRecord(ev_stop_, stream_));
        }
        CUDA_CHECK(cudaEventSynchronize(ev_stop_));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start_, ev_stop_));
        return (static_cast<double>(ms) * 1000.0) / static_cast<double>(cfg_.calls_per_sample);
    }

    template <class RestoreFn = NoopRestore>
    [[nodiscard]] TimingStats run_samples(const L2FlushContext& flush,
                                          RestoreFn&& restore = {}) const {
        if (cfg_.cache == CacheProtocol::ColdPerCall) {
            flush.validate_ready();
            flush.evict_host_cache_once();
        }
        const int warm = std::max(cfg_.warmup, 3);
        for (int i = 0; i < warm; ++i) { (void)sample_once(flush, restore); }
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(cfg_.repeat));
        for (int i = 0; i < cfg_.repeat; ++i) { samples.push_back(sample_once(flush, restore)); }
        return summarize_samples(samples);
    }

    // Borrowed until destruction. Inspect launch resources outside timing.
    [[nodiscard]] cudaGraph_t graph() const noexcept { return graph_; }
    [[nodiscard]] std::size_t kernel_node_count() const noexcept { return kernel_nodes_; }
    [[nodiscard]] const MeasureConfig& config() const noexcept { return cfg_; }

    static TimingStats summarize_samples(std::vector<double>& samples) {
        std::sort(samples.begin(), samples.end());
        TimingStats s{};
        if (samples.empty()) { return s; }
        s.min_us    = samples.front();
        s.median_us = samples[samples.size() / 2];
        s.p95_us    = samples[std::min(samples.size() - 1, (samples.size() * 95) / 100)];
        return s;
    }

private:
    void destroy() noexcept {
        if (graph_exec_) {
            (void)cudaGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        if (graph_) {
            (void)cudaGraphDestroy(graph_);
            graph_ = nullptr;
        }
        if (ev_start_) {
            (void)cudaEventDestroy(ev_start_);
            ev_start_ = nullptr;
        }
        if (ev_stop_) {
            (void)cudaEventDestroy(ev_stop_);
            ev_stop_ = nullptr;
        }
    }

    cudaStream_t stream_       = nullptr;
    MeasureConfig cfg_{};
    cudaEvent_t ev_start_      = nullptr;
    cudaEvent_t ev_stop_       = nullptr;
    cudaGraph_t graph_         = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    std::size_t kernel_nodes_  = 0;
    std::vector<CapturedGraphRunner> replicas_;
};

template <class LaunchFn, class RestoreFn = NoopRestore>
[[nodiscard]] inline TimingStats measure_op(const DeviceContext& dev, const MeasureConfig& cfg,
                                            const L2FlushContext& flush, LaunchFn&& launch,
                                            RestoreFn&& restore = {}) {
    validate_unindexed_measure_config(cfg);
    if (cfg.cache == CacheProtocol::ColdPerCall) { flush.validate_ready(); }

    if (cfg.timing != TimingMode::Eager) {
        auto runner = CapturedGraphRunner::capture(dev, cfg, std::forward<LaunchFn>(launch));
        return runner.run_samples(flush, std::forward<RestoreFn>(restore));
    }

    const auto stream    = ninfer::cuda_stream_of(dev.compute_view());
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    if (cfg.cache == CacheProtocol::ColdPerCall) { flush.evict_host_cache_once(); }
    const int warm = std::max(cfg.warmup, 3);
    for (int i = 0; i < warm; ++i) {
        restore();
        if (cfg.condition_us > 0U) { flush.condition_clocks(stream, cfg.condition_us); }
        if (cfg.cache == CacheProtocol::ColdPerCall) { flush.evict(stream); }
        launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(cfg.repeat));
    for (int i = 0; i < cfg.repeat; ++i) {
        restore();
        if (cfg.condition_us > 0U) { flush.condition_clocks(stream, cfg.condition_us); }
        if (cfg.cache == CacheProtocol::ColdPerCall) { flush.evict(stream); }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        launch();
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    return CapturedGraphRunner::summarize_samples(samples);
}

// Interleaved A/B/B/A paired comparison using two pre-captured runners to cancel clock drift.
template <class RestoreFn = NoopRestore>
[[nodiscard]] inline std::pair<TimingStats, TimingStats>
measure_paired_interleaved(const CapturedGraphRunner& a, const CapturedGraphRunner& b,
                           const L2FlushContext& flush, int warmup, int repeat,
                           RestoreFn&& restore = {}) {
    std::vector<double> sa, sb;
    sa.reserve(static_cast<std::size_t>(repeat));
    sb.reserve(static_cast<std::size_t>(repeat));
    if (a.config().cache == CacheProtocol::ColdPerCall ||
        b.config().cache == CacheProtocol::ColdPerCall) {
        flush.evict_host_cache_once();
    }
    const int w = std::max(warmup, 3);
    for (int j = -w; j < repeat; ++j) {
        const bool b_first = ((j & 1) != 0);
        if (!b_first) {
            const double ta = a.sample_once(flush, restore);
            const double tb = b.sample_once(flush, restore);
            if (j >= 0) { sa.push_back(ta); sb.push_back(tb); }
        } else {
            const double tb = b.sample_once(flush, restore);
            const double ta = a.sample_once(flush, restore);
            if (j >= 0) { sa.push_back(ta); sb.push_back(tb); }
        }
    }
    return {CapturedGraphRunner::summarize_samples(sa),
            CapturedGraphRunner::summarize_samples(sb)};
}

// Measures graph-internal back-to-back empty kernel gap (explicitly WarmUpperBound).
[[nodiscard]] inline double measure_graph_kernel_gap_us(const DeviceContext& dev,
                                                        const L2FlushContext& flush,
                                                        int chain_len = 256) {
    DeviceBuffer sink_buf(dev.device_id(), sizeof(std::uint32_t));
    auto* sink        = reinterpret_cast<std::uint32_t*>(sink_buf.data());
    const auto stream = ninfer::cuda_stream_of(dev.compute_view());
    std::uint32_t seq = 0;
    const MeasureConfig cfg{
        .cache            = CacheProtocol::WarmUpperBound,
        .timing           = TimingMode::GraphBody,
        .warmup           = 5,
        .repeat           = 20,
        .calls_per_sample = std::max(1, chain_len),
    };
    const auto st = measure_op(dev, cfg, flush, [&]() {
        graph_gap_noop_kernel<<<1, 32, 0, stream>>>(sink, seq++);
    });
    return st.median_us;
}

inline void print_audit_footer(const L2FlushContext& flush, const MeasureConfig& cfg,
                               const HardwareRoofline& hw, const AuditSummary& audit) {
    std::printf(
        "[BENCH_AUDIT] protocol=%s%s%s timing=%s calls=%d flush=%zuMiB(%.1fx L2) "
        "live_read=%.1fGB/s profile_read=%.1fGB/s points=%zu check_over_live_bw=%zu\n",
        protocol_name(cfg.cache), cfg.cache == CacheProtocol::WarmUpperBound ? " " : "",
        warm_marker(cfg.cache), timing_name(cfg.timing), cfg.calls_per_sample,
        flush.bytes() >> 20, flush.l2_multiplier(), hw.live_read_gbs, hw.sustained_read_gbs,
        audit.points, audit.over_live_bw_hits);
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
