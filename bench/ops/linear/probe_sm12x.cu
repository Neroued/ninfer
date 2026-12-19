#include "backend.h"
#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_pool.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_pool.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <nvml.h>
#include <chrono>
#include <thread>
#include <dlfcn.h>
#include <set>
#include <iostream>
#include <iomanip>
#include <numeric>

namespace ninfer::ops::bench {
namespace {
using namespace sm12x;

class Clock {
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    nvmlDevice_t device{};

    template <class T>
    T symbol(const char* name) const {
        auto p = dlsym(lib, name);
        if (!p) throw std::runtime_error(name);
        return reinterpret_cast<T>(p);
    }

    decltype(&nvmlDeviceGetClockInfo) get{};
public:
    Clock() {
        if (!lib) throw std::runtime_error(dlerror());
        if (symbol<decltype(&nvmlInit_v2)>("nvmlInit_v2")() != NVML_SUCCESS)
            throw std::runtime_error("NVML initialization failed");
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::ostringstream uuid;
        uuid << "GPU-" << std::hex << std::setfill('0');
        for (int i = 0; i < 16; ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10) uuid << '-';
            uuid << std::setw(2) << unsigned(static_cast<unsigned char>(prop.uuid.bytes[i]));
        }
        if (symbol<decltype(&nvmlDeviceGetHandleByUUID)>("nvmlDeviceGetHandleByUUID")(
                uuid.str().c_str(), &device) != NVML_SUCCESS)
            throw std::runtime_error("NVML GPU UUID lookup failed");
        get = symbol<decltype(get)>("nvmlDeviceGetClockInfo");
    }

    ~Clock() {
        (void)symbol<decltype(&nvmlShutdown)>("nvmlShutdown")();
        dlclose(lib);
    }

    unsigned optional_mhz(nvmlClockType_t type) const noexcept {
        unsigned value = 0;
        if (get(device, type, &value) != NVML_SUCCESS) return 0;
        return value;
    }

    unsigned mhz(nvmlClockType_t type = NVML_CLOCK_SM) const {
        // A transient zero can occur at a telemetry refresh. Query again
        // outside the graph, never substitute a previous or nominal clock.
        for (int attempt = 0; attempt < 3; ++attempt) {
            if (attempt) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (const unsigned value = optional_mhz(type)) return value;
        }
        throw std::runtime_error("NVML SM clock unavailable");
    }
};

enum class Traffic { Read, Write, Copy, Mixed };

// Mixed streams read two vectors for every vector stored. XOR into independent
// accumulators so address traversal and the checksum are both observable.
template <Traffic Mode>
__global__ void stream_kernel(const uint4* src, uint4* dst, unsigned* checksum, unsigned* ids,
                              int count) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    // The saturation experiment fixes the number of CTAs. Divide whole
    // coalesced loads evenly and give each block one contiguous interval.
    const int width = blockDim.x;
    const int tiles = (count + width - 1) / width;
    const int share = tiles / int(gridDim.x);
    const int extra = tiles % int(gridDim.x);
    const int block = blockIdx.x;
    const int begin = (block * share + min(block, extra)) * width;
    const int end = min(count, begin + (share + (block < extra)) * width);
    if (!threadIdx.x) {
        unsigned id;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
        ids[blockIdx.x] = id;
    }
    uint4 sum{};
#pragma unroll 8
    for (int i = begin + threadIdx.x; i < end; i += width) {
        if constexpr (Mode == Traffic::Write) {
            const unsigned x = i * 2654435761u;
            dst[i]           = make_uint4(x, x ^ 0xb24d08d9u, ~x, x + 17u);
        } else {
            uint4 a = src[i];
            if constexpr (Mode == Traffic::Mixed) {
                const uint4 b = src[i + count];
                a.x ^= b.x;
                a.y ^= b.y;
                a.z ^= b.z;
                a.w ^= b.w;
            }
            if constexpr (Mode == Traffic::Read) {
                sum.x ^= a.x;
                sum.y ^= a.y;
                sum.z ^= a.z;
                sum.w ^= a.w;
            } else
                dst[i] = a;
        }
    }
    if constexpr (Mode == Traffic::Read) {
        unsigned v = sum.x ^ sum.y ^ sum.z ^ sum.w;
        for (int i = 16; i > 0; i >>= 1) v ^= __shfl_xor_sync(0xffffffff, v, i);
        if ((threadIdx.x & 31) == 0) checksum[tid / 32] = v;
    }
}

__device__ __forceinline__ unsigned long long timer_ns() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

template <int K, bool MeasureClock>
__global__ void peak_mma(float* sink, int loops, unsigned value, double* frequencies) {
    const auto ns0     = MeasureClock ? timer_ns() : 0;
    const auto cycles0 = MeasureClock ? clock64() : 0;
    float c[8][4]{};
    for (int i = 0; i < loops; ++i) {
#pragma unroll
        for (auto& x : c) {
            if constexpr (K == 16)
                common::mma_bf16(x[0], x[1], x[2], x[3], value, value, value, value, value, value);
            if constexpr (K == 32)
                common::mma_fp8_e4m3(x[0], x[1], x[2], x[3], value, value, value, value, value,
                                     value);
            if constexpr (K == 64)
                common::mma_nvfp4_e4m3(x[0], x[1], x[2], x[3], value, value, value, value, value,
                                       value, 0x38383838u, 0x38383838u);
        }
    }
    if constexpr (MeasureClock) {
        const auto cycles = clock64() - cycles0;
        const auto ns     = timer_ns() - ns0;
        if (threadIdx.x == 0) frequencies[blockIdx.x] = double(cycles) / double(ns);
    }
    float result = 0;
    for (auto& x : c)
        for (float y : x) result += y;
    sink[blockIdx.x * blockDim.x + threadIdx.x] = result;
}

template <int Bits>
__global__ void unpack(unsigned* sink, int loops, float scale) {
    unsigned tid   = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned accum = 0;
#pragma unroll 8
    for (int i = 0; i < loops; ++i) {
        unsigned v       = (tid + i) * 2654435761u;
        unsigned hi      = v ^ 0xa313e125u, out[4];
        const auto* high = reinterpret_cast<const std::uint8_t*>(&hi);
        if constexpr (Bits == 4) common::Q4MmaDecodeAtom::decode_eight(v, out);
        if constexpr (Bits == 5) common::Q5MmaDecodeAtom::decode_eight(v, high, scale, out);
        if constexpr (Bits == 6) common::Q6MmaDecodeAtom::decode_eight(v, high, scale, out);
        if constexpr (Bits == 8) {
            unsigned words[2] = {v, hi};
            const int4 z =
                common::int8_dequant_bf16x8(reinterpret_cast<const std::int8_t*>(words), scale);
            out[0] = z.x;
            out[1] = z.y;
            out[2] = z.z;
            out[3] = z.w;
        }
        accum += out[0] ^ out[1] ^ out[2] ^ out[3];
    }
    sink[tid] = accum;
}

// Both kernels have an independent prologue. The consumer waits before reading
// the producer's sink. Half a chip per grid leaves room for the overlap.
template <bool Consumer>
__global__ void overlap(float* dst, int iterations) {
    if constexpr (!Consumer) pdl::trigger_dependents();
    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    float x = float(i + 1);
    for (int j = 0; j < iterations; ++j) x = fmaf(x, 1.000001F, 0.00001F);
    if constexpr (Consumer) {
        pdl::wait_for_dependencies();
        dst[i] += x;
    } else
        dst[i] = x;
}

const Clock& monitor() {
    static const Clock clock;
    return clock;
}

struct Probe {
    DeviceContext& dev;
    L2FlushContext flush;
    cudaStream_t stream;
    int sm;
    std::ostringstream json;
    MeasureConfig cold{.cache            = CacheProtocol::ColdPerCall,
                       .timing           = TimingMode::GraphBody,
                       .warmup           = 2,
                       .repeat           = 7,
                       .calls_per_sample = 1};

    explicit Probe(DeviceContext& d)
        : dev(d), flush(d), stream(cuda_stream_of(d.compute_view())), sm(d.multiprocessor_count()) {
        (void)loaded_clock_mhz();
        flush.wake_clocks(dev, 1300);
        json << std::setprecision(12);
    }

    template <class F>
    double time(F f, bool warm = false, int calls = 1) {
        auto cfg = cold;
        if (warm) cfg.cache = CacheProtocol::WarmUpperBound;
        cfg.calls_per_sample = calls;
        return measure_op(dev, cfg, flush, f).median_us;
    }

    double memory() {
        constexpr int bytes               = 512 << 20;
        constexpr std::size_t write_bytes = 2ULL << 30;
        DeviceBuffer a(0, bytes), b(0, write_bytes), sink(0, 1 << 20), ids(0, 1 << 16);
        auto* src  = reinterpret_cast<uint4*>(a.data());
        auto* dst  = reinterpret_cast<uint4*>(b.data());
        auto* sums = reinterpret_cast<unsigned*>(sink.data());
        auto* sms  = reinterpret_cast<unsigned*>(ids.data());
        fill_f32_uniform_kernel<<<1024, 256, 0, stream>>>(reinterpret_cast<float*>(src), bytes / 4,
                                                          0xc341, -1.f, 1.f);
        CUDA_CHECK(cudaGetLastError());
        constexpr int threads = 512, shared = 64 << 10;
        CUDA_CHECK(cudaFuncSetAttribute(stream_kernel<Traffic::Read>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
        int occ = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, stream_kernel<Traffic::Read>,
                                                                 threads, shared));
        if (occ != 1) throw std::runtime_error("saturation probe requires one resident CTA");
        auto run = [&]<Traffic Mode>(int blocks, std::size_t size, bool single = false,
                                     bool hot = false) {
            constexpr int inputs  = Mode == Traffic::Mixed ? 2 : 1;
            constexpr int streams = Mode == Traffic::Copy ? 2 : Mode == Traffic::Mixed ? 3 : 1;
            const double us       = time(
                [&] {
                    stream_kernel<Mode><<<blocks, threads, single ? shared : 0, stream>>>(
                        src, dst, sums, sms, size / (inputs * sizeof(uint4)));
                    CUDA_CHECK(cudaGetLastError());
                },
                hot, hot ? 32 : 1);
            return double(size) * streams / inputs / (1e3 * us);
        };
        auto checksum = [&](int blocks) {
            std::vector<unsigned> v(blocks * threads / 32);
            sink.copy_to_host(v.data(), v.size() * sizeof(unsigned));
            return std::accumulate(v.begin(), v.end(), 0u, std::bit_xor<>{});
        };
        constexpr int read_blocks = bytes / (sizeof(uint4) * kReadThreads);
        const auto us = time([&] {
            l2_flush_read_kernel<<<read_blocks, kReadThreads, 0, stream>>>(
                src, bytes / sizeof(uint4), sums);
            CUDA_CHECK(cudaGetLastError());
        });
        const double read = bytes / (1e3 * us);
        std::vector<unsigned> checks(read_blocks);
        sink.copy_to_host(checks.data(), checks.size() * sizeof(unsigned));
        const auto ref = std::accumulate(checks.begin(), checks.end(), 0u, std::bit_xor<>{});
        if (!ref) throw std::runtime_error("missing read checksum");
        const auto write_short = run.template operator()<Traffic::Write>(sm * 8, bytes);
        const auto write       = run.template operator()<Traffic::Write>(sm * 8, write_bytes);
        const auto copy        = run.template operator()<Traffic::Copy>(sm * 8, bytes);
        const auto mixed       = run.template operator()<Traffic::Mixed>(sm * 8, bytes);
        const int resident     = flush.device_l2_bytes() / 4;
        const auto l2  = run.template operator()<Traffic::Read>(sm * 4, resident, false, true);
        const auto l2w = run.template operator()<Traffic::Write>(sm * 4, resident, false, true);
        json << ",\"memory_clock_mhz\":" << monitor().optional_mhz(NVML_CLOCK_MEM)
             << ",\"write_bytes\":" << write_bytes << ",\"write_512_mib_gbps\":" << write_short
             << ",\"hbm_bw_gbps\":" << read << ",\"hbm_write_bw_gbps\":" << write
             << ",\"copy_bw_gbps\":" << copy << ",\"mixed_bw_gbps\":" << mixed
             << ",\"l2_bw_gbps\":" << l2 << ",\"l2_write_bw_gbps\":" << l2w
             << ",\"resident_bytes\":" << resident << ",\"stream_bytes\":" << bytes
             << ",\"checksum\":" << ref << ",\"cold_read_samples\":[";
        std::set<int> counts;
        for (int i = 0; i < 16; ++i) counts.insert(1 + int(std::round((sm - 1.) * i * i / 225.)));
        std::ostringstream curve;
        curve << std::setprecision(12);
        bool first = true;
        for (int blocks : counts) {
            const double bw = run.template operator()<Traffic::Read>(blocks, bytes, true);
            std::vector<unsigned> actual(blocks);
            ids.copy_to_host(actual.data(), actual.size() * sizeof(unsigned));
            const auto distinct = std::set<unsigned>(actual.begin(), actual.end()).size();
            if (int(distinct) != blocks || checksum(blocks) != ref)
                throw std::runtime_error("saturation SM assignment or streaming checksum mismatch");
            if (!first) {
                json << ',';
                curve << ',';
            }
            first = false;
            json << "{\"ctas\":" << blocks << ",\"distinct_sms\":" << distinct << ",\"gbps\":" << bw
                 << ",\"clock_mhz\":" << loaded_clock_mhz() << '}';
            curve << '[' << double(blocks) / sm << ',' << std::min(1., bw / read) << ']';
        }
        json << "],\"bw_sat_curve\":[" << curve.str() << ']';
        return read;
    }

    double launch() {
        double sx = 0, sy = 0, sxy = 0, sxx = 0;
        json << ",\"graph_chains_us\":{";
        for (int len : {4, 32, 128, 256}) {
            const double us = measure_graph_kernel_gap_us(dev, flush, len) * len;
            sx += len;
            sy += us;
            sxy += len * us;
            sxx += len * len;
            if (len != 4) json << ',';
            json << '"' << len << "\":" << us;
        }
        const double slope = (4 * sxy - sx * sy) / (4 * sxx - sx * sx);
        DeviceBuffer out(0, sm * 256 * sizeof(float));
        auto* ptr = reinterpret_cast<float*>(out.data());
        const pdl::LaunchConfig cfg{dim3(unsigned(sm / 2)), dim3(256), 0, stream};
        auto pair = [&](bool dependent) {
            return time(
                [&] {
                    overlap<false><<<cfg.grid, cfg.block, 0, stream>>>(ptr, 1024);
                    if (dependent)
                        CUDA_CHECK(pdl::launch_dependent(cfg, overlap<true>, ptr, 1024));
                    else
                        overlap<true><<<cfg.grid, cfg.block, 0, stream>>>(ptr, 1024);
                    CUDA_CHECK(cudaGetLastError());
                },
                true, 16);
        };
        const double serial = pair(false), concurrent = pair(true);
        json << "},\"launch_overhead_us\":" << slope
             << ",\"graph_intercept_us\":" << (sy - slope * sx) / 4
             << ",\"pdl_serial_us\":" << serial << ",\"pdl_dependent_us\":" << concurrent
             << ",\"pdl_overlap_frac\":" << std::clamp(2 * (serial - concurrent) / serial, 0., 1.);
        return slope;
    }

    void compute() {
        const int blocks = sm * 6;
        DeviceBuffer buf(0, blocks * 256 * 4);
        auto* sink = reinterpret_cast<float*>(buf.data());
        DeviceBuffer frequency(0, blocks * sizeof(double));
        std::vector<double> samples(blocks);
        const int loops = 2048;
        auto peak       = [&]<int K>(unsigned v) {
            const double us = time(
                [&] {
                    peak_mma<K, false><<<blocks, 256, 0, stream>>>(sink, loops, v, nullptr);
                    CUDA_CHECK(cudaGetLastError());
                },
                true, 4);
            // Sample cycles separately. Instrumenting the timed kernel changes
            // register residency and can introduce another wave.
            peak_mma<K, true><<<blocks, 256, 0, stream>>>(
                sink, loops, v, reinterpret_cast<double*>(frequency.data()));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            frequency.copy_to_host(samples.data(), frequency.size());
            std::sort(samples.begin(), samples.end());
            return std::pair{2. * 16 * 8 * K * blocks * 8 * loops * 8 / (1e6 * us),
                             samples[blocks / 2]};
        };
        const auto [bf, bf_ghz]   = peak.template operator()<16>(0x3e803e80);
        const auto mhz            = loaded_clock_mhz();
        const auto [fp8, fp8_ghz] = peak.template operator()<32>(0x22222222);
        const auto fp8mhz         = loaded_clock_mhz();
        const auto [fp4, fp4_ghz] = peak.template operator()<64>(0x11111111);
        json << ",\"bf16_tflops\":" << bf << ",\"fp8_tflops\":" << fp8
             << ",\"mxfp8_tflops\":" << fp8 << ",\"fp4_tflops\":" << fp4
             << ",\"sm_clock_ghz\":" << bf_ghz << ",\"bf16_nvml_mhz\":" << mhz
             << ",\"fp8_sm_clock_ghz\":" << fp8_ghz << ",\"fp4_sm_clock_ghz\":" << fp4_ghz
             << ",\"fp8_clock_mhz\":" << fp8mhz << ",\"fp4_clock_mhz\":" << loaded_clock_mhz()
             << ",\"deq_telements_per_s\":{";
        auto deq = [&]<int Bits>() {
            const double us = time(
                [&] {
                    unpack<Bits><<<blocks, 256, 0, stream>>>(reinterpret_cast<unsigned*>(sink),
                                                             1024, .0625F);
                    CUDA_CHECK(cudaGetLastError());
                },
                true);
            if (Bits != 4) json << ',';
            json << "\"q" << Bits << "\":" << blocks * 256. * 1024 * 8 / (1e6 * us);
        };
        deq.template operator()<4>();
        deq.template operator()<5>();
        deq.template operator()<6>();
        deq.template operator()<8>();
        json << "},\"deq_single_sm_gelements_per_s\":{";
        auto single = [&]<int Bits>() {
            const double us = time(
                [&] {
                    unpack<Bits>
                        <<<1, 1024, 0, stream>>>(reinterpret_cast<unsigned*>(sink), 16384, .0625F);
                    CUDA_CHECK(cudaGetLastError());
                },
                true);
            if (Bits != 4) json << ',';
            json << "\"q" << Bits << "\":" << 1024. * 16384 * 8 / (1e3 * us);
        };
        single.template operator()<4>();
        single.template operator()<5>();
        single.template operator()<6>();
        single.template operator()<8>();
        json << '}';
    }

    void auxiliary(double launch_us) {
        DeviceBuffer input(0, 768 << 20), output(0, 512 << 20), tmp(0, 32 << 20);
        auto* x = reinterpret_cast<__nv_bfloat16*>(input.data());
        auto* y = reinterpret_cast<__nv_bfloat16*>(output.data());
        fill_bf16_uniform_kernel<<<1024, 256, 0, stream>>>(x, input.size() / 2, 0xa346, -.5f, .5f);
        CUDA_CHECK(cudaGetLastError());
        json << ",\"aux\":{";
        bool first   = true;
        auto measure = [&](const char* name, auto launch_fn, double bpe, int width = 4096,
                           bool row = false) {
            auto run           = [&](int t, int k) { return time([&] { launch_fn(t, k); }); };
            const int tokens   = std::max(1, (8 << 20) / width);
            const double floor = run(1, width);
            const double large = run(tokens, width);
            const int streaming_tokens = (bpe == 10. ? 96 : 384) * (1 << 20) / width;
            const double resident      = time([&] { launch_fn(tokens, width); }, true);
            const double streaming     = run(streaming_tokens, width);
            const double fixed         = std::max(0., floor - launch_us);
            if (large <= floor) throw std::runtime_error(std::string("auxiliary slope: ") + name);
            const double bw  = (streaming_tokens - 1.) * width * bpe / (1e3 * (streaming - floor));
            const double two = row ? run(streaming_tokens / 4, width * 4) : 0.;
            if (!first) json << ',';
            first = false;
            json << '"' << name << "\":{\"fixed_us\":" << fixed << ",\"eff_bw_gbps\":" << bw
                 << ",\"two_pass_k_threshold\":" << (row ? 8192 : 0)
                 << ",\"two_pass_bw_factor\":" << (row ? (streaming - floor) / (two - floor) : 1.)
                 << ",\"small_us\":" << floor << ",\"large_us\":" << large
                 << ",\"resident_us\":" << resident
                 << ",\"resident_eff_bw_gbps\":" << tokens * width * bpe / (1e3 * resident)
                 << ",\"streaming_us\":" << streaming
                 << ",\"streaming_tokens\":" << streaming_tokens
                 << ",\"streaming_logical_bytes\":" << streaming_tokens * width * bpe
                 << ",\"large_tokens\":" << tokens << ",\"k\":" << width
                 << ",\"two_pass_us\":" << two << ",\"clock_mhz\":" << loaded_clock_mhz() << '}';
        };
        measure(
            "quantize_fp8_row",
            [&](int t, int k) {
                fp8_row::launch_fp8_a8_quantize(
                    x, t, k, fp8_row::bind_fp8_a8_packet_storage(output.span(), t, k), stream);
            },
            3. + 4. / 4096, 4096, true);
        measure(
            "quantize_fp8_block",
            [&](int t, int k) {
                fp8_block::launch_fp8_block_a8_quantize(
                    x, t, k, fp8_block::bind_fp8_block_a8_packet_storage(output.span(), t, k),
                    stream);
            },
            3. + 4. / 128);
        measure(
            "quantize_mxfp8",
            [&](int t, int k) {
                mxfp8::launch_mxfp8_a8_quantize_bf16(
                    x, k, t, mxfp8::bind_mxfp8_a8_packet_storage(output.span(), t, k), stream);
            },
            3. + 1. / 32);
        for (auto layout : {nvfp4::Nvfp4ScaleLayout::RowMajor, nvfp4::Nvfp4ScaleLayout::Tiled128,
                            nvfp4::Nvfp4ScaleLayout::Tiled256}) {
            const char* names[] = {"quantize_nvfp4_rm", "quantize_nvfp4_t128",
                                   "quantize_nvfp4_t256"};
            measure(
                names[int(layout)],
                [&](int t, int k) {
                    nvfp4::launch_nvfp4_a4_quantize(
                        x, t, k, 16.f,
                        nvfp4::bind_nvfp4_a4_packet_storage(output.span(), t, k, layout), layout,
                        stream);
                },
                2. + 9. / 16);
        }
        measure(
            "swiglu_post",
            [&](int t, int k) { bf16::launch_bf16_swiglu_post(x, y, k / 2, t, 0, stream); }, 3.);
        measure(
            "candidates_post",
            [&](int t, int k) {
                bf16::launch_bf16_candidates_post(x, reinterpret_cast<int64_t*>(y),
                                                  reinterpret_cast<int64_t*>(tmp.data()), k, t,
                                                  {CandidateKind::TopK, 16}, stream);
            },
            2. + (2. * 4 * 16 + 16) * 8 / 8192, 8192);
        auto* src = reinterpret_cast<float*>(input.data());
        fill_f32_uniform_kernel<<<1024, 256, 0, stream>>>(src, input.size() / 4, 342, -1.f, 1.f);
        CUDA_CHECK(cudaGetLastError());
        measure(
            "uniform_splitk_reduce",
            [&](int t, int k) {
                const auto s =
                    make_runtime_schedule(k, t, 4096, 128, 64, 64, {}, {SplitKMode::Uniform, 2});
                launch_split_k_reduce(s, src, k, t, 128, 64, ContiguousBf16Output{y, k},
                                      IdentityEpilogue{}, stream);
            },
            10.);
        // Sample compact tail reductions at one and floor(SM/2) output tiles.
        const int tiles    = sm / 2;
        const double small = time([&] {
            auto s = make_runtime_schedule((sm + 1) * 128, 128, 4096, 128, 128, 64, {},
                                           {SplitKMode::TailWave, 1, sm, 1, 2});
            launch_split_k_reduce(s, src, (sm + 1) * 128, 128, 128, 128,
                                  ContiguousBf16Output{y, (sm + 1) * 128}, IdentityEpilogue{},
                                  stream);
        });
        const double large = time([&] {
            auto s = make_runtime_schedule((sm + tiles) * 128, 128, 4096, 128, 128, 64, {},
                                           {SplitKMode::TailWave, 1, sm, tiles, 2 * tiles});
            launch_split_k_reduce(s, src, (sm + tiles) * 128, 128, 128, 128,
                                  ContiguousBf16Output{y, (sm + tiles) * 128}, IdentityEpilogue{},
                                  stream);
        });
        if (large <= small) throw std::runtime_error("invalid tail reduction slope");
        json << ",\"tailwave_reduce\":{\"scope\":\"compact partials below L2 capacity, logical "
                "bytes\",\"fixed_us\":"
             << std::max(0., small - launch_us)
             << ",\"eff_bw_gbps\":" << (tiles - 1.) * 128 * 128 * 10 / (1000 * (large - small))
             << ",\"two_pass_bw_factor\":1,\"small_us\":" << small << ",\"large_us\":" << large
             << ",\"large_tiles\":" << tiles << ",\"clock_mhz\":" << loaded_clock_mhz() << "}}";
    }
};
} // namespace

unsigned loaded_clock_mhz() { return monitor().mhz(); }

common::ScaleLayout packet_layout(const ActivationPacket* packet) {
    if (!packet) return common::ScaleLayout::None;
    switch (common::packet_tag_kind(packet->opaque_encoding_tag)) {
    case cuda_detail::kPktTagNvfp4Tiled128:
        return common::ScaleLayout::Tiled128;
    case cuda_detail::kPktTagNvfp4Tiled256:
        return common::ScaleLayout::Tiled256;
    case cuda_detail::kPktTagNvfp4RowMajor:
    case common::kPktTagMxfp8A8:
    case common::kPktTagFp8RowA8:
        return common::ScaleLayout::RowMajor;
    case common::kPktTagFp8BlockA8:
        return common::ScaleLayout::Block128;
    default:
        return common::ScaleLayout::None;
    }
}

void observe_kernel(const CapturedGraphRunner& runner, common::KernelMeta& meta, bool prequantized,
                    common::ScaleLayout layout) {
    // Each candidate is captured on a single stream. Inspect the projection
    // between optional input packing and the optional split reduction.
    const bool packet = prequantized && layout == meta.scale_layout;
    bool skip_pack =
        meta.act_path != common::ActivationPath::A16 && !meta.fused_quantize && !packet;
    cudaGraphNode_t node = nullptr;
    std::size_t count    = 1;
    CUDA_CHECK(cudaGraphGetRootNodes(runner.graph(), &node, &count));
    while (count == 1) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            if (!skip_pack) {
                cudaKernelNodeParams launch{};
                CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &launch));
                cudaFuncAttributes attr{};
                CUDA_CHECK(cudaFuncGetAttributes(&attr, launch.func));
                const int threads = launch.blockDim.x * launch.blockDim.y * launch.blockDim.z;
                int blocks        = 0;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks, launch.func, threads, launch.sharedMemBytes));
                meta.real_occ           = blocks;
                meta.static_smem_bytes  = static_cast<int>(attr.sharedSizeBytes);
                meta.dynamic_smem_bytes = static_cast<int>(launch.sharedMemBytes);
                meta.warps_per_cta      = threads / 32;
                return;
            }
            skip_pack = false;
        }
        cudaGraphNode_t next{};
        cudaGraphEdgeData edge{};
        CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, &next, &edge, &count));
        node = next;
    }
    throw std::runtime_error("expected a single-stream captured projection");
}

int probe_hardware(DeviceContext& dev) {
    Probe p(dev);
    const auto& chip = common::target_chip_profile(dev.device_id());
    p.json << "{\"name\":\"" << chip.name << "\",\"sm_count\":" << p.sm
           << ",\"l2_bytes\":" << p.flush.device_l2_bytes()
           << ",\"smem_per_sm_bytes\":" << chip.smem_per_sm_bytes
           << ",\"flush_bytes\":" << p.flush.bytes()
           << ",\"bf16_fp32_flops_per_sm_clk\":" << chip.bf16_fp32_flops_per_sm_clk;
    p.json << ",\"aux_scope\":\"GraphBody, cold inputs, logical read plus write bytes; resident_us "
              "warm; streaming_us above L2 except compact tail\"";
    p.memory();
    p.compute();
    const double launch = p.launch();
    p.auxiliary(launch);
    std::cout << p.json.str() << "}\n";
    return 0;
}
} // namespace ninfer::ops::bench
