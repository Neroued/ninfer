#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/residual/engram.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/ple.h"
#include "ninfer/ops/residual/mhc.h"
#include "cuda_bridge.h"
#include "../common/bench_harness.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::bench;

namespace {

constexpr int kMaxMhcColumns = 8192;

struct BenchCfg {
    std::string suite = "all";
    std::vector<int> engram_tokens{1, 6, 8, 16, 48, 64, 256, 1024, 2048, 4096};
    std::vector<int> mhc_columns{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64,
                                 96, 128, 192, 256, 320, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, kMaxMhcColumns};
    bool use_graph    = true;
    bool cold_cache   = true;
    bool inplace      = false;
    int warmup            = 10;
    int repeat            = 50;
    int graph_batch       = 1;
    std::size_t flush_mib = 0;
};

__device__ __forceinline__ std::uint32_t res_hash32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352DU;
    x ^= x >> 15;
    x *= 0x846CA68BU;
    x ^= x >> 16;
    return x;
}

__global__ void fill_bf16_seeded_kernel(__nv_bfloat16* dst, std::size_t n, std::uint32_t seed,
                                        float lo, float hi) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        const float u = static_cast<float>(res_hash32(static_cast<std::uint32_t>(i) ^ seed) & 0xFFFFU) /
                        65535.0F;
        dst[i] = __float2bfloat16(lo + (hi - lo) * u);
    }
}

__global__ void fill_f32_seeded_kernel(float* dst, std::size_t n, std::uint32_t seed,
                                       float lo, float hi) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        const float u = static_cast<float>(res_hash32(static_cast<std::uint32_t>(i) ^ seed) & 0xFFFFU) /
                        65535.0F;
        dst[i] = lo + (hi - lo) * u;
    }
}

__global__ void fill_fp8_seeded_kernel(std::uint8_t* dst, std::size_t n, std::uint32_t seed) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        std::uint8_t b = static_cast<std::uint8_t>(
            res_hash32(static_cast<std::uint32_t>(i) ^ seed) & 0xFFU);
        // Avoid FP8 E4M3FN NaN (0x7F / 0xFF) and keep moderate exponents.
        const std::uint8_t sign = b & 0x80U;
        const std::uint8_t mag  = static_cast<std::uint8_t>(0x18U + (b & 0x37U));
        dst[i]                  = static_cast<std::uint8_t>(sign | mag);
    }
}

__global__ void fill_u8_seeded_kernel(std::uint8_t* dst, std::size_t n, std::uint32_t seed) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        dst[i] = static_cast<std::uint8_t>(res_hash32(static_cast<std::uint32_t>(i) ^ seed) & 0xFFU);
    }
}

struct OwnedBuf {
    DeviceBuffer buf;
    Tensor t;
};

OwnedBuf alloc_t(const DeviceContext& dev, DType dt, std::initializer_list<std::int32_t> dims,
                 std::uint32_t seed = 0, float lo = -0.5F, float hi = 0.5F) {
    std::size_t elems = 1;
    for (auto d : dims) { elems *= static_cast<std::size_t>(d); }
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(256, elems * dtype_size(dt)));
    const auto stream = cuda_stream_of(dev.compute_view());
    if (seed != 0U && dt == DType::BF16) {
        fill_bf16_seeded_kernel<<<256, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(buf.data()), elems, seed, lo, hi);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (seed != 0U && dt == DType::FP32) {
        fill_f32_seeded_kernel<<<256, 256, 0, stream>>>(
            reinterpret_cast<float*>(buf.data()), elems, seed, lo, hi);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        CUDA_CHECK(cudaMemset(buf.data(), 0, buf.span().bytes));
    }
    Tensor t(buf.span(), dt, dims);
    return {std::move(buf), t};
}

struct DevWeight {
    DeviceBuffer qbuf;
    DeviceBuffer sbuf;
    Weight w{};
};

DevWeight make_w(const DeviceContext& dev, QType qt, int N, int K, std::uint32_t seed = 6203U) {
    DevWeight dw;
    dw.w.memory_kind     = MemoryKind::Device;
    dw.w.device_id       = dev.device_id();
    dw.w.ndim            = 2;
    dw.w.shape[0]        = N;
    dw.w.shape[1]        = K;
    dw.w.padded_shape[0] = N;
    dw.w.padded_shape[1] = K;
    dw.w.n               = N;
    dw.w.k               = K;
    dw.w.qtype           = qt;
    const auto stream    = cuda_stream_of(dev.compute_view());
    if (qt == QType::BF16) {
        dw.w.layout        = QuantLayout::Contiguous;
        const std::size_t elems = static_cast<std::size_t>(N) * K;
        dw.qbuf            = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, elems * 2U));
        dw.w.payload       = dw.qbuf.data();
        dw.w.payload_bytes = dw.qbuf.span().bytes;
        dw.w.qdata         = dw.qbuf.data();
        const float bound  = std::sqrt(3.0F / static_cast<float>(std::max(K, 1)));
        fill_bf16_seeded_kernel<<<512, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(dw.qbuf.data()), elems, seed, -bound, bound);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        dw.w.layout        = QuantLayout::RowScale;
        dw.w.scale_dtype   = DType::BF16;
        const std::size_t elems = static_cast<std::size_t>(N) * K;
        dw.qbuf            = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, elems));
        dw.sbuf            = DeviceBuffer(dev.device_id(), std::max<std::size_t>(256, static_cast<std::size_t>(N) * 2U));
        dw.w.payload       = dw.qbuf.data();
        dw.w.payload_bytes = dw.qbuf.span().bytes;
        dw.w.qdata         = dw.qbuf.data();
        dw.w.scales        = dw.sbuf.data();
        fill_fp8_seeded_kernel<<<512, 256, 0, stream>>>(
            reinterpret_cast<std::uint8_t*>(dw.qbuf.data()), elems, seed);
        fill_bf16_seeded_kernel<<<64, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(dw.sbuf.data()), static_cast<std::size_t>(N),
            seed + 1U, 0.01F, 0.08F);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return dw;
}

MeasureConfig make_measure_cfg(const BenchCfg& cfg) {
    return MeasureConfig{
        .cache            = cfg.cold_cache ? CacheProtocol::ColdPerCall
                                           : CacheProtocol::WarmUpperBound,
        .timing           = cfg.use_graph ? TimingMode::GraphBody : TimingMode::Eager,
        .warmup           = cfg.warmup,
        .repeat           = cfg.repeat,
        .calls_per_sample = cfg.graph_batch,
    };
}

template <class LaunchFn>
TimingStats run_timing(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                       LaunchFn&& fn) {
    return measure_op(dev, make_measure_cfg(cfg), flush, std::forward<LaunchFn>(fn));
}

#include "mhc_suite.cuh"

__global__ void fill_engram_rows_kernel(std::uint8_t* dst, int rows) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        auto* row           = dst + r * kEngramMxfp8RowBytes;
        const unsigned d    = threadIdx.x;
        const unsigned bits = res_hash32(r * kEngramRowDim + d);
        row[d]              = (bits & 0x80U) | ((bits >> 8) % 127U);
        if (d < kEngramRowDim / kEngramMxfp8GroupSize) {
            row[kEngramRowDim + d] = 116U + ((bits >> 24) & 7U);
        }
    }
}

void bench_engram_suite(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                        const HardwareRoofline& hw, AuditSummary& audit) {
    const auto exec    = dev.compute_view();
    const auto stream  = cuda_stream_of(exec);
    const auto& chip   = common::target_chip_profile(dev.device_id());
    const auto measure = make_measure_cfg(cfg);
    if (cfg.inplace && measure.calls_per_sample != 1) {
        throw std::invalid_argument("in-place Engram requires one call per restored sample");
    }
    auto report = [&](const char* op, int t, const TimingStats& st, WorkloadModel work) {
        const auto check = evaluate_roofline_check(hw, st, work, measure.cache);
        audit.record(check);
        const double writeback = std::max(0.0, work.write_bytes - hw.l2_bytes);
        const double mandatory = work.read_bytes + writeback;
        const double floor     = work.read_bytes / (hw.sustained_read_gbs * 1e3) +
                             writeback / (hw.effective_write_gbs() * 1e3);
        std::printf("%s T=%d R=%.0f W=%.0f min_us=%.3f med_us=%.3f p95_us=%.3f "
                    "logical_io_GBs=%.2f mixed_pct=%.2f mandatory_dram_GBs=%.2f "
                    "mandatory_us=%.3f floor_pct=%.2f %s%s%s\n",
                    op, t, work.read_bytes, work.write_bytes, st.min_us, st.median_us, st.p95_us,
                    check.eff_bw_gbs, 100.0 * check.eff_bw_gbs / chip.mixed_bw_gbps,
                    mandatory / (1e3 * st.median_us), floor, 100.0 * floor / st.median_us,
                    floor < chip.launch_overhead_us ? "LAUNCH" : "MEM", warm_marker(measure.cache),
                    check.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "");
    };
    constexpr int cols = 24, h = 5120, s = 4;
    for (int t : cfg.engram_tokens) {
        if (!cfg.inplace) {
            auto packed = alloc_t(dev, DType::U8, {int(kEngramMxfp8RowBytes), cols, t});
            auto out    = alloc_t(dev, DType::BF16, {kEngramRowDim * cols, t});
            // alloc_t initializes U8 and empty outputs on the default stream.
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            fill_engram_rows_kernel<<<256, kEngramRowDim, 0, stream>>>(
                static_cast<std::uint8_t*>(packed.t.data), cols * t);
            CUDA_CHECK(cudaGetLastError());
            const auto stats = measure_op(dev, measure, flush, [&] {
                engram_mxfp8_dequant(packed.t, cols, kEngramRowDim, out.t, exec);
            });
            report("engram_dequant", t, stats,
                   {static_cast<double>(packed.t.bytes()), static_cast<double>(out.t.bytes())});
        }

        auto key      = alloc_t(dev, DType::BF16, {h, s, t}, 821);
        auto value    = alloc_t(dev, DType::BF16, {h, t}, 822);
        auto weight   = alloc_t(dev, DType::FP32, {h, s}, 823, -1.0F, 1.0F);
        auto residual = alloc_t(dev, DType::BF16, {h, s, t}, 824);
        auto dst      = alloc_t(dev, DType::BF16, {h, s, t});
        auto mask     = alloc_t(dev, DType::U8, {t});
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaMemsetAsync(mask.t.data, 1, mask.t.bytes(), stream));
        // For in-place calls retain a pristine source outside the timed graph.
        Tensor& input = cfg.inplace ? dst.t : residual.t;
        auto restore  = [&] {
            if (cfg.inplace) {
                CUDA_CHECK(cudaMemcpyAsync(dst.t.data, residual.t.data, residual.t.bytes(),
                                            cudaMemcpyDeviceToDevice, stream));
            }
        };
        restore();
        const auto stats = measure_op(
            dev, measure, flush,
            [&] {
                engram_gated_residual(key.t, value.t, weight.t, input, mask.t, {}, dst.t, exec);
            },
            restore);
        // Count each unique input once, including value shared across streams
        // and weights reused across tokens.
        const double read =
            key.t.bytes() + value.t.bytes() + weight.t.bytes() + input.bytes() + mask.t.bytes();
        report(cfg.inplace ? "engram_gate_in" : "engram_gate_out", t, stats,
               {read, static_cast<double>(dst.t.bytes())});
    }
}

void bench_hc_suite(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                    const HardwareRoofline& hw, AuditSummary& audit) {
    const auto exec = dev.compute_view();
    const auto& info = common::target_chip_profile(dev.device_id());
    const double peak_bw = info.hbm_bw_gbps;
    const double peak_fp8_tf = info.fp8_tflops;
    const double peak_bf16_tf = info.bf16_tflops;

    struct Case {
        const char* name;
        QType qt;
        int H, R;
    };
    const Case cases[] = {
        {"Q4-35B_FP8_2048x256", QType::FP8_E4M3FN_ROW_BF16, 2048, 256},
        {"FN_BF16_2560x320", QType::BF16, 2560, 320},
        {"Q4-27B_FP8_5120x640", QType::FP8_E4M3FN_ROW_BF16, 5120, 640},
    };
    const int ms[] = {1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512, 1024, 2048, 4096};

    std::printf("\n=== HC mix and combine-mix benchmark (GPU=%s, BW=%.1f GB/s, BF16=%.1f TF, FP8=%.1f TF) ===\n",
                info.name, peak_bw, peak_bf16_tf, peak_fp8_tf);
    std::printf("%-22s %-13s %5s | %8s %8s %7s %7s | %6s\n", "Shape", "Operation", "M", "med_us", "BW_GB/s", "TFLOPS",
                "RF_us", "RF%");

    for (const auto& c : cases) {
        const int D      = c.H * 4;
        auto wd          = make_w(dev, c.qt, c.R, D, 6203U + static_cast<std::uint32_t>(c.H));
        auto wu          = make_w(dev, c.qt, D, c.R, 6207U + static_cast<std::uint32_t>(c.H));
        auto wi          = make_w(dev, QType::BF16, 4, D, 6211U + static_cast<std::uint32_t>(c.H));
        HcMixWeights w{wd.w, wu.w, wi.w};
        HcFinalMixWeights final_w{wd.w, wu.w};
        const std::size_t ws_bytes = std::max({
            hc_mix_workspace_capacity_bytes(w, c.H, 1, 4096),
            hc_combine_mix_workspace_capacity_bytes(w, c.H, 1, 4096),
            hc_mix_workspace_capacity_bytes(final_w, c.H, 1, 4096),
            hc_combine_mix_workspace_capacity_bytes(final_w, c.H, 1, 4096),
        });
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(4096, ws_bytes));
        WorkspaceArena ws(ws_buf.span());
        auto dnw = alloc_t(dev, DType::BF16, {c.H, 4}, 6217U, -0.2F, 0.2F);

        for (int M : ms) {
            auto dres  = alloc_t(dev, DType::BF16, {c.H, 4, M}, 6301U, -1.0F, 1.0F);
            auto dupd  = alloc_t(dev, DType::BF16, {c.H, 4, M});
            auto dblk  = alloc_t(dev, DType::BF16, {c.H, M}, 6302U, -1.0F, 1.0F);
            auto dinj  = alloc_t(dev, DType::FP32, {4, M}, 6303U, 0.1F, 0.4F);
            auto dx    = alloc_t(dev, DType::BF16, {c.H, M});
            auto dnext = alloc_t(dev, DType::FP32, {4, M});

            for (bool combine : {false, true}) {
                for (bool final_mix : {false, true}) {
                    const auto launch = [&] {
                        if (final_mix) {
                            if (combine) {
                                hc_combine_mix(dres.t, dblk.t, dinj.t, dnw.t, 1e-6F, final_w, ws,
                                               dupd.t, dx.t, exec);
                            } else {
                                hc_mix(dres.t, final_w, ws, dx.t, exec);
                            }
                        } else if (combine) {
                            hc_combine_mix(dres.t, dblk.t, dinj.t, dnw.t, 1e-6F, w, ws,
                                           dupd.t, dx.t, dnext.t, exec);
                        } else {
                            hc_mix(dres.t, w, ws, dx.t, dnext.t, exec);
                        }
                    };
                    launch();
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    const auto st = run_timing(dev, cfg, flush, launch);
                    // Logical bytes for weights (including FP8 row scales) and external tensors.
                    const double weight_bytes = wd.qbuf.size() + wu.qbuf.size() + wd.sbuf.size() +
                                                wu.sbuf.size() + (final_mix ? 0 : wi.qbuf.size());
                    const double act_bytes = 2.0 * (D + c.H) * M + (final_mix ? 0 : 16.0 * M) +
                        (combine ? 2.0 * ((D + c.H) * M + D) + 16.0 * M : 0);
                    const double tot_bytes = weight_bytes + act_bytes;
                    const double flops = 2.0 * M * D * (2 * c.R + (final_mix ? 0 : 4));
                    const char* op = combine ? (final_mix ? "combine_final" : "combine")
                                             : (final_mix ? "final" : "mix");
                    const double tc_peak   = (c.qt == QType::BF16) ? peak_bf16_tf : peak_fp8_tf;
                    const auto chk = evaluate_roofline_check(
                        hw, st, WorkloadModel::total_io(tot_bytes, flops, tc_peak),
                        make_measure_cfg(cfg).cache);
                    audit.record(chk);
                    const double rf_us     = std::max(tot_bytes / (peak_bw * 1e3), flops / (tc_peak * 1e6));
                    const double eff_bw    = tot_bytes / (st.median_us * 1e3);
                    const double eff_tf    = flops / (st.median_us * 1e6);
                    const double rf_pct    = 100.0 * rf_us / st.median_us;
                    std::printf("%-22s %-13s %5d | %8.3f %8.1f %7.2f %7.2f | %5.1f%%%s\n", c.name, op, M, st.median_us,
                                eff_bw, eff_tf, rf_us, rf_pct,
                                chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "");
                }
            }
        }
    }
}

void bench_ple_suite(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                     const HardwareRoofline& hw, AuditSummary& audit) {
    const auto exec = dev.compute_view();
    std::printf("\n=== PLE Benchmark (Lookup 3-Format + ple_gate_conv_add Cluster & Large) ===\n");

    // 1. Lookup 3 formats (32768 rows/shard, 4 shards)
    NgramHashParameters hash{};
    hash.multipliers = {0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL};
    for (int h = 0; h < kPleNgramHeads; ++h) {
        hash.vocab_sizes[h] = 8192;
        hash.offsets[h]     = static_cast<std::uint32_t>(h) * 8192U;
    }
    const auto lut = make_nf4_bf16_lut(1.0F);
    auto d_lut     = alloc_t(dev, DType::BF16, {16, 128});
    CUDA_CHECK(cudaMemcpy(d_lut.t.data, lut.words.data(), lut.words.size() * 2U, cudaMemcpyHostToDevice));

    struct LCase {
        const char* name;
        QType fmt;
        QuantLayout lay;
    };
    const LCase lcases[] = {
        {"NF4_RowPagedG16_4K", QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K},
        {"Q8_RowPagedG32_4K", QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K},
        {"Q8_RowSplit", QType::Q8_G32_FP16, QuantLayout::RowSplit},
        {"BF16_Contiguous", QType::BF16, QuantLayout::Contiguous},
    };
    for (const unsigned width : {128U, 160U}) {
        for (const auto& lc : lcases) {
            const std::uint32_t rows_per = 32768;
            const std::uint64_t shape[2]{rows_per, width};
            const auto geom = weight_geometry(lc.fmt, lc.lay, shape);
            std::vector<DeviceBuffer> bufs;
            std::vector<PleTableShard> shards;
            for (int s = 0; s < 4; ++s) {
                bufs.emplace_back(dev.device_id(), geom.bytes);
                if (lc.fmt == QType::BF16) {
                    fill_bf16_seeded_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
                        reinterpret_cast<__nv_bfloat16*>(bufs.back().data()), geom.bytes / 2U,
                        7100U + static_cast<std::uint32_t>(s), -0.5F, 0.5F);
                } else {
                    fill_u8_seeded_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
                        reinterpret_cast<std::uint8_t*>(bufs.back().data()), geom.bytes,
                        7100U + static_cast<std::uint32_t>(s));
                }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                PleTableShard sh{};
                sh.format         = lc.fmt;
                sh.layout         = lc.lay;
                sh.data           = bufs.back().span();
                sh.nf4_decode_lut = (lc.fmt == QType::NF4_G16_E4M3FN) ? d_lut.t : Tensor{};
                sh.row_begin      = static_cast<std::uint32_t>(s) * rows_per;
                sh.rows           = rows_per;
                sh.width          = width;
                shards.push_back(sh);
            }
            const auto& info = common::target_chip_profile(dev.device_id());
            const double peak_bw = info.hbm_bw_gbps;
            const double row_bytes = (lc.fmt == QType::NF4_G16_E4M3FN) ? width * 9.0 / 16
                                   : (lc.fmt == QType::Q8_G32_FP16)    ? width * 17.0 / 16
                                                                       : width * 2.0;
            for (auto [T, B] : std::vector<std::pair<int, int>>{
                     {1, 1}, {1, 8}, {4, 1}, {4, 16}, {8, 1}, {8, 16}, {1, 16}, {1, 64}, {1, 256}, {512, 1}, {2048, 1}, {4096, 1}}) {
                auto dids   = alloc_t(dev, DType::I32, {T, B});
                std::vector<std::int32_t> hids(static_cast<std::size_t>(T) * B);
                for (std::size_t i = 0; i < hids.size(); ++i) {
                    hids[i] = static_cast<std::int32_t>((static_cast<std::uint32_t>(i + 1) * 2654435761U) & 0x1FFFFU);
                }
                CUDA_CHECK(cudaMemcpy(dids.t.data, hids.data(), hids.size() * 4U, cudaMemcpyHostToDevice));
                std::vector<std::int32_t> hval(B, T);
                auto dval   = alloc_t(dev, DType::I32, {B});
                CUDA_CHECK(cudaMemcpy(dval.t.data, hval.data(), static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice));
                auto demb   = alloc_t(dev, DType::BF16, {static_cast<int>(16 * width), T, B});
                DeviceBuffer st_buf(dev.device_id(), static_cast<std::size_t>(B) * 256U);
                CUDA_CHECK(cudaMemset(st_buf.data(), 0, static_cast<std::size_t>(B) * 256U));
                std::vector<std::int64_t> hso(B);
                for (int b = 0; b < B; ++b) { hso[b] = static_cast<std::int64_t>(b) * 256; }
                auto d_so = alloc_t(dev, DType::I64, {B});
                CUDA_CHECK(cudaMemcpy(d_so.t.data, hso.data(), static_cast<std::size_t>(B) * 8U, cudaMemcpyHostToDevice));
                PleTokenTailView before{};
                before.state.arena_base              = st_buf.span();
                before.state.src_offsets             = d_so.t;
                before.state.image_bytes             = 256;
                before.state.num_seqs                = B;
                before.token_ids_field.dtype         = DType::I32;
                before.token_ids_field.per_layer_bytes = 8;
                before.token_ids_field.layers        = 1;

                const auto st = run_timing(dev, cfg, flush, [&]() {
                    ngram_embedding_lookup(dids.t, dval.t, before, hash, 2, shards, demb.t, exec);
                });
                // Logical bytes: 16 rows read and one BF16 embedding written per token
                const double bytes = static_cast<double>(T) * B * 16.0 * (row_bytes + 2.0 * width);
                const auto chk = evaluate_roofline_check(
                    hw, st, WorkloadModel::total_io(bytes, 0.0, 0.0, /*intra_call_reuse=*/true),
                    make_measure_cfg(cfg).cache);
                audit.record(chk);
                const double bw    = bytes / (st.median_us * 1e3);
                std::printf("PLE_lookup %-20s H=%4u T=%4d B=%3d | med=%8.3f us | BW=%7.1f GB/s (%5.1f%%) | MEM\n",
                            lc.name, width * 16, T, B, st.median_us, bw, 100.0 * bw / peak_bw);
            }
        }

    }

    // 2. ple_gate_conv_add (Cluster T=1/4/8, Batched Decode B=16/64 & Prefill T=64/512)
    const double peak_bw = common::target_chip_profile(dev.device_id()).hbm_bw_gbps;
    for (int H : {2048, 2560, 5120}) {
        const int D = H * 4;
        for (auto [T, B] : std::vector<std::pair<int, int>>{
                 {1, 1}, {1, 8}, {4, 1}, {4, 16}, {8, 1}, {1, 16}, {1, 64}, {1, 128}, {1, 256}, {8, 16}, {64, 1}, {512, 1}, {2048, 1}, {4096, 1}}) {
            auto dkey  = alloc_t(dev, DType::BF16, {H, 4, T, B}, 7201U, -1.0F, 1.0F);
            auto dval  = alloc_t(dev, DType::BF16, {H, T, B}, 7202U, -1.0F, 1.0F);
            auto dres  = alloc_t(dev, DType::BF16, {H, 4, T, B}, 7203U, -1.0F, 1.0F);
            auto dres_out = cfg.inplace ? OwnedBuf{DeviceBuffer{}, dres.t}
                                        : alloc_t(dev, DType::BF16, {H, 4, T, B});
            auto dnk   = alloc_t(dev, DType::BF16, {H, 4}, 7204U, -0.2F, 0.2F);
            auto dnq   = alloc_t(dev, DType::BF16, {H, 4}, 7205U, -0.2F, 0.2F);
            auto dnc   = alloc_t(dev, DType::BF16, {H, 4}, 7206U, -0.2F, 0.2F);
            auto dkern = alloc_t(dev, DType::BF16, {D, 4}, 7207U, -0.25F, 0.25F);
            auto dhcw  = alloc_t(dev, DType::BF16, {H, 4}, 7208U, -0.2F, 0.2F);
            auto dnorm = alloc_t(dev, DType::BF16, {H, 4, T, B});
            std::vector<std::int32_t> hv(B, T), hl(B, 1);
            auto dvc = alloc_t(dev, DType::I32, {B});
            auto dlv = alloc_t(dev, DType::I32, {B});
            CUDA_CHECK(cudaMemcpy(dvc.t.data, hv.data(), B * 4U, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dlv.t.data, hl.data(), B * 4U, cudaMemcpyHostToDevice));

            const std::size_t img = ((static_cast<std::size_t>(D) * 9 * 2U + 255U) / 256U) * 256U;
            const std::size_t num_slots = cfg.inplace ? static_cast<std::size_t>(B)
                                                      : static_cast<std::size_t>(B) * 2U;
            DeviceBuffer st_buf(dev.device_id(), img * num_slots);
            fill_bf16_seeded_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<__nv_bfloat16*>(st_buf.data()), (img * num_slots) / 2U, 7209U,
                -0.5F, 0.5F);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::int64_t> src_offs(B), dst_offs(B);
            for (int b = 0; b < B; ++b) {
                src_offs[b] = static_cast<std::int64_t>(b * img);
                dst_offs[b] = static_cast<std::int64_t>((cfg.inplace ? b : (B + b)) * img);
            }
            auto d_so = alloc_t(dev, DType::I64, {B});
            auto d_do = alloc_t(dev, DType::I64, {B});
            CUDA_CHECK(cudaMemcpy(d_so.t.data, src_offs.data(), B * 8U, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_do.t.data, dst_offs.data(), B * 8U, cudaMemcpyHostToDevice));
            PleConvStateView sv_before{};
            sv_before.state.arena_base               = st_buf.span();
            sv_before.state.src_offsets              = d_so.t;
            sv_before.state.dst_offsets              = d_so.t;
            sv_before.state.image_bytes              = img;
            sv_before.state.num_seqs                 = B;
            sv_before.history_field.dtype            = DType::BF16;
            sv_before.history_field.per_layer_bytes  = static_cast<std::size_t>(D) * 9 * 2U;
            sv_before.history_field.layer_stride_bytes = img;
            sv_before.history_field.layers           = 1;
            PleConvStateView sv_after = sv_before;
            sv_after.state.src_offsets = d_do.t;
            sv_after.state.dst_offsets = d_do.t;

            const std::size_t ws_b = ple_gate_conv_add_workspace_capacity_bytes(H, T, B, true);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(4096, ws_b));
            WorkspaceArena ws(ws_buf.span());
            PleProjectionView proj{dkey.t, dval.t};
            PleGateParameters gp{dnk.t, dnq.t, dnc.t, 1e-6F};
            PleConvNormOutput no{dhcw.t, 1e-6F, dnorm.t};

            const auto st = run_timing(dev, cfg, flush, [&]() {
                ple_gate_conv_add(proj, dres.t, gp, dkern.t, dvc.t, sv_before, nullptr, &sv_after,
                                  &dlv.t, dres_out.t, &no, ws, exec);
            });
            // External logical bytes (BF16):
            // Per token: read key(4H)+val(H)+res(4H) + write upd(4H)+norm(4H) = 17*H*2B
            // Per seq state: read history(min(T,9)? no: full 9 cols shift/read) + write after(9 cols) = 18*4H*2B
            // Weights: 4 norm vecs (4*4H) + 4 conv taps (4*4H) = 32*H*2B
            const double bytes = (17.0 * H * T * B + 72.0 * H * B + 32.0 * H) * 2.0;
            const auto chk     = evaluate_roofline_check(
                hw, st, WorkloadModel::total_io(bytes), make_measure_cfg(cfg).cache);
            audit.record(chk);
            const double bw    = bytes / (st.median_us * 1e3);
            std::printf("PLE_gate_conv_add H=%4d T=%4d B=%3d | med=%8.3f us | BW=%7.1f GB/s (%5.1f%%) | MEM%s\n",
                        H, T, B, st.median_us, bw, 100.0 * bw / peak_bw,
                        chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "");
        }
    }

    // 3. ple_state_extract (Speculative verify tail extraction, R=8, B=1..256)
    for (int H : {2560, 5120}) {
        const int D = H * 4, R = 8;
        for (int B : {1, 16, 64, 256}) {
            auto drec = alloc_t(dev, DType::BF16, {D, R, B}, 7301U, -0.5F, 0.5F);
            std::vector<std::int32_t> h_acc(B, 4), h_ro(B, 0), h_lv(B, 1);
            auto d_acc = alloc_t(dev, DType::I32, {B});
            auto d_ro  = alloc_t(dev, DType::I32, {B});
            auto d_lv  = alloc_t(dev, DType::I32, {B});
            CUDA_CHECK(cudaMemcpy(d_acc.t.data, h_acc.data(), static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ro.t.data, h_ro.data(), static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_lv.t.data, h_lv.data(), static_cast<std::size_t>(B) * 4U, cudaMemcpyHostToDevice));
            const std::size_t img = ((static_cast<std::size_t>(D) * 9 * 2U + 255U) / 256U) * 256U;
            const std::size_t num_slots = cfg.inplace ? static_cast<std::size_t>(B)
                                                      : static_cast<std::size_t>(B) * 2U;
            DeviceBuffer st_buf(dev.device_id(), img * num_slots);
            fill_bf16_seeded_kernel<<<512, 256, 0, cuda_stream_of(exec)>>>(
                reinterpret_cast<__nv_bfloat16*>(st_buf.data()), (img * num_slots) / 2U, 7302U,
                -0.5F, 0.5F);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            std::vector<std::int64_t> src_offs(B), dst_offs(B);
            for (int b = 0; b < B; ++b) {
                src_offs[b] = static_cast<std::int64_t>(b * img);
                dst_offs[b] = static_cast<std::int64_t>((cfg.inplace ? b : (B + b)) * img);
            }
            auto d_so = alloc_t(dev, DType::I64, {B});
            auto d_do = alloc_t(dev, DType::I64, {B});
            CUDA_CHECK(cudaMemcpy(d_so.t.data, src_offs.data(), static_cast<std::size_t>(B) * 8U, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_do.t.data, dst_offs.data(), static_cast<std::size_t>(B) * 8U, cudaMemcpyHostToDevice));
            PleConvStateView sv_before{};
            sv_before.state.arena_base                 = st_buf.span();
            sv_before.state.src_offsets                = d_so.t;
            sv_before.state.dst_offsets                = d_so.t;
            sv_before.state.image_bytes                = img;
            sv_before.state.num_seqs                   = B;
            sv_before.history_field.dtype              = DType::BF16;
            sv_before.history_field.per_layer_bytes    = static_cast<std::size_t>(D) * 9 * 2U;
            sv_before.history_field.layer_stride_bytes = img;
            sv_before.history_field.layers             = 1;
            PleConvStateView sv_after = sv_before;
            sv_after.state.src_offsets = d_do.t;
            sv_after.state.dst_offsets = d_do.t;
            PleConvRecordReadView rv{drec.t, d_ro.t};
            const auto st = run_timing(dev, cfg, flush, [&]() {
                ple_state_extract(sv_before, rv, d_acc.t, sv_after, d_lv.t, exec);
            });
            const double bytes = 18.0 * D * B * 2.0;
            const auto chk     = evaluate_roofline_check(
                hw, st, WorkloadModel::total_io(bytes), make_measure_cfg(cfg).cache);
            audit.record(chk);
            const double bw    = bytes / (st.median_us * 1e3);
            std::printf("PLE_state_extract H=%4d R=%2d B=%3d | med=%8.3f us | BW=%7.1f GB/s (%5.1f%%) | MEM%s\n",
                        H, R, B, st.median_us, bw, 100.0 * bw / peak_bw,
                        chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "");
        }
    }
}

void bench_dgc_suite(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                     const HardwareRoofline& hw, AuditSummary& audit) {
    const auto exec = dev.compute_view();
    std::printf("\n=== Dynamic Grouped Conv Benchmark (H=5120, W=1..2048, B=1..256, group=16) ===\n");
    const int H = 5120, G = H / 16;
    auto dbase = alloc_t(dev, DType::BF16, {H, 2, 2}, 7401U, -0.25F, 0.25F);
    for (auto [W, B] : std::vector<std::pair<int, int>>{
             {1, 1}, {1, 16}, {1, 64}, {1, 256}, {8, 1}, {8, 4}, {8, 16}, {8, 64}, {8, 256}, {64, 1}, {512, 1}, {2048, 1}}) {
        auto dx   = alloc_t(dev, DType::BF16, {H, W, B}, 7402U, -1.0F, 1.0F);
        auto ddel = alloc_t(dev, DType::BF16, {4 * G, W, B}, 7403U, -0.25F, 0.25F);
        auto dres = alloc_t(dev, DType::BF16, {H, W, B}, 7404U, -1.0F, 1.0F);
        auto dout = alloc_t(dev, DType::BF16, {H, W, B});
        DynamicGroupedConvOptions opts{};
        opts.group_size = 16;
        opts.side       = 1;
        opts.residual   = &dres.t;
        Tensor& out_t = cfg.inplace ? dres.t : dout.t;
        const auto st = run_timing(dev, cfg, flush, [&]() {
            dynamic_grouped_conv(dx.t, dbase.t, ddel.t, out_t, exec, opts);
        });
        const double peak_bw = common::target_chip_profile(dev.device_id()).hbm_bw_gbps;
        // Read x(H*W*B) + res(H*W*B) + delta(4*G*W*B) + base(4*H) + write out(H*W*B), all BF16
        const double bytes = (3.0 * H * W * B + 4.0 * G * W * B + 4.0 * H) * 2.0;
        const auto chk     = evaluate_roofline_check(
            hw, st, WorkloadModel::total_io(bytes), make_measure_cfg(cfg).cache);
        audit.record(chk);
        const double bw    = bytes / (st.median_us * 1e3);
        std::printf("dynamic_grouped_conv H=%d W=%4d B=%3d | med=%8.3f us | BW=%7.1f GB/s (%5.1f%%) | MEM%s\n",
                    H, W, B, st.median_us, bw, 100.0 * bw / peak_bw,
                    chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "");
    }
}

} // namespace

int main(int argc, char** argv) {
    BenchCfg cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--suite" && i + 1 < argc) { cfg.suite = argv[++i]; }
        else if (a == "--graph" && i + 1 < argc) { cfg.use_graph = (std::stoi(argv[++i]) != 0); }
        else if (a == "--cold" && i + 1 < argc) { cfg.cold_cache = (std::stoi(argv[++i]) != 0); }
        else if (a == "--inplace" && i + 1 < argc) { cfg.inplace = (std::stoi(argv[++i]) != 0); }
        else if (a == "--warmup" && i + 1 < argc) { cfg.warmup = std::stoi(argv[++i]); }
        else if (a == "--repeat" && i + 1 < argc) { cfg.repeat = std::stoi(argv[++i]); }
        else if (a == "--flush-mib" && i + 1 < argc) { cfg.flush_mib = std::stoull(argv[++i]); }
        else if (a == "--engram-tokens" && i + 1 < argc) {
            cfg.engram_tokens = parse_tokens(argv[++i]);
            if (cfg.engram_tokens.empty() ||
                *std::min_element(cfg.engram_tokens.begin(), cfg.engram_tokens.end()) < 1) {
                throw std::invalid_argument("expected positive Engram token counts");
            }
        }
        else if (a == "--mhc-columns" && i + 1 < argc) {
            std::istringstream columns(argv[++i]);
            std::string item;
            cfg.mhc_columns.clear();
            while (std::getline(columns, item, ',')) {
                std::size_t consumed = 0;
                const int m = std::stoi(item, &consumed);
                if (consumed != item.size() || m < 1 || m > kMaxMhcColumns)
                    throw std::invalid_argument("expected mHC columns in [1,8192]");
                cfg.mhc_columns.push_back(m);
            }
            if (cfg.mhc_columns.empty()) throw std::invalid_argument("missing mHC columns");
        }
        else if (a == "--body-timing") { cfg.use_graph = true; }
        else if (a == "--graph-batch" && i + 1 < argc) { cfg.graph_batch = std::stoi(argv[++i]); }
    }
    const auto mcfg = make_measure_cfg(cfg);
    validate_unindexed_measure_config(mcfg);

    DeviceContext dev(0);
    L2FlushContext flush(dev, cfg.flush_mib << 20);
    flush.wake_clocks(dev);
    const auto hw = detect_roofline(dev, &flush);
    AuditSummary audit{};

    if (cfg.suite == "all" || cfg.suite == "engram") {
        bench_engram_suite(dev, cfg, flush, hw, audit);
    }
    if (cfg.suite == "all" || cfg.suite == "mhc") { bench_mhc_suite(dev, cfg, flush, hw, audit); }
    const bool has_hc_ple = ops::common::target_capabilities().has_hc_ple;
    if ((cfg.suite == "all" && has_hc_ple) || cfg.suite == "hc") { bench_hc_suite(dev, cfg, flush, hw, audit); }
    if ((cfg.suite == "all" && has_hc_ple) || cfg.suite == "ple") { bench_ple_suite(dev, cfg, flush, hw, audit); }
    if (cfg.suite == "all" || cfg.suite == "dgc") { bench_dgc_suite(dev, cfg, flush, hw, audit); }
    print_audit_footer(flush, mcfg, hw, audit);
    return 0;
}
