#pragma once

#include "roofline_model.h"
#include "common/target_hardware.h"
#include "../common/bench_harness.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/sliding_window.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace ninfer::ops::bench_attn {

struct BenchConfig {
    std::string suite     = "all";
    std::string format    = "all";
    std::string profile   = "quick"; // quick | full
    std::string graph     = "auto";  // auto | 1 | 0
    std::string json      = "";
    bool cold_cache       = true;
    bool body_timing      = false;
    int warmup            = 5;
    int repeat            = 20;
    std::size_t flush_mib = 0;
};

[[nodiscard]] inline bench::MeasureConfig make_attn_measure_cfg(const BenchConfig& cfg,
                                                                bool use_graph, int calls = 1,
                                                                std::uint32_t condition_us = 0) {
    const bench::TimingMode timing =
        !use_graph ? bench::TimingMode::Eager
                   : (cfg.body_timing ? bench::TimingMode::GraphBody
                                      : bench::TimingMode::GraphLaunch);
    return bench::MeasureConfig{
        .cache            = cfg.cold_cache ? bench::CacheProtocol::ColdPerCall
                                           : bench::CacheProtocol::WarmUpperBound,
        .timing           = timing,
        .warmup           = cfg.warmup,
        .repeat           = cfg.repeat,
        .calls_per_sample = calls,
        .condition_us     = condition_us,
    };
}

template <class LaunchFn>
[[nodiscard]] inline bench::TimingStats
time_attn_op(const DeviceContext& dev, const BenchConfig& cfg, bool use_graph,
             const bench::L2FlushContext& flush, LaunchFn&& fn) {
    return bench::measure_op(dev, make_attn_measure_cfg(cfg, use_graph), flush,
                             std::forward<LaunchFn>(fn));
}

[[nodiscard]] inline bool want_suite(const BenchConfig& cfg, const char* name) {
    return cfg.suite == "all" || cfg.suite == name;
}

[[nodiscard]] inline AttentionKvFormat make_format_by_name(const std::string& name,
                                                           std::uint32_t block_tokens = 64);

[[nodiscard]] inline bool want_format(const BenchConfig& cfg, const char* name) {
    if (cfg.format == "all") {
        const auto fmt = make_format_by_name(name);
        return ops::common::target_capabilities().supports_attention_kv(fmt.k_quant, fmt.v_quant);
    }
    return cfg.format == name;
}

[[nodiscard]] inline bool resolve_graph(const BenchConfig& cfg, bool default_graph) {
    if (cfg.graph == "1") { return true; }
    if (cfg.graph == "0") { return false; }
    return default_graph;
}

[[nodiscard]] inline AttentionKvFormat make_format_by_name(const std::string& name,
                                                           std::uint32_t block_tokens) {
    if (name == "int8")  { return make_kv_format_int8_g64(block_tokens); }
    if (name == "fp8")   { return make_kv_format_fp8_g128(block_tokens); }
    if (name == "nvfp4") { return make_kv_format_nvfp4_g16(block_tokens); }
    if (name == "k8v4")  { return make_kv_format_k8v4(block_tokens); }
    return make_kv_format_bf16(block_tokens);
}

static __global__ void fill_u32_pattern_kernel(std::uint32_t* __restrict__ dst, std::size_t n,
                                               std::uint32_t pat) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = pat;
    }
}

inline void fill_bf16_fast(const DeviceContext& dev, void* ptr, std::size_t count,
                           std::uint64_t seed) {
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 4096));
    bench::fill_bf16_uniform_kernel<<<blocks, 256, 0, ninfer::cuda_stream_of(dev.compute_view())>>>(
        static_cast<__nv_bfloat16*>(ptr), count, seed, -0.5F, 0.5F);
    CUDA_CHECK(cudaGetLastError());
}

// Fast, finite, non-NaN paged KV arena with deterministic bijective scrambled page table
// (simulating real continuous-batching / prefix-caching physical fragmentation).
struct BenchPagedKv {
    DeviceBuffer arena;
    DeviceBuffer pt_buf;
    PagedKvTrackView track{};
    std::size_t page_bytes = 0;

    static BenchPagedKv create(const DeviceContext& dev, AttentionHeadGeometry g,
                               const AttentionKvFormat& fmt, std::int32_t num_rows,
                               std::uint32_t max_pages, std::uint32_t swa_blocks = 0) {
        auto align256 = [](std::size_t n) { return (n + 255U) & ~std::size_t{255}; };
        auto data_row_bytes = [&](context::KvQuantFormat q, DType dt) -> std::size_t {
            if (q == context::KvQuantFormat::None) {
                return static_cast<std::size_t>(g.head_dim) * (dt == DType::FP32 ? 4U : 2U);
            }
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
                return static_cast<std::size_t>(g.head_dim) / 2U;
            }
            return static_cast<std::size_t>(g.head_dim);
        };
        auto scale_row_bytes = [&](context::KvQuantFormat q) -> std::size_t {
            if (q == context::KvQuantFormat::Int8Group64F16) {
                return (static_cast<std::size_t>(g.head_dim) / 64U) * 2U;
            }
            if (q == context::KvQuantFormat::Fp8Group128Ue8m0) {
                return static_cast<std::size_t>(g.head_dim) / 128U;
            }
            if (q == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
                return static_cast<std::size_t>(g.head_dim) / 16U;
            }
            return 0U;
        };

        const std::size_t rpp      = static_cast<std::size_t>(g.kv_heads) * fmt.block_tokens;
        const std::size_t k_bytes  = align256(rpp * data_row_bytes(fmt.k_quant, DType::BF16));
        const std::size_t v_bytes  = align256(rpp * data_row_bytes(fmt.v_quant, fmt.v_unquantized_dtype));
        const bool has_sc          = fmt.k_quant != context::KvQuantFormat::None ||
                                     fmt.v_quant != context::KvQuantFormat::None;
        const std::size_t ks_bytes = has_sc ? align256(rpp * scale_row_bytes(fmt.k_quant)) : 0U;
        const std::size_t vs_bytes = has_sc ? align256(rpp * scale_row_bytes(fmt.v_quant)) : 0U;
        const std::size_t pbytes   = k_bytes + v_bytes + ks_bytes + vs_bytes;

        const std::uint32_t total_pages = static_cast<std::uint32_t>(num_rows) * max_pages;
        const std::size_t total_bytes   = static_cast<std::size_t>(total_pages) * pbytes;
        DeviceBuffer arena(dev.device_id(), total_bytes);

        // Fill with clean finite non-zero bit pattern (0x38383838 is finite BF16/FP16/FP8/INT8/NVFP4/UE8M0!)
        // Wait: 0x3838 = BF16 (~4.4e-5), FP16 (~0.52), FP8 0x38 (+1.0), UE8M0 0x7c? Let's use 0x3c003c00
        // for unquantized (1.0 in FP16, 0.0078 in BF16) and 0x38383838 for quantized (valid E4M3=1.0, UE8M0=2^-71 -> fine!).
        // Fill arena with realistic finite non-subnormal bit patterns!
        // Note: UE8M0 normal scale is 0x7c (~0.125, inside fast FP16 range [113,142]),
        // F16 scale is 0x3c00 (1.0), NVFP4 E4M3 scale is 0x38 (1.0).
        // Using 0x7c7c7c7c for FP8-scale-bearing arenas is finite in FP8 data too (~0.25? wait:
        // 0x7c in E4M3 is 384.0 finite; 0x38 in E4M3 is 1.0). Fill exact per-plane pattern cleanly!
        const std::uint32_t data_pat = has_sc ? 0x38383838U : 0x3c003c00U;
        const std::uint32_t ksc_pat =
            (fmt.k_quant == context::KvQuantFormat::Fp8Group128Ue8m0)
                ? 0x7c7c7c7cU
                : (fmt.k_quant == context::KvQuantFormat::Int8Group64F16 ? 0x3c3c3c3cU : 0x38383838U);
        const std::uint32_t vsc_pat =
            (fmt.v_quant == context::KvQuantFormat::Fp8Group128Ue8m0)
                ? 0x7c7c7c7cU
                : (fmt.v_quant == context::KvQuantFormat::Int8Group64F16 ? 0x3c3c3c3cU : 0x38383838U);
        const std::size_t u32s = total_bytes / 4U;
        fill_u32_pattern_kernel<<<4096, 256, 0, ninfer::cuda_stream_of(dev.compute_view())>>>(
            reinterpret_cast<std::uint32_t*>(arena.data()), u32s, data_pat);
        if (has_sc && (ksc_pat != data_pat || vsc_pat != data_pat)) {
            // Fast 1-kernel per-page scale plane fill
            for (std::uint32_t pass = 0; pass < 2U; ++pass) {
                const std::size_t off = (pass == 0U) ? (k_bytes + v_bytes) : (k_bytes + v_bytes + ks_bytes);
                const std::size_t len = (pass == 0U) ? ks_bytes : vs_bytes;
                const std::uint32_t sp = (pass == 0U) ? ksc_pat : vsc_pat;
                if (len == 0U || sp == data_pat) { continue; }
                // Strided fill across pages using cudaMemset2DAsync (hardware copy engine, <0.2ms!)
                CUDA_CHECK(cudaMemset2DAsync(arena.data() + off, pbytes,
                                             static_cast<int>(sp & 0xffU), len, total_pages,
                                             ninfer::cuda_stream_of(dev.compute_view())));
            }
        }
        CUDA_CHECK(cudaGetLastError());

        // Deterministic bijective scrambled page table (Coprime stride permutation)
        std::uint32_t stride = 2654435761U % std::max(total_pages, 1U);
        if (stride == 0U) { stride = 1U; }
        while (std::gcd(stride, std::max(total_pages, 1U)) != 1U) { ++stride; }
        std::vector<std::int32_t> h_pt(total_pages);
        for (std::uint32_t i = 0; i < total_pages; ++i) {
            const std::uint32_t phys = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(i) * stride + 17ULL) % total_pages);
            const std::uint64_t off = static_cast<std::uint64_t>(phys) * pbytes;
            h_pt[i]                 = static_cast<std::int32_t>(off >> 8);
        }
        DeviceBuffer pt_buf(dev.device_id(), h_pt.size() * sizeof(std::int32_t));
        pt_buf.copy_from_host(h_pt.data(), h_pt.size() * sizeof(std::int32_t));

        PagedKvTrackView tr{};
        tr.arena_base            = arena.span();
        tr.page_table            = Tensor(pt_buf.span(), DType::I32,
                                          {static_cast<std::int32_t>(max_pages), num_rows});
        tr.residency             = context::TrackResidency::DeviceResident;
        tr.block_tokens          = fmt.block_tokens;
        tr.max_pages_per_seq     = max_pages;
        tr.sliding_window_blocks = swa_blocks;
        tr.cp_rank               = 0;
        tr.cp_size               = 1;
        tr.record_bytes          = pbytes;
        tr.num_planes            = has_sc ? 4U : 2U;
        tr.planes[0] = {0, k_bytes, DType::BF16, fmt.k_quant, static_cast<std::uint32_t>(g.head_dim),
                        static_cast<std::uint32_t>(g.kv_heads), 1, 1};
        tr.planes[1] = {k_bytes, v_bytes, fmt.v_unquantized_dtype, fmt.v_quant,
                        static_cast<std::uint32_t>(g.head_dim), static_cast<std::uint32_t>(g.kv_heads),
                        1, 1};
        if (has_sc) {
            tr.planes[2] = {k_bytes + v_bytes, ks_bytes, DType::U8, fmt.k_quant, 1,
                            static_cast<std::uint32_t>(g.kv_heads), 1, 1};
            tr.planes[3] = {k_bytes + v_bytes + ks_bytes, vs_bytes, DType::U8, fmt.v_quant, 1,
                            static_cast<std::uint32_t>(g.kv_heads), 1, 1};
        }
        CUDA_CHECK(cudaStreamSynchronize(ninfer::cuda_stream_of(dev.compute_view())));
        return {std::move(arena), std::move(pt_buf), tr, pbytes};
    }
};

struct DeviceI32 {
    DeviceBuffer buf;
    Tensor tensor;
    static DeviceI32 from_host(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                               const std::vector<std::int32_t>& vals) {
        DeviceBuffer b(dev.device_id(), vals.size() * sizeof(std::int32_t));
        b.copy_from_host(vals.data(), vals.size() * sizeof(std::int32_t));
        Tensor t(b.span(), DType::I32, shape);
        return {std::move(b), t};
    }
};

struct DeviceI64 {
    DeviceBuffer buf;
    Tensor tensor;
    static DeviceI64 from_host(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                               const std::vector<std::int64_t>& vals) {
        DeviceBuffer b(dev.device_id(), vals.size() * sizeof(std::int64_t));
        b.copy_from_host(vals.data(), vals.size() * sizeof(std::int64_t));
        Tensor t(b.span(), DType::I64, shape);
        return {std::move(b), t};
    }
};

// Check available device memory so huge L*B combinations never OOM on 32GB RTX 5090.
[[nodiscard]] inline bool fits_vram(std::size_t needed_bytes) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { return false; }
    return needed_bytes + (1536ULL << 20) < free_b;
}

} // namespace ninfer::ops::bench_attn
