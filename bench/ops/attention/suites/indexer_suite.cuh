#pragma once

#include "../workload_builder.cuh"
#include "ninfer/ops/attention/indexer.h"

#include <cuda_fp8.h>

#include <optional>

namespace ninfer::ops::bench_attn {
namespace indexer_bench {

// Generate the same signed inputs for every sweep without mirroring multi-GiB
// histories on the host. Keys are laid out in permuted physical pages.
__device__ inline float sample(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return (int(x % 1025) - 512) / 512.f;
}

static __global__ void fill_queries(__nv_bfloat16* q, float* w, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(n) * 4096) q[i] = __float2bfloat16(sample(i + 719));
    if (i < unsigned(n) * 32) w[i] = sample(i + 2071);
}

static __global__ void fill_keys(unsigned char* arena, int stride, bool fp8) {
    __shared__ float x[128];
    const int i = threadIdx.x, g = blockIdx.x;
    auto* page    = arena + std::size_t(g / 16) * stride;
    const float v = __bfloat162float(__float2bfloat16(sample(g * 128u + i + 3307)));
    if (!fp8) {
        reinterpret_cast<__nv_bfloat16*>(page)[(g % 16) * 128 + i] = __float2bfloat16(v);
        return;
    }
    x[i] = v;
    for (int d = 1; d < 128; d *= 2) {
        __syncthreads();
        if (!(i & d)) {
            float a = x[i], b = x[i + d];
            x[i]     = a + b;
            x[i + d] = a - b;
        }
    }
    __syncthreads();
    const float y = x[i] * 0.08838834764831845f;
    __syncthreads();
    x[i] = fabsf(y);
    for (int d = 64; d; d /= 2) {
        __syncthreads();
        if (i < d) x[i] = fmaxf(x[i], x[i + d]);
    }
    __syncthreads();
    const int e            = x[0] ? int(ceilf(log2f(x[0] / 448.f))) : 0;
    page[g % 16 * 128 + i] = __nv_fp8_e4m3(ldexpf(y, -e)).__x;
    if (!i) page[2048 + g % 16] = e + 127;
}

struct Case {
    int batch, tokens, capacity;
    const char* layout = "dense";
};

inline void run(DeviceContext& dev, bench::HardwareRoofline hw, const BenchConfig& cfg,
                const bench::L2FlushContext& flush, std::vector<BenchRecord>& records,
                Case c, bool fp8) {
    const std::string mode = c.layout, fmt = fp8 ? "fp8" : "bf16";
    const bool ragged = mode == "ragged", replay = mode == "replay";
    const int b = c.batch, t = c.tokens, n = ragged ? t + b - 1 : b * t;
    const int cols = ragged ? n : t, rows = ragged ? 1 : b;
    const int pages = (c.capacity + 63) / 64, stride = fp8 ? 2304 : 4096;
    const auto exec   = dev.execution_view();
    const auto stream = cuda_stream_of(exec);
    const int id = dev.device_id(), sms = dev.multiprocessor_count();
    SparseBlockIndexerGeometry g{128, 32, 4, 512, true, fp8};
    const auto bytes =
        ragged ? sparse_block_indexer_ragged_workspace_capacity_bytes(g, 1, n, 1, b, sms)
               : sparse_block_indexer_workspace_capacity_bytes(g, b, 1, t, sms);
    const auto arena_bytes   = std::size_t(pages) * b * stride;
    const std::string series = mode + " B=" + std::to_string(b) + " T=" + std::to_string(t);
    const auto required      = arena_bytes + bytes + std::size_t(n) * (8192 + 128 + 2048 + 12) +
                          b * (pages + 3) * sizeof(int);
    if (!fits_vram(required)) {
        std::printf("indexer OOM %s %s capacity=%d requested=%zu\n", fmt.c_str(), series.c_str(),
                    c.capacity, required);
        return;
    }
    DeviceBuffer arena(id, arena_bytes), table(id, b * pages * 4), q(id, std::size_t(n) * 8192),
        w(id, n * 128), ids(id, n * 2048), counts(id, n * 4), ends(id, n * 4), pos(id, n * 4),
        selectors(id, b * 4), valid(id, b * 4), cu(id, (b + 1) * 4), scratch(id, bytes);
    fill_queries<<<n * 16, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(q.data()),
                                             reinterpret_cast<float*>(w.data()), n);
    fill_keys<<<b * pages * 16, 128, 0, stream>>>(reinterpret_cast<unsigned char*>(arena.data()),
                                                  stride, fp8);
    CUDA_CHECK(cudaGetLastError());
    std::vector<int> pt(b * pages), table_rows(b), offsets(b + 1);
    int multiplier = 17;
    while (std::gcd(multiplier, b * pages) != 1) multiplier += 2;
    for (int i = 0; i < b; ++i) {
        table_rows[i]  = b - 1 - i;
        offsets[i + 1] = offsets[i] + (ragged && i ? 1 : t);
        for (int p = 0; p < pages; ++p) {
            int physical = ((i * pages + p) * multiplier + b * pages / 2) % (b * pages);
            pt[table_rows[i] * pages + p] = physical * (stride / 256);
        }
    }
    auto upload = [&](DeviceBuffer& buf, const std::vector<int>& v) {
        CUDA_CHECK(
            cudaMemcpyAsync(buf.data(), v.data(), buf.size(), cudaMemcpyHostToDevice, stream));
    };
    upload(table, pt);
    upload(selectors, table_rows);
    upload(cu, offsets);
    PagedKvTrackView tr{};
    tr.arena_base        = arena.span();
    tr.page_table        = Tensor(table.span(), DType::I32, {pages, b});
    tr.max_pages_per_seq = pages;
    tr.block_tokens      = 64;
    tr.residency         = context::TrackResidency::DeviceResident;
    tr.num_planes        = fp8 ? 2 : 1;
    tr.planes[0]         = {0,
                            0,
                    fp8 ? DType::FP8_E4M3FN : DType::BF16,
                    fp8 ? context::KvQuantFormat::Fp8Group128Ue8m0 : context::KvQuantFormat::None,
                            128,
                            1,
                            1};
    if (fp8) tr.planes[1] = {2048, 0, DType::U8, context::KvQuantFormat::Fp8Group128Ue8m0, 1, 1, 1};
    SparseBlockSelection out{Tensor(ids.span(), DType::I32, {512, cols, rows}),
                             Tensor(counts.span(), DType::I32, {cols, rows}),
                             Tensor(ends.span(), DType::I32, {cols, rows})};
    Tensor queries(q.span(), DType::BF16, {128, 32, cols, rows});
    Tensor weights(w.span(), DType::FP32, {32, cols, rows});
    Tensor positions(pos.span(), DType::I32, {cols, rows});
    Tensor row_ids(selectors.span(), DType::I32, {b});
    WorkspaceArena workspace(scratch.span());
    auto invoke = [&] {
        if (ragged) {
            RaggedBatchView batch{};
            batch.positions    = positions;
            batch.table_rows   = row_ids;
            batch.cu_seqlens   = Tensor(cu.span(), DType::I32, {b + 1});
            batch.total_tokens = n;
            batch.num_seqs     = b;
            batch.max_seqlen   = t;
            sparse_block_indexer(queries, weights, tr, 0, batch, g, workspace, out, exec);
        } else {
            sparse_block_indexer(queries, weights, tr, 0, positions,
                                 Tensor(valid.span(), DType::I32, {b}), row_ids, g, workspace, out,
                                 exec);
        }
    };
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const bool graph = resolve_graph(cfg, true);
    bench::MeasureConfig mcfg = make_attn_measure_cfg(cfg, graph, /*calls=*/1, /*condition_us=*/200);
    mcfg.timing = graph ? bench::TimingMode::GraphBody : bench::TimingMode::Eager;
    std::optional<bench::CapturedGraphRunner> runner;
    const auto lengths = replay ? std::vector<int>{512, 2048, 16384, 131072, 262144, 1048576}
                                : std::vector<int>{c.capacity};
    for (int length : lengths) {
        std::vector<int> live(b), p(n, -1);
        double io = 8. * n + 4. * b, flops = 0.;
        for (int i = 0; i < b; ++i) {
            const int end = i && mode == "skew" ? 512 : i && ragged ? 4096 : length;
            live[i]       = std::min(end, offsets[i + 1] - offsets[i]);
            if (mode == "padded") live[i] = (i % 4) ? 0 : live[i] - i / 4;
            int largest = 0;
            for (int j = 0; j < live[i]; ++j) {
                int index = offsets[i] + j;
                p[index]  = end - live[i] + j;
                int pools = (p[index] + 1) / 4;
                io += 4 + 4 * std::min(512, pools);
                if (pools <= 512) continue;
                largest = pools;
                flops += 8192. * pools;
                io += 8192 + 128;
            }
            if (largest) io += largest * (fp8 ? 129 : 256) + 4 + 4 * ((largest + 15) / 16);
        }
        upload(pos, p);
        upload(valid, live);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (graph && !runner.has_value()) {
            runner = bench::CapturedGraphRunner::capture(dev, mcfg, invoke);
        }
        const auto ts = graph ? runner->run_samples(flush)
                              : bench::measure_op(dev, mcfg, flush, invoke);
        hw.dram_spec_gbs = hw.sustained_read_gbs;
        auto r = evaluate_roofline(hw, "indexer", series, series + " L=" + std::to_string(length),
                                   fmt, length, b, t, length, graph, cfg.cold_cache, ts, flops, io,
                                   fp8 ? hw.fp8_f32_tflops : hw.bf16_f32_tflops,
                                   "ws=" + std::to_string(bytes) + (t > length ? " padded" : ""));
        print_record(r);
        records.push_back(r);
    }
}

} // namespace indexer_bench

inline void run_indexer_suite(DeviceContext& dev, const bench::HardwareRoofline& hw,
                              const BenchConfig& cfg, const bench::L2FlushContext& flush,
                              std::vector<BenchRecord>& records,
                              std::vector<indexer_bench::Case> cases) {
    if (cfg.repeat < 1 || cfg.warmup < 1)
        throw std::invalid_argument("invalid indexer timing counts");
    const bool full = cfg.profile == "full";
    if (cases.empty()) {
        for (int b : {1, 4, 16, 64})
            for (int l = 2048; l <= 1048576; l *= 2)
                for (int t : {1, 2, 4, 8, 16, 64, 256, 1024, 4096}) {
                    if (!full && (b != 1 || (l != 4096 && l != 65536 && l != 1048576) || t > 256))
                        continue;
                    cases.push_back({b, t, l});
                }
        cases.push_back({8, 1, 65536, "skew"});
        cases.push_back({16, 8, 65536, "padded"});
        cases.push_back({8, 256, 65536, "ragged"});
        cases.push_back({1, 8, 1048576, "replay"});
    }
    if (cfg.format != "all" && cfg.format != "bf16" && cfg.format != "fp8")
        throw std::invalid_argument("indexer format must be bf16 or fp8");
    for (bool fp8 : {false, true}) {
        if (cfg.format != "all" && cfg.format != (fp8 ? "fp8" : "bf16")) continue;
        for (auto c : cases) indexer_bench::run(dev, hw, cfg, flush, records, c, fp8);
    }
}
} // namespace ninfer::ops::bench_attn
