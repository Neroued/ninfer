#include "bench/ops/common/bench_harness.h"
#include "common/attention/csa2_operands.h"
#include "common/testing/attention/csa2_reference.h"
#include "cuda_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/csa2.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {

constexpr double kSparkReadGbs  = 269.301537342;
constexpr double kSparkWriteGbs = 196.765558919;
constexpr double kSparkMixedGbs = 223.927109193;
constexpr double kSparkFp4Tf    = 490.937572518;
constexpr double kSparkFp8Tf    = 245.417347201;
constexpr double kSparkLaunchUs = 0.532188969969;

constexpr std::size_t kColdRotateBytes = 96ULL << 20;

struct CliConfig {
    std::string suite  = "all"; // all | indexer | cp_merge | prep
    std::string format = "all"; // all | mxfp4 | fp8
    std::string mode   = "all"; // all | c2 | l20 | l24
    std::string op     = "all"; // all | swa_prep | swa_commit | compress | index_key | block_merge | topk_merge
    int filter_cp      = 0;     // 0 = all
    int filter_l       = 0;     // 0 = all
    int filter_t       = 0;     // 0 = all
    int filter_b       = 0;     // 0 = default
    int warmup         = 4;
    int repeat         = 11;
    bool quick         = false;
    bool ncu_mode      = false;
    bool verify        = false;
    bool cold_flush    = true;
    std::string csv_path;
};

struct ResultRow {
    std::string suite;
    std::string op;
    std::string fmt;
    std::string mode;
    int b  = 1;
    int t  = 1;
    int l  = 0;
    int cp = 1;
    double med_us      = 0.0;
    double min_us      = 0.0;
    double p95_us      = 0.0;
    double read_bytes  = 0.0;
    double write_bytes = 0.0;
    double flops       = 0.0;
    double eff_bw_gbs  = 0.0;
    double eff_tflops  = 0.0;
    double rf_pct      = 0.0;
    double gate_pct    = 0.0;
    std::string bound;
    std::string status; // PASS | FAIL | LAUNCH
    std::string note;
};

__device__ inline float hash_f32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return (static_cast<int>(x % 1025U) - 512) * (1.0F / 256.0F);
}

__global__ void fill_bf16_kernel(__nv_bfloat16* dst, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __float2bfloat16_rn(hash_f32(static_cast<std::uint32_t>(i) ^ seed));
    }
}

__global__ void fill_f32_kernel(float* dst, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = hash_f32(static_cast<std::uint32_t>(i) ^ seed);
    }
}

__global__ void fill_u8_pattern_kernel(std::uint8_t* dst, std::size_t n, std::uint32_t seed) {
    auto* dst4          = reinterpret_cast<std::uint32_t*>(dst);
    const std::size_t m = n >> 2;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < m;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint32_t x = static_cast<std::uint32_t>(i) ^ seed;
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        // Keep FP8/FP4 nibbles finite and normal (avoid NaN 0x7f/0xff in E4M3).
        x &= 0x3F3F3F3FU;
        x |= 0x20202020U;
        dst4[i] = x;
    }
}

// Fill index K code + optional scale planes for a multi-page arena with realistic non-degenerate values.
__global__ void fill_index_k_pages_kernel(std::uint8_t* arena, std::size_t num_pages,
                                          std::size_t page_stride, std::size_t ik_off,
                                          std::size_t iks_off, int slots_per_page, bool is_mxfp4,
                                          bool has_idx_scale) {
    const std::size_t pg = blockIdx.x;
    if (pg >= num_pages) return;
    std::uint8_t* page = arena + pg * page_stride;
    const int tid      = threadIdx.x;
    if (is_mxfp4) {
        // 64 B codes + 4 B UE8M0 scales per slot
        const int code_words = (slots_per_page * 64) / 4;
        auto* c4             = reinterpret_cast<std::uint32_t*>(page + ik_off);
        for (int i = tid; i < code_words; i += blockDim.x) {
            std::uint32_t x = static_cast<std::uint32_t>(pg * 4099ULL + i * 131U + 17U);
            x ^= x >> 16;
            x *= 0x7feb352dU;
            c4[i] = x;
        }
        if (has_idx_scale) {
            const int scale_bytes = slots_per_page * 4;
            for (int i = tid; i < scale_bytes; i += blockDim.x) {
                page[iks_off + i] = static_cast<std::uint8_t>(125 + ((pg + i) & 3));
            }
        }
    } else {
        // 128 B E4M3 codes (+ optional 1 B UE8M0 scale per slot)
        const int code_words = (slots_per_page * 128) / 4;
        auto* c4             = reinterpret_cast<std::uint32_t*>(page + ik_off);
        for (int i = tid; i < code_words; i += blockDim.x) {
            std::uint32_t x = static_cast<std::uint32_t>(pg * 4099ULL + i * 131U + 29U);
            x ^= x >> 16;
            x *= 0x7feb352dU;
            // Valid finite E4M3 codes with varied signs and magnitudes
            std::uint32_t signs = x & 0x80808080U;
            std::uint32_t mag   = (x & 0x3F3F3F3FU) | 0x18181818U;
            c4[i]               = signs | mag;
        }
        if (has_idx_scale) {
            for (int i = tid; i < slots_per_page; i += blockDim.x) {
                page[iks_off + i] = static_cast<std::uint8_t>(124 + ((pg + i) & 3));
            }
        }
    }
}

// Fill realistic descending sorted packed U64 keys for cp_merge benchmarks.
__global__ void fill_cp_merge_keys_kernel(std::uint64_t* dst, int ranks, int q_count, int k,
                                          int id_range, int slots_per_page, bool candidates,
                                          std::uint32_t seed) {
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = ranks * q_count * k;
    if (idx >= total) return;
    const int pos_in_k = idx % k;
    const int tmp      = idx / k;
    const int q        = tmp % q_count;
    const int r        = tmp / q_count;

    // Monotonically strictly decreasing scores per rank so inputs are valid sorted Top-K streams.
    const float score = 100.0F - static_cast<float>(pos_in_k) * 0.03125F -
                        static_cast<float>((q * 7 + r * 13) & 31) * 0.0005F;
    const std::uint32_t fb = __float_as_uint(score);
    const std::uint32_t ord = (fb >> 31) ? ~fb : (fb ^ 0x80000000U);

    // Distinct valid IDs within [0, id_range) owned by rank r (for slots) or spread across id_range.
    std::uint32_t id = 0;
    if (candidates) {
        // Distinct block IDs per rank (scattered across id_range)
        const std::uint32_t stride = max(1, id_range / max(1, k * ranks));
        id = static_cast<std::uint32_t>((pos_in_k * ranks + r) * stride + ((q + seed) & 7)) %
             static_cast<std::uint32_t>(max(k * ranks, id_range));
    } else {
        // Page-owned slot ID for rank r: page_idx = (g * ranks + r), in_page = ...
        const std::uint32_t pg_idx = static_cast<std::uint32_t>(pos_in_k / slots_per_page);
        const std::uint32_t in_pg  = static_cast<std::uint32_t>(pos_in_k % slots_per_page);
        const std::uint32_t total_pages = max(1, id_range / slots_per_page);
        const std::uint32_t local_pages = max(1, total_pages / ranks);
        const std::uint32_t step        = max(1, local_pages / max(1, (k + slots_per_page - 1) / slots_per_page));
        const std::uint32_t lp          = (pg_idx * step + ((q + seed) % max(1U, step))) % local_pages;
        const std::uint32_t gp          = lp * static_cast<std::uint32_t>(ranks) + static_cast<std::uint32_t>(r);
        id                              = gp * static_cast<std::uint32_t>(slots_per_page) + in_pg;
    }
    dst[idx] = (static_cast<std::uint64_t>(ord) << 32) | static_cast<std::uint64_t>(~id);
}

inline std::size_t align256(std::size_t n) { return (n + 255ULL) & ~255ULL; }

struct RotatingTimer {
    DeviceContext& dev;
    bench::L2FlushContext& flush;
    const CliConfig& cfg;

    template <class BuildReplicaFn>
    bench::TimingStats measure_rotating(int num_replicas, BuildReplicaFn&& build_replica) {
        const auto stream = cuda_stream_of(dev.compute_view());
        if (cfg.ncu_mode) {
            auto launch0 = build_replica(0);
            launch0();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (cfg.cold_flush) flush.evict(stream);
            cudaEvent_t ev0{}, ev1{};
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            launch0();
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
            double us = static_cast<double>(ms) * 1000.0;
            return {us, us, us};
        }

        // Capture all `num_replicas` completely disjoint operand replicas inside a single
        // CUDA Graph between external events, preceded by a full >4x L2 eviction before every
        // sample. Because every replica touches disjoint cold memory spanning >= 96 MiB (when
        // single-call footprint < 96 MiB), this eliminates BOTH L2 write-back absorption illusions
        // (>100% apparent BW) AND GB10's 2.048 us single-event timer quantization floor.
        using Fn = decltype(build_replica(0));
        std::vector<Fn> fns;
        fns.reserve(static_cast<std::size_t>(num_replicas));
        for (int r = 0; r < num_replicas; ++r) { fns.push_back(build_replica(r)); }

        bench::MeasureConfig mcfg{};
        mcfg.cache            = cfg.cold_flush ? bench::CacheProtocol::ColdPerCall
                                               : bench::CacheProtocol::WarmUpperBound;
        mcfg.timing           = bench::TimingMode::GraphBody;
        mcfg.warmup           = cfg.warmup;
        mcfg.repeat           = cfg.repeat;
        mcfg.calls_per_sample = 1;
        mcfg.condition_us     = 0;

        auto runner = bench::CapturedGraphRunner::capture(
            dev, mcfg,
            [&]() {
                for (int r = 0; r < num_replicas; ++r) { fns[static_cast<std::size_t>(r)](); }
            },
            /*prime=*/true);

        auto stats = runner.run_samples(flush);
        const double inv = 1.0 / static_cast<double>(num_replicas);
        stats.median_us *= inv;
        stats.min_us *= inv;
        stats.p95_us *= inv;
        return stats;
    }
};

ResultRow make_row(std::string suite, std::string op, std::string fmt, std::string mode, int b,
                   int t, int l, int cp, const bench::TimingStats& ts, double read_b,
                   double write_b, double flops, double peak_tflops, double mem_roof_gbs,
                   double gate_pct, std::string note = {}) {
    ResultRow r{};
    r.suite       = std::move(suite);
    r.op          = std::move(op);
    r.fmt         = std::move(fmt);
    r.mode        = std::move(mode);
    r.b           = b;
    r.t           = t;
    r.l           = l;
    r.cp          = cp;
    r.med_us      = ts.median_us;
    r.min_us      = ts.min_us;
    r.p95_us      = ts.p95_us;
    r.read_bytes  = read_b;
    r.write_bytes = write_b;
    r.flops       = flops;
    r.gate_pct    = gate_pct;
    r.note        = std::move(note);

    const double total_b  = read_b + write_b;
    const double t_mem_us = (mem_roof_gbs > 0.0) ? (total_b / (mem_roof_gbs * 1e3)) : 0.0;
    const double t_cmp_us = (peak_tflops > 0.0 && flops > 0.0) ? (flops / (peak_tflops * 1e6)) : 0.0;
    const double t_work   = std::max(t_mem_us, t_cmp_us);
    const double t_roof   = std::max(t_work, kSparkLaunchUs);

    if (t_work < 3.0 * kSparkLaunchUs) {
        r.bound = "LAUNCH";
    } else if (t_mem_us >= t_cmp_us) {
        r.bound = "MEM";
    } else {
        r.bound = "COMP";
    }

    if (r.med_us > 0.0) {
        r.eff_bw_gbs = total_b / (r.med_us * 1e3);
        r.eff_tflops = flops / (r.med_us * 1e6);
        r.rf_pct     = 100.0 * t_roof / r.med_us;
    }

    if (r.bound == "LAUNCH") {
        r.status = "LAUNCH";
    } else if (gate_pct > 0.0) {
        r.status = (r.rf_pct >= gate_pct) ? "PASS" : "FAIL";
    } else {
        r.status = "INFO";
    }
    return r;
}

void print_header() {
    std::printf(
        "%-8s %-14s %-6s %-10s %4s %4s %7s %2s | %8s %8s | %7s %7s | %6s %5s %-6s %-6s %s\n",
        "SUITE", "OP", "FMT", "MODE", "B", "T", "L", "CP", "MED_US", "P95_US", "BW_GBS", "TFLOPS",
        "RF%", "GATE%", "BOUND", "STAT", "NOTE");
    std::printf("%s\n", std::string(136, '-').c_str());
}

void print_row(const ResultRow& r) {
    std::printf(
        "%-8s %-14s %-6s %-10s %4d %4d %7d %2d | %8.2f %8.2f | %7.1f %7.2f | %5.1f%% %4.0f%% %-6s %-6s %s\n",
        r.suite.c_str(), r.op.c_str(), r.fmt.c_str(), r.mode.c_str(), r.b, r.t, r.l, r.cp,
        r.med_us, r.p95_us, r.eff_bw_gbs, r.eff_tflops, r.rf_pct, r.gate_pct, r.bound.c_str(),
        r.status.c_str(), r.note.c_str());
    std::fflush(stdout);
}

// ============================================================================
// Suite 1: csa2_sparse_indexer
// ============================================================================
void run_indexer_suite(DeviceContext& dev, RotatingTimer& timer, const CliConfig& cfg,
                       std::vector<ResultRow>& rows) {
    const int dev_id  = dev.device_id();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);
    const int sms     = dev.multiprocessor_count();

    std::vector<std::string> fmts;
    if (cfg.format == "all" || cfg.format == "mxfp4") fmts.push_back("mxfp4");
    if (cfg.format == "all" || cfg.format == "fp8") fmts.push_back("fp8");

    std::vector<std::string> modes;
    if (cfg.mode == "all" || cfg.mode == "c2") modes.push_back("c2");
    if (cfg.mode == "all" || cfg.mode == "l20") modes.push_back("l20");
    if (cfg.mode == "all" || cfg.mode == "l24") modes.push_back("l24");

    std::vector<int> cps;
    if (cfg.filter_cp > 0) cps.push_back(cfg.filter_cp);
    else cps = cfg.quick ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 4};

    std::vector<int> ls;
    if (cfg.filter_l > 0) ls.push_back(cfg.filter_l);
    else if (cfg.quick) ls = {4096, 57344, 131072, 1048576};
    else ls = {512, 4096, 16384, 57344, 131072, 262144, 524288, 1048576};

    std::vector<int> ts;
    if (cfg.filter_t > 0) ts.push_back(cfg.filter_t);
    else if (cfg.quick) ts = {1, 6, 64, 256, 1024};
    else ts = {1, 3, 6, 16, 24, 64, 192, 256, 1024, 4096};

    const int max_l = *std::max_element(ls.begin(), ls.end());

    for (const auto& fmt_name : fmts) {
        const bool is_mx = (fmt_name == "mxfp4");
        const auto kvf   = is_mx ? Csa2KvFormat::native_fp4_fp8(64)
                                 : Csa2KvFormat::fp8_pertoken_static_idx(64);
        const int pt     = static_cast<int>(kvf.page_tokens);
        const bool has_idx_sc = kvf.has_index_k_scale_plane();

        for (const auto& mode_name : modes) {
            const int ratio       = (mode_name == "c2") ? 2 : 1;
            const bool is_source  = (mode_name == "l20");
            const bool is_filter  = (mode_name == "l24");
            const int spp         = pt / ratio;
            const std::size_t c_rb   = is_mx ? 256ULL : 512ULL;
            const std::size_t s_rb   = is_mx ? 32ULL : 4ULL;
            const std::size_t ik_rb  = is_mx ? 64ULL : 128ULL;
            const std::size_t iks_rb = is_mx ? 4ULL : (has_idx_sc ? 1ULL : 0ULL);

            const std::size_t c_off    = 0;
            const std::size_t s_off    = align256(spp * c_rb);
            const std::size_t ik_off   = s_off + align256(spp * s_rb);
            const std::size_t iks_off  = ik_off + align256(spp * ik_rb);
            const std::size_t p_stride = align256(iks_off + (iks_rb > 0 ? align256(spp * iks_rb) : 0ULL));

            // Allocate a large physical page pool (>= max(max_l pages, 96 MiB)) once per (fmt, mode).
            const std::size_t min_pages_for_l    = static_cast<std::size_t>((max_l + pt - 1) / pt);
            const std::size_t min_pages_for_cold = (kColdRotateBytes + p_stride - 1) / p_stride;
            const std::size_t pool_pages = std::max(min_pages_for_l, min_pages_for_cold);
            DeviceBuffer arena(dev_id, pool_pages * p_stride);
            fill_index_k_pages_kernel<<<static_cast<unsigned>(pool_pages), 128, 0, stream>>>(
                reinterpret_cast<std::uint8_t*>(arena.data()), pool_pages, p_stride, ik_off,
                iks_off, spp, is_mx, has_idx_sc);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));

            for (int cp : cps) {
                for (int L : ls) {
                    const int total_gpages = (L + pt - 1) / pt;
                    const int local_pages  = std::max(1, (total_gpages + cp - 1) / cp);
                    // Build rotating disjoint scrambled page tables inside `arena`
                    const int max_k_replicas =
                        std::max(1, static_cast<int>(pool_pages / static_cast<std::size_t>(local_pages)));
                    const int desired_replicas = std::min(max_k_replicas, 16);

                    std::vector<DeviceBuffer> pt_bufs;
                    pt_bufs.reserve(static_cast<std::size_t>(desired_replicas));
                    for (int r = 0; r < desired_replicas; ++r) {
                        std::vector<std::int32_t> h_pt(static_cast<std::size_t>(local_pages));
                        std::size_t step = 17;
                        while (local_pages > 1 && std::gcd(step, static_cast<std::size_t>(local_pages)) != 1) {
                            step += 2;
                        }
                        const std::size_t base_pg = static_cast<std::size_t>(r) * local_pages;
                        for (int p = 0; p < local_pages; ++p) {
                            const std::size_t perm = (static_cast<std::size_t>(p) * step + 7) % local_pages;
                            const std::size_t phys = base_pg + perm;
                            h_pt[static_cast<std::size_t>(p)] =
                                static_cast<std::int32_t>((phys * p_stride) >> 8);
                        }
                        DeviceBuffer pb(dev_id, h_pt.size() * sizeof(std::int32_t));
                        CUDA_CHECK(cudaMemcpy(pb.data(), h_pt.data(), pb.size(),
                                              cudaMemcpyHostToDevice));
                        pt_bufs.push_back(std::move(pb));
                    }

                    for (int T : ts) {
                        const int B = (cfg.filter_b > 0) ? cfg.filter_b : 1;
                        const int Q = B * T;
                        if (L < T) continue; // Ensure valid causal positions [L - T, L)

                        Csa2IndexerGeometry g{};
                        g.head_dim              = 128;
                        g.index_heads           = 32;
                        g.compress_ratio        = ratio;
                        g.top_k                 = 512;
                        g.candidate_topk_blocks = (is_source || is_filter) ? 2048 : 0;
                        g.candidate_block_size  = (is_source || is_filter) ? 8 : 0;
                        g.score_scale           = 0.0F;

                        const std::size_t ws_bytes = csa2_sparse_indexer_workspace_capacity_bytes(
                            g, kvf.index_k_quant, B, 1, T, sms);
                        DeviceBuffer ws_buf(dev_id, ws_bytes);
                        WorkspaceArena ws(ws_buf.span());

                        // Number of rotating replicas for Q/outputs/K
                        const std::size_t k_footprint =
                            static_cast<std::size_t>(local_pages) * spp * (ik_rb + iks_rb);
                        const std::size_t q_bytes_one = static_cast<std::size_t>(Q) * 4096 * 2;
                        const std::size_t per_rep     = k_footprint + q_bytes_one + 1;
                        const bool heavy_call =
                            (static_cast<std::int64_t>(L) * static_cast<std::int64_t>(Q) >= 4LL * 1024 * 1024);
                        int nrep = (cfg.ncu_mode || heavy_call)
                                       ? 1
                                       : std::clamp<int>(
                                             static_cast<int>((kColdRotateBytes + per_rep - 1) / per_rep),
                                             1, desired_replicas);
                        if (static_cast<std::size_t>(nrep) * q_bytes_one > (256ULL << 20)) {
                            nrep = std::max(1, static_cast<int>((256ULL << 20) / std::max<std::size_t>(1, q_bytes_one)));
                        }

                        std::vector<DeviceBuffer> q_bufs, w_bufs;
                        for (int r = 0; r < nrep; ++r) {
                            DeviceBuffer qb(dev_id, static_cast<std::size_t>(Q) * 4096 * 2);
                            DeviceBuffer wb(dev_id, static_cast<std::size_t>(Q) * 32 * 4);
                            fill_bf16_kernel<<<std::min(2048, (Q * 4096 + 255) / 256), 256, 0, stream>>>(
                                reinterpret_cast<__nv_bfloat16*>(qb.data()),
                                static_cast<std::size_t>(Q) * 4096, 1001U + r * 37U);
                            fill_f32_kernel<<<std::min(2048, (Q * 32 + 255) / 256), 256, 0, stream>>>(
                                reinterpret_cast<float*>(wb.data()),
                                static_cast<std::size_t>(Q) * 32, 2003U + r * 53U);
                            q_bufs.push_back(std::move(qb));
                            w_bufs.push_back(std::move(wb));
                        }

                        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(Q));
                        for (int b = 0; b < B; ++b) {
                            for (int t = 0; t < T; ++t) {
                                h_pos[static_cast<std::size_t>(b * T + t)] = L - T + t;
                            }
                        }
                        std::vector<std::int32_t> h_val(static_cast<std::size_t>(B), T);
                        std::vector<std::int32_t> h_rows(static_cast<std::size_t>(B), 0);

                        DeviceBuffer d_pos(dev_id, h_pos.size() * 4);
                        DeviceBuffer d_val(dev_id, h_val.size() * 4);
                        DeviceBuffer d_rows(dev_id, h_rows.size() * 4);
                        CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), d_pos.size(), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_val.data(), h_val.data(), d_val.size(), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_rows.data(), h_rows.data(), d_rows.size(), cudaMemcpyHostToDevice));

                        // Outputs (disjoint per replica so back-to-back calls inside graph never collide)
                        std::vector<DeviceBuffer> sids_bufs, scnt_bufs, skeys_bufs;
                        std::vector<DeviceBuffer> bids_bufs, bcnt_bufs, bkeys_bufs;
                        for (int r = 0; r < nrep; ++r) {
                            sids_bufs.emplace_back(dev_id, static_cast<std::size_t>(Q) * 512 * 4);
                            scnt_bufs.emplace_back(dev_id, static_cast<std::size_t>(Q) * 4);
                            skeys_bufs.emplace_back(dev_id, cp > 1 ? static_cast<std::size_t>(Q) * 512 * 8 : 256);
                            bids_bufs.emplace_back(dev_id, (is_source || is_filter)
                                                               ? static_cast<std::size_t>(Q) * 2048 * 4
                                                               : 256);
                            bcnt_bufs.emplace_back(dev_id, (is_source || is_filter)
                                                               ? static_cast<std::size_t>(Q) * 4
                                                               : 256);
                            bkeys_bufs.emplace_back(dev_id, (is_source && cp > 1)
                                                                ? static_cast<std::size_t>(Q) * 2048 * 8
                                                                : 256);
                        }

                        // Exact FLOP & unique byte accounting
                        std::uint64_t total_scored_slots = 0;
                        std::uint64_t unique_owned_slots = 0;
                        std::uint64_t total_filter_ids   = 0;

                        if (is_filter) {
                            std::vector<std::int32_t> h_bids(static_cast<std::size_t>(Q) * 2048, -1);
                            std::vector<std::int32_t> h_bcnt(static_cast<std::size_t>(Q), 0);
                            std::vector<std::uint8_t> seen_block(static_cast<std::size_t>((L + 7) / 8), 0);
                            for (int q = 0; q < Q; ++q) {
                                const int vis     = (h_pos[static_cast<std::size_t>(q)] + 1) / ratio;
                                const int nblocks = (vis + 7) / 8;
                                const int cnt     = std::min(2048, nblocks);
                                h_bcnt[static_cast<std::size_t>(q)] = cnt;
                                total_filter_ids += cnt;
                                if (cnt == nblocks) {
                                    for (int i = 0; i < cnt; ++i) {
                                        h_bids[static_cast<std::size_t>(q) * 2048 + i] = i;
                                        seen_block[static_cast<std::size_t>(i)]        = 1;
                                        if (((i * 8) / spp) % cp == 0) {
                                            total_scored_slots += std::min(8, vis - i * 8);
                                        }
                                    }
                                } else {
                                    // Deterministic scattered blocks across [0, nblocks), always pinning nblocks - 1
                                    const double step = static_cast<double>(nblocks - 1) / static_cast<double>(cnt - 1);
                                    int prev_b = -1;
                                    for (int i = 0; i < cnt; ++i) {
                                        int bid = (i + 1 == cnt)
                                                      ? (nblocks - 1)
                                                      : static_cast<int>(std::floor(i * step));
                                        if (bid <= prev_b) bid = prev_b + 1;
                                        if (bid >= nblocks) bid = nblocks - 1;
                                        prev_b = bid;
                                        h_bids[static_cast<std::size_t>(q) * 2048 + i] = bid;
                                        seen_block[static_cast<std::size_t>(bid)]      = 1;
                                        if (((bid * 8) / spp) % cp == 0) {
                                            total_scored_slots += std::min(8, vis - bid * 8);
                                        }
                                    }
                                }
                            }
                            const int max_vis = L / ratio;
                            for (std::size_t b = 0; b < seen_block.size(); ++b) {
                                if (seen_block[b] && (((b * 8) / spp) % cp == 0)) {
                                    unique_owned_slots +=
                                        static_cast<std::uint64_t>(std::min<int>(8, max_vis - static_cast<int>(b * 8)));
                                }
                            }
                            for (int r = 0; r < nrep; ++r) {
                                CUDA_CHECK(cudaMemcpy(bids_bufs[static_cast<std::size_t>(r)].data(),
                                                      h_bids.data(),
                                                      bids_bufs[static_cast<std::size_t>(r)].size(),
                                                      cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(bcnt_bufs[static_cast<std::size_t>(r)].data(),
                                                      h_bcnt.data(),
                                                      bcnt_bufs[static_cast<std::size_t>(r)].size(),
                                                      cudaMemcpyHostToDevice));
                            }
                        } else {
                            const int max_vis = L / ratio;
                            for (int q = 0; q < Q; ++q) {
                                const int vis = (h_pos[static_cast<std::size_t>(q)] + 1) / ratio;
                                const int pg  = vis / spp;
                                const int rem = vis % spp;
                                const int own_full = (pg / cp) + ((pg % cp) > 0 ? 1 : 0);
                                const int own_rem  = ((pg % cp) == 0) ? rem : 0;
                                total_scored_slots +=
                                    static_cast<std::uint64_t>(own_full) * spp + own_rem;
                            }
                            const int pg       = max_vis / spp;
                            const int rem      = max_vis % spp;
                            const int own_full = (pg / cp) + ((pg % cp) > 0 ? 1 : 0);
                            const int own_rem  = ((pg % cp) == 0) ? rem : 0;
                            unique_owned_slots =
                                static_cast<std::uint64_t>(B) * (static_cast<std::uint64_t>(own_full) * spp + own_rem);
                        }

                        CUDA_CHECK(cudaStreamSynchronize(stream));

                        PagedKvTrackView tr{};
                        tr.arena_base        = arena.span();
                        tr.residency         = context::TrackResidency::DeviceResident;
                        tr.block_tokens      = kvf.page_tokens;
                        tr.max_pages_per_seq = static_cast<std::uint32_t>(local_pages);
                        tr.cp_rank           = 0;
                        tr.cp_size           = static_cast<std::uint32_t>(cp);
                        tr.record_bytes      = p_stride;
                        tr.num_planes        = kvf.planes_per_group();
                        tr.planes[0]         = {c_off,
                                                spp * c_rb,
                                                is_mx ? DType::FP4_E2M1 : DType::FP8_E4M3FN,
                                                kvf.compressed_kv_quant,
                                                512,
                                                1,
                                                static_cast<std::uint32_t>(ratio),
                                                1};
                        tr.planes[1]         = {s_off,
                                                spp * s_rb,
                                                is_mx ? DType::FP8_E4M3FN : DType::FP32,
                                                kvf.compressed_kv_quant,
                                                is_mx ? static_cast<std::uint32_t>(s_rb) : 1U,
                                                1,
                                                static_cast<std::uint32_t>(ratio),
                                                1};
                        tr.planes[2]         = {ik_off,
                                                spp * ik_rb,
                                                is_mx ? DType::FP4_E2M1 : DType::FP8_E4M3FN,
                                                kvf.index_k_quant,
                                                128,
                                                1,
                                                static_cast<std::uint32_t>(ratio),
                                                1};
                        if (tr.num_planes > 3U) {
                            tr.planes[3] = {iks_off,
                                            spp * iks_rb,
                                            DType::UE8M0,
                                            kvf.index_k_quant,
                                            static_cast<std::uint32_t>(iks_rb),
                                            1,
                                            static_cast<std::uint32_t>(ratio),
                                            1};
                        }

                        Tensor t_pos(d_pos.span(), DType::I32, {T, B});
                        Tensor t_val(d_val.span(), DType::I32, {B});
                        Tensor t_rows(d_rows.span(), DType::I32, {B});

                        std::vector<Csa2CandidateBlockSelection> cand_sels(static_cast<std::size_t>(nrep));
                        std::vector<Csa2IndexerSelection> out_sels(static_cast<std::size_t>(nrep));
                        for (int r = 0; r < nrep; ++r) {
                            const auto ru = static_cast<std::size_t>(r);
                            if (is_source || is_filter) {
                                cand_sels[ru].block_ids =
                                    Tensor(bids_bufs[ru].span(), DType::I32, {2048, T, B});
                                cand_sels[ru].block_counts =
                                    Tensor(bcnt_bufs[ru].span(), DType::I32, {T, B});
                                if (is_source && cp > 1) {
                                    cand_sels[ru].block_keys =
                                        Tensor(bkeys_bufs[ru].span(), DType::U64, {2048, T, B});
                                }
                            }
                            out_sels[ru].slot_ids =
                                Tensor(sids_bufs[ru].span(), DType::I32, {512, T, B});
                            out_sels[ru].slot_counts =
                                Tensor(scnt_bufs[ru].span(), DType::I32, {T, B});
                            if (cp > 1) {
                                out_sels[ru].slot_keys =
                                    Tensor(skeys_bufs[ru].span(), DType::U64, {512, T, B});
                            }
                            if (is_source) out_sels[ru].candidates_out = &cand_sels[ru];
                            if (is_filter) out_sels[ru].candidates_in = &cand_sels[ru];
                        }

                        auto ts_stats = timer.measure_rotating(nrep, [&](int r) {
                            const auto ru         = static_cast<std::size_t>(r);
                            PagedKvTrackView tr_r = tr;
                            tr_r.page_table =
                                Tensor(pt_bufs[static_cast<std::size_t>(r % desired_replicas)].span(),
                                       DType::I32, {local_pages, 1});
                            Csa2CompressedTrackBinding bind_r{tr_r, 0, 0};
                            Tensor t_q(q_bufs[ru].span(), DType::BF16, {128, 32, T, B});
                            Tensor t_w(w_bufs[ru].span(), DType::FP32, {32, T, B});
                            auto* sel_ptr = &out_sels[ru];
                            return [=, &ws]() mutable {
                                csa2_sparse_indexer(t_q, t_w, bind_r, t_pos, t_val, t_rows, g, ws,
                                                    *sel_ptr, exec);
                            };
                        });

                        // Optional lightweight sanity verification
                        std::string vnote;
                        if (cfg.verify) {
                            std::vector<std::int32_t> h_sc(static_cast<std::size_t>(Q));
                            CUDA_CHECK(cudaMemcpy(h_sc.data(), scnt_bufs[0].data(), scnt_bufs[0].size(),
                                                  cudaMemcpyDeviceToHost));
                            if (is_source) {
                                std::vector<std::int32_t> h_bc(static_cast<std::size_t>(Q));
                                std::vector<std::int32_t> h_bi(2048);
                                CUDA_CHECK(cudaMemcpy(h_bc.data(), bcnt_bufs[0].data(), bcnt_bufs[0].size(),
                                                      cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(h_bi.data(), bids_bufs[0].data(), 2048 * 4,
                                                      cudaMemcpyDeviceToHost));
                                const int vis0   = (h_pos[0] + 1) / ratio;
                                const int pin_b  = (vis0 - 1) / 8;
                                const bool owned = (((pin_b * 8) / spp) % cp == 0);
                                if (owned) {
                                    bool found = false;
                                    for (int i = 0; i < h_bc[0]; ++i) {
                                        if (h_bi[static_cast<std::size_t>(i)] == pin_b) found = true;
                                    }
                                    if (!found) vnote = "ERR:MISSING_PIN";
                                }
                            }
                            if (h_sc[static_cast<std::size_t>(Q - 1)] <= 0 &&
                                total_scored_slots > 0)
                                vnote = "ERR:ZERO_COUNT";
                        }

                        const double bytes_per_slot = static_cast<double>(ik_rb + iks_rb);
                        const double read_b =
                            static_cast<double>(unique_owned_slots) * bytes_per_slot +
                            static_cast<double>(Q) * (4096.0 * 2.0 + 32.0 * 4.0 + 4.0) +
                            static_cast<double>(local_pages) * 4.0 +
                            static_cast<double>(total_filter_ids) * 4.0;
                        const double write_b =
                            static_cast<double>(Q) *
                                (512.0 * 4.0 + 4.0 + (cp > 1 ? 512.0 * 8.0 : 0.0)) +
                            (is_source
                                 ? static_cast<double>(Q) *
                                       (2048.0 * 4.0 + 4.0 + (cp > 1 ? 2048.0 * 8.0 : 0.0))
                                 : 0.0);
                        const double flops   = static_cast<double>(total_scored_slots) * 8192.0;
                        const double peak_tf = is_mx ? kSparkFp4Tf : kSparkFp8Tf;
                        const double mem_bw  = (write_b <= 0.1 * read_b) ? kSparkReadGbs : kSparkMixedGbs;
                        const double t_mem   = (read_b + write_b) / (mem_bw * 1e3);
                        const double t_cmp   = flops / (peak_tf * 1e6);
                        const double gate    = (t_cmp > t_mem) ? 75.0 : (L >= 57344 ? 80.0 : 0.0);

                        auto row = make_row("indexer", "sparse_idx", fmt_name, mode_name, B, T, L,
                                            cp, ts_stats, read_b, write_b, flops, peak_tf, mem_bw,
                                            gate, vnote);
                        print_row(row);
                        rows.push_back(std::move(row));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Suite 2: cp_merge (csa2_candidate_block_merge + csa2_index_topk_merge)
// ============================================================================
void run_cp_merge_suite(DeviceContext& dev, RotatingTimer& timer, const CliConfig& cfg,
                        std::vector<ResultRow>& rows) {
    const int dev_id  = dev.device_id();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    std::vector<int> cps;
    if (cfg.filter_cp > 0) cps.push_back(cfg.filter_cp);
    else cps = {2, 4};

    std::vector<int> qs;
    if (cfg.filter_t > 0) qs.push_back(cfg.filter_t);
    else if (cfg.quick) qs = {1, 6, 64, 256, 1024};
    else qs = {1, 3, 6, 16, 24, 64, 192, 256, 1024, 4096};

    std::vector<int> id_ranges = cfg.quick ? std::vector<int>{131072}
                                           : std::vector<int>{4096, 131072};

    for (bool is_cand : {true, false}) {
        const std::string op_name = is_cand ? "block_merge" : "topk_merge";
        if (cfg.op != "all" && cfg.op != op_name) continue;
        const int K = is_cand ? 2048 : 512;

        for (int cp : cps) {
            for (int id_range : id_ranges) {
                const int eff_range = is_cand ? id_range : (id_range == 4096 ? 4096 : 1048576);
                const std::string mode_name =
                    (id_range <= 4096 ? "short_id" : "1M_id");

                for (int Q : qs) {
                    const std::size_t in_bytes  = static_cast<std::size_t>(cp) * Q * K * 8;
                    const std::size_t out_bytes = static_cast<std::size_t>(Q) * (K * 4 + 4);
                    const std::size_t per_rep   = in_bytes + out_bytes;
                    const int nrep = cfg.ncu_mode
                                         ? 1
                                         : std::clamp<int>(
                                               static_cast<int>((kColdRotateBytes + per_rep - 1) / per_rep),
                                               1, 256);

                    std::vector<DeviceBuffer> in_bufs, oid_bufs, ocnt_bufs;
                    in_bufs.reserve(static_cast<std::size_t>(nrep));
                    oid_bufs.reserve(static_cast<std::size_t>(nrep));
                    ocnt_bufs.reserve(static_cast<std::size_t>(nrep));
                    const int spp = 16;
                    for (int r = 0; r < nrep; ++r) {
                        DeviceBuffer ib(dev_id, in_bytes);
                        DeviceBuffer ob(dev_id, static_cast<std::size_t>(Q) * K * 4);
                        DeviceBuffer cb(dev_id, static_cast<std::size_t>(Q) * 4);
                        const int total = cp * Q * K;
                        fill_cp_merge_keys_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                            reinterpret_cast<std::uint64_t*>(ib.data()), cp, Q, K, eff_range, spp,
                            is_cand, 7001U + r * 97U);
                        in_bufs.push_back(std::move(ib));
                        oid_bufs.push_back(std::move(ob));
                        ocnt_bufs.push_back(std::move(cb));
                    }
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    auto ts_stats = timer.measure_rotating(nrep, [&](int r) {
                        Tensor t_in(in_bufs[static_cast<std::size_t>(r)].span(), DType::U64,
                                    {K, Q, cp});
                        Tensor t_ids(oid_bufs[static_cast<std::size_t>(r)].span(), DType::I32,
                                     {K, Q});
                        Tensor t_cnt(ocnt_bufs[static_cast<std::size_t>(r)].span(), DType::I32, {Q});
                        return [=]() mutable {
                            if (is_cand) {
                                Csa2CandidateBlockSelection out{t_ids, t_cnt, {}};
                                csa2_candidate_block_merge(t_in, out, exec);
                            } else {
                                Csa2IndexerSelection out{t_ids, t_cnt, {}, nullptr, nullptr};
                                csa2_index_topk_merge(t_in, static_cast<std::uint32_t>(spp), 0,
                                                      static_cast<std::uint32_t>(cp), out, exec);
                            }
                        };
                    });

                    const double read_b  = static_cast<double>(in_bytes);
                    const double write_b = static_cast<double>(out_bytes);
                    auto row = make_row("cp_merge", op_name, "u64", mode_name, 1, Q, eff_range, cp,
                                        ts_stats, read_b, write_b, 0.0, 0.0, kSparkMixedGbs, 78.0);
                    print_row(row);
                    rows.push_back(std::move(row));
                }
            }
        }
    }
}

// ============================================================================
// Suite 3: csa2_prep (swa_prepare, swa_commit, compress_prepare, index_key_prepare)
// ============================================================================
void run_prep_suite(DeviceContext& dev, RotatingTimer& timer, const CliConfig& cfg,
                    std::vector<ResultRow>& rows) {
    const int dev_id  = dev.device_id();
    const auto exec   = dev.compute_view();
    const auto stream = cuda_stream_of(exec);

    std::vector<std::string> fmts;
    if (cfg.format == "all" || cfg.format == "mxfp4") fmts.push_back("mxfp4");
    if (cfg.format == "all" || cfg.format == "fp8") fmts.push_back("fp8");

    std::vector<int> ts;
    if (cfg.filter_t > 0) ts.push_back(cfg.filter_t);
    else if (cfg.quick) ts = {1, 6, 64, 256, 1024, 4096};
    else ts = {1, 6, 16, 24, 64, 192, 256, 1024, 4096, 8192};

    std::vector<int> cps;
    if (cfg.filter_cp > 0) cps.push_back(cfg.filter_cp);
    else cps = {1, 2};

    constexpr int kPosBase = 1000000; // Exercise 1M RoPE phase & page indices!

    RopeSpec rspec512{};
    rspec512.layout        = RopeLayout::Interleaved;
    rspec512.rotary_dim    = 64;
    rspec512.rotary_offset = 448;
    rspec512.theta         = 160000.0F;

    RopeSpec rspec128{};
    rspec128.layout        = RopeLayout::Interleaved;
    rspec128.rotary_dim    = 64;
    rspec128.rotary_offset = 64;
    rspec128.theta         = 160000.0F;

    for (const auto& fmt_name : fmts) {
        const bool is_mx      = (fmt_name == "mxfp4");
        const auto kvf        = is_mx ? Csa2KvFormat::native_fp4_fp8(64)
                                      : Csa2KvFormat::fp8_pertoken_static_idx(64);
        const int pt          = static_cast<int>(kvf.page_tokens);
        const bool swa_planar = Csa2KvFormat::swa_is_planar(kvf.swa_kv_quant);
        const bool has_idx_sc = kvf.has_index_k_scale_plane();

        // --- 3A: csa2_swa_prepare ---
        if (cfg.op == "all" || cfg.op == "swa_prep") {
            const std::size_t sb      = kvf.swa_slot_bytes(512);
            const std::size_t temp_rb = swa_planar ? kvf.swa_code_row_bytes(512) : sb;
            for (bool ragged : {false, true}) {
                const std::string mode_name = ragged ? "ragged" : "batched";
                for (int N : ts) {
                    const std::size_t in_b  = static_cast<std::size_t>(N) * 512 * 2;
                    const std::size_t out_b = static_cast<std::size_t>(N) * temp_rb;
                    const std::size_t sc_b  = swa_planar ? static_cast<std::size_t>(N) * 4 : 256;
                    const std::size_t per   = in_b + out_b + sc_b + 1024;
                    const int nrep = cfg.ncu_mode
                                         ? 1
                                         : std::clamp<int>(
                                               static_cast<int>((kColdRotateBytes + per - 1) / per),
                                               1, 256);

                    std::vector<DeviceBuffer> kv_bufs, norm_bufs, tmp_bufs, sc_bufs;
                    for (int r = 0; r < nrep; ++r) {
                        DeviceBuffer kb(dev_id, in_b);
                        DeviceBuffer nb(dev_id, 512 * 2);
                        DeviceBuffer tb(dev_id, out_b);
                        DeviceBuffer scb(dev_id, sc_b);
                        fill_bf16_kernel<<<std::min(2048, (N * 512 + 255) / 256), 256, 0, stream>>>(
                            reinterpret_cast<__nv_bfloat16*>(kb.data()),
                            static_cast<std::size_t>(N) * 512, 3001U + r * 17U);
                        fill_bf16_kernel<<<2, 256, 0, stream>>>(
                            reinterpret_cast<__nv_bfloat16*>(nb.data()), 512, 3101U + r);
                        kv_bufs.push_back(std::move(kb));
                        norm_bufs.push_back(std::move(nb));
                        tmp_bufs.push_back(std::move(tb));
                        sc_bufs.push_back(std::move(scb));
                    }
                    std::vector<std::int32_t> h_pos(static_cast<std::size_t>(N));
                    std::iota(h_pos.begin(), h_pos.end(), kPosBase);
                    std::vector<std::int32_t> h_cu{0, N};
                    std::vector<std::int32_t> h_row{0};
                    std::vector<std::int32_t> h_val{N};
                    DeviceBuffer d_pos(dev_id, h_pos.size() * 4);
                    DeviceBuffer d_cu(dev_id, h_cu.size() * 4);
                    DeviceBuffer d_row(dev_id, 4);
                    DeviceBuffer d_val(dev_id, 4);
                    CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), d_pos.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_cu.data(), h_cu.data(), d_cu.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_row.data(), h_row.data(), 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_val.data(), h_val.data(), 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    auto ts_stats = timer.measure_rotating(nrep, [&](int r) {
                        Tensor t_kv(kv_bufs[static_cast<std::size_t>(r)].span(), DType::BF16,
                                    ragged ? std::initializer_list<int>{512, N}
                                           : std::initializer_list<int>{512, N, 1});
                        Tensor t_nm(norm_bufs[static_cast<std::size_t>(r)].span(), DType::BF16, {512});
                        Tensor t_sc =
                            swa_planar
                                ? Tensor(sc_bufs[static_cast<std::size_t>(r)].span(), DType::FP32,
                                         ragged ? std::initializer_list<int>{N}
                                                : std::initializer_list<int>{N, 1})
                                : Tensor{};
                        Csa2TempSwaBuffer tb{
                            Tensor(tmp_bufs[static_cast<std::size_t>(r)].span(), DType::U8,
                                   ragged ? std::initializer_list<int>{static_cast<int>(temp_rb), N}
                                          : std::initializer_list<int>{static_cast<int>(temp_rb), N, 1}),
                            t_sc, 512, kvf.swa_kv_quant};
                        Tensor t_pos(d_pos.span(), DType::I32,
                                     ragged ? std::initializer_list<int>{N}
                                            : std::initializer_list<int>{N, 1});
                        Tensor t_val(d_val.span(), DType::I32, {1});
                        RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {2}),
                                           Tensor(d_row.span(), DType::I32, {1}), t_pos, 1, N, N};
                        return [=]() mutable {
                            if (ragged)
                                csa2_swa_prepare(t_kv, t_nm, 1e-20F, rspec512, rb, tb, exec);
                            else
                                csa2_swa_prepare(t_kv, t_nm, 1e-20F, rspec512, t_pos, t_val, tb, exec);
                        };
                    });

                    const double read_b  = static_cast<double>(N) * (512.0 * 2.0 + 4.0) + 1024.0;
                    const double write_b = static_cast<double>(N) * static_cast<double>(sb);
                    const double gate    = (N >= 64) ? 80.0 : 0.0;
                    auto row = make_row("prep", "swa_prepare", fmt_name, mode_name, 1, N, kPosBase,
                                        1, ts_stats, read_b, write_b, 0.0, 0.0, kSparkMixedGbs,
                                        gate);
                    print_row(row);
                    rows.push_back(std::move(row));
                }
            }
        }

        // --- 3B: csa2_swa_commit ---
        if (cfg.op == "all" || cfg.op == "swa_commit") {
            const std::size_t sb      = kvf.swa_slot_bytes(512);
            const std::size_t temp_rb = swa_planar ? kvf.swa_code_row_bytes(512) : sb;
            Csa2Geometry g{};
            for (int cp : cps) {
                const int lslots              = g.local_swa_ring_slots(static_cast<std::uint32_t>(cp));
                const std::size_t ring_bytes  = kvf.swa_layer_bytes(512, lslots);
                const std::size_t ring_stride = align256(ring_bytes);
                for (bool alias : {true, false}) {
                    for (bool ragged : {false, true}) {
                        if (cfg.quick && ragged && !alias) continue;
                        const std::string mode_name =
                            std::string(ragged ? "rag_" : "bat_") + (alias ? "alias" : "cow");
                        for (int N : ts) {
                            const int B = (!ragged && N >= 64) ? (N / 16) : 1;
                            const int T = N / B;

                            const std::size_t ring_b = static_cast<std::size_t>(B) * ring_stride;
                            const std::size_t tmp_b  = static_cast<std::size_t>(N) * temp_rb;
                            const std::size_t sc_b   = swa_planar ? static_cast<std::size_t>(N) * 4 : 256;
                            const std::size_t per    = ring_b * (alias ? 1 : 2) + tmp_b + sc_b;
                            const int nrep =
                                cfg.ncu_mode
                                    ? 1
                                    : std::clamp<int>(
                                          static_cast<int>((kColdRotateBytes + per - 1) / per), 1,
                                          256);

                            std::vector<DeviceBuffer> ra_bufs, rb_bufs, tmp_bufs, sc_bufs;
                            for (int r = 0; r < nrep; ++r) {
                                DeviceBuffer ra(dev_id, ring_b);
                                DeviceBuffer rb(dev_id, alias ? 256ULL : ring_b);
                                DeviceBuffer tb(dev_id, tmp_b);
                                DeviceBuffer scb(dev_id, sc_b);
                                fill_u8_pattern_kernel<<<256, 256, 0, stream>>>(
                                    reinterpret_cast<std::uint8_t*>(ra.data()), ring_b,
                                    4001U + r * 19U);
                                fill_u8_pattern_kernel<<<256, 256, 0, stream>>>(
                                    reinterpret_cast<std::uint8_t*>(tb.data()), tmp_b,
                                    4101U + r * 23U);
                                if (swa_planar) {
                                    fill_f32_kernel<<<std::min(256, (N + 255) / 256), 256, 0, stream>>>(
                                        reinterpret_cast<float*>(scb.data()), static_cast<std::size_t>(N),
                                        4201U + r * 29U);
                                }
                                ra_bufs.push_back(std::move(ra));
                                rb_bufs.push_back(std::move(rb));
                                tmp_bufs.push_back(std::move(tb));
                                sc_bufs.push_back(std::move(scb));
                            }
                            std::vector<std::int64_t> h_off(static_cast<std::size_t>(B));
                            for (int s = 0; s < B; ++s) {
                                h_off[static_cast<std::size_t>(s)] =
                                    static_cast<std::int64_t>(s) * ring_stride;
                            }
                            std::vector<std::int32_t> h_pos(static_cast<std::size_t>(N));
                            std::vector<std::int32_t> h_cu(static_cast<std::size_t>(B + 1), 0);
                            std::vector<std::int32_t> h_acc(static_cast<std::size_t>(B), T);
                            std::vector<std::int32_t> h_row(static_cast<std::size_t>(B), 0);
                            for (int s = 0; s < B; ++s) {
                                h_cu[static_cast<std::size_t>(s + 1)] = (s + 1) * T;
                                for (int t = 0; t < T; ++t) {
                                    h_pos[static_cast<std::size_t>(s * T + t)] = kPosBase + t;
                                }
                            }
                            DeviceBuffer d_off(dev_id, h_off.size() * 8);
                            DeviceBuffer d_pos(dev_id, h_pos.size() * 4);
                            DeviceBuffer d_cu(dev_id, h_cu.size() * 4);
                            DeviceBuffer d_acc(dev_id, h_acc.size() * 4);
                            DeviceBuffer d_row(dev_id, h_row.size() * 4);
                            CUDA_CHECK(cudaMemcpy(d_off.data(), h_off.data(), d_off.size(), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), d_pos.size(), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_cu.data(), h_cu.data(), d_cu.size(), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_acc.data(), h_acc.data(), d_acc.size(), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_row.data(), h_row.data(), d_row.size(), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaStreamSynchronize(stream));

                            auto ts_stats = timer.measure_rotating(nrep, [&](int r) {
                                Tensor t_off(d_off.span(), DType::I64, {B});
                                StateImageBatchView sbv{ra_bufs[static_cast<std::size_t>(r)].span(),
                                                        t_off, t_off, ring_stride, B};
                                StateImageBatchView sav{
                                    alias ? ra_bufs[static_cast<std::size_t>(r)].span()
                                          : rb_bufs[static_cast<std::size_t>(r)].span(),
                                    t_off, t_off, ring_stride, B};
                                StateFieldSlice fld{0, ring_stride, ring_bytes, DType::U8, 1};
                                Csa2SwaRingStateView before_v{
                                    sbv, fld, 0, 0, static_cast<std::uint32_t>(cp), 134, 512,
                                    kvf.swa_kv_quant};
                                Csa2SwaRingStateView after_v{
                                    sav, fld, 0, 0, static_cast<std::uint32_t>(cp), 134, 512,
                                    kvf.swa_kv_quant};
                                Tensor t_sc =
                                    swa_planar
                                        ? Tensor(sc_bufs[static_cast<std::size_t>(r)].span(),
                                                 DType::FP32,
                                                 ragged ? std::initializer_list<int>{N}
                                                        : std::initializer_list<int>{T, B})
                                        : Tensor{};
                                Csa2TempSwaBuffer tb{
                                    Tensor(tmp_bufs[static_cast<std::size_t>(r)].span(), DType::U8,
                                           ragged
                                               ? std::initializer_list<int>{static_cast<int>(temp_rb), N}
                                               : std::initializer_list<int>{static_cast<int>(temp_rb), T,
                                                                            B}),
                                    t_sc, 512, kvf.swa_kv_quant};
                                Tensor t_pos(d_pos.span(), DType::I32,
                                             ragged ? std::initializer_list<int>{N}
                                                    : std::initializer_list<int>{T, B});
                                Tensor t_acc(d_acc.span(), DType::I32, {B});
                                RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {B + 1}),
                                                   Tensor(d_row.span(), DType::I32, {B}), t_pos, B,
                                                   N, T};
                                return [=]() mutable {
                                    if (ragged)
                                        csa2_swa_commit(before_v, tb, rb, after_v, exec);
                                    else
                                        csa2_swa_commit(before_v, tb, t_pos, t_acc, Tensor{},
                                                        after_v, exec);
                                };
                            });

                            const int updated = std::min(lslots, (T + cp - 1) / cp);
                            const int moved   = alias ? updated : lslots;
                            const double read_b =
                                static_cast<double>(B) *
                                (moved * static_cast<double>(sb) + std::min(T, 134) * 4.0);
                            const double write_b =
                                static_cast<double>(B) * moved * static_cast<double>(sb);
                            const double gate = (B * moved >= 64) ? 80.0 : 0.0;
                            auto row = make_row("prep", "swa_commit", fmt_name, mode_name, B, T,
                                                kPosBase, cp, ts_stats, read_b, write_b, 0.0, 0.0,
                                                kSparkMixedGbs, gate);
                            print_row(row);
                            rows.push_back(std::move(row));
                        }
                    }
                }
            }
        }

        // --- 3C: csa2_compress_prepare ---
        if (cfg.op == "all" || cfg.op == "compress") {
            for (int ratio : {1, 2}) {
                const int spp            = pt / ratio;
                const std::size_t c_rb   = is_mx ? 256ULL : 512ULL;
                const std::size_t s_rb   = is_mx ? 32ULL : 4ULL;
                const std::size_t ik_rb  = is_mx ? 64ULL : 128ULL;
                const std::size_t iks_rb = is_mx ? 4ULL : (has_idx_sc ? 1ULL : 0ULL);
                const std::size_t c_off    = 0;
                const std::size_t s_off    = align256(spp * c_rb);
                const std::size_t ik_off   = s_off + align256(spp * s_rb);
                const std::size_t iks_off  = ik_off + align256(spp * ik_rb);
                const std::size_t p_stride =
                    align256(iks_off + (iks_rb > 0 ? align256(spp * iks_rb) : 0ULL));

                for (int cp : cps) {
                    const std::vector<bool> alias_opts =
                        (ratio == 2) ? std::vector<bool>{true, false} : std::vector<bool>{true};
                    for (bool alias : alias_opts) {
                        for (bool ragged : {false, true}) {
                            if (cfg.quick && !alias && ragged) continue;
                            const std::string mode_name =
                                "r" + std::to_string(ratio) + "_" + (ragged ? "rag" : "bat") +
                                (ratio == 2 ? (alias ? "_al" : "_cw") : "");

                            for (int N : ts) {
                                // Respect contract for Batched ratio=2: T_per_seq <= 6 (ca_slots = 4)
                                int B = 1, T = N;
                                if (!ragged && ratio == 2 && T > 6) {
                                    if (N % 6 == 0) {
                                        T = 6;
                                        B = N / 6;
                                    } else {
                                        T = 1;
                                        B = N;
                                    }
                                }

                                const int pos0       = (kPosBase / pt) * pt;
                                const int max_pos    = pos0 + T;
                                const int max_gpages = (max_pos + pt) / pt;
                                const int max_lpages = (max_gpages + cp - 1) / cp;
                                const int active_lpages =
                                    std::max(2, ((T + 2 * pt) / pt + cp - 1) / cp);
                                const std::size_t total_active_pages =
                                    static_cast<std::size_t>(B) * active_lpages;

                                const std::size_t kv_in_b =
                                    static_cast<std::size_t>(N) * 512 * (ratio == 2 ? 4 : 2);
                                const std::size_t gate_b =
                                    (ratio == 2) ? static_cast<std::size_t>(N) * 512 * 4 : 256;
                                const int max_groups =
                                    ragged ? std::min(N, (N + B * (ratio - 1)) / ratio)
                                           : B * ((T + ratio - 1) / ratio);
                                const std::size_t lat_b =
                                    static_cast<std::size_t>(max_groups) * 512 * 2;
                                const std::size_t ca_image = 2ULL * 4ULL * 512ULL * 4ULL; // 16 KiB
                                const std::size_t ca_bytes =
                                    (ratio == 2) ? static_cast<std::size_t>(B) * ca_image * (alias ? 1 : 2)
                                                 : 256;
                                const std::size_t track_b = total_active_pages * p_stride;
                                const std::size_t per     = kv_in_b + gate_b + lat_b + track_b + ca_bytes;
                                const int nrep =
                                    cfg.ncu_mode
                                        ? 1
                                        : std::clamp<int>(
                                              static_cast<int>((kColdRotateBytes + per - 1) / per),
                                              1, 128);

                                // Build scrambled page table for active range [pos0/pt/cp .. max_lpages)
                                std::vector<std::int32_t> h_pt(
                                    static_cast<std::size_t>(B) * max_lpages, 0);
                                std::size_t step = 7;
                                while (total_active_pages > 1 &&
                                       std::gcd(step, total_active_pages) != 1) {
                                    step += 2;
                                }
                                const int first_lp = (pos0 / pt) / cp;
                                std::size_t ord    = 0;
                                for (int s = 0; s < B; ++s) {
                                    for (int lp = first_lp; lp < max_lpages; ++lp) {
                                        const std::size_t phys =
                                            (ord++ * step + 3) % total_active_pages;
                                        h_pt[static_cast<std::size_t>(s) * max_lpages + lp] =
                                            static_cast<std::int32_t>((phys * p_stride) >> 8);
                                    }
                                }
                                DeviceBuffer d_pt(dev_id, h_pt.size() * 4);
                                CUDA_CHECK(cudaMemcpy(d_pt.data(), h_pt.data(), d_pt.size(),
                                                      cudaMemcpyHostToDevice));

                                std::vector<std::int32_t> h_pos(static_cast<std::size_t>(N));
                                std::vector<std::int32_t> h_cu(static_cast<std::size_t>(B + 1), 0);
                                std::vector<std::int32_t> h_val(static_cast<std::size_t>(B), T);
                                std::vector<std::int32_t> h_rows(static_cast<std::size_t>(B));
                                for (int s = 0; s < B; ++s) {
                                    h_rows[static_cast<std::size_t>(s)]   = s;
                                    h_cu[static_cast<std::size_t>(s + 1)] = (s + 1) * T;
                                    // Odd start for half the seqs when ratio==2 to exercise carry!
                                    const int start_p = pos0 + ((ratio == 2 && (s & 1)) ? 1 : 0);
                                    for (int t = 0; t < T; ++t) {
                                        h_pos[static_cast<std::size_t>(s * T + t)] = start_p + t;
                                    }
                                }
                                std::vector<std::int64_t> h_src_off(static_cast<std::size_t>(B));
                                std::vector<std::int64_t> h_dst_off(static_cast<std::size_t>(B));
                                for (int s = 0; s < B; ++s) {
                                    h_src_off[static_cast<std::size_t>(s)] =
                                        static_cast<std::int64_t>(s) * ca_image;
                                    h_dst_off[static_cast<std::size_t>(s)] =
                                        static_cast<std::int64_t>(alias ? s : (B + s)) * ca_image;
                                }

                                DeviceBuffer d_pos(dev_id, h_pos.size() * 4);
                                DeviceBuffer d_cu(dev_id, h_cu.size() * 4);
                                DeviceBuffer d_val(dev_id, h_val.size() * 4);
                                DeviceBuffer d_rows(dev_id, h_rows.size() * 4);
                                DeviceBuffer d_src_off(dev_id, h_src_off.size() * 8);
                                DeviceBuffer d_dst_off(dev_id, h_dst_off.size() * 8);
                                DeviceBuffer d_norm(dev_id, 512 * 2);
                                fill_bf16_kernel<<<2, 256, 0, stream>>>(
                                    reinterpret_cast<__nv_bfloat16*>(d_norm.data()), 512, 5001U);
                                CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), d_pos.size(), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_cu.data(), h_cu.data(), d_cu.size(), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_val.data(), h_val.data(), d_val.size(), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_rows.data(), h_rows.data(), d_rows.size(), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_src_off.data(), h_src_off.data(), d_src_off.size(), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_dst_off.data(), h_dst_off.data(), d_dst_off.size(), cudaMemcpyHostToDevice));

                                std::vector<DeviceBuffer> kv_bufs, gt_bufs, lat_bufs, gp_bufs,
                                    gr_bufs, gc_bufs, ca_bufs, tr_bufs;
                                for (int r = 0; r < nrep; ++r) {
                                    DeviceBuffer kvb(dev_id, kv_in_b);
                                    DeviceBuffer gtb(dev_id, gate_b);
                                    if (ratio == 2) {
                                        fill_f32_kernel<<<std::min(2048, (N * 512 + 255) / 256), 256, 0, stream>>>(
                                            reinterpret_cast<float*>(kvb.data()),
                                            static_cast<std::size_t>(N) * 512, 5101U + r * 31U);
                                        fill_f32_kernel<<<std::min(2048, (N * 512 + 255) / 256), 256, 0, stream>>>(
                                            reinterpret_cast<float*>(gtb.data()),
                                            static_cast<std::size_t>(N) * 512, 5201U + r * 43U);
                                    } else {
                                        fill_bf16_kernel<<<std::min(2048, (N * 512 + 255) / 256), 256, 0, stream>>>(
                                            reinterpret_cast<__nv_bfloat16*>(kvb.data()),
                                            static_cast<std::size_t>(N) * 512, 5101U + r * 31U);
                                    }
                                    DeviceBuffer lb(dev_id, std::max<std::size_t>(256, lat_b));
                                    DeviceBuffer gpb(dev_id, std::max<std::size_t>(4, max_groups * 4));
                                    DeviceBuffer grb(dev_id, std::max<std::size_t>(4, max_groups * 4));
                                    DeviceBuffer gcb(dev_id, 4);
                                    DeviceBuffer cab(dev_id, ca_bytes);
                                    if (ratio == 2) {
                                        fill_f32_kernel<<<std::min(512, static_cast<int>((ca_bytes / 4 + 255) / 256)), 256, 0, stream>>>(
                                            reinterpret_cast<float*>(cab.data()), ca_bytes / 4, 5301U + r);
                                    }
                                    DeviceBuffer trb(dev_id, track_b);
                                    kv_bufs.push_back(std::move(kvb));
                                    gt_bufs.push_back(std::move(gtb));
                                    lat_bufs.push_back(std::move(lb));
                                    gp_bufs.push_back(std::move(gpb));
                                    gr_bufs.push_back(std::move(grb));
                                    gc_bufs.push_back(std::move(gcb));
                                    ca_bufs.push_back(std::move(cab));
                                    tr_bufs.push_back(std::move(trb));
                                }
                                CUDA_CHECK(cudaStreamSynchronize(stream));

                                auto ts_stats = timer.measure_rotating(nrep, [&](int r) {
                                    PagedKvTrackView tr{};
                                    tr.arena_base        = tr_bufs[static_cast<std::size_t>(r)].span();
                                    tr.page_table        = Tensor(d_pt.span(), DType::I32, {max_lpages, B});
                                    tr.residency         = context::TrackResidency::DeviceResident;
                                    tr.block_tokens      = kvf.page_tokens;
                                    tr.max_pages_per_seq = static_cast<std::uint32_t>(max_lpages);
                                    tr.cp_rank           = 0;
                                    tr.cp_size           = static_cast<std::uint32_t>(cp);
                                    tr.record_bytes      = p_stride;
                                    tr.num_planes        = kvf.planes_per_group();
                                    tr.planes[0]         = {c_off, spp * c_rb,
                                                            is_mx ? DType::FP4_E2M1 : DType::FP8_E4M3FN,
                                                            kvf.compressed_kv_quant, 512, 1,
                                                            static_cast<std::uint32_t>(ratio), 1};
                                    tr.planes[1]         = {s_off, spp * s_rb,
                                                            is_mx ? DType::FP8_E4M3FN : DType::FP32,
                                                            kvf.compressed_kv_quant,
                                                            is_mx ? static_cast<std::uint32_t>(s_rb) : 1U, 1,
                                                            static_cast<std::uint32_t>(ratio), 1};
                                    tr.planes[2]         = {ik_off, spp * ik_rb,
                                                            is_mx ? DType::FP4_E2M1 : DType::FP8_E4M3FN,
                                                            kvf.index_k_quant, 128, 1,
                                                            static_cast<std::uint32_t>(ratio), 1};
                                    if (tr.num_planes > 3U) {
                                        tr.planes[3] = {iks_off, spp * iks_rb, DType::UE8M0,
                                                        kvf.index_k_quant,
                                                        static_cast<std::uint32_t>(iks_rb), 1,
                                                        static_cast<std::uint32_t>(ratio), 1};
                                    }
                                    Csa2CompressedTrackBinding bind{tr, 0, 0};

                                    Csa2CompressPrepareInput in{};
                                    in.compress_ratio = ratio;
                                    in.latent_norm    = Tensor(d_norm.span(), DType::BF16, {512});
                                    in.wkv_raw        = Tensor(
                                        kv_bufs[static_cast<std::size_t>(r)].span(),
                                        ratio == 2 ? DType::FP32 : DType::BF16,
                                        ragged ? std::initializer_list<int>{512, N}
                                               : std::initializer_list<int>{512, T, B});
                                    if (ratio == 2) {
                                        in.wgate_raw = Tensor(
                                            gt_bufs[static_cast<std::size_t>(r)].span(),
                                            DType::FP32,
                                            ragged ? std::initializer_list<int>{512, N}
                                                   : std::initializer_list<int>{512, T, B});
                                    }

                                    Csa2CaStateView ca{};
                                    if (ratio == 2) {
                                        ca.ca_slots = 4;
                                        ca.state    = {ca_bufs[static_cast<std::size_t>(r)].span(),
                                                       Tensor(d_src_off.span(), DType::I64, {B}),
                                                       Tensor(d_dst_off.span(), DType::I64, {B}),
                                                       ca_image, B};
                                        const std::size_t fbytes = ca_image / 2;
                                        ca.ca_kv_field    = {0, fbytes, fbytes, DType::FP32, 1};
                                        ca.ca_score_field = {fbytes, fbytes, fbytes, DType::FP32, 1};
                                    }

                                    Csa2CompressPrepareOutput out{
                                        Tensor(lat_bufs[static_cast<std::size_t>(r)].span(),
                                               DType::BF16, {512, max_groups}),
                                        Tensor(gp_bufs[static_cast<std::size_t>(r)].span(),
                                               DType::I32, {max_groups}),
                                        Tensor(gr_bufs[static_cast<std::size_t>(r)].span(),
                                               DType::I32, {max_groups}),
                                        Tensor(gc_bufs[static_cast<std::size_t>(r)].span(),
                                               DType::I32, {1})};

                                    Tensor t_pos(d_pos.span(), DType::I32,
                                                 ragged ? std::initializer_list<int>{N}
                                                        : std::initializer_list<int>{T, B});
                                    Tensor t_val(d_val.span(), DType::I32, {B});
                                    Tensor t_rows(d_rows.span(), DType::I32, {B});
                                    RaggedBatchView rb{Tensor(d_cu.span(), DType::I32, {B + 1}),
                                                       t_rows, t_pos, B, N, T};
                                    return [=]() mutable {
                                        if (ragged)
                                            csa2_compress_prepare(in, rspec512, rb, ca, ca, bind,
                                                                  kvf, out, exec);
                                        else
                                            csa2_compress_prepare(in, rspec512, t_pos, t_val,
                                                                  t_rows, ca, ca, bind, kvf, out,
                                                                  exec);
                                    };
                                });

                                // Exact minimal traffic
                                int total_groups = 0, owned_groups = 0;
                                double ca_rd = 0.0, ca_wr = 0.0;
                                for (int s = 0; s < B; ++s) {
                                    const int start_p = pos0 + ((ratio == 2 && (s & 1)) ? 1 : 0);
                                    const int g_seq   = (T + (ratio == 2 ? (start_p & 1) : 0)) / ratio;
                                    total_groups += g_seq;
                                    for (int k = 0; k < g_seq; ++k) {
                                        const int j = (start_p / ratio) + k;
                                        if (((j / spp) % cp) == 0) ++owned_groups;
                                    }
                                    if (ratio == 2) {
                                        if (start_p & 1) ca_rd += 4096.0;
                                        int new_slots = 0;
                                        if (ragged) {
                                            new_slots = (((start_p + T - 1) & 1) == 0) ? 1 : 0;
                                        } else {
                                            for (int t = 0; t < T; ++t) {
                                                if (((start_p + t) & 1) == 0) ++new_slots;
                                            }
                                        }
                                        ca_wr += static_cast<double>(new_slots) * 4096.0;
                                        if (!alias) {
                                            const int copy_slots = 4 - new_slots;
                                            ca_rd += static_cast<double>(copy_slots) * 4096.0;
                                            ca_wr += static_cast<double>(copy_slots) * 4096.0;
                                        }
                                    }
                                }
                                const double read_b =
                                    static_cast<double>(kv_in_b) +
                                    (ratio == 2 ? static_cast<double>(gate_b) : 0.0) +
                                    static_cast<double>(N) * 4.0 + 1024.0 + ca_rd;
                                const double write_b =
                                    static_cast<double>(total_groups) * (512.0 * 2.0 + 8.0) + 4.0 +
                                    static_cast<double>(owned_groups) * static_cast<double>(c_rb + s_rb) +
                                    ca_wr;
                                const double gate = (N >= 64) ? 80.0 : 0.0;
                                auto row = make_row("prep", "compress_prep", fmt_name, mode_name, B,
                                                    T, pos0, cp, ts_stats, read_b, write_b, 0.0,
                                                    0.0, kSparkMixedGbs, gate);
                                print_row(row);
                                rows.push_back(std::move(row));
                            }
                        }
                    }
                }
            }
        }

        // --- 3D: csa2_index_key_prepare ---
        if (cfg.op == "all" || cfg.op == "index_key") {
            for (int ratio : {1, 2}) {
                const int spp            = pt / ratio;
                const std::size_t c_rb   = is_mx ? 256ULL : 512ULL;
                const std::size_t s_rb   = is_mx ? 32ULL : 4ULL;
                const std::size_t ik_rb  = is_mx ? 64ULL : 128ULL;
                const std::size_t iks_rb = is_mx ? 4ULL : (has_idx_sc ? 1ULL : 0ULL);
                const std::size_t c_off    = 0;
                const std::size_t s_off    = align256(spp * c_rb);
                const std::size_t ik_off   = s_off + align256(spp * s_rb);
                const std::size_t iks_off  = ik_off + align256(spp * ik_rb);
                const std::size_t p_stride =
                    align256(iks_off + (iks_rb > 0 ? align256(spp * iks_rb) : 0ULL));

                for (int cp : cps) {
                    const std::string mode_name = "r" + std::to_string(ratio);
                    for (int G : ts) {
                        const int pos0          = (kPosBase / pt) * pt;
                        const int max_pos       = pos0 + G * ratio;
                        const int max_gpages    = (max_pos + pt) / pt;
                        const int max_lpages    = (max_gpages + cp - 1) / cp;
                        const int active_lpages =
                            std::max(2, ((G * ratio + 2 * pt) / pt + cp - 1) / cp);

                        std::vector<std::int32_t> h_pt(static_cast<std::size_t>(max_lpages), 0);
                        std::size_t step = 7;
                        while (active_lpages > 1 &&
                               std::gcd(step, static_cast<std::size_t>(active_lpages)) != 1) {
                            step += 2;
                        }
                        const int first_lp = (pos0 / pt) / cp;
                        for (int lp = first_lp; lp < max_lpages; ++lp) {
                            const std::size_t phys =
                                (static_cast<std::size_t>(lp - first_lp) * step + 3) % active_lpages;
                            h_pt[static_cast<std::size_t>(lp)] =
                                static_cast<std::int32_t>((phys * p_stride) >> 8);
                        }
                        DeviceBuffer d_pt(dev_id, h_pt.size() * 4);
                        CUDA_CHECK(cudaMemcpy(d_pt.data(), h_pt.data(), d_pt.size(), cudaMemcpyHostToDevice));

                        std::vector<std::int32_t> h_gpos(static_cast<std::size_t>(G));
                        std::vector<std::int32_t> h_grows(static_cast<std::size_t>(G), 0);
                        int owned_g = 0;
                        for (int i = 0; i < G; ++i) {
                            const int p = pos0 + i * ratio;
                            h_gpos[static_cast<std::size_t>(i)] = p;
                            const int j = p / ratio;
                            if (((j / spp) % cp) == 0) ++owned_g;
                        }
                        std::vector<std::int32_t> h_cnt{G};
                        DeviceBuffer d_gpos(dev_id, h_gpos.size() * 4);
                        DeviceBuffer d_grows(dev_id, h_grows.size() * 4);
                        DeviceBuffer d_cnt(dev_id, 4);
                        DeviceBuffer d_knorm(dev_id, 128 * 2);
                        fill_bf16_kernel<<<1, 128, 0, stream>>>(
                            reinterpret_cast<__nv_bfloat16*>(d_knorm.data()), 128, 6001U);
                        CUDA_CHECK(cudaMemcpy(d_gpos.data(), h_gpos.data(), d_gpos.size(), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_grows.data(), h_grows.data(), d_grows.size(), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_cnt.data(), h_cnt.data(), 4, cudaMemcpyHostToDevice));

                        const std::size_t raw_b   = static_cast<std::size_t>(G) * 128 * 2;
                        const std::size_t track_b = static_cast<std::size_t>(active_lpages) * p_stride;
                        const std::size_t per     = raw_b + track_b + 1024;
                        const int nrep =
                            cfg.ncu_mode
                                ? 1
                                : std::clamp<int>(
                                      static_cast<int>((kColdRotateBytes + per - 1) / per), 1, 256);

                        std::vector<DeviceBuffer> raw_bufs, tr_bufs;
                        for (int r = 0; r < nrep; ++r) {
                            DeviceBuffer rb(dev_id, raw_b);
                            DeviceBuffer tb(dev_id, track_b);
                            fill_bf16_kernel<<<std::min(2048, (G * 128 + 255) / 256), 256, 0, stream>>>(
                                reinterpret_cast<__nv_bfloat16*>(rb.data()),
                                static_cast<std::size_t>(G) * 128, 6101U + r * 29U);
                            raw_bufs.push_back(std::move(rb));
                            tr_bufs.push_back(std::move(tb));
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));

                        auto ts_stats = timer.measure_rotating(nrep, [&](int r) {
                            PagedKvTrackView tr{};
                            tr.arena_base        = tr_bufs[static_cast<std::size_t>(r)].span();
                            tr.page_table        = Tensor(d_pt.span(), DType::I32, {max_lpages, 1});
                            tr.residency         = context::TrackResidency::DeviceResident;
                            tr.block_tokens      = kvf.page_tokens;
                            tr.max_pages_per_seq = static_cast<std::uint32_t>(max_lpages);
                            tr.cp_rank           = 0;
                            tr.cp_size           = static_cast<std::uint32_t>(cp);
                            tr.record_bytes      = p_stride;
                            tr.num_planes        = kvf.planes_per_group();
                            tr.planes[0]         = {c_off, spp * c_rb,
                                                    is_mx ? DType::FP4_E2M1 : DType::FP8_E4M3FN,
                                                    kvf.compressed_kv_quant, 512, 1,
                                                    static_cast<std::uint32_t>(ratio), 1};
                            tr.planes[1]         = {s_off, spp * s_rb,
                                                    is_mx ? DType::FP8_E4M3FN : DType::FP32,
                                                    kvf.compressed_kv_quant,
                                                    is_mx ? static_cast<std::uint32_t>(s_rb) : 1U, 1,
                                                    static_cast<std::uint32_t>(ratio), 1};
                            tr.planes[2]         = {ik_off, spp * ik_rb,
                                                    is_mx ? DType::FP4_E2M1 : DType::FP8_E4M3FN,
                                                    kvf.index_k_quant, 128, 1,
                                                    static_cast<std::uint32_t>(ratio), 1};
                            if (tr.num_planes > 3U) {
                                tr.planes[3] = {iks_off, spp * iks_rb, DType::UE8M0,
                                                kvf.index_k_quant,
                                                static_cast<std::uint32_t>(iks_rb), 1,
                                                static_cast<std::uint32_t>(ratio), 1};
                            }
                            Csa2CompressedTrackBinding bind{tr, 0, 0};

                            Tensor t_raw(raw_bufs[static_cast<std::size_t>(r)].span(), DType::BF16,
                                         {128, G});
                            Tensor t_kn(d_knorm.span(), DType::BF16, {128});
                            Tensor t_gp(d_gpos.span(), DType::I32, {G});
                            Tensor t_gr(d_grows.span(), DType::I32, {G});
                            Tensor t_gc(d_cnt.span(), DType::I32, {1});
                            return [=]() mutable {
                                csa2_index_key_prepare(t_raw, t_kn, 1e-20F, rspec128, t_gp, t_gr,
                                                       t_gc, ratio, false, bind, kvf, exec);
                            };
                        });

                        const double read_b =
                            static_cast<double>(G) * 8.0 +
                            static_cast<double>(owned_g) * (128.0 * 2.0) + 256.0 +
                            static_cast<double>(active_lpages) * 4.0;
                        const double write_b =
                            static_cast<double>(owned_g) * static_cast<double>(ik_rb + iks_rb);
                        const double gate = (owned_g >= 64) ? 80.0 : 0.0;
                        auto row = make_row("prep", "index_key_prep", fmt_name, mode_name, 1, G,
                                            pos0, cp, ts_stats, read_b, write_b, 0.0, 0.0,
                                            kSparkMixedGbs, gate);
                        print_row(row);
                        rows.push_back(std::move(row));
                    }
                }
            }
        }
    }
}

void write_csv(const std::string& path, const std::vector<ResultRow>& rows) {
    if (path.empty()) return;
    std::ofstream ofs(path);
    ofs << "suite,op,fmt,mode,B,T,L,cp,med_us,min_us,p95_us,read_bytes,write_bytes,flops,"
           "eff_bw_gbs,eff_tflops,rf_pct,gate_pct,bound,status,note\n";
    for (const auto& r : rows) {
        ofs << r.suite << ',' << r.op << ',' << r.fmt << ',' << r.mode << ',' << r.b << ',' << r.t
            << ',' << r.l << ',' << r.cp << ',' << std::fixed << std::setprecision(3) << r.med_us
            << ',' << r.min_us << ',' << r.p95_us << ',' << std::setprecision(0) << r.read_bytes
            << ',' << r.write_bytes << ',' << r.flops << ',' << std::setprecision(2)
            << r.eff_bw_gbs << ',' << r.eff_tflops << ',' << std::setprecision(1) << r.rf_pct << ','
            << r.gate_pct << ',' << r.bound << ',' << r.status << ',' << r.note << '\n';
    }
    std::printf("\nWrote CSV: %s (%zu rows)\n", path.c_str(), rows.size());
}

void print_summary(const std::vector<ResultRow>& rows) {
    std::vector<const ResultRow*> fails;
    int pass = 0, launch = 0, info = 0;
    for (const auto& r : rows) {
        if (r.status == "FAIL") fails.push_back(&r);
        else if (r.status == "PASS") ++pass;
        else if (r.status == "LAUNCH") ++launch;
        else ++info;
    }
    std::sort(fails.begin(), fails.end(),
              [](const ResultRow* a, const ResultRow* b) { return a->rf_pct < b->rf_pct; });
    std::printf("\n=== SUMMARY: total=%zu PASS=%d FAIL=%zu LAUNCH=%d INFO=%d ===\n", rows.size(),
                pass, fails.size(), launch, info);
    if (!fails.empty()) {
        std::printf("\n=== ALL FAILING / LAGGING POINTS (%zu) (sorted worst RF%% first) ===\n",
                    fails.size());
        print_header();
        for (const auto* f : fails) { print_row(*f); }
    }
}

CliConfig parse_cli(int argc, char** argv) {
    CliConfig c{};
    auto next_val = [&](int& i, const char* flag) -> std::string {
        const std::string arg = argv[i];
        const auto eq         = arg.find('=');
        if (eq != std::string::npos) return arg.substr(eq + 1);
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--suite", 0) == 0) c.suite = next_val(i, "--suite");
        else if (a.rfind("--format", 0) == 0) c.format = next_val(i, "--format");
        else if (a.rfind("--mode", 0) == 0) c.mode = next_val(i, "--mode");
        else if (a.rfind("--op", 0) == 0) c.op = next_val(i, "--op");
        else if (a.rfind("--cp", 0) == 0) c.filter_cp = std::stoi(next_val(i, "--cp"));
        else if (a.rfind("--L", 0) == 0) c.filter_l = std::stoi(next_val(i, "--L"));
        else if (a.rfind("--T", 0) == 0) c.filter_t = std::stoi(next_val(i, "--T"));
        else if (a.rfind("--B", 0) == 0) c.filter_b = std::stoi(next_val(i, "--B"));
        else if (a.rfind("--warmup", 0) == 0) c.warmup = std::stoi(next_val(i, "--warmup"));
        else if (a.rfind("--repeat", 0) == 0) c.repeat = std::stoi(next_val(i, "--repeat"));
        else if (a.rfind("--csv", 0) == 0) c.csv_path = next_val(i, "--csv");
        else if (a == "--quick") c.quick = true;
        else if (a == "--ncu") c.ncu_mode = true;
        else if (a == "--verify") c.verify = true;
        else if (a == "--no-flush") c.cold_flush = false;
        else throw std::invalid_argument("Unknown arg: " + a);
    }
    return c;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto cfg = parse_cli(argc, argv);
        DeviceContext dev(0);
        bench::L2FlushContext flush(dev, 128ULL << 20);
        if (!cfg.ncu_mode) {
            const double live_bw = flush.wake_clocks(dev, 300);
            std::printf("# DGX Spark CSA2 Cold Bench | SMs=%d | L2=%.1f MiB | Flush=%.0f MiB | "
                        "LiveRead=%.1f GB/s | Roof(R/W/Mix)=(%.1f/%.1f/%.1f GB/s) | "
                        "MMA(FP4/FP8)=(%.1f/%.1f TF)\n",
                        dev.multiprocessor_count(),
                        static_cast<double>(flush.device_l2_bytes()) / (1024.0 * 1024.0),
                        static_cast<double>(flush.bytes()) / (1024.0 * 1024.0), live_bw,
                        kSparkReadGbs, kSparkWriteGbs, kSparkMixedGbs, kSparkFp4Tf, kSparkFp8Tf);
        }

        RotatingTimer timer{dev, flush, cfg};
        std::vector<ResultRow> rows;
        print_header();

        if (cfg.suite == "all" || cfg.suite == "indexer")
            run_indexer_suite(dev, timer, cfg, rows);
        if (cfg.suite == "all" || cfg.suite == "cp_merge")
            run_cp_merge_suite(dev, timer, cfg, rows);
        if (cfg.suite == "all" || cfg.suite == "prep")
            run_prep_suite(dev, timer, cfg, rows);

        print_summary(rows);
        write_csv(cfg.csv_path, rows);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
