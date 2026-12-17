#include "cuda_bridge.h"
#include "suites/context_suite.cuh"
#include "suites/decode_suite.cuh"
#include "suites/prefill_suite.cuh"
#include "suites/ragged_suite.cuh"
#include "suites/swa_suite.cuh"
#include "suites/verify_suite.cuh"
#include "suites/vision_suite.cuh"
#include "suites/qsa_suite.cuh"
#include "suites/indexer_suite.cuh"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops::bench_attn;

namespace {

bool starts_with(const char* s, const char* prefix) {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

void print_usage() {
    std::printf(
        "Usage: ninfer_bench_attention [options]\n"
        "  --suite=all|decode|verify|prefill|ragged|swa|context|lse_merge|vision|qsa|indexer\n"
        "  --format=all|bf16|int8|fp8|nvfp4|k8v4\n"
        "  --profile=quick|full\n"
        "  --indexer-shape=B,T,L  (repeat to select specific dense points)\n"
        "  --cold-cache=1|0\n"
        "  --body-timing=1|0\n"
        "  --graph=auto|1|0\n"
        "  --warmup=N  --repeat=N\n"
        "  --json=PATH\n");
}

} // namespace

int main(int argc, char** argv) {
    BenchConfig cfg{};
    std::vector<indexer_bench::Case> indexer_shapes;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            print_usage();
            return 0;
        } else if (starts_with(a, "--suite=")) {
            cfg.suite = a + 8;
        } else if (std::strcmp(a, "--suite") == 0 && i + 1 < argc) {
            cfg.suite = argv[++i];
        } else if (starts_with(a, "--format=")) {
            cfg.format = a + 9;
        } else if (starts_with(a, "--profile=")) {
            cfg.profile = a + 10;
        } else if (starts_with(a, "--indexer-shape=")) {
            indexer_bench::Case c{};
            char extra;
            if (std::sscanf(a + 16, "%d,%d,%d%c", &c.batch, &c.tokens, &c.capacity, &extra) != 3 ||
                c.batch < 1 || c.tokens < 1 || c.capacity < 1) {
                std::fprintf(stderr, "Expected positive --indexer-shape=B,T,L\n");
                return 2;
            }
            indexer_shapes.push_back(c);
        } else if (starts_with(a, "--cold-cache=")) {
            cfg.cold_cache = std::atoi(a + 13) != 0;
        } else if (starts_with(a, "--body-timing=")) {
            cfg.body_timing = std::atoi(a + 14) != 0;
        } else if (std::strcmp(a, "--body-timing") == 0) {
            cfg.body_timing = true;
        } else if (starts_with(a, "--graph=")) {
            cfg.graph = a + 8;
        } else if (starts_with(a, "--warmup=")) {
            cfg.warmup = std::atoi(a + 9);
        } else if (starts_with(a, "--repeat=")) {
            cfg.repeat = std::atoi(a + 9);
        } else if (starts_with(a, "--json=")) {
            cfg.json = a + 7;
        } else {
            std::fprintf(stderr, "Unknown flag: %s\n", a);
            print_usage();
            return 2;
        }
    }

    DeviceContext dev(0);
    const auto hw = ops::bench::detect_roofline(dev);
    const auto& prop = dev.properties();
    int l2_bytes_i = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes_i, cudaDevAttrL2CacheSize, dev.device_id()));
    const std::size_t l2_bytes = static_cast<std::size_t>(std::max(l2_bytes_i, 0));
    std::printf("NInfer v2 Attention Roofline Benchmark | GPU=%s (%s, SM%d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name.c_str(), hw.name, prop.compute_capability_major,
                prop.compute_capability_minor, dev.multiprocessor_count(),
                static_cast<double>(l2_bytes) / (1024.0 * 1024.0));
    const double fp8_peak =
        (hw.mxfp8_f32_tflops > 0.0) ? hw.mxfp8_f32_tflops : hw.fp8_f32_tflops;
    std::printf("Roofline Ceilings: BW_Spec=%.1f GB/s (Copy=%.1f) | BF16=%.1f TFLOPS | FP8=%.1f TFLOPS | Hybrid(FP8+FP16)=%.1f TFLOPS\n",
                hw.dram_spec_gbs, hw.sustained_read_gbs, hw.bf16_f32_tflops, fp8_peak,
                effective_peak_tflops(hw, ops::common::KvCodecKind::Fp8G128, true));
    std::printf("Config: suite=%s format=%s profile=%s cold_cache=%d graph=%s warmup=%d repeat=%d\n\n",
                cfg.suite.c_str(), cfg.format.c_str(), cfg.profile.c_str(),
                cfg.cold_cache ? 1 : 0, cfg.graph.c_str(), cfg.warmup, cfg.repeat);

    // Cold-L2 flush buffer (> 2.5x L2 cache)
    const std::size_t flush_bytes =
        std::max<std::size_t>(128ULL << 20, l2_bytes * 3ULL);
    DeviceBuffer flush_dev(dev.device_id(), flush_bytes);
    auto* flush_ptr = reinterpret_cast<std::uint64_t*>(flush_dev.data());
    ops::bench::wake_gpu_clocks(dev, flush_ptr, flush_bytes);

    print_table_header();
    std::vector<BenchRecord> records;
    if (want_suite(cfg, "decode"))  { run_decode_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "verify"))  { run_verify_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "prefill")) { run_prefill_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "ragged"))  { run_ragged_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "swa"))     { run_swa_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "context")) { run_context_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (cfg.suite == "lse_merge")   { run_lse_merge_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "vision"))  { run_vision_suite(dev, hw, cfg, flush_ptr, flush_bytes, records); }
    if (want_suite(cfg, "indexer")) {
        run_indexer_suite(dev, hw, cfg, flush_ptr, flush_bytes, records, indexer_shapes);
    }
    if (want_suite(cfg, "qsa") &&
        (cfg.suite == "qsa" || ops::common::target_capabilities().has_sparse_attention)) {
        run_qsa_suite(dev, hw, cfg, flush_ptr, flush_bytes, records);
    }

    print_diagnostics(records);
    write_json_report(cfg.json, hw, records);
    return 0;
}
