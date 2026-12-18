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
#include "suites/kpool_mla_suite.cuh"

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
        "  --suite=all|decode|verify|prefill|ragged|swa|context|lse_merge|vision|qsa|indexer|kpool_mla\n"
        "  --format=all|bf16|int8|fp8|nvfp4|k8v4\n"
        "  --profile=quick|full\n"
        "  --kpool-case=op,B,T,L,mode,form[,format] (repeatable, cold graph body only)\n"
        "    sparse|dsa with bf16|mxfp8 and dense|ragged|skew\n"
        "    breakdown|prepare|ordered|split|post with full|query-history|history and update|record\n"
        "    tail with all|one|mixed|zero and [ragged-]alias|disjoint (L=layers)\n"
        "  --indexer-shape=B,T,L  (repeat to select specific dense points)\n"
        "  --cold-cache=1|0\n"
        "  --body-timing=1|0\n"
        "  --graph=auto|1|0\n"
        "  --warmup=N  --repeat=N  --flush-mib=M\n"
        "  --json=PATH\n");
}

} // namespace

int main(int argc, char** argv) {
    BenchConfig cfg{};
    std::vector<kpool_bench::Case> kpool_shapes;
    bool explicit_timing = false;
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
        } else if (starts_with(a, "--kpool-case=")) {
            try {
                kpool_shapes.push_back(kpool_bench::parse(a + 13));
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "%s\n", e.what());
                return 2;
            }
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
            explicit_timing = true;
            cfg.body_timing = std::atoi(a + 14) != 0;
        } else if (std::strcmp(a, "--body-timing") == 0) {
            cfg.body_timing = true;
        } else if (starts_with(a, "--graph=")) {
            cfg.graph = a + 8;
        } else if (starts_with(a, "--warmup=")) {
            cfg.warmup = std::atoi(a + 9);
        } else if (starts_with(a, "--repeat=")) {
            cfg.repeat = std::atoi(a + 9);
        } else if (starts_with(a, "--flush-mib=")) {
            cfg.flush_mib = std::stoull(a + 12);
        } else if (starts_with(a, "--json=")) {
            cfg.json = a + 7;
        } else {
            std::fprintf(stderr, "Unknown flag: %s\n", a);
            print_usage();
            return 2;
        }
    }

    if (cfg.suite == "kpool_mla") {
        if (!explicit_timing) { cfg.body_timing = true; }
        if (!cfg.flush_mib) { cfg.flush_mib = 256; }
    }
    DeviceContext dev(0);
    ops::bench::L2FlushContext flush(dev, cfg.flush_mib << 20);
    flush.wake_clocks(dev);
    const auto hw    = ops::bench::detect_roofline(dev, &flush);
    const auto& prop = dev.properties();
    const auto proto = cfg.cold_cache ? ops::bench::CacheProtocol::ColdPerCall
                                      : ops::bench::CacheProtocol::WarmUpperBound;
    std::printf("NInfer v2 Attention Roofline Benchmark | GPU=%s (%s, SM%d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name.c_str(), hw.name, prop.compute_capability_major,
                prop.compute_capability_minor, dev.multiprocessor_count(),
                static_cast<double>(flush.device_l2_bytes()) / (1024.0 * 1024.0));
    const double fp8_peak =
        (hw.mxfp8_f32_tflops > 0.0) ? hw.mxfp8_f32_tflops : hw.fp8_f32_tflops;
    std::printf("Roofline Ceilings: LiveRead=%.1f GB/s | BW_Spec=%.1f GB/s (Profile=%.1f) | BF16=%.1f TFLOPS | FP8=%.1f TFLOPS | Hybrid(FP8+FP16)=%.1f TFLOPS\n",
                hw.live_read_gbs, hw.dram_spec_gbs, hw.sustained_read_gbs, hw.bf16_f32_tflops,
                fp8_peak, effective_peak_tflops(hw, ops::common::KvCodecKind::Fp8G128, true));
    std::printf("Config: suite=%s format=%s profile=%s protocol=%s%s%s flush=%zuMiB(%.1fx L2) graph=%s body=%d warmup=%d repeat=%d\n\n",
                cfg.suite.c_str(), cfg.format.c_str(), cfg.profile.c_str(),
                ops::bench::protocol_name(proto),
                proto == ops::bench::CacheProtocol::WarmUpperBound ? " " : "",
                ops::bench::warm_marker(proto), flush.bytes() >> 20, flush.l2_multiplier(),
                cfg.graph.c_str(), cfg.body_timing ? 1 : 0, cfg.warmup, cfg.repeat);

    print_table_header();
    std::vector<BenchRecord> records;
    if (want_suite(cfg, "decode"))  { run_decode_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "verify"))  { run_verify_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "prefill")) { run_prefill_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "ragged"))  { run_ragged_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "swa"))     { run_swa_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "context")) { run_context_suite(dev, hw, cfg, flush, records); }
    if (cfg.suite == "lse_merge")   { run_lse_merge_suite(dev, hw, cfg, flush, records); }
    if (want_suite(cfg, "vision"))  { run_vision_suite(dev, hw, cfg, flush, records); }
    if (cfg.suite == "kpool_mla") {
        try {
            kpool_bench::suite({dev, hw, cfg, flush, records}, kpool_shapes);
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
    if (want_suite(cfg, "indexer")) {
        run_indexer_suite(dev, hw, cfg, flush, records, indexer_shapes);
    }
    if (want_suite(cfg, "qsa") &&
        (cfg.suite == "qsa" || ops::common::target_capabilities().has_sparse_attention)) {
        run_qsa_suite(dev, hw, cfg, flush, records);
    }

    print_diagnostics(records);
    ops::bench::AuditSummary audit{};
    for (const auto& r : records) {
        ++audit.points;
        if (r.flag_over_live_bw) { ++audit.over_live_bw_hits; }
    }
    ops::bench::print_audit_footer(flush, make_attn_measure_cfg(cfg, cfg.graph != "0"), hw, audit);
    write_json_report(cfg.json, hw, records);
    return 0;
}
