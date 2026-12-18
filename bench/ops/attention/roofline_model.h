#pragma once

#include "../common/bench_harness.h"
#include "ninfer/ops/attention/geometry.h"
#include "common/attention/operands.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ninfer::ops::bench_attn {

enum class BoundKind : std::uint8_t { Launch, Memory, Compute };

[[nodiscard]] inline const char* bound_name(BoundKind b) noexcept {
    switch (b) {
    case BoundKind::Launch: return "LAUNCH";
    case BoundKind::Memory: return "MEM";
    case BoundKind::Compute: return "COMP";
    }
    return "MEM";
}

[[nodiscard]] inline const char* codec_short_name(common::KvCodecKind c) noexcept {
    switch (c) {
    case common::KvCodecKind::Bf16F16: return "bf16";
    case common::KvCodecKind::Bf16Bf16: return "bf16_vbf16";
    case common::KvCodecKind::Int8G64: return "int8";
    case common::KvCodecKind::Fp8G128: return "fp8";
    case common::KvCodecKind::Nvfp4G16: return "nvfp4";
    case common::KvCodecKind::K8V4: return "k8v4";
    }
    return "bf16";
}

// Exact minimum algorithmic K+V bytes stored per (token, kv_head) for each codec.
[[nodiscard]] inline double kv_bytes_per_token_head(common::KvCodecKind codec,
                                                    std::int32_t head_dim) noexcept {
    const double d = static_cast<double>(head_dim);
    switch (codec) {
    case common::KvCodecKind::Bf16F16:
    case common::KvCodecKind::Bf16Bf16: return 2.0 * d * 2.0; // K BF16 + V FP16/BF16
    case common::KvCodecKind::Int8G64: return 2.0 * (d + (d / 64.0) * 2.0);
    case common::KvCodecKind::Fp8G128: return 2.0 * (d + (d / 128.0) * 1.0);
    case common::KvCodecKind::Nvfp4G16: return 2.0 * (d * 0.5 + (d / 16.0) * 1.0);
    case common::KvCodecKind::K8V4:
        return (d + (d / 128.0) * 1.0) + (d * 0.5 + (d / 16.0) * 1.0);
    }
    return 2.0 * d * 2.0;
}

// Effective hardware TFLOPS ceiling:
// Hybrid MXFP8 QK^T + FP16 PV uses harmonic mean of MXFP8 and BF16/FP16 sustained ceilings
// (RTX 5090: 335.2 TFLOPS; DGX Spark: 167.4 TFLOPS).
[[nodiscard]] inline double effective_peak_tflops(const bench::HardwareRoofline& hw,
                                                  common::KvCodecKind codec,
                                                  bool uses_mxfp8_qk) noexcept {
    const double fp8_peak =
        (hw.mxfp8_f32_tflops > 0.0) ? hw.mxfp8_f32_tflops : hw.fp8_f32_tflops;
    if (uses_mxfp8_qk &&
        (codec == common::KvCodecKind::Fp8G128 || codec == common::KvCodecKind::K8V4) &&
        fp8_peak > 0.0 && hw.bf16_f32_tflops > 0.0) {
        return 2.0 / ((1.0 / fp8_peak) + (1.0 / hw.bf16_f32_tflops));
    }
    return hw.bf16_f32_tflops;
}

struct BenchRecord {
    std::string suite;
    std::string series_key; // grouping key for monotonicity checks
    std::string case_name;
    std::string format;
    std::int64_t sweep_x    = 0; // monotonic axis value within series_key
    std::int32_t batch      = 1;
    std::int32_t width      = 1;
    std::int32_t context    = 0;
    bool use_graph          = false;
    bool cold_cache         = true;
    double median_us        = 0.0;
    double min_us           = 0.0;
    double p95_us           = 0.0;
    double useful_flops     = 0.0;
    double min_bytes        = 0.0;
    double eff_bw_gbs       = 0.0;
    double eff_tflops       = 0.0;
    double peak_bw_gbs      = 0.0;
    double peak_tflops      = 0.0;
    double t_mem_us         = 0.0;
    double t_comp_us        = 0.0;
    double t_launch_us      = 0.0;
    double t_roof_us        = 0.0;
    double pct_bw           = 0.0;
    double pct_comp         = 0.0;
    double pct_roof         = 0.0;
    bool flag_over_live_bw  = false;
    BoundKind bound         = BoundKind::Memory;
    std::string note;
};

[[nodiscard]] inline BenchRecord evaluate_roofline(
    const bench::HardwareRoofline& hw, std::string suite, std::string series_key,
    std::string case_name, std::string format, std::int64_t sweep_x, std::int32_t batch,
    std::int32_t width, std::int32_t context, bool use_graph, bool cold_cache,
    const bench::TimingStats& ts, double useful_flops, double min_bytes, double peak_tflops,
    std::string note = {}, bool intra_call_reuse = false) {
    BenchRecord r{};
    r.suite        = std::move(suite);
    r.series_key   = std::move(series_key);
    r.case_name    = std::move(case_name);
    r.format       = std::move(format);
    r.sweep_x      = sweep_x;
    r.batch        = batch;
    r.width        = width;
    r.context      = context;
    r.use_graph    = use_graph;
    r.cold_cache   = cold_cache;
    r.median_us    = ts.median_us;
    r.min_us       = ts.min_us;
    r.p95_us       = ts.p95_us;
    r.useful_flops = useful_flops;
    r.min_bytes    = min_bytes;
    r.peak_bw_gbs  = hw.dram_spec_gbs > 0.0 ? hw.dram_spec_gbs : hw.sustained_read_gbs;
    r.peak_tflops  = peak_tflops;
    r.t_launch_us  = use_graph ? 1.5 : 3.0;
    r.t_mem_us     = (r.peak_bw_gbs > 0.0) ? ((min_bytes / 1e9) / r.peak_bw_gbs * 1e6) : 0.0;
    r.t_comp_us    = (peak_tflops > 0.0) ? ((useful_flops / 1e12) / peak_tflops * 1e6) : 0.0;
    r.t_roof_us    = std::max({r.t_mem_us, r.t_comp_us, r.t_launch_us});

    if (std::max(r.t_mem_us, r.t_comp_us) < 2.0 * r.t_launch_us) {
        r.bound = BoundKind::Launch;
    } else if (r.t_mem_us >= r.t_comp_us) {
        r.bound = BoundKind::Memory;
    } else {
        r.bound = BoundKind::Compute;
    }

    if (r.median_us > 0.0) {
        r.eff_bw_gbs = (min_bytes / 1e9) / (r.median_us * 1e-6);
        r.eff_tflops = (useful_flops / 1e12) / (r.median_us * 1e-6);
        r.pct_bw     = (r.peak_bw_gbs > 0.0) ? (100.0 * r.eff_bw_gbs / r.peak_bw_gbs) : 0.0;
        r.pct_comp   = (r.peak_tflops > 0.0) ? (100.0 * r.eff_tflops / r.peak_tflops) : 0.0;
        r.pct_roof   = 100.0 * r.t_roof_us / r.median_us;
    }
    r.note = std::move(note);
    const auto chk = bench::evaluate_roofline_check(
        hw, ts,
        bench::WorkloadModel::total_io(min_bytes, useful_flops, peak_tflops, intra_call_reuse),
        cold_cache ? bench::CacheProtocol::ColdPerCall : bench::CacheProtocol::WarmUpperBound);
    r.flag_over_live_bw = chk.flag_over_live_bw;
    if (r.flag_over_live_bw) {
        if (!r.note.empty()) { r.note += " "; }
        r.note += "[CHECK:OVER_LIVE_BW]";
    }
    return r;
}

inline void print_table_header() {
    std::printf(
        "%-8s %-34s %-6s %6s %8s %7s %7s %6s %6s %6s  %-6s  %s\n",
        "SUITE", "CASE", "FMT", "MODE", "MED_US", "BW_GBS", "TFLOPS", "%BW", "%COMP", "%ROOF",
        "BOUND", "NOTE");
    std::printf("%s\n", std::string(118, '-').c_str());
}

inline void print_record(const BenchRecord& r) {
    const char* mode = r.use_graph ? (r.cold_cache ? "G/C" : "G/W")
                                   : (r.cold_cache ? "E/C" : "E/W");
    std::printf(
        "%-8s %-34s %-6s %6s %8.2f %7.1f %7.2f %5.1f%% %5.1f%% %5.1f%%  %-6s  %s\n",
        r.suite.c_str(), r.case_name.c_str(), r.format.c_str(), mode, r.median_us, r.eff_bw_gbs,
        r.eff_tflops, r.pct_bw, r.pct_comp, r.pct_roof, bound_name(r.bound), r.note.c_str());
    std::fflush(stdout);
}

inline void print_diagnostics(const std::vector<BenchRecord>& records) {
    std::printf("\n=== TOP-10 LOWEST %%ROOF HOTSPOTS (excluding LAUNCH-bound) ===\n");
    std::vector<const BenchRecord*> non_launch;
    for (const auto& r : records) {
        if (r.bound != BoundKind::Launch) { non_launch.push_back(&r); }
    }
    std::sort(non_launch.begin(), non_launch.end(),
              [](const BenchRecord* a, const BenchRecord* b) { return a->pct_roof < b->pct_roof; });
    const std::size_t top_n = std::min<std::size_t>(10, non_launch.size());
    for (std::size_t i = 0; i < top_n; ++i) {
        const auto& r = *non_launch[i];
        std::printf("  #%2zu [%-8s] %-34s fmt=%-5s med=%8.2f us  %5.1f%% Roof (%-4s: %%BW=%5.1f%%, %%Comp=%5.1f%%)\n",
                    i + 1, r.suite.c_str(), r.case_name.c_str(), r.format.c_str(), r.median_us,
                    r.pct_roof, bound_name(r.bound), r.pct_bw, r.pct_comp);
    }

    std::printf("\n=== MONOTONICITY ANOMALIES (>15%% %%ROOF CLIFF ON ADJACENT SWEEP POINTS) ===\n");
    std::map<std::string, std::vector<const BenchRecord*>> series;
    for (const auto& r : records) {
        if (!r.series_key.empty() && r.bound != BoundKind::Launch) {
            series[r.suite + ":" + r.format + ":" + r.series_key].push_back(&r);
        }
    }
    int anomalies = 0;
    for (auto& [key, pts] : series) {
        std::sort(pts.begin(), pts.end(),
                  [](const BenchRecord* a, const BenchRecord* b) { return a->sweep_x < b->sweep_x; });
        for (std::size_t i = 1; i < pts.size(); ++i) {
            const double drop = pts[i - 1]->pct_roof - pts[i]->pct_roof;
            if (drop > 15.0) {
                ++anomalies;
                std::printf("  [WARN] %s: %s (%.1f%%) -> %s (%.1f%%) [drop -%.1f%%]\n",
                            key.c_str(), pts[i - 1]->case_name.c_str(), pts[i - 1]->pct_roof,
                            pts[i]->case_name.c_str(), pts[i]->pct_roof, drop);
            }
        }
    }
    if (anomalies == 0) { std::printf("  None detected (smooth monotonicity across all sweeps).\n"); }
}

inline void write_json_report(const std::string& path, const bench::HardwareRoofline& hw,
                              const std::vector<BenchRecord>& records) {
    if (path.empty()) { return; }
    std::ofstream ofs(path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open JSON output: %s\n", path.c_str());
        return;
    }
    ofs << "{\n";
    ofs << "  \"hardware\": {\"name\": \"" << hw.name
        << "\", \"live_read_bw_gbs\": " << hw.live_read_gbs
        << ", \"sustained_bw_gbs\": " << hw.sustained_read_gbs
        << ", \"bf16_tflops\": " << hw.bf16_f32_tflops
        << ", \"mxfp8_tflops\": " << hw.mxfp8_f32_tflops << "},\n";
    ofs << "  \"records\": [\n";
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        ofs << "    {\"suite\": \"" << r.suite << "\", \"case\": \"" << r.case_name
            << "\", \"format\": \"" << r.format << "\", \"batch\": " << r.batch
            << ", \"width\": " << r.width << ", \"context\": " << r.context
            << ", \"graph\": " << (r.use_graph ? "true" : "false")
            << ", \"cold_cache\": " << (r.cold_cache ? "true" : "false")
            << ", \"median_us\": " << std::fixed << std::setprecision(3) << r.median_us
            << ", \"min_us\": " << r.min_us << ", \"p95_us\": " << r.p95_us
            << ", \"eff_bw_gbs\": " << r.eff_bw_gbs << ", \"eff_tflops\": " << r.eff_tflops
            << ", \"pct_bw\": " << r.pct_bw << ", \"pct_comp\": " << r.pct_comp
            << ", \"pct_roof\": " << r.pct_roof << ", \"bound\": \"" << bound_name(r.bound)
            << "\"}" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    std::printf("\nWrote JSON report: %s (%zu records)\n", path.c_str(), records.size());
}

} // namespace ninfer::ops::bench_attn
