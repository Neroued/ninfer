#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::bench {

// Explicit cache residency protocol for microbenchmarks.
// - ColdPerCall: default single-op production protocol. Evicts LLC before every timed call.
// - WarmUpperBound: explicit on-chip cache / TCU probe. Outputs carry [WARM_CACHE_ONLY].
enum class CacheProtocol : std::uint8_t {
    ColdPerCall,
    WarmUpperBound,
};

// Timing boundary for GPU operator measurements.
// - GraphBody: graph-internal external events (zero host launch overhead, sub-microsecond resolution).
// - GraphLaunch: graph-external events (includes cudaGraphLaunch dispatch overhead).
// - Eager: bare stream events (includes CPU launch overhead).
enum class TimingMode : std::uint8_t {
    GraphBody,
    GraphLaunch,
    Eager,
};

struct TimingStats {
    double median_us = 0.0;
    double min_us    = 0.0;
    double p95_us    = 0.0;
};

struct MeasureConfig {
    CacheProtocol cache        = CacheProtocol::ColdPerCall;
    TimingMode timing          = TimingMode::GraphBody;
    int warmup                 = 5;
    int repeat                 = 25;
    int calls_per_sample       = 1;
    std::uint32_t condition_us = 0;
};

[[nodiscard]] inline const char* protocol_name(CacheProtocol cache) noexcept {
    return cache == CacheProtocol::ColdPerCall ? "ColdPerCall" : "WarmUpperBound";
}

[[nodiscard]] inline const char* warm_marker(CacheProtocol cache) noexcept {
    return cache == CacheProtocol::WarmUpperBound ? "[WARM_CACHE_ONLY]" : "";
}

[[nodiscard]] inline const char* timing_name(TimingMode timing) noexcept {
    switch (timing) {
    case TimingMode::GraphBody: return "GraphBody";
    case TimingMode::GraphLaunch: return "GraphLaunch";
    case TimingMode::Eager: return "Eager";
    }
    return "GraphBody";
}

// Hard invariant #1 (pure logical impossibility, zero false positives):
// An unindexed closure fn() invoked >1 times inside one flushed launch is guaranteed to reuse
// the exact same addresses in LLC after call 0, so it can never be a valid ColdPerCall sample.
inline void validate_unindexed_measure_config(const MeasureConfig& cfg) {
    if (cfg.warmup < 1) {
        throw std::invalid_argument("MeasureConfig: warmup must be >= 1");
    }
    if (cfg.repeat < 1) {
        throw std::invalid_argument("MeasureConfig: repeat must be >= 1");
    }
    if (cfg.calls_per_sample < 1) {
        throw std::invalid_argument("MeasureConfig: calls_per_sample must be >= 1");
    }
    if (cfg.timing != TimingMode::GraphBody && cfg.calls_per_sample > 1) {
        throw std::invalid_argument(
            "MeasureConfig: calls_per_sample > 1 requires TimingMode::GraphBody");
    }
    if (cfg.cache == CacheProtocol::ColdPerCall && cfg.calls_per_sample > 1) {
        throw std::invalid_argument(
            "MeasureConfig: ColdPerCall with an unindexed closure and calls_per_sample > 1 "
            "reuses identical buffers in LLC; use calls_per_sample=1 (GraphBody external events) "
            "for cold measurements or CacheProtocol::WarmUpperBound for cache-resident probing");
    }
}

struct FlushPlan {
    std::size_t flush_bytes     = 0;
    std::size_t device_l2_bytes = 0;
    double l2_multiplier        = 0.0;
    bool under_recommended      = false;
};

// Default flush buffer is max(3 * device_l2_bytes, 256 MiB):
// - DGX Spark (24 MiB L2) -> 256 MiB (10.7x L2)
// - RTX 5090 (96 MiB L2)  -> 288 MiB (3.0x L2)
// Explicit non-zero overrides are honored (e.g. VRAM-tight runs) with an advisory flag when < 2x L2.
[[nodiscard]] inline FlushPlan plan_l2_flush(std::size_t device_l2_bytes,
                                             std::size_t requested_bytes = 0) noexcept {
    constexpr std::size_t kDefaultFloorBytes = 256ULL << 20;
    constexpr std::size_t kMinAutoMultiplier = 3ULL;
    const std::size_t effective_l2           = device_l2_bytes;
    const std::size_t auto_bytes =
        std::max<std::size_t>(effective_l2 * kMinAutoMultiplier, kDefaultFloorBytes);
    const std::size_t chosen = requested_bytes > 0 ? requested_bytes : auto_bytes;
    const double mult =
        effective_l2 > 0 ? static_cast<double>(chosen) / static_cast<double>(effective_l2) : 0.0;
    return FlushPlan{
        .flush_bytes       = chosen,
        .device_l2_bytes   = effective_l2,
        .l2_multiplier     = mult,
        .under_recommended = (effective_l2 > 0 && chosen < effective_l2 * 2ULL),
    };
}

// Hard invariant #2 (silent no-op prevention):
// Requesting cold cache eviction with a null or too-small buffer is always a harness bug.
inline void validate_cold_flush_storage(const void* ptr, std::size_t bytes,
                                        std::size_t min_usable_bytes) {
    if (ptr == nullptr || bytes < min_usable_bytes) {
        throw std::invalid_argument(
            "L2FlushContext: cold cache eviction requires a valid allocated flush buffer");
    }
}

struct HardwareRoofline {
    const char* name           = "unknown";
    std::size_t l2_bytes       = 0;
    double dram_spec_gbs       = 0.0;
    double sustained_read_gbs  = 0.0;
    double sustained_write_gbs = 0.0;
    double live_read_gbs       = 0.0;
    double bf16_f32_tflops     = 0.0;
    double fp8_f16_tflops      = 0.0;
    double fp8_f32_tflops      = 0.0;
    double mxfp8_f32_tflops    = 0.0;
    double nvfp4_f32_tflops    = 0.0;
    double int8_tflops         = 0.0;

    [[nodiscard]] double effective_write_gbs() const noexcept {
        return sustained_write_gbs > 0.0 ? sustained_write_gbs : sustained_read_gbs;
    }

    [[nodiscard]] double reference_bw_gbs() const noexcept {
        return std::max({live_read_gbs, sustained_read_gbs, dram_spec_gbs});
    }
};

struct WorkloadModel {
    double read_bytes            = 0.0;
    double write_bytes           = 0.0;
    double flops                 = 0.0;
    double peak_tflops           = 0.0;
    bool allows_intra_call_reuse = false;

    [[nodiscard]] static WorkloadModel total_io(double total_bytes, double flops = 0.0,
                                                double peak_tflops     = 0.0,
                                                bool intra_call_reuse  = false) noexcept {
        return WorkloadModel{total_bytes, 0.0, flops, peak_tflops, intra_call_reuse};
    }

    [[nodiscard]] double total_bytes() const noexcept { return read_bytes + write_bytes; }
};

struct RooflineCheck {
    double eff_bw_gbs        = 0.0;
    double eff_tflops        = 0.0;
    double live_bw_pct       = 0.0;
    double profile_roof_pct  = 0.0;
    double physical_floor_us = 0.0;
    bool flag_over_live_bw   = false;
};

// Non-blocking advisory sanity check against live-calibrated DRAM bandwidth (with static ceilings as
// fallback). Because reference_bw_gbs() takes max(live, sustained, spec), overclocked GPUs track
// automatically without false positives.
//
// Write-back LLC physics: on a single cold-cache kernel call whose total working set fits within
// ~2x LLC, the write output can be absorbed into a write-back LLC before kernel exit while reads
// still come from DRAM (legitimately producing up to ~2x apparent read+write bandwidth on copy-like
// ops such as KDA state update or mHC post). Therefore:
// - If read/write are separated, mandatory DRAM bytes = read_bytes + max(0, write_bytes - l2_bytes).
// - If only total_io is provided and total_bytes <= 2*l2_bytes, allow up to 2.05x ref_bw before
//   flagging; above 2*l2_bytes (where LLC cannot absorb the write footprint), flag above 1.15x.
[[nodiscard]] inline RooflineCheck evaluate_roofline_check(const HardwareRoofline& hw,
                                                           const TimingStats& stats,
                                                           const WorkloadModel& work,
                                                           CacheProtocol cache) noexcept {
    RooflineCheck out{};
    const double total_b   = work.total_bytes();
    const double read_bw   = hw.sustained_read_gbs > 0.0 ? hw.sustained_read_gbs : hw.live_read_gbs;
    const double write_bw  = hw.effective_write_gbs() > 0.0 ? hw.effective_write_gbs() : read_bw;
    const double t_mem_us  = (read_bw > 0.0 ? (work.read_bytes / (read_bw * 1e3)) : 0.0) +
                             (write_bw > 0.0 ? (work.write_bytes / (write_bw * 1e3)) : 0.0);
    const double t_comp_us =
        (work.peak_tflops > 0.0) ? (work.flops / (work.peak_tflops * 1e6)) : 0.0;
    out.physical_floor_us = std::max(t_mem_us, t_comp_us);

    if (stats.median_us <= 0.0) { return out; }

    out.eff_bw_gbs       = total_b / (stats.median_us * 1e3);
    out.eff_tflops       = work.flops / (stats.median_us * 1e6);
    const double ref_bw  = hw.reference_bw_gbs();
    out.live_bw_pct      = (ref_bw > 0.0) ? (100.0 * out.eff_bw_gbs / ref_bw) : 0.0;
    out.profile_roof_pct = (out.physical_floor_us > 0.0)
                               ? (100.0 * out.physical_floor_us / stats.median_us)
                               : 0.0;

    if (cache == CacheProtocol::ColdPerCall && !work.allows_intra_call_reuse && ref_bw > 0.0 &&
        out.physical_floor_us >= 2.0) {
        const double l2_b = static_cast<double>(hw.l2_bytes);
        if (work.write_bytes > 0.0 && l2_b > 0.0) {
            const double dram_mandatory_b =
                work.read_bytes + std::max(0.0, work.write_bytes - l2_b);
            const double mandatory_bw_gbs = dram_mandatory_b / (stats.median_us * 1e3);
            if (mandatory_bw_gbs > ref_bw * 1.15) { out.flag_over_live_bw = true; }
        } else {
            const bool writeback_absorb_window = (l2_b > 0.0 && total_b <= 2.0 * l2_b);
            const double factor                = writeback_absorb_window ? 2.05 : 1.15;
            if (out.eff_bw_gbs > ref_bw * factor) { out.flag_over_live_bw = true; }
        }
    }
    return out;
}

struct AuditSummary {
    std::size_t points            = 0;
    std::size_t over_live_bw_hits = 0;

    void record(const RooflineCheck& chk) noexcept {
        ++points;
        if (chk.flag_over_live_bw) { ++over_live_bw_hits; }
    }
};

} // namespace ninfer::ops::bench
