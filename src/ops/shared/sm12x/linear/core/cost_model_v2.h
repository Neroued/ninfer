#pragma once

#include "common/linear/operands.h"
#include "common/target_hardware.h"
#include "shared/sm12x/linear/core/schedule_host.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace ninfer::ops::sm12x::v2 {

using namespace common;

struct PathMeasurements {
    double deq_telements_per_s = 0;
    AuxKernelCostModel quantize{}, uniform_reduce{}, tail_reduce{};
};

struct Plan {
    SplitKPlan split{};
    RasterPlan raster{};
    std::size_t workspace_bytes = 0;
};

constexpr double knee(double tflops, double gbps, double bytes_per_weight) {
    return 1000 * tflops / gbps * bytes_per_weight / 2;
}

inline bool consumes_packet(const LinearProblemDesc& p, const KernelMeta& d) {
    return p.prequantized && d.act_path != ActivationPath::A16 &&
           (p.packet_scale_layout == ScaleLayout::None || p.packet_scale_layout == d.scale_layout);
}

inline bool can_run(const ChipHardwareProfile& hw, const LinearProblemDesc& p,
                    const KernelMeta& d) {
    if (!policy_allows_path(p.policy, d.act_path) ||
        (!p.has_bf16_input && !consumes_packet(p, d)) || p.m % d.align_m || p.k % d.align_k ||
        p.k < d.min_k || p.k > d.max_k || p.n < d.min_tokens || p.n > d.max_tokens ||
        d.real_occ <= 0 ||
        static_cast<std::size_t>(d.dynamic_smem_bytes + d.static_smem_bytes) >
            hw.smem_per_sm_bytes ||
        (d.fixed_split_k > 1 && div_up(p.k, d.bk) < d.fixed_split_k))
        return false;
    if (p.kind == ProjectionKind::Split &&
        (!includes(d.epilogue_mask, EpilogueMask::SingleSegSplit) || p.split_bm_gcd <= 0 ||
         p.split_bm_gcd % 8 || p.split_bm_gcd % d.split_row_granularity))
        return false;
    return (!p.has_bias || includes(d.epilogue_mask, EpilogueMask::Bias)) &&
           (!p.has_residual || includes(d.epilogue_mask, EpilogueMask::Residual)) &&
           (p.has_bias || p.has_residual || includes(d.epilogue_mask, EpilogueMask::Pure));
}

struct PacketBytes {
    std::size_t codes, scales;

    std::size_t capacity() const { return align_up<256>(codes) + align_up<256>(scales); }
};

inline PacketBytes packet_bytes(const LinearProblemDesc& p, const KernelMeta& d) {
    const std::size_t elements = static_cast<std::size_t>(p.n) * p.k;
    if (d.act_path == ActivationPath::A16 || d.fused_quantize) return {elements * 2, 0};
    if (d.act_path == ActivationPath::A4) {
        const int tile = d.scale_layout == ScaleLayout::Tiled128   ? 128
                         : d.scale_layout == ScaleLayout::Tiled256 ? 256
                                                                   : 1;
        return {elements / 2, static_cast<std::size_t>(round_up(p.n, tile)) * p.k / 16};
    }
    return {elements, p.qtype == QType::FP8_E4M3FN_ROW_BF16 ? p.n * sizeof(float) : elements / 32};
}

inline RuntimeTileSchedule schedule(const LinearProblemDesc& p, const KernelMeta& d, SplitKPlan sk,
                                    RasterPlan raster = {}) {
    if (d.fixed_split_k > 1) sk = {SplitKMode::Uniform, d.fixed_split_k};
    return make_runtime_schedule(p.m, p.n, p.k, d.bm, d.bn, d.bk, raster, sk);
}

inline std::size_t workspace_bytes(const LinearProblemDesc& p, const KernelMeta& d, SplitKPlan sk) {
    const bool prepare =
        d.act_path != ActivationPath::A16 && !d.fused_quantize && !consumes_packet(p, d);
    std::size_t size = prepare ? packet_bytes(p, d).capacity() : 0;
    if (d.internal_partial_bytes) return size + align_up<256>(d.internal_partial_bytes);
    if (sk.mode == SplitKMode::None && d.fixed_split_k == 1) return size;
    const auto s = schedule(p, d, sk);
    return size + align_up<256>(split_k_partial_bytes(s, p.m, p.n, d.bm, d.bn));
}

template <class Emit>
inline void enumerate(const ChipHardwareProfile& hw, const LinearProblemDesc& p,
                      const KernelMeta& d, Emit emit, bool all_rasters = true,
                      std::optional<SplitKMode> mode = {}) {
    if (!can_run(hw, p, d)) return;
    const int tm = div_up(p.m, d.bm), tn = div_up(p.n, d.bn);
    auto variant = [&](SplitKPlan sk) {
        const auto bytes = workspace_bytes(p, d, sk);
        if (bytes > p.workspace_limit) return;
        auto add = [&](RasterOrder r, int g = 1) { emit(Plan{sk, {r, g}, bytes}); };
        add(RasterOrder::RowFast);
        if (!all_rasters || !d.supports_dynamic_raster || tm == 1 || tn == 1) return;
        add(RasterOrder::TokenFast);
        for (int g : {2, 4, 6, 8, 12, 16}) {
            if (g <= tm) add(RasterOrder::GroupedRows, g);
            if (g <= tn) add(RasterOrder::GroupedTokens, g);
        }
    };
    if (!mode || *mode == SplitKMode::None) variant({});
    if (mode && *mode == SplitKMode::None) return;
    if (d.fixed_split_k == 1 && !d.internal_partial_bytes)
        for_each_split(tm * tn, hw.sm_count * d.real_occ, hw.sm_count, div_up(p.k, d.bk),
                       mode ? static_cast<SplitKCapability>(*mode) : d.split_k_cap, variant);
}

// A token-tile interval has constant geometry and eligibility, with nondecreasing
// packet and partial storage. Only its right endpoint can increase the envelope.
inline std::size_t capacity(const ChipHardwareProfile& hw, LinearProblemDesc p, const KernelMeta& d,
                            int first, int last) {
    std::size_t peak = 0;
    last             = std::min(last, d.max_tokens);
    for (int t = std::max(first, d.min_tokens); t <= last; t = p.n + 1) {
        p.n = std::min(round_up(t, d.bn), last);
        enumerate(hw, p, d, [&](Plan x) { peak = std::max(peak, x.workspace_bytes); }, false);
    }
    return peak;
}

struct Wave {
    int repeats, ctas, longest_k_tiles;
    double work_tiles; // sum of K tiles across CTAs in a single wave
    bool partial;
};

// Uniform CTAs are split-major. At most one wave straddles the long/short
// quotient boundary. TailWave CTAs are tile-major, with extra parts first.
template <class Emit>
inline void for_each_wave(const RuntimeTileSchedule& s, int slots, Emit emit) {
    const int kt = s.total_k_tiles;
    if (s.split_k_mode == SplitKMode::TailWave) {
        emit(Wave{s.full_tiles / slots, slots, kt, double(slots) * kt, false});
        const int parts = tail_wave_parts_for_tile(s, s.tail_tiles - 1);
        emit(Wave{1, s.split_ctas, div_up(kt, parts), double(s.tail_tiles) * kt, true});
        return;
    }
    const int q         = kt / s.uniform_splits;
    const int long_ctas = (kt % s.uniform_splits) * s.tiles_m * s.tiles_n;
    const int total     = s.grid_ctas;
    for (int i = 0; i < total;) {
        const int active  = std::min(slots, total - i);
        const int extra   = std::clamp(long_ctas - i, 0, active);
        const int repeats = std::max(1, ((i < long_ctas ? long_ctas : total) - i) / slots);
        emit(Wave{repeats, active, q + (extra > 0), double(active) * q + extra,
                  s.split_k_mode == SplitKMode::Uniform});
        i += active * repeats;
    }
}

struct Breakdown {
    double read_bytes = 0, write_bytes = 0, mma_us = 0, deq_us = 0, memory_us = 0, serial_us = 0;
    double body_us = 0, quant_us = 0, reduce_us = 0, total_us = 0;
};

inline Breakdown evaluate(const ChipHardwareProfile& hw, const LinearProblemDesc& p,
                          const KernelMeta& d, const KernelCalibV2& c, const Plan& plan,
                          const PathMeasurements& path = {}) {
    const auto s = schedule(p, d, plan.split, plan.raster);
    const int sm = hw.sm_count, slots = sm * d.real_occ;
    const auto packet = packet_bytes(p, d);
    const double x    = packet.codes + packet.scales;
    const double w    = double(p.m) * p.k * qtype_weight_bytes_per_elem(p.qtype) +
                     (p.qtype == QType::FP8_E4M3FN_ROW_BF16 ? 2. * p.m : 0.);
    const double y = (p.kind == ProjectionKind::SwiGlu ? 1. : 2.) * p.m * p.n;
    const double ep     = (p.has_bias ? 2. * p.m : 0.) + (p.has_residual ? y : 0.);
    const bool hybrid   = d.prototype == CostPrototype::Hybrid;
    const bool memory   = d.prototype == CostPrototype::Memory;
    const auto raster   = plan.raster.order;
    const int group     = plan.raster.group_size;
    const auto w_passes = hybrid || raster == RasterOrder::RowFast ? s.tiles_n
                          : raster == RasterOrder::GroupedTokens   ? div_up(s.tiles_n, group)
                                                                   : 1;
    const auto x_passes = raster == RasterOrder::TokenFast     ? s.tiles_m
                          : raster == RasterOrder::GroupedRows ? div_up(s.tiles_m, group)
                                                               : 1;
    const double reads =
        w * (w > hw.l2_bytes ? w_passes : 1) + x * (x > hw.l2_bytes ? x_passes : 1);
    const double l2            = w * s.tiles_n + x * s.tiles_m;
    const double peak          = d.act_path == ActivationPath::A4    ? hw.fp4_tflops
                                 : d.act_path == ActivationPath::A16 ? hw.bf16_tflops
                                 : p.qtype == QType::MXFP8           ? hw.mxfp8_tflops
                                                                     : hw.fp8_tflops;
    const double write_bw      = hw.hbm_write_bw_gbps > 0 ? hw.hbm_write_bw_gbps : hw.hbm_bw_gbps;
    const int tiles            = s.tiles_m * s.tiles_n;
    const double partial_bytes = split_k_partial_bytes(s, p.m, p.n, d.bm, d.bn);
    const int partial_ctas = s.split_k_mode == SplitKMode::TailWave ? s.split_ctas : s.grid_ctas;
    Breakdown b{};
    for_each_wave(s, slots, [&](Wave wave) {
        const int active      = std::min(wave.ctas, sm);
        const double fraction = wave.work_tiles / (double(tiles) * s.total_k_tiles);
        const double sat      = eval_bw_sat(hw, double(active) / sm, d.warps_per_cta >= 8);
        const double r        = reads * fraction + (wave.partial ? 0. : ep * wave.ctas / tiles);
        const double z =
            wave.partial ? partial_bytes * wave.ctas / partial_ctas : y * wave.ctas / tiles;
        const double read_us  = r / (1e3 * hw.hbm_bw_gbps * c.bw_eff * sat);
        const double write_us = z / (1e3 * write_bw);
        const double rw       = hw.mixed_bw_gbps > 0
                                    ? std::max({read_us, write_us, (r + z) / (1e3 * hw.mixed_bw_gbps)})
                                    : read_us + write_us;
        const double mem      = std::max(rw, l2 * fraction / (1e3 * hw.l2_bw_gbps));
        const int depth       = wave.longest_k_tiles * d.bk;
        const double layers   = double(wave.ctas) / active;
        const double latency  = 1. + c.occ_overlap_alpha * (layers - 1.);
        // The last CTA on the critical path can have more K tiles than
        // the mean. Even perfect latency hiding cannot exceed peak issue.
        const double work    = wave.work_tiles * d.bk * sm / active;
        const double longest = double(depth) * sm * latency;
        const double mma =
            memory ? 0. : 2. * d.bm * d.bn * std::max(work, longest / c.comp_eff) / (1e6 * peak);
        const double deq =
            memory || path.deq_telements_per_s <= 0
                ? 0.
                : d.bm * std::max(work, longest / c.deq_eff) / (1e6 * path.deq_telements_per_s);
        const double serial =
            d.prototype == CostPrototype::Compute
                ? 0.
                : depth * c.cta_cycles_per_k / (1e3 * hw.sm_clock_ghz) * (memory ? 1. : latency);
        const double critical  = std::max({mem, mma, deq, serial});
        const double reduction = hybrid && d.k_warps > 1
                                     ? std::ceil(std::log2(d.k_warps)) * d.bm * d.bn * 4. *
                                           latency / (128. * 1e3 * hw.sm_clock_ghz)
                                     : 0.;
        b.read_bytes += wave.repeats * r;
        b.write_bytes += wave.repeats * z;
        b.memory_us += wave.repeats * mem;
        b.mma_us += wave.repeats * mma;
        b.deq_us += wave.repeats * deq;
        b.serial_us += wave.repeats * serial;
        b.body_us += wave.repeats * (critical + reduction);
    });
    if (d.act_path != ActivationPath::A16 && !d.fused_quantize && !consumes_packet(p, d)) {
        b.quant_us = eval_aux_cost(hw, path.quantize, x + 2. * p.n * p.k, p.n, p.k);
    }
    if (partial_bytes) {
        const bool tail    = s.split_k_mode == SplitKMode::TailWave;
        const double ratio = tail ? double(s.tail_tiles) / tiles : 1.;
        const int ctas     = tail ? s.tail_tiles : div_up(p.m, 256) * p.n;
        b.reduce_us        = eval_aux_cost(hw, tail ? path.tail_reduce : path.uniform_reduce,
                                           partial_bytes + (y + ep) * ratio, ctas);
    }
    b.total_us = hw.launch_overhead_us + c.fixed_us + b.body_us + b.quant_us + b.reduce_us -
                 hw.pdl_overlap_frac * std::min(b.quant_us + b.reduce_us, b.body_us);
    return b;
}

} // namespace ninfer::ops::sm12x::v2
