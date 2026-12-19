#pragma once

#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"
#include "shared/sm12x/linear/core/schedule_host.h"
#include "common/linear/operands.h"
#include "common/linear/routing_types.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace ninfer::ops::sm12x {

using common::ActivationPath;
using common::ChipHardwareProfile;
using common::RasterOrder;
using common::RasterPlan;
using common::RouteDecision;
using common::SplitKCapability;
using common::SplitKMode;
using common::SplitKPlan;
using common::div_up;
using common::policy_allows_path;
using common::qtype_weight_bytes_per_elem;

enum class KernelArchetype : std::uint8_t {
    Gemv             = 0,
    Simt             = 1,
    SlicedKMma       = 2,
    CpAsyncMma       = 3,
    TmaMma           = 4,
    PersistentTmaMma = 5,
};

[[nodiscard]] inline const char* kernel_archetype_name(KernelArchetype a) noexcept {
    switch (a) {
    case KernelArchetype::Gemv: return "gemv";
    case KernelArchetype::Simt: return "simt";
    case KernelArchetype::SlicedKMma: return "sliced_k";
    case KernelArchetype::CpAsyncMma: return "cpasync_mma";
    case KernelArchetype::TmaMma: return "tma_mma";
    case KernelArchetype::PersistentTmaMma: return "persistent_tma";
    }
    return "unknown";
}

struct KernelDescriptor {
    std::uint32_t id               = 0;
    const char* name               = "";
    KernelArchetype archetype      = KernelArchetype::TmaMma;
    ActivationPath act_path        = ActivationPath::A16;
    SplitKCapability split_k_cap   = SplitKCapability::None;
    std::int32_t bm                = 64;
    std::int32_t bn                = 64;
    std::int32_t bk                = 64;
    std::int32_t k_warps           = 1;
    std::int32_t min_blocks_per_sm = 1;
    std::int32_t smem_bytes        = 0;
    std::int32_t align_m           = 1;
    std::int32_t align_k           = 1;
    std::int32_t min_k             = 0;
    std::int32_t max_k             = std::numeric_limits<std::int32_t>::max();
    std::int32_t min_tokens        = 1;
    std::int32_t max_tokens        = std::numeric_limits<std::int32_t>::max();
    double bw_efficiency           = 0.80;
    double mma_efficiency          = 0.70;
    double fixed_us                = 1.0;
    double occ_overlap_alpha       = 0.55;
    bool internal_tail_split_k     = false;
    std::int32_t fixed_split_k     = 1;
    std::int32_t warps_per_cta     = 4;
    double cta_lat_ns_per_k        = 0.0;
    bool fused_quantize            = false;
    bool single_k_step             = false;
    bool supports_raster           = true;
};

} // namespace ninfer::ops::sm12x

namespace ninfer::ops::sm12x::cost {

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

struct Traffic {
    double w, x, y, row_bytes, token_bytes, weight_size, activation_size;
};

inline Traffic traffic(const LinearProblemDesc& p, const KernelMeta& d) {
    const auto packet = packet_bytes(p, d);
    const double ax = double(packet.codes + packet.scales) / (double(p.n) * p.k);
    const double bw = qtype_weight_bytes_per_elem(p.qtype) +
                      (p.qtype == QType::FP8_E4M3FN_ROW_BF16 ? 2. / p.k : 0.);
    return {double(p.m) * p.k * bw, double(packet.codes + packet.scales),
            (p.kind == ProjectionKind::SwiGlu ? 1. : 2.) * p.m * p.n,
            double(d.bm) * p.k * bw, double(d.bn) * p.k * ax, bw, ax};
}

struct ReadPasses {
    double weights = 1., activations = 1.;
};

// CTAs concurrently reading the same K stripe can reuse a tile even when
// the full operand is larger than L2. Estimate the footprint of one wave.
inline ReadPasses read_passes(const ChipHardwareProfile& hw, const KernelMeta& d,
                              const Traffic& a, RasterPlan raster, double tm, double tn) {
    const double slots = hw.sm_count * d.real_occ, l2 = hw.l2_bytes;
    if (tm * tn <= slots) return {};
    const auto spill = [l2](double bytes, double onset, double width) {
        return std::clamp((bytes - onset * l2) / (width * l2), 0., 1.);
    };
    const auto order = d.fixed_group_rows ? RasterOrder::GroupedRows
                       : d.supports_dynamic_raster ? raster.order : d.fixed_raster;
    if (d.fixed_group_rows) raster.group_size = d.fixed_group_rows;
    if (order == RasterOrder::RowFast) {
        const double rows = std::min(tm, slots);
        const double cols = std::min(tn, std::max(1., slots / tm));
        const double wave = rows * a.row_bytes + cols * a.token_bytes;
        return {1. + (tn - 1.) * (.02 + .96 * spill(a.w + cols * (a.token_bytes + a.y / tn), .75, .35)),
                1. + (std::max(1., tm / rows) - 1.) * (.05 + .80 * spill(wave, .70, .45))};
    }
    const bool transpose = order == RasterOrder::GroupedTokens;
    const double outer = transpose ? tn : tm;
    const double inner = transpose ? tm : tn;
    const double group = order == RasterOrder::TokenFast ? std::max(1., slots / inner)
                                                          : raster.group_size;
    const double concurrent = std::min(inner, std::max(1., slots / group));
    const double groups = std::max(1., slots / (group * inner));
    const double wave = std::min(outer, group * groups) * (transpose ? a.token_bytes : a.row_bytes)
                      + std::min(inner, concurrent * groups) * (transpose ? a.row_bytes : a.token_bytes);
    const double evict = transpose ? spill(wave, .70, .45) : spill(wave, .80, .50);
    const double passes = std::max(1., inner / concurrent);
    const double kept = 1. + (passes - 1.) * (.05 + .80 * evict) +
                        (inner > 1. && passes <= 1.01 ? .12 * evict : 0.);
    const double outer_waves = std::max(1., outer / (group * groups));
    const double kept_wave = std::min(outer, group * groups) *
                             (transpose ? a.token_bytes : a.row_bytes);
    // Output stores compete with the two input stripes for the same L2 space.
    const double rows = std::min(outer, group * groups);
    const double reuse_dist = (transpose ? a.w : a.x) + kept_wave + a.y * rows / outer;
    const double streamed = 1. + (outer_waves - 1.) *
                                      (.008 + .95 * spill(reuse_dist, .75, .35));
    return transpose ? ReadPasses{streamed, kept} : ReadPasses{kept, streamed};
}

// The production ranker evaluates one ordering per tile. The diagnostic
// enumerator retains every legal ordering for measurement of the full oracle.
inline RasterPlan choose_raster(const ChipHardwareProfile& hw, const LinearProblemDesc& p,
                                const KernelMeta& d) {
    using enum RasterOrder;
    const int tm = div_up(p.m, d.bm), tn = div_up(p.n, d.bn);
    if (!d.supports_dynamic_raster || tm <= 1 || tn <= 1 || d.prototype == CostPrototype::Memory)
        return {RowFast, 1};
    const auto a = traffic(p, d);
    const double l2 = .75 * hw.l2_bytes;
    if (a.y >= 1.5 * (a.w + a.x) && a.w <= .35 * hw.l2_bytes) return {RowFast, 1};
    if (a.w + a.x + a.y <= l2) {
        for (int g : {4, 2})
            if (g <= tm) return {GroupedRows, g};
        return {TokenFast, 1};
    }
    // Single-wave traversals have the same minimum DRAM traffic. Keep
    // the larger operand on the inner reuse path when L2 is oversubscribed.
    if (tm * tn <= hw.sm_count * d.real_occ && std::min(a.x, a.w) > l2) {
        const bool tokens = a.x > a.w;
        const int panels = tokens ? tn : tm;
        const int across = tokens ? tm : tn;
        const int fanout = std::max(2, hw.sm_count / across);
        for (int g : {16, 12, 8, 6, 4, 2})
            if (g <= panels && g <= fanout)
                return {tokens ? GroupedTokens : GroupedRows, g};
    }
    // Prefer the simpler traversal on ties. Only the winner is priced for
    // each legal split, while diagnostic sweeps can still force every order.
    RasterPlan best{RowFast, 1};
    double minimum = std::numeric_limits<double>::infinity();
    auto consider = [&](RasterPlan raster) {
        const auto rp = read_passes(hw, d, a, raster, tm, tn);
        const double bytes = a.w * rp.weights + a.x * rp.activations;
        if (bytes < minimum) {
            minimum = bytes;
            best = raster;
        }
    };
    consider(best);
    consider({TokenFast, 1});
    for (int g : {2, 4, 6, 8, 12, 16}) {
        if (g <= tm) consider({GroupedRows, g});
        if (g <= tn) consider({GroupedTokens, g});
    }
    return best;
}

template <class Emit>
inline void enumerate(const ChipHardwareProfile& hw, const LinearProblemDesc& p,
                      const KernelMeta& d, Emit emit, bool all_rasters = true,
                      std::optional<SplitKMode> mode = {}) {
    if (!can_run(hw, p, d)) return;
    const int tm = div_up(p.m, d.bm), tn = div_up(p.n, d.bn);
    const auto raster = all_rasters ? RasterPlan{} : choose_raster(hw, p, d);
    auto variant = [&](SplitKPlan sk) {
        const auto bytes = workspace_bytes(p, d, sk);
        if (bytes > p.workspace_limit) return;
        if (!all_rasters) { emit(Plan{sk, raster, bytes}); return; }
        auto add = [&](RasterOrder r, int g = 1) { emit(Plan{sk, {r, g}, bytes}); };
        add(RasterOrder::RowFast);
        if (!d.supports_dynamic_raster || tm == 1 || tn == 1) return;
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

inline double wave_saturation(const ChipHardwareProfile& hw, int ctas, int slots) {
    if (ctas == slots) return 1.;
    const int sm = hw.sm_count, tail = ctas % sm;
    const double share = double(tail) / sm;
    const double equivalent = ctas - tail +
        (tail ? tail / std::max(share, eval_bw_sat(hw, share)) : 0.);
    return std::max(.05, ctas / std::max(1., equivalent));
}

inline double smooth_roof(double memory, double mma, double deq, double serial, double dispatch) {
    auto fourth = [](double x) { const double y = x * x; return y * y; };
    return std::sqrt(std::sqrt(fourth(memory) + fourth(mma) + fourth(deq) +
                               fourth(serial) + fourth(dispatch)));
}

inline Breakdown evaluate(const ChipHardwareProfile& hw, const LinearProblemDesc& p,
                          const KernelMeta& d, const KernelCalib& c, const Plan& plan,
                          const PathMeasurements& path = {}) {
    const auto s = schedule(p, d, plan.split, plan.raster);
    const int sm = hw.sm_count, slots = sm * d.real_occ;
    const int tiles = s.tiles_m * s.tiles_n, kt = s.total_k_tiles;
    const double pm = double(s.tiles_m) * d.bm;
    const double pn = double(s.tiles_n) * d.bn;
    const double pk = double(kt) * d.bk;
    const auto a = traffic(p, d);
    const auto passes = read_passes(hw, d, a, plan.raster, s.tiles_m, s.tiles_n);
    const double ep = (p.has_bias ? 2. * p.m : 0.) + (p.has_residual ? a.y : 0.);
    const bool quant = d.act_path != ActivationPath::A16 && !d.fused_quantize &&
                       !consumes_packet(p, d);
    const double warm = quant ? std::min(a.x, .70 * hw.l2_bytes) : 0.;
    Breakdown b{};
    b.read_bytes = a.w * passes.weights + std::max(0., a.x * passes.activations - warm) + ep;
    b.write_bytes = a.y;
    const double wbw = hw.hbm_write_bw_gbps > 0 ? hw.hbm_write_bw_gbps : hw.hbm_bw_gbps;
    const double resident_bw = .65 * hw.l2_bw_gbps;
    const double write_dram = std::clamp((a.w + a.x + a.y - .65 * hw.l2_bytes) /
                                             (.35 * hw.l2_bytes), 0., 1.);
    const double eff_wbw = wbw * write_dram + resident_bw * (1. - write_dram);
    const double hbm = b.read_bytes + b.write_bytes * hw.hbm_bw_gbps / std::max(1., eff_wbw);
    const double peak = d.act_path == ActivationPath::A4 ? hw.fp4_tflops
                      : d.act_path == ActivationPath::A16 ? hw.bf16_tflops
                      : p.qtype == QType::MXFP8 ? hw.mxfp8_tflops : hw.fp8_tflops;
    const bool memory = d.prototype == CostPrototype::Memory;
    const bool hybrid = d.prototype == CostPrototype::Hybrid;
    const bool plain = s.split_k_mode == SplitKMode::None;
    const bool tail = s.split_k_mode == SplitKMode::TailWave;
    const double short_k = d.prototype >= CostPrototype::Compute && kt == 1 && plain ? 1.20
                         : hybrid && p.k <= 512 ? 1. + .25 * (512. / std::max(64, p.k)) : 1.;
    double oob = 1.;
    if (d.prototype >= CostPrototype::TmaCompute) {
        if (p.n < d.bn) {
            const double fraction = double(d.bn - p.n) / d.bn;
            const double severe = std::max(0., fraction - .50) / .50;
            oob *= 1. + .18 * (a.activation_size / 2.) * fraction + .55 * severe * severe;
        }
        if (pm > p.m) oob *= 1. + .12 * (pm - p.m) / pm;
    } else if (d.prototype == CostPrototype::Compute && pm > p.m) {
        oob *= 1.35 + .30 * (pm - p.m) / pm;
    } else if (hybrid && d.act_path == ActivationPath::A16 && a.weight_size < 2. && s.tiles_n > 1) {
        oob *= 1. + std::min(.28, .07 * (s.tiles_n - 1));
    }

    const double partials = split_k_partial_bytes(s, p.m, p.n, d.bm, d.bn);
    auto reduce = tail ? path.tail_reduce : path.uniform_reduce;
    double extra = 0.;
    if (partials > 0) {
        const double l2 = hw.l2_bytes;
        const double used = partials + std::min(a.w + a.x, .85 * l2);
        const double miss = std::clamp((used - .72 * l2) / (.35 * l2), 0., 1.);
        const double bw = resident_bw * (1. - miss) + wbw * miss;
        extra = partials / (1e3 * bw);
        // The measured resident probe may itself overflow the chip's L2.
        if (reduce.eff_bw_gbps > 0 && reduce.resident_eff_bw_gbps <= 1.05 * reduce.eff_bw_gbps)
            reduce.resident_eff_bw_gbps = resident_bw;
        const double ratio = tail ? double(s.tail_tiles) / tiles : 1.;
        b.reduce_us = eval_aux_l2_blended(hw, reduce, partials + (a.y + ep) * ratio);
    }
    const double lat0 = 1. + c.occ_overlap_alpha * (d.real_occ - 1);
    for_each_wave(s, slots, [&](Wave wave) {
        const double frac = wave.work_tiles / (double(tiles) * kt);
        const double depth = double(wave.longest_k_tiles) * d.bk;
        const int layers = div_up(wave.ctas, sm);
        const double lat = 1. + c.occ_overlap_alpha * (layers - 1);
        double pipe = 1.;
        if (s.split_k_mode == SplitKMode::Uniform && s.uniform_splits > 1) {
            pipe = (1. + .008 * (s.uniform_splits - 1)) *
                   (1. + .50 / std::max(1., double(kt) / s.uniform_splits));
        } else if (tail && wave.partial) {
            pipe = (1. + 1. / wave.longest_k_tiles) * 1.06;
        }
        const double memory_sk = short_k * (1. + .35 * (pipe - 1.));
        const double compute_sk = short_k * pipe;
        const double sat = wave_saturation(hw, wave.ctas, slots);
        const double mem = hbm * frac / (1e3 * hw.hbm_bw_gbps * sat * c.bw_eff) * memory_sk +
                           extra * frac;
        const bool full = wave.ctas == slots;
        const double items = full ? pm * pn * pk * frac
                                  : double(d.bm) * d.bn * depth * sm *
                                        (d.real_occ * lat / std::max(1e-9, lat0));
        const double mma = memory ? 0. : 2. * items / (1e6 * peak * c.comp_eff) * compute_sk * oob;
        const double deq = path.deq_telements_per_s <= 0 ? 0. :
            (items / d.bn) / (1e6 * path.deq_telements_per_s * c.deq_eff) * compute_sk;
        const double serial = depth * c.cta_cycles_per_k / (1e3 * hw.sm_clock_ghz) * lat * oob;
        const double dispatch = memory ? double(wave.ctas) / sm * .075 : 0.;
        const double us = smooth_roof(mem, mma, deq, serial, dispatch);
        b.memory_us += wave.repeats * mem;
        b.mma_us += wave.repeats * mma;
        b.deq_us += wave.repeats * deq;
        b.serial_us += wave.repeats * serial;
        b.body_us += wave.repeats * us;
    });
    if (quant) b.quant_us = eval_aux_l2_blended(hw, path.quantize, a.x + 2. * p.n * p.k, p.k);
    auto overlap = [&](double us, const AuxKernelCostModel& aux) {
        return us > 0 ? hw.pdl_overlap_frac *
                             std::min({us, aux.fixed_us + hw.launch_overhead_us, b.body_us}) : 0.;
    };
    const double q_ov = overlap(b.quant_us, path.quantize);
    const double r_ov = overlap(b.reduce_us, reduce);
    const double pdl_save = std::min(q_ov + r_ov, hw.pdl_overlap_frac * b.body_us);
    b.total_us = hw.launch_overhead_us + c.fixed_us + b.body_us + b.quant_us + b.reduce_us - pdl_save;
    return b;
}

} // namespace ninfer::ops::sm12x::cost
