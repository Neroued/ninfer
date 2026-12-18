#pragma once

#include "common/linear/routing_types.h"
#include "common/numeric/math.h"

#if defined(__CUDACC__)
#define NINFER_SCHEDULE_HD __host__ __device__ __forceinline__
#else
#define NINFER_SCHEDULE_HD inline
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x {

using common::SplitKMode;
using common::SplitKPlan;
using common::SplitKCapability;

[[nodiscard]] inline SplitKPlan compute_tail_wave_plan(std::int32_t base_tiles,
                                                       std::int32_t wave_slots,
                                                       std::int32_t k_tiles,
                                                       std::int32_t max_parts = 24,
                                                       std::int32_t max_split_ctas = 0,
                                                       bool measured_tail = false) noexcept {
    SplitKPlan plan{};
    if (wave_slots <= 1 || base_tiles <= wave_slots || k_tiles < 4 ||
        (!measured_tail && (base_tiles > 3 * wave_slots || k_tiles < 12))) {
        return plan;
    }
    const std::int32_t tail = base_tiles % wave_slots;
    if (tail == 0 || tail > wave_slots / 2) { return plan; }
    const std::int32_t k_cap       = k_tiles >= 4 ? (k_tiles / 2) : k_tiles;
    const std::int32_t avail_parts = std::min<std::int32_t>(max_parts, k_cap);
    if (avail_parts < 2) { return plan; }
    const std::int32_t cta_cap =
        (max_split_ctas > 0) ? std::min(wave_slots, max_split_ctas) : wave_slots;
    const std::int32_t split_ctas = std::min<std::int32_t>(cta_cap, tail * avail_parts);
    if (split_ctas <= tail) { return plan; }
    plan.mode       = SplitKMode::TailWave;
    plan.full_tiles = base_tiles - tail;
    plan.tail_tiles = tail;
    plan.split_ctas = split_ctas;
    return plan;
}

inline constexpr std::int32_t kUniformSplitKParts[] = {2, 3, 4, 5, 6, 8, 12, 16};

// The four-wave bound is shared by routing, allocation and exhaustive timing.
template<class Emit>
inline void for_each_split(int tiles, int slots, int sm_count, int kt,
                           SplitKCapability cap, Emit emit, int tail_cap = 0,
                           bool measured_tail = false) {
    const bool uniform = tiles < slots || (tiles < 2 * sm_count && tiles % sm_count != 0);
    if (uniform && (cap == SplitKCapability::Uniform || cap == SplitKCapability::Both)) {
        for (auto parts : kUniformSplitKParts) {
            if ((kt >= 2 * parts || (tiles <= sm_count / 2 && kt >= parts)) &&
                tiles <= 4 * slots / parts) {
                emit(SplitKPlan{SplitKMode::Uniform, parts});
            }
        }
    }
    if (cap == SplitKCapability::TailWave || cap == SplitKCapability::Both) {
        const auto tail = compute_tail_wave_plan(tiles, slots, kt, 8,
                                                 tail_cap ? tail_cap : sm_count, measured_tail);
        if (tail.mode == SplitKMode::TailWave) emit(tail);
    }
}

struct RuntimeTileSchedule {
    std::int32_t tiles_m = 0;
    std::int32_t tiles_n = 0;
    common::FastDivisorU31 tiles_m_div{};
    common::FastDivisorU31 tiles_n_div{};
    common::FastDivisorU31 group_span_div{};
    common::FastDivisorU31 uniform_splits_div{};
    common::RasterOrder raster_order = common::RasterOrder::TokenFast;
    std::int32_t group_size          = 1;
    std::int32_t k_phase_stride      = 0;

    common::SplitKMode split_k_mode = common::SplitKMode::None;
    std::int32_t total_k_tiles      = 0;
    std::int32_t uniform_splits     = 1;
    std::int32_t full_tiles         = 0; // TailWave
    std::int32_t tail_tiles         = 0; // TailWave
    std::int32_t split_ctas         = 0; // TailWave
    std::int32_t grid_ctas          = 0;
};

struct TileWork {
    std::int32_t tile_m       = 0;
    std::int32_t tile_n       = 0;
    std::int32_t k_tile_begin = 0;
    std::int32_t k_tile_end   = 0;
    std::int32_t partial_slot = -1; // >= 0 when writing FP32 partial instead of final output
    bool is_split_partial     = false;
    bool valid                = false;
};

[[nodiscard]] inline RuntimeTileSchedule
make_runtime_schedule(std::int32_t m, std::int32_t n, std::int32_t k, std::int32_t bm,
                      std::int32_t bn, std::int32_t bk, common::RasterPlan raster,
                      common::SplitKPlan split_k, std::int32_t k_phase_stride = 0) {
    RuntimeTileSchedule s{};
    s.tiles_m       = common::div_up(m, bm);
    s.tiles_n       = common::div_up(n, bn);
    s.total_k_tiles = std::max<std::int32_t>(1, common::div_up(k, bk));
    s.tiles_m_div   = common::FastDivisorU31::make(static_cast<std::uint32_t>(s.tiles_m));
    s.tiles_n_div   = common::FastDivisorU31::make(static_cast<std::uint32_t>(s.tiles_n));
    s.raster_order  = raster.order;
    s.group_size    = std::max<std::int32_t>(1, raster.group_size);
    if (s.raster_order == common::RasterOrder::GroupedRows) {
        const std::uint32_t span = static_cast<std::uint32_t>(s.group_size) *
                                   static_cast<std::uint32_t>(s.tiles_n);
        s.group_span_div = common::FastDivisorU31::make(span);
    } else if (s.raster_order == common::RasterOrder::GroupedTokens) {
        const std::uint32_t span = static_cast<std::uint32_t>(s.group_size) *
                                   static_cast<std::uint32_t>(s.tiles_m);
        s.group_span_div = common::FastDivisorU31::make(span);
    }
    s.k_phase_stride = k_phase_stride;

    const std::int32_t base_tiles = s.tiles_m * s.tiles_n;
    s.split_k_mode                = split_k.mode;
    if (split_k.mode == common::SplitKMode::Uniform && split_k.splits > 1 &&
        s.total_k_tiles >= split_k.splits) {
        s.uniform_splits     = split_k.splits;
        s.uniform_splits_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(base_tiles));
        s.grid_ctas          = base_tiles * s.uniform_splits;
    } else if (split_k.mode == common::SplitKMode::TailWave && split_k.tail_tiles > 0 &&
               split_k.split_ctas > split_k.tail_tiles &&
               split_k.full_tiles + split_k.tail_tiles == base_tiles &&
               s.total_k_tiles >= 2) {
        s.full_tiles = split_k.full_tiles;
        s.tail_tiles = split_k.tail_tiles;
        s.split_ctas = split_k.split_ctas;
        s.grid_ctas  = s.full_tiles + s.split_ctas;
    } else {
        s.split_k_mode   = common::SplitKMode::None;
        s.uniform_splits = 1;
        s.grid_ctas      = base_tiles;
    }
    return s;
}

NINFER_SCHEDULE_HD void decode_raster_coords(const RuntimeTileSchedule& s,
                                                              std::int32_t linear_tile,
                                                              std::int32_t& tile_m,
                                                              std::int32_t& tile_n) noexcept {
    if (s.raster_order == common::RasterOrder::TokenFast) {
        const std::uint32_t q = s.tiles_n_div.divide(static_cast<std::uint32_t>(linear_tile));
        tile_m                = static_cast<std::int32_t>(q);
        tile_n                = linear_tile - tile_m * s.tiles_n;
    } else if (s.raster_order == common::RasterOrder::RowFast) {
        const std::uint32_t q = s.tiles_m_div.divide(static_cast<std::uint32_t>(linear_tile));
        tile_n                = static_cast<std::int32_t>(q);
        tile_m                = linear_tile - tile_n * s.tiles_m;
    } else if (s.raster_order == common::RasterOrder::GroupedRows) {
        const std::int32_t group_span = s.group_size * s.tiles_n;
        const std::int32_t group =
            static_cast<std::int32_t>(s.group_span_div.divide(static_cast<std::uint32_t>(linear_tile)));
        const std::int32_t first_m  = group * s.group_size;
        const std::int32_t active_m = s.tiles_m - first_m < s.group_size ? (s.tiles_m - first_m)
                                                                          : s.group_size;
        const std::int32_t within   = linear_tile - group * group_span;
        tile_n                      = within / active_m;
        tile_m                      = first_m + (within - tile_n * active_m);
    } else { // GroupedTokens
        const std::int32_t group_span = s.group_size * s.tiles_m;
        const std::int32_t group =
            static_cast<std::int32_t>(s.group_span_div.divide(static_cast<std::uint32_t>(linear_tile)));
        const std::int32_t first_n  = group * s.group_size;
        const std::int32_t active_n = s.tiles_n - first_n < s.group_size ? (s.tiles_n - first_n)
                                                                          : s.group_size;
        const std::int32_t within   = linear_tile - group * group_span;
        tile_m                      = within / active_n;
        tile_n                      = first_n + (within - tile_m * active_n);
    }
}

// TailWave split-K mapping helper (also used by tail_wave_reduce kernel).
NINFER_SCHEDULE_HD std::int32_t
tail_wave_parts_for_tile(const RuntimeTileSchedule& s, std::int32_t tail_idx) noexcept {
    const std::int32_t base  = s.split_ctas / s.tail_tiles;
    const std::int32_t extra = s.split_ctas - base * s.tail_tiles;
    return base + (tail_idx < extra ? 1 : 0);
}

NINFER_SCHEDULE_HD std::int32_t
tail_wave_first_slot_for_tile(const RuntimeTileSchedule& s, std::int32_t tail_idx) noexcept {
    const std::int32_t base  = s.split_ctas / s.tail_tiles;
    const std::int32_t extra = s.split_ctas - base * s.tail_tiles;
    return tail_idx * base + (tail_idx < extra ? tail_idx : extra);
}

NINFER_SCHEDULE_HD TileWork decode_tile_work(const RuntimeTileSchedule& s,
                                                              std::int32_t cta_id) noexcept {
    TileWork w{};
    if (cta_id < 0 || cta_id >= s.grid_ctas) { return w; }
    w.valid = true;

    if (s.split_k_mode == common::SplitKMode::None) {
        decode_raster_coords(s, cta_id, w.tile_m, w.tile_n);
        w.k_tile_begin     = 0;
        w.k_tile_end       = s.total_k_tiles;
        w.is_split_partial = false;
        w.partial_slot     = -1;
        return w;
    }

    if (s.split_k_mode == common::SplitKMode::Uniform) {
        const std::int32_t base_tiles = s.tiles_m * s.tiles_n;
        const std::int32_t split_idx =
            static_cast<std::int32_t>(s.uniform_splits_div.divide(static_cast<std::uint32_t>(cta_id)));
        const std::int32_t linear_tile = cta_id - split_idx * base_tiles;
        decode_raster_coords(s, linear_tile, w.tile_m, w.tile_n);
        const std::int32_t per   = s.total_k_tiles / s.uniform_splits;
        const std::int32_t rem   = s.total_k_tiles - per * s.uniform_splits;
        w.k_tile_begin           = split_idx * per + (split_idx < rem ? split_idx : rem);
        w.k_tile_end             = w.k_tile_begin + per + (split_idx < rem ? 1 : 0);
        w.is_split_partial       = true;
        w.partial_slot           = split_idx; // slot is split_idx into [splits, n, m]
        return w;
    }

    // TailWave Split-K
    if (cta_id < s.full_tiles) {
        decode_raster_coords(s, cta_id, w.tile_m, w.tile_n);
        w.k_tile_begin     = 0;
        w.k_tile_end       = s.total_k_tiles;
        w.is_split_partial = false;
        w.partial_slot     = -1;
        return w;
    }

    const std::int32_t slot  = cta_id - s.full_tiles;
    const std::int32_t base  = s.split_ctas / s.tail_tiles;
    const std::int32_t extra = s.split_ctas - base * s.tail_tiles;
    const std::int32_t pivot = extra * (base + 1);
    std::int32_t tail_idx    = 0;
    std::int32_t part_idx    = 0;
    std::int32_t parts       = base;
    if (slot < pivot) {
        tail_idx = slot / (base + 1);
        part_idx = slot - tail_idx * (base + 1);
        parts    = base + 1;
    } else {
        const std::int32_t off = slot - pivot;
        tail_idx               = extra + off / base;
        part_idx               = off - (tail_idx - extra) * base;
        parts                  = base;
    }
    decode_raster_coords(s, s.full_tiles + tail_idx, w.tile_m, w.tile_n);
    const std::int32_t per = s.total_k_tiles / parts;
    const std::int32_t rem = s.total_k_tiles - per * parts;
    w.k_tile_begin         = part_idx * per + (part_idx < rem ? part_idx : rem);
    w.k_tile_end           = w.k_tile_begin + per + (part_idx < rem ? 1 : 0);
    w.is_split_partial     = true;
    w.partial_slot         = slot; // compact slot into [split_ctas, bn, bm]
    return w;
}

[[nodiscard]] inline std::size_t split_k_partial_bytes(const RuntimeTileSchedule& s,
                                                       std::int32_t m, std::int32_t n,
                                                       std::int32_t bm, std::int32_t bn) noexcept {
    if (s.split_k_mode == common::SplitKMode::Uniform) {
        return static_cast<std::size_t>(s.uniform_splits) * static_cast<std::size_t>(m) *
               static_cast<std::size_t>(n) * sizeof(float);
    }
    if (s.split_k_mode == common::SplitKMode::TailWave) {
        return static_cast<std::size_t>(s.split_ctas) * static_cast<std::size_t>(bm) *
               static_cast<std::size_t>(bn) * sizeof(float);
    }
    return 0;
}

} // namespace ninfer::ops::sm12x

#undef NINFER_SCHEDULE_HD
