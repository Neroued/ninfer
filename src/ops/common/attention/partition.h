#pragma once

#include "common/numeric/math.h"

#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_ATTN_HD __host__ __device__ __forceinline__
#else
#    define NINFER_ATTN_HD inline
#endif

namespace ninfer::ops::common {

// Pure C++20 Persistent Split-KV Pool math shared identically by CPU planning/tests and GPU
// stateless warp-level split kernels (zero CUDA header dependency, zero ContextBucket).
//
// L1 Graph-Invariant Persistent Contract:
//   - For fixed static capture dimensions (B, W, Hkv, query_tiles, sm_count), `pool_splits` is a
//     launch-time constant completely independent of live sequence length L (1 .. 1M+).
//   - All B sequences share the wave capacity and any extra slots for stragglers.
//       * Uniform batches receive exact equal per-sequence split count `floor(pool_splits / B)`
//         (capped by live visible tiles and `max_splits_per_seq`), eliminating uneven 5-vs-6 load
//         imbalance and redundant merge depth.
//       * Skewed / ragged batches redistribute unused slots proportionally to live KV tiles using
//         64-bit arithmetic (zero overflow up to L = 4M+).
struct PersistentSplitConfig {
    std::int32_t pool_splits         = 1;  // Fixed gridDim.x per (kv_head, query_tile)
    std::int32_t max_splits_per_seq  = 1;  // Hard per-sequence split cap
    std::int32_t min_tiles_per_split = 2;  // Minimum KV tiles per split before splitting further
    std::int32_t key_tile            = 32; // KV tokens per tile
    bool uses_partials               = false;
};

struct SequenceSplitSlice {
    std::int32_t batch        = -1;
    std::int32_t local_split  = 0;
    std::int32_t num_splits   = 0;
    std::int32_t partial_base = 0;
    std::int32_t tile_begin   = 0;
    std::int32_t tile_end     = 0;
};

inline constexpr int kWarpPoolRows = 128;

struct StatelessRowSplit {
    int offset, count, tiles;
};

struct StatelessWorkerSlice {
    int batch, local_split, num_splits, partial_base, tiles;
};

// One vector transaction per worker. Its local index is implicit in its slot.
struct alignas(16) SplitPlanWorker {
    int batch, partial_base, num_splits, tiles;
};

// Followed by rows[round_up(batch, 4)] and workers[pool_splits].
struct alignas(16) SplitPoolHeader {
    unsigned any_split : 1;
    unsigned any_padding : 1;

    NINFER_ATTN_HD StatelessRowSplit* rows() {
        return reinterpret_cast<StatelessRowSplit*>(this + 1);
    }

    NINFER_ATTN_HD SplitPlanWorker* workers(int batch) {
        return reinterpret_cast<SplitPlanWorker*>(rows() + align_up<4>(batch));
    }

    NINFER_ATTN_HD StatelessWorkerSlice worker(int batch, int slot) {
        const auto r = workers(batch)[slot];
        return {r.batch, slot - r.partial_base, r.num_splits, r.partial_base, r.tiles};
    }
};

// Length-independent launch shape for batched and short ragged attention.
NINFER_ATTN_HD PersistentSplitConfig compute_persistent_split_config(
    std::int32_t batch_size, std::int32_t kv_heads, std::int32_t query_tiles_per_head,
    std::int32_t sm_count, std::int32_t target_waves, std::int32_t max_splits_per_seq,
    std::int32_t min_tiles_per_split, std::int32_t key_tile, std::int32_t width = 1) noexcept {
    const std::int32_t head_tiles = kv_heads * query_tiles_per_head;
    const std::int32_t target_ctas =
        (sm_count > 0 && target_waves > 0) ? (sm_count * target_waves) : 1;
    const std::int32_t raw_pool =
        head_tiles > 0 ? (target_ctas / head_tiles) : batch_size;
    const std::int32_t clamped_max = max_splits_per_seq < 1 ? 1 : max_splits_per_seq;
    const std::int32_t min_pool    = batch_size < 1 ? 1 : batch_size;
    const std::int32_t max_pool    = min_pool * clamped_max;
    std::int32_t pool              = raw_pool < min_pool ? min_pool : raw_pool;
    if (pool > max_pool) { pool = max_pool; }
    // Reserve additional slots only for narrow requests. An unsplit sequence writes directly.
    if (width <= 16 && batch_size > 1 && batch_size >= raw_pool && clamped_max > 1) {
        const int extra = raw_pool < 1 ? 1 : (raw_pool < clamped_max ? raw_pool : clamped_max);
        pool            = batch_size + extra;
    }
    const bool uses_partials = (pool > min_pool) && (clamped_max > 1);
    return PersistentSplitConfig{
        .pool_splits         = pool,
        .max_splits_per_seq  = clamped_max,
        .min_tiles_per_split = min_tiles_per_split < 1 ? 1 : min_tiles_per_split,
        .key_tile            = key_tile < 1 ? 32 : key_tile,
        .uses_partials       = uses_partials,
    };
}

// Makespan-optimal split count for TiledMma: minimizes ceil(q_ctas * splits / sms) / splits,
// tie-breaking on fewer splits to avoid unnecessary partial-merge traffic.
NINFER_ATTN_HD std::int32_t select_tiled_makespan_splits(std::int32_t q_ctas, std::int32_t sm_count,
                                                         std::int32_t max_splits) noexcept {
    if (q_ctas <= 0 || sm_count <= 0 || max_splits <= 1) { return 1; }
    std::int32_t best_splits = 1;
    std::int64_t best_waves  = div_up<std::int64_t>(q_ctas, sm_count);
    for (std::int32_t s = 2; s <= max_splits; ++s) {
        const std::int64_t waves = div_up<std::int64_t>(static_cast<std::int64_t>(q_ctas) * s, sm_count);
        if (waves * best_splits < best_waves * s) {
            best_splits = s;
            best_waves  = waves;
        }
    }
    return best_splits;
}

// Underfilled batches divide spare slots by live work. When the base rows
// already fill the machine, allocate by excess over the shortest live row.
// The sum of floor-rounded shares cannot exceed the spare budget.
NINFER_ATTN_HD int large_pool_count(const PersistentSplitConfig& cfg, int tiles, int active,
                                    int shortest, std::uint64_t total) noexcept {
    if (tiles == 0) { return 0; }
    const int spare       = cfg.pool_splits - active;
    const int floor_tiles = spare < active ? shortest : 0;
    const auto weight     = total - static_cast<std::uint64_t>(floor_tiles) * active;
    if (tiles == floor_tiles) { return 1; }
    const auto work = static_cast<std::uint64_t>(tiles - floor_tiles) * spare;
    const int share = 1 + static_cast<int>(work / weight);
    const int cap   = tiles / cfg.min_tiles_per_split;
    const int limit = cap < 1 ? 1 : (cap < cfg.max_splits_per_seq ? cap : cfg.max_splits_per_seq);
    return share < limit ? share : limit;
}

// Host/device deterministic pool assignment across `batch_size` sequences.
NINFER_ATTN_HD void assign_persistent_pool_splits(const PersistentSplitConfig& cfg,
                                                  const std::int32_t* seq_tiles,
                                                  std::int32_t batch_size,
                                                  std::int32_t* out_splits,
                                                  std::int32_t* out_offsets) noexcept {
    if (batch_size <= 0) { return; }

    if (batch_size > kWarpPoolRows) {
        std::uint64_t total = 0;
        int active = 0, shortest = 0;
        for (int b = 0; b < batch_size; ++b) {
            const int t = seq_tiles[b];
            if (t <= 0) { continue; }
            if (!active || t < shortest) { shortest = t; }
            ++active;
            total += t;
        }
        int offset = 0;
        for (int b = 0; b < batch_size; ++b) {
            out_offsets[b] = offset;
            out_splits[b]  = large_pool_count(cfg, seq_tiles[b], active, shortest, total);
            offset += out_splits[b];
        }
        return;
    }

    // Check uniform fast path: all sequences have equal tile count -> exact equal share
    // `floor(pool_splits / batch_size)` avoids uneven 5-vs-6 imbalance and extra merge work.
    bool all_equal = true;
    const std::int32_t first_t = seq_tiles[0];
    for (std::int32_t b = 1; b < batch_size; ++b) {
        if (seq_tiles[b] != first_t) {
            all_equal = false;
            break;
        }
    }
    if (all_equal) {
        std::int32_t s = 0;
        if (first_t > 0) {
            const std::int32_t by_tiles = first_t / cfg.min_tiles_per_split;
            std::int32_t cap = by_tiles < 1 ? 1 : by_tiles;
            if (cap > cfg.max_splits_per_seq) { cap = cfg.max_splits_per_seq; }
            const std::int32_t equal_share = cfg.pool_splits / batch_size;
            s = cap < equal_share ? cap : equal_share;
            if (s < 1) { s = 1; }
        }
        std::int32_t off = 0;
        for (std::int32_t b = 0; b < batch_size; ++b) {
            out_splits[b]  = s;
            out_offsets[b] = off;
            off += s;
        }
        return;
    }

    std::int32_t used = 0;
    for (std::int32_t b = 0; b < batch_size; ++b) {
        if (seq_tiles[b] > 0) {
            out_splits[b] = 1;
            ++used;
        } else {
            out_splits[b] = 0;
        }
    }

    auto cap_for = [&](std::int32_t tiles) noexcept -> std::int32_t {
        if (tiles <= 0) { return 0; }
        const std::int32_t by_tiles = tiles / cfg.min_tiles_per_split;
        std::int32_t c              = by_tiles < 1 ? 1 : by_tiles;
        if (c > cfg.max_splits_per_seq) { c = cfg.max_splits_per_seq; }
        return c;
    };

    std::int32_t remaining = cfg.pool_splits - used;
    for (int pass = 0; pass < 2 && remaining > 0; ++pass) {
        std::uint64_t total_w = 0;
        for (std::int32_t b = 0; b < batch_size; ++b) {
            if (out_splits[b] < cap_for(seq_tiles[b])) {
                total_w += static_cast<std::uint64_t>(seq_tiles[b]);
            }
        }
        if (total_w == 0) { break; }
        std::int32_t added = 0;
        for (std::int32_t b = 0; b < batch_size; ++b) {
            const std::int32_t room = cap_for(seq_tiles[b]) - out_splits[b];
            if (room <= 0) { continue; }
            const std::int32_t add_raw = static_cast<std::int32_t>(
                (static_cast<std::uint64_t>(remaining) * static_cast<std::uint64_t>(seq_tiles[b])) /
                total_w);
            const std::int32_t add = add_raw < room ? add_raw : room;
            out_splits[b] += add;
            added += add;
        }
        remaining -= added;
        if (added == 0) { break; }
    }

    // Greedy top-off on highest tiles/split ratio.
    while (remaining > 0) {
        std::int32_t best_b = -1;
        for (std::int32_t b = 0; b < batch_size; ++b) {
            if (out_splits[b] >= cap_for(seq_tiles[b])) { continue; }
            if (best_b < 0 ||
                static_cast<std::int64_t>(seq_tiles[b]) * out_splits[best_b] >
                    static_cast<std::int64_t>(seq_tiles[best_b]) * out_splits[b]) {
                best_b = b;
            }
        }
        if (best_b < 0) { break; }
        ++out_splits[best_b];
        --remaining;
    }

    std::int32_t off = 0;
    for (std::int32_t b = 0; b < batch_size; ++b) {
        out_offsets[b] = off;
        off += out_splits[b];
    }
}

NINFER_ATTN_HD SequenceSplitSlice assign_persistent_split_slice(
    std::int32_t worker_id, const std::int32_t* seq_tiles, const std::int32_t* seq_splits,
    const std::int32_t* seq_offsets, std::int32_t batch_size) noexcept {
    SequenceSplitSlice slice{};
    for (std::int32_t b = 0; b < batch_size; ++b) {
        const std::int32_t s = seq_splits[b];
        const std::int32_t o = seq_offsets[b];
        if (s > 0 && worker_id >= o && worker_id < o + s) {
            const std::int32_t local = worker_id - o;
            const std::int32_t total = seq_tiles[b];
            const std::int32_t base  = total / s;
            const std::int32_t rem   = total - base * s;
            const std::int32_t t0    = local * base + (local < rem ? local : rem);
            const std::int32_t t1    = t0 + base + (local < rem ? 1 : 0);
            slice.batch              = b;
            slice.local_split        = local;
            slice.num_splits         = s;
            slice.partial_base       = o;
            slice.tile_begin         = t0;
            slice.tile_end           = t1;
            return slice;
        }
    }
    return slice;
}


NINFER_ATTN_HD SequenceSplitSlice resolve_pool_worker(const std::int32_t* seq_tiles,
                                                      const std::int32_t* seq_splits,
                                                      const std::int32_t* seq_offsets,
                                                      std::int32_t batch_size,
                                                      std::int32_t worker_id) noexcept {
    return assign_persistent_split_slice(worker_id, seq_tiles, seq_splits, seq_offsets, batch_size);
}

} // namespace ninfer::ops::common
#undef NINFER_ATTN_HD
