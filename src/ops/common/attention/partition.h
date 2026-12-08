#pragma once

#include "ops/common/numeric/math.h"

#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_ATTN_HD __host__ __device__ __forceinline__
#else
#    define NINFER_ATTN_HD inline
#endif

namespace ninfer::ops::common {

// Pure C++20 Persistent Split-KV Pool math shared identically by CPU planning/tests and GPU
// persistent kernels (zero CUDA header dependency).
//
// L1 Graph-Invariant Persistent Contract:
//   - For fixed static capture dimensions (B, W, Hkv, query_tiles, sm_count), `pool_splits` is a
//     compile/launch-time constant completely independent of live sequence length L.
//   - Each (kv_head, query_tile) launches a fixed 1D grid of `pool_splits` persistent CTAs.
//   - On device, every CTA reads the live visible KV tile counts `seq_tiles[0..B-1]` and executes
//     the exact same deterministic allocation:
//       * Live sequences with `seq_tiles[b] == 0` get 0 splits (empty/masked-out row).
//       * Live sequences share `pool_splits` proportionally to `seq_tiles[b]`, capped by
//         `max_splits_per_seq` and `max(1, seq_tiles[b] / min_tiles_per_split)`.
//       * If a sequence receives 1 split, that CTA writes DIRECTLY to `out` (and `lse_out`) with
//         ZERO partial-buffer writes; Merge skips it immediately.
//       * Total partial slots across ALL B sequences never exceed `pool_splits`.
struct PersistentSplitConfig {
    std::int32_t pool_splits        = 1; // Fixed gridDim.x per (kv_head, query_tile); >= batch_size or == 1
    std::int32_t max_splits_per_seq = 1; // Hard per-sequence split cap
    std::int32_t min_tiles_per_split = 2; // Minimum KV tiles per split before splitting further
    std::int32_t key_tile           = 32; // KV tokens per tile
    bool uses_partials              = false; // True iff any sequence can receive > 1 split
};

struct SequenceSplitSlice {
    std::int32_t batch         = -1; // Assigned sequence index in [0, B), or -1 if idle CTA
    std::int32_t local_split   = 0;  // Split ordinal within this sequence: [0, num_splits)
    std::int32_t num_splits    = 0;  // Total active splits assigned to this sequence (0 = idle)
    std::int32_t partial_base  = 0;  // Base slot index in [0, pool_splits) for this sequence
    std::int32_t tile_begin    = 0;  // Inclusive KV tile start for this CTA
    std::int32_t tile_end      = 0;  // Exclusive KV tile end for this CTA
};

// Host/device pure-math computation of fixed persistent pool size (strictly independent of L).
NINFER_ATTN_HD PersistentSplitConfig compute_persistent_split_config(
    std::int32_t batch_size, std::int32_t kv_heads, std::int32_t query_tiles_per_head,
    std::int32_t sm_count, std::int32_t target_waves, std::int32_t max_splits_per_seq,
    std::int32_t min_tiles_per_split, std::int32_t key_tile) noexcept {
    const std::int32_t head_tiles = kv_heads * query_tiles_per_head;
    const std::int32_t target_ctas =
        (sm_count > 0 && target_waves > 0) ? (sm_count * target_waves) : 1;
    const std::int32_t raw_pool = head_tiles > 0 ? div_up(target_ctas, head_tiles) : batch_size;
    const std::int32_t clamped_max = max_splits_per_seq < 1 ? 1 : max_splits_per_seq;
    const std::int32_t min_pool    = batch_size < 1 ? 1 : batch_size;
    const std::int32_t max_pool    = min_pool * clamped_max;
    std::int32_t pool              = raw_pool < min_pool ? min_pool : raw_pool;
    if (pool > max_pool) { pool = max_pool; }
    const bool can_split = (pool > min_pool) && (clamped_max > 1);
    return PersistentSplitConfig{
        .pool_splits         = pool,
        .max_splits_per_seq  = can_split ? clamped_max : 1,
        .min_tiles_per_split = min_tiles_per_split < 1 ? 1 : min_tiles_per_split,
        .key_tile            = key_tile < 1 ? 32 : key_tile,
        .uses_partials       = can_split,
    };
}

// Deterministic exact split count for a single sequence (B == 1 fast path).
NINFER_ATTN_HD std::int32_t single_seq_active_splits(const PersistentSplitConfig& cfg,
                                                     std::int32_t visible_tiles) noexcept {
    if (visible_tiles <= 0) { return 0; }
    if (!cfg.uses_partials) { return 1; }
    const std::int32_t tile_cap =
        visible_tiles >= cfg.min_tiles_per_split ? (visible_tiles / cfg.min_tiles_per_split) : 1;
    std::int32_t s = cfg.pool_splits < cfg.max_splits_per_seq ? cfg.pool_splits
                                                              : cfg.max_splits_per_seq;
    if (tile_cap < s) { s = tile_cap; }
    return s < 1 ? 1 : s;
}

// Provably makespan-optimal split assignment across B sequences sharing `cfg.pool_splits` CTAs.
// Finds the minimum max-tiles-per-split ceiling M* such that:
//     sum_b clamp(ceil(seq_tiles[b] / M*), 1, cap[b]) <= cfg.pool_splits
// Guarantees:
//   - Empty sequences (seq_tiles[b] <= 0) receive 0 splits.
//   - Every live sequence receives 1 <= out_splits[b] <= cap[b].
//   - sum_b out_splits[b] <= cfg.pool_splits.
//   - Short sequences already below makespan M* stay at splits == 1 (direct write, ZERO merge!),
//     while long sequences absorb all needed splits up to cap[b] to minimize global wall-clock time.
NINFER_ATTN_HD void assign_persistent_pool_splits(const PersistentSplitConfig& cfg,
                                                  const std::int32_t* seq_tiles,
                                                  std::int32_t batch_size,
                                                  std::int32_t* out_splits,
                                                  std::int32_t* out_offsets) noexcept {
    std::int32_t max_tiles = 0;
    for (std::int32_t b = 0; b < batch_size; ++b) {
        if (seq_tiles[b] > max_tiles) { max_tiles = seq_tiles[b]; }
    }

    if (!cfg.uses_partials || max_tiles <= 0) {
        std::int32_t cursor = 0;
        for (std::int32_t b = 0; b < batch_size; ++b) {
            out_splits[b]  = seq_tiles[b] > 0 ? 1 : 0;
            out_offsets[b] = cursor;
            cursor += out_splits[b];
        }
        return;
    }

    auto cap_for = [&](std::int32_t t) noexcept -> std::int32_t {
        if (t <= 0) { return 0; }
        const std::int32_t tile_cap =
            t >= cfg.min_tiles_per_split ? (t / cfg.min_tiles_per_split) : 1;
        const std::int32_t c =
            tile_cap < cfg.max_splits_per_seq ? tile_cap : cfg.max_splits_per_seq;
        return c < 1 ? 1 : c;
    };

    // Binary search minimum makespan M in [min_tiles_per_split, max_tiles]
    std::int32_t lo = cfg.min_tiles_per_split < 1 ? 1 : cfg.min_tiles_per_split;
    std::int32_t hi = max_tiles < lo ? lo : max_tiles;
    while (lo < hi) {
        const std::int32_t mid = lo + ((hi - lo) >> 1);
        std::int64_t needed    = 0;
        for (std::int32_t b = 0; b < batch_size; ++b) {
            const std::int32_t t = seq_tiles[b];
            if (t <= 0) { continue; }
            const std::int32_t c = cap_for(t);
            std::int32_t s       = div_up(t, mid);
            if (s < 1) { s = 1; }
            if (s > c) { s = c; }
            needed += s;
        }
        if (needed <= cfg.pool_splits) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    std::int32_t cursor = 0;
    for (std::int32_t b = 0; b < batch_size; ++b) {
        const std::int32_t t = seq_tiles[b];
        if (t <= 0) {
            out_splits[b] = 0;
        } else {
            const std::int32_t c = cap_for(t);
            std::int32_t s       = div_up(t, lo);
            if (s < 1) { s = 1; }
            if (s > c) { s = c; }
            out_splits[b] = s;
        }
        out_offsets[b] = cursor;
        cursor += out_splits[b];
    }
}

// Resolve the exact work slice for worker CTA index `worker_id` in [0, cfg.pool_splits).
NINFER_ATTN_HD SequenceSplitSlice resolve_pool_worker(const std::int32_t* seq_tiles,
                                                      const std::int32_t* seq_splits,
                                                      const std::int32_t* seq_offsets,
                                                      std::int32_t batch_size,
                                                      std::int32_t worker_id) noexcept {
    for (std::int32_t b = 0; b < batch_size; ++b) {
        const std::int32_t off = seq_offsets[b];
        const std::int32_t cnt = seq_splits[b];
        if (cnt > 0 && worker_id >= off && worker_id < off + cnt) {
            const std::int32_t local = worker_id - off;
            const std::int32_t tiles = seq_tiles[b];
            const std::int32_t base  = tiles / cnt;
            const std::int32_t extra = tiles % cnt;
            const std::int32_t t0    = local * base + (local < extra ? local : extra);
            const std::int32_t t1    = t0 + base + (local < extra ? 1 : 0);
            return SequenceSplitSlice{
                .batch        = b,
                .local_split  = local,
                .num_splits   = cnt,
                .partial_base = off,
                .tile_begin   = t0,
                .tile_end     = t1,
            };
        }
    }
    return SequenceSplitSlice{};
}

} // namespace ninfer::ops::common

#undef NINFER_ATTN_HD
