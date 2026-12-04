#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/compact_schedule.h"
#include "core/paged_kv_cache.h"

#include <algorithm>
#include <bit>
#include <limits>

namespace ninfer::ops::detail::qsa {
namespace {
constexpr int kSplitQueries                = 4096;
constexpr int kEightHeadLongQueries        = 512;
constexpr std::uint64_t kSplitCacheBytes   = 64ULL << 20;
constexpr std::uint32_t kMaxSelectedTokens = 512 * 4 + 3;

std::uint32_t two_head_prefix_limit(KvCacheStorage storage, std::int64_t queries, int sms) {
    if (storage == KvCacheStorage::BFloat16) {
        if (queries + 1 >= std::int64_t(sms) * 3 / 2) return kMaxSelectedTokens;
        return std::uint32_t(std::min<std::int64_t>(kMaxSelectedTokens, queries));
    }
    if (storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
        storage == KvCacheStorage::Fp8KeyNvfp4Value)
        return kMaxSelectedTokens;
    const int reuse   = storage == KvCacheStorage::Nvfp4Group16 ? 11 : 12;
    const auto cutoff = (kMaxSelectedTokens + reuse - 1) / reuse;
    return queries < cutoff ? std::uint32_t(queries * reuse) : kMaxSelectedTokens;
}

int native_natural_partitions(std::int64_t queries) {
    return queries <= 6 ? 64 : queries <= 12 ? 33 : queries == 13 ? 32 : 22;
}

double partial_merge_rate(KvCacheStorage storage, int kv_heads, std::int64_t queries, int batch,
                          int sms, int resident, bool large, bool sparse_history) {
    const bool native = storage == KvCacheStorage::BFloat16;
    const bool fp4    = storage == KvCacheStorage::Nvfp4Group16;
    const bool k8v4   = storage == KvCacheStorage::Fp8KeyNvfp4Value;
    if (kv_heads == 4) {
        if (large) return fp4 ? 3. : 4.3;
        if (!native && queries > std::int64_t(sms) * 3) return fp4 ? 1.64 : 1.66;
        return .05;
    }
    if (queries >= std::int64_t(sms) * 4) {
        if (!sparse_history || fp4) return large ? 2. : native ? .6 : 1.2;
        if (large) return k8v4 ? 2.84 : 3.;
        if (native) return queries >= std::int64_t(sms) * 8 ? 1.5 : .6;
        if (queries >= std::int64_t(sms) * 8) {
            if (storage == KvCacheStorage::Int8Group64) return 2.245;
            if (storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0) return 2.37;
        }
        return 2.5;
    }
    if (!sparse_history || fp4)
        return large ? .8 : storage == KvCacheStorage::Int8Group64 ? .6 : .5;
    if (large) return k8v4 ? (batch == 2 ? 2.3 : .8) : 2.5;
    if (native) return .635;
    return queries * kv_heads >= std::int64_t(resident) * sms ? 2. : .5;
}

struct MmaProblem {
    KvCacheStorage storage;
    HeadCounts heads;
    int batch, sms;
    std::int64_t queries;
    bool large, sparse_history;
};

struct MmaTileCost {
    int resident;
    double tile, startup, merge_rate;
    bool native_reuse_window;
};

MmaTileCost mma_tile_cost(const MmaProblem& p, int rows, bool reuse, bool delay) {
    const bool native  = p.storage == KvCacheStorage::BFloat16;
    const bool fp4     = p.storage == KvCacheStorage::Nvfp4Group16;
    const int resident = compact_mma_resident_blocks(p.storage, p.heads, rows, reuse, delay);
    double tile        = 1.;
    if (reuse && p.heads.kv == 4) {
        if (p.large)
            tile = fp4 ? 1.31 : 1.46;
        else if (fp4)
            tile = p.queries >= 256 && p.queries <= std::int64_t(p.sms) * 3 ? 1.165 : 1.20;
        else
            tile = 1.21;
    } else if (reuse) {
        switch (p.storage) {
        case KvCacheStorage::Nvfp4Group16:
            tile = 1.8;
            break;
        case KvCacheStorage::Int8Group64:
            tile = 2.3;
            break;
        case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
        case KvCacheStorage::Fp8KeyNvfp4Value:
            tile = 2.4;
            break;
        default:
            tile = 2.65;
            break;
        }
    } else if (p.heads.kv == 2) {
        if (rows == 16)
            tile = 1.25;
        else if (native && delay)
            tile = p.sparse_history ? 1.63 : 1.65;
        else
            tile = fp4 ? 1.3 : 1.5;
    }
    // Once two partitions spill a five-CTA wave, three still fit in two waves.
    const bool native_reuse = native && p.heads.kv == 4 &&
                              p.queries * 8 > std::int64_t(p.sms) * 5 &&
                              p.queries * 12 <= std::int64_t(p.sms) * 10;
    double startup;
    if (native_reuse)
        startup = 2;
    else if (p.heads.kv == 2)
        startup = p.large ? 8 : 3;
    else if (p.large)
        startup = fp4 ? 4 : 8;
    else
        startup = reuse ? 3.5 : 2;
    return {resident, tile, startup,
            partial_merge_rate(p.storage, p.heads.kv, p.queries, p.batch, p.sms, resident, p.large,
                               p.sparse_history),
            native_reuse};
}

SparseGqaPlan partition_mma(KvCacheStorage storage, HeadCounts heads, std::int64_t queries,
                            int batch, std::uint32_t visible, int sms, SparseGqaPlan plan) {
    const int kv_heads        = heads.kv;
    const bool native         = storage == KvCacheStorage::BFloat16;
    const bool fp4            = storage == KvCacheStorage::Nvfp4Group16;
    const bool sparse_history = visible > kMaxSelectedTokens;
    const auto row_bytes = paged_kv_storage_layout(storage, 256).physical_bytes_per_token_head();
    // Leave space in L2 for Q and the partials.
    const bool large = std::uint64_t(visible) * batch * kv_heads * row_bytes > kSplitCacheBytes;
    const MmaProblem problem{storage, heads, batch, sms, queries, large, sparse_history};
    const int maximum_splits =
        queries > kSplitQueries || (kv_heads == 4 && native && queries >= std::int64_t(sms) * 4) ? 1
        : queries >= std::int64_t(sms) * 4                                                       ? 2
                                           : 64;
    // Native tiles already have ample CTA work here; additional partitions add
    // Q prologues and partial traffic without improving the measured throughput.
    const int limit = native && kv_heads == 2 && large && queries * 4 > std::int64_t(sms) * 5 ? 1
                      : native && kv_heads == 2 && queries >= 256 ? std::min(maximum_splits, 4)
                                                                  : maximum_splits;
    double best     = std::numeric_limits<double>::max();
    SparseGqaPlan selected = plan;
    const int first_rows   = kv_heads == 2 ? 16 : plan.key_rows;
    const int last_rows    = kv_heads == 2 ? 32 : plan.key_rows;
    for (int rows = first_rows; rows <= last_rows; rows *= 2) {
        const int tiles = (int(std::min(visible, kMaxSelectedTokens)) + rows - 1) / rows;
        // One-tile native partitions spend more on partial traffic and merging
        // than they recover in parallelism. Keep two tiles where history permits.
        const int partitions =
            native && kv_heads == 2 && tiles >= 32 ? std::min(limit, (tiles + 1) / 2) : limit;
        for (bool reuse : {false, true}) {
            // Prefer the reused tile once the rotated-value workload fills a
            // five-CTA wave. INT8 also wins just beyond that wave, before the
            // aliased two-partition schedule crosses its next residency step.
            const bool reuse_wave = storage == KvCacheStorage::Fp8KeyNvfp4Value
                                        ? queries * 2 >= std::int64_t(sms) * 5
                                        : storage == KvCacheStorage::Int8Group64 &&
                                              queries * 2 > std::int64_t(sms) * 5 &&
                                              queries <= std::int64_t(sms) * 3;
            if (!reuse && kv_heads == 4 && !large && reuse_wave) continue;
            const bool streaming_reuse =
                queries >= 512 && (storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
                                   storage == KvCacheStorage::Fp8KeyNvfp4Value);
            if (reuse &&
                (native || (kv_heads == 2 && (rows != 32 || (large && !streaming_reuse))) ||
                 (kv_heads == 4 && rows != 16)))
                continue;
            if (reuse && kv_heads == 4 && large && storage != KvCacheStorage::Nvfp4Group16 &&
                queries * 4 > std::int64_t(sms) * 10)
                continue;
            if (kv_heads == 2 && !reuse) {
                const bool wide = native || storage == KvCacheStorage::Nvfp4Group16;
                if (rows == 16 && wide) continue;
                // Only a single wide wave beats narrow tiles for the remaining
                // codecs in the DRAM regime. Else use their higher-throughput tile.
                const bool single_wide_wave = large && queries * 4 > std::int64_t(sms) * 5 &&
                                              queries * 2 <= std::int64_t(sms) * 3;
                if (rows == 32 && !wide && !single_wide_wave) continue;
            }
            const int schedules = kv_heads == 2 && native && rows == 32 ? 2 : 1;
            for (int schedule = 0; schedule < schedules; ++schedule) {
                const bool delay = kv_heads == 2 && rows == 32 && (native ? schedule == 1 : !reuse);
                // Account for per-wave work as well as latency: additional
                // resident warps share issue/decode bandwidth rather than running free.
                const auto model = mma_tile_cost(problem, rows, reuse, delay);
                for (int count = 1; count <= std::min(partitions, tiles); ++count) {
                    // Separate batch rows benefit more from the three-partition
                    // two-wave schedule than from extra Q/partial traffic.
                    if (model.native_reuse_window && batch >= 4 && count > 3) continue;
                    const auto blocks   = queries * kv_heads * count;
                    const auto resident = std::int64_t(model.resident) * sms;
                    const auto waves    = (blocks + resident - 1) / resident;
                    const bool partial  = count > 1;
                    // Native partitions retain a streaming wave for random gathers
                    // while recovering KV reuse when the selected union is smaller.
                    const double merge = partial && !model.native_reuse_window
                                             ? (kv_heads == 2 ? 3.
                                                : large       ? (fp4 ? 4. : 8.)
                                                              : 1.) +
                                                   model.merge_rate * double(queries) * count / sms
                                             : 0.;
                    const double cost =
                        waves * (((tiles + count - 1) / count) * model.tile + model.startup) +
                        merge;
                    if (cost < best) {
                        best                   = cost;
                        selected               = {rows, count, SparseGqaInstance::Mma, partial};
                        selected.delay_softmax = delay;
                        selected.reuse_buffer  = reuse;
                    }
                }
            }
        }
    }
    // A wide batch may contain fewer live queries than its rectangular extent.
    // For FP4, budget two resident waves rather than penalizing those batches
    // with a single long partition wave. This trades a small full-batch cost for
    // substantially lower latency when rows have uneven valid lengths.
    if (kv_heads == 4 && fp4 && large && batch >= 8 && selected.reuse_buffer &&
        selected.splits == 3 && queries <= std::int64_t(sms)) {
        const int two_waves = int(std::int64_t(2 * 10) * sms / (queries * kv_heads));
        selected.splits     = std::min(6, two_waves);
    }
    selected.min_split_tiles = queries >= 256 ? 4 : 1;
    selected.direct_single   = true;
    return selected;
}
} // namespace

std::int64_t sparse_gqa_direct_queries(HeadCounts heads, int sms) {
    if (heads == HeadCounts{16, 2})
        return std::max<std::int64_t>(kEightHeadLongQueries, std::int64_t(sms) * 8);
    return heads.kv == 1 ? 256 : kSplitQueries + 1;
}

namespace {
int eight_head_prefill_rows(KvCacheStorage storage, std::int64_t queries, ContextBucket bucket,
                            int sms) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        if (queries >= 2 * std::int64_t(sms) && queries < 6 * std::int64_t(sms)) return 64;
        return bucket <= ContextBucket::K8 && queries >= 18 * std::int64_t(sms) ? 16 : 32;
    case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
        return bucket <= ContextBucket::K8 && queries >= 18 * std::int64_t(sms) ? 16 : 64;
    case KvCacheStorage::Nvfp4Group16:
        return 32;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return 64;
    case KvCacheStorage::Int8Group64:
        return queries >= 18 * std::int64_t(sms) ? 16 : 32;
    }
    return 32;
}

struct EightHeadDecodeTile {
    int rows       = 0;
    int partitions = 0; // Zero retains the occupancy-based partition count.
};

EightHeadDecodeTile eight_head_decode_tile(KvCacheStorage storage, int tokens, std::int64_t queries,
                                           int sms) {
    const bool decode = tokens == 1;
    const bool native = storage == KvCacheStorage::BFloat16;
    const bool int8   = storage == KvCacheStorage::Int8Group64;
    const bool fp4    = storage == KvCacheStorage::Nvfp4Group16;
    if (native && queries <= 8)
        return {32, int(std::clamp<std::int64_t>((sms + queries / 2) / queries, 1, 64))};
    if (queries == 1) return int8 ? EightHeadDecodeTile{32, 64} : EightHeadDecodeTile{64, 32};
    if (queries <= 4) {
        if (int8 || fp4) return {32, 32};
        // One extra partition covers the final one to three unblocked tokens.
        return {64, (kMaxSelectedTokens + 63) / 64};
    }
    if (queries <= 8) {
        if (fp4 && !decode) return {32, 32};
        return {int8 ? 32 : 64, 16};
    }
    if (queries <= 16) {
        if (int8 && !decode) return {};
        return {native || int8 || fp4 ? 32 : 64, int8 ? 0 : 16};
    }
    if (queries <= 32 && !int8) return {native ? 32 : 64, 0};
    return {};
}

int union_min_queries(KvCacheStorage storage) {
    return storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Int8Group64 ? 256
                                                                                         : 512;
}

SparseGqaPlan select_eight_head_plan(KvCacheStorage storage, int tokens, std::int64_t queries,
                                     HeadCounts heads, ContextBucket bucket, int sms,
                                     bool allow_union) {
    const bool union_grid = allow_union && tokens >= 16 && queries >= union_min_queries(storage);
    if (union_grid && bucket > ContextBucket::K2) {
        const auto groups = ((queries + 7) / 8) * heads.kv;
        const auto slots  = std::int64_t(sms) * (storage == KvCacheStorage::BFloat16 ? 2 : 1);
        const int splits =
            int(std::bit_floor(unsigned(std::clamp<std::int64_t>(slots / groups, 1, 16))));
        return {sparse_gqa_fallback_tile(storage).rows, splits, SparseGqaInstance::BlockUnion,
                splits > 1};
    }
    const auto visible    = std::min(context_bucket_tokens(bucket), kMaxSelectedTokens);
    const bool native     = storage == KvCacheStorage::BFloat16;
    const bool fp4        = storage == KvCacheStorage::Nvfp4Group16;
    const auto direct     = sparse_gqa_direct_queries(heads, sms);
    const int prefix_rows = tokens >= 4 ? 64 : 32;
    const int packet      = prefix_rows / 16;
    if (bucket == ContextBucket::K2 && tokens >= packet && queries >= 64) {
        // Each warp owns one query in the packet. Reuse the staged prefix across
        // the packet's queries and split only while the CTA grid is small.
        const auto groups = (queries + packet - 1) / packet * heads.kv;
        const int splits =
            int(std::clamp((sms + groups - 1) / groups, std::int64_t{1}, std::int64_t{4}));
        SparseGqaPlan plan{prefix_rows, splits, SparseGqaInstance::FullPrefix, splits > 1};
        plan.reuse_buffer       = native;
        plan.prefix_graph_slots = union_grid;
        return plan;
    }

    const bool prefix = bucket == ContextBucket::K2;
    if (queries >= kEightHeadLongQueries) {
        // Use two partitions while the CTA grid is small and direct output for
        // larger grids, where writing and merging partials adds traffic.
        const int splits = !prefix && queries < direct ? 2 : 1;
        const int rows   = eight_head_prefill_rows(storage, queries, bucket, sms);
        SparseGqaPlan plan{rows, splits, SparseGqaInstance::Mma, splits > 1};
        plan.min_split_tiles = 4;
        plan.direct_single   = true;
        plan.reuse_buffer    = native;
        return plan;
    }

    auto small_tile = eight_head_decode_tile(storage, tokens, queries, sms);
    if (fp4 && queries >= 64) {
        // Keep enough CTA waves for the packed FP4 staging and dequantization.
        small_tile = {32, int(std::clamp(std::int64_t(sms) * 4 / queries, std::int64_t{5},
                                         std::int64_t{64}))};
    }
    if (small_tile.partitions) {
        const int available = (int(visible) + small_tile.rows - 1) / small_tile.rows;
        const int splits    = std::min(small_tile.partitions, available);
        SparseGqaPlan plan{small_tile.rows, splits, SparseGqaInstance::Mma, splits > 1};
        plan.min_split_tiles = queries >= 128 ? 4 : 1;
        plan.direct_single   = true;
        plan.reuse_buffer    = native;
        return plan;
    }

    // For wider grids, compare waves and partial traffic at the chosen tile width.
    const int rows =
        small_tile.rows ? small_tile.rows
        : queries >= 64 && storage != KvCacheStorage::Int8Group64 && (!prefix || tokens < packet)
            ? eight_head_prefill_rows(storage, queries, bucket, sms)
        : native ? 32
                 : 64;
    const bool reuse       = native && rows != 16;
    const int resident     = compact_mma_resident_blocks(storage, heads, rows, reuse, rows == 32);
    const auto slots       = std::int64_t(resident) * sms;
    const int tiles        = (int(visible) + rows - 1) / rows;
    const double tile_cost = rows == 16 ? 1. : rows == 32 ? 1.45 : 2.45;
    // The one-warp BF16 tile can overlap K/V copies. Keep its short batches
    // within roughly three CTAs per SM to limit both partial traffic and merge work.
    const int limit = native && rows == 16
                          ? int(std::clamp(std::int64_t(3) * sms / (heads.kv * queries),
                                           std::int64_t{1}, std::int64_t{64}))
                          : 64;
    SparseGqaPlan selected{rows, 1, SparseGqaInstance::Mma, false};
    double best = std::numeric_limits<double>::max();
    for (int splits = 1; splits <= std::min(limit, tiles); ++splits) {
        const auto blocks  = queries * heads.kv * splits;
        const auto waves   = (blocks + slots - 1) / slots;
        const double merge = splits > 1 ? 3. + 0.8 * double(queries) * splits / sms : 0.;
        const double idle  = 1. - double(std::min<std::int64_t>(blocks, sms)) / sms;
        const double cost =
            waves * (2. + ((tiles + splits - 1) / splits) * tile_cost) + merge + idle * 2.;
        if (cost >= best) continue;
        best             = cost;
        selected.splits  = splits;
        selected.partial = splits > 1;
    }
    selected.min_split_tiles = queries >= 128 ? 4 : 1;
    selected.direct_single   = true;
    selected.reuse_buffer    = reuse;
    return selected;
}

SparseGqaPlan select_plan(KvCacheStorage storage, std::int64_t queries, int batch, HeadCounts heads,
                          ContextBucket bucket, int sms) {
    const int kv_heads = heads.kv;
    const auto visible = context_bucket_tokens(bucket);
    const bool prefix  = visible <= kMaxSelectedTokens;
    const bool native  = storage == KvCacheStorage::BFloat16;
    if (kv_heads == 4) {
        if (!prefix) {
            const int rows = queries <= 8 ? 64 : native ? 32 : 16;
            return partition_mma(storage, heads, queries, batch, visible, sms,
                                 {rows, 1, SparseGqaInstance::Mma, false});
        }
        constexpr int rows = 64, packet = rows / 16;
        int splits = 1;
        if (queries < 256 && (!native || queries < std::int64_t(sms) * 4)) {
            const auto groups = (queries + packet - 1) / packet * 4;
            const auto slots  = std::int64_t(native && queries <= 8 ? 1 : 2) * sms;
            const int tiles   = (int(visible) + rows - 1) / rows;
            // Compare complete waves, including the Q prologue.
            std::int64_t best = std::numeric_limits<std::int64_t>::max();
            for (int count = 1; count <= tiles; ++count) {
                const auto waves = (groups * count + slots - 1) / slots;
                const auto cost  = waves * ((tiles + count - 1) / count + 2);
                if (cost < best) {
                    best   = cost;
                    splits = count;
                }
            }
        }
        return {rows, splits, SparseGqaInstance::FullPrefix, splits > 1};
    }
    if (kv_heads == 1) {
        if (queries >= sparse_gqa_direct_queries(heads, sms))
            return {prefix ? 64 : 32, 1,
                    prefix ? SparseGqaInstance::FullPrefix : SparseGqaInstance::Mma, false};
        const auto target =
            std::max<std::int64_t>(1, (std::int64_t(sms) * 3 / 4 + queries - 1) / queries);
        int splits = 1;
        while (splits < target && splits < 32) splits *= 2;
        return {32, splits, SparseGqaInstance::Mma, true};
    }
    if (prefix && queries >= 32 && visible <= two_head_prefix_limit(storage, queries, sms)) {
        const int rows   = native && queries <= 1024 ? 32 : 64;
        const int splits = !native && queries < 256 ? int((256 + queries - 1) / queries) : 1;
        return {rows, splits, SparseGqaInstance::FullPrefix, splits > 1};
    }
    if (!prefix && queries == 1 && storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0) {
        // A wide tile doubles useful key work per CTA while retaining the one-query wave.
        SparseGqaPlan plan{32, 64, SparseGqaInstance::Mma, true};
        plan.direct_single = true;
        return plan;
    }
    auto plan = partition_mma(storage, heads, queries, batch, visible, sms,
                              {32, 1, SparseGqaInstance::Mma, false});
    if (native && !prefix && queries <= 16 && plan.partial)
        plan.natural_splits = native_natural_partitions(queries);
    return plan;
}
} // namespace

SparseGqaPlan select_sparse_gqa_plan(KvCacheStorage storage, int tokens, int batch,
                                     HeadCounts heads, ContextBucket bucket, int sms) {
    const auto queries = std::int64_t(tokens) * batch;
    auto plan          = heads == HeadCounts{16, 2}
                             ? select_eight_head_plan(storage, tokens, queries, heads, bucket, sms, true)
                             : select_plan(storage, queries, batch, heads, bucket, sms);
    // Keep the merge slot even when this bucket's attention kernel writes output directly.
    const auto direct_queries = heads.kv == 4 && storage == KvCacheStorage::BFloat16
                                    ? std::int64_t(sms) * 4
                                    : sparse_gqa_direct_queries(heads, sms);
    plan.merge_node           = queries < direct_queries;
    return plan;
}

int sparse_gqa_long_direct_tokens(ContextBucket bucket) {
    return bucket == ContextBucket::K2 ? 0 : 1024;
}

SparseGqaPackedWindows sparse_gqa_packed_windows(KvCacheStorage storage, HeadCounts heads,
                                                 ContextBucket bucket, bool peeled_run) {
    if (bucket == ContextBucket::K2) return {kSparseGqaSlab};
    if (heads == HeadCounts{16, 2}) return {128, 256, 1024};
    const int kv_heads = heads.kv;
    // Short BF16 windows restore the split parallelism of compact segment histories.
    // Longer segments reuse their cache across a wider window. The 24/4 FP8 path
    // keeps its warp-addressed key gathering at 128 queries.
    if (kv_heads == 1) return {kSparseGqaSlab};
    if (storage == KvCacheStorage::BFloat16) {
        // The 128-query split schedule reduces scratch and latency in the short
        // run beside a direct span. Unpeeled 24/4 batches retain the wide window.
        return {64, kv_heads == 4 && !peeled_run ? 256 : 128};
    }
    if (kv_heads == 2 && storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0) return {256};
    return {128};
}

SparseGqaPlan select_sparse_gqa_packed_window_plan(KvCacheStorage storage, int width, int, int,
                                                   HeadCounts heads, ContextBucket bucket,
                                                   int sms) {
    if (heads == HeadCounts{16, 2})
        return select_eight_head_plan(storage, width, width, heads, bucket, sms, false);
    return select_sparse_gqa_plan(storage, width, 1, heads, bucket, sms);
}

namespace {
SparseGqaLaunchPlan select_producer(KvCacheStorage storage, HeadCounts heads, SparseGqaPlan plan,
                                    SparseGqaLaunchShape shape) {
    const auto [tokens, batch, queries, sms, vector_cache, ragged] = shape;
    const bool native = storage == KvCacheStorage::BFloat16;
    if (heads == HeadCounts{16, 2}) {
        if (plan.instance == SparseGqaInstance::BlockUnion)
            return {native ? SparseGqaLoad::Direct : SparseGqaLoad::Aliased, vector_cache,
                    plan.splits, SparseGqaKernel::BlockUnion};
        if (vector_cache && plan.instance == SparseGqaInstance::Mma) {
            SparseGqaKernel kernel;
            if (plan.key_rows == 16) {
                kernel = SparseGqaKernel::SplitD16;
            } else if (plan.key_rows == 32) {
                const bool split_sequence =
                    !native || queries <= 16 || queries >= std::int64_t(sms) * 18;
                kernel =
                    split_sequence ? SparseGqaKernel::SplitD32Sequence : SparseGqaKernel::SplitD32;
            } else {
                // Four key stripes retain 16 resident warps when two packed tiles fit.
                const bool wide =
                    queries >= 96 && (storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
                                      storage == KvCacheStorage::Fp8KeyNvfp4Value);
                kernel = wide ? SparseGqaKernel::SplitD64Wide : SparseGqaKernel::SplitD64;
            }
            const auto load = !native        ? SparseGqaLoad::Aliased
                              : queries <= 8 ? SparseGqaLoad::Direct
                                             : SparseGqaLoad::Reused;
            return {load, true, plan.splits, kernel};
        }
        const bool delay = plan.instance == SparseGqaInstance::Mma && plan.key_rows == 32;
        return {plan.reuse_buffer ? SparseGqaLoad::Reused
                : native          ? SparseGqaLoad::Direct
                                  : SparseGqaLoad::Aliased,
                vector_cache, plan.splits,
                delay ? SparseGqaKernel::CompactLateSoftmax : SparseGqaKernel::Compact};
    }
    const int kv_heads = heads.kv;
    if (kv_heads == 2) {
        const bool natural = !vector_cache && plan.natural_splits > 0;
        return {native || plan.reuse_buffer ? SparseGqaLoad::Reused : SparseGqaLoad::Aliased,
                vector_cache, natural ? plan.natural_splits : plan.splits,
                natural || plan.delay_softmax ? SparseGqaKernel::CompactLateSoftmax
                                              : SparseGqaKernel::Compact};
    }
    if (kv_heads == 4) {
        const auto load = native ? (plan.instance == SparseGqaInstance::FullPrefix && queries <= 8
                                        ? SparseGqaLoad::Direct
                                        : SparseGqaLoad::Reused)
                          : plan.reuse_buffer ? SparseGqaLoad::Reused
                                              : SparseGqaLoad::Aliased;
        const bool warp_addresses = storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 &&
                                    vector_cache && plan.key_rows == 16 && queries >= 16 &&
                                    queries <= 128 && load == SparseGqaLoad::Aliased;
        return {load, vector_cache, plan.splits,
                warp_addresses ? SparseGqaKernel::CompactWarpAddresses : SparseGqaKernel::Compact};
    }
    if (native || !vector_cache) return {SparseGqaLoad::Direct, vector_cache, plan.splits};
    if (plan.instance == SparseGqaInstance::FullPrefix)
        return {SparseGqaLoad::InPlace, true, plan.splits};
    // In-place expansion adds barriers but retains three CTAs/SM. Choose it only when
    // that residency removes a wave; otherwise use a separate packed staging slot.
    const auto blocks  = std::int64_t(queries) * plan.splits;
    const auto wave3   = std::int64_t(3) * sms;
    const auto wave2   = std::int64_t(2) * sms;
    const bool inplace = (blocks + wave3 - 1) / wave3 < (blocks + wave2 - 1) / wave2;
    return {inplace ? SparseGqaLoad::InPlace : SparseGqaLoad::Staged, true, plan.splits};
}

SparseGqaMerge select_merge(SparseGqaPlan plan, SparseGqaLaunchShape shape,
                            SparseGqaKernel kernel) {
    if (!(shape.ragged ? plan.partial : plan.merge_node)) return SparseGqaMerge::None;
    if (!plan.partial) return SparseGqaMerge::Empty;
    if (shape.queries >= 256 && kernel != SparseGqaKernel::BlockUnion) return SparseGqaMerge::Warp8;
    switch (kernel) {
    case SparseGqaKernel::SplitD16:
    case SparseGqaKernel::SplitD32:
    case SparseGqaKernel::SplitD32Sequence:
    case SparseGqaKernel::SplitD64:
    case SparseGqaKernel::SplitD64Wide:
        return !shape.ragged && shape.queries <= 16 ? SparseGqaMerge::DimensionPdl
                                                    : SparseGqaMerge::Warp4;
    case SparseGqaKernel::BlockUnion:
        return SparseGqaMerge::None;
    case SparseGqaKernel::Compact:
    case SparseGqaKernel::CompactLateSoftmax:
    case SparseGqaKernel::CompactWarpAddresses:
        return shape.queries >= 8 ? SparseGqaMerge::Warp4 : SparseGqaMerge::Block;
    }
    throw std::logic_error("qsa_sparse_gqa: invalid RTX 5090 kernel plan");
}
} // namespace

SparseGqaLaunchPlan select_sparse_gqa_launch(KvCacheStorage storage, HeadCounts heads,
                                             ContextBucket bucket, SparseGqaPlan plan,
                                             SparseGqaLaunchShape shape) {
    auto launch            = select_producer(storage, heads, plan, shape);
    launch.merge           = select_merge(plan, shape, launch.kernel);
    launch.adjacent_splits = shape.ragged && launch.kernel != SparseGqaKernel::BlockUnion &&
                             bucket > ContextBucket::K2 && launch.splits > 1;
    return launch;
}

std::uint64_t sparse_gqa_launch_signature(KvCacheStorage storage, HeadCounts heads,
                                          ContextBucket bucket, SparseGqaPlan plan,
                                          SparseGqaLaunchShape shape) {
    const auto launch = select_sparse_gqa_launch(storage, heads, bucket, plan, shape);
    return std::uint64_t(launch.splits) | (std::uint64_t(launch.load) << 32) |
           (std::uint64_t(launch.kernel) << 40) | (std::uint64_t(launch.vector_cache) << 48) |
           (std::uint64_t(launch.merge) << 49) | (std::uint64_t(launch.adjacent_splits) << 56);
}

} // namespace ninfer::ops::detail::qsa
