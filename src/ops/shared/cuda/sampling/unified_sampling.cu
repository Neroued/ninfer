#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/sampling.h"
#include "common/base/operands.h"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using namespace common;
using Row                = SamplingRowDesc;
using Key                = unsigned long long;
using Summary            = ShardSummary;
constexpr int kCap       = Summary::kCap;
constexpr int kThreads   = 256;
constexpr int kWarps     = kThreads / 32;
constexpr unsigned kFull = 0xffffffffU;
constexpr auto kEmpty    = -std::numeric_limits<float>::infinity();

__device__ __forceinline__ Key splitmix(Key x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ Key random_key(Key seed, Key nonce, int position, SamplePurpose purpose) {
    const auto base = splitmix(seed ^ (nonce * 0xD6E8FEB86659FD93ULL));
    return splitmix(splitmix(base ^ static_cast<unsigned>(position)) ^
                    (static_cast<Key>(purpose) << 32));
}

__device__ double uniform(Key key) { return static_cast<double>(key >> 11) * 0x1p-53; }

__device__ float noise(Key key, int token) {
    const auto bits = splitmix(key ^ (static_cast<Key>(token) * 0x9E3779B97F4A7C15ULL));
    // All 24-bit integers are exact in float. Move the zero endpoint half a bin inward.
    const float u = fmaxf(float(bits >> 40), 0.5f) * 0x1p-24f;
    return -__logf(-logf(u));
}

struct Drafts {
    const int* data;
    std::int64_t stride;
    int depth;

    __device__ int at(int b, int t) const { return data[b * stride + t]; }
};

struct Vocab {
    const void* logits;
    const Row* rows;
    ShardedPenaltyTable penalties;
    ShardedGrammarMaskTable masks;
    Drafts drafts;
    int begin, size, valid, width;
};

// One packet per thread. All consumers including the tail use the same
// draft overlay, sign-aware repetition, output penalties and grammar order.
template <int N>
__device__ __forceinline__ void adjust(float* z, int v, const Vocab& a, int b, int t) {
    const Row& r      = a.rows[b];
    const auto& table = a.penalties;
    const int first   = a.begin + v;
    const auto word   = std::int64_t(r.penalty_slot) * table.shard_words + (v >> 5);
    const unsigned output =
        (r.flags & Row::kFlagHasOutputPen) ? table.output_bits[word] >> (v & 31) : 0;
    const unsigned prompt =
        (r.flags & Row::kFlagHasRepPen) ? table.prompt_bits[word] >> (v & 31) : 0;
    int overlay[N]{};
    if (r.flags & (Row::kFlagHasOutputPen | Row::kFlagHasRepPen)) {
        for (int i = 0; i < min(t, a.drafts.depth); ++i) {
            const int rel = a.drafts.at(b, i) - first;
#pragma unroll
            for (int j = 0; j < N; ++j) overlay[j] += rel == j;
        }
    }
    if (r.flags & Row::kFlagHasRepPen) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (((output | prompt) & (1U << j)) || overlay[j]) {
                z[j] = z[j] > 0 ? z[j] / r.repetition_penalty : z[j] * r.repetition_penalty;
            }
        }
    }
    if (r.flags & Row::kFlagHasOutputPen) {
        if (r.flags & Row::kFlagHasFreqPen) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if ((output & (1U << j)) && v + j < a.valid) {
                    overlay[j] +=
                        table
                            .output_counts[std::int64_t(r.penalty_slot) * table.shard_rows + v + j];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if ((output & (1U << j)) || overlay[j]) {
                z[j] -= r.presence_penalty + r.frequency_penalty * float(overlay[j]);
            }
        }
    }
    if (r.flags & Row::kFlagHasMask) {
        const auto* mask = a.masks.words + std::int64_t(r.mask_slot + t) * a.masks.stride_words;
        const int rel    = first - a.masks.vocab_origin;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (v + j < a.valid && !(mask[(rel + j) >> 5] & (1U << ((rel + j) & 31))))
                z[j] = kEmpty;
        }
    }
    if (t < r.min_tokens_remaining) {
        for (int i = 0; i < r.num_banned_tokens; ++i) {
            const int rel = r.banned_tokens[i] - first;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (j == rel) z[j] = kEmpty;
            }
        }
    }
}

struct Stats {
    float mt, st, mu, su, draft;
    Key gumbel;
    int count;
};

__device__ Stats empty_stats() { return {kEmpty, 0, kEmpty, 0, kEmpty, 0, 0}; }

__device__ void write_stats(Summary& out, Stats s) {
    out.max_temp      = s.mt;
    out.sum_temp      = s.st;
    out.max_unit      = s.mu;
    out.sum_unit      = s.su;
    out.draft_score   = s.draft;
    out.gumbel_max    = s.gumbel ? score_from_order_key(s.gumbel) : kEmpty;
    out.gumbel_id     = s.gumbel ? id_from_order_key(s.gumbel) : -1;
    out.allowed_count = s.count;
}

__device__ Stats read_stats(const Summary& s) {
    return {s.max_temp,     s.sum_temp,
            s.max_unit,     s.sum_unit,
            s.draft_score,  s.gumbel_id >= 0 ? score_id_order_key(s.gumbel_max, s.gumbel_id) : 0,
            s.allowed_count};
}

__device__ __forceinline__ Key max_key(Key key) {
    const unsigned top = __reduce_max_sync(kFull, static_cast<unsigned>(key >> 32));
    const unsigned low = __reduce_max_sync(kFull, (key >> 32) == top ? unsigned(key) : 0U);
    return (Key(top) << 32) | low;
}

__device__ Stats warp_stats(Stats s, bool unit, bool gumbel) {
    const float mt = warp_max(s.mt);
    s.st           = warp_sum(s.st > 0 ? s.st * __expf(s.mt - mt) : 0.0f);
    s.mt           = mt;
    if (unit) {
        const float mu = warp_max(s.mu);
        s.su           = warp_sum(s.su > 0 ? s.su * __expf(s.mu - mu) : 0.0f);
        s.mu           = mu;
    }
    s.draft = warp_max(s.draft);
    if (gumbel) { s.gumbel = max_key(s.gumbel); }
    s.count = __reduce_add_sync(kFull, s.count);
    return s;
}

__device__ void block_stats(Stats s, Summary& out, bool unit, bool gumbel) {
    __shared__ Stats partial[kWarps];
    const int tid = threadIdx.x;
    s             = warp_stats(s, unit, gumbel);
    if (!(tid & 31)) { partial[tid >> 5] = s; }
    __syncthreads();
    if (tid < 32) {
        s = warp_stats(tid < kWarps ? partial[tid] : empty_stats(), unit, gumbel);
        if (!tid) { write_stats(out, s); }
    }
}

template <typename T>
__device__ __forceinline__ T sort32(T key) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int w = 2; w <= 32; w *= 2) {
#pragma unroll
        for (int delta = w / 2; delta; delta /= 2) {
            const T other       = __shfl_xor_sync(kFull, key, delta);
            const bool take_max = ((lane & delta) != 0) == ((lane & w) != 0);
            key                 = take_max ? max(key, other) : min(key, other);
        }
    }
    return key;
}

// A warp holds a 64-key descending list in two stripes. Reversing the other
// list makes a bitonic sequence. The first split discards its lower half.
struct List {
    Key first, last;

    __device__ __forceinline__ void order() {
        const int lane = threadIdx.x & 31;
        const auto a   = first;
        first          = max(a, last);
        last           = min(a, last);
#pragma unroll
        for (int d = 16; d; d /= 2) {
            const Key x = __shfl_xor_sync(kFull, first, d);
            const Key y = __shfl_xor_sync(kFull, last, d);
            first       = (lane & d) ? min(first, x) : max(first, x);
            last        = (lane & d) ? min(last, y) : max(last, y);
        }
    }

    __device__ __forceinline__ void merge(List other) {
        first = max(first, __shfl_xor_sync(kFull, other.last, 31));
        last  = max(last, __shfl_xor_sync(kFull, other.first, 31));
        order();
    }

    __device__ __forceinline__ void store(std::uint64_t* dst) const {
        const int lane = threadIdx.x & 31;
        dst[lane]      = first;
        dst[lane + 32] = last;
    }
};

__device__ __forceinline__ List load_list(const std::uint64_t* src) {
    const int lane = threadIdx.x & 31;
    return {src[lane], src[lane + 32]};
}

template <int Warps>
__device__ void combine_lists(List list, std::uint64_t* dst) {
    __shared__ std::uint64_t scratch[Warps][kCap];
    const int warp = threadIdx.x / 32;
#pragma unroll
    for (int n = Warps / 2; n; n /= 2) {
        if (warp >= n && warp < 2 * n) { list.store(scratch[warp]); }
        __syncthreads();
        if (warp < n) { list.merge(load_list(scratch[warp + n])); }
    }
    if (!warp) { list.store(dst); }
}

struct Selection {
    uint2 keys[kThreads];
    float bounds[kWarps];
    int count;
};

__device__ __forceinline__ int tile_id(int start, int item) {
    return start + int(threadIdx.x) * 8 + (item / 8) * kThreads * 8 + item % 8;
}

// A highly concentrated tile (including a vocabulary of equal scores) can exceed
// the compaction budget. Narrow its threshold by exact 8-bit radix digits, ending
// with inverted local ID to preserve the public tie order.
template <int Items>
__device__ Key crowded_threshold(const float (&z)[Items], int start) {
    __shared__ int hist[256], rank;
    __shared__ Key pivot;
    const int tid = threadIdx.x;
    if (!tid) {
        rank  = kCap;
        pivot = 0;
    }
    __syncthreads();
    Key mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        const Key prefix = pivot;
        hist[tid]        = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const auto key = score_id_order_key(z[j], tile_id(start, j));
            if ((key & mask) == prefix) { atomicAdd(&hist[(key >> shift) & 255], 1); }
        }
        __syncthreads();
        if (!tid) {
            int k = rank;
            for (int i = 255; i >= 0; --i) {
                if (k <= hist[i]) {
                    pivot |= Key(i) << shift;
                    rank = k;
                    break;
                }
                k -= hist[i];
            }
        }
        mask |= Key(255) << shift;
        __syncthreads();
    }
    return pivot;
}

template <int Items>
__device__ void select_tile(const float (&z)[Items], float high, int start, Summary& summary,
                            Stats stat, bool unit, bool gumbel) {
    auto* out = summary.keys;
    __shared__ Selection s;
    __shared__ Stats partial[kWarps];
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const Stats local = warp_stats(stat, unit, gumbel);
    if (!lane) { partial[warp] = local; }
    // Seven warps with ten lane maxima each certify at least 70 scores.
    // Ignore the weakest warp when setting a floor, to handle short last tiles.
    const float sorted = sort32(high);
    if (lane == 9) { s.bounds[warp] = sorted; }
    if (!tid) { s.count = 0; }
    __syncthreads();
    float low   = fminf(s.bounds[0], s.bounds[1]);
    float lower = fmaxf(s.bounds[0], s.bounds[1]);
#pragma unroll
    for (int i = 2; i < kWarps; ++i) {
        lower = fminf(lower, fmaxf(low, s.bounds[i]));
        low   = fminf(low, s.bounds[i]);
    }
    unsigned take = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (z[j] >= lower && z[j] != kEmpty) { take |= 1U << j; }
    }
    int offset = take ? atomicAdd(&s.count, __popc(take)) : 0;
    __syncthreads();
    int count = s.count;
    if (count > kThreads) {
        const Key threshold = crowded_threshold(z, start);
        if (!tid) { s.count = 0; }
        __syncthreads();
        take = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (score_id_order_key(z[j], tile_id(start, j)) >= threshold) { take |= 1U << j; }
        }
        offset = take ? atomicAdd(&s.count, __popc(take)) : 0;
        count  = kCap;
    }
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int dst = offset + __popc(take & ((1U << j) - 1U));
        if (take & (1U << j)) {
            s.keys[dst] = make_uint2(__float_as_uint(z[j]), tile_id(start, j));
        }
    }
    __syncthreads();
    if (warp == kWarps - 1) {
        const auto total = warp_stats(lane < kWarps ? partial[lane] : empty_stats(), unit, gumbel);
        if (!lane) { write_stats(summary, total); }
    }
    List list{};
    if (warp < kWarps / 2) {
        const int idx = warp * 64 + lane;
        auto read     = [&](int i) {
            if (i >= count) { return Key(0); }
            const auto entry = s.keys[i];
            return Key(score_id_order_key(__uint_as_float(entry.x), entry.y));
        };
        list.first = sort32<Key>(read(idx));
        list.last  = sort32<Key>(read(idx + 32));
        list.last  = __shfl_xor_sync(kFull, list.last, 31);
        list.order();
    }
    combine_lists<kWarps / 2>(list, out);
}

template <class T, int Items>
__device__ __forceinline__ void load_tile(const T* src, int start, int valid, float (&z)[Items]) {
    const int base = start + threadIdx.x * 8;
    if (!(reinterpret_cast<std::uintptr_t>(src) & 15)) {
        constexpr int vectors = 8 * sizeof(T) / 16;
        const uint4 padding   = sizeof(T) == 2
                                    ? make_uint4(0xff80ff80, 0xff80ff80, 0xff80ff80, 0xff80ff80)
                                    : make_uint4(0xff800000, 0xff800000, 0xff800000, 0xff800000);
        uint4 packs[Items * sizeof(T) / 16];
#pragma unroll
        for (int j = 0; j < Items / 8; ++j) {
            const int v = base + j * kThreads * 8;
#pragma unroll
            for (int i = 0; i < vectors; ++i) {
                packs[j * vectors + i] =
                    v + 8 <= valid ? reinterpret_cast<const uint4*>(src + v)[i] : padding;
            }
        }
        T raw[Items];
        std::memcpy(raw, packs, sizeof(raw));
#pragma unroll
        for (int j = 0; j < Items; ++j) { z[j] = float(raw[j]); }
        if (valid % 8 && start + kThreads * Items > valid) {
#pragma unroll
            for (int j = 0; j < Items; j += 8) {
                const int v = tile_id(start, j);
                if (v == valid - (valid % 8)) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        z[j + i] = v + i < valid ? float(src[v + i]) : kEmpty;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int v = tile_id(start, j);
            z[j]        = v < valid ? float(src[v]) : kEmpty;
        }
    }
}

template <int Items>
__device__ __forceinline__ unsigned presence_bits(const Vocab& a, int b, int t, int start) {
    const Row& r = a.rows[b];
    const auto* bits =
        a.penalties.output_bits + std::int64_t(r.penalty_slot) * a.penalties.shard_words;
    unsigned hits = 0;
#pragma unroll
    for (int j = 0; j < Items; j += 8) {
        const int v = tile_id(start, j);
        if (v < a.valid) { hits |= ((bits[v >> 5] >> (v & 31)) & 255U) << j; }
    }
    for (int i = 0; i < min(t, a.drafts.depth); ++i) {
        const unsigned rel = a.drafts.at(b, i) - a.begin - start;
        if (rel < kThreads * Items && ((rel >> 3) % kThreads) == threadIdx.x) {
            hits |= 1U << ((rel / (8 * kThreads)) * 8 + rel % 8);
        }
    }
    return hits;
}

__device__ __forceinline__ float exp_shift(float x, float scale) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x * scale));
    return out;
}

template <class T, int Items>
__global__ __launch_bounds__(kThreads,
                             3) void reduce_tiles(Vocab a, const int* valid, const int* pos,
                                                  const std::uint64_t* nonce, SamplePurpose purpose,
                                                  int parts, Summary* output) {
    // The 32-value tile trades registers for load parallelism. Use otherwise
    // idle shared memory for compiler temporaries on CUDA 13.
    asm volatile(".pragma \"enable_smem_spilling\";");
    const int index     = blockIdx.x;
    const int col       = index / parts;
    const int part      = index % parts;
    constexpr int tile  = kThreads * Items;
    int start           = part * tile;
    const int remainder = a.valid - (parts - 1) * tile;
    // Share a short last tile with its predecessor. Every participating warp
    // then has data for the pruning bound, including on narrow VTP shards.
    if (parts > 1 && remainder > 0 && remainder < kThreads * 8) {
        const int split = (parts - 1) * tile - kThreads * 8;
        if (part == parts - 2) { a.valid = split; }
        if (part == parts - 1) { start = split; }
    }
    const int b = col / a.width, t = col % a.width;
    const Row& r  = a.rows[b];
    const int tid = threadIdx.x;
    Summary& out  = output[index];
    if ((valid && t >= valid[b]) || start >= a.valid) {
        if (tid < kCap) { out.keys[tid] = 0; }
        if (!tid) { write_stats(out, empty_stats()); }
        return;
    }
    const bool greedy = r.is_pure_greedy_fast();
    const bool unit   = (r.flags & Row::kFlagWantLogprobs) != 0;
    const bool gumbel = r.is_unclipped_stochastic();
    const int draft   = t < a.drafts.depth ? a.drafts.at(b, t) : -1;
    const auto* src   = static_cast<const T*>(a.logits) + std::int64_t(col) * a.size;
    float z[Items];

    const int first = a.begin + start;
    Stats s         = empty_stats();
    const bool general =
        (r.flags & (Row::kFlagHasMask | Row::kFlagHasRepPen | Row::kFlagHasFreqPen)) ||
        t < r.min_tokens_remaining;
    const auto hits =
        !general && (r.flags & Row::kFlagHasOutputPen) ? presence_bits<Items>(a, b, t, start) : 0;
    load_tile(src, start, a.valid, z);
    if (general) {
#pragma unroll
        for (int j = 0; j < Items; j += 8) {
            const int v = tile_id(start, j);
            if (v < a.valid) { adjust<8>(z + j, v, a, b, t); }
        }
#pragma unroll
        for (int j = 0; j < Items; ++j) { s.count += z[j] != kEmpty; }
    } else {
        if (r.flags & Row::kFlagHasOutputPen) {
#pragma unroll
            for (int j = 0; j < Items; ++j) {
                if (hits & (1U << j)) { z[j] -= r.presence_penalty; }
            }
        }
        s.count = tid == 0 ? min(a.valid - start, kThreads * Items) : 0;
    }

    float high = kEmpty;
#pragma unroll
    for (int j = 0; j < Items; ++j) { high = fmaxf(high, z[j]); }
    if (draft >= first && draft < first + kThreads * Items) {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (draft == tile_id(first, j)) { s.draft = z[j]; }
        }
    }
    if (greedy) {
        int id = INT_MAX;
#pragma unroll
        for (int j = Items - 1; j >= 0; --j) {
            if (z[j] == high) { id = tile_id(first, j); }
        }
        __shared__ Key scratch[kWarps];
        const auto best =
            block_reduce_max_key(high == kEmpty ? 0 : score_id_order_key(high, id), scratch);
        if (tid < kCap) { out.keys[tid] = tid ? 0 : best; }
        if (draft >= first && draft < first + kThreads * Items) {
            __shared__ float values[kWarps];
            const float score = warp_max(s.draft);
            if (!(tid & 31)) { values[tid / 32] = score; }
            __syncthreads();
            if (tid < 32) { s.draft = warp_max(tid < kWarps ? values[tid] : kEmpty); }
        }
        if (!tid) { write_stats(out, s); }
        return;
    }

    const float tau = r.temperature > 0 ? r.temperature : 1.0f;
    const float inv = 1.4426950408889634f / tau;
    s.mt            = high / tau;
    const float ref = high == kEmpty ? 0.0f : high;
#pragma unroll
    for (int j = 0; j < Items; ++j) { s.st += exp_shift(z[j] - ref, inv); }
    if (unit) {
        s.mu = high;
#pragma unroll
        for (int j = 0; j < Items; ++j) { s.su += exp_shift(z[j] - ref, 1.4426950408889634f); }
    }
    if (gumbel) {
        const auto key = random_key(r.seed, nonce ? nonce[b] : 0, (pos ? pos[b] : 0) + t, purpose);
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int id = tile_id(first, j);
            if (z[j] != kEmpty) {
                const Key k = score_id_order_key(z[j] / tau + noise(key, id), id);
                s.gumbel    = max(s.gumbel, k);
            }
        }
    }
    select_tile(z, high, first, out, s, unit, gumbel);
}

__device__ void merge_mass(float& hi, float& mass, float m, float s) {
    if (s == 0) { return; }
    const float ref = fmaxf(hi, m);
    mass            = mass * __expf(hi - ref) + s * __expf(m - ref);
    hi              = ref;
}

__device__ void merge_stats(Stats& s, Stats other) {
    merge_mass(s.mt, s.st, other.mt, other.st);
    merge_mass(s.mu, s.su, other.mu, other.su);
    s.draft  = fmaxf(s.draft, other.draft);
    s.gumbel = max(s.gumbel, other.gumbel);
    s.count += other.count;
}

__global__ void merge_tiles(const Summary* parts, int n, const Row* rows, int width, Summary* dst) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
    const auto& row = rows[col / width];
    parts += std::int64_t(col) * n;
    auto& out = dst[col];
    Stats s   = tid < n ? read_stats(parts[tid]) : empty_stats();
    for (int i = tid + kThreads; i < n; i += kThreads) { merge_stats(s, read_stats(parts[i])); }
    if (row.is_pure_greedy_fast()) {
        Key best = 0;
        for (int i = tid; i < n; i += kThreads) { best = max(best, Key(parts[i].keys[0])); }
        __shared__ Key scratch[kWarps];
        best = block_reduce_max_key(best, scratch);
        if (tid < kCap) { out.keys[tid] = tid ? 0 : best; }
    } else {
        List list = warp < n ? load_list(parts[warp].keys) : List{};
        for (int i = warp + kWarps; i < n; i += kWarps) { list.merge(load_list(parts[i].keys)); }
        combine_lists<kWarps>(list, out.keys);
    }
    block_stats(s, out, row.flags & Row::kFlagWantLogprobs, row.is_unclipped_stochastic());
}

struct Check {
    int dev;
    const char* op;

    Check(const ExecutionView& exec, const char* name) : dev(exec.device_id()), op(name) {
        require(exec.valid(), "execution view");
    }

    void require(bool ok, const char* name) const {
        if (!ok) { throw std::invalid_argument(std::string(op) + ": invalid " + name); }
    }

    void tensor(const Tensor& x, DType type, const char* name, int n, int m = 1, int p = 1,
                int q = 1) const {
        check_contiguous_dtype(x, type, name, dev, op, false);
        require(x.ne[0] == n && x.ne[1] == m && x.ne[2] == p && x.ne[3] == q, name);
    }

    void optional(const Tensor& x, DType type, const char* name, int n, int m = 1) const {
        if (x.data) { tensor(x, type, name, n, m); }
    }

    Drafts drafts(const Tensor& d, int batch) const {
        if (!d.data) { return {}; }
        check_device_tensor(d, "drafts", dev, op, false);
        require(d.dtype == DType::I32 && d.ne[1] == batch && d.ne[2] == 1 && d.ne[3] == 1 &&
                    d.nb[0] == 4 && d.nb[1] % 4 == 0,
                "drafts");
        return {static_cast<const int*>(d.data), d.nb[1] / 4, d.ne[0]};
    }

    Summary* summaries(const Tensor& x, int width, int batch, int ranks) const {
        tensor(x, DType::I64, "summaries", kShardSummaryI64Words, width, batch, ranks);
        require(ranks >= 1 && ranks <= 16 && is_aligned_ptr(x.data, 16), "summaries");
        return static_cast<Summary*>(x.data);
    }

    Vocab vocab(const Tensor& x, int begin, int domain, const Row* rows,
                const ShardedPenaltyTable& table, const ShardedGrammarMaskTable& masks,
                Drafts d) const {
        require(x.dtype == DType::BF16 || x.dtype == DType::FP32, "logits dtype");
        tensor(x, x.dtype, "logits", x.ne[0], x.ne[1], x.ne[2]);
        require(begin >= 0 && domain > 0 && rows && is_aligned_ptr(rows, alignof(Row)), "rows");
        if (!table.empty()) {
            require(table.device_id == dev && table.shard_begin == begin &&
                        table.shard_rows == x.ne[0] && table.shard_words == (x.ne[0] + 31) / 32 &&
                        table.max_slots > 0,
                    "penalty table");
        }
        const int valid = std::clamp(domain - begin, 0, x.ne[0]);
        if (!masks.empty()) {
            require(masks.device_id == dev && masks.total_cols > 0 && masks.vocab_origin <= begin &&
                        masks.stride_words >= (begin + valid - masks.vocab_origin + 31) / 32,
                    "mask table");
        }
        return {x.data, rows, table, masks, d, begin, x.ne[0], valid, x.ne[1]};
    }
};

int tile_count(int size, int items) { return 1 + (size - 1) / (items * kThreads); }

} // namespace

std::size_t vocab_reduce_shards_workspace_bytes(std::int32_t size, std::int64_t columns) {
    if (size < 1 || columns < 1) {
        throw std::invalid_argument("invalid sampling workspace shape");
    }
    const auto parts = tile_count(size, 16); // FP32 is the upper bound for every batch.
    return parts == 1 ? 0 : std::size_t(parts) * columns * sizeof(Summary);
}

void vocab_reduce_shards(const Tensor& logits, std::int32_t begin, std::int32_t domain,
                         const Row* rows, const Tensor& valid, const Tensor& drafts,
                         const Tensor& positions, const Tensor& nonces, SamplePurpose purpose,
                         const ShardedPenaltyTable& table, const ShardedGrammarMaskTable& masks,
                         Tensor& out, WorkspaceArena& workspace, const ExecutionView& exec) {
    const Check c{exec, "vocab_reduce_shards"};
    const int width = logits.ne[1], batch = logits.ne[2];
    const auto a = c.vocab(logits, begin, domain, rows, table, masks, c.drafts(drafts, batch));
    c.optional(valid, DType::I32, "valid columns", batch);
    c.optional(positions, DType::I32, "positions", batch);
    c.optional(nonces, DType::U64, "step nonces", batch);
    auto* dst         = c.summaries(out, width, batch, 1);
    const auto stream = cuda_stream_of(exec);
    const int columns = batch * width;
    const auto launch = [&]<class T, int N>() {
        const int parts = tile_count(a.size, N);
        auto scope      = workspace.scope();
        auto* tmp       = dst;
        if (parts > 1) {
            const auto mem = workspace.alloc_bytes(sizeof(Summary) * parts * columns);
            c.require(is_device_memory(mem.kind) && mem.device_id == c.dev, "workspace");
            tmp = reinterpret_cast<Summary*>(mem.data);
        }
        reduce_tiles<T, N><<<parts * columns, kThreads, 0, stream>>>(
            a, static_cast<const int*>(valid.data), static_cast<const int*>(positions.data),
            static_cast<const std::uint64_t*>(nonces.data), purpose, parts, tmp);
        if (parts > 1) {
            merge_tiles<<<columns, kThreads, 0, stream>>>(tmp, parts, rows, width, dst);
        }
    };
    if (logits.dtype == DType::FP32) {
        launch.template operator()<float, 16>();
    } else if (columns < 16) {
        launch.template operator()<__nv_bfloat16, 16>();
    } else {
        launch.template operator()<__nv_bfloat16, 32>();
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

struct Output {
    int* tokens;
    int* counts;
    float* top1;
    float* sampled;
    int* ids;
    float* logprobs;
    int k;
};

struct Requests {
    const Summary* summaries;
    const Row* rows;
    const int* positions;
    const std::uint64_t* nonces;
    SamplePurpose purpose;
    const int* live;
    Drafts drafts;
    const int* ids;
    const float* q;
    const int* extents;
    int width, batch, ranks, k;
    Output out;
};

struct Column {
    int b, t, index;
    int draft, extent;
    const int* ids;
    const float* q;
    int k;
    Key seed, nonce;
    int pos;
    SamplePurpose purpose;
    bool correction;

    __device__ Key key(SamplePurpose p) const { return random_key(seed, nonce, pos, p); }

    __device__ float proposal(int id) const {
        if (!ids) { return id == draft ? 1.0f : 0.0f; }
        float mass = 0;
        for (int j = 0; j < k; ++j) {
            if (ids[j] == id) { mass += q[j]; }
        }
        return mass;
    }

    __device__ bool accepts(float p) const {
        const float qd = proposal(draft);
        return p > 0 && (p >= qd || uniform(key(SamplePurpose::SpeculativeAccept)) * qd < p);
    }
};

__device__ Column make_column(const Requests& a, int b, int t) {
    const Row& r        = a.rows[b];
    const int extent    = a.extents ? a.extents[b] : 0;
    const bool residual = t < extent || (t == extent && a.ids && t < a.drafts.depth &&
                                         (r.flags & Row::kFlagRejectAtExtent));
    const auto base     = (std::int64_t(b) * a.drafts.depth + t) * a.k;
    return {b,
            t,
            b * a.width + t,
            t < extent ? a.drafts.at(b, t) : -1,
            extent,
            residual && a.ids ? a.ids + base : nullptr,
            residual && a.q ? a.q + base : nullptr,
            a.k,
            r.seed,
            a.nonces ? a.nonces[b] : 0,
            a.positions[b] + t,
            a.purpose,
            residual};
}

struct Choice {
    int token;
    float score;
    bool accepted, tail;
};

__device__ void write_lp(const Output& out, int index, int k, Key key, float score, Stats s) {
    const int lane     = threadIdx.x & 31;
    const float offset = s.su > 0 ? logf(s.su) : 0;
    if (!lane && out.sampled) { out.sampled[index] = s.su > 0 ? (score - s.mu) - offset : kEmpty; }
    if (lane < out.k) {
        const bool valid              = key && lane < k;
        out.ids[index * out.k + lane] = valid ? id_from_order_key(key) : -1;
        out.logprobs[index * out.k + lane] =
            valid ? (score_from_order_key(key) - s.mu) - offset : kEmpty;
    }
}

__device__ float scan(float x) {
#pragma unroll
    for (int shift = 1; shift < 32; shift *= 2) {
        const float prev = __shfl_up_sync(kFull, x, shift);
        if ((threadIdx.x & 31) >= shift) { x += prev; }
    }
    return x;
}

__device__ float total(float x) { return __shfl_sync(kFull, x, 31); }

__device__ Key draw(List list, float x, float y, double u) {
    const float a     = scan(x);
    const float b     = scan(y) + total(a);
    const double goal = total(b) * u;
    const auto first  = __ballot_sync(kFull, x > 0 && goal < a);
    const auto second = __ballot_sync(kFull, y > 0 && goal < b);
    // Parallel prefix sums can differ by an ulp across a zero-weight suffix.
    // In that interval the CDF terminates at the last positive weight.
    if (!(first | second)) {
        const auto pos_x = __ballot_sync(kFull, x > 0);
        const auto pos_y = __ballot_sync(kFull, y > 0);
        return __shfl_sync(kFull, pos_y ? list.last : list.first,
                           31 - __clz(pos_y ? pos_y : pos_x));
    }
    return __shfl_sync(kFull, first ? list.first : list.last, __ffs(first ? first : second) - 1);
}

__device__ Choice winner(const Column& c, const Row& r, Stats s, List list) {
    const auto id    = id_from_order_key(s.gumbel);
    const auto exact = max_key(id_from_order_key(list.first) == id  ? list.first
                               : id_from_order_key(list.last) == id ? list.last
                                                                    : 0);
    // A winner outside the transported keys is recoverable by replaying its own noise.
    const float z =
        exact ? score_from_order_key(exact)
              : (score_from_order_key(s.gumbel) - noise(c.key(c.purpose), id)) * r.temperature;
    return {id, z, false, false};
}

__device__ Choice decide(const Column& c, const Row& r, Stats s, List list) {
    const int lane = threadIdx.x & 31;
    if (!s.count) { return {-1, kEmpty, false, false}; }
    const Key top  = __shfl_sync(kFull, list.first, 0);
    const int best = id_from_order_key(top);
    if (!(r.temperature > 0)) {
        return {best, score_from_order_key(top), c.t < c.extent && c.draft == best, false};
    }
    const bool full = r.is_unclipped_stochastic();
    if (full && !c.correction) { return winner(c, r, s, list); }
    const float high = score_from_order_key(top);
    auto weight      = [&](Key key) {
        return key ? __expf((score_from_order_key(key) - high) / r.temperature) : 0.0f;
    };
    float x = weight(list.first), y = weight(list.last);
    bool tail = false;
    if (!full) {
        const float a      = scan(x);
        const float b      = scan(y) + total(a);
        const int cap      = r.top_k > 0 ? r.top_k : INT_MAX;
        const float target = r.top_p * s.st;
        auto keep          = [&](int i, float w, float before) {
            return i == 0 || (i < cap && w >= r.min_p && (r.top_p >= 1 || before < target));
        };
        const float a_prev   = __shfl_up_sync(kFull, a, 1);
        const float b_prev   = __shfl_up_sync(kFull, b, 1);
        const float half_sum = total(a);
        const bool last      = keep(lane + 32, y, lane ? b_prev : half_sum);
        tail                 = s.count > kCap && cap > kCap && __shfl_sync(kFull, int(last), 31) &&
               (r.top_p >= 1 || total(b) < target);
        if (!keep(lane, x, a_prev)) { x = 0; }
        if (!last) { y = 0; }
    }
    // Clipped rows always normalize on retained candidates, including their
    // safe provisional result. Only unclipped rejection uses the full mass.
    const float kept = warp_sum(x + y);
    const float z    = full ? s.st : kept;
    x /= z;
    y /= z;
    if (c.correction) {
        const int ix = id_from_order_key(list.first), iy = id_from_order_key(list.last);
        if (c.t < c.extent) {
            const float p = full
                                ? __expf((s.draft - high) / r.temperature)
                                : warp_sum((ix == c.draft ? x : 0.0f) + (iy == c.draft ? y : 0.0f));
            if (c.accepts(full ? p / z : p)) { return {c.draft, s.draft, true, tail}; }
        }
        // An accepted draft or bonus needs no local correction pass.
        if (full) { tail = s.count > kCap && 1.0f - kept / s.st > 1.e-6f; }
        const float rx = fmaxf(0.0f, x - c.proposal(ix));
        const float ry = fmaxf(0.0f, y - c.proposal(iy));
        if (__any_sync(kFull, rx > 0 || ry > 0)) {
            x = rx;
            y = ry;
        } else if (full && s.gumbel && c.proposal(id_from_order_key(s.gumbel)) == 0) {
            auto result = winner(c, r, s, list);
            result.tail = tail;
            return result;
        }
    }
    const auto purpose = c.correction ? SamplePurpose::SpeculativeCorrection : c.purpose;
    const auto chosen  = draw(list, x, y, uniform(c.key(purpose)));
    return {id_from_order_key(chosen), score_from_order_key(chosen), false, tail};
}

__device__ Choice summarize(const Requests& a, const Column& c, List& list, Stats& stats) {
    const int lane    = threadIdx.x & 31;
    const auto* base  = a.summaries + c.index;
    const auto stride = a.batch * a.width;
    const auto& r     = a.rows[c.b];
    list              = load_list(base->keys);
    if (a.ranks == 1) {
        stats = read_stats(*base);
    } else {
        const auto part = lane < a.ranks ? read_stats(base[lane * stride]) : empty_stats();
        stats = warp_stats(part, r.flags & Row::kFlagWantLogprobs, r.is_unclipped_stochastic());
        for (int i = 1; i < a.ranks; ++i) { list.merge(load_list(base[i * stride].keys)); }
    }
    return decide(c, r, stats, list);
}

template <bool Verify>
__global__ void sample_columns(Requests a, std::uint8_t* flags) {
    const int b = blockIdx.x;
    const int t = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int index = b * a.width + t;
    const auto& out = a.out;
    if (a.live && !a.live[b]) {
        if (!lane) {
            out.tokens[index] = 0;
            if (flags) { flags[index] = 0; }
            if (!t && out.counts) { out.counts[b] = 0; }
            if (out.top1) { out.top1[b] = 0; }
        }
        write_lp(out, index, 0, 0, kEmpty, empty_stats());
        return;
    }
    const auto& r = a.rows[b];
    const auto c  = make_column(a, b, t);
    List list{};
    Stats s = empty_stats();
    Choice answer{0, kEmpty, false, false};
    if (t <= c.extent) { answer = summarize(a, c, list, s); }
    if (!lane && flags) { flags[index] = answer.tail; }
    int last = 0;
    if constexpr (Verify) {
        __shared__ int stop[32], terminal;
        if (!lane) { stop[t] = !answer.accepted; }
        __syncthreads();
        if (!t) {
            const unsigned failures = __ballot_sync(kFull, lane < a.width && stop[lane]);
            if (!lane) {
                terminal      = __ffs(failures) - 1;
                out.counts[b] = terminal + 1;
            }
        }
        __syncthreads();
        last = terminal;
    } else if (!lane && out.top1 && (r.flags & Row::kFlagTop1Prob)) {
        out.top1[b] = s.st > 0 ? 1.0f / s.st : 0;
    }
    if (!lane) { out.tokens[index] = t <= last ? answer.token : 0; }
    if (r.flags & Row::kFlagWantLogprobs) {
        write_lp(out, index, t <= last ? r.logprob_top_k : 0, list.first,
                 t <= last ? answer.score : kEmpty, s);
    }
}

Output check_output(const Check& c, const Tensor& tokens, const Tensor& counts, const Tensor& top1,
                    const LogprobOutputs& lp, int width, int batch) {
    if (width == 1) {
        c.tensor(tokens, DType::I32, "tokens", batch);
    } else {
        c.tensor(tokens, DType::I32, "tokens", width, batch);
        c.tensor(counts, DType::I32, "counts", batch);
    }
    c.optional(top1, DType::FP32, "top1", batch);
    if (lp.sampled_logprobs.data) {
        if (width == 1) {
            c.tensor(lp.sampled_logprobs, DType::FP32, "sampled logprobs", batch);
        } else {
            c.tensor(lp.sampled_logprobs, DType::FP32, "sampled logprobs", width, batch);
        }
    }
    int k = 0;
    if (lp.top_token_ids.data || lp.top_logprobs.data) {
        k = lp.top_token_ids.ne[0];
        c.require(k > 0 && k <= kMaxTopLogprobs, "top logprobs width");
        const int m = width == 1 ? batch : width, n = width == 1 ? 1 : batch;
        c.tensor(lp.top_token_ids, DType::I32, "top token IDs", k, m, n);
        c.tensor(lp.top_logprobs, DType::FP32, "top logprobs", k, m, n);
    }
    return {static_cast<int*>(tokens.data),
            static_cast<int*>(counts.data),
            static_cast<float*>(top1.data),
            static_cast<float*>(lp.sampled_logprobs.data),
            static_cast<int*>(lp.top_token_ids.data),
            static_cast<float*>(lp.top_logprobs.data),
            k};
}

Requests requests(const Check& c, const Tensor& summaries, const Row* rows, const Tensor& positions,
                  const Tensor& nonces, SamplePurpose purpose, const Tensor& live,
                  const Tensor& flags, const Tensor& tokens, const Tensor& counts,
                  const Tensor& top1, const LogprobOutputs& lp, const Tensor& drafts = {},
                  const Tensor& ids = {}, const Tensor& q = {}, const Tensor& extents = {}) {
    const int w = summaries.ne[1], b = summaries.ne[2], ranks = summaries.ne[3];
    c.require(rows && is_aligned_ptr(rows, alignof(Row)), "sampling rows");
    auto* src = c.summaries(summaries, w, b, ranks);
    c.tensor(positions, DType::I32, "positions", b);
    c.optional(nonces, DType::U64, "nonces", b);
    c.optional(live, DType::I32, "live rows", b);
    if (flags.data) {
        c.require(ranks == 1, "tail flags for distributed sampling");
        if (w == 1) {
            c.tensor(flags, DType::U8, "tail flags", b);
        } else {
            c.tensor(flags, DType::U8, "tail flags", w, b);
        }
    }
    const auto d = c.drafts(drafts, b);
    if (counts.data || drafts.data || extents.data) {
        c.require(w >= 2 && w <= 32 && d.depth == w - 1, "verification width");
        c.tensor(extents, DType::I32, "extents", b);
    } else {
        c.require(w == 1, "sampling width");
    }
    const int k = ids.data ? ids.ne[0] : 0;
    if (ids.data || q.data) {
        c.require(d.data && k >= 1 && k <= 64, "proposal width");
        c.tensor(ids, DType::I32, "proposal IDs", k, w - 1, b);
        c.tensor(q, DType::FP32, "proposal probabilities", k, w - 1, b);
    }
    return {src,
            rows,
            static_cast<const int*>(positions.data),
            static_cast<const std::uint64_t*>(nonces.data),
            purpose,
            static_cast<const int*>(live.data),
            d,
            static_cast<const int*>(ids.data),
            static_cast<const float*>(q.data),
            static_cast<const int*>(extents.data),
            w,
            b,
            ranks,
            k,
            check_output(c, tokens, counts, top1, lp, w, b)};
}

} // namespace

void sample_from_summaries(const Tensor& summaries, const Row* rows, const Tensor& positions,
                           const Tensor& nonces, SamplePurpose purpose, Tensor& tokens, Tensor top1,
                           const LogprobOutputs& lp, const Tensor& live, Tensor flags,
                           const ExecutionView& exec) {
    const auto a = requests({exec, "sample_from_summaries"}, summaries, rows, positions, nonces,
                            purpose, live, flags, tokens, {}, top1, lp);
    sample_columns<false>
        <<<a.batch, 32, 0, cuda_stream_of(exec)>>>(a, static_cast<std::uint8_t*>(flags.data));
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_from_summaries(const Tensor& summaries, const Row* rows, const Tensor& drafts,
                                  const Tensor& ids, const Tensor& q, const Tensor& extents,
                                  const Tensor& positions, const Tensor& nonces, Tensor& tokens,
                                  Tensor& counts, const LogprobOutputs& lp, const Tensor& live,
                                  Tensor flags, const ExecutionView& exec) {
    const auto a = requests({exec, "verify_accept_from_summaries"}, summaries, rows, positions,
                            nonces, SamplePurpose::SpeculativeBonus, live, flags, tokens, counts,
                            {}, lp, drafts, ids, q, extents);
    sample_columns<true><<<a.batch, 32 * a.width, 0, cuda_stream_of(exec)>>>(
        a, static_cast<std::uint8_t*>(flags.data));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

struct Cut {
    Key lower;
    double mass;
};

template <class T>
__device__ float tail_score(const Vocab& a, const Column& c, int v) {
    const auto* x = static_cast<const T*>(a.logits) + std::int64_t(c.index) * a.size;
    float z       = float(x[v]);
    adjust<1>(&z, v, a, c.b, c.t);
    return z;
}

__device__ double relative_mass(float z, float high, float tau) {
    return exp((static_cast<double>(z) - high) / tau);
}

__device__ bool raw_scores(const Vocab& a, const Column& c) {
    const auto& r = a.rows[c.b];
    return !(r.flags & (Row::kFlagHasMask | Row::kFlagHasOutputPen | Row::kFlagHasRepPen)) &&
           c.t >= r.min_tokens_remaining;
}

// Descend through the ordered score and then inverted token ID. With top-p each bin
// also carries probability mass. Count-only cutoffs avoid per-token FP64 atomics.
template <class T>
__device__ Cut find_cut(const Vocab& a, const Column& c, float high, Stats s) {
    const Row& r = a.rows[c.b];
    if (r.is_unclipped_stochastic()) { return {0, s.st}; }
    __shared__ int counts[256], remaining;
    __shared__ double sums[8][256];
    __shared__ Cut cut;
    __shared__ int done;
    const int tid      = threadIdx.x;
    const auto* x      = static_cast<const T*>(a.logits) + std::int64_t(c.index) * a.size;
    const bool raw     = raw_scores(a, c);
    const bool nucleus = r.top_p < 1;
    if (!tid) {
        cut       = {0, 0};
        done      = 0;
        remaining = r.top_k > 0 ? min(r.top_k, s.count) : s.count;
    }
    __syncthreads();
    const double target = nucleus ? double(r.top_p) * s.st : CUDART_INF;
    Key mask = 0, constant_digits = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        // Raw BF16 has only two significant score bytes. All IDs in a shard
        // may also share several leading bytes, so skip constant digits.
        if (sizeof(T) == 2 && raw && shift == 40) {
            if (!(cut.lower >> 63)) { constant_digits |= Key(65535) << 32; }
            shift = 24;
        }
        if (shift < 32 &&
            (unsigned(a.begin) >> shift) == (unsigned(a.begin + a.valid - 1) >> shift)) {
            constant_digits |= Key(~unsigned(a.begin)) & (Key(255) << shift);
            continue;
        }
        const Key prefix = cut.lower;
        counts[tid]      = 0;
        if (nucleus) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { sums[i][tid] = 0; }
        }
        __syncthreads();
        const auto process = [&](int v, float z) {
            const Key key = score_id_order_key(z, a.begin + v);
            if (z == kEmpty || (key & mask) != prefix) { return; }
            const int digit = int(key >> shift) & 255;
            const double weight =
                nucleus || r.min_p > 0 ? relative_mass(z, high, r.temperature) : 0;
            if (weight < r.min_p) { return; }
            const unsigned group = __match_any_sync(__activemask(), digit);
            if ((tid & 31) == __ffs(group) - 1) { atomicAdd(counts + digit, __popc(group)); }
            if (nucleus) { atomicAdd(&sums[tid & 7][digit], weight); }
        };
        if (raw && !nucleus && r.min_p <= 0) {
#pragma unroll 8
            for (int v = tid; v < a.valid; v += kThreads) {
                const Key key = score_id_order_key(float(x[v]), a.begin + v);
                if ((key & mask) == prefix) {
                    const int digit = int(key >> shift) & 255;
                    atomicAdd(counts + digit, 1);
                }
            }
        } else if (raw) {
#pragma unroll 4
            for (int v = tid; v < a.valid; v += kThreads) { process(v, float(x[v])); }
        } else {
            for (int v = tid; v < a.valid; v += kThreads) { process(v, tail_score<T>(a, c, v)); }
        }
        __syncthreads();
        if (nucleus) {
#pragma unroll
            for (int i = 1; i < 8; ++i) { sums[0][tid] += sums[i][tid]; }
            __syncthreads();
        }
        if (!tid) {
            done = 1;
            for (int digit = 255; digit >= 0; --digit) {
                const int n = counts[digit];
                if (!n) { continue; }
                const double next = cut.mass + (nucleus ? sums[0][digit] : 0);
                if (n >= remaining || next >= target) {
                    cut.lower |= Key(digit) << shift;
                    if (n == 1 || (n == remaining && next <= target)) {
                        cut.mass = next;
                    } else {
                        done = 0;
                    }
                    break;
                }
                remaining -= n;
                cut.mass = next;
            }
        }
        __syncthreads();
        mask |= Key(255) << shift;
        if (done) { break; }
    }
    const auto threshold = cut.lower | constant_digits;
    if (!nucleus && c.correction) {
        double mass = 0;
#pragma unroll 4
        for (int v = tid; v < a.valid; v += kThreads) {
            const float z = raw ? float(x[v]) : tail_score<T>(a, c, v);
            if (z != kEmpty && score_id_order_key(z, a.begin + v) >= threshold) {
                const double p = relative_mass(z, high, r.temperature);
                if (p >= r.min_p) { mass += p; }
            }
        }
        mass = warp_sum(mass);
        if (!(tid & 31)) { sums[0][tid / 32] = mass; }
        __syncthreads();
        if (tid < 32) {
            mass = warp_sum(tid < kWarps ? sums[0][tid] : 0.0);
            if (!tid) { cut.mass = mass; }
        }
        __syncthreads();
    }
    return {threshold, cut.mass};
}

template <class T>
__device__ Choice rescan(const Vocab& a, const Column& c, const Summary& summary) {
    const auto& r    = a.rows[c.b];
    const Stats s    = read_stats(summary);
    const float high = score_from_order_key(summary.keys[0]);
    const auto cut   = find_cut<T>(a, c, high, s);
    if (c.t < c.extent && s.draft != kEmpty && score_id_order_key(s.draft, c.draft) >= cut.lower) {
        const auto p = relative_mass(s.draft, high, r.temperature);
        if (p >= r.min_p && c.accepts(float(p / cut.mass))) {
            return {c.draft, s.draft, true, false};
        }
    }

    // Race only retained, positive weights. For a rejection the race is over
    // (P-Q)+, independent of the already consumed acceptance draw.
    const auto key = c.key(c.correction ? SamplePurpose::SpeculativeCorrection : c.purpose);
    Key best       = 0;
    const auto* x  = static_cast<const T*>(a.logits) + std::int64_t(c.index) * a.size;
    const bool raw = raw_scores(a, c);
    if (raw && !c.correction && r.min_p <= 0) {
#pragma unroll 8
        for (int v = threadIdx.x; v < a.valid; v += kThreads) {
            const int id  = a.begin + v;
            const float z = float(x[v]);
            if (score_id_order_key(z, id) >= cut.lower) {
                const float score = (z - high) / r.temperature + noise(key, id);
                best              = max(best, Key(score_id_order_key(score, id)));
            }
        }
    } else {
#pragma unroll 4
        for (int v = threadIdx.x; v < a.valid; v += kThreads) {
            const int id  = a.begin + v;
            const float z = raw ? float(x[v]) : tail_score<T>(a, c, v);
            if (z == kEmpty || score_id_order_key(z, id) < cut.lower) { continue; }
            const auto mass = relative_mass(z, high, r.temperature);
            if (mass < r.min_p) { continue; }
            const double weight = c.correction ? mass / cut.mass - c.proposal(id) : mass;
            if (weight > 0) {
                const auto score = float(log(weight)) + noise(key, id);
                best             = max(best, Key(score_id_order_key(score, id)));
            }
        }
    }
    __shared__ Key partial[kWarps];
    best = block_reduce_max_key(best, partial);
    if (!threadIdx.x) {
        const auto token = id_from_order_key(best ? best : summary.keys[0]);
        return {token, tail_score<T>(a, c, token - a.begin), false, false};
    }
    return {};
}

template <class T, bool Verify>
__global__ void exact_tail(Vocab vocab, Requests a, const std::uint8_t* flags) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int base = b * a.width;
    if constexpr (Verify) {
        if (!__syncthreads_or(tid < a.width && flags[base + tid])) { return; }
    } else if (!flags[b]) {
        return;
    }
    // A rescan can move the first rejection in either direction. Rebuild
    // the licensed prefix, replaying cheap unflagged decisions from summaries.
    const auto& r = a.rows[b];
    __shared__ Choice result;
    const int extent = Verify ? a.extents[b] : 0;
    for (int t = 0; t <= extent; ++t) {
        const auto c        = make_column(a, b, t);
        const auto& summary = a.summaries[c.index];
        if (flags[c.index]) {
            const auto choice = rescan<T>(vocab, c, summary);
            if (!tid) { result = choice; }
        } else if (tid < 32) {
            const auto choice = decide(c, r, read_stats(summary), load_list(summary.keys));
            if (!tid) { result = choice; }
        }
        __syncthreads();
        const bool stop = !result.accepted;
        if (!tid) {
            a.out.tokens[c.index] = result.token;
            if (Verify && stop) { a.out.counts[b] = t + 1; }
        }
        if (tid < 32 && (r.flags & Row::kFlagWantLogprobs)) {
            write_lp(a.out, c.index, r.logprob_top_k, summary.keys[tid], result.score,
                     read_stats(summary));
        }
        if (stop) {
            if (tid > t && tid < a.width) { a.out.tokens[base + tid] = 0; }
            if (Verify && tid < 32 && (r.flags & Row::kFlagWantLogprobs)) {
                for (int i = t + 1; i < a.width; ++i) {
                    write_lp(a.out, base + i, 0, 0, kEmpty, empty_stats());
                }
            }
            return;
        }
        __syncthreads();
    }
}

template <bool Verify>
void launch_tail(const Check& c, const Requests& a, const Tensor& x, int begin, int domain,
                 const ShardedPenaltyTable& table, const ShardedGrammarMaskTable& masks,
                 const Tensor& flags, const ExecutionView& exec) {
    c.require(flags.data && a.ranks == 1 && x.ne[1] == a.width && x.ne[2] == a.batch, "tail input");
    const auto v  = c.vocab(x, begin, domain, a.rows, table, masks, a.drafts);
    const auto* f = static_cast<const std::uint8_t*>(flags.data);
    if (x.dtype == DType::BF16) {
        exact_tail<__nv_bfloat16, Verify><<<a.batch, kThreads, 0, cuda_stream_of(exec)>>>(v, a, f);
    } else {
        exact_tail<float, Verify><<<a.batch, kThreads, 0, cuda_stream_of(exec)>>>(v, a, f);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void local_exact_tail_sample(const Tensor& logits, std::int32_t begin, std::int32_t domain,
                             const Row* rows, const Tensor& positions, const Tensor& nonces,
                             SamplePurpose purpose, const ShardedPenaltyTable& table,
                             const ShardedGrammarMaskTable& masks, const Tensor& summaries,
                             const Tensor& flags, Tensor& tokens, const LogprobOutputs& lp,
                             const ExecutionView& exec) {
    const Check c{exec, "local_exact_tail_sample"};
    const auto a =
        requests(c, summaries, rows, positions, nonces, purpose, {}, flags, tokens, {}, {}, lp);
    launch_tail<false>(c, a, logits, begin, domain, table, masks, flags, exec);
}

void local_exact_tail_verify(const Tensor& logits, std::int32_t begin, std::int32_t domain,
                             const Row* rows, const Tensor& drafts, const Tensor& ids,
                             const Tensor& q, const Tensor& extents, const Tensor& positions,
                             const Tensor& nonces, const ShardedPenaltyTable& table,
                             const ShardedGrammarMaskTable& masks, const Tensor& summaries,
                             const Tensor& flags, Tensor& tokens, Tensor& counts,
                             const LogprobOutputs& lp, const ExecutionView& exec) {
    const Check c{exec, "local_exact_tail_verify"};
    const auto a = requests(c, summaries, rows, positions, nonces, SamplePurpose::SpeculativeBonus,
                            {}, flags, tokens, counts, {}, lp, drafts, ids, q, extents);
    launch_tail<true>(c, a, logits, begin, domain, table, masks, flags, exec);
}

} // namespace ninfer::ops
