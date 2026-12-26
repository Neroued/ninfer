#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/sampling.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

using namespace common;

constexpr int kBlockThreads    = 256;
constexpr int kSmallTile       = 2048; // 256 * 8
constexpr int kWideTile        = 4096; // 256 * 16
constexpr int kWideTileColumns = 4;
constexpr int kColumnSlab      = 65535;
constexpr int kMergeFanInSmall = (kBlockThreads * 8) / kSamplerCandidateCap;  // 102
constexpr int kMergeFanInLarge = (kBlockThreads * 16) / kSamplerCandidateCap; // 204
constexpr int kMaxVerifyWarps  = 32;

// -----------------------------------------------------------------------------
// Counter-based SplitMix64 RNG (bit-exact with v1; CUDA Graph safe)
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                  SamplePurpose purpose, unsigned int sub = 0U) {
    unsigned long long key = seed;
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ULL));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(static_cast<std::int32_t>(purpose))) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1DULL));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0F / 16777216.0F);
}

// -----------------------------------------------------------------------------
// Online softmax mass (overflow-safe temperature-scaled difference)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float scaled_score_difference(float value, float maximum,
                                                         float temperature) {
    const float diff = value - maximum;
    if (diff == -CUDART_INF_F && isfinite(value)) {
        return static_cast<float>((static_cast<double>(value) - static_cast<double>(maximum)) /
                                  static_cast<double>(temperature));
    }
    return diff / temperature;
}

struct SoftmaxMass {
    float maximum = -std::numeric_limits<float>::infinity();
    float sum     = 0.0F;

    __device__ __forceinline__ float at_maximum(float ref, float temp) const {
        if (sum == 0.0F || maximum == ref) { return sum; }
        return sum * __expf(scaled_score_difference(maximum, ref, temp));
    }

    __device__ __forceinline__ void merge(SoftmaxMass other, float temp) {
        if (other.maximum > maximum) {
            sum     = other.sum + at_maximum(other.maximum, temp);
            maximum = other.maximum;
        } else {
            sum += other.at_maximum(maximum, temp);
        }
    }

    __device__ __forceinline__ void add(float score, float temp) {
        if (isfinite(score)) { merge({score, 1.0F}, temp); }
    }
};

__device__ __forceinline__ SoftmaxMass warp_softmax_mass(SoftmaxMass local, float temp) {
    const float maximum = warp_max(local.maximum);
    return {maximum, warp_sum(local.at_maximum(maximum, temp))};
}

template <int Threads>
__device__ SoftmaxMass block_softmax_mass(SoftmaxMass local, float temp) {
    constexpr int kWarps = Threads / 32;
    __shared__ float maxima[kWarps], sums[kWarps];
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const auto mass = warp_softmax_mass(local, temp);
    if (lane == 0) {
        maxima[warp] = mass.maximum;
        sums[warp]   = mass.sum;
    }
    __syncthreads();
    if (warp == 0) {
        const auto part = lane < kWarps ? SoftmaxMass{maxima[lane], sums[lane]} : SoftmaxMass{};
        return warp_softmax_mass(part, temp);
    }
    return {};
}

// -----------------------------------------------------------------------------
// Operand views & distribution helpers
// -----------------------------------------------------------------------------
struct TokenRow {
    const std::int32_t* data = nullptr;
    std::int64_t stride      = 1;

    __host__ __device__ TokenRow() = default;
    __host__ __device__ TokenRow(const std::int32_t* d, std::int64_t s = 1) : data(d), stride(s) {}
    __device__ __forceinline__ std::int32_t operator[](int col) const { return data[col * stride]; }
    __device__ __forceinline__ explicit operator bool() const { return data != nullptr; }
};

struct TokenRows {
    const std::int32_t* data   = nullptr;
    std::int64_t column_stride = 1;
    std::int64_t row_stride    = 0;
    int columns                = 0;

    __device__ __forceinline__ int extent(int req, int max_d) const {
        return min(max(req, 0), min(columns, max_d));
    }

    __device__ __forceinline__ TokenRow operator[](int row) const {
        return {data ? data + row * row_stride : nullptr, column_stride};
    }
};

TokenRows make_token_rows(const Tensor& t) {
    if (!t.data) { return {}; }
    return {static_cast<const std::int32_t*>(t.data), t.nb[0] / 4, t.nb[1] / 4, t.ne[0]};
}

template <class T>
struct CandidatePlane {
    const T* data              = nullptr;
    std::int64_t column_stride = 0;
    std::int64_t row_stride    = 0;

    __device__ __forceinline__ const T* at(int row, int col) const {
        return data + row * row_stride + col * column_stride;
    }
};

struct SparseProposalView {
    CandidatePlane<int> ids;
    CandidatePlane<float> q;
};

SparseProposalView make_sparse_proposal(const Tensor& ids, const Tensor& q) {
    return {{static_cast<const int*>(ids.data), ids.nb[1] / 4, ids.nb[2] / 4},
            {static_cast<const float*>(q.data), q.nb[1] / 4, q.nb[2] / 4}};
}

__host__ __device__ constexpr int tile_index_bits(unsigned v) noexcept { int b = 0; while ((v >>= 1U) != 0U) ++b; return b; }

template <class S>
__device__ __forceinline__ unsigned int sampling_bf16_tile_sort_key(__nv_bfloat16 v,
                                                                    int tile_index) {
    unsigned int bits = __bfloat16_as_ushort(v);
    if ((bits & 0x7fffU) == 0U) { bits = 0U; }
    const unsigned int ordered = (bits & 0x8000U) ? ((~bits) & 0xffffU) : (bits ^ 0x8000U);
    return (ordered << tile_index_bits(static_cast<unsigned>(S::kTile))) |
           ((static_cast<unsigned int>(S::kTile) - 1U) - static_cast<unsigned int>(tile_index));
}

template <class S>
__device__ __forceinline__ unsigned long long sampling_expand_bf16_tile_sort_key(unsigned int key,
                                                                                 int tile_start) {
    if (key == 0U) { return 0ULL; }
    const unsigned int ordered = key >> tile_index_bits(static_cast<unsigned>(S::kTile));
    const unsigned int bits    = (ordered & 0x8000U) ? (ordered ^ 0x8000U) : ((~ordered) & 0xffffU);
    const int token            = tile_start + static_cast<int>((static_cast<unsigned int>(S::kTile) - 1U)) -
                      static_cast<int>(key & (static_cast<unsigned int>(S::kTile) - 1U));
    return score_id_order_key(__uint_as_float(bits << 16), token);
}

__device__ __forceinline__ int sampling_candidate_cap(int top_k, int vocab) {
    int cap = kSamplerCandidateCap;
    if (top_k > 0 && top_k < cap) { cap = top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg, int vocab) {
    return sampling_candidate_cap(cfg.top_k, vocab);
}

__device__ __forceinline__ float sampling_penalized_logit_params(float raw, float pres, float freq,
                                                                 float rep, int count) {
    if (count > 0) {
        if (rep != 1.0F) { raw = (raw > 0.0F) ? (raw / rep) : (raw * rep); }
        raw -= pres;
    }
    if (freq != 0.0F) { raw -= freq * static_cast<float>(count); }
    return raw;
}

__device__ __forceinline__ unsigned int apply_banned_mask8(unsigned int mb, int first_token,
                                                           const std::int32_t* banned_ptr,
                                                           int num_banned) {
    if (num_banned > 0) {
        for (int k = 0; k < num_banned; ++k) {
            const int d = banned_ptr[k] - first_token;
            if (static_cast<unsigned int>(d) < 8U) { mb &= ~(1U << d); }
        }
    }
    return mb;
}

__device__ inline void sampling_finalize_support_weights(const SamplingConfig& cfg, float* prob,
                                                         int* n_support, int n) {
    if (n <= 0) {
        *n_support = 0;
        return;
    }
    float sum = 0.0F;
    for (int j = 0; j < n; ++j) { sum += prob[j]; }
    const float e0           = prob[0];
    const float min_p_thresh = (cfg.min_p > 0.0F) ? cfg.min_p * e0 : -1.0F;
    const bool top_p_active  = (cfg.top_p < 1.0F);
    const float top_p_target = cfg.top_p * sum;
    float cum                = 0.0F;
    int support              = 0;
    for (int j = 0; j < n; ++j) {
        if (min_p_thresh >= 0.0F && prob[j] < min_p_thresh) { break; }
        cum += prob[j];
        support = j + 1;
        if (top_p_active && cum >= top_p_target) { break; }
    }
    if (support == 0) { support = 1; }
    float ssum = 0.0F;
    for (int j = 0; j < support; ++j) { ssum += prob[j]; }
    const float inv = 1.0F / ssum;
    for (int j = 0; j < support; ++j) { prob[j] *= inv; }
    *n_support = support;
}

__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0F;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] != exclude) { mass += prob[j]; }
    }
    if (mass <= 0.0F) { return cand_idx[0]; }
    const float goal = u * mass;
    float acc        = 0.0F;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

// -----------------------------------------------------------------------------
// Tiled CUB threshold Top-K selection (exact parity with v1 high-bandwidth path)
// -----------------------------------------------------------------------------
template <int Tile>
struct DraftCountTile {
    static constexpr int kMaxPrefix = 255;
    unsigned int words[Tile / 4];

    __device__ void prepare(TokenRow drafts, int prefix, int begin) {
        for (int i = static_cast<int>(threadIdx.x); i < Tile / 4; i += static_cast<int>(blockDim.x)) {
            words[i] = 0U;
        }
        __syncthreads();
        for (int j = static_cast<int>(threadIdx.x); j < prefix; j += static_cast<int>(blockDim.x)) {
            const int local = drafts[j] - begin;
            if (local >= 0 && local < Tile) {
                atomicAdd(&words[local / 4], 1U << (8 * (local & 3)));
            }
        }
        __syncthreads();
    }

    __device__ __forceinline__ int count(int local) const {
        return static_cast<int>((words[local / 4] >> (8 * (local & 3))) & 255U);
    }
};

struct KeyGreater {
    template <class T>
    __device__ __forceinline__ bool operator()(T lhs, T rhs) const {
        return lhs > rhs;
    }
};

template <int Threads, int Items, class KeyType = unsigned long long>
struct ThresholdSelection {
    static constexpr int kTile = Threads * Items;
    static_assert(Threads > kSamplerCandidateCap && std::has_single_bit(unsigned(Threads)));
    static_assert(std::has_single_bit(unsigned(kTile)) && kTile <= 65536);
    using Key = KeyType;
    using MaxSort                                    = cub::BlockMergeSort<Key, Threads, 1>;
    using SmallSort                                  = cub::WarpMergeSort<Key, 1>;
    using FinalSort                                  = cub::WarpMergeSort<Key, 4>;

    struct Storage {
        union {
            typename MaxSort::TempStorage maxima;
            typename SmallSort::TempStorage small;
            typename FinalSort::TempStorage final;
            Key warp_maxima[Threads / 32];
        } sort;

        Key candidates[kSamplerCandidateCap * Items];
        Key scratch[kSamplerCandidateCap *
                    ((kSamplerCandidateCap * Items + Threads - 1) / Threads)];
        Key threshold;
        int count;
    };

    __device__ static Key threshold(Key maximum, int cap, Storage& storage) {
        Key values[1]{maximum};
        MaxSort(storage.sort.maxima).Sort(values, KeyGreater{});
        if (static_cast<int>(threadIdx.x) == cap - 1) { storage.threshold = values[0]; }
        __syncthreads();
        return storage.threshold;
    }

    __device__ static void append(Key key, Key lower, Key* output, Storage& storage) {
        const int lane       = static_cast<int>(threadIdx.x) & 31;
        const unsigned valid = __ballot_sync(0xffffffffU, key && key >= lower);
        if (valid) {
            const int leader = __ffs(static_cast<int>(valid)) - 1;
            int first        = 0;
            if (lane == leader) { first = atomicAdd(&storage.count, __popc(valid)); }
            first = __shfl_sync(0xffffffffU, first, leader);
            if (valid & (1U << lane)) {
                output[first + __popc(valid & ((1U << lane) - 1U))] = key;
            }
        }
    }

    __device__ __forceinline__ static void select_values(Key (&values)[Items], int cap, Key* output,
                                                         Storage& storage) {
        const int tid = static_cast<int>(threadIdx.x);
        Key maximum   = 0;
#pragma unroll
        for (int i = 0; i < Items; ++i) { maximum = max(maximum, values[i]); }
        if (cap == 1) {
            if constexpr (sizeof(Key) == 8) {
                maximum = block_reduce_max_key(maximum, storage.sort.warp_maxima);
            } else {
                maximum = __reduce_max_sync(0xffffffffU, maximum);
                if ((tid & 31) == 0) { storage.sort.warp_maxima[tid >> 5] = maximum; }
                __syncthreads();
                maximum = tid < Threads / 32 ? storage.sort.warp_maxima[tid] : 0;
                if (tid < 32) { maximum = __reduce_max_sync(0xffffffffU, maximum); }
            }
            if (tid == 0) { output[0] = maximum; }
            return;
        }

        Key lower = threshold(maximum, cap, storage);
        if (tid == 0) { storage.count = 0; }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; ++i) { append(values[i], lower, storage.candidates, storage); }
        __syncthreads();

        int current = 0;
        while (storage.count > 128) {
            const int count = storage.count;
            maximum         = 0;
            for (int i = tid; i < count; i += Threads) {
                maximum = max(maximum, (current ? storage.scratch : storage.candidates)[i]);
            }
            lower = threshold(maximum, cap, storage);
            if (tid == 0) { storage.count = 0; }
            __syncthreads();
            for (int first = 0; first < count; first += Threads) {
                const int idx = first + tid;
                const Key key =
                    idx < count ? (current ? storage.scratch : storage.candidates)[idx] : 0;
                append(key, lower, current ? storage.candidates : storage.scratch, storage);
            }
            __syncthreads();
            current = 1 - current;
        }

        if (tid >= 32) { return; }
        const int count = storage.count;
        if (count <= 32) {
            Key keys[1]{tid < count ? (current ? storage.scratch : storage.candidates)[tid] : 0};
            SmallSort(storage.sort.small).Sort(keys, KeyGreater{});
            if (tid < cap) { output[tid] = keys[0]; }
        } else {
            Key keys[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid * 4 + i;
                keys[i] =
                    idx < count ? (current ? storage.scratch : storage.candidates)[idx] : 0;
            }
            FinalSort(storage.sort.final).Sort(keys, KeyGreater{});
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid * 4 + i;
                if (idx < cap) { output[idx] = keys[i]; }
            }
        }
    }
};

struct SelectPlan {
    int partials = 0;
    int tile     = 0;
    std::size_t first_bytes  = 0;
    std::size_t second_bytes = 0;

    [[nodiscard]] std::size_t bytes() const noexcept { return first_bytes + second_bytes; }
};

SelectPlan plan_selection(int rows, std::int64_t columns, int cap, bool relative_lse) {
    if (rows <= 0 || columns <= 0 || (cap != 1 && cap != kSamplerCandidateCap)) {
        throw std::invalid_argument("vocabulary_candidates: invalid profile");
    }
    const std::int64_t slab_cols = std::min<std::int64_t>(columns, kColumnSlab);
    const int tile               = columns >= kWideTileColumns ? kWideTile : kSmallTile;
    const int partials           = (rows - 1) / tile + 1;
    auto bytes                   = [&](int lists) -> std::size_t {
        return (static_cast<std::size_t>(lists) * static_cast<std::size_t>(slab_cols) *
                    static_cast<std::size_t>(cap + (relative_lse ? 1 : 0)) * 8ULL +
                255ULL) &
               ~std::size_t{255};
    };
    return {
        partials,
        tile,
        partials == 1 ? 0ULL : bytes(partials),
        (cap == kSamplerCandidateCap && partials > kMergeFanInLarge)
            ? bytes(div_up(partials, kMergeFanInLarge))
            : 0ULL,
    };
}

__device__ __forceinline__ void write_mass(float sum, unsigned long long* output, bool is_final) {
    *output = __float_as_uint(is_final && sum != 0.0F ? logf(sum) : sum);
}

__device__ __forceinline__ SoftmaxMass read_mass(const unsigned long long* record, int cap) {
    return record[0] ? SoftmaxMass{score_from_order_key(record[0]),
                                   __uint_as_float(static_cast<unsigned int>(record[cap]))}
                     : SoftmaxMass{};
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* src, int avail, bool aligned16,
                                            __nv_bfloat16 (&dst)[8]) {
    if (aligned16 && avail >= 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        std::memcpy(dst, &raw, sizeof(raw));
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { dst[j] = j < avail ? src[j] : __float2bfloat16(0.0F); }
    }
}

__device__ __forceinline__ void load_f32x8(const float* src, int avail, bool aligned16,
                                           float (&dst)[8]) {
    if (aligned16 && avail >= 8) {
        const float4 lo = *reinterpret_cast<const float4*>(src);
        const float4 hi = *reinterpret_cast<const float4*>(src + 4);
        dst[0] = lo.x; dst[1] = lo.y; dst[2] = lo.z; dst[3] = lo.w;
        dst[4] = hi.x; dst[5] = hi.y; dst[6] = hi.z; dst[7] = hi.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { dst[j] = j < avail ? src[j] : 0.0F; }
    }
}

__device__ __forceinline__ void load_i32x8(const int* src, int avail, bool aligned16,
                                           int (&dst)[8]) {
    if (!src) {
#pragma unroll
        for (int j = 0; j < 8; ++j) { dst[j] = 0; }
        return;
    }
    if (aligned16 && avail >= 8) {
        const uint4 lo = *reinterpret_cast<const uint4*>(src);
        const uint4 hi = *reinterpret_cast<const uint4*>(src + 4);
        std::memcpy(dst, &lo, sizeof(lo));
        std::memcpy(dst + 4, &hi, sizeof(hi));
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { dst[j] = j < avail ? src[j] : 0; }
    }
}

// Supports both global mask (vocab_begin == 0) AND shard-local XGrammar bitset (vocab_begin == token_begin).
// Always bounds-checked against mask_stride_words * 32 so out-of-shard reads can never occur.
__device__ __forceinline__ unsigned int load_mask8(const std::uint32_t* mask_row, int first_token,
                                                   int mask_vocab_begin, int mask_stride_words,
                                                   int avail) {
    if (!mask_row) { return avail >= 8 ? 0xffU : ((1U << max(avail, 0)) - 1U); }
    const int rel      = first_token - mask_vocab_begin;
    const int max_bits = mask_stride_words * 32;
    if (rel >= 0 && (rel & 7) == 0 && avail >= 8 && (rel + 8) <= max_bits) {
        return (mask_row[rel >> 5] >> (rel & 24)) & 0xffU;
    }
    unsigned int bits = 0U;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < avail) {
            const int bit = rel + j;
            if (bit >= 0 && bit < max_bits && ((mask_row[bit >> 5] >> (bit & 31)) & 1U)) {
                bits |= (1U << j);
            }
        }
    }
    return bits;
}

// High-batch streaming BF16 candidate kernel (1..4 CTAs per row):
//   - Greedy (cap==1, !penalties): pure uint4 HBM streaming with ordered-u16 max check.
//   - Top-K (cap<=20, !penalties): bootstrap lower-bound cutoff from chunk 0, then stream
//     full vocab with warp-ballot cutoff filter (>99.5% chunks skip SMEM/sort completely!).
//   - Overflow-safe zero-duplicate rollback + full penalties/mask/RelativeLse support.
__device__ __forceinline__ unsigned int bf16_ordered_u16_nonan(unsigned int bits) {
    if ((bits & 0x7fffU) > 0x7f80U) { return 0U; }
    if ((bits & 0x7fffU) == 0U) { bits = 0U; }
    return (bits & 0x8000U) ? ((~bits) & 0xffffU) : (bits ^ 0x8000U);
}

__device__ __forceinline__ unsigned long long bf16_ord_to_key(unsigned int ord, int token) {
    if (ord == 0U || token == INT_MAX) { return 0ULL; }
    const unsigned int bits = (ord & 0x8000U) ? (ord ^ 0x8000U) : ((~ord) & 0xffffU);
    return score_id_order_key(__uint_as_float(bits << 16), token);
}

template <CandidateFormat Format>
__launch_bounds__(kBlockThreads, 4) __global__
    void streaming_candidates_bf16(const __nv_bfloat16* __restrict__ logits, int rows, int begin,
                                   int domain, const SamplingConfig* configs, const int* valid,
                                   int tokens, std::int64_t column_offset,
                                   unsigned long long* __restrict__ output, int partials,
                                   int slice_len, int capacity, bool logits_aligned, bool counts_aligned) {
    constexpr bool RelativeLse = (Format != CandidateFormat::Keys);
    constexpr bool UnitTempLse = (Format == CandidateFormat::KeysWithLogprobLse);
    const int tid              = static_cast<int>(threadIdx.x);
    const int lane             = tid & 31;
    const auto column          = column_offset + static_cast<std::int64_t>(blockIdx.y);
    const int b                = static_cast<int>(column / tokens);
    const int t                = static_cast<int>(column % tokens);
    const int partial          = static_cast<int>(blockIdx.x);
    const int record_width     = capacity + (RelativeLse ? 1 : 0);
    auto* result               = output + (static_cast<std::int64_t>(blockIdx.y) * partials + partial) *
                                    record_width;
    if (valid && t >= valid[b]) {
        if (tid < record_width) { result[tid] = 0ULL; }
        return;
    }

    const int start = partial * slice_len;
    const auto base = column * rows;
    if (start >= rows || static_cast<std::int64_t>(begin) + start >= domain) {
        if (tid < record_width) { result[tid] = 0ULL; }
        return;
    }
    const int origin     = begin + start;
    const auto remaining = static_cast<std::int64_t>(domain) - origin;
    const int available  = static_cast<int>(
        min(static_cast<std::int64_t>(min(rows - start, slice_len)), remaining));
    const auto* row_ptr       = logits + base + start;

    const SamplingConfig* cfg_ptr = configs ? (configs + b) : nullptr;
    const float cfg_temp          = cfg_ptr ? cfg_ptr->temperature : 0.0F;
    const float pres_pen          = cfg_ptr ? cfg_ptr->presence_penalty : 0.0F;
    const float freq_pen          = cfg_ptr ? cfg_ptr->frequency_penalty : 0.0F;
    const float rep_pen           = cfg_ptr ? cfg_ptr->repetition_penalty : 1.0F;
    const bool penalties          = cfg_ptr != nullptr && (pres_pen != 0.0F || freq_pen != 0.0F || rep_pen != 1.0F);
    const int sampling_cap        = (capacity == 1 || !cfg_ptr || !(cfg_temp > 0.0F))
                                        ? 1
                                        : sampling_candidate_cap(cfg_ptr->top_k, domain);
    const int lp_cap              = (UnitTempLse && capacity > 1 && cfg_ptr && cfg_ptr->logprob_top_k > 0)
                                        ? min(min(cfg_ptr->logprob_top_k, capacity), domain)
                                        : 1;
    const int cap                 = max(sampling_cap, lp_cap);
    const float temperature       = UnitTempLse ? 1.0F : ((cfg_temp > 0.0F) ? cfg_temp : 1.0F);
    const std::uint32_t* mask_row =
        (cfg_ptr && cfg_ptr->mask.words)
            ? cfg_ptr->mask.words + static_cast<std::int64_t>(t) * cfg_ptr->mask.stride
            : nullptr;
    const int mask_vb              = cfg_ptr ? cfg_ptr->mask.vocab_begin : 0;
    const int mask_stride          = cfg_ptr ? cfg_ptr->mask.stride : 0;
    const int num_banned           = (cfg_ptr && t < cfg_ptr->min_tokens_remaining) ? cfg_ptr->num_banned_tokens : 0;
    const std::int32_t* banned_ptr = num_banned > 0 ? cfg_ptr->banned_tokens : nullptr;
    const std::int32_t* token_cnts = (penalties && cfg_ptr) ? cfg_ptr->token_counts : nullptr;
    const bool simple_io           = (!penalties && mask_row == nullptr && num_banned == 0 && logits_aligned);

    using BlockSort512 = cub::BlockMergeSort<unsigned long long, kBlockThreads, 2>;
    using BlockSort256 = cub::BlockMergeSort<unsigned long long, kBlockThreads, 1>;
    __shared__ union {
        typename BlockSort512::TempStorage sort512;
        typename BlockSort256::TempStorage sort256;
        unsigned long long warp_keys[kBlockThreads / 32];
    } sort_sm;
    __shared__ unsigned long long cand_buf[512];
    __shared__ int sh_count;
    __shared__ unsigned int sh_cutoff_ord;
    __shared__ unsigned long long sh_cutoff_key;

    SoftmaxMass mass;
    constexpr int kChunkElems = kBlockThreads * 8; // 2048 elements per streaming iteration

    // -------------------------------------------------------------------------
    // Case 1: Greedy (cap == 1)
    // -------------------------------------------------------------------------
    if (cap == 1) {
        unsigned long long best_key = 0ULL;
        if (simple_io) {
            unsigned int best_ord = 0U;
            int best_tok          = INT_MAX;
            const int full_end    = available & ~7;
            const auto* vec_ptr   = reinterpret_cast<const uint4*>(row_ptr);
            for (int base_idx = tid * 8; base_idx < full_end; base_idx += kChunkElems) {
                const uint4 raw       = vec_ptr[base_idx >> 3];
                const unsigned int o0 = bf16_ordered_u16_nonan(raw.x & 0xffffU);
                const unsigned int o1 = bf16_ordered_u16_nonan(raw.x >> 16);
                const unsigned int o2 = bf16_ordered_u16_nonan(raw.y & 0xffffU);
                const unsigned int o3 = bf16_ordered_u16_nonan(raw.y >> 16);
                const unsigned int o4 = bf16_ordered_u16_nonan(raw.z & 0xffffU);
                const unsigned int o5 = bf16_ordered_u16_nonan(raw.z >> 16);
                const unsigned int o6 = bf16_ordered_u16_nonan(raw.w & 0xffffU);
                const unsigned int o7 = bf16_ordered_u16_nonan(raw.w >> 16);
                const unsigned int mx = max(max(max(o0, o1), max(o2, o3)),
                                            max(max(o4, o5), max(o6, o7)));
                if (mx > best_ord) {
                    const unsigned int os[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (os[j] > best_ord) {
                            best_ord = os[j];
                            best_tok = origin + base_idx + j;
                        }
                    }
                }
                if constexpr (RelativeLse) {
                    const float2 f0 = bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = bf16x2_bits_to_float2(raw.w);
                    mass.add(f0.x, temperature); mass.add(f0.y, temperature);
                    mass.add(f1.x, temperature); mass.add(f1.y, temperature);
                    mass.add(f2.x, temperature); mass.add(f2.y, temperature);
                    mass.add(f3.x, temperature); mass.add(f3.y, temperature);
                }
            }
            if (tid == 0 && full_end < available) {
                for (int idx = full_end; idx < available; ++idx) {
                    const unsigned int o = bf16_ordered_u16_nonan(__bfloat16_as_ushort(row_ptr[idx]));
                    if (o > best_ord) {
                        best_ord = o;
                        best_tok = origin + idx;
                    }
                    if constexpr (RelativeLse) {
                        mass.add(__bfloat162float(row_ptr[idx]), temperature);
                    }
                }
            }
            best_key = bf16_ord_to_key(best_ord, best_tok);
        } else {
            const int* counts_ptr = token_cnts ? token_cnts + origin : nullptr;
            for (int base_idx = tid * 8; base_idx < available; base_idx += kChunkElems) {
                const int avail = available - base_idx;
                __nv_bfloat16 vals[8];
                load_bf16x8(row_ptr + base_idx, avail, logits_aligned, vals);
                int cnts[8];
                if (penalties) {
                    load_i32x8(counts_ptr ? counts_ptr + base_idx : nullptr, avail, counts_aligned,
                               cnts);
                }
                const unsigned int mb = apply_banned_mask8(
                    load_mask8(mask_row, origin + base_idx, mask_vb, mask_stride, avail),
                    origin + base_idx, banned_ptr, num_banned);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (mb & (1U << j)) {
                        const int tok = origin + base_idx + j;
                        const float s = penalties
                                            ? sampling_penalized_logit_params(
                                                  __bfloat162float(vals[j]), pres_pen, freq_pen,
                                                  rep_pen, cnts[j])
                                            : __bfloat162float(vals[j]);
                        best_key      = max(best_key, static_cast<unsigned long long>(
                                                     score_id_order_key(s, tok)));
                        if constexpr (RelativeLse) { mass.add(s, temperature); }
                    }
                }
            }
        }
        best_key = block_reduce_max_key(best_key, sort_sm.warp_keys);
        if (tid == 0) { result[0] = best_key; }
        else if (tid < capacity) { result[tid] = 0ULL; }
        if constexpr (RelativeLse) {
            mass = block_softmax_mass<kBlockThreads>(mass, temperature);
            if (tid == 0) { write_mass(mass.sum, result + capacity, partials == 1); }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Case 2: Streaming Top-K (2 <= cap <= kSamplerCandidateCap)
    // -------------------------------------------------------------------------
    // Read only after all pushes have finished. Every warp must consume the
    // same snapshot before any warp can reserve or reset the next positions.
    auto snapshot_count = [&]() {
        const int n = sh_count;
        __syncthreads();
        return n;
    };
    auto compact_cand_buf = [&]() {
        const int n = min(sh_count, 512);
        unsigned long long items[2];
        items[0] = (tid < n) ? cand_buf[tid] : 0ULL;
        items[1] = (tid + kBlockThreads < n) ? cand_buf[tid + kBlockThreads] : 0ULL;
        __syncthreads();
        BlockSort512(sort_sm.sort512).Sort(items, KeyGreater{});
        __syncthreads();
        if (tid * 2 < cap) { cand_buf[tid * 2] = items[0]; }
        if (tid * 2 + 1 < cap) { cand_buf[tid * 2 + 1] = items[1]; }
        if (tid == 0) { sh_count = min(n, cap); }
        if (tid == (cap - 1) / 2) {
            const auto cutoff = (n >= cap) ? items[(cap - 1) % 2] : 0ULL;
            sh_cutoff_key     = cutoff;
            sh_cutoff_ord     = static_cast<unsigned int>(cutoff >> 48);
        }
        __syncthreads();
    };

    auto warp_push_key = [&](bool keep, unsigned long long key) {
        const unsigned mask = __ballot_sync(0xffffffffU, keep);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            int first        = 0;
            if (lane == leader) { first = atomicAdd(&sh_count, __popc(mask)); }
            first = __shfl_sync(0xffffffffU, first, leader);
            if (keep) {
                const int pos = first + __popc(mask & ((1U << lane) - 1U));
                // The reservation count includes dropped keys, so it also
                // reports overflow without a separate multi-writer flag.
                if (pos < 512) { cand_buf[pos] = key; }
            }
        }
    };

    if (tid == 0) {
        sh_count      = 0;
        sh_cutoff_key = 0ULL;
        sh_cutoff_ord = 0U;
    }
    __syncthreads();

    // Bootstrap tight lower-bound cutoff from first 4 chunks (8192 elems -> 99.75th percentile!)
    if (simple_io && available >= kChunkElems) {
        const auto* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
        const int boot_n    = min(available & ~7, kChunkElems * 4);
        unsigned int best_o = 0U;
        int best_tok        = INT_MAX;
        for (int b_idx = tid * 8; b_idx < boot_n; b_idx += kChunkElems) {
            const uint4 raw          = vec_ptr[b_idx >> 3];
            const unsigned int os[8] = {
                bf16_ordered_u16_nonan(raw.x & 0xffffU), bf16_ordered_u16_nonan(raw.x >> 16),
                bf16_ordered_u16_nonan(raw.y & 0xffffU), bf16_ordered_u16_nonan(raw.y >> 16),
                bf16_ordered_u16_nonan(raw.z & 0xffffU), bf16_ordered_u16_nonan(raw.z >> 16),
                bf16_ordered_u16_nonan(raw.w & 0xffffU), bf16_ordered_u16_nonan(raw.w >> 16),
            };
            const unsigned int mx = max(max(max(os[0], os[1]), max(os[2], os[3])),
                                        max(max(os[4], os[5]), max(os[6], os[7])));
            if (mx > best_o) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (os[j] > best_o) {
                        best_o   = os[j];
                        best_tok = origin + b_idx + j;
                    }
                }
            }
        }
        unsigned long long k1[1]{bf16_ord_to_key(best_o, best_tok)};
        BlockSort256(sort_sm.sort256).Sort(k1, KeyGreater{});
        if (tid == cap - 1) {
            sh_cutoff_key = k1[0];
            sh_cutoff_ord = static_cast<unsigned int>(k1[0] >> 48);
        }
        __syncthreads();
    }

    if (simple_io) {
        const int full_end          = available & ~7;
        const auto* vec_ptr         = reinterpret_cast<const uint4*>(row_ptr);
        constexpr int kSuperChunks  = 4;
        constexpr int kSuperElems   = kChunkElems * kSuperChunks; // 8192 elems per sync!
        for (int super_start = 0; super_start < full_end; super_start += kSuperElems) {
            const int prev_count           = snapshot_count();
            const unsigned int cut_o       = sh_cutoff_ord;
            const unsigned long long cut_k = sh_cutoff_key;
            for (int c = 0; c < kSuperChunks; ++c) {
                const int base_idx = super_start + c * kChunkElems + tid * 8;
                unsigned int os[8]{};
                unsigned int mx = 0U;
                if (base_idx < full_end) {
                    const uint4 raw = vec_ptr[base_idx >> 3];
                    os[0] = bf16_ordered_u16_nonan(raw.x & 0xffffU);
                    os[1] = bf16_ordered_u16_nonan(raw.x >> 16);
                    os[2] = bf16_ordered_u16_nonan(raw.y & 0xffffU);
                    os[3] = bf16_ordered_u16_nonan(raw.y >> 16);
                    os[4] = bf16_ordered_u16_nonan(raw.z & 0xffffU);
                    os[5] = bf16_ordered_u16_nonan(raw.z >> 16);
                    os[6] = bf16_ordered_u16_nonan(raw.w & 0xffffU);
                    os[7] = bf16_ordered_u16_nonan(raw.w >> 16);
                    mx    = max(max(max(os[0], os[1]), max(os[2], os[3])),
                                max(max(os[4], os[5]), max(os[6], os[7])));
                    if constexpr (RelativeLse) {
                        const float2 f0 = bf16x2_bits_to_float2(raw.x);
                        const float2 f1 = bf16x2_bits_to_float2(raw.y);
                        const float2 f2 = bf16x2_bits_to_float2(raw.z);
                        const float2 f3 = bf16x2_bits_to_float2(raw.w);
                        mass.add(f0.x, temperature); mass.add(f0.y, temperature);
                        mass.add(f1.x, temperature); mass.add(f1.y, temperature);
                        mass.add(f2.x, temperature); mass.add(f2.y, temperature);
                        mass.add(f3.x, temperature); mass.add(f3.y, temperature);
                    }
                }
                if (__any_sync(0xffffffffU, mx >= cut_o && mx != 0U)) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        unsigned long long key = 0ULL;
                        bool keep              = false;
                        if (os[j] >= cut_o && os[j] != 0U) {
                            key  = bf16_ord_to_key(os[j], origin + base_idx + j);
                            keep = (key >= cut_k && key != 0ULL);
                        }
                        warp_push_key(keep, key);
                    }
                }
            }
            __syncthreads();
            const int pushed = snapshot_count();
            if (pushed > 512) {
                if (tid == 0) { sh_count = prev_count; }
                __syncthreads();
                if (prev_count > cap) { compact_cand_buf(); }
                for (int c = 0; c < kSuperChunks; ++c) {
                    const int base_idx = super_start + c * kChunkElems + tid * 8;
                    unsigned int os[8]{};
                    if (base_idx < full_end) {
                        const uint4 raw = vec_ptr[base_idx >> 3];
                        os[0] = bf16_ordered_u16_nonan(raw.x & 0xffffU);
                        os[1] = bf16_ordered_u16_nonan(raw.x >> 16);
                        os[2] = bf16_ordered_u16_nonan(raw.y & 0xffffU);
                        os[3] = bf16_ordered_u16_nonan(raw.y >> 16);
                        os[4] = bf16_ordered_u16_nonan(raw.z & 0xffffU);
                        os[5] = bf16_ordered_u16_nonan(raw.z >> 16);
                        os[6] = bf16_ordered_u16_nonan(raw.w & 0xffffU);
                        os[7] = bf16_ordered_u16_nonan(raw.w >> 16);
                    }
                    for (int j = 0; j < 8; ++j) {
                        const unsigned int co       = sh_cutoff_ord;
                        const unsigned long long ck = sh_cutoff_key;
                        unsigned long long key      = 0ULL;
                        bool keep                   = false;
                        if (base_idx < full_end && os[j] >= co && os[j] != 0U) {
                            key  = bf16_ord_to_key(os[j], origin + base_idx + j);
                            keep = (key >= ck && key != 0ULL);
                        }
                        warp_push_key(keep, key);
                        __syncthreads();
                        if (snapshot_count() >= 256) { compact_cand_buf(); }
                    }
                }
            } else if (pushed >= 256) {
                compact_cand_buf();
            }
        }
        if (full_end < available) {
            const int rem          = available - full_end;
            unsigned long long key = 0ULL;
            bool keep              = false;
            if (tid < rem) {
                const int idx        = full_end + tid;
                const unsigned int o = bf16_ordered_u16_nonan(__bfloat16_as_ushort(row_ptr[idx]));
                if constexpr (RelativeLse) { mass.add(__bfloat162float(row_ptr[idx]), temperature); }
                if (o >= sh_cutoff_ord && o != 0U) {
                    key  = bf16_ord_to_key(o, origin + idx);
                    keep = (key >= sh_cutoff_key && key != 0ULL);
                }
            }
            warp_push_key(keep, key);
            __syncthreads();
        }
    } else {
        const int* counts_ptr = token_cnts ? token_cnts + origin : nullptr;
        for (int chunk_start = 0; chunk_start < available; chunk_start += kChunkElems) {
            const int prev_count = snapshot_count();
            const int base_idx   = chunk_start + tid * 8;
            const int avail      = available - base_idx;
            unsigned long long local_keys[8]{};
            unsigned long long local_max = 0ULL;
            if (avail > 0) {
                __nv_bfloat16 vals[8];
                load_bf16x8(row_ptr + base_idx, avail, logits_aligned, vals);
                int cnts[8];
                if (penalties) {
                    load_i32x8(counts_ptr ? counts_ptr + base_idx : nullptr, avail, counts_aligned,
                               cnts);
                }
                const unsigned int mb = apply_banned_mask8(
                    load_mask8(mask_row, origin + base_idx, mask_vb, mask_stride, avail),
                    origin + base_idx, banned_ptr, num_banned);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (mb & (1U << j)) {
                        const int tok = origin + base_idx + j;
                        const float s = penalties
                                            ? sampling_penalized_logit_params(
                                                  __bfloat162float(vals[j]), pres_pen, freq_pen,
                                                  rep_pen, cnts[j])
                                            : __bfloat162float(vals[j]);
                        local_keys[j] = score_id_order_key(s, tok);
                        local_max     = max(local_max, local_keys[j]);
                        if constexpr (RelativeLse) { mass.add(s, temperature); }
                    }
                }
            }
            const unsigned long long cut_k = sh_cutoff_key;
            if (__any_sync(0xffffffffU, local_max >= cut_k && local_max != 0ULL)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const bool keep = (local_keys[j] >= cut_k && local_keys[j] != 0ULL);
                    warp_push_key(keep, local_keys[j]);
                }
            }
            __syncthreads();
            const int pushed = snapshot_count();
            if (pushed > 512) {
                if (tid == 0) { sh_count = prev_count; }
                __syncthreads();
                if (prev_count > cap) { compact_cand_buf(); }
                for (int j = 0; j < 8; ++j) {
                    const bool keep = (local_keys[j] >= sh_cutoff_key && local_keys[j] != 0ULL);
                    warp_push_key(keep, local_keys[j]);
                    __syncthreads();
                    if (snapshot_count() >= 256) { compact_cand_buf(); }
                }
            } else if (pushed >= 256) {
                compact_cand_buf();
            }
        }
    }

    // Final exact sort & write top-cap keys
    compact_cand_buf();
    if (tid < cap) {
        result[tid] = (tid < sh_count) ? cand_buf[tid] : 0ULL;
    } else if (tid < capacity) {
        result[tid] = 0ULL;
    }
    if constexpr (RelativeLse) {
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) { write_mass(mass.sum, result + capacity, partials == 1); }
    }
}

// BF16 high-throughput tiled selection kernel (compact 32-bit tile keys when !penalties)
template <int Items, CandidateFormat Format, int MinBlocks>
__launch_bounds__(kBlockThreads, MinBlocks) __global__
    void threshold_partial_bf16(const __nv_bfloat16* logits, int rows, int begin, int domain,
                                const SamplingConfig* configs, const int* valid, TokenRows drafts,
                                int tokens, std::int64_t column_offset, unsigned long long* output,
                                int partials, int capacity, bool logits_aligned, bool counts_aligned) {
    static_assert(Items % 8 == 0);
    constexpr bool RelativeLse  = (Format != CandidateFormat::Keys);
    constexpr bool UnitTempLse  = (Format == CandidateFormat::KeysWithLogprobLse);
    constexpr int kTile         = kBlockThreads * Items;
    constexpr int kVecCount     = Items / 8;
    const int tid               = static_cast<int>(threadIdx.x);
    const auto column           = column_offset + static_cast<std::int64_t>(blockIdx.y);
    const int b                 = static_cast<int>(column / tokens);
    const int t                 = static_cast<int>(column % tokens);
    const int partial           = static_cast<int>(blockIdx.x);
    const int record_width      = capacity + (RelativeLse ? 1 : 0);
    auto* result                = output + (static_cast<std::int64_t>(blockIdx.y) * partials + partial) *
                                    record_width;
    if (valid && t >= valid[b]) {
        if (tid < record_width) { result[tid] = 0ULL; }
        return;
    }

    const int start      = partial * kTile;
    const auto base      = column * rows;
    const int origin     = static_cast<std::int64_t>(begin) + start < domain ? begin + start : 0;
    const auto remaining = static_cast<std::int64_t>(domain) - begin - start;
    const int available  = remaining > 0 ? static_cast<int>(min(static_cast<std::int64_t>(rows - start), remaining)) : 0;
    const auto* row_ptr  = logits + base + start;

    const SamplingConfig* cfg_ptr = configs ? (configs + b) : nullptr;
    const float cfg_temp          = cfg_ptr ? cfg_ptr->temperature : 0.0F;
    const float pres_pen          = cfg_ptr ? cfg_ptr->presence_penalty : 0.0F;
    const float freq_pen          = cfg_ptr ? cfg_ptr->frequency_penalty : 0.0F;
    const float rep_pen           = cfg_ptr ? cfg_ptr->repetition_penalty : 1.0F;
    const bool penalties          = cfg_ptr != nullptr && (pres_pen != 0.0F || freq_pen != 0.0F || rep_pen != 1.0F);
    const int sampling_cap        = (capacity == 1 || !cfg_ptr || !(cfg_temp > 0.0F))
                                        ? 1
                                        : sampling_candidate_cap(cfg_ptr->top_k, domain);
    const int lp_cap              = (UnitTempLse && capacity > 1 && cfg_ptr && cfg_ptr->logprob_top_k > 0)
                                        ? min(min(cfg_ptr->logprob_top_k, capacity), domain)
                                        : 1;
    const int cap                 = max(sampling_cap, lp_cap);
    const float temperature       = UnitTempLse ? 1.0F : ((cfg_temp > 0.0F) ? cfg_temp : 1.0F);
    const std::uint32_t* mask_row =
        (cfg_ptr && cfg_ptr->mask.words)
            ? cfg_ptr->mask.words + static_cast<std::int64_t>(t) * cfg_ptr->mask.stride
            : nullptr;
    const int mask_vb              = cfg_ptr ? cfg_ptr->mask.vocab_begin : 0;
    const int mask_stride          = cfg_ptr ? cfg_ptr->mask.stride : 0;
    const int num_banned           = (cfg_ptr && t < cfg_ptr->min_tokens_remaining) ? cfg_ptr->num_banned_tokens : 0;
    const std::int32_t* banned_ptr = num_banned > 0 ? cfg_ptr->banned_tokens : nullptr;
    const std::int32_t* token_cnts = (penalties && cfg_ptr) ? cfg_ptr->token_counts : nullptr;
    const bool no_mask             = (mask_row == nullptr && num_banned == 0);

    using Selector = ThresholdSelection<kBlockThreads, Items>;
    using Compact  = ThresholdSelection<kBlockThreads, Items, unsigned int>;

    __shared__ union {
        typename Selector::Storage wide;
        typename Compact::Storage compact;
        DraftCountTile<kTile> overlay;
        unsigned int greedy_warp_compact[kBlockThreads / 32];
        unsigned long long greedy_warp_wide[kBlockThreads / 32];
    } storage;

    __shared__ unsigned int compact_keys[kSamplerCandidateCap];
    SoftmaxMass mass;

    if (!penalties) {
        if (cap == 1) {
            unsigned int best = 0U;
            if (no_mask && logits_aligned) {
#pragma unroll
                for (int v = 0; v < kVecCount; ++v) {
                    const int chunk_base = (v * kBlockThreads + tid) * 8;
                    const int avail      = available - chunk_base;
                    if (avail >= 8) {
                        __nv_bfloat16 vals[8];
                        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + chunk_base);
                        std::memcpy(vals, &raw, sizeof(raw));
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            best = max(best, sampling_bf16_tile_sort_key<Compact>(vals[j], chunk_base + j));
                            if constexpr (RelativeLse) {
                                mass.add(__bfloat162float(vals[j]), temperature);
                            }
                        }
                    } else if (avail > 0) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < avail) {
                                const auto val = row_ptr[chunk_base + j];
                                best = max(best, sampling_bf16_tile_sort_key<Compact>(val, chunk_base + j));
                                if constexpr (RelativeLse) {
                                    mass.add(__bfloat162float(val), temperature);
                                }
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int v = 0; v < kVecCount; ++v) {
                    const int chunk_base = (v * kBlockThreads + tid) * 8;
                    const int avail      = available - chunk_base;
                    if (avail > 0) {
                        __nv_bfloat16 vals[8];
                        load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                        const unsigned int mb = apply_banned_mask8(
                            load_mask8(mask_row, origin + chunk_base, mask_vb, mask_stride, avail),
                            origin + chunk_base, banned_ptr, num_banned);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (mb & (1U << j)) {
                                best = max(best, sampling_bf16_tile_sort_key<Compact>(vals[j], chunk_base + j));
                                if constexpr (RelativeLse) {
                                    mass.add(__bfloat162float(vals[j]), temperature);
                                }
                            }
                        }
                    }
                }
            }
            best = __reduce_max_sync(0xffffffffU, best);
            if ((tid & 31) == 0) { storage.greedy_warp_compact[tid >> 5] = best; }
            __syncthreads();
            if (tid < 32) {
                best = __reduce_max_sync(
                    0xffffffffU, tid < kBlockThreads / 32 ? storage.greedy_warp_compact[tid] : 0U);
                if (tid == 0) { result[0] = sampling_expand_bf16_tile_sort_key<Compact>(best, origin); }
            }
            if (tid > 0 && tid < capacity) { result[tid] = 0ULL; }
        } else {
            unsigned int keys[Items];
            if (no_mask && logits_aligned) {
#pragma unroll
                for (int v = 0; v < kVecCount; ++v) {
                    const int chunk_base = (v * kBlockThreads + tid) * 8;
                    const int avail      = available - chunk_base;
                    if (avail >= 8) {
                        __nv_bfloat16 vals[8];
                        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + chunk_base);
                        std::memcpy(vals, &raw, sizeof(raw));
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            keys[v * 8 + j] = sampling_bf16_tile_sort_key<Compact>(vals[j], chunk_base + j);
                            if constexpr (RelativeLse) {
                                mass.add(__bfloat162float(vals[j]), temperature);
                            }
                        }
                    } else if (avail > 0) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < avail) {
                                const auto val  = row_ptr[chunk_base + j];
                                keys[v * 8 + j] = sampling_bf16_tile_sort_key<Compact>(val, chunk_base + j);
                                if constexpr (RelativeLse) {
                                    mass.add(__bfloat162float(val), temperature);
                                }
                            } else {
                                keys[v * 8 + j] = 0U;
                            }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) { keys[v * 8 + j] = 0U; }
                    }
                }
            } else {
#pragma unroll
                for (int v = 0; v < kVecCount; ++v) {
                    const int chunk_base = (v * kBlockThreads + tid) * 8;
                    const int avail      = available - chunk_base;
                    if (avail > 0) {
                        __nv_bfloat16 vals[8];
                        load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                        const unsigned int mb = apply_banned_mask8(
                            load_mask8(mask_row, origin + chunk_base, mask_vb, mask_stride, avail),
                            origin + chunk_base, banned_ptr, num_banned);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const bool ok   = (mb & (1U << j)) != 0U;
                            keys[v * 8 + j] = ok ? sampling_bf16_tile_sort_key<Compact>(vals[j], chunk_base + j) : 0U;
                            if constexpr (RelativeLse) {
                                if (ok) { mass.add(__bfloat162float(vals[j]), temperature); }
                            }
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) { keys[v * 8 + j] = 0U; }
                    }
                }
            }
            Compact::select_values(keys, cap, compact_keys, storage.compact);
            __syncthreads();
            if (tid < cap) {
                result[tid] = sampling_expand_bf16_tile_sort_key<Compact>(compact_keys[tid], origin);
            } else if (tid < capacity) {
                result[tid] = 0ULL;
            }
        }
    } else {
        const auto drafts_row       = drafts[b];
        const bool use_tile_overlay = static_cast<bool>(drafts_row) && t <= DraftCountTile<kTile>::kMaxPrefix;
        if (use_tile_overlay) { storage.overlay.prepare(drafts_row, t, origin); }
        const int* counts_ptr = token_cnts ? token_cnts + origin : nullptr;

        if (cap == 1) {
            unsigned long long best = 0ULL;
#pragma unroll
            for (int v = 0; v < kVecCount; ++v) {
                const int chunk_base = (v * kBlockThreads + tid) * 8;
                const int avail      = available - chunk_base;
                if (avail > 0) {
                    __nv_bfloat16 vals[8];
                    int cnts[8];
                    load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                    load_i32x8(counts_ptr ? counts_ptr + chunk_base : nullptr, avail,
                               counts_aligned, cnts);
                    const unsigned int mb = apply_banned_mask8(
                        load_mask8(mask_row, origin + chunk_base, mask_vb, mask_stride, avail),
                        origin + chunk_base, banned_ptr, num_banned);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (mb & (1U << j)) {
                            const int local = chunk_base + j;
                            const int token = origin + local;
                            int count       = cnts[j];
                            if (use_tile_overlay) {
                                count += storage.overlay.count(local);
                            } else if (drafts_row) {
                                for (int d = 0; d < t; ++d) { count += (drafts_row[d] == token); }
                            }
                            const float score = sampling_penalized_logit_params(
                                __bfloat162float(vals[j]), pres_pen, freq_pen, rep_pen, count);
                            best = max(best, static_cast<unsigned long long>(score_id_order_key(score, token)));
                            if constexpr (RelativeLse) { mass.add(score, temperature); }
                        }
                    }
                }
            }
            if (use_tile_overlay) { __syncthreads(); }
            best = block_reduce_max_key(best, storage.greedy_warp_wide);
            if (tid == 0) { result[0] = best; }
            else if (tid < capacity) { result[tid] = 0ULL; }
        } else {
            unsigned long long keys[Items];
#pragma unroll
            for (int v = 0; v < kVecCount; ++v) {
                const int chunk_base = (v * kBlockThreads + tid) * 8;
                const int avail      = available - chunk_base;
                if (avail > 0) {
                    __nv_bfloat16 vals[8];
                    int cnts[8];
                    load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                    load_i32x8(counts_ptr ? counts_ptr + chunk_base : nullptr, avail,
                               counts_aligned, cnts);
                    const unsigned int mb = apply_banned_mask8(
                        load_mask8(mask_row, origin + chunk_base, mask_vb, mask_stride, avail),
                        origin + chunk_base, banned_ptr, num_banned);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (mb & (1U << j)) {
                            const int local = chunk_base + j;
                            const int token = origin + local;
                            int count       = cnts[j];
                            if (use_tile_overlay) {
                                count += storage.overlay.count(local);
                            } else if (drafts_row) {
                                for (int d = 0; d < t; ++d) { count += (drafts_row[d] == token); }
                            }
                            const float score = sampling_penalized_logit_params(
                                __bfloat162float(vals[j]), pres_pen, freq_pen, rep_pen, count);
                            keys[v * 8 + j] = score_id_order_key(score, token);
                            if constexpr (RelativeLse) { mass.add(score, temperature); }
                        } else {
                            keys[v * 8 + j] = 0ULL;
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { keys[v * 8 + j] = 0ULL; }
                }
            }
            if (use_tile_overlay) { __syncthreads(); }
            Selector::select_values(keys, cap, result, storage.wide);
            if (tid >= cap && tid < capacity) { result[tid] = 0ULL; }
        }
    }

    if constexpr (RelativeLse) {
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) { write_mass(mass.sum, result + capacity, partials == 1); }
    }
}

// FP32 logits tiled selection kernel (64-bit exact FP32 score keys)
template <int Items, CandidateFormat Format, int MinBlocks>
__launch_bounds__(kBlockThreads, MinBlocks) __global__
    void threshold_partial_f32(const float* logits, int rows, int begin, int domain,
                               const SamplingConfig* configs, const int* valid, TokenRows drafts,
                               int tokens, std::int64_t column_offset, unsigned long long* output,
                               int partials, int capacity, bool logits_aligned, bool counts_aligned) {
    static_assert(Items % 8 == 0);
    constexpr bool RelativeLse = (Format != CandidateFormat::Keys);
    constexpr bool UnitTempLse = (Format == CandidateFormat::KeysWithLogprobLse);
    constexpr int kTile        = kBlockThreads * Items;
    constexpr int kVecCount    = Items / 8;
    const int tid              = static_cast<int>(threadIdx.x);
    const auto column          = column_offset + static_cast<std::int64_t>(blockIdx.y);
    const int b                = static_cast<int>(column / tokens);
    const int t                = static_cast<int>(column % tokens);
    const int partial          = static_cast<int>(blockIdx.x);
    const int record_width     = capacity + (RelativeLse ? 1 : 0);
    auto* result               = output + (static_cast<std::int64_t>(blockIdx.y) * partials + partial) *
                                   record_width;
    if (valid && t >= valid[b]) {
        if (tid < record_width) { result[tid] = 0ULL; }
        return;
    }

    const int start      = partial * kTile;
    const auto base      = column * rows;
    const int origin     = static_cast<std::int64_t>(begin) + start < domain ? begin + start : 0;
    const auto remaining = static_cast<std::int64_t>(domain) - begin - start;
    const int available  = remaining > 0 ? static_cast<int>(min(static_cast<std::int64_t>(rows - start), remaining)) : 0;
    const float* row_ptr = logits + base + start;

    const SamplingConfig* cfg_ptr = configs ? (configs + b) : nullptr;
    const float cfg_temp          = cfg_ptr ? cfg_ptr->temperature : 0.0F;
    const float pres_pen          = cfg_ptr ? cfg_ptr->presence_penalty : 0.0F;
    const float freq_pen          = cfg_ptr ? cfg_ptr->frequency_penalty : 0.0F;
    const float rep_pen           = cfg_ptr ? cfg_ptr->repetition_penalty : 1.0F;
    const bool penalties          = cfg_ptr != nullptr && (pres_pen != 0.0F || freq_pen != 0.0F || rep_pen != 1.0F);
    const int sampling_cap        = (capacity == 1 || !cfg_ptr || !(cfg_temp > 0.0F))
                                        ? 1
                                        : sampling_candidate_cap(cfg_ptr->top_k, domain);
    const int lp_cap              = (UnitTempLse && capacity > 1 && cfg_ptr && cfg_ptr->logprob_top_k > 0)
                                        ? min(min(cfg_ptr->logprob_top_k, capacity), domain)
                                        : 1;
    const int cap                 = max(sampling_cap, lp_cap);
    const float temperature       = UnitTempLse ? 1.0F : ((cfg_temp > 0.0F) ? cfg_temp : 1.0F);
    const std::uint32_t* mask_row =
        (cfg_ptr && cfg_ptr->mask.words)
            ? cfg_ptr->mask.words + static_cast<std::int64_t>(t) * cfg_ptr->mask.stride
            : nullptr;
    const int mask_vb              = cfg_ptr ? cfg_ptr->mask.vocab_begin : 0;
    const int mask_stride          = cfg_ptr ? cfg_ptr->mask.stride : 0;
    const int num_banned           = (cfg_ptr && t < cfg_ptr->min_tokens_remaining) ? cfg_ptr->num_banned_tokens : 0;
    const std::int32_t* banned_ptr = num_banned > 0 ? cfg_ptr->banned_tokens : nullptr;
    const std::int32_t* token_cnts = (penalties && cfg_ptr) ? cfg_ptr->token_counts : nullptr;

    using Selector = ThresholdSelection<kBlockThreads, Items>;
    __shared__ union {
        typename Selector::Storage wide;
        DraftCountTile<kTile> overlay;
        unsigned long long greedy_warp_wide[kBlockThreads / 32];
    } storage;

    const auto drafts_row       = drafts[b];
    const bool use_tile_overlay = penalties && static_cast<bool>(drafts_row) && t <= DraftCountTile<kTile>::kMaxPrefix;
    if (use_tile_overlay) { storage.overlay.prepare(drafts_row, t, origin); }
    const int* counts_ptr = token_cnts ? token_cnts + origin : nullptr;

    SoftmaxMass mass;
    if (cap == 1) {
        unsigned long long best = 0ULL;
#pragma unroll
        for (int v = 0; v < kVecCount; ++v) {
            const int chunk_base = (v * kBlockThreads + tid) * 8;
            const int avail      = available - chunk_base;
            if (avail > 0) {
                float vals[8];
                int cnts[8];
                load_f32x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                if (penalties) {
                    load_i32x8(counts_ptr ? counts_ptr + chunk_base : nullptr, avail,
                               counts_aligned, cnts);
                }
                const unsigned int mb = apply_banned_mask8(
                    load_mask8(mask_row, origin + chunk_base, mask_vb, mask_stride, avail),
                    origin + chunk_base, banned_ptr, num_banned);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (mb & (1U << j)) {
                        const int local = chunk_base + j;
                        const int token = origin + local;
                        float score     = vals[j];
                        if (penalties) {
                            int count = cnts[j];
                            if (use_tile_overlay) { count += storage.overlay.count(local); }
                            else if (drafts_row) {
                                for (int d = 0; d < t; ++d) { count += (drafts_row[d] == token); }
                            }
                            score = sampling_penalized_logit_params(score, pres_pen, freq_pen,
                                                                    rep_pen, count);
                        }
                        best = max(best, static_cast<unsigned long long>(score_id_order_key(score, token)));
                        if constexpr (RelativeLse) { mass.add(score, temperature); }
                    }
                }
            }
        }
        if (use_tile_overlay) { __syncthreads(); }
        best = block_reduce_max_key(best, storage.greedy_warp_wide);
        if (tid == 0) { result[0] = best; }
        else if (tid < capacity) { result[tid] = 0ULL; }
    } else {
        unsigned long long keys[Items];
#pragma unroll
        for (int v = 0; v < kVecCount; ++v) {
            const int chunk_base = (v * kBlockThreads + tid) * 8;
            const int avail      = available - chunk_base;
            if (avail > 0) {
                float vals[8];
                int cnts[8];
                load_f32x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                if (penalties) {
                    load_i32x8(counts_ptr ? counts_ptr + chunk_base : nullptr, avail,
                               counts_aligned, cnts);
                }
                const unsigned int mb = apply_banned_mask8(
                    load_mask8(mask_row, origin + chunk_base, mask_vb, mask_stride, avail),
                    origin + chunk_base, banned_ptr, num_banned);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (mb & (1U << j)) {
                        const int local = chunk_base + j;
                        const int token = origin + local;
                        float score     = vals[j];
                        if (penalties) {
                            int count = cnts[j];
                            if (use_tile_overlay) { count += storage.overlay.count(local); }
                            else if (drafts_row) {
                                for (int d = 0; d < t; ++d) { count += (drafts_row[d] == token); }
                            }
                            score = sampling_penalized_logit_params(score, pres_pen, freq_pen,
                                                                    rep_pen, count);
                        }
                        keys[v * 8 + j] = score_id_order_key(score, token);
                        if constexpr (RelativeLse) { mass.add(score, temperature); }
                    } else {
                        keys[v * 8 + j] = 0ULL;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) { keys[v * 8 + j] = 0ULL; }
            }
        }
        if (use_tile_overlay) { __syncthreads(); }
        Selector::select_values(keys, cap, result, storage.wide);
        if (tid >= cap && tid < capacity) { result[tid] = 0ULL; }
    }

    if constexpr (RelativeLse) {
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) { write_mass(mass.sum, result + capacity, partials == 1); }
    }
}

template <CandidateFormat Format>
__global__ void merge_greedy(const unsigned long long* input, unsigned long long* output,
                             int partials, const SamplingConfig* configs, const int* valid,
                             int tokens, std::int64_t column_offset) {
    constexpr bool RelativeLse = (Format != CandidateFormat::Keys);
    constexpr bool UnitTempLse = (Format == CandidateFormat::KeysWithLogprobLse);
    constexpr int width        = 1 + (RelativeLse ? 1 : 0);
    const auto* records        = input + static_cast<std::int64_t>(blockIdx.x) * partials * width;
    auto* result               = output + static_cast<std::int64_t>(blockIdx.x) * width;
    float temperature          = 1.0F;
    if (valid || (RelativeLse && !UnitTempLse && configs)) {
        const auto column = column_offset + static_cast<std::int64_t>(blockIdx.x);
        const int b       = static_cast<int>(column / tokens);
        const int t       = static_cast<int>(column % tokens);
        if (valid && t >= valid[b]) {
            if (static_cast<int>(threadIdx.x) < width) { result[threadIdx.x] = 0ULL; }
            return;
        }
        if constexpr (RelativeLse && !UnitTempLse) {
            if (configs && configs[b].temperature > 0.0F) { temperature = configs[b].temperature; }
        }
    }
    unsigned long long key = 0ULL;
    SoftmaxMass mass;
    for (int i = static_cast<int>(threadIdx.x); i < partials; i += static_cast<int>(blockDim.x)) {
        const auto* rec = records + static_cast<std::int64_t>(i) * width;
        key             = max(key, rec[0]);
        if constexpr (RelativeLse) { mass.merge(read_mass(rec, 1), temperature); }
    }
    __shared__ unsigned long long warp_keys[4];
    key = block_reduce_max_key(key, warp_keys);
    if (threadIdx.x == 0) { result[0] = key; }
    if constexpr (RelativeLse) {
        mass = block_softmax_mass<128>(mass, temperature);
        if (threadIdx.x == 0) { write_mass(mass.sum, result + 1, true); }
    }
}

template <int MergeItems, CandidateFormat Format>
__launch_bounds__(kBlockThreads, 3) __global__
    void merge_topk(const unsigned long long* input, unsigned long long* output, int lists,
                    int groups, const SamplingConfig* configs, int tokens,
                    std::int64_t column_offset, const int* valid) {
    constexpr bool RelativeLse = (Format != CandidateFormat::Keys);
    constexpr bool UnitTempLse = (Format == CandidateFormat::KeysWithLogprobLse);
    constexpr int kFanIn       = (kBlockThreads * MergeItems) / kSamplerCandidateCap;
    constexpr int width        = kSamplerCandidateCap + (RelativeLse ? 1 : 0);
    const int tid              = static_cast<int>(threadIdx.x);
    const auto column          = column_offset + static_cast<std::int64_t>(blockIdx.y);
    const int b                = static_cast<int>(column / tokens);
    auto* result               = output + (static_cast<std::int64_t>(blockIdx.y) * groups + blockIdx.x) * width;
    if (valid && static_cast<int>(column % tokens) >= valid[b]) {
        if (tid < width) { result[tid] = 0ULL; }
        return;
    }

    const int begin        = static_cast<int>(blockIdx.x) * kFanIn;
    const SamplingConfig cfg = configs ? configs[b] : SamplingConfig{};
    const int sampling_cap =
        cfg.temperature > 0.0F ? sampling_candidate_cap(cfg, kSamplerCandidateCap) : 1;
    const int lp_cap = (UnitTempLse && cfg.logprob_top_k > 0)
                           ? min(cfg.logprob_top_k, kSamplerCandidateCap)
                           : 1;
    const int cap           = max(sampling_cap, lp_cap);
    const float temperature = UnitTempLse ? 1.0F : (cfg.temperature > 0.0F ? cfg.temperature : 1.0F);
    const auto* records     = input + (static_cast<std::int64_t>(blockIdx.y) * lists + begin) * width;
    const int count         = min(lists - begin, kFanIn);

    using Selector = ThresholdSelection<kBlockThreads, MergeItems>;
    __shared__ union {
        typename Selector::Storage wide;
        unsigned long long warp_keys[kBlockThreads / 32];
    } storage;

    if (cap == 1) {
        unsigned long long best = 0ULL;
        SoftmaxMass mass;
        for (int i = tid; i < count; i += kBlockThreads) {
            const auto* rec = records + static_cast<std::int64_t>(i) * width;
            best            = max(best, rec[0]);
            if constexpr (RelativeLse) { mass.merge(read_mass(rec, kSamplerCandidateCap), temperature); }
        }
        best = block_reduce_max_key(best, storage.warp_keys);
        if (tid == 0) { result[0] = best; }
        else if (tid < kSamplerCandidateCap) { result[tid] = 0ULL; }
        if constexpr (RelativeLse) {
            mass = block_softmax_mass<kBlockThreads>(mass, temperature);
            if (tid == 0) { write_mass(mass.sum, result + kSamplerCandidateCap, groups == 1); }
        }
        return;
    }

    unsigned long long keys[MergeItems];
    const int total = count * cap;
#pragma unroll
    for (int item = 0; item < MergeItems; ++item) {
        const int idx = item * kBlockThreads + tid;
        if (idx < total) {
            const int list = idx / cap;
            const int rank = idx - list * cap;
            keys[item]     = records[static_cast<std::int64_t>(list) * width + rank];
        } else {
            keys[item] = 0ULL;
        }
    }
    Selector::select_values(keys, cap, result, storage.wide);
    if (tid >= cap && tid < kSamplerCandidateCap) { result[tid] = 0ULL; }

    if constexpr (RelativeLse) {
        SoftmaxMass mass;
        for (int i = tid; i < count; i += kBlockThreads) {
            mass.merge(read_mass(records + static_cast<std::int64_t>(i) * width, kSamplerCandidateCap),
                       temperature);
        }
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) { write_mass(mass.sum, result + kSamplerCandidateCap, groups == 1); }
    }
}

// -----------------------------------------------------------------------------
// Decision kernels: sample, accept, accept_sparse
// -----------------------------------------------------------------------------
struct Support {
    float scores[kSamplerCandidateCap];
    float probabilities[kSamplerCandidateCap];
    int ids[kSamplerCandidateCap];
    int size;
    int raw_size;
};

struct DeviceLogprobView {
    float* sampled_logprobs = nullptr;
    int* top_token_ids      = nullptr;
    float* top_logprobs     = nullptr;
    int k_lp                = 0;
};

__device__ __forceinline__ unsigned long long warp_max_key_16(unsigned long long key) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffU, key, off);
        if (other > key) { key = other; }
    }
    return key;
}

__device__ __forceinline__ float compute_unit_temp_log_z(const unsigned long long* keys, int cap,
                                                         int tokens, int batch, int ranks, int row,
                                                         int col, float global_max) {
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int width   = cap + 1;
    const auto* first = keys + (static_cast<std::int64_t>(row) * tokens + col) * width;
    if (ranks == 1) {
        const float rel_lse = __uint_as_float(static_cast<unsigned int>(first[cap]));
        return global_max + rel_lse;
    }
    float mass = 0.0F;
    if (lane < ranks) {
        const auto* rec = first + static_cast<std::int64_t>(lane) * batch * tokens * width;
        if (rec[0]) {
            const float shard_max = score_from_order_key(rec[0]);
            const float rel_lse   = __uint_as_float(static_cast<unsigned int>(rec[cap]));
            mass = expf((shard_max - global_max) + rel_lse);
        }
    }
    mass = warp_reduce_sum(mass);
    return __shfl_sync(0xffffffffU, global_max + logf(mass), 0);
}

__device__ __forceinline__ void clear_column_logprobs(int lane, const DeviceLogprobView& lp,
                                                      std::int64_t col_idx) {
    if (lane == 0 && lp.sampled_logprobs) { lp.sampled_logprobs[col_idx] = -CUDART_INF_F; }
    if (lp.top_token_ids && lane < lp.k_lp) {
        const std::int64_t off    = col_idx * lp.k_lp + lane;
        lp.top_token_ids[off]     = -1;
        lp.top_logprobs[off]      = -CUDART_INF_F;
    }
}

__device__ __forceinline__ void write_column_logprobs(int lane, const Support& s, int picked_tok,
                                                      float log_z, int cfg_lp_k,
                                                      const DeviceLogprobView& lp,
                                                      std::int64_t col_idx) {
    if (lane == 0 && lp.sampled_logprobs) {
        float picked_lp = -CUDART_INF_F;
        if (picked_tok >= 0 && s.raw_size > 0) {
            for (int j = 0; j < s.raw_size; ++j) {
                if (s.ids[j] == picked_tok) {
                    picked_lp = s.scores[j] - log_z;
                    break;
                }
            }
        }
        lp.sampled_logprobs[col_idx] = picked_lp;
    }
    if (lp.top_token_ids && lane < lp.k_lp) {
        const int valid_k      = min(min(max(cfg_lp_k, 0), lp.k_lp), s.raw_size);
        const std::int64_t off = col_idx * lp.k_lp + lane;
        if (lane < valid_k) {
            lp.top_token_ids[off] = s.ids[lane];
            lp.top_logprobs[off]  = s.scores[lane] - log_z;
        } else {
            lp.top_token_ids[off] = -1;
            lp.top_logprobs[off]  = -CUDART_INF_F;
        }
    }
}

__device__ __forceinline__ float warp_inclusive_scan(float weight) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const float earlier = __shfl_up_sync(0xffffffffU, weight, offset);
        if (lane >= offset) { weight += earlier; }
    }
    return weight;
}

template <bool RelativeLse = false, bool KeepTopLogprobs = false, bool ParallelFilter = false>
__device__ void build_distribution(const unsigned long long* input, int cap, int tokens, int batch,
                                   int ranks, int row, int col, const SamplingConfig& cfg,
                                   Support& s) {
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int width   = cap + (RelativeLse ? 1 : 0);
    const auto* first = input + (static_cast<std::int64_t>(row) * tokens + col) * width;

    const bool greedy        = !(cfg.temperature > 0.0F);
    const int sampling_limit = greedy ? 1 : sampling_candidate_cap(cfg, kSamplerCandidateCap);
    const int lp_limit =
        (KeepTopLogprobs && cfg.logprob_top_k > 0) ? min(cfg.logprob_top_k, cap) : 1;
    const int limit = min(max(sampling_limit, lp_limit), cap);

    if (limit <= 1) {
        unsigned long long best = 0ULL;
        if (ranks == 1) {
            best = first[0];
        } else {
            const auto key =
                lane < ranks ? first[static_cast<std::int64_t>(lane) * batch * tokens * width]
                             : 0ULL;
            best = warp_max_key_16(key);
        }
        if (lane == 0) {
            if (best) {
                s.size             = 1;
                s.raw_size         = 1;
                s.scores[0]        = score_from_order_key(best);
                s.ids[0]           = id_from_order_key(best);
                s.probabilities[0] = 1.0F;
            } else {
                s.size     = 0;
                s.raw_size = 0;
            }
        }
        __syncwarp();
        return;
    }

    unsigned long long lane_key = 0ULL;
    int count                   = 0;
    if (ranks <= 2) {
        auto key = lane < cap ? first[lane] : 0ULL;
        if (ranks == 2) {
            const int rev  = 31 - lane;
            const auto oth = rev < cap ? first[static_cast<std::int64_t>(batch) * tokens * width + rev] : 0ULL;
            key            = key > oth ? key : oth;
#pragma unroll
            for (int dist = 16; dist > 0; dist >>= 1) {
                const auto val = __shfl_xor_sync(0xffffffffU, key, dist);
                key            = (lane & dist) == 0 ? (key > val ? key : val)
                                                    : (key < val ? key : val);
            }
        }
        count    = __popc(__ballot_sync(0xffffffffU, lane < limit && key != 0ULL));
        lane_key = key;
        if (lane < count) {
            s.scores[lane] = score_from_order_key(key);
            s.ids[lane]    = id_from_order_key(key);
        }
        if (lane == 0) {
            s.raw_size = count;
            s.size     = count;
        }
    } else {
        const auto* list = lane < ranks
                               ? input + ((static_cast<std::int64_t>(lane) * batch + row) * tokens + col) * width
                               : nullptr;
        int cursor = 0;
        for (; count < limit; ++count) {
            const auto key       = (list && cursor < cap) ? list[cursor] : 0ULL;
            const auto high      = static_cast<unsigned int>(key >> 32);
            const auto best_high = __reduce_max_sync(0xffffffffU, high);
            const auto low       = high == best_high ? static_cast<unsigned int>(key) : 0U;
            const auto best_low  = __reduce_max_sync(0xffffffffU, low);
            const auto best      = (static_cast<unsigned long long>(best_high) << 32) | best_low;
            if (!best) { break; }
            const auto owners = __ballot_sync(0xffffffffU, key == best);
            if (lane == __ffs(static_cast<int>(owners)) - 1) { ++cursor; }
            if (lane == 0) {
                s.scores[count] = score_from_order_key(best);
                s.ids[count]    = id_from_order_key(best);
            }
        }
        if (lane == 0) {
            s.raw_size = count;
            s.size     = count;
        }
        __syncwarp();
        count = s.raw_size;
    }
    __syncwarp();
    if (!count) { return; }

    if (greedy) {
        if (lane == 0) {
            s.size             = 1;
            s.probabilities[0] = 1.0F;
        }
        __syncwarp();
        return;
    }

    const int sampling_count = min(count, sampling_limit);
    const float inv_temp     = 1.0F / cfg.temperature;
    const float max_s        = ranks <= 2
                                   ? __shfl_sync(0xffffffffU,
                                                 lane == 0 ? score_from_order_key(lane_key) : 0.0F, 0)
                                   : s.scores[0];
    const float m            = max_s * inv_temp;
    float weight             = 0;
    if (lane < sampling_count) {
        const float score = ranks <= 2 ? score_from_order_key(lane_key) : s.scores[lane];
        weight            = __expf(score * inv_temp - m);
    }
    if constexpr (ParallelFilter) {
        // The support is score-sorted: both truncations select prefixes. Compute
        // top-p against the original top-k mass before renormalizing the prefix.
        const float prefix     = warp_inclusive_scan(weight);
        const float total      = __shfl_sync(0xffffffffU, prefix, sampling_count - 1);
        const float prev       = __shfl_up_sync(0xffffffffU, prefix, 1);
        const float max_weight = __shfl_sync(0xffffffffU, weight, 0);
        const bool keep = lane == 0 || (lane < sampling_count && weight >= max_weight * cfg.min_p &&
                                        (cfg.top_p >= 1.F || prev < cfg.top_p * total));
        const int support = __popc(__ballot_sync(0xffffffffU, keep));
        const float sum   = __shfl_sync(0xffffffffU, prefix, support - 1);
        if (lane < support) { s.probabilities[lane] = weight / sum; }
        if (lane == 0) { s.size = support; }
    } else {
        if (lane < sampling_count) { s.probabilities[lane] = weight; }
        __syncwarp();
        if (lane == 0) {
            sampling_finalize_support_weights(cfg, s.probabilities, &s.size, sampling_count);
        }
    }
    __syncwarp();
}

// LseMode: 0 = Keys, 1 = KeysWithLse (top1_probabilities), 2 = KeysWithLogprobLse (DeviceLogprobView)
template <int LseMode>
__global__ void sample_kernel(const unsigned long long* keys, int cap, int batch, int ranks,
                              const SamplingConfig* configs, const int* positions, SamplePurpose purpose,
                              int* output, const int* live, float* probabilities,
                              DeviceLogprobView lp) {
    constexpr bool RelativeLse = (LseMode != 0);
    const int row              = static_cast<int>(blockIdx.x);
    const int lane             = static_cast<int>(threadIdx.x);
    if (live && !live[row]) {
        if (lane == 0) {
            output[row] = 0;
            if constexpr (LseMode == 1) { probabilities[row] = 0.0F; }
        }
        if constexpr (LseMode == 2) { clear_column_logprobs(lane, lp, row); }
        return;
    }

    if constexpr (LseMode == 2) {
        __shared__ Support s;
        const SamplingConfig cfg = configs ? configs[row] : SamplingConfig{};
        build_distribution<true, true>(keys, cap, 1, batch, ranks, row, 0, cfg, s);
        const float log_z =
            s.raw_size > 0 ? compute_unit_temp_log_z(keys, cap, 1, batch, ranks, row, 0, s.scores[0])
                           : 0.0F;
        int picked = -1;
        if (lane == 0) {
            if (s.size > 0) {
                picked = !(cfg.temperature > 0.0F)
                             ? s.ids[0]
                             : sampling_pick_from_support(
                                   s.ids, s.probabilities, s.size, -1,
                                   sampling_uniform(cfg.seed, positions[row], purpose, 0U));
            }
            output[row] = picked;
        }
        picked = __shfl_sync(0xffffffffU, picked, 0);
        write_column_logprobs(lane, s, picked, log_z, cfg.logprob_top_k, lp, row);
        return;
    }

    const int width   = cap + (RelativeLse ? 1 : 0);
    const bool greedy = !configs || !(configs[row].temperature > 0.0F);
    if (greedy) {
        if (ranks == 1) {
            if (lane == 0) {
                const auto* rec = keys + static_cast<std::int64_t>(row) * width;
                const auto best = rec[0];
                output[row]     = best ? id_from_order_key(best) : -1;
                if constexpr (LseMode == 1) {
                    probabilities[row] =
                        best ? 1.0F / __expf(__uint_as_float(static_cast<unsigned int>(rec[cap])))
                             : 0.0F;
                }
            }
            return;
        }
        const auto* rec =
            lane < ranks ? keys + (static_cast<std::int64_t>(lane) * batch + row) * width : nullptr;
        const auto rank_key = rec ? rec[0] : 0ULL;
        const auto best     = warp_max_key_16(rank_key);
        if constexpr (LseMode == 1) {
            float mass = 0.0F;
            if (best && rank_key) {
                const float offset = scaled_score_difference(score_from_order_key(rank_key),
                                                             score_from_order_key(best), 1.0F);
                mass = __expf(offset + __uint_as_float(static_cast<unsigned int>(rec[cap])));
            }
            mass = warp_reduce_sum(mass);
            if (lane == 0) { probabilities[row] = best ? 1.0F / mass : 0.0F; }
        }
        if (lane == 0) { output[row] = best ? id_from_order_key(best) : -1; }
        return;
    }

    __shared__ Support s;
    const auto cfg = configs[row];
    build_distribution<RelativeLse, false>(keys, cap, 1, batch, ranks, row, 0, cfg, s);
    if constexpr (LseMode == 1) {
        float mass = 0.0F;
        if (s.size && lane < ranks) {
            const auto* rec = keys + (static_cast<std::int64_t>(lane) * batch + row) * width;
            if (rec[0]) {
                const float offset = scaled_score_difference(score_from_order_key(rec[0]),
                                                             s.scores[0], cfg.temperature);
                mass = __expf(offset + __uint_as_float(static_cast<unsigned int>(rec[cap])));
            }
        }
        mass = warp_reduce_sum(mass);
        if (lane == 0) { probabilities[row] = s.size ? 1.0F / mass : 0.0F; }
    }
    if (lane == 0) {
        output[row] = s.size ? sampling_pick_from_support(
                                   s.ids, s.probabilities, s.size, -1,
                                   sampling_uniform(cfg.seed, positions[row], purpose, 0U))
                             : -1;
    }
}

template <bool EmitLogprobs>
__global__ void accept_kernel(const unsigned long long* keys, int cap, int drafts_count, int batch,
                              int ranks, const SamplingConfig* configs, TokenRows drafts,
                              const int* extents, const int* positions, int* licensed, int* counts,
                              const int* live, DeviceLogprobView lp) {
    const int row  = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w    = drafts_count + 1;
    if (live && !live[row]) {
        for (int c = static_cast<int>(threadIdx.x); c <= drafts_count; c += static_cast<int>(blockDim.x)) {
            licensed[static_cast<std::int64_t>(row) * w + c] = 0;
        }
        if (threadIdx.x == 0) { counts[row] = 0; }
        if constexpr (EmitLogprobs) {
            if (col < w) {
                clear_column_logprobs(lane, lp, static_cast<std::int64_t>(row) * w + col);
            }
        }
        return;
    }
    const int extent     = drafts.extent(extents[row], drafts_count);
    const int old_length = positions[row];
    const auto cfg       = configs[row];
    __shared__ Support supports[kMaxVerifyWarps];
    __shared__ int terminals[kMaxVerifyWarps];
    __shared__ int s_accepted;
    auto& s       = supports[col];
    float col_lz  = 0.0F;
    if (col <= extent) {
        build_distribution<EmitLogprobs, EmitLogprobs>(keys, cap, w, batch, ranks, row, col, cfg, s);
        if constexpr (EmitLogprobs) {
            if (s.raw_size > 0) {
                col_lz = compute_unit_temp_log_z(keys, cap, w, batch, ranks, row, col, s.scores[0]);
            }
        }
        if (lane == 0) {
            constexpr int kEmptySupport = -2;
            int terminal                = -1;
            if (!s.size) {
                terminal = kEmptySupport;
            } else {
                const int draft = col < extent ? drafts[row][col] : -1;
                if (!(cfg.temperature > 0.0F)) {
                    if (col == extent || draft != s.ids[0]) { terminal = s.ids[0]; }
                } else if (col < extent) {
                    float prob = 0.0F;
                    for (int j = 0; j < s.size; ++j) {
                        if (s.ids[j] == draft) { prob = s.probabilities[j]; }
                    }
                    const float u = sampling_uniform(cfg.seed, old_length + col + 1,
                                                     SamplePurpose::SpeculativeAccept, 0U);
                    if (!(u < prob)) {
                        terminal = sampling_pick_from_support(
                            s.ids, s.probabilities, s.size, draft,
                            sampling_uniform(cfg.seed, old_length + col + 1,
                                             SamplePurpose::SpeculativeCorrection, 0U));
                    }
                } else {
                    terminal = sampling_pick_from_support(
                        s.ids, s.probabilities, s.size, -1,
                        sampling_uniform(cfg.seed, old_length + col + 1,
                                         SamplePurpose::SpeculativeBonus, 0U));
                }
            }
            terminals[col] = terminal;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        constexpr int kEmptySupport = -2;
        int accepted                = 0;
        while (accepted < extent && terminals[accepted] == -1) { ++accepted; }
        const bool empty_hit = (terminals[accepted] == kEmptySupport);
        int* row_tok         = licensed + static_cast<std::int64_t>(row) * w;
        for (int i = 0; i <= drafts_count; ++i) {
            if (i < accepted) {
                row_tok[i] = drafts[row][i];
            } else if (i == accepted) {
                row_tok[i] = empty_hit ? -1 : terminals[accepted];
            } else {
                row_tok[i] = 0;
            }
        }
        counts[row] = empty_hit ? accepted : (accepted + 1);
        s_accepted  = empty_hit ? (accepted - 1) : accepted;
    }
    if constexpr (EmitLogprobs) {
        __syncthreads();
        const int accepted       = s_accepted;
        const std::int64_t c_idx = static_cast<std::int64_t>(row) * w + col;
        if (col <= accepted) {
            const int picked = licensed[c_idx];
            write_column_logprobs(lane, s, picked, col_lz, cfg.logprob_top_k, lp, c_idx);
        } else if (col < w) {
            clear_column_logprobs(lane, lp, c_idx);
        }
    }
}

// The exact verifier has its own full-width counter domain. Keep the mapping in
// sync with reference_exact_uniform_f64, including the 53 random mantissa bits.
__device__ double exact_uniform(unsigned long long seed, unsigned long long nonce, int pos,
                                SamplePurpose purpose) {
    auto key = sampling_splitmix64(seed ^ (nonce * 0xD6E8FEB86659FD93ULL));
    key      = sampling_splitmix64(key ^ static_cast<unsigned>(pos));
    key      = sampling_splitmix64(key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(static_cast<std::int32_t>(purpose))) << 32));
    return static_cast<double>(key >> 11) * 0x1p-53;
}

// Each lane owns one target token. Traverse Q in warp-sized chunks so the proposal
// width is independent of the target cap. Empty proposal entries carry id -1.
__device__ float exact_proposal_mass(SparseProposalView proposal, int row, int col, int width,
                                     int token) {
    const int lane = threadIdx.x & 31;
    float mass     = 0.0F;
    auto match     = [&](int id, float q, int j) {
        const int other  = __shfl_sync(0xffffffffU, id, j);
        const float prob = __shfl_sync(0xffffffffU, q, j);
        if (token == other) { mass += prob; }
    };
    // The usual proposal fits in one warp. Keep the same order of additions
    // as the chunked path, including repeated IDs.
    if (width == kSamplerCandidateCap) {
        const int id  = lane < width ? proposal.ids.at(row, col)[lane] : -1;
        const float q = id >= 0 ? proposal.q.at(row, col)[lane] : 0.0F;
#pragma unroll
        for (int j = 0; j < kSamplerCandidateCap; ++j) { match(id, q, j); }
        return mass;
    }
    for (int start = 0; start < width; start += 32) {
        const int i   = start + lane;
        const int id  = i < width ? proposal.ids.at(row, col)[i] : -1;
        const float q = id >= 0 ? proposal.q.at(row, col)[i] : 0.0F;
#pragma unroll 4
        for (int j = 0; j < min(32, width - start); ++j) { match(id, q, j); }
    }
    return mass;
}

// Use token order for the CDF, independent of shard placement or score order.
__device__ int exact_draw(int token, float weight, double uniform) {
    double cdf = 0.0, total = 0.0;
#pragma unroll
    for (int i = 0; i < kSamplerCandidateCap; ++i) {
        const int id  = __shfl_sync(0xffffffffU, token, i);
        const float p = __shfl_sync(0xffffffffU, weight, i);
        total += p;
        if (id <= token) { cdf += p; }
    }
    const int hit = weight > 0 && uniform * total < cdf ? token : INT_MAX;
    return __reduce_min_sync(0xffffffffU, hit);
}

template <bool EmitLogprobs, bool Exact = false>
__global__ void accept_sparse_kernel(const unsigned long long* keys, int cap, int d, int batch,
                                     int ranks, const SamplingConfig* configs, TokenRows drafts,
                                     SparseProposalView proposal, const int* extents,
                                     const int* positions, int* licensed, int* counts,
                                     const int* live, DeviceLogprobView lp, int proposal_width,
                                     const std::uint64_t* nonces) {
    const int row  = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w    = d + 1;
    if (live && !live[row]) {
        for (int i = static_cast<int>(threadIdx.x); i <= d; i += static_cast<int>(blockDim.x)) {
            licensed[static_cast<std::int64_t>(row) * w + i] = 0;
        }
        if (threadIdx.x == 0) { counts[row] = 0; }
        if constexpr (EmitLogprobs) {
            if (col < w) {
                clear_column_logprobs(lane, lp, static_cast<std::int64_t>(row) * w + col);
            }
        }
        return;
    }
    const int extent   = drafts.extent(extents[row], d);
    const int position = positions[row];
    const auto cfg     = configs[row];
    __shared__ Support supports[kMaxVerifyWarps];
    __shared__ int rejected[kMaxVerifyWarps], terminal[kMaxVerifyWarps];
    __shared__ int s_accepted;
    float col_lz = 0.0F;
    if (col <= extent) {
        auto& s = supports[col];
        build_distribution<EmitLogprobs, EmitLogprobs, Exact>(keys, cap, w, batch, ranks, row, col, cfg, s);
        if constexpr (EmitLogprobs) {
            if (s.raw_size > 0) {
                col_lz = compute_unit_temp_log_z(keys, cap, w, batch, ranks, row, col, s.scores[0]);
            }
        }
        if (!s.size) {
            if (lane == 0) {
                rejected[col] = 2;
                terminal[col] = -1;
            }
        } else {
            const int draft = col < extent ? drafts[row][col] : -1;
            bool reject     = false;
            int selected    = s.ids[0];
            if (!(cfg.temperature > 0.0F)) {
                reject = (col < extent && draft != selected);
            } else if constexpr (Exact) {
                const int token  = lane < s.size ? s.ids[lane] : INT_MAX;
                const float p    = lane < s.size ? s.probabilities[lane] : 0.0F;
                const auto nonce = nonces ? nonces[row] : 0ULL;
                float weight     = p;
                if (col < extent) {
                    const float q  = exact_proposal_mass(proposal, row, col, proposal_width, token);
                    const double u = exact_uniform(cfg.seed, nonce, position + col,
                                                   SamplePurpose::SpeculativeAccept);
                    // A draft outside the filtered target support cannot be accepted.
                    const bool accept = token == draft && p > 0.0F && (p >= q || u * q < p);
                    reject            = !__any_sync(0xffffffffU, accept);
                    weight            = fmaxf(0.0F, p - q);
                    if (!__any_sync(0xffffffffU, weight > 0.0F)) { weight = p; }
                }
                if (reject || col == extent) {
                    const auto purpose = reject ? SamplePurpose::SpeculativeCorrection
                                                : SamplePurpose::SpeculativeBonus;
                    selected           = exact_draw(token, weight,
                                                    exact_uniform(cfg.seed, nonce, position + col, purpose));
                }
            } else {
                const int token = lane < s.size ? s.ids[lane] : INT_MAX;
                float weight    = lane < s.size ? s.probabilities[lane] : 0.0F;
                // Grammar truncation leaves Q at the last reachable column, with no
                // eligible draft. Share the ordinary rejection residual and RNG stream.
                if (col < extent || cfg.reject_at_extent) {
                    const float own_q = lane < 16 ? proposal.q.at(row, col)[lane] : 0.0F;
                    const int own_id  = own_q > 0.0F ? proposal.ids.at(row, col)[lane] : INT_MAX;
                    const float pd    = warp_sum(token == draft ? weight : 0.0F);
                    const float qd    = warp_sum(own_id == draft ? own_q : 0.0F);
                    const float u     = sampling_uniform(cfg.seed, position + col + 1,
                                                         SamplePurpose::SpeculativeAccept, 0U);
                    reject            = col == extent || !(pd >= qd || u * qd < pd);
                    if (reject) {
                        float qt = 0.0F;
#pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            const int id  = __shfl_sync(0xffffffffU, own_id, c);
                            const float p = __shfl_sync(0xffffffffU, own_q, c);
                            if (token == id) { qt = p; }
                        }
                        weight = fmaxf(weight - qt, 0.0F);
                    }
                }
                if (reject || col == extent) {
                    float cdf  = warp_inclusive_scan(weight);
                    float mass = __shfl_sync(0xffffffffU, cdf, 31);
                    if (!(mass > 0.0F)) {
                        weight = lane < s.size ? s.probabilities[lane] : 0.0F;
                        cdf    = warp_inclusive_scan(weight);
                        mass   = __shfl_sync(0xffffffffU, cdf, 31);
                    }
                    const SamplePurpose purpose =
                        reject ? SamplePurpose::SpeculativeCorrection : SamplePurpose::SpeculativeBonus;
                    const float goal =
                        sampling_uniform(cfg.seed, position + col + 1, purpose, 0U) * mass;
                    const unsigned positive = __ballot_sync(0xffffffffU, weight > 0.0F);
                    const unsigned hits     = __ballot_sync(0xffffffffU, weight > 0.0F && goal < cdf);
                    const int pick          = hits ? (__ffs(static_cast<int>(hits)) - 1)
                                                   : (31 - __clz(static_cast<int>(positive)));
                    selected                = __shfl_sync(0xffffffffU, token, pick);
                }
            }
            if (lane == 0) {
                rejected[col] = reject ? 1 : 0;
                terminal[col] = selected;
            }
        }
    }
    __syncthreads();
    if (col == 0) {
        const unsigned failures = __ballot_sync(0xffffffffU, lane < extent && rejected[lane] != 0);
        const int accepted      = failures ? (__ffs(static_cast<int>(failures)) - 1) : extent;
        const bool empty_hit    = (rejected[accepted] == 2);
        if (lane <= d) {
            licensed[static_cast<std::int64_t>(row) * w + lane] =
                lane < accepted ? drafts[row][lane]
                                : (lane == accepted ? (empty_hit ? -1 : terminal[accepted]) : 0);
        }
        if (lane == 0) {
            counts[row] = empty_hit ? accepted : (accepted + 1);
            s_accepted  = empty_hit ? (accepted - 1) : accepted;
        }
    }
    if constexpr (EmitLogprobs) {
        __syncthreads();
        const int accepted       = s_accepted;
        const std::int64_t c_idx = static_cast<std::int64_t>(row) * w + col;
        if (col <= accepted) {
            const int picked = licensed[c_idx];
            write_column_logprobs(lane, supports[col], picked, col_lz, cfg.logprob_top_k, lp, c_idx);
        } else if (col < w) {
            clear_column_logprobs(lane, lp, c_idx);
        }
    }
}

// -----------------------------------------------------------------------------
// DFlash2 candidate_selector_path (one warp per candidate, R = 1..16)
// -----------------------------------------------------------------------------
constexpr int kPathCands = kSparseSpeculativeCandidates; // 16
constexpr int kPathRank  = 256;

__device__ void merge_gathered_16(const unsigned long long* keys, int steps, int batch, int ranks,
                                  int row, int step, int* out_ids, float* out_unary,
                                  int* global_merged_ids) {
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const auto col       = static_cast<std::int64_t>(row) * steps + step;
    const auto rank_span = static_cast<std::int64_t>(batch) * steps * kPathCands;
    unsigned long long key = 0ULL;

    if (ranks == 1) {
        if (lane < kPathCands) { key = keys[col * kPathCands + lane]; }
    } else if (ranks == 2) {
        key             = lane < kPathCands ? keys[col * kPathCands + lane] : 0ULL;
        const int rev   = 31 - lane;
        const auto oth  = rev < kPathCands ? keys[rank_span + col * kPathCands + rev] : 0ULL;
        key             = key > oth ? key : oth;
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) {
            const auto val = __shfl_xor_sync(0xffffffffU, key, dist);
            key            = (lane & dist) == 0 ? (key > val ? key : val)
                                                : (key < val ? key : val);
        }
    } else {
        const auto* list = lane < ranks
                               ? keys + static_cast<std::int64_t>(lane) * rank_span + col * kPathCands
                               : nullptr;
        int cursor = 0;
        for (int c = 0; c < kPathCands; ++c) {
            const auto k         = (list && cursor < kPathCands) ? list[cursor] : 0ULL;
            const auto high      = static_cast<unsigned int>(k >> 32);
            const auto best_high = __reduce_max_sync(0xffffffffU, high);
            const auto low       = high == best_high ? static_cast<unsigned int>(k) : 0U;
            const auto best_low  = __reduce_max_sync(0xffffffffU, low);
            const auto best      = (static_cast<unsigned long long>(best_high) << 32) | best_low;
            if (!best) {
                if (lane == 0) {
                    out_ids[c]   = INT_MAX;
                    out_unary[c] = -CUDART_INF_F;
                }
                continue;
            }
            const auto owners = __ballot_sync(0xffffffffU, k == best);
            if (lane == __ffs(static_cast<int>(owners)) - 1) { ++cursor; }
            if (lane == 0) {
                out_ids[c]   = id_from_order_key(best);
                out_unary[c] = score_from_order_key(best);
            }
        }
        __syncwarp();
        if (lane < kPathCands && global_merged_ids) {
            global_merged_ids[col * kPathCands + lane] = out_ids[lane];
        }
        return;
    }

    if (lane < kPathCands) {
        const int id   = key ? id_from_order_key(key) : INT_MAX;
        out_ids[lane]   = id;
        out_unary[lane] = key ? score_from_order_key(key) : -CUDART_INF_F;
        if (global_merged_ids) { global_merged_ids[col * kPathCands + lane] = id; }
    }
}

__device__ int path_draw_rank(float edge, float temperature, float u, float* q, float* confidence) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    // Reduce the ordered bits in one warp instruction. Only the low half
    // of the warp contains candidates and participates in the distribution.
    const auto best =
        __reduce_max_sync(0xffffffffU, ordered_score_bits(fmaxf(edge, -CUDART_INF_F)));
    const float maximum = score_from_order_key(static_cast<std::uint64_t>(best) << 32);
    if (!isfinite(maximum)) {
        if (lane < kPathCands) { q[lane] = 0.0F; }
        if (confidence && lane == 0) { *confidence = 0.0F; }
        return -1;
    }
    if (!(temperature > 0.0F)) {
        if (confidence) {
            const float w    = isfinite(edge) ? __expf(edge - maximum) : 0.0F;
            const float mass = warp_sum<kPathCands>(w);
            if (lane == 0) { *confidence = 1.0F / mass; }
        }
        const unsigned winners = __ballot_sync(0xffffffffU, lane < kPathCands && edge == maximum);
        const int selected     = winners == 0U ? 0 : (__ffs(static_cast<int>(winners)) - 1);
        if (lane < kPathCands) { q[lane] = (lane == selected) ? 1.0F : 0.0F; }
        return selected;
    }
    const float weight =
        lane < kPathCands ? __expf(scaled_score_difference(edge, maximum, temperature)) : 0.0F;
    const float mass = warp_sum<kPathCands>(weight);
    if (confidence && lane == 0) { *confidence = 1.0F / mass; }
    const float prob = lane < kPathCands ? weight / mass : 0.0F;
    if (lane < kPathCands) { q[lane] = prob; }
    float cum = prob;
#pragma unroll
    for (int off = 1; off < kPathCands; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffU, cum, off);
        if (lane >= off) { cum += prev; }
    }
    const unsigned hits =
        __ballot_sync(0xffffffffU, lane < kPathCands && prob > 0.0F && u < cum);
    const unsigned pos = __ballot_sync(0xffffffffU, lane < kPathCands && prob > 0.0F);
    return hits ? (__ffs(static_cast<int>(hits)) - 1) : (31 - __clz(static_cast<int>(pos)));
}

__device__ int path_draw_rank(float edge, float temperature, unsigned long long seed, int position,
                              float* q, float* confidence) {
    const float u = sampling_uniform(seed, position, SamplePurpose::DFlashProposal);
    return path_draw_rank(edge, temperature, u, q, confidence);
}

struct PathCodebook {
    const void* data;
    const __half* scales;
};

template <bool Q8>
struct CodebookChunk {
    using Pack = std::conditional_t<Q8, uint2, uint4>;
    Pack codes;
    float scale;

    __device__ static CodebookChunk load(PathCodebook table, int token, int lane) {
        const auto i = static_cast<std::int64_t>(token) * 32 + lane;
        const auto codes = static_cast<const Pack*>(table.data)[i];
        if constexpr (Q8) { return {codes, __half2float(table.scales[i / 4])}; }
        else { return {codes, 1.0F}; }
    }

    __device__ __forceinline__ float value(int i) const {
        if constexpr (Q8) {
            const auto word = i < 4 ? codes.x : codes.y;
            return static_cast<float>(static_cast<std::int8_t>(word >> (8 * (i % 4)))) * scale;
        } else {
            return __bfloat162float(load_vec<Bf16Vector<8>>(&codes).word[i]);
        }
    }
};

template <bool Gathered, bool Q8>
__launch_bounds__(kPathCands * 32) __global__ void candidate_selector_path_kernel(
    const unsigned long long* __restrict__ keys, const int* __restrict__ in_ids,
    const float* __restrict__ in_unary, const __nv_bfloat16* __restrict__ hidden,
    const int* __restrict__ anchors, PathCodebook pred_cb, PathCodebook succ_cb,
    const int* __restrict__ base_positions, const SamplingConfig* __restrict__ configs,
    int* __restrict__ merged_ids, int* __restrict__ drafts, float* __restrict__ proposal_q,
    float* __restrict__ confidence, const int* __restrict__ live_rows, int steps, int batch, int ranks) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (live_rows && !live_rows[row]) {
        for (int s = 0; s < steps; ++s) {
            const auto col = static_cast<std::int64_t>(row) * steps + s;
            if (tid == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
            if (tid < kPathCands) {
                proposal_q[col * kPathCands + tid] = 0.0F;
                if constexpr (Gathered) { merged_ids[col * kPathCands + tid] = 0; }
            }
        }
        return;
    }

    // Resolve four steps' independent reads concurrently. Each warp owns one
    // candidate. Successors stay in registers and predecessor alternatives stay
    // compressed in shared memory until the previous draw selects a row.
    constexpr int tile = 4;
    using Chunk = CodebookChunk<Q8>;
    __shared__ typename Chunk::Pack previous[tile][kPathCands][32];
    __shared__ float scales[Q8 ? tile : 1][kPathCands][8];
    __shared__ int ids[tile][kPathCands];
    __shared__ float unary[tile][kPathCands];
    __shared__ float edge[kPathCands];
    __shared__ int selected;
    const auto first = static_cast<std::int64_t>(row) * steps;
    const float temperature = configs[row].temperature;
    const auto seed = configs[row].seed;
    const int position = base_positions[row];
    if (tid == 0) { selected = 0; }
    for (int base = 0; base < steps; base += tile) {
        const int count = min(tile, steps - base);
        if constexpr (Gathered) {
            if (warp < count) {
                merge_gathered_16(keys, steps, batch, ranks, row, base + warp, ids[warp],
                                  unary[warp], merged_ids);
            }
        } else if (tid < count * kPathCands) {
            const auto index = (first + base) * kPathCands + tid;
            ids[tid / kPathCands][tid % kPathCands] = in_ids[index];
            unary[tid / kPathCands][tid % kPathCands] = in_unary[index];
        }
        __syncthreads();
        Chunk successor[tile];
        Bf16Vector<8> h[tile];
#pragma unroll
        for (int i = 0; i < tile; ++i) {
            if (i < count) {
                const auto col = first + base + i;
                const int token = ids[i][warp];
                const int prev = i ? ids[i - 1][warp]
                    : base == 0 ? anchors[row]
                    : (Gathered ? merged_ids : in_ids)[(col - 1) * kPathCands + warp];
                successor[i] = Chunk::load(succ_cb, token == INT_MAX ? 0 : token, lane);
                h[i] = Bf16Vector<8>::load(hidden + col * kPathRank + lane * 8);
                const auto p = Chunk::load(pred_cb, prev == INT_MAX ? 0 : prev, lane);
                previous[i][warp][lane] = p.codes;
                if constexpr (Q8) {
                    if (lane % 4 == 0) { scales[i][warp][lane / 4] = p.scale; }
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < tile; ++i) {
            if (i < count) {
                const auto col = first + base + i;
                const int pred = selected;
                if (pred < 0) {
                    if (warp == 0) {
                        if (lane < kPathCands) { proposal_q[col * kPathCands + lane] = 0.0F; }
                        if (lane == 0) {
                            drafts[col] = 0;
                            if (confidence) { confidence[col] = 0.0F; }
                        }
                    }
                    __syncthreads();
                    continue;
                }
                Chunk p{previous[i][pred][lane], 1.0F};
                if constexpr (Q8) { p.scale = scales[i][pred][lane / 4]; }
                float acc = 0.0F;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(p.value(j) * __bfloat162float(h[i].word[j]), successor[i].value(j), acc);
                }
                acc = warp_reduce_sum(acc);
                if (lane == 0) {
                    edge[warp] = ids[i][warp] == INT_MAX ? -CUDART_INF_F : unary[i][warp] + acc;
                }
                __syncthreads();
                if (warp == 0) {
                    const float score = lane < kPathCands ? edge[lane] : -CUDART_INF_F;
                    const int sel = path_draw_rank(score, temperature, seed, position + base + i,
                                                   proposal_q + col * kPathCands,
                                                   confidence ? confidence + col : nullptr);
                    if (lane == 0) {
                        drafts[col] = sel >= 0 ? ids[i][sel] : 0;
                        selected = sel;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Each conditional draw uses only its position, seed and predecessor. Evaluate
// all predecessor alternatives independently, then follow the selected path.
// Only conditional probabilities and decisions leave the scoring CTA.
// One thread per candidate per step in the final walk. Outside this regime
// use the tiled direct path without reserving a batch-sized lattice.
constexpr int kPathMaxParallelSteps = 16;
constexpr int kPathMaxParallelBatch = 64;
constexpr int kPathMinParallelSteps = 4;
struct PathTransition {
    float probabilities[kPathCands];
    float confidence;
    int selected;
};

std::size_t path_transition_bytes(int min_steps, int max_steps, int min_batch, int max_batch) {
    if (min_batch > kPathMaxParallelBatch || min_steps > kPathMaxParallelSteps ||
        max_steps < kPathMinParallelSteps) {
        return 0;
    }
    return sizeof(PathTransition) * kPathCands * std::min(max_steps, kPathMaxParallelSteps) *
           std::min(max_batch, kPathMaxParallelBatch);
}

// One warp per successor. Short walks share a hidden/predecessor product
// across the CTA. Longer direct Q8 walks can form it in each warp instead.
template <bool Gathered, bool Q8, bool Single, bool WarpProduct>
__global__ __launch_bounds__(kPathCands * 32, 1) void candidate_selector_walk_kernel(
    const unsigned long long* __restrict__ keys, const int* __restrict__ in_ids,
    const float* __restrict__ in_unary, const __nv_bfloat16* __restrict__ hidden,
    const int* __restrict__ anchors, PathCodebook pred_cb, PathCodebook succ_cb,
    const int* __restrict__ base_positions, const SamplingConfig* __restrict__ configs,
    int* __restrict__ merged_ids, int* __restrict__ drafts, float* __restrict__ proposal_q,
    float* __restrict__ confidence, const int* __restrict__ live_rows, int step_count, int batch,
    int ranks) {
    const int steps = Single ? 1 : step_count;
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (live_rows && !live_rows[row]) {
        for (int s = 0; s < steps; ++s) {
            const auto col = static_cast<std::int64_t>(row) * steps + s;
            if (tid == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
            if (tid < kPathCands) {
                proposal_q[col * kPathCands + tid] = 0.0F;
                if constexpr (Gathered) { merged_ids[col * kPathCands + tid] = 0; }
            }
        }
        return;
    }

    using Chunk = CodebookChunk<Q8>;
    __shared__ __align__(16) float product[WarpProduct ? 1 : kPathRank];
    __shared__ int step_ids[Gathered ? kPathCands : 1];
    __shared__ float step_unary[Gathered ? kPathCands : 1];
    __shared__ float edge[kPathCands];
    __shared__ int pred_token;

    const auto first        = static_cast<std::int64_t>(row) * steps;
    const float temperature = __ldg(&configs[row].temperature);
    const auto seed         = __ldg(&configs[row].seed);
    const int position      = __ldg(base_positions + row);
    const int anchor_tok    = __ldg(anchors + row);
    // The first predecessor is known before the candidate IDs arrive.
    auto quantized_feature = [&](int token) {
        const auto offset = static_cast<std::int64_t>(token == INT_MAX ? 0 : token) * kPathRank + tid;
        return static_cast<float>(static_cast<const std::int8_t*>(pred_cb.data)[offset]) *
               __half2float(pred_cb.scales[offset / 32]);
    };
    float anchor_feature = 0.0F;
    if constexpr (Q8 && Single) {
        if (tid < kPathRank) { anchor_feature = quantized_feature(anchor_tok); }
    }

    // Positions are independent of predecessor choices. Warp zero draws
    // the next 32 uniforms together and selects the current one by lane.
    float random = 0.0F;
    if constexpr (!Single) {
        if (tid == 0) { pred_token = anchor_tok; }
    }

#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        if (warp == 0 && (s & 31) == 0 && temperature > 0.0F) {
            random = sampling_uniform(seed, position + s + lane, SamplePurpose::DFlashProposal);
        }
        const auto col      = first + s;
        const int* ids_ptr  = nullptr;
        const float* un_ptr = nullptr;
        if constexpr (Gathered) {
            if (warp == 0) {
                merge_gathered_16(keys, steps, batch, ranks, row, s, step_ids, step_unary,
                                  merged_ids);
            }
            __syncthreads();
            ids_ptr = step_ids;
            un_ptr  = step_unary;
        } else {
            ids_ptr = in_ids + col * kPathCands;
            un_ptr  = in_unary + col * kPathCands;
        }

        // Overlap independent successor reads with the previous draw.
        const int rank_token = ids_ptr[lane & (kPathCands - 1)];
        const int cand_tok   = __shfl_sync(0xffffffffU, rank_token, warp);
        const int safe_tok   = cand_tok == INT_MAX ? 0 : cand_tok;
        const auto s_idx     = static_cast<std::int64_t>(safe_tok) * 32 + lane;
        const auto succ_pack = __ldg(static_cast<const typename Chunk::Pack*>(succ_cb.data) + s_idx);
        __half succ_scale_h{};
        if constexpr (Q8) {
            succ_scale_h = __ldg(succ_cb.scales + static_cast<std::int64_t>(safe_tok) * 8 + (lane >> 2));
        }
        const float un_val = (lane == 0) ? un_ptr[warp] : 0.0F;
        Bf16Vector<8> h_vec;
        float h = 0.0F;
        if constexpr (WarpProduct) {
            h_vec = Bf16Vector<8>::load(hidden + col * kPathRank + lane * 8);
        } else if (tid < kPathRank) {
            h = __bfloat162float(hidden[col * kPathRank + tid]);
        }

        // The gathered merge already synchronized the previous step.
        if constexpr (!Gathered && !Single) { __syncthreads(); }
        const int pred = Single ? anchor_tok : pred_token;
        if (pred < 0) {
            if (tid < kPathCands) { proposal_q[col * kPathCands + tid] = 0.0F; }
            if (tid == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
            if constexpr (Gathered) { __syncthreads(); }
            continue;
        }
        float acc = 0.0F;
        if constexpr (WarpProduct) {
            // Each warp computes its own product to avoid a CTA barrier per step.
            const auto p = Chunk::load(pred_cb, pred == INT_MAX ? 0 : pred, lane);
            const Chunk succ{succ_pack, __half2float(succ_scale_h)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(p.value(j) * __bfloat162float(h_vec.word[j]), succ.value(j), acc);
            }
        } else {
            if (tid < kPathRank) {
                float value;
                if constexpr (Q8) {
                    value = Single ? anchor_feature : quantized_feature(pred);
                } else {
                    const auto offset =
                        static_cast<std::int64_t>(pred == INT_MAX ? 0 : pred) * kPathRank + tid;
                    value = __bfloat162float(static_cast<const __nv_bfloat16*>(pred_cb.data)[offset]);
                }
                product[tid] = value * h;
            }
            __syncthreads();

            const auto* prod4 = reinterpret_cast<const float4*>(product) + lane * 2;
            const float4 p0   = prod4[0];
            const float4 p1   = prod4[1];
            if constexpr (Q8) {
                acc = fmaf(p0.x, static_cast<float>(static_cast<std::int8_t>(succ_pack.x)), acc);
                acc = fmaf(p0.y, static_cast<float>(static_cast<std::int8_t>(succ_pack.x >> 8)), acc);
                acc = fmaf(p0.z, static_cast<float>(static_cast<std::int8_t>(succ_pack.x >> 16)), acc);
                acc = fmaf(p0.w, static_cast<float>(static_cast<std::int8_t>(succ_pack.x >> 24)), acc);
                acc = fmaf(p1.x, static_cast<float>(static_cast<std::int8_t>(succ_pack.y)), acc);
                acc = fmaf(p1.y, static_cast<float>(static_cast<std::int8_t>(succ_pack.y >> 8)), acc);
                acc = fmaf(p1.z, static_cast<float>(static_cast<std::int8_t>(succ_pack.y >> 16)), acc);
                acc = fmaf(p1.w, static_cast<float>(static_cast<std::int8_t>(succ_pack.y >> 24)), acc);
                acc *= __half2float(succ_scale_h);
            } else {
                const float2 s0 = bf16x2_bits_to_float2(succ_pack.x);
                const float2 s1 = bf16x2_bits_to_float2(succ_pack.y);
                const float2 s2 = bf16x2_bits_to_float2(succ_pack.z);
                const float2 s3 = bf16x2_bits_to_float2(succ_pack.w);
                acc             = fmaf(p0.x, s0.x, acc);
                acc             = fmaf(p0.y, s0.y, acc);
                acc             = fmaf(p0.z, s1.x, acc);
                acc             = fmaf(p0.w, s1.y, acc);
                acc             = fmaf(p1.x, s2.x, acc);
                acc             = fmaf(p1.y, s2.y, acc);
                acc             = fmaf(p1.z, s3.x, acc);
                acc             = fmaf(p1.w, s3.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) { edge[warp] = (cand_tok == INT_MAX) ? -CUDART_INF_F : (un_val + acc); }
        __syncthreads();

        if (warp == 0) {
            const float score = lane < kPathCands ? edge[lane] : -CUDART_INF_F;
            const float u     = __shfl_sync(0xffffffffU, random, s & 31);
            const int sel     = path_draw_rank(score, temperature, u, proposal_q + col * kPathCands,
                                           confidence ? confidence + col : nullptr);
            const int chosen  = __shfl_sync(0xffffffffU, rank_token, sel & (kPathCands - 1));
            if (lane == 0) {
                drafts[col] = sel >= 0 ? chosen : 0;
                if constexpr (!Single) { pred_token = sel >= 0 ? chosen : -1; }
            }
        }
    }
}

template <bool Gathered, bool Q8>
__global__ __launch_bounds__(kPathCands * 32) void path_score_kernel(
    const unsigned long long* keys, const int* ids, const float* unary, int* merged,
    const __nv_bfloat16* hidden, const int* anchors, PathCodebook pred, PathCodebook succ,
    const int* live, int steps, int batch, int ranks, const int* positions,
    const SamplingConfig* configs, PathTransition* transitions) {
    const int col = blockIdx.x;
    const int row = col / steps;
    const int step = col % steps;
    const int tid = threadIdx.x;
    if (live && !live[row]) {
        if (Gathered && tid < kPathCands) { merged[col * kPathCands + tid] = 0; }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int prev, token;
    bool valid;
    float bias;
    if constexpr (Gathered) {
        // The preceding column may execute concurrently, so merge its keys
        // locally instead of reading a different CTA's output.
        __shared__ int local_ids[2][kPathCands];
        __shared__ float local_unary[2][kPathCands];
        if (warp == 0 || (warp == 1 && step > 0)) {
            merge_gathered_16(keys, steps, batch, ranks, row, step - warp, local_ids[warp],
                              local_unary[warp], warp == 0 ? merged : nullptr);
        }
        __syncthreads();
        prev = step == 0 ? anchors[row] : local_ids[1][warp];
        token = local_ids[0][warp];
        valid = lane < kPathCands && local_ids[0][lane] != INT_MAX;
        bias = valid ? local_unary[0][lane] : 0.0F;
    } else {
        prev = step == 0 ? anchors[row] : ids[(col - 1) * kPathCands + warp];
        token = ids[col * kPathCands + warp];
        const int index = col * kPathCands + lane;
        valid = lane < kPathCands && ids[index] != INT_MAX;
        bias = valid ? unary[index] : 0.0F;
    }
    using Chunk = CodebookChunk<Q8>;
    const auto s = Chunk::load(succ, token == INT_MAX ? 0 : token, lane);
    // Each warp owns a predecessor, broadcasting the same eight features
    // against each successor. Reuse the compressed rows across all warps.
    __shared__ typename Chunk::Pack codes[kPathCands][32];
    __shared__ float scales[kPathCands][8];
    __shared__ float scores[kPathCands][kPathCands];
    codes[warp][lane] = s.codes;
    if (Q8 && lane % 4 == 0) { scales[warp][lane / 4] = s.scale; }
    float product[8];
    if (step > 0 || warp == 0) {
        const auto p = Chunk::load(pred, prev == INT_MAX ? 0 : prev, lane);
        const auto h = Bf16Vector<8>::load(hidden + col * kPathRank + lane * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) { product[i] = p.value(i) * __bfloat162float(h.word[i]); }
    }
    __syncthreads();
    if (step == 0 && warp > 0) { return; }
#pragma unroll
    for (int c = 0; c < kPathCands; ++c) {
        const Chunk chunk{codes[c][lane], Q8 ? scales[c][lane / 4] : 1.0F};
        float acc = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc = fmaf(product[i], chunk.value(i), acc); }
        acc = warp_reduce_sum(acc);
        if (lane == 0) { scores[warp][c] = acc; }
    }
    __syncwarp();
    const float score = valid ? scores[warp][lane] + bias : -CUDART_INF_F;
    auto& result = transitions[col * kPathCands + warp];
    const int chosen = path_draw_rank(score, configs[row].temperature, configs[row].seed,
                                      positions[row] + step, result.probabilities,
                                      &result.confidence);
    if (lane == 0) { result.selected = chosen; }
}

__global__ void path_walk_kernel(const int* ids, const PathTransition* transitions, int* drafts,
                                  float* q, float* confidence, const int* live, int steps) {
    const int row = blockIdx.x;
    const int first = row * steps;
    const int tid = threadIdx.x;
    const bool active = !live || live[row];
    __shared__ int choices[kPathMaxParallelSteps][kPathCands];
    __shared__ int predecessor[kPathMaxParallelSteps];
    if (active && tid < steps * kPathCands) {
        choices[tid / kPathCands][tid % kPathCands] =
            transitions[first * kPathCands + tid].selected;
    }
    __syncthreads();
    if (tid == 0 && active) {
        int selected = 0;
        for (int s = 0; s < steps; ++s) {
            predecessor[s] = selected;
            selected = selected >= 0 ? choices[s][selected] : -1;
        }
    }
    __syncthreads();
    if (tid < steps * kPathCands) {
        const int s = tid / kPathCands;
        const int c = tid % kPathCands;
        const int col = first + s;
        const int prev = active ? predecessor[s] : -1;
        const bool ok  = active && prev >= 0 && transitions[col * kPathCands + prev].selected >= 0;
        if (ok) {
            const auto& result = transitions[col * kPathCands + prev];
            q[col * kPathCands + c] = result.probabilities[c];
            if (c == 0) {
                drafts[col] = ids[col * kPathCands + result.selected];
                if (confidence) { confidence[col] = result.confidence; }
            }
        } else {
            q[col * kPathCands + c] = 0.0F;
            if (c == 0) {
                drafts[col] = 0;
                if (confidence) { confidence[col] = 0.0F; }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Token counts kernels
// -----------------------------------------------------------------------------
__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < count) { atomicAdd(&token_counts[token_ids[idx]], 1); }
}

__global__ void increment_prefix_counts_kernel(const int* ids, const int* lengths, const int* slots,
                                               int* counts, int tokens, std::int64_t slot_stride) {
    const int row = static_cast<int>(blockIdx.x);
    const int n   = lengths[row];
    if (n <= 0) { return; }
    int* dst = counts + static_cast<std::int64_t>(slots[row]) * slot_stride;
    for (int t = static_cast<int>(threadIdx.x); t < n; t += static_cast<int>(blockDim.x)) {
        atomicAdd(dst + ids[static_cast<std::int64_t>(row) * tokens + t], 1);
    }
}

// -----------------------------------------------------------------------------
// Shared host validators & launchers
// -----------------------------------------------------------------------------
void check_live_rows(const Tensor& live, int batch, std::int32_t dev, const char* op) {
    if (!live.data) { return; }
    check_contiguous_dtype(live, DType::I32, "live_rows", dev, op, false);
    if (live.ne[0] != batch || live.ne[1] != 1) {
        throw std::invalid_argument(std::string(op) + ": live_rows shape mismatch");
    }
}

DeviceLogprobView validate_logprob_outputs(const LogprobOutputs& lp, int tokens, int batch,
                                           std::int32_t dev, const char* op) {
    DeviceLogprobView v{};
    if (!lp.enabled()) { return v; }
    if (lp.sampled_logprobs.data != nullptr) {
        check_contiguous_dtype(lp.sampled_logprobs, DType::FP32, "sampled_logprobs", dev, op, false);
        const bool ok = (tokens == 1)
                            ? (lp.sampled_logprobs.ne[0] == batch && lp.sampled_logprobs.ne[1] == 1)
                            : (lp.sampled_logprobs.ne[0] == tokens && lp.sampled_logprobs.ne[1] == batch &&
                               lp.sampled_logprobs.ne[2] == 1);
        if (!ok) { throw std::invalid_argument(std::string(op) + ": sampled_logprobs shape mismatch"); }
        v.sampled_logprobs = static_cast<float*>(lp.sampled_logprobs.data);
    }
    const bool has_ids = (lp.top_token_ids.data != nullptr);
    const bool has_lps = (lp.top_logprobs.data != nullptr);
    if (has_ids != has_lps) {
        throw std::invalid_argument(
            std::string(op) + ": top_token_ids and top_logprobs must be both provided or both empty");
    }
    if (has_ids) {
        check_contiguous_dtype(lp.top_token_ids, DType::I32, "top_token_ids", dev, op, false);
        check_contiguous_dtype(lp.top_logprobs, DType::FP32, "top_logprobs", dev, op, false);
        const int k_lp = lp.top_token_ids.ne[0];
        if (k_lp < 1 || k_lp > kSamplerCandidateCap) {
            throw std::invalid_argument(std::string(op) + ": top_logprobs K out of [1, 20]");
        }
        const bool ok =
            (tokens == 1)
                ? (lp.top_token_ids.ne[1] == batch && lp.top_token_ids.ne[2] == 1 &&
                   lp.top_logprobs.ne[0] == k_lp && lp.top_logprobs.ne[1] == batch &&
                   lp.top_logprobs.ne[2] == 1)
                : (lp.top_token_ids.ne[1] == tokens && lp.top_token_ids.ne[2] == batch &&
                   lp.top_token_ids.ne[3] == 1 && lp.top_logprobs.ne[0] == k_lp &&
                   lp.top_logprobs.ne[1] == tokens && lp.top_logprobs.ne[2] == batch &&
                   lp.top_logprobs.ne[3] == 1);
        if (!ok) { throw std::invalid_argument(std::string(op) + ": top_logprobs shape mismatch"); }
        v.top_token_ids = static_cast<int*>(lp.top_token_ids.data);
        v.top_logprobs  = static_cast<float*>(lp.top_logprobs.data);
        v.k_lp          = k_lp;
    }
    return v;
}

template <CandidateFormat Format>
void select_candidates_impl(const Tensor& logits, int token_begin, int token_domain,
                            const SamplingConfig* configs, const Tensor& valid_columns,
                            const Tensor& drafts, Tensor& out, WorkspaceArena& workspace,
                            const ExecutionView& exec) {
    constexpr bool RelativeLse = (Format != CandidateFormat::Keys);
    constexpr const char* kOp  = "vocabulary_candidates";
    if (!exec.valid()) { throw std::invalid_argument("vocabulary_candidates: invalid ExecutionView"); }
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("vocabulary_candidates: logits must be BF16 or FP32");
    }
    const auto dev = exec.device_id();
    check_device_tensor(logits, "logits", dev, kOp, false);
    if (!logits.is_contiguous() || logits.ne[3] != 1) {
        throw std::invalid_argument("vocabulary_candidates: logits must be contiguous [V, T, B]");
    }
    const int rows = logits.ne[0], tokens = logits.ne[1], batch = logits.ne[2];
    if (rows <= 0 || tokens <= 0 || batch < 1 || token_begin < 0 || token_domain <= 0) {
        throw std::invalid_argument("vocabulary_candidates: invalid vocabulary or T/B");
    }
    const int lse_extra = RelativeLse ? 1 : 0;
    if (out.ne[0] != 1 + lse_extra && out.ne[0] != kSamplerCandidateCap + lse_extra) {
        throw std::invalid_argument("vocabulary_candidates: out.ne[0] must be K or K+1 (K in {1, 20})");
    }
    const int cap = out.ne[0] - lse_extra;
    if (!configs && cap != 1) {
        throw std::invalid_argument("vocabulary_candidates: null configs requires K=1");
    }
    if (!configs && drafts.data) {
        throw std::invalid_argument("vocabulary_candidates: null configs forbids drafts");
    }
    if (configs && !is_aligned_ptr(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("vocabulary_candidates: misaligned configs pointer");
    }
    check_contiguous_dtype(out, DType::I64, "out", dev, kOp, false);
    if (out.ne[1] != tokens || out.ne[2] != batch || out.ne[3] != 1) {
        throw std::invalid_argument("vocabulary_candidates: out shape mismatch");
    }
    if (valid_columns.data) {
        check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", dev, kOp, false);
        if (valid_columns.ne[0] != batch || valid_columns.ne[1] != 1) {
            throw std::invalid_argument("vocabulary_candidates: valid_columns shape mismatch");
        }
    }
    if (drafts.data) {
        check_device_tensor(drafts, "drafts", dev, kOp, false);
        if (drafts.dtype != DType::I32 || drafts.ne[0] < 1 || drafts.ne[1] != batch ||
            drafts.ne[2] != 1 || drafts.ne[3] != 1 || (drafts.nb[0] % 4) != 0 ||
            (drafts.nb[1] % 4) != 0) {
            throw std::invalid_argument("vocabulary_candidates: invalid drafts tensor");
        }
    }
    check_disjoint(out, logits, "out and logits", kOp);

    const auto columns  = static_cast<std::int64_t>(tokens) * batch;
    const auto selected = plan_selection(rows, columns, cap, RelativeLse);
    auto scope          = workspace.scope();
    auto* output        = static_cast<unsigned long long*>(out.data);
    unsigned long long *first = output, *second = nullptr;
    if (selected.bytes() > 0) {
        const auto scratch = workspace.alloc_bytes(selected.bytes());
        if (!is_device_memory(scratch.kind) || scratch.device_id != dev) {
            throw std::invalid_argument("vocabulary_candidates: workspace on wrong device");
        }
        first  = reinterpret_cast<unsigned long long*>(scratch.data);
        second = reinterpret_cast<unsigned long long*>(
            reinterpret_cast<std::uint8_t*>(scratch.data) + selected.first_bytes);
    }

    const int* valid_ptr = static_cast<const int*>(valid_columns.data);
    const auto draft_r   = make_token_rows(drafts);
    const bool fp32      = logits.dtype == DType::FP32;
    const auto stream    = cuda_stream_of(exec);

    // Every partial starts on an eight-element boundary. Check the row and
    // shard strides once, including odd vocabularies and non-vector shard starts.
    const bool logits_aligned = is_aligned_ptr(logits.data, 16) &&
                                (columns == 1 || rows % (fp32 ? 4 : 8) == 0);
    const bool counts_aligned = ((token_domain | token_begin) & 3) == 0;
    const bool use_streaming_bf16 = (!fp32 && cap > 1 && columns >= 48 && rows >= 8192 && !drafts.data);
    const int run_partials =
        use_streaming_bf16
            ? std::min(selected.partials, (columns >= 192) ? 1 : ((columns >= 96) ? 2 : 4))
            : selected.partials;
    const int stream_slice =
        use_streaming_bf16 ? (((div_up(rows, run_partials) + 7) / 8) * 8) : 0;

    for (std::int64_t offset = 0; offset < columns; offset += kColumnSlab) {
        const int width = static_cast<int>(std::min<std::int64_t>(columns - offset, kColumnSlab));
        auto* result    = output + offset * out.ne[0];
        auto* partial   = run_partials == 1 ? result : first;
        const dim3 grid(static_cast<unsigned>(run_partials), static_cast<unsigned>(width));
        if (use_streaming_bf16) {
            streaming_candidates_bf16<Format><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits.data), rows, token_begin, token_domain,
                configs, valid_ptr, tokens, offset, partial, run_partials, stream_slice, cap,
                logits_aligned, counts_aligned);
        } else if (!fp32) {
            if (selected.tile == kWideTile) {
                threshold_partial_bf16<16, Format, 3><<<grid, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(logits.data), rows, token_begin, token_domain,
                    configs, valid_ptr, draft_r, tokens, offset, partial, selected.partials, cap,
                    logits_aligned, counts_aligned);
            } else {
                threshold_partial_bf16<8, Format, 4><<<grid, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(logits.data), rows, token_begin, token_domain,
                    configs, valid_ptr, draft_r, tokens, offset, partial, selected.partials, cap,
                    logits_aligned, counts_aligned);
            }
        } else {
            if (selected.tile == kWideTile) {
                threshold_partial_f32<16, Format, 3><<<grid, kBlockThreads, 0, stream>>>(
                    static_cast<const float*>(logits.data), rows, token_begin, token_domain,
                    configs, valid_ptr, draft_r, tokens, offset, partial, selected.partials, cap,
                    logits_aligned, counts_aligned);
            } else {
                threshold_partial_f32<8, Format, 4><<<grid, kBlockThreads, 0, stream>>>(
                    static_cast<const float*>(logits.data), rows, token_begin, token_domain,
                    configs, valid_ptr, draft_r, tokens, offset, partial, selected.partials, cap,
                    logits_aligned, counts_aligned);
            }
        }

        if (cap == 1) {
            if (run_partials > 1) {
                merge_greedy<Format><<<static_cast<unsigned>(width), 128, 0, stream>>>(
                    partial, result, run_partials, configs, valid_ptr, tokens, offset);
            }
        } else {
            auto* next = second;
            for (int lists = run_partials; lists > 1;) {
                if (lists <= kMergeFanInSmall) {
                    merge_topk<8, Format>
                        <<<dim3(1, static_cast<unsigned>(width)), kBlockThreads, 0, stream>>>(
                            partial, result, lists, 1, configs, tokens, offset, valid_ptr);
                    break;
                }
                const int groups  = div_up(lists, kMergeFanInLarge);
                auto* destination = (groups == 1) ? result : next;
                merge_topk<16, Format>
                    <<<dim3(static_cast<unsigned>(groups), static_cast<unsigned>(width)),
                       kBlockThreads, 0, stream>>>(partial, destination, lists, groups, configs,
                                                   tokens, offset, valid_ptr);
                std::swap(partial, next);
                lists = groups;
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_selector_path_impl(bool gathered, const Tensor* keys, const Tensor* in_ids,
                               const Tensor* in_unary, const Tensor& projected_hidden,
                               const Tensor& anchors, const Weight& predecessor_codebook,
                               const Weight& successor_codebook, std::int32_t token_domain,
                               const Tensor& base_positions, const SamplingConfig* configs,
                               Tensor* merged_ids, Tensor& drafts, Tensor& proposal_q,
                               Tensor* confidence, const Tensor& live_rows,
                               WorkspaceArena& workspace, const ExecutionView& exec) {
    constexpr const char* kOp = "candidate_selector_path";
    if (!exec.valid()) { throw std::invalid_argument("candidate_selector_path: invalid ExecutionView"); }
    if (!configs || !is_aligned_ptr(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_selector_path: invalid configs");
    }
    const auto dev = exec.device_id();
    check_contiguous_dtype(projected_hidden, DType::BF16, "projected_hidden", dev, kOp, false);
    const int steps = projected_hidden.ne[1];
    const int batch = projected_hidden.ne[2];
    if (projected_hidden.ne[0] != kPathRank || steps < 1 || batch < 1 || projected_hidden.ne[3] != 1) {
        throw std::invalid_argument("candidate_selector_path: projected_hidden must be BF16 [256, K, B]");
    }
    const auto codebook = [dev](const Weight& w) {
        const bool q8 = w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit &&
                        w.group == 32 && w.group_size == 32 && w.scale_dtype == DType::FP16 &&
                        w.scales && is_aligned_ptr(w.scales, 4);
        const bool bf16 = w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous;
        if ((!q8 && !bf16) || !is_device_memory(w.memory_kind) || w.device_id != dev ||
            !w.qdata || !is_aligned_ptr(w.qdata, 16) || w.qhigh || w.ndim != 2 ||
            w.n < 1 || w.k != kPathRank || w.shape[0] != w.n || w.shape[1] != w.k ||
            w.padded_shape[0] != w.n || w.padded_shape[1] != w.k) {
            throw std::invalid_argument("candidate_selector_path: invalid codebook weight");
        }
        return PathCodebook{w.qdata, q8 ? static_cast<const __half*>(w.scales) : nullptr};
    };
    const auto pred = codebook(predecessor_codebook);
    const auto succ = codebook(successor_codebook);
    if (predecessor_codebook.n != successor_codebook.n ||
        predecessor_codebook.qtype != successor_codebook.qtype || token_domain <= 0 ||
        token_domain > predecessor_codebook.n) {
        throw std::invalid_argument("candidate_selector_path: codebook type/shape/domain mismatch");
    }
    if (!is_aligned_ptr(projected_hidden.data, 16)) {
        throw std::invalid_argument("candidate_selector_path: projected_hidden requires 16B alignment");
    }
    check_contiguous_dtype(anchors, DType::I32, "anchors", dev, kOp, false);
    check_contiguous_dtype(base_positions, DType::I32, "base_positions", dev, kOp, false);
    check_contiguous_dtype(drafts, DType::I32, "drafts", dev, kOp, false);
    check_contiguous_dtype(proposal_q, DType::FP32, "proposal_q", dev, kOp, false);
    if (anchors.ne[0] != batch || base_positions.ne[0] != batch || drafts.ne[0] != steps ||
        drafts.ne[1] != batch || proposal_q.ne[0] != kPathCands || proposal_q.ne[1] != steps ||
        proposal_q.ne[2] != batch) {
        throw std::invalid_argument("candidate_selector_path: operand shape mismatch");
    }
    if (confidence) {
        check_contiguous_dtype(*confidence, DType::FP32, "confidence", dev, kOp, false);
        if (confidence->ne[0] != steps || confidence->ne[1] != batch) {
            throw std::invalid_argument("candidate_selector_path: confidence shape mismatch");
        }
    }
    check_live_rows(live_rows, batch, dev, kOp);

    int ranks = 1;
    if (gathered) {
        check_contiguous_dtype(*keys, DType::I64, "keys", dev, kOp, false);
        check_contiguous_dtype(*merged_ids, DType::I32, "candidate_ids", dev, kOp, false);
        ranks = keys->ne[3];
        if (keys->ne[0] != kPathCands || keys->ne[1] != steps || keys->ne[2] != batch ||
            ranks < 1 || ranks > 16 || merged_ids->ne[0] != kPathCands ||
            merged_ids->ne[1] != steps || merged_ids->ne[2] != batch) {
            throw std::invalid_argument("candidate_selector_path: gathered keys/candidate_ids mismatch");
        }
    } else {
        check_contiguous_dtype(*in_ids, DType::I32, "candidate_ids", dev, kOp, false);
        check_contiguous_dtype(*in_unary, DType::FP32, "unary_scores", dev, kOp, false);
        if (in_ids->ne[0] != kPathCands || in_ids->ne[1] != steps || in_ids->ne[2] != batch ||
            in_unary->ne[0] != kPathCands || in_unary->ne[1] != steps || in_unary->ne[2] != batch) {
            throw std::invalid_argument("candidate_selector_path: candidate_ids/unary_scores mismatch");
        }
    }
    const auto launch = [&]<bool Gathered, bool Q8>() {
        const auto* packed = Gathered ? static_cast<const unsigned long long*>(keys->data) : nullptr;
        const auto* ids = Gathered ? nullptr : static_cast<const int*>(in_ids->data);
        const auto* unary = Gathered ? nullptr : static_cast<const float*>(in_unary->data);
        auto* merged = Gathered ? static_cast<int*>(merged_ids->data) : nullptr;
        const auto* hidden = static_cast<const __nv_bfloat16*>(projected_hidden.data);
        const auto* anchor = static_cast<const int*>(anchors.data);
        const auto* positions = static_cast<const int*>(base_positions.data);
        const auto* live = static_cast<const int*>(live_rows.data);
        auto* tokens = static_cast<int*>(drafts.data);
        auto* q = static_cast<float*>(proposal_q.data);
        auto* conf = confidence ? static_cast<float*>(confidence->data) : nullptr;
        const auto stream   = cuda_stream_of(exec);
        const int sm_count  = common::cached_sm_count(dev);
        const auto bytes    = path_transition_bytes(steps, steps, batch, batch);
        const int lattice_limit = Gathered ? (steps > 5 ? 2 : 0) : (steps > 4 ? 7 : 0);
        const bool use_walk =
            bytes == 0 || (sm_count == 48 ? batch > lattice_limit : batch * 2 >= sm_count);
        if (use_walk) {
            auto walk = [&]<bool Single, bool WarpProduct = false>() {
                candidate_selector_walk_kernel<Gathered, Q8, Single, WarpProduct>
                    <<<batch, kPathCands * 32, 0, stream>>>(
                        packed, ids, unary, hidden, anchor, pred, succ, positions, configs, merged,
                        tokens, q, conf, live, steps, batch, ranks);
            };
            // Direct one-step proposals have no cross-warp predecessor dependency.
            if (!Gathered && steps == 1) {
                walk.template operator()<true>();
            } else if (!Gathered && Q8 && sm_count == 48 && steps >= 5) {
                walk.template operator()<false, true>();
            } else {
                walk.template operator()<false>();
            }
            return;
        }
        auto scope = workspace.scope();
        const auto buffer = workspace.alloc_bytes(bytes);
        if (!is_device_memory(buffer.kind) || buffer.device_id != dev) {
            throw std::invalid_argument("candidate_selector_path: workspace device mismatch");
        }
        auto* transitions = reinterpret_cast<PathTransition*>(buffer.data);
        path_score_kernel<Gathered, Q8><<<steps * batch, kPathCands * 32, 0, stream>>>(
            packed, ids, unary, merged, hidden, anchor, pred, succ, live, steps, batch, ranks,
            positions, configs, transitions);
        CUDA_CHECK(cudaGetLastError());
        path_walk_kernel<<<batch, kPathCands * kPathMaxParallelSteps, 0, stream>>>(
            Gathered ? merged : ids, transitions, tokens, q, conf, live, steps);
    };
    const auto dispatch = [&]<bool Gathered>() {
        if (pred.scales) { launch.template operator()<Gathered, true>(); }
        else { launch.template operator()<Gathered, false>(); }
    };
    if (gathered) { dispatch.template operator()<true>(); }
    else { dispatch.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t vocabulary_candidates_workspace_capacity_bytes(std::int32_t physical_rows,
                                                           std::int64_t max_columns,
                                                           std::int32_t candidates,
                                                           CandidateFormat format) {
    const bool rel_lse = (format != CandidateFormat::Keys);
    return std::max(
        plan_selection(physical_rows, max_columns, candidates, rel_lse).bytes(),
        plan_selection(physical_rows, std::min<std::int64_t>(max_columns, kWideTileColumns - 1),
                       candidates, rel_lse)
            .bytes());
}

void vocabulary_candidates(const Tensor& logits, std::int32_t token_begin,
                           std::int32_t token_domain, const SamplingConfig* configs,
                           const Tensor& valid_columns, const Tensor& drafts,
                           CandidateFormat format, Tensor& out, WorkspaceArena& workspace,
                           const ExecutionView& exec) {
    if (format == CandidateFormat::KeysWithLogprobLse) {
        select_candidates_impl<CandidateFormat::KeysWithLogprobLse>(
            logits, token_begin, token_domain, configs, valid_columns, drafts, out, workspace, exec);
    } else if (format == CandidateFormat::KeysWithLse) {
        select_candidates_impl<CandidateFormat::KeysWithLse>(
            logits, token_begin, token_domain, configs, valid_columns, drafts, out, workspace, exec);
    } else {
        select_candidates_impl<CandidateFormat::Keys>(
            logits, token_begin, token_domain, configs, valid_columns, drafts, out, workspace, exec);
    }
}

void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, SamplePurpose purpose,
                                  Tensor& output, Tensor top1_probabilities,
                                  const Tensor& live_rows, const ExecutionView& exec) {
    constexpr const char* kOp = "sample_vocabulary_candidates";
    if (!exec.valid()) { throw std::invalid_argument("sample_vocabulary_candidates: invalid ExecutionView"); }
    const auto dev     = exec.device_id();
    const bool has_lse = top1_probabilities.data != nullptr;
    check_contiguous_dtype(candidates, DType::I64, "candidates", dev, kOp, false);
    const int cap   = candidates.ne[0] - (has_lse ? 1 : 0);
    const int batch = candidates.ne[2];
    const int ranks = candidates.ne[3];
    if ((cap != 1 && cap != kSamplerCandidateCap) || candidates.ne[1] != 1 || batch < 1 ||
        ranks < 1 || ranks > 16) {
        throw std::invalid_argument("sample_vocabulary_candidates: invalid candidates shape");
    }
    if (!configs && cap != 1) {
        throw std::invalid_argument("sample_vocabulary_candidates: null configs requires K=1");
    }
    check_contiguous_dtype(output, DType::I32, "output", dev, kOp, false);
    if (output.ne[0] != batch || output.ne[1] != 1) {
        throw std::invalid_argument("sample_vocabulary_candidates: output shape mismatch");
    }
    if (configs) {
        check_contiguous_dtype(logical_positions, DType::I32, "logical_positions", dev, kOp, false);
        if (logical_positions.ne[0] != batch || logical_positions.ne[1] != 1) {
            throw std::invalid_argument("sample_vocabulary_candidates: logical_positions mismatch");
        }
    }
    if (has_lse) {
        check_contiguous_dtype(top1_probabilities, DType::FP32, "top1_probabilities", dev, kOp, false);
        if (top1_probabilities.ne[0] != batch || top1_probabilities.ne[1] != 1) {
            throw std::invalid_argument("sample_vocabulary_candidates: top1_probabilities mismatch");
        }
    }
    check_live_rows(live_rows, batch, dev, kOp);

    if (has_lse) {
        sample_kernel<1><<<static_cast<unsigned>(batch), 32, 0, cuda_stream_of(exec)>>>(
            static_cast<const unsigned long long*>(candidates.data), cap, batch, ranks, configs,
            static_cast<const int*>(logical_positions.data), purpose, static_cast<int*>(output.data),
            static_cast<const int*>(live_rows.data), static_cast<float*>(top1_probabilities.data),
            DeviceLogprobView{});
    } else {
        sample_kernel<0><<<static_cast<unsigned>(batch), 32, 0, cuda_stream_of(exec)>>>(
            static_cast<const unsigned long long*>(candidates.data), cap, batch, ranks, configs,
            static_cast<const int*>(logical_positions.data), purpose, static_cast<int*>(output.data),
            static_cast<const int*>(live_rows.data), nullptr, DeviceLogprobView{});
    }
    CUDA_CHECK(cudaGetLastError());
}

void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, SamplePurpose purpose,
                                  Tensor& output, const LogprobOutputs& logprobs,
                                  const Tensor& live_rows, const ExecutionView& exec) {
    if (!logprobs.enabled()) {
        sample_vocabulary_candidates(candidates, configs, logical_positions, purpose, output,
                                     Tensor{}, live_rows, exec);
        return;
    }
    constexpr const char* kOp = "sample_vocabulary_candidates(logprobs)";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid ExecutionView"); }
    const auto dev = exec.device_id();
    check_contiguous_dtype(candidates, DType::I64, "candidates", dev, kOp, false);
    const int cap   = candidates.ne[0] - 1;
    const int batch = candidates.ne[2];
    const int ranks = candidates.ne[3];
    if ((cap != 1 && cap != kSamplerCandidateCap) || candidates.ne[1] != 1 || batch < 1 ||
        ranks < 1 || ranks > 16) {
        throw std::invalid_argument(std::string(kOp) + ": invalid KeysWithLogprobLse shape");
    }
    if (!configs && cap != 1) {
        throw std::invalid_argument(std::string(kOp) + ": null configs requires K=1");
    }
    check_contiguous_dtype(output, DType::I32, "output", dev, kOp, false);
    if (output.ne[0] != batch || output.ne[1] != 1) {
        throw std::invalid_argument(std::string(kOp) + ": output shape mismatch");
    }
    if (configs) {
        check_contiguous_dtype(logical_positions, DType::I32, "logical_positions", dev, kOp, false);
        if (logical_positions.ne[0] != batch || logical_positions.ne[1] != 1) {
            throw std::invalid_argument(std::string(kOp) + ": logical_positions mismatch");
        }
    }
    const DeviceLogprobView lp_view = validate_logprob_outputs(logprobs, 1, batch, dev, kOp);
    check_live_rows(live_rows, batch, dev, kOp);

    sample_kernel<2><<<static_cast<unsigned>(batch), 32, 0, cuda_stream_of(exec)>>>(
        static_cast<const unsigned long long*>(candidates.data), cap, batch, ranks, configs,
        static_cast<const int*>(logical_positions.data), purpose, static_cast<int*>(output.data),
        static_cast<const int*>(live_rows.data), nullptr, lp_view);
    CUDA_CHECK(cudaGetLastError());
}

void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const LogprobOutputs& logprobs,
                                  const Tensor& live_rows, const ExecutionView& exec) {
    constexpr const char* kOp = "accept_vocabulary_candidates";
    if (!exec.valid() || !configs) {
        throw std::invalid_argument("accept_vocabulary_candidates: invalid exec or null configs");
    }
    const auto dev      = exec.device_id();
    const bool has_lps  = logprobs.enabled();
    check_contiguous_dtype(keys, DType::I64, "keys", dev, kOp, false);
    const int cap   = keys.ne[0] - (has_lps ? 1 : 0);
    const int w     = keys.ne[1];
    const int batch = keys.ne[2];
    const int ranks = keys.ne[3];
    const int d     = w - 1;
    if ((cap != 1 && cap != kSamplerCandidateCap) || w < 2 || w > kMaxVerifyWarps || batch < 1 ||
        ranks < 1 || ranks > 16) {
        throw std::invalid_argument("accept_vocabulary_candidates: invalid keys shape");
    }
    check_device_tensor(drafts, "drafts", dev, kOp, false);
    if (drafts.dtype != DType::I32 || drafts.ne[0] < 1 || drafts.ne[1] != batch ||
        (drafts.nb[0] % 4) != 0 || (drafts.nb[1] % 4) != 0) {
        throw std::invalid_argument("accept_vocabulary_candidates: invalid drafts");
    }
    check_contiguous_dtype(current_extents, DType::I32, "current_extents", dev, kOp, false);
    check_contiguous_dtype(base_positions, DType::I32, "base_positions", dev, kOp, false);
    check_contiguous_dtype(licensed_tokens, DType::I32, "licensed_tokens", dev, kOp, false);
    check_contiguous_dtype(licensed_counts, DType::I32, "licensed_counts", dev, kOp, false);
    if (current_extents.ne[0] != batch || base_positions.ne[0] != batch ||
        licensed_tokens.ne[0] != w || licensed_tokens.ne[1] != batch ||
        licensed_counts.ne[0] != batch) {
        throw std::invalid_argument("accept_vocabulary_candidates: shape mismatch");
    }
    const DeviceLogprobView lp_view = validate_logprob_outputs(logprobs, w, batch, dev, kOp);
    check_live_rows(live_rows, batch, dev, kOp);

    if (has_lps) {
        accept_kernel<true><<<static_cast<unsigned>(batch), static_cast<unsigned>(w * 32), 0,
                              cuda_stream_of(exec)>>>(
            static_cast<const unsigned long long*>(keys.data), cap, d, batch, ranks, configs,
            make_token_rows(drafts), static_cast<const int*>(current_extents.data),
            static_cast<const int*>(base_positions.data), static_cast<int*>(licensed_tokens.data),
            static_cast<int*>(licensed_counts.data), static_cast<const int*>(live_rows.data),
            lp_view);
    } else {
        accept_kernel<false><<<static_cast<unsigned>(batch), static_cast<unsigned>(w * 32), 0,
                               cuda_stream_of(exec)>>>(
            static_cast<const unsigned long long*>(keys.data), cap, d, batch, ranks, configs,
            make_token_rows(drafts), static_cast<const int*>(current_extents.data),
            static_cast<const int*>(base_positions.data), static_cast<int*>(licensed_tokens.data),
            static_cast<int*>(licensed_counts.data), static_cast<const int*>(live_rows.data),
            DeviceLogprobView{});
    }
    CUDA_CHECK(cudaGetLastError());
}

void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const Tensor& live_rows,
                                  const ExecutionView& exec) {
    accept_vocabulary_candidates(keys, configs, drafts, current_extents, base_positions,
                                 licensed_tokens, licensed_counts, LogprobOutputs{}, live_rows, exec);
}

template <bool Exact>
static void accept_vocabulary_candidates_impl(
    const Tensor& keys, const SamplingConfig* configs, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    const Tensor& base_positions, const Tensor& step_nonces, Tensor& licensed_tokens,
    Tensor& licensed_counts, const LogprobOutputs& logprobs, const Tensor& live_rows,
    const ExecutionView& exec) {
    constexpr const char* kOp =
        Exact ? "accept_vocabulary_candidates_exact" : "accept_vocabulary_candidates_sparse";
    if (!exec.valid() || !configs || !is_aligned_ptr(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument(std::string(kOp) + ": invalid exec/configs");
    }
    const auto dev     = exec.device_id();
    const bool has_lps = logprobs.enabled();
    check_contiguous_dtype(keys, DType::I64, "keys", dev, kOp, false);
    const int cap   = keys.ne[0] - (has_lps ? 1 : 0);
    const int w     = keys.ne[1];
    const int batch = keys.ne[2];
    const int ranks = keys.ne[3];
    const int d     = w - 1;
    if ((cap != 1 && cap != kSamplerCandidateCap) || w < 2 || w > kMaxVerifyWarps || batch < 1 ||
        ranks < 1 || ranks > 16) {
        throw std::invalid_argument(std::string(kOp) + ": invalid keys shape");
    }
    check_device_tensor(drafts, "drafts", dev, kOp, false);
    check_device_tensor(candidate_ids, "candidate_ids", dev, kOp, false);
    check_device_tensor(proposal_q, "proposal_q", dev, kOp, false);
    if (drafts.dtype != DType::I32 || drafts.ne[0] < 1 || drafts.ne[1] != batch ||
        candidate_ids.dtype != DType::I32 || candidate_ids.ne[0] < 1 ||
        (!Exact && candidate_ids.ne[0] != kPathCands) || candidate_ids.ne[1] != drafts.ne[0] ||
        candidate_ids.ne[2] != batch || candidate_ids.nb[0] != 4 ||
        proposal_q.dtype != DType::FP32 || proposal_q.ne[0] != candidate_ids.ne[0] ||
        proposal_q.ne[1] != drafts.ne[0] || proposal_q.ne[2] != batch || proposal_q.nb[0] != 4) {
        throw std::invalid_argument(std::string(kOp) + ": proposal shape mismatch");
    }
    check_contiguous_dtype(current_extents, DType::I32, "current_extents", dev, kOp, false);
    check_contiguous_dtype(base_positions, DType::I32, "base_positions", dev, kOp, false);
    check_contiguous_dtype(licensed_tokens, DType::I32, "licensed_tokens", dev, kOp, false);
    check_contiguous_dtype(licensed_counts, DType::I32, "licensed_counts", dev, kOp, false);
    if (current_extents.ne[0] != batch || base_positions.ne[0] != batch ||
        licensed_tokens.ne[0] != w || licensed_tokens.ne[1] != batch ||
        licensed_counts.ne[0] != batch) {
        throw std::invalid_argument(std::string(kOp) + ": shape mismatch");
    }
    const DeviceLogprobView lp_view = validate_logprob_outputs(logprobs, w, batch, dev, kOp);
    check_live_rows(live_rows, batch, dev, kOp);

    if constexpr (Exact) {
        if (drafts.ne[0] != d || drafts.ne[2] != 1 || drafts.ne[3] != 1 ||
            candidate_ids.ne[3] != 1 || proposal_q.ne[3] != 1 || current_extents.numel() != batch ||
            base_positions.numel() != batch ||
            licensed_tokens.numel() != static_cast<std::int64_t>(w) * batch ||
            licensed_counts.numel() != batch || drafts.nb[0] % 4 || drafts.nb[1] % 4 ||
            candidate_ids.nb[1] % 4 || candidate_ids.nb[2] % 4 || proposal_q.nb[1] % 4 ||
            proposal_q.nb[2] % 4) {
            throw std::invalid_argument("accept_vocabulary_candidates_exact: invalid tensor shape");
        }
        if (step_nonces.data) {
            check_contiguous_dtype(step_nonces, DType::U64, "step_nonces", dev, kOp, false);
            if (step_nonces.ne[0] != batch || step_nonces.numel() != batch) {
                throw std::invalid_argument(
                    "accept_vocabulary_candidates_exact: invalid step_nonces");
            }
        }
    }
    if (has_lps) {
        accept_sparse_kernel<true, Exact>
            <<<static_cast<unsigned>(batch), static_cast<unsigned>(w * 32), 0,
               cuda_stream_of(exec)>>>(
                static_cast<const unsigned long long*>(keys.data), cap, d, batch, ranks, configs,
                make_token_rows(drafts), make_sparse_proposal(candidate_ids, proposal_q),
                static_cast<const int*>(current_extents.data),
                static_cast<const int*>(base_positions.data),
                static_cast<int*>(licensed_tokens.data), static_cast<int*>(licensed_counts.data),
                static_cast<const int*>(live_rows.data), lp_view, candidate_ids.ne[0],
                static_cast<const std::uint64_t*>(step_nonces.data));
    } else {
        accept_sparse_kernel<false, Exact>
            <<<static_cast<unsigned>(batch), static_cast<unsigned>(w * 32), 0,
               cuda_stream_of(exec)>>>(
                static_cast<const unsigned long long*>(keys.data), cap, d, batch, ranks, configs,
                make_token_rows(drafts), make_sparse_proposal(candidate_ids, proposal_q),
                static_cast<const int*>(current_extents.data),
                static_cast<const int*>(base_positions.data),
                static_cast<int*>(licensed_tokens.data), static_cast<int*>(licensed_counts.data),
                static_cast<const int*>(live_rows.data), DeviceLogprobView{}, candidate_ids.ne[0],
                static_cast<const std::uint64_t*>(step_nonces.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const LogprobOutputs& logprobs,
                                         const Tensor& live_rows, const ExecutionView& exec) {
    accept_vocabulary_candidates_impl<false>(keys, configs, drafts, candidate_ids, proposal_q,
                                             current_extents, base_positions, {}, licensed_tokens,
                                             licensed_counts, logprobs, live_rows, exec);
}

void accept_vocabulary_candidates_exact(const Tensor& keys, const SamplingConfig* configs,
                                        const Tensor& drafts, const Tensor& candidate_ids,
                                        const Tensor& proposal_q, const Tensor& current_extents,
                                        const Tensor& base_positions, const Tensor& step_nonces,
                                        Tensor& licensed_tokens, Tensor& licensed_counts,
                                        const LogprobOutputs& logprobs, const Tensor& live_rows,
                                        const ExecutionView& exec) {
    accept_vocabulary_candidates_impl<true>(
        keys, configs, drafts, candidate_ids, proposal_q, current_extents, base_positions,
        step_nonces, licensed_tokens, licensed_counts, logprobs, live_rows, exec);
}

void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const Tensor& live_rows,
                                         const ExecutionView& exec) {
    accept_vocabulary_candidates_sparse(keys, configs, drafts, candidate_ids, proposal_q,
                                        current_extents, base_positions, licensed_tokens,
                                        licensed_counts, LogprobOutputs{}, live_rows, exec);
}

std::size_t candidate_selector_path_workspace_capacity_bytes(CandidateSelectorInput input,
                                                             std::int32_t min_steps,
                                                             std::int32_t max_steps,
                                                             std::int32_t min_batch,
                                                             std::int32_t max_batch) {
    if (min_steps < 1 || max_steps < min_steps || min_batch < 1 || max_batch < min_batch) {
        throw std::invalid_argument("candidate_selector_path_workspace_capacity_bytes: invalid range");
    }
    if (input != CandidateSelectorInput::Candidates && input != CandidateSelectorInput::GatheredKeys) {
        throw std::invalid_argument("candidate_selector_path_workspace_capacity_bytes: invalid input");
    }
    return path_transition_bytes(min_steps, max_steps, min_batch, max_batch);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace, const ExecutionView& exec) {
    launch_selector_path_impl(false, nullptr, &candidate_ids, &unary_scores, projected_hidden,
                              anchors, predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, nullptr, drafts, proposal_q, nullptr,
                              live_rows, workspace, exec);
}

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             const Tensor& live_rows, WorkspaceArena& workspace, const ExecutionView& exec) {
    launch_selector_path_impl(true, &keys, nullptr, nullptr, projected_hidden, anchors,
                              predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, &candidate_ids, drafts, proposal_q, nullptr,
                              live_rows, workspace, exec);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             std::int32_t token_domain, const Tensor& base_positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec) {
    launch_selector_path_impl(false, nullptr, &candidate_ids, &unary_scores, projected_hidden,
                              anchors, predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, nullptr, drafts, proposal_q, &confidence,
                              live_rows, workspace, exec);
}

void candidate_selector_path(const Tensor& keys, const Tensor& projected_hidden,
                             const Tensor& anchors, const Weight& predecessor_codebook,
                             const Weight& successor_codebook, std::int32_t token_domain,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& candidate_ids, Tensor& drafts, Tensor& proposal_q,
                             Tensor& confidence, const Tensor& live_rows, WorkspaceArena& workspace,
                             const ExecutionView& exec) {
    launch_selector_path_impl(true, &keys, nullptr, nullptr, projected_hidden, anchors,
                              predecessor_codebook, successor_codebook, token_domain,
                              base_positions, configs, &candidate_ids, drafts, proposal_q,
                              &confidence, live_rows, workspace, exec);
}

void increment_token_counts(const Tensor& token_ids, Tensor& token_counts,
                            const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("increment_token_counts: invalid ExecutionView"); }
    check_contiguous_dtype(token_ids, DType::I32, "token_ids", exec.device_id(),
                           "increment_token_counts", false);
    check_contiguous_dtype(token_counts, DType::I32, "token_counts", exec.device_id(),
                           "increment_token_counts", false);
    if (token_ids.ne[0] <= 0 || token_ids.ne[1] != 1 || token_counts.ne[0] <= 0 ||
        token_counts.ne[1] != 1) {
        throw std::invalid_argument("increment_token_counts: vectors must be non-empty 1D");
    }
    const int n = token_ids.ne[0];
    increment_token_counts_kernel<<<static_cast<unsigned>(div_up(n, 256)), 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(token_ids.data), n,
        static_cast<std::int32_t*>(token_counts.data));
    CUDA_CHECK(cudaGetLastError());
}

void increment_token_counts_batch(const Tensor& token_ids, const Tensor& valid_columns,
                                  const Tensor& slots, Tensor& token_counts,
                                  const ExecutionView& exec) {
    constexpr const char* kOp = "increment_token_counts_batch";
    if (!exec.valid()) { throw std::invalid_argument("increment_token_counts_batch: invalid exec"); }
    const auto dev = exec.device_id();
    check_contiguous_dtype(token_ids, DType::I32, "token_ids", dev, kOp, false);
    check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", dev, kOp, false);
    check_contiguous_dtype(slots, DType::I32, "slots", dev, kOp, false);
    check_device_tensor(token_counts, "token_counts", dev, kOp, false);
    const int t = token_ids.ne[0], b = token_ids.ne[1], v = token_counts.ne[0], s = token_counts.ne[1];
    if (t <= 0 || b < 1 || v <= 0 || s <= 0 || token_ids.ne[2] != 1 || valid_columns.ne[0] != b ||
        slots.ne[0] != b || token_counts.dtype != DType::I32 || token_counts.nb[0] != 4 ||
        token_counts.nb[1] < static_cast<std::int64_t>(v) * 4 || (token_counts.nb[1] % 4) != 0) {
        throw std::invalid_argument("increment_token_counts_batch: invalid tensor shape/stride");
    }
    increment_prefix_counts_kernel<<<static_cast<unsigned>(b), 128, 0, cuda_stream_of(exec)>>>(
        static_cast<const int*>(token_ids.data), static_cast<const int*>(valid_columns.data),
        static_cast<const int*>(slots.data), static_cast<int*>(token_counts.data), t,
        token_counts.nb[1] / 4);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kMarkovTile = 256;
using KeyWord             = unsigned long long;
using Bf                  = __nv_bfloat16;

SelectPlan markov_plan(int rows, int batch, int cap, CandidateFormat format) {
    if (rows <= 0 || batch <= 0 || (cap != 1 && cap != kSamplerCandidateCap) ||
        (format != CandidateFormat::Keys && format != CandidateFormat::KeysWithLse &&
         format != CandidateFormat::KeysWithLogprobLse)) {
        throw std::invalid_argument("markov_logits_candidates: invalid profile");
    }
    const int parts = 1 + (rows - 1) / kMarkovTile;
    const int width = cap + (format != CandidateFormat::Keys);
    auto bytes      = [&](int lists) {
        return (static_cast<std::size_t>(lists) * std::min(batch, kColumnSlab) * width * 8 + 255) &
               ~std::size_t{255};
    };
    return {parts, kMarkovTile, parts > 1 ? bytes(parts) : 0,
            cap > 1 && parts > 512 ? bytes(div_up(parts, kMergeFanInLarge)) : 0};
}

struct MarkovArgs {
    const void* base;
    const Bf* head;
    const Bf* embed;
    const SamplingConfig* configs;
    const int* live;
    TokenRows drafts;
    int step, begin, domain, rows, rank, cap;
    bool fp32, aligned;
    CandidateFormat format;
};

// Head and embedding use the same permutation of each group of 32 features.
// Four lanes read a contiguous 64-byte segment of a row. Taking the two low
// words of every lane, then the two high words, supplies two K=16 fragments.
__device__ __forceinline__ void markov_mma(float* d, unsigned a, unsigned b, unsigned c, unsigned e,
                                           unsigned x, unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}

// A warp owns 32 vocabulary rows. Across batch tiles, adjacent CTAs consume
// the same head before advancing to the next tile.
template <int Columns, bool StreamHead>
__device__ __forceinline__ void markov_project(const MarkovArgs& a, int start, int batch, int n,
                                               float* scores) {
    constexpr int stride = kMarkovTile + 4;
    const int warp       = threadIdx.x / 32;
    const int row        = warp * 32 + (threadIdx.x % 32) / 4;
    const int lane       = threadIdx.x % 4;
    const int b          = threadIdx.x % 32 / 4;
    float acc[Columns / 8][2][4]{};
#pragma unroll
    for (int k = 0; k < 256; k += 32) {
        const int slice = k / 8;
        uint4 head[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v   = min(start + row + i * 8, a.rows - 1);
            const auto* p = reinterpret_cast<const uint4*>(a.head) +
                            static_cast<std::int64_t>(v) * 32 + slice + lane;
            auto& x = head[i];
            if constexpr (StreamHead) {
                x = __ldcs(p);
            } else {
                asm("ld.global.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                    : "l"(p));
            }
        }
#pragma unroll
        for (int j = 0; j < Columns / 8; ++j) {
            const int col  = batch + min(j * 8 + b, n - 1);
            const auto emb = reinterpret_cast<const uint4*>(a.embed)[col * 32 + slice + lane];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto u = head[i * 2], v = head[i * 2 + 1];
                markov_mma(acc[j][i], u.x, v.x, u.y, v.y, emb.x, emb.y);
                markov_mma(acc[j][i], u.z, v.z, u.w, v.w, emb.z, emb.w);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Columns / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                scores[(j * 8 + 2 * lane + t % 2) * stride + row + i * 16 + t / 2 * 8] =
                    acc[j][i][t];
            }
        }
    }
}

__device__ __forceinline__ int markov_cap(const MarkovArgs& a, const SamplingConfig* cfg) {
    const int sample = cfg && cfg->temperature > 0 ? sampling_candidate_cap(*cfg, a.domain) : 1;
    const int lp = cfg && a.format == CandidateFormat::KeysWithLogprobLse ? cfg->logprob_top_k : 0;
    return min(a.cap, max(sample, lp));
}

__device__ __forceinline__ void markov_select(const MarkovArgs& a, int b, int start,
                                              const float* scores, KeyWord* out, bool final) {
    constexpr int items = kMarkovTile / 32;
    const int lane      = threadIdx.x & 31;
    const bool lse      = a.format != CandidateFormat::Keys;
    if (a.live && !a.live[b]) {
        if (lane < a.cap + lse) { out[lane] = 0; }
        return;
    }
    const auto* cfg   = a.configs ? a.configs + b : nullptr;
    const float temp  = cfg ? cfg->temperature : 0;
    const bool unit   = a.format == CandidateFormat::KeysWithLogprobLse;
    const float tau   = unit || temp <= 0 ? 1 : temp;
    const int cap     = markov_cap(a, cfg);
    const int first   = start + lane * items;
    const int token   = a.begin + first;
    const int avail   = min(a.rows - first, a.domain - token);
    const auto offset = static_cast<std::int64_t>(b) * a.rows + first;
    float values[items]{};
    if (avail > 0) {
        if (a.fp32) {
            load_f32x8(static_cast<const float*>(a.base) + offset, avail, a.aligned, values);
        } else {
            Bf base[items];
            load_bf16x8(static_cast<const Bf*>(a.base) + offset, avail, a.aligned, base);
#pragma unroll
            for (int i = 0; i < items; ++i) { values[i] = __bfloat162float(base[i]); }
        }
    }
    const auto mask = cfg ? cfg->mask : SamplingMask{};
    const auto* bits =
        mask.words ? mask.words + static_cast<std::int64_t>(a.step) * mask.stride : nullptr;
    unsigned allowed = load_mask8(bits, token, mask.vocab_begin, mask.stride, avail);
    if (cfg && a.step < cfg->min_tokens_remaining) {
        allowed = apply_banned_mask8(allowed, token, cfg->banned_tokens, cfg->num_banned_tokens);
    }
#pragma unroll
    for (int i = 0; i < items; ++i) { values[i] += scores[lane * items + i]; }
    if (cfg && (cfg->presence_penalty != 0 || cfg->frequency_penalty != 0 ||
                cfg->repetition_penalty != 1)) {
        int counts[items]{};
        if (cfg->token_counts && avail > 0) {
            load_i32x8(cfg->token_counts + token, avail, (token & 3) == 0, counts);
        }
        for (int d = 0; d < a.step; ++d) {
            const int draft = a.drafts[b][d];
#pragma unroll
            for (int i = 0; i < items; ++i) { counts[i] += draft == token + i; }
        }
#pragma unroll
        for (int i = 0; i < items; ++i) {
            values[i] = sampling_penalized_logit_params(values[i], cfg->presence_penalty,
                                                        cfg->frequency_penalty,
                                                        cfg->repetition_penalty, counts[i]);
        }
    }
    unsigned keys[items];
    float high = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const float x    = values[i];
        const bool valid = (allowed & (1u << i)) && !isnan(x);
        keys[i]          = valid ? ordered_score_bits(x) : 0;
        if (valid && isfinite(x)) { high = fmaxf(high, x); }
    }
    if (lse) {
        high      = warp_max(high);
        float sum = 0;
#pragma unroll
        for (int i = 0; i < items; ++i) {
            if (keys[i] && isfinite(values[i])) {
                sum += __expf(scaled_score_difference(values[i], high, tau));
            }
        }
        sum = warp_reduce_sum(sum);
        if (!lane) { write_mass(sum, out + a.cap, final); }
    }
    // Reduce scores and then the first matching ID. A zero score key is
    // reserved for masked entries. Local keys stay in registers throughout.
    KeyWord result = 0;
#pragma unroll 1
    for (int j = 0; j < cap; ++j) {
        unsigned best = 0;
#pragma unroll
        for (int i = 0; i < items; ++i) { best = max(best, keys[i]); }
        best   = __reduce_max_sync(0xffffffffU, best);
        int id = INT_MAX;
#pragma unroll
        for (int i = items - 1; i >= 0; --i) { id = keys[i] == best ? token + i : id; }
        id = __reduce_min_sync(0xffffffffU, id);
        if (j == lane && best) { result = (KeyWord(best) << 32) | ~static_cast<unsigned>(id); }
#pragma unroll
        for (int i = 0; i < items; ++i) {
            if (id == token + i) { keys[i] = 0; }
        }
    }
    if (lane < a.cap) { out[lane] = result; }
}

enum class MarkovProjection { Generic, Warp, Mma, StreamingMma };

template <int Columns, MarkovProjection Projection>
__global__ void markov_partial(MarkovArgs a, int offset, int batch, int blocks, KeyWord* partial) {
    constexpr int stride = kMarkovTile + 4;
    __shared__ float scores[Columns][stride];
    const int part  = blockIdx.x / blocks;
    const int first = (blockIdx.x % blocks) * Columns;
    const int n     = min(Columns, batch - first);
    const int start = kMarkovTile * part;
    if constexpr (Projection == MarkovProjection::Warp) {
        // A warp reads whole 512-byte weight rows. Keep its slice of each
        // embedding in registers and interleave rows from successive warps.
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        Bf16Vector<8> x[Columns];
#pragma unroll
        for (int c = 0; c < Columns; ++c)
            x[c] = Bf16Vector<8>::load(a.embed + 256 * (offset + first + min(c, n - 1)) + lane * 8);
#pragma unroll(Columns <= 4 ? 8 : 4)
        for (int j = 0; j < 32; ++j) {
            const int v = warp + j * 8;
            const auto w =
                Bf16Vector<8>::load(a.head + 256LL * min(start + v, a.rows - 1) + lane * 8);
#pragma unroll
            for (int c = 0; c < Columns; ++c) {
                float val = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    val += __bfloat162float(w.word[i]) * __bfloat162float(x[c].word[i]);
                val = warp_reduce_sum(val);
                if (!lane) scores[c][v] = val;
            }
        }
    } else if constexpr (Projection != MarkovProjection::Generic) {
        markov_project<Columns, Projection == MarkovProjection::StreamingMma>(
            a, start, offset + first, n, scores[0]);
    } else {
        const int v = start + threadIdx.x;
        for (int j = 0; j < n; ++j) {
            float sum = 0;
            if (v < a.rows) {
                const auto base = static_cast<std::int64_t>(v) * a.rank;
                const auto emb  = static_cast<std::int64_t>(offset + first + j) * a.rank;
                for (int i = 0; i < a.rank; ++i) {
                    sum = fmaf(__bfloat162float(a.head[base + i]),
                               __bfloat162float(a.embed[emb + i]), sum);
                }
            }
            scores[j][threadIdx.x] = sum;
        }
    }
    __syncthreads();
    const int parts = gridDim.x / blocks;
    for (int j = threadIdx.x / 32; j < n; j += kBlockThreads / 32) {
        const auto record = static_cast<std::int64_t>(first + j) * parts + part;
        markov_select(a, offset + first + j, start, scores[j],
                      partial + record * (a.cap + (a.format != CandidateFormat::Keys)), parts == 1);
    }
}

// A lane owns a sorted list. Ties among lists always favor the lower
// lane because consecutive lists cover increasing ranges of global IDs.
template <int Cached>
__device__ KeyWord markov_merge_warp(KeyWord* prefix, const KeyWord* list, int count) {
    const int lane = threadIdx.x & 31;
    int cursor     = 0;
    KeyWord result = 0;
#pragma unroll 2
    for (int j = 0; j < kSamplerCandidateCap; ++j) {
        KeyWord k = 0;
        if (lane < count) {
            if constexpr (Cached == kSamplerCandidateCap)
                k = prefix[cursor];
            else
                k = cursor < Cached ? prefix[0] : list[cursor];
        }
        const auto score    = static_cast<unsigned>(k >> 32);
        const unsigned best = __reduce_max_sync(0xffffffffU, score);
        const auto winner   = __ffs(__ballot_sync(0xffffffffU, score == best)) - 1;
        const auto key      = __shfl_sync(0xffffffffU, k, winner);
        if (lane == j) { result = key; }
        if constexpr (Cached != kSamplerCandidateCap) {
            // Fixed indices keep the prefix in registers. Only the winning
            // lane consumes an entry. Skewed lists fall back to global memory.
            if (lane == winner) {
#pragma unroll
                for (int i = 1; i < Cached; ++i) { prefix[i - 1] = prefix[i]; }
            }
        }
        cursor += lane == winner;
    }
    return result;
}

template <int Threads>
__global__ void markov_merge(MarkovArgs a, const KeyWord* in, int parts, KeyWord* out, int offset) {
    constexpr int cached = 5;
    constexpr int warps  = Threads / 32;
    constexpr int cap    = kSamplerCandidateCap;
    KeyWord prefix[cached]{};
    __shared__ KeyWord winners[warps][cap];
    const int b    = offset + blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const bool lse  = a.format != CandidateFormat::Keys;
    const int width = cap + lse;
    auto* result    = out + blockIdx.x * width;
    if (a.live && !a.live[b]) {
        if (tid < width) { result[tid] = 0; }
        return;
    }
    const auto* list = in + (static_cast<std::int64_t>(blockIdx.x) * parts + tid) * width;
    // Most lists contribute at most one key. Stage only the leading prefix,
    // following the original list on skewed distributions.
    SoftmaxMass mass;
    if (tid < parts) {
#pragma unroll
        for (int i = 0; i < cached; ++i) { prefix[i] = list[i]; }
        if (lse) { mass = read_mass(list, cap); }
    }
    if (lse) {
        const float tau = a.format == CandidateFormat::KeysWithLse && a.configs[b].temperature > 0
                              ? a.configs[b].temperature
                              : 1.F;
        mass            = block_softmax_mass<Threads>(mass, tau);
        if (!tid) { write_mass(mass.sum, result + cap, true); }
    }
    const auto key = markov_merge_warp<cached>(prefix, list, parts - warp * 32);
    if (lane < cap) { winners[warp][lane] = key; }
    __syncthreads();
    if (warp == 0) {
        const auto merged = markov_merge_warp<cap>(winners[lane % warps], nullptr, warps);
        if (lane < cap) { result[lane] = lane < markov_cap(a, a.configs + b) ? merged : 0; }
    }
}

template <CandidateFormat Format>
void merge_markov(const MarkovArgs& a, int lists, int offset, int batch, KeyWord* partial,
                  KeyWord* next, KeyWord* result, cudaStream_t stream) {
    if (a.cap == 1) {
        merge_greedy<Format>
            <<<batch, 128, 0, stream>>>(partial, result, lists, a.configs, a.live, 1, offset);
        return;
    }
    while (lists > 1) {
        const int groups = div_up(lists, kMergeFanInLarge);
        merge_topk<16, Format><<<dim3(groups, batch), kBlockThreads, 0, stream>>>(
            partial, groups == 1 ? result : next, lists, groups, a.configs, 1, offset, a.live);
        std::swap(partial, next);
        lists = groups;
    }
}

} // namespace

std::size_t markov_logits_candidates_workspace_capacity_bytes(std::int32_t rows, std::int32_t batch,
                                                              std::int32_t cap,
                                                              CandidateFormat format) {
    return markov_plan(rows, batch, cap, format).bytes();
}

void markov_logits_candidates(const Tensor& base, const Tensor& embed, const Weight& head,
                              std::int32_t begin, std::int32_t domain,
                              const SamplingConfig* configs, const Tensor& drafts,
                              std::int32_t step, const Tensor& live, CandidateFormat format,
                              Tensor& out, WorkspaceArena& workspace, const ExecutionView& exec) {
    constexpr const char* op = "markov_logits_candidates";
    if (!exec.valid()) { throw std::invalid_argument("markov_logits_candidates: invalid exec"); }
    const int dev = exec.device_id(), rows = base.ne[0], batch = base.ne[1], rank = embed.ne[0];
    check_contiguous_dtype(base, base.dtype, "base_logits", dev, op, false);
    check_contiguous_dtype(embed, DType::BF16, "markov_embed", dev, op, false);
    check_contiguous_dtype(out, DType::I64, "out", dev, op, false);
    check_live_rows(live, batch, dev, op);
    const int cap   = out.ne[0] - (format != CandidateFormat::Keys);
    const auto plan = markov_plan(rows, batch, cap, format);
    if ((base.dtype != DType::BF16 && base.dtype != DType::FP32) || base.ne[2] != 1 ||
        base.ne[3] != 1 || embed.ne[1] != batch || embed.ne[2] != 1 || embed.ne[3] != 1 ||
        rank < 1 || begin < 0 || domain <= 0 || out.ne[1] != 1 || out.ne[2] != batch ||
        out.ne[3] != 1 || (!configs && cap != 1) ||
        (configs && !is_aligned_ptr(configs, alignof(SamplingConfig)))) {
        throw std::invalid_argument(
            "markov_logits_candidates: invalid logits, embedding or selection");
    }
    if (!is_device_memory(head.memory_kind) || head.device_id != dev || !head.qdata ||
        head.qtype != QType::BF16 || head.layout != QuantLayout::Contiguous || head.ndim != 2 ||
        head.n != rows || head.k != rank || head.shape[0] != rows || head.shape[1] != rank ||
        head.padded_shape[0] != rows || head.padded_shape[1] != rank) {
        throw std::invalid_argument("markov_logits_candidates: invalid Markov head");
    }
    if (drafts.data) {
        check_device_tensor(drafts, "drafts", dev, op, false);
        if (drafts.dtype != DType::I32 || drafts.ne[1] != batch || drafts.ne[2] != 1 ||
            drafts.ne[3] != 1 || drafts.nb[0] % 4 || drafts.nb[1] % 4) {
            throw std::invalid_argument("markov_logits_candidates: invalid drafts");
        }
    }
    if (step < 0 || step > (drafts.data ? drafts.ne[0] : 0)) {
        throw std::invalid_argument("markov_logits_candidates: invalid step");
    }
    check_disjoint(out, base, "out and logits", op);
    check_disjoint(out, embed, "out and embedding", op);
    auto scope     = workspace.scope();
    KeyWord *first = nullptr, *second = nullptr;
    if (plan.bytes()) {
        const auto scratch = workspace.alloc_bytes(plan.bytes());
        if (!is_device_memory(scratch.kind) || scratch.device_id != dev) {
            throw std::invalid_argument("markov_logits_candidates: invalid workspace");
        }
        first  = reinterpret_cast<KeyWord*>(scratch.data);
        second = first + plan.first_bytes / 8;
    }
    const bool fp32    = base.dtype == DType::FP32;
    const bool aligned = is_aligned_ptr(base.data, 16) && rows % (fp32 ? 4 : 8) == 0;
    const MarkovArgs args{base.data,
                          static_cast<const Bf*>(head.qdata),
                          static_cast<const Bf*>(embed.data),
                          configs,
                          static_cast<const int*>(live.data),
                          make_token_rows(drafts),
                          step,
                          begin,
                          domain,
                          rows,
                          rank,
                          cap,
                          fp32,
                          aligned,
                          format};
    const auto stream = cuda_stream_of(exec);
    for (int offset = 0; offset < batch; offset += kColumnSlab) {
        const int n = std::min(kColumnSlab, batch - offset);
        auto* result =
            static_cast<KeyWord*>(out.data) + static_cast<std::int64_t>(offset) * out.ne[0];
        auto* partial = plan.partials == 1 ? result : first;
        auto launch   = [&]<int Columns, MarkovProjection Projection>() {
            const int blocks = div_up(n, Columns);
            markov_partial<Columns, Projection>
                <<<plan.partials * blocks, kBlockThreads, 0, stream>>>(args, offset, n, blocks,
                                                                         partial);
        };
        if (rank != 256 || !is_aligned_ptr(head.qdata, 16) || !is_aligned_ptr(embed.data, 16)) {
            launch.template operator()<1, MarkovProjection::Generic>();
        } else if (n == 1) {
            launch.template operator()<1, MarkovProjection::Warp>();
        } else if (n == 2) {
            launch.template operator()<2, MarkovProjection::Warp>();
        } else if (n <= 4) {
            launch.template operator()<4, MarkovProjection::Warp>();
        } else if (n <= 8) {
            launch.template operator()<8, MarkovProjection::Warp>();
        } else {
            const auto& hw    = target_chip_profile(dev);
            const int sms     = exec.multiprocessor_count();
            const int tiles8  = div_up(n, 8);
            const int tiles16 = div_up(n, 16);
            // Eight columns give each warp one selection pass. Split short grids
            // for parallelism. Otherwise budget one cold head read plus the extra
            // L2 requests from splitting (a half-empty last tile costs no split).
            const int grid16 = plan.partials * tiles16;
            if (grid16 >= 2 * sms && (1 + tiles8 - tiles16) * hw.hbm_bw_gbps > hw.l2_bw_gbps) {
                launch.template operator()<16, MarkovProjection::Mma>();
            } else if (plan.partials * tiles8 < 16 * sms) {
                // Prefetch the next 64 bytes on short grids. The measured
                // crossover to streaming loads is about 16 CTAs per SM.
                launch.template operator()<8, MarkovProjection::Mma>();
            } else {
                launch.template operator()<8, MarkovProjection::StreamingMma>();
            }
        }
        if (plan.partials == 1) { continue; }
        if (cap > 1 && plan.partials <= 512) {
            if (plan.partials <= 256) {
                markov_merge<256>
                    <<<n, 256, 0, stream>>>(args, partial, plan.partials, result, offset);
            } else {
                markov_merge<512>
                    <<<n, 512, 0, stream>>>(args, partial, plan.partials, result, offset);
            }
            continue;
        }
        auto merge = [&]<CandidateFormat F>() {
            merge_markov<F>(args, plan.partials, offset, n, partial, second, result, stream);
        };
        switch (format) {
        case CandidateFormat::Keys:
            merge.template operator()<CandidateFormat::Keys>();
            break;
        case CandidateFormat::KeysWithLse:
            merge.template operator()<CandidateFormat::KeysWithLse>();
            break;
        case CandidateFormat::KeysWithLogprobLse:
            merge.template operator()<CandidateFormat::KeysWithLogprobLse>();
            break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void markov_logits_candidates(const Tensor& base_logits, const Tensor& prev_tokens,
                              const Weight& markov_embed_table, const Weight& markov_head,
                              std::int32_t token_begin, std::int32_t token_domain,
                              const SamplingConfig* configs, const Tensor& drafts,
                              std::int32_t step_index, const Tensor& live_rows,
                              CandidateFormat format, Tensor& out, Tensor* markov_embed_out,
                              WorkspaceArena& workspace, const ExecutionView& exec) {
    (void)base_logits;
    (void)prev_tokens;
    (void)markov_embed_table;
    (void)markov_head;
    (void)token_begin;
    (void)token_domain;
    (void)configs;
    (void)drafts;
    (void)step_index;
    (void)live_rows;
    (void)format;
    (void)out;
    (void)markov_embed_out;
    (void)workspace;
    (void)exec;
    throw std::runtime_error("markov_logits_candidates(fused lookup): not yet implemented");
}

void sample_proposal_candidates(const Tensor& keys, CandidateFormat format,
                                const SamplingConfig* configs, const Tensor& base_positions,
                                const Tensor& step_nonces, std::int32_t step_index,
                                const Tensor& live_rows, Tensor& drafts,
                                Tensor& proposal_candidate_ids, Tensor& proposal_probs,
                                const ExecutionView& exec) {
    (void)keys;
    (void)format;
    (void)configs;
    (void)base_positions;
    (void)step_nonces;
    (void)step_index;
    (void)live_rows;
    (void)drafts;
    (void)proposal_candidate_ids;
    (void)proposal_probs;
    (void)exec;
    throw std::runtime_error("sample_proposal_candidates: not yet implemented");
}

namespace {

template <class P, bool Vector, int Threads = kBlockThreads, int Packs = 0, int Columns = 1>
__global__ void confidence_kernel(const Bf* hidden, const Bf* embed, const P* proj, float* out,
                                  int h, int rank) {
    const auto col = static_cast<std::int64_t>(blockIdx.x) * Columns;
    hidden += col * h;
    embed += col * rank;
    float sum[Columns]{};
    if constexpr (Vector) {
        float acc[Columns][8]{};
#pragma unroll 3
        for (int group = 0; group < (Packs ? Packs : (h + rank + Threads * 8 - 1) / (Threads * 8));
             ++group) {
            const int i = (group * Threads + threadIdx.x) * 8;
            if (!Packs && i >= h + rank) break;
            using ProjVector =
                std::conditional_t<std::is_same_v<P, float>, F32Vector<8>, Bf16Vector<8>>;
            const auto w = ProjVector::load(proj + i);
#pragma unroll
            for (int c = 0; c < Columns; ++c) {
                const auto x =
                    Bf16Vector<8>::load(i < h ? hidden + c * h + i : embed + c * rank + (i - h));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[c][j] += static_cast<float>(w.word[j]) * __bfloat162float(x.word[j]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { sum[c] += acc[c][j]; }
        }
    } else {
        for (int i = threadIdx.x; i < h + rank; i += Threads) {
            const float x = __bfloat162float(i < h ? hidden[i] : embed[i - h]);
            sum[0] += static_cast<float>(proj[i]) * x;
        }
    }
    __shared__ float sums[Columns][Threads / 32];
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        sum[c] = block_reduce_sum<Threads>(sum[c], sums[c]);
        if (!threadIdx.x) { out[col + c] = sum[c]; }
    }
}

} // namespace

void markov_confidence_head(const Tensor& hidden, const Tensor& embed, const Tensor& proj,
                            Tensor& out, const ExecutionView& exec) {
    constexpr const char* op = "markov_confidence_head";
    if (!exec.valid()) { throw std::invalid_argument("markov_confidence_head: invalid exec"); }
    const int dev = exec.device_id();
    check_contiguous_dtype(hidden, DType::BF16, "hidden", dev, op, false);
    check_contiguous_dtype(embed, DType::BF16, "markov_embeds", dev, op, false);
    check_contiguous_dtype(proj, proj.dtype, "proj", dev, op, false);
    check_contiguous_dtype(out, DType::FP32, "out", dev, op, false);
    const int h = hidden.ne[0], rank = embed.ne[0];
    if ((proj.dtype != DType::BF16 && proj.dtype != DType::FP32) ||
        proj.ne[0] != static_cast<std::int64_t>(h) + rank || proj.numel() != proj.ne[0] ||
        hidden.ne[3] != 1 || embed.ne[3] != 1 || hidden.ne[1] != embed.ne[1] ||
        hidden.ne[2] != embed.ne[2] || out.ne[0] != hidden.ne[1] || out.ne[1] != hidden.ne[2] ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("markov_confidence_head: invalid shapes or projection type");
    }
    check_disjoint(out, hidden, "out and hidden", op);
    check_disjoint(out, embed, "out and embedding", op);
    check_disjoint(out, proj, "out and projection", op);
    const bool vec = ((h | rank) & 7) == 0 && is_aligned_ptr(hidden.data, 16) &&
                     is_aligned_ptr(embed.data, 16) && is_aligned_ptr(proj.data, 16);
    auto launch = [&]<class P>() {
        // 5376 features fill either one vector on 21 warps or three
        // per lane on seven warps. Pair columns only with enough parallelism.
        const bool full   = vec && h + rank == 5376;
        const bool single = full && out.numel() <= 8;
        const bool pair   = full && out.numel() >= 256 && out.numel() % 2 == 0;
        auto kernel       = pair     ? confidence_kernel<P, true, 224, 3, 2>
                            : single ? confidence_kernel<P, true, 672, 1>
                            : full   ? confidence_kernel<P, true, 224, 3>
                            : vec    ? confidence_kernel<P, true>
                                     : confidence_kernel<P, false>;
        kernel<<<static_cast<unsigned>(out.numel() / (pair ? 2 : 1)),
                 single ? 672
                 : full ? 224
                        : kBlockThreads,
                 0, cuda_stream_of(exec)>>>(
            static_cast<const Bf*>(hidden.data), static_cast<const Bf*>(embed.data),
            static_cast<const P*>(proj.data), static_cast<float*>(out.data), h, rank);
    };
    if (proj.dtype == DType::FP32) {
        launch.template operator()<float>();
    } else {
        launch.template operator()<Bf>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
