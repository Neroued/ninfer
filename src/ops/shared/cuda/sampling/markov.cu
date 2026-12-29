#include "sampling_common.cuh"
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
using namespace sampling_detail;

constexpr int kBlockThreads    = 256;
constexpr int kColumnSlab      = 65535;
constexpr int kMergeFanInLarge = (kBlockThreads * 16) / kMarkovProposalCandidates; // 204

// -----------------------------------------------------------------------------
// Online softmax mass (overflow-safe temperature-scaled difference)
// -----------------------------------------------------------------------------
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

    __device__ __forceinline__ TokenRow operator[](int row) const {
        return {data ? data + row * row_stride : nullptr, column_stride};
    }
};

TokenRows make_token_rows(const Tensor& t) {
    if (!t.data) { return {}; }
    return {static_cast<const std::int32_t*>(t.data), t.nb[0] / 4, t.nb[1] / 4};
}

__device__ __forceinline__ int sampling_candidate_cap(int top_k, int vocab) {
    int cap = kMarkovProposalCandidates;
    if (top_k > 0 && top_k < cap) { cap = top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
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

struct KeyGreater {
    template <class T>
    __device__ __forceinline__ bool operator()(T lhs, T rhs) const {
        return lhs > rhs;
    }
};

template <int Threads, int Items, class KeyType = unsigned long long>
struct ThresholdSelection {
    static constexpr int kTile = Threads * Items;
    static_assert(Threads > kMarkovProposalCandidates && std::has_single_bit(unsigned(Threads)));
    static_assert(std::has_single_bit(unsigned(kTile)) && kTile <= 65536);
    using Key       = KeyType;
    using MaxSort   = cub::BlockMergeSort<Key, Threads, 1>;
    using SmallSort = cub::WarpMergeSort<Key, 1>;
    using FinalSort = cub::WarpMergeSort<Key, 4>;

    struct Storage {
        union {
            typename MaxSort::TempStorage maxima;
            typename SmallSort::TempStorage small;
            typename FinalSort::TempStorage final;
            Key warp_maxima[Threads / 32];
        } sort;

        Key candidates[kMarkovProposalCandidates * Items];
        Key scratch[kMarkovProposalCandidates *
                    ((kMarkovProposalCandidates * Items + Threads - 1) / Threads)];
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
            if (valid & (1U << lane)) { output[first + __popc(valid & ((1U << lane) - 1U))] = key; }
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
                keys[i] = idx < count ? (current ? storage.scratch : storage.candidates)[idx] : 0;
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
    int partials             = 0;
    int tile                 = 0;
    std::size_t first_bytes  = 0;
    std::size_t second_bytes = 0;

    [[nodiscard]] std::size_t bytes() const noexcept { return first_bytes + second_bytes; }
};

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
        dst[0]          = lo.x;
        dst[1]          = lo.y;
        dst[2]          = lo.z;
        dst[3]          = lo.w;
        dst[4]          = hi.x;
        dst[5]          = hi.y;
        dst[6]          = hi.z;
        dst[7]          = hi.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) { dst[j] = j < avail ? src[j] : 0.0F; }
    }
}

// Supports both global mask (vocab_begin == 0) AND shard-local XGrammar bitset (vocab_begin ==
// token_begin). Always bounds-checked against mask_stride_words * 32 so out-of-shard reads can
// never occur.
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

template <CandidateFormat Format>
__global__ void merge_greedy(const unsigned long long* input, unsigned long long* output,
                             int partials, const SamplingRowDesc* configs, const int* valid,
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
                    int groups, const SamplingRowDesc* configs, int tokens,
                    std::int64_t column_offset, const int* valid) {
    constexpr bool RelativeLse = (Format != CandidateFormat::Keys);
    constexpr bool UnitTempLse = (Format == CandidateFormat::KeysWithLogprobLse);
    constexpr int kFanIn       = (kBlockThreads * MergeItems) / kMarkovProposalCandidates;
    constexpr int width        = kMarkovProposalCandidates + (RelativeLse ? 1 : 0);
    const int tid              = static_cast<int>(threadIdx.x);
    const auto column          = column_offset + static_cast<std::int64_t>(blockIdx.y);
    const int b                = static_cast<int>(column / tokens);
    auto* result = output + (static_cast<std::int64_t>(blockIdx.y) * groups + blockIdx.x) * width;
    if (valid && static_cast<int>(column % tokens) >= valid[b]) {
        if (tid < width) { result[tid] = 0ULL; }
        return;
    }

    const int begin = static_cast<int>(blockIdx.x) * kFanIn;
    const auto& cfg = configs[b];
    const int sampling_cap =
        cfg.temperature > 0.0F ? sampling_candidate_cap(cfg.top_k, kMarkovProposalCandidates) : 1;
    const int lp_cap = (UnitTempLse && cfg.logprob_top_k > 0)
                           ? min(cfg.logprob_top_k, kMarkovProposalCandidates)
                           : 1;
    const int cap    = max(sampling_cap, lp_cap);
    const float temperature =
        UnitTempLse ? 1.0F : (cfg.temperature > 0.0F ? cfg.temperature : 1.0F);
    const auto* records = input + (static_cast<std::int64_t>(blockIdx.y) * lists + begin) * width;
    const int count     = min(lists - begin, kFanIn);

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
            if constexpr (RelativeLse) {
                mass.merge(read_mass(rec, kMarkovProposalCandidates), temperature);
            }
        }
        best = block_reduce_max_key(best, storage.warp_keys);
        if (tid == 0) {
            result[0] = best;
        } else if (tid < kMarkovProposalCandidates) {
            result[tid] = 0ULL;
        }
        if constexpr (RelativeLse) {
            mass = block_softmax_mass<kBlockThreads>(mass, temperature);
            if (tid == 0) { write_mass(mass.sum, result + kMarkovProposalCandidates, groups == 1); }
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
    if (tid >= cap && tid < kMarkovProposalCandidates) { result[tid] = 0ULL; }

    if constexpr (RelativeLse) {
        SoftmaxMass mass;
        for (int i = tid; i < count; i += kBlockThreads) {
            mass.merge(read_mass(records + static_cast<std::int64_t>(i) * width,
                                 kMarkovProposalCandidates),
                       temperature);
        }
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) { write_mass(mass.sum, result + kMarkovProposalCandidates, groups == 1); }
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

__device__ double exact_uniform(unsigned long long seed, unsigned long long nonce, int pos,
                                SamplePurpose purpose) {
    auto key = sampling_splitmix64(seed ^ (nonce * 0xD6E8FEB86659FD93ULL));
    key      = sampling_splitmix64(key ^ static_cast<unsigned>(pos));
    key      = sampling_splitmix64(key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(
                                         static_cast<std::int32_t>(purpose)))
                                     << 32));
    return static_cast<double>(key >> 11) * 0x1p-53;
}

constexpr int kMarkovTile = 256;
using KeyWord             = unsigned long long;
using Bf                  = __nv_bfloat16;

SelectPlan markov_plan(int rows, int batch, int cap, CandidateFormat format) {
    if (rows <= 0 || batch <= 0 || (cap != 1 && cap != kMarkovProposalCandidates) ||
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
    std::int64_t base_stride;
    const Bf* head;
    const Bf* embed;
    const int* prev_tokens;
    std::int64_t prev_stride;
    Bf* embed_out;
    const SamplingRowDesc* configs;
    ShardedGrammarMaskTable masks;
    const int* live;
    TokenRows drafts;
    int step, begin, domain, rows, rank, cap;
    bool fp32, aligned, embed_out_aligned;
    CandidateFormat format;
};

// Proposal penalties apply to the generated draft prefix. Committed
// prompt/output history is applied by the target vocabulary reduction.
struct DraftPenalties {
    float presence, frequency, repetition;
};

__device__ __forceinline__ DraftPenalties draft_penalties(const SamplingRowDesc& row) {
    return {row.flags & SamplingRowDesc::kFlagHasOutputPen ? row.presence_penalty : 0.F,
            row.flags & SamplingRowDesc::kFlagHasFreqPen ? row.frequency_penalty : 0.F,
            row.flags & SamplingRowDesc::kFlagHasRepPen ? row.repetition_penalty : 1.F};
}

__device__ __forceinline__ const unsigned* mask_words(const MarkovArgs& a,
                                                      const SamplingRowDesc& row) {
    return row.flags & SamplingRowDesc::kFlagHasMask
               ? a.masks.words + (row.mask_slot + a.step) * a.masks.stride_words
               : nullptr;
}

__device__ __forceinline__ void store_bf16_vec8(Bf* dst, uint4 v, bool aligned16) {
    if (aligned16) {
        *reinterpret_cast<uint4*>(dst) = v;
    } else {
        Bf tmp[8];
        std::memcpy(tmp, &v, sizeof(v));
#pragma unroll
        for (int i = 0; i < 8; ++i) { dst[i] = tmp[i]; }
    }
}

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

__device__ __forceinline__ int markov_cap(const MarkovArgs& a, const SamplingRowDesc* cfg) {
    const int sample = cfg->temperature > 0 ? sampling_candidate_cap(cfg->top_k, a.domain) : 1;
    const int lp     = a.format == CandidateFormat::KeysWithLogprobLse ? cfg->logprob_top_k : 0;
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
    const auto* cfg   = a.configs + b;
    const float temp  = cfg->temperature;
    const bool unit   = a.format == CandidateFormat::KeysWithLogprobLse;
    const float tau   = unit || temp <= 0 ? 1 : temp;
    const int cap     = markov_cap(a, cfg);
    const int first   = start + lane * items;
    const int token   = a.begin + first;
    const int avail   = min(a.rows - first, a.domain - token);
    const auto offset = static_cast<std::int64_t>(b) * a.base_stride + first;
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
    unsigned allowed =
        load_mask8(mask_words(a, *cfg), token, a.masks.vocab_origin, a.masks.stride_words, avail);
    if (a.step < cfg->min_tokens_remaining) {
        allowed = apply_banned_mask8(allowed, token, cfg->banned_tokens, cfg->num_banned_tokens);
    }
#pragma unroll
    for (int i = 0; i < items; ++i) { values[i] += scores[lane * items + i]; }
    const auto pen = draft_penalties(*cfg);
    if (a.step && (pen.presence != 0 || pen.frequency != 0 || pen.repetition != 1)) {
        int counts[items]{};
        for (int d = 0; d < a.step; ++d) {
            const int draft = a.drafts[b][d];
#pragma unroll
            for (int i = 0; i < items; ++i) { counts[i] += draft == token + i; }
        }
#pragma unroll
        for (int i = 0; i < items; ++i) {
            values[i] = sampling_penalized_logit_params(values[i], pen.presence, pen.frequency,
                                                        pen.repetition, counts[i]);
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

constexpr int kMarkovWarpThreads = 128; // 4 warps * 32 rows/warp -> 8 warps/SM @ 96 CTAs
constexpr int kMarkovMmaTile     = 64;  // 4 m-warps * 16 rows * 2-way split-K = 64 rows (32 KB/CTA)
constexpr int kMarkovMmaThreads  = 256; // 8 warps
constexpr int kMarkovHoistDrafts = 4;
constexpr int kMarkovHoistBanned = 2;

inline bool markov_device_supports_pdl(int dev) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (static_cast<unsigned>(dev) < 64U) {
        static std::atomic<int> cached[64]{};
        int v = cached[dev].load(std::memory_order_relaxed);
        if (v != 0) { return v > 0; }
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        v = (major >= 9) ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
        return v > 0;
    }
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major >= 9;
#else
    (void)dev;
    return false;
#endif
}

template <class... KernelArgs, class... CallArgs>
inline void markov_launch_dependent(bool use_pdl, dim3 grid, dim3 block, cudaStream_t stream,
                                    void (*kernel)(KernelArgs...), CallArgs&&... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (use_pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream           = stream;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<CallArgs>(args)...));
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<grid, block, 0, stream>>>(std::forward<CallArgs>(args)...);
    CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ void markov_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void markov_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ float markov_fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ KeyWord markov_warp_max_u64(KeyWord k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const KeyWord oth = __shfl_xor_sync(0xffffffffU, k, off);
        if (oth > k) { k = oth; }
    }
    return k;
}

__device__ __forceinline__ KeyWord markov_warp_sort_desc_u64(KeyWord val, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const KeyWord ov = __shfl_xor_sync(0xffffffffU, val, stride);
            const bool lo    = (lane & stride) == 0;
            const bool swap  = (lo == dir) ? (val < ov) : (val > ov);
            if (swap) { val = ov; }
        }
    }
    return val;
}

__device__ __forceinline__ KeyWord markov_warp_bitonic_merge_desc_u64(KeyWord val, int lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const KeyWord ov = __shfl_xor_sync(0xffffffffU, val, stride);
        const bool lo    = (lane & stride) == 0;
        const bool swap  = lo ? (val < ov) : (val > ov);
        if (swap) { val = ov; }
    }
    return val;
}

// Given two descending-sorted 32-lane arrays `a` and `b`, returns the exact descending top-32
// of `a U b` via Batcher's Bitonic Half-Cleaner in 6 warp shuffles (zero SMEM, zero CUB!).
__device__ __forceinline__ KeyWord markov_warp_merge_top32_desc_u64(KeyWord a, KeyWord b,
                                                                    int lane) {
    const KeyWord b_rev = __shfl_sync(0xffffffffU, b, 31 - lane);
    const KeyWord hi    = (a > b_rev) ? a : b_rev;
    return markov_warp_bitonic_merge_desc_u64(hi, lane);
}

__device__ __forceinline__ void markov_warp_insert_topk(KeyWord& cur, KeyWord& cutoff, KeyWord cand,
                                                        int cap, int lane) {
    const unsigned ge = __ballot_sync(0xffffffffU, lane < cap && cur >= cand);
    const int pos     = __popc(ge);
    const KeyWord sh  = __shfl_up_sync(0xffffffffU, cur, 1);
    if (lane == pos) {
        cur = cand;
    } else if (lane > pos && lane < cap) {
        cur = sh;
    }
    cutoff = __shfl_sync(0xffffffffU, cur, cap - 1);
}

struct MarkovColCfg {
    const std::uint32_t* mask_bits;
    const int* banned_ptr;
    float tau;
    float log2e_inv_tau;
    float pres;
    float freq;
    float rep;
    float inv_rep;
    int mask_vb;
    int mask_stride;
    int hoisted_drafts[kMarkovHoistDrafts];
    int hoisted_banned[kMarkovHoistBanned];
    std::uint8_t cap;
    std::uint8_t num_banned;
    std::uint8_t flags; // bit0=active, bit1=simple, bit2=has_pen, bit3=has_drafts
};

__device__ __forceinline__ bool markov_cfg_active(const MarkovColCfg& c) {
    return (c.flags & 1U) != 0U;
}

__device__ __forceinline__ bool markov_cfg_simple(const MarkovColCfg& c) {
    return (c.flags & 2U) != 0U;
}

__device__ __forceinline__ bool markov_cfg_has_pen(const MarkovColCfg& c) {
    return (c.flags & 4U) != 0U;
}

__device__ __forceinline__ bool markov_cfg_has_drafts(const MarkovColCfg& c) {
    return (c.flags & 8U) != 0U;
}

__device__ __forceinline__ float markov_apply_penalty_nz(float raw, float pres, float freq,
                                                         float rep, float inv_rep, int count) {
    if (count > 0) {
        if (rep != 1.0F) { raw = (raw > 0.0F) ? (raw * inv_rep) : (raw * rep); }
        raw -= pres;
        if (freq != 0.0F) { raw -= freq * static_cast<float>(count); }
    }
    return raw;
}

__device__ __forceinline__ MarkovColCfg load_markov_col_cfg(const MarkovArgs& a, int b) {
    MarkovColCfg c{};
    const bool active = !a.live || __ldg(a.live + b) != 0;
    if (!active) { return c; }
    std::uint8_t fl  = 1U;
    const auto* cfg  = a.configs + b;
    const float temp = __ldg(&cfg->temperature);
    const int top_k  = __ldg(&cfg->top_k);
    const int lp_k   = __ldg(&cfg->logprob_top_k);
    const bool unit  = a.format == CandidateFormat::KeysWithLogprobLse;
    c.tau            = (unit || temp <= 0.0F) ? 1.0F : temp;
    c.log2e_inv_tau  = 1.4426950408889634F / c.tau;
    const int sample = (temp > 0.0F) ? sampling_candidate_cap(top_k, a.domain) : 1;
    const int lp     = (unit) ? lp_k : 0;
    c.cap            = static_cast<std::uint8_t>(min(a.cap, max(sample, lp)));
    {
        const auto pen  = draft_penalties(*cfg);
        c.pres          = pen.presence;
        c.freq          = pen.frequency;
        c.rep           = pen.repetition;
        c.inv_rep       = c.rep != 1.F ? 1.F / c.rep : 1.F;
        const bool hpen = a.step > 0 && (c.pres != 0.F || c.freq != 0.F || c.rep != 1.F);
        if (hpen) fl |= 4U;
        c.mask_stride  = a.masks.stride_words;
        c.mask_vb      = a.masks.vocab_origin;
        c.mask_bits    = mask_words(a, *cfg);
        const int mrem = __ldg(&cfg->min_tokens_remaining);
        const int nban = (a.step < mrem) ? __ldg(&cfg->num_banned_tokens) : 0;
        c.num_banned   = static_cast<std::uint8_t>(min(nban, 255));
        c.banned_ptr   = nban > 0 ? cfg->banned_tokens : nullptr;
        for (int k = 0; k < min(nban, kMarkovHoistBanned); ++k) {
            c.hoisted_banned[k] = __ldg(c.banned_ptr + k);
        }
        if (hpen && a.step > 0) {
            const auto drow = a.drafts[b];
            if (drow) {
                fl |= 8U;
                for (int d = 0; d < min(a.step, kMarkovHoistDrafts); ++d) {
                    c.hoisted_drafts[d] = __ldg(drow.data + d * drow.stride);
                }
            }
        }
        if (!hpen && !c.mask_bits && nban == 0) { fl |= 2U; }
    }
    c.flags = fl;
    return c;
}

// Deferred per-lane online softmax helper (skips warp_max/reduce/merge on >99.5% of tiles,
// caches lse_shift = lse_max * log2e_inv_tau in registers, and avoids FP64 division in-loop).
__device__ __forceinline__ void markov_lse_accum_1(const MarkovColCfg& ccfg, bool ok, float val,
                                                   float& lse_max, float& lse_shift, bool& lse_fast,
                                                   float& lse_sum) {
    const bool fin   = ok && isfinite(val);
    const float lmax = fin ? val : -CUDART_INF_F;
    if (__any_sync(0xffffffffU, lmax > lse_max)) {
        const float new_max   = warp_max(lmax);
        const float new_shift = new_max * ccfg.log2e_inv_tau;
        const bool new_fast   = isfinite(new_shift);
        if (lse_sum > 0.0F) {
            const float scale =
                (lse_fast && new_fast)
                    ? markov_fast_exp2f(lse_shift - new_shift)
                    : markov_fast_exp2f(static_cast<float>(
                          (static_cast<double>(lse_max) - static_cast<double>(new_max)) *
                          static_cast<double>(ccfg.log2e_inv_tau)));
            lse_sum *= scale;
        }
        lse_max   = new_max;
        lse_shift = new_shift;
        lse_fast  = new_fast;
    }
    if (fin) {
        if (lse_fast) {
            lse_sum += markov_fast_exp2f(fmaf(val, ccfg.log2e_inv_tau, -lse_shift));
        } else if (isfinite(lse_max)) {
            lse_sum += markov_fast_exp2f(
                static_cast<float>((static_cast<double>(val) - static_cast<double>(lse_max)) *
                                   static_cast<double>(ccfg.log2e_inv_tau)));
        }
    }
}

__device__ __forceinline__ void markov_lse_accum_2(const MarkovColCfg& ccfg, bool ok0, float v0,
                                                   bool ok1, float v1, float& lse_max,
                                                   float& lse_shift, bool& lse_fast,
                                                   float& lse_sum) {
    const bool fin0  = ok0 && isfinite(v0);
    const bool fin1  = ok1 && isfinite(v1);
    const float lmax = fmaxf(fin0 ? v0 : -CUDART_INF_F, fin1 ? v1 : -CUDART_INF_F);
    if (__any_sync(0xffffffffU, lmax > lse_max)) {
        const float new_max   = warp_max(lmax);
        const float new_shift = new_max * ccfg.log2e_inv_tau;
        const bool new_fast   = isfinite(new_shift);
        if (lse_sum > 0.0F) {
            const float scale =
                (lse_fast && new_fast)
                    ? markov_fast_exp2f(lse_shift - new_shift)
                    : markov_fast_exp2f(static_cast<float>(
                          (static_cast<double>(lse_max) - static_cast<double>(new_max)) *
                          static_cast<double>(ccfg.log2e_inv_tau)));
            lse_sum *= scale;
        }
        lse_max   = new_max;
        lse_shift = new_shift;
        lse_fast  = new_fast;
    }
    if (lse_fast) {
        if (fin0) { lse_sum += markov_fast_exp2f(fmaf(v0, ccfg.log2e_inv_tau, -lse_shift)); }
        if (fin1) { lse_sum += markov_fast_exp2f(fmaf(v1, ccfg.log2e_inv_tau, -lse_shift)); }
    } else if (isfinite(lse_max)) {
        const double d_inv = static_cast<double>(ccfg.log2e_inv_tau);
        if (fin0) {
            lse_sum += markov_fast_exp2f(static_cast<float>(
                (static_cast<double>(v0) - static_cast<double>(lse_max)) * d_inv));
        }
        if (fin1) {
            lse_sum += markov_fast_exp2f(static_cast<float>(
                (static_cast<double>(v1) - static_cast<double>(lse_max)) * d_inv));
        }
    }
}

// Warp-local 32-row selector (all 32 lanes active, consuming prefetched base/mask!).
template <bool HasLse>
__device__ __forceinline__ void
markov_select_chunk_32(const MarkovArgs& a, const MarkovColCfg& ccfg, int b, int token, bool in_rg,
                       bool allowed, float val, float& cut_f, KeyWord& reg_cur, float& lse_max,
                       float& lse_shift, bool& lse_fast, float& lse_sum) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (in_rg && allowed && !markov_cfg_simple(ccfg)) {
        int tok_cnt    = 0;
        const int nban = static_cast<int>(ccfg.num_banned);
        if (nban > 0) {
            if (nban <= kMarkovHoistBanned) {
#pragma unroll
                for (int k = 0; k < kMarkovHoistBanned; ++k) {
                    if (k < nban && ccfg.hoisted_banned[k] == token) { allowed = false; }
                }
            } else {
                for (int k = 0; k < nban; ++k) {
                    if (__ldg(ccfg.banned_ptr + k) == token) {
                        allowed = false;
                        break;
                    }
                }
            }
        }
        if (allowed && markov_cfg_has_pen(ccfg)) {
            if (markov_cfg_has_drafts(ccfg)) {
                if (a.step <= kMarkovHoistDrafts) {
#pragma unroll
                    for (int d = 0; d < kMarkovHoistDrafts; ++d) {
                        tok_cnt += (d < a.step && ccfg.hoisted_drafts[d] == token);
                    }
                } else {
                    const auto drow = a.drafts[b];
                    for (int d = 0; d < a.step; ++d) {
                        tok_cnt += (__ldg(drow.data + d * drow.stride) == token);
                    }
                }
            }
            val =
                markov_apply_penalty_nz(val, ccfg.pres, ccfg.freq, ccfg.rep, ccfg.inv_rep, tok_cnt);
        }
    }
    const bool ok = in_rg && allowed && !isnan(val);

    if constexpr (HasLse) {
        markov_lse_accum_1(ccfg, ok, val, lse_max, lse_shift, lse_fast, lse_sum);
    }

    const bool beat   = ok && (val >= cut_f);
    unsigned hit_mask = __ballot_sync(0xffffffffU, beat);
    if (hit_mask == 0U) { return; }

    const unsigned ord = beat ? ordered_score_bits(val) : 0U;
    const int cap      = static_cast<int>(ccfg.cap);
    if (cap == 1) {
        KeyWord cutoff_key      = __shfl_sync(0xffffffffU, reg_cur, 0);
        const unsigned cut_ord  = static_cast<unsigned>(cutoff_key >> 32);
        const unsigned best_ord = __reduce_max_sync(0xffffffffU, ord);
        if (best_ord >= cut_ord && best_ord != 0U) {
            const int best_tok = __reduce_min_sync(0xffffffffU, ord == best_ord ? token : INT_MAX);
            const KeyWord cand = (KeyWord(best_ord) << 32) | ~static_cast<unsigned>(best_tok);
            if (cand > cutoff_key) {
                if (lane == 0) { reg_cur = cand; }
                cut_f = score_from_order_key(cand);
            }
        }
        return;
    }

    KeyWord cutoff_key = __shfl_sync(0xffffffffU, reg_cur, cap - 1);
    unsigned lb        = static_cast<unsigned>(cutoff_key >> 32);
    unsigned hit       = __ballot_sync(0xffffffffU, ord >= lb && ord != 0U);
    bool changed       = false;
    if (__popc(hit) >= 4) {
        const KeyWord my_k = (ord >= lb && ord != 0U)
                                 ? ((KeyWord(ord) << 32) | ~static_cast<unsigned>(token))
                                 : 0ULL;
        const KeyWord s    = markov_warp_sort_desc_u64(my_k, lane);
        const KeyWord m    = markov_warp_merge_top32_desc_u64(reg_cur, s, lane);
        reg_cur            = (lane < cap) ? m : 0ULL;
        cutoff_key         = __shfl_sync(0xffffffffU, reg_cur, cap - 1);
        changed            = true;
    } else {
        while (hit) {
            const int src = __ffs(static_cast<int>(hit)) - 1;
            hit &= hit - 1;
            const unsigned so  = __shfl_sync(0xffffffffU, ord, src);
            const int st       = __shfl_sync(0xffffffffU, token, src);
            const KeyWord cand = (KeyWord(so) << 32) | ~static_cast<unsigned>(st);
            if (cand > cutoff_key) {
                markov_warp_insert_topk(reg_cur, cutoff_key, cand, cap, lane);
                const unsigned new_lb = static_cast<unsigned>(cutoff_key >> 32);
                if (new_lb > lb) { lb = new_lb; }
                changed = true;
            }
        }
    }
    if (changed) {
        cut_f = (static_cast<unsigned>(cutoff_key >> 32) >= 0x00800000U)
                    ? score_from_order_key(cutoff_key)
                    : -CUDART_INF_F;
    }
}

// Pure raw-load prefetch struct: ZERO dependent ALU/conversion instructions before head MMA!
struct MarkovPrefetch2 {
    std::uint32_t raw_b0;
    std::uint32_t raw_b1;
    std::uint32_t raw_mask;
    std::int8_t
        mask_shift;    // >= 0: extract (raw_mask >> mask_shift) & 3U; -1: use raw_mask directly
    std::uint8_t mode; // 0=empty, 1=bf16_packed2, 2=f32_pair, 3=scalar_avail1
};

__device__ __forceinline__ MarkovPrefetch2 markov_prefetch_tile_64(const MarkovArgs& a,
                                                                   const MarkovColCfg& ccfg, int b,
                                                                   int start, int lane) {
    MarkovPrefetch2 p{0U, 0U, 0U, -1, 0U};
    const int first = start + lane * 2;
    const int token = a.begin + first;
    const int avail = min(a.rows - first, a.domain - token);
    if (avail <= 0) { return p; }
    const auto elem = static_cast<std::int64_t>(b) * a.base_stride + first;
    if (avail >= 2) {
        if (a.fp32) {
            const float* bp = static_cast<const float*>(a.base) + elem;
            if (a.aligned) {
                const float2 f2 = *reinterpret_cast<const float2*>(bp);
                p.raw_b0        = __float_as_uint(f2.x);
                p.raw_b1        = __float_as_uint(f2.y);
            } else {
                p.raw_b0 = __float_as_uint(bp[0]);
                p.raw_b1 = __float_as_uint(bp[1]);
            }
            p.mode = 2U;
        } else {
            const Bf* bp = static_cast<const Bf*>(a.base) + elem;
            if (a.aligned) {
                p.raw_b0 = *reinterpret_cast<const std::uint32_t*>(bp);
                p.mode   = 1U;
            } else {
                p.raw_b0 = static_cast<std::uint32_t>(__bfloat16_as_ushort(bp[0]));
                p.raw_b1 = static_cast<std::uint32_t>(__bfloat16_as_ushort(bp[1]));
                p.mode   = 4U;
            }
        }
    } else {
        if (a.fp32) {
            p.raw_b0 = __float_as_uint(static_cast<const float*>(a.base)[elem]);
            p.mode   = 2U;
        } else {
            p.raw_b0 = static_cast<std::uint32_t>(
                __bfloat16_as_ushort(static_cast<const Bf*>(a.base)[elem]));
            p.mode = 3U;
        }
    }

    p.raw_mask   = (avail >= 2) ? 3U : 1U;
    p.mask_shift = -1;
    if (!markov_cfg_simple(ccfg)) {
        if (ccfg.mask_bits) {
            const int rel      = token - ccfg.mask_vb;
            const int max_bits = ccfg.mask_stride * 32;
            if (rel >= 0 && (rel & 1) == 0 && avail >= 2 && (rel + 2) <= max_bits) {
                p.raw_mask   = __ldg(ccfg.mask_bits + (rel >> 5));
                p.mask_shift = static_cast<std::int8_t>(rel & 31);
            } else {
                unsigned al = 0U;
                if (rel >= 0 && rel < max_bits &&
                    ((__ldg(ccfg.mask_bits + (rel >> 5)) >> (rel & 31)) & 1U)) {
                    al |= 1U;
                }
                if (avail >= 2 && rel + 1 >= 0 && rel + 1 < max_bits &&
                    ((__ldg(ccfg.mask_bits + ((rel + 1) >> 5)) >> ((rel + 1) & 31)) & 1U)) {
                    al |= 2U;
                }
                p.raw_mask   = al;
                p.mask_shift = -1;
            }
        }
    }
    return p;
}

// 100% register-state 64-row-tile selector (2 rows/lane) with deferred raw-prefetch unpack,
// uniform tile guards for drafts/banned, register-cached lse_shift, and single shared bitonic
// Half-Cleaner (>= 8 hits, covering Tile 0 & Tile 1) + tight warp-insert (< 8 hits).
template <bool HasLse>
__device__ __forceinline__ void
markov_select_tile_64_reg(const MarkovArgs& a, const MarkovColCfg& ccfg, int b, int start,
                          const MarkovPrefetch2& pf, const float* col_s0, const float* col_s1,
                          float& cut_f, KeyWord& reg_cur, float& lse_max, float& lse_shift,
                          bool& lse_fast, float& lse_sum) {
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int tile_tok0 = a.begin + start;
    const int token     = tile_tok0 + lane * 2;

    float b0 = 0.0F, b1 = 0.0F;
    if (pf.mode == 1U) {
        __nv_bfloat162 bf2;
        std::memcpy(&bf2, &pf.raw_b0, sizeof(bf2));
        const float2 f2 = __bfloat1622float2(bf2);
        b0              = f2.x;
        b1              = f2.y;
    } else if (pf.mode == 2U) {
        b0 = __uint_as_float(pf.raw_b0);
        b1 = __uint_as_float(pf.raw_b1);
    } else if (pf.mode == 3U) {
        b0 = __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(pf.raw_b0)));
    } else if (pf.mode == 4U) {
        b0 = __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(pf.raw_b0)));
        b1 = __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(pf.raw_b1)));
    }

    const float2 s0  = *reinterpret_cast<const float2*>(col_s0 + lane * 2);
    const float2 s1  = *reinterpret_cast<const float2*>(col_s1 + lane * 2);
    float v0         = b0 + (s0.x + s1.x);
    float v1         = b1 + (s0.y + s1.y);
    unsigned allowed = (pf.mask_shift >= 0) ? ((pf.raw_mask >> pf.mask_shift) & 3U) : pf.raw_mask;

    if (!markov_cfg_simple(ccfg)) {
        const int nban = static_cast<int>(ccfg.num_banned);
        if (nban > 0) {
            if (nban <= kMarkovHoistBanned) {
                bool hit_ban = false;
#pragma unroll
                for (int k = 0; k < kMarkovHoistBanned; ++k) {
                    if (k < nban &&
                        static_cast<unsigned>(ccfg.hoisted_banned[k] - tile_tok0) < 64U) {
                        hit_ban = true;
                    }
                }
                if (hit_ban) {
#pragma unroll
                    for (int k = 0; k < kMarkovHoistBanned; ++k) {
                        if (k < nban) {
                            const int d = ccfg.hoisted_banned[k] - token;
                            if (static_cast<unsigned>(d) < 2U) { allowed &= ~(1U << d); }
                        }
                    }
                }
            } else {
                for (int k = 0; k < nban; ++k) {
                    const int d = __ldg(ccfg.banned_ptr + k) - token;
                    if (static_cast<unsigned>(d) < 2U) { allowed &= ~(1U << d); }
                }
            }
        }
        if (markov_cfg_has_pen(ccfg)) {
            int c0 = 0;
            int c1 = 0;
            if (markov_cfg_has_drafts(ccfg)) {
                if (a.step <= kMarkovHoistDrafts) {
                    bool hit_dr = false;
#pragma unroll
                    for (int d = 0; d < kMarkovHoistDrafts; ++d) {
                        if (d < a.step &&
                            static_cast<unsigned>(ccfg.hoisted_drafts[d] - tile_tok0) < 64U) {
                            hit_dr = true;
                        }
                    }
                    if (hit_dr) {
#pragma unroll
                        for (int d = 0; d < kMarkovHoistDrafts; ++d) {
                            if (d < a.step) {
                                const int dr = ccfg.hoisted_drafts[d];
                                c0 += (dr == token);
                                c1 += (dr == token + 1);
                            }
                        }
                    }
                } else {
                    const auto drow = a.drafts[b];
                    for (int d = 0; d < a.step; ++d) {
                        const int dr = __ldg(drow.data + d * drow.stride);
                        c0 += (dr == token);
                        c1 += (dr == token + 1);
                    }
                }
            }
            v0 = markov_apply_penalty_nz(v0, ccfg.pres, ccfg.freq, ccfg.rep, ccfg.inv_rep, c0);
            v1 = markov_apply_penalty_nz(v1, ccfg.pres, ccfg.freq, ccfg.rep, ccfg.inv_rep, c1);
        }
    }

    const bool ok0 = ((allowed & 1U) != 0U) && !isnan(v0);
    const bool ok1 = ((allowed & 2U) != 0U) && !isnan(v1);

    if constexpr (HasLse) {
        markov_lse_accum_2(ccfg, ok0, v0, ok1, v1, lse_max, lse_shift, lse_fast, lse_sum);
    }

    const bool beat0   = ok0 && (v0 >= cut_f);
    const bool beat1   = ok1 && (v1 >= cut_f);
    const unsigned hm0 = __ballot_sync(0xffffffffU, beat0);
    const unsigned hm1 = __ballot_sync(0xffffffffU, beat1);
    if ((hm0 | hm1) == 0U) { return; }

    const unsigned o0 = beat0 ? ordered_score_bits(v0) : 0U;
    const unsigned o1 = beat1 ? ordered_score_bits(v1) : 0U;
    const int cap     = static_cast<int>(ccfg.cap);

    if (cap == 1) {
        KeyWord cutoff_key      = __shfl_sync(0xffffffffU, reg_cur, 0);
        const unsigned cut_ord  = static_cast<unsigned>(cutoff_key >> 32);
        const unsigned best_ord = __reduce_max_sync(0xffffffffU, max(o0, o1));
        if (best_ord >= cut_ord && best_ord != 0U) {
            const int my_tok =
                (o0 == best_ord) ? token : ((o1 == best_ord) ? (token + 1) : INT_MAX);
            const int best_tok = __reduce_min_sync(0xffffffffU, my_tok);
            const KeyWord cand = (KeyWord(best_ord) << 32) | ~static_cast<unsigned>(best_tok);
            if (cand > cutoff_key) {
                if (lane == 0) { reg_cur = cand; }
                cut_f = score_from_order_key(cand);
            }
        }
        return;
    }

    KeyWord cutoff_key = __shfl_sync(0xffffffffU, reg_cur, cap - 1);
    unsigned lb        = static_cast<unsigned>(cutoff_key >> 32);
    bool changed       = false;

    // Single shared bitonic sort+merge (>= 4 hits, covering Tile 0 & Tile 1) + tight warp-insert
    // (< 4 hits) via a non-unrolled 2-step loop -> compact SASS & 100% L1 I-cache fit!
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        if (((h == 0) ? hm0 : hm1) == 0U) { continue; }
        const unsigned oh = (h == 0) ? o0 : o1;
        const int th      = token + h;
        unsigned hit      = __ballot_sync(0xffffffffU, oh >= lb && oh != 0U);
        if (hit == 0U) { continue; }
        if (__popc(hit) >= 4) {
            const KeyWord kh =
                (oh >= lb && oh != 0U) ? ((KeyWord(oh) << 32) | ~static_cast<unsigned>(th)) : 0ULL;
            const KeyWord sh = markov_warp_sort_desc_u64(kh, lane);
            const KeyWord m  = markov_warp_merge_top32_desc_u64(reg_cur, sh, lane);
            reg_cur          = (lane < cap) ? m : 0ULL;
            cutoff_key       = __shfl_sync(0xffffffffU, reg_cur, cap - 1);
            lb               = static_cast<unsigned>(cutoff_key >> 32);
            changed          = true;
        } else {
            while (hit) {
                const int src = __ffs(static_cast<int>(hit)) - 1;
                hit &= hit - 1;
                const unsigned so  = __shfl_sync(0xffffffffU, oh, src);
                const int st       = __shfl_sync(0xffffffffU, th, src);
                const KeyWord cand = (KeyWord(so) << 32) | ~static_cast<unsigned>(st);
                if (cand > cutoff_key) {
                    markov_warp_insert_topk(reg_cur, cutoff_key, cand, cap, lane);
                    const unsigned new_lb = static_cast<unsigned>(cutoff_key >> 32);
                    if (new_lb > lb) { lb = new_lb; }
                    changed = true;
                }
            }
        }
    }

    if (changed) {
        cut_f = (static_cast<unsigned>(cutoff_key >> 32) >= 0x00800000U)
                    ? score_from_order_key(cutoff_key)
                    : -CUDART_INF_F;
    }
}

// Forward declaration for end-of-CTA warp merge inside markov_partial_warp.
template <int Cached>
__device__ KeyWord markov_merge_warp(KeyWord* prefix, const KeyWord* list, int count);

// Zero-barrier warp kernel for B == 1.
// 4 warps (128 threads) x 96 CTAs -> 8 warps/SM, 32-row chunks with true raw-load pre-issued
// base/mask overlapping the 32-row head dot-product loop and register-cached lse_shift!
template <bool HasLse, bool FusedLookup>
__launch_bounds__(kMarkovWarpThreads, 2) __global__
    void markov_partial_warp(MarkovArgs a, int offset, int batch, int run_parts, KeyWord* partial) {
    constexpr int kWarps = kMarkovWarpThreads / 32; // 4
    (void)batch;

    __shared__ MarkovColCfg col_cfg;
    __shared__ KeyWord warp_keys[kWarps][kMarkovProposalCandidates];
    __shared__ SoftmaxMass warp_mass[HasLse ? kWarps : 1];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int part  = static_cast<int>(blockIdx.x);
    const int width = a.cap + (HasLse ? 1 : 0);

    // Parallel single-barrier prologue: load col_cfg + embedding simultaneously!
    const bool is_live   = !a.live || __ldg(a.live + offset) != 0;
    const auto* embed_u4 = reinterpret_cast<const uint4*>(a.embed);
    uint4 ev             = make_uint4(0U, 0U, 0U, 0U);
    if (is_live) {
        if constexpr (FusedLookup) {
            const int tok =
                __ldg(a.prev_tokens + static_cast<std::int64_t>(offset) * a.prev_stride);
            ev = __ldg(embed_u4 + static_cast<std::int64_t>(tok) * 32 + lane);
        } else {
            ev = __ldg(embed_u4 + static_cast<std::int64_t>(offset) * 32 + lane);
        }
    }
    if (tid == 0) { col_cfg = load_markov_col_cfg(a, offset); }
    if constexpr (FusedLookup) {
        if (part == 0 && a.embed_out && warp == 0) {
            store_bf16_vec8(a.embed_out + static_cast<std::int64_t>(offset) * 256 + lane * 8, ev,
                            a.embed_out_aligned);
        }
    }
    __syncthreads();

    if (!is_live) {
        if (warp == 0 && lane < width) {
            partial[static_cast<std::int64_t>(part) * width + lane] = 0ULL;
        }
        if (run_parts > 1 && tid == 0) { markov_pdl_trigger(); }
        return;
    }

    Bf16Vector<8> tmp;
    std::memcpy(&tmp, &ev, sizeof(ev));
    float xf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { xf[i] = __bfloat162float(tmp.word[i]); }

    KeyWord reg_cur = 0ULL;
    float cut_f     = -CUDART_INF_F;
    float lse_max   = -CUDART_INF_F;
    float lse_shift = -CUDART_INF_F;
    bool lse_fast   = false;
    float lse_sum   = 0.0F;

    const auto* head_u4     = reinterpret_cast<const uint4*>(a.head);
    const int total_chunks  = (a.rows + 31) >> 5;
    const int stride_chunks = run_parts * kWarps;
    for (int ch = part * kWarps + warp; ch < total_chunks; ch += stride_chunks) {
        if (run_parts > 1 && tid == 0 && ch + stride_chunks >= total_chunks) {
            markov_pdl_trigger();
        }
        const int base_r = ch << 5;
        const int chunk  = min(32, a.rows - base_r);
        const int row    = base_r + lane;
        const int token  = a.begin + row;
        const bool in_rg = (lane < chunk) && (token < a.domain);

        // Issue raw non-blocking DRAM loads BEFORE the 32-row head dot-product loop!
        std::uint32_t raw_base = 0U;
        std::uint32_t raw_mask = 1U;
        int mask_bit           = 0;
        if (in_rg) {
            const auto elem = static_cast<std::int64_t>(offset) * a.base_stride + row;
            raw_base        = a.fp32 ? __float_as_uint(static_cast<const float*>(a.base)[elem])
                                     : static_cast<std::uint32_t>(
                                    __bfloat16_as_ushort(static_cast<const Bf*>(a.base)[elem]));
            if (!markov_cfg_simple(col_cfg)) {
                if (col_cfg.mask_bits) {
                    const int rel      = token - col_cfg.mask_vb;
                    const int max_bits = col_cfg.mask_stride * 32;
                    if (rel >= 0 && rel < max_bits) {
                        raw_mask = __ldg(col_cfg.mask_bits + (rel >> 5));
                        mask_bit = rel & 31;
                    } else {
                        raw_mask = 0U;
                    }
                }
            }
        }

        float my_score = 0.0F;
        if (chunk == 32) {
            for (int g = 0; g < 32; g += 4) {
                const uint4 wv0 = head_u4[static_cast<std::int64_t>(base_r + g) * 32 + lane];
                const uint4 wv1 = head_u4[static_cast<std::int64_t>(base_r + g + 1) * 32 + lane];
                const uint4 wv2 = head_u4[static_cast<std::int64_t>(base_r + g + 2) * 32 + lane];
                const uint4 wv3 = head_u4[static_cast<std::int64_t>(base_r + g + 3) * 32 + lane];
                const uint4 wvs[4]{wv0, wv1, wv2, wv3};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    Bf16Vector<8> w;
                    std::memcpy(&w, &wvs[r], sizeof(uint4));
                    float val = 0.0F;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        val = fmaf(__bfloat162float(w.word[i]), xf[i], val);
                    }
                    val = warp_sum(val);
                    if (lane == g + r) { my_score = val; }
                }
            }
        } else {
            for (int r = 0; r < chunk; ++r) {
                const uint4 wv = head_u4[static_cast<std::int64_t>(base_r + r) * 32 + lane];
                Bf16Vector<8> w;
                std::memcpy(&w, &wv, sizeof(wv));
                float val = 0.0F;
#pragma unroll
                for (int i = 0; i < 8; ++i) { val = fmaf(__bfloat162float(w.word[i]), xf[i], val); }
                val = warp_sum(val);
                if (lane == r) { my_score = val; }
            }
        }

        const float base_val =
            a.fp32 ? __uint_as_float(raw_base)
                   : __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(raw_base)));
        const bool allowed = ((raw_mask >> mask_bit) & 1U) != 0U;
        markov_select_chunk_32<HasLse>(a, col_cfg, offset, token, in_rg, allowed,
                                       base_val + my_score, cut_f, reg_cur, lse_max, lse_shift,
                                       lse_fast, lse_sum);
    }

    const int eff_cap   = static_cast<int>(col_cfg.cap);
    const bool is_final = (run_parts == 1);
    KeyWord* dst        = partial + static_cast<std::int64_t>(part) * width;
    if (lane < kMarkovProposalCandidates) {
        warp_keys[warp][lane] = (lane < eff_cap) ? reg_cur : 0ULL;
    }
    if constexpr (HasLse) {
        const float wsum = warp_reduce_sum(lse_sum);
        if (lane == 0) { warp_mass[warp] = {lse_max, wsum}; }
    }
    __syncthreads();
    if (warp == 0) {
        if (a.cap == 1) {
            const KeyWord best = markov_warp_max_u64(lane < kWarps ? warp_keys[lane][0] : 0ULL);
            if (lane == 0) { dst[0] = best; }
        } else {
            const KeyWord merged = markov_merge_warp<kMarkovProposalCandidates>(
                warp_keys[lane & (kWarps - 1)], nullptr, kWarps);
            if (lane < a.cap) { dst[lane] = lane < eff_cap ? merged : 0ULL; }
        }
        if constexpr (HasLse) {
            const SoftmaxMass m =
                warp_softmax_mass(lane < kWarps ? warp_mass[lane] : SoftmaxMass{}, col_cfg.tau);
            if (lane == 0) { write_mass(m.sum, dst + a.cap, is_final); }
        }
    }
}

// High-occupancy 2-way split-K 64-row-tile (32 KB/CTA) global-wavefront MMA kernel for B >= 2.
//   - Single-barrier prologue: loads col_cfgs + XOR-swizzled s_embed (and embed_out writeback)
//     concurrently with ZERO intermediate barrier!
//   - Compile-time PreIssue: issues raw non-blocking base/mask loads BEFORE head MMA so
//     ALL DRAM streams fly concurrently with ZERO conversion stall before head loads!
//   - Lean 19 KB SMEM (90 KB L1D per SM @ 2 CTAs/SM) + compact L1-I-cache-resident SASS!
template <int Columns, bool HasLse, bool FusedLookup, bool PreIssue>
__launch_bounds__(kMarkovMmaThreads, 2) __global__
    void markov_partial_mma(MarkovArgs a, int offset, int batch, int blocks, int run_parts,
                            KeyWord* partial) {
    static_assert(Columns == 8 || Columns == 16 || Columns == 32);
    constexpr int kTile        = kMarkovMmaTile;         // 64 rows = 32 KB head/tile
    constexpr int kStride      = kTile + 2;              // 66 -> 8B aligned, 0 bank conflict
    constexpr int kWarps       = kMarkovMmaThreads / 32; // 8
    constexpr int kColsPerWarp = Columns / kWarps;       // 1, 2, or 4

    __shared__ uint4 s_embed[Columns][32];
    __shared__ float scores[2][Columns][kStride];
    __shared__ MarkovColCfg col_cfgs[Columns];

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int part       = static_cast<int>(blockIdx.x) / blocks;
    const int first      = (static_cast<int>(blockIdx.x) - part * blocks) * Columns;
    const int n          = min(Columns, batch - first);
    const int total_tile = (a.rows + kTile - 1) / kTile;
    const int width      = a.cap + (HasLse ? 1 : 0);

    const auto* head_u4  = reinterpret_cast<const uint4*>(a.head);
    const auto* embed_u4 = reinterpret_cast<const uint4*>(a.embed);

    // Single-barrier parallel prologue: issue embedding gathers FIRST (non-blocking) so
    // Warp 0's col_cfgs load overlaps with embed_table DRAM latency instead of serializing!
    uint4 emb_v[kColsPerWarp];
#pragma unroll
    for (int s = 0; s < kColsPerWarp; ++s) {
        const int c = s * kWarps + warp;
        uint4 v     = make_uint4(0U, 0U, 0U, 0U);
        if (c < n) {
            const int col = offset + first + c;
            if constexpr (FusedLookup) {
                const bool active = !a.live || __ldg(a.live + col) != 0;
                if (active) {
                    const int tok =
                        __ldg(a.prev_tokens + static_cast<std::int64_t>(col) * a.prev_stride);
                    v = __ldg(embed_u4 + static_cast<std::int64_t>(tok) * 32 + lane);
                }
            } else {
                v = __ldg(embed_u4 + static_cast<std::int64_t>(col) * 32 + lane);
            }
        }
        emb_v[s] = v;
    }
    if (tid < Columns) {
        col_cfgs[tid] = (tid < n) ? load_markov_col_cfg(a, offset + first + tid) : MarkovColCfg{};
    }
#pragma unroll
    for (int s = 0; s < kColsPerWarp; ++s) {
        const int c = s * kWarps + warp;
        if constexpr (FusedLookup) {
            if (c < n && part == 0 && a.embed_out) {
                store_bf16_vec8(a.embed_out + static_cast<std::int64_t>(offset + first + c) * 256 +
                                    lane * 8,
                                emb_v[s], a.embed_out_aligned);
            }
        }
        s_embed[c][lane ^ ((c & 7) << 2)] = emb_v[s];
    }
    __syncthreads();

    const int k_half    = warp >> 2;
    const int m_warp    = warp & 3;
    const int b_in_tile = lane >> 2;
    const int lane4     = lane & 3;
    const int row_base  = m_warp * 16 + b_in_tile;
    const int k_slice0  = k_half * 16 + lane4;
    const int swiz_xor  = b_in_tile << 2;

    KeyWord reg_cur[kColsPerWarp]{};
    float reg_cut_f[kColsPerWarp];
    float reg_lse_max[HasLse ? kColsPerWarp : 1];
    float reg_lse_shift[HasLse ? kColsPerWarp : 1];
    bool reg_lse_fast[HasLse ? kColsPerWarp : 1];
    float reg_lse_sum[HasLse ? kColsPerWarp : 1];
#pragma unroll
    for (int s = 0; s < kColsPerWarp; ++s) {
        reg_cut_f[s] = -CUDART_INF_F;
        if constexpr (HasLse) {
            reg_lse_max[s]   = -CUDART_INF_F;
            reg_lse_shift[s] = -CUDART_INF_F;
            reg_lse_fast[s]  = false;
            reg_lse_sum[s]   = 0.0F;
        }
    }

    for (int tile = part; tile < total_tile; tile += run_parts) {
        if (run_parts > 1 && tid == 0 && tile + run_parts >= total_tile) { markov_pdl_trigger(); }
        const int start  = tile * kTile;
        const int v0_row = min(start + row_base, a.rows - 1);
        const int v1_row = min(start + row_base + 8, a.rows - 1);
        const uint4* h0  = head_u4 + static_cast<std::int64_t>(v0_row) * 32 + k_slice0;
        const uint4* h1  = head_u4 + static_cast<std::int64_t>(v1_row) * 32 + k_slice0;

        MarkovPrefetch2 pf[PreIssue ? kColsPerWarp : 1];
        if constexpr (PreIssue) {
#pragma unroll
            for (int s = 0; s < kColsPerWarp; ++s) {
                const int c = s * kWarps + warp;
                if (markov_cfg_active(col_cfgs[c])) {
                    pf[s] =
                        markov_prefetch_tile_64(a, col_cfgs[c], offset + first + c, start, lane);
                } else {
                    pf[s] = MarkovPrefetch2{0U, 0U, 0U, -1, 0U};
                }
            }
        }

        float acc[Columns / 8][4]{};
#pragma unroll
        for (int ks = 0; ks < 16; ks += 4) {
            const uint4 u   = h0[ks];
            const uint4 v   = h1[ks];
            const int k_col = (k_slice0 + ks) ^ swiz_xor;
#pragma unroll
            for (int j = 0; j < Columns / 8; ++j) {
                const uint4 emb = s_embed[j * 8 + b_in_tile][k_col];
                markov_mma(acc[j], u.x, v.x, u.y, v.y, emb.x, emb.y);
                markov_mma(acc[j], u.z, v.z, u.w, v.w, emb.z, emb.w);
            }
        }
#pragma unroll
        for (int j = 0; j < Columns / 8; ++j) {
            const int c0                         = j * 8 + 2 * lane4;
            scores[k_half][c0][row_base]         = acc[j][0];
            scores[k_half][c0 + 1][row_base]     = acc[j][1];
            scores[k_half][c0][row_base + 8]     = acc[j][2];
            scores[k_half][c0 + 1][row_base + 8] = acc[j][3];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < kColsPerWarp; ++s) {
            const int c = s * kWarps + warp;
            if (c < n && markov_cfg_active(col_cfgs[c])) {
                float dm = 0.0F, dsh = 0.0F, ds = 0.0F;
                bool df = false;
                if constexpr (PreIssue) {
                    markov_select_tile_64_reg<HasLse>(
                        a, col_cfgs[c], offset + first + c, start, pf[s], scores[0][c],
                        scores[1][c], reg_cut_f[s], reg_cur[s], HasLse ? reg_lse_max[s] : dm,
                        HasLse ? reg_lse_shift[s] : dsh, HasLse ? reg_lse_fast[s] : df,
                        HasLse ? reg_lse_sum[s] : ds);
                } else {
                    const MarkovPrefetch2 p_loc =
                        markov_prefetch_tile_64(a, col_cfgs[c], offset + first + c, start, lane);
                    markov_select_tile_64_reg<HasLse>(
                        a, col_cfgs[c], offset + first + c, start, p_loc, scores[0][c],
                        scores[1][c], reg_cut_f[s], reg_cur[s], HasLse ? reg_lse_max[s] : dm,
                        HasLse ? reg_lse_shift[s] : dsh, HasLse ? reg_lse_fast[s] : df,
                        HasLse ? reg_lse_sum[s] : ds);
                }
            }
        }
        if (tile + run_parts < total_tile) { __syncthreads(); }
    }

    const bool is_final = (run_parts == 1);
#pragma unroll
    for (int s = 0; s < kColsPerWarp; ++s) {
        const int c = s * kWarps + warp;
        if (c < n) {
            const auto record = static_cast<std::int64_t>(first + c) * run_parts + part;
            KeyWord* dst      = partial + record * width;
            if (!markov_cfg_active(col_cfgs[c])) {
                if (lane < width) { dst[lane] = 0ULL; }
            } else {
                const int eff_cap = static_cast<int>(col_cfgs[c].cap);
                if (lane < a.cap) { dst[lane] = (lane < eff_cap) ? reg_cur[s] : 0ULL; }
                if constexpr (HasLse) {
                    const float total_sum = warp_reduce_sum(reg_lse_sum[s]);
                    if (lane == 0) { write_mass(total_sum, dst + a.cap, is_final); }
                }
            }
        }
    }
}

template <int Columns, MarkovProjection Projection, bool FusedLookup = false>
__global__ void markov_partial(MarkovArgs a, int offset, int batch, int blocks, KeyWord* partial) {
    constexpr int stride = kMarkovTile + 4;
    __shared__ float scores[Columns][stride];
    const int part  = blockIdx.x / blocks;
    const int first = (blockIdx.x % blocks) * Columns;
    const int n     = min(Columns, batch - first);
    const int start = kMarkovTile * part;
    const int v     = start + static_cast<int>(threadIdx.x);
    for (int j = 0; j < n; ++j) {
        const int col = offset + first + j;
        if constexpr (FusedLookup) {
            const bool active = !a.live || a.live[col] != 0;
            const std::int64_t tok =
                active ? static_cast<std::int64_t>(
                             a.prev_tokens[static_cast<std::int64_t>(col) * a.prev_stride])
                       : -1LL;
            if (part == 0 && a.embed_out) {
                Bf* dst = a.embed_out + static_cast<std::int64_t>(col) * a.rank;
                for (int i = static_cast<int>(threadIdx.x); i < a.rank; i += kBlockThreads) {
                    dst[i] = active ? a.embed[tok * a.rank + i] : __ushort_as_bfloat16(0U);
                }
            }
            float sum = 0.0F;
            if (active && v < a.rows) {
                const auto base = static_cast<std::int64_t>(v) * a.rank;
                const auto emb  = tok * a.rank;
                for (int i = 0; i < a.rank; ++i) {
                    sum = fmaf(__bfloat162float(a.head[base + i]),
                               __bfloat162float(a.embed[emb + i]), sum);
                }
            }
            scores[j][threadIdx.x] = sum;
        } else {
            float sum = 0.0F;
            if (v < a.rows) {
                const auto base = static_cast<std::int64_t>(v) * a.rank;
                const auto emb  = static_cast<std::int64_t>(col) * a.rank;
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

// Order-independent exact 64-bit descending warp merge (supports strided partitions!).
template <int Cached>
__device__ KeyWord markov_merge_warp(KeyWord* prefix, const KeyWord* list, int count) {
    const int lane = threadIdx.x & 31;
    int cursor     = 0;
    KeyWord result = 0;
#pragma unroll 2
    for (int j = 0; j < kMarkovProposalCandidates; ++j) {
        KeyWord k = 0;
        if (lane < count) {
            if constexpr (Cached == kMarkovProposalCandidates)
                k = prefix[cursor];
            else
                k = cursor < Cached ? prefix[0] : list[cursor];
        }
        const auto high       = static_cast<unsigned>(k >> 32);
        const unsigned best_h = __reduce_max_sync(0xffffffffU, high);
        if (best_h == 0U) { break; }
        const auto low        = (high == best_h) ? static_cast<unsigned>(k) : 0U;
        const unsigned best_l = __reduce_max_sync(0xffffffffU, low);
        const auto winner = __ffs(__ballot_sync(0xffffffffU, high == best_h && low == best_l)) - 1;
        const KeyWord key = (KeyWord(best_h) << 32) | best_l;
        if (lane == j) { result = key; }
        if constexpr (Cached != kMarkovProposalCandidates) {
            if (lane == winner) {
#pragma unroll
                for (int i = 1; i < Cached; ++i) { prefix[i - 1] = prefix[i]; }
            }
        }
        cursor += lane == winner;
    }
    return result;
}

// Fast PDL-aware greedy merge for markov_logits_candidates (cap == 1).
// NEVER qualifies `in` with __restrict__ or reads it with __ldg() per PDL memory contract!
template <int Threads, bool HasLse>
__global__ void markov_merge_greedy(MarkovArgs a, const KeyWord* in, int parts, KeyWord* out,
                                    int offset) {
    constexpr int kWarps = Threads / 32;
    const int b          = offset + static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int width      = 1 + (HasLse ? 1 : 0);

    // Overlap static config/live reads with producer tail BEFORE PDL wait!
    const bool is_live = !a.live || __ldg(a.live + b) != 0;
    float tau          = 1.0F;
    if constexpr (HasLse) {
        if (is_live && a.format == CandidateFormat::KeysWithLse && a.configs) {
            const float t = __ldg(&a.configs[b].temperature);
            if (t > 0.0F) { tau = t; }
        }
    }

    markov_pdl_wait();

    KeyWord* result = out + static_cast<std::int64_t>(blockIdx.x) * width;
    if (!is_live) {
        if (tid < width) { result[tid] = 0ULL; }
        return;
    }

    const KeyWord* row_in = in + static_cast<std::int64_t>(blockIdx.x) * parts * width;
    KeyWord best          = 0ULL;
    SoftmaxMass mass{};
    for (int p = tid; p < parts; p += Threads) {
        const KeyWord* rec = row_in + static_cast<std::int64_t>(p) * width;
        const KeyWord k    = rec[0];
        if (k > best) { best = k; }
        if constexpr (HasLse) {
            if (k != 0ULL) { mass.merge(read_mass(rec, 1), tau); }
        }
    }

    best = markov_warp_max_u64(best);
    if constexpr (kWarps == 1) {
        if (lane == 0) { result[0] = best; }
        if constexpr (HasLse) {
            mass = warp_softmax_mass(mass, tau);
            if (lane == 0) { write_mass(mass.sum, result + 1, true); }
        }
    } else {
        __shared__ KeyWord w_best[kWarps];
        if (lane == 0) { w_best[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            const KeyWord gbest = markov_warp_max_u64(lane < kWarps ? w_best[lane] : 0ULL);
            if (lane == 0) { result[0] = gbest; }
        }
        if constexpr (HasLse) {
            mass = block_softmax_mass<Threads>(mass, tau);
            if (tid == 0) { write_mass(mass.sum, result + 1, true); }
        }
    }
}

// Fast PDL-aware threshold-filtered top-20 merge with pure-register Bitonic Half-Cleaner
// Top-32-of-64/128 (zero CUB sort, zero __syncthreads() for kWarps == 1!).
// NEVER qualifies `in` with __restrict__ or reads it with __ldg() per PDL memory contract!
template <int Threads>
__global__ void markov_merge(MarkovArgs a, const KeyWord* in, int parts, KeyWord* out, int offset) {
    constexpr int kWarps   = Threads / 32;
    constexpr int kCap     = kMarkovProposalCandidates;
    constexpr int kMaxCand = 128;

    __shared__ KeyWord warp_cut[kWarps];
    __shared__ KeyWord cands[kMaxCand];
    __shared__ int cand_count;
    __shared__ KeyWord winners[kWarps][kCap];

    const int b     = offset + static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const bool lse  = a.format != CandidateFormat::Keys;
    const int width = kCap + (lse ? 1 : 0);

    // Overlap static config/live reads with producer tail BEFORE PDL wait!
    const bool is_live = !a.live || __ldg(a.live + b) != 0;
    const int eff_cap  = is_live ? markov_cap(a, a.configs + b) : 0;
    float tau          = 1.0F;
    if (lse && is_live && a.format == CandidateFormat::KeysWithLse && a.configs) {
        const float t = __ldg(&a.configs[b].temperature);
        if (t > 0.0F) { tau = t; }
    }

    markov_pdl_wait();

    KeyWord* result = out + static_cast<std::int64_t>(blockIdx.x) * width;
    if (!is_live) {
        if (tid < width) { result[tid] = 0ULL; }
        return;
    }

    // Preload list[0..3] (32B = 1 single L2 sector!) in parallel to eliminate serialized
    // pointer chasing in Step 2 (99% of >=thresh walks terminate within k <= 3!).
    const KeyWord* list = in + (static_cast<std::int64_t>(blockIdx.x) * parts + tid) * width;
    KeyWord p0 = 0ULL, p1 = 0ULL, p2 = 0ULL, p3 = 0ULL;
    SoftmaxMass mass{};
    if (tid < parts) {
        p0 = list[0];
        p1 = list[1];
        p2 = list[2];
        p3 = list[3];
        if (lse && p0 != 0ULL) { mass = read_mass(list, kCap); }
    }
    const KeyWord h0 = p0;
    if (lse) {
        if constexpr (kWarps == 1) {
            mass = warp_softmax_mass(mass, tau);
        } else {
            mass = block_softmax_mass<Threads>(mass, tau);
        }
        if (tid == 0) { write_mass(mass.sum, result + kCap, true); }
    }

    // Step 1: lower bound `thresh` = max across warps of each warp's 20th-largest partition head.
    const int active_warps = (parts + 31) / 32;
    KeyWord thresh         = 0ULL;
    if constexpr (kWarps == 1) {
        KeyWord sh0 = markov_warp_sort_desc_u64(h0, lane);
        if (parts < kCap) {
            const KeyWord sh1 = markov_warp_sort_desc_u64(p1, lane);
            sh0               = markov_warp_merge_top32_desc_u64(sh0, sh1, lane);
        }
        thresh = __shfl_sync(0xffffffffU, sh0, kCap - 1);
        if (lane == 0) { cand_count = 0; }
        __syncwarp();
    } else {
        if (warp < active_warps) {
            const KeyWord sh0 = markov_warp_sort_desc_u64(h0, lane);
            if (lane == kCap - 1) { warp_cut[warp] = sh0; }
        } else if (lane == 0) {
            warp_cut[warp] = 0ULL;
        }
        if (tid == 0) { cand_count = 0; }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w < active_warps && warp_cut[w] > thresh) { thresh = warp_cut[w]; }
        }
    }

    // Step 2: collect all keys >= thresh via warp-ballot + single warp atomicAdd (~22-55 keys).
    auto warp_push = [&](bool valid, KeyWord val) __attribute__((always_inline)) {
        const unsigned m = __ballot_sync(0xffffffffU, valid);
        if (m == 0U) { return; }
        const int leader = __ffs(static_cast<int>(m)) - 1;
        int base         = 0;
        if (lane == leader) { base = atomicAdd(&cand_count, __popc(m)); }
        base = __shfl_sync(0xffffffffU, base, leader);
        if (valid) {
            const int pos = base + __popc(m & ((1U << lane) - 1U));
            if (pos < kMaxCand) { cands[pos] = val; }
        }
    };
    const bool keep0 = (tid < parts && p0 != 0ULL && p0 >= thresh);
    warp_push(keep0, p0);
    if (__any_sync(0xffffffffU, keep0)) {
        bool alive = keep0 && p1 != 0ULL && p1 >= thresh;
        if (__any_sync(0xffffffffU, alive)) {
            warp_push(alive, p1);
            alive = alive && p2 != 0ULL && p2 >= thresh;
            if (__any_sync(0xffffffffU, alive)) {
                warp_push(alive, p2);
                alive = alive && p3 != 0ULL && p3 >= thresh;
                if (__any_sync(0xffffffffU, alive)) {
                    warp_push(alive, p3);
                    for (int k = 4; k < kCap; ++k) {
                        KeyWord v = 0ULL;
                        if (alive) {
                            v     = list[k];
                            alive = (v != 0ULL && v >= thresh);
                        }
                        if (!__any_sync(0xffffffffU, alive)) { break; }
                        warp_push(alive, v);
                    }
                }
            }
        }
    }
    if constexpr (kWarps == 1) {
        __syncwarp();
    } else {
        __syncthreads();
    }

    // Step 3: pure-register Bitonic Half-Cleaner Top-32-of-{32,64,96,128} (zero CUB, ~0.8 us!).
    const int total = cand_count;
    if (total <= kMaxCand) {
        if (warp == 0) {
            KeyWord top = markov_warp_sort_desc_u64((lane < total) ? cands[lane] : 0ULL, lane);
            if (total > 32) {
                const KeyWord b1 =
                    markov_warp_sort_desc_u64((lane + 32 < total) ? cands[lane + 32] : 0ULL, lane);
                top = markov_warp_merge_top32_desc_u64(top, b1, lane);
            }
            if (total > 64) {
                const KeyWord b2 =
                    markov_warp_sort_desc_u64((lane + 64 < total) ? cands[lane + 64] : 0ULL, lane);
                top = markov_warp_merge_top32_desc_u64(top, b2, lane);
            }
            if (total > 96) {
                const KeyWord b3 =
                    markov_warp_sort_desc_u64((lane + 96 < total) ? cands[lane + 96] : 0ULL, lane);
                top = markov_warp_merge_top32_desc_u64(top, b3, lane);
            }
            if (lane < kCap) { result[lane] = (lane < eff_cap) ? top : 0ULL; }
        }
        return;
    }

    // Exact fallback for pathological >128-way ties at threshold.
    constexpr int kCached = 5;
    KeyWord prefix[kCached]{};
    if (tid < parts) {
#pragma unroll
        for (int i = 0; i < kCached; ++i) { prefix[i] = list[i]; }
    }
    if (warp < active_warps) {
        const KeyWord key = markov_merge_warp<kCached>(prefix, list, parts - warp * 32);
        if (lane < kCap) { winners[warp][lane] = key; }
    }
    if constexpr (kWarps > 1) { __syncthreads(); }
    if (warp == 0) {
        const KeyWord merged =
            markov_merge_warp<kCap>(winners[lane % kWarps], nullptr, active_warps);
        if (lane < kCap) { result[lane] = (lane < eff_cap) ? merged : 0ULL; }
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

template <bool FusedLookup>
void launch_markov_logits_candidates(const MarkovArgs& args, const SelectPlan& plan, int batch,
                                     int out_stride, Tensor& out, WorkspaceArena& workspace,
                                     const ExecutionView& exec) {
    const int dev  = exec.device_id();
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
    const auto stream  = cuda_stream_of(exec);
    const int sms      = std::max(1, exec.multiprocessor_count());
    const bool has_lse = (args.format != CandidateFormat::Keys);
    const bool use_pdl = markov_device_supports_pdl(dev);
    const bool fast_rank =
        (args.rank == 256 && is_aligned_ptr(args.head, 16) && is_aligned_ptr(args.embed, 16));

    for (int offset = 0; offset < batch; offset += kColumnSlab) {
        const int n = std::min(kColumnSlab, batch - offset);
        auto* result =
            static_cast<KeyWord*>(out.data) + static_cast<std::int64_t>(offset) * out_stride;
        // L2-resident head sharing (blocks <= 4 sweet spot, 96 CTAs = 2 CTAs/SM):
        //   B = 1:      markov_partial_warp,    run_parts = 96
        //   B = 2..8:   markov_partial_mma<8>,  blocks = 1, run_parts = 96 (merge<128>)
        //   B = 9..16:  markov_partial_mma<8>,  blocks = 2, run_parts = 48 (1.5MiB L2 head,
        //   merge<64>) B = 17..32: markov_partial_mma<8>,  blocks = 4, run_parts = 24 (768KB L2
        //   head, merge<32>) B = 33..64: markov_partial_mma<16>, blocks = 4, run_parts = 24 (768KB
        //   L2 head, merge<32>) B > 64:     markov_partial_mma<32>, blocks = div_up(n, 32),
        //   run_parts = max(1, 2*sms/blocks)
        const int col_tile     = (n <= 32) ? 8 : ((n <= 64) ? 16 : 32);
        const int blocks       = (n == 1) ? 1 : div_up(n, col_tile);
        const int target_parts = !fast_rank ? plan.partials : std::max(1, (2 * sms) / blocks);
        const int run_parts    = std::min(plan.partials, target_parts);
        auto* partial          = run_parts == 1 ? result : first;

        if (!fast_rank) {
            markov_partial<1, MarkovProjection::Generic, FusedLookup>
                <<<plan.partials * n, kBlockThreads, 0, stream>>>(args, offset, n, n, partial);
        } else {
            auto dispatch_fast = [&]<bool HasLse>() {
                auto launch_mma = [&]<int Columns, bool PreIssue>() {
                    markov_partial_mma<Columns, HasLse, FusedLookup, PreIssue>
                        <<<run_parts * blocks, kMarkovMmaThreads, 0, stream>>>(
                            args, offset, n, blocks, run_parts, partial);
                };
                const bool full_tiles = (n % col_tile == 0);
                if (n == 1) {
                    markov_partial_warp<HasLse, FusedLookup>
                        <<<run_parts, kMarkovWarpThreads, 0, stream>>>(args, offset, n, run_parts,
                                                                       partial);
                } else if (col_tile == 8) {
                    if (full_tiles) {
                        launch_mma.template operator()<8, true>();
                    } else {
                        launch_mma.template operator()<8, false>();
                    }
                } else if (col_tile == 16) {
                    if (full_tiles) {
                        launch_mma.template operator()<16, true>();
                    } else {
                        launch_mma.template operator()<16, false>();
                    }
                } else {
                    launch_mma.template operator()<32, false>();
                }
            };
            if (has_lse) {
                dispatch_fast.template operator()<true>();
            } else {
                dispatch_fast.template operator()<false>();
            }
        }

        if (run_parts == 1) { continue; }
        if (fast_rank && args.cap == 1) {
            auto launch_mg = [&]<bool HasLse>() {
                if (run_parts <= 32) {
                    markov_launch_dependent(use_pdl, dim3(n), dim3(32), stream,
                                            markov_merge_greedy<32, HasLse>, args, partial,
                                            run_parts, result, offset);
                } else if (run_parts <= 64) {
                    markov_launch_dependent(use_pdl, dim3(n), dim3(64), stream,
                                            markov_merge_greedy<64, HasLse>, args, partial,
                                            run_parts, result, offset);
                } else if (run_parts <= 128) {
                    markov_launch_dependent(use_pdl, dim3(n), dim3(128), stream,
                                            markov_merge_greedy<128, HasLse>, args, partial,
                                            run_parts, result, offset);
                } else {
                    markov_launch_dependent(use_pdl, dim3(n), dim3(256), stream,
                                            markov_merge_greedy<256, HasLse>, args, partial,
                                            run_parts, result, offset);
                }
            };
            if (has_lse) {
                launch_mg.template operator()<true>();
            } else {
                launch_mg.template operator()<false>();
            }
            continue;
        }
        if (args.cap > 1 && run_parts <= 512) {
            const bool pdl = fast_rank && use_pdl;
            if (run_parts <= 32) {
                markov_launch_dependent(pdl, dim3(n), dim3(32), stream, markov_merge<32>, args,
                                        partial, run_parts, result, offset);
            } else if (run_parts <= 64) {
                markov_launch_dependent(pdl, dim3(n), dim3(64), stream, markov_merge<64>, args,
                                        partial, run_parts, result, offset);
            } else if (run_parts <= 128) {
                markov_launch_dependent(pdl, dim3(n), dim3(128), stream, markov_merge<128>, args,
                                        partial, run_parts, result, offset);
            } else if (run_parts <= 256) {
                markov_launch_dependent(pdl, dim3(n), dim3(256), stream, markov_merge<256>, args,
                                        partial, run_parts, result, offset);
            } else {
                markov_launch_dependent(pdl, dim3(n), dim3(512), stream, markov_merge<512>, args,
                                        partial, run_parts, result, offset);
            }
            continue;
        }
        auto merge = [&]<CandidateFormat F>() {
            merge_markov<F>(args, run_parts, offset, n, partial, second, result, stream);
        };
        switch (args.format) {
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

// Fast token-order FP64 CDF draw: 32-lane integer/float bitonic sort by ascending token ID
// followed by a 5-step FP64 warp inclusive scan (7 FP64 ops vs 41 in O(K) exact_draw).
__device__ __forceinline__ int exact_draw_fast(int token, float weight, double uniform) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int t          = token;
    float w        = weight;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int ot    = __shfl_xor_sync(0xffffffffU, t, stride);
            const float ow  = __shfl_xor_sync(0xffffffffU, w, stride);
            const bool lo   = (lane & stride) == 0;
            const bool swap = (lo == dir) ? (t > ot) : (t < ot);
            if (swap) {
                t = ot;
                w = ow;
            }
        }
    }
    double cdf = static_cast<double>(w);
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double earlier = __shfl_up_sync(0xffffffffU, cdf, off);
        if (lane >= off) { cdf += earlier; }
    }
    const double total  = __shfl_sync(0xffffffffU, cdf, 31);
    const double target = uniform * total;
    const unsigned hits = __ballot_sync(0xffffffffU, w > 0.0F && target < cdf);
    if (hits != 0U) { return __shfl_sync(0xffffffffU, t, __ffs(static_cast<int>(hits)) - 1); }
    const unsigned pos = __ballot_sync(0xffffffffU, w > 0.0F);
    return __shfl_sync(0xffffffffU, t, 31 - __clz(static_cast<int>(pos)));
}

// R <= 2 issues both lists together. Larger groups merge one ordered list at a time.
template <bool RelativeLse, int FixedRanks>
__launch_bounds__(32) __global__
    void sample_proposal_kernel(const unsigned long long* __restrict__ keys, int cap, int batch,
                                int ranks, const SamplingRowDesc* __restrict__ configs,
                                const int* __restrict__ base_positions,
                                const std::uint64_t* __restrict__ step_nonces, int step_index,
                                const int* __restrict__ live, int* __restrict__ drafts,
                                std::int64_t drafts_col_stride, std::int64_t drafts_row_stride,
                                int* __restrict__ prop_ids, std::int64_t ids_col_stride,
                                std::int64_t ids_row_stride, float* __restrict__ prop_probs,
                                std::int64_t probs_col_stride, std::int64_t probs_row_stride,
                                int k_q, int* __restrict__ step_drafts) {
    static_assert(FixedRanks == 0 || FixedRanks == 1 || FixedRanks == 2);
    const int row  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    // Issue all independent cold reads in parallel in a single memory wave (only 5 used cfg
    // fields).
    const int is_live              = live ? __ldg(live + row) : 1;
    const float cfg_temp           = configs ? __ldg(&configs[row].temperature) : 0.0F;
    const int cfg_top_k            = configs ? __ldg(&configs[row].top_k) : 1;
    const float cfg_top_p          = configs ? __ldg(&configs[row].top_p) : 1.0F;
    const float cfg_min_p          = configs ? __ldg(&configs[row].min_p) : 0.0F;
    const unsigned long long seed  = configs ? __ldg(&configs[row].seed) : 0ULL;
    const int base_pos             = base_positions ? __ldg(base_positions + row) : 0;
    const unsigned long long nonce = step_nonces ? __ldg(step_nonces + row) : 0ULL;

    const int width        = cap + (RelativeLse ? 1 : 0);
    const auto* first      = keys + static_cast<std::int64_t>(row) * width;
    unsigned long long key = lane < cap ? __ldg(first + lane) : 0ULL;
    unsigned long long oth = 0ULL;
    if constexpr (FixedRanks == 2) {
        const int rev = 31 - lane;
        oth = rev < cap ? __ldg(first + static_cast<std::int64_t>(batch) * width + rev) : 0ULL;
    }

    int* draft_dst = drafts + static_cast<std::int64_t>(row) * drafts_row_stride +
                     static_cast<std::int64_t>(step_index) * drafts_col_stride;
    int* ids_dst = prop_ids + static_cast<std::int64_t>(row) * ids_row_stride +
                   static_cast<std::int64_t>(step_index) * ids_col_stride;
    float* probs_dst = prop_probs + static_cast<std::int64_t>(row) * probs_row_stride +
                       static_cast<std::int64_t>(step_index) * probs_col_stride;

    if (!is_live) {
        if (lane == 0) {
            *draft_dst = 0;
            if (step_drafts) { step_drafts[row] = 0; }
        }
        for (int k = lane; k < k_q; k += 32) {
            ids_dst[k]   = -1;
            probs_dst[k] = 0.0F;
        }
        return;
    }

    if constexpr (FixedRanks == 2) {
        key = markov_warp_bitonic_merge_desc_u64(max(key, oth), lane);
    } else if constexpr (!FixedRanks) {
        for (int r = 1; r < ranks; ++r) {
            const auto* next = first + static_cast<std::int64_t>(r) * batch * width;
            key = markov_warp_merge_top32_desc_u64(key, lane < cap ? next[lane] : 0ULL, lane);
        }
    }

    const bool greedy = !(cfg_temp > 0.0F);
    const int limit =
        greedy ? 1 : min(sampling_candidate_cap(cfg_top_k, kMarkovProposalCandidates), cap);
    const int count = __popc(__ballot_sync(0xffffffffU, lane < limit && key != 0ULL));
    if (count == 0) {
        if (lane == 0) {
            *draft_dst = -1;
            if (step_drafts) { step_drafts[row] = -1; }
        }
        for (int k = lane; k < k_q; k += 32) {
            ids_dst[k]   = -1;
            probs_dst[k] = 0.0F;
        }
        return;
    }

    const int id = lane < count ? id_from_order_key(key) : -1;
    if (greedy) {
        if (lane == 0) {
            *draft_dst = id;
            if (step_drafts) { step_drafts[row] = id; }
        }
        for (int k = lane; k < k_q; k += 32) {
            ids_dst[k]   = (k == 0) ? id : -1;
            probs_dst[k] = (k == 0) ? 1.0F : 0.0F;
        }
        return;
    }

    // Filter the proposal on its bounded top-k support.
    const float score    = lane < count ? score_from_order_key(key) : 0.0F;
    const float max_s    = __shfl_sync(0xffffffffU, score, 0);
    const float inv_temp = 1.0F / cfg_temp;
    const float m        = max_s * inv_temp;
    const float weight   = lane < count ? __expf(score * inv_temp - m) : 0.0F;

    const float prefix     = warp_inclusive_scan(weight);
    const float total_w    = __shfl_sync(0xffffffffU, prefix, count - 1);
    const float prev       = __shfl_up_sync(0xffffffffU, prefix, 1);
    const float max_weight = __shfl_sync(0xffffffffU, weight, 0);
    const bool keep        = lane == 0 || (lane < count && weight >= max_weight * cfg_min_p &&
                                    (cfg_top_p >= 1.0F || prev < cfg_top_p * total_w));
    const int support      = __popc(__ballot_sync(0xffffffffU, keep));
    const float sum_w      = __shfl_sync(0xffffffffU, prefix, support - 1);
    const float prob       = lane < support ? (weight / sum_w) : 0.0F;

    // Issue proposal output stores immediately so DRAM writes overlap with exact_uniform/draw.
    if (lane < k_q) {
        ids_dst[lane]   = (lane < support) ? id : -1;
        probs_dst[lane] = prob;
    }
    for (int k = lane + 32; k < k_q; k += 32) {
        ids_dst[k]   = -1;
        probs_dst[k] = 0.0F;
    }

    if (support == 1) {
        if (lane == 0) {
            *draft_dst = id;
            if (step_drafts) { step_drafts[row] = id; }
        }
        return;
    }

    const double u =
        exact_uniform(seed, nonce, base_pos + step_index, SamplePurpose::MarkovProposal);
    const int token = lane < support ? id : INT_MAX;
    const int drawn = exact_draw_fast(token, prob, u);
    if (lane == 0) {
        *draft_dst = drawn;
        if (step_drafts) { step_drafts[row] = drawn; }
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
                              const SamplingRowDesc* configs, const ShardedGrammarMaskTable& masks,
                              const Tensor& drafts, std::int32_t step, const Tensor& live,
                              CandidateFormat format, Tensor& out, WorkspaceArena& workspace,
                              const ExecutionView& exec) {
    constexpr const char* op = "markov_logits_candidates";
    if (!exec.valid()) { throw std::invalid_argument("markov_logits_candidates: invalid exec"); }
    const int dev = exec.device_id(), rows = base.ne[0], batch = base.ne[1], rank = embed.ne[0];
    check_device_tensor(base, "base_logits", dev, op, false);
    check_contiguous_dtype(embed, DType::BF16, "markov_embed", dev, op, false);
    check_contiguous_dtype(out, DType::I64, "out", dev, op, false);
    check_live_rows(live, batch, dev, op);
    const int cap                 = out.ne[0] - (format != CandidateFormat::Keys);
    const auto plan               = markov_plan(rows, batch, cap, format);
    const bool fp32               = base.dtype == DType::FP32;
    const std::int64_t elem_bytes = fp32 ? 4 : 2;
    if ((base.dtype != DType::BF16 && base.dtype != DType::FP32) || base.ne[2] != 1 ||
        base.ne[3] != 1 || base.nb[0] != elem_bytes ||
        (batch > 1 && (base.nb[1] < static_cast<std::int64_t>(rows) * elem_bytes ||
                       (base.nb[1] % elem_bytes) != 0)) ||
        embed.ne[1] != batch || embed.ne[2] != 1 || embed.ne[3] != 1 || rank < 1 || begin < 0 ||
        domain <= 0 || out.ne[1] != 1 || out.ne[2] != batch || out.ne[3] != 1 || !configs ||
        !is_aligned_ptr(configs, alignof(SamplingRowDesc)) ||
        (masks.words &&
         (masks.device_id != dev || masks.stride_words <= 0 || masks.total_cols <= 0))) {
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
    const std::int64_t base_stride = (batch > 1) ? (base.nb[1] / elem_bytes) : rows;
    const bool aligned = is_aligned_ptr(base.data, 16) && (batch <= 1 || (base.nb[1] % 16) == 0);
    const MarkovArgs args{base.data,
                          base_stride,
                          static_cast<const Bf*>(head.qdata),
                          static_cast<const Bf*>(embed.data),
                          nullptr,
                          0,
                          nullptr,
                          configs,
                          masks,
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
                          false,
                          format};
    launch_markov_logits_candidates<false>(args, plan, batch, out.ne[0], out, workspace, exec);
}

void markov_logits_candidates(const Tensor& base_logits, const Tensor& prev_tokens,
                              const Weight& markov_embed_table, const Weight& markov_head,
                              std::int32_t token_begin, std::int32_t token_domain,
                              const SamplingRowDesc* configs, const ShardedGrammarMaskTable& masks,
                              const Tensor& drafts, std::int32_t step_index,
                              const Tensor& live_rows, CandidateFormat format, Tensor& out,
                              Tensor* markov_embed_out, WorkspaceArena& workspace,
                              const ExecutionView& exec) {
    constexpr const char* op = "markov_logits_candidates(fused)";
    if (!exec.valid()) { throw std::invalid_argument(std::string(op) + ": invalid exec"); }
    const int dev = exec.device_id(), rows = base_logits.ne[0], batch = base_logits.ne[1];
    check_device_tensor(base_logits, "base_logits", dev, op, false);
    check_device_tensor(prev_tokens, "prev_tokens", dev, op, false);
    check_contiguous_dtype(out, DType::I64, "out", dev, op, false);
    check_live_rows(live_rows, batch, dev, op);
    const int cap                 = out.ne[0] - (format != CandidateFormat::Keys);
    const auto plan               = markov_plan(rows, batch, cap, format);
    const bool fp32               = base_logits.dtype == DType::FP32;
    const std::int64_t elem_bytes = fp32 ? 4 : 2;
    if ((base_logits.dtype != DType::BF16 && base_logits.dtype != DType::FP32) ||
        base_logits.ne[2] != 1 || base_logits.ne[3] != 1 || base_logits.nb[0] != elem_bytes ||
        (batch > 1 && (base_logits.nb[1] < static_cast<std::int64_t>(rows) * elem_bytes ||
                       (base_logits.nb[1] % elem_bytes) != 0)) ||
        prev_tokens.dtype != DType::I32 || prev_tokens.ne[0] != batch || prev_tokens.ne[1] != 1 ||
        prev_tokens.ne[2] != 1 || prev_tokens.ne[3] != 1 || (prev_tokens.nb[0] % 4) != 0 ||
        token_begin < 0 || token_domain <= 0 || out.ne[1] != 1 || out.ne[2] != batch ||
        out.ne[3] != 1 || !configs || !is_aligned_ptr(configs, alignof(SamplingRowDesc)) ||
        (masks.words &&
         (masks.device_id != dev || masks.stride_words <= 0 || masks.total_cols <= 0))) {
        throw std::invalid_argument(std::string(op) + ": invalid logits, prev_tokens or selection");
    }
    if (!is_device_memory(markov_embed_table.memory_kind) || markov_embed_table.device_id != dev ||
        !markov_embed_table.qdata || markov_embed_table.qtype != QType::BF16 ||
        markov_embed_table.layout != QuantLayout::Contiguous || markov_embed_table.ndim != 2 ||
        markov_embed_table.n < token_domain || markov_embed_table.k < 1 ||
        markov_embed_table.shape[0] != markov_embed_table.n ||
        markov_embed_table.shape[1] != markov_embed_table.k ||
        markov_embed_table.padded_shape[0] != markov_embed_table.n ||
        markov_embed_table.padded_shape[1] != markov_embed_table.k) {
        throw std::invalid_argument(std::string(op) + ": invalid markov_embed_table");
    }
    const int rank = markov_embed_table.k;
    if (!is_device_memory(markov_head.memory_kind) || markov_head.device_id != dev ||
        !markov_head.qdata || markov_head.qtype != QType::BF16 ||
        markov_head.layout != QuantLayout::Contiguous || markov_head.ndim != 2 ||
        markov_head.n != rows || markov_head.k != rank || markov_head.shape[0] != rows ||
        markov_head.shape[1] != rank || markov_head.padded_shape[0] != rows ||
        markov_head.padded_shape[1] != rank) {
        throw std::invalid_argument(std::string(op) + ": invalid markov_head");
    }
    if (drafts.data) {
        check_device_tensor(drafts, "drafts", dev, op, false);
        if (drafts.dtype != DType::I32 || drafts.ne[1] != batch || drafts.ne[2] != 1 ||
            drafts.ne[3] != 1 || drafts.nb[0] % 4 || drafts.nb[1] % 4) {
            throw std::invalid_argument(std::string(op) + ": invalid drafts");
        }
    }
    if (step_index < 0 || step_index > (drafts.data ? drafts.ne[0] : 0)) {
        throw std::invalid_argument(std::string(op) + ": invalid step_index");
    }
    check_disjoint(out, base_logits, "out and base_logits", op);
    check_disjoint(out, prev_tokens, "out and prev_tokens", op);
    if (ranges_overlap(out.data, tensor_span_bytes(out), markov_embed_table.payload,
                       markov_embed_table.payload_bytes) ||
        ranges_overlap(out.data, tensor_span_bytes(out), markov_head.payload,
                       markov_head.payload_bytes)) {
        throw std::invalid_argument(std::string(op) + ": out overlaps weight table");
    }

    Bf* embed_out_ptr      = nullptr;
    bool embed_out_aligned = false;
    if (markov_embed_out != nullptr && markov_embed_out->data != nullptr) {
        check_contiguous_dtype(*markov_embed_out, DType::BF16, "markov_embed_out", dev, op, false);
        if (markov_embed_out->ne[0] != rank || markov_embed_out->ne[1] != batch ||
            markov_embed_out->ne[2] != 1 || markov_embed_out->ne[3] != 1) {
            throw std::invalid_argument(std::string(op) + ": markov_embed_out shape mismatch");
        }
        check_disjoint(*markov_embed_out, out, "markov_embed_out and out", op);
        check_disjoint(*markov_embed_out, base_logits, "markov_embed_out and base_logits", op);
        check_disjoint(*markov_embed_out, prev_tokens, "markov_embed_out and prev_tokens", op);
        if (ranges_overlap(markov_embed_out->data, tensor_span_bytes(*markov_embed_out),
                           markov_embed_table.payload, markov_embed_table.payload_bytes) ||
            ranges_overlap(markov_embed_out->data, tensor_span_bytes(*markov_embed_out),
                           markov_head.payload, markov_head.payload_bytes)) {
            throw std::invalid_argument(std::string(op) +
                                        ": markov_embed_out overlaps weight table");
        }
        embed_out_ptr     = static_cast<Bf*>(markov_embed_out->data);
        embed_out_aligned = is_aligned_ptr(embed_out_ptr, 16);
    }

    const std::int64_t base_stride = (batch > 1) ? (base_logits.nb[1] / elem_bytes) : rows;
    const bool aligned =
        is_aligned_ptr(base_logits.data, 16) && (batch <= 1 || (base_logits.nb[1] % 16) == 0);
    const MarkovArgs args{base_logits.data,
                          base_stride,
                          static_cast<const Bf*>(markov_head.qdata),
                          static_cast<const Bf*>(markov_embed_table.qdata),
                          static_cast<const int*>(prev_tokens.data),
                          prev_tokens.nb[0] / 4,
                          embed_out_ptr,
                          configs,
                          masks,
                          static_cast<const int*>(live_rows.data),
                          make_token_rows(drafts),
                          step_index,
                          token_begin,
                          token_domain,
                          rows,
                          rank,
                          cap,
                          fp32,
                          aligned,
                          embed_out_aligned,
                          format};
    launch_markov_logits_candidates<true>(args, plan, batch, out.ne[0], out, workspace, exec);
}

void sample_proposal_candidates(const Tensor& keys, CandidateFormat format,
                                const SamplingRowDesc* configs, const Tensor& base_positions,
                                const Tensor& step_nonces, std::int32_t step_index,
                                const Tensor& live_rows, Tensor& drafts,
                                Tensor& proposal_candidate_ids, Tensor& proposal_probs,
                                Tensor step_drafts_out, const ExecutionView& exec) {
    constexpr const char* kOp = "sample_proposal_candidates";
    if (!exec.valid()) { throw std::invalid_argument(std::string(kOp) + ": invalid exec"); }
    if (format != CandidateFormat::Keys && format != CandidateFormat::KeysWithLse &&
        format != CandidateFormat::KeysWithLogprobLse) {
        throw std::invalid_argument(std::string(kOp) + ": invalid CandidateFormat");
    }
    if (configs && !is_aligned_ptr(configs, alignof(SamplingRowDesc))) {
        throw std::invalid_argument(std::string(kOp) + ": misaligned configs");
    }
    const int dev      = exec.device_id();
    const bool has_lse = (format != CandidateFormat::Keys);
    check_contiguous_dtype(keys, DType::I64, "keys", dev, kOp, false);
    const int cap   = keys.ne[0] - (has_lse ? 1 : 0);
    const int batch = keys.ne[2];
    const int ranks = keys.ne[3];
    if (cap < 1 || cap > kMarkovProposalCandidates || keys.ne[1] != 1 || batch < 1 || ranks < 1 ||
        ranks > 16) {
        throw std::invalid_argument(std::string(kOp) + ": invalid keys shape");
    }
    if (configs || base_positions.data) {
        check_contiguous_dtype(base_positions, DType::I32, "base_positions", dev, kOp, false);
        if (base_positions.ne[0] != batch || base_positions.numel() != batch) {
            throw std::invalid_argument(std::string(kOp) + ": invalid base_positions");
        }
    }
    if (step_nonces.data) {
        check_contiguous_dtype(step_nonces, DType::U64, "step_nonces", dev, kOp, false);
        if (step_nonces.ne[0] != batch || step_nonces.numel() != batch) {
            throw std::invalid_argument(std::string(kOp) + ": invalid step_nonces");
        }
    }
    check_live_rows(live_rows, batch, dev, kOp);

    check_device_tensor(drafts, "drafts", dev, kOp, false);
    check_device_tensor(proposal_candidate_ids, "proposal_candidate_ids", dev, kOp, false);
    check_device_tensor(proposal_probs, "proposal_probs", dev, kOp, false);
    const int d   = drafts.ne[0];
    const int k_q = proposal_candidate_ids.ne[0];
    if (drafts.dtype != DType::I32 || d < 1 || drafts.ne[1] != batch || drafts.ne[2] != 1 ||
        drafts.ne[3] != 1 || (drafts.nb[0] % 4) != 0 || (drafts.nb[1] % 4) != 0 || step_index < 0 ||
        step_index >= d || proposal_candidate_ids.dtype != DType::I32 || k_q < cap ||
        proposal_candidate_ids.ne[1] != d || proposal_candidate_ids.ne[2] != batch ||
        proposal_candidate_ids.ne[3] != 1 || proposal_candidate_ids.nb[0] != 4 ||
        (proposal_candidate_ids.nb[1] % 4) != 0 || (proposal_candidate_ids.nb[2] % 4) != 0 ||
        proposal_probs.dtype != DType::FP32 || proposal_probs.ne[0] != k_q ||
        proposal_probs.ne[1] != d || proposal_probs.ne[2] != batch || proposal_probs.ne[3] != 1 ||
        proposal_probs.nb[0] != 4 || (proposal_probs.nb[1] % 4) != 0 ||
        (proposal_probs.nb[2] % 4) != 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid output shape, stride or step");
    }
    check_disjoint(drafts, keys, "drafts and keys", kOp);
    check_disjoint(proposal_candidate_ids, keys, "proposal_candidate_ids and keys", kOp);
    check_disjoint(proposal_probs, keys, "proposal_probs and keys", kOp);
    check_disjoint(drafts, proposal_candidate_ids, "drafts and proposal_candidate_ids", kOp);
    check_disjoint(drafts, proposal_probs, "drafts and proposal_probs", kOp);
    check_disjoint(proposal_candidate_ids, proposal_probs,
                   "proposal_candidate_ids and proposal_probs", kOp);
    if (step_drafts_out.data) {
        check_contiguous_dtype(step_drafts_out, DType::I32, "step_drafts_out", dev, kOp, false);
        if (step_drafts_out.ne[0] != batch || step_drafts_out.numel() != batch) {
            throw std::invalid_argument(std::string(kOp) + ": invalid step_drafts_out");
        }
        check_disjoint(step_drafts_out, keys, "step_drafts_out and keys", kOp);
        check_disjoint(step_drafts_out, drafts, "step_drafts_out and drafts", kOp);
        check_disjoint(step_drafts_out, proposal_candidate_ids,
                       "step_drafts_out and proposal_candidate_ids", kOp);
        check_disjoint(step_drafts_out, proposal_probs, "step_drafts_out and proposal_probs", kOp);
    }

    const auto stream = cuda_stream_of(exec);
    auto launch       = [&]<bool RelativeLse>() {
        auto run = [&]<int R>() {
            sample_proposal_kernel<RelativeLse, R><<<static_cast<unsigned>(batch), 32, 0, stream>>>(
                static_cast<const unsigned long long*>(keys.data), cap, batch, ranks, configs,
                static_cast<const int*>(base_positions.data),
                static_cast<const std::uint64_t*>(step_nonces.data), step_index,
                static_cast<const int*>(live_rows.data), static_cast<int*>(drafts.data),
                drafts.nb[0] / 4, drafts.nb[1] / 4, static_cast<int*>(proposal_candidate_ids.data),
                proposal_candidate_ids.nb[1] / 4, proposal_candidate_ids.nb[2] / 4,
                static_cast<float*>(proposal_probs.data), proposal_probs.nb[1] / 4,
                proposal_probs.nb[2] / 4, k_q, static_cast<int*>(step_drafts_out.data));
        };
        if (ranks == 1)
            run.template operator()<1>();
        else if (ranks == 2)
            run.template operator()<2>();
        else
            run.template operator()<0>();
    };
    if (has_lse) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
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
