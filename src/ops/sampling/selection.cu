#include "ninfer/ops/sampling.h"
#include "ops/common/host/operands.h"
#include "ops/sampling/kernels/distribution.cuh"
#include "ops/sampling/kernels/selection.cuh"

#include <algorithm>
#include <cstring>

namespace ninfer::ops {
namespace {
using namespace sampling_detail;
using namespace common;

constexpr int kBlockThreads    = 256;
constexpr int kSmallTile       = 2048; // 256 * 8
constexpr int kWideTile        = 4096; // 256 * 16
constexpr int kWideTileColumns = 4;
constexpr int kColumnSlab      = 65535;
constexpr int kMergeFanInSmall = (kBlockThreads * 8) / kSamplerCandidateCap;  // 102
constexpr int kMergeFanInLarge = (kBlockThreads * 16) / kSamplerCandidateCap; // 204
constexpr const char* kOp      = "vocabulary_candidates";

struct Plan {
    int partials, tile;
    std::size_t first_bytes, second_bytes;

    std::size_t bytes() const { return first_bytes + second_bytes; }
};

Plan plan(int rows, std::int64_t columns, int cap, bool relative_lse) {
    if (rows <= 0 || columns <= 0 || (cap != 1 && cap != kSamplerCandidateCap))
        throw std::invalid_argument("vocabulary_candidates: invalid workspace profile");
    columns            = std::min(columns, std::int64_t(kColumnSlab));
    const int tile     = rows > kSmallTile && columns >= kWideTileColumns ? kWideTile : kSmallTile;
    const int partials = (rows - 1) / tile + 1;
    const auto bytes   = [&](int lists) {
        return (std::size_t(lists) * columns * (cap + relative_lse) * 8 + 255) & ~std::size_t(255);
    };
    return {partials, tile, partials == 1 ? 0 : bytes(partials),
            cap == kSamplerCandidateCap && partials > kMergeFanInLarge
                ? bytes(div_up(partials, kMergeFanInLarge))
                : 0};
}

// Intermediate records carry shifted mass directly. Only the public records encode its log.
__device__ __forceinline__ void write_mass(float sum, unsigned long long* output, bool final) {
    *output = __float_as_uint(final && sum != 0.0f ? logf(sum) : sum);
}

__device__ __forceinline__ SoftmaxMass read_mass(const unsigned long long* record, int cap) {
    return record[0] ? SoftmaxMass{score_from_order_key(record[0]),
                                   __uint_as_float(static_cast<unsigned int>(record[cap]))}
                     : SoftmaxMass{};
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* src, int available, bool aligned16,
                                            __nv_bfloat16 (&dst)[8]) {
    if (aligned16 && available >= 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        std::memcpy(dst, &raw, sizeof(raw));
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = j < available ? src[j] : __float2bfloat16(0.0f);
    }
}

__device__ __forceinline__ void load_i32x8(const int* src, int available, bool aligned16,
                                           int (&dst)[8]) {
    if (!src) {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = 0;
        return;
    }
    if (aligned16 && available >= 8) {
        const uint4 lo = *reinterpret_cast<const uint4*>(src);
        const uint4 hi = *reinterpret_cast<const uint4*>(src + 4);
        std::memcpy(dst, &lo, sizeof(lo));
        std::memcpy(dst + 4, &hi, sizeof(hi));
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = j < available ? src[j] : 0;
    }
}

__device__ __forceinline__ unsigned int load_mask8(const std::uint32_t* mask_row, int first_token,
                                                   int available) {
    if (!mask_row) return available >= 8 ? 0xffU : ((1U << max(available, 0)) - 1U);
    if ((first_token & 7) == 0 && available >= 8)
        return (mask_row[first_token >> 5] >> (first_token & 24)) & 0xffU;
    unsigned int bits = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < available) {
            const int token = first_token + j;
            if ((mask_row[token >> 5] >> (token & 31)) & 1U) bits |= (1U << j);
        }
    }
    return bits;
}

template <int Items, bool RelativeLse, int MinBlocks>
__launch_bounds__(kBlockThreads, MinBlocks) __global__
    void threshold_partial(const __nv_bfloat16* logits, int rows, int begin, int domain,
                           const SamplingConfig* configs, const int* valid, TokenRows drafts,
                           int tokens, std::int64_t column_offset, unsigned long long* output,
                           int partials, int capacity) {
    static_assert(Items % 8 == 0);
    constexpr int kTile     = kBlockThreads * Items;
    constexpr int kVecCount = Items / 8;
    const int tid           = threadIdx.x;
    const auto column       = column_offset + blockIdx.y;
    const int b = column / tokens, t = column % tokens, partial = blockIdx.x;
    const int record_width = capacity + RelativeLse;
    auto* result = output + (std::int64_t(blockIdx.y) * partials + partial) * record_width;
    if (valid && t >= valid[b]) {
        if (tid < record_width) result[tid] = 0;
        return;
    }

    const int start      = partial * kTile;
    const auto base      = column * rows;
    const int origin     = std::int64_t(begin) + start < domain ? begin + start : 0;
    const auto remaining = std::int64_t(domain) - begin - start;
    const int available  = remaining > 0 ? int(min(std::int64_t(rows - start), remaining)) : 0;
    const auto* row_ptr  = logits + base + start;
    const bool logits_aligned = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15U) == 0;

    SamplingConfig cfg{};
    if (configs) cfg = configs[b];
    const bool penalties =
        configs != nullptr && (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
    const int cap =
        capacity == 1 || !configs || !(cfg.temperature > 0.0f) ? 1
                                                               : sampling_candidate_cap(cfg, domain);
    const float temperature = configs && cfg.temperature > 0.0f ? cfg.temperature : 1.0f;
    const std::uint32_t* mask_row =
        configs && cfg.mask.words ? cfg.mask.words + std::int64_t(t) * cfg.mask.stride : nullptr;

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
            unsigned int best = 0;
#pragma unroll
            for (int v = 0; v < kVecCount; ++v) {
                const int chunk_base = (v * kBlockThreads + tid) * 8;
                const int avail      = available - chunk_base;
                if (avail > 0) {
                    __nv_bfloat16 vals[8];
                    load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                    const unsigned int mask_bits =
                        load_mask8(mask_row, origin + chunk_base, avail);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (mask_bits & (1U << j)) {
                            best = max(best,
                                       sampling_bf16_tile_sort_key<Compact>(vals[j], chunk_base + j));
                            if constexpr (RelativeLse)
                                mass.add(__bfloat162float(vals[j]), temperature);
                        }
                    }
                }
            }
            best = __reduce_max_sync(0xffffffffU, best);
            if ((tid & 31) == 0) storage.greedy_warp_compact[tid >> 5] = best;
            __syncthreads();
            if (tid < 32) {
                best = __reduce_max_sync(0xffffffffU,
                                         tid < kBlockThreads / 32 ? storage.greedy_warp_compact[tid]
                                                                  : 0U);
                if (tid == 0) result[0] = sampling_expand_bf16_tile_sort_key<Compact>(best, origin);
            }
            if (tid > 0 && tid < capacity) result[tid] = 0;
        } else {
            unsigned int keys[Items];
#pragma unroll
            for (int v = 0; v < kVecCount; ++v) {
                const int chunk_base = (v * kBlockThreads + tid) * 8;
                const int avail      = available - chunk_base;
                if (avail > 0) {
                    __nv_bfloat16 vals[8];
                    load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                    const unsigned int mask_bits =
                        load_mask8(mask_row, origin + chunk_base, avail);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const bool ok  = (mask_bits & (1U << j)) != 0;
                        keys[v * 8 + j] =
                            ok ? sampling_bf16_tile_sort_key<Compact>(vals[j], chunk_base + j) : 0U;
                        if constexpr (RelativeLse)
                            if (ok) mass.add(__bfloat162float(vals[j]), temperature);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) keys[v * 8 + j] = 0U;
                }
            }
            Compact::select_values(keys, cap, compact_keys, storage.compact);
            __syncthreads();
            if (tid < cap)
                result[tid] = sampling_expand_bf16_tile_sort_key<Compact>(compact_keys[tid], origin);
            else if (tid < capacity)
                result[tid] = 0;
        }
    } else {
        const auto drafts_row = drafts[b];
        const bool use_tile_overlay =
            static_cast<bool>(drafts_row) && t <= DraftCountTile<kTile>::kMaxPrefix;
        if (use_tile_overlay) storage.overlay.prepare(drafts_row, t, origin);
        const int* counts_ptr = cfg.token_counts ? cfg.token_counts + origin : nullptr;
        const bool counts_aligned =
            counts_ptr != nullptr && (reinterpret_cast<std::uintptr_t>(counts_ptr) & 15U) == 0;

        if (cap == 1) {
            unsigned long long best = 0;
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
                    const unsigned int mask_bits =
                        load_mask8(mask_row, origin + chunk_base, avail);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (mask_bits & (1U << j)) {
                            const int local = chunk_base + j;
                            const int token = origin + local;
                            int count       = cnts[j];
                            if (drafts_row) {
                                if (use_tile_overlay)
                                    count += storage.overlay.count(local);
                                else
                                    for (int d = 0; d < t; ++d) count += drafts_row[d] == token;
                            }
                            const float score =
                                sampling_penalized_logit(__bfloat162float(vals[j]), cfg, count);
                            best = max(best, static_cast<unsigned long long>(
                                                 score_id_order_key(score, token)));
                            if constexpr (RelativeLse) mass.add(score, temperature);
                        }
                    }
                }
            }
            if (use_tile_overlay) __syncthreads();
            best = block_reduce_max_key(best, storage.greedy_warp_wide);
            if (tid == 0) result[0] = best;
            else if (tid < capacity)
                result[tid] = 0;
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
                    const unsigned int mask_bits =
                        load_mask8(mask_row, origin + chunk_base, avail);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (mask_bits & (1U << j)) {
                            const int local = chunk_base + j;
                            const int token = origin + local;
                            int count       = cnts[j];
                            if (drafts_row) {
                                if (use_tile_overlay)
                                    count += storage.overlay.count(local);
                                else
                                    for (int d = 0; d < t; ++d) count += drafts_row[d] == token;
                            }
                            const float score =
                                sampling_penalized_logit(__bfloat162float(vals[j]), cfg, count);
                            keys[v * 8 + j] = score_id_order_key(score, token);
                            if constexpr (RelativeLse) mass.add(score, temperature);
                        } else {
                            keys[v * 8 + j] = 0ULL;
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) keys[v * 8 + j] = 0ULL;
                }
            }
            if (use_tile_overlay) __syncthreads();
            Selector::select_values(keys, cap, result, storage.wide);
            if (tid >= cap && tid < capacity) result[tid] = 0;
        }
    }

    if constexpr (RelativeLse) {
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) write_mass(mass.sum, result + capacity, partials == 1);
    }
}

template <bool RelativeLse>
__global__ void merge_greedy(const unsigned long long* input, unsigned long long* output,
                             int partials, const SamplingConfig* configs, const int* valid,
                             int tokens, std::int64_t column_offset) {
    constexpr int width = 1 + RelativeLse;
    const auto* records = input + std::int64_t(blockIdx.x) * partials * width;
    auto* result        = output + std::int64_t(blockIdx.x) * width;
    float temperature   = 1.0f;
    if (valid || (RelativeLse && configs)) {
        const auto column = column_offset + blockIdx.x;
        const int b = column / tokens, t = column % tokens;
        if (valid && t >= valid[b]) {
            if (threadIdx.x < width) result[threadIdx.x] = 0;
            return;
        }
        if constexpr (RelativeLse) {
            if (configs && configs[b].temperature > 0.0f) temperature = configs[b].temperature;
        }
    }
    unsigned long long key = 0;
    SoftmaxMass mass;
    for (int i = threadIdx.x; i < partials; i += blockDim.x) {
        const auto* record = records + std::int64_t(i) * width;
        key                = max(key, record[0]);
        if constexpr (RelativeLse) mass.merge(read_mass(record, 1), temperature);
    }
    __shared__ unsigned long long warp_keys[4];
    key = block_reduce_max_key(key, warp_keys);
    if (threadIdx.x == 0) result[0] = key;
    if constexpr (RelativeLse) {
        mass = block_softmax_mass<128>(mass, temperature);
        if (threadIdx.x == 0) write_mass(mass.sum, result + 1, true);
    }
}

template <int MergeItems, bool RelativeLse>
__launch_bounds__(kBlockThreads, 3) __global__
    void merge_topk(const unsigned long long* input, unsigned long long* output, int lists,
                    int groups, const SamplingConfig* configs, int tokens,
                    std::int64_t column_offset, const int* valid) {
    constexpr int kFanIn = (kBlockThreads * MergeItems) / kSamplerCandidateCap;
    constexpr int width  = kSamplerCandidateCap + RelativeLse;
    const int tid        = threadIdx.x;
    const auto column    = column_offset + blockIdx.y;
    const int b          = column / tokens;
    auto* result         = output + (std::int64_t(blockIdx.y) * groups + blockIdx.x) * width;
    if (valid && column % tokens >= valid[b]) {
        if (tid < width) result[tid] = 0;
        return;
    }

    const int begin         = blockIdx.x * kFanIn;
    const auto cfg          = configs[b];
    const int cap           = cfg.temperature > 0.0f ? sampling_candidate_cap(cfg, kSamplerCandidateCap) : 1;
    const float temperature = cfg.temperature > 0.0f ? cfg.temperature : 1.0f;
    const auto* records     = input + (std::int64_t(blockIdx.y) * lists + begin) * width;
    const int count         = min(lists - begin, kFanIn);

    using Selector = ThresholdSelection<kBlockThreads, MergeItems>;
    __shared__ union {
        typename Selector::Storage wide;
        unsigned long long warp_keys[kBlockThreads / 32];
    } storage;

    if (cap == 1) {
        unsigned long long best = 0;
        SoftmaxMass mass;
        for (int i = tid; i < count; i += kBlockThreads) {
            const auto* record = records + std::int64_t(i) * width;
            best               = max(best, record[0]);
            if constexpr (RelativeLse) mass.merge(read_mass(record, kSamplerCandidateCap), temperature);
        }
        best = block_reduce_max_key(best, storage.warp_keys);
        if (tid == 0) result[0] = best;
        else if (tid < kSamplerCandidateCap)
            result[tid] = 0;
        if constexpr (RelativeLse) {
            mass = block_softmax_mass<kBlockThreads>(mass, temperature);
            if (tid == 0) write_mass(mass.sum, result + kSamplerCandidateCap, groups == 1);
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
            keys[item]     = records[std::int64_t(list) * width + rank];
        } else {
            keys[item] = 0ULL;
        }
    }
    Selector::select_values(keys, cap, result, storage.wide);
    if (tid >= cap && tid < kSamplerCandidateCap) result[tid] = 0;

    if constexpr (RelativeLse) {
        SoftmaxMass mass;
        for (int i = tid; i < count; i += kBlockThreads)
            mass.merge(read_mass(records + std::int64_t(i) * width, kSamplerCandidateCap),
                       temperature);
        mass = block_softmax_mass<kBlockThreads>(mass, temperature);
        if (tid == 0) write_mass(mass.sum, result + kSamplerCandidateCap, groups == 1);
    }
}

std::size_t capacity(int physical_rows, std::int64_t max_columns, int candidates,
                     bool relative_lse) {
    return std::max(plan(physical_rows, max_columns, candidates, relative_lse).bytes(),
                    plan(physical_rows, std::min<std::int64_t>(max_columns, kWideTileColumns - 1),
                         candidates, relative_lse)
                        .bytes());
}

template <bool RelativeLse>
void select_candidates(const Tensor& logits, int token_begin, int token_domain,
                       const SamplingConfig* configs, const Tensor& valid_columns,
                       const Tensor& drafts, Tensor& out, MemoryArena& workspace,
                       CudaExecutionView execution) {
    const int rows = logits.ne[0], tokens = logits.ne[1], batch = logits.ne[2];
    if (tokens <= 0 || batch < 1 || token_begin < 0 || token_domain <= 0)
        throw std::invalid_argument("vocabulary_candidates: invalid vocabulary or T/B");
    if (out.ne[0] != 1 + RelativeLse && out.ne[0] != kSamplerCandidateCap + RelativeLse)
        throw std::invalid_argument("vocabulary_candidates: invalid record width");
    const int cap = out.ne[0] - RelativeLse;
    if (!configs && cap != 1)
        throw std::invalid_argument("vocabulary_candidates: raw greedy requires K=1");
    if (!configs && drafts.data)
        throw std::invalid_argument("vocabulary_candidates: raw greedy forbids drafts");
    if (configs && !operand::aligned(configs, alignof(SamplingConfig)))
        throw std::invalid_argument("vocabulary_candidates: invalid configs");

    const auto columns  = std::int64_t(tokens) * batch;
    const auto selected = plan(rows, columns, cap, RelativeLse);
    operand::tensor(logits, DType::BF16, {rows, tokens, batch}, 2, kOp, "logits",
                    execution.device());
    operand::tensor(out, DType::I64, {out.ne[0], tokens, batch}, 8, kOp, "out",
                    execution.device());
    if (valid_columns.data)
        operand::tensor(valid_columns, DType::I32, {batch}, 4, kOp, "valid columns",
                        execution.device());
    if (drafts.data)
        operand::strided_tensor(drafts, DType::I32, {drafts.ne[0], batch}, 4, kOp, "drafts",
                                execution.device());

    const auto destination = operand::range(out, kOp);
    for (const auto* input : {&logits, &valid_columns, &drafts})
        if (input->data) operand::disjoint(destination, operand::strided_range(*input, kOp), kOp);
    operand::Range config_range{};
    if (configs) {
        config_range = operand::range(configs, sizeof(SamplingConfig) * batch, kOp);
        operand::disjoint(destination, config_range, kOp);
    }

    operand::device(workspace.device(), execution.device(), kOp, "workspace");
    auto scope                = workspace.scope();
    auto* output              = static_cast<unsigned long long*>(out.data);
    unsigned long long *first = output, *second = nullptr;
    if (selected.bytes()) {
        const auto scratch = workspace.alloc_bytes(selected.bytes());
        const auto range   = operand::range(scratch.data, scratch.bytes, kOp);
        operand::disjoint(range, destination, kOp);
        if (configs) operand::disjoint(range, config_range, kOp);
        for (const auto* input : {&logits, &valid_columns, &drafts})
            if (input->data) operand::disjoint(range, operand::strided_range(*input, kOp), kOp);
        first  = static_cast<unsigned long long*>(scratch.data);
        second = reinterpret_cast<unsigned long long*>(static_cast<char*>(scratch.data) +
                                                       selected.first_bytes);
    }

    const auto* valid_ptr = static_cast<const int*>(valid_columns.data);
    const auto draft_rows = token_rows(drafts);
    const auto stream     = execution.stream();
    for (std::int64_t offset = 0; offset < columns; offset += kColumnSlab) {
        const int width = int(std::min(columns - offset, std::int64_t(kColumnSlab)));
        auto* result    = output + offset * out.ne[0];
        auto* partial   = selected.partials == 1 ? result : first;
        const dim3 grid(selected.partials, width);
        if (selected.tile == kWideTile) {
            threshold_partial<16, RelativeLse, 3><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits.data), rows, token_begin, token_domain,
                configs, valid_ptr, draft_rows, tokens, offset, partial, selected.partials, cap);
        } else {
            threshold_partial<8, RelativeLse, 4><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits.data), rows, token_begin, token_domain,
                configs, valid_ptr, draft_rows, tokens, offset, partial, selected.partials, cap);
        }
        if (cap == 1) {
            if (selected.partials > 1)
                merge_greedy<RelativeLse><<<width, 128, 0, stream>>>(
                    partial, result, selected.partials, configs, valid_ptr, tokens, offset);
        } else {
            auto* next = second;
            for (int lists = selected.partials; lists > 1;) {
                if (lists <= kMergeFanInSmall) {
                    merge_topk<8, RelativeLse><<<dim3(1, width), kBlockThreads, 0, stream>>>(
                        partial, result, lists, 1, configs, tokens, offset, valid_ptr);
                    break;
                }
                const int groups  = div_up(lists, kMergeFanInLarge);
                auto* destination = groups == 1 ? result : next;
                merge_topk<16, RelativeLse><<<dim3(groups, width), kBlockThreads, 0, stream>>>(
                    partial, destination, lists, groups, configs, tokens, offset, valid_ptr);
                std::swap(partial, next);
                lists = groups;
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t vocabulary_candidates_workspace_capacity_bytes(std::int32_t physical_rows,
                                                           std::int64_t max_columns,
                                                           std::int32_t candidates,
                                                           CandidateFormat format) {
    return capacity(physical_rows, max_columns, candidates,
                    format == CandidateFormat::KeysWithLse);
}

void vocabulary_candidates(const Tensor& logits, std::int32_t token_begin,
                           std::int32_t token_domain, const SamplingConfig* configs,
                           const Tensor& valid_columns, const Tensor& drafts,
                           CandidateFormat format, Tensor& out, MemoryArena& workspace,
                           CudaExecutionView execution) {
    if (format == CandidateFormat::KeysWithLse)
        select_candidates<true>(logits, token_begin, token_domain, configs, valid_columns, drafts,
                                out, workspace, execution);
    else
        select_candidates<false>(logits, token_begin, token_domain, configs, valid_columns, drafts,
                                 out, workspace, execution);
}

} // namespace ninfer::ops
