#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/candidates/candidates_pool.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace ninfer::ops::sm12x::candidates {

struct CandidateStageParams {
    const __nv_bfloat16* bias             = nullptr;
    const std::int32_t* row_to_global_ids = nullptr;
    std::int32_t rows                     = 0;
    std::int32_t token_begin              = 0;
    std::int32_t token_domain             = 0;
    std::int32_t groups                   = 0;
    std::int32_t eff_k                    = 1;
    std::uint8_t kind                     = 0; // CandidateKind
};

template <int Capacity>
struct CandidatesEpilogueStorage {
    alignas(16) float scores[kFusedCandidatesBlockRows][Capacity];
};

__device__ __forceinline__ std::uint64_t warp_reduce_max_u64(std::uint64_t val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const std::uint64_t other = __shfl_xor_sync(0xffffffffU, val, offset);
        if (other > val) { val = other; }
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffU, val, offset);
    }
    return val;
}

// Pure-register Batcher bitonic sort on 32 uint64_t keys (1 per lane), zero SMEM.
template <bool Ascending>
__device__ __forceinline__ std::uint64_t warp_bitonic_sort_32(std::uint64_t v, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = (k == 32) ? Ascending : (((lane & k) == 0) == Ascending);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffU, v, j);
            const bool is_lo          = (lane & j) == 0;
            const bool want_min       = (is_lo == dir);
            v = want_min ? (v < other ? v : other) : (v > other ? v : other);
        }
    }
    return v;
}

// Descending bitonic merge pass on a 32-element bitonic sequence (5 shuffles).
__device__ __forceinline__ std::uint64_t warp_bitonic_merge_desc_32(std::uint64_t v, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const std::uint64_t other = __shfl_xor_sync(0xffffffffU, v, j);
        const bool is_lo          = (lane & j) == 0;
        v = is_lo ? (v > other ? v : other) : (v < other ? v : other);
    }
    return v;
}

// Merge an unsorted 32-element batch into a descending top-32 sequence (pure registers).
__device__ __forceinline__ std::uint64_t
warp_bitonic_merge_unsorted_32(std::uint64_t best_desc, std::uint64_t cand_any, int lane) {
    const std::uint64_t cand_asc = warp_bitonic_sort_32<true>(cand_any, lane);
    const std::uint64_t top_bit  = (best_desc > cand_asc) ? best_desc : cand_asc;
    return warp_bitonic_merge_desc_32(top_bit, lane);
}

// Merge a descending sorted 32-element batch into a descending top-32 sequence (6 shuffles total).
__device__ __forceinline__ std::uint64_t
warp_bitonic_merge_sorted_desc_32(std::uint64_t best_desc, std::uint64_t cand_desc, int lane) {
    const std::uint64_t cand_asc = __shfl_sync(0xffffffffU, cand_desc, 31 - lane);
    const std::uint64_t top_bit  = (best_desc > cand_asc) ? best_desc : cand_asc;
    return warp_bitonic_merge_desc_32(top_bit, lane);
}

__device__ __forceinline__ void cswap_desc(std::uint64_t& a, std::uint64_t& b) {
    const std::uint64_t hi = (a > b) ? a : b;
    const std::uint64_t lo = (a > b) ? b : a;
    a = hi;
    b = lo;
}

// Unified CTA-end epilogue for 128-row x Capacity score tiles.
// Each warp independently reduces/sorts 128 scores for one token column using pure-register
// bitonic networks (zero SMEM sort storage). When groups == 1, writes final out_keys directly.
template <int Capacity>
__device__ __forceinline__ void finish_candidates_tile(
    const CandidatesEpilogueStorage<Capacity>& epi, const CandidateStageParams& cp,
    std::int64_t* __restrict__ out_or_partials, int cta_row0, int group, int token_base,
    int col_count, int warp, int lane) {
    const bool direct = (cp.groups == 1);
    for (int col = warp; col < col_count; col += 8) {
        const int global_tok = token_base + col;
        std::uint64_t keys[4];
        float vals[4];
        bool valid_row[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local_row = lane * 4 + i;
            const int row       = cta_row0 + local_row;
            bool ok             = (row < cp.rows);
            std::int32_t gid    = INT_MAX;
            if (ok) {
                gid = cp.row_to_global_ids ? __ldg(cp.row_to_global_ids + row)
                                           : (cp.token_begin + row);
                if ((!cp.row_to_global_ids && gid >= cp.token_domain) || gid == INT_MAX) {
                    ok = false;
                }
            }
            valid_row[i] = ok;
            if (ok) {
                float s = epi.scores[local_row][col];
                if (cp.bias) { s += __bfloat162float(__ldg(cp.bias + row)); }
                vals[i] = s;
                keys[i] = common::score_id_order_key(s, gid);
            } else {
                vals[i] = -CUDART_INF_F;
                keys[i] = 0ULL;
            }
        }

        if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1)) {
            std::uint64_t best = keys[0];
            if (keys[1] > best) { best = keys[1]; }
            if (keys[2] > best) { best = keys[2]; }
            if (keys[3] > best) { best = keys[3]; }
            best = warp_reduce_max_u64(best);
            if (lane == 0) {
                const std::int64_t dst =
                    direct ? static_cast<std::int64_t>(global_tok)
                           : (static_cast<std::int64_t>(global_tok) * cp.groups + group);
                out_or_partials[dst] = static_cast<std::int64_t>(best);
            }
        } else if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1WithLse)) {
            std::uint64_t best = keys[0];
            if (keys[1] > best) { best = keys[1]; }
            if (keys[2] > best) { best = keys[2]; }
            if (keys[3] > best) { best = keys[3]; }
            best = warp_reduce_max_u64(best);
            const double max_score =
                (best == 0ULL) ? -CUDART_INF
                               : static_cast<double>(common::score_from_order_key(best));
            double sum = 0.0;
            if (!isinf(max_score)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (valid_row[i]) {
                        const double dv = static_cast<double>(vals[i]);
                        if (!isnan(dv)) { sum += exp(dv - max_score); }
                    }
                }
            }
            sum = warp_reduce_sum_f64(sum);
            if (lane == 0) {
                if (direct) {
                    out_or_partials[static_cast<std::int64_t>(global_tok) * 2] =
                        static_cast<std::int64_t>(best);
                    const double lse = isinf(max_score) ? max_score : (max_score + log(sum));
                    out_or_partials[static_cast<std::int64_t>(global_tok) * 2 + 1] =
                        __double_as_longlong(lse);
                } else {
                    const std::int64_t dst =
                        (static_cast<std::int64_t>(global_tok) * cp.groups + group) * 2;
                    out_or_partials[dst]     = static_cast<std::int64_t>(best);
                    out_or_partials[dst + 1] = __double_as_longlong(sum);
                }
            }
        } else {
            // Pure-register 128 -> Top-K (1 <= eff_k <= 32) bitonic reduction with early pruning.
            cswap_desc(keys[0], keys[1]);
            cswap_desc(keys[2], keys[3]);
            cswap_desc(keys[0], keys[2]);
            cswap_desc(keys[1], keys[3]);
            cswap_desc(keys[1], keys[2]);

            std::uint64_t top32 = warp_bitonic_sort_32<false>(keys[0], lane);
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                const std::uint64_t tau = __shfl_sync(0xffffffffU, top32, cp.eff_k - 1);
                if (__any_sync(0xffffffffU, keys[i] > tau)) {
                    top32 = warp_bitonic_merge_unsorted_32(top32, keys[i], lane);
                }
            }
            if (lane < cp.eff_k) {
                const std::int64_t base =
                    direct ? (static_cast<std::int64_t>(global_tok) * cp.eff_k)
                           : ((static_cast<std::int64_t>(global_tok) * cp.groups + group) *
                              cp.eff_k);
                out_or_partials[base + lane] = static_cast<std::int64_t>(top32);
            }
        }
    }
    pdl::trigger_dependents();
}

inline CandidateStageParams make_candidate_stage_params(std::int32_t rows,
                                                        const __nv_bfloat16* bias,
                                                        const CandidateSpec& spec) {
    const std::int32_t domain =
        spec.token_domain == 0 ? (spec.token_begin + rows) : spec.token_domain;
    const auto* id_map =
        spec.row_to_global_ids ? static_cast<const std::int32_t*>(spec.row_to_global_ids->data)
                               : nullptr;
    return CandidateStageParams{
        .bias              = bias,
        .row_to_global_ids = id_map,
        .rows              = rows,
        .token_begin       = spec.token_begin,
        .token_domain      = domain,
        .groups            = common::div_up(rows, kFusedCandidatesBlockRows),
        .eff_k             = (spec.kind == CandidateKind::TopK) ? spec.k : 1,
        .kind              = static_cast<std::uint8_t>(spec.kind),
    };
}

void launch_candidates_stage2(const CandidateStageParams& cp,
                              const std::int64_t* partials, std::int64_t* out_keys,
                              std::int32_t tokens, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::candidates
