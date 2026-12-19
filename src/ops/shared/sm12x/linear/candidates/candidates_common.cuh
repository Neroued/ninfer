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

struct CandidateTile {
    int group;
    int tok_tile;
};

__device__ __forceinline__ CandidateTile candidate_tile(int groups, int tiles, int width) {
    const int id = blockIdx.x;
    if (tiles <= width) {
        const int group = tiles == 1 ? id : id / tiles;
        return {group, id - group * tiles};
    }
    // A short final band has a smaller panel stride. The partials layout
    // stays indexed by the original token and row group.
    const int base = (id / (groups * width)) * width;
    const int length = min(width, tiles - base);
    const int rem = id - base * groups;
    const int group = rem / length;
    return {group, base + (rem - group * length)};
}

struct CandidateStageParams {
    const __nv_bfloat16* bias             = nullptr;
    const std::int32_t* row_to_global_ids = nullptr;
    std::int32_t rows                     = 0;
    std::int32_t token_begin              = 0;
    std::int32_t token_domain             = 0;
    std::int32_t groups                   = 0;
    std::int32_t eff_k                    = 1;
    std::uint8_t kind                     = 0; // CandidateKind

    __device__ int id(int row) const {
        if (row_to_global_ids) { return __ldg(row_to_global_ids + row); }
        const int gid = token_begin + row;
        return gid < token_domain ? gid : INT_MAX;
    }

    __device__ float add_bias(int row, float value) const {
        return bias ? value + __bfloat162float(__ldg(bias + row)) : value;
    }
};

template <int Capacity, int BlockRows = kFusedCandidatesBlockRows>
struct CandidatesEpilogueStorage {
    // +1 float padding avoids 32-way SMEM bank conflicts when lanes read across rows for a token.
    alignas(16) float scores[BlockRows][Capacity + 1];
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

// A warp owns one token. Each lane contributes up to four rows. Short
// panels pad unused lanes with the sentinel key before the warp reduction.
template <int Rows, int Warps, class Score>
__device__ __forceinline__ void select_candidates(
    Score score, const CandidateStageParams& cp,
    std::int64_t* __restrict__ out_or_partials, int cta_row0, int group, int token_base,
    int col_count, int warp, int lane) {
    const bool direct = (cp.groups == 1);
    for (int col = warp; col < col_count; col += Warps) {
        const int global_tok = token_base + col;
        constexpr int count = (Rows + 31) / 32;
        std::uint64_t keys[count];
        float vals[count];
        bool valid_row[count];
#pragma unroll
        for (int i = 0; i < count; ++i) {
            const int local_row = lane * count + i;
            const int row       = cta_row0 + local_row;
            const auto gid = local_row < Rows && row < cp.rows ? cp.id(row) : INT_MAX;
            valid_row[i] = gid != INT_MAX;
            if (valid_row[i]) {
                const float s = cp.add_bias(row, score(local_row, col));
                vals[i] = s;
                keys[i] = common::score_id_order_key(s, gid);
            } else {
                vals[i] = -CUDART_INF_F;
                keys[i] = 0ULL;
            }
        }

        if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1)) {
            std::uint64_t best = keys[0];
#pragma unroll
            for (int i = 1; i < count; ++i) { if (keys[i] > best) { best = keys[i]; } }
            best = warp_reduce_max_u64(best);
            if (lane == 0) {
                const std::int64_t dst =
                    direct ? static_cast<std::int64_t>(global_tok)
                           : (static_cast<std::int64_t>(global_tok) * cp.groups + group);
                out_or_partials[dst] = static_cast<std::int64_t>(best);
            }
        } else if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1WithLse)) {
            std::uint64_t best = keys[0];
#pragma unroll
            for (int i = 1; i < count; ++i) { if (keys[i] > best) { best = keys[i]; } }
            best = warp_reduce_max_u64(best);
            const double max_score =
                (best == 0ULL) ? -CUDART_INF
                               : static_cast<double>(common::score_from_order_key(best));
            double sum = 0.0;
            if (!isinf(max_score)) {
#pragma unroll
                for (int i = 0; i < count; ++i) {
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
            if constexpr (Rows == 16) {
                // No selection needed if the merge will see the entire panel.
                if (!direct && cp.eff_k == Rows) {
                    const auto dst = (static_cast<std::int64_t>(global_tok) * cp.groups + group) * Rows;
                    if (lane < Rows) { out_or_partials[dst + lane] = static_cast<std::int64_t>(keys[0]); }
                    continue;
                }
            }
            if constexpr (count >= 2) { cswap_desc(keys[0], keys[1]); }
            if constexpr (count == 4) {
                cswap_desc(keys[2], keys[3]);
                cswap_desc(keys[0], keys[2]);
                cswap_desc(keys[1], keys[3]);
                cswap_desc(keys[1], keys[2]);
            }

            std::uint64_t top32 = warp_bitonic_sort_32<false>(keys[0], lane);
#pragma unroll
            for (int i = 1; i < count; ++i) {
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

template <int Capacity, int BlockRows = kFusedCandidatesBlockRows, int Warps = BlockRows / 16>
__device__ __forceinline__ void finish_candidates_tile(
    const CandidatesEpilogueStorage<Capacity, BlockRows>& epi, const CandidateStageParams& cp,
    std::int64_t* out, int row0, int group, int token0, int cols, int warp, int lane) {
    select_candidates<BlockRows, Warps>(
        [&](int r, int t) { return epi.scores[r][t]; }, cp, out, row0, group, token0, cols, warp, lane);
}

inline CandidateStageParams make_candidate_stage_params(std::int32_t rows,
                                                        const __nv_bfloat16* bias,
                                                        const CandidateSpec& spec,
                                                        int panel_rows = kFusedCandidatesBlockRows) {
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
        .groups            = common::div_up(rows, panel_rows),
        .eff_k             = (spec.kind == CandidateKind::TopK) ? spec.k : 1,
        .kind              = static_cast<std::uint8_t>(spec.kind),
    };
}

void launch_candidates_stage2(const CandidateStageParams& cp,
                              std::int64_t* partials, std::int64_t* out_keys,
                              std::int32_t tokens, cudaStream_t stream);

template <class KernelFn>
[[nodiscard]] inline CandidatesOccInfo probe_candidates_kernel_attrs(CandidatesKernelId id,
                                                                     const char* name,
                                                                     KernelFn kernel, int threads,
                                                                     int dynamic_smem) {
    if (dynamic_smem > 48 * 1024) {
        (void)cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   dynamic_smem);
    }
    cudaFuncAttributes attr{};
    const bool attr_ok = (cudaFuncGetAttributes(&attr, kernel) == cudaSuccess);
    int blocks = 0;
    const bool occ_ok =
        (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
             &blocks, kernel, threads, static_cast<std::size_t>(dynamic_smem)) == cudaSuccess);
    if (!attr_ok || !occ_ok) { (void)cudaGetLastError(); }
    return CandidatesOccInfo{
        .id              = id,
        .name            = name,
        .max_blocks_sm   = occ_ok ? std::max(0, blocks) : 0,
        .warps_per_cta   = std::max(1, threads / 32),
        .num_regs        = attr_ok ? static_cast<std::int32_t>(attr.numRegs) : 0,
        .static_smem     = attr_ok ? static_cast<std::int32_t>(attr.sharedSizeBytes) : 0,
        .dynamic_smem    = std::max(0, dynamic_smem),
        .local_mem_bytes = attr_ok ? static_cast<std::int32_t>(attr.localSizeBytes) : 0,
        .probed          = attr_ok && occ_ok && blocks > 0,
    };
}

void probe_fp8_bf16_mxfp8_candidates_occ(int dev, std::vector<CandidatesOccInfo>& out);
void probe_q4_and_stage2_candidates_occ(int dev, std::vector<CandidatesOccInfo>& out);

} // namespace ninfer::ops::sm12x::candidates
