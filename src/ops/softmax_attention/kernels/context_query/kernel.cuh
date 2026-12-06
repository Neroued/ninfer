#pragma once

#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail {

inline constexpr int kContextQueryHeadDim  = 128;
inline constexpr int kContextQueryQHeads   = 32;
inline constexpr int kContextQueryKVHeads  = 8;
inline constexpr int kContextQueryGroup    = 4;
inline constexpr int kContextQueryMaxSplit = 64;

template <int QHeads = kContextQueryQHeads>
__device__ __forceinline__ std::int64_t context_query_q_index(int q_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(q_head) + static_cast<std::int64_t>(QHeads) * token);
}

template <int KVHeads = kContextQueryKVHeads>
__device__ __forceinline__ std::int64_t context_query_query_kv_index(int kv_head, int d,
                                                                     int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(kv_head) + static_cast<std::int64_t>(KVHeads) * token);
}

template <int Tokens, int QHeads = kContextQueryQHeads>
__device__ __forceinline__ std::int64_t context_query_partial_index(int q_head, int d, int token,
                                                                    int split) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(QHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split));
}

template <int Tokens, int QHeads = kContextQueryQHeads>
__device__ __forceinline__ std::int64_t context_query_stat_index(int q_head, int token, int split) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(QHeads) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split);
}

template <int Group>
__device__ __forceinline__ void context_query_row_to_qt(int row, int kv_head, int& q_head,
                                                        int& token) {
    token             = row / Group;
    const int q_local = row - token * Group;
    q_head            = kv_head * Group + q_local;
}

template <typename ContextPolicy, int KeyBlock, int Threads, int KVHeads>
__device__ __forceinline__ void
context_query_stage_tile(__nv_bfloat16* dst, const __nv_bfloat16* context,
                         const __nv_bfloat16* query, int key0, int valid_keys, bool query_tile,
                         int kv_head, std::int64_t record_offset, ContextPolicy& policy, int tid) {
    constexpr int VecsPerRow        = kContextQueryHeadDim / 8;
    const std::int64_t context_tile = policy.context_tile(kv_head, key0, record_offset);
    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
        const int row      = chunk / VecsPerRow;
        const int d        = (chunk - row * VecsPerRow) * 8;
        const bool live    = row < valid_keys;
        const int safe_row = live ? row : 0;
        const std::int64_t src_index =
            query_tile ? context_query_query_kv_index<KVHeads>(kv_head, d, safe_row)
                       : policy.context_index(context_tile, d, live ? key0 + row : 0, safe_row);
        const __nv_bfloat16* src = query_tile ? query + src_index : context + src_index;
        __nv_bfloat16* smem = &dst[row * kContextQueryHeadDim + common::swizzle_xor_64(row, d)];
        common::cp_async_zfill<16, Cache::cg>(smem, src, live ? 16 : 0);
    }
}

template <typename ContextPolicy, int KeyBlock, int Threads, int KVHeads>
__device__ __forceinline__ void
context_query_stage_v_tile(__half* dst, const __half* context, const __nv_bfloat16* query, int key0,
                           int valid_keys, bool query_tile, int kv_head, std::int64_t record_offset,
                           ContextPolicy& policy, int tid) {
    constexpr int VecsPerRow = kContextQueryHeadDim / 8;
    if (query_tile) {
        for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
            const int row   = chunk / VecsPerRow;
            const int d     = (chunk - row * VecsPerRow) * 8;
            const bool live = row < valid_keys;
            const std::int64_t src_index =
                context_query_query_kv_index<KVHeads>(kv_head, d, live ? row : 0);
            const int4 values =
                live ? common::bf16x8_bits_to_f16x8_bits(common::load_vec<int4>(query + src_index))
                     : make_int4(0, 0, 0, 0);
            common::store_vec(&dst[row * kContextQueryHeadDim + common::swizzle_xor_64(row, d)],
                              values);
        }
        return;
    }

    const std::int64_t context_tile = policy.context_tile(kv_head, key0, record_offset);
    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
        const int row      = chunk / VecsPerRow;
        const int d        = (chunk - row * VecsPerRow) * 8;
        const bool live    = row < valid_keys;
        const int safe_row = live ? row : 0;
        const std::int64_t src_index =
            policy.context_index(context_tile, d, live ? key0 + row : 0, safe_row);
        __half* smem = &dst[row * kContextQueryHeadDim + common::swizzle_xor_64(row, d)];
        common::cp_async_zfill<16, Cache::cg>(smem, context + src_index, live ? 16 : 0);
    }
}

template <typename ContextPolicy, int Tokens, int WarpsPerCta, int KeyBlock, bool DirectOutput,
          typename Partial, int KVHeads = kContextQueryKVHeads, int Group = kContextQueryGroup,
          bool Causal = false>
__device__ __forceinline__ void context_query_split_partial_body(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
    const __nv_bfloat16* __restrict__ query_v, int valid,
    const __nv_bfloat16* __restrict__ context_k, const __half* __restrict__ context_v,
    ContextPolicy policy, int length, int max_context, int split_capacity, float scale,
    Partial* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out) {
    static_assert(std::is_same_v<Partial, float> || std::is_same_v<Partial, __nv_bfloat16>);
    static_assert(Tokens >= 1 && Tokens <= 16);
    static_assert(Causal || WarpsPerCta == (Tokens + 3) / 4);
    static_assert(KeyBlock == 32 || KeyBlock == 64 || (Causal && KeyBlock == 16));

    constexpr int QHeads        = KVHeads * Group;
    constexpr int D             = kContextQueryHeadDim;
    constexpr int Wc            = WarpsPerCta;
    constexpr int Threads       = Wc * 32;
    constexpr int Br            = Wc * 16;
    constexpr int RowCount      = Tokens * Group;
    constexpr int QKNt          = KeyBlock / 8;
    constexpr int QKKs          = D / 16;
    constexpr int PVNt          = D / 8;
    constexpr int PVKs          = KeyBlock / 16;
    constexpr int RowBytes      = D * static_cast<int>(sizeof(__half));
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(Causal || RowCount <= Br);
    static_assert(Br <= 2 * KeyBlock);
    const int kv_head   = Causal ? blockIdx.x % KVHeads : blockIdx.x;
    const int row_begin = Causal ? (blockIdx.x / KVHeads) * Br : 0;
    const int split     = static_cast<int>(blockIdx.y);
    const int batch     = static_cast<int>(blockIdx.z);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    constexpr std::int64_t QueryElements   = static_cast<std::int64_t>(D) * QHeads * Tokens;
    constexpr std::int64_t QueryKvElements = static_cast<std::int64_t>(D) * KVHeads * Tokens;
    constexpr std::int64_t PartialElements = QueryElements;
    constexpr std::int64_t StatElements    = static_cast<std::int64_t>(QHeads) * Tokens;
    q += QueryElements * batch;
    query_k += QueryKvElements * batch;
    query_v += QueryKvElements * batch;
    out += QueryElements * batch;
    if constexpr (!DirectOutput) {
        partial_acc += PartialElements * split_capacity * batch;
        partial_m += StatElements * split_capacity * batch;
        partial_l += StatElements * split_capacity * batch;
    }
    if (length < 0 || length > max_context || valid < 0 || valid > Tokens) { return; }
    if (valid == 0) {
        if constexpr (DirectOutput) {
            constexpr int VecsPerKVHead = D * Group / 8;
            constexpr int OutputVecs    = Tokens * VecsPerKVHead;
            constexpr int TokenStride   = D * QHeads;
            for (int unit = tid; unit < OutputVecs; unit += Threads) {
                const int token  = unit / VecsPerKVHead;
                const int vector = unit - token * VecsPerKVHead;
                const int offset = token * TokenStride + kv_head * (D * Group) + vector * 8;
                common::store_vec(&out[offset], make_int4(0, 0, 0, 0));
            }
        }
        // Split routes delegate physical-tail zeroing to the reduce kernel.
        return;
    }
    if constexpr (Causal) {
        static_assert(!DirectOutput);
        if (row_begin / Group >= valid) return;
    }

    const int context_count = policy.context_count(length);
    const int context_start = length - context_count;
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    if (split >= active_splits) { return; }

    if constexpr (!ContextPolicy::PageMapped) {
        if (context_count > 0) policy.bind_record(context_k, context_v);
    }

    // With at least one split per tile, each active split owns one tile. The empty history
    // uses only the query tile. Larger histories partition at most 8192 tiles across 64 splits.
    int tile_begin         = split;
    int context_tile_count = context_tiles > 0 ? 1 : 0;
    if (context_tiles > active_splits) {
        tile_begin         = context_tiles * split / active_splits;
        const int tile_end = context_tiles * (split + 1) / active_splits;
        context_tile_count = tile_end - tile_begin;
    }
    const bool owns_query = split == active_splits - 1;
    const int iterations  = context_tile_count + (owns_query ? 1 : 0);
    if constexpr (ContextPolicy::PageMapped) {
        policy.template prime<Tokens, KeyBlock>(context_tile_count, context_start, tile_begin,
                                                lane);
    }

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* k_s = shared;
    __half* v_s        = reinterpret_cast<__half*>(shared + KeyBlock * D);

    // The two K/V buffers together hold at least Br rows. Use them once as Q staging, then retain
    // all Q MMA fragments in registers for the complete split.
    for (int chunk = tid; chunk < Br * (D / 8); chunk += Threads) {
        const int row = chunk / (D / 8);
        const int d   = (chunk - row * (D / 8)) * 8;
        int q_head = 0, token = 0;
        context_query_row_to_qt<Group>(row_begin + row, kv_head, q_head, token);
        const bool live = token < valid;
        const __nv_bfloat16* src =
            q + context_query_q_index<QHeads>(live ? q_head : 0, d, live ? token : 0);
        __nv_bfloat16* dst = &shared[row * D + common::swizzle_xor_64(row, d)];
        common::cp_async_zfill<16, Cache::cg>(dst, src, live ? 16 : 0);
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const int warp_row0 = warp * 16;
    const int row0      = row_begin + warp_row0 + gid;
    const int row1      = row0 + 8;
    const int token0    = row0 / Group;
    const int token1    = row1 / Group;
    const int q_position0 =
        Causal ? length + token0 : policy.query_position(row0 < RowCount ? token0 : 0);
    const int q_position1 =
        Causal ? length + token1 : policy.query_position(row1 < RowCount ? token1 : 0);
    unsigned af_q[QKKs][4];
#pragma unroll
    for (int ks = 0; ks < QKKs; ++ks) {
        const int row = warp_row0 + a_rowoff;
        const int col = ks * 16 + a_coloff;
        common::ldmatrix_x4(af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3],
                            common::smem_addr(&shared[row * D + common::swizzle_xor_64(row, col)]));
    }
    __syncthreads();

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int item = 0; item < 4; ++item) { acc[n][item] = 0.0f; }
    }
    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const unsigned v_sbase     = common::smem_addr(v_s);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    auto tile_metadata = [&](int iteration, bool& is_query, int& key0, int& valid_keys) {
        is_query = iteration >= context_tile_count;
        if (is_query) {
            key0       = 0;
            valid_keys = valid;
        } else {
            key0       = context_start + (tile_begin + iteration) * KeyBlock;
            valid_keys = min(KeyBlock, length - key0);
        }
    };
    bool current_is_query = false;
    int current_key0      = 0;
    int current_valid     = 0;
    tile_metadata(0, current_is_query, current_key0, current_valid);
    std::int64_t current_record_offset = 0;
    if constexpr (ContextPolicy::PageMapped) {
        current_record_offset =
            current_is_query ? 0 : policy.template page<Tokens>(current_key0, lane, FullMask);
    }
    context_query_stage_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
        k_s, context_k, query_k, current_key0, current_valid, current_is_query, kv_head,
        current_record_offset, policy, tid);
    common::cp_commit();

    for (int iteration = 0; iteration < iterations; ++iteration) {
        common::cp_wait<0>();
        __syncthreads();

        if (Causal && current_is_query) {
            // Temporary V is BF16. Keep its exponent range through the value product.
            context_query_stage_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
                reinterpret_cast<__nv_bfloat16*>(v_s), query_v, query_v, 0, current_valid, true,
                kv_head, 0, policy, tid);
        } else {
            context_query_stage_v_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
                v_s, context_v, query_v, current_key0, current_valid, current_is_query, kv_head,
                current_record_offset, policy, tid);
        }
        common::cp_commit();

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < QKKs; ++ks) {
                unsigned bf[2];
                const int brow = nt * 8 + b_rin;
                const int bcol = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    bf[0], bf[1],
                    common::smem_addr(&k_s[brow * D + common::swizzle_xor_64(brow, bcol)]));
                common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                 af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[0], bf[1]);
            }
        }

        common::cp_wait<0>();
        __syncthreads();

        bool next_is_query              = false;
        int next_key0                   = 0;
        int next_valid                  = 0;
        std::int64_t next_record_offset = 0;
        if (iteration + 1 < iterations) {
            tile_metadata(iteration + 1, next_is_query, next_key0, next_valid);
            if constexpr (ContextPolicy::PageMapped) {
                next_record_offset =
                    next_is_query ? 0
                                  : (!current_is_query && (next_key0 >> 6) == (current_key0 >> 6)
                                         ? current_record_offset
                                         : policy.template page<Tokens>(next_key0, lane, FullMask));
            }
            context_query_stage_tile<ContextPolicy, KeyBlock, Threads, KVHeads>(
                k_s, context_k, query_k, next_key0, next_valid, next_is_query, kv_head,
                next_record_offset, policy, tid);
            common::cp_commit();
        }

        float block_m0 = -CUDART_INF_F;
        float block_m1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col0     = nt * 8 + 2 * lid;
            const int col1     = col0 + 1;
            const auto visible = [&](int token, int query_position, int column) {
                return token < valid && column < current_valid &&
                       (current_is_query
                            ? (!Causal || column <= token)
                            : policy.allow_context(query_position, current_key0 + column));
            };
            const bool allow00 = visible(token0, q_position0, col0);
            const bool allow01 = visible(token0, q_position0, col1);
            const bool allow10 = visible(token1, q_position1, col0);
            const bool allow11 = visible(token1, q_position1, col1);
            score[nt][0]       = allow00 ? score[nt][0] * scale : -CUDART_INF_F;
            score[nt][1]       = allow01 ? score[nt][1] * scale : -CUDART_INF_F;
            score[nt][2]       = allow10 ? score[nt][2] * scale : -CUDART_INF_F;
            score[nt][3]       = allow11 ? score[nt][3] * scale : -CUDART_INF_F;
            block_m0           = fmaxf(block_m0, fmaxf(score[nt][0], score[nt][1]));
            block_m1           = fmaxf(block_m1, fmaxf(score[nt][2], score[nt][3]));
        }
        block_m0 = common::warp_max<4>(block_m0, FullMask);
        block_m1 = common::warp_max<4>(block_m1, FullMask);

        const float next_m0 = fmaxf(m0, block_m0);
        const float next_m1 = fmaxf(m1, block_m1);
        const float alpha0 =
            m0 == -CUDART_INF_F ? 0.0f : common::exp2_approx((m0 - next_m0) * Log2E);
        const float alpha1 =
            m1 == -CUDART_INF_F ? 0.0f : common::exp2_approx((m1 - next_m1) * Log2E);

        const auto pack_probability = [&](float lo, float hi) {
            return Causal && current_is_query ? common::pack_bf16x2(lo, hi)
                                              : common::pack_f16x2(lo, hi);
        };
        unsigned p_frag[PVKs][4];
        float block_l0 = 0.0f;
        float block_l1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = score[nt][0] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][0] - next_m0) * Log2E)
                                  : 0.0f;
            const float p01 = score[nt][1] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][1] - next_m0) * Log2E)
                                  : 0.0f;
            const float p10 = score[nt][2] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][2] - next_m1) * Log2E)
                                  : 0.0f;
            const float p11 = score[nt][3] > -CUDART_INF_F
                                  ? common::exp2_approx((score[nt][3] - next_m1) * Log2E)
                                  : 0.0f;
            block_l0 += p00 + p01;
            block_l1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = pack_probability(p00, p01);
                p_frag[pk][1] = pack_probability(p10, p11);
            } else {
                p_frag[pk][2] = pack_probability(p00, p01);
                p_frag[pk][3] = pack_probability(p10, p11);
            }
        }
        block_l0 = common::warp_sum<4>(block_l0, FullMask);
        block_l1 = common::warp_sum<4>(block_l1, FullMask);

        l0 = l0 * alpha0 + block_l0;
        l1 = l1 * alpha1 + block_l1;
        m0 = next_m0;
        m1 = next_m1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        const auto multiply_values = [&]<bool BF16>() {
            constexpr auto value_mma  = BF16 ? common::mma_bf16 : common::mma_f16;
            constexpr int PVTilePairs = (PVNt + 1) / 2;
            constexpr int PVLoads     = PVKs * PVTilePairs;
            unsigned vf[2][4];
            common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                                  common::swizzle_xor_address(v_lane_base, 0u, v_as, v_r));
#pragma unroll
            for (int load = 0; load < PVLoads; ++load) {
                const int pk   = load / PVTilePairs;
                const int n2   = (load % PVTilePairs) * 2;
                const int cur  = load & 1;
                const int next = cur ^ 1;
                if (load + 1 < PVLoads) {
                    const int next_pk = (load + 1) / PVTilePairs;
                    const int next_n2 = ((load + 1) % PVTilePairs) * 2;
                    common::ldmatrix_x4_t(
                        vf[next][0], vf[next][1], vf[next][2], vf[next][3],
                        common::swizzle_xor_address(
                            v_lane_base + static_cast<unsigned>(next_pk * 16 * RowBytes),
                            static_cast<unsigned>(next_n2 << 4), v_as, v_r));
                }
                value_mma(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0],
                          p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
                if (n2 + 1 < PVNt) {
                    value_mma(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                              p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                              vf[cur][2], vf[cur][3]);
                }
            }
        };
        if (Causal && current_is_query)
            multiply_values.template operator()<true>();
        else
            multiply_values.template operator()<false>();

        current_is_query      = next_is_query;
        current_key0          = next_key0;
        current_valid         = next_valid;
        current_record_offset = next_record_offset;
    }

    if constexpr (!DirectOutput) {
        if (lid == 0) {
            if (row0 < RowCount) {
                int q_head = 0, token = 0;
                context_query_row_to_qt<Group>(row0, kv_head, q_head, token);
                partial_m[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = m0;
                partial_l[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = l0;
            }
            if (row1 < RowCount) {
                int q_head = 0, token = 0;
                context_query_row_to_qt<Group>(row1, kv_head, q_head, token);
                partial_m[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = m1;
                partial_l[context_query_stat_index<Tokens, QHeads>(q_head, token, split)] = l1;
            }
        }
    }

#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid;
        if (row0 < RowCount) {
            int q_head = 0, token = 0;
            context_query_row_to_qt<Group>(row0, kv_head, q_head, token);
            if constexpr (DirectOutput) {
                const float inv_l = l0 > 0.0f ? 1.0f / l0 : 0.0f;
                const auto dst    = context_query_q_index<QHeads>(q_head, d0, token);
                common::store_vec(&out[dst],
                                  common::pack_bf16x2(acc[n][0] * inv_l, acc[n][1] * inv_l));
            } else {
                const auto dst =
                    context_query_partial_index<Tokens, QHeads>(q_head, d0, token, split);
                if constexpr (std::is_same_v<Partial, float>)
                    common::store_vec(&partial_acc[dst], make_float2(acc[n][0], acc[n][1]));
                else
                    common::store_vec(&partial_acc[dst], common::pack_bf16x2(acc[n][0], acc[n][1]));
            }
        }
        if (row1 < RowCount) {
            int q_head = 0, token = 0;
            context_query_row_to_qt<Group>(row1, kv_head, q_head, token);
            if constexpr (DirectOutput) {
                const float inv_l = l1 > 0.0f ? 1.0f / l1 : 0.0f;
                const auto dst    = context_query_q_index<QHeads>(q_head, d0, token);
                common::store_vec(&out[dst],
                                  common::pack_bf16x2(acc[n][2] * inv_l, acc[n][3] * inv_l));
            } else {
                const auto dst =
                    context_query_partial_index<Tokens, QHeads>(q_head, d0, token, split);
                if constexpr (std::is_same_v<Partial, float>)
                    common::store_vec(&partial_acc[dst], make_float2(acc[n][2], acc[n][3]));
                else
                    common::store_vec(&partial_acc[dst], common::pack_bf16x2(acc[n][2], acc[n][3]));
            }
        }
    }
}

template <int Tokens, int KeyBlock, int WarpsPerBlock, int KVHeads, int MaxSplits,
          int Group = kContextQueryGroup, class Partial>
__device__ __forceinline__ void
context_query_reduce_body(const Partial* __restrict__ partial_acc,
                          const float* __restrict__ partial_m, const float* __restrict__ partial_l,
                          int length, int context_count,
                          const std::int32_t* __restrict__ valid_columns, int max_context,
                          int split_capacity, __nv_bfloat16* __restrict__ out) {
    constexpr int QHeads    = KVHeads * Group;
    constexpr unsigned Mask = 0xffffffffu;
    __shared__ float weights[WarpsPerBlock][MaxSplits];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int batch = blockIdx.z;
    const int row   = blockIdx.x * WarpsPerBlock + warp;
    const int token = row / QHeads, head = row % QHeads;
    if (token >= Tokens) return;
    constexpr std::int64_t QueryElements = std::int64_t(kContextQueryHeadDim) * QHeads * Tokens;
    constexpr std::int64_t StatElements  = std::int64_t(QHeads) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    out += QueryElements * batch;
    if (token >= valid_columns[batch] || length < 0 || length > max_context) {
#pragma unroll
        for (int item = 0; item < 4; ++item)
            out[context_query_q_index<QHeads>(head, lane + item * 32, token)] =
                __float2bfloat16(0.F);
        return;
    }
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active        = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    float local_m           = -CUDART_INF_F;
    for (int split = lane; split < active; split += 32)
        local_m =
            fmaxf(local_m, partial_m[context_query_stat_index<Tokens, QHeads>(head, token, split)]);
    const float maximum = common::warp_max<32>(local_m, Mask);
    float local_l       = 0.F;
    for (int split = lane; split < active; split += 32) {
        const auto index     = context_query_stat_index<Tokens, QHeads>(head, token, split);
        const float weight   = expf(partial_m[index] - maximum);
        weights[warp][split] = weight;
        local_l += partial_l[index] * weight;
    }
    const float denominator = common::warp_sum<32>(local_l, Mask);
    __syncwarp(Mask);
#pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int d     = lane + item * 32;
        float numerator = 0.F;
        for (int split = 0; split < active; ++split) {
            const auto index = context_query_partial_index<Tokens, QHeads>(head, d, token, split);
            float value;
            if constexpr (std::is_same_v<Partial, float>)
                value = partial_acc[index];
            else
                value = __bfloat162float(partial_acc[index]);
            numerator += value * weights[warp][split];
        }
        out[context_query_q_index<QHeads>(head, d, token)] =
            __float2bfloat16(denominator > 0.F ? numerator / denominator : 0.F);
    }
}

} // namespace ninfer::ops::detail
