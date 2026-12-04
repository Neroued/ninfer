#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/compact.cuh"

namespace ninfer::ops::detail::qsa {

using EightHeadGeometry = HeadGeometry<16, 2>;

template <KvCacheStorage Storage, bool Ragged>
void launch_split_d(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, SparseGqaLaunchPlan plan,
                    int queries, CudaExecutionView execution);

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_block_union(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                        CudaExecutionView execution);

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_split_d_fallback(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                             CudaExecutionView execution);

template <int Fragments, bool ReuseKeyTile>
struct SparseGqaSplitDScore {
    float4 score[Fragments];
};

template <int Fragments>
struct SparseGqaSplitDScore<Fragments, true> {};

template <KvCacheStorage Storage, int N, int Warps, SparseGqaLoad Load, bool ReuseKeyTile>
struct SparseGqaSplitDStorage
    : SparseGqaStorage<Storage, N, Warps, Load, SparseGqaWarpSplit::Output,
                       EightHeadGeometry::ratio>,
      SparseGqaSplitDScore<(N / 16) * 2 * 32, ReuseKeyTile> {
    using Cache = SparseGqaStorage<Storage, N, Warps, Load, SparseGqaWarpSplit::Output,
                                   EightHeadGeometry::ratio>;
    static constexpr int DimWarps = 2, SequenceWarps = Warps / DimWarps;
    static constexpr int Tiles = N / SequenceWarps / 16;
};

// D warps share the logits for their sequence tile. Each owns a disjoint
// slice of the value accumulator, including when only one query is live.
template <KvCacheStorage Storage, int N, int Warps, SparseGqaLoad Load, int MinBlocks, bool Ragged,
          bool ReuseKeyTile, bool Vector = true, bool Fallback = false>
__launch_bounds__(Warps * 32, MinBlocks) __global__ void sparse_gqa_split_d_kernel(
    const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry, Ragged> a,
    bool programmatic) {
    using Geometry = EightHeadGeometry;
    static_assert(Load == SparseGqaLoad::Aliased || Load == SparseGqaLoad::Direct ||
                  Load == SparseGqaLoad::Reused);
    static_assert(!ReuseKeyTile || Load == SparseGqaLoad::Aliased);
    using Shared           = SparseGqaSplitDStorage<Storage, N, Warps, Load, ReuseKeyTile>;
    constexpr int DimWarps = Shared::DimWarps;
    static_assert(Warps % DimWarps == 0 && N % (16 * Shared::SequenceWarps) == 0);
    constexpr int SequenceWarps = Shared::SequenceWarps, Tiles = Shared::Tiles;
    constexpr int QuerySteps = 16 / DimWarps, OutputTiles = 16 / DimWarps;
    constexpr int NaturalPrefetch = kSparseQuantized<Storage> ? 2 : 4;

    extern __shared__ __align__(16) unsigned char smem[];
    auto& shared = *reinterpret_cast<Shared*>(smem);
    auto& s      = static_cast<typename Shared::Cache&>(shared);
    static_assert(sizeof(s.kv) >= SequenceWarps * Geometry::ratio * 256 * sizeof(float));
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int gid = lane / 4, lid = lane % 4;
    const int seq = warp / DimWarps, slice = warp % DimWarps;
    const int first_key = seq * Tiles * 16;
    const auto group    = Fallback ? blockIdx.x * Geometry::kv_heads + blockIdx.z
                                   : sparse_gqa_group_block(a, blockIdx.x);
    const auto q        = a.begin + a.group_query(group);
    const int head = a.group_head(group), first_head = head * Geometry::ratio;
    const int split = sparse_gqa_split(a, blockIdx.x, blockIdx.y);
    if constexpr (Fallback)
        if (a.union_tiles[(q - a.begin) / 8].count != SparseGqaUnionTile::fallback) return;
    const auto work = a.work(q);
    if (!work.size) {
        if (!a.numerator && split == 0)
            for (int i = threadIdx.x; i < Geometry::ratio * 128; i += Warps * 32)
                reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head) * 256)[i] = 0;
        return;
    }
    if (split >= work.splits) return;
    const bool direct         = !a.numerator || (a.direct_single && work.splits == 1);
    const int start           = split * work.tiles / work.splits * N;
    const int end             = min(work.size, (split + 1) * work.tiles / work.splits * N);
    auto* ks                  = s.kv;
    auto* vs                  = ks + (Load == SparseGqaLoad::Direct ? N * 256 : 0);
    const auto score_fragment = [&](int w, int tile) {
        if constexpr (ReuseKeyTile) {
            // Each warp publishes into its own expired K slice. The swizzle
            // stays inside that slice, and V is still in the packed slot.
            constexpr int WordsPerSlice = 256 / DimWarps, WordsPerFragment = sizeof(float4) / 2;
            const int r =
                (w / DimWarps * Tiles + tile) * 16 + lane * WordsPerFragment / WordsPerSlice;
            const int d = w % DimWarps * WordsPerSlice + lane * WordsPerFragment % WordsPerSlice;
            return reinterpret_cast<float4*>(ks + r * 256 + d);
        } else {
            return shared.score + (w * Tiles + tile) * 32 + lane;
        }
    };
    unsigned qf[QuerySteps][2];
    sparse_gqa_prepare_query<Storage, Warps, 1, Geometry::ratio, Geometry::ratio>(a, q, q + 1, head,
                                                                                  ks);
#pragma unroll
    for (int k = 0; k < QuerySteps; ++k) {
        const int r = lane & 7, d = (slice * QuerySteps + k) * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(qf[k][0], qf[k][1],
                            common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();
    float acc[OutputTiles][4]{};
    OnlineSoftmaxRow state[2];
    const auto address = [&](int k0) {
        sparse_gqa_addresses<Storage>(a, s, work, q, head, k0, end);
    };
    const auto stage = [&]<bool Key>(int k0) {
        return sparse_gqa_stage<Storage, N, Warps, Vector, Key, true, NaturalPrefetch>(a, s, k0,
                                                                                       end);
    };
    address(start);
    auto key_scale = stage.template operator()<true>(start);
    common::cp_commit();
    for (int k0 = start; k0 < end; k0 += N) {
        const bool half_key = sparse_gqa_wait_stage<Storage, true>(s, key_scale);
        sparse_gqa_expand_stage<Storage, true>(s, half_key, key_scale, min(N, end - k0));
        unsigned value_scale = 127u;
        if constexpr (Load != SparseGqaLoad::Reused) {
            value_scale = stage.template operator()<false>(k0);
            common::cp_commit();
        }
        float score[Tiles][4]{};
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
#pragma unroll
            for (int k = 0; k < QuerySteps; ++k) {
                const int r = first_key + n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = (slice * QuerySteps + k) * 16 + (lane >> 4) * 8;
                unsigned kf[4];
                common::ldmatrix_x4(kf[0], kf[1], kf[2], kf[3],
                                    common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
                sparse_gqa_qk<Storage>(score[n], kf, qf[k]);
            }
            if constexpr (ReuseKeyTile) __syncwarp();
            common::store_vec(score_fragment(warp, n),
                              make_float4(score[n][0], score[n][1], score[n][2], score[n][3]));
        }
        if constexpr (Load == SparseGqaLoad::Reused) {
            __syncthreads();
            value_scale = stage.template operator()<false>(k0);
            common::cp_commit();
        }
        // The CTA barrier inside wait_stage publishes each D warp's logits before its peer
        // reads them. When logits alias K, retire those reads before V overwrites the tile.
        const bool half_value = sparse_gqa_wait_stage<Storage, false>(s, value_scale);
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
            const auto x = common::load_vec<float4>(score_fragment(warp ^ 1, n));
            score[n][0] += x.x;
            score[n][1] += x.y;
            score[n][2] += x.z;
            score[n][3] += x.w;
        }
        if constexpr (ReuseKeyTile) __syncthreads();
        sparse_gqa_expand_stage<Storage, false>(s, half_value, value_scale, min(N, end - k0));
        const auto stage_next_key = [&] {
            if (k0 + N < end) {
                address(k0 + N);
                key_scale = stage.template operator()<true>(k0 + N);
                common::cp_commit();
            }
        };
        if constexpr (Load != SparseGqaLoad::Reused) stage_next_key();
        float alpha[2];
        unsigned pf[Tiles][2];
        compact_probabilities(score, state, alpha, pf, k0 + first_key, end - 1);
#pragma unroll
        for (int n = 0; n < OutputTiles; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < Tiles; ++k) {
                const int r = first_key + k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = (slice * OutputTiles + n) * 16 + ((lane >> 3) & 1) * 8;
                unsigned vf[4];
                common::ldmatrix_x4_t(
                    vf[0], vf[1], vf[2], vf[3],
                    common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[0], vf[1], vf[2],
                                vf[3], pf[k][0], pf[k][1]);
            }
        }
        if constexpr (Load == SparseGqaLoad::Reused) {
            __syncthreads();
            stage_next_key();
        }
    }
    __syncthreads();
    if (programmatic && threadIdx.x == 0) pdl::trigger_dependents();

    constexpr float scale  = common::kLog2E / 16;
    const float maximum[2] = {state[0].maximum * scale, state[1].maximum * scale};
    const float sum[2]     = {sparse_gqa_key_sum(state[0].sum), sparse_gqa_key_sum(state[1].sum)};
    if constexpr (SequenceWarps == 1) {
        if (!direct) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto row = a.partial_row(q, split, first_head + lid * 2 + j % 2);
#pragma unroll
                for (int n = 0; n < OutputTiles; ++n) {
                    const int d          = (slice * OutputTiles + n) * 16 + gid + j / 2 * 8;
                    const float neighbor = __shfl_xor_sync(0xffffffffu, acc[n][j], 4);
                    if (!(gid & 1))
                        *reinterpret_cast<float2*>(a.numerator + row * 256 + d) =
                            make_float2(acc[n][j], neighbor);
                }
                if (j < 2 && gid == 0 && slice == 0) {
                    a.maximum[row] = maximum[j];
                    a.sum[row]     = sum[j];
                }
            }
            return;
        }
    }

    // Reassemble a complete value row once, for vector stores and, when
    // needed, the inverse Hadamard transform over all 256 dimensions.
    auto* rows = reinterpret_cast<float*>(s.kv);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h = lid * 2 + j;
        if (gid == 0 && slice == 0) {
            s.statistics.maximum[seq * Geometry::ratio + h] = maximum[j];
            s.statistics.sum[seq * Geometry::ratio + h]     = sum[j];
        }
#pragma unroll
        for (int n = 0; n < OutputTiles; ++n) {
            const int d = (slice * OutputTiles + n) * 16 + gid;
            auto* row   = rows + (seq * Geometry::ratio + h) * 256;
            row[d]      = acc[n][j];
            row[d + 8]  = acc[n][j + 2];
        }
    }
    __syncthreads();
    for (int h = warp; h < Geometry::ratio; h += Warps) {
        float m     = s.statistics.maximum[h];
        float denom = s.statistics.sum[h];
        float weights[SequenceWarps];
        weights[0] = 1.f;
        if constexpr (SequenceWarps > 1) {
#pragma unroll
            for (int w = 1; w < SequenceWarps; ++w)
                m = fmaxf(m, s.statistics.maximum[w * Geometry::ratio + h]);
            denom = 0;
#pragma unroll
            for (int w = 0; w < SequenceWarps; ++w) {
                const float d = s.statistics.sum[w * Geometry::ratio + h];
                weights[w] =
                    softmax_log2_state_weight(s.statistics.maximum[w * Geometry::ratio + h], d, m);
                denom += weights[w] * d;
            }
        }
        float values[8]{};
#pragma unroll
        for (int w = 0; w < SequenceWarps; ++w) {
            const auto* row = rows + (w * Geometry::ratio + h) * 256 + lane * 8;
            const auto lo = common::load_vec<float4>(row), hi = common::load_vec<float4>(row + 4);
            const float x[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) values[i] += weights[w] * x[i];
        }
        if (direct) {
            const float inv = __frcp_rn(denom);
#pragma unroll
            for (auto& x : values) x *= inv;
            if constexpr (kSparseRotatedValue<Storage>)
                kv::normalized_hadamard_d256_contiguous_inplace(values, lane);
            sparse_gqa_store_vector(a, q, first_head + h, values);
        } else {
            const auto row = a.partial_row(q, split, first_head + h);
            auto* target   = a.numerator + row * 256 + lane * 8;
            common::store_vec(target, make_float4(values[0], values[1], values[2], values[3]));
            common::store_vec(target + 4, make_float4(values[4], values[5], values[6], values[7]));
            if (lane == 0) {
                a.maximum[row] = m;
                a.sum[row]     = denom;
            }
        }
    }
}

} // namespace ninfer::ops::detail::qsa
