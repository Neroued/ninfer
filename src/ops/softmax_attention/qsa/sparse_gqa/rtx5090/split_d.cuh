#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/compact.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, int N, int Warps, int DimWarps, SparseGqaLoad Load,
          bool ReuseKeyTile = false>
struct SparseGqaSplitDStorage {
    static constexpr int SequenceWarps = Warps / DimWarps;
    static constexpr int Tiles         = N / SequenceWarps / 16;
    SparseGqaStorage<Storage, N, Warps, Load, SparseGqaWarpSplit::Output, 8> cache;

    union {
        float4 score[ReuseKeyTile ? 1 : Warps * Tiles * 32];

        struct {
            float maximum[SequenceWarps][8];
            float sum[SequenceWarps][8];
        } statistics;
    };
};

// D warps share the logits for their sequence tile. Each owns a disjoint
// slice of the value accumulator, including when only one query is live.
template <KvCacheStorage Storage, int N, int Warps, int DimWarps, bool Vector, SparseGqaLoad Load,
          class Geometry, int MinBlocks, bool Ragged, bool ReuseKeyTile = false>
__launch_bounds__(Warps * 32, MinBlocks) __global__ void sparse_gqa_split_d_kernel(
    const __grid_constant__ SparseGqaKernelArguments<Geometry, Ragged> a, bool programmatic) {
    static_assert(Geometry::ratio == 8 && (DimWarps == 2 || DimWarps == 4));
    static_assert(Warps % DimWarps == 0 && N % (16 * (Warps / DimWarps)) == 0);
    static_assert(!ReuseKeyTile || Load == SparseGqaLoad::Aliased);
    using Shared = SparseGqaSplitDStorage<Storage, N, Warps, DimWarps, Load, ReuseKeyTile>;
    constexpr int SequenceWarps = Shared::SequenceWarps, Tiles = Shared::Tiles;
    constexpr int QuerySteps = 16 / DimWarps, OutputTiles = 16 / DimWarps;
    constexpr int NaturalPrefetch = kSparseQuantized<Storage> ? 2 : 4;

    extern __shared__ __align__(16) unsigned char smem[];
    auto& shared = *reinterpret_cast<Shared*>(smem);
    auto& s      = shared.cache;
    static_assert(sizeof(s.kv) >= SequenceWarps * 8 * 256 * sizeof(float));
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int gid = lane / 4, lid = lane % 4;
    const int seq = warp / DimWarps, slice = warp % DimWarps;
    const int first_key = seq * Tiles * 16;
    const auto group    = sparse_gqa_group_block(a, blockIdx.x);
    const auto q        = a.begin + a.group_query(group);
    const int head = a.group_head(group), first_head = head * 8;
    const int split = sparse_gqa_split(a, blockIdx.x, blockIdx.y);
    const auto work = a.work(q);
    if (!work.size) {
        if (!a.numerator && split == 0)
            for (int i = threadIdx.x; i < 8 * 128; i += Warps * 32)
                reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head) * 256)[i] = 0;
        return;
    }
    if (split >= work.splits) return;
    const bool direct = !a.numerator || (a.direct_single && work.splits == 1);
    const int start   = split * work.tiles / work.splits * N;
    const int end     = min(work.size, (split + 1) * work.tiles / work.splits * N);
    auto* ks          = s.kv;
    auto* vs =
        s.kv + (Load == SparseGqaLoad::Reused || Load == SparseGqaLoad::Aliased ? 0 : N * 256);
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
    sparse_gqa_prepare_query<Storage, Warps, 1, 8, 8>(a, q, q + 1, head, ks);
    unsigned qf[QuerySteps][2];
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
        unsigned value_scale;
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
                if constexpr (kSparseQuantized<Storage>)
                    common::mma_f16(score[n][0], score[n][1], score[n][2], score[n][3], kf[0],
                                    kf[1], kf[2], kf[3], qf[k][0], qf[k][1]);
                else
                    common::mma_bf16(score[n][0], score[n][1], score[n][2], score[n][3], kf[0],
                                     kf[1], kf[2], kf[3], qf[k][0], qf[k][1]);
            }
            if constexpr (ReuseKeyTile) __syncwarp();
            common::store_vec(score_fragment(warp, n),
                              make_float4(score[n][0], score[n][1], score[n][2], score[n][3]));
        }
        if constexpr (Load == SparseGqaLoad::Reused) {
            // Publish logits and retire all K reads before reusing the tile for V.
            __syncthreads();
            value_scale = stage.template operator()<false>(k0);
            common::cp_commit();
        }
        const bool half_value = sparse_gqa_wait_stage<Storage, false>(s, value_scale);
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
            if constexpr (DimWarps == 2) {
                const auto x = common::load_vec<float4>(score_fragment(warp ^ 1, n));
                score[n][0] += x.x;
                score[n][1] += x.y;
                score[n][2] += x.z;
                score[n][3] += x.w;
            } else {
                const int w   = seq * DimWarps;
                const auto x0 = common::load_vec<float4>(score_fragment(w, n));
                const auto x1 = common::load_vec<float4>(score_fragment(w + 1, n));
                const auto x2 = common::load_vec<float4>(score_fragment(w + 2, n));
                const auto x3 = common::load_vec<float4>(score_fragment(w + 3, n));
                score[n][0]   = (x0.x + x1.x) + (x2.x + x3.x);
                score[n][1]   = (x0.y + x1.y) + (x2.y + x3.y);
                score[n][2]   = (x0.z + x1.z) + (x2.z + x3.z);
                score[n][3]   = (x0.w + x1.w) + (x2.w + x3.w);
            }
        }
        if constexpr (ReuseKeyTile) __syncthreads();
        sparse_gqa_expand_stage<Storage, false>(s, half_value, value_scale, min(N, end - k0));
        if (Load != SparseGqaLoad::Reused && k0 + N < end) {
            address(k0 + N);
            key_scale = stage.template operator()<true>(k0 + N);
            common::cp_commit();
        }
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
        __syncthreads();
        if (Load == SparseGqaLoad::Reused && k0 + N < end) {
            address(k0 + N);
            key_scale = stage.template operator()<true>(k0 + N);
            common::cp_commit();
        }
    }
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
            shared.statistics.maximum[seq][h] = maximum[j];
            shared.statistics.sum[seq][h]     = sum[j];
        }
#pragma unroll
        for (int n = 0; n < OutputTiles; ++n) {
            const int d = (slice * OutputTiles + n) * 16 + gid;
            auto* row   = rows + (seq * 8 + h) * 256;
            row[d]      = acc[n][j];
            row[d + 8]  = acc[n][j + 2];
        }
    }
    __syncthreads();
    for (int h = warp; h < 8; h += Warps) {
        float m     = shared.statistics.maximum[0][h];
        float denom = shared.statistics.sum[0][h];
        float weights[SequenceWarps];
        weights[0] = 1.f;
        if constexpr (SequenceWarps > 1) {
#pragma unroll
            for (int w = 1; w < SequenceWarps; ++w) m = fmaxf(m, shared.statistics.maximum[w][h]);
            denom = 0;
#pragma unroll
            for (int w = 0; w < SequenceWarps; ++w) {
                const float d = shared.statistics.sum[w][h];
                weights[w]    = softmax_log2_state_weight(shared.statistics.maximum[w][h], d, m);
                denom += weights[w] * d;
            }
        }
        float values[8]{};
#pragma unroll
        for (int w = 0; w < SequenceWarps; ++w) {
            const auto* row = rows + (w * 8 + h) * 256 + lane * 8;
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
