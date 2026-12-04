#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/kernel.cuh"

namespace ninfer::ops::detail::qsa {

// QK is K*Q^T and PV is V^T*P. The eight MMA columns are query heads.
template <class Geometry>
struct SparseGqaCompactHeads {
    static constexpr int columns = 8;
    static constexpr int packets = (Geometry::ratio + columns - 1) / columns;
    static_assert(Geometry::ratio % packets == 0);
    static constexpr int heads_per_packet = Geometry::ratio / packets;

    template <int Warps>
    static constexpr int queries = Warps / packets;
};
__device__ __forceinline__ float sparse_gqa_key_max(float x) {
#pragma unroll
    for (int delta = 4; delta <= 16; delta *= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, delta));
    return x;
}

__device__ __forceinline__ float sparse_gqa_key_sum(float x) {
#pragma unroll
    for (int delta = 4; delta <= 16; delta *= 2) x += __shfl_xor_sync(0xffffffffu, x, delta);
    return x;
}

template <int Tiles>
__device__ __forceinline__ void
compact_probabilities(float (&score)[Tiles][4], OnlineSoftmaxRow (&state)[2], float (&alpha)[2],
                      unsigned (&pf)[Tiles][2], int key_begin, int position) {
    constexpr float scale = common::kLog2E / 16;
    const int lane = threadIdx.x % 32, gid = lane / 4, lid = lane % 4;
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (int n = 0; n < Tiles; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ordinal = key_begin + n * 16 + gid + (j / 2) * 8;
            if (ordinal > position) score[n][j] = -CUDART_INF_F;
            maximum[j % 2] = fmaxf(maximum[j % 2], score[n][j]);
        }
    }
    alpha[0] = state[0].update(sparse_gqa_key_max(maximum[0]), scale);
    alpha[1] = state[1].update(sparse_gqa_key_max(maximum[1]), scale);
    float tile_sum[2]{};
#pragma unroll
    for (int n = 0; n < Tiles; ++n) {
        float p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = state[j % 2].probability(score[n][j], scale);
            tile_sum[j % 2] += p[j];
        }
        const unsigned packed[2] = {common::pack_f16x2(p[0], p[1]), common::pack_f16x2(p[2], p[3])};
        const int source         = lid * 8 + gid / 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned lo = __shfl_sync(0xffffffffu, packed[j], source);
            const unsigned hi = __shfl_sync(0xffffffffu, packed[j], source + 4);
            pf[n][j]          = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
        }
    }
    state[0].accumulate(alpha[0], tile_sum[0]);
    state[1].accumulate(alpha[1], tile_sum[1]);
}

template <KvCacheStorage Storage, int N, int Warps, bool Vector, SparseGqaLoad Load, bool Prefix,
          bool DelaySoftmax = false, bool WarpAddresses = false, class Geometry, bool Ragged>
__device__ __forceinline__ void
sparse_gqa_compact(const SparseGqaKernelArguments<Geometry, Ragged>& a,
                   SparseGqaStorage<Storage, N, Warps, Load, SparseGqaWarpSplit::Sequence, 8>& s,
                   std::int64_t first, int head, int split,
                   int packed = Prefix ? SparseGqaCompactHeads<Geometry>::template queries<Warps> : 1) {
    using Heads = SparseGqaCompactHeads<Geometry>;
    constexpr int PaddedHeads = Heads::columns, HeadPackets = Heads::packets;
    constexpr int PacketHeads = Heads::heads_per_packet, SequenceWarps = Heads::template queries<Warps>;
    // Keep two-head decoded fragments inside the five-CTA register budget.
    constexpr int NaturalPrefetch = Geometry::ratio == 12 && Load == SparseGqaLoad::Reused &&
                                            (Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 ||
                                             Storage == KvCacheStorage::Fp8KeyNvfp4Value)
                                        ? 1
                                    : kSparseQuantized<Storage> || DelaySoftmax ? 2
                                                                                : 4;
    constexpr int Queries = Prefix ? SequenceWarps : 1, NK = Prefix ? N : N / SequenceWarps,
                  Tiles = NK / 16;
    static_assert(Warps % HeadPackets == 0);
    static_assert(NK % 16 == 0 && (!Prefix || Warps <= N));
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int gid = lane / 4, lid = lane % 4;
    const auto total = std::int64_t(a.tokens) * a.batch;
    const auto last  = a.packet_end(first, packed);
    const auto q     = first + (Prefix ? warp / HeadPackets : 0);
    const int packet = warp % HeadPackets, first_head = head * a.ratio + packet * PacketHeads;
    const bool live = q < last;
    auto work       = a.work(first);
    if constexpr (Prefix) {
        const int end =
            last > first ? (Ragged ? a.work(last - 1).size : a.positions[last - 1] + 1) : 0;
        const int tiles = (end + N - 1) / N;
        work            = {end / 4, end / 4, end, tiles, min(a.splits, tiles)};
    }
    const bool direct =
        !a.numerator || (!Prefix && a.direct_single && work.size && work.splits == 1);
    if constexpr (!Prefix)
        if (direct && split) return;
    if (!work.size) {
        // Split kernels leave empty-query output ownership to the following merge.
        if (!a.numerator)
            for (int i = threadIdx.x; i < packed * a.ratio * 128; i += Warps * 32) {
                const auto dstq = first + i / (a.ratio * 128);
                if (dstq < total)
                    *reinterpret_cast<unsigned*>(
                        a.out + (dstq * a.query_heads + head * a.ratio + i / 128 % a.ratio) * 256 +
                        i % 128 * 2) = 0;
            }
        return;
    }
    if (split >= work.splits) return;
    const int start    = split * work.tiles / work.splits * N;
    const int end      = min(work.size, (split + 1) * work.tiles / work.splits * N);
    const int position = Prefix ? (live ? a.positions[q] : -1) : end - 1;
    auto* ks           = s.kv;
    auto* vs =
        s.kv + (Load == SparseGqaLoad::Aliased || Load == SparseGqaLoad::Reused ? 0 : N * 256);
    sparse_gqa_prepare_query<Storage, Warps, Queries, PaddedHeads * HeadPackets, PacketHeads>(a, first, last,
                                                                                    head, ks);
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = ((Prefix ? warp : packet) * PaddedHeads) + (lane & 7);
        const int d = k * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(qf[k][0], qf[k][1],
                            common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
    }
    sparse_gqa_sync<Warps>();
    float acc[16][4]{};
    OnlineSoftmaxRow state[2];
    constexpr float scale = common::kLog2E / 16;
    const auto address_q  = Prefix ? last - 1 : first;
    SparseGqaWarpAddresses addresses_in_warp;
    const auto address_tile = [&](int k0) {
        if constexpr (WarpAddresses)
            addresses_in_warp = sparse_gqa_warp_addresses(a, work, address_q, k0, end);
        else
            sparse_gqa_addresses<Storage>(a, s, work, address_q, head, k0, end);
    };
    const auto stage = [&]<bool Key>(int k0) {
        return sparse_gqa_stage<Storage, N, Warps, Vector, Key, true, NaturalPrefetch,
                                WarpAddresses>(a, s, k0, end, addresses_in_warp, head);
    };
    address_tile(start);
    auto key_scale       = stage.template operator()<true>(start);
    unsigned value_scale = 127;
    common::cp_commit();
    for (int k0 = start; k0 < end; k0 += N) {
        const bool half_key_scale = sparse_gqa_wait_stage<Storage, true>(s, key_scale);
        sparse_gqa_expand_stage<Storage, true>(s, half_key_scale, key_scale, min(N, end - k0));
        if constexpr (Load != SparseGqaLoad::Reused) {
            value_scale = stage.template operator()<false>(k0);
            common::cp_commit();
        }
        float score[Tiles][4]{};
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = (Prefix ? 0 : (warp / HeadPackets) * NK) + n * 16 + (lane & 7) +
                              ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(kf[0], kf[1], kf[2], kf[3],
                                    common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
                if constexpr (kSparseQuantized<Storage>)
                    common::mma_f16(score[n][0], score[n][1], score[n][2], score[n][3], kf[0],
                                    kf[1], kf[2], kf[3], qf[k][0], qf[k][1]);
                else
                    common::mma_bf16(score[n][0], score[n][1], score[n][2], score[n][3], kf[0],
                                     kf[1], kf[2], kf[3], qf[k][0], qf[k][1]);
            }
        }
        float alpha[2];
        unsigned pf[Tiles][2];
        // Four-warp tiles hide V latency and shorten score-fragment lifetimes here.
        // The one-warp schedule retains its measured late-softmax order.
        constexpr bool quant_reuse = kSparseQuantized<Storage> && Load == SparseGqaLoad::Reused;
        if constexpr (Warps > 1 && !DelaySoftmax && !quant_reuse)
            compact_probabilities(score, state, alpha, pf,
                                  k0 + (Prefix ? 0 : (warp / HeadPackets) * NK), position);
        if constexpr (Load == SparseGqaLoad::Reused) {
            sparse_gqa_sync<Warps>();
            value_scale = stage.template operator()<false>(k0);
            common::cp_commit();
        }
        if constexpr (quant_reuse && !DelaySoftmax)
            compact_probabilities(score, state, alpha, pf,
                                  k0 + (Prefix ? 0 : (warp / HeadPackets) * NK), position);
        const bool half_value_scale = sparse_gqa_wait_stage<Storage, false>(s, value_scale);
        sparse_gqa_expand_stage<Storage, false>(s, half_value_scale, value_scale, min(N, end - k0));
        if (Load != SparseGqaLoad::Reused && k0 + N < end) {
            address_tile(k0 + N);
            key_scale = stage.template operator()<true>(k0 + N);
            common::cp_commit();
        }
        if constexpr ((Warps == 1 && !quant_reuse) || DelaySoftmax)
            compact_probabilities(score, state, alpha, pf, k0 + (warp / HeadPackets) * NK,
                                  position);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < Tiles; ++k) {
                unsigned vf[4];
                const int r = (Prefix ? 0 : (warp / HeadPackets) * NK) + k * 16 + (lane & 7) +
                              (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x4_t(
                    vf[0], vf[1], vf[2], vf[3],
                    common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[0], vf[1], vf[2],
                                vf[3], pf[k][0], pf[k][1]);
            }
        }
        sparse_gqa_sync<Warps>();
        if (Load == SparseGqaLoad::Reused && k0 + N < end) {
            address_tile(k0 + N);
            key_scale = stage.template operator()<true>(k0 + N);
            common::cp_commit();
        }
    }
    float maximum[2] = {state[0].maximum * scale, state[1].maximum * scale};
    float sum[2]     = {sparse_gqa_key_sum(state[0].sum), sparse_gqa_key_sum(state[1].sum)};
    if constexpr (!Prefix && SequenceWarps > 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = warp * PaddedHeads + lid * 2 + j;
            if (gid == 0) {
                s.statistics.maximum[row] = maximum[j];
                s.statistics.sum[row]     = sum[j];
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                s.partial[row * 256 + n * 16 + gid]     = acc[n][j];
                s.partial[row * 256 + n * 16 + gid + 8] = acc[n][j + 2];
            }
        }
        sparse_gqa_sync<Warps>();
        if (warp >= HeadPackets) return;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = packet * PaddedHeads + lid * 2 + j;
            maximum[j]    = -CUDART_INF_F;
            sum[j]        = 0;
#pragma unroll
            for (int w = 0; w < SequenceWarps; ++w)
                maximum[j] =
                    fmaxf(maximum[j], s.statistics.maximum[w * HeadPackets * PaddedHeads + row]);
            float weights[SequenceWarps];
#pragma unroll
            for (int w = 0; w < SequenceWarps; ++w) {
                weights[w] = softmax_log2_state_weight(
                    s.statistics.maximum[w * HeadPackets * PaddedHeads + row],
                    s.statistics.sum[w * HeadPackets * PaddedHeads + row], maximum[j]);
                sum[j] += weights[w] * s.statistics.sum[w * HeadPackets * PaddedHeads + row];
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                float x = 0, y = 0;
#pragma unroll
                for (int w = 0; w < SequenceWarps; ++w) {
                    x += weights[w] *
                         s.partial[(w * HeadPackets * PaddedHeads + row) * 256 + n * 16 + gid];
                    y += weights[w] *
                         s.partial[(w * HeadPackets * PaddedHeads + row) * 256 + n * 16 + gid + 8];
                }
                acc[n][j]     = x;
                acc[n][j + 2] = y;
            }
        }
    }
    if (q >= total || q >= first + packed) return;
    if (direct) {
        const float inv[2] = {live ? __frcp_rn(sum[0]) : 0, live ? __frcp_rn(sum[1]) : 0};
        // Redistribute FP32 attention before the gate. A compact loop keeps rounded
        // reciprocal's exceptional paths out of the fully unrolled MMA fragment stores,
        // and all lanes participate in the gate instead of only the live fragment columns.
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = lid * 2 + j % 2, d = n * 16 + gid + j / 2 * 8;
                s.partial[(((Prefix ? warp : packet) * PaddedHeads) + h) * 256 + d] =
                    acc[n][j] * inv[j % 2];
            }
        }
        __syncwarp();
        if (live)
            sparse_gqa_compact_store_vector<kSparseRotatedValue<Storage>, PacketHeads>(
                a, q, first_head, s.partial + (Prefix ? warp : packet) * PaddedHeads * 256);
        else
            for (int i = lane; i < PacketHeads * 128; i += 32)
                *reinterpret_cast<unsigned*>(
                    a.out + (q * a.query_heads + first_head + i / 128) * 256 + i % 128 * 2) = 0;

        return;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float neighbor = __shfl_xor_sync(0xffffffffu, acc[n][j], 4);
            const int h = lid * 2 + j % 2, d = n * 16 + gid + j / 2 * 8;
            if (!(gid & 1) && h < PacketHeads) {
                const auto row = a.partial_row(q, split, first_head + h);
                *reinterpret_cast<float2*>(a.numerator + row * 256 + d) =
                    make_float2(acc[n][j], neighbor);
            }
        }
    }
    if (gid == 0 && lid < PacketHeads / 2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const auto row = a.partial_row(q, split, first_head + lid * 2 + j);
            a.maximum[row] = maximum[j];
            a.sum[row]     = sum[j];
        }
    }
}

template <KvCacheStorage Storage, int N, int Warps, bool Vector, SparseGqaLoad Load,
          bool Prefix = false, bool DelaySoftmax = false, class Geometry, int MinBlocks = 1,
          bool WarpAddresses = false, bool Ragged>
__launch_bounds__(Warps * 32, MinBlocks) __global__ void sparse_gqa_compact_kernel(
    const __grid_constant__ SparseGqaKernelArguments<Geometry, Ragged> a, int slab_queries) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<
        SparseGqaStorage<Storage, N, Warps, Load, SparseGqaWarpSplit::Sequence, 8>*>(smem);
    const auto group =
        std::int64_t(a.group_query(Prefix ? blockIdx.x : sparse_gqa_group_block(a, blockIdx.x)));
    constexpr int Queries = SparseGqaCompactHeads<Geometry>::template queries<Warps>;
    auto first            = a.begin + group * (Prefix ? Queries : 1);
    int packed            = Prefix ? Queries : 1;
    if constexpr (Prefix) {
        // Anchor complete packets at the slab end. Growing a fixed-end query window adds
        // an older leading packet without repartitioning all existing query/KV work.
        const int leading = (slab_queries - 1) % Queries + 1;
        first             = a.begin + (group ? leading + (group - 1) * Queries : 0);
        if (!group) packed = leading;
    }
    const int head = a.group_head(Prefix ? blockIdx.x : sparse_gqa_group_block(a, blockIdx.x));
    if constexpr (Prefix) {
        if (sparse_gqa_all_selected<Queries>(a, first, packed))
            sparse_gqa_compact<Storage, N, Warps, Vector, Load, true, DelaySoftmax, WarpAddresses>(
                a, s, first, head, blockIdx.y, packed);
        else {
            const auto total = std::int64_t(a.tokens) * a.batch;
            for (int i = 0; i < packed && first + i < total; ++i) {
                sparse_gqa_compact<Storage, N, Warps, Vector, Load, false, DelaySoftmax,
                                   WarpAddresses>(a, s, first + i, head, blockIdx.y);
                sparse_gqa_sync<Warps>();
            }
        }
    } else
        sparse_gqa_compact<Storage, N, Warps, Vector, Load, false, DelaySoftmax, WarpAddresses>(
            a, s, first, head, sparse_gqa_split(a, blockIdx.x, blockIdx.y));
}
} // namespace ninfer::ops::detail::qsa
