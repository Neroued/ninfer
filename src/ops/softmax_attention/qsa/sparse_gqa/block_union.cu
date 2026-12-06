#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/split_d.cuh"

namespace ninfer::ops::detail::qsa {
namespace {
using Tile = SparseGqaUnionTile;

// Classify on device for graph replay. One warp walks each selection in order.
// Stop between rounds so even fully disjoint inputs leave empty hash slots.
template <bool Ragged>
__global__ void
classify_tiles(const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry, Ragged> a,
               int queries, int limit, bool enable_sub4) {
    const int tid = threadIdx.x, m = tid / 32, lane = tid % 32;
    const int offset = a.union_start(blockIdx.x);
    const int n =
        min(Tile::queries, a.union_rows() ? a.tokens - offset % a.tokens : queries - offset);
    const auto first = a.begin + offset;
    auto& tile       = a.union_tiles[blockIdx.x];
    if (!a.same_segment(first, first + n)) {
        if (!tid) tile.count = Tile::fallback;
        return;
    }
    const auto q        = first + m;
    const auto work     = m < n ? a.work(q) : SparseGqaWork{};
    const unsigned live = __syncthreads_or(work.size > 0);
    if (!live) {
        if (!tid) {
            tile.count = 0;
            tile.live  = 0;
        }
        return;
    }
    if (__syncthreads_and(work.count == work.complete && work.size <= 2048)) {
        if (!tid) tile.count = Tile::dense;
        return;
    }
    constexpr int slots = 2048;
    __shared__ int ids[slots], used, written;
    __shared__ unsigned masks[slots], active;
    for (int i = tid; i < slots; i += blockDim.x) {
        ids[i]   = -1;
        masks[i] = 0;
    }
    if (!tid) {
        used = written = 0;
        active         = 0;
    }
    __syncthreads();
    if (!lane && work.size) atomicOr(&active, 1u << m);
    const int tail = work.size % 4;
    bool overflow = false;
    for (int base = 0; base < 513; base += 32) {
        const int i = base + lane;
        if (i < work.count || (i == work.count && tail)) {
            const int id = i == work.count               ? work.complete
                           : work.count == work.complete ? i
                                                         : a.ids[q * 512 + i];
            // Four bytes retain independent membership for partial tail blocks.
            const unsigned mask =
                (0x01010101u << m) & (i == work.count ? ~0u >> ((4 - tail) * 8) : ~0u);
            unsigned slot = (unsigned(id) * 2654435761u) >> 21;
            for (;;) {
                const int prior = atomicCAS(&ids[slot], -1, id);
                if (prior == -1 || prior == id) {
                    if (prior == -1) atomicAdd(&used, 1);
                    atomicOr(&masks[slot], mask);
                    break;
                }
                slot = (slot + 1) % slots;
            }
        }
        __syncthreads();
        if (used > limit) {
            overflow = true;
            break;
        }
        __syncthreads();
    }
    if (overflow) {
#if NINFER_TARGET_SPARK
        if (enable_sub4 && n > 4) {
            for (int half = 0; half < 2; ++half) {
                const unsigned sub_active = (active >> (half * 4)) & 0xfu;
                if (!sub_active) {
                    if (!tid) tile.sub_count[half] = 0;
                    __syncthreads();
                    continue;
                }
                for (int i = tid; i < slots; i += blockDim.x) {
                    ids[i]   = -1;
                    masks[i] = 0;
                }
                if (!tid) used = written = 0;
                __syncthreads();
                bool sub_overflow = false;
                for (int base = 0; base < 513; base += 32) {
                    const int i = base + lane;
                    if ((m >> 2) == half && (i < work.count || (i == work.count && tail))) {
                        const int id = i == work.count               ? work.complete
                                       : work.count == work.complete ? i
                                                                     : a.ids[q * 512 + i];
                        const unsigned mask =
                            (0x01010101u << (m & 3)) &
                            (i == work.count ? ~0u >> ((4 - tail) * 8) : ~0u);
                        unsigned slot = (unsigned(id) * 2654435761u) >> 21;
                        for (;;) {
                            const int prior = atomicCAS(&ids[slot], -1, id);
                            if (prior == -1 || prior == id) {
                                if (prior == -1) atomicAdd(&used, 1);
                                atomicOr(&masks[slot], mask);
                                break;
                            }
                            slot = (slot + 1) % slots;
                        }
                    }
                    __syncthreads();
                    if (used > limit) {
                        sub_overflow = true;
                        break;
                    }
                    __syncthreads();
                }
                if (sub_overflow) {
                    if (!tid) tile.sub_count[half] = Tile::fallback;
                } else {
                    auto* dst = tile.blocks + half * Tile::capacity;
                    for (int i = tid; i < slots; i += blockDim.x) {
                        const unsigned occupied = __ballot_sync(~0u, ids[i] >= 0);
                        int base                = 0;
                        if (!lane && occupied) base = atomicAdd(&written, __popc(occupied));
                        base = __shfl_sync(~0u, base, 0);
                        if (ids[i] >= 0)
                            dst[base + __popc(occupied & ((1u << lane) - 1u))] = {ids[i], masks[i]};
                    }
                    if (!tid) tile.sub_count[half] = used;
                }
                __syncthreads();
            }
            if (!tid) {
                tile.live  = active;
                tile.count = (tile.sub_count[0] == Tile::fallback &&
                              tile.sub_count[1] == Tile::fallback)
                                 ? Tile::fallback
                                 : Tile::sub4;
            }
            return;
        }
#endif
        if (!tid) tile.count = Tile::fallback;
        return;
    }
    for (int i = tid; i < slots; i += blockDim.x) {
        const unsigned occupied = __ballot_sync(~0u, ids[i] >= 0);
        int base                = 0;
        if (!lane && occupied) base = atomicAdd(&written, __popc(occupied));
        base = __shfl_sync(~0u, base, 0);
        if (ids[i] >= 0)
            tile.blocks[base + __popc(occupied & ((1u << lane) - 1u))] = {ids[i], masks[i]};
    }
    if (!tid) {
        tile.count = used;
        tile.live  = active;
    }
}

template <KvCacheStorage Storage, int Warps>
struct UnionShared {
    static constexpr bool narrow =
        !kSparseQuantized<Storage> || (Warps == 16 && Storage != KvCacheStorage::Fp8KeyNvfp4Value);
    static constexpr int rows = narrow ? 32 : 64;
    static constexpr auto load =
        kSparseQuantized<Storage> ? SparseGqaLoad::Aliased : SparseGqaLoad::Direct;
    using Cache = SparseGqaStorage<Storage, rows, Warps, load, SparseGqaWarpSplit::Output, 8>;

    union {
        Cache cache;
        unsigned short queries[Warps * 8 * 256];
        float outputs[kSparseQuantized<Storage> ? 8 * 8 * 256 : 1];
    };

    unsigned mask[rows / 4];
};

template <bool Dense, KvCacheStorage Storage, bool Vector, bool Ragged, int Warps = Dense ? 16 : 8,
          int MinBlocks = !Dense && !kSparseQuantized<Storage> ? 2 : 1>
__launch_bounds__(Warps * 32, MinBlocks) __global__ void qsa_shared_kv(
    const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries) {
    using Shared    = UnionShared<Storage, Warps>;
    constexpr int N = Shared::rows;
    extern __shared__ __align__(16) unsigned char storage[];
    auto& shared = *reinterpret_cast<Shared*>(storage);
    auto& s      = shared.cache;
    // Two adjacent dense groups share one tile if they belong to the same
    // segment. At a transition either half can run independently.
    // Later prefix tiles have the longest causal histories. Schedule them first.
    const int group = int(gridDim.x) - 1 - int(blockIdx.x), head = blockIdx.z;
    const int count = a.union_tiles[group].count;
    if (Dense ? count != Tile::dense : count < 0) return;
    const int offset = a.union_start(group);
    const auto first = a.begin + offset;
    int packed       = min(8, a.union_rows() ? a.tokens - offset % a.tokens : queries - offset);
    if constexpr (Dense) {
        const int pair = group & ~1, pair_width = min(16, queries - pair * 8);
        if (!a.union_rows() && pair_width > 8 && a.union_tiles[pair + 1].count == Tile::dense &&
            a.union_tiles[pair].count == Tile::dense &&
            a.same_segment(a.begin + pair * 8, a.begin + pair * 8 + pair_width)) {
            if (group & 1) return;
            packed = pair_width;
        }
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, gid = lane / 4, lid = lane % 4;
    const auto q          = first + warp;
    const auto last       = a.packet_end(first, packed);
    const bool live       = q < last && (Dense || (a.union_tiles[group].live & (1u << warp)));
    const int position    = Dense && live ? a.positions[q] : -1;
    const int end         = Dense ? (last > first ? a.positions[last - 1] + 1 : 0) : count * 4;
    const unsigned active = Dense ? ~0u : a.union_tiles[group].live;
    sparse_gqa_prepare_query<Storage, Warps, Warps, 8>(a, first, last, head, shared.queries,
                                                       active);
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(
            qf[k][0], qf[k][1],
            common::smem_addr(shared.queries + r * 256 + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();
    constexpr bool contiguous = Dense && !kSparseQuantized<Storage>;
    // A full K2 prefix spans at most 32 pages. Each warp retains its own
    // page-table window across both K and V copies.
    long long prefix_page = 0;
    if constexpr (contiguous)
        if (lane * 64 < end)
            prefix_page = a.tables[std::int64_t(a.table_row(first)) * a.table_stride + lane];
    const auto address = [&](int start) {
        if constexpr (contiguous) return;
        const int i = threadIdx.x;
        if (i < N / 4 && start + 4 * i < end) {
            const int ordinal = start / 4 + i;
            int id            = ordinal;
            if constexpr (!Dense) {
                const auto block = a.union_tiles[group].blocks[ordinal];
                id               = block.id;
                shared.mask[i]   = block.membership;
            }
            const auto page = a.tables[std::int64_t(a.table_row(first)) * a.table_stride + id / 16];
            const int row   = (id % 16) * 4;
            s.addresses.key[i]   = page + row * a.key.row + head * a.key.head;
            s.addresses.value[i] = page + row * a.value.row + head * a.value.head;
            if constexpr (kSparseQuantized<Storage>) {
                s.addresses.key_scale[i] = page + row * a.key_scale.row + head * a.key_scale.head;
                s.addresses.value_scale[i] =
                    page + row * a.value_scale.row + head * a.value_scale.head;
            }
        } else if constexpr (!Dense) {
            if (i < N / 4) shared.mask[i] = 0;
        }
        __syncthreads();
    };
    const auto stage = [&]<bool Key>(int start) {
        if constexpr (contiguous) {
            const auto plane = Key ? a.key : a.value;
            const auto page  = __shfl_sync(~0u, prefix_page, start / 64);
            for (int i = threadIdx.x; i < N * 32; i += Warps * 32) {
                const int row = i / 32, d = i % 32 * 8;
                auto* dst = s.kv + (Key ? 0 : N * 256) + row * 256 + common::swizzle_xor_64(row, d);
                if (start + row < end) {
                    const auto* src =
                        plane.data + page + head * plane.head + (start % 64 + row) * plane.row;
                    sparse_gqa_copy_16<Vector, 512>(dst, src, 2 * d);
                } else
                    common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
            return 127u;
        }
        const auto present = [&](int row) {
            return Dense || ((shared.mask[row / 4] >> ((row % 4) * 8)) & 0xff);
        };
        return sparse_gqa_stage<Storage, N, Warps, Vector, Key>(a, s, start, end, {}, head,
                                                                present);
    };
    float acc[16][4]{};
    OnlineSoftmaxRow state[2];
    unsigned key_scale = 127;
    const int tiles    = (end + N - 1) / N;
    const int low      = int(blockIdx.y) * tiles / a.splits * N;
    const int high     = min(end, (int(blockIdx.y) + 1) * tiles / a.splits * N);
    if (low < high) {
        address(low);
        key_scale = stage.template operator()<true>(low);
        common::cp_commit();
    }
    for (int start = low; start < high; start += N) {
        const bool half_k = sparse_gqa_wait_stage<Storage, true>(s, key_scale);
        sparse_gqa_expand_stage<Storage, true>(s, half_k, key_scale, min(N, end - start));
        auto value_scale = stage.template operator()<false>(start);
        common::cp_commit();
        float score[N / 16][4]{};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(
                    kf[0], kf[1], kf[2], kf[3],
                    common::smem_addr(s.kv + r * 256 + common::swizzle_xor_64(r, d)));
                sparse_gqa_qk<Storage>(score[n], kf, qf[k]);
            }
            if constexpr (!Dense) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = n * 16 + gid + j / 2 * 8;
                    if (!(shared.mask[r / 4] & (1u << (8 * (r % 4) + warp))))
                        score[n][j] = -CUDART_INF_F;
                }
            }
        }
        const bool half_v = sparse_gqa_wait_stage<Storage, false>(s, value_scale);
        sparse_gqa_expand_stage<Storage, false>(s, half_v, value_scale, min(N, end - start));
        if (start + N < high) {
            address(start + N);
            key_scale = stage.template operator()<true>(start + N);
            common::cp_commit();
        }
        float alpha[2];
        unsigned pf[N / 16][2];
        compact_probabilities(score, state, alpha, pf, start, Dense ? position : end - 1);
        const auto* vs = s.kv + (kSparseQuantized<Storage> ? 0 : N * 256);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x4_t(
                    vf[0], vf[1], vf[2], vf[3],
                    common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[0], vf[1], vf[2],
                                vf[3], pf[k][0], pf[k][1]);
            }
        }
    }
    __syncthreads();
    if (a.numerator) {
        if (!live) return;
        for (int j = 0; j < 2; ++j) {
            const auto row  = a.partial_row(q, blockIdx.y, head * 8 + lid * 2 + j);
            const float sum = sparse_gqa_key_sum(state[j].sum);
            if (!gid) {
                a.maximum[row] = state[j].maximum * (common::kLog2E / 16);
                a.sum[row]     = sum;
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const float value = acc[n][j + half * 2];
                    const float next  = __shfl_xor_sync(~0u, value, 4);
                    if (!(gid & 1))
                        common::store_vec(a.numerator + row * 256 + n * 16 + half * 8 + gid,
                                          make_float2(value, next));
                }
            }
        }
        return;
    }
    const float inv[2] = {live ? __frcp_rn(sparse_gqa_key_sum(state[0].sum)) : 0,
                          live ? __frcp_rn(sparse_gqa_key_sum(state[1].sum)) : 0};
    if constexpr (!kSparseQuantized<Storage>) {
        if (warp >= packed) return;
        if (!live) {
            for (int i = lane; i < 8 * 128; i += 32)
                reinterpret_cast<unsigned*>(a.out + (q * 16 + head * 8) * 256)[i] = 0;
            return;
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = acc[n][j] * inv[j % 2];
                const float y = __shfl_xor_sync(~0u, x, 4);
                if (!(gid & 1))
                    sparse_gqa_store(a, q, head * 8 + lid * 2 + j % 2, n * 16 + gid + j / 2 * 8, x,
                                     y);
            }
        }
    } else {
#pragma unroll
        for (int half = 0; half < Warps / 8; ++half) {
            if (warp / 8 == half && warp < packed) {
                float* rows = shared.outputs + (warp % 8) * 8 * 256;
                if (live) {
#pragma unroll
                    for (int n = 0; n < 16; ++n)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            rows[(lid * 2 + j % 2) * 256 + n * 16 + gid + j / 2 * 8] =
                                acc[n][j] * inv[j % 2];
                    __syncwarp();
                    sparse_gqa_compact_store_vector<kSparseRotatedValue<Storage>, 8>(a, q, head * 8,
                                                                                     rows);
                } else {
                    for (int i = lane; i < 8 * 128; i += 32)
                        reinterpret_cast<unsigned*>(a.out + (q * 16 + head * 8) * 256)[i] = 0;
                }
            }
            __syncthreads();
        }
    }
}

#if NINFER_TARGET_SPARK
struct Union8SparkShared {
    static constexpr int rows = 64;

    union {
        alignas(16) std::uint16_t kv[2 * rows * 256];
        unsigned short queries[8 * 8 * 256];
    };

    float4 score[16][rows / 16][32];
    std::int64_t key_addr[2][rows / 4];
    std::int64_t value_addr[2][rows / 4];
    unsigned mask[2][rows / 4];
};

// Eight adjacent queries share one N=64 BF16 KV tile using two D-warps per query
// (16 warps/CTA = 512 threads, ~96.6 KiB SMEM -> 1 CTA/SM, zero spills, k-outer/n-inner
// double-buffered ldmatrix/MMA pipeline with 2 barriers per 64-key tile on GB10).
template <bool Vector, bool Ragged>
__launch_bounds__(512, 1) __global__ void qsa_shared_kv_union8_spark(
    const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries) {
    using Shared    = Union8SparkShared;
    constexpr int N = Shared::rows;
    extern __shared__ __align__(16) unsigned char storage[];
    auto& shared    = *reinterpret_cast<Shared*>(storage);
    const int group = int(gridDim.x) - 1 - int(blockIdx.x), head = blockIdx.z;
    const auto& tile = a.union_tiles[group];
    const int count  = tile.count;
    if (count < 0) return;

    const int offset = a.union_start(group);
    const auto first = a.begin + offset;
    const int packed =
        min(8, a.union_rows() ? a.tokens - offset % a.tokens : queries - offset);
    const auto last          = a.packet_end(first, packed);
    const int lane           = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid            = lane >> 2, lid = lane & 3;
    const int q_local        = warp >> 1, slice = warp & 1;
    const auto q             = first + q_local;
    const unsigned live_mask = tile.live;
    const bool live          = q < last && ((live_mask >> q_local) & 1u);
    const int end            = count * 4;
    const auto* blocks       = tile.blocks;

    sparse_gqa_prepare_query<KvCacheStorage::BFloat16, 16, 8, 8>(a, first, last, head,
                                                                 shared.queries, live_mask);
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = q_local * 8 + (lane & 7);
        const int d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(
            qf[k][0], qf[k][1],
            common::smem_addr(shared.queries + r * 256 + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();

    const auto fill_address = [&](int start, int buf) {
        const int i = threadIdx.x;
        if (i < N / 4 && start + 4 * i < end) {
            const auto block    = blocks[start / 4 + i];
            const int id        = block.id;
            shared.mask[buf][i] = block.membership;
            const auto page =
                a.tables[std::int64_t(a.table_row(first)) * a.table_stride + id / 16];
            const int row             = (id % 16) * 4;
            shared.key_addr[buf][i]   = page + row * a.key.row + head * a.key.head;
            shared.value_addr[buf][i] = page + row * a.value.row + head * a.value.head;
        } else if (i < N / 4) {
            shared.mask[buf][i] = 0;
        }
    };
    const auto stage = [&]<bool Key>(int start, int buf) {
        const auto plane  = Key ? a.key : a.value;
        const auto* addrs = Key ? shared.key_addr[buf] : shared.value_addr[buf];
        auto* dst_base    = shared.kv + (Key ? 0 : N * 256);
#pragma unroll
        for (int i = threadIdx.x; i < N * 32; i += 512) {
            const int row = i / 32, d = (i % 32) * 8;
            auto* dst = dst_base + row * 256 + common::swizzle_xor_64(row, d);
            if (start + row >= end || !((shared.mask[buf][row / 4] >> ((row % 4) * 8)) & 0xffu))
                common::store_vec(dst, make_int4(0, 0, 0, 0));
            else {
                const auto* src = plane.data + addrs[row / 4] + (row % 4) * plane.row;
                sparse_gqa_copy_16<Vector, 512>(dst, src, 2 * d);
            }
        }
    };

    float acc[8][4]{};
    OnlineSoftmaxRow state[2];
    const int tiles = (end + N - 1) / N;
    const int low   = int(blockIdx.y) * tiles / a.splits * N;
    const int high  = min(end, (int(blockIdx.y) + 1) * tiles / a.splits * N);
    if (low < high) {
        const int buf = (low / N) & 1;
        fill_address(low, buf);
        __syncthreads();
        stage.template operator()<true>(low, buf);
        common::cp_commit();
    }
    for (int start = low; start < high; start += N) {
        const int buf      = (start / N) & 1;
        const int next_buf = buf ^ 1;
        common::cp_wait<0>();
        __syncthreads();
        stage.template operator()<false>(start, buf);
        common::cp_commit();
        if (start + N < high) fill_address(start + N, next_buf);
        float score[4][4]{};
        unsigned kf[2][4];
        {
            const int r = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = (slice * 8) * 16 + (lane >> 4) * 8;
            common::ldmatrix_x4(
                kf[0][0], kf[0][1], kf[0][2], kf[0][3],
                common::smem_addr(shared.kv + r * 256 + common::swizzle_xor_64(r, d)));
        }
#pragma unroll
        for (int step = 0; step < 32; ++step) {
            const int k = step >> 2, n = step & 3;
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 1 < 32) {
                const int nk = (step + 1) >> 2, nn = (step + 1) & 3;
                const int r = nn * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = (slice * 8 + nk) * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(
                    kf[nxt][0], kf[nxt][1], kf[nxt][2], kf[nxt][3],
                    common::smem_addr(shared.kv + r * 256 + common::swizzle_xor_64(r, d)));
            }
            sparse_gqa_qk<KvCacheStorage::BFloat16>(score[n], kf[cur], qf[k]);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            common::store_vec(&shared.score[warp][n][lane],
                              make_float4(score[n][0], score[n][1], score[n][2], score[n][3]));
        }
        common::cp_wait<0>();
        __syncthreads();
        if (start + N < high) {
            stage.template operator()<true>(start + N, next_buf);
            common::cp_commit();
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float4 peer = common::load_vec<float4>(&shared.score[warp ^ 1][n][lane]);
            score[n][0] += peer.x;
            score[n][1] += peer.y;
            score[n][2] += peer.z;
            score[n][3] += peer.w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(shared.mask[buf][r / 4] & (1u << (8 * (r % 4) + q_local))))
                    score[n][j] = -CUDART_INF_F;
            }
        }
        float alpha[2];
        unsigned pf[4][2];
        compact_probabilities(score, state, alpha, pf, start, end - 1);
        const auto* vs = shared.kv + N * 256;
        unsigned vf[2][4];
        {
            const int r = (lane & 7) + (lane >> 4) * 8;
            const int d = (slice * 8) * 16 + ((lane >> 3) & 1) * 8;
            common::ldmatrix_x4_t(
                vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
        }
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
        for (int step = 0; step < 32; ++step) {
            const int k = step >> 3, n = step & 7;
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 1 < 32) {
                const int nk = (step + 1) >> 3, nn = (step + 1) & 7;
                const int r = nk * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = (slice * 8 + nn) * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
            }
            common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[cur][0], vf[cur][1],
                            vf[cur][2], vf[cur][3], pf[k][0], pf[k][1]);
        }
    }
    __syncthreads();
    if (a.numerator) {
        if (!live) return;
        for (int j = 0; j < 2; ++j) {
            const auto row  = a.partial_row(q, blockIdx.y, head * 8 + lid * 2 + j);
            const float sum = sparse_gqa_key_sum(state[j].sum);
            if (slice == 0 && !gid) {
                a.maximum[row] = state[j].maximum * (common::kLog2E / 16);
                a.sum[row]     = sum;
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float value = acc[n][j + h * 2];
                    const float next  = __shfl_xor_sync(~0u, value, 4);
                    if (!(gid & 1))
                        common::store_vec(a.numerator + row * 256 + (slice * 8 + n) * 16 + h * 8 +
                                              gid,
                                          make_float2(value, next));
                }
            }
        }
        return;
    }
    if (q_local >= packed) return;
    if (!live) {
        for (int i = slice * 32 + lane; i < 8 * 128; i += 64)
            reinterpret_cast<unsigned*>(a.out + (q * 16 + head * 8) * 256)[i] = 0;
        return;
    }
    const float inv[2] = {__frcp_rn(sparse_gqa_key_sum(state[0].sum)),
                          __frcp_rn(sparse_gqa_key_sum(state[1].sum))};
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j] * inv[j % 2];
            const float y = __shfl_xor_sync(~0u, x, 4);
            if (!(gid & 1))
                sparse_gqa_store(a, q, head * 8 + lid * 2 + j % 2,
                                 (slice * 8 + n) * 16 + gid + j / 2 * 8, x, y);
        }
    }
}

struct UnionSub4Shared {
    static constexpr int rows = 32;

    union {
        alignas(16) std::uint16_t kv[2 * rows * 256];
        unsigned short queries[4 * 8 * 256];
    };

    float4 score[8][2][32];
    std::int64_t key_addr[2][rows / 4];
    std::int64_t value_addr[2][rows / 4];
    unsigned mask[2][rows / 4];
};

// Four adjacent queries share one N=32 BF16 KV tile using two D-warps per query
// (8 warps/CTA, ~40.3 KiB SMEM -> 2 CTAs/SM, zero register spills, 2 barriers/tile on GB10).
template <bool Vector, bool Ragged>
__launch_bounds__(256, 2) __global__ void qsa_shared_kv_sub4(
    const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries) {
    using Shared    = UnionSub4Shared;
    constexpr int N = Shared::rows;
    extern __shared__ __align__(16) unsigned char storage[];
    auto& shared    = *reinterpret_cast<Shared*>(storage);
    const int slot  = int(gridDim.x) - 1 - int(blockIdx.x);
    const int group = slot >> 1, half = slot & 1, head = blockIdx.z;
    const auto& tile = a.union_tiles[group];
    if (tile.count != Tile::sub4) return;
    const int count = tile.sub_count[half];
    if (count < 0) return;

    const int group_start  = a.union_start(group);
    const int group_packed = min(8, a.union_rows() ? a.tokens - group_start % a.tokens
                                                   : queries - group_start);
    const int packed       = min(4, max(0, group_packed - half * 4));
    if (packed <= 0) return;
    const auto first          = a.begin + group_start + half * 4;
    const auto last           = a.packet_end(first, packed);
    const int lane            = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gid             = lane >> 2, lid = lane & 3;
    const int q_local         = warp >> 1, slice = warp & 1;
    const auto q              = first + q_local;
    const unsigned sub_active = (tile.live >> (half * 4)) & 0xfu;
    const bool live           = q < last && ((sub_active >> q_local) & 1u);
    const int end             = count * 4;
    const auto* blocks        = tile.blocks + half * Tile::capacity;

    sparse_gqa_prepare_query<KvCacheStorage::BFloat16, 8, 4, 8>(a, first, last, head,
                                                                shared.queries, sub_active);
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = q_local * 8 + (lane & 7);
        const int d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        common::ldmatrix_x2(
            qf[k][0], qf[k][1],
            common::smem_addr(shared.queries + r * 256 + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();

    const auto fill_address = [&](int start, int buf) {
        const int i = threadIdx.x;
        if (i < N / 4 && start + 4 * i < end) {
            const auto block    = blocks[start / 4 + i];
            const int id        = block.id;
            shared.mask[buf][i] = block.membership;
            const auto page =
                a.tables[std::int64_t(a.table_row(first)) * a.table_stride + id / 16];
            const int row           = (id % 16) * 4;
            shared.key_addr[buf][i] = page + row * a.key.row + head * a.key.head;
            shared.value_addr[buf][i] = page + row * a.value.row + head * a.value.head;
        } else if (i < N / 4) {
            shared.mask[buf][i] = 0;
        }
    };
    const auto stage = [&]<bool Key>(int start, int buf) {
        const auto plane   = Key ? a.key : a.value;
        const auto* addrs  = Key ? shared.key_addr[buf] : shared.value_addr[buf];
        auto* dst_base     = shared.kv + (Key ? 0 : N * 256);
#pragma unroll 1
        for (int i = threadIdx.x; i < N * 32; i += 256) {
            const int row = i / 32, d = (i % 32) * 8;
            auto* dst = dst_base + row * 256 + common::swizzle_xor_64(row, d);
            if (start + row >= end || !((shared.mask[buf][row / 4] >> ((row % 4) * 8)) & 0xffu))
                common::store_vec(dst, make_int4(0, 0, 0, 0));
            else {
                const auto* src = plane.data + addrs[row / 4] + (row % 4) * plane.row;
                sparse_gqa_copy_16<Vector, 512>(dst, src, 2 * d);
            }
        }
    };

    float acc[8][4]{};
    OnlineSoftmaxRow state[2];
    const int tiles = (end + N - 1) / N;
    const int low   = int(blockIdx.y) * tiles / a.splits * N;
    const int high  = min(end, (int(blockIdx.y) + 1) * tiles / a.splits * N);
    if (low < high) {
        const int buf = (low / N) & 1;
        fill_address(low, buf);
        __syncthreads();
        stage.template operator()<true>(low, buf);
        common::cp_commit();
    }
    for (int start = low; start < high; start += N) {
        const int buf      = (start / N) & 1;
        const int next_buf = buf ^ 1;
        common::cp_wait<0>();
        __syncthreads();
        stage.template operator()<false>(start, buf);
        common::cp_commit();
        if (start + N < high) fill_address(start + N, next_buf);
        float score[2][4]{};
        unsigned kf[2][4];
        {
            const int r = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = (slice * 8) * 16 + (lane >> 4) * 8;
            common::ldmatrix_x4(
                kf[0][0], kf[0][1], kf[0][2], kf[0][3],
                common::smem_addr(shared.kv + r * 256 + common::swizzle_xor_64(r, d)));
        }
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int k = step >> 1, n = step & 1;
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 1 < 16) {
                const int nk = (step + 1) >> 1, nn = (step + 1) & 1;
                const int r = nn * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = (slice * 8 + nk) * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(
                    kf[nxt][0], kf[nxt][1], kf[nxt][2], kf[nxt][3],
                    common::smem_addr(shared.kv + r * 256 + common::swizzle_xor_64(r, d)));
            }
            sparse_gqa_qk<KvCacheStorage::BFloat16>(score[n], kf[cur], qf[k]);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            common::store_vec(&shared.score[warp][n][lane],
                              make_float4(score[n][0], score[n][1], score[n][2], score[n][3]));
        }
        common::cp_wait<0>();
        __syncthreads();
        if (start + N < high) {
            stage.template operator()<true>(start + N, next_buf);
            common::cp_commit();
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float4 peer = common::load_vec<float4>(&shared.score[warp ^ 1][n][lane]);
            score[n][0] += peer.x;
            score[n][1] += peer.y;
            score[n][2] += peer.z;
            score[n][3] += peer.w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(shared.mask[buf][r / 4] & (1u << (8 * (r % 4) + q_local))))
                    score[n][j] = -CUDART_INF_F;
            }
        }
        float alpha[2];
        unsigned pf[2][2];
        compact_probabilities(score, state, alpha, pf, start, end - 1);
        const auto* vs = shared.kv + N * 256;
        unsigned vf[2][4];
        {
            const int r = (lane & 7) + (lane >> 4) * 8;
            const int d = (slice * 8) * 16 + ((lane >> 3) & 1) * 8;
            common::ldmatrix_x4_t(
                vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
        }
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int k = step >> 3, n = step & 7;
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 1 < 16) {
                const int nk = (step + 1) >> 3, nn = (step + 1) & 7;
                const int r = nk * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = (slice * 8 + nn) * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
            }
            common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[cur][0], vf[cur][1],
                            vf[cur][2], vf[cur][3], pf[k][0], pf[k][1]);
        }
    }
    __syncthreads();
    if (a.numerator) {
        if (!live) return;
        for (int j = 0; j < 2; ++j) {
            const auto row  = a.partial_row(q, blockIdx.y, head * 8 + lid * 2 + j);
            const float sum = sparse_gqa_key_sum(state[j].sum);
            if (slice == 0 && !gid) {
                a.maximum[row] = state[j].maximum * (common::kLog2E / 16);
                a.sum[row]     = sum;
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float value = acc[n][j + h * 2];
                    const float next  = __shfl_xor_sync(~0u, value, 4);
                    if (!(gid & 1))
                        common::store_vec(a.numerator + row * 256 + (slice * 8 + n) * 16 + h * 8 +
                                              gid,
                                          make_float2(value, next));
                }
            }
        }
        return;
    }
    if (q_local >= packed) return;
    if (!live) {
        for (int i = slice * 32 + lane; i < 8 * 128; i += 64)
            reinterpret_cast<unsigned*>(a.out + (q * 16 + head * 8) * 256)[i] = 0;
        return;
    }
    const float inv[2] = {__frcp_rn(sparse_gqa_key_sum(state[0].sum)),
                          __frcp_rn(sparse_gqa_key_sum(state[1].sum))};
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j] * inv[j % 2];
            const float y = __shfl_xor_sync(~0u, x, 4);
            if (!(gid & 1))
                sparse_gqa_store(a, q, head * 8 + lid * 2 + j % 2,
                                 (slice * 8 + n) * 16 + gid + j / 2 * 8, x, y);
        }
    }
}
#endif

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_split_d_fallback(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                             CudaExecutionView execution) {
    constexpr auto load =
        kSparseQuantized<Storage> ? SparseGqaLoad::Aliased : SparseGqaLoad::Direct;
    constexpr auto tile      = sparse_gqa_fallback_tile(Storage);
    constexpr bool reuse_key = kSparseQuantized<Storage> && tile.rows == 64;
    constexpr auto kernel =
        sparse_gqa_split_d_kernel<Storage, tile.rows, tile.warps, load, tile.min_blocks, Ragged,
                                  reuse_key, Vector, true>;
    constexpr int bytes =
        sizeof(SparseGqaSplitDStorage<Storage, tile.rows, tile.warps, load, reuse_key>);
    const int shared = common::prepare_shared<bytes, kernel, true>();
    // Keep one KV head's pages resident across neighboring query CTAs.
    kernel<<<dim3(queries, a.splits, a.kv_heads), tile.warps * 32, shared, execution.stream()>>>(
        a, false);
}

} // namespace

template <KvCacheStorage Storage, bool Vector, bool Ragged>
void launch_block_union(SparseGqaKernelArguments<EightHeadGeometry, Ragged> a, int queries,
                        CudaExecutionView execution) {
    const int groups = a.union_rows() ? a.batch * sparse_gqa_union_groups(a.tokens)
                                      : sparse_gqa_union_groups(queries);
    // Short, low-overlap FP4-value groups recoup the per-query fallback cost
    // before the descriptor fills. Larger grids amortize the wider union.
    const int limit = kSparseRotatedValue<Storage> && queries <= 512 ? 768 : Tile::capacity;
    constexpr bool enable_sub4 = NINFER_TARGET_SPARK && Storage == KvCacheStorage::BFloat16;
    classify_tiles<<<groups, 256, 0, execution.stream()>>>(a, queries, limit, enable_sub4);
    const auto submit = [&]<bool Dense>() {
        constexpr int warps   = Dense ? 16 : 8;
        constexpr auto kernel = qsa_shared_kv<Dense, Storage, Vector, Ragged>;
        constexpr int bytes   = sizeof(UnionShared<Storage, warps>);
        const int shared      = common::prepare_shared<bytes, kernel, true>();
        kernel<<<dim3(groups, a.splits, 2), warps * 32, shared, execution.stream()>>>(a, queries);
    };
    submit.template operator()<true>();
#if NINFER_TARGET_SPARK
    if constexpr (Storage == KvCacheStorage::BFloat16) {
        {
            constexpr auto kernel = qsa_shared_kv_union8_spark<Vector, Ragged>;
            constexpr int bytes   = sizeof(Union8SparkShared);
            const int shared      = common::prepare_shared<bytes, kernel, true>();
            kernel<<<dim3(groups, a.splits, 2), 512, shared, execution.stream()>>>(a, queries);
        }
        {
            constexpr auto kernel = qsa_shared_kv_sub4<Vector, Ragged>;
            constexpr int bytes   = sizeof(UnionSub4Shared);
            const int shared      = common::prepare_shared<bytes, kernel, true>();
            kernel<<<dim3(groups * 2, a.splits, 2), 256, shared, execution.stream()>>>(a, queries);
        }
    } else {
        submit.template operator()<false>();
    }
#else
    submit.template operator()<false>();
#endif
    launch_split_d_fallback<Storage, Vector>(a, queries, execution);
    if (a.numerator)
        sparse_gqa_merge_warp_kernel<Storage, 4, false, true>
            <<<queries * 4, 128, 0, execution.stream()>>>(a);
}

#define INSTANTIATE(S, V, R)                                                                       \
    template void launch_block_union<KvCacheStorage::S, V, R>(                                     \
        SparseGqaKernelArguments<EightHeadGeometry, R>, int, CudaExecutionView)
#define CODEC(S)                                                                                   \
    INSTANTIATE(S, true, true);                                                                    \
    INSTANTIATE(S, true, false);                                                                   \
    INSTANTIATE(S, false, true);                                                                   \
    INSTANTIATE(S, false, false)
CODEC(BFloat16);
CODEC(Fp8E4m3fnGroup128Ue8m0);
#if !NINFER_TARGET_SPARK
CODEC(Int8Group64);
CODEC(Nvfp4Group16);
CODEC(Fp8KeyNvfp4Value);
#endif
#undef CODEC
#undef INSTANTIATE
} // namespace ninfer::ops::detail::qsa
