#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/recurrent_io.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/packed.cuh"

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace register_direct {
// TF32 MMA A registers are ordered by lane, row half and even/odd inner
// coordinate. Recurrence can load all four words for a lane in one transaction.
__device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

struct PrepareShared {
    QkChunk qk;
    float query_scale[kChunkSize], key_scale[kChunkSize];
    float kk[kChunkSize * kChunkSize];
    float qk_dot[kChunkSize * kChunkSize];
    float prefix[2][kChunkSize];
    float beta[2][kChunkSize];
    float lower[2][kChunkSize * kChunkSize];
};

struct MixedChunks : PackedChunks {
    HeadMap heads;
    unsigned short_tasks;
};

template <bool Normalize, class StateT>
__device__ void short_recurrence(RecurrenceOperands args, const MixedChunks& packed, int work) {
    constexpr int warps = 8, values_per_block = warps * kDvPerWarp;
    constexpr int stripes = kStateDim / values_per_block;
    const int group       = args.value_heads / args.qk_heads;
    const int index       = work / (group * stripes);
    if (index >= packed.segments.count - packed.chunked_segments) return;
    const int s    = packed.inline_index[kInlineSeqs - 1 - index].segment;
    const int len  = packed.segments.lengths[s];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = work % stripes;
    const unsigned qh = blockIdx.x, head = qh * group + (work / stripes) % group;
    const RecurrentCoordinates coord{lane,
                                     warp,
                                     0,
                                     0,
                                     tile,
                                     head,
                                     qh,
                                     unsigned(tile * values_per_block + warp * kDvPerWarp),
                                     unsigned(lane * kQkPerLane)};
    const auto access =
        ragged_access<StateT>(args, packed.heads, s, packed.segments.cu_seqlens[s], len);
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<Normalize, OutputEffects>(state, access, coord, len);
    store_state_tile(state, access.state_write_base(coord), coord);
}

template <bool Normalize, class... Metadata>
__global__ __launch_bounds__(256,
                             2) void prepare_kernel(RecurrenceOperands args,
                                                    QkChunk* __restrict__ qk_workspace,
                                                    ControlChunk* __restrict__ control_workspace,
                                                    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    int qh, chunk, start, length;
    int packed_chunks = 0;
    if constexpr (Packed) {
        const auto& packed = (..., metadata);
        unsigned c         = blockIdx.y + blockIdx.z * gridDim.y;
        if constexpr (requires { packed.short_tasks; }) {
            // Schedule the short state traffic first so the long segments' packets
            // are freshly written when the recurrence kernel starts.
            if (c < packed.short_tasks) {
                if (args.state_dtype == DType::BF16)
                    short_recurrence<Normalize, __nv_bfloat16>(args, packed, c);
                else
                    short_recurrence<Normalize, float>(args, packed, c);
                return;
            }
            c -= packed.short_tasks;
        }
        if (c >= static_cast<unsigned>(packed.total_chunks)) return;
        const auto [s, first] = sequence_for_chunk(packed.index(), packed.chunked_segments, int(c));
        const int local_start = (int(c) - first) * kChunkSize;
        qh                    = blockIdx.x;
        chunk                 = c;
        start                 = packed.segments.cu_seqlens[s] + local_start;
        length                = min(kChunkSize, packed.segments.lengths[s] - local_start);
        packed_chunks         = packed.total_chunks;
    } else {
        qh     = blockIdx.x % args.qk_heads;
        chunk  = blockIdx.x / args.qk_heads;
        start  = chunk * kChunkSize;
        length = min(kChunkSize, args.tokens - start);
    }
    const int group = args.value_heads / args.qk_heads;
    static_assert(kChunkSize == 16);
    const int row = tid / 16, col = (tid % 16) * 8;
    const auto qo =
        (static_cast<std::int64_t>(start + (Packed && row >= length ? 0 : row)) * args.qk_heads +
         qh) *
        kStateDim;

    float q[8]{}, k[8]{};
    if (row < length) {
        const uint4 qp = common::load_vec<uint4>(args.q + qo + col);
        const uint4 kp = common::load_vec<uint4>(args.k + qo + col);
        const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __bfloat162float(qb[i]);
            k[i] = __bfloat162float(kb[i]);
        }
    }
    if constexpr (Normalize) {
        float qs = 0, ks = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = common::warp_sum<16>(qs);
        ks             = common::warp_sum<16>(ks);
        const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
        // A power-of-two rescale keeps each BF16 significand. Apply the
        // remaining mantissa to the dot products in FP32. Rounding each
        // normalized coordinate separately loses accuracy on short prefixes.
        const auto pow2 = [](float inv) {
            return __uint_as_float(__float_as_uint(inv) & 0x7f800000U);
        };
        const auto mantissa = [](float inv) {
            return __uint_as_float((__float_as_uint(inv) & 0x007fffffU) | 0x3f800000U);
        };
        if (col == 0) {
            sm.query_scale[row] = mantissa(qi);
            sm.key_scale[row]   = mantissa(ki);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= pow2(qi);
            k[i] *= pow2(ki);
        }
    } else if (col == 0) {
        sm.query_scale[row] = 1.F;
        sm.key_scale[row]   = 1.F;
    }
    uint4 qv, kv;
    auto* qw = reinterpret_cast<unsigned*>(&qv);
    auto* kw = reinterpret_cast<unsigned*>(&kv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qw[i] = common::pack_bf16x2(q[2 * i], q[2 * i + 1]);
        kw[i] = common::pack_bf16x2(k[2 * i], k[2 * i + 1]);
    }
    const int chunks = Packed ? packed_chunks : chunk_count(args.tokens);
    auto& packet     = qk_workspace[std::int64_t(qh) * chunks + chunk];
    const int idx    = vector_index(row, col);
    common::store_vec(sm.qk.q + idx, qv);
    common::store_vec(sm.qk.k + idx, kv);
    common::store_vec(packet.q + idx, qv);
    common::store_vec(packet.k + idx, kv);
    __syncthreads();
    // Form the two Gram matrices once per Q/K head, before applying any value-head gates.
    constexpr int tiles = kChunkSize / 16 * (kChunkSize / 8);
    for (int tile = tid / 32; tile < 2 * tiles; tile += 8) {
        const bool query = tile >= tiles;
        const int r0     = (tile % tiles) / (kChunkSize / 8) * 16;
        const int c0     = (tile % (kChunkSize / 8)) * 8;
        const auto* left = query ? sm.qk.q : sm.qk.k;
        float acc[4]{};
#pragma unroll
        for (int k = 0; k < kStateDim; k += 16) {
            unsigned af[4], bf[2];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(left + vector_index(r0 + (lane & 15), k + (lane >> 4) * 8)));
            common::ldmatrix_x2(
                bf[0], bf[1],
                common::smem_addr(sm.qk.k +
                                  vector_index(c0 + (lane & 7), k + ((lane >> 3) & 1) * 8)));
            common::mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bf[0],
                             bf[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0 + lane / 4 + (i / 2) * 8, c = c0 + (lane & 3) * 2 + i % 2;
            (query ? sm.qk_dot : sm.kk)[r * kChunkSize + c] =
                acc[i] * (query ? sm.query_scale[r] : sm.key_scale[r]) * sm.key_scale[c];
        }
    }
    const int h = tid / 128, lt = tid % 128;
    for (std::int64_t base = qh * group; base < (qh + 1) * group; base += 2) {
        const auto head = base + h;
        const bool live = head < (qh + 1) * group;
        auto* control   = control_workspace + std::int64_t(live ? head : base) * chunks + chunk;
        if (live && lt < kChunkSize) {
            const auto off = std::int64_t(start + (lt < length ? lt : 0)) * args.value_heads + head;
            float gate     = lt < length ? args.g[off] : 0.F;
            sm.beta[h][lt] = lt < length ? args.beta[off] : 0.F;
#pragma unroll
            for (int stride = 1; stride < 16; stride *= 2) {
                const auto prev = __shfl_up_sync(0xffff, gate, stride, 16);
                if (lt >= stride) gate += prev;
            }
            sm.prefix[h][lt]          = gate;
            const float prefix        = common::exp2_approx(gate * common::kLog2E);
            control->prefix[lt]       = prefix;
            control->key_prefix[lt]   = prefix * sm.key_scale[lt];
            control->query_prefix[lt] = prefix * sm.query_scale[lt];
            const auto last           = __shfl_sync(0xffff, gate, 15, 16);
            control->suffix[lt] =
                common::exp2_approx((last - gate) * common::kLog2E) * sm.key_scale[lt];
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int r = lt / 16 + n * 8, c = lt % 16;
                const float decay =
                    r >= c
                        ? common::exp2_approx((sm.prefix[h][r] - sm.prefix[h][c]) * common::kLog2E)
                        : 0.F;
                sm.lower[h][r * 16 + c] = r > c ? sm.beta[h][r] * sm.kk[r * 16 + c] * decay : 0.F;
                control->mqk[control_fragment_index(r, c)] = sm.qk_dot[r * 16 + c] * decay;
            }
        }
        __syncthreads();
        if (live) {
            const int c = lt % 16;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int r = lt / 16 + n * 8;
                float v     = float(c == r);
                for (int j = r; j > 0; --j) {
                    const float coeff = __shfl_sync(0xffffU << (lane & 16), v, j, 16);
                    v                 = fmaf(-coeff, sm.lower[h][j * 16 + c], v);
                }
                control->solve[control_fragment_index(r, c)] = v * sm.beta[h][c];
            }
        }
        __syncthreads();
    }
}

} // namespace register_direct
} // namespace ninfer::ops::detail::gated_delta_net::chunked
