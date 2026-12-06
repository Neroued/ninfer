#pragma once

#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/launch.h"

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace register_direct {
template <int DV>
inline constexpr int kThreads = (DV / 8 + 1) * 32;

__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    common::ldmatrix_x4(a[0], a[1], a[2], a[3],
                        common::smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                           k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16* p, int key, int lane,
                                                       unsigned (&a)[4]) {
    common::ldmatrix_x4_t(a[0], a[1], a[2], a[3],
                          common::smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8,
                                                             key + ((lane >> 3) & 1) * 8)));
}

__device__ unsigned transpose_word(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(v) : "r"(pair));
    return v;
}

__device__ __forceinline__ unsigned transposed_pair(float x, float y) {
    return transpose_word(common::pack_bf16x2(x, y));
}

// Transpose the two 16-bit halves independently to preserve FP32 residuals
// on their way from an accumulator to the two TF32 B registers.
__device__ void transpose_fp32(float x, float y, unsigned& lo, unsigned& hi) {
    auto a = __float_as_uint(x), b = __float_as_uint(y);
    auto low  = transpose_word(__byte_perm(a, b, 0x5410)),
         high = transpose_word(__byte_perm(a, b, 0x7632));
    lo        = __byte_perm(low, high, 0x5410);
    hi        = __byte_perm(low, high, 0x7632);
}

__device__ void warp_product(float (&c)[4], const float (&v)[4], const float* matrix, int lane) {
    unsigned b[4];
    transpose_fp32(v[0], v[1], b[0], b[1]);
    transpose_fp32(v[2], v[3], b[2], b[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 a = common::load_vec<uint4>(matrix + (k * 32 + lane) * 4);
        common::mma_tf32_bits(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b[2 * k], b[2 * k + 1]);
    }
}

constexpr int kStages = NINFER_TARGET_SPARK ? 3 : 4;

template <int DV>
struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk qk;
        ControlChunk control;
        __nv_bfloat16 value[kChunkSize * DV];
    } stage[kStages];

    std::uint64_t full[kStages], empty[kStages];
};

struct SegmentPackets {
    const QkChunk* qk;
    const ControlChunk* control;
};

template <int DV>
__device__ __forceinline__ void
load_stage(typename RecurrenceShared<DV>::Stage& stage, const RecurrenceOperands& args, int head,
           int value_start, int chunk, int tid, SegmentPackets packets) {
    const auto* qk_src = reinterpret_cast<const uint4*>(packets.qk + chunk);
    auto* qk_dst       = reinterpret_cast<uint4*>(&stage.qk);
#pragma unroll
    for (int i = tid; i < sizeof(QkChunk) / 16; i += 32)
        common::cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(packets.control + chunk);
    auto* ctrl_dst       = reinterpret_cast<uint4*>(&stage.control);
#pragma unroll
    for (int i = tid; i < sizeof(ControlChunk) / 16; i += 32)
        common::cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = kChunkSize * DV / 8;
#pragma unroll
    for (int i = tid; i < vectors; i += 32) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        common::cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off,
                                              token < args.tokens ? 16 : 0);
    }
}

__device__ __forceinline__ void store_output(const RecurrenceOperands& args, float (&acc)[4],
                                             int chunk, int head, int value_start, int n,
                                             int lane) {
    const int row = lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        common::store_vec(args.out + o0,
                          __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        common::store_vec(args.out + o0 +
                              static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                          __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

template <int DV, class StateT>
__device__ __forceinline__ void consume(RecurrenceShared<DV>& sm, const RecurrenceOperands& args,
                                        int head, int value_start, int chunks, int warp, int lane) {
    const int g = lane / 4, t = lane & 3;
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const auto source_base =
        state_base + (args.source_offset ? *args.source_offset / std::int64_t(sizeof(StateT)) : 0);
    const auto destination_base =
        state_base +
        (args.destination_offset ? *args.destination_offset / std::int64_t(sizeof(StateT)) : 0);
    const auto* state_in = static_cast<const StateT*>(args.state_in);
    auto* state_out      = static_cast<StateT*>(args.state_out);


    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[kStateDim / 16][4];
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int key   = mi * 16 + g;
        const int value = value_start + warp * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state[mi][i] = common::load_state_scalar(state_in + source_base +
                                                     (value + i % 2) * kStateDim + key + i / 2 * 8);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kStages;
        common::cta_mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
        const auto& stage = sm.stage[slot];
        const auto& p     = stage.control;
        float prediction[4]{}, history[4]{};
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            const int key = mi * 16;
            unsigned k[4], q[4];
            load_vector_bf16_a(stage.qk.k, key, lane, k);
            load_vector_bf16_a(stage.qk.q, key, lane, q);
            const auto& st    = state[mi];
            const unsigned b0 = transposed_pair(st[0], st[1]), b1 = transposed_pair(st[2], st[3]);
            common::mma_bf16(prediction[0], prediction[1], prediction[2], prediction[3], k[0], k[1],
                             k[2], k[3], b0, b1);
            common::mma_bf16(history[0], history[1], history[2], history[3], q[0], q[1], q[2], q[3],
                             b0, b1);
        }
        // The warp owns all 128 keys of its eight value columns. Both
        // triangular products consume transposed accumulator pairs directly.
        const int col = warp * 8 + 2 * t;
        const float2 v0 =
            __bfloat1622float2(common::load_vec<__nv_bfloat162>(stage.value + g * DV + col));
        const float2 v1 =
            __bfloat1622float2(common::load_vec<__nv_bfloat162>(stage.value + (g + 8) * DV + col));
        float r[4]{v0.x - p.key_prefix[g] * prediction[0], v0.y - p.key_prefix[g] * prediction[1],
                   v1.x - p.key_prefix[g + 8] * prediction[2],
                   v1.y - p.key_prefix[g + 8] * prediction[3]};
        float delta[4]{};
        warp_product(delta, r, p.solve, lane);
        history[0] *= p.query_prefix[g];
        history[1] *= p.query_prefix[g];
        history[2] *= p.query_prefix[g + 8];
        history[3] *= p.query_prefix[g + 8];
        warp_product(history, delta, p.mqk, lane);
        store_output(args, history, chunk, head, value_start, warp, lane);
        const unsigned d0 = transposed_pair(delta[0] * p.suffix[g], delta[1] * p.suffix[g]);
        const unsigned d1 = transposed_pair(delta[2] * p.suffix[g + 8], delta[3] * p.suffix[g + 8]);
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            auto& st = state[mi];
#pragma unroll
            for (int i = 0; i < 4; ++i) st[i] *= p.prefix[kChunkSize - 1];
            unsigned af[4];
            load_transposed_bf16_a(stage.qk.k, mi * 16, lane, af);
            common::mma_bf16(st[0], st[1], st[2], st[3], af[0], af[1], af[2], af[3], d0, d1);
        }
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int value = value_start + warp * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            common::store_state_scalar(state_out + destination_base + (value + i % 2) * kStateDim +
                                           mi * 16 + g + i / 2 * 8,
                                       state[mi][i]);
    }
}

template <int DV, class StateT, class... Metadata>
__global__ __launch_bounds__(kThreads<DV>, (DV >= 32 ? 2 : 4)) void chunk_recurrence_kernel(
    RecurrenceOperands base_args, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace,
    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed   = sizeof...(Metadata) != 0;
    constexpr int consumers = DV / 8;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const PackedChunks* packed = nullptr;
    if constexpr (Packed) packed = &(..., metadata);
    unsigned i = Packed ? blockIdx.y : 0;
    do {
        auto args = base_args;
        int head, value_start, chunks;
        SegmentPackets packets{};
        if constexpr (Packed) {
            constexpr int stripes = kStateDim / DV;
            head                  = gridDim.z == 1 ? blockIdx.x / stripes : blockIdx.x;
            value_start           = (gridDim.z == 1 ? blockIdx.x % stripes : blockIdx.z) * DV;
            const auto* index     = packed->index();
            const auto [s, first] = index[i];
            const auto start      = static_cast<std::int64_t>(packed->segments.cu_seqlens[s]) *
                               args.value_heads * kStateDim;
            // Use segment-local tokens in load_stage and store_output, including their padding
            // predicates. Rebase the shared packets independently of the physical token rows.
            args.v += start;
            args.out += start;
            args.tokens = packed->segments.lengths[s];
            args.source_offset += s;
            args.destination_offset += s;
            const int end =
                i + 1 < packed->chunked_segments ? index[i + 1].first_chunk : packed->total_chunks;
            chunks       = end - first;
            const int qh = head / (args.value_heads / args.qk_heads);
            packets = {qk_workspace + static_cast<std::int64_t>(qh) * packed->total_chunks + first,
                       control_workspace + static_cast<std::int64_t>(head) * packed->total_chunks +
                           first};
        } else {
            head         = blockIdx.x / (kStateDim / DV);
            value_start  = blockIdx.x % (kStateDim / DV) * DV;
            chunks       = chunk_count(args.tokens);
            const int qh = head / (args.value_heads / args.qk_heads);
            packets      = {qk_workspace + std::int64_t(qh) * chunks,
                            control_workspace + std::int64_t(head) * chunks};
        }
        if (!tid) {
            for (int j = 0; j < kStages; ++j) {
                common::cta_mbarrier_init(&sm.full[j], 32);
                common::cta_mbarrier_init(&sm.empty[j], consumers);
            }
            common::cta_mbarrier_fence_init();
        }
        __syncthreads();
        // One warp produces packets. Each consumer owns all keys of eight
        // value columns, so both state projections and their solves stay warp-local.
        if (warp == consumers) {
            for (int chunk = 0; chunk < chunks; ++chunk) {
                const int slot = chunk % kStages;
                if (chunk >= kStages)
                    common::cta_mbarrier_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
                load_stage<DV>(sm.stage[slot], args, head, value_start, chunk, lane, packets);
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(
                                 common::smem_addr(&sm.full[slot]))
                             : "memory");
            }
        } else {
            consume<DV, StateT>(sm, args, head, value_start, chunks, warp, lane);
        }
        __syncthreads();
        if constexpr (Packed) i += gridDim.y;
    } while (Packed && i < packed->chunked_segments);
}

} // namespace register_direct
} // namespace ninfer::ops::detail::gated_delta_net::chunked
