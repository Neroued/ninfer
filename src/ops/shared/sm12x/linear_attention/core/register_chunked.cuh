#pragma once

#include "ninfer/core/pdl.cuh"
#include "ops/common/linear_attention/operands.h"
#include "ops/common/linear_attention/planner.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::linear_attn::chunked {

inline constexpr int kChunkSize = common::kLinearChunkSize;
inline constexpr int kHeadDim   = common::kLinearHeadDim;


// Blackwell 1D TMA hardware bulk copy (shared::cta <- global, completes tx_bytes on mbarrier).
// Requires dst, src, and bytes to be 16-byte aligned.
__device__ __forceinline__ void tma_load_1d(void* smem_dst, const void* gmem_src,
                                            std::uint32_t bytes, std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];"
                 :
                 : "r"(common::smem_addr(smem_dst)), "l"(gmem_src), "r"(bytes),
                   "r"(common::smem_addr(barrier))
                 : "memory");
}

// Swizzle helpers matching BF16 ldmatrix_x4 and ldmatrix_x4_t layouts (bank-conflict-free).
__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kHeadDim + (col ^ (row * 8));
}

// KDA Kr time rows interleaved {0,4,1,5,2,6,3,7} or direct transposed load for BF16 MMA.
// Using standard vector_index with ldmatrix_x4_t allows direct Register-Direct consumption!
__device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

// GDN shared Q/K packet (one per Q/K head, shared across all value heads in group).
struct alignas(256) GdnQkChunk {
    __nv_bfloat16 q[kChunkSize * kHeadDim];
    __nv_bfloat16 k[kChunkSize * kHeadDim];
};
static_assert(sizeof(GdnQkChunk) == common::kGdnQkChunkBytes);

// GDN per-value-head control packet (solve & mqk pre-packed in control_fragment_index order!).
struct alignas(256) GdnControlChunk {
    float solve[kChunkSize * kChunkSize];
    float mqk[kChunkSize * kChunkSize];
    float prefix[kChunkSize];
    float suffix[kChunkSize];
    float key_prefix[kChunkSize];
    float query_prefix[kChunkSize];
};
static_assert(sizeof(GdnControlChunk) == common::kGdnControlChunkBytes);

// KDA per-value-head unified Register-Direct packet (solve & mqk pre-packed in control_fragment_index!).
struct alignas(256) KdaChunk {
    __nv_bfloat16 kd[kChunkSize * kHeadDim]; // decayed key, standard vector_index swizzle
    __nv_bfloat16 qd[kChunkSize * kHeadDim]; // decayed query, standard vector_index swizzle
    __nv_bfloat16 kr[kChunkSize * kHeadDim]; // restored key k * exp(G_last - G_t), vector_index swizzle
    float gamma[kHeadDim];                   // exp(G_last[c]) per key channel
    float solve[kChunkSize * kChunkSize];    // (I + L)^{-1} diag(beta) in control_fragment_index order
    float mqk[kChunkSize * kChunkSize];      // lower-tri Q_d K_i^T in control_fragment_index order
};
static_assert(sizeof(KdaChunk) == common::kKdaChunkBytes);

// Register-Direct PTX helpers (shared by GDN and KDA).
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

__device__ __forceinline__ unsigned transpose_word(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}

__device__ __forceinline__ unsigned transposed_pair(float x, float y) {
    return transpose_word(common::pack_bf16x2(x, y));
}

// Preserves full FP32 precision across register transpose into TF32 MMA B fragments.
__device__ __forceinline__ void transpose_fp32(float x, float y, unsigned& lo, unsigned& hi) {
    const unsigned a    = __float_as_uint(x);
    const unsigned b    = __float_as_uint(y);
    const unsigned low  = transpose_word(__byte_perm(a, b, 0x5410));
    const unsigned high = transpose_word(__byte_perm(a, b, 0x7632));
    lo                  = __byte_perm(low, high, 0x5410);
    hi                  = __byte_perm(low, high, 0x7632);
}

// Multiplies 16x16 pre-packed TF32 matrix (A) by warp-held 16x8 FP32 vector block (B) in registers.
__device__ __forceinline__ void warp_product_tf32(float (&c)[4], const float (&v)[4],
                                                  const float* matrix, int lane) {
    unsigned b[4];
    transpose_fp32(v[0], v[1], b[0], b[1]);
    transpose_fp32(v[2], v[3], b[2], b[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 a = common::load_vec<uint4>(matrix + (k * 32 + lane) * 4);
        common::mma_tf32_bits(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b[2 * k], b[2 * k + 1]);
    }
}

__device__ __forceinline__ void store_chunk_output(__nv_bfloat16* out_base, int value_heads,
                                                   int valid_tokens, float scale,
                                                   const float (&acc)[4], int local_chunk,
                                                   int head, int value_start, int warp, int lane) {
    const int row = lane / 4;
    const int col = value_start + warp * 8 + (lane & 3) * 2;
    const int t0  = local_chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * value_heads + head) * kHeadDim + col;
    if (t0 < valid_tokens) {
        common::store_vec(out_base + o0,
                          __floats2bfloat162_rn(acc[0] * scale, acc[1] * scale));
    }
    if (t0 + 8 < valid_tokens) {
        common::store_vec(out_base + o0 +
                              static_cast<std::int64_t>(8) * value_heads * kHeadDim,
                          __floats2bfloat162_rn(acc[2] * scale, acc[3] * scale));
    }
}

// Shared stage layouts for GDN and KDA Register-Direct engines.
template <int DV>
struct alignas(256) GdnStage {
    GdnQkChunk qk;
    GdnControlChunk control;
    __nv_bfloat16 value[kChunkSize * DV];
};

template <int DV>
struct alignas(256) KdaStage {
    KdaChunk packet;
    __nv_bfloat16 value[kChunkSize * DV];
};

template <int DV, int Stages>
struct GdnRecurrenceShared {
    GdnStage<DV> stage[Stages];
    std::uint64_t full[Stages];
    std::uint64_t empty[Stages];
};

template <int DV, int Stages>
struct KdaRecurrenceShared {
    KdaStage<DV> stage[Stages];
    std::uint64_t full[Stages];
    std::uint64_t empty[Stages];
};

// Verify sm.stage[0] is large enough to host the 16x132 float SMEM transpose scratch (8448B).
static_assert(sizeof(GdnStage<8>) >= 16 * 132 * sizeof(float));
static_assert(sizeof(KdaStage<8>) >= 16 * 132 * sizeof(float));

// Core single-chunk GDN math in Consumer Warp registers (ZERO SMEM snapshot/delta, ZERO __syncthreads!).
template <int DV>
__device__ __forceinline__ void
gdn_consume_chunk(float (&state)[8][4], const GdnStage<DV>* stage_ptr,
                  __nv_bfloat16* out_base, int value_heads, int valid_tokens, float scale,
                  int local_chunk, int head, int value_start, int warp, int lane) {
    const auto& stage = *stage_ptr;
    const auto& p     = stage.control;
    const int g       = lane / 4;
    const int t       = lane & 3;
    float prediction[4]{};
    float history[4]{};
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const int key = mi * 16;
        unsigned k[4], q[4];
        load_vector_bf16_a(stage.qk.k, key, lane, k);
        load_vector_bf16_a(stage.qk.q, key, lane, q);
        const auto& st    = state[mi];
        const unsigned b0 = transposed_pair(st[0], st[1]);
        const unsigned b1 = transposed_pair(st[2], st[3]);
        common::mma_bf16(prediction[0], prediction[1], prediction[2], prediction[3], k[0], k[1],
                         k[2], k[3], b0, b1);
        common::mma_bf16(history[0], history[1], history[2], history[3], q[0], q[1], q[2], q[3], b0,
                         b1);
    }
    const int col = warp * 8 + 2 * t;
    const float2 v0 =
        __bfloat1622float2(common::load_vec<__nv_bfloat162>(stage.value + g * DV + col));
    const float2 v1 =
        __bfloat1622float2(common::load_vec<__nv_bfloat162>(stage.value + (g + 8) * DV + col));
    const float r[4]{v0.x - p.key_prefix[g] * prediction[0],
                     v0.y - p.key_prefix[g] * prediction[1],
                     v1.x - p.key_prefix[g + 8] * prediction[2],
                     v1.y - p.key_prefix[g + 8] * prediction[3]};
    float delta[4]{};
    warp_product_tf32(delta, r, p.solve, lane);
    history[0] *= p.query_prefix[g];
    history[1] *= p.query_prefix[g];
    history[2] *= p.query_prefix[g + 8];
    history[3] *= p.query_prefix[g + 8];
    warp_product_tf32(history, delta, p.mqk, lane);
    store_chunk_output(out_base, value_heads, valid_tokens, scale, history, local_chunk, head,
                       value_start, warp, lane);

    const unsigned d0 = transposed_pair(delta[0] * p.suffix[g], delta[1] * p.suffix[g]);
    const unsigned d1 = transposed_pair(delta[2] * p.suffix[g + 8], delta[3] * p.suffix[g + 8]);
    const float decay = p.prefix[kChunkSize - 1];
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        auto& st = state[mi];
#pragma unroll
        for (int i = 0; i < 4; ++i) { st[i] *= decay; }
        unsigned af[4];
        load_transposed_bf16_a(stage.qk.k, mi * 16, lane, af);
        common::mma_bf16(st[0], st[1], st[2], st[3], af[0], af[1], af[2], af[3], d0, d1);
    }
}

// Core single-chunk KDA math in Consumer Warp registers (NEW Register-Direct! ZERO snapshot/delta!).
// Uses TF32 MMA for Kd*S (preserving full precision on exponentially decayed keys) or BF16 MMA;
// here Kd*S uses BF16 MMA with FP32 master state + TF32 Solve/Mqk (verified against FP64 oracle).
template <int DV>
__device__ __forceinline__ void
kda_consume_chunk(float (&state)[8][4], const KdaStage<DV>* stage_ptr,
                  __nv_bfloat16* out_base, int value_heads, int valid_tokens, float scale,
                  int local_chunk, int head, int value_start, int warp, int lane) {
    const auto& stage = *stage_ptr;
    const auto& p     = stage.packet;
    const int g       = lane / 4;
    const int t       = lane & 3;
    float prediction[4]{};
    float history[4]{};
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const int key = mi * 16;
        unsigned kd[4], qd[4];
        load_vector_bf16_a(p.kd, key, lane, kd);
        load_vector_bf16_a(p.qd, key, lane, qd);
        const auto& st    = state[mi];
        const unsigned b0 = transposed_pair(st[0], st[1]);
        const unsigned b1 = transposed_pair(st[2], st[3]);
        common::mma_bf16(prediction[0], prediction[1], prediction[2], prediction[3], kd[0], kd[1],
                         kd[2], kd[3], b0, b1);
        common::mma_bf16(history[0], history[1], history[2], history[3], qd[0], qd[1], qd[2], qd[3],
                         b0, b1);
    }
    const int col = warp * 8 + 2 * t;
    const float2 v0 =
        __bfloat1622float2(common::load_vec<__nv_bfloat162>(stage.value + g * DV + col));
    const float2 v1 =
        __bfloat1622float2(common::load_vec<__nv_bfloat162>(stage.value + (g + 8) * DV + col));
    const float r[4]{v0.x - prediction[0], v0.y - prediction[1], v1.x - prediction[2],
                     v1.y - prediction[3]};
    float delta[4]{};
    warp_product_tf32(delta, r, p.solve, lane);
    warp_product_tf32(history, delta, p.mqk, lane);
    store_chunk_output(out_base, value_heads, valid_tokens, scale, history, local_chunk, head,
                       value_start, warp, lane);

    const unsigned d0 = transposed_pair(delta[0], delta[1]);
    const unsigned d1 = transposed_pair(delta[2], delta[3]);
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        auto& st       = state[mi];
        const int key  = mi * 16 + g;
        const float g0 = p.gamma[key];
        const float g1 = p.gamma[key + 8];
        st[0] *= g0;
        st[1] *= g0;
        st[2] *= g1;
        st[3] *= g1;
        unsigned af[4];
        load_transposed_bf16_a(p.kr, mi * 16, lane, af);
        common::mma_bf16(st[0], st[1], st[2], st[3], af[0], af[1], af[2], af[3], d0, d1);
    }
}

} // namespace ninfer::ops::sm12x::linear_attn::chunked
