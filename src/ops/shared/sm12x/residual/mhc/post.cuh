#pragma once
#include "residual.cuh"
#include <cuda_bf16.h>

namespace ninfer::ops::sm12x::residual::mhc {
template <int D, bool HasAux, int Threads, int Values, bool Stream = false>
__global__ void post_register_kernel(Operands o, std::int64_t tile_offset) {
    constexpr int HiddenTile = Threads * Values;
    const auto tile          = tile_offset + blockIdx.x;
    const auto m             = tile / (D / HiddenTile);
    const int d              = (tile % (D / HiddenTile)) * HiddenTile + threadIdx.x * Values;
    const auto post          = common::F32Vector<4>::load(o.post + m * 4);
    const auto mix           = common::F32Vector<16>::load(o.mix + m * 16);
    common::Bf16Vector<Values> values[4];
    mixed_vectors<D, HasAux>(o, m, d, post.word, mix.word, values);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto* dst = static_cast<__nv_bfloat16*>(o.updated) + m * (4 * D) + j * D + d;
        if constexpr (Stream) {
            // Once the input and result exceed L2 together, avoid displacing
            // the live input pages with the write stream.
            static_assert(Values == 8);
            const auto words = common::load_vec<uint4>(&values[j]);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(words.x),
                         "r"(words.y), "r"(words.z), "r"(words.w)
                         : "memory");
        } else
            values[j].store(dst);
    }
}

template <int D, bool HasAux, int Threads, int Values, bool Stream = false>
__global__ void post_vector_kernel(Operands o, std::int64_t tile_offset) {
    constexpr int HiddenTile = Threads * Values;
    const auto tile          = tile_offset + blockIdx.x;
    const auto m             = tile / (D / HiddenTile);
    const int d              = (tile % (D / HiddenTile)) * HiddenTile + threadIdx.x * Values;
    __shared__ float coeff[20];
    if (threadIdx.x < 4) coeff[threadIdx.x] = o.post[m * 4 + threadIdx.x];
    if (threadIdx.x < 16) coeff[4 + threadIdx.x] = o.mix[m * 16 + threadIdx.x];
    __syncthreads();
    common::Bf16Vector<Values> values[4];
    mixed_vectors<D, HasAux>(o, m, d, coeff, coeff + 4, values);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto* dst = static_cast<__nv_bfloat16*>(o.updated) + m * (4 * D) + j * D + d;
        if constexpr (Stream) {
            auto words = common::load_vec<uint2>(&values[j]);
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(dst), "r"(words.x), "r"(words.y)
                         : "memory");
        } else
            values[j].store(dst);
    }
}

template <int D, bool HasAux, int Threads>
__global__ void post_kernel(Operands o, std::int64_t tile_offset) {
    const auto tile = tile_offset + blockIdx.x;
    const auto m    = tile / (D / Threads);
    const int d     = (tile % (D / Threads)) * Threads + threadIdx.x;
    __nv_bfloat16 values[4];
    residual_values<D, Form::Post, HasAux>(o, m, d, values);
}
} // namespace ninfer::ops::sm12x::residual::mhc
