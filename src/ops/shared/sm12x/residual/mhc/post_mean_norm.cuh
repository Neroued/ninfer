#pragma once
#include "residual.cuh"
#include "coefficients.cuh"
#include "shared/cuda/primitives/reduce.cuh"

namespace ninfer::ops::sm12x::residual::mhc {
template <int D, class Gamma, int Threads, int Values>
__global__ void post_mean_norm_vector_kernel(Operands o) {
    constexpr int Groups = D / (Threads * Values);
    const auto m         = std::int64_t(blockIdx.x);
    const int tid        = threadIdx.x;
    __shared__ float sums[Threads / 32], inverse;
    // The coefficients are uniform across a warp. Issue them alongside X
    // and the block output, then reuse them across feature groups.
    const auto post = common::F32Vector<4>::load(o.post + m * 4);
    const auto mix  = common::F32Vector<16>::load(o.mix + m * 16);
    float values[Groups][Values], square = 0;
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        common::Bf16Vector<Values> residual[4];
        mixed_vectors<D>(o, m, (group * Threads + tid) * Values, post.word, mix.word, residual);
#pragma unroll
        for (int v = 0; v < Values; ++v) {
            float mean = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) mean += __bfloat162float(residual[j].word[v]);
            values[group][v] = mean * 0.25F;
            square           = fmaf(values[group][v], values[group][v], square);
        }
    }
    square = common::block_reduce_sum<Threads>(square, sums);
    if (tid == 0) inverse = rsqrtf(square / D + o.parameters.branch_epsilon);
    __syncthreads();
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int d      = (group * Threads + tid) * Values;
        const auto gamma = GammaVector<Gamma, Values>::load(static_cast<const Gamma*>(o.gamma) + d);
        common::Bf16Vector<Values> out;
#pragma unroll
        for (int v = 0; v < Values; ++v)
            out.word[v] = __float2bfloat16_rn(float(gamma.word[v]) * values[group][v] * inverse);
        out.store(static_cast<__nv_bfloat16*>(o.output) + m * D + d);
    }
}

} // namespace ninfer::ops::sm12x::residual::mhc
