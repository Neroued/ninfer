#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/split_d.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage>
__global__ void sparse_gqa_dimension_merge_kernel(
    const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry> a) {
    constexpr int Warps    = 4;
    constexpr int Features = 2;
    const auto q           = a.begin + a.head_query(blockIdx.x);
    const int h = a.head_index(blockIdx.x), d = threadIdx.x * Features;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const auto work = a.work(q);
    // Wait even for rows written directly by the producer. This node also publishes
    // those rows to the next operation.
    pdl::wait_for_dependencies();
    if (a.direct_single && work.size && work.splits <= 1) return;
    if (!work.size) {
        *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + h) * 256 + d) = 0;
        return;
    }

    const auto row0   = a.partial_row(q, 0, h);
    const auto stride = a.partial_row(q, 1, h) - row0;
    __shared__ float weights[64], inverse;
    if (warp == 0) {
        float maximum = -CUDART_INF_F;
        for (int i = lane; i < work.splits; i += 32)
            maximum = fmaxf(maximum, a.maximum[row0 + i * stride]);
        maximum           = common::warp_max(maximum);
        float denominator = 0.f;
        for (int i = lane; i < work.splits; i += 32) {
            const auto row     = row0 + i * stride;
            const float sum    = a.sum[row];
            const float weight = softmax_log2_state_weight(a.maximum[row], sum, maximum);
            weights[i]         = weight;
            denominator += weight * sum;
        }
        denominator = common::warp_sum(denominator);
        if (lane == 0) inverse = __frcp_rn(denominator);
    }
    __syncthreads();
    float values[Features]{};
    const auto* data = a.numerator + row0 * 256 + d;
    for (int i = 0; i < work.splits; ++i) {
        const float weight = weights[i];
        const auto v       = common::load_vec<float2>(data);
        values[0] += v.x * weight;
        values[1] += v.y * weight;
        data += stride * 256;
    }
#pragma unroll
    for (float& x : values) x *= inverse;
    if constexpr (kSparseRotatedValue<Storage>) {
        kv::hadamard_d64_fragment_inplace(values, lane);
        __shared__ float2 fragments[Warps][32];
        fragments[warp][lane] = make_float2(values[0], values[1]);
        __syncthreads();
        const auto x0 = fragments[0][lane], x1 = fragments[1][lane];
        const auto x2 = fragments[2][lane], x3 = fragments[3][lane];
        values[0] = kv::normalized_hadamard_d256_group_value_from_h64(x0.x, x1.x, x2.x, x3.x, warp);
        values[1] = kv::normalized_hadamard_d256_group_value_from_h64(x0.y, x1.y, x2.y, x3.y, warp);
    }
    sparse_gqa_store(a, q, h, d, values[0], values[1]);
}

} // namespace ninfer::ops::detail::qsa
