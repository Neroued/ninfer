#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/rtx5090/split_d.cuh"

namespace ninfer::ops::detail::qsa {

// Unrotated values allow independent 64-feature output slices. Rotated values
// meet in one CTA to invert H256 after the entire softmax reduction.
template <KvCacheStorage Storage>
__global__ void sparse_gqa_dimension_merge_kernel(
    const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry> a) {
    constexpr bool inverse = kSparseRotatedValue<Storage>;
    constexpr int slices = inverse ? 1 : 4, warps = 4;
    const auto group = blockIdx.x / slices;
    const auto q     = a.begin + a.head_query(group);
    const int h = a.head_index(group), warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const auto work = a.work(q);
    const int d     = inverse ? lane * 8 : (blockIdx.x % slices) * 64 + (lane % 16) * 4;
    pdl::wait_for_dependencies();
    if (a.direct_single && work.size && work.splits == 1) return;
    if (!work.size) {
        if (!warp && (inverse || lane < 16)) {
            auto* dst = a.out + (q * a.query_heads + h) * 256 + d;
            if constexpr (inverse)
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            else
                common::store_vec(dst, make_uint2(0, 0));
        }
        return;
    }
    const auto row0 = a.partial_row(q, 0, h), stride = a.partial_row(q, 1, h) - row0;
    __shared__ float weights[64], reciprocal;
    if (!warp) {
        float m = -CUDART_INF_F;
        for (int i = lane; i < work.splits; i += 32) m = fmaxf(m, a.maximum[row0 + i * stride]);
        m         = common::warp_max(m);
        float sum = 0;
        for (int i = lane; i < work.splits; i += 32) {
            const auto row = row0 + i * stride;
            const float s  = a.sum[row];
            const float w  = softmax_log2_state_weight(a.maximum[row], s, m);
            weights[i]     = w;
            sum += w * s;
        }
        sum = common::warp_sum(sum);
        if (!lane) reciprocal = __frcp_rn(sum);
    }
    __syncthreads();
    constexpr int features = inverse ? 8 : 4, lanes = inverse ? 32 : 16;
    float values[features]{};
    for (int i = threadIdx.x / lanes; i < work.splits; i += warps * 32 / lanes) {
        const auto* src = a.numerator + (row0 + i * stride) * 256 + d;
        const float w   = weights[i];
#pragma unroll
        for (int j = 0; j < features; j += 4) {
            const auto v = common::load_vec<float4>(src + j);
            values[j] += w * v.x;
            values[j + 1] += w * v.y;
            values[j + 2] += w * v.z;
            values[j + 3] += w * v.w;
        }
    }
    __shared__ float partial[warps][lanes][features];
#pragma unroll
    for (int j = 0; j < features; ++j) {
        if constexpr (!inverse) values[j] += __shfl_xor_sync(~0u, values[j], 16);
        if (lane < lanes) partial[warp][lane][j] = values[j];
    }
    __syncthreads();
    if (warp || lane >= lanes) return;
#pragma unroll
    for (int j = 0; j < features; ++j) {
#pragma unroll
        for (int w = 1; w < warps; ++w) values[j] += partial[w][lane][j];
        values[j] *= reciprocal;
    }
    if constexpr (inverse) {
        kv::normalized_hadamard_d256_contiguous_inplace(values, lane);
        sparse_gqa_store_vector(a, q, h, values);
    } else {
        sparse_gqa_store(a, q, h, d, values[0], values[1]);
        sparse_gqa_store(a, q, h, d + 2, values[2], values[3]);
    }
}
} // namespace ninfer::ops::detail::qsa
