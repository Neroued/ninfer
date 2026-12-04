#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"

namespace ninfer::ops::detail::qsa {

template <KvCacheStorage Storage, int Heads, class Geometry, bool Ragged>
__global__ void sparse_gqa_eight_head_merge_kernel(
    const __grid_constant__ SparseGqaKernelArguments<Geometry, Ragged> a, bool programmatic) {
    static_assert(Geometry::ratio == 8 && Geometry::query_heads % Heads == 0);
    if (!a.numerator) {
        if (programmatic) pdl::wait_for_dependencies();
        return;
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr int groups = Geometry::query_heads / Heads;
    const auto q         = a.begin + blockIdx.x / groups;
    const int h          = blockIdx.x % groups * Heads + warp;
    const auto work      = a.work(q);
    // Wait even for rows written directly by the producer. Completion of
    // this graph node also publishes those rows to the next operation.
    if (programmatic) pdl::wait_for_dependencies();
    if (a.direct_single && work.size && work.splits <= 1) return;
    if (!work.size) {
        reinterpret_cast<uint4*>(a.out + (q * a.query_heads + h) * 256)[lane] =
            make_uint4(0, 0, 0, 0);
        return;
    }
    __shared__ float weights[Heads][64];
    sparse_gqa_merge_row<Storage>(a, q, h, work, weights[warp]);
}

template <KvCacheStorage Storage, int Warps, class Geometry, bool Ragged>
__global__ void sparse_gqa_dimension_merge_kernel(
    const __grid_constant__ SparseGqaKernelArguments<Geometry, Ragged> a, bool programmatic) {
    static_assert(Geometry::ratio == 8 && (Warps == 2 || Warps == 4));
    if (!a.numerator) {
        if (programmatic) pdl::wait_for_dependencies();
        return;
    }
    constexpr int Features = 8 / Warps;
    const auto q           = a.begin + a.head_query(blockIdx.x);
    const int h = a.head_index(blockIdx.x), d = threadIdx.x * Features;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const auto work = a.work(q);
    if (programmatic) pdl::wait_for_dependencies();
    if (a.direct_single && work.size && work.splits <= 1) return;
    if (!work.size) {
        auto* dst = reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + h) * 256 + d);
#pragma unroll
        for (int j = 0; j < Features / 2; ++j) dst[j] = 0;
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
        if constexpr (Features == 4) {
            const auto v = common::load_vec<float4>(data);
            values[0] += v.x * weight;
            values[1] += v.y * weight;
            values[2] += v.z * weight;
            values[3] += v.w * weight;
        } else {
            const auto v = common::load_vec<float2>(data);
            values[0] += v.x * weight;
            values[1] += v.y * weight;
        }
        data += stride * 256;
    }
#pragma unroll
    for (float& x : values) x *= inverse;
    if constexpr (kSparseRotatedValue<Storage>) {
        // The low dimensions transform within each warp. Exchange just the
        // resulting fragments for the last butterfly across D slices.
#pragma unroll
        for (int span = 1; span < Features; span *= 2) {
#pragma unroll
            for (int i = 0; i < Features; i += 2 * span) {
#pragma unroll
                for (int j = 0; j < span; ++j) {
                    const float x = values[i + j], y = values[i + j + span];
                    values[i + j]        = __fadd_rn(x, y);
                    values[i + j + span] = __fsub_rn(x, y);
                }
            }
        }
        kv::hadamard_d32_columns_inplace(values, lane);
        __shared__ float fragments[Warps][256 / Warps];
#pragma unroll
        for (int j = 0; j < Features; ++j) fragments[warp][lane * Features + j] = values[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Features; ++j) {
            const int column = lane * Features + j;
            const float x = fragments[0][column], y = fragments[1][column];
            if constexpr (Warps == 2)
                values[j] = (warp == 0 ? __fadd_rn(x, y) : __fsub_rn(x, y)) * 0x1p-4f;
            else
                values[j] = kv::normalized_hadamard_d256_group_value_from_h64(
                    x, y, fragments[2][column], fragments[3][column], warp);
        }
    }
#pragma unroll
    for (int j = 0; j < Features; j += 2)
        sparse_gqa_store(a, q, h, d + j, values[j], values[j + 1]);
}

} // namespace ninfer::ops::detail::qsa
