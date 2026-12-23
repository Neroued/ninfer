#pragma once

#include "coefficients.cuh"
#include "residual.cuh"
#include "shared/cuda/primitives/launch.h"

namespace ninfer::ops::sm12x::residual::mhc {
namespace {

using Bf16            = __nv_bfloat16;
constexpr int Threads = 256;

// Cache all streams for a feature tile before writing any updated stream.
// The tile shrinks with S so even exact alias needs no global post scratch.
template <bool Extended, bool HasAux>
__global__ void generic_post(Operands o, float* means, int features) {
    extern __shared__ Bf16 old[];
    const int h = o.geometry.hidden, s = o.geometry.streams, tid = threadIdx.x;
    const std::int64_t m = blockIdx.x;
    const auto* x        = static_cast<const Bf16*>(o.residual) + m * s * h;
    const auto* y        = static_cast<const Bf16*>(o.block) + m * h;
    for (int start = 0; start < h; start += features) {
        int n = min(features, h - start);
        for (int i = tid; i < s * n; i += Threads) old[i] = x[(i / n) * h + start + i % n];
        __syncthreads();
        if (tid < n) {
            int d      = start + tid;
            float block = float(y[d]);
            if constexpr (HasAux) block += float(static_cast<const Bf16*>(o.aux)[m * h + d]);
            float mean = 0;
            for (int j = 0; j < s; ++j) {
                float v = 0;
                for (int i = 0; i < s; ++i)
                    v = fmaf(o.mix[(m * s + i) * s + j], float(old[i * n + tid]), v);
                const auto word = __float2bfloat16_rn(fmaf(o.post[m * s + j], block, v));
                if (o.updated) static_cast<Bf16*>(o.updated)[(m * s + j) * h + d] = word;
                if constexpr (Extended) {
                    if (o.collapse_pre_mix) {
                        mean = fmaf(o.collapse_pre_mix[m * s + j], float(word), mean);
                        continue;
                    }
                }
                mean += float(word);
            }
            if (means) {
                float value = mean / s;
                if constexpr (Extended) {
                    if (o.collapse_pre_mix) value = mean;
                    const auto rounded = __float2bfloat16_rn(value);
                    if (o.collapsed_pre_norm_out)
                        static_cast<Bf16*>(o.collapsed_pre_norm_out)[m * h + d] = rounded;
                    if (o.round_collapse_to_bf16) value = float(rounded);
                }
                means[m * h + d] = value;
            }
            if (o.mean_tap)
                static_cast<Bf16*>(o.mean_tap)[tap_offset(o, m) + d] =
                    __float2bfloat16_rn(mean / s);
        }
        __syncthreads();
    }
}

__global__ void generic_pre(Operands o, float* work, bool expand) {
    const int h = o.geometry.hidden, s = o.geometry.streams, k = h * s, tid = threadIdx.x;
    const std::int64_t m = blockIdx.x;
    auto* gates          = work + m * s;
    auto* mix            = o.next_mix + m * s * s;
    const auto* x        = static_cast<const Bf16*>(o.residual) + m * (expand ? h : k);
    const auto* w        = static_cast<const Bf16*>(o.projection);
    __shared__ float sums[Threads / 32], inv;
    float ss = 0;
    for (int d = tid; d < k; d += Threads) {
        auto word = x[expand ? d % h : d];
        if (expand) static_cast<Bf16*>(o.updated)[m * k + d] = word;
        ss = fmaf(float(word), float(word), ss);
    }
    ss = common::block_reduce_sum<Threads>(ss, sums);
    if (tid == 0) inv = rsqrtf(ss / k + o.parameters.coeff_epsilon);
    __syncthreads();
    if (expand) x = static_cast<const Bf16*>(o.updated) + m * k;
    for (int a = 0; a < s * (s + 2); ++a) {
        float dot = 0;
        for (int d = tid; d < k; d += Threads)
            dot = fmaf(float(x[d]), float(w[std::int64_t(a) * k + d]), dot);
        dot = common::block_reduce_sum<Threads>(dot, sums);
        if (tid == 0) {
            float z = fmaf(coefficient(o.scale, o.scale_type, min(2, a / s)), dot * inv,
                           coefficient(o.base, o.base_type, a));
            if (a < s)
                gates[a] = common::sigmoid(z) + o.parameters.pre_epsilon;
            else if (a < 2 * s)
                o.next_post[m * s + a - s] = common::sigmoid(z) * o.parameters.post_multiplier;
            else
                mix[a - 2 * s] = z;
        }
        __syncthreads();
    }
    const float eps = o.parameters.sinkhorn_epsilon;
    for (int it = 0; it < o.parameters.sinkhorn_iters; ++it) {
        for (int i = tid; i < s; i += Threads) {
            float* row = mix + i * s;
            if (it == 0) {
                float mx = row[0];
                for (int j = 1; j < s; ++j) mx = fmaxf(mx, row[j]);
                for (int j = 0; j < s; ++j) row[j] = expf(row[j] - mx);
            }
            float sum = 0;
            for (int j = 0; j < s; ++j) sum += row[j];
            for (int j = 0; j < s; ++j)
                row[j] = it == 0 ? row[j] / sum + eps : row[j] / (sum + eps);
        }
        __syncthreads();
        for (int j = tid; j < s; j += Threads) {
            float sum = 0;
            for (int i = 0; i < s; ++i) sum += mix[i * s + j];
            for (int i = 0; i < s; ++i) mix[i * s + j] /= sum + eps;
        }
        __syncthreads();
    }
}

template <bool Mean, bool Extended>
__global__ void generic_norm(Operands o, const float* work) {
    const int h = o.geometry.hidden, s = o.geometry.streams, tid = threadIdx.x;
    const std::int64_t m = blockIdx.x;
    __shared__ float sums[Threads / 32], inv;
    auto value = [&](int d) {
        if constexpr (Mean) return work[m * h + d];
        float v = 0;
        for (int i = 0; i < s; ++i)
            v = fmaf(work[m * s + i],
                     float(static_cast<const Bf16*>(o.residual)[(m * s + i) * h + d]), v);
        return branch_input<Extended>(o, v);
    };
    float ss = 0;
    for (int d = tid; d < h; d += Threads) {
        float v = value(d);
        ss      = fmaf(v, v, ss);
    }
    ss = common::block_reduce_sum<Threads>(ss, sums);
    if (!tid) inv = rsqrtf(ss / h + o.parameters.branch_epsilon);
    __syncthreads();
    for (int d = tid; d < h; d += Threads)
        static_cast<Bf16*>(o.output)[m * h + d] =
            __float2bfloat16_rn(value(d) * inv * coefficient(o.gamma, o.gamma_type, d));
}

template <bool Extended, bool HasAux>
void launch_generic(Form f, Operands o, float* work, const ExecutionView& e) {
    auto stream = cuda_stream_of(e);
    if (f == Form::Post || f == Form::PostPre || f == Form::PostMeanNorm) {
        // S*(S+2) fits an int32, so a single feature always fits in 96 KiB.
        int s        = o.geometry.streams;
        int features = std::max(1, std::min(Threads, 8192 / s));
        if (s > 24576) common::prepare_shared<96 * 1024, generic_post<Extended, HasAux>>(e.device_id());
        generic_post<Extended, HasAux><<<o.columns, Threads, 2 * s * features, stream>>>(
            o, f == Form::PostMeanNorm ? work : nullptr, features);
        CUDA_CHECK(cudaGetLastError());
        o.residual = o.updated;
    }
    if (f == Form::PostMeanNorm) {
        generic_norm<true, false><<<o.columns, Threads, 0, stream>>>(o, work);
    } else if (f != Form::Post) {
        // The requested new pre tensor can double as the projection result.
        auto* gates = o.next_pre ? o.next_pre : work;
        generic_pre<<<o.columns, Threads, 0, stream>>>(o, gates, f == Form::ExpandPre);
        CUDA_CHECK(cudaGetLastError());
        if (f == Form::ExpandPre) o.residual = o.updated;
        generic_norm<false, Extended>
            <<<o.columns, Threads, 0, stream>>>(o, o.external_pre_mix ? o.external_pre_mix : gates);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace ninfer::ops::sm12x::residual::mhc
