#include "shared/sm12x/residual/gated_residual/hc_common.cuh"
#include "shared/sm12x/residual/gated_residual/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::residual::hc {
namespace {

// 1. Expand single stream [H, M] -> 4 streams [H, 4, M] + offset RMSNorm [H, 4, M].
//    Reads embedding[:, m] ONCE per token and reduces sum(x^2) ONCE across all 4 streams.
template <int Block>
__global__ __launch_bounds__(Block) void hc_expand_norm_kernel(
    const __nv_bfloat16* __restrict__ embedding, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ normalized, int H, int M,
    float epsilon) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int vecs   = H / 8;
    __shared__ float sums[Block / 32];
    __shared__ float inv_s;

    for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
        const auto* emb_row = reinterpret_cast<const uint4*>(embedding) +
                              static_cast<std::int64_t>(m) * vecs;
        float ss = 0.0F;
        for (int v = tid; v < vecs; v += Block) {
            const uint4 bits = emb_row[v];
            const auto pack  = common::load_vec<common::Bf16x8Pack>(&bits);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 x = __bfloat1622float2(pack.pair[p]);
                ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
            }
            // Write all 4 residual streams while bits is hot in registers.
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                reinterpret_cast<uint4*>(
                    residual)[(static_cast<std::int64_t>(m) * kStreams + s) * vecs + v] = bits;
            }
        }
        ss = common::block_reduce_sum<Block>(ss, sums);
        if (tid == 0) { inv_s = rsqrtf(ss / static_cast<float>(H) + epsilon); }
        __syncthreads();
        const float inv = inv_s;
        for (int v = tid; v < vecs; v += Block) {
            const uint4 bits = emb_row[v];
            const auto pack  = common::load_vec<common::Bf16x8Pack>(&bits);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const auto wbits = reinterpret_cast<const uint4*>(
                    norm_weight)[static_cast<std::int64_t>(s) * vecs + v];
                const auto wpack = common::load_vec<common::Bf16x8Pack>(&wbits);
                common::Bf16x8Pack out;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    out.pair[p] = hc_normalize_pair(pack.pair[p], wpack.pair[p], inv);
                }
                reinterpret_cast<uint4*>(
                    normalized)[(static_cast<std::int64_t>(m) * kStreams + s) * vecs + v] =
                    common::load_vec<uint4>(&out);
            }
        }
        __syncthreads();
    }
}

// 2. Grouped RMSNorm and Combine+Norm (exact BF16 residual word boundary).
enum class NormKind : int { GroupedNorm = 0, CombineNorm = 1, AddNorm = 2 };

template <int StaticH, NormKind Kind, int Block>
__global__ __launch_bounds__(Block) void hc_norm_static_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ block,
    const float* __restrict__ injection, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ residual_out, __nv_bfloat16* __restrict__ normalized, int M,
    float epsilon) {
    constexpr int kVecs  = StaticH / 8;
    constexpr int kSlots = (kVecs + Block - 1) / Block;
    const int tid        = static_cast<int>(threadIdx.x);
    __shared__ float sums[Block / 32];
    __shared__ float inv_s;

    const std::int64_t total_rows = static_cast<std::int64_t>(M) * kStreams;
    for (std::int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const std::int64_t m = row / kStreams;
        const int s          = static_cast<int>(row % kStreams);
        const float coeff    = (Kind == NormKind::CombineNorm) ? injection[row] : 1.0F;
        const auto* in_ptr   = reinterpret_cast<const uint4*>(input) + row * kVecs;
        const auto* blk_ptr  = reinterpret_cast<const uint4*>(block) + m * kVecs;
        auto* res_ptr        = reinterpret_cast<uint4*>(residual_out) + row * kVecs;
        auto* out_ptr        = reinterpret_cast<uint4*>(normalized) + row * kVecs;
        const auto* w_ptr    = reinterpret_cast<const uint4*>(norm_weight) + s * kVecs;

        common::Bf16x8Pack vals[kSlots];
        float ss = 0.0F;
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int v = tid + i * Block;
            if (v < kVecs) {
                const uint4 bits = in_ptr[v];
                auto pack        = common::load_vec<common::Bf16x8Pack>(&bits);
                if constexpr (Kind != NormKind::GroupedNorm) {
                    const uint4 bbits = blk_ptr[v];
                    const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        pack.pair[p] = hc_update_pair<Kind == NormKind::AddNorm>(
                            pack.pair[p], bpack.pair[p], coeff);
                    }
                    res_ptr[v] = common::load_vec<uint4>(&pack);
                }
                vals[i] = pack;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 x = __bfloat1622float2(pack.pair[p]);
                    ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
                }
            }
        }
        ss = common::block_reduce_sum<Block>(ss, sums);
        if (tid == 0) { inv_s = rsqrtf(ss * (1.0F / StaticH) + epsilon); }
        __syncthreads();
        const float inv = inv_s;
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int v = tid + i * Block;
            if (v < kVecs) {
                const uint4 wbits = w_ptr[v];
                const auto wpack  = common::load_vec<common::Bf16x8Pack>(&wbits);
                common::Bf16x8Pack out;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    out.pair[p] = hc_normalize_pair(vals[i].pair[p], wpack.pair[p], inv);
                }
                out_ptr[v] = common::load_vec<uint4>(&out);
            }
        }
        __syncthreads();
    }
}

template <NormKind Kind, int Block>
__global__ __launch_bounds__(Block) void hc_norm_generic_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ block,
    const float* __restrict__ injection, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ residual_out, __nv_bfloat16* __restrict__ normalized, int H, int M,
    float epsilon) {
    const int tid        = static_cast<int>(threadIdx.x);
    const int vecs       = H / 8;
    __shared__ float sums[Block / 32];
    __shared__ float inv_s;

    const std::int64_t total_rows = static_cast<std::int64_t>(M) * kStreams;
    for (std::int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const std::int64_t m = row / kStreams;
        const int s          = static_cast<int>(row % kStreams);
        const float coeff    = (Kind == NormKind::CombineNorm) ? injection[row] : 1.0F;
        const auto* in_ptr   = reinterpret_cast<const uint4*>(input) + row * vecs;
        const auto* blk_ptr  = reinterpret_cast<const uint4*>(block) + m * vecs;
        auto* res_ptr        = reinterpret_cast<uint4*>(residual_out) + row * vecs;
        auto* out_ptr        = reinterpret_cast<uint4*>(normalized) + row * vecs;
        const auto* w_ptr    = reinterpret_cast<const uint4*>(norm_weight) + s * vecs;

        float ss = 0.0F;
        for (int v = tid; v < vecs; v += Block) {
            const uint4 bits = in_ptr[v];
            auto pack        = common::load_vec<common::Bf16x8Pack>(&bits);
            if constexpr (Kind != NormKind::GroupedNorm) {
                const uint4 bbits = blk_ptr[v];
                const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    pack.pair[p] =
                        hc_update_pair<Kind == NormKind::AddNorm>(pack.pair[p], bpack.pair[p], coeff);
                }
                res_ptr[v] = common::load_vec<uint4>(&pack);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 x = __bfloat1622float2(pack.pair[p]);
                ss             = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
            }
        }
        ss = common::block_reduce_sum<Block>(ss, sums);
        if (tid == 0) { inv_s = rsqrtf(ss / static_cast<float>(H) + epsilon); }
        __syncthreads();
        const float inv      = inv_s;
        const auto* read_ptr = (Kind == NormKind::GroupedNorm) ? in_ptr : res_ptr;
        for (int v = tid; v < vecs; v += Block) {
            const uint4 rbits = read_ptr[v];
            const auto rpack  = common::load_vec<common::Bf16x8Pack>(&rbits);
            const uint4 wbits = w_ptr[v];
            const auto wpack  = common::load_vec<common::Bf16x8Pack>(&wbits);
            common::Bf16x8Pack out;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                out.pair[p] = hc_normalize_pair(rpack.pair[p], wpack.pair[p], inv);
            }
            out_ptr[v] = common::load_vec<uint4>(&out);
        }
        __syncthreads();
    }
}

template <NormKind Kind>
void dispatch_norm(const __nv_bfloat16* input, const __nv_bfloat16* block, const float* injection,
                   const __nv_bfloat16* norm_weight, __nv_bfloat16* residual_out,
                   __nv_bfloat16* normalized, int H, int M, float epsilon,
                   const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const std::int64_t total_rows = static_cast<std::int64_t>(M) * kStreams;
    const int blocks              = static_cast<int>(
        std::min<std::int64_t>(total_rows, static_cast<std::int64_t>(hw.sm_count) * 16));
    if (H == 2048) {
        hc_norm_static_kernel<2048, Kind, 256><<<blocks, 256, 0, stream>>>(
            input, block, injection, norm_weight, residual_out, normalized, M, epsilon);
    } else if (H == 2560) {
        hc_norm_static_kernel<2560, Kind, 256><<<blocks, 256, 0, stream>>>(
            input, block, injection, norm_weight, residual_out, normalized, M, epsilon);
    } else if (H == 5120) {
        hc_norm_static_kernel<5120, Kind, 256><<<blocks, 256, 0, stream>>>(
            input, block, injection, norm_weight, residual_out, normalized, M, epsilon);
    } else {
        hc_norm_generic_kernel<Kind, 256><<<blocks, 256, 0, stream>>>(
            input, block, injection, norm_weight, residual_out, normalized, H, M, epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

// 3. Weighted residual combine: updated[d, s, m] = BF16(res[d, s, m] + inj[s, m] * blk[d, m]).
//    Each thread processes all 4 streams for one 8-BF16 vector so blk[d, m] is read ONCE.
__global__ __launch_bounds__(256) void hc_combine_kernel(
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ block_output,
    const float* __restrict__ injection, __nv_bfloat16* __restrict__ updated, int H, int M) {
    const int vecs           = H / 8;
    const std::int64_t total = static_cast<std::int64_t>(M) * vecs;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t m = idx / vecs;
        const int v          = static_cast<int>(idx % vecs);
        const float4 inj     = common::load_vec<float4>(injection + m * kStreams);
        const float j[4]{inj.x, inj.y, inj.z, inj.w};
        const uint4 bbits = reinterpret_cast<const uint4*>(block_output)[idx];
        const auto bpack  = common::load_vec<common::Bf16x8Pack>(&bbits);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t ridx = (m * kStreams + s) * vecs + v;
            const uint4 rbits       = reinterpret_cast<const uint4*>(residual)[ridx];
            auto rpack              = common::load_vec<common::Bf16x8Pack>(&rbits);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                rpack.pair[p] = hc_update_pair<false>(rpack.pair[p], bpack.pair[p], j[s]);
            }
            reinterpret_cast<uint4*>(updated)[ridx] = common::load_vec<uint4>(&rpack);
        }
    }
}

// 4. Stream mean: output[d, m] = BF16(0.25 * sum_s residual[d, s, m]), supporting strided output.
__global__ __launch_bounds__(256) void hc_stream_mean_kernel(
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ output, int H, int M,
    std::int64_t out_col_vecs) {
    const int vecs           = H / 8;
    const std::int64_t total = static_cast<std::int64_t>(M) * vecs;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t m = idx / vecs;
        const int v          = static_cast<int>(idx % vecs);
        float2 sum[4]{};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const uint4 rbits =
                reinterpret_cast<const uint4*>(residual)[(m * kStreams + s) * vecs + v];
            const auto rpack = common::load_vec<common::Bf16x8Pack>(&rbits);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 x = __bfloat1622float2(rpack.pair[p]);
                sum[p].x += x.x;
                sum[p].y += x.y;
            }
        }
        common::Bf16x8Pack out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            out.pair[p] = __floats2bfloat162_rn(sum[p].x * 0.25F, sum[p].y * 0.25F);
        }
        reinterpret_cast<uint4*>(output)[m * out_col_vecs + v] = common::load_vec<uint4>(&out);
    }
}

} // namespace

void launch_hc_expand_norm(const Tensor& embedding, const Tensor& norm_weight, float epsilon,
                           Tensor& residual, Tensor& normalized,
                           const common::ValidatedHcGeometry& v,
                           const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const int blocks = std::min(v.tokens, hw.sm_count * 16);
    hc_expand_norm_kernel<256><<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embedding.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<__nv_bfloat16*>(residual.data), static_cast<__nv_bfloat16*>(normalized.data),
        v.hidden_size, v.tokens, epsilon);
    CUDA_CHECK(cudaGetLastError());
}

void launch_hc_grouped_rmsnorm(const Tensor& residual, const Tensor& norm_weight, float epsilon,
                               Tensor& normalized, const common::ValidatedHcGeometry& v,
                               const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    dispatch_norm<NormKind::GroupedNorm>(static_cast<const __nv_bfloat16*>(residual.data), nullptr,
                                         nullptr,
                                         static_cast<const __nv_bfloat16*>(norm_weight.data),
                                         nullptr, static_cast<__nv_bfloat16*>(normalized.data),
                                         v.hidden_size, v.tokens, epsilon, hw, stream);
}

void launch_hc_combine(const Tensor& residual, const Tensor& block_output, const Tensor& injection,
                       Tensor& updated_residual, const common::ValidatedHcGeometry& v,
                       const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(v.tokens) * (v.hidden_size / 8);
    const int blocks         = static_cast<int>(
        std::min<std::int64_t>((total + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
    hc_combine_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(block_output.data),
        static_cast<const float*>(injection.data),
        static_cast<__nv_bfloat16*>(updated_residual.data), v.hidden_size, v.tokens);
    CUDA_CHECK(cudaGetLastError());
}

void launch_hc_stream_mean(const Tensor& residual, Tensor& output,
                           const common::ValidatedHcGeometry& v,
                           const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(v.tokens) * (v.hidden_size / 8);
    const int blocks         = static_cast<int>(
        std::min<std::int64_t>((total + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
    hc_stream_mean_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(residual.data), static_cast<__nv_bfloat16*>(output.data),
        v.hidden_size, v.tokens, output.nb[1] / 16);
    CUDA_CHECK(cudaGetLastError());
}

void launch_hc_combine_norm(const Tensor& residual, const Tensor& block_output,
                            const Tensor* injection, const Tensor& next_norm_weight, float epsilon,
                            Tensor& updated_residual, Tensor& normalized,
                            const common::ValidatedHcGeometry& v,
                            const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    if (injection != nullptr && injection->data != nullptr) {
        dispatch_norm<NormKind::CombineNorm>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(block_output.data),
            static_cast<const float*>(injection->data),
            static_cast<const __nv_bfloat16*>(next_norm_weight.data),
            static_cast<__nv_bfloat16*>(updated_residual.data),
            static_cast<__nv_bfloat16*>(normalized.data), v.hidden_size, v.tokens, epsilon, hw,
            stream);
    } else {
        dispatch_norm<NormKind::AddNorm>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(block_output.data), nullptr,
            static_cast<const __nv_bfloat16*>(next_norm_weight.data),
            static_cast<__nv_bfloat16*>(updated_residual.data),
            static_cast<__nv_bfloat16*>(normalized.data), v.hidden_size, v.tokens, epsilon, hw,
            stream);
    }
}

} // namespace ninfer::ops::sm12x::residual::hc
