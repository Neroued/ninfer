#pragma once
#include "ops/gated_residual/mix/fp8/kernel/geometry.h"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include <cooperative_groups.h>
#include <cuda_fp8.h>

namespace ninfer::ops::detail::hc::mix::fp8 {
// A cluster owns the complete rank for a token tile. Its CTAs exchange only maxima
// through distributed shared memory. Down activations stay on chip through SiLU and encoding.
// Reuse dynamic MMA scratch so the TMA buffer retains its base swizzle alignment.
struct EncodeDownOutput {
    std::uint8_t* codes;
    float* scales;
};

struct EncodeDown {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 1) * sizeof(float);

    template <class S, bool Full, class A>
    __device__ void finish_tile(EncodeDownOutput out, unsigned char* smem, A& v, int row, int first,
                                int, int tokens) const {
        constexpr int R = S::kBlockRows, T = S::kBlockTokens;
        constexpr int Groups = Hc2048::kRank / R;
        static_assert(R % 32 == 0);
        const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
        float* values = reinterpret_cast<float*>(smem);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    values[(t + (i / 2) * 8) * R + r + i % 2] = common::silu(v[mt][mr][i] * .25F);
            }
        }
        __syncthreads();
        const auto cluster = cooperative_groups::this_cluster();
        float* maxima      = values + R * T;
        const auto bound   = [&](int t) {
            float top = 0;
#pragma unroll
            for (int i = 0; i < (R + 63) / 64; ++i) {
                if (lane + i * 32 >= R / 2) continue;
                const auto pair = common::load_vec<float2>(values + t * R + (lane + i * 32) * 2);
                top             = fmaxf(top, fmaxf(fabsf(pair.x), fabsf(pair.y)));
            }
            return common::warp_max(top);
        };
        if constexpr (Groups > 1) {
            for (int t = warp; t < T; t += S::kConsumerWarps) {
                const float top = bound(t);
                if (lane == 0) maxima[t] = top;
            }
            cluster.sync();
        }
        for (int t = warp; t < T; t += S::kConsumerWarps) {
            if (!Full && first + t >= tokens) continue;
            float maximum = 0;
            if constexpr (Groups == 1)
                maximum = bound(t);
            else {
#pragma unroll
                for (int g = 0; g < Groups; ++g)
                    maximum = fmaxf(maximum, *cluster.map_shared_rank(maxima + t, g));
            }
            const float scale = maximum / 448.F;
            if (lane == 0 && row == 0) out.scales[first + t] = scale;
            const float inv = scale > 0 ? 1.F / scale : 0.F;
#pragma unroll
            for (int i = 0; i < (R + 63) / 64; ++i) {
                if (lane + i * 32 >= R / 2) continue;
                const auto x = common::load_vec<float2>(values + t * R + (lane + i * 32) * 2);
                reinterpret_cast<std::uint16_t*>(
                    out.codes)[std::int64_t(first + t) * (Hc2048::kRank / 2) + row / 2 + lane +
                               i * 32] = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv),
                                                                  __NV_SATFINITE, __NV_E4M3);
            }
        }
        if constexpr (Groups > 1) cluster.sync();
    }
};

template <class S>
void launch_cluster_down(Fp8A8Operands a, EncodeDownOutput output, cudaStream_t stream) {
    constexpr int Groups = Hc2048::kRank / S::kBlockRows;
    // Consecutive CTAs in a cluster must cover the same tokens and all row tiles.
    static_assert(S::kRaster == Fp8MmaRaster::RowFast && Hc2048::kRank % S::kBlockRows == 0);
    static_assert(Groups <= 8 && (Groups & (Groups - 1)) == 0);
    const Fp8TmaDescriptors maps{fp8_tma_map(a.x, a.tokens, a.k, S::kBlockTokens, S::kBlockK),
                                 fp8_tma_map(a.codes, a.rows, a.k, S::kBlockRows, S::kBlockK)};
    cudaLaunchAttribute attr{};
    attr.id             = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {Groups, 1, 1};
#if defined(_MSC_VER)
    // MSVC rejects the over-aligned (alignas(128)) descriptors as a by-value kernel
    // parameter (C2719), so they travel as a device pointer on Windows; the descriptor
    // set stays constant for every token slice of this launch, so stage it once.
    Fp8TmaDescriptors* device_maps = nullptr;
    CUDA_CHECK(cudaMallocAsync(&device_maps, sizeof(Fp8TmaDescriptors), stream));
    CUDA_CHECK(cudaMemcpyAsync(device_maps, &maps, sizeof(Fp8TmaDescriptors),
                               cudaMemcpyHostToDevice, stream));
#endif
    common::for_each_token_slice(a.tokens, S::kBlockTokens, [&](int offset, int count) {
        const auto submit = [&]<bool Full>() {
            constexpr auto kernel = fp8_a8_tma_mma_kernel<S, Full, EncodeDownOutput, EncodeDown>;
            constexpr int bytes   = fp8_tma_scratch_bytes<S, EncodeDown> + S::kBarrierBytes;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim          = dim3(Groups * common::div_up(count, S::kBlockTokens));
            cfg.blockDim         = dim3(S::kThreads);
            cfg.dynamicSmemBytes = common::prepare_shared<bytes, kernel, true>();
            cfg.stream           = stream;
            cfg.attrs            = &attr;
            cfg.numAttrs         = 1;
#if defined(_MSC_VER)
            // cudaLaunchKernelEx deduces its CallArgs from the kernel signature, so the
            // staged pointer replaces the by-value descriptor argument directly.
            CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, device_maps, a, output, EncodeDown{},
                                          Fp8IdentityRows{}, offset, count, Fp8TmaSplitKPlan{},
                                          static_cast<float*>(nullptr)));
#else
            CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, maps, a, output, EncodeDown{},
                                          Fp8IdentityRows{}, offset, count, Fp8TmaSplitKPlan{},
                                          static_cast<float*>(nullptr)));
#endif
        };
        if (count % S::kBlockTokens == 0)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
#if defined(_MSC_VER)
    CUDA_CHECK(cudaFreeAsync(device_maps, stream));
#endif
}
} // namespace ninfer::ops::detail::hc::mix::fp8
