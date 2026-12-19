#pragma once

#include "shared/sm12x/linear/bf16/bf16_gemv.cuh"
#include "shared/sm12x/linear/bf16/bf16_sliced_k.cuh"
#include "shared/sm12x/linear/bf16/bf16_cpasync_mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_tma_mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {
struct RouterScores {
    float* logits;
    int stride;

    __device__ void store(int row, int token, float value) const {
        logits[std::int64_t(token) * stride + row] = value;
    }
};

// The router needs FP32 logits through ranking. Reuse the BF16 projection
// contraction and maps, with a scalar FP32 epilogue for the consumer warps.
template <GemmKernelSpec S>
__global__
__launch_bounds__(S.threads(),
                  2) void route_tma(const __grid_constant__ bf16::Bf16TmaDescriptors desc,
                                    RouterScores output, int tokens, int steps) {
    constexpr int M = S.tile.m, N = S.tile.n, K = S.tile.k;
    __shared__ __align__(128) __nv_bfloat16 weights[2][M * K], inputs[2][N * K];
    __shared__ std::uint64_t full[2], empty[2];
    const int row0 = blockIdx.x * M, tok0 = blockIdx.y * N;
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            common::cta_mbarrier_init(full + i, 1);
            common::cta_mbarrier_init(empty + i, S.consumer_warps());
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (!threadIdx.x) {
            for (int i = 0; i < steps; ++i) {
                const int stage = i & 1, sector = i * (K / 64);
                common::cta_mbarrier_wait(empty + stage, 1 ^ ((i >> 1) & 1));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (M + N) * K * 2);
                bf16::issue_bf16_tma<false>(weights[stage], &desc.weight, sector, row0,
                                            full + stage);
                bf16::issue_bf16_tma<false>(inputs[stage], &desc.activation, sector, tok0,
                                            full + stage);
            }
        }
        return;
    }
    const int warp = threadIdx.x / 32 - 1, lane = threadIdx.x % 32;
    float acc[S.mma_m()][S.mma_n()][4]{};
    for (int i = 0; i < steps; ++i) {
        const int stage = i & 1;
        common::cta_mbarrier_wait(full + stage, (i >> 1) & 1);
        bf16::bf16_tma_compute_stage<S>(weights[stage], inputs[stage], acc, warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(empty + stage);
    }
#pragma unroll
    for (int m = 0; m < S.mma_m(); ++m) {
        const int row = row0 + (warp / S.warps_n()) * S.warp.m + m * 16 + (lane >> 2);
#pragma unroll
        for (int n = 0; n < S.mma_n(); ++n) {
            const int tok = tok0 + (warp % S.warps_n()) * S.warp.n + n * 8 + (lane & 3) * 2;
            const auto& v = acc[m][n];
            store_mma_fragment_scalar<true, false>(output, IdentityEpilogue{}, row, tok,
                                                   make_float4(v[0], v[1], v[2], v[3]),
                                                   output.stride, tokens);
        }
    }
}

void project_dense_scores(const __nv_bfloat16* x, const __nv_bfloat16* weights, RouterScores dst,
                          int tokens, int hidden, int dev, cudaStream_t stream) {
    const int rows = dst.stride;
    auto sliced    = [&]<GemmKernelSpec S>() {
        const auto sched = make_runtime_schedule(rows, tokens, hidden, S.tile.m, S.tile.n,
                                                    S.tile.k * S.warp.k_warps, {}, {});
        constexpr auto kernel =
            bf16::bf16_sliced_k_mma_kernel<S, true, false, true, RouterScores, IdentityEpilogue>;
        constexpr int bytes = bf16::bf16_sliced_k_smem_bytes<S>();
        common::prepare_shared<bytes, kernel>(dev);
        kernel<<<sched.grid_ctas, S.threads(), bytes, stream>>>(x, weights, dst, IdentityEpilogue{},
                                                                   sched, rows, hidden, tokens);
    };
    auto medium = [&]<int N, int K, int Stages>() {
        constexpr GemmKernelSpec s{.archetype = KernelArchetype::CpAsyncMma,
                                   .tile      = {48, N, K},
                                   .warp      = {16, 8, 1},
                                   .pipe      = {.stages = Stages}};
        const auto sched = make_runtime_schedule(rows, tokens, hidden, 48, N, K, {}, {});
        auto launch      = [&]<bool Full>() {
            constexpr auto kernel =
                bf16::bf16_cpasync_mma_kernel<s, true, Full, true, RouterScores, IdentityEpilogue>;
            constexpr int bytes = bf16::bf16_cpasync_smem_bytes<s>();
            common::prepare_shared<bytes, kernel>(dev);
            kernel<<<sched.grid_ctas, s.threads(), bytes, stream>>>(
                x, weights, dst, IdentityEpilogue{}, nullptr, sched, rows, hidden, tokens);
        };
        if (tokens % N == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    };
    auto large = [&]<int N, int K>() {
        constexpr GemmKernelSpec s{
            .tile = {48, N, K}, .warp = {16, N / 2, 1}, .pipe = {.stages = 2, .min_blocks = 2}};
        const bf16::Bf16TmaDescriptors desc{
            bf16::make_bf16_tma_map<K, false>(weights, rows, hidden, 48),
            bf16::make_bf16_tma_map<K, false>(x, tokens, hidden, N)};
        const dim3 grid(rows / 48, (tokens + N - 1) / N);
        route_tma<s><<<grid, s.threads(), 0, stream>>>(desc, dst, tokens, hidden / K);
    };
    // Increase reuse as the token grid fills the SMs. For short
    // projections K reductions stay inside the CTA.
    if (tokens == 1) {
        constexpr auto gemv = bf16::kSpecGemv_R4_KW4_V8;
        bf16::bf16_gemv_simt_kernel<gemv, 1, true, true><<<rows / 4, gemv.threads(), 0, stream>>>(
            x, weights, dst, IdentityEpilogue{}, rows, hidden, tokens, 0);
    } else if (tokens <= 16)
        sliced.template operator()<bf16::kSpecSliced_16x8_KW16>();
    else if (tokens <= 32)
        sliced.template operator()<bf16::kSpecSliced_16x16_KW8>();
    else if (tokens <= 64) {
        constexpr GemmKernelSpec s{.archetype = KernelArchetype::SlicedKMma,
                                   .tile      = {16, 32, 64},
                                   .warp      = {16, 32, 4},
                                   .pipe      = {.stages = 2, .min_blocks = 2}};
        sliced.template operator()<s>();
    } else if (tokens <= 128)
        medium.template operator()<16, 128, 3>();
    else if (tokens <= 256)
        medium.template operator()<32, 256, 2>();
    else if (tokens <= 512)
        large.template operator()<32, 128>();
    else
        large.template operator()<64, 64>();
}
} // namespace
} // namespace ninfer::ops::sm12x::moe
