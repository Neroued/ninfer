#pragma once

#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/folded_up.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {

template <class S>
struct TmaUpSchedule : S {
    static constexpr bool kTmaSwizzle = true;
    static constexpr int kSharedBytes = S::kSharedBytes + S::kStages * sizeof(std::uint64_t);
    static constexpr int kOperandBytes =
        S::kStages * (S::kBlockRows + S::kBlockTokens) * S::kBlockK;
    static_assert(S::kStages == 2 && kSharedBytes <= 99 * 1024 && kOperandBytes == S::kSharedBytes);
};

// Each stage has four contiguous weight slices, one for each stream. K=256
// fits in two independent 128-byte stages, so neither stage is recycled.
template <class G, class S, class Epilogue, bool FoldStreams = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void up_tma(
    const __grid_constant__ Fp8TmaDescriptors maps, Fp8A8Operands a, UpOutput output, int offset,
    int count) {
    constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, K = S::kBlockK;
    constexpr int F = Rows / G::kStreams;
    static_assert(K == 128 && G::kRank == 2 * K);
    static_assert(Rows % G::kStreams == 0 && (Rows / G::kStreams) % 8 == 0);
    static_assert(Epilogue::template kSharedBytes<S> <= S::kOperandBytes);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int row_tile, token_tile;
    fp8_mma_tile_coordinates<S>(blockIdx.x, a.rows / Rows, common::div_up(count, Tokens), row_tile,
                                token_tile);
    const int first = row_tile * Rows, token = offset + token_tile * Tokens;
    extern __shared__ __align__(128) unsigned char shared[];
    auto* weights  = shared + S::kStages * Tokens * K;
    auto* barriers = reinterpret_cast<std::uint64_t*>(shared + S::kOperandBytes);
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < S::kStages; ++k) common::cta_mbarrier_init(barriers + k, 1);
        common::cta_mbarrier_fence_init();
#pragma unroll
        for (int k = 0; k < S::kStages; ++k) {
            common::cta_mbarrier_arrive_expect_tx(barriers + k, (Rows + Tokens) * K);
            common::tma_load_2d(shared + k * Tokens * K, &maps.activation, k * K, token,
                                barriers + k);
#pragma unroll
            for (int stream = 0; stream < G::kStreams; ++stream)
                common::tma_load_2d(weights + (k * Rows + stream * F) * K, &maps.weight, k * K,
                                    stream * G::kWidth + row_tile * F, barriers + k);
        }
    }
    __syncthreads();
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int k = 0; k < S::kStages; ++k) {
        common::cta_mbarrier_wait(barriers + k, 0U);
        if constexpr (FoldStreams)
            folded_stage<S>(shared + k * Tokens * K, weights + k * Rows * K, sum,
                            warp % S::kWarpsRows, warp / S::kWarpsRows, lane);
        else
            fp8_mma_compute_stage<S>(shared + k * Tokens * K, weights + k * Rows * K, sum, warp,
                                     lane);
    }
    // fp8_finish_mma_tile synchronizes before the collective epilogue.
    if constexpr (FoldStreams)
        store_folded<G, S>(a, output, first / G::kStreams, token, sum, warp % S::kWarpsRows,
                           warp / S::kWarpsRows, lane);
    else
        fp8_finish_mma_tile<S, false>(output, Epilogue{}, StreamRows<G, F>{}, shared, sum,
                                      a.x_scales, a.scales, first, token, a.rows, offset + count,
                                      warp, lane);
}

template <class G, class S, class Epilogue, bool FoldStreams = false>
void launch_tma_up(Fp8A8Operands a, UpOutput output, cudaStream_t stream) {
    const Fp8TmaDescriptors maps{
        fp8_tma_map(a.x, a.tokens, a.k, S::kBlockTokens, S::kBlockK),
        fp8_tma_map(a.codes, a.rows, a.k, S::kBlockRows / G::kStreams, S::kBlockK)};
    constexpr auto kernel = up_tma<G, S, Epilogue, FoldStreams>;
    const int bytes       = common::prepare_shared<S::kSharedBytes, kernel, true>();
    common::for_each_token_slice(a.tokens, S::kBlockTokens, [&](int offset, int count) {
        const int blocks = a.rows / S::kBlockRows * common::div_up(count, S::kBlockTokens);
        kernel<<<blocks, S::kThreads, bytes, stream>>>(maps, a, output, offset, count);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace ninfer::ops::detail::hc::mix::fp8
