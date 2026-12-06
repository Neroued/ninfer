#pragma once

#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/conv_control.cuh"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
namespace window {
// One CTA produces 16 complete rows. Eight warps split a 256-key slice.
constexpr int kBlockK = 256, kWarps = 8, kStages = 2;

struct WindowStage {
    alignas(16) unsigned char codes[16 * kBlockK];
    alignas(16) __nv_bfloat16 x[8 * kBlockK];
};

__device__ int stage_index(int row, int col) { return row * kBlockK + (col ^ ((row % 8) * 16)); }

template <int T>
__device__ void copy_stage(WindowStage& stage, Fp8A16Operands a, int base, int tid) {
#pragma unroll
    for (int i = tid; i < 16 * kBlockK / 16; i += kWarps * 32) {
        const int row = i / (kBlockK / 16), col = (i % (kBlockK / 16)) * 16;
        common::cp_async<16, Cache::cg>(stage.codes + stage_index(row, col),
                                        a.codes + (blockIdx.x * 16 + row) * kInputRows + base +
                                            col);
    }
#pragma unroll
    for (int i = tid; i < 8 * kBlockK / 8; i += kWarps * 32) {
        const int row = i / (kBlockK / 8), col = (i % (kBlockK / 8)) * 8;
        common::cp_async_zfill<16, Cache::ca>(stage.x + stage_index(row, col),
                                              a.x + (row < T ? row : 0) * kInputRows + base + col,
                                              row < T ? 16 : 0);
    }
    common::cp_commit();
}

template <int T, bool HasControl, class Output>
__device__ __forceinline__ void project(Fp8A16Operands a, Control c, Output output,
                                        WindowStage* stages, float4 (*partial)[kWarps][32]) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, r = lane / 4, p = lane % 4;
    float acc[4]{}, control[4]{};
#pragma unroll
    for (int k = 0; k < kStages; ++k) copy_stage<T>(stages[k], a, k * kBlockK, tid);
    for (int k = 0; k < kInputRows / kBlockK; ++k) {
        if (k + kStages - 1 < kInputRows / kBlockK)
            common::cp_wait<kStages - 1>();
        else
            common::cp_wait<0>();
        __syncthreads();
        const auto& stage = stages[k % kStages];
#pragma unroll
        for (int m = 0; m < kBlockK / kWarps; m += 16) {
            const int key = warp * (kBlockK / kWarps) + m;
            unsigned aw[4], ac[4], b[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = r + 8 * (i % 2), col = key + 2 * p + 8 * (i / 2);
                const auto codes =
                    common::load_vec<unsigned short>(stage.codes + stage_index(row, col));
                aw[i] = common::fp8_e4m3x2_to_bf16x2_bits(codes);
                if constexpr (HasControl)
                    ac[i] = common::load_vec<unsigned>(
                        c.weights + (blockIdx.x * 16 + row) * kInputRows + k * kBlockK + col);
            }
            // Input and control projections consume the same B fragment.
            common::ldmatrix_x2(
                b[0], b[1],
                common::smem_addr(stage.x + stage_index(lane % 8, key + (lane / 8 % 2) * 8)));
            common::mma_bf16(acc[0], acc[1], acc[2], acc[3], aw[0], aw[1], aw[2], aw[3], b[0],
                             b[1]);
            if constexpr (HasControl)
                common::mma_bf16(control[0], control[1], control[2], control[3], ac[0], ac[1],
                                 ac[2], ac[3], b[0], b[1]);
        }
        __syncthreads();
        if (k + kStages < kInputRows / kBlockK)
            copy_stage<T>(stages[k % kStages], a, (k + kStages) * kBlockK, tid);
    }
    // Warp zero sums the K partitions before publishing each row's full window.
    partial[0][warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if constexpr (HasControl)
        partial[1][warp][lane] = make_float4(control[0], control[1], control[2], control[3]);
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int i = 1; i < kWarps; ++i) {
        auto v = partial[0][i][lane];
        acc[0] += v.x;
        acc[1] += v.y;
        acc[2] += v.z;
        acc[3] += v.w;
        if constexpr (HasControl) {
            v = partial[1][i][lane];
            control[0] += v.x;
            control[1] += v.y;
            control[2] += v.z;
            control[3] += v.w;
        }
    }
#pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int dst = blockIdx.x * 16 + r + 8 * row;
        float values[T];
        const float scale = __bfloat162float(a.scales[dst]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            values[t] = __shfl_sync(0xffffffff, acc[2 * row + t % 2], (lane & ~3) + t / 2) * scale;
            if constexpr (HasControl) {
                const float v =
                    __shfl_sync(0xffffffff, control[2 * row + t % 2], (lane & ~3) + t / 2);
                if (p == 0) {
                    if (dst < 32)
                        c.g[t * 32 + dst] =
                            -expf(c.a_log[dst]) * common::softplus(v + c.dt_bias[dst]);
                    else
                        c.beta[t * 32 + dst - 32] = common::sigmoid(v);
                }
            }
        }
        if (p == 0) output.store_row(dst, values);
    }
}

template <int T, class Output>
__global__ __launch_bounds__(kWarps * 32) void window_kernel(Fp8A16Operands a, Control c,
                                                             Output o) {
    __shared__ WindowStage stages[kStages];
    __shared__ float4 partial[2][kWarps][32];
    if (c.weights && blockIdx.x < 4)
        project<T, true>(a, c, o, stages, partial);
    else
        project<T, false>(a, c, o, stages, partial);
}
} // namespace window
} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
