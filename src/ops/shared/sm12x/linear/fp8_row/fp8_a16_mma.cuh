#pragma once

#include "pdl.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"

// Large-T row-scaled E4M3 weight x BF16 activation Tensor Core GEMM.
//
//   out[M,T] = (scale[M] * e4m3_codes[M,K]) * x[K,T]
//
// Persistent E4M3 codes are staged and widened exactly to swizzled BF16 MMA operands. Activations
// remain BF16. Tensor Cores accumulate the complete K reduction in FP32, then the represented BF16
// row scale is applied once before BF16 output storage.

#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_schedule.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_operands.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::sm12x::fp8_row {

// Keep restricted pointers in the device ABI. Putting them in an aggregate loses
// NVCC alias information and increases register pressure in the K128 mainloop.
template <class Schedule, bool FullTokens, class Output, class Epilogue, class RowPolicy,
          bool PredicatedRows = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a16_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, Output output, Epilogue epilogue,
    RowPolicy row_policy, int rows, int input_rows, int token_offset, int count) {
    const int M           = rows;
    const int K           = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    const int tokens      = token_offset + count;
    constexpr int BM      = Schedule::kBlockRows;
    constexpr int BN      = Schedule::kBlockTokens;
    constexpr int BK      = Schedule::kBlockK;
    constexpr int WM      = Schedule::kWarpRows;
    constexpr int WN      = Schedule::kWarpTokens;
    constexpr int MT      = Schedule::kMmaRows;
    constexpr int NT      = Schedule::kMmaTokens;
    constexpr int KSUB    = Schedule::kMmaK;
    constexpr int THREADS = Schedule::kThreads;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    auto* weight_shared     = reinterpret_cast<__nv_bfloat16*>(shared_raw);
    auto* activation_shared = weight_shared + BM * BK;
    auto* code_shared =
        reinterpret_cast<std::uint8_t*>(activation_shared + Schedule::kActivationStages * BN * BK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Schedule::kWarpsTokens;
    const int wn   = warp - wm * Schedule::kWarpsTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const int row_begin   = static_cast<int>(blockIdx.x) * (BM / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * BN;

    float accumulators[MT][NT][4] = {};

    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_col_offset = ((lane >> 3) & 1) << 3;

    const auto stage_activation = [&](int stage, int k_tile) {
        const int k_begin = k_tile * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += THREADS) {
            const int local_token = item / (BK / 8);
            const int k8          = item - local_token * (BK / 8);
            const int token       = token_begin + local_token;
            const int kk          = k8 * 8;
            auto* destination     = &activation_shared[stage * BN * BK + local_token * BK +
                                                   common::swizzle_xor_64(local_token, kk)];
            if constexpr (FullTokens) {
                common::cp_async<16, Schedule::kActivationCache>(
                    destination, x + static_cast<std::int64_t>(token) * K + k_begin + kk);
            } else {
                const bool valid = token < tokens;
                common::cp_async_zfill<16, Schedule::kActivationCache>(
                    destination,
                    x + static_cast<std::int64_t>(valid ? token : 0) * K + k_begin + kk,
                    valid ? 16 : 0);
            }
        }
    };

    const auto stage_codes = [&](int k_tile) {
        const int k_begin = k_tile * BK;
#pragma unroll 1
        for (int item = tid; item < BM * (BK / 16); item += THREADS) {
            const int local_row = item / (BK / 16);
            const int chunk     = item - local_row * (BK / 16);
            const int wr        = row_policy.weight_row(row_begin, local_row, M);
            if constexpr (PredicatedRows) {
                const bool valid = wr < M;
                common::cp_async_zfill<16, Schedule::kWeightCache>(
                    &code_shared[local_row * BK + chunk * 16],
                    weight_codes + static_cast<std::int64_t>(valid ? wr : 0) * K + k_begin +
                        chunk * 16,
                    valid ? 16 : 0);
            } else {
                common::cp_async<16, Schedule::kWeightCache>(
                    &code_shared[local_row * BK + chunk * 16],
                    weight_codes + static_cast<std::int64_t>(wr) * K + k_begin + chunk * 16);
            }
        }
    };

    const auto widen_codes = [&]() {
        const int half      = lane >> 4;
        const int half_lane = lane & 15;
        for (int row_pair = warp * 2; row_pair < BM; row_pair += Schedule::kWarps * 2) {
            const int row = row_pair + half;
#pragma unroll
            for (int col32 = 0; col32 < BK; col32 += 32) {
                const int col         = col32 + half_lane * 2;
                const unsigned packed = static_cast<unsigned>(
                    *reinterpret_cast<const std::uint16_t*>(&code_shared[row * BK + col]));
                const unsigned widened = common::fp8_e4m3x2_to_bf16x2_bits(packed);
                common::store_vec(&weight_shared[row * BK + common::swizzle_xor_64(row, col)],
                                  widened);
            }
        }
    };

    stage_activation(0, 0);
    stage_codes(0);
    common::cp_commit();

    const int kTiles = K / BK;
#pragma unroll 1
    for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
        const int stage = k_tile % Schedule::kActivationStages;
        common::cp_wait<0>();
        __syncthreads();

        widen_codes();
        __syncthreads();

        const int next = k_tile + 1;
        if (next < kTiles) {
            if constexpr (Schedule::kActivationStages == 2) { stage_activation(next & 1, next); }
            stage_codes(next);
            common::cp_commit();
        }

        constexpr int kSlots =
            Schedule::kFragmentPipeline == Fp8MmaFragmentPipeline::PingPong ? 2 : 1;
        unsigned a_fragments[kSlots][MT][4];
        unsigned b_fragments[kSlots][NT][2];
        const auto load_fragments = [&](int slot, int k_step) {
#pragma unroll
            for (int mma_row = 0; mma_row < MT; ++mma_row) {
                const int row = wm * WM + mma_row * 16 + a_row_offset;
                const int col = k_step * 16 + a_col_offset;
                common::ldmatrix_x4(
                    a_fragments[slot][mma_row][0], a_fragments[slot][mma_row][1],
                    a_fragments[slot][mma_row][2], a_fragments[slot][mma_row][3],
                    common::smem_addr(&weight_shared[row * BK + common::swizzle_xor_64(row, col)]));
            }
#pragma unroll
            for (int mma_token = 0; mma_token < NT; ++mma_token) {
                const int row = wn * WN + mma_token * 8 + b_inner_row;
                const int col = k_step * 16 + b_col_offset;
                common::ldmatrix_x2(
                    b_fragments[slot][mma_token][0], b_fragments[slot][mma_token][1],
                    common::smem_addr(&activation_shared[stage * BN * BK + row * BK +
                                                         common::swizzle_xor_64(row, col)]));
            }
        };

        load_fragments(0, 0);
#pragma unroll
        for (int k_step = 0; k_step < KSUB; ++k_step) {
            const int slot = k_step % kSlots;
            if constexpr (kSlots == 2) {
                if (k_step + 1 < KSUB) load_fragments(slot ^ 1, k_step + 1);
            } else if (k_step != 0) {
                load_fragments(0, k_step);
            }
#pragma unroll
            for (int mma_row = 0; mma_row < MT; ++mma_row) {
#pragma unroll
                for (int mma_token = 0; mma_token < NT; ++mma_token) {
                    common::mma_bf16(
                        accumulators[mma_row][mma_token][0], accumulators[mma_row][mma_token][1],
                        accumulators[mma_row][mma_token][2], accumulators[mma_row][mma_token][3],
                        a_fragments[slot][mma_row][0], a_fragments[slot][mma_row][1],
                        a_fragments[slot][mma_row][2], a_fragments[slot][mma_row][3],
                        b_fragments[slot][mma_token][0], b_fragments[slot][mma_token][1]);
                }
            }
        }

        if constexpr (Schedule::kActivationStages == 1) {
            if (next < kTiles) {
                __syncthreads();
                stage_activation(0, next);
                common::cp_commit();
            }
        }
    }

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    if constexpr (requires {
                      epilogue.template finish_tile<Schedule, FullTokens>(
                          output, shared_raw, accumulators, row_begin, token_begin, M, tokens);
                  }) {
        const auto& destination =
            linear_output_tile<BM / (RowPolicy::kPaired ? 2 : 1)>(output, row_begin);
        // Complete the represented row scaling in FP32 before entering the fused operation.
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int local_row = wm * WM + mi * 16 + gid;
            const float scale0 =
                __bfloat162float(row_scales[row_policy.weight_row(row_begin, local_row, M)]);
            const float scale1 =
                __bfloat162float(row_scales[row_policy.weight_row(row_begin, local_row + 8, M)]);
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                accumulators[mi][ni][0] *= scale0;
                accumulators[mi][ni][1] *= scale0;
                accumulators[mi][ni][2] *= scale1;
                accumulators[mi][ni][3] *= scale1;
            }
        }
        epilogue.template finish_tile<Schedule, FullTokens>(destination, shared_raw, accumulators,
                                                            row_begin, token_begin, M, tokens);
    } else if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
        static_assert(!RowPolicy::kPaired && !PredicatedRows);
        const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, row_begin);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int local0   = wm * WM + mi * 16 + gid;
            const int local1   = local0 + 8;
            const int row0     = row_begin + local0;
            const int row1     = row_begin + local1;
            const float scale0 = __bfloat162float(__ldg(row_scales + row0));
            const float scale1 = __bfloat162float(__ldg(row_scales + row1));
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int token0 = token_begin + wn * WN + ni * 8 + 2 * lid;
                const auto& v    = accumulators[mi][ni];
                if (FullTokens || token0 < tokens) {
                    bound.store(local0, token0, epilogue.apply(row0, token0, v[0] * scale0));
                    bound.store(local1, token0, epilogue.apply(row1, token0, v[2] * scale1));
                }
                if (FullTokens || token0 + 1 < tokens) {
                    bound.store(local0, token0 + 1,
                                epilogue.apply(row0, token0 + 1, v[1] * scale0));
                    bound.store(local1, token0 + 1,
                                epilogue.apply(row1, token0 + 1, v[3] * scale1));
                }
            }
        }
    } else {
        static_assert(!RowPolicy::kPaired, "paired rows require a collective epilogue");
        const auto& destination =
            linear_output_tile<BM / (RowPolicy::kPaired ? 2 : 1)>(output, row_begin);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int row0     = row_policy.weight_row(row_begin, wm * WM + mi * 16 + gid, M);
            const int row1     = row_policy.weight_row(row_begin, wm * WM + mi * 16 + gid + 8, M);
            const bool r0_ok   = !PredicatedRows || (row0 < M);
            const bool r1_ok   = !PredicatedRows || (row1 < M);
            const float scale0 = r0_ok ? __bfloat162float(__ldg(row_scales + row0)) : 0.0F;
            const float scale1 = r1_ok ? __bfloat162float(__ldg(row_scales + row1)) : 0.0F;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int token0 = token_begin + wn * WN + ni * 8 + 2 * lid;
                const auto& v    = accumulators[mi][ni];
                if (FullTokens || token0 < tokens) {
                    if (r0_ok)
                        destination.store(row0, token0, epilogue.apply(row0, token0, v[0] * scale0));
                    if (r1_ok)
                        destination.store(row1, token0, epilogue.apply(row1, token0, v[2] * scale1));
                }
                if (FullTokens || token0 + 1 < tokens) {
                    if (r0_ok)
                        destination.store(row0, token0 + 1,
                                          epilogue.apply(row0, token0 + 1, v[1] * scale0));
                    if (r1_ok)
                        destination.store(row1, token0 + 1,
                                          epilogue.apply(row1, token0 + 1, v[3] * scale1));
                }
            }
        }
    }
}
} // namespace ninfer::ops::sm12x::fp8_row
