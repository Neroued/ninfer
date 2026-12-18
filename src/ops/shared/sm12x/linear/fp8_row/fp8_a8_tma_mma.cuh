#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

#include "pdl.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"

#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_a8_mma_common.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_operands.cuh"

#include <cuda.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::sm12x::fp8_row {

struct Fp8TmaSplitKPlan {
    int full_tiles = 0;
    int tail_tiles = 0;
    int split_ctas = 0;

    __host__ __device__ int parts(int tail) const {
        return split_ctas / tail_tiles + (tail < split_ctas % tail_tiles);
    }

    __host__ __device__ int first_part(int tail) const {
        const int extra = split_ctas % tail_tiles;
        return tail * (split_ctas / tail_tiles) + (tail < extra ? tail : extra);
    }
};

template <class Schedule>
inline Fp8TmaSplitKPlan fp8_tma_split_k_plan(int tiles, int k, int wave_ctas = Schedule::kSplitWaveCtas) {
    Fp8TmaSplitKPlan plan{tiles, 0, 0};
    if constexpr (Schedule::kSplitWaveCtas > 0) {
        const int w = wave_ctas > 0 ? wave_ctas : Schedule::kSplitWaveCtas;
        const int tail = tiles % w;
        if (tail && tail <= w / 2) {
            const int max_parts = std::min(Schedule::kMaxParts, k / Schedule::kBlockK);
            if (max_parts >= 2)
                plan = {tiles - tail, tail, std::min(w, tail * max_parts)};
        }
    }
    return plan;
}

template <class Schedule, class Epilogue>
inline constexpr int fp8_tma_scratch_bytes = [] {
    constexpr int epilogue_bytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; })
            return Epilogue::template kSharedBytes<Schedule>;
        else
            return 0;
    }();
    constexpr int bytes =
        Schedule::kStorageBytes > epilogue_bytes ? Schedule::kStorageBytes : epilogue_bytes;
    return (bytes + 127) / 128 * 128;
}();

template <class Schedule>
inline constexpr int fp8_tma_storage_aligned_bytes = (Schedule::kStorageBytes + 127) / 128 * 128;

// ============================================================================
// Scheduled TMA FP8 A8 GEMM (None / Uniform Split-K / TailWave Split-K + PDL)
// ============================================================================

template <class Schedule, bool FullTokens, bool PredicatedRows = false>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a8_tma_uniform_splitk_kernel(
    const __grid_constant__ Fp8TmaDescriptors descriptors, Fp8A8Operands operands,
    RuntimeTileSchedule sched, float* __restrict__ partials) {
    constexpr int BT = Schedule::kBlockTokens, BR = Schedule::kBlockRows;
    constexpr int BK = Schedule::kBlockK, S = Schedule::kStages;
    const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tw.valid) { return; }
    const int row_begin   = tw.tile_m * BR;
    const int token_begin = tw.tile_n * BT;
    const int k_begin     = tw.k_tile_begin;
    const int tiles_k     = tw.k_tile_end - tw.k_tile_begin;

    extern __shared__ __align__(128) unsigned char fp8_tma_shared[];
    auto* activation = fp8_tma_shared;
    auto* weight     = activation + S * BT * BK;
    auto* full       = reinterpret_cast<std::uint64_t*>(
        fp8_tma_shared + fp8_tma_storage_aligned_bytes<Schedule>);
    auto* empty = full + S;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < Schedule::kProducerThreads) {
        if (threadIdx.x == 0 && tiles_k > 0) {
            // Prefetch Stage-0 weight BEFORE PDL wait to overlap with upstream quantize.
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * BK);
            common::tma_load_2d(weight, &descriptors.weight, k_begin * BK, row_begin, full + 0);
            pdl::wait_for_dependencies();
            common::tma_load_2d(activation, &descriptors.activation, k_begin * BK, token_begin,
                                full + 0);
            for (int kt = 1; kt < tiles_k; ++kt) {
                const int stage = kt % S;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / S) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                common::tma_load_2d(activation + stage * BT * BK, &descriptors.activation,
                                    (k_begin + kt) * BK, token_begin, full + stage);
                common::tma_load_2d(weight + stage * BR * BK, &descriptors.weight,
                                    (k_begin + kt) * BK, row_begin, full + stage);
            }
        }
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int warp = tid >> 5, lane = tid & 31;
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt % S;
        common::cta_mbarrier_wait(full + stage, (kt / S) & 1U);
        fp8_mma_compute_stage<Schedule>(activation + stage * BT * BK, weight + stage * BR * BK,
                                        accumulators, warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(empty + stage);
    }

    // Producer already awaited upstream PDL before Stage-0 activation TMA; trigger Split-K reduce
    // early while partials drain. x_scales is loaded via __ldcg for L2 coherence across PDL edges.
    if (tid == 0) { pdl::trigger_dependents(); }

    const std::size_t plane =
        static_cast<std::size_t>(tw.partial_slot) * static_cast<std::size_t>(operands.rows) *
        static_cast<std::size_t>(operands.tokens);
    const int warp_tok_base = (warp / Schedule::kWarpsRows) * Schedule::kWarpTokens;
    const int warp_row_base = (warp % Schedule::kWarpsRows) * Schedule::kWarpRows;
    const int lane_tok      = lane >> 2;
    const int lane_row      = 2 * (lane & 3);
#pragma unroll
    for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
        const int gt0   = token_begin + warp_tok_base + mt * 16 + lane_tok;
        const int gt1   = gt0 + 8;
        const bool ok0  = FullTokens || (gt0 < operands.tokens);
        const bool ok1  = FullTokens || (gt1 < operands.tokens);
        const float xs0 = ok0 ? __ldcg(operands.x_scales + gt0) : 0.0F;
        const float xs1 = ok1 ? __ldcg(operands.x_scales + gt1) : 0.0F;
#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
            const int gr    = row_begin + warp_row_base + mr * 8 + lane_row;
            const bool r0   = !PredicatedRows || (gr < operands.rows);
            const bool r1   = !PredicatedRows || (gr + 1 < operands.rows);
            const float ws0 = r0 ? __bfloat162float(__ldg(operands.scales + gr)) : 0.0F;
            const float ws1 = r1 ? __bfloat162float(__ldg(operands.scales + gr + 1)) : 0.0F;
            if constexpr (!PredicatedRows) {
                if (ok0) {
                    common::store_vec(
                        partials + plane + static_cast<std::size_t>(gt0) * operands.rows + gr,
                        make_float2(accumulators[mt][mr][0] * xs0 * ws0,
                                    accumulators[mt][mr][1] * xs0 * ws1));
                }
                if (ok1) {
                    common::store_vec(
                        partials + plane + static_cast<std::size_t>(gt1) * operands.rows + gr,
                        make_float2(accumulators[mt][mr][2] * xs1 * ws0,
                                    accumulators[mt][mr][3] * xs1 * ws1));
                }
            } else {
                if (r1 && ((operands.rows & 1) == 0)) {
                    if (ok0) {
                        common::store_vec(
                            partials + plane + static_cast<std::size_t>(gt0) * operands.rows + gr,
                            make_float2(accumulators[mt][mr][0] * xs0 * ws0,
                                        accumulators[mt][mr][1] * xs0 * ws1));
                    }
                    if (ok1) {
                        common::store_vec(
                            partials + plane + static_cast<std::size_t>(gt1) * operands.rows + gr,
                            make_float2(accumulators[mt][mr][2] * xs1 * ws0,
                                        accumulators[mt][mr][3] * xs1 * ws1));
                    }
                } else {
                    if (r0) {
                        if (ok0) {
                            partials[plane + static_cast<std::size_t>(gt0) * operands.rows + gr] =
                                accumulators[mt][mr][0] * xs0 * ws0;
                        }
                        if (ok1) {
                            partials[plane + static_cast<std::size_t>(gt1) * operands.rows + gr] =
                                accumulators[mt][mr][2] * xs1 * ws0;
                        }
                    }
                    if (r1) {
                        if (ok0) {
                            partials[plane + static_cast<std::size_t>(gt0) * operands.rows + gr + 1] =
                                accumulators[mt][mr][1] * xs0 * ws1;
                        }
                        if (ok1) {
                            partials[plane + static_cast<std::size_t>(gt1) * operands.rows + gr + 1] =
                                accumulators[mt][mr][3] * xs1 * ws1;
                        }
                    }
                }
            }
        }
    }
}

template <class Schedule, bool FullTokens, class Output, class Epilogue, bool TailSplit,
          bool PredicatedRows = false>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a8_tma_scheduled_kernel(
    const __grid_constant__ Fp8TmaDescriptors descriptors, Fp8A8Operands operands, Output output,
    Epilogue epilogue, RuntimeTileSchedule sched, float* __restrict__ partials) {
    constexpr int BT = Schedule::kBlockTokens, BR = Schedule::kBlockRows;
    constexpr int BK = Schedule::kBlockK, S = Schedule::kStages;
    const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tw.valid) { return; }
    const int row_begin   = tw.tile_m * BR;
    const int token_begin = tw.tile_n * BT;
    const int k_begin     = tw.k_tile_begin;
    const int tiles_k     = tw.k_tile_end - tw.k_tile_begin;

    extern __shared__ __align__(128) unsigned char fp8_tma_shared[];
    auto* activation = fp8_tma_shared;
    auto* weight     = activation + S * BT * BK;
    auto* full       = reinterpret_cast<std::uint64_t*>(
        fp8_tma_shared + fp8_tma_scratch_bytes<Schedule, Epilogue>);
    auto* empty = full + S;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < Schedule::kProducerThreads) {
        if (threadIdx.x == 0 && tiles_k > 0) {
            // Prefetch Stage-0 weight BEFORE PDL wait to overlap with upstream quantize.
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * BK);
            common::tma_load_2d(weight, &descriptors.weight, k_begin * BK, row_begin, full + 0);
            pdl::wait_for_dependencies();
            common::tma_load_2d(activation, &descriptors.activation, k_begin * BK, token_begin,
                                full + 0);
            for (int kt = 1; kt < tiles_k; ++kt) {
                const int stage = kt % S;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / S) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                common::tma_load_2d(activation + stage * BT * BK, &descriptors.activation,
                                    (k_begin + kt) * BK, token_begin, full + stage);
                common::tma_load_2d(weight + stage * BR * BK, &descriptors.weight,
                                    (k_begin + kt) * BK, row_begin, full + stage);
            }
        }
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int warp = tid >> 5, lane = tid & 31;
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt % S;
        common::cta_mbarrier_wait(full + stage, (kt / S) & 1U);
        fp8_mma_compute_stage<Schedule>(activation + stage * BT * BK, weight + stage * BR * BK,
                                        accumulators, warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(empty + stage);
    }

    if (tid == 0) { pdl::trigger_dependents(); }

    if constexpr (TailSplit) {
        if (tw.is_split_partial) {
            float* tile_base        = partials + static_cast<std::size_t>(tw.partial_slot) * BT * BR;
            const int warp_tok_base = (warp / Schedule::kWarpsRows) * Schedule::kWarpTokens;
            const int warp_row_base = (warp % Schedule::kWarpsRows) * Schedule::kWarpRows;
            const int lane_tok      = lane >> 2;
            const int lane_row      = 2 * (lane & 3);
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                const int lt0   = warp_tok_base + mt * 16 + lane_tok;
                const int lt1   = lt0 + 8;
                const int gt0   = token_begin + lt0;
                const int gt1   = token_begin + lt1;
                const bool ok0  = FullTokens || (gt0 < operands.tokens);
                const bool ok1  = FullTokens || (gt1 < operands.tokens);
                const float xs0 = ok0 ? __ldcg(operands.x_scales + gt0) : 0.0F;
                const float xs1 = ok1 ? __ldcg(operands.x_scales + gt1) : 0.0F;
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    const int lr    = warp_row_base + mr * 8 + lane_row;
                    const int gr    = row_begin + lr;
                    const float ws0 = (!PredicatedRows || gr < operands.rows)
                                          ? __bfloat162float(__ldg(operands.scales + gr))
                                          : 0.0F;
                    const float ws1 = (!PredicatedRows || gr + 1 < operands.rows)
                                          ? __bfloat162float(__ldg(operands.scales + gr + 1))
                                          : 0.0F;
                    if (ok0) {
                        common::store_vec(tile_base + lt0 * BR + lr,
                                          make_float2(accumulators[mt][mr][0] * xs0 * ws0,
                                                      accumulators[mt][mr][1] * xs0 * ws1));
                    }
                    if (ok1) {
                        common::store_vec(tile_base + lt1 * BR + lr,
                                          make_float2(accumulators[mt][mr][2] * xs1 * ws0,
                                                      accumulators[mt][mr][3] * xs1 * ws1));
                    }
                }
            }
            return;
        }
    }

    asm volatile("bar.sync 1, %0;" ::"r"(Schedule::kThreads - Schedule::kProducerThreads) : "memory");
    fp8_finish_mma_tile<Schedule, FullTokens, PredicatedRows>(
        output, epilogue, Fp8IdentityRows{}, fp8_tma_shared, accumulators, operands.x_scales,
        operands.scales, row_begin, token_begin, operands.rows, operands.tokens, warp, lane);
}

template <int BM, int BN, class Output, class Epilogue>
inline void launch_fp8_row_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                          std::int32_t m, std::int32_t n, Output output,
                                          Epilogue epilogue, cudaStream_t stream) {
    if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(m / BM), static_cast<unsigned>(n)),
                dim3(static_cast<unsigned>(std::max(32, BM / 8))), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, uniform_split_k_reduce_single_seg<BM, Epilogue>, partials, output.plan, m, n,
                sched.uniform_splits, epilogue));
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            const int tile_vecs = (BM >> 3) * BN;
            const int chunks    = (tile_vecs + 127) / 128;
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(sched.tail_tiles), static_cast<unsigned>(chunks)),
                dim3(128), 0, stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

template <class Schedule, class Output, class Epilogue>
void launch_fp8_a8_tma_mma_scheduled(const Fp8A8Operands& p, const RuntimeTileSchedule& sched,
                                     Output output, Epilogue epilogue, int dev, cudaStream_t stream,
                                     float* partials = nullptr, bool join_pdl = false) {
    constexpr bool kCanPredRows = std::is_same_v<Output, ContiguousBf16Output>;
    const bool full_tokens      = (p.tokens % Schedule::kBlockTokens) == 0;
    const bool pred_rows        = kCanPredRows && ((p.rows % Schedule::kBlockRows) != 0);

    if (sm12x::occ_probe_active()) [[unlikely]] {
        auto capture = [&]<bool Full, bool Pred>() {
            if (sched.split_k_mode == common::SplitKMode::Uniform) {
                (void)sm12x::maybe_capture_occ(
                    fp8_a8_tma_uniform_splitk_kernel<Schedule, Full, Pred>, Schedule::kThreads,
                    fp8_tma_storage_aligned_bytes<Schedule> + Schedule::kBarrierBytes);
            } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
                (void)sm12x::maybe_capture_occ(
                    fp8_a8_tma_scheduled_kernel<Schedule, Full, Output, Epilogue, true, Pred>,
                    Schedule::kThreads,
                    fp8_tma_scratch_bytes<Schedule, Epilogue> + Schedule::kBarrierBytes);
            } else {
                (void)sm12x::maybe_capture_occ(
                    fp8_a8_tma_scheduled_kernel<Schedule, Full, Output, Epilogue, false, Pred>,
                    Schedule::kThreads,
                    fp8_tma_scratch_bytes<Schedule, Epilogue> + Schedule::kBarrierBytes);
            }
        };
        if constexpr (kCanPredRows) {
            if (full_tokens) {
                if (pred_rows) capture.template operator()<true, true>();
                else capture.template operator()<true, false>();
            } else {
                if (pred_rows) capture.template operator()<false, true>();
                else capture.template operator()<false, false>();
            }
        } else {
            if (full_tokens) capture.template operator()<true, false>();
            else capture.template operator()<false, false>();
        }
        return;
    }

    validate_fp8_operands<Schedule>(p);
    if (p.k % Schedule::kBlockK)
        throw std::invalid_argument("FP8 TMA requires complete K tiles");
    if constexpr (!kCanPredRows) {
        if (p.rows % Schedule::kBlockRows)
            throw std::invalid_argument("FP8 TMA split output requires complete row tiles");
    }

    const Fp8TmaDescriptors descriptors{
        fp8_tma_map(p.x, p.tokens, p.k, Schedule::kBlockTokens, Schedule::kBlockK),
        fp8_tma_map(p.codes, p.rows, p.k, Schedule::kBlockRows, Schedule::kBlockK)};

    if (sched.split_k_mode == common::SplitKMode::Uniform) {
        if (!partials)
            throw std::invalid_argument("FP8 TMA Uniform Split-K requires partials");
        auto run_u = [&]<bool Full, bool Pred>() {
            constexpr auto kernel = fp8_a8_tma_uniform_splitk_kernel<Schedule, Full, Pred>;
            constexpr int bytes =
                fp8_tma_storage_aligned_bytes<Schedule> + Schedule::kBarrierBytes;
            const int dynamic = common::prepare_shared<bytes, kernel, true>(dev);
            if (join_pdl) {
                const pdl::LaunchConfig lcfg{dim3(static_cast<unsigned>(sched.grid_ctas)),
                                             dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(dynamic), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, descriptors, p, sched, partials));
            } else {
                kernel<<<sched.grid_ctas, Schedule::kThreads, dynamic, stream>>>(
                    descriptors, p, sched, partials);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if constexpr (kCanPredRows) {
            if (full_tokens) {
                if (pred_rows) run_u.template operator()<true, true>();
                else run_u.template operator()<true, false>();
            } else {
                if (pred_rows) run_u.template operator()<false, true>();
                else run_u.template operator()<false, false>();
            }
        } else {
            if (full_tokens) run_u.template operator()<true, false>();
            else run_u.template operator()<false, false>();
        }
        launch_fp8_row_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
            sched, partials, p.rows, p.tokens, output, epilogue, stream);
        return;
    }

    auto run_main = [&]<bool Full, bool Tail, bool Pred>() {
        constexpr auto kernel =
            fp8_a8_tma_scheduled_kernel<Schedule, Full, Output, Epilogue, Tail, Pred>;
        constexpr int bytes = fp8_tma_scratch_bytes<Schedule, Epilogue> + Schedule::kBarrierBytes;
        const int dynamic   = common::prepare_shared<bytes, kernel, true>(dev);
        if (join_pdl) {
            const pdl::LaunchConfig lcfg{dim3(static_cast<unsigned>(sched.grid_ctas)),
                                         dim3(Schedule::kThreads),
                                         static_cast<std::size_t>(dynamic), stream};
            CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, descriptors, p, output, epilogue, sched,
                                             partials));
        } else {
            kernel<<<sched.grid_ctas, Schedule::kThreads, dynamic, stream>>>(
                descriptors, p, output, epilogue, sched, partials);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    auto dispatch_main = [&]<bool Tail>() {
        if constexpr (kCanPredRows) {
            if (full_tokens) {
                if (pred_rows) run_main.template operator()<true, Tail, true>();
                else run_main.template operator()<true, Tail, false>();
            } else {
                if (pred_rows) run_main.template operator()<false, Tail, true>();
                else run_main.template operator()<false, Tail, false>();
            }
        } else {
            if (full_tokens) run_main.template operator()<true, Tail, false>();
            else run_main.template operator()<false, Tail, false>();
        }
    };

    if (sched.split_k_mode == common::SplitKMode::TailWave) {
        if (!partials)
            throw std::invalid_argument("FP8 TMA TailWave Split-K requires partials");
        dispatch_main.template operator()<true>();
        launch_fp8_row_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
            sched, partials, p.rows, p.tokens, output, epilogue, stream);
        return;
    }

    dispatch_main.template operator()<false>();
}

// ============================================================================
// Legacy / Paired-Row (SwiGLU) TMA FP8 A8 GEMM + PDL
// ============================================================================

template <class Schedule, bool FullTokens, class Output, class Epilogue, bool SplitK = false,
          class RowPolicy = Fp8IdentityRows>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a8_tma_mma_kernel(
    const __grid_constant__ Fp8TmaDescriptors descriptors, Fp8A8Operands operands, Output output,
    Epilogue epilogue, RowPolicy row_policy, int token_offset, int count, Fp8TmaSplitKPlan plan,
    float* partials, int raster_order = -1, int group_size = 1) {
    constexpr int BT = Schedule::kBlockTokens, BR = Schedule::kBlockRows;
    constexpr int BK = Schedule::kBlockK, S = Schedule::kStages;
    const int k = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    int tile = blockIdx.x, partial = -1, k_begin = 0, tiles_k = k / BK;
    if constexpr (SplitK) {
        if (tile >= plan.full_tiles) {
            partial          = tile - plan.full_tiles;
            const int base   = plan.split_ctas / plan.tail_tiles;
            const int extra  = plan.split_ctas % plan.tail_tiles;
            const int longer = extra * (base + 1);
            const int tail =
                partial < longer ? partial / (base + 1) : extra + (partial - longer) / base;
            const int part  = partial - plan.first_part(tail);
            const int parts = plan.parts(tail);
            tile            = plan.full_tiles + tail;
            k_begin         = tiles_k * part / parts;
            tiles_k         = tiles_k * (part + 1) / parts - k_begin;
        }
    }
    const int row_tiles = operands.rows / BR, token_tiles = common::div_up(count, BT);
    int row_tile, token_tile;
    if (raster_order >= 0)
        fp8_dynamic_tile_coordinates(tile, row_tiles, token_tiles, raster_order, group_size,
                                     row_tile, token_tile);
    else
        fp8_mma_tile_coordinates<Schedule>(tile, row_tiles, token_tiles, row_tile, token_tile);
    const int row_begin   = row_tile * (BR / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + token_tile * BT;

    extern __shared__ __align__(128) unsigned char fp8_tma_shared[];
    auto* activation = fp8_tma_shared;
    auto* weight     = activation + S * BT * BK;
    auto* full       = reinterpret_cast<std::uint64_t*>(fp8_tma_shared +
                                                        fp8_tma_scratch_bytes<Schedule, Epilogue>);
    auto* empty      = full + S;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < Schedule::kProducerThreads) {
        if (threadIdx.x == 0 && tiles_k > 0) {
            auto load_weight_stage = [&](int stage, int kt_abs) {
                if constexpr (RowPolicy::kPaired) {
                    constexpr int span = Schedule::kWarpRows / 2;
#pragma unroll
                    for (int local = 0; local < BR; local += span) {
                        common::tma_load_2d(weight + (stage * BR + local) * BK, &descriptors.weight,
                                            kt_abs * BK,
                                            row_policy.weight_row(row_begin, local, operands.rows),
                                            full + stage);
                    }
                } else {
                    common::tma_load_2d(weight + stage * BR * BK, &descriptors.weight, kt_abs * BK,
                                        row_begin, full + stage);
                }
            };
            common::cta_mbarrier_arrive_expect_tx(full + 0, (BT + BR) * BK);
            load_weight_stage(0, k_begin);
            pdl::wait_for_dependencies();
            common::tma_load_2d(activation, &descriptors.activation, k_begin * BK, token_begin,
                                full + 0);
            for (int kt = 1; kt < tiles_k; ++kt) {
                const int stage = kt % S;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / S) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                common::tma_load_2d(activation + stage * BT * BK, &descriptors.activation,
                                    (k_begin + kt) * BK, token_begin, full + stage);
                load_weight_stage(stage, k_begin + kt);
            }
        }
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int warp = tid >> 5, lane = tid & 31;
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4] = {};
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int stage = kt % S;
        common::cta_mbarrier_wait(full + stage, (kt / S) & 1U);
        fp8_mma_compute_stage<Schedule>(activation + stage * BT * BK, weight + stage * BR * BK,
                                        accumulators, warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(empty + stage);
    }
    if (tid == 0) { pdl::trigger_dependents(); }
    if constexpr (SplitK) {
        if (partial >= 0) {
#pragma unroll
            for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
                const int token =
                    warp / Schedule::kWarpsRows * Schedule::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                    const int row =
                        warp % Schedule::kWarpsRows * Schedule::kWarpRows + mr * 8 + 2 * (lane % 4);
                    float* destination =
                        partials + std::size_t(partial) * BT * BR + token * BR + row;
                    *reinterpret_cast<float2*>(destination) =
                        make_float2(accumulators[mt][mr][0], accumulators[mt][mr][1]);
                    *reinterpret_cast<float2*>(destination + 8 * BR) =
                        make_float2(accumulators[mt][mr][2], accumulators[mt][mr][3]);
                }
            }
            return;
        }
    }
    asm volatile("bar.sync 1, %0;" ::"r"(Schedule::kThreads - Schedule::kProducerThreads) : "memory");
    fp8_finish_mma_tile<Schedule, FullTokens>(
        output, epilogue, row_policy, fp8_tma_shared, accumulators, operands.x_scales,
        operands.scales, row_begin, token_begin, operands.rows, token_offset + count, warp, lane);
}

template <class Schedule, class Output, class Epilogue, class RowPolicy>
__global__ void fp8_a8_tma_split_k_reduce(Fp8A8Operands p, const float* partials, Output output,
                                          Epilogue epilogue, RowPolicy row_policy,
                                          Fp8TmaSplitKPlan plan, int token_offset, int count,
                                          int raster_order = -1, int group_size = 1) {
    pdl::wait_for_dependencies();
    constexpr int BT = Schedule::kBlockTokens, BR = Schedule::kBlockRows;
    constexpr int stored_rows    = BR / (RowPolicy::kPaired ? 2 : 1);
    constexpr int chunk_elements = BT * stored_rows / Schedule::kReductionBlocks;
    const int tail               = blockIdx.x / Schedule::kReductionBlocks;
    const int chunk              = blockIdx.x % Schedule::kReductionBlocks;
    int row_tile, token_tile;
    if (raster_order >= 0)
        fp8_dynamic_tile_coordinates(plan.full_tiles + tail, p.rows / BR,
                                     common::div_up(count, BT), raster_order, group_size,
                                     row_tile, token_tile);
    else
        fp8_mma_tile_coordinates<Schedule>(plan.full_tiles + tail, p.rows / BR,
                                           common::div_up(count, BT), row_tile, token_tile);
    const int first = plan.first_part(tail), parts = plan.parts(tail);
    const int row_begin    = row_tile * stored_rows;
    const auto& tile_output = linear_output_tile<stored_rows>(output, row_begin);
    for (int index = chunk * chunk_elements + threadIdx.x * 2; index < (chunk + 1) * chunk_elements;
         index += blockDim.x * 2) {
        const int token_local = index / stored_rows;
        const int token       = token_offset + token_tile * BT + token_local;
        const int output_row  = index % stored_rows;
        const int row         = row_begin + output_row;
        if (token < token_offset + count) {
            const auto sum_pair = [&](int local_row) {
                float2 sum{};
                for (int part = 0; part < parts; ++part) {
                    const auto value = *reinterpret_cast<const float2*>(
                        partials + std::size_t(first + part) * BT * BR + token_local * BR +
                        local_row);
                    sum.x += value.x;
                    sum.y += value.y;
                }
                const int parent  = row_policy.weight_row(row_begin, local_row, p.rows);
                const float scale = __ldcg(p.x_scales + token);
                sum.x             = sum.x * scale * __bfloat162float(p.scales[parent]);
                sum.y             = sum.y * scale * __bfloat162float(p.scales[parent + 1]);
                return sum;
            };
            float2 value;
            if constexpr (RowPolicy::kPaired) {
                constexpr int half_warp = Schedule::kWarpRows / 2;
                const int gate_row =
                    (output_row / half_warp) * Schedule::kWarpRows + output_row % half_warp;
                const float2 gate = sum_pair(gate_row);
                const float2 up   = sum_pair(gate_row + half_warp);
                value             = make_float2(epilogue.apply_pair(row, token, gate.x, up.x),
                                                epilogue.apply_pair(row + 1, token, gate.y, up.y));
            } else {
                value = fp8_apply_row_pair(epilogue, row, row + 1, token, sum_pair(output_row));
            }
            if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
                *reinterpret_cast<__nv_bfloat162*>(tile_output.at(row, token)) =
                    __floats2bfloat162_rn(value.x, value.y);
            } else {
                tile_output.store(row, token, value.x);
                tile_output.store(row + 1, token, value.y);
            }
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <class Schedule, class Output, class Epilogue, class RowPolicy = Fp8IdentityRows>
void launch_fp8_a8_tma_mma(const Fp8A8Operands& p, Output output, Epilogue epilogue,
                           int dev, cudaStream_t stream, float* partials = nullptr,
                           int wave_ctas = Schedule::kSplitWaveCtas,
                           RowPolicy row_policy = {}, int raster_order = -1,
                           int group_size = 1, bool join_pdl = false) {
    constexpr bool kCanSplit =
        Schedule::kSplitWaveCtas > 0 && std::is_same_v<Output, ContiguousBf16Output>;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (p.tokens % Schedule::kBlockTokens) == 0;
        constexpr int bytes =
            fp8_tma_scratch_bytes<Schedule, Epilogue> + Schedule::kBarrierBytes;
        auto capture = [&]<bool Full, bool Split>() {
            (void)sm12x::maybe_capture_occ(
                fp8_a8_tma_mma_kernel<Schedule, Full, Output, Epilogue, Split, RowPolicy>,
                Schedule::kThreads, bytes);
        };
        if constexpr (kCanSplit) {
            if (partials != nullptr) {
                if (full) capture.template operator()<true, true>();
                else capture.template operator()<false, true>();
                return;
            }
        }
        if (full) capture.template operator()<true, false>();
        else capture.template operator()<false, false>();
        return;
    }
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK)
        throw std::invalid_argument("FP8 TMA requires complete row/K tiles");
    if constexpr (RowPolicy::kPaired) {
        static_assert(RowPolicy::kWarpPaired && RowPolicy::kContiguousPairs);
        static_assert(Schedule::kWarpRows % 16 == 0);
    }
    constexpr int weight_span = RowPolicy::kPaired ? Schedule::kWarpRows / 2 : Schedule::kBlockRows;
    const Fp8TmaDescriptors descriptors{
        fp8_tma_map(p.x, p.tokens, p.k, Schedule::kBlockTokens, Schedule::kBlockK),
        fp8_tma_map(p.codes, p.rows, p.k, weight_span, Schedule::kBlockK)};
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const int blocks =
            p.rows / Schedule::kBlockRows * common::div_up(count, Schedule::kBlockTokens);
        const auto plan   = fp8_tma_split_k_plan<Schedule>(blocks, p.k, wave_ctas);
        const auto launch = [&]<bool Full, bool Split>() {
            constexpr auto kernel =
                fp8_a8_tma_mma_kernel<Schedule, Full, Output, Epilogue, Split, RowPolicy>;
            constexpr int bytes =
                fp8_tma_scratch_bytes<Schedule, Epilogue> + Schedule::kBarrierBytes;
            const int dynamic = common::prepare_shared<bytes, kernel, true>(dev);
            const int grid    = Split ? plan.full_tiles + plan.split_ctas : blocks;
            if (join_pdl) {
                const pdl::LaunchConfig lcfg{dim3(static_cast<unsigned>(grid)),
                                             dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(dynamic), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, descriptors, p, output, epilogue,
                                                 row_policy, offset, count, plan, partials,
                                                 raster_order, group_size));
            } else {
                kernel<<<grid, Schedule::kThreads, dynamic, stream>>>(
                    descriptors, p, output, epilogue, row_policy, offset, count, plan, partials,
                    raster_order, group_size);
                CUDA_CHECK(cudaGetLastError());
            }
            if constexpr (Split) {
                const pdl::LaunchConfig rcfg{
                    dim3(static_cast<unsigned>(plan.tail_tiles * Schedule::kReductionBlocks)),
                    dim3(256), 0, stream};
                CUDA_CHECK(pdl::launch_dependent(
                    rcfg, fp8_a8_tma_split_k_reduce<Schedule, Output, Epilogue, RowPolicy>, p,
                    partials, output, epilogue, row_policy, plan, offset, count, raster_order,
                    group_size));
            }
        };
        if constexpr (kCanSplit) {
            static_assert(
                (!RowPolicy::kPaired && requires { epilogue.apply(0, 0, 0.0f); }) ||
                    (RowPolicy::kPaired && requires { epilogue.apply_pair(0, 0, 0.0f, 0.0f); }),
                "FP8 TMA split-K requires a scalar or paired epilogue after reduction");
            if (plan.split_ctas && partials != nullptr) {
                if (count % Schedule::kBlockTokens == 0)
                    launch.template operator()<true, true>();
                else
                    launch.template operator()<false, true>();
                return;
            }
        }
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true, false>();
        else
            launch.template operator()<false, false>();
    });
}

} // namespace ninfer::ops::sm12x::fp8_row
