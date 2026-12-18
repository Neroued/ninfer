#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/linear/q5/q5_a16_sliced_k_mma.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::q5 {

struct Q5SlicedNullTag {};

template <class Schedule, class Output, class Epilogue,
          class RowPolicy = Q5IdentityRows<Schedule::kBlockRows>>
void launch_q5_a16_sliced_k_mma(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                                cudaStream_t stream, RowPolicy row_policy = {},
                                float* split_partials = nullptr,
                                const RuntimeTileSchedule* sched = nullptr) {
    constexpr bool kRowPaired = []() constexpr {
        if constexpr (requires { RowPolicy::kPaired; }) return RowPolicy::kPaired;
        else return false;
    }();
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const int output_rows = row_policy.output_rows(operands.rows);
        const bool full       = operands.rows % Schedule::kBlockRows == 0 &&
                                output_rows % RowPolicy::kOutputRowsPerCta == 0 &&
                                operands.k == operands.padded_k &&
                                operands.k % Schedule::kBlockK == 0;
        const bool full_tok = operands.tokens % Schedule::kTokenCapacity == 0;
        auto cap            = [&]<bool F, bool FT>() {
            if constexpr (!kRowPaired) {
                if (sched != nullptr && sched->split_k_mode == common::SplitKMode::Uniform) {
                    (void)sm12x::maybe_capture_occ(
                        q5_a16_sliced_k_mma_kernel<Schedule, F, FT, Q5SlicedNullTag,
                                                   Q5SlicedNullTag, RowPolicy,
                                                   Q5SlicedSplitMode::Uniform>,
                        Schedule::kThreads, 0);
                    return;
                }
                if (sched != nullptr && sched->split_k_mode == common::SplitKMode::TailWave) {
                    (void)sm12x::maybe_capture_occ(
                        q5_a16_sliced_k_mma_kernel<Schedule, F, FT, Output, Epilogue, RowPolicy,
                                                   Q5SlicedSplitMode::TailWave>,
                        Schedule::kThreads, 0);
                    return;
                }
            }
            (void)sm12x::maybe_capture_occ(
                q5_a16_sliced_k_mma_kernel<Schedule, F, FT, Output, Epilogue, RowPolicy,
                                           Q5SlicedSplitMode::None>,
                Schedule::kThreads, 0);
        };
        if (full && full_tok) cap.template operator()<true, true>();
        else if (full) cap.template operator()<true, false>();
        else if (full_tok) cap.template operator()<false, true>();
        else cap.template operator()<false, false>();
        return;
    }

    validate_q5_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 MMA requires K aligned to 8");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument("Q5 sliced-K static geometry requires K == padded K");
    }

    const int output_rows = row_policy.output_rows(operands.rows);
    const common::RasterPlan rast =
        sched != nullptr ? common::RasterPlan{sched->raster_order, sched->group_size}
                         : common::RasterPlan{};
    common::SplitKPlan sk{};
    if constexpr (!kRowPaired) {
        if (split_partials != nullptr && sched != nullptr) {
            if (sched->split_k_mode == common::SplitKMode::Uniform && sched->uniform_splits > 1) {
                sk = {common::SplitKMode::Uniform, sched->uniform_splits};
            } else if (sched->split_k_mode == common::SplitKMode::TailWave &&
                       sched->tail_tiles > 0 && sched->split_ctas > sched->tail_tiles) {
                sk = {common::SplitKMode::TailWave, 1, sched->full_tiles, sched->tail_tiles,
                      sched->split_ctas};
            }
        }
    }

    const RuntimeTileSchedule eff_sched = make_runtime_schedule(
        output_rows, operands.tokens, operands.k, RowPolicy::kOutputRowsPerCta,
        Schedule::kTokenCapacity, Schedule::kBlockK, rast, sk);
    const bool full = operands.rows % Schedule::kBlockRows == 0 &&
                      output_rows % RowPolicy::kOutputRowsPerCta == 0 &&
                      operands.k == operands.padded_k && operands.k % Schedule::kBlockK == 0 &&
                      reinterpret_cast<std::uintptr_t>(operands.scales) %
                              (Schedule::kKWarps * sizeof(__half)) ==
                          0;
    const bool full_tokens = operands.tokens % Schedule::kTokenCapacity == 0;
    const dim3 grid(static_cast<unsigned>(eff_sched.grid_ctas));

    if constexpr (!kRowPaired) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform) {
            auto launch_u = [&]<bool F, bool FT>() {
                q5_a16_sliced_k_mma_kernel<Schedule, F, FT, Q5SlicedNullTag, Q5SlicedNullTag,
                                           RowPolicy, Q5SlicedSplitMode::Uniform>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        operands.x, operands.codes, operands.high, operands.scales,
                        Q5SlicedNullTag{}, Q5SlicedNullTag{}, operands.rows, operands.k,
                        operands.tokens, operands.padded_k, 0, row_policy, eff_sched,
                        split_partials, operands.tokens);
            };
            if (full && full_tokens) launch_u.template operator()<true, true>();
            else if (full) launch_u.template operator()<true, false>();
            else if (full_tokens) launch_u.template operator()<false, true>();
            else launch_u.template operator()<false, false>();
            CUDA_CHECK(cudaGetLastError());
            launch_q5_split_k_reduce<Schedule::kBlockRows, Schedule::kTokenCapacity>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (eff_sched.split_k_mode == common::SplitKMode::TailWave) {
            auto launch_tw = [&]<bool F, bool FT>() {
                q5_a16_sliced_k_mma_kernel<Schedule, F, FT, Output, Epilogue, RowPolicy,
                                           Q5SlicedSplitMode::TailWave>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        operands.x, operands.codes, operands.high, operands.scales, output,
                        epilogue, operands.rows, operands.k, operands.tokens, operands.padded_k, 0,
                        row_policy, eff_sched, split_partials, operands.tokens);
            };
            if (full && full_tokens) launch_tw.template operator()<true, true>();
            else if (full) launch_tw.template operator()<true, false>();
            else if (full_tokens) launch_tw.template operator()<false, true>();
            else launch_tw.template operator()<false, false>();
            CUDA_CHECK(cudaGetLastError());
            launch_q5_split_k_reduce<Schedule::kBlockRows, Schedule::kTokenCapacity>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    auto launch_d = [&]<bool F, bool FT>() {
        q5_a16_sliced_k_mma_kernel<Schedule, F, FT, Output, Epilogue, RowPolicy,
                                   Q5SlicedSplitMode::None>
            <<<grid, Schedule::kThreads, 0, stream>>>(
                operands.x, operands.codes, operands.high, operands.scales, output, epilogue,
                operands.rows, operands.k, operands.tokens, operands.padded_k, 0, row_policy,
                eff_sched);
    };
    if (full && full_tokens) launch_d.template operator()<true, true>();
    else if (full) launch_d.template operator()<true, false>();
    else if (full_tokens) launch_d.template operator()<false, true>();
    else launch_d.template operator()<false, false>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::q5
