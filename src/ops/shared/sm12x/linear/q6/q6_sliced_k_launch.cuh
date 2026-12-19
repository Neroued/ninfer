#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q6/q6_operands.cuh"
#include "shared/sm12x/linear/q6/q6_a16_sliced_k_mma.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::q6 {

struct Q6SlicedNullTag {};

template <class Schedule, class Output, class Epilogue = IdentityEpilogue,
          class RowPolicy = Q6IdentityRows<Schedule::kBlockRows>>
void launch_q6_a16_sliced_k_mma(const Q6LinearOperands& operands, Output output, Epilogue epilogue,
                                cudaStream_t stream, RowPolicy row_policy = {},
                                float* split_partials = nullptr,
                                const RuntimeTileSchedule* sched = nullptr) {
    constexpr bool kRowPaired = []() constexpr {
        if constexpr (requires { RowPolicy::kPaired; }) return RowPolicy::kPaired;
        else return false;
    }();
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool want_sk = !kRowPaired && sched != nullptr &&
                             sched->split_k_mode == common::SplitKMode::Uniform &&
                             sched->uniform_splits > 1;
        const bool full = (operands.rows % Schedule::kBlockRows == 0) &&
                          (operands.tokens % Schedule::kBlockTokens == 0) &&
                          (operands.k % Schedule::kBlockK == 0);
        if constexpr (!kRowPaired) {
            if (want_sk) {
                if (full) {
                    (void)sm12x::maybe_capture_occ(
                        q6_a16_sliced_k_mma_kernel<Schedule, true, Q6SlicedNullTag, Q6SlicedNullTag,
                                                   RowPolicy, true>,
                        Schedule::kThreads, 0);
                } else {
                    (void)sm12x::maybe_capture_occ(
                        q6_a16_sliced_k_mma_kernel<Schedule, false, Q6SlicedNullTag,
                                                   Q6SlicedNullTag, RowPolicy, true>,
                        Schedule::kThreads, 0);
                }
                return;
            }
        }
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q6_a16_sliced_k_mma_kernel<Schedule, true, Output, Epilogue, RowPolicy, false>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q6_a16_sliced_k_mma_kernel<Schedule, false, Output, Epilogue, RowPolicy, false>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q6_operands(operands);
    const int total_tiles = (operands.k / 64 + Schedule::kKWarps - 1) / Schedule::kKWarps;
    int eff_splits        = 1;
    if constexpr (!kRowPaired) {
        if (split_partials != nullptr && sched != nullptr &&
            sched->split_k_mode == common::SplitKMode::Uniform && sched->uniform_splits > 1) {
            eff_splits = std::min<int>(sched->uniform_splits, total_tiles);
        }
    }

    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const int output_rows = row_policy.output_rows(operands.rows);
            const dim3 grid(
                static_cast<unsigned>(common::div_up(output_rows, RowPolicy::kOutputRowsPerCta)),
                static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)),
                static_cast<unsigned>(eff_splits));
            const auto* x = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full =
                operands.rows % Schedule::kBlockRows == 0 &&
                output_rows % RowPolicy::kOutputRowsPerCta == 0 &&
                count % Schedule::kBlockTokens == 0 &&
                operands.k == operands.padded_k && operands.k % Schedule::kBlockK == 0 &&
                reinterpret_cast<std::uintptr_t>(operands.scales) %
                        (Schedule::kKWarps * sizeof(__half)) ==
                    0;
            if (eff_splits >= 2) {
                if (full) {
                    q6_a16_sliced_k_mma_kernel<Schedule, true, Q6SlicedNullTag, Q6SlicedNullTag,
                                               RowPolicy, true>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, Q6SlicedNullTag{},
                            Q6SlicedNullTag{}, operands.rows, operands.k, count, operands.padded_k,
                            offset, row_policy, split_partials, operands.tokens);
                } else {
                    q6_a16_sliced_k_mma_kernel<Schedule, false, Q6SlicedNullTag, Q6SlicedNullTag,
                                               RowPolicy, true>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, Q6SlicedNullTag{},
                            Q6SlicedNullTag{}, operands.rows, operands.k, count, operands.padded_k,
                            offset, row_policy, split_partials, operands.tokens);
                }
            } else {
                if (full) {
                    q6_a16_sliced_k_mma_kernel<Schedule, true, Output, Epilogue, RowPolicy, false>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, output, epilogue,
                            operands.rows, operands.k, count, operands.padded_k, offset, row_policy);
                } else {
                    q6_a16_sliced_k_mma_kernel<Schedule, false, Output, Epilogue, RowPolicy, false>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, output, epilogue,
                            operands.rows, operands.k, count, operands.padded_k, offset, row_policy);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        });

    if constexpr (!kRowPaired) {
        if (eff_splits >= 2) {
            RuntimeTileSchedule eff_sched = *sched;
            eff_sched.split_k_mode        = common::SplitKMode::Uniform;
            eff_sched.uniform_splits      = eff_splits;
            launch_q6_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::sm12x::q6
