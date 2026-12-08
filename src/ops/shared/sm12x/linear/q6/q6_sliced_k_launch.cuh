#pragma once

#include "ops/shared/cuda/primitives/launch.h"
#include "ops/common/numeric/math.h"
#include "ninfer/core/device.h"
#include "ops/shared/sm12x/linear/core/tile_scheduler.cuh"
#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/epilogue/epilogue.cuh"
#include "ops/shared/sm12x/linear/q6/q6_operands.cuh"
#include "ops/shared/sm12x/linear/q6/q6_a16_sliced_k_mma.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::q6 {

struct Q6SlicedNullTag {};

template <class Schedule, class Output, class Epilogue = IdentityEpilogue>
void launch_q6_a16_sliced_k_mma(const Q6LinearOperands& operands, Output output, Epilogue epilogue,
                                cudaStream_t stream, float* split_partials = nullptr,
                                const RuntimeTileSchedule* sched = nullptr) {
    validate_q6_operands(operands);
    const int total_tiles = (operands.k / 64 + Schedule::kKWarps - 1) / Schedule::kKWarps;
    int eff_splits        = 1;
    if (split_partials != nullptr && sched != nullptr &&
        sched->split_k_mode == common::SplitKMode::Uniform && sched->uniform_splits > 1) {
        eff_splits = std::min<int>(sched->uniform_splits, total_tiles);
    }

    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(
                static_cast<unsigned>(common::div_up(operands.rows, Schedule::kBlockRows)),
                static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)),
                static_cast<unsigned>(eff_splits));
            const auto* x = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full =
                operands.rows % Schedule::kBlockRows == 0 && count % Schedule::kBlockTokens == 0 &&
                operands.k == operands.padded_k && operands.k % Schedule::kBlockK == 0 &&
                reinterpret_cast<std::uintptr_t>(operands.scales) %
                        (Schedule::kKWarps * sizeof(__half)) ==
                    0;
            if (eff_splits >= 2) {
                if (full) {
                    q6_a16_sliced_k_mma_kernel<Schedule, true, Q6SlicedNullTag, Q6SlicedNullTag, true>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, Q6SlicedNullTag{},
                            Q6SlicedNullTag{}, operands.rows, operands.k, count, operands.padded_k,
                            offset, split_partials, operands.tokens);
                } else {
                    q6_a16_sliced_k_mma_kernel<Schedule, false, Q6SlicedNullTag, Q6SlicedNullTag, true>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, Q6SlicedNullTag{},
                            Q6SlicedNullTag{}, operands.rows, operands.k, count, operands.padded_k,
                            offset, split_partials, operands.tokens);
                }
            } else {
                if (full) {
                    q6_a16_sliced_k_mma_kernel<Schedule, true><<<grid, Schedule::kThreads, 0, stream>>>(
                        x, operands.codes, operands.high, operands.scales, output, epilogue,
                        operands.rows, operands.k, count, operands.padded_k, offset);
                } else {
                    q6_a16_sliced_k_mma_kernel<Schedule, false>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, output, epilogue,
                            operands.rows, operands.k, count, operands.padded_k, offset);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        });

    if (eff_splits >= 2) {
        RuntimeTileSchedule eff_sched = *sched;
        eff_sched.split_k_mode        = common::SplitKMode::Uniform;
        eff_sched.uniform_splits      = eff_splits;
        launch_split_k_reduce(eff_sched, split_partials, operands.rows, operands.tokens,
                              Schedule::kBlockRows, Schedule::kBlockTokens, output, epilogue,
                              stream);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::q6
