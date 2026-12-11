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
    if (sm12x::maybe_capture_occ(
            q5_a16_sliced_k_mma_kernel<Schedule, true, true, Output, Epilogue, RowPolicy, false>,
            Schedule::kThreads, 0)) {
        return;
    }
    validate_q5_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 MMA requires K aligned to 8");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument("Q5 sliced-K static geometry requires K == padded K");
    }
    constexpr bool kRowPaired = []() constexpr {
        if constexpr (requires { RowPolicy::kPaired; }) return RowPolicy::kPaired;
        else return false;
    }();
    const int total_tiles = ((operands.k + 63) / 64 + Schedule::kKWarps - 1) / Schedule::kKWarps;
    int eff_splits        = 1;
    if constexpr (!kRowPaired) {
        if (split_partials != nullptr && sched != nullptr &&
            sched->split_k_mode == common::SplitKMode::Uniform && sched->uniform_splits > 1) {
            eff_splits = std::min<int>(sched->uniform_splits, total_tiles);
        }
    }

    common::for_each_token_slice(
        operands.tokens, Schedule::kTokenCapacity, [&](int offset, int count) {
            const int output_rows = row_policy.output_rows(operands.rows);
            const dim3 grid(common::div_up(output_rows, RowPolicy::kOutputRowsPerCta),
                            common::div_up(count, Schedule::kTokenCapacity),
                            static_cast<unsigned>(eff_splits));
            const auto* x   = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full = operands.rows % Schedule::kBlockRows == 0 &&
                              output_rows % RowPolicy::kOutputRowsPerCta == 0 &&
                              operands.k == operands.padded_k &&
                              operands.k % Schedule::kBlockK == 0 &&
                              reinterpret_cast<std::uintptr_t>(operands.scales) %
                                      (Schedule::kKWarps * sizeof(__half)) ==
                                  0;
            const bool full_tokens = count % Schedule::kTokenCapacity == 0;
            if (eff_splits >= 2) {
                const auto launch = [&]<bool Full, bool FullTokens>() {
                    q5_a16_sliced_k_mma_kernel<Schedule, Full, FullTokens, Q5SlicedNullTag,
                                               Q5SlicedNullTag, RowPolicy, true>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, Q5SlicedNullTag{},
                            Q5SlicedNullTag{}, operands.rows, operands.k, count, operands.padded_k,
                            offset, row_policy, split_partials, operands.tokens);
                };
                if (full && full_tokens) launch.template operator()<true, true>();
                else if (full) launch.template operator()<true, false>();
                else if (full_tokens) launch.template operator()<false, true>();
                else launch.template operator()<false, false>();
            } else {
                const auto launch = [&]<bool Full, bool FullTokens>() {
                    q5_a16_sliced_k_mma_kernel<Schedule, Full, FullTokens>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.high, operands.scales, output, epilogue,
                            operands.rows, operands.k, count, operands.padded_k, offset, row_policy);
                };
                if (full && full_tokens) launch.template operator()<true, true>();
                else if (full) launch.template operator()<true, false>();
                else if (full_tokens) launch.template operator()<false, true>();
                else launch.template operator()<false, false>();
            }
            CUDA_CHECK(cudaGetLastError());
        });

    if constexpr (!kRowPaired) {
        if (eff_splits >= 2) {
            RuntimeTileSchedule eff_sched = *sched;
            eff_sched.split_k_mode        = common::SplitKMode::Uniform;
            eff_sched.uniform_splits      = eff_splits;
            launch_split_k_reduce(eff_sched, split_partials, operands.rows, operands.tokens,
                                  Schedule::kBlockRows, Schedule::kTokenCapacity, output, epilogue,
                                  stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}
} // namespace ninfer::ops::sm12x::q5
