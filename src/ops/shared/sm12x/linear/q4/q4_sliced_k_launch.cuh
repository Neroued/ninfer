#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"
#include "shared/sm12x/linear/q4/q4_a16_sliced_k_mma.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::q4 {

struct Q4SlicedNullTag {};

template <class Schedule, class Output, class Epilogue,
          class RowPolicy = Q4IdentityRows<Schedule::kBlockRows>>
void launch_q4_a16_sliced_k_mma(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                                cudaStream_t stream, RowPolicy row_policy = {},
                                float* split_partials = nullptr,
                                const RuntimeTileSchedule* sched = nullptr) {
    constexpr bool kRowPaired = []() constexpr {
        if constexpr (requires { RowPolicy::kPaired; }) { return RowPolicy::kPaired; }
        else { return false; }
    }();
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const int output_rows = row_policy.output_rows(operands.rows);
        const bool full       = (operands.rows % Schedule::kBlockRows) == 0 &&
                                (output_rows % RowPolicy::kOutputRowsPerCta) == 0 &&
                                operands.k == operands.padded_k &&
                                (operands.k % Schedule::kBlockK) == 0;
        const bool full_tokens = (operands.tokens % Schedule::kTokenCapacity) == 0;
        const bool split_k     = !kRowPaired && sched != nullptr &&
                                 sched->split_k_mode == common::SplitKMode::Uniform &&
                                 sched->uniform_splits > 1;
        auto probe = [&]<bool Full, bool FullTokens>() {
            if constexpr (!kRowPaired) {
                if (split_k) {
                    (void)sm12x::maybe_capture_occ(
                        q4_a16_sliced_k_mma_kernel<Schedule, Full, FullTokens, Q4SlicedNullTag,
                                                   Q4SlicedNullTag, RowPolicy, true>,
                        Schedule::kThreads, 0);
                    return;
                }
            }
            (void)sm12x::maybe_capture_occ(
                q4_a16_sliced_k_mma_kernel<Schedule, Full, FullTokens, Output, Epilogue, RowPolicy,
                                           false>,
                Schedule::kThreads, 0);
        };
        if (full && full_tokens) probe.template operator()<true, true>();
        else if (full) probe.template operator()<true, false>();
        else if (full_tokens) probe.template operator()<false, true>();
        else probe.template operator()<false, false>();
        return;
    }
    validate_q4_operands(operands);
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument("Q4 sliced-K static geometry requires K == padded K");
    }
    const int total_tiles = (operands.k / 64 + Schedule::kKWarps - 1) / Schedule::kKWarps;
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
                    q4_a16_sliced_k_mma_kernel<Schedule, Full, FullTokens, Q4SlicedNullTag,
                                               Q4SlicedNullTag, RowPolicy, true>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.scales, Q4SlicedNullTag{},
                            Q4SlicedNullTag{}, operands.rows, operands.k, count, operands.padded_k,
                            offset, row_policy, split_partials, operands.tokens);
                };
                if (full && full_tokens) launch.template operator()<true, true>();
                else if (full) launch.template operator()<true, false>();
                else if (full_tokens) launch.template operator()<false, true>();
                else launch.template operator()<false, false>();
            } else {
                const auto launch = [&]<bool Full, bool FullTokens>() {
                    q4_a16_sliced_k_mma_kernel<Schedule, Full, FullTokens>
                        <<<grid, Schedule::kThreads, 0, stream>>>(
                            x, operands.codes, operands.scales, output, epilogue, operands.rows,
                            operands.k, count, operands.padded_k, offset, row_policy);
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
            launch_q4_split_k_reduce<Schedule::kBlockRows, Schedule::kTokenCapacity>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}
} // namespace ninfer::ops::sm12x::q4
