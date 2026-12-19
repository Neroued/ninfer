#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"

#include "cuda_bridge.h"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"
#include "shared/sm12x/linear/q4/q4_a16_mma.cuh"

namespace ninfer::ops::sm12x::q4 {

template <class Schedule, bool Paired = false, class Output, class Epilogue = IdentityEpilogue>
void launch_q4_a16_mma(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                       cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full_rows_k = (operands.rows % Schedule::kBlockRows) == 0 &&
                                 operands.k == operands.padded_k &&
                                 (operands.k % Schedule::kBlockK) == 0;
        const bool full_tokens = (operands.tokens % Schedule::kBlockTokens) == 0;
        if (full_rows_k && full_tokens) {
            (void)sm12x::maybe_capture_occ(
                q4_a16_mma_kernel<Schedule, true, Output, Epilogue, true, Paired>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q4_a16_mma_kernel<Schedule, false, Output, Epilogue, false, Paired>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q4_operands(operands);
    if (operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q4 MMA padded K must contain complete K tiles");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(
                static_cast<unsigned>(Paired ? common::div_up(operands.rows / 2, Schedule::kBlockRows / 2)
                                             : common::div_up(operands.rows, Schedule::kBlockRows)),
                static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
            const auto* x          = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full_rows_k = operands.rows % Schedule::kBlockRows == 0 &&
                                     operands.k == operands.padded_k &&
                                     operands.k % Schedule::kBlockK == 0;
            const bool full_tokens = count % Schedule::kBlockTokens == 0;
            const auto launch      = [&]<bool FullRowsK, bool FullTokens>() {
                q4_a16_mma_kernel<Schedule, FullRowsK, Output, Epilogue, FullTokens, Paired>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        x, operands.codes, operands.scales, output, epilogue, operands.rows,
                        operands.k, count, operands.padded_k, offset);
            };
            constexpr bool independent_tokens = [] {
                if constexpr (requires { Schedule::kIndependentTokenTail; })
                    return Schedule::kIndependentTokenTail;
                else
                    return false;
            }();
            if constexpr (independent_tokens) {
                // Keep one token-tail variant across full and partial tiles. Row/K bounds
                // remain independent, without changing register policy at exact token tiles.
                if (full_rows_k)
                    launch.template operator()<true, false>();
                else
                    launch.template operator()<false, false>();
            } else {
                if (full_rows_k && full_tokens)
                    launch.template operator()<true, true>();
                else
                    launch.template operator()<false, false>();
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

} // namespace ninfer::ops::sm12x::q4
