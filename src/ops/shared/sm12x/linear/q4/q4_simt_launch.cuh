#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/q4/q4_a16_simt.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"

namespace ninfer::ops::sm12x::q4 {
template <class Schedule, bool Full, bool FullK, bool TriggerPdl, bool JoinPdl, bool Dependent,
          bool Paired, class Output, class Epilogue>
void launch_q4_a16_simt_slice(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                              int token_begin, int tokens, cudaStream_t stream) {
    const dim3 grid(Paired ? common::div_up(operands.rows / 2, Schedule::kBlockRows / 2)
                           : common::div_up(operands.rows, Schedule::kBlockRows),
                    common::div_up(tokens, Schedule::kBlockTokens));
    const dim3 block(Schedule::kThreads);
    const auto* x = operands.x + static_cast<std::int64_t>(token_begin) * operands.k;
    if constexpr (Dependent) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream},
            q4_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, TriggerPdl, JoinPdl, Paired>,
            x, operands.codes, operands.scales, output, epilogue, operands.rows, operands.k, tokens,
            operands.padded_k, token_begin));
    } else {
        q4_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, TriggerPdl, JoinPdl, Paired>
            <<<grid, block, 0, stream>>>(x, operands.codes, operands.scales, output, epilogue,
                                         operands.rows, operands.k, tokens, operands.padded_k,
                                         token_begin);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          bool Paired = false, class Output, class Epilogue>
void launch_q4_a16_simt(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        constexpr int W   = Schedule::kWarpsPerRow;
        const bool full_k = !Schedule::kPredicated && (operands.k / 128) % W == 0 &&
                            (operands.k / 64 / W) % Schedule::kGroupsPerWarpStage == 0;
        const bool full = !Schedule::kPredicated && (operands.rows % Schedule::kBlockRows) == 0 &&
                          (operands.tokens % Schedule::kBlockTokens) == 0;
        if (full && full_k) {
            (void)sm12x::maybe_capture_occ(
                q4_a16_simt_kernel<Schedule, true, true, Output, Epilogue, TriggerPdl, JoinPdl,
                                   Paired>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q4_a16_simt_kernel<Schedule, false, false, Output, Epilogue, TriggerPdl, JoinPdl,
                                   Paired>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q4_operands(operands);
    constexpr int W   = Schedule::kWarpsPerRow;
    const bool full_k = !Schedule::kPredicated && (operands.k / 128) % W == 0 &&
                        (operands.k / 64 / W) % Schedule::kGroupsPerWarpStage == 0;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const bool full = !Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                              count % Schedule::kBlockTokens == 0;
            if (full && full_k)
                launch_q4_a16_simt_slice<Schedule, true, true, TriggerPdl, JoinPdl, Dependent, Paired>(
                    operands, output, epilogue, offset, count, stream);
            else if (full)
                launch_q4_a16_simt_slice<Schedule, true, false, TriggerPdl, JoinPdl, Dependent, Paired>(
                    operands, output, epilogue, offset, count, stream);
            else if (full_k)
                launch_q4_a16_simt_slice<Schedule, false, true, TriggerPdl, JoinPdl, Dependent, Paired>(
                    operands, output, epilogue, offset, count, stream);
            else
                launch_q4_a16_simt_slice<Schedule, false, false, TriggerPdl, JoinPdl, Dependent, Paired>(
                    operands, output, epilogue, offset, count, stream);
        });
}
} // namespace ninfer::ops::sm12x::q4
