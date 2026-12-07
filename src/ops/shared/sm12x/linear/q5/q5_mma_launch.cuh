#pragma once

#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"

#include "ninfer/core/device.h"
#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/q5/q5_operands.cuh"
#include "ops/shared/sm12x/linear/q5/q5_a16_mma.cuh"

namespace ninfer::ops::sm12x::q5 {

template <class Schedule, class Output, class Epilogue = IdentityEpilogue>
void launch_q5_a16_mma(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                       cudaStream_t stream) {
    validate_q5_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 MMA requires K aligned to 8");
    if (operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q5 MMA padded K must contain complete K tiles");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(
                static_cast<unsigned>(common::div_up(operands.rows, Schedule::kBlockRows)),
                static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
            const auto* x = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full =
                operands.rows % Schedule::kBlockRows == 0 && count % Schedule::kBlockTokens == 0 &&
                operands.k == operands.padded_k && operands.k % Schedule::kBlockK == 0;
            if (full) {
                q5_a16_mma_kernel<Schedule, true><<<grid, Schedule::kThreads, 0, stream>>>(
                    x, operands.codes, operands.high, operands.scales, output, epilogue,
                    operands.rows, operands.k, count, operands.padded_k, offset);
            } else {
                q5_a16_mma_kernel<Schedule, false><<<grid, Schedule::kThreads, 0, stream>>>(
                    x, operands.codes, operands.high, operands.scales, output, epilogue,
                    operands.rows, operands.k, count, operands.padded_k, offset);
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

} // namespace ninfer::ops::sm12x::q5
