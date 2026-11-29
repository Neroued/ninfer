#pragma once

#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/q8/q8_a16_mma.cuh"

namespace ninfer::ops::detail {
template <class Schedule, class RowPolicy = Q8MmaIdentityRows<Schedule>, class Output,
          class Epilogue>
void launch_q8_a16_mma(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                       cudaStream_t stream, RowPolicy row_policy = {}) {
    validate_q8_operands(operands);
    if constexpr (Schedule::kFullWeightTiles) {
        if (operands.rows % Schedule::kBlockRows != 0 || operands.padded_k % 256 != 0)
            throw std::invalid_argument(
                "Q8 MMA full-weight schedule requires complete row tiles and scale-cache groups");
    }
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument("Q8 MMA static K requires matching, padding-free operands");
    }
    if (operands.k % 8 != 0 || operands.padded_k % Schedule::kBlockK != 0)
        throw std::invalid_argument("Q8 MMA requires K aligned to 8 and complete padded K tiles");
    static_assert(Schedule::kBlockRows % RowPolicy::kOutputRowsPerCta == 0);
    constexpr int row_ratio = Schedule::kBlockRows / RowPolicy::kOutputRowsPerCta;
    if (operands.rows % row_ratio != 0)
        throw std::invalid_argument("Q8 MMA row mapping requires complete row pairs");
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows / row_ratio, RowPolicy::kOutputRowsPerCta),
                            common::div_up(count, Schedule::kBlockTokens));
            const auto launch = [&]<bool Full, bool FullK>() {
                constexpr auto kernel =
                    q8_a16_mma_kernel<Schedule, Full, FullK, Output, Epilogue, RowPolicy>;
                const int shared =
                    common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>();
#if defined(_MSC_VER)
                // MSVC's cudafe cannot launch through the constexpr function-pointer variable
                // captured by this lambda (C2326), so reference the kernel template directly.
                q8_a16_mma_kernel<Schedule, Full, FullK, Output, Epilogue, RowPolicy>
                    <<<grid, Schedule::kThreads, shared, stream>>>(operands, output, epilogue,
                                                                  row_policy, offset, count);
#else
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(operands, output, epilogue,
                                                                     row_policy, offset, count);
#endif
                CUDA_CHECK(cudaGetLastError());
            };
            if (!Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                count % Schedule::kBlockTokens == 0 && operands.k == operands.padded_k &&
                operands.padded_k % 256 == 0)
                launch.template operator()<true, true>();
            else if (operands.k == operands.padded_k)
                launch.template operator()<false, true>();
            else
                launch.template operator()<false, false>();
        });
}
} // namespace ninfer::ops::detail
