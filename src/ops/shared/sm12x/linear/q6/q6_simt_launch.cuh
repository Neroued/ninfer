#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"

#include "cuda_bridge.h"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/q6/q6_operands.cuh"
#include "shared/sm12x/linear/q6/q6_a16_simt.cuh"

namespace ninfer::ops::sm12x::q6 {

template <class Schedule, bool Paired = false, class Output, class Epilogue = IdentityEpilogue>
void launch_q6_a16_simt(const Q6LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q6_a16_simt_kernel<Schedule, Output, Epilogue, Paired>, Schedule::kThreads, 0)) {
        return;
    }
    validate_q6_operands(operands);
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(
                static_cast<unsigned>(Paired
                                          ? common::div_up(operands.rows / 2,
                                                           Schedule::kBlockRows / 2)
                                          : common::div_up(operands.rows, Schedule::kBlockRows)),
                static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
            const auto* x = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            q6_a16_simt_kernel<Schedule, Output, Epilogue, Paired>
                <<<grid, Schedule::kThreads, 0, stream>>>(
                    x, operands.codes, operands.high, operands.scales, output, epilogue,
                    operands.rows, operands.k, count, operands.padded_k, offset);
            CUDA_CHECK(cudaGetLastError());
        });
}

template <class Schedule, bool Paired = false, class Output, class Epilogue = IdentityEpilogue>
void launch_q6_a16_gemv(const Q6LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    static_assert(Schedule::kBlockTokens == 1);
    if (operands.tokens != 1) throw std::invalid_argument("Q6 GEMV requires T=1");
    launch_q6_a16_simt<Schedule, Paired>(operands, output, epilogue, stream);
}

} // namespace ninfer::ops::sm12x::q6
