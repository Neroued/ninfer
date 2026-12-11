#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/q4/q4_a16_gemv.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"

namespace ninfer::ops::sm12x::q4 {
template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          bool Paired = false, class Output, class Epilogue>
void launch_q4_a16_gemv(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q4_a16_gemv_kernel<Schedule, Output, Epilogue, TriggerPdl, JoinPdl, Paired>,
            Schedule::kThreads, 0)) {
        return;
    }
    validate_q4_operands(operands);
    if (operands.tokens != 1) throw std::invalid_argument("Q4 GEMV requires T=1");
    if constexpr (Schedule::kStaticGroupsPerRow > 0) {
        if (operands.k != Schedule::kStaticGroupsPerRow * 64)
            throw std::invalid_argument("Q4 GEMV static K differs from operands");
    }
    const dim3 grid(Paired ? common::div_up(operands.rows / 2, Schedule::kBlockRows / 2)
                           : common::div_up(operands.rows, Schedule::kBlockRows));
    const dim3 block(Schedule::kThreads);
    const std::size_t shared_bytes =
        Schedule::kActivationAccess == Q4GemvActivationAccess::CtaSharedFullK
            ? static_cast<std::size_t>(operands.k) * sizeof(__nv_bfloat16)
            : 0;
    if (Schedule::kSharedBytes + shared_bytes > 48 * 1024)
        throw std::invalid_argument("Q4 GEMV shared memory exceeds 48 KiB");
    if constexpr (Dependent) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, shared_bytes, stream},
            q4_a16_gemv_kernel<Schedule, Output, Epilogue, TriggerPdl, JoinPdl, Paired>, operands.x,
            operands.codes, operands.scales, output, epilogue, operands.rows, operands.k,
            operands.padded_k));
    } else {
        q4_a16_gemv_kernel<Schedule, Output, Epilogue, TriggerPdl, JoinPdl, Paired>
            <<<grid, block, shared_bytes, stream>>>(operands.x, operands.codes, operands.scales,
                                                    output, epilogue, operands.rows, operands.k,
                                                    operands.padded_k);
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ninfer::ops::sm12x::q4
