#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/q5/q5_a16_gemv.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"

namespace ninfer::ops::sm12x::q5 {
template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          bool Paired = false, class Output, class Epilogue>
void launch_q5_a16_gemv(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q5_a16_gemv_kernel<Schedule, true, Output, Epilogue, TriggerPdl, JoinPdl, Paired>,
            Schedule::kThreads, 0)) {
        return;
    }
    validate_q5_operands(operands);
    if (operands.tokens != 1 || operands.k % 128 != 0)
        throw std::invalid_argument("Q5 GEMV requires T=1 and K aligned to 128");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument("Q5 GEMV static geometry requires K == padded K");
    }
    const dim3 grid(Paired ? common::div_up(operands.rows / 2, Schedule::kBlockRows / 2) : common::div_up(operands.rows, Schedule::kBlockRows));
    const dim3 block(Schedule::kThreads);
    const std::size_t shared_bytes = Schedule::kStageX ? std::size_t(operands.k) * 2 : 0;
    if (shared_bytes + Schedule::kSharedBytes > 99 * 1024)
        throw std::invalid_argument("Q5 GEMV shared memory exceeds 99 KiB");
    constexpr int W        = Schedule::kWarpsPerRow;
    const bool wide_scales = Schedule::kGroupsPerWarpTile % 8 == 0 &&
                             (operands.k / 64) % (W * 8) == 0 &&
                             (operands.padded_k / 64) % 8 == 0 &&
                             reinterpret_cast<std::uintptr_t>(operands.scales) % 16 == 0;
    const auto launch = [&]<bool WideScales>() {
        if constexpr (Dependent) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, block, shared_bytes, stream},
                q5_a16_gemv_kernel<Schedule, WideScales, Output, Epilogue, TriggerPdl, JoinPdl,
                                   Paired>,
                operands.x, operands.codes, operands.high, operands.scales, output, epilogue,
                operands.rows, operands.k, operands.padded_k));
        } else {
            constexpr auto fn =
                q5_a16_gemv_kernel<Schedule, WideScales, Output, Epilogue, TriggerPdl, JoinPdl,
                                   Paired>;
            if (shared_bytes + Schedule::kSharedBytes > 48 * 1024) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(shared_bytes)));
            }
            fn<<<grid, block, shared_bytes, stream>>>(
                    operands.x, operands.codes, operands.high, operands.scales, output, epilogue,
                    operands.rows, operands.k, operands.padded_k);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    if (wide_scales)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}
} // namespace ninfer::ops::sm12x::q5
