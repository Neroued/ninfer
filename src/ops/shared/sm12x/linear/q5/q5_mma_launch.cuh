#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include <type_traits>

#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/numeric/math.h"

#include "cuda_bridge.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/linear/q5/q5_a16_mma.cuh"

namespace ninfer::ops::sm12x::q5 {

template <class Schedule, bool Paired = false, class Output, class Epilogue = IdentityEpilogue>
void launch_q5_a16_mma(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                       cudaStream_t stream, common::RasterPlan raster = {}) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = operands.rows % Schedule::kBlockRows == 0 &&
                          operands.tokens % Schedule::kBlockTokens == 0 &&
                          operands.k == operands.padded_k &&
                          operands.k % Schedule::kBlockK == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q5_a16_mma_kernel<Schedule, true, Output, Epilogue, Paired>, Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q5_a16_mma_kernel<Schedule, false, Output, Epilogue, Paired>, Schedule::kThreads,
                0);
        }
        return;
    }
    validate_q5_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 MMA requires K aligned to 8");
    if (operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q5 MMA padded K must contain complete K tiles");
    }
    auto prepare_carveout = []<bool Full>(std::bool_constant<Full>) {
        static const bool done = []() {
            if constexpr (Schedule::kSharedBytes >= 32 * 1024) {
                constexpr auto k = q5_a16_mma_kernel<Schedule, Full, Output, Epilogue, Paired>;
                (void)cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            }
            return true;
        }();
        (void)done;
    };
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const RuntimeTileSchedule sched = make_runtime_schedule(
                Paired ? (operands.rows / 2) : operands.rows, count, operands.padded_k,
                Paired ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows,
                Schedule::kBlockTokens, Schedule::kBlockK, raster, common::SplitKPlan{});
            const dim3 grid(static_cast<unsigned>(sched.grid_ctas));
            const auto* x = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full =
                operands.rows % Schedule::kBlockRows == 0 && count % Schedule::kBlockTokens == 0 &&
                operands.k == operands.padded_k && operands.k % Schedule::kBlockK == 0;
            if (full) {
                prepare_carveout(std::true_type{});
                q5_a16_mma_kernel<Schedule, true, Output, Epilogue, Paired>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        x, operands.codes, operands.high, operands.scales, output, epilogue,
                        operands.rows, operands.k, count, operands.padded_k, offset, sched);
            } else {
                prepare_carveout(std::false_type{});
                q5_a16_mma_kernel<Schedule, false, Output, Epilogue, Paired>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        x, operands.codes, operands.high, operands.scales, output, epilogue,
                        operands.rows, operands.k, count, operands.padded_k, offset, sched);
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

} // namespace ninfer::ops::sm12x::q5
