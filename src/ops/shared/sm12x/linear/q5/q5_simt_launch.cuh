#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/sm12x/linear/q5/q5_a16_simt.cuh"
#include "shared/sm12x/linear/q5/q5_a16_direct_simt.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"

namespace ninfer::ops::sm12x::q5 {

template <class Schedule, bool Full, bool FullK, bool TriggerPdl, bool JoinPdl, bool Dependent,
          class Output, class Epilogue>
void launch_q5_a16_simt_slice(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                              int token_begin, int tokens, cudaStream_t stream) {
    const dim3 grid(common::div_up(operands.rows, Schedule::kBlockRows),
                    common::div_up(tokens, Schedule::kBlockTokens));
    const dim3 block(Schedule::kThreads);
    const auto* x = operands.x + static_cast<std::int64_t>(token_begin) * operands.k;
    if constexpr (Dependent) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream},
            q5_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, TriggerPdl, JoinPdl>, x,
            operands.codes, operands.high, operands.scales, output, epilogue, operands.rows,
            operands.k, tokens, operands.padded_k, token_begin));
    } else {
        q5_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, TriggerPdl, JoinPdl>
            <<<grid, block, 0, stream>>>(x, operands.codes, operands.high, operands.scales, output,
                                         epilogue, operands.rows, operands.k, tokens,
                                         operands.padded_k, token_begin);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          class Output, class Epilogue>
void launch_q5_a16_simt(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q5_a16_simt_kernel<Schedule, false, false, Output, Epilogue, TriggerPdl, JoinPdl>,
            Schedule::kThreads, 0)) {
        return;
    }
    validate_q5_operands(operands);
    constexpr int W   = Schedule::kWarpsPerRow;
    const bool full_k = !Schedule::kPredicated && operands.k % 128 == 0 &&
                        (operands.k / 128) % W == 0 &&
                        (operands.k / 64 / W) % Schedule::kGroupsPerWarpStage == 0;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const bool full = !Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                              count % Schedule::kBlockTokens == 0;
            if (full && full_k)
                launch_q5_a16_simt_slice<Schedule, true, true, TriggerPdl, JoinPdl, Dependent>(
                    operands, output, epilogue, offset, count, stream);
            else if (full)
                launch_q5_a16_simt_slice<Schedule, true, false, TriggerPdl, JoinPdl, Dependent>(
                    operands, output, epilogue, offset, count, stream);
            else if (full_k)
                launch_q5_a16_simt_slice<Schedule, false, true, TriggerPdl, JoinPdl, Dependent>(
                    operands, output, epilogue, offset, count, stream);
            else
                launch_q5_a16_simt_slice<Schedule, false, false, TriggerPdl, JoinPdl, Dependent>(
                    operands, output, epilogue, offset, count, stream);
        });
}

template <class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_q5_a16_reg_direct(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                              cudaStream_t stream) {
    constexpr int kOutR = Paired ? (Schedule::kBlockRows == 1 ? 1 : Schedule::kBlockRows / 2)
                                 : Schedule::kBlockRows;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const int out_rows = Paired ? (operands.rows / 2) : operands.rows;
        const bool full    = (out_rows % kOutR) == 0 &&
                             (operands.tokens % Schedule::kBlockTokens) == 0 &&
                             (operands.k % Schedule::kBlockK) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q5_a16_reg_direct_kernel<Schedule, true, true, true, Output, Epilogue, Paired>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q5_a16_reg_direct_kernel<Schedule, false, false, false, Output, Epilogue, Paired>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q5_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 direct SIMT requires K aligned to 8");
    const int out_rows = Paired ? (operands.rows / 2) : operands.rows;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(out_rows, kOutR),
                            common::div_up(count, Schedule::kBlockTokens));
            const dim3 block(Schedule::kThreads);
            const auto* x_slice  = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full_rows = (out_rows % kOutR) == 0;
            const bool full_toks = (count % Schedule::kBlockTokens) == 0;
            const bool full_k    = (operands.k % Schedule::kBlockK) == 0;
            if (full_rows && full_toks && full_k) {
                q5_a16_reg_direct_kernel<Schedule, true, true, true, Output, Epilogue, Paired>
                    <<<grid, block, 0, stream>>>(x_slice, operands.codes, operands.high,
                                                 operands.scales, output, epilogue, operands.rows,
                                                 operands.k, count, operands.padded_k, offset);
            } else {
                q5_a16_reg_direct_kernel<Schedule, false, false, false, Output, Epilogue, Paired>
                    <<<grid, block, 0, stream>>>(x_slice, operands.codes, operands.high,
                                                 operands.scales, output, epilogue, operands.rows,
                                                 operands.k, count, operands.padded_k, offset);
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          bool Paired = false, class Output, class Epilogue>
void launch_q5_a16_direct_simt(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                               cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full_k   = (Schedule::kStaticK > 0)
                                  ? (Schedule::kStaticK % Schedule::kBlockK == 0)
                                  : (operands.k % Schedule::kBlockK == 0);
        const bool full_tok = Schedule::kExactTokens ||
                              (operands.tokens % Schedule::kBlockTokens == 0);
        auto cap = [&]<bool FK, bool FT>() {
            (void)sm12x::maybe_capture_occ(
                q5_a16_direct_simt_kernel<Schedule, FK, FT, Output, Epilogue, TriggerPdl, JoinPdl,
                                          Paired>,
                Schedule::kThreads, 0);
        };
        if (full_k && full_tok) cap.template operator()<true, true>();
        else if (full_k) cap.template operator()<true, false>();
        else if (full_tok) cap.template operator()<false, true>();
        else cap.template operator()<false, false>();
        return;
    }
    validate_q5_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 direct SIMT requires K aligned to 8");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK)
            throw std::invalid_argument("Q5 direct SIMT static K differs from operands");
    }
    if constexpr (Schedule::kExactTokens) {
        if (operands.tokens != Schedule::kBlockTokens)
            throw std::invalid_argument("Q5 exact direct SIMT token count differs from schedule");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(Paired ? common::div_up(operands.rows / 2, Schedule::kBlockRows / 2)
                                   : common::div_up(operands.rows, Schedule::kBlockRows),
                            common::div_up(count, Schedule::kBlockTokens));
            const dim3 block(Schedule::kThreads);
            const auto* x     = operands.x + std::int64_t(offset) * operands.k;
            const auto launch = [&]<bool FullK, bool FullTokens>() {
                if constexpr (Dependent) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, block, 0, stream},
                        q5_a16_direct_simt_kernel<Schedule, FullK, FullTokens, Output, Epilogue,
                                                  TriggerPdl, JoinPdl, Paired>,
                        x, operands.codes, operands.high, operands.scales, output, epilogue,
                        operands.rows, operands.k, count, operands.padded_k, offset));
                } else {
                    q5_a16_direct_simt_kernel<Schedule, FullK, FullTokens, Output, Epilogue,
                                              TriggerPdl, JoinPdl, Paired>
                        <<<grid, block, 0, stream>>>(x, operands.codes, operands.high,
                                                     operands.scales, output, epilogue,
                                                     operands.rows, operands.k, count,
                                                     operands.padded_k, offset);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            const auto select_tokens = [&]<bool FullK>() {
                if constexpr (Schedule::kExactTokens)
                    launch.template operator()<FullK, true>();
                else if (count % Schedule::kBlockTokens == 0)
                    launch.template operator()<FullK, true>();
                else
                    launch.template operator()<FullK, false>();
            };
            if constexpr (Schedule::kStaticK > 0)
                select_tokens.template operator()<Schedule::kStaticK % Schedule::kBlockK == 0>();
            else if (operands.k % Schedule::kBlockK == 0)
                select_tokens.template operator()<true>();
            else
                select_tokens.template operator()<false>();
        });
}

} // namespace ninfer::ops::sm12x::q5
