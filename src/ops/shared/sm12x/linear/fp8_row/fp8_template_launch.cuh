#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/epilogue/compat.cuh"

#include "cuda_bridge.h"
#include "shared/sm12x/linear/fp8_row/fp8_a16_gemv.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_a16_simt.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_a16_mma.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_a8_mma.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_a8_tma_mma.cuh"

namespace ninfer::ops::sm12x::fp8_row {
template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_gemv(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {}) {
    if (sm12x::maybe_capture_occ(
            fp8_a16_gemv_kernel<Schedule, Output, Epilogue, Rows>, Schedule::kThreads, 0)) {
        return;
    }
    validate_fp8_operands<Schedule>(p);
    if (p.tokens != 1 || p.rows % Schedule::kBlockRows || p.k % (32 * Schedule::kValuesPerLane))
        throw std::invalid_argument("FP8 GEMV requires T=1 and complete row/K tiles");
    fp8_a16_gemv_kernel<Schedule><<<p.rows / Schedule::kBlockRows, Schedule::kThreads, 0, stream>>>(
        p.x, p.codes, p.scales, output, epilogue, rows, p.rows, p.k);
    CUDA_CHECK(cudaGetLastError());
}

template <int Rows, int KWarps, int Values, class Output, class Epilogue>
void launch_fp8_a16_split_k_gemv(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                                 cudaStream_t stream) {
    constexpr int kThreads  = Rows * KWarps * 32;
    constexpr int kWarpTile = 32 * Values;
    if (sm12x::maybe_capture_occ(
            fp8_a16_split_k_gemv_kernel<Rows, KWarps, Values, Output, Epilogue>, kThreads, 0)) {
        return;
    }
    if (p.tokens != 1 || p.rows <= 0 || p.k <= 0 || (p.rows % Rows) != 0 ||
        (p.k % kWarpTile) != 0) {
        throw std::invalid_argument("FP8 split-K GEMV requires T=1 and complete row/K tiles");
    }
    fp8_a16_split_k_gemv_kernel<Rows, KWarps, Values>
        <<<p.rows / Rows, kThreads, 0, stream>>>(p.x, p.codes, p.scales, output, epilogue, p.rows,
                                                 p.k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_simt(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {}) {
    if (sm12x::maybe_capture_occ(
            fp8_a16_simt_kernel<Schedule, Output, Epilogue, Rows>, Schedule::kThreads, 0)) {
        return;
    }
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % (32 * Schedule::kValuesPerLane) ||
        (Schedule::kTokenCapacity && p.tokens > Schedule::kTokenCapacity) ||
        (Schedule::kExactTokens && p.tokens != Schedule::kTokenCapacity))
        throw std::invalid_argument(
            "FP8 SIMT requires complete row/K tiles and matching token capacity");
    if constexpr (requires { Epilogue::kRowTokens; }) {
        if (p.tokens != Epilogue::kRowTokens)
            throw std::invalid_argument("FP8 row epilogue requires its complete token interval");
    }
    const int capacity = Schedule::kTokenCapacity ? Schedule::kTokenCapacity : p.tokens;
    const int blocks =
        p.rows / Schedule::kBlockRows * common::div_up(capacity, Schedule::kBlockTokens);
    fp8_a16_simt_kernel<Schedule>
        <<<blocks, Schedule::kThreads, 0, stream>>>(p, output, epilogue, rows);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows,
          bool AllowPredRows = false>
void launch_fp8_a16_mma(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                        int dev, cudaStream_t stream, Rows rows = {}) {
    constexpr bool kCanPred =
        AllowPredRows && !Rows::kPaired && std::is_same_v<Output, ContiguousBf16Output>;
    const bool full_tok  = (p.tokens % Schedule::kBlockTokens) == 0;
    const bool pred_rows = kCanPred && ((p.rows % Schedule::kBlockRows) != 0);
    if (sm12x::occ_probe_active()) {
        constexpr int bytes = linear_mma_shared_bytes<Schedule, Epilogue>;
        auto probe = [&]<bool Full, bool Pred>() {
            (void)sm12x::maybe_capture_occ(
                fp8_a16_mma_kernel<Schedule, Full, Output, Epilogue, Rows, Pred>,
                Schedule::kThreads, bytes);
        };
        if (full_tok) {
            if constexpr (kCanPred) {
                if (pred_rows) probe.template operator()<true, true>();
                else probe.template operator()<true, false>();
            } else {
                probe.template operator()<true, false>();
            }
        } else {
            if constexpr (kCanPred) {
                if (pred_rows) probe.template operator()<false, true>();
                else probe.template operator()<false, false>();
            } else {
                probe.template operator()<false, false>();
            }
        }
        return;
    }
    validate_fp8_operands<Schedule>(p);
    if ((!kCanPred && (p.rows % Schedule::kBlockRows)) || p.k % Schedule::kBlockK)
        throw std::invalid_argument("FP8 A16 MMA requires complete row/K tiles");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(common::div_up(p.rows, Schedule::kBlockRows),
                        common::div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full, bool Pred>() {
            constexpr auto kernel =
                fp8_a16_mma_kernel<Schedule, Full, Output, Epilogue, Rows, Pred>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel, true>(dev);
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                p.x, p.codes, p.scales, output, epilogue, rows, p.rows, p.k, offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0) {
            if constexpr (kCanPred) {
                if (pred_rows) launch.template operator()<true, true>();
                else launch.template operator()<true, false>();
            } else {
                launch.template operator()<true, false>();
            }
        } else {
            if constexpr (kCanPred) {
                if (pred_rows) launch.template operator()<false, true>();
                else launch.template operator()<false, false>();
            } else {
                launch.template operator()<false, false>();
            }
        }
    });
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_sliced_k_mma(const Fp8A16Operands& p, Output output, Epilogue epilogue,
                                 int dev, cudaStream_t stream, Rows rows = {}) {
    constexpr int dyn_bytes = (Schedule::kSharedBytes > 48 * 1024) ? Schedule::kSharedBytes : 0;
    if (sm12x::maybe_capture_occ(
            fp8_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Rows>,
            Schedule::kThreads, dyn_bytes)) {
        return;
    }
    validate_fp8_operands<Schedule>(p);
    constexpr int capacity =
        Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
    static_assert(capacity > 0 && capacity <= Schedule::kBlockTokens);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        (Schedule::kExactTokens && p.tokens != capacity))
        throw std::invalid_argument(
            "FP8 sliced-K requires complete row/K tiles and matching tokens");
    constexpr auto kernel = fp8_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Rows>;
    const int bytes       = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
    common::for_each_token_slice(p.tokens, capacity, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows, common::div_up(count, capacity));
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows, offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a8_mma(const Fp8A8Operands& p, Output output, Epilogue epilogue,
                       int dev, cudaStream_t stream, Rows rows = {}, bool join_pdl = false) {
    if (sm12x::occ_probe_active()) {
        constexpr int bytes     = linear_mma_shared_bytes<Schedule, Epilogue>;
        constexpr int dyn_bytes = (bytes > 48 * 1024) ? bytes : 0;
        if (p.tokens % Schedule::kBlockTokens == 0) {
            (void)sm12x::maybe_capture_occ(
                fp8_a8_mma_kernel<Schedule, true, Epilogue, Output, Rows>,
                Schedule::kThreads, dyn_bytes);
        } else {
            (void)sm12x::maybe_capture_occ(
                fp8_a8_mma_kernel<Schedule, false, Epilogue, Output, Rows>,
                Schedule::kThreads, dyn_bytes);
        }
        return;
    }
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        p.k / Schedule::kBlockK < Schedule::kStages)
        throw std::invalid_argument("FP8 A8 MMA requires complete row/K tiles and enough K stages");
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const int blocks =
            p.rows / Schedule::kBlockRows * common::div_up(count, Schedule::kBlockTokens);
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = fp8_a8_mma_kernel<Schedule, Full, Epilogue, Output, Rows>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>(dev);
            if (join_pdl) {
                const pdl::LaunchConfig lcfg{dim3(static_cast<unsigned>(blocks)),
                                             dim3(Schedule::kThreads),
                                             static_cast<std::size_t>(bytes), stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, kernel, p, output, epilogue, rows, offset,
                                                 count));
            } else {
                kernel<<<blocks, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows,
                                                                      offset, count);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}
} // namespace ninfer::ops::sm12x::fp8_row
