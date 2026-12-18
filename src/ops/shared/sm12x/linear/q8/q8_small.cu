#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q8/q8_a16_gemv.cuh"
#include "shared/sm12x/linear/q8/q8_a16_simt.cuh"
#include "shared/sm12x/linear/q8/q8_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q8 {
namespace {

using GemvR4W2    = Q8A16GemvSchedule<4, 2, 2, 0, 4>;
using GemvR4W4    = Q8A16GemvSchedule<4, 4, 2, 0, 4>;
using GemvR8W1    = Q8A16GemvSchedule<8, 1, 2, 0, 8>;
using GemvR2W8    = Q8A16GemvSchedule<2, 8, 2, 0, 4>;
using GemvR2W8K16 = Q8A16GemvSchedule<2, 8, 2, 16384, 4>;

using SimtR4T2W2 = Q8A16SimtSchedule<4, 2, 2, 16, 2, Cache::cg, 2>;
using SimtR4T4W2 = Q8A16SimtSchedule<4, 4, 2, 16, 2, Cache::cg, 2>;
using SimtR8T4W1 = Q8A16SimtSchedule<8, 4, 1, 32, 2, Cache::cg, 1>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kSmallVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class Schedule, class Output, class Epilogue>
void launch_gemv(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                 cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.rows % Schedule::kBlockRows) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(q8_a16_gemv_kernel<Schedule, true, Output, Epilogue>,
                                           Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(q8_a16_gemv_kernel<Schedule, false, Output, Epilogue>,
                                           Schedule::kThreads, 0);
        }
        return;
    }
    validate_q8_operands(operands);
    if (operands.tokens > Schedule::kBlockTokens || operands.k % 8 != 0) {
        throw std::invalid_argument("Q8 GEMV requires tokens <= capacity and K % 8 == 0");
    }
    const auto launch = [&]<bool FullRows>() {
        q8_a16_gemv_kernel<Schedule, FullRows>
            <<<common::div_up(operands.rows, Schedule::kBlockRows), Schedule::kThreads, 0,
               stream>>>(operands, output, epilogue);
        CUDA_CHECK(cudaGetLastError());
    };
    if (operands.rows % Schedule::kBlockRows == 0) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
}

template <class Schedule, bool Full, bool FullK, class Output, class Epilogue>
void launch_simt_slice(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                       int token_begin, int tokens, cudaStream_t stream) {
    const dim3 grid(common::div_up(operands.rows, Schedule::kBlockRows),
                    common::div_up(tokens, Schedule::kBlockTokens));
    const dim3 block(Schedule::kThreads);
    const auto* x = operands.x + static_cast<std::int64_t>(token_begin) * operands.k;
    q8_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, false, false>
        <<<grid, block, 0, stream>>>(x, operands.codes, operands.scales, output, epilogue,
                                     operands.rows, operands.k, tokens, operands.padded_k,
                                     token_begin);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue>
void launch_simt(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                 cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = !Schedule::kPredicated && (operands.rows % Schedule::kBlockRows) == 0 &&
                          (operands.tokens % Schedule::kBlockTokens) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q8_a16_simt_kernel<Schedule, true, true, Output, Epilogue, false, false>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q8_a16_simt_kernel<Schedule, false, false, Output, Epilogue, false, false>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q8_operands(operands);
    constexpr int W   = Schedule::kWarpsPerRow;
    const bool full_k = !Schedule::kPredicated && operands.k % 64 == 0 &&
                        (operands.k / 64) % W == 0 &&
                        (operands.k / 32 / W) % Schedule::kGroupsPerWarpStage == 0;
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const bool full = !Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                              count % Schedule::kBlockTokens == 0;
            if (full && full_k) {
                launch_simt_slice<Schedule, true, true>(operands, output, epilogue, offset, count,
                                                        stream);
            } else if (full) {
                launch_simt_slice<Schedule, true, false>(operands, output, epilogue, offset, count,
                                                         stream);
            } else if (full_k) {
                launch_simt_slice<Schedule, false, true>(operands, output, epilogue, offset, count,
                                                         stream);
            } else {
                launch_simt_slice<Schedule, false, false>(operands, output, epilogue, offset, count,
                                                          stream);
            }
        });
}

template <class S>
sm12x::OccLadder probe_gemv_occ() {
    return sm12x::probe_occ_ladder(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q8_a16_gemv_kernel<S, Full, ContiguousBf16Output, BiasEpilogue>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q8_a16_gemv_kernel<S, Full, ContiguousBf16Output, ResidualEpilogue>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q8_a16_gemv_kernel<S, Full, SingleSegBf16Output, IdentityEpilogue>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q8_a16_gemv_kernel<S, Full, ContiguousBf16Output, IdentityEpilogue>),
                        S::kThreads, 0};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_simt_occ() {
    return sm12x::probe_occ_ladder(kSmallVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q8_a16_simt_kernel<S, Full, Full, ContiguousBf16Output, BiasEpilogue,
                                               false, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q8_a16_simt_kernel<S, Full, Full, ContiguousBf16Output,
                                               ResidualEpilogue, false, false>),
                        S::kThreads, 0};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q8_a16_simt_kernel<S, Full, Full, SingleSegBf16Output,
                                               IdentityEpilogue, false, false>),
                        S::kThreads, 0};
            default:
                return {reinterpret_cast<const void*>(
                            q8_a16_simt_kernel<S, Full, Full, ContiguousBf16Output,
                                               IdentityEpilogue, false, false>),
                        S::kThreads, 0};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q8_small(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_gemv = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) { launch_gemv<S>(ops, out, ep, a.stream); });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) { launch_simt<S>(ops, out, ep, a.stream); });
        return true;
    };
    switch (id) {
    case kQ8Gemv_R4_W2: return go_gemv.template operator()<GemvR4W2>();
    case kQ8Gemv_R4_W4: return go_gemv.template operator()<GemvR4W4>();
    case kQ8Gemv_R8_W1: return go_gemv.template operator()<GemvR8W1>();
    case kQ8Gemv_R2_W8:
        if (a.k == 16384 && !a.is_split && !a.bias && !a.residual) {
            launch_gemv<GemvR2W8K16>(ops, ContiguousBf16Output{a.out, a.rows}, IdentityEpilogue{},
                                     a.stream);
            return true;
        }
        return go_gemv.template operator()<GemvR2W8>();
    case kQ8Simt_R4_T2_W2: return go_simt.template operator()<SimtR4T2W2>();
    case kQ8Simt_R4_T4_W2: return go_simt.template operator()<SimtR4T4W2>();
    case kQ8Simt_R8_T4_W1: return go_simt.template operator()<SimtR8T4W1>();
    default: return false;
    }
}

sm12x::OccLadder probe_q8_small_occ(std::uint32_t id) {
    switch (id) {
    case kQ8Gemv_R4_W2: return probe_gemv_occ<GemvR4W2>();
    case kQ8Gemv_R4_W4: return probe_gemv_occ<GemvR4W4>();
    case kQ8Gemv_R8_W1: return probe_gemv_occ<GemvR8W1>();
    case kQ8Gemv_R2_W8: return probe_gemv_occ<GemvR2W8>();
    case kQ8Simt_R4_T2_W2: return probe_simt_occ<SimtR4T2W2>();
    case kQ8Simt_R4_T4_W2: return probe_simt_occ<SimtR4T4W2>();
    case kQ8Simt_R8_T4_W1: return probe_simt_occ<SimtR8T4W1>();
    default:
        throw std::logic_error("probe_q8_small_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q8
