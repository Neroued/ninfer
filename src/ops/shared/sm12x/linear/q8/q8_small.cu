#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/q8/q8_a16_gemv.cuh"
#include "shared/sm12x/linear/q8/q8_a16_simt.cuh"

namespace ninfer::ops::sm12x::q8 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_gemv(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                 cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q8_a16_gemv_kernel<Schedule, true, Output, Epilogue>, Schedule::kThreads, 0)) {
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
    if (sm12x::maybe_capture_occ(
            q8_a16_simt_kernel<Schedule, false, false, Output, Epilogue, false, false>,
            Schedule::kThreads, 0)) {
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
    case kQ8Gemv_R4_W1: return go_gemv.template operator()<Q8A16GemvSchedule<4, 1, 2, 0, 8>>();
    case kQ8Gemv_R4_W2: return go_gemv.template operator()<Q8A16GemvSchedule<4, 2, 2, 0, 4>>();
    case kQ8Gemv_R4_W4: return go_gemv.template operator()<Q8A16GemvSchedule<4, 4, 2, 0, 4>>();
    case kQ8Gemv_R8_W1: return go_gemv.template operator()<Q8A16GemvSchedule<8, 1, 2, 0, 8>>();
    case kQ8Gemv_R2_W8:
        if (a.k == 16384 && !a.is_split && !a.bias && !a.residual) {
            launch_gemv<Q8A16GemvSchedule<2, 8, 2, 16384, 4>>(
                ops, ContiguousBf16Output{a.out, a.rows}, IdentityEpilogue{}, a.stream);
            return true;
        }
        return go_gemv.template operator()<Q8A16GemvSchedule<2, 8, 2, 0, 4>>();

    case kQ8Simt_R4_T2_W2:
        return go_simt.template operator()<Q8A16SimtSchedule<4, 2, 2, 16, 2, Cache::cg, 2>>();
    case kQ8Simt_R4_T4_W2:
        return go_simt.template operator()<Q8A16SimtSchedule<4, 4, 2, 16, 2, Cache::cg, 2>>();
    case kQ8Simt_R8_T4_W1:
        return go_simt.template operator()<Q8A16SimtSchedule<8, 4, 1, 32, 2, Cache::cg, 1>>();
    case kQ8Simt_R8_T8_W1:
        return go_simt.template operator()<Q8A16SimtSchedule<8, 8, 1, 32, 2, Cache::cg, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q8
