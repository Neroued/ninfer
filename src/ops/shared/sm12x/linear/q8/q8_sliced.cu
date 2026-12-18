#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/q8/q8_a16_grouped_sliced_k_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_sliced_k_mma.cuh"

namespace ninfer::ops::sm12x::q8 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_sliced_k(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                     int dev, cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q8_a16_sliced_k_mma_kernel<Schedule, true, Output, Epilogue, Q8SlicedKIdentityRows>,
            Schedule::kThreads, Schedule::kSharedBytes)) {
        return;
    }
    validate_q8_operands(operands);
    if (operands.k % 8 != 0) {
        throw std::invalid_argument("Q8 sliced-K MMA requires K aligned to 8");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kTokenCapacity, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows, Schedule::kBlockRows),
                            common::div_up(count, Schedule::kTokenCapacity));
            const auto launch = [&]<bool Full>() {
                constexpr auto kernel =
                    q8_a16_sliced_k_mma_kernel<Schedule, Full, Output, Epilogue,
                                               Q8SlicedKIdentityRows>;
                const int shared = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(
                    operands, output, epilogue, Q8SlicedKIdentityRows{}, offset);
                CUDA_CHECK(cudaGetLastError());
            };
            if (operands.rows % Schedule::kBlockRows == 0 && operands.k == operands.padded_k &&
                operands.k % Schedule::kBlockK == 0) {
                launch.template operator()<true>();
            } else {
                launch.template operator()<false>();
            }
        });
}

template <class Schedule, class Output, class Epilogue>
void launch_grouped_sliced_k(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                             int dev, cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            q8_a16_grouped_sliced_k_mma_kernel<Schedule, true, Output, Epilogue>,
            Schedule::kThreads, 0)) {
        return;
    }
    validate_q8_operands(operands);
    if (operands.k % 8 != 0) {
        throw std::invalid_argument("Q8 grouped sliced-K MMA requires K aligned to 8");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows, 16),
                            common::div_up(count, Schedule::kBlockTokens));
            const auto launch = [&]<bool Full>() {
                constexpr auto kernel =
                    q8_a16_grouped_sliced_k_mma_kernel<Schedule, Full, Output, Epilogue>;
                const int shared = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(operands, output, epilogue,
                                                                     offset, count);
                CUDA_CHECK(cudaGetLastError());
            };
            if (operands.rows % 16 == 0 && operands.k == operands.padded_k &&
                operands.k % Schedule::kBlockK == 0) {
                launch.template operator()<true>();
            } else {
                launch.template operator()<false>();
            }
        });
}

} // namespace

bool dispatch_q8_sliced(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    // Deep reductions benefit from staggering consecutive CTAs over the
    // K range. A single stage permits wider K groups without spilling.
    if (a.k == 16384 && !a.is_split && !a.bias && !a.residual) {
        const auto deep = [&]<int Tokens, int Warps>() {
            using S = Q8A16SlicedKMmaSchedule<Tokens, Warps, 1, 1, Q8ScaleAccess::Shared,
                Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero, 16384, Tokens, false, 1>;
            launch_sliced_k<S>(ops, ContiguousBf16Output{a.out, a.rows}, IdentityEpilogue{},
                               a.device_id, a.stream);
            return true;
        };
        switch (id) {
        case kQ8Sliced_T8_KW16: return deep.template operator()<8, 16>();
        case kQ8Sliced_T16_KW8: return deep.template operator()<16, 8>();
        case kQ8Sliced_T32_KW8: return deep.template operator()<32, 8>();
        }
    }
    auto go_sk = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_sliced_k<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    auto go_gsk = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_grouped_sliced_k<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ8Sliced_T8_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            8, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T8_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T8_KW16:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            8, 16, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T16_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            16, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T16_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T24_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T24_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            24, 8, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T32_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T32_KW8:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            32, 8, 1, 2, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::RuntimeActive>>();
    case kQ8Sliced_T40_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Sliced_T48_KW4:
        return go_sk.template operator()<Q8A16SlicedKMmaSchedule<
            48, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::PaddedZero>>();
    case kQ8Grouped_T16_KW2:
        return go_gsk.template operator()<Q8A16GroupedSlicedKMmaSchedule<
            16, 2, 2, 2, 1, 0, Cache::cg, Cache::ca, true>>();
    case kQ8Grouped_T32_KW2:
        return go_gsk.template operator()<Q8A16GroupedSlicedKMmaSchedule<
            32, 2, 2, 1, 1, 0, Cache::cg, Cache::ca, true>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q8
