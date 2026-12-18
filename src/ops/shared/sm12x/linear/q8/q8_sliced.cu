#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q8/q8_a16_grouped_sliced_k_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/q8/q8_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q8 {
namespace {

using SlicedT8KW4   = Q8A16SlicedKMmaSchedule<8, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using SlicedT8KW8   = Q8A16SlicedKMmaSchedule<8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using SlicedT8KW16  = Q8A16SlicedKMmaSchedule<8, 16, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using SlicedT16KW4  = Q8A16SlicedKMmaSchedule<16, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using SlicedT16KW8  = Q8A16SlicedKMmaSchedule<16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
// Keep Stages=1 on T24_KW4 (16,640 B, occ=4) and T32_KW8 (41,472 B, MinBlocks=2, occ=2).
using SlicedT24KW4  = Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using SlicedT32KW4  = Q8A16SlicedKMmaSchedule<32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using SlicedT32KW8  = Q8A16SlicedKMmaSchedule<32, 8, 1, 2, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::RuntimeActive>;
using SlicedT40KW4  = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero>;
using GroupedT16KW2 = Q8A16GroupedSlicedKMmaSchedule<16, 2, 2, 2, 1, 0, Cache::cg, Cache::ca, true>;
using GroupedT32KW2 = Q8A16GroupedSlicedKMmaSchedule<32, 2, 2, 1, 1, 0, Cache::cg, Cache::ca, true>;

template <int Bytes>
inline constexpr int kDynamicSmemForStaticOrDyn = (Bytes > 48 * 1024) ? Bytes : 0;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kSlicedVariants{{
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
void launch_sliced_k(const Q8LinearOperands& operands, Output output, Epilogue epilogue, int dev,
                     cudaStream_t stream) {
    // Legacy v1 probe path (sm12x_populate_pool_hw_occ) preserves Schedule::kSharedBytes to stay
    // aligned with frozen rtx5090/linear/pools.h residencies; v2 get_q8_module() uses exact
    // kDynamicSmemForStaticOrDyn in probe_q8_sliced_occ().
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.rows % Schedule::kBlockRows) == 0 &&
                          operands.k == operands.padded_k &&
                          (operands.k % Schedule::kBlockK) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q8_a16_sliced_k_mma_kernel<Schedule, true, Output, Epilogue, Q8SlicedKIdentityRows>,
                Schedule::kThreads, Schedule::kSharedBytes);
        } else {
            (void)sm12x::maybe_capture_occ(
                q8_a16_sliced_k_mma_kernel<Schedule, false, Output, Epilogue,
                                           Q8SlicedKIdentityRows>,
                Schedule::kThreads, Schedule::kSharedBytes);
        }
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
    constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<Schedule::kSharedBytes>;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.rows % 16) == 0 && operands.k == operands.padded_k &&
                          (operands.k % Schedule::kBlockK) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q8_a16_grouped_sliced_k_mma_kernel<Schedule, true, Output, Epilogue>,
                Schedule::kThreads, kDynSmem);
        } else {
            (void)sm12x::maybe_capture_occ(
                q8_a16_grouped_sliced_k_mma_kernel<Schedule, false, Output, Epilogue>,
                Schedule::kThreads, kDynSmem);
        }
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

template <class S>
sm12x::OccLadder probe_sliced_k_occ() {
    return sm12x::probe_occ_ladder(kSlicedVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<S::kSharedBytes>;
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q8_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output, BiasEpilogue,
                                                       Q8SlicedKIdentityRows>),
                        S::kThreads, kDynSmem};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q8_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                                       ResidualEpilogue, Q8SlicedKIdentityRows>),
                        S::kThreads, kDynSmem};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q8_a16_sliced_k_mma_kernel<S, Full, SingleSegBf16Output,
                                                       IdentityEpilogue, Q8SlicedKIdentityRows>),
                        S::kThreads, kDynSmem};
            default:
                return {reinterpret_cast<const void*>(
                            q8_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                                       IdentityEpilogue, Q8SlicedKIdentityRows>),
                        S::kThreads, kDynSmem};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_grouped_occ() {
    return sm12x::probe_occ_ladder(kSlicedVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<S::kSharedBytes>;
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q8_a16_grouped_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                                               BiasEpilogue>),
                        S::kThreads, kDynSmem};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q8_a16_grouped_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                                               ResidualEpilogue>),
                        S::kThreads, kDynSmem};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q8_a16_grouped_sliced_k_mma_kernel<S, Full, SingleSegBf16Output,
                                                               IdentityEpilogue>),
                        S::kThreads, kDynSmem};
            default:
                return {reinterpret_cast<const void*>(
                            q8_a16_grouped_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                                               IdentityEpilogue>),
                        S::kThreads, kDynSmem};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q8_sliced(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    // Deep reductions benefit from staggering consecutive CTAs over the
    // K range. A single stage permits wider K groups without spilling.
    if (a.k == 16384 && !a.is_split && !a.bias && !a.residual) {
        const auto deep = [&]<int Tokens, int Warps>() {
            using S = Q8A16SlicedKMmaSchedule<Tokens, Warps, 1, 1, Q8ScaleAccess::Shared, Cache::ca,
                                              Cache::cg, Q8ActivationStage::PaddedZero, 16384,
                                              Tokens, false, 1>;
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
    case kQ8Sliced_T8_KW4: return go_sk.template operator()<SlicedT8KW4>();
    case kQ8Sliced_T8_KW8: return go_sk.template operator()<SlicedT8KW8>();
    case kQ8Sliced_T8_KW16: return go_sk.template operator()<SlicedT8KW16>();
    case kQ8Sliced_T16_KW4: return go_sk.template operator()<SlicedT16KW4>();
    case kQ8Sliced_T16_KW8: return go_sk.template operator()<SlicedT16KW8>();
    case kQ8Sliced_T24_KW4: return go_sk.template operator()<SlicedT24KW4>();
    case kQ8Sliced_T32_KW4: return go_sk.template operator()<SlicedT32KW4>();
    case kQ8Sliced_T32_KW8: return go_sk.template operator()<SlicedT32KW8>();
    case kQ8Sliced_T40_KW4: return go_sk.template operator()<SlicedT40KW4>();
    case kQ8Grouped_T16_KW2: return go_gsk.template operator()<GroupedT16KW2>();
    case kQ8Grouped_T32_KW2: return go_gsk.template operator()<GroupedT32KW2>();
    default: return false;
    }
}

sm12x::OccLadder probe_q8_sliced_occ(std::uint32_t id) {
    switch (id) {
    case kQ8Sliced_T8_KW4: return probe_sliced_k_occ<SlicedT8KW4>();
    case kQ8Sliced_T8_KW8: return probe_sliced_k_occ<SlicedT8KW8>();
    case kQ8Sliced_T8_KW16: return probe_sliced_k_occ<SlicedT8KW16>();
    case kQ8Sliced_T16_KW4: return probe_sliced_k_occ<SlicedT16KW4>();
    case kQ8Sliced_T16_KW8: return probe_sliced_k_occ<SlicedT16KW8>();
    case kQ8Sliced_T24_KW4: return probe_sliced_k_occ<SlicedT24KW4>();
    case kQ8Sliced_T32_KW4: return probe_sliced_k_occ<SlicedT32KW4>();
    case kQ8Sliced_T32_KW8: return probe_sliced_k_occ<SlicedT32KW8>();
    case kQ8Sliced_T40_KW4: return probe_sliced_k_occ<SlicedT40KW4>();
    case kQ8Grouped_T16_KW2: return probe_grouped_occ<GroupedT16KW2>();
    case kQ8Grouped_T32_KW2: return probe_grouped_occ<GroupedT32KW2>();
    default:
        throw std::logic_error("probe_q8_sliced_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q8
