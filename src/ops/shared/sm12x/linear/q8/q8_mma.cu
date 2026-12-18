#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q8/q8_a16_mma.cuh"
#include "shared/sm12x/linear/q8/q8_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q8 {
namespace {

using MmaFallbackPred =
    Q8A16MmaSchedule<32, 32, 64, 16, 16, 2, 2, Q8MmaFragmentPipeline::PingPong, Cache::cg,
                     Cache::cg, Cache::ca, true>;
using Mma32x32K128 = Q8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>;
using Mma64x128K64 =
    Q8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2, Q8MmaFragmentPipeline::PingPong, Cache::cg,
                     Cache::cg, Cache::cg>;

template <int Bytes>
inline constexpr int kDynamicSmemForStaticOrDyn = (Bytes > 48 * 1024) ? Bytes : 0;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 8> kMmaVariants{{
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
void launch_mma(const Q8LinearOperands& operands, Output output, Epilogue epilogue, int dev,
                cudaStream_t stream) {
    using RowPolicy        = Q8MmaIdentityRows<Schedule>;
    constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<Schedule, Epilogue>>;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = !Schedule::kPredicated && (operands.rows % Schedule::kBlockRows) == 0 &&
                          (operands.tokens % Schedule::kBlockTokens) == 0 &&
                          operands.k == operands.padded_k && (operands.padded_k % 256) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q8_a16_mma_kernel<Schedule, true, true, Output, Epilogue, RowPolicy>,
                Schedule::kThreads, kDynSmem);
        } else {
            (void)sm12x::maybe_capture_occ(
                q8_a16_mma_kernel<Schedule, false, true, Output, Epilogue, RowPolicy>,
                Schedule::kThreads, kDynSmem);
        }
        return;
    }
    validate_q8_operands(operands);
    if (operands.k % 8 != 0 || operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q8 MMA requires K % 8 == 0 and padded K % BlockK == 0");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows, Schedule::kBlockRows),
                            common::div_up(count, Schedule::kBlockTokens));
            const auto launch = [&]<bool Full, bool FullK>() {
                constexpr auto kernel =
                    q8_a16_mma_kernel<Schedule, Full, FullK, Output, Epilogue, RowPolicy>;
                const int shared =
                    common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel>(
                        dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(
                    operands, output, epilogue, RowPolicy{}, offset, count);
                CUDA_CHECK(cudaGetLastError());
            };
            if (!Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                count % Schedule::kBlockTokens == 0 && operands.k == operands.padded_k &&
                operands.padded_k % 256 == 0) {
                launch.template operator()<true, true>();
            } else if (operands.k == operands.padded_k) {
                launch.template operator()<false, true>();
            } else {
                launch.template operator()<false, false>();
            }
        });
}

template <class S>
sm12x::OccLadder probe_mma_occ() {
    using Rows = Q8MmaIdentityRows<S>;
    return sm12x::probe_occ_ladder(kMmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            constexpr bool kEffFull = Full && !S::kPredicated;
            switch (v.epilogue) {
            case common::EpilogueMask::Bias:
                return {reinterpret_cast<const void*>(
                            q8_a16_mma_kernel<S, kEffFull, true, ContiguousBf16Output, BiasEpilogue,
                                              Rows>),
                        S::kThreads,
                        kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<S, BiasEpilogue>>};
            case common::EpilogueMask::Residual:
                return {reinterpret_cast<const void*>(
                            q8_a16_mma_kernel<S, kEffFull, true, ContiguousBf16Output,
                                              ResidualEpilogue, Rows>),
                        S::kThreads,
                        kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<S, ResidualEpilogue>>};
            case common::EpilogueMask::SingleSegSplit:
                return {reinterpret_cast<const void*>(
                            q8_a16_mma_kernel<S, kEffFull, true, SingleSegBf16Output,
                                              IdentityEpilogue, Rows>),
                        S::kThreads,
                        kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<S, IdentityEpilogue>>};
            default:
                return {reinterpret_cast<const void*>(
                            q8_a16_mma_kernel<S, kEffFull, true, ContiguousBf16Output,
                                              IdentityEpilogue, Rows>),
                        S::kThreads,
                        kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<S, IdentityEpilogue>>};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q8_mma(std::uint32_t id, const Q8LaunchArgs& a) {
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go = [&]<class S>() {
        with_q8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ8Mma_Fallback_Pred: return go.template operator()<MmaFallbackPred>();
    case kQ8Mma_32x32_K128: return go.template operator()<Mma32x32K128>();
    case kQ8Mma_64x128_K64: return go.template operator()<Mma64x128K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q8_mma_occ(std::uint32_t id) {
    switch (id) {
    case kQ8Mma_Fallback_Pred: return probe_mma_occ<MmaFallbackPred>();
    case kQ8Mma_32x32_K128: return probe_mma_occ<Mma32x32K128>();
    case kQ8Mma_64x128_K64: return probe_mma_occ<Mma64x128K64>();
    default:
        throw std::logic_error("probe_q8_mma_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q8
