#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/q6/q6_a16_direct_simt.cuh"
#include "shared/sm12x/linear/q6/q6_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q6/q6_module_internal.h"
#include "shared/sm12x/linear/q6/q6_pool.cuh"
#include "shared/sm12x/linear/q6/q6_sliced_k_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q6 {
namespace {

// Curated 8-kernel Q6 SwiGLU specialist pool covering T=1..inf without regressions:
// - Decode SIMT: Direct_R2_T4_W4 (9090, T=1..4 with occ=8 & dedicated T=1/T=2 fast loops)
// - Universal align_m=2 & T=5..16 Sliced-K: Sliced_16x8_W4 (9021, T<=8), Sliced_32x16_W4 (9024, T=9..16)
// - Transition & compute-bound TMA: TmaPref_32x32_K128 (9067), TmaPref_32x48_K128 (9061),
//                                   TmaPref_32x64_K64 (9062), TmaPref_64x64_K128 (9068),
//                                   TmaPref_64x128_K64 (9064)
using SwiDirectR2T4  = Q6DirectSimtSchedule<2, 4, 4, 8>;
using SwiSliced16x8  = Q6A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>;
using SwiSliced32x16 = Q6A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 2> kSwigluSingleTokVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

constexpr std::array<sm12x::Variant, 4> kSwigluMultiTokVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

template <class S>
sm12x::OccLadder probe_swiglu_direct_occ() {
    auto resolve = [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
        auto pick = [&]<bool Full>() -> const void* {
            if (v.epilogue == common::EpilogueMask::Bias) {
                return reinterpret_cast<const void*>(
                    q6_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                              SwiGluPairEpilogue<SwiGluGeneralProduct>, true>);
            }
            return reinterpret_cast<const void*>(
                q6_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output,
                                          SwiGluPairEpilogue<SwiGluPlainProduct>, true>);
        };
        const void* fn = v.full ? pick.template operator()<true>()
                                : pick.template operator()<false>();
        return {fn, S::kThreads, 0};
    };
    if constexpr (S::kBlockTokens == 1) {
        return sm12x::probe_occ_ladder(kSwigluSingleTokVariants, kUnboundedK, resolve);
    } else {
        return sm12x::probe_occ_ladder(kSwigluMultiTokVariants, kUnboundedK, resolve);
    }
}

template <class S>
sm12x::OccLadder probe_swiglu_sliced_occ() {
    using Rows = SwiGluSlicedKRows<S::kBlockRows>;
    return sm12x::probe_occ_ladder(
        kSwigluMultiTokVariants, kUnboundedK,
        [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
            auto pick = [&]<bool Full>() -> const void* {
                if (v.epilogue == common::EpilogueMask::Bias) {
                    return reinterpret_cast<const void*>(
                        q6_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                                   SwiGluSlicedKFragmentEpilogue<SwiGluGeneralProduct>,
                                                   Rows, false>);
                }
                return reinterpret_cast<const void*>(
                    q6_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output,
                                               SwiGluSlicedKFragmentEpilogue<SwiGluPlainProduct>,
                                               Rows, false>);
            };
            const void* fn = v.full ? pick.template operator()<true>()
                                    : pick.template operator()<false>();
            return {fn, S::kThreads, 0};
        });
}

template <class S>
sm12x::OccLadder probe_swiglu_tma_occ() {
    return sm12x::probe_occ_ladder(
        kSwigluMultiTokVariants, kUnboundedK,
        [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
            auto pick = [&]<bool Full>() -> std::tuple<const void*, int, int> {
                if (v.epilogue == common::EpilogueMask::Bias) {
                    using Ep            = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                    constexpr int bytes = q6_tma_shared_bytes<S, true, ContiguousBf16Output, Ep>();
                    return {reinterpret_cast<const void*>(
                                q6_a16_tma_prefetch_kernel<S, Full, false, ContiguousBf16Output, Ep,
                                                           true>),
                            S::kThreads, bytes};
                }
                using Ep            = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
                constexpr int bytes = q6_tma_shared_bytes<S, true, ContiguousBf16Output, Ep>();
                return {reinterpret_cast<const void*>(
                            q6_a16_tma_prefetch_kernel<S, Full, false, ContiguousBf16Output, Ep,
                                                       true>),
                        S::kThreads, bytes};
            };
            return v.full ? pick.template operator()<true>() : pick.template operator()<false>();
        });
}

} // namespace

bool dispatch_q6_swiglu(std::uint32_t id, const Q6LaunchArgs& a, float clamp_limit) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    const int half_rows = a.rows / 2;
    const ContiguousBf16Output out{a.out, half_rows};

    auto go_direct = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q6_a16_direct_simt<S, true>(
                ops, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            const SwiGluSlicedKRows<S::kBlockRows> row_policy{half_rows};
            launch_q6_a16_sliced_k_mma<S>(
                ops, out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.stream,
                row_policy);
        });
        return true;
    };
    auto can_tma = [&]<class S>() {
        constexpr int kAlignK =
            (S::kCodeGroup == 1) ? (2 * S::kBlockK) : (S::kBlockK * S::kCodeGroup);
        return (a.rows % S::kBlockRows) == 0 && a.padded_k == a.k && a.k >= kAlignK &&
               (a.k % kAlignK) == 0;
    };
    auto go_tma = [&]<class S>() {
        if (!can_tma.template operator()<S>()) {
            if constexpr (S::kBlockRows > 32) {
                if (can_tma.template operator()<Q6TmaSched_32x64_K64>()) {
                    with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                        launch_q6_a16_tma_prefetch<Q6TmaSched_32x64_K64, true>(
                            ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr,
                            a.sched, a.device_id, a.stream);
                    });
                    return true;
                }
            }
            return go_sk.template operator()<SwiSliced16x8>();
        }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q6_a16_tma_prefetch<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr, a.sched,
                a.device_id, a.stream);
        });
        return true;
    };

    switch (id) {
    // Decode GEMV / SIMT -> Direct_R2_T4 (occ=8, dedicated T=1/T=2/T=4 fast loops)
    case kQ6Direct_R1_T1_W4:
    case kQ6Direct_R2_T1_W4:
    case kQ6Direct_R4_T1_W4:
    case kQ6Direct_R2_T2_W4:
    case kQ6Direct_R4_T2_W4:
    case kQ6Simt_R8_T4:
    case kQ6Direct_R4_T4_W4:
    case kQ6Direct_R2_T4_W4:
        return go_direct.template operator()<SwiDirectR2T4>();

    // Universal align_m=2 & T=5..16 Sliced-K (BN=8 for T<=8, BN=16 for T=9..16)
    case kQ6Direct_R4_T8_W4:
    case kQ6Sliced_16x8_W4:
        return go_sk.template operator()<SwiSliced16x8>();
    case kQ6Sliced_16x16_W4:
    case kQ6Sliced_32x16_W4:
    case kQ6Sliced_32x16_W4_S1:
        if (a.tokens <= 8) { return go_sk.template operator()<SwiSliced16x8>(); }
        return go_sk.template operator()<SwiSliced32x16>();

    // Mid-T Sliced-K / CpAsync / TMA (T=17..32)
    case kQ6Sliced_16x24_W4:
    case kQ6Sliced_16x32_W4:
    case kQ6Sliced_32x24_W4_S1:
    case kQ6Sliced_32x32_W4_S1:
    case kQ6Sliced_32x32_W4_S2:
        if (a.tokens <= 8) { return go_sk.template operator()<SwiSliced16x8>(); }
        if (a.tokens <= 16) { return go_sk.template operator()<SwiSliced32x16>(); }
        return go_tma.template operator()<Q6TmaSched_32x32_K128>();
    case kQ6Mma_32x32_K64:
    case kQ6TmaPref_32x32_K128:
    case kQ6TmaPref_64x32_K128:
        return go_tma.template operator()<Q6TmaSched_32x32_K128>();

    // Transition band (T=33..48) -> TmaPref_32x48_K128
    case kQ6TmaPref_32x40_K128:
    case kQ6TmaPref_32x48_K128:
    case kQ6TmaPref_64x40_K128:
    case kQ6TmaPref_64x48_K128:
        return go_tma.template operator()<Q6TmaSched_32x48_K128>();

    // Transition band (T=49..64) -> TmaPref_32x64_K64; medium-N T=65..128 -> TmaPref_64x64_K128
    case kQ6Sliced_32x64_W2_S1:
    case kQ6TmaPref_32x56_K128:
    case kQ6TmaPref_32x64_K64:
    case kQ6TmaPref_64x56_K128:
        return go_tma.template operator()<Q6TmaSched_32x64_K64>();
    case kQ6TmaPref_64x64_K128:
        return go_tma.template operator()<Q6TmaSched_64x64_K128>();

    // Compute-bound (T >= 96) -> TmaPref_64x128_K64
    case kQ6Mma_64x128_K64:
    case kQ6TmaPref_32x128_K64:
    case kQ6TmaPref_64x96_K64:
    case kQ6TmaPref_64x128_K64:
    case kQ6TmaPref_64x256_K64:
    case kQ6TmaPref_128x128_K64:
        return go_tma.template operator()<Q6TmaSched_64x128_K64>();
    default: return false;
    }
}

sm12x::OccLadder probe_q6_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kQ6Direct_R2_T4_W4:    return probe_swiglu_direct_occ<SwiDirectR2T4>();
    case kQ6Sliced_16x8_W4:     return probe_swiglu_sliced_occ<SwiSliced16x8>();
    case kQ6Sliced_32x16_W4:    return probe_swiglu_sliced_occ<SwiSliced32x16>();
    case kQ6TmaPref_32x32_K128: return probe_swiglu_tma_occ<Q6TmaSched_32x32_K128>();
    case kQ6TmaPref_32x48_K128: return probe_swiglu_tma_occ<Q6TmaSched_32x48_K128>();
    case kQ6TmaPref_32x64_K64:  return probe_swiglu_tma_occ<Q6TmaSched_32x64_K64>();
    case kQ6TmaPref_64x64_K128: return probe_swiglu_tma_occ<Q6TmaSched_64x64_K128>();
    case kQ6TmaPref_64x128_K64: return probe_swiglu_tma_occ<Q6TmaSched_64x128_K64>();
    default:
        throw std::logic_error("q6 swiglu occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q6
