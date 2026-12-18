#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/q5/q5_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q5/q5_module_internal.h"
#include "shared/sm12x/linear/q5/q5_pool.cuh"
#include "shared/sm12x/linear/q5/q5_simt_launch.cuh"
#include "shared/sm12x/linear/q5/q5_sliced_k_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q5 {
namespace {

// Curated 8-kernel Q5_G64_FP16 SwiGLU specialist pool (all TMA kernels use WM==BM for zero SMEM
// gate/up staging in SwiGluRowMajorMmaEpilogue):
//   1. kQ5Direct_R4_T1_W4   (8014): GEMV T=1 (2 gate/up pairs per CTA, align_m=2, align_k=8)
//   2. kQ5Direct_R4_T2_W4   (8011): SIMT T=2 (align_m=2, align_k=8, occ=6)
//   3. kQ5Direct_R4_T4_W4   (8012): SIMT T=3..4 (align_m=2, align_k=8, occ=4)
//   4. kQ5Sliced_32x16_W4   (8026): Sliced-K MMA T=5..16 (universal align_m=2, align_k=8)
//   5. kQ5Sliced_32x32_W2   (8028): Sliced-K MMA T=17..32 + universal non-128-K/odd-M fallback
//   6. kQ5TmaPref_32x48_K64 (8061): TMA Prefetch T=33..48 (BM=32, WM=32, BK=128, occ=2, 38 KiB)
//   7. kQ5TmaPref_32x64_K64 (8062): TMA Prefetch T=49..128 (BM=32, WM=32, BK=128, IS=2, occ=2, 46 KiB)
//   8. kQ5TmaPref_64x128_K64(8064): TMA Prefetch T=65..inf (BM=64, WM=64, BK=64, occ=2, 47 KiB)
using SwigluRegR4T1W4    = Q5RegDirectSimtSchedule<4, 1, 4, 6>;
using SwigluRegR4T2W4    = Q5RegDirectSimtSchedule<4, 2, 4, 6>;
using SwigluRegR4T4W4    = Q5RegDirectSimtSchedule<4, 4, 4, 4>;
using SwigluSk32x16W4    = Q5A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>;
using SwigluSk32x32W2    = Q5A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>;
using SwigluTma32x48K128 = Q5A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 128, 2, 1>;
using SwigluTma32x64K128 = Q5A16TmaPrefetchSchedule<32, 64, 32, 16, 2, 128, 2, 1>;
using SwigluTma64x128K64 = Q5A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 64, 2, 1>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kSwigluVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

template <class S>
sm12x::OccLadder probe_swiglu_reg_occ() {
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluPairEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q5_a16_reg_direct_kernel<S, Full, Full, Full, ContiguousBf16Output, Ep,
                                                     true>),
                        S::kThreads, 0};
            }
            using Ep = SwiGluPairEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q5_a16_reg_direct_kernel<S, Full, Full, Full, ContiguousBf16Output, Ep,
                                                 true>),
                    S::kThreads, 0};
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_sliced_occ() {
    using Rows = SwiGluSlicedKRows<S::kBlockRows>;
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluSlicedKFragmentEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q5_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output, Ep,
                                                       Rows, Q5SlicedSplitMode::None>),
                        S::kThreads, 0};
            }
            using Ep = SwiGluSlicedKFragmentEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q5_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output, Ep, Rows,
                                                   Q5SlicedSplitMode::None>),
                    S::kThreads, 0};
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_tma_occ() {
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q5_a16_tma_prefetch_kernel<S, Full, Q5TmaSplitMode::None,
                                                       ContiguousBf16Output, Ep, true>),
                        S::kThreads, q5_tma_shared_bytes<S, ContiguousBf16Output, Ep, true>};
            }
            using Ep = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q5_a16_tma_prefetch_kernel<S, Full, Q5TmaSplitMode::None,
                                                   ContiguousBf16Output, Ep, true>),
                    S::kThreads, q5_tma_shared_bytes<S, ContiguousBf16Output, Ep, true>};
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

} // namespace

bool dispatch_q5_swiglu(std::uint32_t id, const Q5LaunchArgs& a, float clamp_limit) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    const int half_rows = a.rows / 2;
    const ContiguousBf16Output out{a.out, half_rows};

    auto go_reg = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q5_a16_reg_direct<S, true>(ops, out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                              a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            const SwiGluSlicedKRows<S::kBlockRows> row_policy{half_rows};
            launch_q5_a16_sliced_k_mma<S>(
                ops, out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.stream, row_policy);
        });
        return true;
    };
    auto go_tma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q5_a16_tma_prefetch<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr, a.sched,
                a.device_id, a.stream);
        });
        return true;
    };

    const bool tma_k_ok = (a.k == a.padded_k) && (a.k % 128 == 0);
    const bool tma32_ok = tma_k_ok && (a.rows % 32 == 0);
    const bool tma64_ok = tma_k_ok && (a.rows % 64 == 0);

    switch (id) {
    // 1. Direct GEMV (T=1) & SIMT (T=2..4)
    case kQ5Direct_R4_T1_W4:
    case kQ5Direct_R2_T1_W4:
        return go_reg.template operator()<SwigluRegR4T1W4>();
    case kQ5Direct_R4_T2_W4:
        return go_reg.template operator()<SwigluRegR4T2W4>();
    case kQ5Direct_R4_T4_W4:
    case kQ5Direct_R2_T4_W2:
    case kQ5Direct_R2_T4_W4:
        return go_reg.template operator()<SwigluRegR4T4W4>();
    case kQ5Direct_R4_T8_W4:
        return go_sk.template operator()<SwigluSk32x16W4>();

    // 2. Sliced-K MMA (universal align_m=2, align_k=8)
    case kQ5Sliced_32x16_W4:
    case kQ5Sliced_16x8_W4:
    case kQ5Sliced_16x16_W2:
    case kQ5Sliced_16x16_W4:
        return go_sk.template operator()<SwigluSk32x16W4>();
    case kQ5Sliced_16x24_W4:
    case kQ5Sliced_16x32_W4:
    case kQ5Sliced_32x24_W4_PW:
    case kQ5Sliced_32x32_W2:
    case kQ5Sliced_32x32_W4_S1:
    case kQ5Sliced_32x32_W4_S2:
    case kQ5Sliced_32x64_W2_S1:
    case kQ5Mma_64x128_K64:
    case kQ5Mma_32x128_K64:
        return go_sk.template operator()<SwigluSk32x32W2>();

    // 3. Native TMA Prefetch MMA specialists (32x48_K128 / 32x64_K128 occ=3 / 64x128_K64, WM==BM)
    case kQ5TmaPref_32x32_K64:
    case kQ5TmaPref_64x32_K64:
        if (a.tokens <= 32) { return go_sk.template operator()<SwigluSk32x32W2>(); }
        if (tma32_ok) { return go_tma.template operator()<SwigluTma32x48K128>(); }
        return go_sk.template operator()<SwigluSk32x32W2>();
    case kQ5TmaPref_32x48_K64:
    case kQ5TmaPref_64x48_K64:
        if (a.tokens <= 48 && tma32_ok) { return go_tma.template operator()<SwigluTma32x48K128>(); }
        if (tma32_ok) { return go_tma.template operator()<SwigluTma32x64K128>(); }
        return go_sk.template operator()<SwigluSk32x32W2>();
    case kQ5TmaPref_32x64_K64:
    case kQ5TmaPref_32x128_K64:
    case kQ5TmaPref_64x64_K128:
        if (a.tokens <= 48 && tma32_ok) { return go_tma.template operator()<SwigluTma32x48K128>(); }
        if ((a.tokens <= 64 || (a.tokens <= 128 && a.rows <= 8192)) && tma32_ok) {
            return go_tma.template operator()<SwigluTma32x64K128>();
        }
        if (tma64_ok) { return go_tma.template operator()<SwigluTma64x128K64>(); }
        if (tma32_ok) { return go_tma.template operator()<SwigluTma32x64K128>(); }
        return go_sk.template operator()<SwigluSk32x32W2>();
    case kQ5TmaPref_64x128_K64:
    case kQ5TmaPref_64x96_K64:
    case kQ5TmaPref_128x96_K64:
    case kQ5TmaPref_64x256_K64:
        if (a.tokens <= 128 && a.rows <= 8192 && tma32_ok) {
            return go_tma.template operator()<SwigluTma32x64K128>();
        }
        if (tma64_ok) { return go_tma.template operator()<SwigluTma64x128K64>(); }
        if (tma32_ok) { return go_tma.template operator()<SwigluTma32x64K128>(); }
        return go_sk.template operator()<SwigluSk32x32W2>();
    default:
        return false;
    }
}

sm12x::OccLadder probe_q5_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kQ5Direct_R4_T1_W4:    return probe_swiglu_reg_occ<SwigluRegR4T1W4>();
    case kQ5Direct_R4_T2_W4:    return probe_swiglu_reg_occ<SwigluRegR4T2W4>();
    case kQ5Direct_R4_T4_W4:    return probe_swiglu_reg_occ<SwigluRegR4T4W4>();
    case kQ5Sliced_32x16_W4:    return probe_swiglu_sliced_occ<SwigluSk32x16W4>();
    case kQ5Sliced_32x32_W2:    return probe_swiglu_sliced_occ<SwigluSk32x32W2>();
    case kQ5TmaPref_32x48_K64:  return probe_swiglu_tma_occ<SwigluTma32x48K128>();
    case kQ5TmaPref_32x64_K64:  return probe_swiglu_tma_occ<SwigluTma32x64K128>();
    case kQ5TmaPref_64x128_K64: return probe_swiglu_tma_occ<SwigluTma64x128K64>();
    default:
        throw std::logic_error("probe_q5_swiglu_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q5
