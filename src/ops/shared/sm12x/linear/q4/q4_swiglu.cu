#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/q4/q4_a16_direct_simt.cuh"
#include "shared/sm12x/linear/q4/q4_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q4/q4_module_internal.h"
#include "shared/sm12x/linear/q4/q4_pool.cuh"
#include "shared/sm12x/linear/q4/q4_sliced_k_launch.cuh"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q4 {
namespace {

// Curated 8-kernel Q4 SwiGLU specialist pool:
//  - Small / decode / universal align_m=2 fallback:
//    7007 (Direct R4_T2_W4, T=1..2), 7021 (Sliced 16x8_W4, T=3..8),
//    7023 (Sliced 16x16_W2, T=9..16 & align_m=2 universal fallback)
//  - Mid / large-T TMA Prefetch:
//    7068 (TmaPref 32x32_K128, T=17..32), 7061 (TmaPref 32x48_K128, T=48),
//    7062 (TmaPref 32x64_K64, T=48..256), 7070 (TmaPref 32x128_K64, T=128..inf small-N),
//    7064 (TmaPref 64x128_K64, T=256..inf large-N)
using SwigluDirectR4T2    = Q4DirectSimtSchedule<4, 2, 4, 8>;
using SwigluSliced16x8    = Q4A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>;
using SwigluSliced16x16   = Q4A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>;
using SwigluTmaPref32x32  = Q4A16TmaPrefetchSchedule<32, 32, 32, 8, 3, 0, 1, 16, 4, 1, 128, 2>;
using SwigluTmaPref32x48  = Q4A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 0, 1, 16, 4, 1, 128, 2>;
using SwigluTmaPref32x64  = Q4A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 0, 2, 16, 4, 1, 64, 2>;
using SwigluTmaPref32x128 = Q4A16TmaPrefetchSchedule<32, 128, 32, 16, 2, 0, 2, 16, 4, 1, 64, 2>;
using SwigluTmaPref64x128 = Q4A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 1, 16, 4, 1, 64, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kSwigluVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

template <class S>
sm12x::OccLadder probe_swiglu_direct_occ() {
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluPairEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q4_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output, Ep,
                                                      true>),
                        S::kThreads, 0};
            }
            using Ep = SwiGluPairEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q4_a16_direct_simt_kernel<S, Full, Full, Full, ContiguousBf16Output, Ep,
                                                  true>),
                    S::kThreads, 0};
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_sliced_occ() {
    using Rows = SwiGluSlicedKRows<S::kBlockRows>;
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluSlicedKFragmentEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q4_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output, Ep,
                                                       Rows, false>),
                        S::kThreads, 0};
            }
            using Ep = SwiGluSlicedKFragmentEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q4_a16_sliced_k_mma_kernel<S, Full, Full, ContiguousBf16Output, Ep, Rows,
                                                   false>),
                    S::kThreads, 0};
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_tma_occ() {
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q4_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep,
                                                       common::SplitKMode::None, true>),
                        S::kThreads, q4_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
            using Ep = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q4_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep,
                                                   common::SplitKMode::None, true>),
                    S::kThreads, q4_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q4_swiglu(std::uint32_t id, const Q4LaunchArgs& a, float clamp_limit) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    const int half_rows = a.rows / 2;
    const ContiguousBf16Output out{a.out, half_rows};

    const bool rows_64_ok  = ((a.rows % 64) == 0);
    const bool rows_32_ok  = ((a.rows % 32) == 0);
    const bool tma_k128_ok = (a.k == a.padded_k && a.k >= 256 && (a.k % 128) == 0);
    const bool tma_k256_ok = (a.k == a.padded_k && a.k >= 256 && (a.k % 256) == 0);

    auto go_direct = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q4_direct_simt<SwigluDirectR4T2, true>(
                ops, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            const SwiGluSlicedKRows<S::kBlockRows> row_policy{half_rows};
            launch_q4_a16_sliced_k_mma<S>(
                ops, out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.stream,
                row_policy);
        });
        return true;
    };
    auto go_tma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q4_a16_tma_prefetch<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                -1, 1, nullptr, nullptr);
        });
        return true;
    };

    switch (id) {
    // Curated 8-kernel specialists + compatibility mapping from legacy linear-pool IDs.
    case kQ4Gemv_R4_W1:
    case kQ4Gemv_R4_W4:
    case kQ4Direct_R1_T1_W4:
    case kQ4Direct_R2_T1_W4:
    case kQ4Direct_R2_T2_W4:
    case kQ4Direct_R4_T2_W4:
    case kQ4Direct_R4_T1_W4:
    case kQ4Simt_R4_T2_W2:
        return go_direct();

    case kQ4Direct_R4_T4_W4:
    case kQ4Direct_R4_T8_W4:
    case kQ4Simt_R4_T3_W2:
    case kQ4Sliced_16x8_W4:
    case kQ4Sliced_32x8_W4:
        return go_sk.template operator()<SwigluSliced16x8>();

    case kQ4Sliced_16x16_W2:
    case kQ4Sliced_16x16_W4:
    case kQ4Sliced_16x16_W8:
    case kQ4Sliced_32x16_W4:
    case kQ4Sliced_32x16_W4_S1:
        return go_sk.template operator()<SwigluSliced16x16>();

    case kQ4Sliced_16x32_W4:
    case kQ4Sliced_32x32_W2:
    case kQ4Sliced_32x32_W4:
    case kQ4Sliced_32x32_W4_S1:
    case kQ4TmaPref_32x24_K128:
    case kQ4TmaPref_32x32_K128:
        if (a.rows <= 4096 && a.tokens <= 32) {
            return go_sk.template operator()<SwigluSliced16x16>();
        }
        if (rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x32>();
        }
        return go_sk.template operator()<SwigluSliced16x16>();

    case kQ4TmaPref_32x48_K128:
        if (rows_32_ok && tma_k256_ok) {
            if (a.rows > 4096 && a.rows <= 16384) {
                return go_tma.template operator()<SwigluTmaPref32x64>();
            }
            return go_tma.template operator()<SwigluTmaPref32x48>();
        }
        return go_sk.template operator()<SwigluSliced16x16>();

    case kQ4Sliced_32x64_W2:
    case kQ4TmaPref_32x64_K64:
    case kQ4TmaPref_64x64_K128:
        if (a.rows <= 4096 && a.tokens >= 256 && rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x128>();
        }
        if (rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x64>();
        }
        return go_sk.template operator()<SwigluSliced16x16>();

    case kQ4TmaPref_32x128_K64:
        if (a.rows <= 4096 && a.tokens < 256 && rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x64>();
        }
        if (rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x128>();
        }
        return go_sk.template operator()<SwigluSliced16x16>();

    case kQ4Mma_64x64_K64:
    case kQ4Mma_64x128_K64:
    case kQ4TmaPref_64x96_K128:
    case kQ4TmaPref_64x128_K64:
    case kQ4TmaPref_128x96_K64:
    case kQ4TmaPref_64x256_K64_R64:
        if (a.rows <= 4096 && a.tokens >= 256 && a.tokens != 512 && rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x128>();
        }
        if (((a.rows <= 4096 && a.tokens < 256) || (a.rows > 4096 && a.rows <= 16384 && a.tokens <= 256)) &&
            rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x64>();
        }
        if (rows_64_ok && tma_k128_ok) {
            return go_tma.template operator()<SwigluTmaPref64x128>();
        }
        if (rows_32_ok && tma_k256_ok) {
            return go_tma.template operator()<SwigluTmaPref32x64>();
        }
        return go_sk.template operator()<SwigluSliced16x16>();

    default: return false;
    }
}

sm12x::OccLadder probe_q4_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kQ4Direct_R4_T2_W4: return probe_swiglu_direct_occ<SwigluDirectR4T2>();
    case kQ4Sliced_16x8_W4: return probe_swiglu_sliced_occ<SwigluSliced16x8>();
    case kQ4Sliced_16x16_W2: return probe_swiglu_sliced_occ<SwigluSliced16x16>();
    case kQ4TmaPref_32x32_K128: return probe_swiglu_tma_occ<SwigluTmaPref32x32>();
    case kQ4TmaPref_32x48_K128: return probe_swiglu_tma_occ<SwigluTmaPref32x48>();
    case kQ4TmaPref_32x64_K64: return probe_swiglu_tma_occ<SwigluTmaPref32x64>();
    case kQ4TmaPref_32x128_K64: return probe_swiglu_tma_occ<SwigluTmaPref32x128>();
    case kQ4TmaPref_64x128_K64: return probe_swiglu_tma_occ<SwigluTmaPref64x128>();
    default:
        throw std::logic_error("probe_q4_swiglu_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q4
