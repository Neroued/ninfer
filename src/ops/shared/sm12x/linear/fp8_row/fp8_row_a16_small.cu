#include "shared/sm12x/linear/fp8_row/fp8_row_module_internal.h"
#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::fp8_row {

namespace {

using GemvW4R2V8   = Fp8A16GemvSchedule<4, 2, 8, 4, Fp8CodeCache::Default, 2, 2>;
using GemvW2R2V8   = Fp8A16GemvSchedule<2, 2, 8, 4, Fp8CodeCache::Default, 2, 4>;
using SimtT2W4     = Fp8A16SimtSchedule<4, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                                        Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
using SimtT4W4     = Fp8A16SimtSchedule<4, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                                        Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
using SlicedT8KW4  = Fp8A16SlicedKMmaSchedule<4, 8, 1>;
using SlicedT8KW8  = Fp8A16SlicedKMmaSchedule<8, 8, 2>;
using SlicedT8KW16 = Fp8A16SlicedKMmaSchedule<16, 8, 1>;
using SlicedT16KW2 = Fp8A16SlicedKMmaSchedule<2, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>;
using SlicedT16KW4 = Fp8A16SlicedKMmaSchedule<4, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>;
using SlicedT16KW8 = Fp8A16SlicedKMmaSchedule<8, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>;
using SlicedT32KW4 = Fp8A16SlicedKMmaSchedule<4, 32, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>;
using SlicedT32KW8 = Fp8A16SlicedKMmaSchedule<8, 32, 2>;
using SlicedT64KW2 = Fp8A16SlicedKMmaSchedule<2, 64, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kGemvVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

constexpr std::array<sm12x::Variant, 8> kMultiTokVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Residual, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::SingleSegSplit, false, false},
}};

template <class S>
sm12x::OccLadder probe_gemv_occ() {
    return sm12x::probe_occ_ladder(kGemvVariants, kUnboundedK, [](sm12x::Variant v, int) {
        const void* fn = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                fp8_a16_gemv_kernel<S, ContiguousBf16Output, BiasEpilogue, Fp8IdentityRows>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                fp8_a16_gemv_kernel<S, ContiguousBf16Output, ResidualEpilogue, Fp8IdentityRows>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                fp8_a16_gemv_kernel<S, SingleSegBf16Output, IdentityEpilogue, Fp8IdentityRows>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                fp8_a16_gemv_kernel<S, ContiguousBf16Output, IdentityEpilogue, Fp8IdentityRows>);
            break;
        }
        return std::tuple<const void*, int, int>{fn, S::kThreads, 0};
    });
}

template <int Rows, int KWarps, int Values>
sm12x::OccLadder probe_split_k_gemv_occ() {
    return sm12x::probe_occ_ladder(kGemvVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kThreads = Rows * KWarps * 32;
        const void* fn = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                fp8_a16_split_k_gemv_kernel<Rows, KWarps, Values, ContiguousBf16Output, BiasEpilogue>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                fp8_a16_split_k_gemv_kernel<Rows, KWarps, Values, ContiguousBf16Output, ResidualEpilogue>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                fp8_a16_split_k_gemv_kernel<Rows, KWarps, Values, SingleSegBf16Output, IdentityEpilogue>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                fp8_a16_split_k_gemv_kernel<Rows, KWarps, Values, ContiguousBf16Output, IdentityEpilogue>);
            break;
        }
        return std::tuple<const void*, int, int>{fn, kThreads, 0};
    });
}

template <class S>
sm12x::OccLadder probe_simt_occ() {
    return sm12x::probe_occ_ladder(kMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) {
        const void* fn = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                fp8_a16_simt_kernel<S, ContiguousBf16Output, BiasEpilogue, Fp8IdentityRows>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                fp8_a16_simt_kernel<S, ContiguousBf16Output, ResidualEpilogue, Fp8IdentityRows>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                fp8_a16_simt_kernel<S, SingleSegBf16Output, IdentityEpilogue, Fp8IdentityRows>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                fp8_a16_simt_kernel<S, ContiguousBf16Output, IdentityEpilogue, Fp8IdentityRows>);
            break;
        }
        return std::tuple<const void*, int, int>{fn, S::kThreads, 0};
    });
}

template <class S>
sm12x::OccLadder probe_sliced_occ() {
    return sm12x::probe_occ_ladder(kMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kDyn = (S::kSharedBytes > 48 * 1024) ? S::kSharedBytes : 0;
        const void* fn = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                fp8_a16_sliced_k_mma_kernel<S, ContiguousBf16Output, BiasEpilogue, Fp8IdentityRows>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                fp8_a16_sliced_k_mma_kernel<S, ContiguousBf16Output, ResidualEpilogue, Fp8IdentityRows>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                fp8_a16_sliced_k_mma_kernel<S, SingleSegBf16Output, IdentityEpilogue, Fp8IdentityRows>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                fp8_a16_sliced_k_mma_kernel<S, ContiguousBf16Output, IdentityEpilogue, Fp8IdentityRows>);
            break;
        }
        return std::tuple<const void*, int, int>{fn, S::kThreads, kDyn};
    });
}

} // namespace

bool dispatch_fp8_row_a16_small(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    const Fp8A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n};
    auto go_gemv = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_gemv<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_split_k_gemv = [&]<int Rows, int KWarps, int Values>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_split_k_gemv<Rows, KWarps, Values>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_sliced = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_sliced_k_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA16Gemv_W4_R2_V8:         return go_gemv.template operator()<GemvW4R2V8>();
    case kFp8RowA16Gemv_W2_R2_V8:         return go_gemv.template operator()<GemvW2R2V8>();
    case kFp8RowA16SplitKGemv_R4_KW4_V8:  return go_split_k_gemv.template operator()<4, 4, 8>();
    case kFp8RowA16SplitKGemv_R4_KW2_V16: return go_split_k_gemv.template operator()<4, 2, 16>();

    case kFp8RowA16Simt_T2_W4:            return go_simt.template operator()<SimtT2W4>();
    case kFp8RowA16Simt_T4_W4:            return go_simt.template operator()<SimtT4W4>();

    case kFp8RowA16Sliced_T8_KW4:         return go_sliced.template operator()<SlicedT8KW4>();
    case kFp8RowA16Sliced_T8_KW8:         return go_sliced.template operator()<SlicedT8KW8>();
    case kFp8RowA16Sliced_T8_KW16:        return go_sliced.template operator()<SlicedT8KW16>();
    case kFp8RowA16Sliced_T16_KW2:        return go_sliced.template operator()<SlicedT16KW2>();
    case kFp8RowA16Sliced_T16_KW4:        return go_sliced.template operator()<SlicedT16KW4>();
    case kFp8RowA16Sliced_T16_KW8:        return go_sliced.template operator()<SlicedT16KW8>();
    case kFp8RowA16Sliced_T32_KW4:        return go_sliced.template operator()<SlicedT32KW4>();
    case kFp8RowA16Sliced_T32_KW8:        return go_sliced.template operator()<SlicedT32KW8>();
    case kFp8RowA16Sliced_T64_KW2:        return go_sliced.template operator()<SlicedT64KW2>();
    default: return false;
    }
}

sm12x::OccLadder probe_fp8_row_a16_small_occ(std::uint32_t id) {
    switch (id) {
    case kFp8RowA16Gemv_W4_R2_V8:         return probe_gemv_occ<GemvW4R2V8>();
    case kFp8RowA16Gemv_W2_R2_V8:         return probe_gemv_occ<GemvW2R2V8>();
    case kFp8RowA16SplitKGemv_R4_KW4_V8:  return probe_split_k_gemv_occ<4, 4, 8>();
    case kFp8RowA16SplitKGemv_R4_KW2_V16: return probe_split_k_gemv_occ<4, 2, 16>();
    case kFp8RowA16Simt_T2_W4:            return probe_simt_occ<SimtT2W4>();
    case kFp8RowA16Simt_T4_W4:            return probe_simt_occ<SimtT4W4>();
    case kFp8RowA16Sliced_T8_KW4:         return probe_sliced_occ<SlicedT8KW4>();
    case kFp8RowA16Sliced_T8_KW8:         return probe_sliced_occ<SlicedT8KW8>();
    case kFp8RowA16Sliced_T8_KW16:        return probe_sliced_occ<SlicedT8KW16>();
    case kFp8RowA16Sliced_T16_KW2:        return probe_sliced_occ<SlicedT16KW2>();
    case kFp8RowA16Sliced_T16_KW4:        return probe_sliced_occ<SlicedT16KW4>();
    case kFp8RowA16Sliced_T16_KW8:        return probe_sliced_occ<SlicedT16KW8>();
    case kFp8RowA16Sliced_T32_KW4:        return probe_sliced_occ<SlicedT32KW4>();
    case kFp8RowA16Sliced_T32_KW8:        return probe_sliced_occ<SlicedT32KW8>();
    case kFp8RowA16Sliced_T64_KW2:        return probe_sliced_occ<SlicedT64KW2>();
    default:
        throw std::logic_error("fp8_row a16_small occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
