#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_gemv.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

using GemvW4R2V16Staged = Nvfp4A16GemvSchedule<4, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using GemvW8R2V16Staged = Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using GemvW4R4V16Direct = Nvfp4A16GemvSchedule<4, 4, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>;
using GemvW4R2V8Direct  = Nvfp4A16GemvSchedule<4, 2, 8, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>;
using GemvW8R2V16Stream = Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Streaming, 2>;

using SimtT2W8R2Shared = Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 2, Nvfp4SimtActivationAccess::TokenPacked,
                                              Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 1,
                                              Nvfp4SimtBlockOrder::RowsContiguous, 2>;
using SimtT2W4R2Packed = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 2, Nvfp4SimtActivationAccess::TokenPacked,
                                              Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                              Nvfp4SimtBlockOrder::RowsContiguous, 2>;
using SimtT2R4W2Staged = Nvfp4A16SimtSchedule<4, 1, 4, 16, 2, 4, Nvfp4SimtActivationAccess::TokenPacked,
                                              Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 1,
                                              Nvfp4SimtBlockOrder::RowsContiguous, 2>;

using SlicedT8KW16   = Nvfp4A16SlicedKMmaSchedule<16, 8, 1, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>;
using SlicedT8KW8    = Nvfp4A16SlicedKMmaSchedule<8, 8, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>;
using SlicedT8KW8Vec = Nvfp4A16SlicedKMmaSchedule<8, 8, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2, true>;
using SlicedT16KW8   = Nvfp4A16SlicedKMmaSchedule<8, 16, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>;
using SlicedT16KW4   = Nvfp4A16SlicedKMmaSchedule<4, 16, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>;
using SlicedT32KW4   = Nvfp4A16SlicedKMmaSchedule<4, 32, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};
constexpr std::array<int, 5> kStagedKSteps16{4096, 8192, 16384, 32768, 65536};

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
    auto resolve = [](sm12x::Variant v, int k) {
        const void* fn = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_gemv_rt_kernel<S, ContiguousBf16Output, BiasEpilogue, false>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_gemv_rt_kernel<S, ContiguousBf16Output, ResidualEpilogue, false>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_gemv_rt_kernel<S, SingleSegBf16Output, IdentityEpilogue, false>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_gemv_rt_kernel<S, ContiguousBf16Output, IdentityEpilogue, false>);
            break;
        }
        const int dyn_smem = (S::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                                 ? (S::kBlockRows * (k / 16))
                                 : 0;
        return std::tuple<const void*, int, int>{fn, S::kThreads, dyn_smem};
    };
    if constexpr (S::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        return sm12x::probe_occ_ladder(kGemvVariants, kStagedKSteps16, resolve);
    } else {
        return sm12x::probe_occ_ladder(kGemvVariants, kUnboundedK, resolve);
    }
}

template <class S, int ActiveTokens>
sm12x::OccLadder probe_simt_occ() {
    auto resolve = [](sm12x::Variant v, int k) {
        const void* fn = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_simt_rt_kernel<S, ActiveTokens, ContiguousBf16Output, BiasEpilogue, false>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_simt_rt_kernel<S, ActiveTokens, ContiguousBf16Output, ResidualEpilogue, false>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_simt_rt_kernel<S, ActiveTokens, SingleSegBf16Output, IdentityEpilogue, false>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_simt_rt_kernel<S, ActiveTokens, ContiguousBf16Output, IdentityEpilogue, false>);
            break;
        }
        const int dyn_smem = (S::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                                 ? (S::kBlockRows * (k / 16))
                                 : 0;
        return std::tuple<const void*, int, int>{fn, S::kThreads, dyn_smem};
    };
    if constexpr (S::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        return sm12x::probe_occ_ladder(kMultiTokVariants, kStagedKSteps16, resolve);
    } else {
        return sm12x::probe_occ_ladder(kMultiTokVariants, kUnboundedK, resolve);
    }
}

template <class S>
sm12x::OccLadder probe_sliced_occ() {
    return sm12x::probe_occ_ladder(kMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kDyn = (S::kSharedBytes > 48 * 1024) ? S::kSharedBytes : 0;
        const void* fn     = nullptr;
        switch (v.epilogue) {
        case common::EpilogueMask::Bias:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_sliced_k_mma_kernel<S, ContiguousBf16Output, BiasEpilogue, Nvfp4IdentityRows>);
            break;
        case common::EpilogueMask::Residual:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_sliced_k_mma_kernel<S, ContiguousBf16Output, ResidualEpilogue, Nvfp4IdentityRows>);
            break;
        case common::EpilogueMask::SingleSegSplit:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_sliced_k_mma_kernel<S, SingleSegBf16Output, IdentityEpilogue, Nvfp4IdentityRows>);
            break;
        default:
            fn = reinterpret_cast<const void*>(
                nvfp4_a16_sliced_k_mma_kernel<S, ContiguousBf16Output, IdentityEpilogue, Nvfp4IdentityRows>);
            break;
        }
        return std::tuple<const void*, int, int>{fn, S::kThreads, kDyn};
    });
}

template <class Schedule, class Output, class Epilogue>
void launch_sliced_k(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                     int dev, cudaStream_t stream) {
    constexpr int dyn_bytes = (Schedule::kSharedBytes > 48 * 1024) ? Schedule::kSharedBytes : 0;
    if (sm12x::maybe_capture_occ(
            nvfp4_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Nvfp4IdentityRows>,
            Schedule::kThreads, dyn_bytes)) {
        return;
    }
    validate_nvfp4_operands<Schedule>(p);
    constexpr int capacity = Schedule::kBlockTokens;
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("NVFP4 A16 Sliced-K requires aligned rows and K");
    }
    constexpr auto kernel =
        nvfp4_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Nvfp4IdentityRows>;
    const int bytes = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
    common::for_each_token_slice(p.tokens, capacity, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, capacity)));
        kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), stream>>>(
            p, output, epilogue, Nvfp4IdentityRows{}, offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace

bool dispatch_nvfp4_a16_small(std::uint32_t id, const Nvfp4LaunchArgs& a) {
    const Nvfp4A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n, a.alpha};

    auto go_gemv = [&]<class S>() {
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_nvfp4_a16_gemv_rt<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S, int ActiveTokens>() {
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_nvfp4_a16_simt_rt<S, ActiveTokens>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    auto go_sliced = [&]<class S>() {
        with_nvfp4_output_epilogue(a, [&](auto out, auto ep) {
            launch_sliced_k<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };

    switch (id) {
    case kNvfp4A16Gemv_W4_R2_V16_Staged: return go_gemv.template operator()<GemvW4R2V16Staged>();
    case kNvfp4A16Gemv_W8_R2_V16_Staged: return go_gemv.template operator()<GemvW8R2V16Staged>();
    case kNvfp4A16Gemv_W4_R4_V16_Direct: return go_gemv.template operator()<GemvW4R4V16Direct>();
    case kNvfp4A16Gemv_W4_R2_V8_Direct:  return go_gemv.template operator()<GemvW4R2V8Direct>();
    case kNvfp4A16Gemv_W8_R2_V16_Stream: return go_gemv.template operator()<GemvW8R2V16Stream>();

    case kNvfp4A16Simt_T2_W8_R2_Shared:  return go_simt.template operator()<SimtT2W8R2Shared, 2>();
    case kNvfp4A16Simt_T2_W4_R2_Packed:  return go_simt.template operator()<SimtT2W4R2Packed, 2>();
    case kNvfp4A16Simt_T2_R4_W2_Staged:  return go_simt.template operator()<SimtT2R4W2Staged, 2>();

    case kNvfp4A16Sliced_T8_KW16:        return go_sliced.template operator()<SlicedT8KW16>();
    case kNvfp4A16Sliced_T8_KW8:         return go_sliced.template operator()<SlicedT8KW8>();
    case kNvfp4A16Sliced_T8_KW8_Vec:     return go_sliced.template operator()<SlicedT8KW8Vec>();
    case kNvfp4A16Sliced_T16_KW8:        return go_sliced.template operator()<SlicedT16KW8>();
    case kNvfp4A16Sliced_T16_KW4:        return go_sliced.template operator()<SlicedT16KW4>();
    case kNvfp4A16Sliced_T32_KW4:        return go_sliced.template operator()<SlicedT32KW4>();
    default: return false;
    }
}

sm12x::OccLadder probe_nvfp4_a16_small_occ(std::uint32_t id) {
    switch (id) {
    case kNvfp4A16Gemv_W4_R2_V16_Staged: return probe_gemv_occ<GemvW4R2V16Staged>();
    case kNvfp4A16Gemv_W8_R2_V16_Staged: return probe_gemv_occ<GemvW8R2V16Staged>();
    case kNvfp4A16Gemv_W4_R4_V16_Direct: return probe_gemv_occ<GemvW4R4V16Direct>();
    case kNvfp4A16Gemv_W4_R2_V8_Direct:  return probe_gemv_occ<GemvW4R2V8Direct>();
    case kNvfp4A16Gemv_W8_R2_V16_Stream: return probe_gemv_occ<GemvW8R2V16Stream>();

    case kNvfp4A16Simt_T2_W8_R2_Shared:  return probe_simt_occ<SimtT2W8R2Shared, 2>();
    case kNvfp4A16Simt_T2_W4_R2_Packed:  return probe_simt_occ<SimtT2W4R2Packed, 2>();
    case kNvfp4A16Simt_T2_R4_W2_Staged:  return probe_simt_occ<SimtT2R4W2Staged, 2>();

    case kNvfp4A16Sliced_T8_KW16:        return probe_sliced_occ<SlicedT8KW16>();
    case kNvfp4A16Sliced_T8_KW8:         return probe_sliced_occ<SlicedT8KW8>();
    case kNvfp4A16Sliced_T8_KW8_Vec:     return probe_sliced_occ<SlicedT8KW8Vec>();
    case kNvfp4A16Sliced_T16_KW8:        return probe_sliced_occ<SlicedT16KW8>();
    case kNvfp4A16Sliced_T16_KW4:        return probe_sliced_occ<SlicedT16KW4>();
    case kNvfp4A16Sliced_T32_KW4:        return probe_sliced_occ<SlicedT32KW4>();
    default:
        throw std::logic_error("nvfp4 a16_small occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
