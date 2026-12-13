#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_gemv.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh"

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_sliced_k(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                     int dev, cudaStream_t stream) {
    if (sm12x::maybe_capture_occ(
            nvfp4_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Nvfp4IdentityRows>,
            Schedule::kThreads, Schedule::kSharedBytes)) {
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
    case kNvfp4A16Gemv_W4_R2_V16_Staged:
        return go_gemv.template operator()<Nvfp4A16GemvSchedule<
            4, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>>();
    case kNvfp4A16Gemv_W8_R2_V16_Staged:
        return go_gemv.template operator()<Nvfp4A16GemvSchedule<
            8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>>();
    case kNvfp4A16Gemv_W8_R4_V16_Staged:
        return go_gemv.template operator()<Nvfp4A16GemvSchedule<
            8, 4, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>>();
    case kNvfp4A16Gemv_W4_R4_V16_Direct:
        return go_gemv.template operator()<Nvfp4A16GemvSchedule<
            4, 4, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>>();
    case kNvfp4A16Gemv_W4_R2_V8_Direct:
        return go_gemv.template operator()<Nvfp4A16GemvSchedule<
            4, 2, 8, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>>();
    case kNvfp4A16Gemv_W8_R2_V16_Stream:
        return go_gemv.template operator()<Nvfp4A16GemvSchedule<
            8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Streaming, 2>>();

    case kNvfp4A16Simt_T2_W8_R2_Shared:
        return go_simt.template operator()<
            Nvfp4A16SimtSchedule<8, 1, 2, 16, 2, 2, Nvfp4SimtActivationAccess::TokenPacked,
                                 Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 1,
                                 Nvfp4SimtBlockOrder::RowsContiguous, 2>, 2>();
    case kNvfp4A16Simt_T2_W4_R2_Packed:
        return go_simt.template operator()<
            Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 2, Nvfp4SimtActivationAccess::TokenPacked,
                                 Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                 Nvfp4SimtBlockOrder::RowsContiguous, 2>, 2>();
    case kNvfp4A16Simt_T2_R4_W2_Staged:
        return go_simt.template operator()<
            Nvfp4A16SimtSchedule<4, 1, 4, 16, 2, 4, Nvfp4SimtActivationAccess::TokenPacked,
                                 Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 1,
                                 Nvfp4SimtBlockOrder::RowsContiguous, 2>, 2>();
    case kNvfp4A16Simt_T4_W8_R2_Shared:
        return go_simt.template operator()<
            Nvfp4A16SimtSchedule<8, 1, 2, 16, 4, 2, Nvfp4SimtActivationAccess::TokenPacked,
                                 Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 1,
                                 Nvfp4SimtBlockOrder::RowsContiguous, 2>, 4>();
    case kNvfp4A16Simt_T4_W4_R2_Packed:
        return go_simt.template operator()<
            Nvfp4A16SimtSchedule<4, 1, 2, 16, 4, 2, Nvfp4SimtActivationAccess::TokenPacked,
                                 Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                 Nvfp4SimtBlockOrder::RowsContiguous, 2>, 4>();

    case kNvfp4A16Sliced_T8_KW16:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            16, 8, 1, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T8_KW8:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            8, 8, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T8_KW8_Vec:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            8, 8, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2, true>>();
    case kNvfp4A16Sliced_T16_KW16:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            16, 16, 1, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T16_KW8:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            8, 16, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T16_KW4:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            4, 16, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T32_KW8:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            8, 32, 1, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T32_KW4:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            4, 32, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    case kNvfp4A16Sliced_T64_KW2:
        return go_sliced.template operator()<Nvfp4A16SlicedKMmaSchedule<
            2, 64, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
