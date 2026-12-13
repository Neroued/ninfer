#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_gemv.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh"

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

template <class Schedule, class Output, class Epilogue>
void launch_sliced_k_swiglu(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                            int dev, cudaStream_t stream) {
    validate_nvfp4_operands<Schedule>(p);
    constexpr int capacity = Schedule::kBlockTokens;
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("NVFP4 A16 Sliced-K SwiGLU requires aligned rows and K");
    }
    using Rows            = SwiGluBranchRows<Schedule::kBlockRows / 2>;
    constexpr auto kernel = nvfp4_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Rows>;
    const int bytes       = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
    common::for_each_token_slice(p.tokens, capacity, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, capacity)));
        kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), stream>>>(
            p, output, epilogue, Rows{}, offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <class Schedule, class Output, class Epilogue>
void launch_a16_mma_swiglu(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                           int dev, cudaStream_t stream) {
    validate_nvfp4_operands<Schedule>(p);
    if ((p.rows % Schedule::kBlockRows) != 0 || (p.k % Schedule::kBlockK) != 0) {
        throw std::invalid_argument("NVFP4 A16 MMA SwiGLU requires aligned rows and K");
    }
    using Rows = SwiGluRowMajorMmaRows<Schedule>;
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
        auto run = [&]<bool Full>() {
            constexpr auto kernel = nvfp4_a16_mma_kernel<Schedule, Full, Output, Epilogue, Rows>;
            const int bytes =
                common::prepare_shared<linear_mma_shared_bytes<Schedule, Epilogue>, kernel, true>(dev);
            kernel<<<grid, Schedule::kThreads, static_cast<std::size_t>(bytes), stream>>>(
                p.x, p.codes, p.scales, p.alpha, output, epilogue, Rows{}, p.rows, p.k, offset,
                count);
            CUDA_CHECK(cudaGetLastError());
        };
        if ((count % Schedule::kBlockTokens) == 0) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    });
}

} // namespace

bool dispatch_nvfp4_a4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                              const SwiGluPacketDesc* pkt);

bool dispatch_nvfp4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                           const SwiGluPacketDesc* pkt) {
    if (dispatch_nvfp4_a4_swiglu(id, a, clamp_limit, pkt)) { return true; }

    const std::int32_t half_rows = a.m / 2;
    const Nvfp4A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n, a.alpha};
    const ContiguousBf16Output bf16_out{a.out, half_rows};

    auto go_gemv = [&]<class S>() {
        if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_nvfp4_a16_gemv_rt<S, true>(ops, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                              a.device_id, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S, int ActiveTokens>() {
        if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_nvfp4_a16_simt_rt<S, ActiveTokens, true>(
                ops, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.device_id, a.stream);
        });
        return true;
    };
    auto go_sliced = [&]<class S>() {
        if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_sliced_k_swiglu<S>(ops, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                      a.device_id, a.stream);
        });
        return true;
    };
    auto go_mma = [&]<class S>() {
        if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) {
            if (pkt->kind == SwiGluPacketKind::Nvfp4RowMajor && (S::kBlockRows / 2) % 16 == 0) {
                Nvfp4PacketOutput<Nvfp4ScaleLayout::RowMajor> out{
                    pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                    pkt->tokens, pkt->padded_tokens, pkt->input_scale};
                with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                    launch_a16_mma_swiglu<S>(ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                             a.device_id, a.stream);
                });
                return true;
            }
            return false;
        }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_a16_mma_swiglu<S>(ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                     a.device_id, a.stream);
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

    case kNvfp4A16Mma_32x32_K64:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<32, 32, 64, 16, 16, 2, 2>>();
    case kNvfp4A16Mma_32x32_K128_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>>();
    case kNvfp4A16Mma_32x64_K128:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>();
    case kNvfp4A16Mma_64x24_K128_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 24, 128, 16, 24, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>>();
    case kNvfp4A16Mma_64x32_K128_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 32, 128, 16, 32, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x64_K64:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 64, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x64_K128_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 64, 128, 16, 32, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x96_K64_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 96, 64, 16, 96, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_64x128_K64_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 128, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>>();
    case kNvfp4A16Mma_64x128_K64_RG8:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            64, 128, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>>();
    case kNvfp4A16Mma_128x128_K64_RegW:
        return go_mma.template operator()<Nvfp4A16MmaSchedule<
            128, 128, 64, 32, 64, 2, 2, Cache::cg, Cache::cg,
            Nvfp4MmaFragmentPipeline::PingPong, true, 8, false>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
