#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_gemv.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::nvfp4 {

bool dispatch_nvfp4_a4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                              const SwiGluPacketDesc* pkt);
sm12x::OccLadder probe_nvfp4_a4_swiglu_occ(std::uint32_t id);

namespace {

// Curated A16 SwiGLU schedules (5 of the 8-kernel NVFP4 SwiGLU pool):
//   2002: StagedRaw paired GEMV (T=1, half_n % 128 == 0, K % 512 == 0)
//   2005: Direct paired GEMV    (T=1, half_n % 64 == 0,  K % 256 == 0)
//   2014: Direct paired SIMT    (T=2..4, K % 512 == 0)
//   2029: Sliced-K paired MMA   (T=2..32, K % 256 == 0)
//   2034: RegW A16 paired MMA   (universal K % 64 == 0 + NVFP4_MUL large-T + Nvfp4RowMajor packet)
using SwigluGemvStaged =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using SwigluGemvDirect =
    Nvfp4A16GemvSchedule<4, 2, 8, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>;
using SwigluSimtDirect =
    Nvfp4A16SimtSchedule<4, 1, 2, 16, 4, 2, Nvfp4SimtActivationAccess::TokenPacked,
                         Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                         Nvfp4SimtBlockOrder::RowsContiguous, 2>;
using SwigluSlicedK = Nvfp4A16SlicedKMmaSchedule<4, 16, 2, Cache::ca, Cache::cg,
                                                 Nvfp4ActivationStage::PaddedZero, 2>;
using SwigluA16Mma =
    Nvfp4A16MmaSchedule<64, 64, 64, 16, 64, 2, 2, Cache::cg, Cache::cg,
                        Nvfp4MmaFragmentPipeline::PingPong, true, 8, true>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};
constexpr std::array<int, 5> kStagedKSteps{4096, 8192, 16384, 32768, 65536};

constexpr std::array<sm12x::Variant, 2> kSwigluGemvVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

constexpr std::array<sm12x::Variant, 4> kSwigluMultiTokVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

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

template <class S>
sm12x::OccLadder probe_swiglu_gemv_occ() {
    auto resolve = [](sm12x::Variant v, int k) {
        const void* fn = (v.epilogue == common::EpilogueMask::Bias)
                             ? reinterpret_cast<const void*>(
                                   nvfp4_a16_gemv_rt_kernel<
                                       S, ContiguousBf16Output,
                                       SwiGluPairEpilogue<SwiGluGeneralProduct>, true>)
                             : reinterpret_cast<const void*>(
                                   nvfp4_a16_gemv_rt_kernel<
                                       S, ContiguousBf16Output,
                                       SwiGluPairEpilogue<SwiGluPlainProduct>, true>);
        const int dyn_smem =
            (S::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) ? (S::kBlockRows * (k / 16)) : 0;
        return std::tuple<const void*, int, int>{fn, S::kThreads, dyn_smem};
    };
    if constexpr (S::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        return sm12x::probe_occ_ladder(kSwigluGemvVariants, kStagedKSteps, resolve);
    } else {
        return sm12x::probe_occ_ladder(kSwigluGemvVariants, kUnboundedK, resolve);
    }
}

template <class S, int ActiveTokens>
sm12x::OccLadder probe_swiglu_simt_occ() {
    return sm12x::probe_occ_ladder(kSwigluMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) {
        const void* fn =
            (v.epilogue == common::EpilogueMask::Bias)
                ? reinterpret_cast<const void*>(
                      nvfp4_a16_simt_rt_kernel<S, ActiveTokens, ContiguousBf16Output,
                                               SwiGluPairEpilogue<SwiGluGeneralProduct>, true>)
                : reinterpret_cast<const void*>(
                      nvfp4_a16_simt_rt_kernel<S, ActiveTokens, ContiguousBf16Output,
                                               SwiGluPairEpilogue<SwiGluPlainProduct>, true>);
        return std::tuple<const void*, int, int>{fn, S::kThreads, 0};
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_sliced_occ() {
    using Rows = SwiGluBranchRows<S::kBlockRows / 2>;
    return sm12x::probe_occ_ladder(kSwigluMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kDyn = (S::kSharedBytes > 48 * 1024) ? S::kSharedBytes : 0;
        const void* fn =
            (v.epilogue == common::EpilogueMask::Bias)
                ? reinterpret_cast<const void*>(
                      nvfp4_a16_sliced_k_mma_kernel<S, ContiguousBf16Output,
                                                    SwiGluPairEpilogue<SwiGluGeneralProduct>, Rows>)
                : reinterpret_cast<const void*>(
                      nvfp4_a16_sliced_k_mma_kernel<S, ContiguousBf16Output,
                                                    SwiGluPairEpilogue<SwiGluPlainProduct>, Rows>);
        return std::tuple<const void*, int, int>{fn, S::kThreads, kDyn};
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_mma_occ() {
    using Rows = SwiGluRowMajorMmaRows<S>;
    return sm12x::probe_occ_ladder(kSwigluMultiTokVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            nvfp4_a16_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                        S::kThreads, linear_mma_shared_bytes<S, Ep>};
            }
            using Ep = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        nvfp4_a16_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                    S::kThreads, linear_mma_shared_bytes<S, Ep>};
        };
        return v.full ? resolve.template operator()<true>() : resolve.template operator()<false>();
    });
}

} // namespace

bool dispatch_nvfp4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                           const SwiGluPacketDesc* pkt) {
    if (dispatch_nvfp4_a4_swiglu(id, a, clamp_limit, pkt)) { return true; }

    const std::int32_t half_rows = a.m / 2;
    const Nvfp4A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n, a.alpha};
    const ContiguousBf16Output bf16_out{a.out, half_rows};

    auto go_gemv = [&]<class S>() {
        if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_nvfp4_a16_gemv_rt<S, true>(
                ops, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.device_id, a.stream);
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
            if (pkt->kind == SwiGluPacketKind::Nvfp4RowMajor) {
                Nvfp4PacketOutput<Nvfp4ScaleLayout::RowMajor> out{
                    pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                    pkt->tokens, pkt->padded_tokens, pkt->input_scale};
                with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                    launch_a16_mma_swiglu<S>(
                        ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id,
                        a.stream);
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
    // StagedRaw T=1 GEMV (requires half_rows % 128 == 0, K % 512 == 0)
    case kNvfp4A16Gemv_W4_R2_V16_Staged:
    case kNvfp4A16Gemv_W8_R2_V16_Staged:
    case kNvfp4A16Gemv_W8_R4_V16_Staged:
    case kNvfp4A16Gemv_W8_R2_V16_Stream:
        return go_gemv.template operator()<SwigluGemvStaged>();

    // Direct T=1 GEMV (any half_rows % 64 == 0, K % 256 == 0)
    case kNvfp4A16Gemv_W4_R4_V16_Direct:
    case kNvfp4A16Gemv_W4_R2_V8_Direct:
        return go_gemv.template operator()<SwigluGemvDirect>();

    // Direct T=2..4 SIMT (any half_rows % 64 == 0, K % 512 == 0)
    case kNvfp4A16Simt_T2_W8_R2_Shared:
    case kNvfp4A16Simt_T2_W4_R2_Packed:
    case kNvfp4A16Simt_T2_R4_W2_Staged:
    case kNvfp4A16Simt_T4_W8_R2_Shared:
    case kNvfp4A16Simt_T4_W4_R2_Packed:
        return go_simt.template operator()<SwigluSimtDirect, 4>();

    // Sliced-K MMA (T=2..32, K % 256 == 0; falls back to A16 MMA if K % 256 != 0)
    case kNvfp4A16Sliced_T8_KW16:
    case kNvfp4A16Sliced_T8_KW8:
    case kNvfp4A16Sliced_T8_KW8_Vec:
    case kNvfp4A16Sliced_T16_KW16:
    case kNvfp4A16Sliced_T16_KW8:
    case kNvfp4A16Sliced_T16_KW4:
    case kNvfp4A16Sliced_T32_KW8:
    case kNvfp4A16Sliced_T32_KW4:
    case kNvfp4A16Sliced_T64_KW2:
        if ((a.k % 256) == 0) { return go_sliced.template operator()<SwigluSlicedK>(); }
        return go_mma.template operator()<SwigluA16Mma>();

    // Universal A16 RegW MMA (K % 64 == 0 + NVFP4_MUL large-T + Nvfp4RowMajor packet)
    case kNvfp4A16Mma_32x32_K64:
    case kNvfp4A16Mma_32x32_K128_RegW:
    case kNvfp4A16Mma_64x24_K128_RegW:
    case kNvfp4A16Mma_64x32_K128_RegW:
    case kNvfp4A16Mma_64x64_K64:
    case kNvfp4A16Mma_64x64_K128_RegW:
    case kNvfp4A16Mma_64x96_K64_RegW:
    case kNvfp4A16Mma_64x128_K64_RegW:
    case kNvfp4A16Mma_128x128_K64_RegW:
        return go_mma.template operator()<SwigluA16Mma>();

    default: return false;
    }
}

sm12x::OccLadder probe_nvfp4_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kNvfp4A16Gemv_W8_R2_V16_Staged: return probe_swiglu_gemv_occ<SwigluGemvStaged>();
    case kNvfp4A16Gemv_W4_R2_V8_Direct:  return probe_swiglu_gemv_occ<SwigluGemvDirect>();
    case kNvfp4A16Simt_T4_W4_R2_Packed:  return probe_swiglu_simt_occ<SwigluSimtDirect, 4>();
    case kNvfp4A16Sliced_T16_KW4:        return probe_swiglu_sliced_occ<SwigluSlicedK>();
    case kNvfp4A16Mma_64x64_K64:         return probe_swiglu_mma_occ<SwigluA16Mma>();
    case kNvfp4A4Mma_T64_R128_K128:
    case kNvfp4A4Tma_T128_R128_K256:
    case kNvfp4A4Tma_T256_R128_K256:     return probe_nvfp4_a4_swiglu_occ(id);
    default:
        throw std::logic_error("nvfp4 swiglu occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
