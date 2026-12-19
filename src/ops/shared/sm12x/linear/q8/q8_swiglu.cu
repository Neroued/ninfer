#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/q8/q8_a16_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q8/q8_module_internal.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::q8 {
namespace {

using SwigluSlicedT8 =
    Q8A16SlicedKMmaSchedule<8, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero>;
using SwigluSlicedT16 =
    Q8A16SlicedKMmaSchedule<16, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero>;
using SwigluSlicedT16Kw8 =
    Q8A16SlicedKMmaSchedule<16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero>;
using SwigluSlicedT24 =
    Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero>;
using SwigluSlicedT32 =
    Q8A16SlicedKMmaSchedule<32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::PaddedZero>;
using SwigluMmaFallback =
    Q8A16MmaSchedule<32, 32, 64, 16, 16, 2, 2, Q8MmaFragmentPipeline::PingPong, Cache::cg,
                     Cache::cg, Cache::ca, true>;
using SwigluTma64x64K128 =
    Q8A16TmaMmaSchedule<64, 64, 32, 32, 1, 8, 0, 128, true, true, true>;
using SwigluTmaPref64x128 = Q8A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0>;
using SwigluTmaPref32x64 = Q8A16TmaPrefetchSchedule<32, 64, 32, 16, 4, 0>;
using SwigluTma64x64 =
    Q8A16TmaMmaSchedule<64, 64, 64, 16, 3, 8, 0, 64, false, true, true, false>;
using SwigluTma64x96 =
    Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 0, 64, false, true, true, false>;
using SwigluTma64x128 =
    Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 0, 64, true, true, true, false>;

template <int Bytes>
inline constexpr int kDynamicSmemForStaticOrDyn = (Bytes > 48 * 1024) ? Bytes : 0;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kSwigluVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

template <class Schedule, class Output, class Epilogue>
void launch_q8_sliced_k_swiglu(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                               int dev, cudaStream_t stream) {
    constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<Schedule::kSharedBytes>;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.rows % 16) == 0 && operands.k == operands.padded_k &&
                          (operands.k % Schedule::kBlockK) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q8_a16_sliced_k_mma_kernel<Schedule, true, Output, Epilogue, SwiGluSlicedK8Rows>,
                Schedule::kThreads, kDynSmem);
        } else {
            (void)sm12x::maybe_capture_occ(
                q8_a16_sliced_k_mma_kernel<Schedule, false, Output, Epilogue, SwiGluSlicedK8Rows>,
                Schedule::kThreads, kDynSmem);
        }
        return;
    }
    validate_q8_operands(operands);
    if (operands.k % 8 != 0) {
        throw std::invalid_argument("Q8 sliced-K SwiGLU requires K aligned to 8");
    }
    const SwiGluSlicedK8Rows row_policy{operands.rows / 2};
    common::for_each_token_slice(
        operands.tokens, Schedule::kTokenCapacity, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows / 2, 8),
                            common::div_up(count, Schedule::kTokenCapacity));
            const auto launch = [&]<bool Full>() {
                constexpr auto kernel =
                    q8_a16_sliced_k_mma_kernel<Schedule, Full, Output, Epilogue,
                                               SwiGluSlicedK8Rows>;
                const int shared = common::prepare_shared<Schedule::kSharedBytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, shared, stream>>>(operands, output, epilogue,
                                                                     row_policy, offset);
                CUDA_CHECK(cudaGetLastError());
            };
            if ((operands.rows % 16) == 0 && operands.k == operands.padded_k &&
                (operands.k % Schedule::kBlockK) == 0) {
                launch.template operator()<true>();
            } else {
                launch.template operator()<false>();
            }
        });
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_mma_swiglu(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                          int dev, cudaStream_t stream) {
    using RowPolicy        = SwiGluRowMajorMmaRows<Schedule>;
    constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<Schedule, Epilogue>>;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        (void)sm12x::maybe_capture_occ(
            q8_a16_mma_kernel<Schedule, false, true, Output, Epilogue, RowPolicy>,
            Schedule::kThreads, kDynSmem);
        return;
    }
    validate_q8_operands(operands);
    if (operands.k % 8 != 0 || operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument(
            "Q8 MMA SwiGLU requires K % 8 == 0 and padded_k % BlockK == 0");
    }
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(operands.rows / 2, RowPolicy::kOutputRowsPerCta),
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
            if (!Schedule::kPredicated && (operands.rows % Schedule::kBlockRows) == 0 &&
                (count % Schedule::kBlockTokens) == 0 && operands.k == operands.padded_k &&
                (operands.padded_k % 256) == 0) {
                launch.template operator()<true, true>();
            } else if (operands.k == operands.padded_k) {
                launch.template operator()<false, true>();
            } else {
                launch.template operator()<false, false>();
            }
        });
}

[[nodiscard]] bool swiglu_packet_rows_aligned(std::int32_t half_rows,
                                              SwiGluPacketKind kind) noexcept {
    switch (kind) {
    case SwiGluPacketKind::Nvfp4RowMajor: return (half_rows % 16) == 0;
    case SwiGluPacketKind::Nvfp4Tiled128:
    case SwiGluPacketKind::Nvfp4Tiled256: return (half_rows % 256) == 0;
    case SwiGluPacketKind::Mxfp8: return (half_rows % 32) == 0;
    default: return false;
    }
}

template <class S, bool IsPrefetch, bool SupportPacket>
bool run_swiglu_tma(const Q8LaunchArgs& a, std::int32_t half_rows, float clamp_limit,
                    const SwiGluPacketDesc* pkt) {
    const bool want_pkt = (pkt != nullptr && pkt->kind != SwiGluPacketKind::None);
    if constexpr (!SupportPacket) {
        if (want_pkt) { return false; }
    } else if (want_pkt) {
        if (!swiglu_packet_rows_aligned(half_rows, pkt->kind)) { return false; }
    }
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    const int raster_order = static_cast<int>(a.raster.order);
    const int group_size   = std::max<int>(1, a.raster.group_size);

    auto launch_with_out = [&](auto out) {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            using Ep = SwiGluRowMajorMmaEpilogue<decltype(prod)>;
            if constexpr (IsPrefetch) {
                launch_q8_a16_tma_prefetch<S, SwiGluRowMajorMmaRows<S>>(
                    ops, out, Ep{prod}, a.device_id, a.stream, raster_order, group_size, nullptr,
                    nullptr);
            } else {
                launch_q8_a16_tma_mma<S, SwiGluRowMajorMmaRows<S>>(
                    ops, out, Ep{prod}, a.device_id, a.stream, 0, raster_order, group_size);
            }
        });
        maybe_zero_nvfp4_swiglu_pad_scales(out, a.stream);
    };

    if constexpr (SupportPacket) {
        if (want_pkt) {
            switch (pkt->kind) {
            case SwiGluPacketKind::Nvfp4RowMajor:
                launch_with_out(Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::RowMajor>{
                    pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens,
                    pkt->padded_tokens, pkt->input_scale});
                return true;
            case SwiGluPacketKind::Nvfp4Tiled128:
                launch_with_out(Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::Tiled128>{
                    pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens,
                    pkt->padded_tokens, pkt->input_scale});
                return true;
            case SwiGluPacketKind::Nvfp4Tiled256:
                launch_with_out(Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::Tiled256>{
                    pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens,
                    pkt->padded_tokens, pkt->input_scale});
                return true;
            case SwiGluPacketKind::Mxfp8:
                launch_with_out(Mxfp8PacketOutput{pkt->codes, pkt->scales, pkt->opt_bf16,
                                                  pkt->half_rows, pkt->tokens});
                return true;
            default: return false;
            }
        }
    }

    launch_with_out(ContiguousBf16Output{a.out, half_rows});
    return true;
}

template <class S>
sm12x::OccLadder probe_swiglu_sliced_occ() {
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        constexpr int kDynSmem = kDynamicSmemForStaticOrDyn<S::kSharedBytes>;
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluSlicedKFragmentEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            q8_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output, Ep,
                                                       SwiGluSlicedK8Rows>),
                        S::kThreads, kDynSmem};
            }
            using Ep = SwiGluSlicedKFragmentEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        q8_a16_sliced_k_mma_kernel<S, Full, ContiguousBf16Output, Ep,
                                                   SwiGluSlicedK8Rows>),
                    S::kThreads, kDynSmem};
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

template <class S>
sm12x::OccLadder probe_swiglu_mma_occ() {
    using Rows = SwiGluRowMajorMmaRows<S>;
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        if (v.epilogue == common::EpilogueMask::Bias) {
            using Ep = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
            return std::tuple<const void*, int, int>{
                reinterpret_cast<const void*>(
                    q8_a16_mma_kernel<S, false, true, ContiguousBf16Output, Ep, Rows>),
                S::kThreads, kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<S, Ep>>};
        }
        using Ep = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
        return std::tuple<const void*, int, int>{
            reinterpret_cast<const void*>(
                q8_a16_mma_kernel<S, false, true, ContiguousBf16Output, Ep, Rows>),
            S::kThreads, kDynamicSmemForStaticOrDyn<linear_mma_shared_bytes<S, Ep>>};
    });
}

template <class S, bool IsPrefetch>
sm12x::OccLadder probe_swiglu_tma_occ() {
    using Rows = SwiGluRowMajorMmaRows<S>;
    return sm12x::probe_occ_ladder(kSwigluVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto res = [&]<bool Full>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                if constexpr (IsPrefetch) {
                    return {reinterpret_cast<const void*>(
                                q8_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep,
                                                           common::SplitKMode::None, Rows>),
                            S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
                } else {
                    return {reinterpret_cast<const void*>(
                                q8_a16_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                            S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
                }
            }
            using Ep = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
            if constexpr (IsPrefetch) {
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_prefetch_kernel<S, Full, ContiguousBf16Output, Ep,
                                                       common::SplitKMode::None, Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            } else {
                return {reinterpret_cast<const void*>(
                            q8_a16_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Rows>),
                        S::kThreads, q8_mma_shared_bytes<S, Ep, ContiguousBf16Output>};
            }
        };
        return v.full ? res.template operator()<true>() : res.template operator()<false>();
    });
}

} // namespace

bool dispatch_q8_swiglu(std::uint32_t id, const Q8LaunchArgs& a, float clamp_limit,
                        const SwiGluPacketDesc* pkt) {
    const std::int32_t half_rows = a.rows / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Q8LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};

    auto go_sk_t8 = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_sliced_k_swiglu<SwigluSlicedT8>(
                ops, bf16_out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream);
        });
        return true;
    };
    auto go_sk_t16 = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_sliced_k_swiglu<SwigluSlicedT16>(
                ops, bf16_out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream);
        });
        return true;
    };
    auto go_sk_t16_kw8 = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_sliced_k_swiglu<SwigluSlicedT16Kw8>(
                ops, bf16_out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream);
        });
        return true;
    };
    auto go_sk_t24 = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_sliced_k_swiglu<SwigluSlicedT24>(
                ops, bf16_out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream);
        });
        return true;
    };
    auto go_sk_t32 = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_sliced_k_swiglu<SwigluSlicedT32>(
                ops, bf16_out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream);
        });
        return true;
    };
    auto go_mma_fallback = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q8_mma_swiglu<SwigluMmaFallback>(
                ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream);
        });
        return true;
    };

    switch (id) {
    case kQ8Sliced_T8_KW8: return go_sk_t8();
    case kQ8Sliced_T16_KW4: return go_sk_t16();
    case kQ8Sliced_T16_KW8: return go_sk_t16_kw8();
    case kQ8Sliced_T24_KW4: return go_sk_t24();
    case kQ8Sliced_T32_KW4: return go_sk_t32();
    case kQ8Mma_Fallback_Pred: return go_mma_fallback();
    case kQ8TmaPref_32x64_K64: return run_swiglu_tma<SwigluTmaPref32x64, true, false>(a, half_rows, clamp_limit, pkt);
    case kQ8TmaPref_64x128_K64: return run_swiglu_tma<SwigluTmaPref64x128, true, false>(a, half_rows, clamp_limit, pkt);
    case kQ8Tma_64x64_K64: return run_swiglu_tma<SwigluTma64x64, false, true>(a, half_rows, clamp_limit, pkt);
    case kQ8Tma_64x64_K128: return run_swiglu_tma<SwigluTma64x64K128, false, false>(a, half_rows, clamp_limit, pkt);
    case kQ8Tma_64x96_K64: return run_swiglu_tma<SwigluTma64x96, false, false>(a, half_rows, clamp_limit, pkt);
    case kQ8Tma_64x128_K64: return run_swiglu_tma<SwigluTma64x128, false, true>(a, half_rows, clamp_limit, pkt);
    default: return false;
    }
}

sm12x::OccLadder probe_q8_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kQ8Sliced_T8_KW8: return probe_swiglu_sliced_occ<SwigluSlicedT8>();
    case kQ8Sliced_T16_KW4: return probe_swiglu_sliced_occ<SwigluSlicedT16>();
    case kQ8Sliced_T16_KW8: return probe_swiglu_sliced_occ<SwigluSlicedT16Kw8>();
    case kQ8Sliced_T24_KW4: return probe_swiglu_sliced_occ<SwigluSlicedT24>();
    case kQ8Sliced_T32_KW4: return probe_swiglu_sliced_occ<SwigluSlicedT32>();
    case kQ8Mma_Fallback_Pred: return probe_swiglu_mma_occ<SwigluMmaFallback>();
    case kQ8TmaPref_32x64_K64: return probe_swiglu_tma_occ<SwigluTmaPref32x64, true>();
    case kQ8TmaPref_64x128_K64: return probe_swiglu_tma_occ<SwigluTmaPref64x128, true>();
    case kQ8Tma_64x64_K64: return probe_swiglu_tma_occ<SwigluTma64x64, false>();
    case kQ8Tma_64x64_K128: return probe_swiglu_tma_occ<SwigluTma64x64K128, false>();
    case kQ8Tma_64x96_K64: return probe_swiglu_tma_occ<SwigluTma64x96, false>();
    case kQ8Tma_64x128_K64: return probe_swiglu_tma_occ<SwigluTma64x128, false>();
    default:
        throw std::logic_error("probe_q8_swiglu_occ: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::q8
