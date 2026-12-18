#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_module_internal.h"
#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::fp8_row {

namespace {

// Curated 8-kernel FP8_ROW SwiGLU pool:
//  - A16: 4004 (GEMV T=1), 4012 (SIMT T=2..4), 4024 (Sliced-K T=5..32), 4031 (A16 MMA fallback)
//  - A8 TMA (all with runtime sm_count Paired TailWave Split-K):
//    4050 (T64xR64, occ=2), 4053 (T64xR128 + Packet), 4056 (T128xR128 + Packet),
//    4059 (T256xR128 + Packet)
using SwigluGemvW2R2V8   = Fp8A16GemvSchedule<2, 2, 8, 4, Fp8CodeCache::Default, 2, 4>;
using SwigluSimtT4W4     = Fp8A16SimtSchedule<4, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                                              Fp8CodeCache::Default, 1,
                                              Fp8SimtBlockOrder::RowsContiguous, 1>;
using SwigluSlicedT16KW2 = Fp8A16SlicedKMmaSchedule<2, 16, 2, Cache::ca, Cache::cg,
                                                    Fp8ActivationStage::PaddedZero, 2>;
using SwigluMma32x32K64  = Fp8A16MmaSchedule<32, 32, 64, 16, 16, 2, 2>;

using Tma64x64S3Base   = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>;
using Tma64x128S3Base  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Tma128x128S3Base = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>;
using Tma256x128S2Base = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;

// WaveCtas=1 is only a compile-time Split-K enable flag; runtime a.sm_count overrides wave_ctas.
using SwigluTma64x64S3   = Fp8A8TmaSplitKSchedule<Tma64x64S3Base, 1, 4, 2>;
using SwigluTma64x128S3  = Fp8A8TmaSplitKSchedule<Tma64x128S3Base, 1, 4, 4>;
using SwigluTma128x128S3 = Fp8A8TmaSplitKSchedule<Tma128x128S3Base, 1, 4, 4>;
using SwigluTma256x128S2 = Fp8A8TmaSplitKSchedule<Tma256x128S2Base, 1, 4, 4>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 2> kSwigluGemvVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

constexpr std::array<sm12x::Variant, 4> kSwigluA16Variants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

constexpr std::array<sm12x::Variant, 8> kSwigluTmaVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::TailWave, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::TailWave, common::EpilogueMask::Bias, false, false},
}};

template <class S>
sm12x::OccLadder probe_swiglu_tma_occ() {
    using Rows = SwiGluTokenMajorMmaRows<S>;
    return sm12x::probe_occ_ladder(kSwigluTmaVariants, kUnboundedK, [](sm12x::Variant v, int) {
        auto resolve = [&]<bool Full, bool Split>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep = SwiGluTokenMajorMmaEpilogue<SwiGluGeneralProduct>;
                return {reinterpret_cast<const void*>(
                            fp8_a8_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Split, Rows>),
                        S::kThreads, fp8_tma_scratch_bytes<S, Ep> + S::kBarrierBytes};
            }
            using Ep = SwiGluTokenMajorMmaEpilogue<SwiGluPlainProduct>;
            return {reinterpret_cast<const void*>(
                        fp8_a8_tma_mma_kernel<S, Full, ContiguousBf16Output, Ep, Split, Rows>),
                    S::kThreads, fp8_tma_scratch_bytes<S, Ep> + S::kBarrierBytes};
        };
        const bool split = (v.split == common::SplitKMode::TailWave);
        if (v.full) {
            return split ? resolve.template operator()<true, true>()
                         : resolve.template operator()<true, false>();
        }
        return split ? resolve.template operator()<false, true>()
                     : resolve.template operator()<false, false>();
    });
}

template <class S, bool SupportPacket>
bool run_swiglu_a8_tma(const Fp8RowLaunchArgs& a, std::int32_t half_rows, float clamp_limit,
                       const SwiGluPacketDesc* pkt) {
    const bool want_pkt = (pkt != nullptr && pkt->kind != SwiGluPacketKind::None);
    if constexpr (!SupportPacket) {
        if (want_pkt) { return false; }
    } else if (want_pkt) {
        switch (pkt->kind) {
        case SwiGluPacketKind::Nvfp4RowMajor:
            if ((half_rows % 16) != 0) { return false; }
            break;
        case SwiGluPacketKind::Nvfp4Tiled128:
        case SwiGluPacketKind::Nvfp4Tiled256:
            if ((half_rows % 256) != 0) { return false; }
            break;
        case SwiGluPacketKind::Mxfp8:
            if ((half_rows % 32) != 0) { return false; }
            break;
        default: return false;
        }
    }

    const bool join_pdl = !a.a8_prequantized;
    if (join_pdl) {
        launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
    }
    const Fp8A8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
    const int raster_order = static_cast<int>(a.raster.order);
    const int group_size   = std::max<int>(1, a.raster.group_size);

    auto launch_with_out = [&](auto out) {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a8_tma_mma<S>(ops8, out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod},
                                     a.device_id, a.stream, a.a8_ws.partials, a.sm_count,
                                     SwiGluTokenMajorMmaRows<S>{}, raster_order, group_size,
                                     join_pdl);
        });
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

} // namespace

bool dispatch_fp8_row_swiglu(std::uint32_t id, const Fp8RowLaunchArgs& a, float clamp_limit,
                             const SwiGluPacketDesc* pkt) {
    const bool want_pkt          = (pkt != nullptr && pkt->kind != SwiGluPacketKind::None);
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Fp8A16Operands ops16{a.x, a.codes, a.scales, a.m, a.k, a.n};

    auto go_gemv = [&]() {
        if (want_pkt) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_gemv<SwigluGemvW2R2V8>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream,
                SwiGluBranchRows<SwigluGemvW2R2V8::kRowsPerWarp / 2>{});
        });
        return true;
    };
    auto go_simt = [&]() {
        if (want_pkt) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_simt<SwigluSimtT4W4>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream,
                SwiGluBranchRows<SwigluSimtT4W4::kRowsPerWarp / 2>{});
        });
        return true;
    };
    auto go_sliced = [&]() {
        if (want_pkt) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_sliced_k_mma<SwigluSlicedT16KW2>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                SwiGluBranchRows<SwigluSlicedT16KW2::kBlockRows / 2>{});
        });
        return true;
    };
    auto go_a16_mma = [&]() {
        if (want_pkt) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_mma<SwigluMma32x32K64>(
                ops16, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id,
                a.stream, SwiGluRowMajorMmaRows<SwigluMma32x32K64>{});
        });
        return true;
    };

    switch (id) {
    // Curated 8 SwiGLU kernels + compatibility mapping for legacy linear-pool SwiGLU routing
    case kFp8RowA16Gemv_W2_R2_V8:
    case kFp8RowA16Gemv_W4_R2_V8:
        return go_gemv();

    case kFp8RowA16Simt_T2_W4:
    case kFp8RowA16Simt_T4_W4:
        return go_simt();

    case kFp8RowA16Sliced_T8_KW4:
    case kFp8RowA16Sliced_T8_KW8:
    case kFp8RowA16Sliced_T8_KW16:
    case kFp8RowA16Sliced_T16_KW2:
    case kFp8RowA16Sliced_T16_KW4:
    case kFp8RowA16Sliced_T16_KW8:
    case kFp8RowA16Sliced_T32_KW4:
    case kFp8RowA16Sliced_T32_KW8:
    case kFp8RowA16Sliced_T64_KW2:
        return go_sliced();

    case kFp8RowA16Mma_32x32_K64:
    case kFp8RowA16Mma_32x64_K128:
    case kFp8RowA16Mma_64x32_K128:
    case kFp8RowA16Mma_64x64_K64:
    case kFp8RowA16Mma_64x64_K128:
    case kFp8RowA16Mma_64x96_K64:
    case kFp8RowA16Mma_64x96_K128:
    case kFp8RowA16Mma_64x128_K64:
    case kFp8RowA16Mma_128x64_K64:
        return go_a16_mma();

    case kFp8RowA8Tma_T256_R96_K128:
        if ((a.m % 128) == 0) {
            return run_swiglu_a8_tma<SwigluTma256x128S2, true>(a, half_rows, clamp_limit, pkt);
        }
        if ((a.m % 64) == 0) {
            return run_swiglu_a8_tma<SwigluTma64x64S3, false>(a, half_rows, clamp_limit, pkt);
        }
        return (a.x != nullptr && !want_pkt) ? go_a16_mma() : false;

    case kFp8RowA8Tma_T256_R32_K128:
    case kFp8RowA8Tma_T128_R32_K128:
    case kFp8RowA8Tma_T32_R32_K128:
        if ((a.m % 64) == 0) {
            return run_swiglu_a8_tma<SwigluTma64x64S3, false>(a, half_rows, clamp_limit, pkt);
        }
        return (a.x != nullptr && !want_pkt) ? go_a16_mma() : false;

    case kFp8RowA8Mma_T32_R64_K64:
    case kFp8RowA8Tma_T256_R64_K128:
    case kFp8RowA8Tma_T128_R64_K128:
    case kFp8RowA8Tma_T64_R64_K128:
    case kFp8RowA8Tma_T32_R64_K128:
        return run_swiglu_a8_tma<SwigluTma64x64S3, false>(a, half_rows, clamp_limit, pkt);

    case kFp8RowA8Mma_T64_R128_K128:
    case kFp8RowA8Tma_T64_R128_K128_S2:
    case kFp8RowA8Tma_T64_R128_K128_S3:
        return run_swiglu_a8_tma<SwigluTma64x128S3, true>(a, half_rows, clamp_limit, pkt);

    case kFp8RowA8Tma_T128_R128_K128:
        return run_swiglu_a8_tma<SwigluTma128x128S3, true>(a, half_rows, clamp_limit, pkt);

    case kFp8RowA8Tma_T128_R256_K128:
        if (a.n >= 192) {
            return run_swiglu_a8_tma<SwigluTma256x128S2, true>(a, half_rows, clamp_limit, pkt);
        }
        return run_swiglu_a8_tma<SwigluTma128x128S3, true>(a, half_rows, clamp_limit, pkt);

    case kFp8RowA8Tma_T192_R128_K128:
    case kFp8RowA8Tma_T256_R128_K128:
        return run_swiglu_a8_tma<SwigluTma256x128S2, true>(a, half_rows, clamp_limit, pkt);

    default: return false;
    }
}

sm12x::OccLadder probe_fp8_row_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kFp8RowA16Gemv_W2_R2_V8:
        return sm12x::probe_occ_ladder(kSwigluGemvVariants, kUnboundedK, [](sm12x::Variant v, int) {
            using Rows = SwiGluBranchRows<SwigluGemvW2R2V8::kRowsPerWarp / 2>;
            const void* fn =
                v.epilogue == common::EpilogueMask::Bias
                    ? reinterpret_cast<const void*>(
                          fp8_a16_gemv_kernel<SwigluGemvW2R2V8, ContiguousBf16Output,
                                              SwiGluPairEpilogue<SwiGluGeneralProduct>, Rows>)
                    : reinterpret_cast<const void*>(
                          fp8_a16_gemv_kernel<SwigluGemvW2R2V8, ContiguousBf16Output,
                                              SwiGluPairEpilogue<SwiGluPlainProduct>, Rows>);
            return std::tuple<const void*, int, int>{fn, SwigluGemvW2R2V8::kThreads, 0};
        });
    case kFp8RowA16Simt_T4_W4:
        return sm12x::probe_occ_ladder(kSwigluA16Variants, kUnboundedK, [](sm12x::Variant v, int) {
            using Rows = SwiGluBranchRows<SwigluSimtT4W4::kRowsPerWarp / 2>;
            const void* fn =
                v.epilogue == common::EpilogueMask::Bias
                    ? reinterpret_cast<const void*>(
                          fp8_a16_simt_kernel<SwigluSimtT4W4, ContiguousBf16Output,
                                              SwiGluPairEpilogue<SwiGluGeneralProduct>, Rows>)
                    : reinterpret_cast<const void*>(
                          fp8_a16_simt_kernel<SwigluSimtT4W4, ContiguousBf16Output,
                                              SwiGluPairEpilogue<SwiGluPlainProduct>, Rows>);
            return std::tuple<const void*, int, int>{fn, SwigluSimtT4W4::kThreads, 0};
        });
    case kFp8RowA16Sliced_T16_KW2:
        return sm12x::probe_occ_ladder(kSwigluA16Variants, kUnboundedK, [](sm12x::Variant v, int) {
            using Rows     = SwiGluBranchRows<SwigluSlicedT16KW2::kBlockRows / 2>;
            constexpr int kDyn =
                (SwigluSlicedT16KW2::kSharedBytes > 48 * 1024) ? SwigluSlicedT16KW2::kSharedBytes : 0;
            const void* fn =
                v.epilogue == common::EpilogueMask::Bias
                    ? reinterpret_cast<const void*>(
                          fp8_a16_sliced_k_mma_kernel<SwigluSlicedT16KW2, ContiguousBf16Output,
                                                      SwiGluPairEpilogue<SwiGluGeneralProduct>,
                                                      Rows>)
                    : reinterpret_cast<const void*>(
                          fp8_a16_sliced_k_mma_kernel<SwigluSlicedT16KW2, ContiguousBf16Output,
                                                      SwiGluPairEpilogue<SwiGluPlainProduct>, Rows>);
            return std::tuple<const void*, int, int>{fn, SwigluSlicedT16KW2::kThreads, kDyn};
        });
    case kFp8RowA16Mma_32x32_K64:
        return sm12x::probe_occ_ladder(kSwigluA16Variants, kUnboundedK, [](sm12x::Variant v, int) {
            using Rows = SwiGluRowMajorMmaRows<SwigluMma32x32K64>;
            auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
                if (v.epilogue == common::EpilogueMask::Bias) {
                    using Ep = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                    return {reinterpret_cast<const void*>(
                                fp8_a16_mma_kernel<SwigluMma32x32K64, Full, ContiguousBf16Output,
                                                   Ep, Rows, false>),
                            SwigluMma32x32K64::kThreads,
                            linear_mma_shared_bytes<SwigluMma32x32K64, Ep>};
                }
                using Ep = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
                return {reinterpret_cast<const void*>(
                            fp8_a16_mma_kernel<SwigluMma32x32K64, Full, ContiguousBf16Output, Ep,
                                               Rows, false>),
                        SwigluMma32x32K64::kThreads,
                        linear_mma_shared_bytes<SwigluMma32x32K64, Ep>};
            };
            return v.full ? resolve.template operator()<true>()
                          : resolve.template operator()<false>();
        });
    case kFp8RowA8Tma_T64_R64_K128:
        return probe_swiglu_tma_occ<SwigluTma64x64S3>();
    case kFp8RowA8Tma_T64_R128_K128_S3:
        return probe_swiglu_tma_occ<SwigluTma64x128S3>();
    case kFp8RowA8Tma_T128_R128_K128:
        return probe_swiglu_tma_occ<SwigluTma128x128S3>();
    case kFp8RowA8Tma_T256_R128_K128:
        return probe_swiglu_tma_occ<SwigluTma256x128S2>();
    default:
        throw std::logic_error("fp8_row swiglu occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
