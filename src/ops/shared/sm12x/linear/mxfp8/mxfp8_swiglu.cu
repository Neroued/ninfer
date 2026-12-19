#include "shared/sm12x/linear/fp8_common/native_raster.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/linear/fp8_common/paired_mma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_module_internal.h"
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::mxfp8 {

using namespace ninfer::ops::sm12x::fp8_native;

bool dispatch_mxfp8_tma_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt);

namespace {

template <class S>
struct PairWarps : S {
    static constexpr bool kPairAcrossWarps = true;
};

// Non-TMA MXFP8 SwiGLU pool:
//   - 5001 (Simt_T1_W8):       BF16 only, T=1 decode
//   - 5013 (Sliced_8x4_KW8):   BF16 only, small T=2..8 (Stages=1 for 4 blk/SM)
//   - 5019 (Sliced_16x16_KW4): BF16 only, small/mid T=8..64 & A16Only fallback
//   - 5035 / 5036 (A16 MMA):   paired BF16 output, large T
//   - 5042 (A8Mma_64x64):      BF16 + Mxfp8Packet + Nvfp4RowMajor (cp.async, zero TMA OOB at T<=64)
using SwigluSimtT1W8Base = NativeFp8A16SimtSchedule<1, 8, 1, 16, 4, 1, true>;
using SwigluSimtT1W8     = PairWarps<SwigluSimtT1W8Base>;
using SwigluSliced16x8 = NativeFp8A16SlicedKSchedule<16, 8, 4, 128, 2>;
using SwigluSliced32x8 = NativeFp8A16SlicedKSchedule<32, 8, 4, 128, 2>;
using SwigluSliced32x32 = NativeFp8A16SlicedKSchedule<32, 32, 4, 128, 1>;
using SwigluSliced8x4    = NativeFp8A16SlicedKSchedule<8, 4, 8, 128, 1>;
using SwigluSliced16x16  = NativeFp8A16SlicedKSchedule<16, 16, 4, 128, 2>;
using SwigluA16Mma64x32  = NativeFp8MmaSchedule<64, 32, 128, 32, 16, 2, 2, 2>;
using SwigluA16Mma64x64  = NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>;
using SwigluA16Mma64x128 = NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>;
using SwigluA8Mma64x64   = NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 2> kSwigluSimtVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

constexpr std::array<sm12x::Variant, 4> kSwigluA16Variants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

bool run_swiglu_a8_mma_64x64(const Mxfp8LaunchArgs& a, std::int32_t half_rows, float clamp_limit,
                             const SwiGluPacketDesc* pkt) {
    if ((a.m % SwigluA8Mma64x64::kBlockRows) != 0 || (a.k % SwigluA8Mma64x64::kBlockK) != 0) {
        return false;
    }
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;
    const bool want_pkt          = (pkind != SwiGluPacketKind::None);
    if (want_pkt) {
        if (pkind == SwiGluPacketKind::Mxfp8) {
            if ((half_rows % 32) != 0) { return false; }
        } else if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            if ((half_rows % 16) != 0) { return false; }
        } else {
            return false;
        }
    }

    const bool join_pdl = !a.a8_prequantized;
    if (join_pdl) {
        launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
    }
    const Mxfp8A8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
    if (!want_pkt) {
        const ContiguousBf16Output bf16_out{a.out, half_rows};
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_mxfp8_a8_mma<SwigluA8Mma64x64>(
                ops8, bf16_out, PairedMmaProduct<decltype(prod)>{prod}, a.device_id, a.stream,
                PairedMmaRows{}, join_pdl);
        });
        return true;
    }
    if (pkind == SwiGluPacketKind::Mxfp8) {
        Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows, pkt->tokens};
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_mxfp8_a8_mma<SwigluA8Mma64x64>(
                ops8, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                SwiGluRowMajorMmaRows<SwigluA8Mma64x64>{}, join_pdl);
        });
        return true;
    }
    if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
        Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::RowMajor> out{
            pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
            pkt->tokens, pkt->padded_tokens, pkt->input_scale};
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_mxfp8_a8_mma<SwigluA8Mma64x64>(
                ops8, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                SwiGluRowMajorMmaRows<SwigluA8Mma64x64>{}, join_pdl);
        });
        return true;
    }
    return false;
}

template <class S>
sm12x::OccLadder probe_paired_sliced() {
    return sm12x::probe_occ_ladder(kSwigluA16Variants, kUnboundedK, [](sm12x::Variant v, int) {
        using Rows = SwiGluBranchRows<S::kBlockRows / 2>;
        constexpr int bytes =
            NativeFp8SlicedKStorage<S, __nv_bfloat16, std::uint8_t>::kBytes;
        constexpr int dyn_bytes = (bytes > 48 * 1024) ? bytes : 0;
        const void* fn =
            v.epilogue == common::EpilogueMask::Bias
                ? reinterpret_cast<const void*>(
                      native_fp8_a16_sliced_k_kernel<S, __nv_bfloat16,
                                                     std::uint8_t, ContiguousBf16Output,
                                                     SwiGluPairEpilogue<SwiGluGeneralProduct>,
                                                     Rows>)
                : reinterpret_cast<const void*>(
                      native_fp8_a16_sliced_k_kernel<S, __nv_bfloat16,
                                                     std::uint8_t, ContiguousBf16Output,
                                                     SwiGluPairEpilogue<SwiGluPlainProduct>,
                                                     Rows>);
        return std::tuple<const void*, int, int>{fn, S::kThreads, dyn_bytes};
    });
}

template <class S>
sm12x::OccLadder probe_paired_a16_mma() {
    return sm12x::probe_occ_ladder(kSwigluA16Variants, kUnboundedK, [](sm12x::Variant v, int) {
        auto select = [&]<bool Full, class Product>() -> std::tuple<const void*, int, int> {
            using Ep = PairedMmaProduct<Product>;
            constexpr int bytes = NativeFp8A16Storage<S, Mxfp8A16Operands<>, Ep>::kBytes;
            constexpr auto fn = native_fp8_a16_mma_kernel<S, Full, Mxfp8A16Operands<>,
                                                           ContiguousBf16Output, Ep, PairedMmaRows>;
            return {reinterpret_cast<const void*>(fn), S::kThreads, bytes > 48 * 1024 ? bytes : 0};
        };
        if (v.epilogue == common::EpilogueMask::Bias)
            return v.full ? select.template operator()<true, SwiGluGeneralProduct>()
                          : select.template operator()<false, SwiGluGeneralProduct>();
        return v.full ? select.template operator()<true, SwiGluPlainProduct>()
                      : select.template operator()<false, SwiGluPlainProduct>();
    });
}

} // namespace

bool dispatch_mxfp8_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                           const SwiGluPacketDesc* pkt) {
    const std::int32_t half_rows = a.m / 2;
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;
    const bool want_pkt          = (pkind != SwiGluPacketKind::None);

    if (dispatch_mxfp8_tma_swiglu(id, a, clamp_limit, pkt)) { return true; }

    // Direct A8 MMA 64x64 specialist (handles both BF16 and PacketOutput for M % 64 == 0).
    if (id == kMxfp8A8Mma_64x64_K128) {
        return run_swiglu_a8_mma_64x64(a, half_rows, clamp_limit, pkt);
    }
    if (want_pkt || a.x == nullptr) { return false; }

    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Mxfp8A16Operands<> ops16{a.x, a.codes, a.scales, a.m, a.k, a.n};

    auto go_simt = [&]() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_native_fp8_a16_simt<SwigluSimtT1W8>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream,
                SwiGluBranchRows<SwigluSimtT1W8Base::kRowsPerWarp>{});
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_native_fp8_a16_sliced_k<S>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                SwiGluBranchRows<S::kBlockRows / 2>{});
        });
        return true;
    };

    auto go_mma = [&]<class S>() {
        static_assert(S::kRasterGroupRows == row_group(
            QType::MXFP8, S::kBlockRows, S::kBlockTokens, true));
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_native_fp8_a16_mma<S>(ops16, bf16_out, PairedMmaProduct<decltype(prod)>{prod},
                                         a.device_id, a.stream, PairedMmaRows{});
        });
        return true;
    };
    switch (id) {
    case kMxfp8A16Mma_64x32_K128: return go_mma.template operator()<SwigluA16Mma64x32>();
    case kMxfp8A16Mma_64x64_K128: return go_mma.template operator()<SwigluA16Mma64x64>();
    case kMxfp8A16Mma_64x128_K128: return go_mma.template operator()<SwigluA16Mma64x128>();
    case kMxfp8A16Simt_T1_W8: return go_simt();
    case kMxfp8A16Sliced_8x4_KW8: return go_sk.template operator()<SwigluSliced8x4>();
    case kMxfp8A16Sliced_16x8_KW4: return go_sk.template operator()<SwigluSliced16x8>();
    case kMxfp8A16Sliced_32x8_KW4: return go_sk.template operator()<SwigluSliced32x8>();
    case kMxfp8A16Sliced_32x32_KW4: return go_sk.template operator()<SwigluSliced32x32>();
    case kMxfp8A16Sliced_16x16_KW4: return go_sk.template operator()<SwigluSliced16x16>();
    default: return false;
    }
}

sm12x::OccLadder probe_mxfp8_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kMxfp8A16Mma_64x32_K128: return probe_paired_a16_mma<SwigluA16Mma64x32>();
    case kMxfp8A16Mma_64x64_K128: return probe_paired_a16_mma<SwigluA16Mma64x64>();
    case kMxfp8A16Mma_64x128_K128: return probe_paired_a16_mma<SwigluA16Mma64x128>();
    case kMxfp8A16Simt_T1_W8:
        return sm12x::probe_occ_ladder(kSwigluSimtVariants, kUnboundedK, [](sm12x::Variant v, int) {
            using Rows = SwiGluBranchRows<SwigluSimtT1W8Base::kRowsPerWarp>;
            const void* fn =
                v.epilogue == common::EpilogueMask::Bias
                    ? reinterpret_cast<const void*>(
                          native_fp8_a16_simt_kernel<SwigluSimtT1W8, Mxfp8A16Operands<>,
                                                     ContiguousBf16Output,
                                                     SwiGluPairEpilogue<SwiGluGeneralProduct>,
                                                     Rows>)
                    : reinterpret_cast<const void*>(
                          native_fp8_a16_simt_kernel<SwigluSimtT1W8, Mxfp8A16Operands<>,
                                                     ContiguousBf16Output,
                                                     SwiGluPairEpilogue<SwiGluPlainProduct>, Rows>);
            return std::tuple<const void*, int, int>{fn, SwigluSimtT1W8::kThreads, 0};
        });
    case kMxfp8A16Sliced_8x4_KW8: return probe_paired_sliced<SwigluSliced8x4>();
    case kMxfp8A16Sliced_16x8_KW4: return probe_paired_sliced<SwigluSliced16x8>();
    case kMxfp8A16Sliced_32x8_KW4: return probe_paired_sliced<SwigluSliced32x8>();
    case kMxfp8A16Sliced_32x32_KW4: return probe_paired_sliced<SwigluSliced32x32>();
    case kMxfp8A16Sliced_16x16_KW4: return probe_paired_sliced<SwigluSliced16x16>();
    case kMxfp8A8Mma_64x64_K128:
        return sm12x::probe_occ_ladder(kSwigluA16Variants, kUnboundedK, [](sm12x::Variant v, int) {
            auto resolve = [&]<bool Full>() -> std::tuple<const void*, int, int> {
                if (v.epilogue == common::EpilogueMask::Bias) {
                    using Ep                = PairedMmaProduct<SwiGluGeneralProduct>;
                    constexpr int bytes     = Mxfp8A8Storage<SwigluA8Mma64x64, Ep>::kBytes;
                    constexpr int dyn_bytes = (bytes > 48 * 1024) ? bytes : 0;
                    return {reinterpret_cast<const void*>(
                                mxfp8_a8_mma_kernel<SwigluA8Mma64x64, Full, ContiguousBf16Output, Ep,
                                                    PairedMmaRows>),
                            SwigluA8Mma64x64::kThreads, dyn_bytes};
                }
                using Ep                = PairedMmaProduct<SwiGluPlainProduct>;
                constexpr int bytes     = Mxfp8A8Storage<SwigluA8Mma64x64, Ep>::kBytes;
                constexpr int dyn_bytes = (bytes > 48 * 1024) ? bytes : 0;
                return {reinterpret_cast<const void*>(
                            mxfp8_a8_mma_kernel<SwigluA8Mma64x64, Full, ContiguousBf16Output, Ep,
                                                PairedMmaRows>),
                        SwigluA8Mma64x64::kThreads, dyn_bytes};
            };
            return v.full ? resolve.template operator()<true>()
                          : resolve.template operator()<false>();
        });
    default: return probe_mxfp8_tma_swiglu_occ(id);
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
