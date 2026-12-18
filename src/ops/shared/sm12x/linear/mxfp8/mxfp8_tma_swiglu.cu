#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_common/paired_mma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_module_internal.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::ops::sm12x::mxfp8 {
namespace {

// Curated 4-kernel A8 TMA MXFP8 SwiGLU pool (BK=128 for half-panel TMA efficiency):
//   - 5055 (64x64_S2):   BF16 only (2 blk/SM, T<=64)
//   - 5058 (64x128_S3):  BF16 only (M%128!=0 large-T)
//   - 5060 (128x128_S2): BF16 + Mxfp8Packet + Nvfp4RowMajor (mid/large-T general)
//   - 5064 (192x128):    BF16 + Mxfp8Packet + Nvfp4RowMajor (M%192==0 large-T >=160)
using SwigluTma64x64S2   = Mxfp8A8TmaSchedule<64, 64, 128, 32, 16, 2, 1, 2, false, 2>;
using SwigluTma64x128S3  = Mxfp8A8TmaSchedule<64, 128, 128, 32, 32, 3, 1, 8, true>;
using SwigluTma128x128S2 = Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2, 1, 2, true, 2>;
using SwigluTma192x128   = Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 4, true, 1>;

constexpr std::array<int, 1> kUnboundedK{std::numeric_limits<int>::max()};

constexpr std::array<sm12x::Variant, 4> kSwigluTmaBaseVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
}};

constexpr std::array<sm12x::Variant, 8> kSwigluTmaScaledVariants{{
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {true, common::SplitKMode::None, common::EpilogueMask::Pure, false, true},
    {true, common::SplitKMode::None, common::EpilogueMask::Bias, false, true},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, false},
    {false, common::SplitKMode::None, common::EpilogueMask::Pure, false, true},
    {false, common::SplitKMode::None, common::EpilogueMask::Bias, false, true},
}};

template <class S>
sm12x::OccLadder probe_tma_swiglu_schedule_occ() {
    using Rows    = SwiGluRowMajorMmaRows<S>;
    auto resolver = [](sm12x::Variant v, int) -> std::tuple<const void*, int, int> {
        auto resolve = [&]<bool Full, bool Scales>() -> std::tuple<const void*, int, int> {
            if (v.epilogue == common::EpilogueMask::Bias) {
                using Ep            = SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct>;
                constexpr int bytes = mxfp8_tma_scratch_bytes<S, Ep, Scales> +
                                      Mxfp8TmaStorage<S, Scales>::kBarrierBytes;
                return {reinterpret_cast<const void*>(
                            mxfp8_a8_tma_kernel<S, Full, Scales, 0, ContiguousBf16Output, Ep, Rows>),
                        S::kThreads, bytes};
            }
            using Ep            = SwiGluRowMajorMmaEpilogue<SwiGluPlainProduct>;
            constexpr int bytes = mxfp8_tma_scratch_bytes<S, Ep, Scales> +
                                  Mxfp8TmaStorage<S, Scales>::kBarrierBytes;
            return {reinterpret_cast<const void*>(
                        mxfp8_a8_tma_kernel<S, Full, Scales, 0, ContiguousBf16Output, Ep, Rows>),
                    S::kThreads, bytes};
        };
        if constexpr (S::kTmaScales) {
            if (v.tma_scales) {
                return v.full ? resolve.template operator()<true, true>()
                              : resolve.template operator()<false, true>();
            }
        }
        return v.full ? resolve.template operator()<true, false>()
                      : resolve.template operator()<false, false>();
    };
    if constexpr (S::kTmaScales) {
        return sm12x::probe_occ_ladder(kSwigluTmaScaledVariants, kUnboundedK, resolver);
    } else {
        return sm12x::probe_occ_ladder(kSwigluTmaBaseVariants, kUnboundedK, resolver);
    }
}

template <class S, bool SupportPacket>
bool run_swiglu_a8_tma(const Mxfp8LaunchArgs& a, std::int32_t half_rows, float clamp_limit,
                       const SwiGluPacketDesc* pkt) {
    if ((a.m % S::kBlockRows) != 0 || (a.k % S::kBlockK) != 0) { return false; }
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;
    const bool want_pkt          = (pkind != SwiGluPacketKind::None);
    if constexpr (!SupportPacket) {
        if (want_pkt) { return false; }
    } else if (want_pkt) {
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
    const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
    RuntimeTileSchedule no_split = a.sched;
    no_split.split_k_mode        = common::SplitKMode::None;

    if (!want_pkt) {
        const ContiguousBf16Output bf16_out{a.out, half_rows};
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_mxfp8_a8_tma<S>(ops, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                   nullptr, no_split, a.device_id, a.stream,
                                   SwiGluRowMajorMmaRows<S>{}, join_pdl);
        });
        return true;
    }

    if constexpr (SupportPacket) {
        if (pkind == SwiGluPacketKind::Mxfp8) {
            Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                                  pkt->tokens};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_mxfp8_a8_tma<S>(ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                       nullptr, no_split, a.device_id, a.stream,
                                       SwiGluRowMajorMmaRows<S>{}, join_pdl);
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::RowMajor> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_mxfp8_a8_tma<S>(ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                       nullptr, no_split, a.device_id, a.stream,
                                       SwiGluRowMajorMmaRows<S>{}, join_pdl);
            });
            return true;
        }
    }
    return false;
}

} // namespace

bool dispatch_mxfp8_tma_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt) {
    const std::int32_t half_rows = a.m / 2;
    const bool want_pkt          = (pkt != nullptr && pkt->kind != SwiGluPacketKind::None);

    auto pick_large = [&]() -> bool {
        if (a.n <= 64 && !want_pkt && (a.m % 64) == 0) {
            return run_swiglu_a8_tma<SwigluTma64x64S2, false>(a, half_rows, clamp_limit, pkt);
        }
        if (a.n >= 160 && (a.m % 192) == 0) {
            return run_swiglu_a8_tma<SwigluTma192x128, true>(a, half_rows, clamp_limit, pkt);
        }
        if ((a.m % 128) == 0) {
            return run_swiglu_a8_tma<SwigluTma128x128S2, true>(a, half_rows, clamp_limit, pkt);
        }
        if (!want_pkt && (a.m % 64) == 0) {
            return run_swiglu_a8_tma<SwigluTma64x128S3, false>(a, half_rows, clamp_limit, pkt);
        }
        return false;
    };

    switch (id) {
    // Explicit curated specialist IDs
    case kMxfp8A8Tma_64x64_K128_S2:
        if (want_pkt) { return false; }
        return run_swiglu_a8_tma<SwigluTma64x64S2, false>(a, half_rows, clamp_limit, pkt);
    case kMxfp8A8Tma_64x128_K128_S3:
        if (want_pkt) { return pick_large(); }
        if (a.n <= 64) {
            return run_swiglu_a8_tma<SwigluTma64x64S2, false>(a, half_rows, clamp_limit, pkt);
        }
        return run_swiglu_a8_tma<SwigluTma64x128S3, false>(a, half_rows, clamp_limit, pkt);
    case kMxfp8A8Tma_128x128_K128_S2:
    case kMxfp8A8Tma_192x128_K128: return pick_large();

    // Compatibility mapping when linear-pool router selects other A8 TMA schedules
    case kMxfp8A8Tma_128x64_K128_S3:
    case kMxfp8A8Tma_128x128_K128_RG8:
    case kMxfp8A8Tma_128x128_K128_W64:
    case kMxfp8A8Tma_128x128_K128_S3_LDG:
    case kMxfp8A8Tma_128x128_K64_S3:
    case kMxfp8A8Tma_128x192_K128:
    case kMxfp8A8Tma_128x192_K128_S2_LDG:
    case kMxfp8A8Tma_192x128_K128_S2_LDG:
    case kMxfp8A8Tma_256x96_K128_S2_LDG:
    case kMxfp8A8Tma_96x256_K128_S2_LDG:
    case kMxfp8A8Tma_128x256_K64_S3:
    case kMxfp8A8Tma_256x128_K64_S3:
    case kMxfp8A8Tma_96x128_K64_S3: return pick_large();

    case kMxfp8A8Tma_64x64_K128_S3:
    case kMxfp8A8Tma_64x64_K256:
    case kMxfp8A8Mma_32x8_K128:
    case kMxfp8A8Mma_32x32_K128:
    case kMxfp8A8Tma_16x64_K256:
    case kMxfp8A8Tma_32x32_K256:
    case kMxfp8A8Tma_32x64_K128_S2:
    case kMxfp8A8Tma_32x128_K128_S2:
    case kMxfp8A8Tma_32x128_K256:
    case kMxfp8A8Tma_48x64_K256:
        if ((a.m % 64) == 0) {
            if (!want_pkt && a.n <= 64) {
                return run_swiglu_a8_tma<SwigluTma64x64S2, false>(a, half_rows, clamp_limit, pkt);
            }
            return pick_large();
        }
        return false;

    default: return false;
    }
}

sm12x::OccLadder probe_mxfp8_tma_swiglu_occ(std::uint32_t id) {
    switch (id) {
    case kMxfp8A8Tma_64x64_K128_S2: return probe_tma_swiglu_schedule_occ<SwigluTma64x64S2>();
    case kMxfp8A8Tma_64x128_K128_S3: return probe_tma_swiglu_schedule_occ<SwigluTma64x128S3>();
    case kMxfp8A8Tma_128x128_K128_S2: return probe_tma_swiglu_schedule_occ<SwigluTma128x128S2>();
    case kMxfp8A8Tma_192x128_K128: return probe_tma_swiglu_schedule_occ<SwigluTma192x128>();
    default:
        throw std::logic_error("mxfp8 tma swiglu occ probe: unknown id " + std::to_string(id));
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
