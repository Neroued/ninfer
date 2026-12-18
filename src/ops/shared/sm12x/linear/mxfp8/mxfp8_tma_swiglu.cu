#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"
#include "shared/sm12x/linear/fp8_common/paired_mma.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

bool dispatch_mxfp8_tma_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt) {
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;
    RuntimeTileSchedule no_split = a.sched;
    no_split.split_k_mode        = common::SplitKMode::None;

    auto go = [&]<class S>() -> bool {
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                if constexpr (S::kBlockRows == 64 && S::kBlockTokens == 128 && S::kBlockK == 128) {
                    // Eight-row TMA panels align gate and up values in the
                    // same register fragment without a shared-memory exchange.
                    if (a.k == 4096) {
                        using Fixed = NativeFp8ScheduleInstance<
                            Mxfp8A8TmaSchedule<64, 128, 128, 32, 32, 3>, 4096>;
                        launch_mxfp8_a8_tma<Fixed>(ops, bf16_out,
                            PairedMmaProduct<decltype(prod)>{prod}, nullptr, no_split,
                            a.device_id, a.stream, PairedMmaRows{}, !a.a8_prequantized);
                        return;
                    }
                }
                launch_mxfp8_a8_tma<S>(ops, bf16_out,
                                       SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr,
                                       no_split, a.device_id, a.stream, SwiGluRowMajorMmaRows<S>{});
            });
            return true;
        }
        if constexpr ((S::kBlockRows / 2) % 32 == 0) {
            if (pkind == SwiGluPacketKind::Mxfp8) {
                Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                                      pkt->tokens};
                with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                    launch_mxfp8_a8_tma<S>(ops, out,
                                           SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr,
                                           no_split, a.device_id, a.stream, SwiGluRowMajorMmaRows<S>{});
                });
                return true;
            }
        }
        if constexpr ((S::kBlockRows / 2) % 16 == 0) {
            if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
                Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::RowMajor> out{
                    pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                    pkt->tokens, pkt->padded_tokens, pkt->input_scale};
                with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                    launch_mxfp8_a8_tma<S>(ops, out,
                                           SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr,
                                           no_split, a.device_id, a.stream, SwiGluRowMajorMmaRows<S>{});
                });
                return true;
            }
        }
        return false;
    };

    switch (id) {
    case kMxfp8A8Tma_16x64_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<16, 64, 256, 16, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_32x32_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<32, 32, 256, 16, 16, 2, 1, 2, false, 2>>();
    case kMxfp8A8Tma_32x128_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<32, 128, 256, 16, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_48x64_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<48, 64, 256, 16, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_64x64_K128_S2:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 64, 128, 32, 16, 2, 1, 2, false, 2>>();
    case kMxfp8A8Tma_64x64_K128_S3:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 64, 128, 32, 16, 3>>();
    case kMxfp8A8Tma_64x64_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 64, 256, 32, 16, 2, 1, 2>>();
    case kMxfp8A8Tma_64x128_K128_S3:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 128, 128, 32, 32, 3, 1, 8, true>>();
    case kMxfp8A8Tma_128x64_K128_S3:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 64, 128, 64, 16, 3, 1, 2, true, 2>>();
    case kMxfp8A8Tma_128x128_K128_S2:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2, 1, 2, true, 2>>();
    case kMxfp8A8Tma_128x128_K128_RG8:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2, 1, 8, false>>();
    case kMxfp8A8Tma_128x128_K128_W64:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 64, 2>>();
    case kMxfp8A8Tma_128x192_K128:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 192, 128, 64, 48, 2, 1, 8, true, 1>>();
    case kMxfp8A8Tma_192x128_K128:
        return go.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 4, true, 1>>();
    case kMxfp8A8Tma_128x128_K128_S3_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 3, 1, 4, false, 2, 0, true>>();
    case kMxfp8A8Tma_256x96_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<256, 96, 128, 64, 48, 2, 1, 4, false, 1, 0, true>>();
    case kMxfp8A8Tma_96x256_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<96, 256, 128, 48, 64, 2, 1, 8, false, 1, 0, true>>();
    case kMxfp8A8Tma_192x128_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 4, false, 1, 0, true>>();
    case kMxfp8A8Tma_128x192_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 192, 128, 64, 48, 2, 1, 8, false, 1, 0, true>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
