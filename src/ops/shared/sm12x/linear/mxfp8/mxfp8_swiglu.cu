#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_common/paired_mma.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

using namespace ninfer::ops::sm12x::fp8_native;

template <class S>
struct PairWarps : S {
    static constexpr bool kPairAcrossWarps = true;
};

bool dispatch_mxfp8_tma_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt);

bool dispatch_mxfp8_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                           const SwiGluPacketDesc* pkt) {
    if (dispatch_mxfp8_tma_swiglu(id, a, clamp_limit, pkt)) { return true; }

    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Mxfp8A16Operands<> ops16{a.x, a.codes, a.scales, a.m, a.k, a.n};
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;

    auto go_simt = [&]<class S>() {
        if (pkind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_native_fp8_a16_simt<PairWarps<S>>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream,
                SwiGluBranchRows<S::kRowsPerWarp>{});
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        if (pkind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            if constexpr (S::kBlockRows == 16) {
                if (a.k == 4096) {
                    launch_native_fp8_a16_sliced_k<NativeFp8ScheduleInstance<S, 4096>>(
                        ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.device_id,
                        a.stream, SwiGluBranchRows<S::kBlockRows / 2>{});
                    return;
                }
            }
            launch_native_fp8_a16_sliced_k<S>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                SwiGluBranchRows<S::kBlockRows / 2>{});
        });
        return true;
    };
    auto go_a16_mma = [&]<class S>() {
        if (pkind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            if constexpr (S::kBlockRows >= 48 && S::kBlockTokens <= 64) {
                if (a.k == 4096) {
                    using Fixed = NativeFp8ScheduleInstance<RegisterWeights<S>, 4096>;
                    launch_native_fp8_a16_mma<Fixed>(
                        ops16, bf16_out, PairedMmaProduct<decltype(prod)>{prod}, a.device_id,
                        a.stream, PairedMmaRows{});
                    return;
                }
            }
            launch_native_fp8_a16_mma<S>(
                ops16, bf16_out, PairedMmaProduct<decltype(prod)>{prod}, a.device_id, a.stream,
                PairedMmaRows{});
        });
        return true;
    };
    auto go_a8_mma = [&]<class S>() -> bool {
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                if constexpr (S::kBlockRows == 64 && S::kBlockTokens == 64) {
                    if (a.k == 4096) {
                        using Front = NativeFp8ScheduleInstance<
                            NativeFp8MmaSchedule<64, 64, 128, 32, 16, 3, 1, 4>, 4096>;
                        launch_mxfp8_a8_mma<Front>(ops8, bf16_out,
                            PairedMmaProduct<decltype(prod)>{prod}, a.device_id, a.stream,
                            PairedMmaRows{}, !a.a8_prequantized);
                        return;
                    }
                }
                launch_mxfp8_a8_mma<S>(ops8, bf16_out, PairedMmaProduct<decltype(prod)>{prod},
                                       a.device_id, a.stream, PairedMmaRows{}, !a.a8_prequantized);
            });
            return true;
        }
        if constexpr ((S::kBlockRows / 2) % 32 == 0) {
            if (pkind == SwiGluPacketKind::Mxfp8) {
                Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                                      pkt->tokens};
                with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                    launch_mxfp8_a8_mma<S>(ops8, out,
                                           SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                                           SwiGluRowMajorMmaRows<S>{});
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
                    launch_mxfp8_a8_mma<S>(ops8, out,
                                           SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream,
                                           SwiGluRowMajorMmaRows<S>{});
                });
                return true;
            }
        }
        return false;
    };

    switch (id) {
    case kMxfp8A16Simt_T1_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<1, 8, 1, 16, 4, 1, true>>();
    case kMxfp8A16Simt_T4_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<4, 8, 1, 16, 4, 1, true>>();

    case kMxfp8A16Sliced_8x1_KW16:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 1, 16, 128, 2>>();
    case kMxfp8A16Sliced_8x2_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 2, 8, 128, 1>>();
    case kMxfp8A16Sliced_8x4_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 4, 8, 128, 1>>();
    case kMxfp8A16Sliced_8x4_KW8_K256:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 4, 8, 256, 2>>();
    case kMxfp8A16Sliced_8x4_KW8_K256_S1:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 4, 8, 256, 1>>();
    case kMxfp8A16Sliced_8x8_KW8_K256:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 8, 8, 256, 1>>();
    case kMxfp8A16Sliced_8x8_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 8, 8, 128, 1>>();
    case kMxfp8A16Sliced_16x8_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 4, 128, 2>>();
    case kMxfp8A16Sliced_16x8_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 8, 128, 1>>();
    case kMxfp8A16Sliced_16x16_KW2:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 16, 2, 128, 2>>();
    case kMxfp8A16Sliced_16x16_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 16, 4, 128, 2>>();
    case kMxfp8A16Sliced_32x8_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 8, 4, 128, 2>>();
    case kMxfp8A16Sliced_32x16_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 16, 4, 128, 1>>();
    case kMxfp8A16Sliced_32x32_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 32, 4, 128, 1>>();

    case kMxfp8A16Mma_32x8_K128:
        return go_a16_mma.template operator()<NativeFp8MmaSchedule<32, 8, 128, 16, 8, 2>>();
    case kMxfp8A16Mma_32x32_K128:
        return go_a16_mma.template operator()<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>>();
    case kMxfp8A16Mma_64x16_K128:
        return go_a16_mma.template operator()<NativeFp8MmaSchedule<64, 16, 128, 32, 8, 3>>();
    case kMxfp8A16Mma_64x32_K128:
        return go_a16_mma.template operator()<NativeFp8MmaSchedule<64, 32, 128, 32, 16, 2>>();
    case kMxfp8A16Mma_64x64_K128:
        return go_a16_mma.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>>();
    case kMxfp8A16Mma_64x128_K128:
        return go_a16_mma.template operator()<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>>();

    case kMxfp8A8Mma_32x8_K128:
        return go_a8_mma.template operator()<NativeFp8MmaSchedule<32, 8, 128, 16, 8, 2>>();
    case kMxfp8A8Mma_32x32_K128:
        return go_a8_mma.template operator()<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>>();
    case kMxfp8A8Mma_64x64_K128:
        return go_a8_mma.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>>();
    case kMxfp8A8Mma_64x128_K128:
        return go_a8_mma.template operator()<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>>();
    case kMxfp8A8Mma_128x128_K128:
        return go_a8_mma.template operator()<NativeFp8MmaSchedule<128, 128, 128, 64, 32, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
