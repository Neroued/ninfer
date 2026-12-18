#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_a16_tma.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_a8_tma.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "shared/sm12x/linear/fp8_common/paired_mma.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::fp8_block {

using namespace ninfer::ops::sm12x::fp8_native;

// The FP32-scale fast path can issue all scale loads asynchronously.
struct FloatScaleOperands {
    using InputType = __nv_bfloat16;
    using ScaleType = float;
    const InputType* x;
    const std::uint8_t* codes;
    const void* scales;
    static constexpr bool scale_is_bf16 = false;
    int rows, k, tokens;
};

struct ClampedGate {
    float limit;
    __device__ __forceinline__ float operator()(int, float gate, float up) const {
        return swiglu_fast_silu_mul(fminf(gate, limit), fmaxf(-limit, fminf(up, limit)));
    }
};

template <class S>
struct PairWarps : S {
    static constexpr bool kPairAcrossWarps = true;
};

// Streamlined 8-kernel FP8_BLOCK SwiGLU specialist pool:
//   A16 SIMT:     6001 (T1_W8)
//   A16 Sliced-K: 6013 (16x8_KW4), 6016 (32x16_KW4)
//   A16 RegW MMA: 6027 (64x32_K128), 6028 (64x64_K128)
//   A16 TMA:      6045 (128x128_K128_RG8, BF16 + SwiGLU->Packet)
//   A8  TMA:      6052 (64x64_K128_S3), 6055 (128x128_K128_S2) (BF16 + SwiGLU->Packet)
// Legacy non-specialist linear IDs routed by sm12x_route are bridged onto the matching
// specialist without instantiating redundant SwiGLU templates.
bool dispatch_fp8_block_swiglu(std::uint32_t id, const Fp8BlockLaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt) {
    const SwiGluPacketKind pkind = pkt ? pkt->kind : SwiGluPacketKind::None;
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Fp8BlockA16Operands<> ops16{a.x, a.codes, a.scales, a.m, a.k, a.n, a.scale_is_bf16};

    auto go_simt = [&]<class S>() -> bool {
        if (pkind != SwiGluPacketKind::None) { return false; }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_native_fp8_a16_simt<PairWarps<S>>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream,
                SwiGluBranchRows<S::kRowsPerWarp>{});
        });
        return true;
    };
    auto go_sk = [&]<class S>() -> bool {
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
    auto go_mma = [&]<class S>() -> bool {
        if (pkind != SwiGluPacketKind::None) { return false; }
        if constexpr (S::kBlockTokens == 32) {
            if (a.k == 4096 && !a.bias && clamp_limit > 0.0F && !a.scale_is_bf16) {
                const FloatScaleOperands p{a.x, a.codes, a.scales, a.m, a.k, a.n};
                using Fixed = NativeFp8ScheduleInstance<RegisterWeights<S>, 4096>;
                launch_native_fp8_a16_mma<Fixed>(
                    p, bf16_out, PairedMmaProduct<ClampedGate>{{clamp_limit}}, a.device_id,
                    a.stream, PairedMmaRows{});
                return true;
            }
        }
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            if (a.k == 4096) {
                using Fixed = NativeFp8ScheduleInstance<RegisterWeights<S>, 4096>;
                launch_native_fp8_a16_mma<Fixed>(
                    ops16, bf16_out, PairedMmaProduct<decltype(prod)>{prod}, a.device_id,
                    a.stream, PairedMmaRows{});
                return;
            }
            launch_native_fp8_a16_mma<RegisterWeights<S>>(
                ops16, bf16_out, PairedMmaProduct<decltype(prod)>{prod}, a.device_id, a.stream,
                PairedMmaRows{});
        });
        return true;
    };
    auto go_a16_tma = [&]<class S>() -> bool {
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_fp8_block_a16_tma<S, true>(
                    ops16, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.sched,
                    a.device_id, a.stream);
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Mxfp8) {
            const Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                                        pkt->tokens};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_fp8_block_a16_tma<S, true>(
                    ops16, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.sched,
                    a.device_id, a.stream);
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            const Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::RowMajor> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_fp8_block_a16_tma<S, true>(
                    ops16, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.sched,
                    a.device_id, a.stream);
            });
            return true;
        }
        return false;
    };
    auto go_a8_tma = [&]<class S>() -> bool {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl && !sm12x::occ_probe_active()) {
            launch_fp8_block_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8BlockA8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales,
                                      a.m,           a.k,            a.n,     a.scale_is_bf16};
        RuntimeTileSchedule no_split = a.sched;
        no_split.split_k_mode        = common::SplitKMode::None;
        if (pkind == SwiGluPacketKind::None) {
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_fp8_block_a8_tma<S, true>(
                    ops8, bf16_out, SwiGluTokenMajorSplitWarpEpilogue<decltype(prod)>{prod},
                    nullptr, no_split, a.device_id, a.stream, join_pdl);
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Mxfp8) {
            const Mxfp8PacketOutput out{pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                                        pkt->tokens};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_fp8_block_a8_tma<S, true>(
                    ops8, out, SwiGluTokenMajorSplitWarpEpilogue<decltype(prod)>{prod}, nullptr,
                    no_split, a.device_id, a.stream, join_pdl);
            });
            return true;
        }
        if (pkind == SwiGluPacketKind::Nvfp4RowMajor) {
            const Nvfp4PacketOutput<nvfp4::Nvfp4ScaleLayout::RowMajor> out{
                pkt->codes, pkt->scales, pkt->opt_bf16, pkt->half_rows,
                pkt->tokens, pkt->padded_tokens, pkt->input_scale};
            with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
                launch_fp8_block_a8_tma<S, true>(
                    ops8, out, SwiGluTokenMajorSplitWarpEpilogue<decltype(prod)>{prod}, nullptr,
                    no_split, a.device_id, a.stream, join_pdl);
            });
            return true;
        }
        return false;
    };

    auto run_specialist = [&](std::uint32_t spec_id) -> bool {
        switch (spec_id) {
        case kFp8BlockSimt_T1_W8:
            return go_simt.template operator()<NativeFp8A16SimtSchedule<1, 8, 1, 16, 4, 1, true>>();
        case kFp8BlockSliced_16x8_KW4:
            return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 4, 128, 2>>();
        case kFp8BlockSliced_32x16_KW4:
            return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 16, 4, 128, 1>>();
        case kFp8BlockMma_64x32_K128:
            return go_mma.template operator()<NativeFp8MmaSchedule<64, 32, 128, 32, 16, 2, 2, 2>>();
        case kFp8BlockMma_64x64_K128:
            return go_mma.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 32, 2, 2, 8>>();
        case kFp8BlockTma_128x128_K128_RG8:
            return go_a16_tma.template operator()<Fp8BlockA16TmaSchedule<128, 128, 128, 32, 64, 2, 8>>();
        case kFp8BlockA8Tma_64x64_K128_S3:
            return go_a8_tma.template operator()<
                Fp8BlockA8TmaSchedule<64, 64, 32, 32, 3, 2, 1, 1, Fp8BlockPingPong::CrossKt>>();
        case kFp8BlockA8Tma_128x128_K128_S2:
            return go_a8_tma.template operator()<
                Fp8BlockA8TmaSchedule<128, 128, 64, 32, 2, 1, 2, 4, Fp8BlockPingPong::CrossKt>>();
        default: return false;
        }
    };

    switch (id) {
    case kFp8BlockSimt_T1_W8:
    case kFp8BlockSimt_T2_W4:
    case kFp8BlockSimt_T2_W8:
    case kFp8BlockSimt_T4_W8:
        return run_specialist((a.m % 8) == 0 ? kFp8BlockSimt_T1_W8 : kFp8BlockMma_64x32_K128);

    case kFp8BlockSliced_8x2_KW16:
    case kFp8BlockSliced_8x8_KW8_256:
    case kFp8BlockSliced_16x8_KW4:
    case kFp8BlockSliced_16x8_KW8:
    case kFp8BlockSliced_16x16_KW4:
        return run_specialist((a.m % 16) == 0 ? kFp8BlockSliced_16x8_KW4 : kFp8BlockMma_64x32_K128);
    case kFp8BlockSliced_32x16_KW4:
        return run_specialist(kFp8BlockSliced_32x16_KW4);

    case kFp8BlockMma_16x16_K128:
    case kFp8BlockMma_16x32_K128:
    case kFp8BlockMma_32x16_K128:
    case kFp8BlockMma_32x32_K128:
    case kFp8BlockMma_48x32_K128:
    case kFp8BlockMma_64x32_K128:
        return run_specialist(kFp8BlockMma_64x32_K128);

    case kFp8BlockMma_48x64_K128:
    case kFp8BlockMma_64x64_K128:
    case kFp8BlockMma_96x64_K128:
    case kFp8BlockMma_128x64_K128:
        return run_specialist(kFp8BlockMma_64x64_K128);

    case kFp8BlockTma_64x64_K128_RG8:
    case kFp8BlockTma_128x64_K128_RG8:
    case kFp8BlockTma_128x128_K64_S3:
    case kFp8BlockTma_128x128_K128_RG8:
        return run_specialist(kFp8BlockTma_128x128_K128_RG8);

    case kFp8BlockA8Tma_32x64_K128_S3:
    case kFp8BlockA8Tma_32x128_K128_S2:
    case kFp8BlockA8Tma_64x32_K128_S3:
    case kFp8BlockA8Tma_64x64_K128_S3:
    case kFp8BlockA8Tma_64x128_K128_S2:
        return run_specialist(kFp8BlockA8Tma_64x64_K128_S3);

    case kFp8BlockA8Tma_128x64_K128_S2:
    case kFp8BlockA8Tma_128x128_K128_S2:
    case kFp8BlockA8Tma_128x128_K128_S3:
    case kFp8BlockA8Tma_192x96_K128_S2:
    case kFp8BlockA8Tma_128x144_K128_S2:
    case kFp8BlockA8Tma_192x128_K128_S2:
    case kFp8BlockA8Tma_128x192_K128_S2:
        return run_specialist((a.m % 128) == 0 ? kFp8BlockA8Tma_128x128_K128_S2
                                               : kFp8BlockA8Tma_64x64_K128_S3);
    default: return false;
    }
}

sm12x::OccLadder probe_fp8_block_swiglu_occ(const sm12x::KernelDescriptor& d) {
    alignas(256) static const std::uint8_t kDummy[512]{};
    const auto* dummy_bf16 = reinterpret_cast<const __nv_bfloat16*>(kDummy);
    auto* dummy_out        = const_cast<__nv_bfloat16*>(dummy_bf16);
    const auto* dummy_u8   = kDummy;
    const auto* dummy_f32  = reinterpret_cast<const float*>(kDummy);

    sm12x::OccLadder out;
    const int m = common::round_up(256, std::lcm(d.bm, d.align_m));
    const int k = common::round_up(std::max(1024, d.min_k), d.align_k);
    for (bool full : {true, false}) {
        if (!full && d.bn == 1) { continue; }
        const int n      = std::clamp(full ? d.bn : std::max(1, d.bn - 1), d.min_tokens, d.max_tokens);
        const auto sched = make_runtime_schedule(m, n, k, d.bm, d.bn, d.bk, {}, {});
        for (auto ep : {common::EpilogueMask::Pure, common::EpilogueMask::Bias}) {
            sm12x::HwOccInfo info{};
            {
                sm12x::OccProbeScope scope(&info);
                Fp8BlockLaunchArgs a{};
                a.x               = dummy_bf16;
                a.codes           = dummy_u8;
                a.scales          = dummy_f32;
                a.out             = dummy_out;
                a.bias            = (ep == common::EpilogueMask::Bias) ? dummy_bf16 : nullptr;
                a.m               = m;
                a.n               = n;
                a.k               = k;
                a.a8_prequantized = true;
                a.a8_ws           = {const_cast<std::uint8_t*>(dummy_u8),
                                     const_cast<float*>(dummy_f32)};
                a.sched           = sched;
                (void)dispatch_fp8_block_swiglu(d.id, a, 0.0F, nullptr);
            }
            if (!info.probed) {
                throw std::runtime_error(std::string("no swiglu occupancy for ") + d.name);
            }
            out.steps.push_back({sm12x::Variant{full, common::SplitKMode::None, ep, false, false},
                                 d.max_k, info.max_blocks_per_sm, 0, info.dynamic_smem});
        }
    }
    return out;
}

} // namespace ninfer::ops::sm12x::fp8_block
