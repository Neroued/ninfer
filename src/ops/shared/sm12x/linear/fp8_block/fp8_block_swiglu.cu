#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_a16_tma.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_a8_tma.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "shared/sm12x/linear/fp8_common/paired_mma.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"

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

bool dispatch_fp8_block_swiglu(std::uint32_t id, const Fp8BlockLaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt) {
    if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Fp8BlockA16Operands<> ops16{a.x, a.codes, a.scales, a.m, a.k, a.n, a.scale_is_bf16};

    auto go_simt = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_native_fp8_a16_simt<PairWarps<S>>(
                ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream,
                SwiGluBranchRows<S::kRowsPerWarp>{});
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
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
    auto go_mma = [&]<class S>() {
        if constexpr (S::kBlockTokens == 32 || S::kBlockRows == 96) {
            if (a.k == 4096 && !a.bias && clamp_limit > 0 && !a.scale_is_bf16) {
                const FloatScaleOperands p{a.x, a.codes, a.scales,
                                           a.m, a.k, a.n};
                using Fixed = NativeFp8ScheduleInstance<RegisterWeights<S>, 4096>;
                launch_native_fp8_a16_mma<Fixed>(
                    p, bf16_out, PairedMmaProduct<ClampedGate>{{clamp_limit}}, a.device_id,
                    a.stream, PairedMmaRows{});
                return true;
            }
        }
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
            launch_native_fp8_a16_mma<RegisterWeights<S>>(
                ops16, bf16_out, PairedMmaProduct<decltype(prod)>{prod}, a.device_id, a.stream,
                PairedMmaRows{});
        });
        return true;
    };
    auto go_a16_tma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_block_a16_tma<S, true>(
                ops16, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.device_id, a.stream);
        });
        return true;
    };
    auto go_a8_tma = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl) {
            launch_fp8_block_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8BlockA8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales,
                                      a.m,           a.k,            a.n,     a.scale_is_bf16};
        RuntimeTileSchedule no_split = a.sched;
        no_split.split_k_mode        = common::SplitKMode::None;
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_block_a8_tma<S, true>(
                ops8, bf16_out, SwiGluTokenMajorSplitWarpEpilogue<decltype(prod)>{prod}, nullptr,
                no_split, a.device_id, a.stream, join_pdl);
        });
        return true;
    };

    switch (id) {
    case kFp8BlockSimt_T1_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<1, 8, 1, 16, 4, 1, true>>();
    case kFp8BlockSimt_T2_W4:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<2, 4, 1, 16, 4, 1, true>>();
    case kFp8BlockSimt_T2_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<2, 8, 1, 16, 4, 1, true>>();
    case kFp8BlockSimt_T4_W8:
        return go_simt.template operator()<NativeFp8A16SimtSchedule<4, 8, 1, 16, 4, 1, true>>();

    case kFp8BlockSliced_8x2_KW16:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 2, 16, 128, 2>>();
    case kFp8BlockSliced_8x8_KW8_256:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<8, 8, 8, 256, 1>>();
    case kFp8BlockSliced_16x8_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 4, 128, 2>>();
    case kFp8BlockSliced_16x8_KW8:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 8, 8, 128, 1>>();
    case kFp8BlockSliced_16x16_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<16, 16, 4, 128, 2>>();
    case kFp8BlockSliced_32x16_KW4:
        return go_sk.template operator()<NativeFp8A16SlicedKSchedule<32, 16, 4, 128, 1>>();

    case kFp8BlockMma_16x16_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<16, 16, 128, 16, 8, 2, 2, 2>>();
    case kFp8BlockMma_16x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<16, 32, 128, 16, 16, 2, 2, 2>>();
    case kFp8BlockMma_32x16_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<32, 16, 128, 16, 8, 2, 2, 2>>();
    case kFp8BlockMma_32x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2, 2, 2>>();
    case kFp8BlockMma_48x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<48, 32, 128, 16, 16, 2, 2, 2>>();
    case kFp8BlockMma_48x64_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<48, 64, 128, 16, 32, 2, 2, 2>>();
    case kFp8BlockMma_64x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 32, 128, 32, 16, 2, 2, 2>>();
    case kFp8BlockMma_64x64_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 32, 2, 2, 8>>();
    case kFp8BlockMma_96x64_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<96, 64, 128, 32, 16, 2, 1, 2>>();
    case kFp8BlockMma_128x64_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<128, 64, 128, 32, 32, 2, 1, 2>>();

    case kFp8BlockTma_64x64_K128_RG8:
        return go_a16_tma.template operator()<Fp8BlockA16TmaSchedule<64, 64, 128, 32, 32, 2, 8>>();
    case kFp8BlockTma_128x64_K128_RG8:
        return go_a16_tma.template operator()<Fp8BlockA16TmaSchedule<128, 64, 128, 32, 32, 2, 8>>();
    case kFp8BlockTma_128x128_K64_S3:
        return go_a16_tma.template operator()<Fp8BlockA16TmaSchedule<128, 128, 64, 16, 128, 3, 8>>();
    case kFp8BlockTma_128x128_K128_RG2:
        return go_a16_tma.template operator()<Fp8BlockA16TmaSchedule<128, 128, 128, 32, 64, 2, 2>>();
    case kFp8BlockTma_128x128_K128_RG8:
        return go_a16_tma.template operator()<Fp8BlockA16TmaSchedule<128, 128, 128, 32, 64, 2, 8>>();

    case kFp8BlockA8Tma_64x32_K128_S3:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<64, 32, 32, 16, 3, 2, 1>>();
    case kFp8BlockA8Tma_64x64_K128_S3:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<64, 64, 32, 32, 3, 2, 1>>();
    case kFp8BlockA8Tma_128x64_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<128, 64, 32, 32, 2, 2, 1>>();
    case kFp8BlockA8Tma_64x128_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<64, 128, 32, 32, 2, 2, 1>>();
    case kFp8BlockA8Tma_128x128_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<128, 128, 64, 32, 2, 1, 1>>();
    case kFp8BlockA8Tma_128x128_K128_S3:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<128, 128, 64, 32, 3, 1, 1>>();
    case kFp8BlockA8Tma_192x96_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<192, 96, 64, 48, 2, 1, 2>>();
    case kFp8BlockA8Tma_128x144_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<128, 144, 64, 48, 2, 1, 2>>();
    case kFp8BlockA8Tma_192x128_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<192, 128, 64, 32, 2, 1, 2>>();
    case kFp8BlockA8Tma_128x192_K128_S2:
        return go_a8_tma.template operator()<Fp8BlockA8TmaSchedule<128, 192, 64, 32, 2, 1, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
