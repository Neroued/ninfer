#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/q4/q4_a16_tma_prefetch.cuh"
#include "shared/sm12x/linear/q4/q4_gemv_launch.cuh"
#include "shared/sm12x/linear/q4/q4_mma_launch.cuh"
#include "shared/sm12x/linear/q4/q4_pool.cuh"
#include "shared/sm12x/linear/q4/q4_simt_launch.cuh"
#include "shared/sm12x/linear/q4/q4_sliced_k_launch.cuh"
#include "shared/sm12x/linear/row_split/row_split_direct_simt.cuh"

namespace ninfer::ops::sm12x::q4 {

bool dispatch_q4_swiglu(std::uint32_t id, const Q4LaunchArgs& a, float clamp_limit) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    const int half_rows = a.rows / 2;
    const ContiguousBf16Output out{a.out, half_rows};

    auto go_gemv = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q4_a16_gemv<S, false, false, false, true>(
                ops, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        validate_q4_operands(ops);
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            row_split::launch_row_split_direct_simt<row_split::Q4DirectTraits, S, true>(
                ops.x, ops.codes, nullptr, ops.scales, ops.rows, ops.k, ops.tokens, ops.padded_k,
                out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q4_a16_simt<S, false, false, false, true>(
                ops, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            const SwiGluSlicedKRows<S::kBlockRows> row_policy{half_rows};
            launch_q4_a16_sliced_k_mma<S>(
                ops, out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.stream,
                row_policy);
        });
        return true;
    };
    auto go_mma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q4_a16_mma<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_tma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q4_a16_tma_prefetch<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr, a.sched,
                a.device_id, a.stream);
        });
        return true;
    };

    switch (id) {
    case kQ4Gemv_R4_W1:
        return go_gemv.template operator()<Q4A16GemvSchedule<
            4, 1, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
            Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
            Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>>();
    case kQ4Gemv_R4_W4:
        return go_gemv.template operator()<Q4A16GemvSchedule<
            4, 4, 8, 2, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
            Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
            Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>>();
    case kQ4Direct_R1_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<1, 1, 4, 8>>();
    case kQ4Direct_R2_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<2, 1, 4, 8>>();
    case kQ4Direct_R2_T2_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<2, 2, 4, 8>>();
    case kQ4Direct_R4_T2_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 2, 4, 6>>();
    case kQ4Direct_R4_T4_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 4, 4, 4>>();
    case kQ4Direct_R4_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 1, 4, 6>>();
    case kQ4Direct_R4_T8_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 8, 4, 4>>();
    case kQ4Simt_R4_T1_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 1, 2, 8, 2, Cache::ca, 1>>();
    case kQ4Simt_R4_T2_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 2, 2, 16, 2, Cache::ca, 1>>();
    case kQ4Simt_R4_T3_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 3, 2, 16, 2, Cache::ca, 1>>();
    case kQ4Simt_R4_T4_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 4, 2, 8, 2, Cache::ca, 1>>();

    case kQ4Sliced_16x8_W4:   return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x8_W8:   return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 8, 8, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x16_W2:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x16_W4:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x16_W8:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 16, 8, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x24_W8:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 24, 8, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_16x32_W4:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x8_W4:   return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x16_W4:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x32_W2:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x32_W4:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x64_W2:  return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x16_W4_S1:
        return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 16, 4, 1, Cache::cg, Cache::ca, 2>>();
    case kQ4Sliced_32x32_W4_S1:
        return go_sk.template operator()<Q4A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>>();

    case kQ4Mma_32x32_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<32, 32, 64, 16, 16, 3, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_32x32_K128:
        return go_mma.template operator()<Q4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 2>>();
    case kQ4Mma_32x64_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<32, 64, 64, 16, 32, 3, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_32x128_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<32, 128, 64, 32, 32, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 2>>();
    case kQ4Mma_64x48_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 48, 64, 16, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x64_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x64_K128:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 64, 128, 16, 32, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32, 1>>();
    case kQ4Mma_64x72_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 72, 64, 32, 24, 2, 2, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x80_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 80, 64, 16, 40, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x96_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 96, 64, 32, 16, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x112_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 112, 64, 32, 16, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();
    case kQ4Mma_64x128_K64:
        return go_mma.template operator()<Q4A16MmaSchedule<64, 128, 64, 64, 32, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>>();

    case kQ4TmaPref_32x32_K128:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<32, 32, 32, 8, 3, 0, 1, 16, 4, 1, 128>>();
    case kQ4TmaPref_32x48_K128:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 0, 1, 16, 4, 1, 128>>();
    case kQ4TmaPref_32x64_K64:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 0>>();
    case kQ4TmaPref_64x64_K128:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<64, 64, 32, 16, 2, 0, 1, 16, 4, 1, 128, 1>>();
    case kQ4TmaPref_64x96_K128:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<64, 96, 32, 24, 2, 0, 1, 16, 4, 1, 128, 1>>();
    case kQ4TmaPref_64x128_K64:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 1>>();
    case kQ4TmaPref_128x96_K64:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<128, 96, 64, 24, 2, 0, 1, 16, 4, 1, 64, 1>>();
    case kQ4TmaPref_64x256_K64_R16:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 0, 1, 16, 4, 1, 64, 1>>();
    case kQ4TmaPref_64x256_K64_R64:
        return go_tma.template operator()<Q4A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 0, 1, 64, 4, 1, 64, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q4
