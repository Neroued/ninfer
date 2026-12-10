#include "ops/shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "ops/shared/sm12x/linear/q5/q5_a16_tma_prefetch.cuh"
#include "ops/shared/sm12x/linear/q5/q5_gemv_launch.cuh"
#include "ops/shared/sm12x/linear/q5/q5_mma_launch.cuh"
#include "ops/shared/sm12x/linear/q5/q5_pool.cuh"
#include "ops/shared/sm12x/linear/q5/q5_simt_launch.cuh"
#include "ops/shared/sm12x/linear/q5/q5_sliced_k_launch.cuh"
#include "ops/shared/sm12x/linear/row_split/row_split_direct_simt.cuh"

namespace ninfer::ops::sm12x::q5 {

bool dispatch_q5_swiglu(std::uint32_t id, const Q5LaunchArgs& a, float clamp_limit) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    const int half_rows = a.rows / 2;
    const ContiguousBf16Output out{a.out, half_rows};

    auto go_gemv = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q5_a16_gemv<S, false, false, false, true>(
                ops, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_reg_direct = [&]<class S>() {
        validate_q5_operands(ops);
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            row_split::launch_row_split_direct_simt<row_split::Q5DirectTraits, S, true>(
                ops.x, ops.codes, ops.high, ops.scales, ops.rows, ops.k, ops.tokens, ops.padded_k,
                out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q5_a16_direct_simt<S, false, false, false, true>(
                ops, out, SwiGluPairEpilogue<decltype(prod)>{prod}, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            const SwiGluSlicedKRows<S::kBlockRows> row_policy{half_rows};
            launch_q5_a16_sliced_k_mma<S>(
                ops, out, SwiGluSlicedKFragmentEpilogue<decltype(prod)>{prod}, a.stream,
                row_policy);
        });
        return true;
    };
    auto go_mma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q5_a16_mma<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.stream, a.raster);
        });
        return true;
    };
    auto go_tma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_q5_a16_tma_prefetch<S, true>(
                ops, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, nullptr, a.sched,
                a.stream);
        });
        return true;
    };

    switch (id) {
    case kQ5Gemv_R16_W1: {
        using Staged = Q5A16GemvSchedule<16, 1, 16, 2, Cache::ca, 1, true, 0>;
        using Direct = Q5A16GemvSchedule<16, 1, 16, 2, Cache::ca, 1, false, 0>;
        if (static_cast<std::size_t>(a.k) * 2 + Staged::kSharedBytes <= 99 * 1024) {
            return go_gemv.template operator()<Staged>();
        }
        return go_gemv.template operator()<Direct>();
    }
    case kQ5Direct_R2_T4_W2: return go_direct.template operator()<Q5A16DirectSimtSchedule<2, 4, 2, 8, 4>>();
    case kQ5Direct_R2_T4_W4: return go_direct.template operator()<Q5A16DirectSimtSchedule<2, 4, 4, 4, 4>>();
    case kQ5Direct_R2_T1_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<2, 1, 4, 8>>();
    case kQ5Direct_R4_T2_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 2, 4, 6>>();
    case kQ5Direct_R4_T4_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 4, 4, 4>>();
    case kQ5Direct_R4_T1_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 1, 4, 6>>();
    case kQ5Direct_R4_T8_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 8, 4, 4>>();

    case kQ5Sliced_16x8_W4:     return go_sk.template operator()<Q5A16SlicedKMmaSchedule<16, 8, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x16_W2:    return go_sk.template operator()<Q5A16SlicedKMmaSchedule<16, 16, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x16_W4:    return go_sk.template operator()<Q5A16SlicedKMmaSchedule<16, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x24_W4:    return go_sk.template operator()<Q5A16SlicedKMmaSchedule<16, 24, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_16x32_W4:    return go_sk.template operator()<Q5A16SlicedKMmaSchedule<16, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x16_W4:    return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 16, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x24_W4_PW: return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 24, 4, 2, Cache::cg, Cache::ca, 2, 0, 24, Q5SlicedKReduction::Pairwise>>();
    case kQ5Sliced_32x32_W2:    return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 32, 2, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x32_W4_S1: return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x32_W4_S2: return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 32, 4, 2, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x64_W2_S1: return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 64, 2, 1, Cache::cg, Cache::ca, 2>>();
    case kQ5Sliced_32x64_W2_S2: return go_sk.template operator()<Q5A16SlicedKMmaSchedule<32, 64, 2, 2, Cache::cg, Cache::ca, 2>>();

    case kQ5Mma_32x32_K64:
        return go_mma.template operator()<Q5A16MmaSchedule<32, 32, 64, 16, 16, 2, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32>>();
    case kQ5Mma_32x32_K128:
        return go_mma.template operator()<Q5A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32, 2>>();
    case kQ5Mma_32x128_K64:
        return go_mma.template operator()<Q5A16MmaSchedule<32, 128, 64, 16, 32, 2, 2, Q5MmaFragmentPipeline::PingPong, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32>>();
    case kQ5Mma_64x96_K128:
        return go_mma.template operator()<Q5A16MmaSchedule<64, 96, 128, 32, 32, 1, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32, 1>>();
    case kQ5Mma_64x128_K64:
        return go_mma.template operator()<Q5A16MmaSchedule<64, 128, 64, 64, 32, 2, 2, Q5MmaFragmentPipeline::Serial, Cache::cg, Cache::cg, Q5ScaleLoad::Pair32>>();

    case kQ5TmaPref_32x32_K128:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<32, 32, 32, 8, 3, 0, 1, 16, 4, 1, 128>>();
    case kQ5TmaPref_32x48_K128:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 0, 1, 16, 4, 1, 128>>();
    case kQ5TmaPref_32x64_K64:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 0>>();
    case kQ5TmaPref_64x64_K128:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<64, 64, 32, 16, 2, 0, 1, 16, 4, 1, 128, 1>>();
    case kQ5TmaPref_64x96_K128:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<64, 96, 32, 24, 2, 0, 1, 16, 4, 1, 128, 1>>();
    case kQ5TmaPref_64x128_K64:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 0, 1>>();
    case kQ5TmaPref_128x96_K64:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<128, 96, 64, 24, 2, 0, 1, 16, 4, 1, 64, 1>>();
    case kQ5TmaPref_64x256_K64_R16:
        return go_tma.template operator()<Q5A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 0, 1, 16, 4, 1, 64, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q5
