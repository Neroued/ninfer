#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

namespace ninfer::ops::sm12x::fp8_row {

bool dispatch_fp8_row_swiglu(std::uint32_t id, const Fp8RowLaunchArgs& a, float clamp_limit,
                             const SwiGluPacketDesc* pkt) {
    if (pkt != nullptr && pkt->kind != SwiGluPacketKind::None) { return false; }
    const std::int32_t half_rows = a.m / 2;
    const ContiguousBf16Output bf16_out{a.out, half_rows};
    const Fp8A16Operands ops16{a.x, a.codes, a.scales, a.m, a.k, a.n};

    auto go_gemv = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_gemv<S>(ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                   a.stream, SwiGluBranchRows<S::kRowsPerWarp / 2>{});
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_simt<S>(ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                   a.stream, SwiGluBranchRows<S::kRowsPerWarp / 2>{});
        });
        return true;
    };
    auto go_sliced = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_sliced_k_mma<S>(ops16, bf16_out, SwiGluPairEpilogue<decltype(prod)>{prod},
                                           a.device_id, a.stream, SwiGluBranchRows<S::kBlockRows / 2>{});
        });
        return true;
    };
    auto go_a16_mma = [&]<class S>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a16_mma<S>(ops16, bf16_out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod},
                                  a.device_id, a.stream, SwiGluRowMajorMmaRows<S>{});
        });
        return true;
    };
    auto go_a8_mma = [&]<class S>() {
        if (!a.a8_prequantized) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a8_mma<S>(ops8, bf16_out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod},
                                 a.device_id, a.stream, SwiGluTokenMajorMmaRows<S>{});
        });
        return true;
    };
    auto go_a8_tma = [&]<class S>() {
        if (!a.a8_prequantized) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops8{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_fp8_a8_tma_mma<S>(ops8, bf16_out, SwiGluTokenMajorMmaEpilogue<decltype(prod)>{prod},
                                     a.device_id, a.stream, a.a8_ws.partials, a.sm_count,
                                     SwiGluTokenMajorMmaRows<S>{}, static_cast<int>(a.raster.order),
                                     std::max<int>(1, a.raster.group_size), !a.a8_prequantized);
        });
        return true;
    };

    using Tma64x128S3  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
    using Tma128x128S3 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>;
    using Tma128x256S2 = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>;
    using Tma192x128S2 = Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>;
    using Tma256x128S2 = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;

    switch (id) {
    case kFp8RowA16Gemv_W8_R2_V8:
        return go_gemv.template operator()<Fp8A16GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>>();
    case kFp8RowA16Gemv_W4_R4_V16:
        return go_gemv.template operator()<Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 1>>();
    case kFp8RowA16Gemv_W4_R2_V8:
        return go_gemv.template operator()<Fp8A16GemvSchedule<4, 2, 8, 4, Fp8CodeCache::Default, 2, 2>>();
    case kFp8RowA16Gemv_W2_R2_V8:
        return go_gemv.template operator()<Fp8A16GemvSchedule<2, 2, 8, 4, Fp8CodeCache::Default, 2, 4>>();

    case kFp8RowA16Simt_T2_W4:
        return go_simt.template operator()<Fp8A16SimtSchedule<
            4, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked, Fp8CodeCache::Default, 1,
            Fp8SimtBlockOrder::RowsContiguous, 1>>();
    case kFp8RowA16Simt_T4_W4:
        return go_simt.template operator()<Fp8A16SimtSchedule<
            4, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked, Fp8CodeCache::Default, 1,
            Fp8SimtBlockOrder::RowsContiguous, 1>>();

    case kFp8RowA16Sliced_T8_KW4:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<4, 8, 1>>();
    case kFp8RowA16Sliced_T8_KW8:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<8, 8, 2>>();
    case kFp8RowA16Sliced_T8_KW16:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<16, 8, 1>>();
    case kFp8RowA16Sliced_T16_KW2:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<
            2, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>>();
    case kFp8RowA16Sliced_T16_KW4:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<
            4, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>>();
    case kFp8RowA16Sliced_T16_KW8:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<
            8, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>>();
    case kFp8RowA16Sliced_T32_KW4:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<
            4, 32, 2, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 2>>();
    case kFp8RowA16Sliced_T32_KW8:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<8, 32, 2>>();
    case kFp8RowA16Sliced_T64_KW2:
        return go_sliced.template operator()<Fp8A16SlicedKMmaSchedule<2, 64, 2>>();

    case kFp8RowA16Mma_32x32_K64:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<32, 32, 64, 16, 16, 2, 2>>();
    case kFp8RowA16Mma_32x64_K128:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>();
    case kFp8RowA16Mma_64x32_K128:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>>();
    case kFp8RowA16Mma_64x64_K64:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>();
    case kFp8RowA16Mma_64x64_K128:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>();
    case kFp8RowA16Mma_64x96_K64:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>();
    case kFp8RowA16Mma_64x96_K128:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>();
    case kFp8RowA16Mma_64x128_K64:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
    case kFp8RowA16Mma_128x64_K64:
        return go_a16_mma.template operator()<Fp8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>();

    case kFp8RowA8Mma_T32_R64_K64:
        return go_a8_mma.template operator()<Fp8A8MmaSchedule<32, 64, 64, 1, 2, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    case kFp8RowA8Mma_T32_R64_K128:
        return go_a8_mma.template operator()<Fp8A8MmaSchedule<32, 64, 128, 1, 2, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    case kFp8RowA8Mma_T64_R128_K128:
        return go_a8_mma.template operator()<Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    case kFp8RowA8Mma_T128_R128_K128:
        return go_a8_mma.template operator()<Fp8A8MmaSchedule<128, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();

    case kFp8RowA8Tma_T32_R64_K128:
        return go_a8_tma.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>>();
    case kFp8RowA8Tma_T64_R128_K128_S2:
        return go_a8_tma.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 1>>();
    case kFp8RowA8Tma_T64_R128_K128_S3:
        return go_a8_tma.template operator()<Tma64x128S3>();
    case kFp8RowA8Tma_T64_R256_K128:
        return go_a8_tma.template operator()<Fp8A8TmaMmaSchedule<64, 256, 128, 2, 4, 2, 1>>();
    case kFp8RowA8Tma_T96_R256_K128:
        return go_a8_tma.template operator()<Fp8A8TmaMmaSchedule<96, 256, 128, 3, 4, 2, 1>>();
    case kFp8RowA8Tma_T128_R128_K128:
        return go_a8_tma.template operator()<Tma128x128S3>();
    case kFp8RowA8Tma_T128_R256_K128:
        return go_a8_tma.template operator()<Tma128x256S2>();
    case kFp8RowA8Tma_T192_R128_K128:
        return go_a8_tma.template operator()<Tma192x128S2>();
    case kFp8RowA8Tma_T256_R128_K128:
        return go_a8_tma.template operator()<Tma256x128S2>();
    case kFp8RowA8Tma_T64_R128_SK:
        return go_a8_tma.template operator()<Fp8A8TmaSplitKSchedule<Tma64x128S3, 170, 4, 4>>();
    case kFp8RowA8Tma_T128_R128_SK:
        return go_a8_tma.template operator()<Fp8A8TmaSplitKSchedule<Tma128x128S3, 170, 4, 4>>();
    case kFp8RowA8Tma_T128_R256_SK:
        return go_a8_tma.template operator()<Fp8A8TmaSplitKSchedule<Tma128x256S2, 170, 4, 8>>();
    case kFp8RowA8Tma_T192_R128_SK:
        return go_a8_tma.template operator()<Fp8A8TmaSplitKSchedule<Tma192x128S2, 170, 4, 4>>();
    case kFp8RowA8Tma_T256_R128_SK:
        return go_a8_tma.template operator()<Fp8A8TmaSplitKSchedule<Tma256x128S2, 170, 4, 4>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
