#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

namespace ninfer::ops::sm12x::fp8_row {

bool dispatch_fp8_row_a16_small(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    const Fp8A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n};
    auto go_gemv = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_gemv<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_split_k_gemv = [&]<int Rows, int KWarps, int Values>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_split_k_gemv<Rows, KWarps, Values>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_sliced = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_sliced_k_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA16Gemv_W8_R2_V8:
        return go_gemv.template operator()<Fp8A16GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>>();
    case kFp8RowA16Gemv_W4_R4_V16:
        return go_gemv.template operator()<Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 1>>();
    case kFp8RowA16Gemv_W4_R2_V8:
        return go_gemv.template operator()<Fp8A16GemvSchedule<4, 2, 8, 4, Fp8CodeCache::Default, 2, 2>>();
    case kFp8RowA16Gemv_W2_R2_V8:
        return go_gemv.template operator()<Fp8A16GemvSchedule<2, 2, 8, 4, Fp8CodeCache::Default, 2, 4>>();
    case kFp8RowA16SplitKGemv_R4_KW4_V8:
        return go_split_k_gemv.template operator()<4, 4, 8>();
    case kFp8RowA16SplitKGemv_R4_KW2_V16:
        return go_split_k_gemv.template operator()<4, 2, 16>();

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
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
