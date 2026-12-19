#include "shared/sm12x/linear/fp8_common/native_raster.h"
#include "shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"

namespace ninfer::ops::sm12x::fp8_block {

using namespace ninfer::ops::sm12x::fp8_native;

template <class S>
struct RegisterWeights : S {
    static constexpr bool kRegisterWeights = true;
};

bool dispatch_fp8_block_a16(std::uint32_t id, const Fp8BlockLaunchArgs& a) {
    const Fp8BlockA16Operands<> ops{a.x, a.codes, a.scales, a.m, a.k, a.n, a.scale_is_bf16};
    auto go_simt = [&]<class S>() {
        with_fp8_block_output_epilogue(a, [&](auto out, auto ep) {
            launch_native_fp8_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_fp8_block_output_epilogue(a, [&](auto out, auto ep) {
            if constexpr (std::is_same_v<decltype(out), ContiguousBf16Output> &&
                          std::is_same_v<decltype(ep), IdentityEpilogue>) {
                using Fixed = NativeFp8ScheduleInstance<S, 4096>;
                if (a.k == Fixed::kStaticK) {
                    return launch_native_fp8_a16_sliced_k<Fixed>(ops, out, ep, a.device_id, a.stream);
                }
            }
            launch_native_fp8_a16_sliced_k<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    auto go_mma = [&]<class S>() {
        static_assert(S::kRasterGroupRows == row_group(
            QType::FP8_E4M3FN_BLOCK128X128_FP32, S::kBlockRows, S::kBlockTokens, false));
        with_fp8_block_output_epilogue(a, [&](auto out, auto ep) {
            launch_native_fp8_a16_mma<RegisterWeights<S>>(ops, out, ep, a.device_id, a.stream);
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
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
