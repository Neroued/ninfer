#include "shared/sm12x/linear/fp8_common/native_a16.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

using namespace ninfer::ops::sm12x::fp8_native;

bool dispatch_mxfp8_a16(std::uint32_t id, const Mxfp8LaunchArgs& a) {
    const Mxfp8A16Operands<> ops{a.x, a.codes, a.scales, a.m, a.k, a.n};
    auto go_simt = [&]<class S>() {
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_native_fp8_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_sk = [&]<class S>() {
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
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
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_native_fp8_a16_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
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
        return go_mma.template operator()<NativeFp8MmaSchedule<32, 8, 128, 16, 8, 2>>();
    case kMxfp8A16Mma_32x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>>();
    case kMxfp8A16Mma_64x16_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 16, 128, 32, 8, 3>>();
    case kMxfp8A16Mma_64x32_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 32, 128, 32, 16, 2>>();
    case kMxfp8A16Mma_64x64_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>>();
    case kMxfp8A16Mma_64x128_K128:
        return go_mma.template operator()<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
