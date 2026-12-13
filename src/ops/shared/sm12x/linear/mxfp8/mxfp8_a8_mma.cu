#include "shared/sm12x/linear/mxfp8/mxfp8_a8.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

bool dispatch_mxfp8_a8_mma(std::uint32_t id, const Mxfp8LaunchArgs& a) {
    auto go = [&]<class S>() {
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mxfp8_a8_mma<S>(ops, out, ep, a.device_id, a.stream, Fp8IdentityRows{}, !a.a8_prequantized);
        });
        return true;
    };
    switch (id) {
    case kMxfp8A8Mma_32x8_K128:
        return go.template operator()<NativeFp8MmaSchedule<32, 8, 128, 16, 8, 2>>();
    case kMxfp8A8Mma_32x32_K128:
        return go.template operator()<NativeFp8MmaSchedule<32, 32, 128, 16, 16, 2>>();
    case kMxfp8A8Mma_64x64_K128:
        return go.template operator()<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>>();
    case kMxfp8A8Mma_64x128_K128:
        return go.template operator()<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>>();
    case kMxfp8A8Mma_128x128_K128:
        return go.template operator()<NativeFp8MmaSchedule<128, 128, 128, 64, 32, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
