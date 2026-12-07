#include "ops/shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

bool dispatch_mxfp8_a8_tma(std::uint32_t id, const Mxfp8LaunchArgs& a) {
    auto go = [&]<class S>() {
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            if ((a.m & 15) == 0) {
                launch_mxfp8_a8_tma<S>(ops, out, make_warp_fragment_store<true, true>(ep), a.stream);
            } else {
                launch_mxfp8_a8_tma<S>(ops, out, ep, a.stream);
            }
        });
        return true;
    };
    switch (id) {
    case kMxfp8A8Tma_16x64_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<16, 64, 256, 16, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_32x32_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<32, 32, 256, 16, 16, 2, 1, 2, false, 2>>();
    case kMxfp8A8Tma_32x128_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<32, 128, 256, 16, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_48x64_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<48, 64, 256, 16, 32, 2, 1, 2>>();
    case kMxfp8A8Tma_64x64_K128_S2:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 64, 128, 32, 16, 2, 1, 2, false, 2>>();
    case kMxfp8A8Tma_64x64_K128_S3:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 64, 128, 32, 16, 3>>();
    case kMxfp8A8Tma_64x64_K256:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 64, 256, 16, 32, 2, 1, 2, true>>();
    case kMxfp8A8Tma_64x128_K128_S3:
        return go.template operator()<Mxfp8A8TmaSchedule<64, 128, 128, 32, 32, 3, 1, 8, true>>();
    case kMxfp8A8Tma_128x64_K128_S3:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 64, 128, 64, 16, 3, 1, 2, true, 2>>();
    case kMxfp8A8Tma_128x128_K128_S2:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2, 1, 2, true, 2>>();
    case kMxfp8A8Tma_128x128_K128_RG8:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 2, 1, 8, false>>();
    case kMxfp8A8Tma_128x192_K128:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 192, 128, 64, 48, 2, 1, 8, true, 1>>();
    case kMxfp8A8Tma_192x128_K128_RG2:
        return go.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 2, true, 1>>();
    case kMxfp8A8Tma_192x128_K128_RG8:
        return go.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 8, true, 1>>();
    case kMxfp8A8Tma_192x128_K128_RG4:
        return go.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 4, true, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
