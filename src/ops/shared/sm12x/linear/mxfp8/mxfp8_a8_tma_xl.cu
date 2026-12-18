#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma_k64.cuh"

namespace ninfer::ops::sm12x::mxfp8 {

bool dispatch_mxfp8_a8_tma_xl(std::uint32_t id, const Mxfp8LaunchArgs& a) {
    auto go = [&]<class S>() {
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mxfp8_a8_tma<S>(ops, out, ep, a.split_partials, a.sched, a.device_id, a.stream,
                                   Fp8IdentityRows{}, !a.a8_prequantized);
        });
        return true;
    };
    auto go_k64 = [&]<class S>() {
        if (!a.a8_prequantized) {
            launch_mxfp8_a8_quantize_bf16(a.x, a.k, a.n, a.a8_ws, a.stream);
        }
        const Mxfp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_mxfp8_output_epilogue(a, [&](auto out, auto ep) {
            launch_mxfp8_a8_tma_k64<S>(ops, out, ep, a.split_partials, a.sched, a.device_id,
                                       a.stream, Fp8IdentityRows{}, !a.a8_prequantized);
        });
        return true;
    };
    switch (id) {
    case kMxfp8A8Tma_128x128_K128_S3_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 128, 128, 64, 32, 3, 1, 4, false, 2, 0, true>>();
    case kMxfp8A8Tma_256x96_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<256, 96, 128, 64, 48, 2, 1, 4, false, 1, 0, true>>();
    case kMxfp8A8Tma_96x256_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<96, 256, 128, 48, 64, 2, 1, 8, false, 1, 0, true>>();
    case kMxfp8A8Tma_192x128_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<192, 128, 128, 48, 64, 2, 1, 4, false, 1, 0, true>>();
    case kMxfp8A8Tma_128x192_K128_S2_LDG:
        return go.template operator()<Mxfp8A8TmaSchedule<128, 192, 128, 64, 48, 2, 1, 8, false, 1, 0, true>>();
    case kMxfp8A8Tma_128x256_K64_S3:
        return go_k64.template operator()<Mxfp8A8TmaK64Schedule<128, 256, 64, 64, 3, 1, 8>>();
    case kMxfp8A8Tma_256x128_K64_S3:
        return go_k64.template operator()<Mxfp8A8TmaK64Schedule<256, 128, 64, 64, 3, 1, 4>>();
    case kMxfp8A8Tma_96x128_K64_S3:
        return go_k64.template operator()<Mxfp8A8TmaK64Schedule<96, 128, 48, 32, 3, 1, 8>>();
    case kMxfp8A8Tma_128x128_K64_S3:
        return go_k64.template operator()<Mxfp8A8TmaK64Schedule<128, 128, 32, 64, 3, 1, 8>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
