#include "shared/sm12x/linear/fp8_block/fp8_block_a8_tma.cuh"

namespace ninfer::ops::sm12x::fp8_block {

bool dispatch_fp8_block_a8_tma(std::uint32_t id, const Fp8BlockLaunchArgs& a) {
    auto go = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl && !sm12x::occ_probe_active()) {
            launch_fp8_block_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8BlockA8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales,
                                     a.m,           a.k,            a.n,     a.scale_is_bf16};
        with_fp8_block_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_block_a8_tma<S>(ops, out, ep, a.split_partials, a.sched, a.device_id, a.stream, join_pdl);
        });
        return true;
    };
    switch (id) {
    case kFp8BlockA8Tma_32x64_K128_S3:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<32, 64, 32, 32, 3, 2, 1, 1, Fp8BlockPingPong::CrossKt>>();
    case kFp8BlockA8Tma_32x128_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<32, 128, 32, 32, 2, 2, 1, 1, Fp8BlockPingPong::CrossKt>>();
    case kFp8BlockA8Tma_64x32_K128_S3:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<64, 32, 32, 16, 3, 2, 1, 1, Fp8BlockPingPong::CrossKt>>();
    case kFp8BlockA8Tma_64x64_K128_S3:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<64, 64, 32, 32, 3, 2, 1, 1, Fp8BlockPingPong::CrossKt>>();
    case kFp8BlockA8Tma_128x64_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<128, 64, 32, 32, 2, 2, 1, 0, Fp8BlockPingPong::Pipelined>>();
    case kFp8BlockA8Tma_64x128_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<64, 128, 32, 32, 2, 2, 1, 0, Fp8BlockPingPong::Pipelined>>();
    case kFp8BlockA8Tma_128x128_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<128, 128, 64, 32, 2, 1, 2, 4, Fp8BlockPingPong::CrossKt>>();
    case kFp8BlockA8Tma_128x128_K128_S3:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<128, 128, 64, 32, 3, 1, 2, 4, Fp8BlockPingPong::CrossKt>>();
    case kFp8BlockA8Tma_192x96_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<192, 96, 64, 48, 2, 1, 2, 1, Fp8BlockPingPong::Pipelined>>();
    case kFp8BlockA8Tma_128x144_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<128, 144, 64, 48, 2, 1, 2, 1, Fp8BlockPingPong::Pipelined>>();
    case kFp8BlockA8Tma_192x128_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<192, 128, 64, 32, 2, 1, 2, 0, Fp8BlockPingPong::Pipelined>>();
    case kFp8BlockA8Tma_128x192_K128_S2:
        return go.template operator()<
            Fp8BlockA8TmaSchedule<128, 192, 64, 32, 2, 1, 2, 0, Fp8BlockPingPong::Pipelined>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
