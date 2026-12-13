#include "shared/sm12x/linear/fp8_block/fp8_block_a16_tma.cuh"

namespace ninfer::ops::sm12x::fp8_block {

bool dispatch_fp8_block_tma(std::uint32_t id, const Fp8BlockLaunchArgs& a) {
    const Fp8BlockA16Operands<> ops{a.x, a.codes, a.scales, a.m, a.k, a.n, a.scale_is_bf16};
    auto go = [&]<class S>() {
        with_fp8_block_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_block_a16_tma<S>(ops, out, make_cta_warp_store<true>(ep), a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kFp8BlockTma_64x64_K128_RG8:
        return go.template operator()<Fp8BlockA16TmaSchedule<64, 64, 128, 32, 32, 2, 8>>();
    case kFp8BlockTma_128x64_K128_RG8:
        return go.template operator()<Fp8BlockA16TmaSchedule<128, 64, 128, 32, 32, 2, 8>>();
    case kFp8BlockTma_128x128_K64_S3:
        return go.template operator()<Fp8BlockA16TmaSchedule<128, 128, 64, 16, 128, 3, 8>>();
    case kFp8BlockTma_128x128_K128_RG2:
        return go.template operator()<Fp8BlockA16TmaSchedule<128, 128, 128, 32, 64, 2, 2>>();
    case kFp8BlockTma_128x128_K128_RG8:
        return go.template operator()<Fp8BlockA16TmaSchedule<128, 128, 128, 32, 64, 2, 8>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_block
