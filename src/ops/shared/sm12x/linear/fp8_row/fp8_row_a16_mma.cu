#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

namespace ninfer::ops::sm12x::fp8_row {

bool dispatch_fp8_row_a16_mma(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    const Fp8A16Operands ops{a.x, a.codes, a.scales, a.m, a.k, a.n};
    auto go = [&]<class S>() {
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a16_mma<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA16Mma_32x32_K64:
        return go.template operator()<Fp8A16MmaSchedule<32, 32, 64, 16, 16, 2, 2>>();
    case kFp8RowA16Mma_32x64_K128:
        return go.template operator()<Fp8A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>();
    case kFp8RowA16Mma_64x32_K128:
        return go.template operator()<Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>>();
    case kFp8RowA16Mma_64x64_K64:
        return go.template operator()<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>();
    case kFp8RowA16Mma_64x64_K128:
        return go.template operator()<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>();
    case kFp8RowA16Mma_64x96_K64:
        return go.template operator()<Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>();
    case kFp8RowA16Mma_64x96_K128:
        return go.template operator()<Fp8A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>();
    case kFp8RowA16Mma_64x128_K64:
        return go.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
    case kFp8RowA16Mma_128x64_K64:
        return go.template operator()<Fp8A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
