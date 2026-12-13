#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

namespace ninfer::ops::sm12x::fp8_row {

bool dispatch_fp8_row_a8_mma(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    auto go = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a8_mma<S>(ops, out, ep, a.device_id, a.stream, Fp8IdentityRows{}, join_pdl);
        });
        return true;
    };
    switch (id) {
    case kFp8RowA8Mma_T32_R64_K64:
        return go.template operator()<Fp8A8MmaSchedule<32, 64, 64, 1, 2, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    case kFp8RowA8Mma_T32_R64_K128:
        return go.template operator()<Fp8A8MmaSchedule<32, 64, 128, 1, 2, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    case kFp8RowA8Mma_T64_R128_K128:
        return go.template operator()<Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    case kFp8RowA8Mma_T128_R128_K128:
        return go.template operator()<Fp8A8MmaSchedule<128, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
