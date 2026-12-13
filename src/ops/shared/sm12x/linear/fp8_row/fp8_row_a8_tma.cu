#include "shared/sm12x/linear/fp8_row/fp8_template_launch.cuh"

namespace ninfer::ops::sm12x::fp8_row {

bool dispatch_fp8_row_a8_tma(std::uint32_t id, const Fp8RowLaunchArgs& a) {
    auto go_sched = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a8_tma_mma_scheduled<S>(ops, a.sched, out, ep, a.device_id, a.stream, a.a8_ws.partials,
                                               join_pdl);
        });
        return true;
    };
    auto go_legacy_sk = [&]<class S>() {
        const bool join_pdl = !a.a8_prequantized;
        if (join_pdl) {
            launch_fp8_a8_quantize(a.x, a.n, a.k, a.a8_ws, a.stream);
        }
        const Fp8A8Operands ops{a.a8_ws.codes, a.a8_ws.scales, a.codes, a.scales, a.m, a.k, a.n};
        with_fp8_row_output_epilogue(a, [&](auto out, auto ep) {
            launch_fp8_a8_tma_mma<S>(ops, out, ep, a.device_id, a.stream, a.a8_ws.partials, a.sm_count,
                                     Fp8IdentityRows{}, static_cast<int>(a.raster.order),
                                     std::max<int>(1, a.raster.group_size), join_pdl);
        });
        return true;
    };
    using Tma64x128S3  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
    using Tma128x128S3 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>;
    using Tma128x256S2 = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>;
    using Tma192x128S2 = Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>;
    using Tma256x128S2 = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;
    switch (id) {
    case kFp8RowA8Tma_T32_R64_K128:
        return go_sched.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>>();
    case kFp8RowA8Tma_T64_R128_K128_S2:
        return go_sched.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 1>>();
    case kFp8RowA8Tma_T64_R128_K128_S3:
        return go_sched.template operator()<Tma64x128S3>();
    case kFp8RowA8Tma_T64_R256_K128:
        return go_sched.template operator()<Fp8A8TmaMmaSchedule<64, 256, 128, 2, 4, 2, 1>>();
    case kFp8RowA8Tma_T96_R256_K128:
        return go_sched.template operator()<Fp8A8TmaMmaSchedule<96, 256, 128, 3, 4, 2, 1>>();
    case kFp8RowA8Tma_T128_R128_K128:
        return go_sched.template operator()<Tma128x128S3>();
    case kFp8RowA8Tma_T128_R256_K128:
        return go_sched.template operator()<Tma128x256S2>();
    case kFp8RowA8Tma_T192_R128_K128:
        return go_sched.template operator()<Tma192x128S2>();
    case kFp8RowA8Tma_T256_R128_K128:
        return go_sched.template operator()<Tma256x128S2>();
    // Legacy _SK IDs: runtime sm_count passed as wave_ctas (1 is only a compile-time enable flag).
    case kFp8RowA8Tma_T64_R128_SK:
        return go_legacy_sk.template operator()<Fp8A8TmaSplitKSchedule<Tma64x128S3, 1, 4, 4>>();
    case kFp8RowA8Tma_T128_R128_SK:
        return go_legacy_sk.template operator()<Fp8A8TmaSplitKSchedule<Tma128x128S3, 1, 4, 4>>();
    case kFp8RowA8Tma_T128_R256_SK:
        return go_legacy_sk.template operator()<Fp8A8TmaSplitKSchedule<Tma128x256S2, 1, 4, 8>>();
    case kFp8RowA8Tma_T192_R128_SK:
        return go_legacy_sk.template operator()<Fp8A8TmaSplitKSchedule<Tma192x128S2, 1, 4, 4>>();
    case kFp8RowA8Tma_T256_R128_SK:
        return go_legacy_sk.template operator()<Fp8A8TmaSplitKSchedule<Tma256x128S2, 1, 4, 4>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
