#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"
#include "shared/sm12x/linear/bf16/bf16_tma_mma.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_tma_regb_persist(std::uint32_t id, const Bf16LaunchArgs& a) {
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            launch_bf16_tma_mma<Spec>(a.x, a.w, out, ep, a.split_partials, a.sched, a.m, a.k, a.n,
                                      a.sm_count, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16TmaRegB_64x64_K64: return go.template operator()<kSpecTmaRegB_64x64_K64>();
    case kBf16TmaRegB_64x128_K64: return go.template operator()<kSpecTmaRegB_64x128_K64>();
    case kBf16TmaRegB_128x64_K64: return go.template operator()<kSpecTmaRegB_128x64_K64>();
    case kBf16TmaRegB_128x128_K64: return go.template operator()<kSpecTmaRegB_128x128_K64>();
    case kBf16PersistTma_64x128_K64: return go.template operator()<kSpecPersistTma_64x128_K64>();
    case kBf16PersistTma_128x128_K64: return go.template operator()<kSpecPersistTma_128x128_K64>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
