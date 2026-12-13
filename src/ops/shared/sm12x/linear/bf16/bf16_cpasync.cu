#include "shared/sm12x/linear/bf16/bf16_cpasync_mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_cpasync(std::uint32_t id, const Bf16LaunchArgs& a) {
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            launch_bf16_cpasync_mma<Spec>(a.x, a.w, out, ep, a.split_partials, a.sched, a.m, a.k,
                                          a.n, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16CpAsync_32x16_K64: return go.template operator()<kSpecCpAsync_32x16_K64>();
    case kBf16CpAsync_32x32_K128: return go.template operator()<kSpecCpAsync_32x32_K128>();
    case kBf16CpAsync_32x32_K192: return go.template operator()<kSpecCpAsync_32x32_K192>();
    case kBf16CpAsync_32x64_K256: return go.template operator()<kSpecCpAsync_32x64_K256>();
    case kBf16CpAsync_64x32_K64: return go.template operator()<kSpecCpAsync_64x32_K64>();
    case kBf16CpAsync_64x64_K64: return go.template operator()<kSpecCpAsync_64x64_K64>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
