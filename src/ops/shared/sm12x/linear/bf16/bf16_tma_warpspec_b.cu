#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"
#include "shared/sm12x/linear/bf16/bf16_tma_mma.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_tma_warpspec_a(std::uint32_t id, const Bf16LaunchArgs& a);

bool dispatch_bf16_tma_warpspec(std::uint32_t id, const Bf16LaunchArgs& a) {
    if (dispatch_bf16_tma_warpspec_a(id, a)) { return true; }
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            launch_bf16_tma_mma<Spec>(a.x, a.w, out, ep, a.split_partials, a.sched, a.m, a.k, a.n,
                                      a.sm_count, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16Tma_64x96_K64: return go.template operator()<kSpecTma_64x96_K64>();
    case kBf16Tma_64x128_K64: return go.template operator()<kSpecTma_64x128_K64>();
    case kBf16Tma_128x64_K64_S2: return go.template operator()<kSpecTma_128x64_K64_S2>();
    case kBf16Tma_128x64_K128: return go.template operator()<kSpecTma_128x64_K128>();
    case kBf16Tma_128x128_K64: return go.template operator()<kSpecTma_128x128_K64>();
    case kBf16Tma_160x128_K64: return go.template operator()<kSpecTma_160x128_K64>();
    case kBf16Tma_128x208_K64: return go.template operator()<kSpecTma_128x208_K64>();
    case kBf16Tma_256x128_K64: return go.template operator()<kSpecTma_256x128_K64>();
    case kBf16Tma_128x256_K64: return go.template operator()<kSpecTma_128x256_K64>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
