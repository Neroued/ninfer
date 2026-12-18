#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/bf16/bf16_tma_mma.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_swiglu_tma_b(std::uint32_t id, const Bf16LaunchArgs& a, float clamp_limit) {
    const int half_rows = a.m / 2;
    const ContiguousBf16Output out{a.out, half_rows};
    auto go = [&]<GemmKernelSpec Spec>() {
        with_swiglu_product(a.bias, half_rows, clamp_limit, [&](auto prod) {
            launch_bf16_tma_mma<Spec, true>(
                a.x, a.w, out, SwiGluRowMajorMmaEpilogue<decltype(prod)>{prod}, a.split_partials, a.sched,
                a.m, a.k, a.n, a.sm_count, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16Tma_128x128_K64:        return go.template operator()<kSpecTma_128x128_K64>();
    case kBf16Tma_160x128_K64:        return go.template operator()<kSpecTma_160x128_K64>();
    case kBf16Tma_128x208_K64:        return go.template operator()<kSpecTma_128x208_K64>();
    case kBf16Tma_256x128_K64:        return go.template operator()<kSpecTma_256x128_K64>();
    case kBf16Tma_128x256_K64:        return go.template operator()<kSpecTma_128x256_K64>();
    case kBf16TmaRegB_64x64_K64:      return go.template operator()<kSpecTmaRegB_64x64_K64>();
    case kBf16TmaRegB_64x128_K64:     return go.template operator()<kSpecTmaRegB_64x128_K64>();
    case kBf16TmaRegB_128x64_K64:     return go.template operator()<kSpecTmaRegB_128x64_K64>();
    case kBf16TmaRegB_128x128_K64:    return go.template operator()<kSpecTmaRegB_128x128_K64>();
    case kBf16PersistTma_64x128_K64:  return go.template operator()<kSpecPersistTma_64x128_K64>();
    case kBf16PersistTma_128x128_K64: return go.template operator()<kSpecPersistTma_128x128_K64>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
