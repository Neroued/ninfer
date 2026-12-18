#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"
#include "shared/sm12x/linear/bf16/bf16_sliced_k.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_sliced_k(std::uint32_t id, const Bf16LaunchArgs& a) {
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            auto sched = a.sched;
            if constexpr (Spec.tile.n == 64) {
                sched.k_phase_stride = 7;
            } else if (sched.k_phase_stride == 0) {
                sched.k_phase_stride = 3;
            }
            launch_bf16_sliced_k_mma<Spec>(a.x, a.w, out, ep, sched, a.m, a.k, a.n, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16Sliced_16x8_KW16: return go.template operator()<kSpecSliced_16x8_KW16>();
    case kBf16Sliced_16x8_KW8: return go.template operator()<kSpecSliced_16x8_KW8>();
    case kBf16Sliced_16x16_KW4: return go.template operator()<kSpecSliced_16x16_KW4>();
    case kBf16Sliced_16x16_KW4_K64: return go.template operator()<kSpecSliced_16x16_KW4_K64>();
    case kBf16Sliced_16x16_KW8: return go.template operator()<kSpecSliced_16x16_KW8>();
    case kBf16Sliced_16x32_KW8: return go.template operator()<kSpecSliced_16x32_KW8>();
    case kBf16Sliced_32x8_KW4: return go.template operator()<kSpecSliced_32x8_KW4>();
    case kBf16Sliced_32x16_KW4: return go.template operator()<kSpecSliced_32x16_KW4>();
    case kBf16Sliced_32x32_KW4: return go.template operator()<kSpecSliced_32x32_KW4>();
    case kBf16Sliced_32x64_KW8: return go.template operator()<kSpecSliced_32x64_KW8>();
    case kBf16Sliced_64x32_KW8: return go.template operator()<kSpecSliced_64x32_KW8>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
