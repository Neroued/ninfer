#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"
#include "shared/sm12x/linear/bf16/bf16_gemv.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_gemv(std::uint32_t id, const Bf16LaunchArgs& a) {
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            launch_bf16_gemv_simt<Spec>(a.x, a.w, out, ep, a.m, a.k, a.n,
                                        a.sched.k_phase_stride > 0 ? a.sched.k_phase_stride : 4,
                                        a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16Gemv_R16_RPW4_KW1: return go.template operator()<kSpecGemv_R16_RPW4_KW1>();
    case kBf16Gemv_R4_KW4_V8: return go.template operator()<kSpecGemv_R4_KW4_V8>();
    case kBf16Gemv_R2_KW4_V8: return go.template operator()<kSpecGemv_R2_KW4_V8>();
    case kBf16Gemv_R2_KW4_V16: return go.template operator()<kSpecGemv_R2_KW4_V16>();
    case kBf16Gemv_R1_KW8_V8: return go.template operator()<kSpecGemv_R1_KW8_V8>();
    case kBf16Gemv_R1_KW16_V8: return go.template operator()<kSpecGemv_R1_KW16_V8>();
    case kBf16Gemv_R1_KW16_Dyn: return go.template operator()<kSpecGemv_R1_KW16_Dyn>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
