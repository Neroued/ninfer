#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"
#include "shared/sm12x/linear/bf16/bf16_gemv.cuh"

namespace ninfer::ops::sm12x::bf16 {

bool dispatch_bf16_simt(std::uint32_t id, const Bf16LaunchArgs& a) {
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            launch_bf16_gemv_simt<Spec>(a.x, a.w, out, ep, a.m, a.k, a.n,
                                        a.sched.k_phase_stride > 0 ? a.sched.k_phase_stride : 2,
                                        a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16Simt_R1_T2_KW8: return go.template operator()<kSpecSimt_R1_T2_KW8>();
    case kBf16Simt_R1_T2_KW16: return go.template operator()<kSpecSimt_R1_T2_KW16>();
    case kBf16Simt_R16_RPW4_T2: return go.template operator()<kSpecSimt_R16_RPW4_T2>();
    case kBf16Simt_R16_RPW4_T3: return go.template operator()<kSpecSimt_R16_RPW4_T3>();
    case kBf16Simt_R16_RPW4_T4: return go.template operator()<kSpecSimt_R16_RPW4_T4>();
    case kBf16Simt_R4_T2_KW2: return go.template operator()<kSpecSimt_R4_T2_KW2>();
    case kBf16Simt_R4_T4_KW2: return go.template operator()<kSpecSimt_R4_T4_KW2>();
    case kBf16Simt_R1_T8_KW8: return go.template operator()<kSpecSimt_R1_T8_KW8>();
    case kBf16Simt_R1_T4_KW8: return go.template operator()<kSpecSimt_R1_T4_KW8>();
    case kBf16Simt_R1_T4_KW16: return go.template operator()<kSpecSimt_R1_T4_KW16>();
    case kBf16Simt_R1_T8_KW8_Dyn: return go.template operator()<kSpecSimt_R1_T8_KW8_Dyn>();
    case kBf16Simt_R1_T8_KW16_Dyn: return go.template operator()<kSpecSimt_R1_T8_KW16_Dyn>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
