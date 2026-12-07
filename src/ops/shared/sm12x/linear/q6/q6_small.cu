#include "ops/shared/sm12x/linear/q6/q6_simt_launch.cuh"

namespace ninfer::ops::sm12x::q6 {

bool dispatch_q6_small(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_gemv = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_gemv<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ6Gemv_R4_W2_G16: return go_gemv.template operator()<Q6A16GemvSchedule<4, 2, 16, 2, Cache::ca, 1>>();
    case kQ6Simt_R8_T4:     return go_simt.template operator()<Q6A16SimtSchedule<8, 4, 1, 16, 2, Cache::ca, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q6
