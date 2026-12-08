#include "ops/shared/sm12x/linear/q6/q6_simt_launch.cuh"
#include "ops/shared/sm12x/linear/row_split/row_split_direct_simt.cuh"

namespace ninfer::ops::sm12x::q6 {

bool dispatch_q6_small(std::uint32_t id, const Q6LaunchArgs& a) {
    const Q6LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_gemv = [&]<class S>() {
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            launch_q6_a16_gemv<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        validate_q6_operands(ops);
        with_q6_output_epilogue(a, [&](auto out, auto ep) {
            row_split::launch_row_split_direct_simt<row_split::Q6DirectTraits, S>(
                ops.x, ops.codes, ops.high, ops.scales, ops.rows, ops.k, ops.tokens, ops.padded_k,
                out, ep, a.stream);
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
    case kQ6Direct_R1_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<1, 1, 4, 8>>();
    case kQ6Direct_R2_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<2, 1, 4, 8>>();
    case kQ6Direct_R2_T2_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<2, 2, 4, 8>>();
    case kQ6Direct_R4_T2_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 2, 4, 6>>();
    case kQ6Direct_R4_T4_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 4, 4, 4>>();
    case kQ6Direct_R4_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 1, 4, 6>>();
    case kQ6Direct_R4_T8_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 8, 4, 4>>();
    case kQ6Simt_R8_T4:     return go_simt.template operator()<Q6A16SimtSchedule<8, 4, 1, 16, 2, Cache::ca, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q6
