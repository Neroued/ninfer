#include "shared/sm12x/linear/q5/q5_gemv_launch.cuh"
#include "shared/sm12x/linear/q5/q5_simt_launch.cuh"
#include "shared/sm12x/linear/row_split/row_split_direct_simt.cuh"

namespace ninfer::ops::sm12x::q5 {

bool dispatch_q5_small(std::uint32_t id, const Q5LaunchArgs& a) {
    const Q5LinearOperands ops{a.x, a.codes, a.high, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_gemv = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_gemv<S>(ops, out, ep, a.device_id, a.stream);
        });
        return true;
    };
    auto go_reg_direct = [&]<class S>() {
        validate_q5_operands(ops);
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            row_split::launch_row_split_direct_simt<row_split::Q5DirectTraits, S>(
                ops.x, ops.codes, ops.high, ops.scales, ops.rows, ops.k, ops.tokens, ops.padded_k,
                out, ep, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        with_q5_output_epilogue(a, [&](auto out, auto ep) {
            launch_q5_a16_direct_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ5Gemv_R16_W1: {
        using Staged = Q5A16GemvSchedule<16, 1, 16, 2, Cache::ca, 1, true, 0>;
        using Direct = Q5A16GemvSchedule<16, 1, 16, 2, Cache::ca, 1, false, 0>;
        if (static_cast<std::size_t>(a.k) * 2 + Staged::kSharedBytes <= 99 * 1024) {
            return go_gemv.template operator()<Staged>();
        }
        return go_gemv.template operator()<Direct>();
    }
    case kQ5Direct_R1_T1_W4: return go_direct.template operator()<Q5A16DirectSimtSchedule<1, 1, 4, 4, 10>>();
    case kQ5Direct_R1_T2_W4: return go_direct.template operator()<Q5A16DirectSimtSchedule<1, 2, 4, 4, 10>>();
    case kQ5Direct_R1_T2_W2: return go_direct.template operator()<Q5A16DirectSimtSchedule<1, 2, 2, 8, 16>>();
    case kQ5Direct_R1_T3_W4: return go_direct.template operator()<Q5A16DirectSimtSchedule<1, 3, 4, 4, 10>>();
    case kQ5Direct_R1_T3_W2: return go_direct.template operator()<Q5A16DirectSimtSchedule<1, 3, 2, 8, 16>>();
    case kQ5Direct_R1_T4_W2: return go_direct.template operator()<Q5A16DirectSimtSchedule<1, 4, 2, 8, 16>>();
    case kQ5Direct_R2_T4_W2: return go_direct.template operator()<Q5A16DirectSimtSchedule<2, 4, 2, 8, 4>>();
    case kQ5Direct_R2_T4_W4: return go_direct.template operator()<Q5A16DirectSimtSchedule<2, 4, 4, 4, 4>>();
    case kQ5Direct_R2_T1_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<2, 1, 4, 8>>();
    case kQ5Direct_R4_T2_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 2, 4, 6>>();
    case kQ5Direct_R4_T4_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 4, 4, 4>>();
    case kQ5Direct_R4_T1_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 1, 4, 6>>();
    case kQ5Direct_R4_T8_W4: return go_reg_direct.template operator()<row_split::DirectSimtSchedule<4, 8, 4, 4>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q5
