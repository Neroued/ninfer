#include "shared/sm12x/linear/q4/q4_gemv_launch.cuh"
#include "shared/sm12x/linear/q4/q4_simt_launch.cuh"
#include "shared/sm12x/linear/row_split/row_split_direct_simt.cuh"

namespace ninfer::ops::sm12x::q4 {

bool dispatch_q4_small(std::uint32_t id, const Q4LaunchArgs& a) {
    const Q4LinearOperands ops{a.x, a.codes, a.scales, a.rows, a.k, a.tokens, a.padded_k};
    auto go_gemv = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_gemv<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    auto go_direct = [&]<class S>() {
        validate_q4_operands(ops);
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            row_split::launch_row_split_direct_simt<row_split::Q4DirectTraits, S>(
                ops.x, ops.codes, nullptr, ops.scales, ops.rows, ops.k, ops.tokens, ops.padded_k,
                out, ep, a.stream);
        });
        return true;
    };
    auto go_simt = [&]<class S>() {
        with_q4_output_epilogue(a, [&](auto out, auto ep) {
            launch_q4_a16_simt<S>(ops, out, ep, a.stream);
        });
        return true;
    };
    switch (id) {
    case kQ4Gemv_R4_W1:
        return go_gemv.template operator()<Q4A16GemvSchedule<
            4, 1, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
            Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
            Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>>();
    case kQ4Gemv_R4_W4:
        return go_gemv.template operator()<Q4A16GemvSchedule<
            4, 4, 8, 2, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
            Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
            Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>>();
    case kQ4Gemv_R1_W8:
        return go_gemv.template operator()<Q4A16GemvSchedule<
            1, 8, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedByte2,
            Q4GemvDecodeMode::ScalarInteger, Q4GemvCodeTransfer::SyncVector16,
            Q4GemvScaleAccess::Scalar16Shuffle, Cache::ca, 0, 1>>();
    case kQ4Direct_R1_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<1, 1, 4, 8>>();
    case kQ4Direct_R2_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<2, 1, 4, 8>>();
    case kQ4Direct_R2_T2_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<2, 2, 4, 8>>();
    case kQ4Direct_R4_T2_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 2, 4, 6>>();
    case kQ4Direct_R4_T4_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 4, 4, 4>>();
    case kQ4Direct_R4_T1_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 1, 4, 6>>();
    case kQ4Direct_R4_T8_W4: return go_direct.template operator()<row_split::DirectSimtSchedule<4, 8, 4, 4>>();
    case kQ4Simt_R4_T1_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 1, 2, 8, 2, Cache::ca, 1>>();
    case kQ4Simt_R4_T2_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 2, 2, 16, 2, Cache::ca, 1>>();
    case kQ4Simt_R4_T3_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 3, 2, 16, 2, Cache::ca, 1>>();
    case kQ4Simt_R4_T4_W2:
        return go_simt.template operator()<Q4A16SimtSchedule<4, 4, 2, 8, 2, Cache::ca, 1>>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::q4
