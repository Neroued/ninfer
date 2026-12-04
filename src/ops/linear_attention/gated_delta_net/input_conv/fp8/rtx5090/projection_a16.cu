#include "ops/linear_attention/gated_delta_net/input_conv/fp8/rtx5090/n12288_k2048.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
namespace {

using Output = LinearBf16SegmentedOutput<kProjectedRows - kValueRows, kValueRows>;

Output projection_output(Tensor& qkv, Tensor& z) {
    return {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
}

template <int Tokens, Fp8ActivationStage ActivationStage = Fp8ActivationStage::ActiveOnly,
          int Stages = 1>
void sliced_k(const Fp8A16Operands& operands, Output output, cudaStream_t stream) {
    using Schedule =
        Fp8A16SlicedKMmaSchedule<2, Tokens, 2, Cache::ca, Cache::cg, ActivationStage, Stages>;
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(
        operands, output, LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void mma(const Fp8A16Operands& operands, Output output, cudaStream_t stream) {
    static_assert(kChannels % Schedule::kBlockRows == 0);
    static_assert(kValueRows % Schedule::kBlockRows == 0);
    launch_fp8_a16_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(operands, output,
                                                                  LinearIdentityEpilogue{}, stream);
}
} // namespace

void launch_matrix(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream) {
    const auto operands = fp8_a16_operands(x, weight);
    const auto output   = projection_output(qkv, z);
    const int columns   = operands.tokens;
    if (columns <= 8) return sliced_k<8>(operands, output, stream);
    if (columns <= 16)
        return sliced_k<16, Fp8ActivationStage::PaddedZero, 2>(operands, output, stream);
    if (columns <= 24)
        return sliced_k<24, Fp8ActivationStage::PaddedZero, 2>(operands, output, stream);
    if (columns <= 32) return sliced_k<32>(operands, output, stream);
    if (columns <= 48) return sliced_k<48>(operands, output, stream);
    if (columns <= 64)
        return mma<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>(operands, output, stream);
    if (columns <= 2048)
        return mma<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>(operands, output, stream);
    mma<Fp8A16MmaSchedule<128, 96, 64, 32, 24, 2, 2>>(operands, output, stream);
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
