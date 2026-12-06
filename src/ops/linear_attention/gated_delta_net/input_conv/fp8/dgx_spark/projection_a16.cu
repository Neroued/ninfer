#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"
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
    using Schedule = Fp8A16SlicedKMmaSchedule<(Tokens <= 16 ? 4 : 2), Tokens, 2, Cache::ca,
                                              Cache::cg, ActivationStage, Stages>;
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(
        operands, output, LinearIdentityEpilogue{}, stream);
}

template <class Schedule, class Store>
void mma(const Fp8A16Operands& operands, Store output, cudaStream_t stream) {
    static_assert(kChannels % Schedule::kBlockRows == 0);
    static_assert(kValueRows % Schedule::kBlockRows == 0);
    launch_fp8_a16_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(operands, output,
                                                                  LinearIdentityEpilogue{}, stream);
}

using Tile96  = Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using Tile128 = Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;

template <class Schedule, int Rows>
void launch_row_windows(Fp8A16Operands operands, Output output, cudaStream_t stream) {
    // Reuse each row window's weights across token tiles on Spark's 24 MiB L2.
    // QKV and Z keep the original leading dimensions in their separate buffers.
    static_assert(kChannels % Rows == 0 && kValueRows % Rows == 0);
    operands.rows = Rows;
    for (int row = 0; row < kProjectedRows; row += Rows) {
        const auto segment = row < kChannels
                                 ? LinearBf16Output{output.data[0] + row, kChannels}
                                 : LinearBf16Output{output.data[1] + (row - kChannels), kValueRows};
        mma<Schedule>(operands, segment, stream);
        operands.codes += Rows * kInputRows;
        operands.scales += Rows;
    }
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
    if (columns <= 64) return sliced_k<64>(operands, output, stream);
    if (columns <= 96) return mma<Tile96>(operands, output, stream);
    if (columns <= 128) return mma<Tile128>(operands, output, stream);
    if (columns <= 192) return launch_row_windows<Tile96, 4096>(operands, output, stream);
    if (columns <= 256) return launch_row_windows<Tile128, 4096>(operands, output, stream);
    launch_row_windows<Tile128, 2048>(operands, output, stream);
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
