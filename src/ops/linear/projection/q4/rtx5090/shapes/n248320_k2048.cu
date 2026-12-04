#include "ops/linear/projection/q4/q4_shapes.h"

namespace ninfer::ops::detail {
namespace {
void launch_small(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.padded_shape[1] == 2048) return launch_q4_a16_sliced_k2048_t4(x, w, out, stream);
    launch_q4_a16_sliced_r16_t8_w4_s2(x, w, out, stream);
}
} // namespace

Q4Launch select_q4_n248320_k2048(std::int32_t tokens) {
    if (tokens == 1) return launch_q4_a16_simt_r4_t1_w2_g8_s2;
    if (tokens <= 4) return launch_small;
    if (tokens <= 8) return launch_q4_a16_sliced_r16_t8_w4_s2;
    if (tokens <= 16) return launch_q4_a16_sliced_r32_t16_w4_s1;
    if (tokens <= 32) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 48) return launch_q4_a16_mma_r64_t48;
    if (tokens <= 64) return launch_q4_a16_sliced_r32_t64_w2_s1;
    if (tokens <= 96) return launch_q4_a16_mma_r64_t96;
    return launch_q4_a16_mma_r64_t128;
}
} // namespace ninfer::ops::detail
