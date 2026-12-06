#include "ops/linear/projection/q4/q4_shapes.h"
#include "ops/linear/kernels/q4/q4_instance_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using Gemv =
    Q4A16GemvSchedule<8, 1, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
                      Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
                      Q4GemvScaleAccess::SharedPair32, Cache::ca, 32, 1>;

template <int Tile, int Warps, int Stages, int Capacity, Q4Launch Padded>
void launch_small(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.padded_shape[1] != 2048) return Padded(x, w, out, stream);
    using Schedule =
        Q4A16SlicedKMmaSchedule<32, Tile, Warps, Stages, Cache::cg, Cache::ca, 2, 2048, Capacity>;
    launch_q4_a16_sliced_instance<Schedule>(x, w, out, stream);
}

struct Head96 : q4_instances::MmaR64T96K64Wr32Wt16S2A2B1 {
    static constexpr bool kIndependentTokenTail = true;
};
} // namespace

Q4Launch select_q4_n248320_k2048(std::int32_t tokens) {
    if (tokens == 1) return launch_q4_a16_gemv_instance<Gemv>;
    if (tokens <= 4) return launch_small<8, 4, 2, 4, launch_q4_a16_sliced_r32_t8_w4_s2>;
    if (tokens <= 8) return launch_small<8, 4, 2, 8, launch_q4_a16_sliced_r32_t8_w4_s2>;
    if (tokens <= 16) return launch_q4_a16_sliced_r32_t16_w4_s1;
    if (tokens <= 24) return launch_small<24, 2, 1, 24, launch_q4_a16_sliced_r32_t32_w2_s2>;
    if (tokens <= 32) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 48) return launch_small<48, 2, 1, 48, launch_q4_a16_mma_r64_t48>;
    if (tokens <= 64) return launch_q4_a16_sliced_r32_t64_w2_s1;
    if (tokens <= 96) return launch_q4_a16_mma_r64_t96;
    if (tokens > 160 && tokens <= 192) return launch_q4_a16_mma_instance<Head96>;
    return launch_q4_a16_mma_r64_t128;
}
} // namespace ninfer::ops::detail
