#include "ops/linear/projection/q4/q4_shapes.h"
#include "ops/linear/kernels/q4/q4_instance_launch.cuh"
#include "ops/linear/kernels/q4/q4_a16_tma_prefetch.cuh"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"

namespace ninfer::ops::detail {
namespace {
using Gemv =
    Q4A16GemvSchedule<4, 4, 8, 2, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
                      Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
                      Q4GemvScaleAccess::SharedPair32, Cache::ca, 32, 1>;
using Few2        = Q4A16SimtSchedule<4, 2, 2, 16, 2, Cache::ca, 1>;
using Few3        = Q4A16SimtSchedule<8, 3, 1, 16, 2, Cache::ca, 1>;
using Few4        = Q4A16SimtSchedule<4, 4, 2, 8, 2, Cache::ca, 1>;
using Tile8       = Q4A16SlicedKMmaSchedule<16, 8, 8, 1, Cache::cg, Cache::ca, 2, 2048>;
using Tile8Padded = Q4A16SlicedKMmaSchedule<16, 8, 4, 1, Cache::cg, Cache::ca, 2>;
using Tile16      = Q4A16SlicedKMmaSchedule<16, 16, 4, 1, Cache::cg, Cache::ca, 2>;
using Tile32      = Q4A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, 2>;
using Tma48       = Q4A16TmaPrefetchSchedule<32, 48, 32, 8, 2, 2048, 1, 16, 4, 1, 128>;
using Tma64       = Q4A16TmaPrefetchSchedule<32, 64, 32, 16, 3, 2048>;
using Tma128      = Q4A16TmaPrefetchSchedule<64, 128, 64, 16, 2, 2048, 1>;
using Tma256      = Q4A16TmaPrefetchSchedule<64, 256, 64, 32, 2, 2048, 1, 16, 4, 1, 64, 1>;

void launch_small(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.padded_shape[1] != 2048)
        return launch_q4_a16_sliced_instance<Tile8Padded>(x, w, out, stream);
    launch_q4_a16_sliced_instance<Tile8>(x, w, out, stream);
}

template <class Schedule, Q4Launch Padded>
void launch_tma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.padded_shape[1] != 2048) return Padded(x, w, out, stream);
    const auto p = q4_linear_operands(x, w);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), w.n};
    launch_q4_a16_tma_prefetch<Schedule>(p, output, Bf16MmaCtaWarpStoreEpilogue<>{}, stream);
}
} // namespace

Q4Launch select_q4_n248320_k2048(std::int32_t tokens) {
    if (tokens == 1) return launch_q4_a16_gemv_instance<Gemv>;
    if (tokens == 2) return launch_q4_a16_simt_instance<Few2>;
    if (tokens == 3) return launch_q4_a16_simt_instance<Few3>;
    if (tokens == 4) return launch_q4_a16_simt_instance<Few4>;
    if (tokens <= 8) return launch_small;
    if (tokens <= 16) return launch_q4_a16_sliced_instance<Tile16>;
    if (tokens <= 32) return launch_q4_a16_sliced_instance<Tile32>;
    if (tokens <= 48) return launch_tma<Tma48, launch_q4_a16_mma_r64_t48>;
    if (tokens <= 64) return launch_tma<Tma64, launch_q4_a16_mma_r64_t64_k128_s2_a1>;
    if (tokens <= 128) return launch_tma<Tma128, launch_q4_a16_mma_r64_t128>;
    return launch_tma<Tma256, launch_q4_a16_mma_r64_t128>;
}
} // namespace ninfer::ops::detail
