#include "ops/linear/projection/fp8/fp8_launch.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"

namespace ninfer::ops::detail {
namespace {
using Geometry = Fp8Geometry<248320, 2048>;
template <class S>
using Schedule = Fp8Rtx5090Schedule<S, Geometry::kOutputRows, Geometry::kInputRows>;
using Output   = LinearBf16Output;
using Route    = Fp8A8Route<Geometry::kOutputRows, Geometry::kInputRows, Output>;
constexpr Route routes[]{
    Route::tma<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>>(32),
    Route::tma<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>>(64),
    Route::tma<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>>(128),
    Route::tma<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>>(Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<17, routes>;
using Small32  = Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>;
using Tail64   = Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>;
using Tail96   = Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using Main128  = Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;

void launch_small(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const Output output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
    if (x.ne[1] <= 8)
        return launch_fp8_a16_sliced_k_mma<
            Fp8ScheduleInstance<Fp8SlicedInstance<8, 2, 1>, 2048, 8>>(
            fp8_a16_operands(x, w), output, LinearIdentityEpilogue{}, stream);
    if (x.ne[1] <= 16)
        return launch_fp8_a16_sliced_k_mma<
            Fp8ScheduleInstance<Fp8SlicedInstance<16, 4, 2>, 2048, 16>>(
            fp8_a16_operands(x, w), output, LinearIdentityEpilogue{}, stream);
    fp8_linear_a16_mma<Geometry, Schedule<Small32>>(x, w, out, stream);
}

void launch_tail(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 32) return launch_small(x, w, out, stream);
    if (x.ne[1] <= 64) return fp8_linear_a16_mma<Geometry, Schedule<Tail64>>(x, w, out, stream);
    fp8_linear_a16_mma<Geometry, Schedule<Tail96>>(x, w, out, stream);
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 96) return launch_tail(x, w, out, stream);
    if ((tokens > 160 && tokens <= 192) || (tokens > 256 && tokens <= 288))
        return fp8_linear_a16_mma<Geometry, Schedule<Tail96>>(x, w, out, stream);

    const int tail = tokens % Main128::kBlockTokens;
    if (tokens <= 128 || tail == 0 || tail > 96)
        return fp8_linear_a16_mma<Geometry, Schedule<Main128>>(x, w, out, stream);
    const int prefix   = tokens - tail;
    auto output_prefix = out.slice(1, 0, prefix);
    fp8_linear_a16_mma<Geometry, Schedule<Main128>>(x.slice(1, 0, prefix), w, output_prefix,
                                                    stream);
    auto output_tail = out.slice(1, prefix, tail);
    launch_tail(x.slice(1, prefix, tail), w, output_tail, stream);
}

void launch_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
               cudaStream_t stream) {
    Dispatch::launch_a8(x, w, {static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows},
                        scratch, stream);
}
} // namespace

const Fp8LinearShape kFp8N248320K2048{248320, 2048, launch_a16, launch_a8, Dispatch::uses_a8};
} // namespace ninfer::ops::detail
