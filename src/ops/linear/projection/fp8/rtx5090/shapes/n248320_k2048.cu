#include "ops/linear/projection/fp8/fp8_launch.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"

namespace ninfer::ops::detail {
namespace {
using Geometry = Fp8Geometry<248320, 2048>;
template <class S>
using Schedule = Fp8Rtx5090Schedule<S, Geometry::kOutputRows, Geometry::kInputRows>;
using Small16  = Fp8SlicedInstance<32, 4, 2>;
using Small32  = Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>;
using Tail64   = Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>;
using Tail96   = Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using Main128  = Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;

void launch_small(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 16)
        return fp8_linear_a16_sliced_k<Geometry, Schedule<Small16>>(x, w, out, stream);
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

bool uses_a8(int, int) { return false; }
} // namespace

const Fp8LinearShape kFp8N248320K2048{248320, 2048, launch_a16, nullptr, uses_a8};
} // namespace ninfer::ops::detail
