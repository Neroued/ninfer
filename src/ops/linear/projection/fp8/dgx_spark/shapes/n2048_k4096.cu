#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"
#include "ops/linear/kernels/fp8/split_k_gemv.cuh"

namespace ninfer::ops::detail {
namespace {
constexpr int kRows  = 2048;
constexpr int kInput = 4096;
using Output         = LinearBf16Output;
using Route          = Fp8A8Route<kRows, kInput, Output>;
constexpr Route kA8Routes[]{
    Route::tma<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>>(64),
    Route::tma<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>>(192),
    Route::tma<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>>(384),
    Route::tma<Fp8A8TmaSplitKSchedule<
        Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1, Fp8MmaRaster::Grouped, 8>, 48, 4, 4>>(
        Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<33, kA8Routes>;

void launch_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto p = fp8_a16_operands(x, w);
    const Output output{static_cast<__nv_bfloat16*>(out.data), kRows};
    if (p.tokens == 1) return launch_fp8_a16_split_k_gemv<kInput, 4, 2, 16>(p, output, stream);

    const auto sliced = [&]<int Tokens, int Warps>() {
        using S = Fp8ScheduleInstance<Fp8SlicedInstance<Tokens, Warps, 2>, kInput>;
        launch_fp8_a16_sliced_k_mma<S>(p, output, LinearIdentityEpilogue{}, stream);
    };
    const auto mma = [&]<class S>() {
        launch_fp8_a16_mma<Fp8ScheduleInstance<S, kInput>>(p, output, LinearIdentityEpilogue{},
                                                           stream);
    };
    if (p.tokens <= 8) return sliced.template operator()<8, 8>();
    if (p.tokens <= 16) return sliced.template operator()<16, 8>();
    if (p.tokens <= 32) return sliced.template operator()<32, 4>();
    if (p.tokens <= 64)
        return mma.template operator()<Fp8A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>();
    if (p.tokens <= 96)
        return mma.template operator()<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>();
    if (p.tokens <= 192)
        return mma.template operator()<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>();
    if (p.tokens <= 256)
        return mma.template operator()<Fp8A16MmaSchedule<128, 64, 64, 32, 32, 2, 1>>();
    mma.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
}

void launch_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
               cudaStream_t stream) {
    Dispatch::launch_a8(x, w, {static_cast<__nv_bfloat16*>(out.data), kRows}, scratch, stream);
}
} // namespace

const Fp8LinearShape kFp8N2048K4096{kRows,           kInput,
                                    launch_a16,      launch_a8,
                                    Dispatch::uses_a8, Dispatch::partial_capacity};
} // namespace ninfer::ops::detail
