#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {
constexpr int kRows  = 9856;
constexpr int kInput = 2048;
using Output         = LinearBf16SegmentedOutput<512, 512, 128, 4096, 4096, 512>;
template <class S>
using Schedule         = Fp8Rtx5090Schedule<S, kRows, kInput>;
using Route            = Fp8A8Route<kRows, kInput, Output>;
constexpr int kFirstA8 = 23;

using Mma16x128  = Fp8A8T16R128K128;
using Tma32x64   = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Tma32x128  = Fp8A8TmaMmaSchedule<32, 128, 128, 1, 4, 2, 2>;
using Tma64x128  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Tma128x128 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Tma128x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, 170, 4, 4>;
using Tma256x128        = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;
using Tma256x128RowFast = Fp8A8TmaMmaSchedule<256, 128, 128, 4, 2, 2, 1, Fp8MmaRaster::RowFast>;

constexpr Route kA8Routes[]{
    Route::mma<Mma16x128>(48),           Route::tma<Tma32x64>(64),
    Route::tma<Tma32x128>(96),           Route::tma<Tma64x128>(128),
    Route::tma<Tma128x128>(256),         Route::tma<Tma256x128>(512),
    Route::tma<Tma128x128Split170>(896), Route::tma<Tma256x128RowFast>(Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<kFirstA8, kA8Routes>;

void launch_a16(const Fp8A16Operands& p, Output out, cudaStream_t stream) {
    const auto sliced = [&]<class S>() {
        launch_fp8_a16_sliced_k_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
    };
    const auto mma = [&]<class S>() {
        launch_fp8_a16_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
    };
    if (p.tokens == 1)
        return launch_fp8_a16_gemv<
            Schedule<Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 2>>>(
            p, out, LinearIdentityEpilogue{}, stream);
    if (p.tokens <= 8) return sliced.template operator()<Fp8SlicedInstance<8, 4, 2>>();
    if (p.tokens <= 16) return sliced.template operator()<Fp8SlicedInstance<16, 4, 2>>();
    if (p.tokens <= 32) return sliced.template operator()<Fp8SlicedInstance<16, 4, 1>>();
    if (p.tokens <= 40) return sliced.template operator()<Fp8SlicedInstance<40, 4, 1>>();
    if (p.tokens <= 64)
        return mma.template operator()<Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>>();
    if (p.tokens <= 128)
        return mma.template operator()<Fp8A16MmaSchedule<64, 128, 128, 32, 32, 2, 1>>();
    if (p.tokens <= 192)
        return mma.template operator()<Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>();
    if (p.tokens <= 256)
        return mma.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
    if (p.tokens <= 320)
        return mma.template operator()<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>();
    mma.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
}

void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs,
            MemoryArena* workspace, cudaStream_t stream) {
    Dispatch::launch_split(x, weights.first, weights.policy, outputs, workspace, stream,
                           launch_a16);
}
} // namespace

const SplitShape kFp8SplitN9856K2048{kRows, kInput, kSplitRows<512, 512, 128, 4096, 4096, 512>,
                                     launch, Dispatch::capacity};
} // namespace ninfer::ops::detail::linear_split
