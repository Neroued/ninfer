#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"
#include "ops/linear/kernels/fp8/split_k_gemv.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {
constexpr int kRows  = 1152;
constexpr int kInput = 2048;
using Output         = LinearBf16SegmentedOutput<512, 512, 128>;
template <class S>
using Schedule         = Fp8Rtx5090Schedule<S, kRows, kInput>;
using Route            = Fp8A8Route<kRows, kInput, Output>;
constexpr int kFirstA8 = 65;

using Tma32x32Split340 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 3>, 340, 8, 2>;
using Tma64x32  = Fp8A8TmaMmaSchedule<64, 32, 128, 2, 2, 3, 2>;
using Tma64x64  = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>;
using Tma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Tma128x64Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 64, 128, 2, 2, 3, 1>, 170, 4, 4>;
using Tma128x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, 170, 4, 4>;
using Tma256x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>, 170, 4, 4>;

constexpr Route kA8Routes[]{
    Route::tma<Tma32x32Split340>(96),
    Route::tma<Tma64x32>(256),
    Route::tma<Tma64x64>(576),
    Route::tma<Tma64x128>(960),
    Route::tma<Tma128x64Split170>(1280),
    Route::tma<Tma128x128Split170>(2816),
    Route::tma<Tma256x128Split170>(Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<kFirstA8, kA8Routes>;

void launch_a16(const Fp8A16Operands& p, Output out, cudaStream_t stream) {
    const auto sliced = [&]<class S>() {
        launch_fp8_a16_sliced_k_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
    };
    const auto mma = [&]<class S>() {
        launch_fp8_a16_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
    };
    if (p.tokens == 1) return launch_fp8_a16_split_k_gemv<kInput, 4, 2, 16>(p, out, stream);
    if (p.tokens <= 2) return launch_fp8_a16_split_k_gemv<kInput, 4, 4, 8>(p, out, stream);
    if (p.tokens <= 32) return sliced.template operator()<Fp8SlicedInstance<16, 8, 2>>();
    if (p.tokens <= 48) return sliced.template operator()<Fp8SlicedInstance<24, 4, 2>>();
    if (p.tokens <= 64) return sliced.template operator()<Fp8SlicedInstance<32, 4, 2>>();
    if (p.tokens <= 80) return sliced.template operator()<Fp8SlicedInstance<40, 4, 1>>();
    if (p.tokens <= 128) return sliced.template operator()<Fp8SlicedInstance<64, 4, 2>>();
    if (p.tokens <= 192) return sliced.template operator()<Fp8SlicedInstance<64, 2, 2>>();
    if (p.tokens <= 448)
        return mma.template operator()<Fp8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>>();
    if (p.tokens <= 640)
        return mma.template operator()<Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>>();
    if (p.tokens <= 896)
        return mma.template operator()<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>();
    if (p.tokens <= 1792)
        return mma.template operator()<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>();
    mma.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
}

void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs,
            MemoryArena* workspace, cudaStream_t stream) {
    Dispatch::launch_split(x, weights.first, weights.policy, outputs, workspace, stream,
                           launch_a16);
}
} // namespace

const SplitShape kFp8SplitN1152K2048{kRows, kInput, kSplitRows<512, 512, 128>, launch,
                                     Dispatch::capacity};
} // namespace ninfer::ops::detail::linear_split
