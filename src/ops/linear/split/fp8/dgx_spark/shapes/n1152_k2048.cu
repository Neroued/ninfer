#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"
#include "ops/linear/kernels/fp8/split_k_gemv.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {
constexpr int kRows  = 1152;
constexpr int kInput = 2048;
using Output         = LinearBf16SegmentedOutput<512, 512, 128>;
using Route          = Fp8A8Route<kRows, kInput, Output>;
constexpr Route kA8Routes[]{
    Route::mma<Fp8A8T16R64K128>(32),
    Route::tma<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>>(64),
    Route::tma<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>>(192),
    Route::tma<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>>(Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<17, kA8Routes>;

void launch_a16(const Fp8A16Operands& p, Output out, cudaStream_t stream) {
    if (p.tokens == 1) { return launch_fp8_a16_split_k_gemv<kInput, 4, 2, 16>(p, out, stream); }
    const auto sliced = [&]<int Tokens, int Warps>() {
        using S = Fp8ScheduleInstance<Fp8SlicedInstance<Tokens, Warps, 1>, kInput>;
        launch_fp8_a16_sliced_k_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
    };
    const auto mma = [&]<class S>() {
        launch_fp8_a16_mma<Fp8ScheduleInstance<S, kInput>>(p, out, LinearIdentityEpilogue{},
                                                           stream);
    };
    if (p.tokens <= 8) return sliced.template operator()<8, 8>();
    if (p.tokens <= 16) return sliced.template operator()<16, 8>();
    if (p.tokens <= 24) return sliced.template operator()<24, 4>();
    if (p.tokens <= 64) return sliced.template operator()<32, 4>();
    if (p.tokens <= 128)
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
