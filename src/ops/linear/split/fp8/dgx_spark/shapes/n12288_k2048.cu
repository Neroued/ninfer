#include "ops/linear/split/dispatch.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {
constexpr int kRows       = 12288;
constexpr int kInput      = 2048;
constexpr int kFirstRows  = 8192;
constexpr int kSecondRows = 4096;
static_assert(kFirstRows + kSecondRows == kRows);
using Output = LinearBf16SegmentedOutput<kFirstRows, kSecondRows>;
using Route  = Fp8A8Route<kRows, kInput, Output>;
constexpr Route kA8Routes[]{
    Route::tma<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>>(64),
    Route::tma<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>>(192),
    Route::tma<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>>(Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<33, kA8Routes>;

void launch_a16(const Fp8A16Operands& p, Output out, cudaStream_t stream) {
    if (p.tokens == 1) {
        using Gemv =
            Fp8ScheduleInstance<Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 2>,
                                kInput>;
        return launch_fp8_a16_gemv<Gemv>(p, out, LinearIdentityEpilogue{}, stream);
    }
    const auto sliced = [&]<int Tokens, int Warps>() {
        using S = Fp8ScheduleInstance<Fp8SlicedInstance<Tokens, Warps, 2>, kInput>;
        launch_fp8_a16_sliced_k_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
    };
    const auto mma = [&]<class S>() {
        launch_fp8_a16_mma<Fp8ScheduleInstance<S, kInput>>(p, out, LinearIdentityEpilogue{},
                                                           stream);
    };
    if (p.tokens <= 8) return sliced.template operator()<8, 8>();
    if (p.tokens <= 16) return sliced.template operator()<16, 8>();
    if (p.tokens <= 32) return sliced.template operator()<32, 4>();
    if (p.tokens <= 64)
        return mma.template operator()<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>();
    using Bulk = Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;
    if (p.tokens < 256) return mma.template operator()<Bulk>();

    // The parent fills GB10's L2 with codes alone. Each output constitutes
    // a smaller contiguous weight window for reuse across the token tiles.
    using Instance        = Fp8ScheduleInstance<Bulk, kInput>;
    Fp8A16Operands window = p;
    window.rows           = kFirstRows;
    launch_fp8_a16_mma<Instance>(window, LinearBf16Output{out.data[0], window.rows},
                                 LinearIdentityEpilogue{}, stream);
    window.rows = kSecondRows;
    window.codes += kFirstRows * kInput;
    window.scales += kFirstRows;
    launch_fp8_a16_mma<Instance>(window, LinearBf16Output{out.data[1], window.rows},
                                 LinearIdentityEpilogue{}, stream);
}

void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs,
            MemoryArena* workspace, cudaStream_t stream) {
    Dispatch::launch_split(x, weights.first, weights.policy, outputs, workspace, stream,
                           launch_a16);
}
} // namespace

const SplitShape kFp8SplitN12288K2048{kRows, kInput, kSplitRows<kFirstRows, kSecondRows>, launch,
                                      Dispatch::capacity};
} // namespace ninfer::ops::detail::linear_split
