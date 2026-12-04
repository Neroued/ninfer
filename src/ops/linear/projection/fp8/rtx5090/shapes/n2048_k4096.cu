#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"
#include "ops/linear/kernels/fp8/split_k_gemv.cuh"

namespace ninfer::ops::detail {
namespace {
constexpr int kRows  = 2048;
constexpr int kInput = 4096;
using Output         = LinearBf16Output;
template <class S>
using Schedule         = Fp8Rtx5090Schedule<S, kRows, kInput>;
using Route            = Fp8A8Route<kRows, kInput, Output>;
constexpr int kFirstA8 = 41;

using Tma64x64Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>, 170, 8, 4>;
using Tma32x64Split340 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>, 340, 8, 2>;
using Tma128x64Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 64, 128, 2, 2, 3, 1>, 170, 4, 4>;
using Tma64x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, 170, 8, 4>;
using Tma64x64  = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>;
using Tma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Tma128x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, 170, 4, 4>;
using Tma256x128 = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;
constexpr Route kA8Routes[]{
    Route::tma<Tma64x64Split170>(64),
    Route::tma<Tma32x64Split340>(96),
    Route::tma<Tma128x64Split170>(128),
    Route::tma<Tma64x128Split170>(192),
    Route::tma<Tma64x64>(320),
    Route::tma<Tma64x128>(640),
    Route::tma<Tma128x128Split170>(1792),
    Route::tma<Tma256x128>(2560),
    Route::tma<Tma128x128Split170>(Route::kLastToken),
};
using Dispatch = Fp8RowwiseDispatch<kFirstA8, kA8Routes>;

void launch_a16(const Fp8A16Operands& p, Output out, cudaStream_t stream) {
    const auto sliced = [&]<class S>() {
        launch_fp8_a16_sliced_k_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
    };
    const auto mma = [&]<class S>() {
        launch_fp8_a16_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
    };
    if (p.tokens == 1) return launch_fp8_a16_split_k_gemv<kInput, 4, 4, 8>(p, out, stream);
    if (p.tokens <= 16) return sliced.template operator()<Fp8SlicedInstance<8, 8, 2>>();
    if (p.tokens <= 32) return sliced.template operator()<Fp8SlicedInstance<16, 8, 2>>();
    if (p.tokens <= 48) return sliced.template operator()<Fp8SlicedInstance<24, 4, 2>>();
    if (p.tokens <= 64) return sliced.template operator()<Fp8SlicedInstance<32, 4, 2>>();
    if (p.tokens <= 80) return sliced.template operator()<Fp8SlicedInstance<40, 4, 1>>();
    if (p.tokens <= 104) return sliced.template operator()<Fp8SlicedInstance<64, 2, 2>>();
    if (p.tokens <= 112) return sliced.template operator()<Fp8SlicedInstance<56, 4, 1>>();
    if (p.tokens <= 128)
        return mma.template operator()<Fp8A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>();
    if (p.tokens <= 192)
        return mma.template operator()<Fp8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>>();
    if (p.tokens <= 320)
        return mma.template operator()<Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>>();
    if (p.tokens <= 448)
        return mma.template operator()<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>();
    if (p.tokens <= 640)
        return mma.template operator()<Fp8A16MmaSchedule<64, 128, 128, 32, 32, 2, 1>>();
    if (p.tokens <= 896)
        return mma.template operator()<Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>();
    mma.template operator()<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>();
}

void a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_a16(fp8_a16_operands(x, w), {static_cast<__nv_bfloat16*>(out.data), kRows}, stream);
}

void a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
        cudaStream_t stream) {
    Dispatch::launch_a8(x, w, {static_cast<__nv_bfloat16*>(out.data), kRows}, scratch, stream);
}
} // namespace

const Fp8LinearShape kFp8N2048K4096{
    kRows, kInput, a16, a8, Dispatch::uses_a8, Dispatch::partial_capacity};
} // namespace ninfer::ops::detail
