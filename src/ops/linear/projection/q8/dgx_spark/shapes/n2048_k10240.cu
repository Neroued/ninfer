#include "ops/linear/projection/q8/dgx_spark/launch.h"
#include "ops/linear/projection/q8/shapes.h"
#include "ops/linear/kernels/q8/q8_a16_tma_k32.cuh"
#include "ops/linear/kernels/q8/q8_gemv_launch.cuh"
#include "ops/linear/kernels/q8/q8_instance_launch.cuh"
#include "ops/linear/kernels/bf16/bf16_mma_epilogue.cuh"

namespace ninfer::ops::detail {
namespace {
constexpr int kInputRows = 10240, kOutputRows = 2048;
using Geometry = Q8N2048K10240;

template <int Columns, int Warps>
using Sliced = Q8A16SlicedKMmaSchedule<Columns, Warps, 2, 2, Q8ScaleAccess::Shared, Cache::ca,
                                       Cache::cg, Q8ActivationStage::RuntimeActive>;

void gemv(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_a16_gemv<Q8A16GemvSchedule<4, 4, 2, kInputRows, 4>>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), kOutputRows},
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void tma(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_a16_tma_mma<Schedule>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), kOutputRows},
        Bf16MmaCtaWarpStoreEpilogue<>{}, stream);
}

void bulk(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_a16_tma_k32<Q8A16TmaK32Schedule<16, kInputRows, true>>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), kOutputRows},
        Bf16MmaCtaWarpStoreEpilogue<>{}, stream);
}
} // namespace

Q8Launch select_q8_spark_n2048_k10240(std::int32_t tokens) {
    if (tokens == 1) return gemv;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, Sliced<8, 16>>;
    if (tokens <= 48) return select_q8_n2048_k10240(tokens);
    if (tokens <= 128)
        return tma<Q8A16TmaMmaSchedule<32, 64, 32, 16, 2, 8, kInputRows, 64, true, true, true>>;
    if (tokens <= 256)
        return tma<Q8A16TmaMmaSchedule<64, 128, 32, 32, 2, 8, kInputRows, 64, true, true, true>>;
    return bulk;
}
} // namespace ninfer::ops::detail
