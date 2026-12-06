#include "ops/linear/swiglu/dispatch.h"
#include "ops/linear/swiglu/q8/paired.cuh"
#include "ops/linear/kernels/q8/q8_a16_tma_k32.cuh"

namespace ninfer::ops::detail {
namespace {
constexpr int kHidden = 2048, kIntermediate = 6144;

LinearBf16Output output(Tensor& y) { return {static_cast<__nv_bfloat16*>(y.data), kIntermediate}; }

void vector(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_swiglu_vector<kHidden, kIntermediate, 4, 4>(q8_linear_operands(x, w), output(y),
                                                          SwiGluProduct{}, stream);
}

template <class S>
void tma(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_q8_swiglu_tma<S>(q8_linear_operands(x, w), output(y), SwiGluProduct{}, stream);
}

void bulk(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    using S = Q8A16TmaK32PrefetchSchedule<16, kHidden, true>;
    launch_q8_a16_tma_k32<S, SwiGluRowMajorMmaRows<S>>(
        q8_linear_operands(x, w), output(y), BasicSwiGluRowMajorMmaEpilogue{SwiGluProduct{}},
        stream);
}
} // namespace

LinearSwiGluLaunch select_q8_swiglu_spark_n12288_k2048(int tokens) {
    if (tokens == 1) return vector;
    if (tokens <= 48) return select_q8_swiglu_n12288_k2048(tokens);
    if (tokens <= 64)
        return tma<Q8A16TmaMmaSchedule<32, 64, 32, 16, 2, 8, kHidden, 64, true, true, true>>;
    if (tokens <= 256)
        return tma<Q8A16TmaMmaSchedule<64, 128, 32, 32, 2, 8, kHidden, 64, true, true, true>>;
    return bulk;
}
} // namespace ninfer::ops::detail
