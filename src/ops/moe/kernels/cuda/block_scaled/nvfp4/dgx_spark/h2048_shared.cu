#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_i512_e256_k8.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_shared_output.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "ops/linear/swiglu/row_major_mma_epilogue.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {
constexpr int H = Shape::hidden, I = Shape::intermediate;
using Simt     = Fp8A16SimtSchedule<4, 2, 16, 4, 4, Fp8SimtActivationAccess::TokenPacked,
                                    Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 2>;
using Sliced8  = Fp8SlicedInstance<8, 4, 2>;
using Sliced16 = Fp8SlicedInstance<16, 4, 2>;
using Sliced   = Fp8SlicedInstance<32, 4, 1>;
using A16    = Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>;
using A8Small = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 2, 2>;
using A8Med   = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2, Fp8MmaRaster::Grouped, 8>;
using A8Large = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1, Fp8MmaRaster::Grouped, 8>;

__device__ __forceinline__ float dot8(uint4 x, uint4 w, float sum) {
    const unsigned xs[] = {x.x, x.y, x.z, x.w}, ws[] = {w.x, w.y, w.z, w.w};
    float odd = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        asm("{ .reg .b16 x0, x1, w0, w1;\n"
            "  mov.b32 {x0,x1}, %2;\n"
            "  mov.b32 {w0,w1}, %3;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(sum), "+f"(odd)
            : "r"(xs[j]), "r"(ws[j]));
    }
    return sum + odd;
}

__device__ __forceinline__ uint4 widen8(uint2 codes) {
    return make_uint4(common::fp8_e4m3x2_to_bf16x2_bits(codes.x & 65535),
                      common::fp8_e4m3x2_to_bf16x2_bits(codes.x >> 16),
                      common::fp8_e4m3x2_to_bf16x2_bits(codes.y & 65535),
                      common::fp8_e4m3x2_to_bf16x2_bits(codes.y >> 16));
}

struct DecodeSharedDown {
    Fp8A16Operands p;
    const float* beta;
    TokenValidity validity;

    __device__ __forceinline__ void load_input(int token, uint4& x0, uint4& x1) const {
        if (!validity.contains(token)) return;
        const int lane = threadIdx.x & 31;
        x0             = common::load_vec<uint4>(p.x + token * I + lane * 8);
        x1             = common::load_vec<uint4>(p.x + token * I + lane * 8 + 256);
    }

    template <int Rows>
    __device__ __forceinline__ void accumulate(int token, int first_row, uint4 x0, uint4 x1,
                                               float (&total)[Rows]) const {
        if (!validity.contains(token)) return;
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int row   = first_row + r;
            const auto* w   = p.codes + row * I + lane * 8;
            const float dot = dot8(x1, widen8(common::load_vec<uint2>(w + 256)),
                                   dot8(x0, widen8(common::load_vec<uint2>(w)), 0));
            total[r] = common::warp_reduce_sum(dot) * __bfloat162float(p.scales[row]) * beta[token];
        }
    }
};

constexpr int K = Shape::top_k, E = Shape::experts;

template <int Warps>
__global__ __launch_bounds__(Warps * 32, 3) void decode_control_shared(
    const __nv_bfloat16* x, const __nv_bfloat16* control, Fp8A16Operands shared, float* scores,
    __nv_bfloat16* product, TokenValidity validity) {
    static_assert(I == 2 * E);
    constexpr int vectors = H / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!validity.contains(0)) return;
    for (int task = blockIdx.x * Warps + warp; task < E + I + 1; task += gridDim.x * Warps) {
        // Interleave BF16 control rows with pairs of FP8 gate/up rows.
        const int group = task / 3, route = task % 3;
        if (route == 0) {
            const int row = group;
            float dot     = 0;
#pragma unroll
            for (int v = lane; v < vectors; v += 32)
                dot = dot8(common::load_vec<uint4>(x + v * 8),
                           common::load_vec<uint4>(control + row * H + v * 8), dot);
            dot = common::warp_reduce_sum(dot);
            if (!lane) scores[row] = dot;
        } else {
            const int row = group * 2 + route - 1;
            float gate = 0, up = 0;
#pragma unroll
            for (int v = lane; v < vectors; v += 32) {
                const auto values = common::load_vec<uint4>(x + v * 8);
                const auto g      = common::load_vec<uint2>(shared.codes + row * H + v * 8);
                const auto u      = common::load_vec<uint2>(shared.codes + (row + I) * H + v * 8);
                gate              = dot8(values, widen8(g), gate);
                up                = dot8(values, widen8(u), up);
            }
            gate = common::warp_reduce_sum(gate);
            up   = common::warp_reduce_sum(up);
            if (!lane)
                product[row] =
                    __float2bfloat16_rn(common::silu(gate * __bfloat162float(shared.scales[row])) *
                                        (up * __bfloat162float(shared.scales[row + I])));
        }
    }
}

__global__ void decode_select(const float* scores, int* ids, float* coefficients, float* beta,
                              TokenValidity validity) {
    __shared__ float logits[K];
    routing::select_experts<Shape, true>(scores, ids, coefficients, beta, logits,
                                         validity.contains(0));
}
} // namespace

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, const Tensor& coefficient,
                                  const routing::RouteStorage& router, const Storage& storage,
                                  TokenValidity validity, CudaExecutionView execution) {
    if (x.ne[1] != kDecode) return false;
    const auto stream   = execution.stream();
    constexpr int warps = 6;
    const int blocks    = std::min(common::div_up(E + I + 1, warps),
                                   3 * execution.multiprocessor_count());
    decode_control_shared<warps><<<blocks, warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weights.control.qdata),
        fp8_a16_operands(x, weights.shared.gate_up.weight), router.scores,
        static_cast<__nv_bfloat16*>(storage.shared_product.data), validity);
    CUDA_CHECK(cudaGetLastError());
    decode_select<<<1, 32, 0, stream>>>(router.scores, static_cast<int*>(routes.ids.data),
                                        static_cast<float*>(routes.coefficients.data),
                                        static_cast<float*>(coefficient.data), validity);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void launch_decode_down(const ExpertMatrixDeviceView& bank, const ExpertRoutes& routes,
                        ExpertSubset subset, const ScaledSwiGLUTerm& term, MoeEpilogue mode,
                        Tensor& destination, const Storage& s, TokenValidity validity,
                        CudaExecutionView execution) {
    const DecodeSharedDown shared{fp8_a16_operands(s.shared_product, term.weights.down.weight),
                                  static_cast<const float*>(term.coefficients.data), validity};
    with_output(
        destination, mode,
        [&](auto output) {
            decode::launch_down(static_cast<const __nv_bfloat16*>(s.decode_product), bank,
                                static_cast<const int*>(routes.ids.data),
                                static_cast<const float*>(routes.coefficients.data), subset.kind,
                                static_cast<const int*>(subset.mask.data), output, execution,
                                shared);
        },
        validity);
}

void launch_shared_gate(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                        CudaExecutionView execution, bool input_prequantized) {
    const auto& w     = term.weights.gate_up;
    const auto stream = execution.stream();
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(s.shared_product.data), I};
    if (shared_a8(x.ne[1], w.policy)) {
        if (!input_prequantized) launch_fp8_a8_quantize(x, w.weight, s.shared_quantized, stream);
        const auto p = fp8_a8_operands(w.weight, s.shared_quantized, x.ne[1]);
        const auto run = [&]<class Sched> {
            using S = Fp8ScheduleInstance<Sched, H>;
            launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr,
                                     SwiGluTokenMajorMmaRows<S>{});
        };
        if (x.ne[1] <= 256)
            run.template operator()<A8Small>();
        else if (x.ne[1] < 2048)
            run.template operator()<A8Med>();
        else
            run.template operator()<A8Large>();
    } else {
        const auto p = fp8_a16_operands(x, w.weight);
        if (p.tokens <= 1) {
            using S = Fp8ScheduleInstance<Simt, H>;
            launch_fp8_a16_simt<S>(p, out, SwiGluPairEpilogue{}, stream, SwiGluBranchRows<1, I>{});
        } else if (p.tokens <= 8) {
            using S = Fp8ScheduleInstance<Sliced8, H>;
            launch_fp8_a16_sliced_k_mma<S>(p, out, SwiGluPairEpilogue{}, stream,
                                           SwiGluRowMajorMmaRows<S>{});
        } else if (p.tokens <= 16) {
            using S = Fp8ScheduleInstance<Sliced16, H>;
            launch_fp8_a16_sliced_k_mma<S>(p, out, SwiGluPairEpilogue{}, stream,
                                           SwiGluRowMajorMmaRows<S>{});
        } else if (p.tokens <= 64) {
            using S = Fp8ScheduleInstance<Sliced, H>;
            launch_fp8_a16_sliced_k_mma<S>(p, out, SwiGluPairEpilogue{}, stream,
                                           SwiGluRowMajorMmaRows<S>{});
        } else {
            using S = Fp8ScheduleInstance<A16, H>;
            launch_fp8_a16_mma<S>(p, out, SwiGluRowMajorMmaEpilogue{}, stream,
                                  SwiGluRowMajorMmaRows<S>{});
        }
    }
}

void launch_shared_down(const Tensor& x, const ScaledSwiGLUTerm& term, MoeEpilogue mode,
                        Tensor& destination, const Storage& s, TokenValidity validity,
                        CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto& w     = term.weights.down;
    const auto* beta  = static_cast<const float*>(term.coefficients.data);
    const bool a8     = shared_a8(x.ne[1], w.policy);
    if (a8) launch_fp8_a8_quantize(s.shared_product, w.weight, s.shared_quantized, stream);
    with_output(
        destination, mode,
        [&](auto result) {
            const SharedOutput<H, decltype(result)> out{result, beta, s.experts.routed_sum};
            if (a8) {
                const auto p = fp8_a8_operands(w.weight, s.shared_quantized, x.ne[1]);
                if (x.ne[1] <= 256) {
                    using S = Fp8ScheduleInstance<A8Small, I>;
                    launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
                } else {
                    using S = Fp8ScheduleInstance<A8Med, I>;
                    launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
                }
            } else {
                const auto p = fp8_a16_operands(s.shared_product, w.weight);
                if (p.tokens <= 1) {
                    using S = Fp8ScheduleInstance<Simt, I>;
                    launch_fp8_a16_simt<S>(p, out, LinearIdentityEpilogue{}, stream);
                } else if (p.tokens <= 8) {
                    using S = Fp8ScheduleInstance<Sliced8, I>;
                    launch_fp8_a16_sliced_k_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
                } else if (p.tokens <= 16) {
                    using S = Fp8ScheduleInstance<Sliced16, I>;
                    launch_fp8_a16_sliced_k_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
                } else if (p.tokens <= 64) {
                    using S = Fp8ScheduleInstance<Sliced, I>;
                    launch_fp8_a16_sliced_k_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
                } else {
                    using S = Fp8ScheduleInstance<A16, I>;
                    launch_fp8_a16_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
                }
            }
        },
        validity);
}
} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
