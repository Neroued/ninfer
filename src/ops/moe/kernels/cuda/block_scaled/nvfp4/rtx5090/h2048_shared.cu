#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_i512_e256_k8.h"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

#include "core/pdl.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "ops/linear/swiglu/row_major_mma_epilogue.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden, I = Shape::intermediate;
constexpr int K = Shape::top_k, E = Shape::experts;

__device__ float dot8(uint4 x, uint4 w, float sum) {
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

__device__ uint4 widen8(uint2 codes) {
    return make_uint4(common::fp8_e4m3x2_to_bf16x2_bits(codes.x & 65535),
                      common::fp8_e4m3x2_to_bf16x2_bits(codes.x >> 16),
                      common::fp8_e4m3x2_to_bf16x2_bits(codes.y & 65535),
                      common::fp8_e4m3x2_to_bf16x2_bits(codes.y >> 16));
}

template <int Warps>
__global__ __launch_bounds__(Warps * 32, 2) void decode_control_shared(
    const __nv_bfloat16* x, const __nv_bfloat16* control, Fp8A16Operands shared, float* scores,
    __nv_bfloat16* product, TokenValidity validity) {
    constexpr int vectors = H / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!threadIdx.x) pdl::trigger_dependents();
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
    __shared__ float selected[K];
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    routing::select_experts<Shape, true>(scores, ids, coefficients, beta, selected,
                                         validity.contains(0));
}

template <class Output>
struct SharedOutput {
    Output output;
    const float* beta;
    const float* routed;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int index     = token * H + row;
        const bool live     = output.is_live(token);
        const float initial = output.initial(index, live);
        const float local   = routed ? routed[index] : 0;
        output.store(index, fmaf(beta[token], value, initial + local), live);
    }

    __device__ __forceinline__ void store_eight(int row, int token, const float* values) const {
        const int index = token * H + row;
        const bool live = output.is_live(token);
        float4 first{}, second{};
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            if (output.add_residual) {
                if (!live) return;
                const auto bits = common::load_vec<uint4>(output.data + index);
                const auto a    = common::bf16x2_bits_to_float2(bits.x);
                const auto b    = common::bf16x2_bits_to_float2(bits.y);
                const auto c    = common::bf16x2_bits_to_float2(bits.z);
                const auto d    = common::bf16x2_bits_to_float2(bits.w);
                first           = make_float4(a.x, a.y, b.x, b.y);
                second          = make_float4(c.x, c.y, d.x, d.y);
            }
        }
        if (live) {
            const float weight = beta[token];
            const auto combine = [&](int offset, float4 initial) {
                const auto local =
                    routed ? common::load_vec<float4>(routed + index + offset) : float4{};
                const auto part = common::load_vec<float4>(values + offset);
                return make_float4(fmaf(weight, part.x, initial.x + local.x),
                                   fmaf(weight, part.y, initial.y + local.y),
                                   fmaf(weight, part.z, initial.z + local.z),
                                   fmaf(weight, part.w, initial.w + local.w));
            };
            first  = combine(0, first);
            second = combine(4, second);
        }
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            common::store_vec(output.data + index,
                              make_uint4(common::pack_bf16x2(first.x, first.y),
                                         common::pack_bf16x2(first.z, first.w),
                                         common::pack_bf16x2(second.x, second.y),
                                         common::pack_bf16x2(second.z, second.w)));
        } else {
            common::store_vec(output.data + index, first);
            common::store_vec(output.data + index + 4, second);
        }
    }
};

struct SharedA8Epilogue {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 8) * sizeof(float);

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int, int token_end) const {
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        constexpr int stride  = S::kBlockRows + 8;
        const int tid = threadIdx.x - producers, warp = tid / 32, lane = tid % 32;
        const int token        = (warp / S::kWarpsRows) * S::kWarpTokens + lane / 4;
        const int row          = (warp % S::kWarpsRows) * S::kWarpRows + 2 * (lane & 3);
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" : : "r"(threads) : "memory");
            else
                __syncthreads();
        };
        auto* tile = reinterpret_cast<float*>(scratch);
        // The contraction has released its input staging. Transpose the FP32
        // fragments so each group of lanes can load and store consecutive rows.
#pragma unroll
        for (int n = 0; n < S::kMmaTokens; ++n) {
            const int t = token + n * 16;
#pragma unroll
            for (int m = 0; m < S::kMmaRows; ++m) {
                const int r = row + m * 8;
                *reinterpret_cast<float2*>(tile + t * stride + r) =
                    make_float2(acc[n][m][0], acc[n][m][1]);
                *reinterpret_cast<float2*>(tile + (t + 8) * stride + r) =
                    make_float2(acc[n][m][2], acc[n][m][3]);
            }
        }
        synchronize();
        constexpr int vectors = S::kBlockRows / 8;
        for (int item = tid; item < S::kBlockTokens * vectors; item += threads) {
            const int t = item / vectors;
            const int r = (item % vectors) * 8;
            if (Full || token_begin + t < token_end)
                output.store_eight(row_begin + r, token_begin + t, tile + t * stride + r);
        }
    }
};

using SmallShared =
    Fp8A16SimtSchedule<4, 2, 16, 4, 4, Fp8SimtActivationAccess::TokenPacked, Fp8CodeCache::Default,
                       1, Fp8SimtBlockOrder::RowsContiguous, 2>;

struct DecodeSharedDown {
    Fp8A16Operands p;
    const float* beta;
    TokenValidity validity;

    template <int Rows>
    __device__ __forceinline__ void accumulate(int token, int first_row, float (&total)[Rows]) {
        if (!validity.contains(token)) return;
        const int lane = threadIdx.x & 31;
        const auto x0  = common::load_vec<uint4>(p.x + lane * 8);
        const auto x1  = common::load_vec<uint4>(p.x + lane * 8 + 256);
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

} // namespace

void launch_decode_down(const ExpertMatrixDeviceView& bank, const ExpertRoutes& routes,
                        ExpertSubset subset, const ScaledSwiGLUTerm& term, MoeEpilogue mode,
                        Tensor& destination, const Storage& s, TokenValidity validity,
                        CudaExecutionView execution) {
    const DecodeSharedDown shared{fp8_a16_operands(s.shared_product, term.weights.down.weight),
                                  static_cast<const float*>(term.coefficients.data), validity};
    with_output(
        destination, mode,
        [&](auto output) {
            decode::launch_down(s.decode_product, bank, static_cast<const int*>(routes.ids.data),
                                static_cast<const float*>(routes.coefficients.data), subset.kind,
                                static_cast<const int*>(subset.mask.data), output, execution,
                                shared);
        },
        validity);
    CUDA_CHECK(cudaGetLastError());
}

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, const Tensor& coefficient,
                                  const routing::RouteStorage& router, const Storage& storage,
                                  TokenValidity validity, CudaExecutionView execution) {
    if (x.ne[1] != 1 || !routes.ids.data ||
        weights.shared.gate_up.weight.qtype != QType::FP8_E4M3FN_ROW_BF16)
        return false;
    const auto stream   = execution.stream();
    constexpr int warps = 5;
    decode_control_shared<warps><<<execution.multiprocessor_count(), warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weights.control.qdata),
        fp8_a16_operands(x, weights.shared.gate_up.weight), router.scores,
        static_cast<__nv_bfloat16*>(storage.shared_product.data), validity);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(pdl::launch_dependent({1, 32, 0, stream}, decode_select, router.scores,
                                     static_cast<int*>(routes.ids.data),
                                     static_cast<float*>(routes.coefficients.data),
                                     static_cast<float*>(coefficient.data), validity));
    return true;
}

void launch_shared_gate(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                        CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto& w     = term.weights.gate_up;
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(s.shared_product.data), I};
    if (shared_a8(x.ne[1], w.policy)) {
        launch_fp8_a8_quantize(x, w.weight, s.shared_quantized, stream);
        const auto p = fp8_a8_operands(w.weight, s.shared_quantized, x.ne[1]);
        if (x.ne[1] <= 64) {
            using S = Fp8ScheduleInstance<Fp8A8T16R64K128, H>;
            launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream,
                                 SwiGluTokenMajorMmaRows<S>{});
        } else {
            const auto launch = [&]<class Schedule> {
                using S = Fp8ScheduleInstance<Schedule, H>;
                launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr,
                                         SwiGluTokenMajorMmaRows<S>{});
            };
            if (x.ne[1] <= 256)
                launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
            else if (x.ne[1] <= 512)
                launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
            else if (x.ne[1] < 2048)
                launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
            else
                launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
        }
    } else {
        const auto p = fp8_a16_operands(x, w.weight);
        if (x.ne[1] < kSharedMma) {
            using S = Fp8ScheduleInstance<SmallShared, H>;
            launch_fp8_a16_simt<S>(p, out, SwiGluPairEpilogue{}, stream, SwiGluBranchRows<1, I>{});
        } else if (x.ne[1] <= 64) {
            using S = Fp8ScheduleInstance<Fp8SlicedInstance<32, 4, 1>, H>;
            launch_fp8_a16_sliced_k_mma<S>(p, out, SwiGluPairEpilogue{}, stream,
                                           SwiGluRowMajorMmaRows<S>{});
        } else {
            using S = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>, H>;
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
            const SharedOutput out{result, beta, s.experts.routed_sum};
            if (a8) {
                const auto p = fp8_a8_operands(w.weight, s.shared_quantized, x.ne[1]);
                if (x.ne[1] <= 64) {
                    using S = Fp8ScheduleInstance<Fp8A8T16R64K128, I>;
                    launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
                } else if (x.ne[1] <= 256) {
                    using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>, I>;
                    launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
                } else {
                    using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>, I>;
                    launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
                }
            } else {
                const auto p = fp8_a16_operands(s.shared_product, w.weight);
                if (x.ne[1] < kSharedMma) {
                    using S = Fp8ScheduleInstance<SmallShared, I>;
                    launch_fp8_a16_simt<S>(p, out, LinearIdentityEpilogue{}, stream);
                } else if (x.ne[1] <= 64) {
                    using S = Fp8ScheduleInstance<Fp8SlicedInstance<32, 4, 1>, I>;
                    launch_fp8_a16_sliced_k_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
                } else {
                    using S = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>, I>;
                    launch_fp8_a16_mma<S>(p, out, LinearIdentityEpilogue{}, stream);
                }
            }
        },
        validity);
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
