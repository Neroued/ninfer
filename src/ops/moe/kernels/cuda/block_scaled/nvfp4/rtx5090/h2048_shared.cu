#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_internal.h"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_small_batch.cuh"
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
constexpr int kSharedMma = 16;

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

template <int Warps, bool Small, bool Packed>
__global__ __launch_bounds__(Warps * 32, 2) void decode_control_shared(
    const __nv_bfloat16* x, const __nv_bfloat16* control, Fp8A16Operands shared, float* scores,
    __nv_bfloat16* product, TokenValidity validity, PackedRows input, float divisor) {
    static_assert(I == 2 * E);
    constexpr int vectors = H / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!threadIdx.x) pdl::trigger_dependents();
    const int token = Small ? blockIdx.y : 0;
    x += token * H;
    if constexpr (Small) {
        __shared__ __align__(16) __nv_bfloat16 activations[H];
        for (int i = threadIdx.x; i < vectors; i += Warps * 32)
            common::store_vec(activations + i * 8, common::load_vec<uint4>(x + i * 8));
        __syncthreads();
        x = activations;
    }
    scores += token * Shape::score_rows;
    product += token * I;
    if constexpr (Packed) {
        if (!blockIdx.x && threadIdx.x < H / 16) {
            const auto q = common::quantize_nvfp4_k16(x + threadIdx.x * 16, divisor);
            common::store_vec(input.codes + token * (H / 2) + threadIdx.x * 8,
                              make_uint2(q.codes_lo, q.codes_hi));
            input.scales[token * (H / 16) + threadIdx.x] = q.scale;
        }
    }
    const int task = blockIdx.x * Warps + warp;
    if (task >= E + I + 1 || !validity.contains(token)) return;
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

template <bool Group>
__global__ void decode_select(const float* scores, int* ids, float* coefficients, float* beta,
                              TokenValidity validity, int tokens, SmallGroups groups) {
    __shared__ float logits[Group ? E / 32 : 1][K];
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    if constexpr (Group) {
        const int warp = threadIdx.x / 32;
        for (int t = warp; t < tokens; t += blockDim.x / 32)
            routing::select_experts<Shape, true>(scores + t * Shape::score_rows, ids + t * K,
                                                 coefficients + t * K, beta + t, logits[warp],
                                                 validity.contains(t));
        __syncthreads();
        small::compact(ids, tokens, groups);
    } else {
        routing::select_experts<Shape, true>(scores, ids, coefficients, beta, logits[0],
                                             validity.contains(0));
    }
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

    template <int Rows, int Warps>
    __device__ void batch(int warp, int tokens, int first,
                          float (&dense)[kSmallBatch][Rows]) const {
        const int lane = threadIdx.x % 32;
        for (int r = warp; r < Rows; r += Warps) {
            const auto* w     = p.codes + (first + r) * I + lane * 8;
            const auto a      = widen8(common::load_vec<uint2>(w)),
                       b      = widen8(common::load_vec<uint2>(w + 256));
            const float scale = __bfloat162float(p.scales[first + r]);
            for (int t = 0; t < tokens; ++t) {
                float v = 0;
                if (validity.contains(t)) {
                    const auto* x = p.x + t * I + lane * 8;
                    v = common::warp_reduce_sum(dot8(common::load_vec<uint4>(x + 256), b,
                                                     dot8(common::load_vec<uint4>(x), a, 0))) *
                        beta[t] * scale;
                }
                if (!lane) dense[t][r] = v;
            }
        }
    }

    template <int Rows>
    __device__ __forceinline__ void accumulate(int token, int first_row, float (&total)[Rows]) {
        if (!validity.contains(token)) return;
        const int lane = threadIdx.x & 31;
        const auto x0  = common::load_vec<uint4>(p.x + token * I + lane * 8);
        const auto x1  = common::load_vec<uint4>(p.x + token * I + lane * 8 + 256);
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

void launch_small(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                  ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue mode,
                  Tensor& dst, const Storage& s, TokenValidity validity,
                  CudaExecutionView execution, bool shared_prepared) {
    const int tokens  = x.ne[1];
    const auto stream = execution.stream();
    const auto* ids   = static_cast<const int*>(routes.ids.data);
    const auto* alpha = static_cast<const float*>(routes.coefficients.data);
    const auto* mask  = static_cast<const int*>(subset.mask.data);
    if (!shared_prepared) {
        small::group_routes<<<1, E, 0, stream>>>(ids, tokens, s.small);
        CUDA_CHECK(cudaGetLastError());
        if (shared) launch_shared_gate(x, *shared, s, execution);
    }
    const auto run = [&]<bool Packed>() {
        constexpr int Stripes   = Packed ? 2 : 1;
        constexpr int gate_rows = Packed ? 16 : 8, down_rows = (Packed ? 8 : 4) * Stripes;
        const float gu = Packed ? experts.activation_calibration.gate_up.scalar_divisor() : 0;
        const float dn = Packed ? experts.activation_calibration.down.scalar_divisor() : 0;
        const int blocks =
            std::min(tokens * K * (I / gate_rows), execution.multiprocessor_count() * 6);
        CUDA_CHECK(pdl::launch_dependent({blocks, 256, 0, stream}, small::vector_gate<Packed>,
                                         static_cast<const __nv_bfloat16*>(x.data),
                                         experts.bank.gate_up, s.small, subset.kind, mask,
                                         s.decode_product, s.small_input, s.small_product, gu, dn));
        with_output(
            dst, mode,
            [&](auto out) {
                const auto down = [&](auto dense) {
                    using Shared = decltype(dense);
                    constexpr int threads =
                        (8 + 2 * !std::is_same_v<Shared, decode::NoShared>)*32 * Stripes;
                    CUDA_CHECK(pdl::launch_dependent(
                        {H / down_rows, threads, 0, stream},
                        small::vector_down<Packed, down_rows, Stripes, decltype(out), Shared>,
                        s.decode_product, s.small_product, experts.bank.down, s.small, alpha,
                        subset.kind, mask, tokens, dn, out, dense));
                };
                if (shared)
                    down(DecodeSharedDown{
                        fp8_a16_operands(s.shared_product, shared->weights.down.weight),
                        static_cast<const float*>(shared->coefficients.data), validity});
                else
                    down(decode::NoShared{});
            },
            validity);
    };
    if (shared_prepared && s.small_input.codes)
        run.template operator()<true>();
    else
        run.template operator()<false>();
}

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, const Tensor& coefficient,
                                  const routing::RouteStorage& router, const Storage& storage,
                                  TokenValidity validity, CudaExecutionView execution) {
    const int tokens = x.ne[1];
    if (tokens > kSmallBatch) return false;
    const auto stream   = execution.stream();
    constexpr int warps = 5;
    const int blocks    = common::div_up(E + I + 1, warps);
    const bool packed   = storage.small_input.codes != nullptr;
    const auto control  = packed        ? decode_control_shared<warps, true, true>
                          : tokens == 1 ? decode_control_shared<warps, false, false>
                                        : decode_control_shared<warps, true, false>;
    control<<<dim3(blocks, tokens), warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weights.control.qdata),
        fp8_a16_operands(x, weights.shared.gate_up.weight), router.scores,
        static_cast<__nv_bfloat16*>(storage.shared_product.data), validity, storage.small_input,
        packed ? weights.routed.activation_calibration.gate_up.scalar_divisor() : 1.F);
    CUDA_CHECK(cudaGetLastError());
    const auto select = tokens == kDecode ? decode_select<false> : decode_select<true>;
    CUDA_CHECK(pdl::launch_dependent(
        {1, tokens == kDecode ? 32 : E, 0, stream}, select, router.scores,
        static_cast<int*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
        static_cast<float*>(coefficient.data), validity, tokens, storage.small));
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
