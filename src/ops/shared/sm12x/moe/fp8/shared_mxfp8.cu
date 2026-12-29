#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/sm12x/moe/fp8/launch.h"
#include "shared/sm12x/linear/epilogue/swiglu_epilogue.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma.cuh"
#include "shared/sm12x/linear/mxfp8/mxfp8_a8_tma_k64.cuh"
#include "shared/sm12x/linear/q8/q8_a16_sliced_k_mma.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"
#include "common/target_hardware.h"

namespace ninfer::ops::sm12x::moe {
namespace {
using namespace mxfp8;
using namespace fp8_native;

const std::uint8_t* codes(const Weight& w) {
    return static_cast<const std::uint8_t*>(w.qdata ? w.qdata : w.payload);
}

struct QuantizedRows {
    std::uint8_t* values;
    std::uint8_t* scales;
};

__global__ void quantize_input(const __nv_bfloat16* x, QuantizedRows dst, int hidden, int tokens,
                               DeviceValidity valid) {
    const int v     = blockIdx.x * blockDim.x + threadIdx.x;
    const int group = v / 4;
    if (group >= tokens * (hidden / 32)) return;
    const auto raw = valid.is_valid(group / (hidden / 32), tokens)
                         ? common::load_vec<uint4>(x + std::int64_t(v) * 8)
                         : uint4{};
    const unsigned bits[]{raw.x, raw.y, raw.z, raw.w};
    float2 a[4];
    float mx = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = common::bf16x2_bits_to_float2(bits[j]);
        mx   = fmaxf(mx, fmaxf(fabsf(a[j].x), fabsf(a[j].y)));
    }
    const auto mask = __activemask();
    mx              = fmaxf(mx, __shfl_xor_sync(mask, mx, 1, 4));
    mx              = fmaxf(mx, __shfl_xor_sync(mask, mx, 2, 4));
    const auto sf   = common::fp8_ue8m0_scale(mx);
    const auto word = [&](int j) {
        return unsigned(common::fp8_quant_code2(a[j].x, a[j].y, sf.inverse_scale)) |
               (unsigned(common::fp8_quant_code2(a[j + 1].x, a[j + 1].y, sf.inverse_scale)) << 16);
    };
    common::store_vec(dst.values + std::int64_t(v) * 8, make_uint2(word(0), word(2)));
    if (!(v & 3)) dst.scales[group] = sf.scale;
}

__global__ void stage_sliced_input(const __nv_bfloat16* x, __nv_bfloat16* dst, int hidden,
                                   int tokens, DeviceValidity valid) {
    const int t = blockIdx.x;
    for (int r = threadIdx.x * 8; r < hidden; r += 8 * blockDim.x) {
        const int off = t * hidden + r;
        common::store_vec(dst + off,
                          valid.is_valid(t, tokens) ? common::load_vec<uint4>(x + off) : uint4{});
    }
}

struct FloatProduct {
    float* data;
    int stride;

    __device__ void store(int row, int t, float v) const { data[t * stride + row] = v; }
};

template <class S, class Input, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void sliced(const Mxfp8A16Operands<Input>& p, Output output, Epilogue ep, int dev,
            cudaStream_t stream, Rows rows = {}) {
    constexpr auto kernel =
        native_fp8_a16_sliced_k_kernel<S, Input, std::uint8_t, Output, Epilogue, Rows>;
    constexpr int bytes = NativeFp8SlicedKStorage<S, Input, std::uint8_t>::kBytes;
    const int blocks =
        common::div_up(p.rows, S::kBlockRows) * common::div_up(p.tokens, S::kBlockTokens);
    const auto shared = common::prepare_shared<bytes, kernel>(dev);
    kernel<<<blocks, S::kThreads, shared, stream>>>(p.x, p.codes, p.scales, p.rows, p.k, p.tokens,
                                                    output, ep, rows, false);
    CUDA_CHECK(cudaGetLastError());
}

template <class G, class D>
void small(const __nv_bfloat16* x, const SharedExpertWeights& weights, int h, int i, int tokens,
           float limit, float* mid, __nv_bfloat16* out, int dev, cudaStream_t stream) {
    const auto& gu = weights.gate_up;
    const auto& dn = weights.down;
    sliced<G>(Mxfp8A16Operands<>{x, codes(gu), static_cast<const std::uint8_t*>(gu.scales), 2 * i,
                                 h, tokens},
              FloatProduct{mid, i}, SwiGluPairEpilogue<SwiGluGeneralProduct>{{nullptr, i, limit}},
              dev, stream, SwiGluBranchRows<G::kBlockRows / 2>{});
    sliced<D>(Mxfp8A16Operands<float>{mid, codes(dn), static_cast<const std::uint8_t*>(dn.scales),
                                      h, i, tokens},
              ContiguousBf16Output{out, h}, IdentityEpilogue{}, dev, stream);
}

// Consecutive panels cover the same feature rows in gate and up.
// A final partial panel is masked by the epilogue.
template <int P>
struct BranchRows {
    static constexpr bool kPaired = true;

    __device__ int weight_row(int begin, int r, int rows) const {
        return begin + r % P + (r >= P ? rows / 2 : 0);
    }
};

template <class C>
__device__ __forceinline__ void consumer_sync() {
    asm volatile("bar.sync 1, %0;" ::"r"(C::kThreads) : "memory");
}

struct RowProduct {
    float limit;
    template <class C>
    static constexpr int kSharedBytes = C::kBlockRows / 2 * C::kBlockTokens * sizeof(float);

    template <class C, bool Full>
    __device__ void finish_tile(QuantizedRows output, unsigned char* scratch,
                                float (&acc)[C::kMmaRows][C::kMmaTokens][4], int rb, int tb,
                                int rows, int tokens) const {
        constexpr int P = C::kBlockRows / 2;
        static_assert(C::kWarpsRows == 2 && P % 32 == 0);
        const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
        const int wr = warp / C::kWarpsTokens, wt = warp % C::kWarpsTokens;
        auto at = [&](int r, int t) -> float& {
            return reinterpret_cast<float*>(scratch)[t * P + (r ^ ((t & 6) << 2))];
        };
        auto calc = [&](float g, float u) {
            if (limit > 0.F) {
                g = fminf(g, limit);
                u = fmaxf(-limit, fminf(u, limit));
            }
            return g * common::rcp_approx_ftz(1.F + __expf(-g)) * u;
        };
        // The up warps publish first. Gate warps replace their partners'
        // values in place, then all consumers quantize adjacent groups of 32.
#pragma unroll
        for (int branch = 1; branch >= 0; --branch) {
            if (wr == branch) {
#pragma unroll
                for (int m = 0; m < C::kMmaRows; ++m) {
#pragma unroll
                    for (int n = 0; n < C::kMmaTokens; ++n) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int r   = m * 16 + (lane >> 2) + (j >> 1) * 8;
                            const int t   = wt * C::kWarpTokens + n * 8 + 2 * (lane & 3) + (j & 1);
                            const float v = acc[m][n][j];
                            at(r, t)      = branch ? v : calc(v, at(r, t));
                        }
                    }
                }
            }
            consumer_sync<C>();
        }
        for (int j = tid; j < C::kBlockTokens * (P / 4); j += C::kThreads) {
            const int t = j / (P / 4), r = (j % (P / 4)) * 4;
            const auto v = common::load_vec<float4>(&at(r, t));
            float mx     = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, delta, 8));
            if (!Full && (rb + r >= rows / 2 || tb + t >= tokens)) continue;
            const auto sf = common::fp8_ue8m0_scale(mx);
            const unsigned word =
                common::fp8_quant_code2(v.x, v.y, sf.inverse_scale) |
                (unsigned(common::fp8_quant_code2(v.z, v.w, sf.inverse_scale)) << 16);
            const auto off = std::int64_t(tb + t) * (rows / 2) + rb + r;
            common::store_vec(output.values + off, word);
            if (!(lane & 7)) output.scales[off / 32] = sf.scale;
        }
    }
};

struct VectorDown {
    Fp8RowSharedEpilogue join;
    DeviceValidity valid;
    template <class C>
    static constexpr int kSharedBytes = C::kBlockRows * C::kBlockTokens * sizeof(float);

    template <class C, bool Full>
    __device__ void finish_tile(__nv_bfloat16* out, unsigned char* scratch,
                                float (&acc)[C::kMmaRows][C::kMmaTokens][4], int rb, int tb,
                                int rows, int tokens) const {
        constexpr int R = C::kBlockRows, T = C::kBlockTokens;
        const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
        const int wr = warp / C::kWarpsTokens, wt = warp % C::kWarpsTokens;
        auto at = [&](int r, int t) {
            return reinterpret_cast<float*>(scratch) + t * R + (r ^ ((t & 6) << 2));
        };
        if (join.routed_sum) {
            for (int j = tid; j < T * (R / 4); j += C::kThreads) {
                const int t = j / (R / 4), r = (j % (R / 4)) * 4;
                const bool live =
                    (Full || (rb + r < rows && tb + t < tokens)) && valid.is_valid(tb + t, tokens);
                const auto off = std::int64_t(tb + t) * rows + rb + r;
                common::cp_async_zfill<16, Cache::cg>(at(r, t), join.routed_sum + (live ? off : 0),
                                                      live ? 16 : 0);
            }
            common::cp_commit();
            common::cp_wait<0>();
            consumer_sync<C>();
        }
        // Each lane owns both the load and replacement of its accumulator slots.
#pragma unroll
        for (int n = 0; n < C::kMmaTokens; ++n) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t       = wt * C::kWarpTokens + n * 8 + 2 * (lane & 3) + p;
                const float coeff = join.shared_coeff && valid.is_valid(tb + t, tokens)
                                        ? join.shared_coeff[tb + t]
                                        : 1.F;
#pragma unroll
                for (int m = 0; m < C::kMmaRows; ++m) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r   = wr * C::kWarpRows + m * 16 + (lane >> 2) + 8 * h;
                        const float v = acc[m][n][p + h * 2] * coeff;
                        *at(r, t)     = join.routed_sum ? *at(r, t) + v : v;
                    }
                }
            }
        }
        consumer_sync<C>();
        for (int j = tid; j < T * (R / 8); j += C::kThreads) {
            const int t = j / (R / 8), r = (j % (R / 8)) * 8;
            if (!Full && (tb + t >= tokens || rb + r >= rows)) continue;
            const auto off = std::int64_t(tb + t) * rows + rb + r;
            uint4 result{};
            if (join.add_residual)
                result = common::load_vec<uint4>((join.residual ? join.residual : out) + off);
            if (valid.is_valid(tb + t, tokens)) {
                auto add = [&](int k, unsigned res) {
                    auto base = common::bf16x2_bits_to_float2(res);
                    return common::pack_bf16x2(at(r, t)[2 * k] + base.x,
                                               at(r, t)[2 * k + 1] + base.y);
                };
                result = make_uint4(add(0, result.x), add(1, result.y), add(2, result.z),
                                    add(3, result.w));
            }
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(out + off), "r"(result.x),
                         "r"(result.y), "r"(result.z), "r"(result.w)
                         : "memory");
        }
    }
};

template <class S, class Rows, class Output, class Epilogue>
void project(const Mxfp8A8Operands& p, Rows rows, Output output, Epilogue ep, int dev,
             cudaStream_t stream) {
    constexpr int panel = mxfp8_tma_panel_rows<S, Rows>;
    // Descriptor bounds give zero-filled token padding on the last tile
    // without any padded workspace or access past the live token array.
    const auto x      = fp8_tma_map(p.x, p.tokens, p.k, S::kBlockTokens, 128);
    const auto w      = fp8_tma_map(p.codes, p.rows, p.k, panel, 128);
    const auto launch = [&]<bool Scaled, bool Full>() {
        constexpr auto kernel = mxfp8_a8_tma_kernel<S, Full, Scaled, 0, Output, Epilogue, Rows>;
        constexpr int bytes   = mxfp8_tma_scratch_bytes<S, Epilogue, Scaled> +
                              Mxfp8TmaStorage<S, Scaled>::kBarrierBytes;
        const auto maps = [&]() {
            if constexpr (Scaled)
                return Mxfp8ScaledTmaDescriptors{
                    x, w, mxfp8_scale_tma_map(p.x_scales, p.tokens, p.k, S::kBlockTokens),
                    mxfp8_scale_tma_map(p.scales, p.rows, p.k, panel)};
            else
                return Fp8TmaDescriptors{x, w};
        }();
        const auto blocks =
            common::div_up(p.rows, S::kBlockRows) * common::div_up(p.tokens, S::kBlockTokens);
        const auto shared = common::prepare_shared<bytes, kernel, true>(dev);
        kernel<<<blocks, S::kThreads, shared, stream>>>(maps, p, output, ep, rows, nullptr, -1, 1,
                                                        0, 0, 0);
        CUDA_CHECK(cudaGetLastError());
    };
    const bool scaled = (p.k % 512 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(p.scales) % 16 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(p.x_scales) % 16 == 0);
    const bool full   = (p.tokens % S::kBlockTokens == 0) && (p.rows % S::kBlockRows == 0);
    if (scaled) {
        if (full)
            launch.template operator()<true, true>();
        else
            launch.template operator()<true, false>();
    } else {
        if (full)
            launch.template operator()<false, true>();
        else
            launch.template operator()<false, false>();
    }
}

template <class S, class Rows, class Output, class Epilogue>
void project_k64(const Mxfp8A8Operands& p, Rows rows, Output output, Epilogue ep, int dev,
                 cudaStream_t stream) {
    constexpr int panel = mxfp8_tma_panel_rows<S, Rows>;
    const auto x        = fp8_tma_map(p.x, p.tokens, p.k, S::kBlockTokens, 64);
    const auto w        = fp8_tma_map(p.codes, p.rows, p.k, panel, 64);
    const auto launch   = [&]<bool Scaled, bool Full>() {
        constexpr auto kernel = mxfp8_a8_tma_k64_kernel<S, Full, Scaled, 0, Output, Epilogue, Rows>;
        constexpr int bytes   = mxfp8_tma_k64_scratch_bytes<S, Epilogue, Scaled> +
                                Mxfp8TmaK64Storage<S, Scaled>::kBarrierBytes;
        const auto maps = [&]() {
            if constexpr (Scaled)
                return Mxfp8ScaledTmaDescriptors{
                    x, w, mxfp8_scale_tma_map(p.x_scales, p.tokens, p.k, S::kBlockTokens),
                    mxfp8_scale_tma_map(p.scales, p.rows, p.k, panel)};
            else
                return Fp8TmaDescriptors{x, w};
        }();
        const auto blocks =
            common::div_up(p.rows, S::kBlockRows) * common::div_up(p.tokens, S::kBlockTokens);
        const auto shared = common::prepare_shared<bytes, kernel, true>(dev);
        kernel<<<blocks, S::kThreads, shared, stream>>>(maps, p, output, ep, rows, nullptr, -1, 1,
                                                        0, 0, 0);
        CUDA_CHECK(cudaGetLastError());
    };
    const bool scaled = (p.k % 512 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(p.scales) % 16 == 0) &&
                        (reinterpret_cast<std::uintptr_t>(p.x_scales) % 16 == 0);
    const bool full   = (p.tokens % S::kBlockTokens == 0) && (p.rows % S::kBlockRows == 0);
    if (scaled) {
        if (full)
            launch.template operator()<true, true>();
        else
            launch.template operator()<true, false>();
    } else {
        if (full)
            launch.template operator()<false, true>();
        else
            launch.template operator()<false, false>();
    }
}

// Q8 and MXFP8 use the same MMA fragment layout at down. Q8 uses all
// warps as consumers, so wait for the entire contraction before reusing
// the two-stage operand storage for the join.
template <class S>
struct DownSchedule : S {
    static constexpr int kWarpsTokens = S::kWarpGridTokens;
};

struct Q8Down : VectorDown {
    template <class S, bool Full>
    __device__ void finish_tile(__nv_bfloat16* out, unsigned char* scratch,
                                float (&acc)[S::kMmaRows][S::kMmaTokens][4], int rb, int tb,
                                int rows, int tokens) const {
        __syncthreads();
        VectorDown::finish_tile<DownSchedule<S>, Full>(out, scratch, acc, rb, tb, rows, tokens);
    }
};

template <class S, class Rows, class Output, class Epilogue>
void project_q8(q8::Q8LinearOperands p, Output output, Epilogue ep, int dev, cudaStream_t stream) {
    using namespace q8;
    Q8A16TmaDescriptors maps{};
    maps.x              = q8_tma_activation_map<S>(p);
    maps.codes          = q8_a16_tensor_map(const_cast<std::uint8_t*>(p.codes),
                                            CU_TENSOR_MAP_DATA_TYPE_UINT8, p.k, p.rows, p.k, S::kBlockK,
                                            Rows::kTmaRowsPerPanel, CU_TENSOR_MAP_SWIZZLE_NONE);
    constexpr int bytes = linear_mma_shared_bytes<S, Epilogue>;
    const dim3 grid(p.rows / S::kBlockRows, common::div_up(p.tokens, S::kBlockTokens));
    const auto run = [&]<bool Full>() {
        constexpr auto kernel = q8_a16_tma_mma_kernel<S, Full, Output, Epilogue, Rows>;
        common::prepare_shared<bytes, kernel>(dev);
        kernel<<<grid, S::kThreads, bytes, stream>>>(p, maps, output, ep, 0, p.tokens, -1, 1);
        CUDA_CHECK(cudaGetLastError());
    };
    if (p.tokens % S::kBlockTokens == 0)
        run.template operator()<true>();
    else
        run.template operator()<false>();
}

void shared_q8(const __nv_bfloat16* x, int tokens, const MoeFfnSpec& spec,
               const SharedExpertWeights& w, __nv_bfloat16* out, WorkspaceArena& ws, int dev,
               cudaStream_t stream, Fp8RowSharedEpilogue join) {
    using namespace q8;
    const int h = spec.hidden, i = spec.intermediate;
    auto* mid = reinterpret_cast<__nv_bfloat16*>(ws.alloc_bytes(std::size_t(tokens) * i * 2).data);
    auto operands = [&](const __nv_bfloat16* a, const Weight& m, int rows, int k) {
        return Q8LinearOperands{
            a, codes(m), static_cast<const std::uint8_t*>(m.scales), rows, k, tokens, k};
    };
    if (tokens <= 16) {
        // One weight panel serves the whole batch. Split K across warps
        // to keep enough work in flight even with a single token tile.
        using S = Q8A16SlicedKMmaSchedule<16, 8, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                          Q8ActivationStage::PaddedZero>;
        auto project_short = [&](Q8LinearOperands p, ContiguousBf16Output dst, auto act,
                                 auto rows) {
            constexpr auto kernel = q8_a16_sliced_k_mma_kernel<S, true, ContiguousBf16Output,
                                                               decltype(act), decltype(rows)>;
            const int bytes       = common::prepare_shared<S::kSharedBytes, kernel>(dev);
            kernel<<<dst.ld / rows.kOutputRowsPerCta, S::kThreads, bytes, stream>>>(p, dst, act,
                                                                                    rows, 0);
            CUDA_CHECK(cudaGetLastError());
        };
        const SwiGluSlicedKFragmentEpilogue<SwiGluGeneralProduct> act{
            {nullptr, i, spec.activation.clamp_limit}};
        project_short(operands(x, w.gate_up, 2 * i, h), {mid, i}, act, SwiGluSlicedK8Rows{i});
        project_short(operands(mid, w.down, h, i), {out, h}, IdentityEpilogue{},
                      Q8SlicedKIdentityRows{});
        return;
    }
    const auto gate = [&]<class G>() {
        const SwiGluRowMajorMmaEpilogue<SwiGluGeneralProduct> act{
            {nullptr, i, spec.activation.clamp_limit}};
        project_q8<G, SwiGluRowMajorMmaRows<G>>(operands(x, w.gate_up, 2 * i, h),
                                                ContiguousBf16Output{mid, i}, act, dev, stream);
    };
    if (tokens <= 128)
        gate.template
        operator()<Q8A16TmaMmaSchedule<32, 64, 32, 16, 3, 8, 0, 64, true, false, true, false, 2>>();
    else if (tokens <= 288 || tokens > 2048)
        gate.template
        operator()<Q8A16TmaMmaSchedule<64, 96, 64, 16, 2, 8, 0, 64, true, false, true, false, 2>>();
    else if (tokens > 1024)
        gate.template operator()<
            Q8A16TmaMmaSchedule<64, 128, 64, 16, 2, 8, 0, 64, true, true, true>>();
    else
        gate.template operator()<
            Q8A16TmaMmaSchedule<32, 128, 32, 32, 2, 8, 0, 64, true, false, true, false, 2>>();
    using D = Q8A16TmaMmaSchedule<64, 64, 32, 16, 2, 8, 0, 64, true, true, true>;
    project_q8<D, Q8MmaIdentityRows<D>>(operands(mid, w.down, h, i), out, Q8Down{{join, {}}}, dev,
                                        stream);
}
} // namespace

void launch_shared_tma(const __nv_bfloat16* x, int tokens, const MoeFfnSpec& spec,
                       const SharedExpertWeights& weights, DeviceValidity validity,
                       __nv_bfloat16* out, WorkspaceArena& ws, int dev, cudaStream_t stream,
                       Fp8RowSharedEpilogue join) {
    if (spec.gate_up_qtype == QType::Q8_G32_FP16)
        return shared_q8(x, tokens, spec, weights, out, ws, dev, stream, join);
    const int h = spec.hidden, i = spec.intermediate;
    const float limit = spec.activation.kind == MoeActivationKind::ClampedSwiGlu
                            ? spec.activation.clamp_limit
                            : 0.F;
    if (tokens <= 8) {
        if (validity.valid_columns || validity.active_limit) {
            stage_sliced_input<<<tokens, 128, 0, stream>>>(x, out, h, tokens, validity);
            CUDA_CHECK(cudaGetLastError());
            x = out;
        }
        auto* mid =
            reinterpret_cast<float*>(ws.alloc_bytes(std::size_t(i) * tokens * sizeof(float)).data);
        if (tokens <= 4)
            small<NativeFp8A16SlicedKSchedule<8, 2, 8, 256, 2>,
                  NativeFp8A16SlicedKSchedule<8, 2, 8, 128, 1>>(x, weights, h, i, tokens, limit,
                                                                mid, out, dev, stream);
        else
            small<NativeFp8A16SlicedKSchedule<16, 8, 8, 128, 1>,
                  NativeFp8A16SlicedKSchedule<16, 8, 4, 128, 2>>(x, weights, h, i, tokens, limit,
                                                                 mid, out, dev, stream);
        return;
    }
    const auto alloc = [&](int k) {
        const auto size = std::size_t(k) * tokens;
        return QuantizedRows{reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(size).data),
                             reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(size / 32).data)};
    };
    const auto input = alloc(h), product = alloc(i);
    quantize_input<<<common::div_up(tokens * (h / 8), 256), 256, 0, stream>>>(x, input, h, tokens,
                                                                              validity);
    CUDA_CHECK(cudaGetLastError());
    const auto operands = [&](QuantizedRows a, const Weight& w, int rows, int k) {
        return Mxfp8A8Operands{
            a.values, a.scales, codes(w), static_cast<const std::uint8_t*>(w.scales),
            rows,     k,        tokens};
    };
    auto gate = [&]<class S>() {
        project<S>(operands(input, weights.gate_up, 2 * i, h), BranchRows<S::kBlockRows / 2>{},
                   product, RowProduct{limit}, dev, stream);
    };
    auto down = [&]<class S>() {
        project<S>(operands(product, weights.down, h, i), Fp8IdentityRows{}, out,
                   VectorDown{join, validity}, dev, stream);
    };
    auto gate_k64 = [&]<class S>() {
        project_k64<S>(operands(input, weights.gate_up, 2 * i, h), BranchRows<S::kBlockRows / 2>{},
                       product, RowProduct{limit}, dev, stream);
    };
    auto down_k64 = [&]<class S>() {
        project_k64<S>(operands(product, weights.down, h, i), Fp8IdentityRows{}, out,
                       VectorDown{join, validity}, dev, stream);
    };
    const int sms   = common::target_chip_profile().sm_count;
    using Short     = Mxfp8A8TmaSchedule<64, 64, 128, 32, 16, 2, 1, 2, true>;
    using ShortDown = Mxfp8A8TmaSchedule<32, 64, 128, 16, 32, 2, 1, 2, true, 2>;
    using Medium    = Mxfp8A8TmaSchedule<64, 128, 128, 32, 32, 3, 1, 8, true>;
    if (tokens <= 192) {
        gate.template operator()<Short>();
        if (tokens <= 96 && common::div_up(h, 64) * common::div_up(tokens, 64) < sms * 2) {
            down.template operator()<ShortDown>();
        } else {
            down.template operator()<Short>();
        }
    } else if (tokens <= 384) {
        gate.template operator()<Medium>();
        down.template operator()<Medium>();
    } else {
        const auto cost = [&](int rows, int bm, int bn) {
            const int tiles = common::div_up(rows, bm) * common::div_up(tokens, bn);
            return common::div_up(tiles, sms) * bm * bn;
        };
        if (tokens >= 512 && cost(2 * i, 128, 256) <= cost(2 * i, 128, 128))
            gate_k64.template operator()<Mxfp8A8TmaK64Schedule<128, 256, 64, 64, 3, 1, 8>>();
        else
            gate_k64.template operator()<Mxfp8A8TmaK64Schedule<128, 128, 64, 32, 3, 1, 8>>();
        if (cost(h, 96, 128) <= cost(h, 128, 128))
            down_k64.template operator()<Mxfp8A8TmaK64Schedule<96, 128, 48, 32, 3, 1, 8>>();
        else
            down_k64.template operator()<Mxfp8A8TmaK64Schedule<128, 128, 32, 64, 3, 1, 8>>();
    }
}

} // namespace ninfer::ops::sm12x::moe
