#pragma once
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/dispatch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/tma_up.cuh"
#include <cuda_fp8.h>
#include <cooperative_groups.h>

namespace ninfer::ops::detail::hc::mix::fp8 {
template <bool Unit, bool Streaming = false, bool InPlace = false>
__device__ __forceinline__ common::Bf16x8Pack combine_pack(hc::Operands o, std::int64_t token,
                                                           std::int64_t row, int d,
                                                           float coefficient, float& sum) {
    constexpr int H     = Hc2048::kWidth;
    constexpr Form Kind = Unit ? Form::AddNorm : Form::CombineNorm;
    const auto* input   = static_cast<const Bf*>(o.input) + row * H + d;
    const uint4 bits    = Streaming ? common::streaming_load(reinterpret_cast<const uint4*>(input))
                                    : common::load_vec<uint4>(input);
    auto v              = common::load_vec<common::Bf16x8Pack>(&bits);
    const auto b =
        common::load_vec<common::Bf16x8Pack>(static_cast<const Bf*>(o.block) + token * H + d);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        v.pair[p]    = hc::update<Kind>(v.pair[p], b.pair[p], coefficient);
        const auto x = __bfloat1622float2(v.pair[p]);
        sum += x.x * x.x + x.y * x.y;
    }
    auto* dest        = static_cast<Bf*>(o.residual) + row * H + d;
    const auto packed = common::load_vec<uint4>(&v);
    if constexpr (InPlace) {
        asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(dest), "r"(packed.x),
                     "r"(packed.y), "r"(packed.z), "r"(packed.w)
                     : "memory");
    } else if constexpr (Streaming) {
        // The up projection consumes these words after down has streamed its FP8 operands.
        asm volatile("st.global.wb.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(dest),
                     "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w),
                     "l"(common::l2_retained_policy())
                     : "memory");
    } else
        common::store_vec(dest, packed);
    return v;
}

// One CTA owns all four streams, the activation scale, and the four injection dots.
template <bool Unit, bool Inject, int Threads, bool InPlace>
__global__ __launch_bounds__(Threads) void combine_norm_encode(hc::Operands o, const Bf* injection,
                                                               std::uint8_t* codes, float* scales,
                                                               float* inverses, float* next) {
    constexpr int H = Hc2048::kWidth, K = Hc2048::kTotal;
    constexpr int StreamThreads = Threads / 4, Warps = Threads / 32, Slots = K / (Threads * 8);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int stream = tid / StreamThreads, local = tid % StreamThreads;
    const auto m            = std::int64_t(blockIdx.x);
    const auto row          = m * 4 + stream;
    const float coefficient = Unit ? 1.F : o.injection[row];
    common::Bf16x8Pack values[Slots];
    float sum = 0.F;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const int d = (local + i * StreamThreads) * 8;
        values[i]   = combine_pack<Unit, true, InPlace>(o, m, row, d, coefficient, sum);
    }
    __shared__ float sums[Warps], inv[4], maxima[Warps], dots[4][Warps], quant;
    sum = common::warp_reduce_sum(sum);
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    if (local == 0) {
        sum = sums[warp];
#pragma unroll
        for (int w = 1; w < StreamThreads / 32; ++w) sum += sums[warp + w];
        inverses[row] = inv[stream] = rsqrtf(sum * (1.F / H) + o.epsilon);
    }
    __syncthreads();
    const float inverse = inv[stream];
    float maximum       = 0, dot[4]{};
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const int k = stream * H + (local + i * StreamThreads) * 8;
        const auto gain =
            common::load_vec<common::Bf16x8Pack>(static_cast<const Bf*>(o.weight) + k);
        float2 x[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            values[i].pair[p] = normalize_pair(values[i].pair[p], gain.pair[p], inverse);
            x[p]              = __bfloat1622float2(values[i].pair[p]);
            maximum           = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
        }
        if constexpr (Inject) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const auto w = common::load_vec<common::Bf16x8Pack>(injection + s * K + k);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const auto y = __bfloat1622float2(w.pair[p]);
                    dot[s]       = fmaf(x[p].x, y.x, dot[s]);
                    dot[s]       = fmaf(x[p].y, y.y, dot[s]);
                }
            }
        }
    }
    maximum = common::warp_max(maximum);
    if (lane == 0) maxima[warp] = maximum;
    if constexpr (Inject) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float v = common::warp_reduce_sum(dot[s]);
            if (lane == 0) dots[s][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        maximum = common::warp_max(lane < Warps ? maxima[lane] : 0.F);
        if (lane == 0) scales[m] = quant = maximum / 448.F;
    }
    if constexpr (Inject) {
        if (warp < 4) {
            const float v = common::warp_reduce_sum(lane < Warps ? dots[warp][lane] : 0.F);
            if (lane == 0) next[m * 4 + warp] = 2.F * common::sigmoid(v * .25F);
        }
    }
    __syncthreads();
    const float multiplier = quant > 0.F ? 1.F / quant : 0.F;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        alignas(8) std::uint16_t packed[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const auto v = __bfloat1622float2(values[i].pair[p]);
            packed[p]    = __nv_cvt_float2_to_fp8x2(make_float2(v.x * multiplier, v.y * multiplier),
                                                    __NV_SATFINITE, __NV_E4M3);
        }
        common::store_vec(codes + row * H + (local + i * StreamThreads) * 8,
                          common::load_vec<uint2>(packed));
    }
}

// One CTA owns a stream. Each K segment supplies its scale and BF16 injection partials
// to the down reduction. The normalized words live only in registers.
template <class S, bool Unit, bool Inject>
__global__ __launch_bounds__(256) void combine_stream_encode(hc::Operands o, const Bf* weight,
                                                             std::uint8_t* codes, float* controls,
                                                             float* inverses) {
    constexpr int H = S::kWidth, Parts = S::kSegmentPartitions, LocalParts = Parts / 4;
    static_assert(Parts >= 4 && Parts <= 32);
    constexpr int WarpsPerPart = 8 / LocalParts;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4,
              s     = blockIdx.x % 4;
    const int start = (t * 4 + s) * H + tid * 8;
    float sum       = 0;
    const int row   = t * 4 + s;
    const auto v    = combine_pack<Unit>(o, t, row, tid * 8, Unit ? 1.F : o.injection[row], sum);
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = common::block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverses[t * 4 + s] = inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const auto gain =
        common::load_vec<common::Bf16x8Pack>(static_cast<const Bf*>(o.weight) + s * H + tid * 8);
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p]    = __bfloat1622float2(normalize_pair(v.pair[p], gain.pair[p], inverse));
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto w = common::load_vec<common::Bf16x8Pack>(weight + (j * 4 + s) * H + tid * 8);
            float a      = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a      = fmaf(x[p].x, y.x, a);
                a      = fmaf(x[p].y, y.y, a);
            }
            a = common::warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = common::warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE,
                                           __NV_E4M3);
    common::store_vec(codes + start, common::load_vec<uint2>(bits));
}

// A cluster owns the complete rank for a token tile. Its CTAs exchange only maxima
// through distributed shared memory. Down activations stay on chip through SiLU and encoding.
// Reuse dynamic MMA scratch so the TMA buffer retains its base swizzle alignment.
struct EncodeDownOutput {
    std::uint8_t* codes;
    float* scales;
};

struct EncodeDown {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 1) * sizeof(float);

    template <class S, bool Full, class A>
    __device__ void finish_tile(EncodeDownOutput out, unsigned char* smem, A& v, int row, int first,
                                int, int tokens) const {
        constexpr int R = S::kBlockRows, T = S::kBlockTokens;
        constexpr int Groups = Hc2048::kRank / R;
        static_assert(R % 32 == 0);
        const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
        float* values = reinterpret_cast<float*>(smem);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    values[(t + (i / 2) * 8) * R + r + i % 2] = common::silu(v[mt][mr][i] * .25F);
            }
        }
        __syncthreads();
        const auto cluster = cooperative_groups::this_cluster();
        float* maxima      = values + R * T;
        const auto bound   = [&](int t) {
            float top = 0;
#pragma unroll
            for (int i = 0; i < (R + 63) / 64; ++i) {
                if (lane + i * 32 >= R / 2) continue;
                const auto pair = common::load_vec<float2>(values + t * R + (lane + i * 32) * 2);
                top             = fmaxf(top, fmaxf(fabsf(pair.x), fabsf(pair.y)));
            }
            return common::warp_max(top);
        };
        if constexpr (Groups > 1) {
            for (int t = warp; t < T; t += S::kConsumerWarps) {
                const float top = bound(t);
                if (lane == 0) maxima[t] = top;
            }
            cluster.sync();
        }
        for (int t = warp; t < T; t += S::kConsumerWarps) {
            if (!Full && first + t >= tokens) continue;
            float maximum = 0;
            if constexpr (Groups == 1)
                maximum = bound(t);
            else {
#pragma unroll
                for (int g = 0; g < Groups; ++g)
                    maximum = fmaxf(maximum, *cluster.map_shared_rank(maxima + t, g));
            }
            const float scale = maximum / 448.F;
            if (lane == 0 && row == 0) out.scales[first + t] = scale;
            const float inv = scale > 0 ? 1.F / scale : 0.F;
#pragma unroll
            for (int i = 0; i < (R + 63) / 64; ++i) {
                if (lane + i * 32 >= R / 2) continue;
                const auto x = common::load_vec<float2>(values + t * R + (lane + i * 32) * 2);
                reinterpret_cast<std::uint16_t*>(
                    out.codes)[std::int64_t(first + t) * (Hc2048::kRank / 2) + row / 2 + lane +
                               i * 32] = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv),
                                                                  __NV_SATFINITE, __NV_E4M3);
            }
        }
        if constexpr (Groups > 1) cluster.sync();
    }
};

template <class S>
void launch_cluster_down(Fp8A8Operands a, EncodeDownOutput output, cudaStream_t stream) {
    constexpr int Groups = Hc2048::kRank / S::kBlockRows;
    // Consecutive CTAs in a cluster must cover the same tokens and all row tiles.
    static_assert(S::kRaster == Fp8MmaRaster::RowFast && Hc2048::kRank % S::kBlockRows == 0);
    static_assert(Groups <= 8 && (Groups & (Groups - 1)) == 0);
    const Fp8TmaDescriptors maps{fp8_tma_map(a.x, a.tokens, a.k, S::kBlockTokens, S::kBlockK),
                                 fp8_tma_map(a.codes, a.rows, a.k, S::kBlockRows, S::kBlockK)};
    cudaLaunchAttribute attr{};
    attr.id             = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {Groups, 1, 1};
    common::for_each_token_slice(a.tokens, S::kBlockTokens, [&](int offset, int count) {
        const auto submit = [&]<bool Full>() {
            constexpr auto kernel = fp8_a8_tma_mma_kernel<S, Full, EncodeDownOutput, EncodeDown>;
            constexpr int bytes   = fp8_tma_scratch_bytes<S, EncodeDown> + S::kBarrierBytes;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim          = dim3(Groups * common::div_up(count, S::kBlockTokens));
            cfg.blockDim         = dim3(S::kThreads);
            cfg.dynamicSmemBytes = common::prepare_shared<bytes, kernel, true>();
            cfg.stream           = stream;
            cfg.attrs            = &attr;
            cfg.numAttrs         = 1;
            CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, maps, a, output, EncodeDown{},
                                          Fp8IdentityRows{}, offset, count, Fp8TmaSplitKPlan{},
                                          static_cast<float*>(nullptr)));
        };
        if (count % S::kBlockTokens == 0)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
}
} // namespace ninfer::ops::detail::hc::mix::fp8
