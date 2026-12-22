#pragma once

#include "pdl.cuh"
#include "shared/sm12x/moe/routing/dense_scores.cuh"
#include "shared/sm12x/moe/routing/selection.h"
#include "shared/cuda/primitives/math.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

struct RoutingBias {
    const float* text;
    const float* image;
    const std::uint8_t* mask;

    __device__ const float* operator()(int t) const { return mask && mask[t] ? image : text; }
};

__device__ __forceinline__ float sqrt_softplus(float logit, float temperature) {
    return sqrtf(fmaxf(common::softplus(logit / temperature), 0.F));
}

template <MoeRoutingKind Kind>
__device__ __forceinline__ float route_score(float logit, float temperature) {
    if constexpr (Kind == MoeRoutingKind::TopKSqrtSoftplus) {
        return sqrt_softplus(logit, temperature);
    }
    return 1.F / (1.F + __expf(-logit));
}

__device__ __forceinline__ float weight_multiplier(float sum, float scale, float epsilon,
                                                   bool normalize) {
    return normalize ? (sum > 0.F ? scale / (sum + epsilon) : 0.F) : scale;
}

// Decode: each CTA owns 16 experts and slices the dot product over its warps.
// A common permutation of K in both operands lets each lane feed two MMA
// instructions from contiguous 128-bit loads without a shared memory transpose.
template <int N, int Warps, int K>
__global__ __launch_bounds__(Warps * 32) void route_decode_tiles(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ candidates, int hidden, int tokens, RoutingBias bias, float temperature) {
    if (!threadIdx.x) { pdl::trigger_dependents(); }
    static_assert(Warps >= N && Warps % 2 == 0 && 2 * K + 1 <= 16);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e0 = blockIdx.x * 16, t0 = blockIdx.y * N;
    const int r = lane >> 2, c = (lane & 3) * 8;
    const auto* w          = control + std::int64_t(e0 + r) * hidden;
    const int token        = min(t0 + warp, tokens - 1);
    const float correction = bias(token)[e0 + (lane & 15)];
    float acc[N / 8][4]{};
    // Keep the K traversal identical in every expert tile, including ties.
    constexpr int unroll = N == 8 ? 5 : 3;
#pragma unroll unroll
    for (int i = warp * 32 + c; i < hidden; i += Warps * 32) {
        const uint4 a = __ldcg(reinterpret_cast<const uint4*>(w + i));
        const uint4 b = __ldcg(reinterpret_cast<const uint4*>(w + 8 * hidden + i));
#pragma unroll
        for (int n = 0; n < N / 8; ++n) {
            const int t = t0 + n * 8 + r;
            const uint4 v =
                t < tokens ? common::load_vec<uint4>(x + std::int64_t(t) * hidden + i) : uint4{};
            auto& f = acc[n];
            common::mma_bf16(f[0], f[1], f[2], f[3], a.x, b.x, a.y, b.y, v.x, v.y);
            common::mma_bf16(f[0], f[1], f[2], f[3], a.z, b.z, a.w, b.w, v.z, v.w);
        }
    }

    __shared__ float partial[Warps][N][16];
#pragma unroll
    for (int n = 0; n < N / 8; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = n * 8 + (lane & 3) * 2 + (j & 1);
            partial[warp][t][(r + (j >> 1) * 8) ^ ((lane & 3) * 2)] = acc[n][j];
        }
    }
    __syncthreads();

    // A sorted run per tile fits in the logits workspace: 2K FP32 values
    // plus one word of packed 4-bit local IDs. Invalid entries sort last.
    if (warp < N && t0 + warp < tokens) {
        const int t = t0 + warp;
        float z     = 0.F;
#pragma unroll
        for (int i = 0; i < Warps; i += 2) {
            z += partial[i + (lane >> 4)][warp][(lane & 15) ^ (warp & 6)];
        }
        z += __shfl_xor_sync(0xffffffffU, z, 16);
        const float raw = sqrt_softplus(z, temperature);
        float score     = raw + correction;
        if (lane >= 16 || !isfinite(z) || !isfinite(score)) { score = -CUDART_INF_F; }
        unsigned packed = 0;

        float* dst = candidates + (std::int64_t(t) * (2 * K + 1)) * gridDim.x + blockIdx.x;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const unsigned key  = common::ordered_score_bits(score);
            const unsigned best = __reduce_max_sync(0xffffffffU, key);
            const int winner    = __ffs(__ballot_sync(0xffffffffU, key == best)) - 1;
            packed |= unsigned(winner) << (4 * k);
            if (lane == winner) {
                dst[(2 * k) * gridDim.x]     = score;
                dst[(2 * k + 1) * gridDim.x] = isfinite(score) ? raw : 0.F;
                score                        = -CUDART_INF_F;
            }
        }
        if (!lane) { dst[2 * K * gridDim.x] = __uint_as_float(packed); }
    }
}

template <int K>
__global__ void merge_route_tiles(const float* candidates, int tiles, int* ids, float* weights,
                                  float scale, float epsilon, bool normalize,
                                  DeviceValidity validity, bool trigger_pdl) {
    if (!threadIdx.x && trigger_pdl) { pdl::trigger_dependents(); }
    const int t = blockIdx.x, lane = threadIdx.x;
    const bool live = validity.is_valid(t, gridDim.x);
    const auto* row = candidates + std::int64_t(t) * tiles * (2 * K + 1) + lane;
    pdl::wait_for_dependencies();
    float score[K], raw[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        score[i] = live && lane < tiles ? row[2 * i * tiles] : -CUDART_INF_F;
        raw[i]   = live && lane < tiles ? row[(2 * i + 1) * tiles] : 0.F;
    }
    unsigned packed = live && lane < tiles ? __float_as_uint(row[2 * K * tiles]) : 0;
    float sum = 0.F, weight = 0.F;
    int id = -1;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        // The first matching tile always has the smaller global ID.
        const unsigned key  = common::ordered_score_bits(score[0]);
        const unsigned best = __reduce_max_sync(0xffffffffU, key);
        const int winner    = __ffs(__ballot_sync(0xffffffffU, key == best)) - 1;
        const float v       = __shfl_sync(0xffffffffU, raw[0], winner);
        const int e         = __shfl_sync(0xffffffffU, lane * 16 + int(packed & 15), winner);
        if (lane == k && best != common::ordered_score_bits(-CUDART_INF_F)) {
            id     = e;
            weight = v;
        }
        sum += v;
        if (lane == winner) {
            packed >>= 4;
#pragma unroll
            for (int j = 1; j < K - k; ++j) {
                score[j - 1] = score[j];
                raw[j - 1]   = raw[j];
            }
        }
    }
    if (lane < K) {
        ids[t * K + lane]     = id;
        weights[t * K + lane] = weight * weight_multiplier(sum, scale, epsilon, normalize);
    }
}

void launch_decode(const __nv_bfloat16* x, const __nv_bfloat16* control, float* scratch, int tokens,
                   const MoeRoutingSpec& spec, RoutingBias bias, int* ids, float* weights,
                   DeviceValidity validity, bool trigger_pdl, cudaStream_t stream) {
    const int tiles = spec.experts / 16;
    auto launch     = [&]<int K>() {
        auto project = [&]<int N, int W>() {
            const dim3 grid(tiles, common::div_up(tokens, N));
            route_decode_tiles<N, W, K><<<grid, W * 32, 0, stream>>>(
                x, control, scratch, spec.hidden, tokens, bias, spec.gate_temperature);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens <= 8) {
            project.template operator()<8, 32>();
        } else if (tokens <= 16) {
            project.template operator()<16, 28>();
        } else {
            project.template operator()<24, 28>();
        }
        CUDA_CHECK(pdl::launch_dependent({dim3(unsigned(tokens)), dim3(32), 0, stream},
                                             merge_route_tiles<K>, scratch, tiles, ids, weights,
                                             spec.scaling_factor, spec.normalization_epsilon,
                                             spec.renormalize, validity, trigger_pdl));
    };
    if (spec.top_k == 6) {
        launch.template operator()<6>();
    } else {
        launch.template operator()<3>();
    }
}

// Keep several K tiles in flight even when the token grid has only one wave.
// A single producer feeds all consumer warps, with one arrival per consumer.
// The linear projection epilogue normally rounds to BF16, so write the FP32
// fragments directly here for ranking.
template <GemmKernelSpec S>
__global__ __launch_bounds__(S.threads(), S.pipe.min_blocks) void route_tma_pipeline(
    const __grid_constant__ bf16::Bf16TmaDescriptors desc, RouterScores dst, int tokens,
    int steps) {
    constexpr int M = S.tile.m, N = S.tile.n, K = S.tile.k, Stages = S.pipe.stages;
    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* inputs  = weights + Stages * M * K;
    // Keep the 128-byte TMA swizzle at phase zero. Placing static barriers
    // before the dynamic buffer would shift its base by a 128-byte sector.
    auto* full     = reinterpret_cast<std::uint64_t*>(inputs + Stages * N * K);
    auto* empty    = full + Stages;
    const int row0 = blockIdx.x * M, tok0 = blockIdx.y * N;
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < Stages; ++i) {
            common::cta_mbarrier_init(full + i, 1);
            common::cta_mbarrier_init(empty + i, S.consumer_warps());
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (!threadIdx.x) {
            for (int i = 0; i < steps; ++i) {
                const int stage = i % Stages, sector = i * (K / 64);
                common::cta_mbarrier_wait(empty + stage, 1 ^ ((i / Stages) & 1));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (M + N) * K * 2);
                bf16::issue_bf16_tma<false>(weights + stage * M * K, &desc.weight, sector, row0,
                                            full + stage);
                bf16::issue_bf16_tma<false>(inputs + stage * N * K, &desc.activation, sector, tok0,
                                            full + stage);
            }
        }
        return;
    }
    const int warp = threadIdx.x / 32 - 1, lane = threadIdx.x % 32;
    float acc[S.mma_m()][S.mma_n()][4]{};
    for (int i = 0; i < steps; ++i) {
        const int stage = i % Stages;
        common::cta_mbarrier_wait(full + stage, (i / Stages) & 1);
        bf16::bf16_tma_compute_stage<S>(weights + stage * M * K, inputs + stage * N * K, acc, warp,
                                        lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane) { common::cta_mbarrier_arrive(empty + stage); }
    }
#pragma unroll
    for (int m = 0; m < S.mma_m(); ++m) {
        const int row = row0 + (warp / S.warps_n()) * S.warp.m + m * 16 + (lane >> 2);
#pragma unroll
        for (int n = 0; n < S.mma_n(); ++n) {
            const int tok = tok0 + (warp % S.warps_n()) * S.warp.n + n * 8 + (lane & 3) * 2;
            const auto& v = acc[m][n];
            store_mma_fragment_scalar<false, false>(dst, IdentityEpilogue{}, row, tok,
                                                    make_float4(v[0], v[1], v[2], v[3]), dst.stride,
                                                    tokens);
        }
    }
}

void project_sqrt_scores(const __nv_bfloat16* x, const __nv_bfloat16* control, RouterScores dst,
                         int tokens, int hidden, int sms, int dev, cudaStream_t stream) {
    auto project = [&]<GemmKernelSpec S>() {
        constexpr int M = S.tile.m, N = S.tile.n, K = S.tile.k;
        constexpr int bytes = bf16::bf16_tma_tensor_bytes<S>() + bf16::bf16_tma_barrier_bytes<S>();
        constexpr auto kernel = route_tma_pipeline<S>;
        const bf16::Bf16TmaDescriptors desc{
            bf16::make_bf16_tma_map<K, false>(control, dst.stride, hidden, M),
            bf16::make_bf16_tma_map<K, false>(x, tokens, hidden, N)};
        const dim3 grid(common::div_up(dst.stride, M), common::div_up(tokens, N));
        common::prepare_shared<bytes, kernel, true>(dev);
        kernel<<<grid, S.threads(), bytes, stream>>>(desc, dst, tokens, hidden / K);
    };
    // A 128x128 CTA consumes one SM. Use narrower tiles when that
    // launch would underfill the device, or when the expert grid is narrow.
    const auto tiles = common::div_up(dst.stride, 64) * common::div_up(tokens, 64);
    if (tiles >= sms * 4 && dst.stride >= 256) {
        project.template operator()<bf16::kSpecTma_128x128_K64>();
    } else if (tiles >= sms && dst.stride >= 256 && hidden % 128 == 0) {
        project.template operator()<bf16::kSpecTma_64x64_K128>();
    } else if (hidden % 256 == 0 && dst.stride >= 256 &&
               common::div_up(dst.stride, 32) * common::div_up(tokens, 32) <= sms) {
        // The deep K tile uses 96 KiB. Avoid a second wave of single-CTA SMs.
        project.template operator()<bf16::kSpecTma_32x32_K256>();
    } else if (tiles >= sms) {
        project.template operator()<bf16::kSpecTma_64x64_K64>();
    } else {
        project.template operator()<bf16::kSpecTma_64x32_K64>();
    }
}

template <int Entries, int K>
__global__ void select_sqrt_softplus(const float* logits, int tokens, RoutingBias bias, int* ids,
                                     float* weights, float temperature, float scale, float epsilon,
                                     bool normalize, DeviceValidity validity, bool trigger_pdl) {
    if (!threadIdx.x && trigger_pdl) { pdl::trigger_dependents(); }
    const int lane = threadIdx.x & 31, t = blockIdx.x * 4 + threadIdx.x / 32;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (lane < K) {
            ids[t * K + lane]     = -1;
            weights[t * K + lane] = 0.F;
        }
        return;
    }
    const float* row        = logits + std::int64_t(t) * Entries * 32;
    const float* correction = bias(t);
    float raw[Entries], score[Entries];
#pragma unroll
    for (int i = 0; i < Entries; ++i) {
        const int e   = i * 32 + lane;
        const float z = row[e];
        raw[i]        = sqrt_softplus(z, temperature);
        const float v = raw[i] + correction[e];
        score[i]      = isfinite(z) && isfinite(v) ? v : -CUDART_INF_F;
    }
    int id    = -1;
    float sum = 0.F, weight = 0.F;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float v = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < Entries; ++i) { v = fmaxf(v, score[i]); }
        const unsigned best = __reduce_max_sync(0xffffffffU, common::ordered_score_bits(v));
        int e               = INT_MAX;
        float value         = 0.F;
#pragma unroll
        for (int i = Entries - 1; i >= 0; --i) {
            if (score[i] == v && v > -CUDART_INF_F) {
                e     = i * 32 + lane;
                value = raw[i];
            }
        }
        const int winner =
            __reduce_min_sync(0xffffffffU, common::ordered_score_bits(v) == best ? e : INT_MAX);
        const float selected = __shfl_sync(0xffffffffU, value, winner & 31);
        sum += selected;
        if (lane == k && winner != INT_MAX) {
            id     = winner;
            weight = selected;
        }
#pragma unroll
        for (int i = 0; i < Entries; ++i) {
            if (i * 32 + lane == winner) { score[i] = -CUDART_INF_F; }
        }
    }
    if (lane < K) {
        ids[t * K + lane]     = id;
        weights[t * K + lane] = weight * weight_multiplier(sum, scale, epsilon, normalize);
    }
}

bool launch_sqrt_select(const float* logits, int tokens, const MoeRoutingSpec& spec,
                        RoutingBias bias, int* ids, float* weights, DeviceValidity validity,
                        bool trigger_pdl, cudaStream_t stream) {
    if (!((spec.experts == 12 * 32 && spec.top_k == 6) ||
          (spec.experts == 4 * 32 && spec.top_k == 3))) {
        return false;
    }
    auto launch = [&]<int Entries, int K>() {
        select_sqrt_softplus<Entries, K><<<common::div_up(tokens, 4), 128, 0, stream>>>(
            logits, tokens, bias, ids, weights, spec.gate_temperature, spec.scaling_factor,
            spec.normalization_epsilon, spec.renormalize, validity, trigger_pdl);
        CUDA_CHECK(cudaGetLastError());
    };
    if (spec.top_k == 6) {
        launch.template operator()<12, 6>();
    } else {
        launch.template operator()<4, 3>();
    }
    return true;
}

} // namespace
} // namespace ninfer::ops::sm12x::moe
