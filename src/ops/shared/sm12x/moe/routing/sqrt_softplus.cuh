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

inline constexpr int kSlabHidden = 5120;

// With 32-byte alignment four lanes fetch one complete 128-byte K segment.
// Keep the lane-local permutation identical in X and control for both MMAs.
struct RouteSegment {
    uint4 lo, hi;
};

__device__ __forceinline__ RouteSegment load_segment(const __nv_bfloat16* ptr) {
#if __CUDACC_VER_MAJOR__ >= 13
    RouteSegment v;
    asm("ld.global.cg.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w), "=r"(v.hi.x), "=r"(v.hi.y),
          "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr));
    return v;
#else
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    return {__ldcg(p), __ldcg(p + 1)};
#endif
}

// Partition H across CTAs in the existing decode workspace. Matching K
// permutations in the two operands let a pair of 128-bit loads feed two
// BF16 MMA instructions. Every row traverses K in the same order.
// Full-width streams for 16 tokens need registers for three 256-bit loads
// per step. At 20 warps, targeting two resident CTAs spills the reduction.
template <int M, int N, int W, int Slab = 0>
__global__
__launch_bounds__(W * 32,
                  Slab == kSlabHidden && N == 16 && W == 20
                      ? 1
                      : 2) void route_decode_tiles(const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ control,
                                                   float* __restrict__ logits, int hidden,
                                                   int tokens, int experts) {
    if (!threadIdx.x) { pdl::trigger_dependents(); }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e0 = blockIdx.y * M, r = lane >> 2;
    const int stride = Slab ? kSlabHidden : hidden;
    const auto* w    = control + std::int64_t(e0 + r) * stride;
    // With eight experts the MMA token axis is the 16-row operand.
    // Exchange operands for the wider expert tile to reuse it across all N tokens.
    static_assert((M == 8 || M == 16) && (N == 8 || N == 16));
    const int start = (blockIdx.x * W + warp) * 32 + (lane & 3) * 8;
    const int step  = W * 32 * gridDim.x;
    if constexpr (M == 8) {
        const int t0    = Slab == kSlabHidden ? blockIdx.z * N : 0;
        const int count = Slab == kSlabHidden ? min(N, tokens - t0) : tokens;
        const auto* lo  = x + std::int64_t(t0 + min(r, count - 1)) * stride;
        const auto* hi  = x + std::int64_t(t0 + min(r + 8, count - 1)) * stride;
        float f[4]{};
        auto dot = [&](uint4 a, uint4 h, uint4 b) {
            common::mma_bf16(f[0], f[1], f[2], f[3], a.x, h.x, a.y, h.y, b.x, b.y);
            common::mma_bf16(f[0], f[1], f[2], f[3], a.z, h.z, a.w, h.w, b.z, b.w);
        };
        if constexpr (Slab == kSlabHidden) {
            // Partition tokens so each score needs just one workspace slot.
            // Each warp streams a different 128-byte segment of all eight rows.
#pragma unroll
            for (int i = 0; i < Slab; i += W * 64) {
                const int k  = i + warp * 64 + (lane & 3) * 16;
                const auto b = load_segment(w + k);
                const auto a = load_segment(lo + k);
                const auto h = N == 16 ? load_segment(hi + k) : a;
                dot(a.lo, h.lo, b.lo);
                dot(a.hi, h.hi, b.hi);
            }
        } else {
            // At fixed K, the CTAs for one token tile own disjoint contiguous slabs.
            const int first   = Slab ? blockIdx.x * Slab + warp * 32 + (lane & 3) * 8 : start;
            const int length  = Slab ? Slab : hidden - first;
            const int advance = Slab ? W * 32 : step;
#pragma unroll 4
            for (int i = 0; i < length; i += advance) {
                const int k = first + i;
                dot(common::load_vec<uint4>(lo + k), common::load_vec<uint4>(hi + k),
                    __ldcg(reinterpret_cast<const uint4*>(w + k)));
            }
        }
        __shared__ float2 part[W][N * 4];
        part[warp][lane] = make_float2(f[0], f[1]);
        if constexpr (N == 16) { part[warp][lane + 32] = make_float2(f[2], f[3]); }
        __syncthreads();
        const int j = threadIdx.x;
        if (j < count * 4) {
            float2 z{};
#pragma unroll
            for (int i = 0; i < W; ++i) {
                z.x += part[i][j].x;
                z.y += part[i][j].y;
            }
            common::store_vec(
                logits + (blockIdx.x * tokens + t0 + j / 4) * experts + e0 + 2 * (j % 4), z);
        }
    } else {
        float acc[N / 8][4]{};
#pragma unroll 4
        for (int i = start; i < hidden; i += step) {
            const uint4 a = __ldcg(reinterpret_cast<const uint4*>(w + i));
            const uint4 b = __ldcg(reinterpret_cast<const uint4*>(w + 8 * hidden + i));
#pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                const int t = n * 8 + r;
                const uint4 v =
                    common::load_vec<uint4>(x + std::int64_t(min(t, tokens - 1)) * hidden + i);
                auto& f = acc[n];
                common::mma_bf16(f[0], f[1], f[2], f[3], a.x, b.x, a.y, b.y, v.x, v.y);
                common::mma_bf16(f[0], f[1], f[2], f[3], a.z, b.z, a.w, b.w, v.z, v.w);
            }
        }
        __shared__ float partial[W][N][16];
#pragma unroll
        for (int n = 0; n < N / 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t                        = n * 8 + (lane & 3) * 2 + (j & 1);
                partial[warp][t][r + (j >> 1) * 8] = acc[n][j];
            }
        }
        __syncthreads();
        for (int j = threadIdx.x; j < tokens * 16; j += W * 32) {
            float sum = 0.F;
#pragma unroll
            for (int i = 0; i < W; ++i) { sum += partial[i][j / 16][j % 16]; }
            logits[(blockIdx.x * tokens + j / 16) * experts + e0 + j % 16] = sum;
        }
    }
}

// A compact device benefits from narrower expert tiles. Keep the four-way
// workspace split through 16 tokens, then give each CTA a full dot product.
void launch_slab(const __nv_bfloat16* x, const __nv_bfloat16* control, float* scratch, int tokens,
                 const MoeRoutingSpec& spec, cudaStream_t stream) {
    auto project = [&]<int N, int W, int Parts>() {
        constexpr int slab = kSlabHidden / Parts;
        static_assert(slab % (W * (Parts == 1 ? 64 : 32)) == 0);
        const dim3 grid(Parts, spec.experts / 8, common::div_up(tokens, N));
        route_decode_tiles<8, N, W, slab>
            <<<grid, W * 32, 0, stream>>>(x, control, scratch, spec.hidden, tokens, spec.experts);
    };
    if (tokens <= 16) {
        if (spec.experts < 256) {
            project.template operator()<16, 10, kDecodePartitions>();
        } else {
            project.template operator()<16, 20, kDecodePartitions>();
        }
    } else if (tokens <= 32) {
        project.template operator()<8, 20, 1>();
    } else if (tokens <= 48) {
        project.template operator()<16, 20, 1>();
    } else {
        project.template operator()<16, 10, 1>();
    }
}

void launch_decode(const __nv_bfloat16* x, const __nv_bfloat16* control, float* scratch, int tokens,
                   const MoeRoutingSpec& spec, cudaStream_t stream) {
    auto project = [&]<int M, int N, int W>() {
        const dim3 grid(kDecodePartitions, spec.experts / M);
        route_decode_tiles<M, N, W>
            <<<grid, W * 32, 0, stream>>>(x, control, scratch, spec.hidden, tokens, spec.experts);
    };
    if (spec.experts < 256) {
        project.template operator()<8, 16, 10>();
    } else if (tokens <= 8) {
        project.template operator()<16, 8, 10>();
    } else {
        project.template operator()<16, 16, 10>();
    }
}

// Keep several K tiles in flight even when the token grid has only one wave.
// A single producer feeds all consumer warps, with one arrival per consumer.
// The linear projection epilogue normally rounds to BF16, so write the FP32
// fragments directly here for ranking. The descriptor pair is transposed:
// A is X, B is control, so adjacent accumulator columns are adjacent experts.
template <GemmKernelSpec S, bool QuarterK = false>
__global__ __launch_bounds__(S.threads(), S.pipe.min_blocks) void route_tma_pipeline(
    const __grid_constant__ bf16::Bf16TmaDescriptors desc, RouterScores dst, int tokens,
    int steps) {
    constexpr int M = S.tile.m, N = S.tile.n, K = S.tile.k, Stages = S.pipe.stages;
    extern __shared__ __align__(128) unsigned char storage[];
    auto* activations = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* control     = activations + Stages * M * K;
    // Keep the 128-byte TMA swizzle at phase zero. Placing static barriers
    // before the dynamic buffer would shift its base by a 128-byte sector.
    auto* full       = reinterpret_cast<std::uint64_t*>(control + Stages * N * K);
    auto* empty      = full + Stages;
    const int token0 = blockIdx.y * M, expert0 = blockIdx.x * N;
    if (!threadIdx.x) {
        pdl::trigger_dependents();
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
            // Stagger token tiles over K, keeping the traversal identical
            // for every expert of a token. This spreads concurrent reads of W.
            const int phase = QuarterK   ? (blockIdx.y & 3) * (steps / 4)
                              : M >= 128 ? (blockIdx.y * 3) % steps
                                         : 0;
            for (int i = 0; i < steps; ++i) {
                const int tile  = i + phase < steps ? i + phase : i + phase - steps;
                const int stage = i % Stages, sector = tile * (K / 64);
                common::cta_mbarrier_wait(empty + stage, 1 ^ ((i / Stages) & 1));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (M + N) * K * 2);
                bf16::issue_bf16_tma<false>(activations + stage * M * K, &desc.weight, sector,
                                            token0, full + stage);
                bf16::issue_bf16_tma<false>(control + stage * N * K, &desc.activation, sector,
                                            expert0, full + stage);
            }
        }
        return;
    }
    const int warp = threadIdx.x / 32 - 1, lane = threadIdx.x % 32;
    float acc[S.mma_m()][S.mma_n()][4]{};
    for (int i = 0; i < steps; ++i) {
        const int stage = i % Stages;
        common::cta_mbarrier_wait(full + stage, (i / Stages) & 1);
        bf16::bf16_tma_compute_stage<S>(activations + stage * M * K, control + stage * N * K, acc,
                                        warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane) { common::cta_mbarrier_arrive(empty + stage); }
    }
#pragma unroll
    for (int m = 0; m < S.mma_m(); ++m) {
        const int token = token0 + (warp / S.warps_n()) * S.warp.m + m * 16 + (lane >> 2);
#pragma unroll
        for (int n = 0; n < S.mma_n(); ++n) {
            const int expert = expert0 + (warp % S.warps_n()) * S.warp.n + n * 8 + (lane & 3) * 2;
            const auto& v    = acc[m][n];
            if (expert < dst.stride) {
                if (token < tokens) {
                    common::store_vec(dst.logits + std::int64_t(token) * dst.stride + expert,
                                      make_float2(v[0], v[1]));
                }
                if (token + 8 < tokens) {
                    common::store_vec(dst.logits + std::int64_t(token + 8) * dst.stride + expert,
                                      make_float2(v[2], v[3]));
                }
            }
        }
    }
}

void project_sqrt_scores(const __nv_bfloat16* x, const __nv_bfloat16* control, RouterScores dst,
                         int tokens, int hidden, int sms, bool compact, int dev,
                         cudaStream_t stream) {
    auto project = [&]<GemmKernelSpec S, bool QuarterK = false>() {
        constexpr int M = S.tile.m, N = S.tile.n, K = S.tile.k;
        constexpr int bytes = bf16::bf16_tma_tensor_bytes<S>() + bf16::bf16_tma_barrier_bytes<S>();
        constexpr auto kernel = route_tma_pipeline<S, QuarterK>;
        const bf16::Bf16TmaDescriptors desc{
            bf16::make_bf16_tma_map<K, false>(x, tokens, hidden, M),
            bf16::make_bf16_tma_map<K, false>(control, dst.stride, hidden, N)};
        const dim3 grid(common::div_up(dst.stride, N), common::div_up(tokens, M));
        common::prepare_shared<bytes, kernel, true>(dev);
        kernel<<<grid, S.threads(), bytes, stream>>>(desc, dst, tokens, hidden / K);
    };
    // One token tile for decode, narrower expert tiles until the token
    // grid fills the SMs. The middle bands admit two CTAs per SM when
    // the total staging allocation is at most 48 KiB per block.
    auto narrow = [&]<int M, int N, int Stages>() {
        constexpr GemmKernelSpec s{
            .tile = {M, N, 128},
            .warp = {16, 8, 1},
            .pipe = {.stages     = Stages,
                     .min_blocks = ((M + N) * 128 * 2 * Stages <= 48 * 1024 ? 2 : 1)}};
        project.template operator()<s>();
    };
    const auto tiles = common::div_up(dst.stride, 64) * common::div_up(tokens, 64);
    const bool small = dst.stride < 256;
    if (compact && tokens <= 128) {
        if (small || tokens <= 32) {
            narrow.template operator()<16, 16, 6>();
        } else if (tokens <= 64) {
            narrow.template operator()<32, 16, 6>();
        } else {
            narrow.template operator()<32, 32, 5>();
        }
    } else if (compact && tokens <= 256 && small) {
        narrow.template operator()<32, 16, 4>();
    } else if (compact && !small && tiles >= sms * 4) {
        // Four distinct K starting points across token tiles, common to
        // every expert for the same token to preserve ties.
        project.template operator()<bf16::kSpecTma_128x128_K64, true>();
    } else if (compact && !small && tiles == sms) {
        constexpr GemmKernelSpec s{
            .tile = {64, 64, 64}, .warp = {32, 32, 1}, .pipe = {.stages = 5}};
        project.template operator()<s>();
    } else if (compact && tiles < sms && tokens <= 512) {
        constexpr GemmKernelSpec s{
            .tile = {64, 32, 128}, .warp = {32, 16, 1}, .pipe = {.stages = 4}};
        project.template operator()<s>();
    } else if (!small && tiles >= sms * 4) {
        project.template operator()<bf16::kSpecTma_128x128_K64>();
    } else if (hidden % 128 != 0) {
        project.template operator()<bf16::kSpecTma_64x64_K64>();
    } else if (tokens <= 32) {
        narrow.template operator()<32, 8, 6>();
    } else if (tokens <= 48) {
        narrow.template operator()<48, 8, 6>();
    } else if (tokens <= 64) {
        narrow.template operator()<16, 16, 5>();
    } else if (small && tokens <= 128) {
        narrow.template operator()<32, 16, 4>();
    } else if (tokens <= 128 || (small && tokens <= 512)) {
        narrow.template operator()<32, 32, 3>();
    } else if (tiles >= sms) {
        project.template operator()<bf16::kSpecTma_64x64_K128>();
    } else {
        constexpr GemmKernelSpec s{
            .tile = {32, 64, 128}, .warp = {16, 16, 1}, .pipe = {.stages = 3}};
        project.template operator()<s>();
    }
}

// One CTA per token for short grids. Prefetch the independent bias before
// the PDL wait. The logits must use coherent loads after that wait.
template <int Entries, int K, int Parts>
__global__ void select_sqrt_softplus_block(const float* logits, int tokens, RoutingBias bias,
                                           int* ids, float* weights, float temperature, float scale,
                                           float epsilon, bool normalize, DeviceValidity validity,
                                           bool trigger_pdl) {
    constexpr int E = Entries * 32;
    const int e = threadIdx.x, lane = e & 31, warp = e / 32, t = blockIdx.x;
    if (!e && trigger_pdl) { pdl::trigger_dependents(); }
    if (!validity.is_valid(t, tokens)) {
        if (e < K) {
            ids[t * K + e]     = -1;
            weights[t * K + e] = 0.F;
        }
        return;
    }
    const float correction = __ldg(bias(t) + e);
    asm volatile("" ::"f"(correction));

    pdl::wait_for_dependencies();
    float z = logits[t * E + e];
#pragma unroll
    for (int i = 1; i < Parts; ++i) { z += logits[(i * tokens + t) * E + e]; }
    const float raw = sqrt_softplus(z, temperature);
    const float v   = raw + correction;
    unsigned key    = isfinite(z) && isfinite(v) ? common::ordered_score_bits(v) : 0U;
    // Alternate the publication buffers so the next iteration can issue
    // its writes while slower warps are still loading this iteration's maxima.
    // The first matching warp, then the first matching lane, wins each tie.
    __shared__ unsigned maxima[2][Entries];
    __shared__ int selected[K];
    __shared__ float values[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const unsigned best = __reduce_max_sync(0xffffffffU, key);
        const int who       = __ffs(__ballot_sync(0xffffffffU, key == best)) - 1;
        if (!lane) { maxima[i & 1][warp] = best; }
        __syncthreads();
        const unsigned m       = lane < Entries ? maxima[i & 1][lane] : 0U;
        const unsigned highest = __reduce_max_sync(0xffffffffU, m);
        const int group        = __ffs(__ballot_sync(0xffffffffU, m == highest)) - 1;
        if (warp == group && lane == who) {
            selected[i] = key ? e : -1;
            values[i]   = key ? raw : 0.F;
            key         = 0U;
        }
    }
    __syncthreads();
    if (e < K) {
        float sum = 0.F;
#pragma unroll
        for (int i = 0; i < K; ++i) { sum += values[i]; }
        ids[t * K + e]     = selected[e];
        weights[t * K + e] = values[e] * weight_multiplier(sum, scale, epsilon, normalize);
    }
}

template <int Entries, int K, int W>
__global__ void select_sqrt_softplus(const float* logits, int tokens, RoutingBias bias, int* ids,
                                     float* weights, float temperature, float scale, float epsilon,
                                     bool normalize, DeviceValidity validity, bool trigger_pdl) {
    if (!threadIdx.x && trigger_pdl) { pdl::trigger_dependents(); }
    const int lane = threadIdx.x & 31, t = blockIdx.x * W + threadIdx.x / 32;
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
    auto expert             = [lane](int i) { return (i / 4 * 32 + lane) * 4 + i % 4; };
    float raw[Entries], score[Entries];
    float corrections[Entries];
#pragma unroll
    for (int i = 0; i < Entries; ++i) { corrections[i] = correction[expert(i)]; }
    pdl::wait_for_dependencies();
#pragma unroll
    for (int i = 0; i < Entries; i += 4) {
        const float4 z = common::load_vec<float4>(row + expert(i));
        const float values[]{z.x, z.y, z.z, z.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw[i + j]    = sqrt_softplus(values[j], temperature);
            const float v = raw[i + j] + corrections[i + j];
            score[i + j]  = isfinite(values[j]) && isfinite(v) ? v : -CUDART_INF_F;
        }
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
                e     = expert(i);
                value = raw[i];
            }
        }
        const int winner =
            __reduce_min_sync(0xffffffffU, common::ordered_score_bits(v) == best ? e : INT_MAX);
        const float selected = __shfl_sync(0xffffffffU, value, (winner >> 2) & 31);
        sum += selected;
        if (lane == k && winner != INT_MAX) {
            id     = winner;
            weight = selected;
        }
#pragma unroll
        for (int i = 0; i < Entries; ++i) {
            if (expert(i) == winner) { score[i] = -CUDART_INF_F; }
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
    const int entries = sqrt_entries_per_lane(spec);
    if (!entries) { return false; }
    auto launch = [&]<int Entries, int K>() {
        auto run = [&](auto kernel, int grid, int threads) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(unsigned(grid)), dim3(unsigned(threads)), 0, stream}, kernel, logits, tokens,
                bias, ids, weights, spec.gate_temperature, spec.scaling_factor,
                spec.normalization_epsilon, spec.renormalize, validity, trigger_pdl));
        };
        if (decode_partitions(spec, tokens) > 1) {
            run(select_sqrt_softplus_block<Entries, K, kDecodePartitions>, tokens, Entries * 32);
        } else if (tokens <= 128) {
            run(select_sqrt_softplus_block<Entries, K, 1>, tokens, Entries * 32);
        } else {
            constexpr int W = 4;
            run(select_sqrt_softplus<Entries, K, W>, common::div_up(tokens, W), W * 32);
        }
    };
    if (entries == 12) {
        launch.template operator()<12, 6>();
    } else {
        launch.template operator()<4, 3>();
    }
    return true;
}

} // namespace
} // namespace ninfer::ops::sm12x::moe
