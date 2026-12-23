#include "cuda_bridge.h"
#include "shared/sm12x/moe/routing/selection.h"

#include "pdl.cuh"
#include "shared/sm12x/moe/routing/sqrt_softplus.cuh"
#include "common/moe/operands.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cmath>

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ float dot8_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b) {
    const uint4 av  = common::load_vec<uint4>(a);
    const uint4 bv  = common::load_vec<uint4>(b);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
    const unsigned lhs[]{av.x, av.y, av.z, av.w};
    const unsigned rhs[]{bv.x, bv.y, bv.z, bv.w};
    float even = 0.F, odd = 0.F;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        asm("{.reg .b16 x,y,u,v; mov.b32 {x,y},%2; mov.b32 {u,v},%3;"
            "fma.rn.f32.bf16 %0,x,u,%0; fma.rn.f32.bf16 %1,y,v,%1;}"
            : "+f"(even), "+f"(odd) : "r"(lhs[p]), "r"(rhs[p]));
    }
    return even + odd;
#else
    const float2 a0 = common::bf16x2_bits_to_float2(av.x);
    const float2 a1 = common::bf16x2_bits_to_float2(av.y);
    const float2 a2 = common::bf16x2_bits_to_float2(av.z);
    const float2 a3 = common::bf16x2_bits_to_float2(av.w);
    const float2 b0 = common::bf16x2_bits_to_float2(bv.x);
    const float2 b1 = common::bf16x2_bits_to_float2(bv.y);
    const float2 b2 = common::bf16x2_bits_to_float2(bv.z);
    const float2 b3 = common::bf16x2_bits_to_float2(bv.w);
    float s         = fmaf(a0.x, b0.x, 0.0F);
    s               = fmaf(a0.y, b0.y, s);
    s               = fmaf(a1.x, b1.x, s);
    s               = fmaf(a1.y, b1.y, s);
    s               = fmaf(a2.x, b2.x, s);
    s               = fmaf(a2.y, b2.y, s);
    s               = fmaf(a3.x, b3.x, s);
    return fmaf(a3.y, b3.y, s);
#endif
}

// Specialize the dense score path so its K loop has no mask loads or row division.
struct DenseTokens {
    __device__ __forceinline__ bool is_valid(int t, int cap) const { return t < cap; }
};

// Ultra-low-latency T=1 Router GEMV: 8 warps = 256 threads/CTA, 1 CTA per control row.
// Fires pdl::trigger_dependents() early so Stage 2 TopK launch latency overlaps GEMV.
template <class Mask>
__global__ void router_gemv_t1_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ control,
                                      float* __restrict__ scores, std::int32_t ctrl_rows,
                                      std::int32_t hidden, const void* read_ahead,
                                      std::size_t read_ahead_bytes, Mask mask) {
    constexpr int kWarps = 8;
    __shared__ float s_part[kWarps];
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }

    const int row  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= ctrl_rows || !mask.is_valid(0, 1)) { return; }

    const __nv_bfloat16* wrow = control + static_cast<std::int64_t>(row) * hidden;
    float sum                 = 0.0F;
    for (int k = threadIdx.x * 8; k < hidden; k += 256 * 8) {
        sum += dot8_bf16(wrow + k, x + k);
    }
    sum = common::warp_reduce_sum(sum);
    if (lane == 0) { s_part[warp] = sum; }
    __syncthreads();
    if (warp == 0) {
        const float v = common::warp_reduce_sum<kWarps>(lane < kWarps ? s_part[lane] : 0.0F);
        if (lane == 0) { scores[row] = v; }
    }
    if (read_ahead && read_ahead_bytes > 0) {
        common::prefetch_l2(read_ahead, read_ahead_bytes,
                            (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) *
                                128ULL);
    }
}

// Small-batch (T = 2..4) Token-Tile Router: reads each control row ONCE across all T tokens.
template <int MaxT, class Mask>
__global__ void router_token_tile_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ control,
                                         float* __restrict__ scores, std::int32_t ctrl_rows,
                                         std::int32_t padded_rows, std::int32_t hidden,
                                         std::int32_t tokens, Mask mask) {
    constexpr int kWarps = 8;
    __shared__ float s_part[kWarps][MaxT];
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }

    const int row   = blockIdx.x;
    const int t0    = static_cast<int>(blockIdx.y) * MaxT;
    const int t_cnt = min(MaxT, tokens - t0);
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    if (row >= ctrl_rows || t_cnt <= 0) { return; }

    const __nv_bfloat16* wrow = control + static_cast<std::int64_t>(row) * hidden;
    bool live[MaxT];
    float acc[MaxT];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        live[t] = mask.is_valid(t0 + t, tokens);
        acc[t]  = 0.0F;
    }

    for (int k = threadIdx.x * 8; k < hidden; k += 256 * 8) {
        const uint4 wv  = common::load_vec<uint4>(wrow + k);
        const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
        const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
        const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
        const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (live[t]) {
                const uint4 xv =
                    common::load_vec<uint4>(x + static_cast<std::int64_t>(t0 + t) * hidden + k);
                const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                float s         = acc[t];
                s               = fmaf(w0.x, x0.x, s);
                s               = fmaf(w0.y, x0.y, s);
                s               = fmaf(w1.x, x1.x, s);
                s               = fmaf(w1.y, x1.y, s);
                s               = fmaf(w2.x, x2.x, s);
                s               = fmaf(w2.y, x2.y, s);
                s               = fmaf(w3.x, x3.x, s);
                s               = fmaf(w3.y, x3.y, s);
                acc[t]          = s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        const float s = common::warp_reduce_sum(acc[t]);
        if (lane == 0) { s_part[warp][t] = s; }
    }
    __syncthreads();
    if (warp == 0 && lane < t_cnt) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { s += s_part[w][lane]; }
        scores[static_cast<std::int64_t>(t0 + lane) * padded_rows + row] = s;
    }
}

// General High-Occupancy BF16 Tensor Core Router MMA:
//   - BM=16, BN=64, BK=64, 256 threads (WarpRows=1, WarpCols=8): maximizes SM waves for T=5..512!
//   - BM=64, BN=64, BK=64, 128 threads (WarpRows=2, WarpCols=2): maximizes reuse for T>512!
// Zero shape hardcoding: handles any hidden % 64 == 0 (and arbitrary ctrl_rows, tokens).
template <int BM, int BN, bool SplitK, class Mask>
__global__ __launch_bounds__(BM == 16 ? 256 : 128, 2) void router_bf16_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t padded_rows,
    std::int32_t hidden, std::int32_t tokens, Mask mask) {
    static_assert(BM == 16 || BM == 64);
    constexpr int BK       = 64;
    constexpr int kStages  = 2;
    constexpr int kThreads = (BM == 16) ? 256 : 128;
    constexpr int kWRows   = (BM == 16) ? 1 : 2;
    constexpr int kWCols   = (kThreads / 32) / kWRows;
    constexpr int kMT      = BM / (16 * kWRows);
    constexpr int kNT      = BN / (8 * kWCols);

    __shared__ __align__(16) __nv_bfloat16 sW[kStages][BM * BK];
    __shared__ __align__(16) __nv_bfloat16 sX[kStages][BN * BK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int row0   = static_cast<int>(blockIdx.x) * BM;
    const int token0 = static_cast<int>(blockIdx.y) * BN;

    const int wm = warp % kWRows;
    const int wn = warp / kWRows;
    float acc[kMT][kNT][4] = {};

    const int total_k_tiles = hidden / BK;
    int kt_begin            = 0;
    int kt_end              = total_k_tiles;
    if constexpr (SplitK) {
        const int sk  = static_cast<int>(gridDim.z);
        const int sid = static_cast<int>(blockIdx.z);
        const int per = total_k_tiles / sk;
        const int rem = total_k_tiles - per * sk;
        kt_begin      = sid * per + (sid < rem ? sid : rem);
        kt_end        = kt_begin + per + (sid < rem ? 1 : 0);
        if (kt_begin >= kt_end) { return; }
    }
    const int k_tiles = kt_end - kt_begin;

    constexpr int kLoads = BN * (BK / 8) / kThreads;
    bool live[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        live[i] = mask.is_valid(token0 + ((tid + i * kThreads) >> 3), tokens);
    }

    auto stage_inputs = [&](int stage, int local_kt) {
        const int kt = kt_begin + local_kt;
        const int k0 = kt * BK;
        for (int item = tid; item < BM * (BK / 8); item += kThreads) {
            const int r   = item >> 3;
            const int k8  = item & 7;
            const int rr  = row0 + r;
            auto* dst     = &sW[stage][r * BK + common::swizzle_xor_64(r, k8 * 8)];
            const auto* s = control + static_cast<std::int64_t>(rr < ctrl_rows ? rr : 0) * hidden +
                            k0 + k8 * 8;
            common::cp_async_zfill<16, Cache::cg>(dst, s, (rr < ctrl_rows) ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int item = tid + i * kThreads;
            const int c   = item >> 3;
            const int k8  = item & 7;
            const int tt  = token0 + c;
            auto* dst     = &sX[stage][c * BK + common::swizzle_xor_64(c, k8 * 8)];
            const auto* s = x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * hidden + k0 +
                            k8 * 8;
            common::cp_async_zfill<16, Cache::cg>(dst, s, live[i] ? 16 : 0);
        }
    };

#pragma unroll
    for (int st = 0; st < kStages; ++st) {
        if (st < k_tiles) { stage_inputs(st, st); }
        common::cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        common::cp_wait<kStages - 1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < BK / 16; ++ki) {
            unsigned af[kMT][4];
#pragma unroll
            for (int m = 0; m < kMT; ++m) {
                const int r = (wm * kMT + m) * 16 + a_rowoff;
                const int c = ki * 16 + a_coloff;
                common::ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3],
                                    common::smem_addr(&sW[stage][r * BK + common::swizzle_xor_64(r, c)]));
            }
#pragma unroll
            for (int n = 0; n < kNT; ++n) {
                unsigned bf[2];
                const int r = (wn * kNT + n) * 8 + b_rin;
                const int c = ki * 16 + b_koff;
                common::ldmatrix_x2(bf[0], bf[1],
                                    common::smem_addr(&sX[stage][r * BK + common::swizzle_xor_64(r, c)]));
#pragma unroll
                for (int m = 0; m < kMT; ++m) {
                    common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                     af[m][0], af[m][1], af[m][2], af[m][3], bf[0], bf[1]);
                }
            }
        }

        __syncthreads();
        const int next = kt + kStages;
        if (next < k_tiles) { stage_inputs(stage, next); }
        common::cp_commit();
    }
    common::cp_wait<0>();

#pragma unroll
    for (int m = 0; m < kMT; ++m) {
#pragma unroll
        for (int n = 0; n < kNT; ++n) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row = row0 + (wm * kMT + m) * 16 + (lane >> 2) + (v >> 1) * 8;
                const int col = token0 + (wn * kNT + n) * 8 + (lane & 3) * 2 + (v & 1);
                if (row < ctrl_rows && col < tokens) {
                    float* dst = scores + static_cast<std::int64_t>(col) * padded_rows + row;
                    if constexpr (SplitK) {
                        atomicAdd(dst, acc[m][n][v]);
                    } else {
                        *dst = acc[m][n][v];
                    }
                }
            }
        }
    }
}

// Warp-level argmax with deterministic tie-break by lower global expert ID.
__device__ __forceinline__ void warp_argmax_tiebreak(float& val, int& id) {
    const auto key = common::ordered_score_bits(val);
    const auto best = __reduce_max_sync(0xffffffffU, key);
    id = __reduce_min_sync(0xffffffffU, key == best ? id : INT_MAX);
    val = __shfl_sync(0xffffffffU, val, id & 31);
}

// One warp owns a dense top-8 decision. Selecting on the corrected score
// must keep the original sigmoid probability for the final normalization.
template <int Warps, int Entries>
__global__ __launch_bounds__(Warps * 32) void select_sigmoid_top8(const float* logits,
                                                                  const float* bias, int* ids,
                                                                  float* weights, int tokens,
                                                                  float scale, float epsilon,
                                                                  DeviceValidity validity,
                                                                  bool trigger_pdl) {
    if (trigger_pdl && threadIdx.x == 0) pdl::trigger_dependents();
    const int lane = threadIdx.x & 31, t = blockIdx.x * Warps + threadIdx.x / 32;
    if (t >= tokens) return;
    if (!validity.is_valid(t, tokens)) {
        if (lane < 8) {
            ids[std::int64_t(t) * 8 + lane]     = -1;
            weights[std::int64_t(t) * 8 + lane] = 0.F;
        }
        return;
    }
    const auto* row = logits + std::int64_t(t) * 32 * Entries;
    float score[Entries], prob[Entries];
#pragma unroll
    for (int j = 0; j < Entries; ++j) {
        const int e           = j * 32 + lane;
        const float raw       = row[e];
        prob[j]               = 1.F / (1.F + __expf(-raw));
        const float corrected = prob[j] + (bias ? bias[e] : 0.F);
        score[j]              = isfinite(raw) && isfinite(corrected) ? corrected : -CUDART_INF_F;
    }
    int id       = -1;
    float weight = 0.F, den = 0.F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best = -CUDART_INF_F, p = 0.F;
        int e = INT_MAX;
#pragma unroll
        for (int j = 0; j < Entries; ++j) {
            if (score[j] > best) {
                best = score[j];
                e    = j * 32 + lane;
                p    = prob[j];
            }
        }
        const unsigned key     = common::ordered_score_bits(best);
        const unsigned max_key = __reduce_max_sync(0xffffffffU, key);
        const int selected     = __reduce_min_sync(0xffffffffU, key == max_key ? e : INT_MAX);
        const float raw        = __shfl_sync(0xffffffffU, p, selected & 31);
        den += raw;
        if (lane == k && selected != INT_MAX) {
            id     = selected;
            weight = raw;
        }
#pragma unroll
        for (int j = 0; j < Entries; ++j)
            if (j * 32 + lane == selected) score[j] = -CUDART_INF_F;
    }
    if (lane < 8) {
        ids[std::int64_t(t) * 8 + lane]     = id;
        weights[std::int64_t(t) * 8 + lane] = den > 0.F ? weight * (scale / (den + epsilon)) : 0.F;
    }
}

// Stage 2: Warp-Per-Token Zero-Barrier TopK Selection.
// Handles arbitrary E (register-cached fast path: RegCap=8 for E<=256, RegCap=16 for E<=512,
// streaming fallback for E>512 or K>32) and all scoring policies.
template <MoeRoutingKind Kind, int RegCap, int WarpsPerCta, bool Mixed>
__global__ __launch_bounds__(WarpsPerCta * 32) void topk_select_warp_kernel(
    const float* scores, RoutingBias bias, float temperature,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate, std::int32_t experts, std::int32_t padded_rows,
    std::int32_t top_k, std::int32_t tokens, bool has_shared_gate, bool renormalize,
    float scaling_factor, float eps, std::int32_t num_groups, std::int32_t top_k_groups,
    DeviceValidity validity, bool trigger_pdl) {
    if (trigger_pdl && threadIdx.x == 0) { pdl::trigger_dependents(); }
    if constexpr (WarpsPerCta == 1) { pdl::wait_for_dependencies(); }

    const int warp = (WarpsPerCta == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t    = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (t >= tokens) { return; }

    auto* dst_ids = out_ids + static_cast<std::int64_t>(t) * top_k;
    auto* dst_wts = out_weights + static_cast<std::int64_t>(t) * top_k;

    if (!validity.is_valid(t, tokens)) {
        for (int k = lane; k < top_k; k += 32) {
            dst_ids[k] = -1;
            dst_wts[k] = 0.0F;
        }
        if (lane == 0 && has_shared_gate && out_shared_gate) { out_shared_gate[t] = 0.0F; }
        return;
    }

    const float* correction_bias = Mixed ? bias(t) : bias.text;
    const bool normalize = Kind != MoeRoutingKind::TopKSqrtSoftplus || (renormalize && top_k > 1);
    const float* row = scores + static_cast<std::int64_t>(t) * padded_rows;
    // Register-resident cache for E <= 256 (RegCap=8) / E <= 512 (RegCap=16); avoids HBM re-reads!
    constexpr bool kUseReg  = (RegCap > 0);
    constexpr int kRegCap   = kUseReg ? RegCap : 1;
    float r_score[kRegCap];
    float r_raw[kRegCap];

    // For GroupLimitedTopK: find active group bitmask (supports up to 32 groups cleanly, or general fallback)
    std::uint32_t active_grp_mask = 0xFFFFFFFFU;
    if constexpr (Kind == MoeRoutingKind::GroupLimitedTopK) {
        const int gsize = experts / num_groups;
        // Compute top-2 score sum per group (up to 32 groups in warp lanes; for >32 groups fall back)
        if (num_groups <= 32) {
            float gscore = -CUDART_INF_F;
            if (lane < num_groups) {
                const int g0 = lane * gsize;
                float m1 = -CUDART_INF_F, m2 = -CUDART_INF_F;
                // Independent loads and sigmoid operations can overlap. Keep
                // the ordered top-two update free of data-dependent branches.
#pragma unroll 4
                for (int i = 0; i < gsize; ++i) {
                    const int e = g0 + i;
                    const float logit = row[e];
                    const float score = (1.0F / (1.0F + __expf(-logit))) +
                                        (correction_bias ? correction_bias[e] : 0.0F);
                    const float s = isfinite(logit) && isfinite(score) ? score : -CUDART_INF_F;
                    m2 = fmaxf(m2, fminf(m1, s));
                    m1 = fmaxf(m1, s);
                }
                gscore = m1 + (m2 > -CUDART_INF_F ? m2 : 0.0F);
            }
            active_grp_mask = 0U;
            for (int kg = 0; kg < top_k_groups; ++kg) {
                float bv = (lane < num_groups && !(active_grp_mask & (1U << lane))) ? gscore : -CUDART_INF_F;
                int bi   = (lane < num_groups) ? lane : INT_MAX;
                warp_argmax_tiebreak(bv, bi);
                if (bi >= 0 && bi < num_groups) { active_grp_mask |= (1U << bi); }
            }
        }
    }

    if constexpr (kUseReg) {
        const int gsize = (Kind == MoeRoutingKind::GroupLimitedTopK) ? (experts / num_groups) : 1;
#pragma unroll
        for (int i = 0; i < kRegCap; ++i) {
            const int e = i * 32 + lane;
            if (e < experts) {
                const float l = row[e];
                if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
                    r_raw[i]   = isfinite(l) ? l : -CUDART_INF_F;
                    r_score[i] = r_raw[i];
                } else {
                    const float raw = route_score<Kind>(l, temperature);
                    r_raw[i]        = raw;
                    float sc        = raw + (correction_bias ? correction_bias[e] : 0.0F);
                    if constexpr (Kind == MoeRoutingKind::GroupLimitedTopK) {
                        if (num_groups <= 32) {
                            const int g = e / gsize;
                            if (!(active_grp_mask & (1U << g))) { sc = -CUDART_INF_F; }
                        }
                    }
                    r_score[i] = isfinite(l) && isfinite(sc) ? sc : -CUDART_INF_F;
                }
            } else {
                r_raw[i]   = -CUDART_INF_F;
                r_score[i] = -CUDART_INF_F;
            }
        }
    }

    // Register path keeps one selected value per warp lane.
    int my_sel_id    = -1;
    float my_sel_raw = 0.0F;

    // The streaming path uses its output row for selections, so neither the
    // exclusion list nor publication of inactive slots is limited to 32 IDs.
    if constexpr (!kUseReg) {
        for (int j = lane; j < top_k; j += 32) {
            dst_ids[j] = -1;
            dst_wts[j] = 0.0F;
        }
        __syncwarp();
    }

    // Each lane visits IDs in ascending order. Strict comparison keeps the
    // first tie and never elects a masked, exhausted or non-finite slot.
    for (int k = 0; k < top_k; ++k) {
        float best_v = -CUDART_INF_F;
        int best_id  = INT_MAX;

        if constexpr (kUseReg) {
#pragma unroll
            for (int i = 0; i < kRegCap; ++i) {
                const int e    = i * 32 + lane;
                const float sc = r_score[i];
                if (sc > best_v) {
                    best_v  = sc;
                    best_id = e;
                }
            }
        } else {
            const int gsize = (Kind == MoeRoutingKind::GroupLimitedTopK) ? (experts / num_groups) : 1;
            for (int e = lane; e < experts; e += 32) {
                bool taken = false;
                for (int p = 0; p < k; ++p) {
                    if (dst_ids[p] == e) {
                        taken = true;
                        break;
                    }
                }
                if (taken) { continue; }
                const float l = row[e];
                if (!isfinite(l)) { continue; }
                float sc      = l;
                if constexpr (Kind != MoeRoutingKind::TopKSoftmax) {
                    const float raw = route_score<Kind>(l, temperature);
                    sc              = raw + (correction_bias ? correction_bias[e] : 0.0F);
                    if constexpr (Kind == MoeRoutingKind::GroupLimitedTopK) {
                        if (num_groups <= 32 && !(active_grp_mask & (1U << (e / gsize)))) {
                            continue;
                        }
                    }
                }
                if (isfinite(sc) && sc > best_v) {
                    best_v  = sc;
                    best_id = e;
                }
            }
        }

        float win_v = best_v;
        int win_id  = best_id;
        warp_argmax_tiebreak(win_v, win_id);

        if (win_id == INT_MAX) { break; }

        // Broadcast winner's raw value (for TopKSoftmax, win_v IS the exact raw logit!)
        float win_raw = win_v;
        if constexpr (kUseReg) {
            const int w_slot = win_id >> 5;
            const bool owns  = (lane == (win_id & 31));
            if (owns) {
#pragma unroll
                for (int i = 0; i < kRegCap; ++i) {
                    if (i == w_slot) {
                        if constexpr (Kind != MoeRoutingKind::TopKSoftmax) { win_raw = r_raw[i]; }
                        r_score[i] = -CUDART_INF_F;
                    }
                }
            }
            if constexpr (Kind != MoeRoutingKind::TopKSoftmax) {
                win_raw = __shfl_sync(0xFFFFFFFFU, win_raw, win_id & 31);
            }
        } else {
            const float l = row[win_id];
            win_raw       = (Kind == MoeRoutingKind::TopKSoftmax) ? l : route_score<Kind>(l, temperature);
            if (lane == 0) {
                dst_ids[k] = win_id;
                dst_wts[k] = win_raw;
            }
            __syncwarp();
        }

        if (lane == k) {
            my_sel_id  = win_id;
            my_sel_raw = win_raw;
        }
    }

    if (lane == 0 && has_shared_gate) {
        const float sl     = row[experts];
        out_shared_gate[t] = my_sel_id >= 0 && !isnan(sl) ? 1.0F / (1.0F + __expf(-sl)) : 0.0F;
    }
    if constexpr (!kUseReg) {
        const float m = __shfl_sync(0xFFFFFFFFU, my_sel_raw, 0);
        float sum = 0.0F;
        if (Kind == MoeRoutingKind::TopKSoftmax && !renormalize) {
            for (int e = lane; e < experts; e += 32) {
                if (isfinite(row[e])) { sum += __expf(row[e] - m); }
            }
        } else {
            for (int j = lane; j < top_k; j += 32) {
                if (dst_ids[j] < 0) { break; }
                sum += Kind == MoeRoutingKind::TopKSoftmax ? __expf(dst_wts[j] - m) : dst_wts[j];
            }
        }
        sum = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(sum), 0);
        for (int j = lane; j < top_k; j += 32) {
            if (dst_ids[j] < 0) { break; }
            if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
                dst_wts[j] = __expf(dst_wts[j] - m) / sum;
            } else {
                dst_wts[j] *= weight_multiplier(sum, scaling_factor, eps, normalize);
            }
        }
        return;
    }

    // Normalize & publish directly from lanes 0..top_k-1 (zero barriers!)
    if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
        const float m = __shfl_sync(0xFFFFFFFFU, my_sel_raw, 0);
        if (renormalize) {
            const float ex = (my_sel_id >= 0) ? __expf(my_sel_raw - m) : 0.0F;
            const float denom = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(ex), 0);
            if (lane < top_k) {
                const bool valid_id = my_sel_id >= 0;
                dst_ids[lane]       = my_sel_id;
                dst_wts[lane]       = valid_id ? (ex / denom) : 0.0F;
            }
        } else {
            // Full-E softmax denominator
            float lsum = 0.0F;
#pragma unroll
            for (int i = 0; i < kRegCap; ++i) { lsum += __expf(r_raw[i] - m); }
            const float denom = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(lsum), 0);
            if (lane < top_k) {
                const bool valid_id = my_sel_id >= 0;
                dst_ids[lane]       = my_sel_id;
                dst_wts[lane]       = valid_id ? (__expf(my_sel_raw - m) / denom) : 0.0F;
            }
        }
    } else {
        const float sum = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum((lane < top_k) ? my_sel_raw : 0.0F), 0);
        const float inv = weight_multiplier(sum, scaling_factor, eps, normalize);
        if (lane < top_k) {
            const bool valid_id = my_sel_id >= 0;
            dst_ids[lane]       = my_sel_id;
            dst_wts[lane]       = valid_id ? (my_sel_raw * inv) : 0.0F;
        }
    }
}

template <bool Mixed>
void dispatch_routes(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                     const __nv_bfloat16* control, RoutingBias bias, std::int32_t* out_ids,
                     float* out_weights, float* out_shared_gate, DeviceValidity validity,
                     const void* read_ahead, std::size_t read_ahead_bytes, float* scratch_scores,
                     int sm_count, bool trigger_pdl, bool compact, int dev, cudaStream_t stream) {
    const std::int32_t ctrl_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    const std::int32_t padded_rows =
        static_cast<std::int32_t>(common::moe_align_up(static_cast<std::size_t>(ctrl_rows), 16));

    const bool sqrt_route = spec.kind == MoeRoutingKind::TopKSqrtSoftplus;
    // Stage 1: Compute exact FP32 logits into scratch_scores[tokens, padded_rows]
    auto launch_scores = [&](auto mask) {
        if (tokens == 1) {
            router_gemv_t1_kernel<<<ctrl_rows, 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, spec.hidden, read_ahead, read_ahead_bytes, mask);
        } else if (tokens <= 4) {
            router_token_tile_kernel<4><<<ctrl_rows, 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
        } else if (tokens <= 16 || spec.hidden % 64 != 0) {
            const dim3 grid(ctrl_rows, (tokens + 7) / 8);
            router_token_tile_kernel<8><<<grid, 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
        } else if (tokens <= 512 &&
                   ((ctrl_rows + 63) / 64) * ((tokens + 63) / 64) < sm_count) {
            // High-SM-utilization BM=16, BN=64, BK=64 Tensor Core MMA with automatic Split-K when
            // base_ctas < sm_count (saturates all SMs at T=16..512 with L2-resident scratch_scores!).
            const int gx        = (ctrl_rows + 15) / 16;
            const int gy        = (tokens + 63) / 64;
            const int base_ctas = gx * gy;
            const int k_tiles   = spec.hidden / 64;
            const int target_sk = std::max(1, (sm_count * 2 + base_ctas - 1) / std::max(base_ctas, 1));
            const int sk        = std::min({target_sk, std::max(1, k_tiles / 2), 16});
            if (sk > 1 && k_tiles >= 4) {
                CUDA_CHECK(cudaMemsetAsync(
                    scratch_scores, 0,
                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(padded_rows) * sizeof(float),
                    stream));
                const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                                static_cast<unsigned>(sk));
                router_bf16_mma_kernel<16, 64, true><<<grid, 256, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
            } else {
                const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
                router_bf16_mma_kernel<16, 64, false><<<grid, 256, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
            }
        } else {
            // High-reuse BM=64, BN=64, BK=64 Tensor Core MMA with automatic Split-K when underfilling SMs
            const int gx        = (ctrl_rows + 63) / 64;
            const int gy        = (tokens + 63) / 64;
            const int base_ctas = gx * gy;
            const int k_tiles   = spec.hidden / 64;
            const int target_sk = (base_ctas < sm_count)
                                      ? std::max(1, (sm_count * 2 + base_ctas - 1) / std::max(base_ctas, 1))
                                      : 1;
            const int sk = std::min({target_sk, std::max(1, k_tiles / 2), 8});
            if (sk > 1 && k_tiles >= 4) {
                CUDA_CHECK(cudaMemsetAsync(
                    scratch_scores, 0,
                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(padded_rows) * sizeof(float),
                    stream));
                const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                                static_cast<unsigned>(sk));
                router_bf16_mma_kernel<64, 64, true><<<grid, 128, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
            } else {
                const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
                router_bf16_mma_kernel<64, 64, false><<<grid, 128, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
            }
        }
    };
    const bool compact_route = compact && spec.hidden == kSlabHidden && sqrt_entries_per_lane(spec);
    const auto alignment =
        reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(control);
    if (compact_route &&
        (tokens <= 16 || (spec.experts < 256 && tokens <= 64 && (alignment & 31) == 0))) {
        launch_slab(x, control, scratch_scores, tokens, spec, stream);
    } else if (decode_partitions(spec, tokens) > 1) {
        launch_decode(x, control, scratch_scores, tokens, spec, stream);
    } else if (sqrt_route && tokens > 16 && spec.hidden % 64 == 0 && ctrl_rows % 16 == 0 &&
               tokens <= 65535) {
        project_sqrt_scores(x, control, {scratch_scores, ctrl_rows}, tokens, spec.hidden, sm_count,
                            compact_route, dev, stream);
    } else if (compact && tokens > 1 && spec.kind == MoeRoutingKind::TopKSigmoid &&
               ctrl_rows % 48 == 0 && spec.hidden % 1024 == 0 && !read_ahead && tokens <= 65535) {
        // Keep wider projections on ties. A narrower tile may remove
        // a partially occupied final wave on a small device.
        const auto cost = [&](int n) {
            const int blocks = (ctrl_rows / 48) * common::div_up(tokens, n);
            return common::div_up(blocks, sm_count) * n;
        };
        if (tokens > 512 && cost(48) < cost(64)) {
            constexpr GemmKernelSpec s{.tile = {48, 48, 64},
                                       .warp = {16, 24, 1},
                                       .pipe = {.stages = 2, .min_blocks = 2}};
            const bf16::Bf16TmaDescriptors desc{
                bf16::make_bf16_tma_map<64, false>(control, ctrl_rows, spec.hidden, 48),
                bf16::make_bf16_tma_map<64, false>(x, tokens, spec.hidden, 48)};
            const dim3 grid(ctrl_rows / 48, common::div_up(tokens, 48));
            route_tma<s><<<grid, s.threads(), 0, stream>>>(
                desc, {scratch_scores, ctrl_rows}, tokens, spec.hidden / 64);
        } else {
            project_dense_scores(x, control, {scratch_scores, ctrl_rows}, tokens, spec.hidden,
                                 dev, stream);
        }
    } else if (validity.valid_columns || validity.active_limit) {
        launch_scores(validity);
    } else {
        launch_scores(DenseTokens{});
    }
    CUDA_CHECK(cudaGetLastError());

    if (sqrt_route &&
        launch_sqrt_select(scratch_scores, tokens, spec, bias, out_ids, out_weights, validity,
                           trigger_pdl, stream)) {
        return;
    }

    if (!Mixed && spec.kind == MoeRoutingKind::TopKSigmoid && spec.top_k == 8 && spec.renormalize &&
        spec.experts == 9 * 32) {
        auto launch = [&]<int W>() {
            select_sigmoid_top8<W, 9><<<(tokens + W - 1) / W, W * 32, 0, stream>>>(
                scratch_scores, bias.text, out_ids, out_weights, tokens,
                spec.scaling_factor, spec.normalization_epsilon, validity, trigger_pdl);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens < 512) { launch.template operator()<4>(); }
        else { launch.template operator()<8>(); }
        return;
    }

    // Stage 2: PDL-chained Warp-Per-Token TopK Selection
    //   tokens <= 16: 1 warp/CTA (tokens CTAs across SMs, zero idle warps at T=1..8)
    //   tokens >  16: 4 warps/CTA
    auto launch_topk = [&]<MoeRoutingKind K>() {
        auto go = [&]<int RegCap>() {
            if (tokens <= 16) {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{dim3(static_cast<unsigned>(tokens)), dim3(32), 0, stream},
                    topk_select_warp_kernel<K, RegCap, 1, Mixed>, scratch_scores, bias,
                    spec.gate_temperature, out_ids, out_weights, out_shared_gate, spec.experts,
                    padded_rows, spec.top_k, tokens, spec.has_shared_gate, spec.renormalize,
                    spec.scaling_factor, spec.normalization_epsilon, spec.num_groups,
                    spec.top_k_groups, validity, trigger_pdl));
            } else {
                const dim3 sel_grid((tokens + 3) / 4);
                topk_select_warp_kernel<K, RegCap, 4, Mixed><<<sel_grid, 128, 0, stream>>>(
                    scratch_scores, bias, spec.gate_temperature, out_ids, out_weights,
                    out_shared_gate, spec.experts, padded_rows, spec.top_k, tokens,
                    spec.has_shared_gate, spec.renormalize, spec.scaling_factor,
                    spec.normalization_epsilon, spec.num_groups, spec.top_k_groups, validity,
                    trigger_pdl);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (spec.top_k > 32) {
            go.template operator()<0>();
        } else if (spec.experts <= 256) {
            go.template operator()<8>();
        } else if (spec.experts <= 512) {
            go.template operator()<16>();
        } else {
            go.template operator()<0>();
        }
    };
    if (spec.kind == MoeRoutingKind::TopKSoftmax) {
        launch_topk.template operator()<MoeRoutingKind::TopKSoftmax>();
    } else if (spec.kind == MoeRoutingKind::TopKSigmoid) {
        launch_topk.template operator()<MoeRoutingKind::TopKSigmoid>();
    } else if (spec.kind == MoeRoutingKind::GroupLimitedTopK) {
        launch_topk.template operator()<MoeRoutingKind::GroupLimitedTopK>();
    } else {
        launch_topk.template operator()<MoeRoutingKind::TopKSqrtSoftplus>();
    }
}

} // namespace

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const __nv_bfloat16* control, const float* correction_bias,
                         std::int32_t* out_ids, float* out_weights, float* out_shared_gate,
                         DeviceValidity validity, const void* read_ahead,
                         std::size_t read_ahead_bytes, float* scratch_scores, int sm_count,
                         bool trigger_pdl, bool compact, int dev, cudaStream_t stream) {
    dispatch_routes<false>(x, tokens, spec, control, {correction_bias, nullptr, nullptr}, out_ids,
                           out_weights, out_shared_gate, validity, read_ahead, read_ahead_bytes,
                           scratch_scores, sm_count, trigger_pdl, compact, dev, stream);
}

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const MoeRoutingInputs& weights, std::int32_t* out_ids, float* out_weights,
                         float* out_shared_gate, DeviceValidity validity, const void* read_ahead,
                         std::size_t read_ahead_bytes, float* scratch_scores, int sm_count,
                         bool trigger_pdl, bool compact, int dev, cudaStream_t stream) {
    const auto* control = static_cast<const __nv_bfloat16*>(
        weights.control.qdata ? weights.control.qdata : weights.control.payload);
    const auto* text = static_cast<const float*>(weights.correction_bias.data);
    if (!weights.image_token_mask.data) {
        launch_route_tokens(x, tokens, spec, control, text, out_ids, out_weights, out_shared_gate,
                            validity, read_ahead, read_ahead_bytes, scratch_scores, sm_count,
                            trigger_pdl, compact, dev, stream);
        return;
    }
    const RoutingBias bias{text, static_cast<const float*>(weights.correction_bias_vl.data),
                           static_cast<const std::uint8_t*>(weights.image_token_mask.data)};
    dispatch_routes<true>(x, tokens, spec, control, bias, out_ids, out_weights, out_shared_gate,
                          validity, read_ahead, read_ahead_bytes, scratch_scores, sm_count,
                          trigger_pdl, compact, dev, stream);
}

} // namespace ninfer::ops::sm12x::moe
