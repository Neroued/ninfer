#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/gdn/launch.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear_attention/core/state_io.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

__global__ void gdn_control_kernel(const __nv_bfloat16* __restrict__ a,
                                   const __nv_bfloat16* __restrict__ b,
                                   const float* __restrict__ a_log,
                                   const float* __restrict__ dt_bias, float* __restrict__ g_out,
                                   float* __restrict__ beta_out, std::int32_t heads,
                                   std::int64_t total) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) { return; }
    const std::int32_t h = static_cast<std::int32_t>(idx % heads);
    const float av       = __bfloat162float(a[idx]);
    const float bv       = __bfloat162float(b[idx]);
    g_out[idx]           = -expf(a_log[h]) * common::softplus(av + dt_bias[h]);
    beta_out[idx]        = common::sigmoid(bv);
}

// ============================================================================
// 1A. Single-Launch Fused SIMT Norm + Control Projection (for M <= 32, ANY H, K!)
//     1 CTA = (head, Tile tokens), computes aa[Tile], bb[Tile], ss[Tile] in 1 pass,
//     writes g/beta, and publishes disjoint 1/H slice of normalized_out!
//     Zero workspace, 1 single kernel launch, no intermediate norm roundtrip!
// ============================================================================
template <bool UnitOffset, int Tile, int Threads, bool PdlWait = false>
__global__ __launch_bounds__(Threads) void gdn_norm_control_simt_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ aw, const __nv_bfloat16* __restrict__ bw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ h_out, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, float eps,
    const __nv_bfloat16* __restrict__ res = nullptr, __nv_bfloat16* __restrict__ res_out = nullptr) {
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int head       = static_cast<int>(blockIdx.x);
    const int first      = static_cast<int>(blockIdx.y) * Tile;
    if (head >= heads || first >= tokens) { return; }

    const std::int64_t D64 = static_cast<std::int64_t>(hidden_dim);
    const auto* a_row      = aw + static_cast<std::int64_t>(head) * D64;
    const auto* b_row      = bw + static_cast<std::int64_t>(head) * D64;

    float aa[Tile]{}, bb[Tile]{}, ss[Tile]{};
    const bool vec8 = ((hidden_dim & 7) == 0);
    if (vec8) {
        bool pdl_waited = false;
        for (int base = tid * 8; base < hidden_dim; base += Threads * 8) {
            const uint4 av = common::load_vec<uint4>(a_row + base);
            const uint4 bv = common::load_vec<uint4>(b_row + base);
            const uint4 nv = common::load_vec<uint4>(nw + base);
            if constexpr (PdlWait) {
                if (!pdl_waited) {
                    pdl::wait_for_dependencies();
                    pdl_waited = true;
                }
            }
            const unsigned* ap = reinterpret_cast<const unsigned*>(&av);
            const unsigned* bp = reinterpret_cast<const unsigned*>(&bv);
            const unsigned* np = reinterpret_cast<const unsigned*>(&nv);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t >= tokens) { continue; }
                const std::int64_t off = static_cast<std::int64_t>(first + t) * D64 + base;
                uint4 xv               = common::load_vec<uint4>(x + off);
                if (res != nullptr) {
                    const uint4 rv     = common::load_vec<uint4>(res + off);
                    unsigned* xw       = reinterpret_cast<unsigned*>(&xv);
                    const unsigned* rp = reinterpret_cast<const unsigned*>(&rv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 xf = common::bf16x2_bits_to_float2(xw[p]);
                        const float2 rf = common::bf16x2_bits_to_float2(rp[p]);
                        xw[p]           = common::pack_bf16x2(xf.x + rf.x, xf.y + rf.y);
                    }
                }
                const unsigned* xp = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 a = common::bf16x2_bits_to_float2(ap[p]);
                    const float2 b = common::bf16x2_bits_to_float2(bp[p]);
                    const float2 n = common::bf16x2_bits_to_float2(np[p]);
                    const float2 v = common::bf16x2_bits_to_float2(xp[p]);
                    const float z0 = v.x * (UnitOffset ? (1.0F + n.x) : n.x);
                    const float z1 = v.y * (UnitOffset ? (1.0F + n.y) : n.y);
                    aa[t] = fmaf(a.x, z0, aa[t]);
                    aa[t] = fmaf(a.y, z1, aa[t]);
                    bb[t] = fmaf(b.x, z0, bb[t]);
                    bb[t] = fmaf(b.y, z1, bb[t]);
                    ss[t] = fmaf(v.x, v.x, ss[t]);
                    ss[t] = fmaf(v.y, v.y, ss[t]);
                }
            }
        }
    } else {
        bool pdl_waited = false;
        for (int k = tid; k < hidden_dim; k += Threads) {
            const float a = __bfloat162float(a_row[k]);
            const float b = __bfloat162float(b_row[k]);
            const float n = __bfloat162float(nw[k]);
            if constexpr (PdlWait) {
                if (!pdl_waited) {
                    pdl::wait_for_dependencies();
                    pdl_waited = true;
                }
            }
            const float s = UnitOffset ? (1.0F + n) : n;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t >= tokens) { continue; }
                const std::int64_t idx = static_cast<std::int64_t>(first + t) * D64 + k;
                float v                = __bfloat162float(x[idx]);
                if (res != nullptr) {
                    v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(res[idx])));
                }
                const float z = v * s;
                aa[t] = fmaf(a, z, aa[t]);
                bb[t] = fmaf(b, z, bb[t]);
                ss[t] = fmaf(v, v, ss[t]);
            }
        }
    }

    __shared__ float partial[3][Tile][kWarps];
    __shared__ float inverse[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        aa[t] = common::warp_sum<32>(aa[t]);
        bb[t] = common::warp_sum<32>(bb[t]);
        ss[t] = common::warp_sum<32>(ss[t]);
        if (lane == 0) {
            partial[0][t][warp] = aa[t];
            partial[1][t][warp] = bb[t];
            partial[2][t][warp] = ss[t];
        }
    }
    __syncthreads();

    if (tid < Tile) {
        float a = 0.0F, b = 0.0F, s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            a += partial[0][tid][w];
            b += partial[1][tid][w];
            s += partial[2][tid][w];
        }
        const float inv = rsqrtf(s / static_cast<float>(hidden_dim) + eps);
        inverse[tid]    = inv;
        if (first + tid < tokens) {
            const std::int64_t i = static_cast<std::int64_t>(first + tid) * heads + head;
            g_out[i]             = -expf(a_log[head]) * common::softplus(a * inv + dt_bias[head]);
            beta_out[i]          = common::sigmoid(b * inv);
        }
    }
    __syncthreads();

    // Disjoint pair-aligned slices across all `heads` CTAs avoid a separate RMSNorm launch!
    // Caller guarantees `res_out` does not alias `x` or `res` here, so writing both `h_out` and
    // `res_out` in disjoint 1/H slices is 100% race-free.
    if ((hidden_dim & 1) == 0) {
        const int total_pairs    = hidden_dim >> 1;
        const int pairs_per_head = (total_pairs + heads - 1) / heads;
        const int p_begin        = head * pairs_per_head;
        const int p_end          = min(total_pairs, p_begin + pairs_per_head);
        const auto* x2           = reinterpret_cast<const __nv_bfloat162*>(x);
        const auto* r2           = reinterpret_cast<const __nv_bfloat162*>(res);
        auto* ro2                = reinterpret_cast<__nv_bfloat162*>(res_out);
        const auto* nw2          = reinterpret_cast<const __nv_bfloat162*>(nw);
        auto* h2                 = reinterpret_cast<__nv_bfloat162*>(h_out);
        for (int pair = p_begin + tid; pair < p_end; pair += Threads) {
            const float2 n = __bfloat1622float2(nw2[pair]);
            const float s0 = UnitOffset ? (1.0F + n.x) : n.x;
            const float s1 = UnitOffset ? (1.0F + n.y) : n.y;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t < tokens) {
                    const std::int64_t i =
                        static_cast<std::int64_t>(first + t) * total_pairs + pair;
                    float2 v = __bfloat1622float2(x2[i]);
                    if (r2 != nullptr) {
                        const float2 rf        = __bfloat1622float2(r2[i]);
                        const __nv_bfloat162 s = __floats2bfloat162_rn(v.x + rf.x, v.y + rf.y);
                        if (ro2 != nullptr) { ro2[i] = s; }
                        v = __bfloat1622float2(s);
                    }
                    const float iv = inverse[t];
                    h2[i]          = __floats2bfloat162_rn(v.x * iv * s0, v.y * iv * s1);
                }
            }
        }
    } else {
        const int per_head = (hidden_dim + heads - 1) / heads;
        const int k_begin  = head * per_head;
        const int k_end    = min(hidden_dim, k_begin + per_head);
        for (int k = k_begin + tid; k < k_end; k += Threads) {
            const float n = __bfloat162float(nw[k]);
            const float s = UnitOffset ? (1.0F + n) : n;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t < tokens) {
                    const std::int64_t i = static_cast<std::int64_t>(first + t) * D64 + k;
                    float xv             = __bfloat162float(x[i]);
                    if (res != nullptr) {
                        const __nv_bfloat16 sum =
                            __float2bfloat16_rn(xv + __bfloat162float(res[i]));
                        if (res_out != nullptr) { res_out[i] = sum; }
                        xv = __bfloat162float(sum);
                    }
                    h_out[i] = __float2bfloat16_rn(xv * inverse[t] * s);
                }
            }
        }
    }
}

// ============================================================================
// 1B. Single-Launch Split-AB Tiled GEMV (for !with_norm && M <= 8)
//     2*H CTAs x ceil(M/ColTile): zero workspace, 1 kernel launch!
// ============================================================================
template <int ColTile, int Threads, bool PdlWait = false>
__global__ __launch_bounds__(Threads) void gdn_control_proj_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens) {
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int cta_id     = static_cast<int>(blockIdx.x);
    if (cta_id >= 2 * heads) { return; }
    const bool is_b = (cta_id >= heads);
    const int head  = is_b ? (cta_id - heads) : cta_id;
    const int t0    = static_cast<int>(blockIdx.y) * ColTile;
    const int ncols = min(ColTile, tokens - t0);
    if (ncols <= 0) { return; }

    const auto* wrow = (is_b ? b_weight : a_weight) + static_cast<std::int64_t>(head) * hidden_dim;
    float acc[ColTile]{};

    if ((hidden_dim & 7) == 0) {
        const int num_vecs = hidden_dim >> 3;
        bool pdl_waited    = false;
        for (int v = tid; v < num_vecs; v += Threads) {
            const int k    = v << 3;
            const uint4 wv = common::load_vec<uint4>(wrow + k);
            if constexpr (PdlWait) {
                if (!pdl_waited) {
                    pdl::wait_for_dependencies();
                    pdl_waited = true;
                }
            }
            const unsigned* wp = reinterpret_cast<const unsigned*>(&wv);
#pragma unroll
            for (int c = 0; c < ColTile; ++c) {
                if (c < ncols) {
                    const uint4 xv = common::load_vec<uint4>(
                        x + static_cast<std::int64_t>(t0 + c) * hidden_dim + k);
                    const unsigned* xp = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 wf = common::bf16x2_bits_to_float2(wp[p]);
                        const float2 xf = common::bf16x2_bits_to_float2(xp[p]);
                        acc[c]          = fmaf(wf.x, xf.x, acc[c]);
                        acc[c]          = fmaf(wf.y, xf.y, acc[c]);
                    }
                }
            }
        }
    } else {
        bool pdl_waited = false;
        for (int k = tid; k < hidden_dim; k += Threads) {
            const float wv = __bfloat162float(wrow[k]);
            if constexpr (PdlWait) {
                if (!pdl_waited) {
                    pdl::wait_for_dependencies();
                    pdl_waited = true;
                }
            }
#pragma unroll
            for (int c = 0; c < ColTile; ++c) {
                if (c < ncols) {
                    const float xv =
                        __bfloat162float(x[static_cast<std::int64_t>(t0 + c) * hidden_dim + k]);
                    acc[c] = fmaf(wv, xv, acc[c]);
                }
            }
        }
    }

    __shared__ float sm_acc[ColTile][kWarps];
#pragma unroll
    for (int c = 0; c < ColTile; ++c) {
        acc[c] = common::warp_sum<32>(acc[c]);
        if (lane == 0) { sm_acc[c][warp] = acc[c]; }
    }
    __syncthreads();

    if (tid < ncols) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { sum += sm_acc[tid][w]; }
        const std::int64_t idx = static_cast<std::int64_t>(t0 + tid) * heads + head;
        if (is_b) {
            beta_out[idx] = common::sigmoid(sum);
        } else {
            g_out[idx] = -expf(a_log[head]) * common::softplus(sum + dt_bias[head]);
        }
    }
}

// ============================================================================
// 2. Single-Pass Register-Cached RMSNorm for Large M (M > 32, 1.0x x read!)
//    Caches up to 8192 BF16 elements (4 x uint4/thread @ 256 threads) in registers
//    so x is read from DRAM/L2 ONCE instead of TWICE, optionally zeroes g/beta
//    for small-M split-K, then triggers PDL!
// ============================================================================
template <bool UnitOffset, bool ZeroCtrl, bool PdlWait = false>
__global__ __launch_bounds__(256, 4) void gdn_rmsnorm_large_m_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ h_out, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, float eps,
    const __nv_bfloat16* residual = nullptr, __nv_bfloat16* residual_out = nullptr) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int tok          = static_cast<int>(blockIdx.x);
    if (tok >= tokens) { return; }

    if constexpr (ZeroCtrl) {
        const std::int64_t row_off = static_cast<std::int64_t>(tok) * heads;
        for (int h = tid; h < heads; h += kThreads) {
            g_out[row_off + h]    = 0.0F;
            beta_out[row_off + h] = 0.0F;
        }
    }
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }

    const std::int64_t D64 = static_cast<std::int64_t>(hidden_dim);
    const auto* x_row      = x + static_cast<std::int64_t>(tok) * D64;
    const auto* res_row    = residual ? (residual + static_cast<std::int64_t>(tok) * D64) : nullptr;
    auto* res_out_row      = residual_out ? (residual_out + static_cast<std::int64_t>(tok) * D64) : nullptr;
    auto* h_row            = h_out + static_cast<std::int64_t>(tok) * D64;

    __shared__ float sm_red[kWarps];
    __shared__ float sm_inv;

    const bool fast_cached = ((hidden_dim & 7) == 0) && (hidden_dim <= kThreads * 8 * 4);
    if (fast_cached) {
        uint4 xc[4];
        float sum_sq = 0.0F;
        int n_chunks = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int base = (c * kThreads + tid) * 8;
            if (base < hidden_dim) {
                uint4 v;
                asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                             : "l"(x_row + base));
                if (res_row != nullptr) {
                    const uint4 rv    = common::load_vec<uint4>(res_row + base);
                    unsigned* vp      = reinterpret_cast<unsigned*>(&v);
                    const unsigned* rp = reinterpret_cast<const unsigned*>(&rv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 xf = common::bf16x2_bits_to_float2(vp[k]);
                        const float2 rf = common::bf16x2_bits_to_float2(rp[k]);
                        vp[k]           = common::pack_bf16x2(xf.x + rf.x, xf.y + rf.y);
                    }
                    if (res_out_row != nullptr) { common::store_vec(res_out_row + base, v); }
                }
                xc[c]             = v;
                const unsigned* p = reinterpret_cast<const unsigned*>(&xc[c]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f = common::bf16x2_bits_to_float2(p[k]);
                    sum_sq         = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_sq));
                }
                n_chunks = c + 1;
            }
        }
        sum_sq = common::warp_reduce_sum(sum_sq);
        if (lane == 0) { sm_red[warp] = sum_sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sm_red[lane] : 0.0F;
            v       = common::warp_reduce_sum(v);
            if (lane == 0) { sm_inv = rsqrtf(v / static_cast<float>(hidden_dim) + eps); }
        }
        __syncthreads();
        const float inv = sm_inv;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                const int base    = (c * kThreads + tid) * 8;
                const uint4 nv    = common::load_vec<uint4>(nw + base);
                const unsigned* p = reinterpret_cast<const unsigned*>(&xc[c]);
                const unsigned* g = reinterpret_cast<const unsigned*>(&nv);
                uint4 out_v;
                unsigned* op = reinterpret_cast<unsigned*>(&out_v);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f = common::bf16x2_bits_to_float2(p[k]);
                    const float2 w = common::bf16x2_bits_to_float2(g[k]);
                    const float w0 = UnitOffset ? (1.0F + w.x) : w.x;
                    const float w1 = UnitOffset ? (1.0F + w.y) : w.y;
                    op[k]          = common::pack_bf16x2(f.x * inv * w0, f.y * inv * w1);
                }
                common::store_vec(h_row + base, out_v);
            }
        }
    } else {
        float sum_sq = 0.0F;
        for (int i = tid; i < hidden_dim; i += kThreads) {
            float v = __bfloat162float(x_row[i]);
            if (res_row != nullptr) {
                const __nv_bfloat16 sb = __float2bfloat16_rn(v + __bfloat162float(res_row[i]));
                if (res_out_row != nullptr) { res_out_row[i] = sb; }
                v = __bfloat162float(sb);
            }
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = common::warp_reduce_sum(sum_sq);
        if (lane == 0) { sm_red[warp] = sum_sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sm_red[lane] : 0.0F;
            v       = common::warp_reduce_sum(v);
            if (lane == 0) { sm_inv = rsqrtf(v / static_cast<float>(hidden_dim) + eps); }
        }
        __syncthreads();
        const float inv = sm_inv;
        for (int i = tid; i < hidden_dim; i += kThreads) {
            float xv = __bfloat162float(x_row[i]);
            if (res_row != nullptr) {
                xv = (res_out_row != nullptr)
                         ? __bfloat162float(res_out_row[i])
                         : __bfloat162float(__float2bfloat16_rn(xv + __bfloat162float(res_row[i])));
            }
            const float wv = __bfloat162float(nw[i]);
            const float g  = UnitOffset ? (1.0F + wv) : wv;
            h_row[i]       = __float2bfloat16(xv * inv * g);
        }
    }

    pdl::trigger_dependents();
}

template <bool PdlWait = false>
__global__ __launch_bounds__(256) void gdn_zero_ctrl_kernel(float* __restrict__ g_out,
                                                            float* __restrict__ beta_out,
                                                            std::int64_t total) {
    const std::int64_t v_idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t base = v_idx * 4;
    if (base + 3 < total) {
        const float4 z = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        common::store_vec(g_out + base, z);
        common::store_vec(beta_out + base, z);
    } else {
        for (std::int64_t i = base; i < total && i < base + 4; ++i) {
            g_out[i]    = 0.0F;
            beta_out[i] = 0.0F;
        }
    }
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
    pdl::trigger_dependents();
}

template <bool Vec4>
__global__ __launch_bounds__(256) void gdn_control_inplace_epilogue_kernel(
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ g_out,
    float* __restrict__ beta_out, std::int32_t heads, common::FastDivisorU31 h_div,
    std::int64_t total_units) {
    pdl::wait_for_dependencies();
    const std::int64_t u =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (u >= total_units) { return; }
    if constexpr (Vec4) {
        const std::uint32_t h4 = static_cast<std::uint32_t>(heads >> 2);
        const std::uint32_t q  = h_div.divide(static_cast<std::uint32_t>(u));
        const std::int32_t h0  = static_cast<std::int32_t>((static_cast<std::uint32_t>(u) - q * h4) << 2);
        const std::int64_t base = u << 2;
        const float4 al = common::load_vec<float4>(a_log + h0);
        const float4 db = common::load_vec<float4>(dt_bias + h0);
        const float4 gv = common::load_vec<float4>(g_out + base);
        const float4 bv = common::load_vec<float4>(beta_out + base);
        common::store_vec(
            g_out + base,
            make_float4(-expf(al.x) * common::softplus(gv.x + db.x),
                        -expf(al.y) * common::softplus(gv.y + db.y),
                        -expf(al.z) * common::softplus(gv.z + db.z),
                        -expf(al.w) * common::softplus(gv.w + db.w)));
        common::store_vec(
            beta_out + base,
            make_float4(common::sigmoid(bv.x), common::sigmoid(bv.y), common::sigmoid(bv.z),
                        common::sigmoid(bv.w)));
    } else {
        const std::uint32_t q = h_div.divide(static_cast<std::uint32_t>(u));
        const std::int32_t h =
            static_cast<std::int32_t>(static_cast<std::uint32_t>(u) - q * static_cast<std::uint32_t>(heads));
        g_out[u]    = -expf(a_log[h]) * common::softplus(g_out[u] + dt_bias[h]);
        beta_out[u] = common::sigmoid(beta_out[u]);
    }
}

__device__ __forceinline__ int swz64(int row, int col) { return col ^ ((row & 7) << 3); }

// ============================================================================
// 3A. Single-Launch Paired-AB Intra-CTA Warp-Split-K cp.async BF16 MMA
//     - Paired A+B grid = (ceil(heads/16), ceil(tokens/BlockT)) -> 1 wave on SM120,
//       reads x only ceil(heads/16) times (half the x L2 traffic of unpaired!).
//     - 8 warps = TWarps (BlockT/8) x KWarps (8/TWarps):
//         * BlockT=16 -> TWarps=2, KWarps=4, kBlockK=256 (48 KB SMEM, 10 iters @ K=2560!)
//         * BlockT=32 -> TWarps=4, KWarps=2, kBlockK=128 (32 KB SMEM, 2x weight reuse!)
//     - Reduces KWarps partials via 1 __syncthreads() in aliased SMEM and writes
//       g_out & beta_out directly. ZERO workspace, ZERO zero/epilogue launches,
//       ZERO atomics, ZERO grid.sync(), 100% deterministic!
// ============================================================================
template <int BlockT, int KWarps>
struct PairedWskSmem {
    static constexpr int kBlockH = 16;
    static constexpr int kSliceK = 64;
    static constexpr int kStages = 3;
    union {
        struct {
            __nv_bfloat16 x[kStages][KWarps][BlockT * kSliceK];
            __nv_bfloat16 wa[kStages][KWarps][kBlockH * kSliceK];
            __nv_bfloat16 wb[kStages][KWarps][kBlockH * kSliceK];
        } mma;
        struct {
            float a[KWarps][BlockT][kBlockH + 1];
            float b[KWarps][BlockT][kBlockH + 1];
        } red;
    };
};

template <int BlockT, int KWarps, bool PdlWaitBeforeRead>
__global__ __launch_bounds__(256, 1) void gdn_control_proj_paired_wsk_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens) {
    if constexpr (PdlWaitBeforeRead) { pdl::wait_for_dependencies(); }

    constexpr int kBlockH  = 16;
    constexpr int kSliceK  = 64;
    constexpr int kBlockK  = KWarps * kSliceK;
    constexpr int kTWarps  = BlockT / 8;
    constexpr int kThreads = 256;
    static_assert(kTWarps * KWarps == 8);
    constexpr int kXPerThr = (KWarps * BlockT * (kSliceK / 8)) / kThreads;
    constexpr int kWPerThr = (2 * KWarps * kBlockH * (kSliceK / 8)) / kThreads;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int tw       = warp & (kTWarps - 1);
    const int kw       = warp / kTWarps;
    const int h0       = static_cast<int>(blockIdx.x) * kBlockH;
    const int t0       = static_cast<int>(blockIdx.y) * BlockT;
    const int total_kt = hidden_dim / kBlockK;

    extern __shared__ __align__(16) std::byte dyn_smem[];
    auto& sm = *reinterpret_cast<PairedWskSmem<BlockT, KWarps>*>(dyn_smem);

    // Precompute all loop-invariant global/SMEM addresses ONCE outside the K-loop!
    // Each kw slice (64 threads = kTWarps warps) owns & loads ONLY its own kw SMEM slice,
    // allowing independent 64-thread bar.sync per K-slice instead of 256-thread CTA stalls!
    constexpr int kGrpThreads = kTWarps * 32;
    const int grp_tid         = tw * 32 + lane;
    const __nv_bfloat16* x_ptrs[kXPerThr];
    int x_sm_off[kXPerThr];
    int x_zbytes[kXPerThr];
#pragma unroll
    for (int i = 0; i < kXPerThr; ++i) {
        const int vec = grp_tid + i * kGrpThreads;
        const int kk  = (vec & 7) << 3;
        const int tr  = vec >> 3;
        const int tok = t0 + tr;
        const bool ok = tok < tokens;
        x_ptrs[i]     = x + static_cast<std::int64_t>(ok ? tok : 0) * hidden_dim + kw * kSliceK + kk;
        x_sm_off[i]   = tr * kSliceK + swz64(tr, kk);
        x_zbytes[i]   = ok ? 16 : 0;
    }

    const __nv_bfloat16* w_ptrs[kWPerThr];
    int w_sm_off[kWPerThr];
    int w_zbytes[kWPerThr];
    bool w_is_b[kWPerThr];
    constexpr int kWGrpVecs = kBlockH * (kSliceK / 8);
#pragma unroll
    for (int i = 0; i < kWPerThr; ++i) {
        const int vec  = grp_tid + i * kGrpThreads;
        const bool isb = vec >= kWGrpVecs;
        const int v    = isb ? (vec - kWGrpVecs) : vec;
        const int kk   = (v & 7) << 3;
        const int hr   = v >> 3;
        const int h    = h0 + hr;
        const bool ok  = h < heads;
        w_is_b[i]      = isb;
        w_ptrs[i]      = (isb ? b_weight : a_weight) +
                         static_cast<std::int64_t>(ok ? h : 0) * hidden_dim + kw * kSliceK + kk;
        w_sm_off[i]    = hr * kSliceK + swz64(hr, kk);
        w_zbytes[i]    = ok ? 16 : 0;
    }

    const bool full_tile = (t0 + BlockT <= tokens) && (h0 + kBlockH <= heads);

    auto stage_load_full = [&](int st, int k_base) {
        __nv_bfloat16* sx_base  = sm.mma.x[st][kw];
        __nv_bfloat16* swa_base = sm.mma.wa[st][kw];
        __nv_bfloat16* swb_base = sm.mma.wb[st][kw];
#pragma unroll
        for (int i = 0; i < kXPerThr; ++i) {
            common::cp_async<16, Cache::cg>(sx_base + x_sm_off[i], x_ptrs[i] + k_base);
        }
#pragma unroll
        for (int i = 0; i < kWPerThr; ++i) {
            __nv_bfloat16* dst = (w_is_b[i] ? swb_base : swa_base) + w_sm_off[i];
            common::cp_async<16, Cache::cg>(dst, w_ptrs[i] + k_base);
        }
    };

    auto stage_load_pred = [&](int st, int k_base) {
        __nv_bfloat16* sx_base  = sm.mma.x[st][kw];
        __nv_bfloat16* swa_base = sm.mma.wa[st][kw];
        __nv_bfloat16* swb_base = sm.mma.wb[st][kw];
#pragma unroll
        for (int i = 0; i < kXPerThr; ++i) {
            common::cp_async_zfill<16, Cache::cg>(sx_base + x_sm_off[i], x_ptrs[i] + k_base,
                                                  x_zbytes[i]);
        }
#pragma unroll
        for (int i = 0; i < kWPerThr; ++i) {
            __nv_bfloat16* dst = (w_is_b[i] ? swb_base : swa_base) + w_sm_off[i];
            common::cp_async_zfill<16, Cache::cg>(dst, w_ptrs[i] + k_base, w_zbytes[i]);
        }
    };

    const int a_mat    = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int x_rin    = tw * 8 + (lane & 7);
    const int x_coloff = ((lane >> 3) & 1) << 3;

    float acc_a[4]{};
    float acc_b[4]{};

    auto grp_sync = [&]() {
        const int bar_id = kw + 1;
        asm volatile("bar.sync %0, %1;" : : "r"(bar_id), "n"(kGrpThreads) : "memory");
    };

    // 3-stage pipeline with K-group local bar.sync and software-pipelined LDSM!
    auto run_loop = [&](auto load_fn) {
        load_fn(0, 0);
        common::cp_commit();
        if (total_kt > 1) { load_fn(1, kBlockK); }
        common::cp_commit();

        int st = 0;
        int wr = 2;
#pragma unroll 1
        for (int it = 0; it < total_kt; ++it) {
            if (it + 2 < total_kt) { load_fn(wr, (it + 2) * kBlockK); }
            common::cp_commit();
            common::cp_wait<2>();
            grp_sync();

            unsigned af[2][4], bf[2][4], xf[2][2];
            auto load_frag = [&](int buf, int ki) {
                const int k_sub = ki * 16;
                common::ldmatrix_x4(
                    af[buf][0], af[buf][1], af[buf][2], af[buf][3],
                    common::smem_addr(&sm.mma.wa[st][kw][a_rowoff * kSliceK +
                                                         swz64(a_rowoff, k_sub + a_coloff)]));
                common::ldmatrix_x4(
                    bf[buf][0], bf[buf][1], bf[buf][2], bf[buf][3],
                    common::smem_addr(&sm.mma.wb[st][kw][a_rowoff * kSliceK +
                                                         swz64(a_rowoff, k_sub + a_coloff)]));
                common::ldmatrix_x2(
                    xf[buf][0], xf[buf][1],
                    common::smem_addr(
                        &sm.mma.x[st][kw][x_rin * kSliceK + swz64(x_rin, k_sub + x_coloff)]));
            };

            load_frag(0, 0);
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int cur = ki & 1;
                if (ki + 1 < 4) { load_frag(cur ^ 1, ki + 1); }
                common::mma_bf16(acc_a[0], acc_a[1], acc_a[2], acc_a[3], af[cur][0], af[cur][1],
                                 af[cur][2], af[cur][3], xf[cur][0], xf[cur][1]);
                common::mma_bf16(acc_b[0], acc_b[1], acc_b[2], acc_b[3], bf[cur][0], bf[cur][1],
                                 bf[cur][2], bf[cur][3], xf[cur][0], xf[cur][1]);
            }

            grp_sync();
            st = (st == 2) ? 0 : (st + 1);
            wr = (wr == 2) ? 0 : (wr + 1);
        }
        common::cp_wait<0>();
    };

    if (full_tile) {
        run_loop(stage_load_full);
    } else {
        run_loop(stage_load_pred);
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int hl = (lane >> 2) + (i >> 1) * 8;
        const int tl = tw * 8 + (lane & 3) * 2 + (i & 1);
        sm.red.a[kw][tl][hl] = acc_a[i];
        sm.red.b[kw][tl][hl] = acc_b[i];
    }
    __syncthreads();

    constexpr int kOutElems = BlockT * kBlockH;
#pragma unroll
    for (int e = tid; e < kOutElems; e += kThreads) {
        const int tl = e >> 4;
        const int hl = e & 15;
        const int h  = h0 + hl;
        const int t  = t0 + tl;
        if (h < heads && t < tokens) {
            float sa = sm.red.a[0][tl][hl];
            float sb = sm.red.b[0][tl][hl];
#pragma unroll
            for (int k = 1; k < KWarps; ++k) {
                sa += sm.red.a[k][tl][hl];
                sb += sm.red.b[k][tl][hl];
            }
            const std::int64_t out_idx = static_cast<std::int64_t>(t) * heads + h;
            g_out[out_idx]             = -expf(a_log[h]) * common::softplus(sa + dt_bias[h]);
            beta_out[out_idx]          = common::sigmoid(sb);
        }
    }
}

// ============================================================================
// 3B. Zero-Workspace PDL Split-K cp.async Double-Buffered BF16 MMA (small/medium M)
//     Used when tokens <= 64 where split_k boosts SM occupancy across 170 SMs.
// ============================================================================
template <int BlockT, int Warps, bool IsSplitK, bool PdlWaitBeforeRead, bool PdlWaitBeforeStore>
__global__ __launch_bounds__(Warps * 32, 2) void gdn_control_proj_splitk_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, std::int32_t split_k) {
    if constexpr (PdlWaitBeforeRead) { pdl::wait_for_dependencies(); }

    constexpr int kBlockH  = 16;
    constexpr int kBlockK  = 64;
    constexpr int kStages  = 2;
    constexpr int kThreads = Warps * 32;
    constexpr int kWarpT   = BlockT / Warps;
    constexpr int kNFrags  = kWarpT / 8;
    static_assert(BlockT % (Warps * 8) == 0);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h0   = static_cast<int>(blockIdx.x) * kBlockH;
    const int t0   = static_cast<int>(blockIdx.y) * BlockT;
    const int sp   = static_cast<int>(blockIdx.z);

    const int total_kt = hidden_dim / kBlockK;
    const int kt_begin = (sp * total_kt) / split_k;
    const int kt_end   = ((sp + 1) * total_kt) / split_k;
    const int kt_count = kt_end - kt_begin;
    if (kt_count <= 0) { return; }

    union SharedBuf {
        struct {
            __nv_bfloat16 x[kStages][BlockT * kBlockK];
            __nv_bfloat16 wa[kStages][kBlockH * kBlockK];
            __nv_bfloat16 wb[kStages][kBlockH * kBlockK];
        } mma;
        struct {
            float a[BlockT][kBlockH + 1];
            float b[BlockT][kBlockH + 1];
        } out;
    };
    __shared__ __align__(16) SharedBuf sm;

    auto stage_load = [&](int st, int kt) {
        const int k0 = kt * kBlockK;
        constexpr int kXVecs = BlockT * (kBlockK / 8);
#pragma unroll
        for (int vec = tid; vec < kXVecs; vec += kThreads) {
            const int tr       = vec >> 3;
            const int kk       = (vec & 7) << 3;
            const int tok      = t0 + tr;
            const bool valid   = tok < tokens;
            const int safe_tok = valid ? tok : 0;
            __nv_bfloat16* dst = &sm.mma.x[st][tr * kBlockK + swz64(tr, kk)];
            common::cp_async_zfill<16, Cache::cg>(
                dst, x + static_cast<std::int64_t>(safe_tok) * hidden_dim + k0 + kk,
                valid ? 16 : 0);
        }
        constexpr int kWVecs = kBlockH * (kBlockK / 8);
#pragma unroll
        for (int vec = tid; vec < 2 * kWVecs; vec += kThreads) {
            const bool is_b    = vec >= kWVecs;
            const int v        = is_b ? (vec - kWVecs) : vec;
            const int hr       = v >> 3;
            const int kk       = (v & 7) << 3;
            const int h        = h0 + hr;
            const bool valid   = h < heads;
            const int safe_h   = valid ? h : 0;
            __nv_bfloat16* dst = (is_b ? sm.mma.wb[st] : sm.mma.wa[st]) + hr * kBlockK + swz64(hr, kk);
            const auto* wsrc   = (is_b ? b_weight : a_weight) +
                                 static_cast<std::int64_t>(safe_h) * hidden_dim + k0 + kk;
            common::cp_async_zfill<16, Cache::cg>(dst, wsrc, valid ? 16 : 0);
        }
    };

    stage_load(0, kt_begin);
    common::cp_commit();
    if (kt_count > 1) { stage_load(1, kt_begin + 1); }
    common::cp_commit();

    const int a_mat    = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int x_rin    = lane & 7;
    const int x_coloff = ((lane >> 3) & 1) << 3;

    float acc_a[kNFrags][4]{};
    float acc_b[kNFrags][4]{};

#pragma unroll 1
    for (int it = 0; it < kt_count; ++it) {
        const int st = it & 1;
        common::cp_wait<1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int k_sub = ki * 16;
            unsigned af[4], bf[4];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(
                    &sm.mma.wa[st][a_rowoff * kBlockK + swz64(a_rowoff, k_sub + a_coloff)]));
            common::ldmatrix_x4(
                bf[0], bf[1], bf[2], bf[3],
                common::smem_addr(
                    &sm.mma.wb[st][a_rowoff * kBlockK + swz64(a_rowoff, k_sub + a_coloff)]));
            if constexpr (kNFrags == 2) {
                const int xrow4 = warp * kWarpT + (lane & 7) + ((lane >> 4) << 3);
                const int xcol4 = k_sub + (((lane >> 3) & 1) << 3);
                unsigned xf[4];
                common::ldmatrix_x4(
                    xf[0], xf[1], xf[2], xf[3],
                    common::smem_addr(&sm.mma.x[st][xrow4 * kBlockK + swz64(xrow4, xcol4)]));
                common::mma_bf16(acc_a[0][0], acc_a[0][1], acc_a[0][2], acc_a[0][3], af[0],
                                 af[1], af[2], af[3], xf[0], xf[1]);
                common::mma_bf16(acc_b[0][0], acc_b[0][1], acc_b[0][2], acc_b[0][3], bf[0],
                                 bf[1], bf[2], bf[3], xf[0], xf[1]);
                common::mma_bf16(acc_a[1][0], acc_a[1][1], acc_a[1][2], acc_a[1][3], af[0],
                                 af[1], af[2], af[3], xf[2], xf[3]);
                common::mma_bf16(acc_b[1][0], acc_b[1][1], acc_b[1][2], acc_b[1][3], bf[0],
                                 bf[1], bf[2], bf[3], xf[2], xf[3]);
            } else {
#pragma unroll
                for (int ni = 0; ni < kNFrags; ++ni) {
                    const int xrow = warp * kWarpT + ni * 8 + x_rin;
                    unsigned xf[2];
                    common::ldmatrix_x2(
                        xf[0], xf[1],
                        common::smem_addr(
                            &sm.mma.x[st][xrow * kBlockK + swz64(xrow, k_sub + x_coloff)]));
                    common::mma_bf16(acc_a[ni][0], acc_a[ni][1], acc_a[ni][2], acc_a[ni][3], af[0],
                                     af[1], af[2], af[3], xf[0], xf[1]);
                    common::mma_bf16(acc_b[ni][0], acc_b[ni][1], acc_b[ni][2], acc_b[ni][3], bf[0],
                                     bf[1], bf[2], bf[3], xf[0], xf[1]);
                }
            }
        }

        __syncthreads();
        if (it + 2 < kt_count) { stage_load(st, kt_begin + it + 2); }
        common::cp_commit();
    }
    common::cp_wait<0>();

    __syncthreads();
#pragma unroll
    for (int ni = 0; ni < kNFrags; ++ni) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int hl = (lane >> 2) + (i >> 1) * 8;
            const int tl = warp * kWarpT + ni * 8 + (lane & 3) * 2 + (i & 1);
            sm.out.a[tl][hl] = acc_a[ni][i];
            sm.out.b[tl][hl] = acc_b[ni][i];
        }
    }
    __syncthreads();

    if constexpr (PdlWaitBeforeStore) { pdl::wait_for_dependencies(); }

    // 100% coalesced along contiguous head dimension (16 adjacent threads = 1 L2 sector!)
    constexpr int kOutElems = BlockT * kBlockH;
#pragma unroll
    for (int e = tid; e < kOutElems; e += kThreads) {
        const int tl = e >> 4;
        const int hl = e & 15;
        const int h  = h0 + hl;
        const int t  = t0 + tl;
        if (h < heads && t < tokens) {
            const std::int64_t idx = static_cast<std::int64_t>(t) * heads + h;
            if constexpr (IsSplitK) {
                atomicAdd(&g_out[idx], sm.out.a[tl][hl]);
                atomicAdd(&beta_out[idx], sm.out.b[tl][hl]);
            } else {
                g_out[idx]    = -expf(a_log[h]) * common::softplus(sm.out.a[tl][hl] + dt_bias[h]);
                beta_out[idx] = common::sigmoid(sm.out.b[tl][hl]);
            }
        }
    }
    if constexpr (IsSplitK) { pdl::trigger_dependents(); }
}

// ============================================================================
// 4. Generic Fallback BF16 WMMA Kernel (for odd hidden_dim % 64 != 0)
// ============================================================================
template <bool PdlWait = false>
__global__ __launch_bounds__(128, 4) void gdn_control_proj_wmma_generic_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
    constexpr int kBM     = 32;
    constexpr int kBN     = 16;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int h0          = static_cast<int>(blockIdx.x) * kBN;
    const int t0          = static_cast<int>(blockIdx.y) * kBM;

    __shared__ __align__(16) __nv_bfloat16 sm_wa[kBN * kStride];
    __shared__ __align__(16) __nv_bfloat16 sm_wb[kBN * kStride];
    __shared__ __align__(16) __nv_bfloat16 sm_x[kBM * kStride];

    float acc_a[4]{};
    float acc_b[4]{};

    for (int k0 = 0; k0 < hidden_dim; k0 += kBK) {
        for (int i = tid; i < kBN * kBK; i += 128) {
            const int r = i / kBK;
            const int c = i - r * kBK;
            const int h = h0 + r;
            const int k = k0 + c;
            sm_wa[r * kStride + c] =
                (h < heads && k < hidden_dim) ? a_weight[static_cast<std::int64_t>(h) * hidden_dim + k]
                                              : __float2bfloat16(0.0F);
            sm_wb[r * kStride + c] =
                (h < heads && k < hidden_dim) ? b_weight[static_cast<std::int64_t>(h) * hidden_dim + k]
                                              : __float2bfloat16(0.0F);
        }
        for (int i = tid; i < kBM * kBK; i += 128) {
            const int r = i / kBK;
            const int c = i - r * kBK;
            const int t = t0 + r;
            const int k = k0 + c;
            sm_x[r * kStride + c] =
                (t < tokens && k < hidden_dim) ? x[static_cast<std::int64_t>(t) * hidden_dim + k]
                                               : __float2bfloat16(0.0F);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            unsigned wa_f[4], wb_f[4], x_f[2];
            const int ar = (lane & 7) + (((lane >> 3) & 1) * 8);
            const int ac = kk + (lane >> 4) * 8;
            common::ldmatrix_x4(wa_f[0], wa_f[1], wa_f[2], wa_f[3],
                                common::smem_addr(sm_wa + ar * kStride + ac));
            common::ldmatrix_x4(wb_f[0], wb_f[1], wb_f[2], wb_f[3],
                                common::smem_addr(sm_wb + ar * kStride + ac));
            const int br = warp * 8 + (lane & 7);
            const int bc = kk + ((lane >> 3) & 1) * 8;
            common::ldmatrix_x2(x_f[0], x_f[1], common::smem_addr(sm_x + br * kStride + bc));
            common::mma_bf16(acc_a[0], acc_a[1], acc_a[2], acc_a[3], wa_f[0], wa_f[1], wa_f[2],
                             wa_f[3], x_f[0], x_f[1]);
            common::mma_bf16(acc_b[0], acc_b[1], acc_b[2], acc_b[3], wb_f[0], wb_f[1], wb_f[2],
                             wb_f[3], x_f[0], x_f[1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = h0 + (lane >> 2) + (i >> 1) * 8;
        const int t = t0 + warp * 8 + (lane & 3) * 2 + (i & 1);
        if (h < heads && t < tokens) {
            const std::int64_t idx = static_cast<std::int64_t>(t) * heads + h;
            g_out[idx]             = -expf(a_log[h]) * common::softplus(acc_a[i] + dt_bias[h]);
            beta_out[idx]          = common::sigmoid(acc_b[i]);
        }
    }
}

} // namespace

void launch_gdn_control(const void* a, const void* b, const float* a_log, const float* dt_bias,
                        float* g_out, float* beta_out, std::int32_t heads, std::int32_t tokens,
                        cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(heads) * tokens;
    if (total <= 0) { return; }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>(common::div_up<std::int64_t>(total, 256)));
    gdn_control_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), a_log, dt_bias,
        g_out, beta_out, heads, total);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_control_proj(const void* x, const void* norm_weight, const void* a_weight,
                             const void* b_weight, const float* a_log, const float* dt_bias,
                             void* normalized_out, float* g_out, float* beta_out,
                             const common::ValidatedGdnControlProj& v_in, const TargetPolicy& policy,
                             cudaStream_t stream, const void* residual, void* residual_out,
                             bool pdl_dependent) {
    auto v           = v_in;
    const auto* x_p  = static_cast<const __nv_bfloat16*>(x);
    const auto* nw_p = static_cast<const __nv_bfloat16*>(norm_weight);
    const auto* aw_p = static_cast<const __nv_bfloat16*>(a_weight);
    const auto* bw_p = static_cast<const __nv_bfloat16*>(b_weight);
    auto* no_p       = static_cast<__nv_bfloat16*>(normalized_out);
    const auto* res_p = static_cast<const __nv_bfloat16*>(residual);
    auto* res_out_p   = static_cast<__nv_bfloat16*>(residual_out);

    auto launch_norm = [&]<bool ZeroCtrl>(bool use_pdl) {
        const dim3 ngrid(static_cast<unsigned>(v.tokens));
        auto go = [&]<bool UnitOff>() {
            if (use_pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    {ngrid, dim3(256), 0, stream},
                    gdn_rmsnorm_large_m_kernel<UnitOff, ZeroCtrl, true>, x_p, nw_p, no_p, g_out,
                    beta_out, v.value_heads, v.hidden_dim, v.tokens, v.epsilon, res_p, res_out_p));
            } else {
                gdn_rmsnorm_large_m_kernel<UnitOff, ZeroCtrl, false><<<ngrid, 256, 0, stream>>>(
                    x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                    v.epsilon, res_p, res_out_p);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (v.unit_offset) go.template operator()<true>();
        else go.template operator()<false>();
    };

    const bool simt_res_ok =
        (res_p == nullptr) || (res_out_p == nullptr) || (res_out_p != x_p && res_out_p != res_p);

    // 1A. Single-launch Fused SIMT Norm + Control for small/medium M (M <= 32)
    if (v.with_norm && v.tokens <= 32 && simt_res_ok) {
        const auto run_simt = [&]<bool UnitOffset>() {
            const auto go = [&]<int Tile, int Threads>() {
                const dim3 grid(static_cast<unsigned>(v.value_heads),
                                static_cast<unsigned>(common::div_up(v.tokens, Tile)));
                if (pdl_dependent) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, dim3(Threads), 0, stream},
                        gdn_norm_control_simt_kernel<UnitOffset, Tile, Threads, true>, x_p, nw_p,
                        aw_p, bw_p, a_log, dt_bias, no_p, g_out, beta_out, v.value_heads,
                        v.hidden_dim, v.tokens, v.epsilon, res_p, res_out_p));
                } else {
                    gdn_norm_control_simt_kernel<UnitOffset, Tile, Threads, false>
                        <<<grid, Threads, 0, stream>>>(x_p, nw_p, aw_p, bw_p, a_log, dt_bias, no_p,
                                                       g_out, beta_out, v.value_heads, v.hidden_dim,
                                                       v.tokens, v.epsilon, res_p, res_out_p);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            const bool wide_k = (v.hidden_dim >= 4096);
            if (v.tokens <= 2) {
                if (wide_k) go.template operator()<1, 512>();
                else go.template operator()<1, 256>();
            } else if (v.tokens <= 14) {
                if (wide_k) go.template operator()<2, 512>();
                else go.template operator()<2, 256>();
            } else if (v.tokens <= 28) {
                go.template operator()<2, 256>();
            } else {
                go.template operator()<4, 256>();
            }
        };
        if (v.unit_offset) run_simt.template operator()<true>();
        else run_simt.template operator()<false>();
        return;
    }

    // For M <= 8 (or odd-K M <= 32) with in-place residual_out (aliasing x/residual),
    // run 1-CTA/token norm first so 1B Split-AB GEMV consumes `no_p` with zero alias races.
    bool gemv_pdl = pdl_dependent;
    if (v.with_norm && !simt_res_ok &&
        (v.tokens <= 8 || (v.tokens <= 32 && (v.hidden_dim & 63) != 0))) {
        launch_norm.template operator()<false>(pdl_dependent);
        x_p         = no_p;
        v.with_norm = false;
        res_p       = nullptr;
        res_out_p   = nullptr;
        gemv_pdl    = true;
    }

    // 1B. Single-launch Split-AB Tiled GEMV for !with_norm && small M (M <= 8, or odd-K M <= 32)
    if (!v.with_norm && (v.tokens <= 8 || (v.tokens <= 32 && (v.hidden_dim & 63) != 0))) {
        auto go_gemv = [&]<int ColTile>(const dim3& grid) {
            if (gemv_pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(256), 0, stream},
                    gdn_control_proj_gemv_kernel<ColTile, 256, true>, x_p, aw_p, bw_p, a_log,
                    dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens));
            } else {
                gdn_control_proj_gemv_kernel<ColTile, 256, false><<<grid, 256, 0, stream>>>(
                    x_p, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                    v.tokens);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (v.tokens == 1) {
            go_gemv.template operator()<1>(dim3(static_cast<unsigned>(2 * v.value_heads), 1));
        } else {
            go_gemv.template operator()<4>(
                dim3(static_cast<unsigned>(2 * v.value_heads),
                     static_cast<unsigned>(common::div_up(v.tokens, 4))));
        }
        return;
    }

    // 2A. Large-M Single-Launch Paired-AB Intra-CTA Warp-Split-K MMA (M >= 128):
    if (v.tokens >= 128 && v.hidden_dim <= 2560 &&
        ((v.hidden_dim & 255) == 0 || (v.hidden_dim & 127) == 0)) {
        const __nv_bfloat16* proj_in = x_p;
        if (v.with_norm) {
            launch_norm.template operator()<false>(pdl_dependent);
            proj_in = no_p;
        }
        const bool pwsk_pdl = v.with_norm || pdl_dependent;
        const int h_tiles   = common::div_up(v.value_heads, 16);
        const auto run_pwsk = [&]<int BT, int KW>() {
            constexpr std::size_t kDynSmem = sizeof(PairedWskSmem<BT, KW>);
            const dim3 grid(static_cast<unsigned>(h_tiles),
                            static_cast<unsigned>(common::div_up(v.tokens, BT)));
            if (pwsk_pdl) {
                static const bool init_pdl = []() {
                    CUDA_CHECK(cudaFuncSetAttribute(
                        gdn_control_proj_paired_wsk_mma_kernel<BT, KW, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(kDynSmem)));
                    return true;
                }();
                (void)init_pdl;
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(256), kDynSmem, stream},
                    gdn_control_proj_paired_wsk_mma_kernel<BT, KW, true>, proj_in, aw_p, bw_p,
                    a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens));
            } else {
                static const bool init_no_pdl = []() {
                    CUDA_CHECK(cudaFuncSetAttribute(
                        gdn_control_proj_paired_wsk_mma_kernel<BT, KW, false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(kDynSmem)));
                    return true;
                }();
                (void)init_no_pdl;
                gdn_control_proj_paired_wsk_mma_kernel<BT, KW, false>
                    <<<grid, 256, kDynSmem, stream>>>(proj_in, aw_p, bw_p, a_log, dt_bias, g_out,
                                                      beta_out, v.value_heads, v.hidden_dim,
                                                      v.tokens);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const bool k_mult256 = ((v.hidden_dim & 255) == 0);
        if (policy.hw.sm_count > 64 && v.tokens <= 512 && k_mult256) {
            run_pwsk.template operator()<16, 4>();
        } else {
            run_pwsk.template operator()<32, 2>();
        }
        return;
    }

    // 2B. Fast Zero-Workspace PDL Split-K cp.async Double-Buffered BF16 MMA (hidden_dim % 64 == 0)
    if ((v.hidden_dim & 63) == 0) {
        const int block_t =
            (v.tokens <= 16) ? 16 : (v.tokens <= 64 ? 32 : (v.tokens >= 256 ? 128 : 64));
        const int h_tiles   = common::div_up(v.value_heads, 16);
        const int t_tiles   = common::div_up(v.tokens, block_t);
        const int base_ctas = std::max(1, h_tiles * t_tiles);
        const int k_tiles   = v.hidden_dim / 64;
        const int max_split = std::max(1, std::min(32, k_tiles / 2));
        const int want_ctas = (policy.hw.sm_count <= 64 && v.tokens < 256)
                                  ? policy.hw.sm_count
                                  : policy.hw.sm_count * 2;
        const int split_k   = std::clamp(common::div_up(want_ctas, base_ctas), 1, max_split);
        const bool is_split = (split_k > 1);
        const std::int64_t total_out =
            static_cast<std::int64_t>(v.tokens) * static_cast<std::int64_t>(v.value_heads);

        const __nv_bfloat16* proj_in = x_p;
        if (v.with_norm) {
            if (is_split) launch_norm.template operator()<true>(pdl_dependent);
            else launch_norm.template operator()<false>(pdl_dependent);
            proj_in = no_p;
        } else if (is_split) {
            const unsigned zgrid =
                static_cast<unsigned>(common::div_up<std::int64_t>(total_out, 256LL * 4LL));
            if (pdl_dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(zgrid), dim3(256), 0, stream}, gdn_zero_ctrl_kernel<true>, g_out,
                    beta_out, total_out));
            } else {
                gdn_zero_ctrl_kernel<false><<<zgrid, 256, 0, stream>>>(g_out, beta_out, total_out);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        const dim3 grid(static_cast<unsigned>(h_tiles), static_cast<unsigned>(t_tiles),
                        static_cast<unsigned>(split_k));
        const auto run_mma = [&]<int BT, int W, bool Split>() {
            constexpr int kThr = W * 32;
            if (v.with_norm || (!Split && pdl_dependent)) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(kThr), 0, stream},
                    gdn_control_proj_splitk_mma_kernel<BT, W, Split, true, false>, proj_in, aw_p,
                    bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                    split_k));
            } else if constexpr (Split) {
                if (pdl_dependent) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, dim3(kThr), 0, stream},
                        gdn_control_proj_splitk_mma_kernel<BT, W, true, true, false>, proj_in, aw_p,
                        bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                        v.tokens, split_k));
                } else {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, dim3(kThr), 0, stream},
                        gdn_control_proj_splitk_mma_kernel<BT, W, true, false, true>, proj_in, aw_p,
                        bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
                        v.tokens, split_k));
                }
            } else {
                gdn_control_proj_splitk_mma_kernel<BT, W, false, false, false>
                    <<<grid, kThr, 0, stream>>>(proj_in, aw_p, bw_p, a_log, dt_bias, g_out,
                                                beta_out, v.value_heads, v.hidden_dim, v.tokens,
                                                split_k);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto d_split = [&]<int BT, int W>() {
            if (is_split) run_mma.template operator()<BT, W, true>();
            else run_mma.template operator()<BT, W, false>();
        };
        if (block_t == 16) d_split.template operator()<16, 2>();
        else if (block_t == 32) d_split.template operator()<32, 4>();
        else if (block_t == 64) d_split.template operator()<64, 8>();
        else d_split.template operator()<128, 8>();

        if (is_split) {
            if ((v.value_heads & 3) == 0) {
                const std::int64_t total4 = total_out >> 2;
                const unsigned egrid =
                    static_cast<unsigned>(common::div_up<std::int64_t>(total4, 256));
                const auto h4_div =
                    common::FastDivisorU31::make(static_cast<std::uint32_t>(v.value_heads >> 2));
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(egrid), dim3(256), 0, stream}, gdn_control_inplace_epilogue_kernel<true>,
                    a_log, dt_bias, g_out, beta_out, v.value_heads, h4_div, total4));
            } else {
                const unsigned egrid =
                    static_cast<unsigned>(common::div_up<std::int64_t>(total_out, 256));
                const auto heads_div =
                    common::FastDivisorU31::make(static_cast<std::uint32_t>(v.value_heads));
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(egrid), dim3(256), 0, stream}, gdn_control_inplace_epilogue_kernel<false>,
                    a_log, dt_bias, g_out, beta_out, v.value_heads, heads_div, total_out));
            }
        }
        return;
    }

    // 3. Generic fallback for odd hidden_dim % 64 != 0
    const __nv_bfloat16* proj_in = x_p;
    if (v.with_norm) {
        launch_norm.template operator()<false>(pdl_dependent);
        proj_in = no_p;
    }
    const dim3 grid(common::div_up(v.value_heads, 16), common::div_up(v.tokens, 32));
    if (v.with_norm || pdl_dependent) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(128), 0, stream}, gdn_control_proj_wmma_generic_kernel<true>, proj_in, aw_p,
            bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens));
    } else {
        gdn_control_proj_wmma_generic_kernel<false><<<grid, 128, 0, stream>>>(
            proj_in, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
            v.tokens);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::linear_attn
