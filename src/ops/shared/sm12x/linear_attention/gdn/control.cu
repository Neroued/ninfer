#include "ops/shared/sm12x/linear_attention/gdn/launch.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/numeric/math.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/linear_attention/core/state_io.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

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
// 1. Small-M (M <= 8) Split-AB Fused Control Projection (+ Optional RMSNorm)
//    Launches 2*Hv CTAs (blockIdx.x < Hv -> a/g_out; blockIdx.x >= Hv -> b/beta_out),
//    doubling SM occupancy on small batches while disjointly publishing normalized_out!
// ============================================================================
template <bool WithNorm, bool UnitOffset, int ColTile>
__global__ __launch_bounds__(128, 4) void gdn_control_proj_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ a_weight, const __nv_bfloat16* __restrict__ b_weight,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ normalized_out, float* __restrict__ g_out,
    float* __restrict__ beta_out, std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens,
    float epsilon) {
    constexpr int kThreads = 128;
    constexpr int kWarps   = kThreads / 32;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int cta_id       = static_cast<int>(blockIdx.x);
    const int total_ctas   = 2 * heads;
    if (cta_id >= total_ctas) { return; }
    const bool is_b = (cta_id >= heads);
    const int head  = is_b ? (cta_id - heads) : cta_id;
    const int t0    = static_cast<int>(blockIdx.y) * ColTile;
    const int ncols = min(ColTile, tokens - t0);
    if (ncols <= 0) { return; }

    const auto* wrow = (is_b ? b_weight : a_weight) + static_cast<std::int64_t>(head) * hidden_dim;
    float acc[ColTile]{};
    float ss[ColTile]{};

    const bool vec8 = ((hidden_dim & 7) == 0);
    if (vec8) {
        const int num_vecs = hidden_dim >> 3;
        for (int v = tid; v < num_vecs; v += kThreads) {
            const int k = v << 3;
            float wv[8], nw[8];
            load_bf16_8(wv, wrow + k);
            if constexpr (WithNorm) { load_bf16_8(nw, norm_weight + k); }
#pragma unroll
            for (int c = 0; c < ColTile; ++c) {
                if (c < ncols) {
                    float xv[8];
                    load_bf16_8(xv, x + static_cast<std::int64_t>(t0 + c) * hidden_dim + k);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float val = xv[i];
                        if constexpr (WithNorm) {
                            ss[c] = fmaf(val, val, ss[c]);
                            val   = val * (UnitOffset ? (1.0F + nw[i]) : nw[i]);
                        }
                        acc[c] = fmaf(wv[i], val, acc[c]);
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < hidden_dim; k += kThreads) {
            const float wv = __bfloat162float(wrow[k]);
            const float nw = WithNorm ? __bfloat162float(norm_weight[k]) : 1.0F;
#pragma unroll
            for (int c = 0; c < ColTile; ++c) {
                if (c < ncols) {
                    float val =
                        __bfloat162float(x[static_cast<std::int64_t>(t0 + c) * hidden_dim + k]);
                    if constexpr (WithNorm) {
                        ss[c] = fmaf(val, val, ss[c]);
                        val   = val * (UnitOffset ? (1.0F + nw) : nw);
                    }
                    acc[c] = fmaf(wv, val, acc[c]);
                }
            }
        }
    }

    __shared__ float sm_acc[ColTile][kWarps];
    __shared__ float sm_s[ColTile][kWarps];
    __shared__ float sm_inv[ColTile];

#pragma unroll
    for (int c = 0; c < ColTile; ++c) {
        acc[c] = common::warp_sum<32>(acc[c]);
        if constexpr (WithNorm) { ss[c] = common::warp_sum<32>(ss[c]); }
        if (lane == 0) {
            sm_acc[c][warp] = acc[c];
            if constexpr (WithNorm) { sm_s[c][warp] = ss[c]; }
        }
    }
    __syncthreads();

    if (tid < ncols) {
        float sum_v = 0.0F, sum_s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sum_v += sm_acc[tid][w];
            if constexpr (WithNorm) { sum_s += sm_s[tid][w]; }
        }
        float inv = 1.0F;
        if constexpr (WithNorm) {
            inv         = rsqrtf(sum_s / static_cast<float>(hidden_dim) + epsilon);
            sm_inv[tid] = inv;
        }
        const std::int64_t out_idx = static_cast<std::int64_t>(t0 + tid) * heads + head;
        if (is_b) {
            beta_out[out_idx] = common::sigmoid(sum_v * inv);
        } else {
            g_out[out_idx] = -expf(a_log[head]) * common::softplus(sum_v * inv + dt_bias[head]);
        }
    }

    if constexpr (WithNorm) {
        __syncthreads();
        if (vec8) {
            const int num_vecs    = hidden_dim >> 3;
            const int vecs_per_b  = (num_vecs + total_ctas - 1) / total_ctas;
            const int v_begin     = cta_id * vecs_per_b;
            const int v_end       = min(num_vecs, v_begin + vecs_per_b);
            for (int v = v_begin + tid; v < v_end; v += kThreads) {
                const int k = v << 3;
                float nw[8];
                load_bf16_8(nw, norm_weight + k);
#pragma unroll
                for (int c = 0; c < ColTile; ++c) {
                    if (c < ncols) {
                        const float inv = sm_inv[c];
                        float xv[8];
                        const std::int64_t off =
                            static_cast<std::int64_t>(t0 + c) * hidden_dim + k;
                        load_bf16_8(xv, x + off);
                        const uint4 packed{
                            common::pack_bf16x2(xv[0] * inv * (UnitOffset ? (1.0F + nw[0]) : nw[0]),
                                                xv[1] * inv * (UnitOffset ? (1.0F + nw[1]) : nw[1])),
                            common::pack_bf16x2(xv[2] * inv * (UnitOffset ? (1.0F + nw[2]) : nw[2]),
                                                xv[3] * inv * (UnitOffset ? (1.0F + nw[3]) : nw[3])),
                            common::pack_bf16x2(xv[4] * inv * (UnitOffset ? (1.0F + nw[4]) : nw[4]),
                                                xv[5] * inv * (UnitOffset ? (1.0F + nw[5]) : nw[5])),
                            common::pack_bf16x2(xv[6] * inv * (UnitOffset ? (1.0F + nw[6]) : nw[6]),
                                                xv[7] * inv * (UnitOffset ? (1.0F + nw[7]) : nw[7])),
                        };
                        common::store_vec(normalized_out + off, packed);
                    }
                }
            }
        } else {
            const int per_cta = (hidden_dim + total_ctas - 1) / total_ctas;
            const int k_begin = cta_id * per_cta;
            const int k_end   = min(hidden_dim, k_begin + per_cta);
            for (int k = k_begin + tid; k < k_end; k += kThreads) {
                const float nw = __bfloat162float(norm_weight[k]);
                const float sc = UnitOffset ? (1.0F + nw) : nw;
#pragma unroll
                for (int c = 0; c < ColTile; ++c) {
                    if (c < ncols) {
                        const std::int64_t off =
                            static_cast<std::int64_t>(t0 + c) * hidden_dim + k;
                        const float xv      = __bfloat162float(x[off]);
                        normalized_out[off] = __float2bfloat16_rn(xv * sm_inv[c] * sc);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Standalone RMSNorm (optionally zeroes g_out/beta_out for FREE + PDL trigger!)
// ============================================================================
template <bool UnitOffset, bool ZeroCtrl>
__global__ __launch_bounds__(256, 2) void gdn_rmsnorm_large_m_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, float epsilon) {
    constexpr int kThreads = 256;
    const int tid          = static_cast<int>(threadIdx.x);
    const int tok          = static_cast<int>(blockIdx.x);
    if (tok >= tokens) { return; }

    if constexpr (ZeroCtrl) {
        const std::int64_t row_off = static_cast<std::int64_t>(tok) * heads;
        for (int h = tid; h < heads; h += kThreads) {
            g_out[row_off + h]    = 0.0F;
            beta_out[row_off + h] = 0.0F;
        }
    }

    const auto* x_row = x + static_cast<std::int64_t>(tok) * hidden_dim;
    auto* o_row       = out + static_cast<std::int64_t>(tok) * hidden_dim;
    __shared__ float sm_red[kThreads / 32];
    __shared__ float sm_inv;

    float sum       = 0.0F;
    const bool vec8 = ((hidden_dim & 7) == 0);
    if (vec8) {
        for (int v = tid; v < (hidden_dim >> 3); v += kThreads) {
            float xv[8];
            load_bf16_8(xv, x_row + (v << 3));
#pragma unroll
            for (int i = 0; i < 8; ++i) { sum = fmaf(xv[i], xv[i], sum); }
        }
    } else {
        for (int k = tid; k < hidden_dim; k += kThreads) {
            const float xv = __bfloat162float(x_row[k]);
            sum            = fmaf(xv, xv, sum);
        }
    }
    sum = common::block_reduce_sum<kThreads>(sum, sm_red);
    if (tid == 0) { sm_inv = rsqrtf(sum / static_cast<float>(hidden_dim) + epsilon); }
    __syncthreads();
    const float inv = sm_inv;
    if (vec8) {
        for (int v = tid; v < (hidden_dim >> 3); v += kThreads) {
            const int k = v << 3;
            float xv[8], nw[8];
            load_bf16_8(xv, x_row + k);
            load_bf16_8(nw, norm_weight + k);
            const uint4 packed{
                common::pack_bf16x2(xv[0] * inv * (UnitOffset ? (1.0F + nw[0]) : nw[0]),
                                    xv[1] * inv * (UnitOffset ? (1.0F + nw[1]) : nw[1])),
                common::pack_bf16x2(xv[2] * inv * (UnitOffset ? (1.0F + nw[2]) : nw[2]),
                                    xv[3] * inv * (UnitOffset ? (1.0F + nw[3]) : nw[3])),
                common::pack_bf16x2(xv[4] * inv * (UnitOffset ? (1.0F + nw[4]) : nw[4]),
                                    xv[5] * inv * (UnitOffset ? (1.0F + nw[5]) : nw[5])),
                common::pack_bf16x2(xv[6] * inv * (UnitOffset ? (1.0F + nw[6]) : nw[6]),
                                    xv[7] * inv * (UnitOffset ? (1.0F + nw[7]) : nw[7])),
            };
            common::store_vec(o_row + k, packed);
        }
    } else {
        for (int k = tid; k < hidden_dim; k += kThreads) {
            const float xv = __bfloat162float(x_row[k]);
            const float nw = __bfloat162float(norm_weight[k]);
            o_row[k]       = __float2bfloat16_rn(xv * inv * (UnitOffset ? (1.0F + nw) : nw));
        }
    }
    pdl::trigger_dependents();
}

__global__ __launch_bounds__(256, 4) void gdn_zero_ctrl_kernel(float* __restrict__ g_out,
                                                               float* __restrict__ beta_out,
                                                               std::int64_t total) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx < total) {
        g_out[idx]    = 0.0F;
        beta_out[idx] = 0.0F;
    }
    pdl::trigger_dependents();
}

__global__ __launch_bounds__(256, 4) void gdn_control_inplace_epilogue_kernel(
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ g_out, float* __restrict__ beta_out, std::int32_t heads,
    std::int64_t total) {
    pdl::wait_for_dependencies();
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) { return; }
    const std::int32_t h = static_cast<std::int32_t>(idx % heads);
    const float av       = g_out[idx];
    const float bv       = beta_out[idx];
    g_out[idx]           = -expf(a_log[h]) * common::softplus(av + dt_bias[h]);
    beta_out[idx]        = common::sigmoid(bv);
}

// ============================================================================
// 3. Zero-Workspace Split-K cp.async Double-Buffered BF16 Tensor Core MMA
//    Supports ANY heads >= 1, ANY tokens >= 1, ANY hidden_dim % 64 == 0!
//    - Tile: kBlockH = 16 (MMA M=16), kBlockT in {16, 32, 64} (MMA N=8 * Warps), kBlockK = 64
//    - XOR-64 bank-conflict-free SMEM swizzle + 2-stage cp.async pipeline + ldmatrix.x4 / x2
//    - When SplitK > 1: accumulates into g_out/beta_out via atomicAdd + PDL epilogue (0 workspace!)
// ============================================================================
__device__ __forceinline__ int swz64(int row, int col) { return col ^ ((row & 7) << 3); }

template <int BlockT, bool IsSplitK, bool PdlWaitBeforeRead, bool PdlWaitBeforeStore>
__global__ __launch_bounds__((BlockT / 8) * 32, 2) void gdn_control_proj_splitk_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens, std::int32_t split_k) {
    if constexpr (PdlWaitBeforeRead) { pdl::wait_for_dependencies(); }

    constexpr int kBlockH  = 16;
    constexpr int kBlockK  = 64;
    constexpr int kStages  = 2;
    constexpr int kWarps   = BlockT / 8;
    constexpr int kThreads = kWarps * 32;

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

    __shared__ __align__(16) __nv_bfloat16 sm_x[kStages][BlockT * kBlockK];
    __shared__ __align__(16) __nv_bfloat16 sm_wa[kStages][kBlockH * kBlockK];
    __shared__ __align__(16) __nv_bfloat16 sm_wb[kStages][kBlockH * kBlockK];

    auto stage_load = [&](int st, int kt) {
        const int k0 = kt * kBlockK;
        constexpr int kXVecs = BlockT * (kBlockK / 8);
#pragma unroll
        for (int vec = tid; vec < kXVecs; vec += kThreads) {
            const int tr         = vec >> 3;
            const int kk         = (vec & 7) << 3;
            const int tok        = t0 + tr;
            const bool valid     = tok < tokens;
            const int safe_tok   = valid ? tok : 0;
            __nv_bfloat16* dst   = &sm_x[st][tr * kBlockK + swz64(tr, kk)];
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
            __nv_bfloat16* dst = (is_b ? sm_wb[st] : sm_wa[st]) + hr * kBlockK + swz64(hr, kk);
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
    const int x_rowoff = warp * 8 + (lane & 7);
    const int x_coloff = ((lane >> 3) & 1) << 3;

    float acc_a[4]{};
    float acc_b[4]{};

#pragma unroll 1
    for (int it = 0; it < kt_count; ++it) {
        const int st = it & 1;
        common::cp_wait<1>();
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int k_sub = ki * 16;
            unsigned xf[2], af[4], bf[4];
            common::ldmatrix_x2(
                xf[0], xf[1],
                common::smem_addr(&sm_x[st][x_rowoff * kBlockK + swz64(x_rowoff, k_sub + x_coloff)]));
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(&sm_wa[st][a_rowoff * kBlockK + swz64(a_rowoff, k_sub + a_coloff)]));
            common::ldmatrix_x4(
                bf[0], bf[1], bf[2], bf[3],
                common::smem_addr(&sm_wb[st][a_rowoff * kBlockK + swz64(a_rowoff, k_sub + a_coloff)]));
            common::mma_bf16(acc_a[0], acc_a[1], acc_a[2], acc_a[3], af[0], af[1], af[2], af[3],
                             xf[0], xf[1]);
            common::mma_bf16(acc_b[0], acc_b[1], acc_b[2], acc_b[3], bf[0], bf[1], bf[2], bf[3],
                             xf[0], xf[1]);
        }

        __syncthreads();
        if (it + 2 < kt_count) { stage_load(st, kt_begin + it + 2); }
        common::cp_commit();
    }
    common::cp_wait<0>();

    if constexpr (PdlWaitBeforeStore) { pdl::wait_for_dependencies(); }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = h0 + (lane >> 2) + (i >> 1) * 8;
        const int t = t0 + warp * 8 + (lane & 3) * 2 + (i & 1);
        if (h < heads && t < tokens) {
            const std::int64_t idx = static_cast<std::int64_t>(t) * heads + h;
            if constexpr (IsSplitK) {
                atomicAdd(&g_out[idx], acc_a[i]);
                atomicAdd(&beta_out[idx], acc_b[i]);
            } else {
                g_out[idx]    = -expf(a_log[h]) * common::softplus(acc_a[i] + dt_bias[h]);
                beta_out[idx] = common::sigmoid(acc_b[i]);
            }
        }
    }
    if constexpr (IsSplitK) { pdl::trigger_dependents(); }
}

// ============================================================================
// 4. Generic Fallback BF16 WMMA Kernel (for odd hidden_dim % 64 != 0)
// ============================================================================
__global__ __launch_bounds__(128, 4) void gdn_control_proj_wmma_generic_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    std::int32_t heads, std::int32_t hidden_dim, std::int32_t tokens) {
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
                             const common::ValidatedGdnControlProj& v, const TargetPolicy& policy,
                             cudaStream_t stream) {
    const auto* x_p  = static_cast<const __nv_bfloat16*>(x);
    const auto* nw_p = static_cast<const __nv_bfloat16*>(norm_weight);
    const auto* aw_p = static_cast<const __nv_bfloat16*>(a_weight);
    const auto* bw_p = static_cast<const __nv_bfloat16*>(b_weight);
    auto* no_p       = static_cast<__nv_bfloat16*>(normalized_out);

    // 1. Small-M (M <= 8) OR odd-K small-M (M <= 32): single-launch Split-AB fused kernel
    if (v.tokens == 1 || (v.tokens <= 32 && (v.hidden_dim & 63) != 0)) {
        const auto run_small = [&]<bool WithNorm, bool UnitOffset>() {
            const dim3 grid_1(static_cast<unsigned>(2 * v.value_heads), 1);
            if (v.tokens == 1) {
                gdn_control_proj_small_m_kernel<WithNorm, UnitOffset, 1>
                    <<<grid_1, 128, 0, stream>>>(x_p, nw_p, aw_p, bw_p, a_log, dt_bias, no_p, g_out,
                                                 beta_out, v.value_heads, v.hidden_dim, v.tokens,
                                                 v.epsilon);
            } else if (v.tokens <= 4) {
                gdn_control_proj_small_m_kernel<WithNorm, UnitOffset, 4>
                    <<<grid_1, 128, 0, stream>>>(x_p, nw_p, aw_p, bw_p, a_log, dt_bias, no_p, g_out,
                                                 beta_out, v.value_heads, v.hidden_dim, v.tokens,
                                                 v.epsilon);
            } else {
                const dim3 grid_8(static_cast<unsigned>(2 * v.value_heads),
                                  static_cast<unsigned>(common::div_up(v.tokens, 8)));
                gdn_control_proj_small_m_kernel<WithNorm, UnitOffset, 8>
                    <<<grid_8, 128, 0, stream>>>(x_p, nw_p, aw_p, bw_p, a_log, dt_bias, no_p, g_out,
                                                 beta_out, v.value_heads, v.hidden_dim, v.tokens,
                                                 v.epsilon);
            }
        };
        if (v.with_norm) {
            if (v.unit_offset) run_small.template operator()<true, true>();
            else run_small.template operator()<true, false>();
        } else {
            run_small.template operator()<false, false>();
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // 2. Fast Zero-Workspace Split-K cp.async Double-Buffered BF16 MMA (all hidden_dim % 64 == 0)
    if ((v.hidden_dim & 63) == 0) {
        const int block_t   = (v.tokens <= 16) ? 16 : (v.tokens <= 64 ? 32 : 64);
        const int h_tiles   = common::div_up(v.value_heads, 16);
        const int t_tiles   = common::div_up(v.tokens, block_t);
        const int base_ctas = h_tiles * t_tiles;
        const int k_tiles   = v.hidden_dim / 64;
        const int max_split = std::max(1, std::min(32, k_tiles / 2));
        const int want_ctas = policy.hw.sm_count * 2;
        const int split_k =
            std::clamp(common::div_up(want_ctas, std::max(1, base_ctas)), 1, max_split);
        const bool is_split = (split_k > 1);
        const std::int64_t total_out =
            static_cast<std::int64_t>(v.tokens) * static_cast<std::int64_t>(v.value_heads);

        const __nv_bfloat16* proj_in = x_p;
        if (v.with_norm) {
            if (v.unit_offset) {
                if (is_split) {
                    gdn_rmsnorm_large_m_kernel<true, true>
                        <<<dim3(static_cast<unsigned>(v.tokens)), 256, 0, stream>>>(
                            x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                            v.epsilon);
                } else {
                    gdn_rmsnorm_large_m_kernel<true, false>
                        <<<dim3(static_cast<unsigned>(v.tokens)), 256, 0, stream>>>(
                            x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                            v.epsilon);
                }
            } else {
                if (is_split) {
                    gdn_rmsnorm_large_m_kernel<false, true>
                        <<<dim3(static_cast<unsigned>(v.tokens)), 256, 0, stream>>>(
                            x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                            v.epsilon);
                } else {
                    gdn_rmsnorm_large_m_kernel<false, false>
                        <<<dim3(static_cast<unsigned>(v.tokens)), 256, 0, stream>>>(
                            x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                            v.epsilon);
                }
            }
            CUDA_CHECK(cudaGetLastError());
            proj_in = no_p;
        } else if (is_split) {
            const unsigned zgrid = static_cast<unsigned>(common::div_up<std::int64_t>(total_out, 256));
            gdn_zero_ctrl_kernel<<<zgrid, 256, 0, stream>>>(g_out, beta_out, total_out);
            CUDA_CHECK(cudaGetLastError());
        }

        const dim3 grid(static_cast<unsigned>(h_tiles), static_cast<unsigned>(t_tiles),
                        static_cast<unsigned>(split_k));
        const auto run_mma = [&]<int BT, bool Split>() {
            constexpr int kThr = (BT / 8) * 32;
            if (v.with_norm) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(kThr), 0, stream},
                    gdn_control_proj_splitk_mma_kernel<BT, Split, true, false>, proj_in, aw_p, bw_p,
                    a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                    split_k));
            } else if constexpr (Split) {
                // Overlaps entire Split-K MMA compute with gdn_zero_ctrl_kernel via late PDL wait!
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, dim3(kThr), 0, stream},
                    gdn_control_proj_splitk_mma_kernel<BT, true, false, true>, proj_in, aw_p, bw_p,
                    a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                    split_k));
            } else {
                gdn_control_proj_splitk_mma_kernel<BT, false, false, false>
                    <<<grid, kThr, 0, stream>>>(proj_in, aw_p, bw_p, a_log, dt_bias, g_out,
                                                beta_out, v.value_heads, v.hidden_dim, v.tokens,
                                                split_k);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto d_split = [&]<int BT>() {
            if (is_split) run_mma.template operator()<BT, true>();
            else run_mma.template operator()<BT, false>();
        };
        if (block_t == 16) d_split.template operator()<16>();
        else if (block_t == 32) d_split.template operator()<32>();
        else d_split.template operator()<64>();

        if (is_split) {
            const unsigned egrid = static_cast<unsigned>(common::div_up<std::int64_t>(total_out, 256));
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(egrid), dim3(256), 0, stream}, gdn_control_inplace_epilogue_kernel, a_log,
                dt_bias, g_out, beta_out, v.value_heads, total_out));
        }
        return;
    }

    // 3. Generic fallback for odd hidden_dim % 64 != 0
    const __nv_bfloat16* proj_in = x_p;
    if (v.with_norm) {
        if (v.unit_offset) {
            gdn_rmsnorm_large_m_kernel<true, false>
                <<<dim3(static_cast<unsigned>(v.tokens)), 256, 0, stream>>>(
                    x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                    v.epsilon);
        } else {
            gdn_rmsnorm_large_m_kernel<false, false>
                <<<dim3(static_cast<unsigned>(v.tokens)), 256, 0, stream>>>(
                    x_p, nw_p, no_p, g_out, beta_out, v.value_heads, v.hidden_dim, v.tokens,
                    v.epsilon);
        }
        CUDA_CHECK(cudaGetLastError());
        proj_in = no_p;
    }
    const dim3 grid(common::div_up(v.value_heads, 16), common::div_up(v.tokens, 32));
    gdn_control_proj_wmma_generic_kernel<<<grid, 128, 0, stream>>>(
        proj_in, aw_p, bw_p, a_log, dt_bias, g_out, beta_out, v.value_heads, v.hidden_dim,
        v.tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::linear_attn
