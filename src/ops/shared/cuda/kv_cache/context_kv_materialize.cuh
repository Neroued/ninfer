#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/kv_cache.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::kv_mat_detail {

inline constexpr int kMaxBatchLayers = 8;

struct KvMatLayerDev {
    const void* wk_qdata;
    const void* wk_scales;
    const void* wv_qdata;
    const void* wv_scales;
    const void* knorm_w;
    std::uint8_t* arena_base;
    const std::int64_t* dst_offs;
    std::size_t k_off;
    std::size_t v_off;
    int wk_ph;
    int wv_ph;
    std::uint32_t capacity;
    std::uint32_t padded_capacity;
};

struct KvMatBatchDev {
    KvMatLayerDev layers[kMaxBatchLayers];
    int num_layers;
};

__device__ __forceinline__ int kvmat_find_seq(const std::int32_t* cu_seqlens, int num_seqs,
                                              int tok) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= tok) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void kvmat_resolve_task(
    int task, int total_tasks, int num_seqs, int width, int max_count, bool is_ragged,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ counts, const std::int64_t* __restrict__ dst_offs,
    int& out_tok, int& out_pos, std::uint64_t& out_rec_off) {
    out_tok     = -1;
    out_pos     = -1;
    out_rec_off = context::kInvalidByteOffset;
    if (task < 0 || task >= total_tasks) { return; }
    int tok = -1;
    int seq = -1;
    if (is_ragged) {
        seq = kvmat_find_seq(cu_seqlens, num_seqs, task);
        tok = task;
    } else {
        const int b = task / max_count;
        const int i = task - b * max_count;
        if (b < num_seqs && i < counts[b]) {
            seq = b;
            tok = b * width + i;
        }
    }
    if (tok >= 0 && seq >= 0) {
        const int pos             = positions[tok];
        const std::uint64_t r_off = static_cast<std::uint64_t>(dst_offs[seq]);
        if (pos >= 0 && r_off != context::kInvalidByteOffset) {
            out_tok     = tok;
            out_pos     = pos;
            out_rec_off = r_off;
        }
    }
}

__device__ __forceinline__ void kvmat_cp_async_16_ca(void* smem_ptr, const void* gmem_ptr,
                                                     int src_bytes) {
    const unsigned addr = common::smem_addr(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void kvmat_cp_async_16_cg(void* smem_ptr, const void* gmem_ptr,
                                                     int src_bytes) {
    const unsigned addr = common::smem_addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void kvmat_cp_async_4_ca(void* smem_ptr, const void* gmem_ptr,
                                                    int src_bytes) {
    const unsigned addr = common::smem_addr(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void kvmat_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void kvmat_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void kvmat_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2,
                                                  unsigned& r3, unsigned smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void kvmat_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void kvmat_mma_bf16(float& d0, float& d1, float& d2, float& d3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void kvmat_store_v_scalar(const KvMatLayerDev& ly, std::uint64_t rec_off,
                                                     int pos, int head, int d, int head_dim,
                                                     bool store_v_as_f16, float val) {
    const std::uint32_t slot  = static_cast<std::uint32_t>(pos) % ly.capacity;
    const std::size_t dst_idx = (static_cast<std::size_t>(head) * ly.padded_capacity + slot) *
                                    static_cast<std::size_t>(head_dim) +
                                static_cast<std::size_t>(d);
    const __nv_bfloat16 b = __float2bfloat16_rn(val);
    if (store_v_as_f16) {
        reinterpret_cast<__half*>(ly.arena_base + rec_off + ly.v_off)[dst_idx] =
            __float2half_rn(__bfloat162float(b));
    } else {
        reinterpret_cast<__nv_bfloat16*>(ly.arena_base + rec_off + ly.v_off)[dst_idx] = b;
    }
}

__device__ __forceinline__ void kvmat_store_v_pair(const KvMatLayerDev& ly, std::uint64_t rec_off,
                                                   int pos, int head, int d0, int head_dim,
                                                   bool store_v_as_f16, float v0, float v1) {
    const std::uint32_t slot  = static_cast<std::uint32_t>(pos) % ly.capacity;
    const std::size_t dst_idx = (static_cast<std::size_t>(head) * ly.padded_capacity + slot) *
                                    static_cast<std::size_t>(head_dim) +
                                static_cast<std::size_t>(d0);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
    if (store_v_as_f16) {
        const float2 f2 = __bfloat1622float2(b2);
        const __half2 h2 = __float22half2_rn(f2);
        common::store_vec(reinterpret_cast<__half*>(ly.arena_base + rec_off + ly.v_off) + dst_idx,
                          h2);
    } else {
        common::store_vec(
            reinterpret_cast<__nv_bfloat16*>(ly.arena_base + rec_off + ly.v_off) + dst_idx, b2);
    }
}

// ============================================================================
// Regime 1: Pure Memory-Bound Multi-Token SIMT GEMV (T = 1..4)
//   - Reads W_K and W_V EXACTLY ONCE across all active tokens [0..MT)
//   - 128 threads (4 warps); RowsPerCta = 4 (1 warp/row) or 2 (2 warps/row)
//   - Streaming 128-bit weight loads (ld.global.cs.v4.u32) + L1/L2 cached X loads
//   - Writes V directly to cyclic StateImage; writes K to L2-hot FP32 k_scratch
// ============================================================================
template <QType QT, int MT, int RowsPerCta>
__launch_bounds__(128) __global__ void context_kv_gemv_kernel(
    const __nv_bfloat16* __restrict__ ctx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ counts,
    const __grid_constant__ KvMatBatchDev batch, float* __restrict__ k_scratch, int num_seqs,
    int width, int max_count, int total_tasks, bool is_ragged, int h_dim, int head_dim, int kv_rows,
    bool store_v_as_f16) {
    static_assert(RowsPerCta == 4 || RowsPerCta == 2);
    constexpr int kWarpsPerRow = 4 / RowsPerCta;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int local_row = warp / kWarpsPerRow;
    const int k_split   = warp - local_row * kWarpsPerRow;
    const int ly_idx    = static_cast<int>(blockIdx.y) >> 1;
    const bool is_v     = (static_cast<int>(blockIdx.y) & 1) != 0;
    const auto& ly      = batch.layers[ly_idx];

    __shared__ int sm_tok[MT];
    __shared__ int sm_pos[MT];
    __shared__ std::uint64_t sm_rec[MT];
    __shared__ int sm_any;
    if (tid == 0) { sm_any = 0; }
    __syncthreads();
    if (tid < MT) {
        int tok, pos;
        std::uint64_t rec;
        kvmat_resolve_task(tid, total_tasks, num_seqs, width, max_count, is_ragged, positions,
                           cu_seqlens, counts, ly.dst_offs, tok, pos, rec);
        sm_tok[tid] = tok;
        sm_pos[tid] = pos;
        sm_rec[tid] = rec;
        if (tok >= 0) { atomicOr(&sm_any, 1); }
    }
    __syncthreads();
    if (sm_any == 0) { return; }

    const int row = static_cast<int>(blockIdx.x) * RowsPerCta + local_row;
    const bool valid_row = row < kv_rows;

    const void* w_qdata  = is_v ? ly.wv_qdata : ly.wk_qdata;
    const void* w_scales = is_v ? ly.wv_scales : ly.wk_scales;
    const int w_ph       = is_v ? ly.wv_ph : ly.wk_ph;

    const __nv_bfloat16* x_ptrs[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int tok = sm_tok[t];
        x_ptrs[t]     = (tok >= 0) ? (ctx + static_cast<std::int64_t>(tok) * h_dim) : nullptr;
    }

    float acc[MT]{};

    if (valid_row) {
        if constexpr (QT == QType::BF16) {
            const auto* w_row =
                reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w_qdata) +
                                               static_cast<std::int64_t>(row) * h_dim);
            const int vecs   = h_dim >> 3;
            const int stride = 32 * kWarpsPerRow;
            for (int v = k_split * 32 + lane; v < vecs; v += stride) {
                const uint4 wv       = common::streaming_load(&w_row[v]);
                const unsigned* wb   = reinterpret_cast<const unsigned*>(&wv);
                const float2 fw0     = common::bf16x2_bits_to_float2(wb[0]);
                const float2 fw1     = common::bf16x2_bits_to_float2(wb[1]);
                const float2 fw2     = common::bf16x2_bits_to_float2(wb[2]);
                const float2 fw3     = common::bf16x2_bits_to_float2(wb[3]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (x_ptrs[t] != nullptr) {
                        const uint4 xv     = common::load_ldg<uint4>(
                            reinterpret_cast<const uint4*>(x_ptrs[t]) + v);
                        const unsigned* xb = reinterpret_cast<const unsigned*>(&xv);
                        const float2 fx0   = common::bf16x2_bits_to_float2(xb[0]);
                        const float2 fx1   = common::bf16x2_bits_to_float2(xb[1]);
                        const float2 fx2   = common::bf16x2_bits_to_float2(xb[2]);
                        const float2 fx3   = common::bf16x2_bits_to_float2(xb[3]);
                        acc[t] = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, acc[t]));
                        acc[t] = fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y, acc[t]));
                        acc[t] = fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y, acc[t]));
                        acc[t] = fmaf(fw3.x, fx3.x, fmaf(fw3.y, fx3.y, acc[t]));
                    }
                }
            }
        } else if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
            const auto* w_row =
                reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(w_qdata) +
                                               static_cast<std::int64_t>(row) * h_dim);
            const int vecs16 = h_dim >> 4;
            const int stride = 32 * kWarpsPerRow;
            for (int v = k_split * 32 + lane; v < vecs16; v += stride) {
                const uint4 wv       = common::streaming_load(&w_row[v]);
                const unsigned* wb   = reinterpret_cast<const unsigned*>(&wv);
                float2 fw[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned word = wb[i];
                    fw[2 * i + 0]       = common::bf16x2_bits_to_float2(
                        common::fp8_e4m3x2_to_bf16x2_bits(word & 0xFFFFU));
                    fw[2 * i + 1]       = common::bf16x2_bits_to_float2(
                        common::fp8_e4m3x2_to_bf16x2_bits(word >> 16));
                }
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (x_ptrs[t] != nullptr) {
                        const auto* xp   = reinterpret_cast<const uint4*>(x_ptrs[t]) + (v << 1);
                        const uint4 xv0  = common::load_ldg<uint4>(xp);
                        const uint4 xv1  = common::load_ldg<uint4>(xp + 1);
                        const unsigned* xb0 = reinterpret_cast<const unsigned*>(&xv0);
                        const unsigned* xb1 = reinterpret_cast<const unsigned*>(&xv1);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 fx = common::bf16x2_bits_to_float2(xb0[i]);
                            acc[t] = fmaf(fw[i].x, fx.x, fmaf(fw[i].y, fx.y, acc[t]));
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 fx = common::bf16x2_bits_to_float2(xb1[i]);
                            acc[t] = fmaf(fw[4 + i].x, fx.x, fmaf(fw[4 + i].y, fx.y, acc[t]));
                        }
                    }
                }
            }
            const float rsc = __bfloat162float(static_cast<const __nv_bfloat16*>(w_scales)[row]);
#pragma unroll
            for (int t = 0; t < MT; ++t) { acc[t] *= rsc; }
        } else if constexpr (QT == QType::Q8_G32_FP16) {
            const auto* w_row =
                reinterpret_cast<const uint4*>(static_cast<const std::int8_t*>(w_qdata) +
                                               static_cast<std::int64_t>(row) * w_ph);
            const auto* s_row =
                static_cast<const __half*>(w_scales) + static_cast<std::int64_t>(row) * (w_ph >> 5);
            const int vecs16 = h_dim >> 4;
            const int stride = 32 * kWarpsPerRow;
            for (int v = k_split * 32 + lane; v < vecs16; v += stride) {
                const uint4 wv     = common::streaming_load(&w_row[v]);
                const float sc     = __half2float(common::load_ldg<__half>(&s_row[v >> 1]));
                const unsigned* wb = reinterpret_cast<const unsigned*>(&wv);
                float qf[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned word = wb[i];
                    qf[4 * i + 0] = static_cast<float>(static_cast<std::int8_t>(word & 0xFFU));
                    qf[4 * i + 1] =
                        static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xFFU));
                    qf[4 * i + 2] =
                        static_cast<float>(static_cast<std::int8_t>((word >> 16) & 0xFFU));
                    qf[4 * i + 3] = static_cast<float>(static_cast<std::int8_t>(word >> 24));
                }
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (x_ptrs[t] != nullptr) {
                        const auto* xp      = reinterpret_cast<const uint4*>(x_ptrs[t]) + (v << 1);
                        const uint4 xv0     = common::load_ldg<uint4>(xp);
                        const uint4 xv1     = common::load_ldg<uint4>(xp + 1);
                        const unsigned* xb0 = reinterpret_cast<const unsigned*>(&xv0);
                        const unsigned* xb1 = reinterpret_cast<const unsigned*>(&xv1);
                        float sub           = 0.0F;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 fx = common::bf16x2_bits_to_float2(xb0[i]);
                            sub = fmaf(qf[2 * i + 0], fx.x, fmaf(qf[2 * i + 1], fx.y, sub));
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 fx = common::bf16x2_bits_to_float2(xb1[i]);
                            sub = fmaf(qf[8 + 2 * i + 0], fx.x, fmaf(qf[8 + 2 * i + 1], fx.y, sub));
                        }
                        acc[t] = fmaf(sub, sc, acc[t]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) { acc[t] = common::warp_sum(acc[t]); }

    if constexpr (kWarpsPerRow == 2) {
        __shared__ float sm_red[RowsPerCta][MT];
        if (k_split == 1 && lane == 0) {
#pragma unroll
            for (int t = 0; t < MT; ++t) { sm_red[local_row][t] = acc[t]; }
        }
        __syncthreads();
        if (k_split == 0 && lane == 0) {
#pragma unroll
            for (int t = 0; t < MT; ++t) { acc[t] += sm_red[local_row][t]; }
        }
    }

    if (tid == 0) { ninfer::pdl::trigger_dependents(); }

    if (valid_row && k_split == 0 && lane == 0) {
        const int head = row / head_dim;
        const int d    = row - head * head_dim;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (sm_tok[t] < 0) { continue; }
            if (is_v) {
                kvmat_store_v_scalar(ly, sm_rec[t], sm_pos[t], head, d, head_dim, store_v_as_f16,
                                     acc[t]);
            } else {
                k_scratch[(static_cast<std::size_t>(ly_idx) * total_tasks + t) *
                              static_cast<std::size_t>(kv_rows) +
                          static_cast<std::size_t>(row)] = acc[t];
            }
        }
    }
}

// ============================================================================
// Regime 2 & 3: Unified Pipelined Tensor Core MMA Projection (T >= 5)
//   - Matrix A = Weight W [BM, BK], Matrix B = Activation X [BN, BK]
//   - BF16: N-stage (2 or 3) cp.async.cg(W) + cp.async.ca(X) + PingPong m16n8k16
//   - FP8_ROW: cp.async.cg(e4m3 codes) + 2-stage X + native cvt.rn.bf16x2.e4m3x2
//   - Q8_G32: cp.async.cg(int8 codes) + 8-scale cache + 2-stage X + fast widen
//   - Multi-layer batched + optional Split-K (sk > 1 for small-N on high-SM GPUs)
//   - Coalesced SMEM-staged epilogue: direct cyclic V write (sk==1), float4 K scratch
// ============================================================================
template <QType QT, int BM, int BN, int BK, int Stages>
constexpr int kvmat_mma_shared_bytes() {
    constexpr int kBnSub = BN < 64 ? BN : 64;
    constexpr int kEpil  = kBnSub * BM * static_cast<int>(sizeof(float));
    if constexpr (QT == QType::BF16) {
        constexpr int kMain = Stages * (BM + BN) * BK * static_cast<int>(sizeof(__nv_bfloat16));
        return kMain > kEpil ? kMain : kEpil;
    } else if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
        constexpr int kMain = (BM * BK + 2 * BN * BK) * static_cast<int>(sizeof(__nv_bfloat16)) +
                              BM * BK;
        return kMain > kEpil ? kMain : kEpil;
    } else {
        // Q8_G32_FP16: sm_w + 2*sm_x + sm_code + sm_scales[BM * 8]
        constexpr int kMain = (BM * BK + 2 * BN * BK) * static_cast<int>(sizeof(__nv_bfloat16)) +
                              BM * BK + BM * 16;
        return kMain > kEpil ? kMain : kEpil;
    }
}

// Traverse token tiles first when several CTAs can share a BF16 weight panel.
template <int BM, int BN, int BK>
inline constexpr bool kTokenFast =
    (BN == 16 && BK == 256) || (BM == 32 && BN == 32 && BK == 128);

template <QType QT, int BM, int BN, int BK, int WM, int WN, int Stages, bool SplitK,
          bool ContiguousCtx, int MinBlocksPerSm = 2>
__launch_bounds__((BM / WM) * (BN / WN) * 32, MinBlocksPerSm) __global__
void context_kv_proj_mma_kernel(
    const __nv_bfloat16* __restrict__ ctx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ counts,
    const __grid_constant__ KvMatBatchDev batch, float* __restrict__ scratch, int num_seqs,
    int width, int max_count, int total_tasks, bool is_ragged, int h_dim, int head_dim, int kv_rows,
    int sk_count, bool store_v_as_f16) {
    constexpr int kWarpsM  = BM / WM;
    constexpr int kWarpsN  = BN / WN;
    constexpr int kWarps   = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int MT       = WM / 16;
    constexpr int NT       = WN / 8;
    constexpr int KSUB     = BK / 16;
    static_assert(BM % 16 == 0 && BN % 8 == 0 && BK % 64 == 0);
    static_assert(WM % 16 == 0 && WN % 8 == 0);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / kWarpsN;
    const int wn   = warp - wm * kWarpsN;

    const int z_val    = static_cast<int>(blockIdx.z);
    const int z_stride = 2 * batch.num_layers;
    const int s_idx    = SplitK ? (z_val / z_stride) : 0;
    const int z_rem    = SplitK ? (z_val - s_idx * z_stride) : z_val;
    const int ly_idx   = z_rem >> 1;
    const bool is_v    = (z_rem & 1) != 0;
    const auto& ly     = batch.layers[ly_idx];

    constexpr bool token_fast = kTokenFast<BM, BN, BK>;
    const int row_begin = static_cast<int>(token_fast ? blockIdx.y : blockIdx.x) * BM;
    const int tok_begin = static_cast<int>(token_fast ? blockIdx.x : blockIdx.y) * BN;
    const int live_toks = min(BN, total_tasks - tok_begin);
    if (live_toks <= 0) { return; }

    auto ctx_col_of = [&](int n) -> int {
        const int task = tok_begin + n;
        if constexpr (ContiguousCtx) {
            return task;
        } else {
            const int b = task / max_count;
            const int i = task - b * max_count;
            return b * width + i;
        }
    };

    extern __shared__ __align__(16) unsigned char smem_raw[];

    const void* w_qdata  = is_v ? ly.wv_qdata : ly.wk_qdata;
    const void* w_scales = is_v ? ly.wv_scales : ly.wk_scales;
    const int w_ph       = is_v ? ly.wv_ph : ly.wk_ph;

    const int k_total_tiles = h_dim / BK;
    const int k_start       = SplitK ? ((k_total_tiles * s_idx) / sk_count) : 0;
    const int k_end         = SplitK ? ((k_total_tiles * (s_idx + 1)) / sk_count) : k_total_tiles;
    const int num_kt        = k_end - k_start;

    const int a_mat    = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_row    = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    float acc[MT][NT][4]{};

    if constexpr (QT == QType::BF16) {
        auto* sm_w_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        auto* sm_x_base    = sm_w_base + Stages * BM * BK;
        const auto* w_bf16 = static_cast<const __nv_bfloat16*>(w_qdata);

        constexpr int kWVecs = BM * (BK / 8);
        constexpr int kXVecs = BN * (BK / 8);

        auto stage_tile = [&](int stage, int kt_abs) {
            const int k_base = kt_abs * BK;
            auto* sw         = sm_w_base + stage * BM * BK;
            auto* sx         = sm_x_base + stage * BN * BK;
#pragma unroll
            for (int v = tid; v < kWVecs; v += kThreads) {
                const int r   = v / (BK / 8);
                const int col = (v - r * (BK / 8)) * 8;
                const int gr  = row_begin + r;
                const bool ok = gr < kv_rows;
                const auto* p =
                    w_bf16 + static_cast<std::int64_t>(ok ? gr : 0) * h_dim + k_base + col;
                kvmat_cp_async_16_cg(&sw[r * BK + common::swizzle_xor_64(r, col)], p, ok ? 16 : 0);
            }
#pragma unroll
            for (int v = tid; v < kXVecs; v += kThreads) {
                const int n   = v / (BK / 8);
                const int col = (v - n * (BK / 8)) * 8;
                const bool ok = n < live_toks;
                const int tok = ok ? ctx_col_of(n) : 0;
                const auto* p = ctx + static_cast<std::int64_t>(tok) * h_dim + k_base + col;
                kvmat_cp_async_16_ca(&sx[n * BK + common::swizzle_xor_64(n, col)], p, ok ? 16 : 0);
            }
            kvmat_cp_commit();
        };

        auto run_mma_stage = [&](int cur) {
            const auto* sw = sm_w_base + cur * BM * BK;
            const auto* sx = sm_x_base + cur * BN * BK;

            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            auto load_frags = [&](int slot, int ks) {
                const int k_sub = ks * 16;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int r = wm * WM + mi * 16 + a_rowoff;
                    kvmat_ldmatrix_x4(
                        a_frag[slot][mi][0], a_frag[slot][mi][1], a_frag[slot][mi][2],
                        a_frag[slot][mi][3],
                        common::smem_addr(
                            &sw[r * BK + common::swizzle_xor_64(r, k_sub + a_coloff)]));
                }
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int n = wn * WN + ni * 8 + b_row;
                    kvmat_ldmatrix_x2(
                        b_frag[slot][ni][0], b_frag[slot][ni][1],
                        common::smem_addr(
                            &sx[n * BK + common::swizzle_xor_64(n, k_sub + b_coloff)]));
                }
            };

            load_frags(0, 0);
#pragma unroll
            for (int ks = 0; ks < KSUB; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < KSUB) { load_frags(slot ^ 1, ks + 1); }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        kvmat_mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                       acc[mi][ni][3], a_frag[slot][mi][0], a_frag[slot][mi][1],
                                       a_frag[slot][mi][2], a_frag[slot][mi][3],
                                       b_frag[slot][ni][0], b_frag[slot][ni][1]);
                    }
                }
            }
        };

        if constexpr (Stages >= 3) {
#pragma unroll
            for (int p = 0; p < Stages - 1; ++p) {
                if (p < num_kt) {
                    stage_tile(p, k_start + p);
                } else {
                    kvmat_cp_commit();
                }
            }
#pragma unroll 1
            for (int kt = 0; kt < num_kt; ++kt) {
                kvmat_cp_wait<Stages - 2>();
                __syncthreads();
                const int pf = kt + Stages - 1;
                if (pf < num_kt) {
                    stage_tile(pf % Stages, k_start + pf);
                } else {
                    kvmat_cp_commit();
                }
                run_mma_stage(kt % Stages);
            }
            kvmat_cp_wait<0>();
        } else {
            if (num_kt > 0) { stage_tile(0, k_start); }
#pragma unroll 1
            for (int kt = 0; kt < num_kt; ++kt) {
                const int pf = kt + 1;
                if (pf < num_kt) {
                    stage_tile(pf & 1, k_start + pf);
                } else {
                    kvmat_cp_commit();
                }
                kvmat_cp_wait<1>();
                __syncthreads();
                run_mma_stage(kt & 1);
                __syncthreads();
            }
            kvmat_cp_wait<0>();
        }
    } else {
        auto* sm_w    = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        auto* sm_x    = sm_w + BM * BK;
        auto* sm_code = reinterpret_cast<std::uint8_t*>(sm_x + 2 * BN * BK);
        auto* sm_sc   = reinterpret_cast<std::uint16_t*>(sm_code + BM * BK);

        constexpr int kXVecs          = BN * (BK / 8);
        constexpr int kCodeVecs       = BM * (BK / 16);
        constexpr int kGroupsPerTile  = BK / 32;
        constexpr int kScaleCacheTile = 8 / kGroupsPerTile;
        const int w_stride            = (QT == QType::Q8_G32_FP16) ? w_ph : h_dim;
        const int kg                  = w_ph >> 5;
        const bool aligned_sc16       = ((w_ph & 255) == 0);

        auto stage_x = [&](int st, int kt_abs) {
            const int k_base = kt_abs * BK;
            auto* sx         = sm_x + st * BN * BK;
#pragma unroll
            for (int v = tid; v < kXVecs; v += kThreads) {
                const int n   = v / (BK / 8);
                const int col = (v - n * (BK / 8)) * 8;
                const bool ok = n < live_toks;
                const int tok = ok ? ctx_col_of(n) : 0;
                const auto* p = ctx + static_cast<std::int64_t>(tok) * h_dim + k_base + col;
                kvmat_cp_async_16_ca(&sx[n * BK + common::swizzle_xor_64(n, col)], p, ok ? 16 : 0);
            }
        };

        auto stage_codes = [&](int kt_abs) {
            const int k_base = kt_abs * BK;
            const auto* src  = static_cast<const std::uint8_t*>(w_qdata);
#pragma unroll
            for (int v = tid; v < kCodeVecs; v += kThreads) {
                const int r   = v / (BK / 16);
                const int col = (v - r * (BK / 16)) * 16;
                const int gr  = row_begin + r;
                const bool ok = gr < kv_rows;
                const auto* p =
                    src + static_cast<std::int64_t>(ok ? gr : 0) * w_stride + k_base + col;
                kvmat_cp_async_16_cg(&sm_code[r * BK + col], p, ok ? 16 : 0);
            }
        };

        auto stage_scales = [&](int kt_abs) {
            if constexpr (QT == QType::Q8_G32_FP16) {
                const int g0   = (kt_abs / kScaleCacheTile) * 8;
                const auto* sp = static_cast<const std::uint16_t*>(w_scales);
                for (int r = tid; r < BM; r += kThreads) {
                    const int gr  = row_begin + r;
                    const bool ok = (gr < kv_rows) && (g0 < kg);
                    const int vg  = ok ? min(8, kg - g0) : 0;
                    if (aligned_sc16) {
                        const auto* p =
                            sp + static_cast<std::int64_t>(ok ? gr : 0) * kg + (ok ? g0 : 0);
                        kvmat_cp_async_16_cg(&sm_sc[r * 8], p, vg * 2);
                    } else {
#pragma unroll
                        for (int pr = 0; pr < 4; ++pr) {
                            const int off = pr * 2;
                            if (ok && (g0 + off + 1 < kg)) {
                                kvmat_cp_async_4_ca(
                                    &sm_sc[r * 8 + off],
                                    sp + static_cast<std::int64_t>(gr) * kg + g0 + off, 4);
                            } else {
                                sm_sc[r * 8 + off]     = 0;
                                sm_sc[r * 8 + off + 1] = 0;
                            }
                        }
                    }
                }
            }
        };

        auto widen_codes = [&](int kt_abs) {
            if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
                constexpr int kChunks = BM * (BK / 8);
#pragma unroll
                for (int item = tid; item < kChunks; item += kThreads) {
                    const int r      = item / (BK / 8);
                    const int col    = (item - r * (BK / 8)) * 8;
                    const uint2 raw8 = common::load_vec<uint2>(&sm_code[r * BK + col]);
                    uint4 dec;
                    dec.x = common::fp8_e4m3x2_to_bf16x2_bits(raw8.x & 0xFFFFU);
                    dec.y = common::fp8_e4m3x2_to_bf16x2_bits(raw8.x >> 16);
                    dec.z = common::fp8_e4m3x2_to_bf16x2_bits(raw8.y & 0xFFFFU);
                    dec.w = common::fp8_e4m3x2_to_bf16x2_bits(raw8.y >> 16);
                    common::store_vec(&sm_w[r * BK + common::swizzle_xor_64(r, col)], dec);
                }
            } else {
                constexpr int kChunks = BM * (BK / 8);
                const int sc_tile_off = (kt_abs % kScaleCacheTile) * kGroupsPerTile;
#pragma unroll
                for (int item = tid; item < kChunks; item += kThreads) {
                    const int r    = item / (BK / 8);
                    const int col  = (item - r * (BK / 8)) * 8;
                    const int gg   = col >> 5;
                    const float sc =
                        __half2float(__ushort_as_half(sm_sc[r * 8 + sc_tile_off + gg]));
                    const uint2 raw8 = common::load_vec<uint2>(&sm_code[r * BK + col]);
                    union {
                        __nv_bfloat162 pair[4];
                        uint4 raw;
                    } dec;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const unsigned word = (p < 2 ? raw8.x : raw8.y) >> ((p & 1) * 16);
                        const float q0 =
                            static_cast<float>(static_cast<std::int8_t>(word & 0xFFU));
                        const float q1 =
                            static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xFFU));
                        dec.pair[p] = __floats2bfloat162_rn(q0 * sc, q1 * sc);
                    }
                    common::store_vec(&sm_w[r * BK + common::swizzle_xor_64(r, col)], dec.raw);
                }
            }
        };

        if (num_kt > 0) {
            stage_x(0, k_start);
            stage_codes(k_start);
            stage_scales(k_start);
            kvmat_cp_commit();
        }

#pragma unroll 1
        for (int kt = 0; kt < num_kt; ++kt) {
            const int kt_abs = k_start + kt;
            kvmat_cp_wait<0>();
            __syncthreads();

            widen_codes(kt_abs);
            __syncthreads();

            if (kt + 1 < num_kt) {
                const int nxt = kt_abs + 1;
                stage_x((kt + 1) & 1, nxt);
                stage_codes(nxt);
                if constexpr (QT == QType::Q8_G32_FP16) {
                    if ((nxt % kScaleCacheTile) == 0) { stage_scales(nxt); }
                }
                kvmat_cp_commit();
            }

            const auto* sx = sm_x + (kt & 1) * BN * BK;
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            auto load_frags = [&](int slot, int ks) {
                const int k_sub = ks * 16;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int r = wm * WM + mi * 16 + a_rowoff;
                    kvmat_ldmatrix_x4(
                        a_frag[slot][mi][0], a_frag[slot][mi][1], a_frag[slot][mi][2],
                        a_frag[slot][mi][3],
                        common::smem_addr(
                            &sm_w[r * BK + common::swizzle_xor_64(r, k_sub + a_coloff)]));
                }
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int n = wn * WN + ni * 8 + b_row;
                    kvmat_ldmatrix_x2(
                        b_frag[slot][ni][0], b_frag[slot][ni][1],
                        common::smem_addr(
                            &sx[n * BK + common::swizzle_xor_64(n, k_sub + b_coloff)]));
                }
            };

            load_frags(0, 0);
#pragma unroll
            for (int ks = 0; ks < KSUB; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < KSUB) { load_frags(slot ^ 1, ks + 1); }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        kvmat_mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                       acc[mi][ni][3], a_frag[slot][mi][0], a_frag[slot][mi][1],
                                       a_frag[slot][mi][2], a_frag[slot][mi][3],
                                       b_frag[slot][ni][0], b_frag[slot][ni][1]);
                    }
                }
            }
        }
        kvmat_cp_wait<0>();
    }

    const int gid = lane >> 2;
    const int lid = lane & 3;
    if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
        const auto* rsc = static_cast<const __nv_bfloat16*>(w_scales);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0   = row_begin + wm * WM + mi * 16 + gid;
            const int r1   = r0 + 8;
            const float s0 = (r0 < kv_rows) ? __bfloat162float(rsc[r0]) : 0.0F;
            const float s1 = (r1 < kv_rows) ? __bfloat162float(rsc[r1]) : 0.0F;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                acc[mi][ni][0] *= s0;
                acc[mi][ni][1] *= s0;
                acc[mi][ni][2] *= s1;
                acc[mi][ni][3] *= s1;
            }
        }
    }

    constexpr int kBnSub = BN < 64 ? BN : 64;
    auto* sm_out         = reinterpret_cast<float*>(smem_raw);
    const bool aligned_v_head =
        (!SplitK && is_v && (head_dim >= BM) && ((head_dim % BM) == 0) &&
         (row_begin + BM <= kv_rows));
    const int fixed_head = aligned_v_head ? (row_begin / head_dim) : 0;
    const int fixed_d0   = aligned_v_head ? (row_begin - fixed_head * head_dim) : 0;

    const std::size_t scratch_plane_base =
        SplitK ? (static_cast<std::size_t>((s_idx * 2 + (is_v ? 1 : 0)) * batch.num_layers + ly_idx) *
                  static_cast<std::size_t>(total_tasks) * static_cast<std::size_t>(kv_rows))
               : (static_cast<std::size_t>(ly_idx) * static_cast<std::size_t>(total_tasks) *
                  static_cast<std::size_t>(kv_rows));

#pragma unroll
    for (int tp = 0; tp < BN; tp += kBnSub) {
        const int sub_live = min(kBnSub, live_toks - tp);
        if (sub_live <= 0) { break; }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int lr0 = wm * WM + mi * 16 + gid;
            const int lr1 = lr0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int lt0 = wn * WN + ni * 8 + 2 * lid;
                if (lt0 >= tp && lt0 < tp + kBnSub) {
                    const int tloc                = lt0 - tp;
                    sm_out[tloc * BM + lr0]       = acc[mi][ni][0];
                    sm_out[tloc * BM + lr1]       = acc[mi][ni][2];
                    sm_out[(tloc + 1) * BM + lr0] = acc[mi][ni][1];
                    sm_out[(tloc + 1) * BM + lr1] = acc[mi][ni][3];
                }
            }
        }
        __syncthreads();

        if (tp + kBnSub >= live_toks && tid == 0) { ninfer::pdl::trigger_dependents(); }

        for (int lt = warp; lt < sub_live; lt += kWarps) {
            const int local_t = tp + lt;
            int tok = -1, pos = -1;
            std::uint64_t rec = context::kInvalidByteOffset;
            kvmat_resolve_task(tok_begin + local_t, total_tasks, num_seqs, width, max_count,
                               is_ragged, positions, cu_seqlens, counts, ly.dst_offs, tok, pos,
                               rec);
            if (tok < 0) { continue; }
            const float* src_row = sm_out + lt * BM;
            if constexpr (!SplitK) {
                if (is_v) {
                    if (aligned_v_head) {
                        for (int r = lane * 2; r < BM; r += 64) {
                            kvmat_store_v_pair(ly, rec, pos, fixed_head, fixed_d0 + r, head_dim,
                                               store_v_as_f16, src_row[r], src_row[r + 1]);
                        }
                    } else {
                        for (int r = lane; r < BM; r += 32) {
                            const int gr = row_begin + r;
                            if (gr < kv_rows) {
                                const int head = gr / head_dim;
                                kvmat_store_v_scalar(ly, rec, pos, head, gr - head * head_dim,
                                                     head_dim, store_v_as_f16, src_row[r]);
                            }
                        }
                    }
                    continue;
                }
            }
            float* dst =
                scratch + scratch_plane_base +
                static_cast<std::size_t>(tok_begin + local_t) * static_cast<std::size_t>(kv_rows) +
                static_cast<std::size_t>(row_begin);
            if (row_begin + BM <= kv_rows && ((BM & 3) == 0) && ((row_begin & 3) == 0)) {
                for (int r4 = lane; r4 < (BM >> 2); r4 += 32) {
                    const float4 v = common::load_vec<float4>(src_row + (r4 << 2));
                    common::store_vec(dst + (r4 << 2), v);
                }
            } else {
                for (int r = lane; r < BM; r += 32) {
                    if (row_begin + r < kv_rows) { dst[r] = src_row[r]; }
                }
            }
        }
    }
}

// ============================================================================
// Warp-Specialized 3-Stage TMA BF16 GEMM (SM90+ / SM120a / SM121a)
//   - Warp 0 = TMA producer issuing 2D SWIZZLE_128B bulk tensor loads
//   - Warps 1..8 = pure Tensor Core consumers (ZERO cp.async, ZERO __syncthreads() in K-loop!)
//   - Grouped L2 rasterization (2 row-tiles grouped along N)
//   - Resolves cuTensorMapEncodeTiled dynamically via libcudart (zero extra link deps!)
// ============================================================================
struct KvMatTmaDescs {
    CUtensorMap x_map;
    CUtensorMap w_maps[2 * kMaxBatchLayers]; // [2*ly + is_v]
};

using CuTensorMapEncodeTiledFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline CuTensorMapEncodeTiledFn resolve_tma_encode_fn() noexcept {
    static CuTensorMapEncodeTiledFn fn = []() -> CuTensorMapEncodeTiledFn {
        void* sym                              = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000,
                                             cudaEnableDefault, &status) == cudaSuccess &&
            status == cudaDriverEntryPointSuccess && sym != nullptr) {
            return reinterpret_cast<CuTensorMapEncodeTiledFn>(sym);
        }
        return nullptr;
    }();
    return fn;
}

inline bool encode_bf16_tma_2d(CuTensorMapEncodeTiledFn fn, CUtensorMap* out, const void* ptr,
                               int rows, int cols, int box_rows, int box_cols) noexcept {
    if (!fn || !ptr || (reinterpret_cast<std::uintptr_t>(ptr) & 15ULL) != 0ULL) { return false; }
    if (((cols * 2) & 15) != 0 || box_cols != 64) { return false; }
    const cuuint64_t global_dim[2]     = {static_cast<cuuint64_t>(cols),
                                          static_cast<cuuint64_t>(rows)};
    const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols) * 2ULL};
    const cuuint32_t box_dim[2]        = {static_cast<cuuint32_t>(box_cols),
                                          static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t elem_strides[2]   = {1U, 1U};
    const CUresult st                  = fn(
        out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2U, const_cast<void*>(ptr), global_dim,
        global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return st == CUDA_SUCCESS;
}

inline bool kvmat_tma_binary_supported(int dev, const void* kernel_fn) noexcept {
    // Verify once per device that the compiled binary targeting this GPU is SM90+
    // so TMA barriers/loads are never skipped at compile time and selected at runtime.
    static std::array<std::atomic<std::int8_t>, 64> cache{};
    if (dev < 0 || dev >= static_cast<int>(cache.size())) { return false; }
    const std::int8_t cached = cache[dev].load(std::memory_order_relaxed);
    if (cached != 0) { return cached > 0; }
    cudaFuncAttributes attr{};
    const bool ok =
        (cudaFuncGetAttributes(&attr, kernel_fn) == cudaSuccess) && (attr.binaryVersion >= 90);
    cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

__device__ __forceinline__ void kvmat_mbar_init(std::uint64_t* bar, std::uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(common::smem_addr(bar)), "r"(count)
                 : "memory");
#else
    (void)bar;
    (void)count;
#endif
}

__device__ __forceinline__ void kvmat_mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void kvmat_mbar_arrive(std::uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(common::smem_addr(bar)) : "memory");
#else
    (void)bar;
#endif
}

__device__ __forceinline__ void kvmat_mbar_arrive_tx(std::uint64_t* bar, std::uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(common::smem_addr(bar)), "r"(tx_bytes)
                 : "memory");
#else
    (void)bar;
    (void)tx_bytes;
#endif
}

__device__ __forceinline__ void kvmat_mbar_wait(std::uint64_t* bar, std::uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr std::uint32_t kTicks = 0x989680;
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "kvmat_wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra kvmat_done_%=;\n"
                 "bra kvmat_wait_%=;\n"
                 "kvmat_done_%=:\n"
                 "}\n"
                 :
                 : "r"(common::smem_addr(bar)), "r"(phase), "r"(kTicks)
                 : "memory");
#else
    (void)bar;
    (void)phase;
#endif
}

__device__ __forceinline__ void kvmat_tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1,
                                                  std::uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(common::smem_addr(dst)), "l"(map), "r"(c0), "r"(c1),
                   "r"(common::smem_addr(bar))
                 : "memory");
#else
    (void)dst;
    (void)map;
    (void)c0;
    (void)c1;
    (void)bar;
#endif
}

template <bool Fp32NormW>
__device__ __forceinline__ void
kvmat_publish_key(const KvMatLayerDev& ly, std::uint64_t rec_off, int pos, unsigned slot, int head,
                  int head_dim, const float* sm_k, float sum_sq, int rotary_dim, float eps,
                  float log_theta, float attn_scale, const float* inv_freq, bool interleaved,
                  bool unit_offset) {
    const int lane = threadIdx.x & 31;
    auto load_nw   = [&](int idx) {
        const float w = Fp32NormW
                              ? static_cast<const float*>(ly.knorm_w)[idx]
                              : __bfloat162float(static_cast<const __nv_bfloat16*>(ly.knorm_w)[idx]);
        return unit_offset ? (1.0F + w) : w;
    };

    const int half_r      = rotary_dim >> 1;
    const int pairs_total = head_dim >> 1;

    const float total_sq      = common::warp_sum(sum_sq);
    const float inv           = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    const std::size_t dst_row = static_cast<std::size_t>(head) * ly.padded_capacity + slot;
    auto* k_dst =
        reinterpret_cast<__nv_bfloat16*>(ly.arena_base + rec_off + ly.k_off) + dst_row * head_dim;

    for (int pair = lane; pair < pairs_total; pair += 32) {
        const bool in_rot = pair < half_r;
        const int i0      = (in_rot && interleaved)
                                ? (2 * pair)
                                : (in_rot ? pair : (rotary_dim + 2 * (pair - half_r)));
        const int i1 =
            (in_rot && interleaved) ? (2 * pair + 1) : (in_rot ? (pair + half_r) : (i0 + 1));
        const float n0 = sm_k[i0] * inv * load_nw(i0);
        const float n1 = sm_k[i1] * inv * load_nw(i1);
        if (in_rot) {
            const float freq  = inv_freq ? inv_freq[pair]
                                         : expf(-log_theta * (2.0F * static_cast<float>(pair) /
                                                             static_cast<float>(rotary_dim)));
            const float angle = static_cast<float>(pos) * freq;
            float sn = 0.0F, cs = 1.0F;
            sincosf(angle, &sn, &cs);
            cs *= attn_scale;
            sn *= attn_scale;
            k_dst[i0] = __float2bfloat16_rn(n0 * cs - n1 * sn);
            k_dst[i1] = __float2bfloat16_rn(n1 * cs + n0 * sn);
        } else {
            k_dst[i0] = __float2bfloat16_rn(n0);
            k_dst[i1] = __float2bfloat16_rn(n1);
        }
    }
}

struct KeyTransform {
    int rotary_dim;
    float eps, log_theta, attn_scale;
    const float* inv_freq;
    bool interleaved, unit_offset;
};

template <int BM, int BN, int BK, int Stages>
constexpr int kvmat_tma_shared_bytes() {
    constexpr int kData  = Stages * (BM + BN) * BK * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kBars  = 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
    constexpr int kBnSub = BN < 64 ? BN : 64;
    constexpr int kEpil  = kBnSub * (BM + 4) * static_cast<int>(sizeof(float));
    constexpr int kMain  = kData + kBars;
    return kMain > kEpil ? kMain : kEpil;
}

template <int BM, int BN, int BK, int WM, int WN, int Stages, int MinBlocksPerSm, bool Fp32NormW>
__launch_bounds__(((BM / WM) * (BN / WN) + 1) * 32, MinBlocksPerSm) __global__
    void context_kv_bf16_tma_kernel(const __grid_constant__ KvMatTmaDescs descs,
                                    const __grid_constant__ KvMatBatchDev batch,
                                    const std::int32_t* __restrict__ positions,
                                    const std::int32_t* __restrict__ cu_seqlens,
                                    const std::int32_t* __restrict__ counts,
                                    float* __restrict__ scratch, int num_seqs, int width,
                                    int max_count, int total_tasks, bool is_ragged, int h_dim,
                                    int head_dim, int kv_rows, int m_tiles, int n_tiles,
                                    int group_n, bool store_v_as_f16, KeyTransform norm) {
    constexpr int kWarpsM       = BM / WM;
    constexpr int kWarpsN       = BN / WN;
    constexpr int kComputeWarps = kWarpsM * kWarpsN;
    constexpr int kTotalWarps   = kComputeWarps + 1;
    constexpr int MT            = WM / 16;
    constexpr int NT            = WN / 8;
    constexpr int KSUB          = BK / 16;
    constexpr std::uint32_t kTxBytes =
        static_cast<std::uint32_t>((BM + BN) * BK * sizeof(__nv_bfloat16));
    static_assert(BK == 64 && Stages >= 2);

    // L2-aware N-slab zig-zag rasterization across all (layer, K/V, m_tile):
    // keeps the active X slab (55% L2 for partial heads, 70% for fused full heads) resident across
    // all weight tiles while consecutive n_tile CTAs share each W tile in L2, and zig-zagging tm
    // preserves boundary W tiles.
    const int linear_tile = static_cast<int>(blockIdx.x);
    const int total_m     = m_tiles * (2 * batch.num_layers);
    const int tiles_per_g = group_n * total_m;
    const int g_id        = linear_tile / tiles_per_g;
    const int first_n     = g_id * group_n;
    const int g_n         = min(group_n, n_tiles - first_n);
    const int in_g        = linear_tile - g_id * tiles_per_g;
    const int tm_raw      = in_g / g_n;
    const int tm          = (g_id & 1) ? (total_m - 1 - tm_raw) : tm_raw;
    const int n_tile      = first_n + (in_g % g_n);
    const int z_val       = tm / m_tiles;
    const int m_tile      = tm - z_val * m_tiles;
    const int ly_idx      = z_val >> 1;
    const bool is_v       = (z_val & 1) != 0;
    const auto& ly   = batch.layers[ly_idx];

    const int row_begin = m_tile * BM;
    const int tok_begin = n_tile * BN;
    const int live_toks = min(BN, total_tasks - tok_begin);
    if (live_toks <= 0) { return; }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* sm_w_base = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* sm_x_base = sm_w_base + Stages * BM * BK;
    auto* full_bar  = reinterpret_cast<std::uint64_t*>(sm_x_base + Stages * BN * BK);
    auto* empty_bar = full_bar + Stages;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            kvmat_mbar_init(&full_bar[s], 1U);
            kvmat_mbar_init(&empty_bar[s], static_cast<std::uint32_t>(kComputeWarps));
        }
        kvmat_mbar_fence_init();
    }
    __syncthreads();

    const int num_kt = h_dim / BK;
    float acc[MT][NT][4]{};

    if (warp == 0) {
        // Producer warp: lane 0 drives all 2D TMA loads
        if (lane == 0) {
            const CUtensorMap* w_map = &descs.w_maps[z_val];
            const CUtensorMap* x_map = &descs.x_map;
            int st                   = 0;
            std::uint32_t e_phase    = 0U;
#pragma unroll 1
            for (int kt = 0; kt < num_kt; ++kt) {
                if (kt >= Stages) { kvmat_mbar_wait(&empty_bar[st], e_phase); }
                kvmat_mbar_arrive_tx(&full_bar[st], kTxBytes);
                const int k_base = kt * BK;
                kvmat_tma_load_2d(sm_w_base + st * BM * BK, w_map, k_base, row_begin, &full_bar[st]);
                kvmat_tma_load_2d(sm_x_base + st * BN * BK, x_map, k_base, tok_begin, &full_bar[st]);
                if (++st == Stages) {
                    st = 0;
                    if (kt >= Stages) { e_phase ^= 1U; }
                }
            }
        }
    } else {
        // Pure Tensor Core consumers (warps 1..kComputeWarps)
        const int cw       = warp - 1;
        const int wm       = cw / kWarpsN;
        const int wn       = cw - wm * kWarpsN;
        const int a_mat    = lane >> 3;
        const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
        const int a_coloff = (a_mat >> 1) << 3;
        const int b_row    = lane & 7;
        const int b_coloff = ((lane >> 3) & 1) << 3;

        int st                = 0;
        std::uint32_t f_phase = 0U;
#pragma unroll 1
        for (int kt = 0; kt < num_kt; ++kt) {
            kvmat_mbar_wait(&full_bar[st], f_phase);
            const auto* sw = sm_w_base + st * BM * BK;
            const auto* sx = sm_x_base + st * BN * BK;

            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            auto load_frags = [&](int slot, int ks) {
                const int k_sub = ks * 16;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int r = wm * WM + mi * 16 + a_rowoff;
                    kvmat_ldmatrix_x4(
                        a_frag[slot][mi][0], a_frag[slot][mi][1], a_frag[slot][mi][2],
                        a_frag[slot][mi][3],
                        common::smem_addr(
                            &sw[r * BK + common::swizzle_xor_64(r, k_sub + a_coloff)]));
                }
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int n = wn * WN + ni * 8 + b_row;
                    kvmat_ldmatrix_x2(
                        b_frag[slot][ni][0], b_frag[slot][ni][1],
                        common::smem_addr(
                            &sx[n * BK + common::swizzle_xor_64(n, k_sub + b_coloff)]));
                }
            };

            load_frags(0, 0);
#pragma unroll
            for (int ks = 0; ks < KSUB; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < KSUB) { load_frags(slot ^ 1, ks + 1); }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        kvmat_mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                       acc[mi][ni][3], a_frag[slot][mi][0], a_frag[slot][mi][1],
                                       a_frag[slot][mi][2], a_frag[slot][mi][3],
                                       b_frag[slot][ni][0], b_frag[slot][ni][1]);
                    }
                }
            }
            if (lane == 0) { kvmat_mbar_arrive(&empty_bar[st]); }
            if (++st == Stages) {
                st = 0;
                f_phase ^= 1U;
            }
        }
    }

    // Coalesced epilogue using ALL kTotalWarps warps!
    constexpr int kBnSub = BN < 64 ? BN : 64;
    constexpr int kPitch = BM + 4; // Separate the four token pairs across shared banks.
    auto* sm_out         = reinterpret_cast<float*>(smem_raw);
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const bool aligned_v_head =
        (is_v && (head_dim >= BM) && ((head_dim % BM) == 0) && (row_begin + BM <= kv_rows));
    const int fixed_head = aligned_v_head ? (row_begin / head_dim) : 0;
    const int fixed_d0   = aligned_v_head ? (row_begin - fixed_head * head_dim) : 0;
    const std::size_t scratch_plane_base = static_cast<std::size_t>(ly_idx) *
                                           static_cast<std::size_t>(total_tasks) *
                                           static_cast<std::size_t>(kv_rows);

#pragma unroll
    for (int tp = 0; tp < BN; tp += kBnSub) {
        const int sub_live = min(kBnSub, live_toks - tp);
        if (sub_live <= 0) { break; }
        __syncthreads();
        if (warp > 0) {
            const int cw = warp - 1;
            const int wm = cw / kWarpsN;
            const int wn = cw - wm * kWarpsN;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int lr0 = wm * WM + mi * 16 + gid;
                const int lr1 = lr0 + 8;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int lt0 = wn * WN + ni * 8 + 2 * lid;
                    if (lt0 >= tp && lt0 < tp + kBnSub) {
                        const int tloc                = lt0 - tp;
                        sm_out[tloc * kPitch + lr0]       = acc[mi][ni][0];
                        sm_out[tloc * kPitch + lr1]       = acc[mi][ni][2];
                        sm_out[(tloc + 1) * kPitch + lr0] = acc[mi][ni][1];
                        sm_out[(tloc + 1) * kPitch + lr1] = acc[mi][ni][3];
                    }
                }
            }
        }
        __syncthreads();

        if (BM != 128 && tp + kBnSub >= live_toks && tid == 0) {
            ninfer::pdl::trigger_dependents();
        }

        for (int lt = warp; lt < sub_live; lt += kTotalWarps) {
            const int local_t = tp + lt;
            int tok = -1, pos = -1;
            std::uint64_t rec = context::kInvalidByteOffset;
            kvmat_resolve_task(tok_begin + local_t, total_tasks, num_seqs, width, max_count,
                               is_ragged, positions, cu_seqlens, counts, ly.dst_offs, tok, pos,
                               rec);
            if (tok < 0) { continue; }
            const float* src_row = sm_out + lt * kPitch;
            if (is_v) {
                if (aligned_v_head) {
                    for (int r = lane * 2; r < BM; r += 64) {
                        kvmat_store_v_pair(ly, rec, pos, fixed_head, fixed_d0 + r, head_dim,
                                           store_v_as_f16, src_row[r], src_row[r + 1]);
                    }
                } else {
                    for (int r = lane; r < BM; r += 32) {
                        const int gr = row_begin + r;
                        if (gr < kv_rows) {
                            const int head = gr / head_dim;
                            kvmat_store_v_scalar(ly, rec, pos, head, gr - head * head_dim, head_dim,
                                                 store_v_as_f16, src_row[r]);
                        }
                    }
                }
                continue;
            }
            if constexpr (BM == 128) {
                // The tile covers one complete head. Normalize directly from
                // the transpose buffer, avoiding an FP32 global round trip.
                const auto x   = common::load_vec<float4>(src_row + 4 * lane);
                const float sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
                kvmat_publish_key<Fp32NormW>(ly, rec, pos, static_cast<unsigned>(pos) % ly.capacity,
                                             m_tile, 128, src_row, sq, norm.rotary_dim, norm.eps,
                                             norm.log_theta, norm.attn_scale, norm.inv_freq,
                                             norm.interleaved, norm.unit_offset);
                continue;
            }
            float* dst =
                scratch + scratch_plane_base +
                static_cast<std::size_t>(tok_begin + local_t) * static_cast<std::size_t>(kv_rows) +
                static_cast<std::size_t>(row_begin);
            if (row_begin + BM <= kv_rows && ((BM & 3) == 0) && ((row_begin & 3) == 0)) {
                for (int r4 = lane; r4 < (BM >> 2); r4 += 32) {
                    const float4 v = common::load_vec<float4>(src_row + (r4 << 2));
                    common::store_vec(dst + (r4 << 2), v);
                }
            } else {
                for (int r = lane; r < BM; r += 32) {
                    if (row_begin + r < kv_rows) { dst[r] = src_row[r]; }
                }
            }
        }
    }
}

// ============================================================================
// PDL-Chained Post Kernel: Per-Head FP32 RMSNorm + RoPE -> Cyclic BF16 K
// ============================================================================
template <bool Fp32NormW, bool SplitK>
__launch_bounds__(256) __global__ void context_kv_post_kernel(
    const float* scratch, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ cu_seqlens, const std::int32_t* __restrict__ counts,
    const __grid_constant__ KvMatBatchDev batch, int num_seqs, int width, int max_count,
    int total_tasks, bool is_ragged, int head_dim, int hkv, int rotary_dim, float eps,
    float log_theta, float attn_scale, const float* __restrict__ inv_freq, bool interleaved,
    bool unit_offset, bool store_v_as_f16, int sk_count) {
    const int task   = static_cast<int>(blockIdx.x);
    const int y_val  = static_cast<int>(blockIdx.y);
    const int ly_idx = SplitK ? (y_val >> 1) : y_val;
    const bool is_v  = SplitK ? ((y_val & 1) != 0) : false;
    const auto& ly   = batch.layers[ly_idx];

    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int kWarps = static_cast<int>(blockDim.x) >> 5;

    int tok = -1, pos = -1;
    std::uint64_t rec_off = context::kInvalidByteOffset;
    kvmat_resolve_task(task, total_tasks, num_seqs, width, max_count, is_ragged, positions,
                       cu_seqlens, counts, ly.dst_offs, tok, pos, rec_off);
    if (tok < 0) { return; }

    ninfer::pdl::wait_for_dependencies();

    const int kv_rows         = hkv * head_dim;
    const std::size_t plane_n = static_cast<std::size_t>(batch.num_layers) *
                                static_cast<std::size_t>(total_tasks) *
                                static_cast<std::size_t>(kv_rows);
    const std::size_t tok_off = (static_cast<std::size_t>(ly_idx) * total_tasks + task) *
                                static_cast<std::size_t>(kv_rows);
    const std::uint32_t slot  = static_cast<std::uint32_t>(pos) % ly.capacity;

    if constexpr (SplitK) {
        if (is_v) {
            for (int head = warp; head < hkv; head += kWarps) {
                const std::size_t head_off = tok_off + static_cast<std::size_t>(head) * head_dim;
                for (int d = lane; d < head_dim; d += 32) {
                    float sum = 0.0F;
                    for (int s = 0; s < sk_count; ++s) {
                        sum += scratch[static_cast<std::size_t>(s * 2 + 1) * plane_n + head_off + d];
                    }
                    kvmat_store_v_scalar(ly, rec_off, pos, head, d, head_dim, store_v_as_f16, sum);
                }
            }
            return;
        }
    }

    extern __shared__ float sm_k_all[]; // [kWarps][head_dim]
    float* sm_k = sm_k_all + static_cast<std::size_t>(warp) * head_dim;

    for (int head = warp; head < hkv; head += kWarps) {
        const std::size_t head_off = tok_off + static_cast<std::size_t>(head) * head_dim;
        float sum_sq               = 0.0F;
        if constexpr (SplitK) {
            for (int d = lane; d < head_dim; d += 32) {
                float v = 0.0F;
                for (int s = 0; s < sk_count; ++s) {
                    v += scratch[static_cast<std::size_t>(s * 2) * plane_n + head_off + d];
                }
                sm_k[d] = v;
                sum_sq  = fmaf(v, v, sum_sq);
            }
        } else {
            const float* src = scratch + head_off;
            if ((head_dim & 3) == 0) {
                for (int d4 = lane; d4 < (head_dim >> 2); d4 += 32) {
                    const float4 v = common::load_vec<float4>(src + (d4 << 2));
                    common::store_vec(sm_k + (d4 << 2), v);
                    sum_sq =
                        fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
                }
            } else {
                for (int d = lane; d < head_dim; d += 32) {
                    const float v = src[d];
                    sm_k[d]       = v;
                    sum_sq        = fmaf(v, v, sum_sq);
                }
            }
        }
        __syncwarp();
        kvmat_publish_key<Fp32NormW>(ly, rec_off, pos, slot, head, head_dim, sm_k, sum_sq,
                                     rotary_dim, eps, log_theta, attn_scale, inv_freq, interleaved,
                                     unit_offset);
        __syncwarp();
    }
}

// ============================================================================
// Physics-driven multi-layer fast launcher
// ============================================================================
template <QType QT, bool Fp32NormW>
void launch_fast_batch(const __nv_bfloat16* ctx_ptr, const std::int32_t* positions_ptr,
                       const std::int32_t* cu_seqlens_ptr, const std::int32_t* counts_ptr,
                       const KvMatBatchDev& batch, float* scratch, std::size_t scratch_bytes,
                       int num_seqs, int width, int max_count, int total_tasks, bool is_ragged,
                       int h_dim, int head_dim, int hkv, int rotary_dim, float eps, float log_theta,
                       float attn_scale, const float* inv_freq_ptr, bool interleaved,
                       bool unit_offset, bool store_v_as_f16, int sm_count, int dev, cudaStream_t stream) {
    const int kv_rows        = hkv * head_dim;
    const int num_layers     = batch.num_layers;
    const int total_rows     = 2 * num_layers * kv_rows;
    const bool contiguous    = is_ragged || (width == max_count);
    const int post_warps     = std::min(hkv, 8);
    const std::size_t post_smem =
        static_cast<std::size_t>(post_warps) * static_cast<std::size_t>(head_dim) * sizeof(float);

    auto launch_post = [&](int sk) {
        if (sk > 1) {
            const pdl::LaunchConfig cfg{
                dim3(static_cast<unsigned>(total_tasks), static_cast<unsigned>(2 * num_layers)),
                dim3(static_cast<unsigned>(post_warps * 32)), post_smem, stream};
            CUDA_CHECK(pdl::launch_dependent(
                cfg, context_kv_post_kernel<Fp32NormW, true>, scratch, positions_ptr,
                cu_seqlens_ptr, counts_ptr, batch, num_seqs, width, max_count, total_tasks,
                is_ragged, head_dim, hkv, rotary_dim, eps, log_theta, attn_scale, inv_freq_ptr,
                interleaved, unit_offset, store_v_as_f16, sk));
        } else {
            const pdl::LaunchConfig cfg{
                dim3(static_cast<unsigned>(total_tasks), static_cast<unsigned>(num_layers)),
                dim3(static_cast<unsigned>(post_warps * 32)), post_smem, stream};
            CUDA_CHECK(pdl::launch_dependent(
                cfg, context_kv_post_kernel<Fp32NormW, false>, scratch, positions_ptr,
                cu_seqlens_ptr, counts_ptr, batch, num_seqs, width, max_count, total_tasks,
                is_ragged, head_dim, hkv, rotary_dim, eps, log_theta, attn_scale, inv_freq_ptr,
                interleaved, unit_offset, store_v_as_f16, 1));
        }
    };

    // Regime 1: Pure memory-bound SIMT multi-token GEMV (T = 1..4)
    if (total_tasks <= 4 && (h_dim & 15) == 0) {
        const bool use_r2 = (total_rows / 4) < sm_count;
        auto go_gemv      = [&]<int MT, int Rows>() {
            const dim3 g(static_cast<unsigned>(common::div_up(kv_rows, Rows)),
                         static_cast<unsigned>(2 * num_layers));
            context_kv_gemv_kernel<QT, MT, Rows><<<g, 128, 0, stream>>>(
                ctx_ptr, positions_ptr, cu_seqlens_ptr, counts_ptr, batch, scratch, num_seqs, width,
                max_count, total_tasks, is_ragged, h_dim, head_dim, kv_rows, store_v_as_f16);
            CUDA_CHECK(cudaGetLastError());
        };
        if (total_tasks == 1) {
            if (use_r2) go_gemv.template operator()<1, 2>();
            else go_gemv.template operator()<1, 4>();
        } else if (total_tasks == 2) {
            if (use_r2) go_gemv.template operator()<2, 2>();
            else go_gemv.template operator()<2, 4>();
        } else {
            if (use_r2) go_gemv.template operator()<4, 2>();
            else go_gemv.template operator()<4, 4>();
        }
        launch_post(1);
        return;
    }

    // Keep short BF16 contexts on adjacent token tiles of each weight panel.
    const bool short_panels =
        sm_count <= 64 && total_tasks <= 128 && (h_dim & 255) == 0 && kv_rows >= 256;

    // Regime 3 (BF16 warp-specialized TMA GEMM)
    if constexpr (QT == QType::BF16) {
        if (contiguous && !short_panels && total_tasks >= (sm_count <= 64 ? 65 : 128) &&
            (h_dim & 63) == 0) {
            const auto tma_fn = resolve_tma_encode_fn();
            if (tma_fn != nullptr) {
                auto try_tma = [&]<int BM, int BN, int WM, int WN, int Stages, int MinBlk>() -> bool {
                    constexpr bool norm_fp32 = BM == 128 && Fp32NormW;
                    constexpr auto kfn =
                        context_kv_bf16_tma_kernel<BM, BN, 64, WM, WN, Stages, MinBlk, norm_fp32>;
                    if (!kvmat_tma_binary_supported(dev, reinterpret_cast<const void*>(kfn))) {
                        return false;
                    }
                    KvMatTmaDescs descs{};
                    if (!encode_bf16_tma_2d(tma_fn, &descs.x_map, ctx_ptr, total_tasks, h_dim, BN,
                                            64)) {
                        return false;
                    }
                    for (int l = 0; l < num_layers; ++l) {
                        if (!encode_bf16_tma_2d(tma_fn, &descs.w_maps[2 * l],
                                                batch.layers[l].wk_qdata, kv_rows, h_dim, BM, 64) ||
                            !encode_bf16_tma_2d(tma_fn, &descs.w_maps[2 * l + 1],
                                                batch.layers[l].wv_qdata, kv_rows, h_dim, BM, 64)) {
                            return false;
                        }
                    }
                    constexpr int kThreads = ((BM / WM) * (BN / WN) + 1) * 32;
                    constexpr int kSmem    = kvmat_tma_shared_bytes<BM, BN, 64, Stages>();
                    const int mt           = common::div_up(kv_rows, BM);
                    const int nt           = common::div_up(total_tasks, BN);
                    const std::size_t x_tile_bytes =
                        static_cast<std::size_t>(BN) * static_cast<std::size_t>(h_dim) * 2U;
                    const std::size_t l2_budget =
                        (common::target_chip_profile(dev).l2_bytes * (BM == 128 ? 70U : 55U)) /
                        100U;
                    const int target_gn = std::max(
                        4, static_cast<int>(l2_budget / std::max<std::size_t>(x_tile_bytes, 1U)));
                    const int group_n = std::min(nt, target_gn);
                    const dim3 g(static_cast<unsigned>(mt * nt * 2 * num_layers));
                    const int sm = common::prepare_shared<kSmem, kfn, true>(dev);
                    kfn<<<g, kThreads, sm, stream>>>(
                        descs, batch, positions_ptr, cu_seqlens_ptr, counts_ptr, scratch, num_seqs,
                        width, max_count, total_tasks, is_ragged, h_dim, head_dim, kv_rows, mt, nt,
                        group_n, store_v_as_f16,
                        KeyTransform{rotary_dim, eps, log_theta, attn_scale, inv_freq_ptr,
                                     interleaved, unit_offset});
                    CUDA_CHECK(cudaGetLastError());
                    if constexpr (BM != 128) { launch_post(1); }
                    return true;
                };
                const int ctas_64x128 =
                    common::div_up(kv_rows, 64) * common::div_up(total_tasks, 128) * 2 * num_layers;
                const int ctas_64x64 =
                    common::div_up(kv_rows, 64) * common::div_up(total_tasks, 64) * 2 * num_layers;
                if (sm_count <= 64 && total_tasks > 512 && head_dim == 128 &&
                    try_tma.template operator()<128, 128, 32, 32, 2, 1>()) {
                    return;
                }
                if (total_tasks >= 256 && ctas_64x128 >= sm_count) {
                    if (try_tma.template operator()<64, 128, 32, 32, 3, 1>()) { return; }
                } else if (ctas_64x64 >= sm_count) {
                    if (try_tma.template operator()<64, 64, 32, 16, 3, 2>()) { return; }
                } else {
                    if (try_tma.template operator()<32, 64, 16, 32, 3, 2>()) { return; }
                }
            }
        }
    }

    // Regime 2 & 3: Pipelined cp.async Tensor Core MMA (T >= 5)
    auto go_mma = [&]<int BM, int BN, int BK, int WM, int WN, int Stages, int MinBlk = 2>(int sk) {
        constexpr int kThreads = (BM / WM) * (BN / WN) * 32;
        constexpr int kSmem    = kvmat_mma_shared_bytes<QT, BM, BN, BK, Stages>();
        const unsigned gx      = static_cast<unsigned>(common::div_up(kv_rows, BM));
        const unsigned gy      = static_cast<unsigned>(common::div_up(total_tasks, BN));
        auto dispatch_ctx = [&]<bool Split, bool Contig>() {
            constexpr bool token_fast = kTokenFast<BM, BN, BK>;
            const dim3 g(token_fast ? gy : gx, token_fast ? gx : gy,
                         static_cast<unsigned>(2 * num_layers * (Split ? sk : 1)));
            constexpr auto kfn =
                context_kv_proj_mma_kernel<QT, BM, BN, BK, WM, WN, Stages, Split, Contig, MinBlk>;
            const int sm = common::prepare_shared<kSmem, kfn, true>(dev);
            kfn<<<g, kThreads, sm, stream>>>(ctx_ptr, positions_ptr, cu_seqlens_ptr, counts_ptr,
                                             batch, scratch, num_seqs, width, max_count,
                                             total_tasks, is_ragged, h_dim, head_dim, kv_rows,
                                             Split ? sk : 1, store_v_as_f16);
            CUDA_CHECK(cudaGetLastError());
        };
        if (sk > 1) {
            if (contiguous) dispatch_ctx.template operator()<true, true>();
            else dispatch_ctx.template operator()<true, false>();
        } else {
            if (contiguous) dispatch_ctx.template operator()<false, true>();
            else dispatch_ctx.template operator()<false, false>();
        }
        launch_post(sk);
    };

    const std::size_t one_kv_plane_bytes = static_cast<std::size_t>(num_layers) *
                                           static_cast<std::size_t>(total_tasks) *
                                           static_cast<std::size_t>(kv_rows) * sizeof(float);
    auto can_splitk = [&](int sk, int bk) -> bool {
        return (sk > 1) && ((h_dim / bk) >= sk * 2) &&
               (scratch_bytes >= static_cast<std::size_t>(sk * 2) * one_kv_plane_bytes);
    };

    // Longer K stages amortize synchronization while the projections
    // stream the weights once for a short context.
    if constexpr (QT == QType::BF16) {
        if (short_panels) {
            if (total_tasks <= 32) {
                go_mma.template operator()<16, 16, 256, 16, 8, 2, 2>(1);
            } else if (total_tasks <= 64) {
                go_mma.template operator()<32, 16, 256, 16, 8, 2, 1>(1);
            } else {
                go_mma.template operator()<32, 32, 128, 16, 16, 2, 1>(1);
            }
            return;
        }
    }

    if (total_tasks <= 16 && (h_dim & 127) == 0) {
        constexpr int kSt   = (QT == QType::BF16) ? 3 : 2;
        const int base_ctas = common::div_up(kv_rows, 16) * 2 * num_layers;
        int sk              = 1;
        if (base_ctas < sm_count && can_splitk(2, 128)) { sk = 2; }
        go_mma.template operator()<16, 16, 128, 16, 8, kSt, 4>(sk);
    } else if (total_tasks <= 32 && (h_dim & 127) == 0) {
        constexpr int kSt   = (QT == QType::BF16) ? 3 : 2;
        const int base_ctas = common::div_up(kv_rows, 16) * 2 * num_layers;
        int sk              = 1;
        if (base_ctas < sm_count && can_splitk(2, 128)) { sk = 2; }
        go_mma.template operator()<16, 32, 128, 16, 8, kSt, 2>(sk);
    } else if (total_tasks <= 64) {
        constexpr int kSt = (QT == QType::BF16) ? 3 : 2;
        const int ctas_32 = common::div_up(kv_rows, 32) * 2 * num_layers;
        if (ctas_32 >= sm_count) {
            go_mma.template operator()<32, 64, 64, 16, 32, kSt, 2>(1);
        } else {
            const int ctas_16 = common::div_up(kv_rows, 16) * 2 * num_layers;
            int sk            = 1;
            if (ctas_16 < sm_count && can_splitk(2, 64)) { sk = 2; }
            go_mma.template operator()<16, 64, 64, 16, 16, kSt, 2>(sk);
        }
    } else {
        const int ctas_64x128 =
            common::div_up(kv_rows, 64) * common::div_up(total_tasks, 128) * 2 * num_layers;
        const int ctas_64x64 =
            common::div_up(kv_rows, 64) * common::div_up(total_tasks, 64) * 2 * num_layers;
        if (total_tasks >= 256 && ctas_64x128 >= sm_count) {
            go_mma.template operator()<64, 128, 64, 32, 32, 2, 2>(1);
        } else if (ctas_64x64 >= sm_count) {
            constexpr int kSt = (QT == QType::BF16) ? 3 : 2;
            go_mma.template operator()<64, 64, 64, 32, 16, kSt, 2>(1);
        } else {
            constexpr int kSt = (QT == QType::BF16) ? 3 : 2;
            go_mma.template operator()<32, 64, 64, 16, 32, kSt, 2>(1);
        }
    }
}

} // namespace ninfer::ops::kv_mat_detail
