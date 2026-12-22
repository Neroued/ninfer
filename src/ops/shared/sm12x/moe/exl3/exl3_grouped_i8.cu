#include "cuda_bridge.h"
#include "shared/sm12x/moe/exl3/launch.h"

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/exl3/exl3_codec.cuh"
#include "shared/sm12x/moe/exl3/exl3_fwht.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {
namespace {

using namespace exl3;

// Row trailer layout for pre-transformed per-row INT8 activations:
//   bytes [0 .. K-1]   : int8_t codes[K]   (K % 128 == 0, 16-byte aligned)
//   bytes [K .. K+3]   : float scale       (amax / 127.0f)
//   bytes [K+4 .. K+7] : float xsum        (scale * sum_k(codes[k]))
//   bytes [K+8 .. K+15]: padding to 16 bytes
struct S8RowMeta {
    float scale;
    float xsum;
};

__device__ __forceinline__ const S8RowMeta* s8_row_meta(const std::byte* base, int row,
                                                        std::int64_t row_stride, int k_dim) {
    return reinterpret_cast<const S8RowMeta*>(base + static_cast<std::int64_t>(row) * row_stride +
                                              k_dim);
}

__device__ __forceinline__ S8RowMeta* s8_row_meta_mut(std::byte* base, int row,
                                                      std::int64_t row_stride, int k_dim) {
    return reinterpret_cast<S8RowMeta*>(base + static_cast<std::int64_t>(row) * row_stride + k_dim);
}

// ============================================================================
// Multi-bucket Pre-transform X -> (X_w1_s8, X_w3_s8) ONCE per assignment inside L2 chunk!
// Covers all buckets in [b_lo, b_hi] simultaneously in ONE launch per chunk!
// ============================================================================
__global__ __launch_bounds__(256, 3) void exl3_pretransform_x_s8_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, GroupedRoutingBuffers grp, int b_lo, int b_hi,
    std::int32_t p_beg, std::int32_t p_end, std::byte* __restrict__ x_w1_buf,
    std::byte* __restrict__ x_w3_buf, std::int32_t row_stride, std::int32_t hidden,
    bool cache_in_smem) {
    extern __shared__ __align__(16) __half s_dyn[];
    __shared__ float s_amax1[8];
    __shared__ float s_amax3[8];
    __shared__ int s_qsum1[8];
    __shared__ int s_qsum3[8];

    const int tid               = static_cast<int>(threadIdx.x);
    const int warp              = tid >> 5;
    const int lane              = tid & 31;
    const std::int32_t k_blocks = hidden >> 7;

    __half* sH1 = s_dyn;
    __half* sH3 = s_dyn + hidden;

    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (int b = b_lo; b <= b_hi; ++b) {
        const std::int32_t j_off = grp.meta[4 + 2 * b];
        const std::int32_t j_cnt = grp.meta[5 + 2 * b];
        for (std::int32_t j = 0; j < j_cnt; ++j) {
            const std::int32_t job = j_off + j;
            const std::int32_t p0  = grp.job_starts[job];
            if (p0 < p_beg || p0 >= p_end) { continue; }
            const std::int32_t cols = grp.job_counts[job];
            const std::int32_t exp  = grp.job_experts[job];

            while (next_target >= seen && next_target < seen + cols) {
                const std::int32_t c  = next_target - seen;
                const std::int32_t lp = (p0 + c) - p_beg;
                const auto w1         = resolve_expert_matrix(gate_bank, exp);
                const auto w3         = resolve_expert_matrix(up_bank, exp);

                if (!w1.valid || !w3.valid) {
                    if (tid == 0) {
                        *s8_row_meta_mut(x_w1_buf, lp, row_stride, hidden) = {0.0F, 0.0F};
                        *s8_row_meta_mut(x_w3_buf, lp, row_stride, hidden) = {0.0F, 0.0F};
                    }
                    next_target += static_cast<std::int32_t>(gridDim.x);
                    continue;
                }

                const std::int32_t tok = grp.sorted_tokens[p0 + c];
                const __nv_bfloat16* x_row =
                    x + static_cast<std::int64_t>(tok) * static_cast<std::int64_t>(hidden);
                const auto* suh1 = reinterpret_cast<const __half*>(w1.high);
                const auto* suh3 = reinterpret_cast<const __half*>(w3.high);

                float amax1 = 0.0F;
                float amax3 = 0.0F;
                for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 xb   = common::load_vec<uint2>(x_row + k0);
                    const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                    const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

                    float s1[4], s3[4];
                    load_suh_scaled4(suh1 + kb * 128, lane, s1);
                    load_suh_scaled4(suh3 + kb * 128, lane, s3);

                    float v1[4] = {x01.x * s1[0], x01.y * s1[1], x23.x * s1[2], x23.y * s1[3]};
                    fwht_128_contig_unnorm(v1, lane);
                    amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])),
                                               fmaxf(fabsf(v1[2]), fabsf(v1[3]))));

                    float v3[4] = {x01.x * s3[0], x01.y * s3[1], x23.x * s3[2], x23.y * s3[3]};
                    fwht_128_contig_unnorm(v3, lane);
                    amax3 = fmaxf(amax3, fmaxf(fmaxf(fabsf(v3[0]), fabsf(v3[1])),
                                               fmaxf(fabsf(v3[2]), fabsf(v3[3]))));

                    if (cache_in_smem) {
                        const __half2 h1a = __floats2half2_rn(v1[0], v1[1]);
                        const __half2 h1b = __floats2half2_rn(v1[2], v1[3]);
                        uint2 p1;
                        p1.x = *reinterpret_cast<const unsigned*>(&h1a);
                        p1.y = *reinterpret_cast<const unsigned*>(&h1b);
                        common::store_vec(sH1 + k0, p1);

                        const __half2 h3a = __floats2half2_rn(v3[0], v3[1]);
                        const __half2 h3b = __floats2half2_rn(v3[2], v3[3]);
                        uint2 p3;
                        p3.x = *reinterpret_cast<const unsigned*>(&h3a);
                        p3.y = *reinterpret_cast<const unsigned*>(&h3b);
                        common::store_vec(sH3 + k0, p3);
                    }
                }

                amax1 = common::warp_max(amax1);
                amax3 = common::warp_max(amax3);
                if (lane == 0) {
                    s_amax1[warp] = amax1;
                    s_amax3[warp] = amax3;
                }
                __syncthreads();

                float row_amax1 = 0.0F;
                float row_amax3 = 0.0F;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    row_amax1 = fmaxf(row_amax1, s_amax1[w]);
                    row_amax3 = fmaxf(row_amax3, s_amax3[w]);
                }
                const float sc1  = row_amax1 * (1.0F / 127.0F);
                const float inv1 = (row_amax1 > 0.0F) ? (127.0F / row_amax1) : 0.0F;
                const float sc3  = row_amax3 * (1.0F / 127.0F);
                const float inv3 = (row_amax3 > 0.0F) ? (127.0F / row_amax3) : 0.0F;

                auto* dst1 = reinterpret_cast<std::int8_t*>(
                    x_w1_buf + static_cast<std::int64_t>(lp) * row_stride);
                auto* dst3 = reinterpret_cast<std::int8_t*>(
                    x_w3_buf + static_cast<std::int64_t>(lp) * row_stride);

                int qsum1 = 0;
                int qsum3 = 0;

                auto pack_store4 = [](const float (&v)[4], float inv, std::int8_t* dst) -> int {
                    const int q0 = __float2int_rn(v[0] * inv);
                    const int q1 = __float2int_rn(v[1] * inv);
                    const int q2 = __float2int_rn(v[2] * inv);
                    const int q3 = __float2int_rn(v[3] * inv);
                    const std::uint32_t packed =
                        (static_cast<std::uint32_t>(q0) & 0xFFU) |
                        ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8) |
                        ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16) |
                        ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24);
                    common::store_vec(dst, packed);
                    return (q0 + q1) + (q2 + q3);
                };

                if (cache_in_smem) {
                    for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                        const int k0      = kb * 128 + lane * 4;
                        const uint2 p1    = common::load_vec<uint2>(sH1 + k0);
                        const float2 f1a  = __half22float2(common::half2_from_bits(p1.x));
                        const float2 f1b  = __half22float2(common::half2_from_bits(p1.y));
                        const float v1[4] = {f1a.x, f1a.y, f1b.x, f1b.y};
                        qsum1 += pack_store4(v1, inv1, dst1 + k0);

                        const uint2 p3    = common::load_vec<uint2>(sH3 + k0);
                        const float2 f3a  = __half22float2(common::half2_from_bits(p3.x));
                        const float2 f3b  = __half22float2(common::half2_from_bits(p3.y));
                        const float v3[4] = {f3a.x, f3a.y, f3b.x, f3b.y};
                        qsum3 += pack_store4(v3, inv3, dst3 + k0);
                    }
                } else {
                    for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                        const int k0     = kb * 128 + lane * 4;
                        const uint2 xb   = common::load_vec<uint2>(x_row + k0);
                        const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                        const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

                        float s1[4], s3[4];
                        load_suh_scaled4(suh1 + kb * 128, lane, s1);
                        load_suh_scaled4(suh3 + kb * 128, lane, s3);

                        float v1[4] = {x01.x * s1[0], x01.y * s1[1], x23.x * s1[2], x23.y * s1[3]};
                        fwht_128_contig_unnorm(v1, lane);
                        qsum1 += pack_store4(v1, inv1, dst1 + k0);

                        float v3[4] = {x01.x * s3[0], x01.y * s3[1], x23.x * s3[2], x23.y * s3[3]};
                        fwht_128_contig_unnorm(v3, lane);
                        qsum3 += pack_store4(v3, inv3, dst3 + k0);
                    }
                }

                qsum1 = common::warp_sum(qsum1);
                qsum3 = common::warp_sum(qsum3);
                if (lane == 0) {
                    s_qsum1[warp] = qsum1;
                    s_qsum3[warp] = qsum3;
                }
                __syncthreads();

                if (tid == 0) {
                    int tot1 = 0;
                    int tot3 = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        tot1 += s_qsum1[w];
                        tot3 += s_qsum3[w];
                    }
                    *s8_row_meta_mut(x_w1_buf, lp, row_stride, hidden) = {
                        sc1, static_cast<float>(tot1) * sc1};
                    *s8_row_meta_mut(x_w3_buf, lp, row_stride, hidden) = {
                        sc3, static_cast<float>(tot3) * sc3};
                }
                __syncthreads();

                next_target += static_cast<std::int32_t>(gridDim.x);
            }
            seen += cols;
        }
    }
}

// ============================================================================
// Multi-bucket In-place FP16 mid_had[p, 0..I-1] -> per-row INT8 mid_s8 + {scale, xsum}
// Operates in ONE launch across all INT8 buckets [b_lo, b_hi]! Zero extra workspace!
// ============================================================================
__global__ __launch_bounds__(128, 6) void exl3_quantize_mid_row_s8_kernel(
    __half* __restrict__ mid_had, GroupedRoutingBuffers grp, int b_lo, int b_hi,
    std::int32_t intermediate) {
    extern __shared__ __align__(16) __half sMid[];
    __shared__ float s_amax[4];
    __shared__ int s_qsum[4];

    const int tid                = static_cast<int>(threadIdx.x);
    const int warp               = tid >> 5;
    const int lane               = tid & 31;
    const std::int32_t k_blocks  = intermediate >> 7;
    const std::int64_t row_bytes = static_cast<std::int64_t>(intermediate) * sizeof(__half);

    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (int b = b_lo; b <= b_hi; ++b) {
        const std::int32_t j_off = grp.meta[4 + 2 * b];
        const std::int32_t j_cnt = grp.meta[5 + 2 * b];
        for (std::int32_t j = 0; j < j_cnt; ++j) {
            const std::int32_t job  = j_off + j;
            const std::int32_t p0   = grp.job_starts[job];
            const std::int32_t cols = grp.job_counts[job];

            while (next_target >= seen && next_target < seen + cols) {
                const std::int32_t p = p0 + (next_target - seen);
                __half* row_h        = mid_had + static_cast<std::int64_t>(p) * intermediate;

                float amax = 0.0F;
                for (std::int32_t kb = warp; kb < k_blocks; kb += 4) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 pk   = common::load_vec<uint2>(row_h + k0);
                    common::store_vec(sMid + k0, pk);
                    const float2 f01 = __half22float2(common::half2_from_bits(pk.x));
                    const float2 f23 = __half22float2(common::half2_from_bits(pk.y));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)),
                                             fmaxf(fabsf(f23.x), fabsf(f23.y))));
                }
                amax = common::warp_max(amax);
                if (lane == 0) { s_amax[warp] = amax; }
                __syncthreads();

                const float row_amax =
                    fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
                const float sc  = row_amax * (1.0F / 127.0F);
                const float inv = (row_amax > 0.0F) ? (127.0F / row_amax) : 0.0F;

                auto* row_bytes_ptr = reinterpret_cast<std::byte*>(row_h);
                auto* dst_s8        = reinterpret_cast<std::int8_t*>(row_bytes_ptr);

                int qsum = 0;
                for (std::int32_t kb = warp; kb < k_blocks; kb += 4) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 pk   = common::load_vec<uint2>(sMid + k0);
                    const float2 f01 = __half22float2(common::half2_from_bits(pk.x));
                    const float2 f23 = __half22float2(common::half2_from_bits(pk.y));
                    const int q0     = __float2int_rn(f01.x * inv);
                    const int q1     = __float2int_rn(f01.y * inv);
                    const int q2     = __float2int_rn(f23.x * inv);
                    const int q3     = __float2int_rn(f23.y * inv);
                    const std::uint32_t packed =
                        (static_cast<std::uint32_t>(q0) & 0xFFU) |
                        ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8) |
                        ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16) |
                        ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24);
                    common::store_vec(dst_s8 + k0, packed);
                    qsum += (q0 + q1) + (q2 + q3);
                }
                qsum = common::warp_sum(qsum);
                if (lane == 0) { s_qsum[warp] = qsum; }
                __syncthreads();

                if (tid == 0) {
                    const int tot = (s_qsum[0] + s_qsum[1]) + (s_qsum[2] + s_qsum[3]);
                    *s8_row_meta_mut(row_bytes_ptr, 0, row_bytes, intermediate) = {
                        sc, static_cast<float>(tot) * sc};
                }
                __syncthreads();

                next_target += static_cast<std::int32_t>(gridDim.x);
            }
            seen += cols;
        }
    }
}

// ============================================================================
// Parameterized High-Throughput Warp-Shared INT8 TC GateUp Kernel (TileM in {64, 128}, N=128):
//   - TileM = 64  : 4 N-warps x 2 M-warps (32N x 32M/warp, 32 acc regs, 28 KiB SMEM -> 3 CTAs/SM!)
//   - TileM = 128 : 2 N-warps x 4 M-warps (64N x 32M/warp, 64 acc regs, 48 KiB SMEM -> 2 CTAs/SM!)
//   - 1-Quad-Ahead (K=64) QuadTileBatch weight prefetch hides full cold DRAM latency!
//   - Streaming=true (ld.global.cs) for single-job experts keeps X_s8 100% L2-resident!
//   - Streaming=false (__ldg) for multi-job hot experts reuses weights in L2!
// ============================================================================
template <int TileM>
struct Exl3I8GateUpSmem {
    __align__(16) std::int8_t sX[2][TileM * 32];   // 4 KB (M=64) or 8 KB (M=128)
    __align__(16) std::int8_t sW[2][128 * 32];     // 8 KB -> sX + sW = 12 KB (M=64) / 16 KB (M=128)
    __align__(16) __nv_bfloat16 sGate[TileM * 128]; // 16 KB (M=64) or 32 KB (M=128)
};

template <int Bits, bool NMajor, int TileM, bool Streaming>
__global__ __launch_bounds__(256, (TileM == 64 && NMajor) ? 3 : 2) void exl3_grouped_i8_gate_up_kernel(
    const std::byte* __restrict__ x_w1_buf, const std::byte* __restrict__ x_w3_buf,
    std::int32_t row_stride, ExpertMatrixDeviceView gate_bank, ExpertMatrixDeviceView up_bank,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, std::int32_t p_beg,
    std::int32_t p_end, MoeActivationSpec act, __half* __restrict__ mid_had, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kWarps      = 8;
    constexpr int kMWarps     = TileM / 32;        // 2 (M=64) or 4 (M=128)
    constexpr int kNWarps     = kWarps / kMWarps;  // 4 (M=64) or 2 (M=128)
    constexpr int kNTilesWarp = 8 / kNWarps;       // 2 (M=64) or 4 (M=128)
    constexpr int kMTilesWarp = 4;                 // 32 cols/warp always
    constexpr int kEpiCols    = (TileM == 64) ? 16 : 32; // fits in sX+sW: 8KB<=12KB / 16KB==16KB
    constexpr int kEpiMTiles  = kEpiCols / 8;      // 2 (M=64) or 4 (M=128)
    constexpr int kEpiBatches = TileM / kEpiCols;  // 4 always

    auto& smem = *reinterpret_cast<Exl3I8GateUpSmem<TileM>*>(
        common::shared_storage<sizeof(Exl3I8GateUpSmem<TileM>)>());

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int wn        = (kMWarps == 2) ? (warp >> 1) : (warp >> 2);
    const int wm        = (kMWarps == 2) ? (warp & 1) : (warp & 3);
    const int gid       = lane >> 2;
    const int lid       = lane & 3;

    const int a_m_idx = lane >> 3;
    const int a_r_off = (lane & 7) + ((a_m_idx & 1) << 3);
    const int a_c_off = (a_m_idx >> 1) << 4;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) << 4;

    const std::int32_t num_jobs = grp.select_jobs();
    const std::int32_t i_blks   = intermediate >> 7;
    const std::int32_t n_tiles  = intermediate >> 4;
    const std::int32_t k_tiles  = hidden >> 4;
    const std::int32_t k_quads  = hidden >> 6; // K / 64 (>= 2 since H % 128 == 0)

    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (std::int32_t job = 0; job < num_jobs; ++job) {
        const std::int32_t p0 = grp.job_starts[job];
        if (p0 < p_beg || p0 >= p_end) { continue; }

        while (next_target >= seen && next_target < seen + i_blks) {
            const std::int32_t i_blk = next_target - seen;
            const std::int32_t exp   = grp.job_experts[job];
            const std::int32_t cols  = grp.job_counts[job];
            const std::int32_t i0    = i_blk * 128;
            const std::int32_t lp0   = p0 - p_beg;

            if (!resolve_expert_matrix(gate_bank, exp).valid ||
                !resolve_expert_matrix(up_bank, exp).valid ||
                !resolve_expert_matrix(down_bank, exp).valid) {
                const uint2 z = make_uint2(0U, 0U);
                for (int c = warp; c < cols; c += kWarps) {
                    common::store_vec(
                        mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4,
                        z);
                }
                __syncthreads();
                next_target += static_cast<std::int32_t>(gridDim.x);
                continue;
            }

            const int w_nt = i_blk * 8 + warp;

            auto run_gemm = [&](const std::byte* x_buf, const std::byte* codes,
                                int (&acc)[kNTilesWarp][kMTilesWarp][4]) {
#pragma unroll
                for (int ni = 0; ni < kNTilesWarp; ++ni) {
#pragma unroll
                    for (int mi = 0; mi < kMTilesWarp; ++mi) {
                        acc[ni][mi][0] = 0;
                        acc[ni][mi][1] = 0;
                        acc[ni][mi][2] = 0;
                        acc[ni][mi][3] = 0;
                    }
                }

                const int cp_r               = tid >> 1;
                const int cp_c               = (tid & 1) << 4;
                const bool cp_part           = (TileM == 128) || (cp_r < TileM);
                const int safe_cp_r          = (cp_r < cols) ? cp_r : 0;
                const int cp_valid_bytes     = (cp_r < cols) ? 16 : 0;
                const std::byte* x_job_base  =
                    x_buf + static_cast<std::int64_t>(lp0) * static_cast<std::int64_t>(row_stride);
                const std::int32_t cp_row_off = safe_cp_r * row_stride;

                auto issue_cp_x = [&](int stage, int ks) {
                    if (cp_part) {
                        common::cp_async_zfill<16, Cache::ca>(
                            smem.sX[stage] + cp_r * 32 + swz_s8_32(cp_r, cp_c),
                            x_job_base + cp_row_off + ks * 32 + cp_c, cp_valid_bytes);
                    }
                    common::cp_commit();
                };

                const B3LanePlan b3 = B3LanePlan::make(lane);

                auto decode_half_to_smem =
                    [&](int stage, const QuadTileBatch<Bits, NMajor, Streaming, true>& qb,
                        int half) {
                        std::uint32_t c0[8], c1[8];
                        if (half == 0) {
                            qb.template extract<0>(lane, b3, c0);
                            qb.template extract<1>(lane, b3, c1);
                        } else {
                            qb.template extract<2>(lane, b3, c0);
                            qb.template extract<3>(lane, b3, c1);
                        }
                        codes_to_sw_s8(c0, lane, warp * 16, 0, smem.sW[stage]);
                        codes_to_sw_s8(c1, lane, warp * 16, 16, smem.sW[stage]);
                    };

                auto compute_stage = [&](int stage) {
                    unsigned b[kMTilesWarp][2];
#pragma unroll
                    for (int mi = 0; mi < kMTilesWarp; ++mi) {
                        const int br = wm * 32 + mi * 8 + b_r_off;
                        common::ldmatrix_x2(
                            b[mi][0], b[mi][1],
                            common::smem_addr(smem.sX[stage] + br * 32 + swz_s8_32(br, b_c_off)));
                    }
#pragma unroll
                    for (int ni = 0; ni < kNTilesWarp; ++ni) {
                        const int ar = wn * (kNTilesWarp * 16) + ni * 16 + a_r_off;
                        unsigned a0, a1, a2, a3;
                        common::ldmatrix_x4(
                            a0, a1, a2, a3,
                            common::smem_addr(smem.sW[stage] + ar * 32 + swz_s8_32(ar, a_c_off)));
#pragma unroll
                        for (int mi = 0; mi < kMTilesWarp; ++mi) {
                            common::mma_s8(acc[ni][mi][0], acc[ni][mi][1], acc[ni][mi][2],
                                           acc[ni][mi][3], a0, a1, a2, a3, b[mi][0], b[mi][1]);
                        }
                    }
                };

                // Prologue: load first quad (kt=0..3), issue sX[0], decode kt=0..1 -> sW[0]
                QuadTileBatch<Bits, NMajor, Streaming, true> cur_q, nxt_q;
                cur_q.load(codes, w_nt, 0, n_tiles, k_tiles, lane);
                issue_cp_x(0, 0);
                decode_half_to_smem(0, cur_q, 0);
                common::cp_wait<0>();
                __syncthreads();

#pragma unroll 1
                for (int kq = 0; kq < k_quads; ++kq) {
                    const bool has_next_q = (kq + 1 < k_quads);

                    // Step A (stage 0 -> 1): issue sX[1] + prefetch ENTIRE nxt_q (64K ahead!)
                    issue_cp_x(1, kq * 2 + 1);
                    if (has_next_q) {
                        nxt_q.load(codes, w_nt, (kq + 1) * 4, n_tiles, k_tiles, lane);
                    }
                    compute_stage(0);
                    decode_half_to_smem(1, cur_q, 1);
                    common::cp_wait<0>();
                    __syncthreads();

                    // Step B (stage 1 -> 0): issue next sX[0], compute stage 1, decode nxt_q[0..1]
                    if (has_next_q) { issue_cp_x(0, (kq + 1) * 2); }
                    compute_stage(1);
                    if (has_next_q) {
                        cur_q = nxt_q;
                        decode_half_to_smem(0, cur_q, 0);
                        common::cp_wait<0>();
                        __syncthreads();
                    }
                }
                __syncthreads();
            };

            int acc[kNTilesWarp][kMTilesWarp][4];
            auto* sTmp      = reinterpret_cast<float*>(smem.sX); // >= kEpiCols * 128 floats!
            const float s_k = kMul1Int8Scale * kInvSqrt128;

            auto dump_quarter = [&](const std::byte* x_buf, int q, int c_base, int c_cnt) {
                const int target_wm = (TileM == 64) ? (q >> 1) : q;
                const int mi_beg    = (TileM == 64) ? ((q & 1) * 2) : 0;
                if (wm == target_wm) {
#pragma unroll
                    for (int lmi = 0; lmi < kEpiMTiles; ++lmi) {
                        const int mi  = mi_beg + lmi;
                        const int lc0 = lmi * 8 + 2 * lid;
                        const int lc1 = lc0 + 1;
                        const float sc0 =
                            (lc0 < c_cnt)
                                ? s8_row_meta(x_buf, lp0 + c_base + lc0, row_stride, hidden)->scale
                                : 0.0F;
                        const float sc1 =
                            (lc1 < c_cnt)
                                ? s8_row_meta(x_buf, lp0 + c_base + lc1, row_stride, hidden)->scale
                                : 0.0F;
#pragma unroll
                        for (int ni = 0; ni < kNTilesWarp; ++ni) {
                            const int r0 = wn * (kNTilesWarp * 16) + ni * 16 + gid;
                            const int r1 = r0 + 8;
                            if (lc0 < c_cnt) {
                                sTmp[lc0 * 128 + swz_out_f32(lc0, r0)] =
                                    static_cast<float>(acc[ni][mi][0]) * sc0;
                                sTmp[lc0 * 128 + swz_out_f32(lc0, r1)] =
                                    static_cast<float>(acc[ni][mi][2]) * sc0;
                            }
                            if (lc1 < c_cnt) {
                                sTmp[lc1 * 128 + swz_out_f32(lc1, r0)] =
                                    static_cast<float>(acc[ni][mi][1]) * sc1;
                                sTmp[lc1 * 128 + swz_out_f32(lc1, r1)] =
                                    static_cast<float>(acc[ni][mi][3]) * sc1;
                            }
                        }
                    }
                }
            };

            // ---- Pass 0: w1 (gate) -> sGate; Pass 1: w3 (up) + Act + FWHT(w2.suh) -> mid_had ----
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const std::byte* x_buf = (pass == 0) ? x_w1_buf : x_w3_buf;
                const auto w_cur = resolve_expert_matrix((pass == 0) ? gate_bank : up_bank, exp);
                run_gemm(x_buf, w_cur.codes, acc);

                const uint2 svb   = common::load_vec<uint2>(
                    reinterpret_cast<const __half*>(w_cur.scales) + i0 + lane * 4);
                const float2 sv01 = __half22float2(common::half2_from_bits(svb.x));
                const float2 sv23 = __half22float2(common::half2_from_bits(svb.y));
                const float sv[4] = {sv01.x, sv01.y, sv23.x, sv23.y};

                float u2[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                if (pass == 1) {
                    const auto w2_epi = resolve_expert_matrix(down_bank, exp);
                    const uint2 u2b   = common::load_vec<uint2>(
                        reinterpret_cast<const __half*>(w2_epi.high) + i0 + lane * 4);
                    const float2 u201 = __half22float2(common::half2_from_bits(u2b.x));
                    const float2 u223 = __half22float2(common::half2_from_bits(u2b.y));
                    u2[0]             = u201.x * kInvSqrt128;
                    u2[1]             = u201.y * kInvSqrt128;
                    u2[2]             = u223.x * kInvSqrt128;
                    u2[3]             = u223.y * kInvSqrt128;
                }

#pragma unroll
                for (int q = 0; q < kEpiBatches; ++q) {
                    const int c_base = q * kEpiCols;
                    if (c_base >= cols) { break; }
                    const int c_cnt = min(kEpiCols, cols - c_base);

                    dump_quarter(x_buf, q, c_base, c_cnt);
                    __syncthreads();

                    for (int lc = warp; lc < c_cnt; lc += kWarps) {
                        const int c     = c_base + lc;
                        const float4 z4 =
                            common::load_vec<float4>(sTmp + lc * 128 + swz_out_f32(lc, lane * 4));
                        float v[4] = {z4.x, z4.y, z4.z, z4.w};
                        fwht_128_contig_unnorm(v, lane);
                        const float xsum =
                            s8_row_meta(x_buf, lp0 + c, row_stride, hidden)->xsum;
                        const float bias0 =
                            (lane == 0) ? (kSqrt128 * kMul1Int8Bias * xsum) : 0.0F;

                        const float y0 = fmaf(v[0], s_k, bias0) * sv[0];
                        const float y1 = (v[1] * s_k) * sv[1];
                        const float y2 = (v[2] * s_k) * sv[2];
                        const float y3 = (v[3] * s_k) * sv[3];

                        if (pass == 0) {
                            const __nv_bfloat162 g01 = __floats2bfloat162_rn(y0, y1);
                            const __nv_bfloat162 g23 = __floats2bfloat162_rn(y2, y3);
                            uint2 gp;
                            gp.x = *reinterpret_cast<const unsigned*>(&g01);
                            gp.y = *reinterpret_cast<const unsigned*>(&g23);
                            common::store_vec(smem.sGate + c * 128 + lane * 4, gp);
                        } else {
                            const uint2 gp =
                                common::load_vec<uint2>(smem.sGate + c * 128 + lane * 4);
                            const float2 g01 = common::bf16x2_bits_to_float2(gp.x);
                            const float2 g23 = common::bf16x2_bits_to_float2(gp.y);

                            float m[4];
                            m[0] = eval_exl3_activation(act, g01.x, y0) * u2[0];
                            m[1] = eval_exl3_activation(act, g01.y, y1) * u2[1];
                            m[2] = eval_exl3_activation(act, g23.x, y2) * u2[2];
                            m[3] = eval_exl3_activation(act, g23.y, y3) * u2[3];
                            fwht_128_contig_unnorm(m, lane);

                            const __half2 h01 = __floats2half2_rn(m[0], m[1]);
                            const __half2 h23 = __floats2half2_rn(m[2], m[3]);
                            uint2 packed;
                            packed.x = *reinterpret_cast<const unsigned*>(&h01);
                            packed.y = *reinterpret_cast<const unsigned*>(&h23);
                            common::store_vec(
                                mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 +
                                    lane * 4,
                                packed);
                        }
                    }
                    __syncthreads();
                }
            }

            next_target += static_cast<std::int32_t>(gridDim.x);
        }
        seen += i_blks;
    }
}

// ============================================================================
// Parameterized Warp-Shared INT8 TC Down Kernel (TileM in {64, 128}, N=128):
//   - 1-Quad-Ahead (K=64) QuadTileBatch weight prefetch + cp.async.ca.16 zfill!
//   - TileM = 64  : 12 KiB SMEM, 3 CTAs/SM (50% occupancy), 0 spills!
//   - TileM = 128 : 16 KiB SMEM, 2 CTAs/SM, 0 spills!
// ============================================================================
template <int TileM>
struct Exl3I8DownSmem {
    __align__(16) std::int8_t sX[2][TileM * 32]; // 4 KB (M=64) or 8 KB (M=128)
    __align__(16) std::int8_t sW[2][128 * 32];   // 8 KB -> total 12 KB / 16 KB
};

template <int Bits, bool NMajor, int TileM, bool Streaming>
__global__ __launch_bounds__(256, (TileM == 64 && !NMajor) ? 3 : 2) void exl3_grouped_i8_down_kernel(
    const std::byte* __restrict__ mid_s8, ExpertMatrixDeviceView down_bank,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t row_window) {
    constexpr int kWarps      = 8;
    constexpr int kMWarps     = TileM / 32;
    constexpr int kNWarps     = kWarps / kMWarps;
    constexpr int kNTilesWarp = 8 / kNWarps;
    constexpr int kMTilesWarp = 4;
    constexpr int kEpiCols    = (TileM == 64) ? 16 : 32;
    constexpr int kEpiMTiles  = kEpiCols / 8;
    constexpr int kEpiBatches = TileM / kEpiCols;

    auto& smem = *reinterpret_cast<Exl3I8DownSmem<TileM>*>(
        common::shared_storage<sizeof(Exl3I8DownSmem<TileM>)>());

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int wn        = (kMWarps == 2) ? (warp >> 1) : (warp >> 2);
    const int wm        = (kMWarps == 2) ? (warp & 1) : (warp & 3);
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const int a_m_idx = lane >> 3;
    const int a_r_off = (lane & 7) + ((a_m_idx & 1) << 3);
    const int a_c_off = (a_m_idx >> 1) << 4;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) << 4;

    const int cp_r     = tid >> 1;
    const int cp_c     = (tid & 1) << 4;
    const bool cp_part = (TileM == 128) || (cp_r < TileM);

    const std::int32_t num_jobs   = grp.select_jobs();
    const std::int32_t h_blks     = hidden >> 7;
    const std::int32_t n_tiles    = hidden >> 4;
    const std::int32_t k_tiles    = intermediate >> 4;
    const std::int32_t k_quads    = intermediate >> 6;
    const std::int32_t total      = num_jobs * h_blks;
    const std::int64_t row_stride = static_cast<std::int64_t>(intermediate) * sizeof(__half);

    const std::int32_t full_wins =
        (row_window > 0 && row_window < h_blks) ? (h_blks / row_window) : 0;
    const std::int32_t full_tasks = full_wins * row_window * num_jobs;

    for (std::int32_t work = static_cast<std::int32_t>(blockIdx.x); work < total;
         work += static_cast<std::int32_t>(gridDim.x)) {
        std::int32_t job   = 0;
        std::int32_t h_blk = 0;
        if (full_wins > 0) {
            if (work < full_tasks) {
                const std::int32_t w_sz  = num_jobs * row_window;
                const std::int32_t w_idx = work / w_sz;
                const std::int32_t rem   = work - w_idx * w_sz;
                job                      = rem / row_window;
                h_blk                    = w_idx * row_window + (rem - job * row_window);
            } else {
                const std::int32_t rem    = work - full_tasks;
                const std::int32_t last_w = h_blks - full_wins * row_window;
                job                       = rem / last_w;
                h_blk                     = full_wins * row_window + (rem - job * last_w);
            }
        } else {
            job   = work / h_blks;
            h_blk = work - job * h_blks;
        }

        const std::int32_t exp  = grp.job_experts[job];
        const std::int32_t p0   = grp.job_starts[job];
        const std::int32_t cols = grp.job_counts[job];

        const auto mat = resolve_expert_matrix(down_bank, exp);
        if (!mat.valid) { continue; }

        const int w_nt = h_blk * 8 + warp;
        int acc[kNTilesWarp][kMTilesWarp][4];
#pragma unroll
        for (int ni = 0; ni < kNTilesWarp; ++ni) {
#pragma unroll
            for (int mi = 0; mi < kMTilesWarp; ++mi) {
                acc[ni][mi][0] = 0;
                acc[ni][mi][1] = 0;
                acc[ni][mi][2] = 0;
                acc[ni][mi][3] = 0;
            }
        }

        const std::byte* x_job_base = mid_s8 + static_cast<std::int64_t>(p0) * row_stride;
        const int safe_cp_r         = (cp_r < cols) ? cp_r : 0;
        const int cp_valid_bytes    = (cp_r < cols) ? 16 : 0;
        const std::int64_t cp_row_off = static_cast<std::int64_t>(safe_cp_r) * row_stride;

        auto issue_cp_x = [&](int stage, int ks) {
            if (cp_part) {
                common::cp_async_zfill<16, Cache::ca>(
                    smem.sX[stage] + cp_r * 32 + swz_s8_32(cp_r, cp_c),
                    x_job_base + cp_row_off + ks * 32 + cp_c, cp_valid_bytes);
            }
            common::cp_commit();
        };

        auto decode_half_to_smem =
            [&](int stage, const QuadTileBatch<Bits, NMajor, Streaming, true>& qb, int half) {
                std::uint32_t c0[8], c1[8];
                if (half == 0) {
                    qb.template extract<0>(lane, b3, c0);
                    qb.template extract<1>(lane, b3, c1);
                } else {
                    qb.template extract<2>(lane, b3, c0);
                    qb.template extract<3>(lane, b3, c1);
                }
                codes_to_sw_s8(c0, lane, warp * 16, 0, smem.sW[stage]);
                codes_to_sw_s8(c1, lane, warp * 16, 16, smem.sW[stage]);
            };

        auto compute_stage = [&](int stage) {
            unsigned b[kMTilesWarp][2];
#pragma unroll
            for (int mi = 0; mi < kMTilesWarp; ++mi) {
                const int br = wm * 32 + mi * 8 + b_r_off;
                common::ldmatrix_x2(
                    b[mi][0], b[mi][1],
                    common::smem_addr(smem.sX[stage] + br * 32 + swz_s8_32(br, b_c_off)));
            }
#pragma unroll
            for (int ni = 0; ni < kNTilesWarp; ++ni) {
                const int ar = wn * (kNTilesWarp * 16) + ni * 16 + a_r_off;
                unsigned a0, a1, a2, a3;
                common::ldmatrix_x4(
                    a0, a1, a2, a3,
                    common::smem_addr(smem.sW[stage] + ar * 32 + swz_s8_32(ar, a_c_off)));
#pragma unroll
                for (int mi = 0; mi < kMTilesWarp; ++mi) {
                    common::mma_s8(acc[ni][mi][0], acc[ni][mi][1], acc[ni][mi][2], acc[ni][mi][3],
                                   a0, a1, a2, a3, b[mi][0], b[mi][1]);
                }
            }
        };

        QuadTileBatch<Bits, NMajor, Streaming, true> cur_q, nxt_q;
        cur_q.load(mat.codes, w_nt, 0, n_tiles, k_tiles, lane);
        issue_cp_x(0, 0);
        decode_half_to_smem(0, cur_q, 0);
        common::cp_wait<0>();
        __syncthreads();

#pragma unroll 1
        for (int kq = 0; kq < k_quads; ++kq) {
            const bool has_next_q = (kq + 1 < k_quads);

            issue_cp_x(1, kq * 2 + 1);
            if (has_next_q) {
                nxt_q.load(mat.codes, w_nt, (kq + 1) * 4, n_tiles, k_tiles, lane);
            }
            compute_stage(0);
            decode_half_to_smem(1, cur_q, 1);
            common::cp_wait<0>();
            __syncthreads();

            if (has_next_q) { issue_cp_x(0, (kq + 1) * 2); }
            compute_stage(1);
            if (has_next_q) {
                cur_q = nxt_q;
                decode_half_to_smem(0, cur_q, 0);
                common::cp_wait<0>();
                __syncthreads();
            }
        }
        __syncthreads();

        auto* sTmp        = reinterpret_cast<float*>(smem.sX);
        const int h0      = h_blk * 128;
        const uint2 svb   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(mat.scales) + h0 + lane * 4);
        const float2 sv01 = __half22float2(common::half2_from_bits(svb.x));
        const float2 sv23 = __half22float2(common::half2_from_bits(svb.y));
        const float sv[4] = {sv01.x, sv01.y, sv23.x, sv23.y};
        const float s_k   = kMul1Int8Scale * kInvSqrt128;

#pragma unroll
        for (int q = 0; q < kEpiBatches; ++q) {
            const int c_base = q * kEpiCols;
            if (c_base >= cols) { break; }
            const int c_cnt = min(kEpiCols, cols - c_base);

            const int target_wm = (TileM == 64) ? (q >> 1) : q;
            const int mi_beg    = (TileM == 64) ? ((q & 1) * 2) : 0;
            if (wm == target_wm) {
#pragma unroll
                for (int lmi = 0; lmi < kEpiMTiles; ++lmi) {
                    const int mi  = mi_beg + lmi;
                    const int lc0 = lmi * 8 + 2 * lid;
                    const int lc1 = lc0 + 1;
                    const float sc0 =
                        (lc0 < c_cnt)
                            ? s8_row_meta(mid_s8, p0 + c_base + lc0, row_stride, intermediate)
                                  ->scale
                            : 0.0F;
                    const float sc1 =
                        (lc1 < c_cnt)
                            ? s8_row_meta(mid_s8, p0 + c_base + lc1, row_stride, intermediate)
                                  ->scale
                            : 0.0F;
#pragma unroll
                    for (int ni = 0; ni < kNTilesWarp; ++ni) {
                        const int r0 = wn * (kNTilesWarp * 16) + ni * 16 + gid;
                        const int r1 = r0 + 8;
                        if (lc0 < c_cnt) {
                            sTmp[lc0 * 128 + swz_out_f32(lc0, r0)] =
                                static_cast<float>(acc[ni][mi][0]) * sc0;
                            sTmp[lc0 * 128 + swz_out_f32(lc0, r1)] =
                                static_cast<float>(acc[ni][mi][2]) * sc0;
                        }
                        if (lc1 < c_cnt) {
                            sTmp[lc1 * 128 + swz_out_f32(lc1, r0)] =
                                static_cast<float>(acc[ni][mi][1]) * sc1;
                            sTmp[lc1 * 128 + swz_out_f32(lc1, r1)] =
                                static_cast<float>(acc[ni][mi][3]) * sc1;
                        }
                    }
                }
            }
            __syncthreads();

            for (int lc = warp; lc < c_cnt; lc += kWarps) {
                const int c     = c_base + lc;
                const float4 z4 =
                    common::load_vec<float4>(sTmp + lc * 128 + swz_out_f32(lc, lane * 4));
                float v[4] = {z4.x, z4.y, z4.z, z4.w};
                fwht_128_contig_unnorm(v, lane);

                const float xsum  = s8_row_meta(mid_s8, p0 + c, row_stride, intermediate)->xsum;
                const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Int8Bias * xsum) : 0.0F;
                const float rw    = grp.sorted_weights[p0 + c];
                const float o0    = fmaf(v[0], s_k, bias0) * sv[0] * rw;
                const float o1    = (v[1] * s_k) * sv[1] * rw;
                const float o2    = (v[2] * s_k) * sv[2] * rw;
                const float o3    = (v[3] * s_k) * sv[3] * rw;

                const std::int32_t tok = grp.sorted_tokens[p0 + c];
                red_global_add_v4(
                    routed_sum + static_cast<std::int64_t>(tok) * hidden + h0 + lane * 4, o0, o1,
                    o2, o3);
            }
            __syncthreads();
        }
    }
}

template <class Fn>
void dispatch_exl3_cfg(QType qt, QuantLayout layout, Fn&& fn) {
    const bool nmajor = (layout == QuantLayout::Exl3TileNMajor);
    if (qt == QType::EXL3_MUL1_B2) {
        if (nmajor) { fn.template operator()<2, true>(); }
        else { fn.template operator()<2, false>(); }
    } else if (qt == QType::EXL3_MUL1_B3) {
        if (nmajor) { fn.template operator()<3, true>(); }
        else { fn.template operator()<3, false>(); }
    } else {
        if (nmajor) { fn.template operator()<4, true>(); }
        else { fn.template operator()<4, false>(); }
    }
}

void launch_exl3_i8_gate_up_buckets(const __nv_bfloat16* x, std::int32_t tokens,
                                    const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                                    const GroupedRoutingBuffers& grp, const ExpertTiles& tiles,
                                    int b_lo, int b_hi, __half* mid_had, std::byte* stage_buf,
                                    std::size_t stage_bytes, int sm_count, std::size_t l2_bytes,
                                    int device_id, cudaStream_t stream) {
    const std::int32_t H          = spec.ffn.hidden;
    const std::int32_t I          = spec.ffn.intermediate;
    const std::int32_t A          = tokens * spec.top_k;
    const std::int32_t row_stride = H + 16; // 16-byte aligned (H % 128 == 0)

    // Determine active max bucket at this token count
    int active_hi = b_lo;
    for (int b = b_lo; b <= b_hi; ++b) {
        if (b == 0 || tokens > tiles.upper[b - 1]) { active_hi = b; }
    }
    const std::int32_t max_tile_m = tiles.columns[active_hi];
    const std::int32_t j_max      = std::min<std::int32_t>(max_tile_m, tokens);

    // Choose chunk size:
    // - Use full contiguous stage_bytes (up to 96 MiB) to minimize chunk count and tail waves:
    //   all i_blks of an expert execute concurrently on SMs, so live working set stays ~7 MiB in L2!
    std::size_t cap_bytes = stage_bytes;
    const std::size_t full_bytes =
        static_cast<std::size_t>(A) * 2U * static_cast<std::size_t>(row_stride);
    std::int32_t p_chunk          = A;
    std::size_t max_rows_per_proj = static_cast<std::size_t>(A);
    if (full_bytes > cap_bytes) {
        (void)l2_bytes;
        max_rows_per_proj = cap_bytes / (2U * static_cast<std::size_t>(row_stride));
        p_chunk = std::max<std::int32_t>(1, static_cast<std::int32_t>(max_rows_per_proj) - j_max);
    }

    const std::size_t half_bytes = max_rows_per_proj * static_cast<std::size_t>(row_stride);
    std::byte* x_w1_buf          = stage_buf;
    std::byte* x_w3_buf          = stage_buf + ((half_bytes + 15U) & ~std::size_t{15U});

    const bool cache_smem        = (static_cast<std::size_t>(H) * 4U <= 48U * 1024U);
    const std::size_t pre_smem_b = cache_smem ? (static_cast<std::size_t>(H) * 4U) : 0U;
    const int grid_pre           = std::max(1, sm_count * 4);
    const int grid_gemm64        = std::max(1, sm_count * 6);
    const int grid_gemm128       = std::max(1, sm_count * 4);

    for (std::int32_t p_beg = 0; p_beg < A; p_beg += p_chunk) {
        const std::int32_t p_end = std::min<std::int32_t>(A, p_beg + p_chunk);

        exl3_pretransform_x_s8_kernel<<<grid_pre, 256, pre_smem_b, stream>>>(
            x, bank.gate_up, bank.up, grp, b_lo, active_hi, p_beg, p_end, x_w1_buf, x_w3_buf,
            row_stride, H, cache_smem);
        CUDA_CHECK(cudaGetLastError());

        for (int b = b_lo; b <= active_hi; ++b) {
            GroupedRoutingBuffers bgrp = grp;
            bgrp.bucket                = b;
            const int tile_m           = tiles.columns[b];
            const bool is_streaming    = (b < 5); // b3/b4: 1 job/expert (stream!); b5: multi-job hot (cache!)

            dispatch_exl3_cfg(
                spec.ffn.gate_up_qtype, spec.ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
                    auto launch_one = [&]<int TM, bool Strm>() {
                        constexpr auto kKernel =
                            exl3_grouped_i8_gate_up_kernel<Bits, NMajor, TM, Strm>;
                        const int smem_b =
                            common::prepare_shared<sizeof(Exl3I8GateUpSmem<TM>), kKernel>(
                                device_id);
                        kKernel<<<(TM == 64 ? grid_gemm64 : grid_gemm128), 256, smem_b, stream>>>(
                            x_w1_buf, x_w3_buf, row_stride, bank.gate_up, bank.up, bank.down, bgrp,
                            p_beg, p_end, spec.ffn.activation, mid_had, H, I);
                    };
                    if (tile_m <= 64) {
                        if (is_streaming) { launch_one.template operator()<64, true>(); }
                        else { launch_one.template operator()<64, false>(); }
                    } else {
                        if (is_streaming) { launch_one.template operator()<128, true>(); }
                        else { launch_one.template operator()<128, false>(); }
                    }
                });
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void launch_exl3_i8_down_buckets(__half* mid_had, std::int32_t tokens,
                                 const ExpertBankDeviceView& bank, const GroupedRoutingBuffers& grp,
                                 const ExpertTiles& tiles, int b_lo, int b_hi,
                                 const MoeFfnSpec& ffn, float* routed_sum, int row_window,
                                 int sm_count, int device_id, cudaStream_t stream) {
    int active_hi = b_lo;
    for (int b = b_lo; b <= b_hi; ++b) {
        if (b == 0 || tokens > tiles.upper[b - 1]) { active_hi = b; }
    }
    const std::int32_t I   = ffn.intermediate;
    const int grid_q       = std::max(1, sm_count * 6);
    const std::size_t q_sm = static_cast<std::size_t>(I) * sizeof(__half);
    exl3_quantize_mid_row_s8_kernel<<<grid_q, 128, q_sm, stream>>>(mid_had, grp, b_lo, active_hi,
                                                                   I);
    CUDA_CHECK(cudaGetLastError());

    const int grid_dn = std::max(1, sm_count * 6);
    for (int b = b_lo; b <= active_hi; ++b) {
        GroupedRoutingBuffers bgrp = grp;
        bgrp.bucket                = b;
        const int tile_m           = tiles.columns[b];
        const bool is_streaming    = (b < 5);

        dispatch_exl3_cfg(ffn.down_qtype, ffn.down_layout, [&]<int Bits, bool NMajor>() {
            auto launch_one = [&]<int TM, bool Strm>() {
                constexpr auto kKernel = exl3_grouped_i8_down_kernel<Bits, NMajor, TM, Strm>;
                const int smem_b =
                    common::prepare_shared<sizeof(Exl3I8DownSmem<TM>), kKernel>(device_id);
                kKernel<<<grid_dn, 256, smem_b, stream>>>(
                    reinterpret_cast<const std::byte*>(mid_had), bank.down, bgrp, routed_sum,
                    ffn.hidden, I, row_window);
            };
            if (tile_m <= 64) {
                if (is_streaming) { launch_one.template operator()<64, true>(); }
                else { launch_one.template operator()<64, false>(); }
            } else {
                if (is_streaming) { launch_one.template operator()<128, true>(); }
                else { launch_one.template operator()<128, false>(); }
            }
        });
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void launch_exl3_routed_moe(const __nv_bfloat16* x, std::int32_t tokens,
                            const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                            const std::int32_t* route_ids, const float* route_weights,
                            DeviceSubset subset, DeviceValidity validity,
                            MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                            const float* shared_coeff, const void* residual, void* out,
                            DType out_dtype, MoeEpilogue epilogue, const Exl3MoeScratch& sc,
                            int sm_count, std::size_t l2_bytes, int device_id,
                            cudaEvent_t shared_ready, bool defer_finalize,
                            cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;

    // Choose row_window for Down projection so active routed_sum slice fits comfortably in L2
    // (<= 60% of L2) to eliminate L2-missing RMW atomicAdd storms at T=1024..4096.
    const std::size_t sum_bytes = static_cast<std::size_t>(tokens) * H * sizeof(float);
    const std::int32_t h_blks   = H >> 7;
    std::int32_t row_window     = h_blks;
    if (l2_bytes > 0U && sum_bytes > (l2_bytes / 2U)) {
        const std::size_t bytes_per_blk = static_cast<std::size_t>(tokens) * 128U * sizeof(float);
        const std::size_t max_blks =
            std::max<std::size_t>(1U, (l2_bytes * 3U / 5U) / std::max<std::size_t>(bytes_per_blk, 1U));
        row_window = static_cast<std::int32_t>(std::min<std::size_t>(max_blks, h_blks));
    }

    // Regime 1: Tiny-T Decode (T <= 8 and partial_gu available):
    // 16-row K-parallel GateUp + L2-resident Finalize + Double-Buffered Split-K Down.
    if (sc.partial_gu != nullptr) {
        launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, 8, subset,
                            validity, hit_counter, sc.grp, stream);
        launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);
        launch_exl3_small_t_gate_up(x, bank, sc.grp, spec.ffn, sc.partial_gu, sc.mid_had, sm_count,
                                    stream);
        launch_exl3_small_t_down(sc.mid_had, bank, sc.grp, spec.ffn, sc.routed_sum, sm_count,
                                 stream);
    } else {
        // Regime 2 & 3: Empirical GB10 2-Regime Per-Expert Bucketing!
        //   b0: m in [1, 8]     -> TileM=8   FP16 TC (fused single-pass w1+w3, KStage=4)
        //   b1: m in [9, 16]    -> TileM=16  FP16 TC (fused single-pass w1+w3, KStage=2)
        //   b2: m in [17, 32]   -> TileM=32  FP16 TC (fused single-pass w1+w3, KStage=1)
        //   b3: m in [33, 64]   -> TileM=64  INT8 TC (4x2 warps, 50% occ, streaming weights!)
        //   b4: m in [65, 128]  -> TileM=128 INT8 TC (2x4 warps, 1 weight read, streaming!)
        //   b5: m > 128         -> TileM=128 INT8 TC (2x4 warps, cached weights for hot experts!)
        const bool allow_gu_i8 = (spec.ffn.gate_up_policy != ActivationPolicy::A16Only);
        const bool allow_dn_i8 = (spec.ffn.down_policy != ActivationPolicy::A16Only) &&
                                 (static_cast<std::size_t>(spec.ffn.intermediate) * sizeof(__half) <=
                                  48U * 1024U);
        const bool use_tile128 = allow_gu_i8 && allow_dn_i8;
        // Empirically verified GB10 crossover: INT8 TC beats FP16 TC starting at m > 24!
        const ExpertTiles tiles =
            use_tile128 ? ExpertTiles{{8, 16, 24, 64, 128}, {8, 16, 32, 64, 128, 128}}
                        : ExpertTiles{{8, 16, 32, 48, 64}, {8, 16, 32, 64, 64, 64}};

        launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, 0, subset,
                            validity, hit_counter, sc.grp, stream);
        launch_expert_tiles(sc.grp, spec.experts, tiles, stream);

        std::byte* stage_buf =
            (sc.x_stage != nullptr && sc.x_stage_bytes >= sc.routed_sum_bytes)
                ? sc.x_stage
                : reinterpret_cast<std::byte*>(sc.routed_sum);
        const std::size_t stage_bytes =
            (sc.x_stage != nullptr && sc.x_stage_bytes >= sc.routed_sum_bytes)
                ? sc.x_stage_bytes
                : sc.routed_sum_bytes;

        // GateUp: FP16 TC on cold buckets (0..2 if allow_gu_i8 else 0..5), INT8 TC on 3..5
        const int f16_gu_end = allow_gu_i8 ? 3 : ExpertTiles::count;
        for (int b = 0; b < f16_gu_end; ++b) {
            if (b > 0 && tokens <= tiles.upper[b - 1]) { break; }
            GroupedRoutingBuffers bgrp = sc.grp;
            bgrp.bucket                = b;
            launch_exl3_grouped_f16_gate_up(x, bank, bgrp, spec.ffn, sc.mid_had, tiles.columns[b],
                                            sm_count, device_id, stream);
        }
        if (allow_gu_i8 && tokens > tiles.upper[2]) {
            launch_exl3_i8_gate_up_buckets(x, tokens, spec, bank, sc.grp, tiles, 3, 5, sc.mid_had,
                                           stage_buf, stage_bytes, sm_count, l2_bytes, device_id,
                                           stream);
        }

        // Zero routed_sum AFTER GateUp (so GateUp freely reuses routed_sum as X_s8 staging!)
        launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

        // Down: FP16 TC on cold buckets (0..2 if allow_dn_i8 else 0..5), INT8 TC on 3..5
        const int f16_dn_end = allow_dn_i8 ? 3 : ExpertTiles::count;
        for (int b = 0; b < f16_dn_end; ++b) {
            if (b > 0 && tokens <= tiles.upper[b - 1]) { break; }
            GroupedRoutingBuffers bgrp = sc.grp;
            bgrp.bucket                = b;
            launch_exl3_grouped_f16_down(sc.mid_had, bank, bgrp, spec.ffn, sc.routed_sum,
                                         tiles.columns[b], row_window, sm_count, device_id, stream);
        }
        if (allow_dn_i8 && tokens > tiles.upper[2]) {
            launch_exl3_i8_down_buckets(sc.mid_had, tokens, bank, sc.grp, tiles, 3, 5, spec.ffn,
                                        sc.routed_sum, row_window, sm_count, device_id, stream);
        }
    }

    if (!defer_finalize) {
        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
    }
}

} // namespace ninfer::ops::sm12x::moe
