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
// Helper: streaming 64-bit load of BF16 x[k0..k0+3] (L2 evict-first so x reads
// do NOT evict L2-resident x_w1_s8 / x_w3_s8 staging during pre-transform!).
// ============================================================================
__device__ __forceinline__ uint2 ld_uint2_cs(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ int pack_store_s8x4(const float (&v)[4], float inv, std::int8_t* dst) {
    const int q0 = __float2int_rn(v[0] * inv);
    const int q1 = __float2int_rn(v[1] * inv);
    const int q2 = __float2int_rn(v[2] * inv);
    const int q3 = __float2int_rn(v[3] * inv);
    const std::uint32_t packed =
        (static_cast<std::uint32_t>(q0) & 0xFFU) | ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8) |
        ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16) |
        ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24);
    common::store_vec(dst, packed);
    return (q0 + q1) + (q2 + q3);
}

// Fast 1-warp parallel row count across a bucket's jobs to skip empty r_beg chunks in ~3us!
__device__ __forceinline__ std::int32_t bucket_total_rows(const GroupedRoutingBuffers& grp,
                                                          std::int32_t num_jobs, int warp,
                                                          int lane, std::int32_t& s_total) {
    if (warp == 0) {
        std::int32_t sum = 0;
        for (std::int32_t j = lane; j < num_jobs; j += 32) { sum += grp.job_counts[j]; }
        sum = common::warp_sum(sum);
        if (lane == 0) { s_total = sum; }
    }
    __syncthreads();
    return s_total;
}

// ============================================================================
// Branch-Free Fused Pre-transform: X -> (X_w1_s8, X_w3_s8) at 4 CTAs/SM (66.7% occ, REG <= 64!).
// ============================================================================
__global__ __launch_bounds__(256, 4) void exl3_pretransform_x_s8_fused_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, GroupedRoutingBuffers grp, std::int32_t r_beg,
    std::int32_t r_end, std::byte* __restrict__ x_w1_buf, std::byte* __restrict__ x_w3_buf,
    std::int32_t row_stride, std::int32_t hidden, bool cache_in_smem) {
    const std::int32_t num_jobs = grp.select_jobs();
    if (num_jobs == 0) { return; }

    extern __shared__ __align__(16) __half s_dyn[];
    __shared__ float s_amax1[8];
    __shared__ float s_amax3[8];
    __shared__ int s_qsum1[8];
    __shared__ int s_qsum3[8];
    __shared__ std::int32_t s_total_rows;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (r_beg > 0 && r_beg >= bucket_total_rows(grp, num_jobs, warp, lane, s_total_rows)) {
        return;
    }

    const std::int32_t k_blocks = hidden >> 7;
    __half* sH1                 = s_dyn;
    __half* sH3                 = s_dyn + hidden;

    std::int32_t r0          = 0;
    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (std::int32_t job = 0; job < num_jobs; ++job) {
        const std::int32_t cols = grp.job_counts[job];
        const std::int32_t jr0  = r0;
        r0 += cols;
        if (jr0 < r_beg) { continue; }
        if (jr0 >= r_end) { break; }

        const std::int32_t p0  = grp.job_starts[job];
        const std::int32_t exp = grp.job_experts[job];

        while (next_target >= seen && next_target < seen + cols) {
            const std::int32_t c  = next_target - seen;
            const std::int32_t lp = (jr0 - r_beg) + c;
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
                const uint2 xb   = ld_uint2_cs(x_row + k0);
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
            if (cache_in_smem) {
                for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                    const int k0      = kb * 128 + lane * 4;
                    const uint2 p1    = common::load_vec<uint2>(sH1 + k0);
                    const float2 f1a  = __half22float2(common::half2_from_bits(p1.x));
                    const float2 f1b  = __half22float2(common::half2_from_bits(p1.y));
                    const float v1[4] = {f1a.x, f1a.y, f1b.x, f1b.y};
                    qsum1 += pack_store_s8x4(v1, inv1, dst1 + k0);

                    const uint2 p3    = common::load_vec<uint2>(sH3 + k0);
                    const float2 f3a  = __half22float2(common::half2_from_bits(p3.x));
                    const float2 f3b  = __half22float2(common::half2_from_bits(p3.y));
                    const float v3[4] = {f3a.x, f3a.y, f3b.x, f3b.y};
                    qsum3 += pack_store_s8x4(v3, inv3, dst3 + k0);
                }
            } else {
                for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 xb   = ld_uint2_cs(x_row + k0);
                    const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                    const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

                    float s1[4], s3[4];
                    load_suh_scaled4(suh1 + kb * 128, lane, s1);
                    load_suh_scaled4(suh3 + kb * 128, lane, s3);

                    float v1[4] = {x01.x * s1[0], x01.y * s1[1], x23.x * s1[2], x23.y * s1[3]};
                    fwht_128_contig_unnorm(v1, lane);
                    qsum1 += pack_store_s8x4(v1, inv1, dst1 + k0);

                    float v3[4] = {x01.x * s3[0], x01.y * s3[1], x23.x * s3[2], x23.y * s3[3]};
                    fwht_128_contig_unnorm(v3, lane);
                    qsum3 += pack_store_s8x4(v3, inv3, dst3 + k0);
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

// ============================================================================
// Branch-Free Multi-Bucket Single-Projection Pre-transform: X -> X_s8 at 4 CTAs/SM (66.7% occ!).
// Used when 1-proj fits in a single L2/workspace chunk (e.g., same m=256) or tiny-workspace
// fallback: scans b_lo..b_hi in ONE launch (zero per-empty-bucket pretransform launches!).
// ============================================================================
__global__ __launch_bounds__(256, 4) void exl3_pretransform_x_s8_one_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView proj_bank,
    GroupedRoutingBuffers grp, int b_lo, int b_hi, std::int32_t r_beg, std::int32_t r_end,
    std::byte* __restrict__ x_out_buf, std::int32_t row_stride, std::int32_t hidden,
    bool cache_in_smem, bool use_global_p) {
    extern __shared__ __align__(16) __half sH[];
    __shared__ float s_amax[8];
    __shared__ int s_qsum[8];

    const int tid               = static_cast<int>(threadIdx.x);
    const int warp              = tid >> 5;
    const int lane              = tid & 31;
    const std::int32_t k_blocks = hidden >> 7;
    std::int32_t seen           = 0;
    std::int32_t next_target    = static_cast<std::int32_t>(blockIdx.x);

    for (int b = b_lo; b <= b_hi; ++b) {
        const std::int32_t j_off = grp.meta[4 + 2 * b];
        const std::int32_t j_cnt = grp.meta[5 + 2 * b];
        std::int32_t r0          = 0;
        for (std::int32_t j = 0; j < j_cnt; ++j) {
            const std::int32_t job  = j_off + j;
            const std::int32_t cols = grp.job_counts[job];
            const std::int32_t p0   = grp.job_starts[job];
            const std::int32_t jr0  = r0;
            r0 += cols;
            if (!use_global_p) {
                if (jr0 < r_beg) { continue; }
                if (jr0 >= r_end) { break; }
            }
            const std::int32_t exp = grp.job_experts[job];

            while (next_target >= seen && next_target < seen + cols) {
                const std::int32_t c  = next_target - seen;
                const std::int32_t lp = (use_global_p ? p0 : (jr0 - r_beg)) + c;
                const auto w          = resolve_expert_matrix(proj_bank, exp);

                if (!w.valid) {
                    if (tid == 0) {
                        *s8_row_meta_mut(x_out_buf, lp, row_stride, hidden) = {0.0F, 0.0F};
                    }
                    next_target += static_cast<std::int32_t>(gridDim.x);
                    continue;
                }

                const std::int32_t tok = grp.sorted_tokens[p0 + c];
                const __nv_bfloat16* x_row =
                    x + static_cast<std::int64_t>(tok) * static_cast<std::int64_t>(hidden);
                const auto* suh = reinterpret_cast<const __half*>(w.high);

                float amax = 0.0F;
                for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 xb   = common::load_vec<uint2>(x_row + k0);
                    const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                    const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

                    float s[4];
                    load_suh_scaled4(suh + kb * 128, lane, s);
                    float v[4] = {x01.x * s[0], x01.y * s[1], x23.x * s[2], x23.y * s[3]};
                    fwht_128_contig_unnorm(v, lane);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                             fmaxf(fabsf(v[2]), fabsf(v[3]))));
                    if (cache_in_smem) {
                        const __half2 ha = __floats2half2_rn(v[0], v[1]);
                        const __half2 hb = __floats2half2_rn(v[2], v[3]);
                        uint2 p;
                        p.x = *reinterpret_cast<const unsigned*>(&ha);
                        p.y = *reinterpret_cast<const unsigned*>(&hb);
                        common::store_vec(sH + k0, p);
                    }
                }

                amax = common::warp_max(amax);
                if (lane == 0) { s_amax[warp] = amax; }
                __syncthreads();

                float row_amax = 0.0F;
#pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) { row_amax = fmaxf(row_amax, s_amax[w_i]); }
                const float sc  = row_amax * (1.0F / 127.0F);
                const float inv = (row_amax > 0.0F) ? (127.0F / row_amax) : 0.0F;

                auto* dst = reinterpret_cast<std::int8_t*>(
                    x_out_buf + static_cast<std::int64_t>(lp) * row_stride);

                int qsum = 0;
                if (cache_in_smem) {
                    for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                        const int k0     = kb * 128 + lane * 4;
                        const uint2 p    = common::load_vec<uint2>(sH + k0);
                        const float2 fa  = __half22float2(common::half2_from_bits(p.x));
                        const float2 fb  = __half22float2(common::half2_from_bits(p.y));
                        const float v[4] = {fa.x, fa.y, fb.x, fb.y};
                        qsum += pack_store_s8x4(v, inv, dst + k0);
                    }
                } else {
                    for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                        const int k0     = kb * 128 + lane * 4;
                        const uint2 xb   = common::load_vec<uint2>(x_row + k0);
                        const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                        const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

                        float s[4];
                        load_suh_scaled4(suh + kb * 128, lane, s);
                        float v[4] = {x01.x * s[0], x01.y * s[1], x23.x * s[2], x23.y * s[3]};
                        fwht_128_contig_unnorm(v, lane);
                        qsum += pack_store_s8x4(v, inv, dst + k0);
                    }
                }

                qsum = common::warp_sum(qsum);
                if (lane == 0) { s_qsum[warp] = qsum; }
                __syncthreads();

                if (tid == 0) {
                    int tot = 0;
#pragma unroll
                    for (int w_i = 0; w_i < 8; ++w_i) { tot += s_qsum[w_i]; }
                    *s8_row_meta_mut(x_out_buf, lp, row_stride, hidden) = {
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
// Multi-Bucket FP16 mid_had[p, 0..I-1] -> per-row INT8 mid_s8 + {scale, xsum}.
// Writes compacted [A, I+16] into mid_s8_out when available (2x smaller L2/DRAM footprint!),
// or falls back to in-place quantization inside mid_had (out_row_stride = I * 2).
// ============================================================================
__global__ __launch_bounds__(128, 6) void exl3_quantize_mid_row_s8_kernel(
    __half* mid_had, std::byte* mid_s8_out, std::int32_t out_row_stride,
    GroupedRoutingBuffers grp, int b_lo, int b_hi, std::int32_t intermediate) {
    extern __shared__ __align__(16) __half sMid[];
    __shared__ float s_amax[4];
    __shared__ int s_qsum[4];

    const int tid               = static_cast<int>(threadIdx.x);
    const int warp              = tid >> 5;
    const int lane              = tid & 31;
    const std::int32_t k_blocks = intermediate >> 7;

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
                const __half* row_h  = mid_had + static_cast<std::int64_t>(p) * intermediate;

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

                std::byte* dst_row =
                    mid_s8_out + static_cast<std::int64_t>(p) * static_cast<std::int64_t>(out_row_stride);
                auto* dst_s8 = reinterpret_cast<std::int8_t*>(dst_row);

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
                    *reinterpret_cast<S8RowMeta*>(dst_row + intermediate) = {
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
// K=64 Double-Buffered INT8 TC GEMM SMEM & Engine:
//   - NMajor=true  (w1/w3): ZERO sCode SMEM! Uses direct register QuadTileBatch<Bits,true,...>
//     (already 100% 128B full-warp coalesced -> avoids sCode cp.async/LDS MIO overhead!),
//     SMEM = 24 KB (TileM=64) / 32 KB (TileM=128), 1 __syncthreads() per K=64!
//   - NMajor=false (w2): Cooperative CTA-wide 128B-coalesced cp.async.{cg|ca}.16 into sCode[2]
//     (eliminating strided 30 KB partial-warp KMajor loads!), SMEM = 28-32 KB / 36-40 KB!
// ============================================================================
template <int Bits, bool NMajor, int TileM>
struct Exl3I8K64Smem {
    static constexpr int kCodeStages = NMajor ? 1 : ((TileM == 128 || Bits == 2) ? 3 : 2);
    static constexpr int kCodeU32PerStage = NMajor ? 1 : (4 * 8 * Bits * 8);
    __align__(16) std::int8_t sX[2][2][TileM * 32];
    __align__(16) std::int8_t sW[2][2][128 * 32];
    __align__(16) std::uint32_t sCode[kCodeStages][kCodeU32PerStage];
};

template <int Bits, bool NMajor, int TileM, bool Streaming, bool PackedB3 = false>
__device__ __forceinline__ void run_exl3_i8_k64_gemm(
    Exl3I8K64Smem<Bits, NMajor, TileM>& smem, const std::byte* x_job_base, std::int32_t row_stride,
    const std::byte* codes, std::int32_t n_blk, std::int32_t n_tiles, std::int32_t k_tiles,
    std::int32_t k_quads, std::int32_t cols, int tid, int warp, int lane, int wn, int wm,
    const B3LanePlan& b3, int (&acc)[8 / (8 / (TileM / 32))][4][4]) {
    constexpr int kMWarps       = TileM / 32;
    constexpr int kNWarps       = 8 / kMWarps;
    constexpr int kNTilesWarp   = 8 / kNWarps;
    constexpr int kMTilesWarp   = 4;
    constexpr int kWordsPerTile = 8 * Bits;       // 16 / 24 / 32 u32s
    constexpr int kWordsPerKt   = 8 * kWordsPerTile;
    constexpr int kVecsPerKt    = 16 * Bits;      // 32 / 48 / 64 x 16B vectors
    constexpr int kVecsPerStage = 4 * kVecsPerKt; // 128 / 192 / 256 (<= 256 threads!)
    constexpr Cache kCodeCache  = Streaming ? Cache::cg : Cache::ca;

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

    const int a_m_idx = lane >> 3;
    const int a_r_off = (lane & 7) + ((a_m_idx & 1) << 3);
    const int a_c_off = (a_m_idx >> 1) << 4;
    const int b_r_off = lane & 7;
    const int b_c_off = ((lane >> 3) & 1) << 4;

    const int cp_r                = (TileM == 64) ? (tid >> 2) : (tid >> 1);
    const int cp_sub0             = (TileM == 64) ? ((tid >> 1) & 1) : 0;
    const int cp_c                = (tid & 1) << 4;
    const int safe_cp_r           = (cp_r < cols) ? cp_r : 0;
    const int cp_valid_bytes      = (cp_r < cols) ? 16 : 0;
    const std::int32_t cp_row_off = safe_cp_r * row_stride;

    auto issue_cp_x_nocommit = [&](int stage, int kq) {
        if constexpr (TileM == 64) {
            common::cp_async_zfill<16, Cache::ca>(
                smem.sX[stage][cp_sub0] + cp_r * 32 + swz_s8_32(cp_r, cp_c),
                x_job_base + cp_row_off + kq * 64 + cp_sub0 * 32 + cp_c, cp_valid_bytes);
        } else {
            const std::byte* src0 = x_job_base + cp_row_off + kq * 64 + cp_c;
            const int dst_off     = cp_r * 32 + swz_s8_32(cp_r, cp_c);
            common::cp_async_zfill<16, Cache::ca>(smem.sX[stage][0] + dst_off, src0,
                                                  cp_valid_bytes);
            common::cp_async_zfill<16, Cache::ca>(smem.sX[stage][1] + dst_off, src0 + 32,
                                                  cp_valid_bytes);
        }
    };

    const bool warp_active = (wm * 32 < cols);

    auto compute_sub = [&](int stage, int sub) {
        if (!warp_active) { return; }
        unsigned b[kMTilesWarp][2];
#pragma unroll
        for (int mi = 0; mi < kMTilesWarp; ++mi) {
            const int br = wm * 32 + mi * 8 + b_r_off;
            common::ldmatrix_x2(
                b[mi][0], b[mi][1],
                common::smem_addr(smem.sX[stage][sub] + br * 32 + swz_s8_32(br, b_c_off)));
        }
#pragma unroll
        for (int ni = 0; ni < kNTilesWarp; ++ni) {
            const int ar = wn * (kNTilesWarp * 16) + ni * 16 + a_r_off;
            unsigned a0, a1, a2, a3;
            common::ldmatrix_x4(
                a0, a1, a2, a3,
                common::smem_addr(smem.sW[stage][sub] + ar * 32 + swz_s8_32(ar, a_c_off)));
#pragma unroll
            for (int mi = 0; mi < kMTilesWarp; ++mi) {
                common::mma_s8(acc[ni][mi][0], acc[ni][mi][1], acc[ni][mi][2], acc[ni][mi][3], a0,
                               a1, a2, a3, b[mi][0], b[mi][1]);
            }
        }
    };

    if constexpr (NMajor) {
        const int w_nt = n_blk * 8 + warp;

        auto decode_quad_sub = [&](int stage, int sub,
                                   const QuadTileBatch<Bits, true, Streaming, PackedB3>& qb) {
            std::uint32_t c0[8], c1[8];
            if (sub == 0) {
                qb.template extract<0>(lane, b3, c0);
                qb.template extract<1>(lane, b3, c1);
            } else {
                qb.template extract<2>(lane, b3, c0);
                qb.template extract<3>(lane, b3, c1);
            }
            codes_to_sw_s8(c0, lane, warp * 16, 0, smem.sW[stage][sub]);
            codes_to_sw_s8(c1, lane, warp * 16, 16, smem.sW[stage][sub]);
        };

        QuadTileBatch<Bits, true, Streaming, PackedB3> cur_q, nxt_q;
        cur_q.load(codes, w_nt, 0, n_tiles, k_tiles, lane);
        issue_cp_x_nocommit(0, 0);
        common::cp_commit();
        decode_quad_sub(0, 0, cur_q);
        decode_quad_sub(0, 1, cur_q);
        if (k_quads > 1) { cur_q.load(codes, w_nt, 4, n_tiles, k_tiles, lane); }
        common::cp_wait<0>();
        __syncthreads();

#pragma unroll 1
        for (int kq = 0; kq < k_quads; ++kq) {
            const int cur          = kq & 1;
            const int nxt          = cur ^ 1;
            const bool has_next_q  = (kq + 1 < k_quads);
            const bool has_next2_q = (kq + 2 < k_quads);

            if (has_next_q) {
                issue_cp_x_nocommit(nxt, kq + 1);
                common::cp_commit();
            }
            if (has_next2_q) { nxt_q.load(codes, w_nt, (kq + 2) * 4, n_tiles, k_tiles, lane); }

            compute_sub(cur, 0);
            if (has_next_q) { decode_quad_sub(nxt, 0, cur_q); }
            compute_sub(cur, 1);
            if (has_next_q) {
                decode_quad_sub(nxt, 1, cur_q);
                if (has_next2_q) { cur_q = nxt_q; }
                common::cp_wait<0>();
                __syncthreads();
            }
        }
    } else {
        const int code_kt  = tid / kVecsPerKt;
        const int code_vec = tid - code_kt * kVecsPerKt;

        auto issue_cp_code_nocommit = [&](int cs, int kq) {
            if (tid < kVecsPerStage) {
                const auto* src =
                    exl3_tile_ptr<Bits, false>(codes, n_blk * 8, kq * 4 + code_kt, n_tiles,
                                               k_tiles) +
                    code_vec * 4;
                common::cp_async<16, kCodeCache>(
                    &smem.sCode[cs][code_kt * kWordsPerKt + code_vec * 4], src);
            }
        };

        auto decode_scode_sub = [&](int cs_idx, int w_stage, int sub) {
            const int kt0      = sub * 2;
            const int kt1      = kt0 + 1;
            std::uint32_t raw0 = 0U, raw1 = 0U;
            if (lane < kWordsPerTile) {
                raw0 = smem.sCode[cs_idx][kt0 * kWordsPerKt + warp * kWordsPerTile + lane];
                raw1 = smem.sCode[cs_idx][kt1 * kWordsPerKt + warp * kWordsPerTile + lane];
            }
            std::uint32_t c0[8], c1[8];
            extract_tile_codes<Bits>(raw0, lane, b3, c0);
            extract_tile_codes<Bits>(raw1, lane, b3, c1);
            codes_to_sw_s8(c0, lane, warp * 16, 0, smem.sW[w_stage][sub]);
            codes_to_sw_s8(c1, lane, warp * 16, 16, smem.sW[w_stage][sub]);
        };

        if constexpr (Exl3I8K64Smem<Bits, NMajor, TileM>::kCodeStages == 3) {
            // 3-stage sCode ring buffer (TileM=128): 2-Quad (K=128) DRAM prefetch overlapping
            // TWO full K=64 compute+decode stages with ONLY 1 __syncthreads() per K=64!
            issue_cp_code_nocommit(0, 0);
            issue_cp_x_nocommit(0, 0);
            common::cp_commit();
            if (k_quads > 1) { issue_cp_code_nocommit(1, 1); }
            common::cp_commit();

            common::cp_wait<1>();
            __syncthreads();
            decode_scode_sub(0, 0, 0);
            decode_scode_sub(0, 0, 1);
            if (k_quads > 2) { issue_cp_code_nocommit(2, 2); }
            common::cp_commit();
            common::cp_wait<1>();
            __syncthreads();

            int cs_cur = 0;
            int cs_nxt = 1;
#pragma unroll 1
            for (int kq = 0; kq < k_quads; ++kq) {
                const int cur          = kq & 1;
                const int nxt          = cur ^ 1;
                const bool has_next_q  = (kq + 1 < k_quads);
                const bool has_next3_q = (kq + 3 < k_quads);

                if (has_next_q) {
                    issue_cp_x_nocommit(nxt, kq + 1);
                    common::cp_commit();
                }
                if (has_next3_q) {
                    issue_cp_code_nocommit(cs_cur, kq + 3);
                    common::cp_commit();
                }

                compute_sub(cur, 0);
                if (has_next_q) { decode_scode_sub(cs_nxt, nxt, 0); }
                compute_sub(cur, 1);
                if (has_next_q) {
                    decode_scode_sub(cs_nxt, nxt, 1);
                    if (has_next3_q) { common::cp_wait<1>(); }
                    else { common::cp_wait<0>(); }
                    __syncthreads();
                }
                cs_cur = cs_nxt;
                cs_nxt = (cs_nxt == 2) ? 0 : (cs_nxt + 1);
            }
            common::cp_wait<0>();
        } else {
            issue_cp_code_nocommit(0, 0);
            issue_cp_x_nocommit(0, 0);
            common::cp_commit();
            if (k_quads > 1) { issue_cp_code_nocommit(1, 1); }
            common::cp_commit();

            common::cp_wait<1>();
            __syncthreads();
            decode_scode_sub(0, 0, 0);
            decode_scode_sub(0, 0, 1);
            common::cp_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int kq = 0; kq < k_quads; ++kq) {
                const int cur          = kq & 1;
                const int nxt          = cur ^ 1;
                const bool has_next_q  = (kq + 1 < k_quads);
                const bool has_next2_q = (kq + 2 < k_quads);

                if (has_next2_q) { issue_cp_code_nocommit(cur, kq + 2); }
                if (has_next_q) { issue_cp_x_nocommit(nxt, kq + 1); }
                if (has_next_q || has_next2_q) { common::cp_commit(); }

                compute_sub(cur, 0);
                if (has_next_q) { decode_scode_sub(nxt, nxt, 0); }
                compute_sub(cur, 1);
                if (has_next_q) {
                    decode_scode_sub(nxt, nxt, 1);
                    common::cp_wait<0>();
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();
}

// ============================================================================
// Unified K=64 INT8 TC GateUp (TileM in {64, 128}):
//   - pass_begin..pass_end = 0..2: fused single-CTA w1+w3 (ZERO sGate SMEM, 24/32 KB SMEM!)
//   - pass_begin..pass_end = 0..1 then 1..2: single-chunk split-pass when 1-proj fits workspace/L2!
// ============================================================================
template <int Bits, bool NMajor, int TileM, bool Streaming>
__global__ __launch_bounds__(256, (TileM == 64) ? 3 : 2) void exl3_grouped_i8_gate_up_kernel(
    const std::byte* __restrict__ x_w1_buf, const std::byte* __restrict__ x_w3_buf,
    std::int32_t row_stride, ExpertMatrixDeviceView gate_bank, ExpertMatrixDeviceView up_bank,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, std::int32_t r_beg,
    std::int32_t r_end, int pass_begin, int pass_end, MoeActivationSpec act,
    __half* __restrict__ mid_had, std::int32_t hidden, std::int32_t intermediate) {
    const std::int32_t num_jobs = grp.select_jobs();
    if (num_jobs == 0) { return; }

    constexpr int kWarps      = 8;
    constexpr int kMWarps     = TileM / 32;
    constexpr int kNWarps     = kWarps / kMWarps;
    constexpr int kNTilesWarp = 8 / kNWarps;
    constexpr int kMTilesWarp = 4;
    constexpr int kEpiCols    = (TileM == 64) ? 32 : 64;
    constexpr int kEpiBatches = 2;

    auto& smem = *reinterpret_cast<Exl3I8K64Smem<Bits, NMajor, TileM>*>(
        common::shared_storage<sizeof(Exl3I8K64Smem<Bits, NMajor, TileM>)>());
    __shared__ std::int32_t s_total_rows;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    if (r_beg > 0 && r_beg >= bucket_total_rows(grp, num_jobs, warp, lane, s_total_rows)) {
        return;
    }
    const int wn        = (kMWarps == 2) ? (warp >> 1) : (warp >> 2);
    const int wm        = (kMWarps == 2) ? (warp & 1) : (warp & 3);
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t i_blks  = intermediate >> 7;
    const std::int32_t n_tiles = intermediate >> 4;
    const std::int32_t k_tiles = hidden >> 4;
    const std::int32_t k_quads = hidden >> 6;

    std::int32_t r0          = 0;
    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (std::int32_t job = 0; job < num_jobs; ++job) {
        const std::int32_t cols = grp.job_counts[job];
        const std::int32_t jr0  = r0;
        r0 += cols;
        if (jr0 < r_beg) { continue; }
        if (jr0 >= r_end) { break; }

        while (next_target >= seen && next_target < seen + i_blks) {
            const std::int32_t i_blk = next_target - seen;
            const std::int32_t exp   = grp.job_experts[job];
            const std::int32_t i0    = i_blk * 128;

            if (!resolve_expert_matrix(gate_bank, exp).valid ||
                !resolve_expert_matrix(up_bank, exp).valid ||
                !resolve_expert_matrix(down_bank, exp).valid) {
                if (pass_end == 2) {
                    const std::int32_t p0 = grp.job_starts[job];
                    const uint2 z         = make_uint2(0U, 0U);
                    for (int c = warp; c < cols; c += kWarps) {
                        common::store_vec(
                            mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 +
                                lane * 4,
                            z);
                    }
                    __syncthreads();
                }
                next_target += static_cast<std::int32_t>(gridDim.x);
                continue;
            }

            int acc[kNTilesWarp][kMTilesWarp][4];
            auto* sTmp      = reinterpret_cast<float*>(smem.sX);
            const float s_k = kMul1Int8Scale * kInvSqrt128;

#pragma unroll 1
            for (int pass = pass_begin; pass < pass_end; ++pass) {
                const std::byte* x_buf = (pass == 0) ? x_w1_buf : x_w3_buf;
                const auto w_cur = resolve_expert_matrix((pass == 0) ? gate_bank : up_bank, exp);
                const std::int32_t lp0 = (r_beg < 0) ? grp.job_starts[job] : (jr0 - r_beg);
                const std::byte* x_job_base =
                    x_buf + static_cast<std::int64_t>(lp0) * static_cast<std::int64_t>(row_stride);

                run_exl3_i8_k64_gemm<Bits, NMajor, TileM, Streaming, true>(
                    smem, x_job_base, row_stride, w_cur.codes, i_blk, n_tiles, k_tiles, k_quads,
                    cols, tid, warp, lane, wn, wm, b3, acc);

                const std::int32_t p0  = grp.job_starts[job];
                const std::int32_t lpE = (r_beg < 0) ? p0 : (jr0 - r_beg);
                const uint2 svb        = common::load_vec<uint2>(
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

                    const bool active_wm = (TileM == 64) ? (wm == q) : ((wm >> 1) == q);
                    const int wm_col_off = (TileM == 64) ? 0 : ((wm & 1) * 32);
                    if (active_wm) {
#pragma unroll
                        for (int mi = 0; mi < kMTilesWarp; ++mi) {
                            const int lc0 = wm_col_off + mi * 8 + 2 * lid;
                            const int lc1 = lc0 + 1;
                            const float sc0 =
                                (lc0 < c_cnt)
                                    ? s8_row_meta(x_buf, lpE + c_base + lc0, row_stride, hidden)
                                          ->scale
                                    : 0.0F;
                            const float sc1 =
                                (lc1 < c_cnt)
                                    ? s8_row_meta(x_buf, lpE + c_base + lc1, row_stride, hidden)
                                          ->scale
                                    : 0.0F;
#pragma unroll
                            for (int ni = 0; ni < kNTilesWarp; ++ni) {
                                const int r0_o = wn * (kNTilesWarp * 16) + ni * 16 + gid;
                                const int r1_o = r0_o + 8;
                                if (lc0 < c_cnt) {
                                    sTmp[lc0 * 128 + swz_out_f32(lc0, r0_o)] =
                                        static_cast<float>(acc[ni][mi][0]) * sc0;
                                    sTmp[lc0 * 128 + swz_out_f32(lc0, r1_o)] =
                                        static_cast<float>(acc[ni][mi][2]) * sc0;
                                }
                                if (lc1 < c_cnt) {
                                    sTmp[lc1 * 128 + swz_out_f32(lc1, r0_o)] =
                                        static_cast<float>(acc[ni][mi][1]) * sc1;
                                    sTmp[lc1 * 128 + swz_out_f32(lc1, r1_o)] =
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
                        const float xsum =
                            s8_row_meta(x_buf, lpE + c, row_stride, hidden)->xsum;
                        const float bias0 =
                            (lane == 0) ? (kSqrt128 * kMul1Int8Bias * xsum) : 0.0F;

                        const float y0 = fmaf(v[0], s_k, bias0) * sv[0];
                        const float y1 = (v[1] * s_k) * sv[1];
                        const float y2 = (v[2] * s_k) * sv[2];
                        const float y3 = (v[3] * s_k) * sv[3];

                        const std::int64_t out_off =
                            static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4;
                        if (pass == 0) {
                            const __nv_bfloat162 g01 = __floats2bfloat162_rn(y0, y1);
                            const __nv_bfloat162 g23 = __floats2bfloat162_rn(y2, y3);
                            uint2 gp;
                            gp.x = *reinterpret_cast<const unsigned*>(&g01);
                            gp.y = *reinterpret_cast<const unsigned*>(&g23);
                            common::store_vec(
                                reinterpret_cast<__nv_bfloat16*>(mid_had) + out_off, gp);
                        } else {
                            const uint2 gp = common::load_vec<uint2>(
                                reinterpret_cast<const __nv_bfloat16*>(mid_had) + out_off);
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
                            common::store_vec(mid_had + out_off, packed);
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
// Unified K=64 Coalesced-KMajor INT8 TC Down Kernel (TileM in {64, 128}):
//   - Shares run_exl3_i8_k64_gemm: 0 spills, 3 CTAs/SM (TileM=64) / 2 CTAs/SM (TileM=128)!
//   - Compacted mid_s8 stride (I+16 when workspace allows, else in-place I*2) + 2-batch epilogue!
// ============================================================================
template <int Bits, bool NMajor, int TileM, bool Streaming>
__global__ __launch_bounds__(256, (TileM == 64) ? 3 : 2) void exl3_grouped_i8_down_kernel(
    const std::byte* __restrict__ mid_s8, std::int32_t row_stride,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, float* __restrict__ routed_sum,
    std::int32_t hidden, std::int32_t intermediate, std::int32_t row_window) {
    const std::int32_t num_jobs = grp.select_jobs();
    if (num_jobs == 0) { return; }

    constexpr int kWarps      = 8;
    constexpr int kMWarps     = TileM / 32;
    constexpr int kNWarps     = kWarps / kMWarps;
    constexpr int kNTilesWarp = 8 / kNWarps;
    constexpr int kMTilesWarp = 4;
    constexpr int kEpiCols    = (TileM == 64) ? 32 : 64;
    constexpr int kEpiBatches = 2;

    auto& smem = *reinterpret_cast<Exl3I8K64Smem<Bits, NMajor, TileM>*>(
        common::shared_storage<sizeof(Exl3I8K64Smem<Bits, NMajor, TileM>)>());

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int wn        = (kMWarps == 2) ? (warp >> 1) : (warp >> 2);
    const int wm        = (kMWarps == 2) ? (warp & 1) : (warp & 3);
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t h_blks  = hidden >> 7;
    const std::int32_t n_tiles = hidden >> 4;
    const std::int32_t k_tiles = intermediate >> 4;
    const std::int32_t k_quads = intermediate >> 6;
    const std::int32_t total   = num_jobs * h_blks;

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

        int acc[kNTilesWarp][kMTilesWarp][4];
        const std::byte* x_job_base =
            mid_s8 + static_cast<std::int64_t>(p0) * static_cast<std::int64_t>(row_stride);

        run_exl3_i8_k64_gemm<Bits, NMajor, TileM, Streaming>(
            smem, x_job_base, row_stride, mat.codes, h_blk, n_tiles, k_tiles, k_quads, cols, tid,
            warp, lane, wn, wm, b3, acc);

        // ---- 2-Batch Epilogue reusing sX + sW as sTmp[kEpiCols * 128] ----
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

            const bool active_wm = (TileM == 64) ? (wm == q) : ((wm >> 1) == q);
            const int wm_col_off = (TileM == 64) ? 0 : ((wm & 1) * 32);
            if (active_wm) {
#pragma unroll
                for (int mi = 0; mi < kMTilesWarp; ++mi) {
                    const int lc0 = wm_col_off + mi * 8 + 2 * lid;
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

    const bool cache_smem_dual      = (static_cast<std::size_t>(H) * 4U <= 48U * 1024U);
    const bool cache_smem_one       = (static_cast<std::size_t>(H) * 2U <= 48U * 1024U);
    const std::size_t pre_smem_dual = cache_smem_dual ? (static_cast<std::size_t>(H) * 4U) : 0U;
    const std::size_t pre_smem_one  = cache_smem_one ? (static_cast<std::size_t>(H) * 2U) : 0U;
    const int grid_pre              = std::max(1, sm_count * 4);
    const int grid_gemm64           = std::max(1, sm_count * 6);
    const int grid_gemm128          = std::max(1, sm_count * 4);

    // Per-bucket compact L2-resident chunking:
    //   100% of staging rows belong to the active bucket b (zero cross-bucket L2 eviction!).
    //   Working set <= ~58% of L2 (~14 MiB on GB10 24 MiB L2) paired with streaming ld.cs on x
    //   so x_w1_buf + x_w3_buf stay 100% L2-resident without spilling to DRAM!
    int active_hi = b_lo;
    for (int b = b_lo; b <= b_hi; ++b) {
        if (b == 0 || tokens > tiles.upper[b - 1]) { active_hi = b; }
    }
    const std::size_t l2_cap    = (l2_bytes > 0U) ? (l2_bytes * 7U / 12U) : (14U * 1024U * 1024U);
    const std::size_t cap_bytes = std::min(stage_bytes, l2_cap);
    const std::size_t one_proj_bytes =
        static_cast<std::size_t>(A) * static_cast<std::size_t>(row_stride);
    const std::size_t two_proj_bytes = one_proj_bytes * 2U;
    const std::int32_t j_max_all     = std::min<std::int32_t>(tiles.columns[active_hi], tokens);
    const std::size_t max_rows_dual  = cap_bytes / (2U * static_cast<std::size_t>(row_stride));

    auto launch_bucket_gemm = [&](int b, std::byte* x_w1, std::byte* x_w3, std::int32_t r_beg,
                                  std::int32_t r_end, int pass_begin, int pass_end) {
        GroupedRoutingBuffers bgrp = grp;
        bgrp.bucket                = b;
        const int tile_m           = tiles.columns[b];
        const bool is_streaming    = (b < 5);

        dispatch_exl3_cfg(
            spec.ffn.gate_up_qtype, spec.ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
                auto launch_one = [&]<int TM, bool Strm>() {
                    constexpr auto kKernel =
                        exl3_grouped_i8_gate_up_kernel<Bits, NMajor, TM, Strm>;
                    const int smem_b =
                        common::prepare_shared<sizeof(Exl3I8K64Smem<Bits, NMajor, TM>), kKernel>(
                            device_id);
                    kKernel<<<(TM == 64 ? grid_gemm64 : grid_gemm128), 256, smem_b, stream>>>(
                        x_w1, x_w3, row_stride, bank.gate_up, bank.up, bank.down, bgrp, r_beg,
                        r_end, pass_begin, pass_end, spec.ffn.activation, mid_had, H, I);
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
    };

    const bool single_pass_fits_once =
        (two_proj_bytes > cap_bytes) && (one_proj_bytes <= cap_bytes);
    const bool force_split_pass =
        single_pass_fits_once ||
        (two_proj_bytes > cap_bytes && max_rows_dual <= static_cast<std::size_t>(j_max_all));

    if (single_pass_fits_once) {
        // Multi-bucket single-chunk split-pass (e.g., same m=256): ONE pretransform_one launch
        // per pass across b_lo..active_hi using global p0 offsets (r_beg = -1 sentinel).
        for (int pass = 0; pass < 2; ++pass) {
            const ExpertMatrixDeviceView proj_bank = (pass == 0) ? bank.gate_up : bank.up;
            std::byte* w1_ptr                      = (pass == 0) ? stage_buf : nullptr;
            std::byte* w3_ptr                      = (pass == 1) ? stage_buf : nullptr;
            exl3_pretransform_x_s8_one_kernel<<<grid_pre, 256, pre_smem_one, stream>>>(
                x, proj_bank, grp, b_lo, active_hi, 0, A, stage_buf, row_stride, H,
                cache_smem_one, true);
            CUDA_CHECK(cudaGetLastError());
            for (int b = b_lo; b <= active_hi; ++b) {
                launch_bucket_gemm(b, w1_ptr, w3_ptr, -1, A, pass, pass + 1);
            }
        }
    } else if (force_split_pass) {
        // Tiny-workspace fallback: per-bucket chunked single-pass using compact jr0 in [r_beg, r_end).
        const std::size_t max_rows_one = cap_bytes / static_cast<std::size_t>(row_stride);
        for (int b = b_lo; b <= active_hi; ++b) {
            const std::int32_t j_max = std::min<std::int32_t>(tiles.columns[b], tokens);
            const std::int32_t r_chunk =
                std::max<std::int32_t>(1, static_cast<std::int32_t>(max_rows_one) - j_max);
            for (std::int32_t r_beg = 0; r_beg < A; r_beg += r_chunk) {
                const std::int32_t r_end = std::min<std::int32_t>(A, r_beg + r_chunk);
                for (int pass = 0; pass < 2; ++pass) {
                    const ExpertMatrixDeviceView proj_bank = (pass == 0) ? bank.gate_up : bank.up;
                    std::byte* w1_ptr                      = (pass == 0) ? stage_buf : nullptr;
                    std::byte* w3_ptr                      = (pass == 1) ? stage_buf : nullptr;
                    exl3_pretransform_x_s8_one_kernel<<<grid_pre, 256, pre_smem_one, stream>>>(
                        x, proj_bank, grp, b, b, r_beg, r_end, stage_buf, row_stride, H,
                        cache_smem_one, false);
                    CUDA_CHECK(cudaGetLastError());
                    launch_bucket_gemm(b, w1_ptr, w3_ptr, r_beg, r_end, pass, pass + 1);
                }
            }
        }
    } else {
        for (int b = b_lo; b <= active_hi; ++b) {
            GroupedRoutingBuffers bgrp = grp;
            bgrp.bucket                = b;
            const std::int32_t j_max   = std::min<std::int32_t>(tiles.columns[b], tokens);
            const std::size_t rows_per_proj =
                (two_proj_bytes <= cap_bytes) ? static_cast<std::size_t>(A) : max_rows_dual;
            const std::int32_t r_chunk =
                (two_proj_bytes <= cap_bytes)
                    ? A
                    : std::max<std::int32_t>(1, static_cast<std::int32_t>(rows_per_proj) - j_max);
            const std::size_t half_bytes = rows_per_proj * static_cast<std::size_t>(row_stride);
            std::byte* x_w1_buf          = stage_buf;
            std::byte* x_w3_buf          = stage_buf + ((half_bytes + 15U) & ~std::size_t{15U});

            for (std::int32_t r_beg = 0; r_beg < A; r_beg += r_chunk) {
                const std::int32_t r_end = std::min<std::int32_t>(A, r_beg + r_chunk);
                exl3_pretransform_x_s8_fused_kernel<<<grid_pre, 256, pre_smem_dual, stream>>>(
                    x, bank.gate_up, bank.up, bgrp, r_beg, r_end, x_w1_buf, x_w3_buf, row_stride, H,
                    cache_smem_dual);
                CUDA_CHECK(cudaGetLastError());
                launch_bucket_gemm(b, x_w1_buf, x_w3_buf, r_beg, r_end, 0, 2);
            }
        }
    }
}

void launch_exl3_i8_down_buckets(__half* mid_had, std::byte* mid_s8_opt, std::int32_t tokens,
                                 const ExpertBankDeviceView& bank, const GroupedRoutingBuffers& grp,
                                 const ExpertTiles& tiles, int b_lo, int b_hi,
                                 const MoeFfnSpec& ffn, float* routed_sum, int row_window,
                                 int sm_count, int device_id, cudaStream_t stream) {
    int active_hi = b_lo;
    for (int b = b_lo; b <= b_hi; ++b) {
        if (b == 0 || tokens > tiles.upper[b - 1]) { active_hi = b; }
    }
    const std::int32_t I         = ffn.intermediate;
    const bool use_compact       = (mid_s8_opt != nullptr);
    std::byte* mid_s8_dst        = use_compact ? mid_s8_opt : reinterpret_cast<std::byte*>(mid_had);
    const std::int32_t s8_stride = use_compact ? (I + 16) : (I * static_cast<std::int32_t>(sizeof(__half)));
    const int grid_q             = std::max(1, sm_count * 6);
    const std::size_t q_sm       = static_cast<std::size_t>(I) * sizeof(__half);

    exl3_quantize_mid_row_s8_kernel<<<grid_q, 128, q_sm, stream>>>(
        mid_had, mid_s8_dst, s8_stride, grp, b_lo, active_hi, I);
    CUDA_CHECK(cudaGetLastError());

    const int grid_dn64  = std::max(1, sm_count * 6);
    const int grid_dn128 = std::max(1, sm_count * 4);
    for (int b = b_lo; b <= active_hi; ++b) {
        GroupedRoutingBuffers bgrp = grp;
        bgrp.bucket                = b;
        const int tile_m           = tiles.columns[b];
        const bool is_streaming    = (b < 5);

        dispatch_exl3_cfg(ffn.down_qtype, ffn.down_layout, [&]<int Bits, bool NMajor>() {
            auto launch_one = [&]<int TM, bool Strm>() {
                constexpr auto kKernel = exl3_grouped_i8_down_kernel<Bits, NMajor, TM, Strm>;
                const int smem_b =
                    common::prepare_shared<sizeof(Exl3I8K64Smem<Bits, NMajor, TM>), kKernel>(
                        device_id);
                kKernel<<<(TM == 64 ? grid_dn64 : grid_dn128), 256, smem_b, stream>>>(
                    mid_s8_dst, s8_stride, bank.down, bgrp, routed_sum, ffn.hidden, I, row_window);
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
            std::max<std::size_t>(1U, (l2_bytes * 3U / 4U) / std::max<std::size_t>(bytes_per_blk, 1U));
        row_window = static_cast<std::int32_t>(std::min<std::size_t>(max_blks, h_blks));
    }

    // Regime 1: Tiny-T Decode (T <= 8 and partial_gu available):
    // K-parallel GateUp + PDL-overlapped L2 Finalize + Coalesced-KMajor Split-K Down.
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
        //   b2: m in [17, 24]   -> TileM=32  FP16 TC (fused single-pass w1+w3, KStage=1)
        //   b3: m in [25, 64]   -> TileM=64  INT8 TC (K=64, 3 CTAs/SM, streaming weights)
        //   b4: m in [65, 128]  -> TileM=128 INT8 TC (K=64, 2 CTAs/SM, empty-warp skip, streaming)
        //   b5: m > 128         -> TileM=128 INT8 TC (K=64, 2 CTAs/SM, cached weights for hot experts)
        const bool allow_gu_i8 = (spec.ffn.gate_up_policy != ActivationPolicy::A16Only);
        const bool allow_dn_i8 = (spec.ffn.down_policy != ActivationPolicy::A16Only) &&
                                 (static_cast<std::size_t>(spec.ffn.intermediate) * sizeof(__half) <=
                                  48U * 1024U);
        const bool use_tile128 = allow_gu_i8 && allow_dn_i8;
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

        // Zero routed_sum AFTER GateUp (so GateUp freely reuses routed_sum as L2 x_s8 staging!)
        launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

        const int f16_dn_end = allow_dn_i8 ? 3 : ExpertTiles::count;
        for (int b = 0; b < f16_dn_end; ++b) {
            if (b > 0 && tokens <= tiles.upper[b - 1]) { break; }
            GroupedRoutingBuffers bgrp = sc.grp;
            bgrp.bucket                = b;
            launch_exl3_grouped_f16_down(sc.mid_had, bank, bgrp, spec.ffn, sc.routed_sum,
                                         tiles.columns[b], row_window, sm_count, device_id, stream);
        }
        if (allow_dn_i8 && tokens > tiles.upper[2]) {
            launch_exl3_i8_down_buckets(sc.mid_had, sc.mid_s8, tokens, bank, sc.grp, tiles, 3, 5,
                                        spec.ffn, sc.routed_sum, row_window, sm_count, device_id,
                                        stream);
        }
    }

    if (!defer_finalize) {
        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
    }
}

} // namespace ninfer::ops::sm12x::moe
