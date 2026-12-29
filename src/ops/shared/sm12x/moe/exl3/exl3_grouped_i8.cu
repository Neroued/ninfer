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
#include <climits>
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

__device__ __forceinline__ const S8RowMeta* s8_row_meta(const std::byte* base,
                                                        const S8RowMeta* contig_meta, int row,
                                                        std::int64_t row_stride, int k_dim) {
    if (contig_meta != nullptr) { return contig_meta + row; }
    return reinterpret_cast<const S8RowMeta*>(base + static_cast<std::int64_t>(row) * row_stride +
                                              k_dim);
}

__device__ __forceinline__ S8RowMeta* s8_row_meta_mut(std::byte* base, S8RowMeta* contig_meta,
                                                      int row, std::int64_t row_stride,
                                                      int k_dim) {
    if (contig_meta != nullptr) { return contig_meta + row; }
    return reinterpret_cast<S8RowMeta*>(base + static_cast<std::int64_t>(row) * row_stride + k_dim);
}

// Streaming 64-bit load of BF16 x[k0..k0+3] (L2 evict-first so x reads do NOT evict
// L2-resident x_w1_s8 / x_w3_s8 staging during pre-transform).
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

// Fast 1-warp parallel row count across contiguous job range [j_begin, j_end).
__device__ __forceinline__ std::int32_t range_total_rows(const GroupedRoutingBuffers& grp,
                                                         std::int32_t j_begin, std::int32_t j_end,
                                                         int warp, int lane,
                                                         std::int32_t& s_total) {
    if (warp == 0) {
        std::int32_t sum = 0;
        for (std::int32_t j = j_begin + lane; j < j_end; j += 32) { sum += grp.job_counts[j]; }
        sum = common::warp_sum(sum);
        if (lane == 0) { s_total = sum; }
    }
    __syncthreads();
    return s_total;
}

// ============================================================================
// Multi-Bucket Fused Pre-transform: X -> (X_w1_s8, X_w3_s8) across b_lo..b_hi!
// RegCache=true (H <= 5120): caches expert suh1/suh3 in SMEM ONCE per expert across
// contiguous per-CTA row slices, uses 5x MLP x_row prefetch and keeps h1/h3 in
// registers (zero per-row SMEM traffic and zero register spills at 4 CTAs/SM!).
// ============================================================================
template <bool RegCache>
__global__ __launch_bounds__(256, 4) void exl3_pretransform_x_s8_fused_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, GroupedRoutingBuffers grp, int b_lo, int b_hi,
    std::int32_t r_beg, std::int32_t r_end, std::byte* __restrict__ x_w1_buf,
    std::byte* __restrict__ x_w3_buf, S8RowMeta* __restrict__ meta_w1,
    S8RowMeta* __restrict__ meta_w3, std::int32_t row_stride, std::int32_t hidden,
    bool cache_in_smem) {
    const std::int32_t j_begin = grp.meta[4 + 2 * b_lo];
    const std::int32_t j_end   = grp.meta[4 + 2 * b_hi] + grp.meta[5 + 2 * b_hi];
    if (j_begin >= j_end) { return; }

    extern __shared__ __align__(16) __half s_dyn[];
    __shared__ float s_amax1[8];
    __shared__ float s_amax3[8];
    __shared__ int s_qsum1[8];
    __shared__ int s_qsum3[8];
    __shared__ std::int32_t s_total_rows;
    __shared__ std::int32_t s_chunk_rows;
    __shared__ std::int32_t s_cj_beg;
    __shared__ std::int32_t s_cj_end;
    __shared__ std::int32_t s_cj_r0;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (r_beg > 0 && r_beg >= range_total_rows(grp, j_begin, j_end, warp, lane, s_total_rows)) {
        return;
    }

    if (tid == 0) {
        std::int32_t r0    = 0;
        std::int32_t c_cnt = 0;
        std::int32_t cj_b  = j_end;
        std::int32_t cj_e  = j_end;
        std::int32_t cj_r0 = 0;
        for (std::int32_t job = j_begin; job < j_end; ++job) {
            const std::int32_t cols = grp.job_counts[job];
            const std::int32_t jr0  = r0;
            r0 += cols;
            if (jr0 < r_beg) { continue; }
            if (jr0 >= r_end) {
                cj_e = job;
                break;
            }
            if (cj_b == j_end) {
                cj_b  = job;
                cj_r0 = jr0;
            }
            c_cnt += cols;
        }
        s_chunk_rows = c_cnt;
        s_cj_beg     = cj_b;
        s_cj_end     = cj_e;
        s_cj_r0      = cj_r0;
    }
    __syncthreads();
    const std::int32_t chunk_rows = s_chunk_rows;
    if (chunk_rows <= 0) { return; }

    const std::int32_t n_blocks = static_cast<std::int32_t>(gridDim.x);
    const std::int32_t bid      = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t my_beg   = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(bid) * chunk_rows) / n_blocks);
    const std::int32_t my_end   = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(bid + 1) * chunk_rows) / n_blocks);
    if (my_beg >= my_end) { return; }

    const std::int32_t k_blocks = hidden >> 7;
    __half* sBuf1               = s_dyn;
    __half* sBuf3               = s_dyn + hidden;
    std::int32_t cached_exp     = -1;

    std::int32_t r0   = s_cj_r0;
    std::int32_t seen = 0;

    for (std::int32_t job = s_cj_beg; job < s_cj_end; ++job) {
        const std::int32_t cols = grp.job_counts[job];
        const std::int32_t jr0  = r0;
        r0 += cols;

        const std::int32_t job_lo = max(seen, my_beg);
        const std::int32_t job_hi = min(seen + cols, my_end);
        if (job_lo >= job_hi) {
            seen += cols;
            if (seen >= my_end) { break; }
            continue;
        }

        const std::int32_t p0  = grp.job_starts[job];
        const std::int32_t exp = grp.job_experts[job];
        const auto w1          = resolve_expert_matrix(gate_bank, exp);
        const auto w3          = resolve_expert_matrix(up_bank, exp);

        if (!w1.valid || !w3.valid) {
            if (tid == 0) {
                for (std::int32_t idx = job_lo; idx < job_hi; ++idx) {
                    const std::int32_t lp = (jr0 - r_beg) + (idx - seen);
                    *s8_row_meta_mut(x_w1_buf, meta_w1, lp, row_stride, hidden) = {0.0F, 0.0F};
                    *s8_row_meta_mut(x_w3_buf, meta_w3, lp, row_stride, hidden) = {0.0F, 0.0F};
                }
            }
            seen += cols;
            if (seen >= my_end) { break; }
            continue;
        }

        const auto* suh1 = reinterpret_cast<const __half*>(w1.high);
        const auto* suh3 = reinterpret_cast<const __half*>(w3.high);

        if constexpr (RegCache) {
            if (cache_in_smem && exp != cached_exp) {
                for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                    const int k0 = kb * 128 + lane * 4;
                    common::store_vec(sBuf1 + k0, common::load_vec<uint2>(suh1 + k0));
                    common::store_vec(sBuf3 + k0, common::load_vec<uint2>(suh3 + k0));
                }
                __syncthreads();
                cached_exp = exp;
            }
        }

        for (std::int32_t idx = job_lo; idx < job_hi; ++idx) {
            const std::int32_t c   = idx - seen;
            const std::int32_t lp  = (jr0 - r_beg) + c;
            const std::int32_t tok = grp.sorted_tokens[p0 + c];
            const __nv_bfloat16* x_row =
                x + static_cast<std::int64_t>(tok) * static_cast<std::int64_t>(hidden);

            float amax1 = 0.0F;
            float amax3 = 0.0F;
            [[maybe_unused]] uint2 h1_reg[RegCache ? 5 : 1];
            [[maybe_unused]] uint2 h3_reg[RegCache ? 5 : 1];

            if constexpr (RegCache) {
                uint2 xb_reg[5];
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 8;
                    if (kb < k_blocks) { xb_reg[it] = ld_uint2_cs(x_row + kb * 128 + lane * 4); }
                }
                const __half* s1_src = cache_in_smem ? sBuf1 : suh1;
                const __half* s3_src = cache_in_smem ? sBuf3 : suh3;
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 8;
                    if (kb >= k_blocks) { break; }
                    const float2 x01 = common::bf16x2_bits_to_float2(xb_reg[it].x);
                    const float2 x23 = common::bf16x2_bits_to_float2(xb_reg[it].y);

                    float s1[4], s3[4];
                    load_suh_scaled4(s1_src + kb * 128, lane, s1);
                    load_suh_scaled4(s3_src + kb * 128, lane, s3);

                    float v1[4] = {x01.x * s1[0], x01.y * s1[1], x23.x * s1[2], x23.y * s1[3]};
                    fwht_128_contig_unnorm(v1, lane);
                    amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])),
                                               fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
                    const __half2 h1a = __floats2half2_rn(v1[0], v1[1]);
                    const __half2 h1b = __floats2half2_rn(v1[2], v1[3]);
                    h1_reg[it].x      = *reinterpret_cast<const unsigned*>(&h1a);
                    h1_reg[it].y      = *reinterpret_cast<const unsigned*>(&h1b);

                    float v3[4] = {x01.x * s3[0], x01.y * s3[1], x23.x * s3[2], x23.y * s3[3]};
                    fwht_128_contig_unnorm(v3, lane);
                    amax3 = fmaxf(amax3, fmaxf(fmaxf(fabsf(v3[0]), fabsf(v3[1])),
                                               fmaxf(fabsf(v3[2]), fabsf(v3[3]))));
                    const __half2 h3a = __floats2half2_rn(v3[0], v3[1]);
                    const __half2 h3b = __floats2half2_rn(v3[2], v3[3]);
                    h3_reg[it].x      = *reinterpret_cast<const unsigned*>(&h3a);
                    h3_reg[it].y      = *reinterpret_cast<const unsigned*>(&h3b);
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
                        common::store_vec(sBuf1 + k0, p1);

                        const __half2 h3a = __floats2half2_rn(v3[0], v3[1]);
                        const __half2 h3b = __floats2half2_rn(v3[2], v3[3]);
                        uint2 p3;
                        p3.x = *reinterpret_cast<const unsigned*>(&h3a);
                        p3.y = *reinterpret_cast<const unsigned*>(&h3b);
                        common::store_vec(sBuf3 + k0, p3);
                    }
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
            if constexpr (RegCache) {
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 8;
                    if (kb >= k_blocks) { break; }
                    const int k0      = kb * 128 + lane * 4;
                    const float2 f1a  = __half22float2(common::half2_from_bits(h1_reg[it].x));
                    const float2 f1b  = __half22float2(common::half2_from_bits(h1_reg[it].y));
                    const float v1[4] = {f1a.x, f1a.y, f1b.x, f1b.y};
                    qsum1 += pack_store_s8x4(v1, inv1, dst1 + k0);

                    const float2 f3a  = __half22float2(common::half2_from_bits(h3_reg[it].x));
                    const float2 f3b  = __half22float2(common::half2_from_bits(h3_reg[it].y));
                    const float v3[4] = {f3a.x, f3a.y, f3b.x, f3b.y};
                    qsum3 += pack_store_s8x4(v3, inv3, dst3 + k0);
                }
            } else if (cache_in_smem) {
                for (std::int32_t kb = warp; kb < k_blocks; kb += 8) {
                    const int k0      = kb * 128 + lane * 4;
                    const uint2 p1    = common::load_vec<uint2>(sBuf1 + k0);
                    const float2 f1a  = __half22float2(common::half2_from_bits(p1.x));
                    const float2 f1b  = __half22float2(common::half2_from_bits(p1.y));
                    const float v1[4] = {f1a.x, f1a.y, f1b.x, f1b.y};
                    qsum1 += pack_store_s8x4(v1, inv1, dst1 + k0);

                    const uint2 p3    = common::load_vec<uint2>(sBuf3 + k0);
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
                *s8_row_meta_mut(x_w1_buf, meta_w1, lp, row_stride, hidden) = {
                    sc1, static_cast<float>(tot1) * sc1};
                *s8_row_meta_mut(x_w3_buf, meta_w3, lp, row_stride, hidden) = {
                    sc3, static_cast<float>(tot3) * sc3};
            }
            __syncthreads();
        }
        seen += cols;
        if (seen >= my_end) { break; }
    }
}

// ============================================================================
// Multi-Bucket Single-Projection Pre-transform: X -> X_s8 across b_lo..b_hi.
// RegCache=true (H <= 5120): ZERO dynamic SMEM, 5x MLP prefetch, 6 CTAs/SM!
// ============================================================================
template <bool RegCache>
__global__ __launch_bounds__(256, 4) void exl3_pretransform_x_s8_one_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView proj_bank,
    GroupedRoutingBuffers grp, int b_lo, int b_hi, std::int32_t r_beg, std::int32_t r_end,
    std::byte* __restrict__ x_out_buf, S8RowMeta* __restrict__ meta_out, std::int32_t row_stride,
    std::int32_t hidden, bool cache_in_smem, bool use_global_p) {
    const std::int32_t j_begin = grp.meta[4 + 2 * b_lo];
    const std::int32_t j_end   = grp.meta[4 + 2 * b_hi] + grp.meta[5 + 2 * b_hi];
    if (j_begin >= j_end) { return; }

    extern __shared__ __align__(16) __half sH[];
    __shared__ float s_amax[8];
    __shared__ int s_qsum[8];
    __shared__ std::int32_t s_total_rows;

    const int tid               = static_cast<int>(threadIdx.x);
    const int warp              = tid >> 5;
    const int lane              = tid & 31;
    if (!use_global_p && r_beg > 0 &&
        r_beg >= range_total_rows(grp, j_begin, j_end, warp, lane, s_total_rows)) {
        return;
    }

    const std::int32_t k_blocks = hidden >> 7;
    (void)sH;
    (void)cache_in_smem;
    std::int32_t r0             = 0;
    std::int32_t seen           = 0;
    std::int32_t next_target    = static_cast<std::int32_t>(blockIdx.x);

    for (std::int32_t job = j_begin; job < j_end; ++job) {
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
                    *s8_row_meta_mut(x_out_buf, meta_out, lp, row_stride, hidden) = {0.0F, 0.0F};
                }
                next_target += static_cast<std::int32_t>(gridDim.x);
                continue;
            }

            const std::int32_t tok = grp.sorted_tokens[p0 + c];
            const __nv_bfloat16* x_row =
                x + static_cast<std::int64_t>(tok) * static_cast<std::int64_t>(hidden);
            const auto* suh = reinterpret_cast<const __half*>(w.high);

            float amax = 0.0F;
            [[maybe_unused]] uint2 h_reg[RegCache ? 5 : 1];

            if constexpr (RegCache) {
                uint2 xb_reg[5];
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 8;
                    if (kb < k_blocks) {
                        xb_reg[it] = common::load_vec<uint2>(x_row + kb * 128 + lane * 4);
                    }
                }
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 8;
                    if (kb >= k_blocks) { break; }
                    const float2 x01 = common::bf16x2_bits_to_float2(xb_reg[it].x);
                    const float2 x23 = common::bf16x2_bits_to_float2(xb_reg[it].y);

                    float s[4];
                    load_suh_scaled4(suh + kb * 128, lane, s);
                    float v[4] = {x01.x * s[0], x01.y * s[1], x23.x * s[2], x23.y * s[3]};
                    fwht_128_contig_unnorm(v, lane);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                             fmaxf(fabsf(v[2]), fabsf(v[3]))));
                    const __half2 ha = __floats2half2_rn(v[0], v[1]);
                    const __half2 hb = __floats2half2_rn(v[2], v[3]);
                    h_reg[it].x      = *reinterpret_cast<const unsigned*>(&ha);
                    h_reg[it].y      = *reinterpret_cast<const unsigned*>(&hb);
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
            if constexpr (RegCache) {
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 8;
                    if (kb >= k_blocks) { break; }
                    const int k0     = kb * 128 + lane * 4;
                    const float2 fa  = __half22float2(common::half2_from_bits(h_reg[it].x));
                    const float2 fb  = __half22float2(common::half2_from_bits(h_reg[it].y));
                    const float v[4] = {fa.x, fa.y, fb.x, fb.y};
                    qsum += pack_store_s8x4(v, inv, dst + k0);
                }
            } else if (cache_in_smem) {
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
                *s8_row_meta_mut(x_out_buf, meta_out, lp, row_stride, hidden) = {
                    sc, static_cast<float>(tot) * sc};
            }
            __syncthreads();

            next_target += static_cast<std::int32_t>(gridDim.x);
        }
        seen += cols;
    }
}

// ============================================================================
// Multi-Bucket FP16 mid_had[p, 0..I-1] -> per-row INT8 mid_s8 + {scale, xsum}.
// RegCache=true (I <= 2560, k_blocks <= 20): ZERO sMid SMEM, up to 5x MLP prefetch, 8+ CTAs/SM!
// ============================================================================
template <bool RegCache>
__global__ __launch_bounds__(128, RegCache ? 8 : 6) void exl3_quantize_mid_row_s8_kernel(
    __half* mid_had, std::byte* mid_s8_out, S8RowMeta* mid_meta_out, std::int32_t out_row_stride,
    GroupedRoutingBuffers grp, int b_lo, int b_hi, std::int32_t intermediate) {
    const std::int32_t j_begin = grp.meta[4 + 2 * b_lo];
    const std::int32_t j_end   = grp.meta[4 + 2 * b_hi] + grp.meta[5 + 2 * b_hi];
    if (j_begin >= j_end) { return; }

    extern __shared__ __align__(16) __half sMid[];
    __shared__ float s_amax[4];
    __shared__ int s_qsum[4];

    const int tid               = static_cast<int>(threadIdx.x);
    const int warp              = tid >> 5;
    const int lane              = tid & 31;
    const std::int32_t k_blocks = intermediate >> 7;
    (void)sMid;

    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (std::int32_t job = j_begin; job < j_end; ++job) {
        const std::int32_t p0   = grp.job_starts[job];
        const std::int32_t cols = grp.job_counts[job];

        while (next_target >= seen && next_target < seen + cols) {
            const std::int32_t p = p0 + (next_target - seen);
            const __half* row_h  = mid_had + static_cast<std::int64_t>(p) * intermediate;

            float amax = 0.0F;
            [[maybe_unused]] uint2 pk_reg[RegCache ? 5 : 1];

            if constexpr (RegCache) {
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 4;
                    if (kb < k_blocks) {
                        pk_reg[it] = common::load_vec<uint2>(row_h + kb * 128 + lane * 4);
                    }
                }
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 4;
                    if (kb >= k_blocks) { break; }
                    const float2 f01 = __half22float2(common::half2_from_bits(pk_reg[it].x));
                    const float2 f23 = __half22float2(common::half2_from_bits(pk_reg[it].y));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)),
                                             fmaxf(fabsf(f23.x), fabsf(f23.y))));
                }
            } else {
                for (std::int32_t kb = warp; kb < k_blocks; kb += 4) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 pk   = common::load_vec<uint2>(row_h + k0);
                    common::store_vec(sMid + k0, pk);
                    const float2 f01 = __half22float2(common::half2_from_bits(pk.x));
                    const float2 f23 = __half22float2(common::half2_from_bits(pk.y));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)),
                                             fmaxf(fabsf(f23.x), fabsf(f23.y))));
                }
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
            if constexpr (RegCache) {
#pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const std::int32_t kb = warp + it * 4;
                    if (kb >= k_blocks) { break; }
                    const int k0     = kb * 128 + lane * 4;
                    const float2 f01 = __half22float2(common::half2_from_bits(pk_reg[it].x));
                    const float2 f23 = __half22float2(common::half2_from_bits(pk_reg[it].y));
                    const float v[4] = {f01.x, f01.y, f23.x, f23.y};
                    qsum += pack_store_s8x4(v, inv, dst_s8 + k0);
                }
            } else {
                for (std::int32_t kb = warp; kb < k_blocks; kb += 4) {
                    const int k0     = kb * 128 + lane * 4;
                    const uint2 pk   = common::load_vec<uint2>(sMid + k0);
                    const float2 f01 = __half22float2(common::half2_from_bits(pk.x));
                    const float2 f23 = __half22float2(common::half2_from_bits(pk.y));
                    const float v[4] = {f01.x, f01.y, f23.x, f23.y};
                    qsum += pack_store_s8x4(v, inv, dst_s8 + k0);
                }
            }
            qsum = common::warp_sum(qsum);
            if (lane == 0) { s_qsum[warp] = qsum; }
            __syncthreads();

            if (tid == 0) {
                const int tot = (s_qsum[0] + s_qsum[1]) + (s_qsum[2] + s_qsum[3]);
                *s8_row_meta_mut(mid_s8_out, mid_meta_out, p, out_row_stride, intermediate) = {
                    sc, static_cast<float>(tot) * sc};
            }
            __syncthreads();

            next_target += static_cast<std::int32_t>(gridDim.x);
        }
        seen += cols;
    }
}

// ============================================================================
// Register-Direct K=64 INT8 TC GEMM SMEM & Engine (kNWarps=8, kMWarps=1, ZERO sW SMEM!):
//   - NMajor (w1/w3) & KMajor B4 (w2, already 128B full-warp coalesced):
//       * 2-stage sX[2] (16/32 KiB SMEM) + 2x-unrolled 2-Quad (K=128) register QuadTileBatch
//         using true L2 evict-first ld.global.cs.u32 (streaming) / __ldg (cached).
//   - KMajor B2/B3 (w2, 64B/96B tiles):
//       * 3-stage lockstep (sX[3], sCode[3]) cp.async.cg.L2::cache_hint ring buffer with
//         explicit L2::evict_first (streaming) / L2::evict_last (cached) policies!
//         18/21 KiB SMEM (TileM=64 -> 4 CTAs/SM!) / 30/33 KiB (TileM=128 -> 2 CTAs/SM).
//   - sX uses Cache::ca so L2-staged x_w1/x_w3/mid_s8 stay pinned in L2!
// ============================================================================
template <int Bits, bool NMajor, int TileM>
struct Exl3I8K64Smem {
    static constexpr bool kUseSCode       = (!NMajor && Bits != 4);
    static constexpr int kStages          = kUseSCode ? 3 : 2;
    static constexpr int kCodeU32PerStage = kUseSCode ? (4 * 8 * Bits * 8) : 1;
    static constexpr int kEpiCols         = (TileM == 64) ? 32 : 64;
    union {
        struct {
            __align__(16) std::int8_t sX[kStages][2][TileM * 32];
            __align__(16) std::uint32_t sCode[kUseSCode ? kStages : 1][kCodeU32PerStage];
        } main;
        __align__(16) float sTmp[kEpiCols * 128];
    };
};

template <int Bits, bool NMajor, int TileM>
__device__ __forceinline__ void run_exl3_i8_k64_gemm(
    Exl3I8K64Smem<Bits, NMajor, TileM>& smem, const std::byte* x_job_base, std::int32_t row_stride,
    const std::byte* codes, std::int32_t n_blk, std::int32_t n_tiles, std::int32_t k_tiles,
    std::int32_t k_quads, std::int32_t cols, bool cache_weights, int tid, int warp, int lane,
    int ls, int b4_prv, const B3LanePlan& b3_sw, int (&acc)[TileM / 8][4]) {
    constexpr bool kUseSCode    = Exl3I8K64Smem<Bits, NMajor, TileM>::kUseSCode;
    constexpr int kMTiles       = TileM / 8;
    constexpr int kWordsPerTile = 8 * Bits;
    constexpr int kWordsPerKt   = 8 * kWordsPerTile;
    constexpr int kVecsPerKt    = 16 * Bits;      // 32 (B2) / 48 (B3)
    constexpr int kVecsPerStage = 4 * kVecsPerKt; // 128 (B2) / 192 (B3)

#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        acc[mi][0] = 0;
        acc[mi][1] = 0;
        acc[mi][2] = 0;
        acc[mi][3] = 0;
    }

    const int b4_m     = lane >> 3;
    const int b4_r_off = (lane & 7) + ((b4_m >> 1) << 3);
    const int b4_c_off = (b4_m & 1) << 4;

    const int cp_r                = (TileM == 64) ? (tid >> 2) : (tid >> 1);
    const int cp_sub0             = (TileM == 64) ? ((tid >> 1) & 1) : 0;
    const int cp_c                = (tid & 1) << 4;
    const int active_rows         = max(32, (cols + 15) & ~15);
    const bool cp_needed          = (cp_r < active_rows);
    const int safe_cp_r           = (cp_r < cols) ? cp_r : 0;
    const int cp_valid_bytes      = (cp_r < cols) ? 16 : 0;
    const std::int32_t cp_row_off = safe_cp_r * row_stride;

    auto issue_cp_x_nocommit = [&](int stage, int kq) {
        if (!cp_needed) { return; }
        if constexpr (TileM == 64) {
            common::cp_async_zfill<16, Cache::ca>(
                smem.main.sX[stage][cp_sub0] + cp_r * 32 + swz_s8_32(cp_r, cp_c),
                x_job_base + cp_row_off + kq * 64 + cp_sub0 * 32 + cp_c, cp_valid_bytes);
        } else {
            const std::byte* src0 = x_job_base + cp_row_off + kq * 64 + cp_c;
            const int dst_off     = cp_r * 32 + swz_s8_32(cp_r, cp_c);
            common::cp_async_zfill<16, Cache::ca>(smem.main.sX[stage][0] + dst_off, src0,
                                                  cp_valid_bytes);
            common::cp_async_zfill<16, Cache::ca>(smem.main.sX[stage][1] + dst_off, src0 + 32,
                                                  cp_valid_bytes);
        }
    };

    auto preload_b4 = [&](int stage, int sub, unsigned (&b)[2][4]) {
        const std::int8_t* sX_sub = smem.main.sX[stage][sub];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int br = p * 16 + b4_r_off;
            common::ldmatrix_x4(b[p][0], b[p][1], b[p][2], b[p][3],
                                common::smem_addr(sX_sub + br * 32 + swz_s8_32(br, b4_c_off)));
        }
    };

    auto run_mma_burst = [&]<int MPairs>(const std::int8_t* sX_sub, unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned (&b)[2][4]) {
#pragma unroll
        for (int p = 0; p < MPairs; ++p) {
            const int slot = p & 1;
            common::mma_s8(acc[2 * p + 0][0], acc[2 * p + 0][1], acc[2 * p + 0][2],
                           acc[2 * p + 0][3], a0, a1, a2, a3, b[slot][0], b[slot][1]);
            common::mma_s8(acc[2 * p + 1][0], acc[2 * p + 1][1], acc[2 * p + 1][2],
                           acc[2 * p + 1][3], a0, a1, a2, a3, b[slot][2], b[slot][3]);
            if (p + 2 < MPairs) {
                const int br = (p + 2) * 16 + b4_r_off;
                common::ldmatrix_x4(b[slot][0], b[slot][1], b[slot][2], b[slot][3],
                                    common::smem_addr(sX_sub + br * 32 + swz_s8_32(br, b4_c_off)));
            }
        }
    };

    auto compute_sub_regs = [&](int stage, int sub, unsigned a0, unsigned a1, unsigned a2,
                                unsigned a3, unsigned (&b)[2][4]) {
        const std::int8_t* sX_sub = smem.main.sX[stage][sub];
        if constexpr (TileM == 64) {
            if (cols > 48) { run_mma_burst.template operator()<4>(sX_sub, a0, a1, a2, a3, b); }
            else if (cols > 32) { run_mma_burst.template operator()<3>(sX_sub, a0, a1, a2, a3, b); }
            else { run_mma_burst.template operator()<2>(sX_sub, a0, a1, a2, a3, b); }
        } else {
            if (cols > 112) { run_mma_burst.template operator()<8>(sX_sub, a0, a1, a2, a3, b); }
            else if (cols > 96) { run_mma_burst.template operator()<7>(sX_sub, a0, a1, a2, a3, b); }
            else if (cols > 80) { run_mma_burst.template operator()<6>(sX_sub, a0, a1, a2, a3, b); }
            else if (cols > 64) { run_mma_burst.template operator()<5>(sX_sub, a0, a1, a2, a3, b); }
            else if (cols > 32) { run_mma_burst.template operator()<4>(sX_sub, a0, a1, a2, a3, b); }
            else { run_mma_burst.template operator()<2>(sX_sub, a0, a1, a2, a3, b); }
        }
    };

    if constexpr (!kUseSCode) {
        const int w_nt = n_blk * 8 + warp;

        auto decode_quad_sub = [&]<int Sub>(const QuadTileBatch<Bits, NMajor, false, true>& q,
                                            unsigned& a0, unsigned& a1, unsigned& a2,
                                            unsigned& a3) {
            std::uint32_t c[8];
            q.template extract_mma_s8<Sub * 2 + 0>(ls, b4_prv, b3_sw, c);
            codes_half_to_mma_s8_a(c, lane, a0, a1);
            q.template extract_mma_s8<Sub * 2 + 1>(ls, b4_prv, b3_sw, c);
            codes_half_to_mma_s8_a(c, lane, a2, a3);
        };

        // 2x-unrolled 2-Quad (K=128) direct register weight prefetch with true L2 evict-first!
        QuadTileBatch<Bits, NMajor, false, true> q0, q1;
        q0.load_mma_s8(codes, w_nt, 0, n_tiles, k_tiles, lane, ls, cache_weights);
        if (k_quads > 1) {
            q1.load_mma_s8(codes, w_nt, 4, n_tiles, k_tiles, lane, ls, cache_weights);
        }
        issue_cp_x_nocommit(0, 0);
        common::cp_commit();
        if (k_quads > 1) {
            issue_cp_x_nocommit(1, 1);
            common::cp_commit();
            common::cp_wait<1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        auto run_stage_quad = [&](int stage, int kq_idx,
                                  QuadTileBatch<Bits, NMajor, false, true>& q_cur) {
            {
                unsigned b[2][4];
                preload_b4(stage, 0, b);
                unsigned a0, a1, a2, a3;
                decode_quad_sub.template operator()<0>(q_cur, a0, a1, a2, a3);
                compute_sub_regs(stage, 0, a0, a1, a2, a3, b);
            }
            {
                unsigned b[2][4];
                preload_b4(stage, 1, b);
                unsigned a0, a1, a2, a3;
                decode_quad_sub.template operator()<1>(q_cur, a0, a1, a2, a3);
                if (kq_idx + 2 < k_quads) {
                    q_cur.load_mma_s8(codes, w_nt, (kq_idx + 2) * 4, n_tiles, k_tiles, lane, ls,
                                      cache_weights);
                }
                compute_sub_regs(stage, 1, a0, a1, a2, a3, b);
            }
            if (kq_idx + 1 < k_quads) {
                common::cp_wait<0>();
                __syncthreads();
                if (kq_idx + 2 < k_quads) {
                    issue_cp_x_nocommit(stage, kq_idx + 2);
                    common::cp_commit();
                }
            }
        };

#pragma unroll 1
        for (int kq = 0; kq < k_quads; kq += 2) {
            run_stage_quad(0, kq, q0);
            if (kq + 1 < k_quads) { run_stage_quad(1, kq + 1, q1); }
        }
    } else {
        const int code_kt            = tid / kVecsPerKt;
        const int code_vec           = tid - code_kt * kVecsPerKt;
        const std::uint64_t w_policy = cache_weights ? common::l2_retained_policy()
                                                     : common::l2_streaming_policy();

        auto issue_cp_code_nocommit = [&](int st, int kq) {
            if (tid < kVecsPerStage) {
                const auto* src =
                    exl3_tile_ptr<Bits, false>(codes, n_blk * 8, kq * 4 + code_kt, n_tiles,
                                               k_tiles) +
                    code_vec * 4;
                std::uint32_t* dst = &smem.main.sCode[st][code_kt * kWordsPerKt + code_vec * 4];
                if (cache_weights) {
                    common::cp_async_cache_hint<Cache::ca>(dst, src, 16, w_policy);
                } else {
                    common::cp_async_cache_hint<Cache::cg>(dst, src, 16, w_policy);
                }
            }
        };

        auto decode_scode_sub_regs = [&](int st, int sub, unsigned& a0, unsigned& a1, unsigned& a2,
                                         unsigned& a3) {
            const int kt0 = sub * 2;
            const int kt1 = kt0 + 1;
            std::uint32_t c[8];
            const std::uint32_t raw0 =
                (lane < kWordsPerTile)
                    ? smem.main.sCode[st][kt0 * kWordsPerKt + warp * kWordsPerTile + lane]
                    : 0U;
            extract_tile_codes_mma_s8<Bits>(raw0, ls, b4_prv, b3_sw, c);
            codes_half_to_mma_s8_a(c, lane, a0, a1);

            const std::uint32_t raw1 =
                (lane < kWordsPerTile)
                    ? smem.main.sCode[st][kt1 * kWordsPerKt + warp * kWordsPerTile + lane]
                    : 0U;
            extract_tile_codes_mma_s8<Bits>(raw1, ls, b4_prv, b3_sw, c);
            codes_half_to_mma_s8_a(c, lane, a2, a3);
        };

        // 3-stage lockstep (sX[3], sCode[3]) ring buffer with L2::evict_first streaming policy!
        issue_cp_code_nocommit(0, 0);
        issue_cp_x_nocommit(0, 0);
        common::cp_commit();
        if (k_quads > 1) {
            issue_cp_code_nocommit(1, 1);
            issue_cp_x_nocommit(1, 1);
        }
        common::cp_commit();
        if (k_quads > 2) {
            issue_cp_code_nocommit(2, 2);
            issue_cp_x_nocommit(2, 2);
        }
        common::cp_commit();
        common::cp_wait<2>();
        __syncthreads();

        int st = 0;
#pragma unroll 1
        for (int kq = 0; kq < k_quads; ++kq) {
            {
                unsigned b[2][4];
                preload_b4(st, 0, b);
                unsigned a0, a1, a2, a3;
                decode_scode_sub_regs(st, 0, a0, a1, a2, a3);
                compute_sub_regs(st, 0, a0, a1, a2, a3, b);
            }
            {
                unsigned b[2][4];
                preload_b4(st, 1, b);
                unsigned a0, a1, a2, a3;
                decode_scode_sub_regs(st, 1, a0, a1, a2, a3);
                compute_sub_regs(st, 1, a0, a1, a2, a3, b);
            }

            if (kq + 1 < k_quads) {
                common::cp_wait<1>();
                __syncthreads();
                if (kq + 3 < k_quads) {
                    issue_cp_code_nocommit(st, kq + 3);
                    issue_cp_x_nocommit(st, kq + 3);
                }
                common::cp_commit();
                st = (st == 2) ? 0 : (st + 1);
            }
        }
        common::cp_wait<0>();
    }
    __syncthreads();
}

// ============================================================================
// Unified Register-Direct K=64 INT8 TC GateUp (TileM in {64, 128}):
//   - Handles contiguous bucket range [b_exec_lo .. b_exec_hi] in ONE launch!
//   - Per-job L2 cache policy: streaming (evict_first) for b < b_cache_start,
//     retained (evict_last) for b >= b_cache_start.
// ============================================================================
template <int Bits, bool NMajor, int TileM>
__global__ __launch_bounds__(256, (TileM == 64) ? (Exl3I8K64Smem<Bits, NMajor, TileM>::kUseSCode ? 4 : 3) : 2)
void exl3_grouped_i8_gate_up_kernel(
    const std::byte* __restrict__ x_w1_buf, const std::byte* __restrict__ x_w3_buf,
    const S8RowMeta* __restrict__ meta_w1, const S8RowMeta* __restrict__ meta_w3,
    std::int32_t row_stride, ExpertMatrixDeviceView gate_bank, ExpertMatrixDeviceView up_bank,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, int b_all_lo, int b_exec_lo,
    int b_exec_hi, int b_cache_start, std::int32_t r_beg, std::int32_t r_end, int pass_begin,
    int pass_end, MoeActivationSpec act, __half* __restrict__ mid_had, std::int32_t hidden,
    std::int32_t intermediate) {
    const std::int32_t j_exec_begin = grp.meta[4 + 2 * b_exec_lo];
    const std::int32_t j_exec_end   = grp.meta[4 + 2 * b_exec_hi] + grp.meta[5 + 2 * b_exec_hi];
    if (j_exec_begin >= j_exec_end) { return; }

    constexpr int kWarps      = 8;
    constexpr int kMTiles     = TileM / 8;
    constexpr int kEpiCols    = (TileM == 64) ? 32 : 64;
    constexpr int kEpiMTiles  = kEpiCols / 8;
    constexpr int kEpiBatches = 2;

    auto& smem = *reinterpret_cast<Exl3I8K64Smem<Bits, NMajor, TileM>*>(
        common::shared_storage<sizeof(Exl3I8K64Smem<Bits, NMajor, TileM>)>());
    __shared__ std::int32_t s_r_prefix;
    __shared__ std::int32_t s_r_exec_end;
    __shared__ S8RowMeta s_meta[TileM];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    std::int32_t r0 = 0;
    if (r_beg >= 0) {
        const std::int32_t j_all_begin = grp.meta[4 + 2 * b_all_lo];
        if (warp == 0) {
            std::int32_t pre = 0;
            for (std::int32_t j = j_all_begin + lane; j < j_exec_begin; j += 32) {
                pre += grp.job_counts[j];
            }
            pre = common::warp_sum(pre);
            std::int32_t ex = 0;
            for (std::int32_t j = j_exec_begin + lane; j < j_exec_end; j += 32) {
                ex += grp.job_counts[j];
            }
            ex = common::warp_sum(ex);
            if (lane == 0) {
                s_r_prefix   = pre;
                s_r_exec_end = pre + ex;
            }
        }
        __syncthreads();
        if (r_beg >= s_r_exec_end || r_end <= s_r_prefix) { return; }
        r0 = s_r_prefix;
    }

    const std::int32_t j_cache_begin =
        (b_cache_start <= b_exec_hi) ? grp.meta[4 + 2 * b_cache_start] : j_exec_end;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    const int ls           = lane_swap_mma_s8(lane);
    const int b4_prv       = b4_prv_lane_mma_s8(lane);
    const B3LanePlan b3_sw = B3LanePlan::make(ls);
    const int r0_o         = warp * 16 + gid;
    const int r1_o         = r0_o + 8;

    const std::int32_t i_blks  = intermediate >> 7;
    const std::int32_t n_tiles = intermediate >> 4;
    const std::int32_t k_tiles = hidden >> 4;
    const std::int32_t k_quads = hidden >> 6;

    std::int32_t seen        = 0;
    std::int32_t next_target = static_cast<std::int32_t>(blockIdx.x);

    for (std::int32_t job = j_exec_begin; job < j_exec_end; ++job) {
        const std::int32_t cols = grp.job_counts[job];
        const std::int32_t jr0  = r0;
        r0 += cols;
        if (r_beg >= 0) {
            if (jr0 < r_beg) { continue; }
            if (jr0 >= r_end) { break; }
        }

        const bool cache_weights = (job >= j_cache_begin);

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

            int acc[kMTiles][4];
            float* sTmp     = smem.sTmp;
            const float s_k = kMul1Int8Scale * kInvSqrt128;

#pragma unroll 1
            for (int pass = pass_begin; pass < pass_end; ++pass) {
                const std::byte* x_buf    = (pass == 0) ? x_w1_buf : x_w3_buf;
                const S8RowMeta* meta_cur = (pass == 0) ? meta_w1 : meta_w3;
                const auto w_cur = resolve_expert_matrix((pass == 0) ? gate_bank : up_bank, exp);
                const std::int32_t p0  = grp.job_starts[job];
                const std::int32_t lp0 = (r_beg < 0) ? p0 : (jr0 - r_beg);
                const std::byte* x_job_base =
                    x_buf + static_cast<std::int64_t>(lp0) * static_cast<std::int64_t>(row_stride);

                run_exl3_i8_k64_gemm<Bits, NMajor, TileM>(
                    smem, x_job_base, row_stride, w_cur.codes, i_blk, n_tiles, k_tiles, k_quads,
                    cols, cache_weights, tid, warp, lane, ls, b4_prv, b3_sw, acc);

                if (tid < cols) {
                    s_meta[tid] = *s8_row_meta(x_buf, meta_cur, lp0 + tid, row_stride, hidden);
                }
                __syncthreads();

                const uint2 svb = common::load_vec<uint2>(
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

#pragma unroll
                    for (int lm = 0; lm < kEpiMTiles; ++lm) {
                        const int mi  = q * kEpiMTiles + lm;
                        const int lc0 = lm * 8 + 2 * lid;
                        const int lc1 = lc0 + 1;
                        if (lc0 < c_cnt) {
                            const float sc0 = s_meta[c_base + lc0].scale;
                            sTmp[lc0 * 128 + swz_out_f32(lc0, r0_o)] =
                                static_cast<float>(acc[mi][0]) * sc0;
                            sTmp[lc0 * 128 + swz_out_f32(lc0, r1_o)] =
                                static_cast<float>(acc[mi][2]) * sc0;
                        }
                        if (lc1 < c_cnt) {
                            const float sc1 = s_meta[c_base + lc1].scale;
                            sTmp[lc1 * 128 + swz_out_f32(lc1, r0_o)] =
                                static_cast<float>(acc[mi][1]) * sc1;
                            sTmp[lc1 * 128 + swz_out_f32(lc1, r1_o)] =
                                static_cast<float>(acc[mi][3]) * sc1;
                        }
                    }
                    __syncthreads();

                    for (int lc = warp; lc < c_cnt; lc += kWarps) {
                        const int c     = c_base + lc;
                        const float4 z4 =
                            common::load_vec<float4>(sTmp + lc * 128 + swz_out_f32(lc, lane * 4));
                        float v[4] = {z4.x, z4.y, z4.z, z4.w};
                        fwht_128_contig_unnorm(v, lane);
                        const float xsum  = s_meta[c].xsum;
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
// Unified Register-Direct K=64 Coalesced INT8 TC Down (TileM in {64, 128}):
//   - Handles contiguous bucket range [b_exec_lo .. b_exec_hi] in ONE launch!
//   - 3-stage (sX[3], sCode[3]) for ALL B2/B3/B4 + ZERO sW SMEM -> 4 CTAs/SM (TileM=64 B2/B3)!
// ============================================================================
template <int Bits, bool NMajor, int TileM>
__global__ __launch_bounds__(256, (TileM == 64) ? (Exl3I8K64Smem<Bits, NMajor, TileM>::kUseSCode ? 4 : 3) : 2)
void exl3_grouped_i8_down_kernel(
    const std::byte* __restrict__ mid_s8, const S8RowMeta* __restrict__ mid_meta,
    std::int32_t row_stride, ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp,
    int b_exec_lo, int b_exec_hi, int b_cache_start, float* __restrict__ routed_sum,
    std::int32_t hidden, std::int32_t intermediate, std::int32_t row_window,
    std::int32_t h_blk_beg, std::int32_t h_blk_end, std::int32_t out_stride) {
    const std::int32_t j_begin = grp.meta[4 + 2 * b_exec_lo];
    const std::int32_t j_end   = grp.meta[4 + 2 * b_exec_hi] + grp.meta[5 + 2 * b_exec_hi];
    const std::int32_t num_jobs = j_end - j_begin;
    if (num_jobs <= 0) { return; }

    const std::int32_t j_cache_begin =
        (b_cache_start <= b_exec_hi) ? grp.meta[4 + 2 * b_cache_start] : j_end;

    constexpr int kWarps      = 8;
    constexpr int kMTiles     = TileM / 8;
    constexpr int kEpiCols    = (TileM == 64) ? 32 : 64;
    constexpr int kEpiMTiles  = kEpiCols / 8;
    constexpr int kEpiBatches = 2;

    auto& smem = *reinterpret_cast<Exl3I8K64Smem<Bits, NMajor, TileM>*>(
        common::shared_storage<sizeof(Exl3I8K64Smem<Bits, NMajor, TileM>)>());
    __shared__ S8RowMeta s_meta[TileM];
    __shared__ std::int32_t s_tok[TileM];
    __shared__ float s_rw[TileM];

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int ls           = lane_swap_mma_s8(lane);
    const int b4_prv       = b4_prv_lane_mma_s8(lane);
    const B3LanePlan b3_sw = B3LanePlan::make(ls);

    const std::int32_t h_blks  = h_blk_end - h_blk_beg;
    const std::int32_t total   = num_jobs * h_blks;

    for (std::int32_t work = static_cast<std::int32_t>(blockIdx.x); work < total;
         work += static_cast<std::int32_t>(gridDim.x)) {
        std::int32_t rel_job   = 0;
        std::int32_t local_blk = 0;
        if (row_window > 0 && row_window < h_blks) {
            const std::int32_t full_wins  = h_blks / row_window;
            const std::int32_t full_tasks = full_wins * row_window * num_jobs;
            if (work < full_tasks) {
                const std::int32_t w_sz  = num_jobs * row_window;
                const std::int32_t w_idx = work / w_sz;
                const std::int32_t rem   = work - w_idx * w_sz;
                rel_job                  = rem / row_window;
                local_blk                = w_idx * row_window + (rem - rel_job * row_window);
            } else {
                const std::int32_t rem    = work - full_tasks;
                const std::int32_t last_w = h_blks - full_wins * row_window;
                rel_job                   = rem / last_w;
                local_blk                 = full_wins * row_window + (rem - rel_job * last_w);
            }
        } else {
            rel_job   = work / h_blks;
            local_blk = work - rel_job * h_blks;
        }
        const std::int32_t h_blk = h_blk_beg + local_blk;

        const std::int32_t job  = j_begin + rel_job;
        const std::int32_t exp  = grp.job_experts[job];
        const std::int32_t p0   = grp.job_starts[job];
        const std::int32_t cols = grp.job_counts[job];

        const auto mat = resolve_expert_matrix(down_bank, exp);
        if (!mat.valid) { continue; }

        const bool cache_weights = (job >= j_cache_begin);

        int acc[kMTiles][4];
        const std::byte* x_job_base =
            mid_s8 + static_cast<std::int64_t>(p0) * static_cast<std::int64_t>(row_stride);

        run_exl3_i8_k64_gemm<Bits, NMajor, TileM>(
            smem, x_job_base, row_stride, mat.codes, h_blk, hidden >> 4, intermediate >> 4,
            intermediate >> 6, cols, cache_weights, tid, warp, lane, ls, b4_prv, b3_sw, acc);

        // Coalesced CTA-wide prefetch of row meta, token ids, and routing weights into SMEM once!
        if (tid < cols) {
            s_meta[tid] = *s8_row_meta(mid_s8, mid_meta, p0 + tid, row_stride, intermediate);
            s_tok[tid]  = grp.sorted_tokens[p0 + tid];
            s_rw[tid]   = grp.sorted_weights[p0 + tid];
        }
        __syncthreads();

        // ---- 2-Batch Epilogue reusing smem.sTmp[kEpiCols * 128] ----
        const int gid     = lane >> 2;
        const int lid     = lane & 3;
        const int r0      = warp * 16 + gid;
        const int r1      = r0 + 8;
        float* sTmp       = smem.sTmp;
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

#pragma unroll
            for (int lm = 0; lm < kEpiMTiles; ++lm) {
                const int mi  = q * kEpiMTiles + lm;
                const int lc0 = lm * 8 + 2 * lid;
                const int lc1 = lc0 + 1;
                if (lc0 < c_cnt) {
                    const float sc0 = s_meta[c_base + lc0].scale;
                    sTmp[lc0 * 128 + swz_out_f32(lc0, r0)] = static_cast<float>(acc[mi][0]) * sc0;
                    sTmp[lc0 * 128 + swz_out_f32(lc0, r1)] = static_cast<float>(acc[mi][2]) * sc0;
                }
                if (lc1 < c_cnt) {
                    const float sc1 = s_meta[c_base + lc1].scale;
                    sTmp[lc1 * 128 + swz_out_f32(lc1, r0)] = static_cast<float>(acc[mi][1]) * sc1;
                    sTmp[lc1 * 128 + swz_out_f32(lc1, r1)] = static_cast<float>(acc[mi][3]) * sc1;
                }
            }
            __syncthreads();

            for (int lc = warp; lc < c_cnt; lc += kWarps) {
                const int c     = c_base + lc;
                const float4 z4 =
                    common::load_vec<float4>(sTmp + lc * 128 + swz_out_f32(lc, lane * 4));
                float v[4] = {z4.x, z4.y, z4.z, z4.w};
                fwht_128_contig_unnorm(v, lane);

                const float bias0 =
                    (lane == 0) ? (kSqrt128 * kMul1Int8Bias * s_meta[c].xsum) : 0.0F;
                const float rw    = s_rw[c];
                const float o0    = fmaf(v[0], s_k, bias0) * sv[0] * rw;
                const float o1    = (v[1] * s_k) * sv[1] * rw;
                const float o2    = (v[2] * s_k) * sv[2] * rw;
                const float o3    = (v[3] * s_k) * sv[3] * rw;

                const std::int32_t tok = s_tok[c];
                red_global_add_v4(
                    routed_sum + static_cast<std::int64_t>(tok) * out_stride +
                        local_blk * 128 + lane * 4,
                    o0, o1, o2, o3);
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
                                    int b_lo, int b_hi, int b_cache_start, __half* mid_had,
                                    std::byte* stage_buf, std::size_t stage_bytes, int sm_count,
                                    std::size_t l2_bytes, int device_id, cudaStream_t stream) {
    const std::int32_t H          = spec.ffn.hidden;
    const std::int32_t I          = spec.ffn.intermediate;
    const std::int32_t A          = tokens * spec.top_k;
    // Separate contiguous S8RowMeta arrays keep INT8 rows 128-byte aligned (zero split 32B sectors).
    const std::int32_t row_stride     = H;
    const std::size_t bytes_per_row   = static_cast<std::size_t>(H) + sizeof(S8RowMeta);

    const bool reg_cache_one        = (H <= 5120);
    const bool reg_cache_dual       = (H <= 5120);
    const bool cache_smem_dual      = !reg_cache_dual && (static_cast<std::size_t>(H) * 4U <= 48U * 1024U);
    const bool cache_smem_one       = !reg_cache_one && (static_cast<std::size_t>(H) * 2U <= 48U * 1024U);
    const std::size_t pre_smem_dual = cache_smem_dual ? (static_cast<std::size_t>(H) * 4U) : 0U;
    const std::size_t pre_smem_one  = cache_smem_one ? (static_cast<std::size_t>(H) * 2U) : 0U;
    const int grid_pre              = std::max(1, sm_count * 4);
    const int grid_gemm64           = std::max(1, sm_count * 6);
    const int grid_gemm128          = std::max(1, sm_count * 4);

    int active_hi = b_lo;
    for (int b = b_lo; b <= b_hi; ++b) {
        if (b == 0 || tokens > tiles.upper[b - 1]) { active_hi = b; }
    }

    // Split active INT8 buckets into <=2 tile-width groups: TileM=64 (first) and TileM=128 (rest).
    int b64_hi = b_lo - 1;
    for (int b = b_lo; b <= active_hi; ++b) {
        if (tiles.columns[b] <= 64) { b64_hi = b; }
        else { break; }
    }
    const int b128_lo = b64_hi + 1;

    // Use the full available staging buffer (routed_sum) instead of tiny L2-sized slices:
    // on large T, 19 tiny chunks suffer severe per-chunk wave quantization tails while still
    // evicting x_w1/x_w3 due to BF16 x reads; using full stage_bytes cuts chunks 6x (3 vs 19 at
    // T=4096), keeps all 9 i_blk CTAs per job co-scheduled on L2-hot x_w1/x_w3, and maximizes
    // suh1/suh3 SMEM reuse in pretransform.
    const std::size_t l2_cap    = (l2_bytes > 0U) ? (l2_bytes * 7U / 12U) : (14U * 1024U * 1024U);
    const std::size_t cap_bytes = std::min(stage_bytes, l2_cap);
    const std::size_t one_proj_bytes =
        ((static_cast<std::size_t>(A) * static_cast<std::size_t>(row_stride) + 15U) &
         ~std::size_t{15U}) +
        static_cast<std::size_t>(A) * sizeof(S8RowMeta);
    const std::size_t two_proj_bytes = ((one_proj_bytes + 15U) & ~std::size_t{15U}) * 2U;
    const std::int32_t j_max_all     = std::min<std::int32_t>(tiles.columns[active_hi], tokens);
    const std::size_t max_rows_dual  =
        (cap_bytes > 64U) ? ((cap_bytes - 64U) / (2U * bytes_per_row)) : 1U;

    auto launch_pre_fused = [&](std::int32_t r_beg, std::int32_t r_end, std::byte* x_w1,
                                std::byte* x_w3, S8RowMeta* m_w1, S8RowMeta* m_w3) {
        if (reg_cache_dual) {
            exl3_pretransform_x_s8_fused_kernel<true><<<grid_pre, 256, pre_smem_dual, stream>>>(
                x, bank.gate_up, bank.up, grp, b_lo, active_hi, r_beg, r_end, x_w1, x_w3, m_w1,
                m_w3, row_stride, H, cache_smem_dual);
        } else {
            exl3_pretransform_x_s8_fused_kernel<false><<<grid_pre, 256, pre_smem_dual, stream>>>(
                x, bank.gate_up, bank.up, grp, b_lo, active_hi, r_beg, r_end, x_w1, x_w3, m_w1,
                m_w3, row_stride, H, cache_smem_dual);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    auto launch_pre_one = [&](const ExpertMatrixDeviceView& proj_bank, std::int32_t r_beg,
                              std::int32_t r_end, std::byte* x_out, S8RowMeta* m_out,
                              bool use_global_p) {
        if (reg_cache_one) {
            exl3_pretransform_x_s8_one_kernel<true><<<grid_pre, 256, 0, stream>>>(
                x, proj_bank, grp, b_lo, active_hi, r_beg, r_end, x_out, m_out, row_stride, H,
                false, use_global_p);
        } else {
            exl3_pretransform_x_s8_one_kernel<false><<<grid_pre, 256, pre_smem_one, stream>>>(
                x, proj_bank, grp, b_lo, active_hi, r_beg, r_end, x_out, m_out, row_stride, H,
                cache_smem_one, use_global_p);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    auto launch_gemm_groups = [&](std::byte* x_w1, std::byte* x_w3, S8RowMeta* m_w1,
                                  S8RowMeta* m_w3, std::int32_t r_beg, std::int32_t r_end,
                                  int pass_begin, int pass_end) {
        dispatch_exl3_cfg(
            spec.ffn.gate_up_qtype, spec.ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
                auto launch_group = [&]<int TM>(int exec_lo, int exec_hi) {
                    constexpr auto kKernel = exl3_grouped_i8_gate_up_kernel<Bits, NMajor, TM>;
                    const int smem_b =
                        common::prepare_shared<sizeof(Exl3I8K64Smem<Bits, NMajor, TM>), kKernel>(
                            device_id);
                    kKernel<<<(TM == 64 ? grid_gemm64 : grid_gemm128), 256, smem_b, stream>>>(
                        x_w1, x_w3, m_w1, m_w3, row_stride, bank.gate_up, bank.up, bank.down, grp,
                        b_lo, exec_lo, exec_hi, b_cache_start, r_beg, r_end, pass_begin, pass_end,
                        spec.ffn.activation, mid_had, H, I);
                };
                if (b64_hi >= b_lo) { launch_group.template operator()<64>(b_lo, b64_hi); }
                if (b128_lo <= active_hi) {
                    launch_group.template operator()<128>(b128_lo, active_hi);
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
        const std::size_t data_bytes =
            (static_cast<std::size_t>(A) * static_cast<std::size_t>(row_stride) + 15U) &
            ~std::size_t{15U};
        auto* meta_ptr = reinterpret_cast<S8RowMeta*>(stage_buf + data_bytes);
        for (int pass = 0; pass < 2; ++pass) {
            const ExpertMatrixDeviceView proj_bank = (pass == 0) ? bank.gate_up : bank.up;
            std::byte* w1_ptr                      = (pass == 0) ? stage_buf : nullptr;
            std::byte* w3_ptr                      = (pass == 1) ? stage_buf : nullptr;
            S8RowMeta* m1_ptr                      = (pass == 0) ? meta_ptr : nullptr;
            S8RowMeta* m3_ptr                      = (pass == 1) ? meta_ptr : nullptr;
            launch_pre_one(proj_bank, 0, A, stage_buf, meta_ptr, true);
            launch_gemm_groups(w1_ptr, w3_ptr, m1_ptr, m3_ptr, -1, A, pass, pass + 1);
        }
    } else if (force_split_pass) {
        const std::size_t max_rows_one =
            (cap_bytes > 32U) ? ((cap_bytes - 32U) / bytes_per_row) : 1U;
        const std::int32_t r_chunk =
            std::max<std::int32_t>(1, static_cast<std::int32_t>(max_rows_one) - j_max_all);
        const std::size_t data_bytes =
            (max_rows_one * static_cast<std::size_t>(row_stride) + 15U) & ~std::size_t{15U};
        auto* meta_ptr = reinterpret_cast<S8RowMeta*>(stage_buf + data_bytes);
        for (std::int32_t r_beg = 0; r_beg < A; r_beg += r_chunk) {
            const std::int32_t r_end = std::min<std::int32_t>(A, r_beg + r_chunk);
            for (int pass = 0; pass < 2; ++pass) {
                const ExpertMatrixDeviceView proj_bank = (pass == 0) ? bank.gate_up : bank.up;
                std::byte* w1_ptr                      = (pass == 0) ? stage_buf : nullptr;
                std::byte* w3_ptr                      = (pass == 1) ? stage_buf : nullptr;
                S8RowMeta* m1_ptr                      = (pass == 0) ? meta_ptr : nullptr;
                S8RowMeta* m3_ptr                      = (pass == 1) ? meta_ptr : nullptr;
                launch_pre_one(proj_bank, r_beg, r_end, stage_buf, meta_ptr, false);
                launch_gemm_groups(w1_ptr, w3_ptr, m1_ptr, m3_ptr, r_beg, r_end, pass, pass + 1);
            }
        }
    } else {
        const std::size_t rows_per_proj =
            (two_proj_bytes <= cap_bytes) ? static_cast<std::size_t>(A) : max_rows_dual;
        const std::int32_t r_chunk =
            (two_proj_bytes <= cap_bytes)
                ? A
                : std::max<std::int32_t>(1, static_cast<std::int32_t>(rows_per_proj) - j_max_all);
        const std::size_t proj_data_b =
            (rows_per_proj * static_cast<std::size_t>(row_stride) + 15U) & ~std::size_t{15U};
        const std::size_t proj_meta_b =
            (rows_per_proj * sizeof(S8RowMeta) + 15U) & ~std::size_t{15U};
        const std::size_t half_bytes = proj_data_b + proj_meta_b;
        std::byte* x_w1_buf          = stage_buf;
        auto* meta_w1                = reinterpret_cast<S8RowMeta*>(x_w1_buf + proj_data_b);
        std::byte* x_w3_buf          = stage_buf + half_bytes;
        auto* meta_w3                = reinterpret_cast<S8RowMeta*>(x_w3_buf + proj_data_b);

        for (std::int32_t r_beg = 0; r_beg < A; r_beg += r_chunk) {
            const std::int32_t r_end = std::min<std::int32_t>(A, r_beg + r_chunk);
            launch_pre_fused(r_beg, r_end, x_w1_buf, x_w3_buf, meta_w1, meta_w3);
            launch_gemm_groups(x_w1_buf, x_w3_buf, meta_w1, meta_w3, r_beg, r_end, 0, 2);
        }
    }
}

// ============================================================================
// L2-Pinned Windowed Finalize (+ inline zeroing of win_buf for the next window!):
//   Reads contiguous win_buf[tokens, win_h] (<= 8 MiB, 100% L2 resident), adds
//   optional shared_out / residual, streams BF16/FP32 out[tokens, h_beg..h_beg+win_h),
//   and zeroes win_buf in-place when zero_after_read=true (ZERO DRAM routed_sum!).
// ============================================================================
template <bool OutFp32, bool AddRes, bool ZeroAfterRead>
__global__ void finalize_routed_sum_window_kernel(
    float* __restrict__ win_buf, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DeviceValidity validity, std::int32_t hidden, std::int32_t h_beg,
    std::int32_t win_h, std::int32_t tokens) {
    const std::int32_t t       = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t local_h = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (t >= tokens || local_h >= win_h) { return; }

    const std::int64_t win_off = static_cast<std::int64_t>(t) * win_h + local_h;
    const std::int64_t out_off = static_cast<std::int64_t>(t) * hidden + h_beg + local_h;
    const bool valid           = validity.is_valid(t, tokens);

    const float4 rs = *reinterpret_cast<const float4*>(win_buf + win_off);
    if constexpr (ZeroAfterRead) {
        *reinterpret_cast<float4*>(win_buf + win_off) = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }

    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if constexpr (AddRes) {
        if constexpr (OutFp32) {
            asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(acc.x), "=f"(acc.y), "=f"(acc.z), "=f"(acc.w)
                         : "l"(static_cast<const float*>(residual) + out_off));
        } else {
            const uint2 rb  = ld_uint2_cs(static_cast<const __nv_bfloat16*>(residual) + out_off);
            const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
            const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
            acc             = make_float4(r0.x, r0.y, r1.x, r1.y);
        }
    }

    if (valid) {
        acc.x += rs.x;
        acc.y += rs.y;
        acc.z += rs.z;
        acc.w += rs.w;
        if (shared_out) {
            const float sc  = shared_coeff ? shared_coeff[t] : 1.0F;
            const uint2 sb  = ld_uint2_cs(shared_out + out_off);
            const float2 s0 = common::bf16x2_bits_to_float2(sb.x);
            const float2 s1 = common::bf16x2_bits_to_float2(sb.y);
            acc.x           = fmaf(sc, s0.x, acc.x);
            acc.y           = fmaf(sc, s0.y, acc.y);
            acc.z           = fmaf(sc, s1.x, acc.z);
            acc.w           = fmaf(sc, s1.y, acc.w);
        }
    }

    if constexpr (OutFp32) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                     :
                     : "l"(static_cast<float*>(out) + out_off), "f"(acc.x), "f"(acc.y), "f"(acc.z),
                       "f"(acc.w)
                     : "memory");
    } else {
        if (!valid && AddRes) {
            if (residual != out) {
                *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + out_off) =
                    *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(residual) +
                                                    out_off);
            }
            return;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned*>(&b0);
        packed.y = *reinterpret_cast<const unsigned*>(&b1);
        // Streaming store to out so BF16 output writes do not evict L2-pinned win_buf/mid_s8.
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                     :
                     : "l"(static_cast<__nv_bfloat16*>(out) + out_off), "r"(packed.x),
                       "r"(packed.y)
                     : "memory");
    }
}

void launch_finalize_routed_sum_window(float* win_buf, const __nv_bfloat16* shared_out,
                                       const float* shared_coeff, const void* residual, void* out,
                                       DType out_dtype, MoeEpilogue epilogue,
                                       DeviceValidity validity, std::int32_t hidden,
                                       std::int32_t h_beg, std::int32_t win_h, std::int32_t tokens,
                                       bool zero_after_read, cudaStream_t stream) {
    if (tokens <= 0 || win_h <= 0) { return; }
    const void* rptr    = (epilogue == MoeEpilogue::AddResidual) ? (residual ? residual : out) : nullptr;
    const bool add_res  = (epilogue == MoeEpilogue::AddResidual);
    const bool out_fp32 = (out_dtype == DType::FP32);
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned>(((win_h / 4) + 127) / 128), static_cast<unsigned>(tokens));
    auto dispatch = [&]<bool Fp32, bool Res>() {
        if (zero_after_read) {
            finalize_routed_sum_window_kernel<Fp32, Res, true><<<grid, block, 0, stream>>>(
                win_buf, shared_out, shared_coeff, rptr, out, validity, hidden, h_beg, win_h,
                tokens);
        } else {
            finalize_routed_sum_window_kernel<Fp32, Res, false><<<grid, block, 0, stream>>>(
                win_buf, shared_out, shared_coeff, rptr, out, validity, hidden, h_beg, win_h,
                tokens);
        }
    };
    if (out_fp32) {
        if (add_res) { dispatch.template operator()<true, true>(); }
        else { dispatch.template operator()<true, false>(); }
    } else {
        if (add_res) { dispatch.template operator()<false, true>(); }
        else { dispatch.template operator()<false, false>(); }
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_exl3_i8_quantize_mid(__half* mid_had, std::byte* mid_s8_opt, std::int32_t tokens,
                                 std::int32_t top_k, const GroupedRoutingBuffers& grp,
                                 const ExpertTiles& tiles, int b_lo, int b_hi,
                                 const MoeFfnSpec& ffn, int sm_count, cudaStream_t stream,
                                 std::byte*& mid_s8_dst, S8RowMeta*& mid_meta_dst,
                                 std::int32_t& s8_stride, int& active_hi) {
    active_hi = b_lo;
    for (int b = b_lo; b <= b_hi; ++b) {
        if (b == 0 || tokens > tiles.upper[b - 1]) { active_hi = b; }
    }
    const std::int32_t I   = ffn.intermediate;
    const std::size_t A    = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    const bool use_compact = (mid_s8_opt != nullptr);
    mid_s8_dst             = use_compact ? mid_s8_opt : reinterpret_cast<std::byte*>(mid_had);
    s8_stride              = use_compact ? I : (I * static_cast<std::int32_t>(sizeof(__half)));
    mid_meta_dst           = use_compact
                                 ? reinterpret_cast<S8RowMeta*>(
                                       mid_s8_dst + ((A * static_cast<std::size_t>(I) + 15U) &
                                                     ~std::size_t{15U}))
                                 : nullptr;
    const bool reg_cache_i = (I <= 2560);
    const int grid_q       = std::max(1, sm_count * (reg_cache_i ? 8 : 6));
    const std::size_t q_sm = reg_cache_i ? 0U : (static_cast<std::size_t>(I) * sizeof(__half));

    if (reg_cache_i) {
        exl3_quantize_mid_row_s8_kernel<true><<<grid_q, 128, 0, stream>>>(
            mid_had, mid_s8_dst, mid_meta_dst, s8_stride, grp, b_lo, active_hi, I);
    } else {
        exl3_quantize_mid_row_s8_kernel<false><<<grid_q, 128, q_sm, stream>>>(
            mid_had, mid_s8_dst, mid_meta_dst, s8_stride, grp, b_lo, active_hi, I);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_exl3_i8_down_range(const std::byte* mid_s8_dst, const S8RowMeta* mid_meta_dst,
                               std::int32_t s8_stride, const ExpertBankDeviceView& bank,
                               const GroupedRoutingBuffers& grp, const ExpertTiles& tiles,
                               int b_lo, int active_hi, int b_cache_start, const MoeFfnSpec& ffn,
                               float* routed_sum, int row_window, std::int32_t h_blk_beg,
                               std::int32_t h_blk_end, std::int32_t out_stride, int sm_count,
                               int device_id, cudaStream_t stream) {
    const std::int32_t I = ffn.intermediate;
    int b64_hi           = b_lo - 1;
    for (int b = b_lo; b <= active_hi; ++b) {
        if (tiles.columns[b] <= 64) { b64_hi = b; }
        else { break; }
    }
    const int b128_lo    = b64_hi + 1;

    const bool is_windowed = (h_blk_end - h_blk_beg) < (ffn.hidden >> 7);
    dispatch_exl3_cfg(ffn.down_qtype, ffn.down_layout, [&]<int Bits, bool NMajor>() {
        auto launch_group = [&]<int TM>(int exec_lo, int exec_hi) {
            constexpr auto kKernel = exl3_grouped_i8_down_kernel<Bits, NMajor, TM>;
            constexpr int kCtaPerSm =
                (TM == 64) ? (Exl3I8K64Smem<Bits, NMajor, TM>::kUseSCode ? 4 : 3) : 2;
            const int grid_dn = std::max(
                1, sm_count * (is_windowed ? kCtaPerSm : (TM == 64 ? 6 : 4)));
            const int smem_b =
                common::prepare_shared<sizeof(Exl3I8K64Smem<Bits, NMajor, TM>), kKernel>(device_id);
            kKernel<<<grid_dn, 256, smem_b, stream>>>(
                mid_s8_dst, mid_meta_dst, s8_stride, bank.down, grp, exec_lo, exec_hi,
                b_cache_start, routed_sum, ffn.hidden, I, row_window, h_blk_beg, h_blk_end,
                out_stride);
        };
        if (b64_hi >= b_lo) { launch_group.template operator()<64>(b_lo, b64_hi); }
        if (b128_lo <= active_hi) { launch_group.template operator()<128>(b128_lo, active_hi); }
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_exl3_i8_down_buckets(__half* mid_had, std::byte* mid_s8_opt, std::int32_t tokens,
                                 std::int32_t top_k, const ExpertBankDeviceView& bank,
                                 const GroupedRoutingBuffers& grp, const ExpertTiles& tiles,
                                 int b_lo, int b_hi, int b_cache_start, const MoeFfnSpec& ffn,
                                 float* routed_sum, int row_window, int sm_count, int device_id,
                                 cudaStream_t stream) {
    std::byte* mid_s8_dst   = nullptr;
    S8RowMeta* mid_meta_dst = nullptr;
    std::int32_t s8_stride  = 0;
    int active_hi           = b_lo;
    launch_exl3_i8_quantize_mid(mid_had, mid_s8_opt, tokens, top_k, grp, tiles, b_lo, b_hi, ffn,
                                sm_count, stream, mid_s8_dst, mid_meta_dst, s8_stride, active_hi);
    launch_exl3_i8_down_range(mid_s8_dst, mid_meta_dst, s8_stride, bank, grp, tiles, b_lo,
                              active_hi, b_cache_start, ffn, routed_sum, row_window, 0,
                              ffn.hidden >> 7, ffn.hidden, sm_count, device_id, stream);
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

    // Choose row_window for Down projection so active routed_sum slice fits in ~3/4 of L2
    // (~18 MiB on GB10 24 MiB L2); streaming w2 uses explicit L2::evict_first so routed_sum +
    // mid_s8 stay pinned in L2 without excessive mid_s8 window passes.
    const std::size_t sum_bytes = static_cast<std::size_t>(tokens) * H * sizeof(float);
    const std::int32_t h_blks   = H >> 7;
    std::int32_t row_window     = h_blks;
    if (l2_bytes > 0U && sum_bytes > (l2_bytes * 3U / 4U)) {
        const std::size_t bytes_per_blk = static_cast<std::size_t>(tokens) * 128U * sizeof(float);
        const std::size_t max_blks =
            std::max<std::size_t>(1U, (l2_bytes * 3U / 4U) / std::max<std::size_t>(bytes_per_blk, 1U));
        row_window = static_cast<std::int32_t>(std::min<std::size_t>(max_blks, h_blks));
    }

    // Regime 1: Tiny-T Decode (T <= 8 and partial_gu available):
    // PDL-chained Grouping -> GateUp (with fused routed_sum zeroing) -> Fused Finalize-GU + Down!
    if (sc.partial_gu != nullptr) {
        const bool grp_pdl = launch_moe_grouping(
            route_ids, route_weights, tokens, spec.experts, spec.top_k, 8, subset, validity,
            hit_counter, sc.grp, stream, false, true);
        launch_exl3_small_t_gate_up(x, tokens, bank, sc.grp, spec.ffn, sc.partial_gu,
                                    sc.routed_sum, grp_pdl, sm_count, stream);
        launch_exl3_small_t_down(sc.partial_gu, tokens, spec.top_k, bank, sc.grp, spec.ffn,
                                 sc.routed_sum, sm_count, stream);
    } else {
        // Regime 2 & 3: Empirical GB10 2-Regime Per-Expert Bucketing:
        //   AllowA8 (use_tile128):
        //     b0: m in [1, 8]     -> TileM=8   FP16 TC (fused single-pass w1+w3, KStage=4)
        //     b1: m in [9, 16]    -> TileM=16  FP16 TC (fused single-pass w1+w3, KStage=2)
        //     b2: m in [17, 64]   -> TileM=64  INT8 TC (register-direct, 4 CTAs/SM, streaming)
        //     b3: m in [65, 128]  -> TileM=128 INT8 TC (register-direct, 2 CTAs/SM, streaming)
        //     b4: m > 128         -> TileM=128 INT8 TC (register-direct, 2 CTAs/SM, L2 retained)
        //     b5: unused sentinel (upper[4] = INT_MAX)
        const bool allow_gu_i8 = (spec.ffn.gate_up_policy != ActivationPolicy::A16Only);
        const bool allow_dn_i8 = (spec.ffn.down_policy != ActivationPolicy::A16Only) &&
                                 (static_cast<std::size_t>(spec.ffn.intermediate) * sizeof(__half) <=
                                  48U * 1024U);
        const bool use_tile128 = allow_gu_i8 && allow_dn_i8;
        const ExpertTiles tiles =
            use_tile128 ? ExpertTiles{{8, 16, 64, 128, INT_MAX}, {8, 16, 64, 128, 128, 128}}
                        : ExpertTiles{{8, 16, 32, 48, 64}, {8, 16, 32, 64, 64, 64}};
        const int i8_b_lo       = use_tile128 ? 2 : 3;
        const int i8_b_hi       = use_tile128 ? 4 : 5;
        const int i8_cache_b    = use_tile128 ? 4 : 5;

        launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, 0, subset,
                            validity, hit_counter, sc.grp, stream);
        launch_expert_tiles(sc.grp, spec.experts, tiles, stream);

        std::byte* stage_buf =
            (sc.x_stage != nullptr && sc.x_stage_bytes > 0U)
                ? sc.x_stage
                : reinterpret_cast<std::byte*>(sc.routed_sum);
        const std::size_t stage_bytes =
            (sc.x_stage != nullptr && sc.x_stage_bytes > 0U)
                ? sc.x_stage_bytes
                : sc.routed_sum_bytes;

        const int f16_gu_end = allow_gu_i8 ? i8_b_lo : ExpertTiles::count;
        for (int b = 0; b < f16_gu_end; ++b) {
            if (b > 0 && tokens <= tiles.upper[b - 1]) { break; }
            GroupedRoutingBuffers bgrp = sc.grp;
            bgrp.bucket                = b;
            launch_exl3_grouped_f16_gate_up(x, bank, bgrp, spec.ffn, sc.mid_had, tiles.columns[b],
                                            sm_count, device_id, stream);
        }
        if (allow_gu_i8 && tokens > tiles.upper[i8_b_lo - 1]) {
            launch_exl3_i8_gate_up_buckets(x, tokens, spec, bank, sc.grp, tiles, i8_b_lo, i8_b_hi,
                                           i8_cache_b, sc.mid_had, stage_buf, stage_bytes, sm_count,
                                           l2_bytes, device_id, stream);
        }

        // L2-pinned contiguous windowing for Down + Finalize when full routed_sum exceeds L2/3:
        // Keeps the active FP32 accumulation window <= 1/3 L2 (~8 MiB on GB10) so zero + f16_down +
        // i8_down<64> + i8_down<128> + finalize reuse the exact same L2-hot lines with ZERO DRAM
        // routed_sum traffic!
        const bool run_i8_dn = allow_dn_i8 && (tokens > tiles.upper[i8_b_lo - 1]);
        const bool use_l2_win_down =
            exl3_uses_l2_win_down(tokens, H, l2_bytes, defer_finalize);

        if (use_l2_win_down) {
            const std::int32_t win_blks = exl3_l2_win_blks(tokens, H, l2_bytes);

            std::byte* mid_s8_dst   = nullptr;
            S8RowMeta* mid_meta_dst = nullptr;
            std::int32_t s8_stride  = 0;
            int active_hi           = i8_b_lo;
            if (run_i8_dn) {
                launch_exl3_i8_quantize_mid(sc.mid_had, sc.mid_s8, tokens, spec.top_k, sc.grp,
                                            tiles, i8_b_lo, i8_b_hi, spec.ffn, sm_count, stream,
                                            mid_s8_dst, mid_meta_dst, s8_stride, active_hi);
            }

            const int f16_dn_end = allow_dn_i8 ? i8_b_lo : ExpertTiles::count;
            for (std::int32_t h_blk_beg = 0; h_blk_beg < h_blks; h_blk_beg += win_blks) {
                const std::int32_t h_blk_end = std::min<std::int32_t>(h_blks, h_blk_beg + win_blks);
                const std::int32_t win_h     = (h_blk_end - h_blk_beg) * 128;
                if (h_blk_beg == 0) {
                    launch_zero_fp32_buffer(sc.routed_sum,
                                            static_cast<std::size_t>(tokens) * win_h, stream);
                }
                for (int b = 0; b < f16_dn_end; ++b) {
                    if (b > 0 && tokens <= tiles.upper[b - 1]) { break; }
                    GroupedRoutingBuffers bgrp = sc.grp;
                    bgrp.bucket                = b;
                    launch_exl3_grouped_f16_down(sc.mid_had, bank, bgrp, spec.ffn, sc.routed_sum,
                                                 tiles.columns[b], win_blks, sm_count, device_id,
                                                 stream, h_blk_beg, h_blk_end, win_h);
                }
                if (run_i8_dn) {
                    launch_exl3_i8_down_range(mid_s8_dst, mid_meta_dst, s8_stride, bank, sc.grp,
                                              tiles, i8_b_lo, active_hi, i8_cache_b, spec.ffn,
                                              sc.routed_sum, win_blks, h_blk_beg, h_blk_end, win_h,
                                              sm_count, device_id, stream);
                }
                if (h_blk_beg == 0 && shared_ready != nullptr) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0));
                }
                launch_finalize_routed_sum_window(sc.routed_sum, shared_out, shared_coeff, residual,
                                                  out, out_dtype, epilogue, validity, H,
                                                  h_blk_beg * 128, win_h, tokens,
                                                  /*zero_after_read=*/(h_blk_end < h_blks), stream);
            }
            return;
        }

        // Zero routed_sum AFTER GateUp (so GateUp freely reuses routed_sum as L2 x_s8 staging!)
        launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

        const int f16_dn_end = allow_dn_i8 ? i8_b_lo : ExpertTiles::count;
        for (int b = 0; b < f16_dn_end; ++b) {
            if (b > 0 && tokens <= tiles.upper[b - 1]) { break; }
            GroupedRoutingBuffers bgrp = sc.grp;
            bgrp.bucket                = b;
            launch_exl3_grouped_f16_down(sc.mid_had, bank, bgrp, spec.ffn, sc.routed_sum,
                                         tiles.columns[b], row_window, sm_count, device_id, stream);
        }
        if (run_i8_dn) {
            launch_exl3_i8_down_buckets(sc.mid_had, sc.mid_s8, tokens, spec.top_k, bank, sc.grp,
                                        tiles, i8_b_lo, i8_b_hi, i8_cache_b, spec.ffn,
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
