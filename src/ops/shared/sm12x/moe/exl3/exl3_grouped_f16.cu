#include "cuda_bridge.h"
#include "shared/sm12x/moe/exl3/launch.h"

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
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

// ============================================================================
// Small/Medium-M Fused Single-Pass Gate+Up FP16 TC Kernel (TileM in {8, 16, 32}):
//   - Holds BOTH acc_g and acc_u in registers -> reads x ONCE, ZERO sGate SMEM!
//   - Stages K_STAGE k_blks (512K for TileM=8, 256K for TileM=16, 128K for TileM=32) per
//     __syncthreads() -> slashes barrier stalls by 4x-8x!
//   - Uses 128B-aligned QuadTileBatch loads for NMajor (B2/B3/B4) + 4-tile lookahead!
//   - Zero-bank-conflict XOR-swizzled epilogue!
// ============================================================================
template <int TileM, int KStage>
struct Exl3F16FusedGateUpSmem {
    static constexpr int kStageElems = TileM * 128;
    __align__(16) __half sX1[KStage * kStageElems];
    __align__(16) __half sX3[KStage * kStageElems];
    float sXsum1[TileM];
    float sXsum3[TileM];
    std::int32_t sTok[TileM];
};

template <int Bits, bool NMajor, int TileM, int KStage>
__global__ __launch_bounds__(256, (TileM >= 32 || (!NMajor && TileM == 16)) ? 2 : 3) void exl3_grouped_f16_gate_up_fused_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, ExpertMatrixDeviceView down_bank,
    GroupedRoutingBuffers grp, MoeActivationSpec act, __half* __restrict__ mid_had,
    std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kWarps  = 8;
    constexpr int kNSteps = TileM / 8;

    auto& smem = *reinterpret_cast<Exl3F16FusedGateUpSmem<TileM, KStage>*>(
        common::shared_storage<sizeof(Exl3F16FusedGateUpSmem<TileM, KStage>)>());

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t num_jobs = grp.select_jobs();
    const std::int32_t i_blks   = intermediate >> 7;
    const std::int32_t n_tiles  = intermediate >> 4;
    const std::int32_t k_tiles  = hidden >> 4;
    const std::int32_t k_blocks = hidden >> 7;
    const std::int32_t total    = num_jobs * i_blks;

    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x); task < total;
         task += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t job   = task / i_blks;
        const std::int32_t i_blk = task - job * i_blks;
        const std::int32_t exp   = grp.job_experts[job];
        const std::int32_t p0    = grp.job_starts[job];
        const std::int32_t cols  = grp.job_counts[job];
        const std::int32_t i0    = i_blk * 128;

        const auto w1 = resolve_expert_matrix(gate_bank, exp);
        const auto w3 = resolve_expert_matrix(up_bank, exp);
        const auto w2 = resolve_expert_matrix(down_bank, exp);
        if (!w1.valid || !w3.valid || !w2.valid) {
            const uint2 z = make_uint2(0U, 0U);
            for (int c = warp; c < cols; c += kWarps) {
                common::store_vec(
                    mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4, z);
            }
            __syncthreads();
            continue;
        }

        if (tid < TileM) {
            smem.sTok[tid]   = (tid < cols) ? grp.sorted_tokens[p0 + tid] : -1;
            smem.sXsum1[tid] = 0.0F;
            smem.sXsum3[tid] = 0.0F;
        }
        // Zero padded token rows in all KStage slots ONCE per task
        if (cols < TileM) {
            const uint2 z = make_uint2(0U, 0U);
            for (int s = 0; s < KStage; ++s) {
                __half* dst1 = smem.sX1 + s * (TileM * 128);
                __half* dst3 = smem.sX3 + s * (TileM * 128);
                for (int c = cols + warp; c < TileM; c += kWarps) {
                    const int off = c * 128 + common::swizzle_xor_64(c, lane * 4);
                    common::store_vec(dst1 + off, z);
                    common::store_vec(dst3 + off, z);
                }
            }
        }
        __syncthreads();

        const auto* suh1 = reinterpret_cast<const __half*>(w1.high);
        const auto* suh3 = reinterpret_cast<const __half*>(w3.high);
        const int nt     = i_blk * 8 + warp;

        float acc_g[kNSteps][4] = {};
        float acc_u[kNSteps][4] = {};

        auto run_mat_chunk = [&](const std::byte* codes, const __half* sX_base, int kb0,
                                 int chunk_kb, float (&acc)[kNSteps][4]) {
            QuadTileBatch<Bits, NMajor, true> batch0, batch1;
            batch0.load(codes, nt, kb0 * 8, n_tiles, k_tiles, lane);

            for (int s = 0; s < chunk_kb; ++s) {
                const int kt_base      = (kb0 + s) * 8;
                const __half* sX_stage = sX_base + s * (TileM * 128);

                batch1.load(codes, nt, kt_base + 4, n_tiles, k_tiles, lane);

                auto consume_quad = [&](const QuadTileBatch<Bits, NMajor, true>& batch,
                                        int kt_off) {
                    auto step = [&]<int TIdx>() {
                        std::uint32_t c[8];
                        batch.template extract<TIdx>(lane, b3, c);
                        unsigned a0, a1, a2, a3;
                        codes_to_mma_f16_a(c, a0, a1, a2, a3);
                        const int bc = (kt_off + TIdx) * 16 + b_koff;
#pragma unroll
                        for (int ni = 0; ni < kNSteps; ++ni) {
                            const int row = ni * 8 + b_rin;
                            unsigned b0, b1;
                            common::ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(sX_stage + row * 128 +
                                                  common::swizzle_xor_64(row, bc)));
                            common::mma_f16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1,
                                            a2, a3, b0, b1);
                        }
                    };
                    step.template operator()<0>();
                    step.template operator()<1>();
                    step.template operator()<2>();
                    step.template operator()<3>();
                };

                consume_quad(batch0, 0);
                if (s + 1 < chunk_kb) {
                    batch0.load(codes, nt, (kb0 + s + 1) * 8, n_tiles, k_tiles, lane);
                }
                consume_quad(batch1, 4);
            }
        };

#pragma unroll 1
        for (std::int32_t kb0 = 0; kb0 < k_blocks; kb0 += KStage) {
            const int chunk_kb = min(KStage, k_blocks - kb0);

            // Stage KStage blocks of x * suh_w1 -> H_128 and x * suh_w3 -> H_128 reading x ONCE!
            // Parallelize across ALL (s, c) pairs so all warps stay active even when cols == 1!
            const int total_sc = chunk_kb * cols;
            for (int sc = warp; sc < total_sc; sc += kWarps) {
                const int s  = sc / cols;
                const int c  = sc - s * cols;
                const int kb = kb0 + s;

                float s1[4], s3[4];
                load_suh_scaled4(suh1 + kb * 128, lane, s1);
                load_suh_scaled4(suh3 + kb * 128, lane, s3);

                const uint2 xb = common::load_vec<uint2>(
                    x + static_cast<std::int64_t>(smem.sTok[c]) * hidden + kb * 128 + lane * 4);
                const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
                const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

                __half* dst1 = smem.sX1 + s * (TileM * 128);
                __half* dst3 = smem.sX3 + s * (TileM * 128);

                float v1[4] = {x01.x * s1[0], x01.y * s1[1], x23.x * s1[2], x23.y * s1[3]};
                fwht_128_contig_unnorm(v1, lane);
                const __half2 h1a = __floats2half2_rn(v1[0], v1[1]);
                const __half2 h1b = __floats2half2_rn(v1[2], v1[3]);
                uint2 p1;
                p1.x = *reinterpret_cast<const unsigned*>(&h1a);
                p1.y = *reinterpret_cast<const unsigned*>(&h1b);
                common::store_vec(dst1 + c * 128 + common::swizzle_xor_64(c, lane * 4), p1);
                const float2 f1a = __half22float2(h1a);
                const float2 f1b = __half22float2(h1b);
                const float sum1 = common::warp_sum((f1a.x + f1a.y) + (f1b.x + f1b.y));
                if (lane == 0) { atomicAdd(&smem.sXsum1[c], sum1); }

                float v3[4] = {x01.x * s3[0], x01.y * s3[1], x23.x * s3[2], x23.y * s3[3]};
                fwht_128_contig_unnorm(v3, lane);
                const __half2 h3a = __floats2half2_rn(v3[0], v3[1]);
                const __half2 h3b = __floats2half2_rn(v3[2], v3[3]);
                uint2 p3;
                p3.x = *reinterpret_cast<const unsigned*>(&h3a);
                p3.y = *reinterpret_cast<const unsigned*>(&h3b);
                common::store_vec(dst3 + c * 128 + common::swizzle_xor_64(c, lane * 4), p3);
                const float2 f3a = __half22float2(h3a);
                const float2 f3b = __half22float2(h3b);
                const float sum3 = common::warp_sum((f3a.x + f3a.y) + (f3b.x + f3b.y));
                if (lane == 0) { atomicAdd(&smem.sXsum3[c], sum3); }
            }
            __syncthreads();

            run_mat_chunk(w1.codes, smem.sX1, kb0, chunk_kb, acc_g);
            run_mat_chunk(w3.codes, smem.sX3, kb0, chunk_kb, acc_u);
            __syncthreads();
        }

        // Epilogue: alias sX1 (8KB) as sOutG[<=16][128] and sX3 (8KB) as sOutU[<=16][128].
        // For TileM <= 16: 1 single epilogue pass! For TileM == 32: 2 half-batches of 16 tokens!
        constexpr int kBatchSteps = (TileM <= 16) ? kNSteps : 2;
        constexpr int kBatchCols  = kBatchSteps * 8;
        constexpr int kBatches    = (kNSteps + kBatchSteps - 1) / kBatchSteps;

        auto* sOutG = reinterpret_cast<float*>(smem.sX1);
        auto* sOutU = reinterpret_cast<float*>(smem.sX3);
        const int r0 = warp * 16 + gid;
        const int r1 = r0 + 8;

        const uint2 sv1b   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(w1.scales) + i0 + lane * 4);
        const float2 sv101 = __half22float2(common::half2_from_bits(sv1b.x));
        const float2 sv123 = __half22float2(common::half2_from_bits(sv1b.y));
        const float sv1[4] = {sv101.x, sv101.y, sv123.x, sv123.y};

        const uint2 sv3b   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(w3.scales) + i0 + lane * 4);
        const float2 sv301 = __half22float2(common::half2_from_bits(sv3b.x));
        const float2 sv323 = __half22float2(common::half2_from_bits(sv3b.y));
        const float sv3[4] = {sv301.x, sv301.y, sv323.x, sv323.y};

        const uint2 u2b   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(w2.high) + i0 + lane * 4);
        const float2 u201 = __half22float2(common::half2_from_bits(u2b.x));
        const float2 u223 = __half22float2(common::half2_from_bits(u2b.y));
        const float u2[4] = {u201.x * kInvSqrt128, u201.y * kInvSqrt128, u223.x * kInvSqrt128,
                             u223.y * kInvSqrt128};
        const float s_k   = kMul1InvScale * kInvSqrt128;

#pragma unroll
        for (int bi = 0; bi < kBatches; ++bi) {
            const int ni_beg = bi * kBatchSteps;
            const int ni_end = min(kNSteps, ni_beg + kBatchSteps);
            const int c_base = ni_beg * 8;
            if (c_base >= cols) { break; }
            const int c_cnt = min(kBatchCols, cols - c_base);

            for (int ni = ni_beg; ni < ni_end; ++ni) {
                const int lc0 = (ni - ni_beg) * 8 + 2 * lid;
                const int lc1 = lc0 + 1;
                if (lc0 < c_cnt) {
                    const int o0 = lc0 * 128 + swz_out_f32(lc0, r0);
                    const int o1 = lc0 * 128 + swz_out_f32(lc0, r1);
                    sOutG[o0]    = acc_g[ni][0];
                    sOutG[o1]    = acc_g[ni][2];
                    sOutU[o0]    = acc_u[ni][0];
                    sOutU[o1]    = acc_u[ni][2];
                }
                if (lc1 < c_cnt) {
                    const int o0 = lc1 * 128 + swz_out_f32(lc1, r0);
                    const int o1 = lc1 * 128 + swz_out_f32(lc1, r1);
                    sOutG[o0]    = acc_g[ni][1];
                    sOutG[o1]    = acc_g[ni][3];
                    sOutU[o0]    = acc_u[ni][1];
                    sOutU[o1]    = acc_u[ni][3];
                }
            }
            __syncthreads();

            for (int lc = warp; lc < c_cnt; lc += kWarps) {
                const int c     = c_base + lc;
                const int off   = lc * 128 + swz_out_f32(lc, lane * 4);
                const float4 g4 = common::load_vec<float4>(sOutG + off);
                const float4 u4 = common::load_vec<float4>(sOutU + off);
                float gv[4]     = {g4.x, g4.y, g4.z, g4.w};
                float uv[4]     = {u4.x, u4.y, u4.z, u4.w};
                fwht_128_contig_unnorm(gv, lane);
                fwht_128_contig_unnorm(uv, lane);

                const float bg0 = (lane == 0) ? (kSqrt128 * kMul1Bias * smem.sXsum1[c]) : 0.0F;
                const float bu0 = (lane == 0) ? (kSqrt128 * kMul1Bias * smem.sXsum3[c]) : 0.0F;

                float m[4];
                m[0] = eval_exl3_activation(act, fmaf(gv[0], s_k, bg0) * sv1[0],
                                            fmaf(uv[0], s_k, bu0) * sv3[0]) *
                       u2[0];
                m[1] = eval_exl3_activation(act, (gv[1] * s_k) * sv1[1], (uv[1] * s_k) * sv3[1]) *
                       u2[1];
                m[2] = eval_exl3_activation(act, (gv[2] * s_k) * sv1[2], (uv[2] * s_k) * sv3[2]) *
                       u2[2];
                m[3] = eval_exl3_activation(act, (gv[3] * s_k) * sv1[3], (uv[3] * s_k) * sv3[3]) *
                       u2[3];
                fwht_128_contig_unnorm(m, lane);

                const __half2 h01 = __floats2half2_rn(m[0], m[1]);
                const __half2 h23 = __floats2half2_rn(m[2], m[3]);
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned*>(&h01);
                packed.y = *reinterpret_cast<const unsigned*>(&h23);
                common::store_vec(
                    mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4,
                    packed);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Large-M Sequential GateUp FP16 TC Kernel (TileM == 64, for A16Only / m in 33..48):
// Uses 128B-aligned QuadTileBatch + zero-bank-conflict swz_out_f32 epilogue!
// ============================================================================
struct Exl3F16GateUp64Smem {
    __align__(16) __half sX[64 * 128];
    __align__(16) float sGate[64 * 128];
    float sXsum[64];
    std::int32_t sTok[64];
};

template <int Bits, bool NMajor>
__global__ __launch_bounds__(256, 2) void exl3_grouped_f16_gate_up_64_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, ExpertMatrixDeviceView down_bank,
    GroupedRoutingBuffers grp, MoeActivationSpec act, __half* __restrict__ mid_had,
    std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kWarps  = 8;
    constexpr int TileM   = 64;
    constexpr int kNSteps = 8;

    auto& smem = *reinterpret_cast<Exl3F16GateUp64Smem*>(
        common::shared_storage<sizeof(Exl3F16GateUp64Smem)>());

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t num_jobs = grp.select_jobs();
    const std::int32_t i_blks   = intermediate >> 7;
    const std::int32_t n_tiles  = intermediate >> 4;
    const std::int32_t k_tiles  = hidden >> 4;
    const std::int32_t k_blocks = hidden >> 7;
    const std::int32_t total    = num_jobs * i_blks;

    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x); task < total;
         task += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t job   = task / i_blks;
        const std::int32_t i_blk = task - job * i_blks;
        const std::int32_t exp   = grp.job_experts[job];
        const std::int32_t p0    = grp.job_starts[job];
        const std::int32_t cols  = grp.job_counts[job];
        const std::int32_t i0    = i_blk * 128;

        const auto w1 = resolve_expert_matrix(gate_bank, exp);
        const auto w3 = resolve_expert_matrix(up_bank, exp);
        const auto w2 = resolve_expert_matrix(down_bank, exp);
        if (!w1.valid || !w3.valid || !w2.valid) {
            const uint2 z = make_uint2(0U, 0U);
            for (int c = warp; c < cols; c += kWarps) {
                common::store_vec(
                    mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4, z);
            }
            __syncthreads();
            continue;
        }

        if (tid < TileM) {
            smem.sTok[tid] = (tid < cols) ? grp.sorted_tokens[p0 + tid] : -1;
        }
        __syncthreads();

        const int nt = i_blk * 8 + warp;

        auto run_projection = [&](const ResolvedExpertMatrix& mat, float (&acc)[kNSteps][4]) {
#pragma unroll
            for (int ni = 0; ni < kNSteps; ++ni) {
                acc[ni][0] = 0.0F;
                acc[ni][1] = 0.0F;
                acc[ni][2] = 0.0F;
                acc[ni][3] = 0.0F;
            }
            if (tid < TileM) { smem.sXsum[tid] = 0.0F; }
            if (cols < TileM) {
                const uint2 z = make_uint2(0U, 0U);
                for (int c = cols + warp; c < TileM; c += kWarps) {
                    common::store_vec(smem.sX + c * 128 + common::swizzle_xor_64(c, lane * 4), z);
                }
            }
            __syncthreads();

            const auto* suh = reinterpret_cast<const __half*>(mat.high);

#pragma unroll 1
            for (std::int32_t kb = 0; kb < k_blocks; ++kb) {
                float suh_s[4];
                load_suh_scaled4(suh + kb * 128, lane, suh_s);

                for (int c = warp; c < cols; c += kWarps) {
                    const __nv_bfloat16* x_blk =
                        x + static_cast<std::int64_t>(smem.sTok[c]) * hidden + kb * 128;
                    const float blk_sum = transform_x_block_cached_suh_to_f16(
                        x_blk, suh_s, smem.sX + c * 128, c, lane);
                    if (lane == 0) { smem.sXsum[c] += blk_sum; }
                }
                __syncthreads();

                const int kt_base = kb * 8;
                QuadTileBatch<Bits, NMajor, false> batch0, batch1;
                batch0.load(mat.codes, nt, kt_base, n_tiles, k_tiles, lane);
                batch1.load(mat.codes, nt, kt_base + 4, n_tiles, k_tiles, lane);

                auto consume_quad = [&](const QuadTileBatch<Bits, NMajor, false>& batch,
                                        int kt_off) {
                    auto step = [&]<int TIdx>() {
                        std::uint32_t c[8];
                        batch.template extract<TIdx>(lane, b3, c);
                        unsigned a0, a1, a2, a3;
                        codes_to_mma_f16_a(c, a0, a1, a2, a3);
                        const int bc = (kt_off + TIdx) * 16 + b_koff;
#pragma unroll
                        for (int ni = 0; ni < kNSteps; ++ni) {
                            const int row = ni * 8 + b_rin;
                            unsigned b0, b1;
                            common::ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(smem.sX + row * 128 +
                                                  common::swizzle_xor_64(row, bc)));
                            common::mma_f16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1,
                                            a2, a3, b0, b1);
                        }
                    };
                    step.template operator()<0>();
                    step.template operator()<1>();
                    step.template operator()<2>();
                    step.template operator()<3>();
                };
                consume_quad(batch0, 0);
                consume_quad(batch1, 4);
                __syncthreads();
            }
        };

        float acc[kNSteps][4];
        const int r0 = warp * 16 + gid;
        const int r1 = r0 + 8;

        run_projection(w1, acc);

#pragma unroll
        for (int ni = 0; ni < kNSteps; ++ni) {
            const int c0 = ni * 8 + 2 * lid;
            const int c1 = c0 + 1;
            if (c0 < cols) {
                smem.sGate[c0 * 128 + swz_out_f32(c0, r0)] = acc[ni][0];
                smem.sGate[c0 * 128 + swz_out_f32(c0, r1)] = acc[ni][2];
            }
            if (c1 < cols) {
                smem.sGate[c1 * 128 + swz_out_f32(c1, r0)] = acc[ni][1];
                smem.sGate[c1 * 128 + swz_out_f32(c1, r1)] = acc[ni][3];
            }
        }
        __syncthreads();

        {
            const uint2 sv1b   = common::load_vec<uint2>(
                reinterpret_cast<const __half*>(w1.scales) + i0 + lane * 4);
            const float2 sv101 = __half22float2(common::half2_from_bits(sv1b.x));
            const float2 sv123 = __half22float2(common::half2_from_bits(sv1b.y));
            const float sv1[4] = {sv101.x, sv101.y, sv123.x, sv123.y};
            const float s_k    = kMul1InvScale * kInvSqrt128;

            for (int c = warp; c < cols; c += kWarps) {
                const int off   = c * 128 + swz_out_f32(c, lane * 4);
                const float4 z4 = common::load_vec<float4>(smem.sGate + off);
                float v[4]      = {z4.x, z4.y, z4.z, z4.w};
                fwht_128_contig_unnorm(v, lane);
                const float bias0  = (lane == 0) ? (kSqrt128 * kMul1Bias * smem.sXsum[c]) : 0.0F;
                const float4 g_out = make_float4(
                    fmaf(v[0], s_k, bias0) * sv1[0], (v[1] * s_k) * sv1[1],
                    (v[2] * s_k) * sv1[2], (v[3] * s_k) * sv1[3]);
                common::store_vec(smem.sGate + off, g_out);
            }
        }
        __syncthreads();

        run_projection(w3, acc);

        auto* sUp          = reinterpret_cast<float*>(smem.sX);
        const uint2 sv3b   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(w3.scales) + i0 + lane * 4);
        const float2 sv301 = __half22float2(common::half2_from_bits(sv3b.x));
        const float2 sv323 = __half22float2(common::half2_from_bits(sv3b.y));
        const float sv3[4] = {sv301.x, sv301.y, sv323.x, sv323.y};

        const uint2 u2b   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(w2.high) + i0 + lane * 4);
        const float2 u201 = __half22float2(common::half2_from_bits(u2b.x));
        const float2 u223 = __half22float2(common::half2_from_bits(u2b.y));
        const float u2[4] = {u201.x * kInvSqrt128, u201.y * kInvSqrt128, u223.x * kInvSqrt128,
                             u223.y * kInvSqrt128};
        const float s_k   = kMul1InvScale * kInvSqrt128;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ni_beg = half * 4;
            const int ni_end = ni_beg + 4;
            const int c_base = ni_beg * 8;
            if (c_base >= cols) { break; }
            const int c_cnt = min(32, cols - c_base);

            for (int ni = ni_beg; ni < ni_end; ++ni) {
                const int lc0 = (ni - ni_beg) * 8 + 2 * lid;
                const int lc1 = lc0 + 1;
                if (lc0 < c_cnt) {
                    sUp[lc0 * 128 + swz_out_f32(lc0, r0)] = acc[ni][0];
                    sUp[lc0 * 128 + swz_out_f32(lc0, r1)] = acc[ni][2];
                }
                if (lc1 < c_cnt) {
                    sUp[lc1 * 128 + swz_out_f32(lc1, r0)] = acc[ni][1];
                    sUp[lc1 * 128 + swz_out_f32(lc1, r1)] = acc[ni][3];
                }
            }
            __syncthreads();

            for (int lc = warp; lc < c_cnt; lc += kWarps) {
                const int c     = c_base + lc;
                const float4 z4 =
                    common::load_vec<float4>(sUp + lc * 128 + swz_out_f32(lc, lane * 4));
                float v[4] = {z4.x, z4.y, z4.z, z4.w};
                fwht_128_contig_unnorm(v, lane);
                const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Bias * smem.sXsum[c]) : 0.0F;
                const float up0   = fmaf(v[0], s_k, bias0) * sv3[0];
                const float up1   = (v[1] * s_k) * sv3[1];
                const float up2   = (v[2] * s_k) * sv3[2];
                const float up3   = (v[3] * s_k) * sv3[3];

                const float4 g4 =
                    common::load_vec<float4>(smem.sGate + c * 128 + swz_out_f32(c, lane * 4));
                float m[4];
                m[0] = eval_exl3_activation(act, g4.x, up0) * u2[0];
                m[1] = eval_exl3_activation(act, g4.y, up1) * u2[1];
                m[2] = eval_exl3_activation(act, g4.z, up2) * u2[2];
                m[3] = eval_exl3_activation(act, g4.w, up3) * u2[3];
                fwht_128_contig_unnorm(m, lane);

                const __half2 h01 = __floats2half2_rn(m[0], m[1]);
                const __half2 h23 = __floats2half2_rn(m[2], m[3]);
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned*>(&h01);
                packed.y = *reinterpret_cast<const unsigned*>(&h23);
                common::store_vec(
                    mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4,
                    packed);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Grouped FP16 Tensor Core EXL3 Down (w2) with CTA-wide 128B-coalesced KMajor cp.async
// sCode[2] staging + multi-kb KStage + swz_out_f32 + 0 spill!
// ============================================================================
template <int Bits, bool NMajor, int TileM, int KStage>
struct Exl3F16DownSmem {
    static constexpr int kHalfCols   = (((TileM / 8) + 1) / 2) * 8;
    static constexpr int kXHalfCount =
        (KStage * TileM * 128 > kHalfCols * 256) ? (KStage * TileM * 128) : (kHalfCols * 256);
    static constexpr int kCodeU32PerStage = NMajor ? 1 : (4 * 8 * Bits * 8);
    __align__(16) __half sX[kXHalfCount];
    __align__(16) std::uint32_t sCode[NMajor ? 1 : 2][kCodeU32PerStage];
    float sXsum[TileM];
};

template <int Bits, bool NMajor, int TileM, int KStage>
__global__ __launch_bounds__(256, TileM >= 64 ? 3 : 4) void exl3_grouped_f16_down_kernel(
    const __half* __restrict__ mid_had, ExpertMatrixDeviceView down_bank,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t row_window, std::int32_t h_blk_beg,
    std::int32_t h_blk_end, std::int32_t out_stride) {
    constexpr int kWarps        = 8;
    constexpr int kNSteps       = TileM / 8;
    constexpr int kHalfSteps    = (kNSteps + 1) / 2;
    constexpr int kHalfCols     = kHalfSteps * 8;
    constexpr bool kStream      = (TileM <= 32);
    constexpr int kWordsPerTile = 8 * Bits;
    constexpr int kWordsPerKt   = 8 * kWordsPerTile;
    constexpr int kVecsPerKt    = 16 * Bits;      // 32 / 48 / 64 x 16B
    constexpr int kVecsPerStage = 4 * kVecsPerKt; // 128 / 192 / 256 (<= 256 threads)
    constexpr Cache kCodeCache  = kStream ? Cache::cg : Cache::ca;

    auto& smem = *reinterpret_cast<Exl3F16DownSmem<Bits, NMajor, TileM, KStage>*>(
        common::shared_storage<sizeof(Exl3F16DownSmem<Bits, NMajor, TileM, KStage>)>());

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t num_jobs = grp.select_jobs();
    const std::int32_t h_blks   = h_blk_end - h_blk_beg;
    const std::int32_t n_tiles  = hidden >> 4;
    const std::int32_t k_tiles  = intermediate >> 4;
    const std::int32_t k_blocks = intermediate >> 7;
    const std::int32_t total    = num_jobs * h_blks;

    const std::int32_t full_wins =
        (row_window > 0 && row_window < h_blks) ? (h_blks / row_window) : 0;
    const std::int32_t full_tasks = full_wins * row_window * num_jobs;

    for (std::int32_t work = static_cast<std::int32_t>(blockIdx.x); work < total;
         work += static_cast<std::int32_t>(gridDim.x)) {
        std::int32_t job       = 0;
        std::int32_t local_blk = 0;
        if (full_wins > 0) {
            if (work < full_tasks) {
                const std::int32_t w_sz  = num_jobs * row_window;
                const std::int32_t w_idx = work / w_sz;
                const std::int32_t rem   = work - w_idx * w_sz;
                job                      = rem / row_window;
                local_blk                = w_idx * row_window + (rem - job * row_window);
            } else {
                const std::int32_t rem    = work - full_tasks;
                const std::int32_t last_w = h_blks - full_wins * row_window;
                job                       = rem / last_w;
                local_blk                 = full_wins * row_window + (rem - job * last_w);
            }
        } else {
            job       = work / h_blks;
            local_blk = work - job * h_blks;
        }
        const std::int32_t h_blk = h_blk_beg + local_blk;

        const std::int32_t exp  = grp.job_experts[job];
        const std::int32_t p0   = grp.job_starts[job];
        const std::int32_t cols = grp.job_counts[job];

        const auto mat = resolve_expert_matrix(down_bank, exp);
        if (!mat.valid) { continue; }

        if (tid < TileM) { smem.sXsum[tid] = 0.0F; }
        if (cols < TileM) {
            const uint2 z = make_uint2(0U, 0U);
            for (int s = 0; s < KStage; ++s) {
                __half* dst = smem.sX + s * (TileM * 128);
                for (int c = cols + warp; c < TileM; c += kWarps) {
                    common::store_vec(dst + c * 128 + common::swizzle_xor_64(c, lane * 4), z);
                }
            }
        }
        __syncthreads();

        const int nt          = h_blk * 8 + warp;
        float acc[kNSteps][4] = {};

        if constexpr (!NMajor) {
            const int code_kt  = tid / kVecsPerKt;
            const int code_vec = tid - code_kt * kVecsPerKt;

            const std::uint64_t code_policy =
                kStream ? common::l2_streaming_policy() : common::l2_retained_policy();
            auto issue_cp_code = [&](int cs, int kt_base) {
                if (tid < kVecsPerStage) {
                    const auto* src =
                        exl3_tile_ptr<Bits, false>(mat.codes, h_blk * 8, kt_base + code_kt, n_tiles,
                                                   k_tiles) +
                        code_vec * 4;
                    common::cp_async_cache_hint<kCodeCache>(
                        &smem.sCode[cs][code_kt * kWordsPerKt + code_vec * 4], src, 16,
                        code_policy);
                }
                common::cp_commit();
            };

#pragma unroll 1
            for (std::int32_t kb0 = 0; kb0 < k_blocks; kb0 += KStage) {
                const int chunk_kb = min(KStage, k_blocks - kb0);
                const int total_q  = chunk_kb * 2;
                const int kt_start = kb0 * 8;

                // Pre-issue 2 quads (4-8 KB) of coalesced KMajor w2 overlapping sX staging!
                issue_cp_code(0, kt_start);
                if (total_q > 1) { issue_cp_code(1, kt_start + 4); }

                const int total_sc = chunk_kb * cols;
                for (int sc = warp; sc < total_sc; sc += kWarps) {
                    const int s  = sc / cols;
                    const int c  = sc - s * cols;
                    const int kb = kb0 + s;
                    __half* dst  = smem.sX + s * (TileM * 128);
                    const __half* src_blk =
                        mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + kb * 128;
                    const float blk_sum = stage_f16_block_swizzled(src_blk, dst + c * 128, c, lane);
                    if (lane == 0) { atomicAdd(&smem.sXsum[c], blk_sum); }
                }

                if (total_q > 1) { common::cp_wait<1>(); }
                else { common::cp_wait<0>(); }
                __syncthreads();

                for (int q = 0; q < total_q; ++q) {
                    const int cs           = q & 1;
                    const int s            = q >> 1;
                    const int kt_off       = (q & 1) * 4;
                    const __half* sX_stage = smem.sX + s * (TileM * 128);

#pragma unroll
                    for (int kt_in = 0; kt_in < 4; ++kt_in) {
                        const std::uint32_t cur_raw =
                            (lane < kWordsPerTile)
                                ? smem.sCode[cs][kt_in * kWordsPerKt + warp * kWordsPerTile + lane]
                                : 0U;
                        unsigned a0, a1, a2, a3;
                        decode_tile_to_mma_f16_a<Bits>(cur_raw, lane, b3, a0, a1, a2, a3);

                        const int bc = (kt_off + kt_in) * 16 + b_koff;
#pragma unroll
                        for (int ni = 0; ni < kNSteps; ++ni) {
                            const int row = ni * 8 + b_rin;
                            unsigned b0, b1;
                            common::ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(sX_stage + row * 128 +
                                                  common::swizzle_xor_64(row, bc)));
                            common::mma_f16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1,
                                            a2, a3, b0, b1);
                        }
                    }

                    if (q + 1 < total_q) {
                        common::cp_wait<0>();
                        __syncthreads();
                        if (q + 2 < total_q) { issue_cp_code(cs, kt_start + (q + 2) * 4); }
                    }
                }
                __syncthreads();
            }
        } else {
            auto load_tile = [&](int kt) -> std::uint32_t {
                const auto* ptr = exl3_tile_ptr<Bits, NMajor>(mat.codes, nt, kt, n_tiles, k_tiles);
                if constexpr (kStream) { return load_tile_word_cs<Bits>(ptr, lane); }
                else { return load_tile_word_ca<Bits>(ptr, lane); }
            };

#pragma unroll 1
            for (std::int32_t kb0 = 0; kb0 < k_blocks; kb0 += KStage) {
                const int chunk_kb = min(KStage, k_blocks - kb0);

                // Parallelize across ALL (s, c) pairs so warps stay busy even when cols == 1!
                const int total_sc = chunk_kb * cols;
                for (int sc = warp; sc < total_sc; sc += kWarps) {
                    const int s  = sc / cols;
                    const int c  = sc - s * cols;
                    const int kb = kb0 + s;
                    __half* dst  = smem.sX + s * (TileM * 128);
                    const __half* src_blk =
                        mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + kb * 128;
                    const float blk_sum = stage_f16_block_swizzled(src_blk, dst + c * 128, c, lane);
                    if (lane == 0) { atomicAdd(&smem.sXsum[c], blk_sum); }
                }
                __syncthreads();

                std::uint32_t next_raw = load_tile(kb0 * 8);
                for (int s = 0; s < chunk_kb; ++s) {
                    const int kt_base      = (kb0 + s) * 8;
                    const __half* sX_stage = smem.sX + s * (TileM * 128);
                    const bool has_next_s  = (s + 1 < chunk_kb);
#pragma unroll
                    for (int kt_in = 0; kt_in < 8; ++kt_in) {
                        const std::uint32_t cur_raw = next_raw;
                        if (kt_in + 1 < 8) {
                            next_raw = load_tile(kt_base + kt_in + 1);
                        } else if (has_next_s) {
                            next_raw = load_tile(kt_base + 8);
                        }
                        unsigned a0, a1, a2, a3;
                        decode_tile_to_mma_f16_a<Bits>(cur_raw, lane, b3, a0, a1, a2, a3);

                        const int bc = kt_in * 16 + b_koff;
#pragma unroll
                        for (int ni = 0; ni < kNSteps; ++ni) {
                            const int row = ni * 8 + b_rin;
                            unsigned b0, b1;
                            common::ldmatrix_x2(
                                b0, b1,
                                common::smem_addr(sX_stage + row * 128 +
                                                  common::swizzle_xor_64(row, bc)));
                            common::mma_f16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1,
                                            a2, a3, b0, b1);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Reuse smem.sX as zero-bank-conflict XOR-swizzled float[kHalfCols][128]
        auto* sOut        = reinterpret_cast<float*>(smem.sX);
        const int h0      = h_blk * 128;
        const int r0      = warp * 16 + gid;
        const int r1      = r0 + 8;
        const uint2 svb   = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(mat.scales) + h0 + lane * 4);
        const float2 sv01 = __half22float2(common::half2_from_bits(svb.x));
        const float2 sv23 = __half22float2(common::half2_from_bits(svb.y));
        const float sv[4] = {sv01.x, sv01.y, sv23.x, sv23.y};
        const float s_k   = kMul1InvScale * kInvSqrt128;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ni_beg = half * kHalfSteps;
            const int ni_end = min(kNSteps, ni_beg + kHalfSteps);
            if (ni_beg >= kNSteps) { break; }
            const int c_base = ni_beg * 8;
            if (c_base >= cols) { break; }
            const int c_cnt = min(kHalfCols, cols - c_base);

            for (int ni = ni_beg; ni < ni_end; ++ni) {
                const int lc0 = (ni - ni_beg) * 8 + 2 * lid;
                const int lc1 = lc0 + 1;
                if (lc0 < c_cnt) {
                    sOut[lc0 * 128 + swz_out_f32(lc0, r0)] = acc[ni][0];
                    sOut[lc0 * 128 + swz_out_f32(lc0, r1)] = acc[ni][2];
                }
                if (lc1 < c_cnt) {
                    sOut[lc1 * 128 + swz_out_f32(lc1, r0)] = acc[ni][1];
                    sOut[lc1 * 128 + swz_out_f32(lc1, r1)] = acc[ni][3];
                }
            }
            __syncthreads();

            for (int lc = warp; lc < c_cnt; lc += kWarps) {
                const int c     = c_base + lc;
                const float4 z4 =
                    common::load_vec<float4>(sOut + lc * 128 + swz_out_f32(lc, lane * 4));
                float v[4] = {z4.x, z4.y, z4.z, z4.w};
                fwht_128_contig_unnorm(v, lane);

                const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Bias * smem.sXsum[c]) : 0.0F;
                const float rw    = grp.sorted_weights[p0 + c];
                const float o0    = fmaf(v[0], s_k, bias0) * sv[0] * rw;
                const float o1    = (v[1] * s_k) * sv[1] * rw;
                const float o2    = (v[2] * s_k) * sv[2] * rw;
                const float o3    = (v[3] * s_k) * sv[3] * rw;

                const std::int32_t tok = grp.sorted_tokens[p0 + c];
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

} // namespace

void launch_exl3_grouped_f16_gate_up(const __nv_bfloat16* x, const ExpertBankDeviceView& bank,
                                     const GroupedRoutingBuffers& grp, const MoeFfnSpec& ffn,
                                     __half* mid_had, int tile_m, int sm_count, int device_id,
                                     cudaStream_t stream) {
    const int grid  = std::max(1, sm_count * 6);
    auto run_fused = [&]<int TileM, int KStage>() {
        dispatch_exl3_cfg(ffn.gate_up_qtype, ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
            constexpr auto kKernel = exl3_grouped_f16_gate_up_fused_kernel<Bits, NMajor, TileM, KStage>;
            const int smem_b =
                common::prepare_shared<sizeof(Exl3F16FusedGateUpSmem<TileM, KStage>), kKernel>(
                    device_id);
            kKernel<<<grid, 256, smem_b, stream>>>(
                x, bank.gate_up, bank.up, bank.down, grp, ffn.activation, mid_had, ffn.hidden,
                ffn.intermediate);
        });
    };
    if (tile_m <= 8) { run_fused.template operator()<8, 4>(); }
    else if (tile_m <= 16) { run_fused.template operator()<16, 2>(); }
    else if (tile_m <= 32) { run_fused.template operator()<32, 1>(); }
    else {
        dispatch_exl3_cfg(ffn.gate_up_qtype, ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
            constexpr auto kKernel = exl3_grouped_f16_gate_up_64_kernel<Bits, NMajor>;
            const int smem_b =
                common::prepare_shared<sizeof(Exl3F16GateUp64Smem), kKernel>(device_id);
            kKernel<<<grid, 256, smem_b, stream>>>(
                x, bank.gate_up, bank.up, bank.down, grp, ffn.activation, mid_had, ffn.hidden,
                ffn.intermediate);
        });
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_exl3_grouped_f16_down(const __half* mid_had, const ExpertBankDeviceView& bank,
                                  const GroupedRoutingBuffers& grp, const MoeFfnSpec& ffn,
                                  float* routed_sum, int tile_m, int row_window, int sm_count,
                                  int device_id, cudaStream_t stream, std::int32_t h_blk_beg,
                                  std::int32_t h_blk_end, std::int32_t out_stride) {
    const std::int32_t eff_end    = (h_blk_end >= 0) ? h_blk_end : (ffn.hidden >> 7);
    const std::int32_t eff_stride = (out_stride > 0) ? out_stride : ffn.hidden;
    const int grid                = std::max(1, sm_count * 6);
    auto run = [&]<int TileM, int KStage>() {
        dispatch_exl3_cfg(ffn.down_qtype, ffn.down_layout, [&]<int Bits, bool NMajor>() {
            constexpr auto kKernel = exl3_grouped_f16_down_kernel<Bits, NMajor, TileM, KStage>;
            const int smem_b =
                common::prepare_shared<sizeof(Exl3F16DownSmem<Bits, NMajor, TileM, KStage>),
                                       kKernel>(device_id);
            kKernel<<<grid, 256, smem_b, stream>>>(
                mid_had, bank.down, grp, routed_sum, ffn.hidden, ffn.intermediate, row_window,
                h_blk_beg, eff_end, eff_stride);
        });
    };
    if (tile_m <= 8) { run.template operator()<8, 3>(); }
    else if (tile_m <= 16) { run.template operator()<16, 3>(); }
    else if (tile_m <= 32) { run.template operator()<32, 2>(); }
    else { run.template operator()<64, 1>(); }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
