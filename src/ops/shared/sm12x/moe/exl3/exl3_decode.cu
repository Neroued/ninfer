#include "cuda_bridge.h"
#include "pdl.cuh"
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
// Small-T Decode GateUp: NtPerCta x 16 rows per CTA, 4 warps K-parallel!
//   - NtPerCta=1 (B3/B4): 16 rows/CTA -> 432 CTAs on DSpark K=3 (zero tail-wave starvation!)
//   - NtPerCta=2 (B2)   : 32 rows/CTA -> halves FWHT(diag(suh)*x) & x/suh L2 reads for tiny 2-bit!
// Zero local memory spill (sXsum accumulated directly in SMEM), 128B-aligned quad-tile loads
// for NMajor (B2/B3/B4), padded sX rows zeroed ONCE per task, PDL trigger on completion!
// ============================================================================
template <int Bits, bool NMajor, int NtPerCta>
__global__ __launch_bounds__(128, 6) void exl3_small_t_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, GroupedRoutingBuffers grp,
    float* __restrict__ partial_gu, std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kWarps = 4;
    constexpr int kTileM = 8;

    __shared__ __align__(16) __half sX[kWarps][kTileM * 128];
    __shared__ __align__(16) float sAcc[kWarps][NtPerCta * 16 * kTileM];
    __shared__ float sXsum[kWarps][kTileM];
    __shared__ std::int32_t sTok[kTileM];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t num_jobs  = grp.meta[0];
    const std::int32_t n_tiles   = intermediate >> 4;
    const std::int32_t nt_groups = n_tiles / NtPerCta;
    const std::int32_t k_tiles   = hidden >> 4;
    const std::int32_t k_blocks  = hidden >> 7;
    const std::int32_t strips_pe = nt_groups * 2;
    const std::int32_t total     = num_jobs * strips_pe;

    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x); task < total;
         task += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t job  = task / strips_pe;
        const std::int32_t rem  = task - job * strips_pe;
        const std::int32_t proj = rem / nt_groups; // 0 = gate (w1), 1 = up (w3)
        const std::int32_t nt0  = (rem - proj * nt_groups) * NtPerCta;
        const std::int32_t exp  = grp.job_experts[job];
        const std::int32_t p0   = grp.job_starts[job];
        const std::int32_t cols = grp.job_counts[job];

        const auto mat = resolve_expert_matrix(proj == 0 ? gate_bank : up_bank, exp);
        if (!mat.valid) {
            for (int ni = 0; ni < NtPerCta; ++ni) {
                if (tid < cols * 16) {
                    const int c = tid >> 4;
                    const int r = tid & 15;
                    partial_gu[(static_cast<std::int64_t>(p0 + c) * 2 + proj) * intermediate +
                               (nt0 + ni) * 16 + r] = 0.0F;
                }
            }
            __syncthreads();
            continue;
        }

        if (tid < kTileM) {
            sTok[tid] = (tid < cols) ? grp.sorted_tokens[p0 + tid] : -1;
        }
        if (lane < kTileM) { sXsum[warp][lane] = 0.0F; }
        // Zero unused sX rows ONCE per task (never mutated in the K-loop)
        if (cols < kTileM) {
            const uint2 z = make_uint2(0U, 0U);
            for (int c = cols; c < kTileM; ++c) {
                common::store_vec(sX[warp] + c * 128 + common::swizzle_xor_64(c, lane * 4), z);
            }
        }
        __syncthreads();

        const auto* suh = reinterpret_cast<const __half*>(mat.high);
        float acc[NtPerCta][4];
#pragma unroll
        for (int ni = 0; ni < NtPerCta; ++ni) {
            acc[ni][0] = 0.0F;
            acc[ni][1] = 0.0F;
            acc[ni][2] = 0.0F;
            acc[ni][3] = 0.0F;
        }

        for (std::int32_t kb = warp; kb < k_blocks; kb += kWarps) {
            const int kt_base = kb * 8;
            // Issue first 4-tile weight batch(es) BEFORE FWHT so DRAM loads overlap x * suh + FWHT!
            QuadTileBatch<Bits, NMajor, true> batch0[NtPerCta];
#pragma unroll
            for (int ni = 0; ni < NtPerCta; ++ni) {
                batch0[ni].load(mat.codes, nt0 + ni, kt_base, n_tiles, k_tiles, lane);
            }

            float suh_s[4];
            load_suh_scaled4(suh + kb * 128, lane, suh_s);

            for (int c = 0; c < cols; ++c) {
                const __nv_bfloat16* x_blk =
                    x + static_cast<std::int64_t>(sTok[c]) * hidden + kb * 128;
                const float blk_sum = transform_x_block_cached_suh_to_f16(
                    x_blk, suh_s, sX[warp] + c * 128, c, lane);
                if (lane == 0) { sXsum[warp][c] += blk_sum; }
            }
            // Issue second 4-tile batch(es) BEFORE consuming batch0!
            QuadTileBatch<Bits, NMajor, true> batch1[NtPerCta];
#pragma unroll
            for (int ni = 0; ni < NtPerCta; ++ni) {
                batch1[ni].load(mat.codes, nt0 + ni, kt_base + 4, n_tiles, k_tiles, lane);
            }
            __syncwarp();

            auto run_quad = [&](const QuadTileBatch<Bits, NMajor, true> (&batches)[NtPerCta],
                                int kt_off) {
                auto step = [&]<int TIdx>() {
                    unsigned b0, b1;
                    const int bc = (kt_off + TIdx) * 16 + b_koff;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(sX[warp] + b_rin * 128 +
                                          common::swizzle_xor_64(b_rin, bc)));
#pragma unroll
                    for (int ni = 0; ni < NtPerCta; ++ni) {
                        std::uint32_t c[8];
                        batches[ni].template extract<TIdx>(lane, b3, c);
                        unsigned a0, a1, a2, a3;
                        codes_to_mma_f16_a(c, a0, a1, a2, a3);
                        common::mma_f16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2,
                                        a3, b0, b1);
                    }
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            };
            run_quad(batch0, 0);
            run_quad(batch1, 4);
            __syncwarp();
        }

        // Dump warp partial accumulators to SMEM for 4-warp reduction
#pragma unroll
        for (int ni = 0; ni < NtPerCta; ++ni) {
            const int base                                   = ni * 16 * kTileM;
            sAcc[warp][base + gid * kTileM + 2 * lid + 0]    = acc[ni][0];
            sAcc[warp][base + gid * kTileM + 2 * lid + 1]    = acc[ni][1];
            sAcc[warp][base + (gid + 8) * kTileM + 2 * lid + 0] = acc[ni][2];
            sAcc[warp][base + (gid + 8) * kTileM + 2 * lid + 1] = acc[ni][3];
        }
        __syncthreads();

        const int r = tid >> 3;
        const int c = tid & 7;
        if (c < cols) {
            const float sum_x =
                (sXsum[0][c] + sXsum[1][c]) + (sXsum[2][c] + sXsum[3][c]);
#pragma unroll
            for (int ni = 0; ni < NtPerCta; ++ni) {
                const int idx = ni * 128 + tid;
                const float sum_acc =
                    (sAcc[0][idx] + sAcc[1][idx]) + (sAcc[2][idx] + sAcc[3][idx]);
                const float val = fmaf(sum_acc, kMul1InvScale, kMul1Bias * sum_x);
                partial_gu[(static_cast<std::int64_t>(p0 + c) * 2 + proj) * intermediate +
                           (nt0 + ni) * 16 + r] = val;
            }
        }
        __syncthreads();
    }
    if (tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Small-T GateUp Finalize: L2-resident partial_gu -> H_128 * svh -> Act -> * suh_w2 -> H_128 -> mid_had
// PDL consumer of gate_up (overlaps svh/suh prefetch before wait) & PDL producer of small_t_down!
// Note: partial_gu intentionally omits __restrict__ per pdl.cuh memory-qualification invariant.
// ============================================================================
__global__ __launch_bounds__(128, 8) void exl3_small_t_finalize_gu_kernel(
    const float* partial_gu, ExpertMatrixDeviceView gate_bank, ExpertMatrixDeviceView up_bank,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, MoeActivationSpec act,
    __half* __restrict__ mid_had, std::int32_t intermediate) {
    const int tid                      = static_cast<int>(threadIdx.x);
    const int warp                     = tid >> 5;
    const int lane                     = tid & 31;
    const std::int32_t i_blks          = intermediate >> 7;
    const std::int32_t num_jobs        = grp.meta[0];
    const std::int32_t total_jobs_blks = num_jobs * i_blks;

    bool waited_pdl = false;
    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
         task < total_jobs_blks; task += static_cast<std::int32_t>(gridDim.x) * 4) {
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
            if (!waited_pdl) {
                pdl::wait_for_dependencies();
                waited_pdl = true;
            }
            const uint2 z = make_uint2(0U, 0U);
            for (int c = 0; c < cols; ++c) {
                common::store_vec(
                    mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + i0 + lane * 4, z);
            }
            continue;
        }

        // Prefetch static svh/suh scales BEFORE PDL wait to hide DRAM latency during gate_up tail!
        const auto* svh1 = reinterpret_cast<const __half*>(w1.scales) + i0 + lane * 4;
        const auto* svh3 = reinterpret_cast<const __half*>(w3.scales) + i0 + lane * 4;
        const auto* suh2 = reinterpret_cast<const __half*>(w2.high) + i0 + lane * 4;

        const uint2 b1   = common::load_vec<uint2>(svh1);
        const uint2 b3   = common::load_vec<uint2>(svh3);
        const uint2 b2   = common::load_vec<uint2>(suh2);
        const float2 v1a = __half22float2(common::half2_from_bits(b1.x));
        const float2 v1b = __half22float2(common::half2_from_bits(b1.y));
        const float2 v3a = __half22float2(common::half2_from_bits(b3.x));
        const float2 v3b = __half22float2(common::half2_from_bits(b3.y));
        const float2 u2a = __half22float2(common::half2_from_bits(b2.x));
        const float2 u2b = __half22float2(common::half2_from_bits(b2.y));

        const float s1[4] = {v1a.x * kInvSqrt128, v1a.y * kInvSqrt128, v1b.x * kInvSqrt128,
                             v1b.y * kInvSqrt128};
        const float s3[4] = {v3a.x * kInvSqrt128, v3a.y * kInvSqrt128, v3b.x * kInvSqrt128,
                             v3b.y * kInvSqrt128};
        const float u2[4] = {u2a.x * kInvSqrt128, u2a.y * kInvSqrt128, u2b.x * kInvSqrt128,
                             u2b.y * kInvSqrt128};

        if (!waited_pdl) {
            pdl::wait_for_dependencies();
            waited_pdl = true;
        }

        for (int c = 0; c < cols; ++c) {
            const std::int64_t p = p0 + c;
            const float4 g4      = common::load_vec<float4>(
                partial_gu + (p * 2 + 0) * intermediate + i0 + lane * 4);
            const float4 u4 = common::load_vec<float4>(
                partial_gu + (p * 2 + 1) * intermediate + i0 + lane * 4);
            float g[4] = {g4.x, g4.y, g4.z, g4.w};
            float u[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht_128_contig_unnorm(g, lane);
            fwht_128_contig_unnorm(u, lane);

            float m[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                m[k] = eval_exl3_activation(act, g[k] * s1[k], u[k] * s3[k]) * u2[k];
            }
            fwht_128_contig_unnorm(m, lane);

            const __half2 h01 = __floats2half2_rn(m[0], m[1]);
            const __half2 h23 = __floats2half2_rn(m[2], m[3]);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned*>(&h01);
            packed.y = *reinterpret_cast<const unsigned*>(&h23);
            common::store_vec(mid_had + p * intermediate + i0 + lane * 4, packed);
        }
    }
    __syncthreads();
    if (tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Small-T Decode Down: 128-row Hadamard block per CTA, 4 warps (2 nt-tiles/warp).
//   - sOut overlays sX (halves base SMEM from 8 KB to 4 KB -> >=6 CTAs/SM!).
//   - KMajor B2 & B3: CTA-wide 128B-coalesced cp.async.cg.16 into double-buffered sCode[2]!
//       * B2: 4 kts x 8 tiles = 128 x 16B = EXACTLY 1 cp.async.cg.16 per thread (4 KB SMEM!)
//       * B3: 4 kts x 8 tiles = 192 x 16B = 1.5 cp.async.cg.16 per thread (6 KB SMEM!)
//   - PDL consumer of finalize_gu: pre-issues first cold w2 loads BEFORE pdl::wait_for_dependencies!
// Note: mid_had intentionally omits __restrict__ per pdl.cuh memory-qualification invariant.
// ============================================================================
template <int Bits, bool NMajor, int SplitK>
__global__ __launch_bounds__(128, 6) void exl3_small_t_down_kernel(
    const __half* mid_had, ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp,
    float* __restrict__ routed_sum, std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kWarps         = 4;
    constexpr int kTileM         = 8;
    constexpr bool kCoalesceCode = (!NMajor && (Bits == 2 || Bits == 3));
    constexpr int kWordsPerTile  = 8 * Bits;       // 16 (B2) / 24 (B3)
    constexpr int kWordsPerKt    = 8 * kWordsPerTile; // 128 (B2) / 192 (B3)
    constexpr int kVecsPerKt     = 16 * Bits;      // 32 (B2) / 48 (B3)

    __shared__ __align__(16) __half sX[2][kTileM * 128]; // 4 KB; reused as float sOut[8*128]
    __shared__ __align__(16) std::uint32_t
        sCode[kCoalesceCode ? 2 : 1][kCoalesceCode ? (4 * kWordsPerKt) : 1];
    __shared__ float sXsum[kTileM];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const B3LanePlan b3 = B3LanePlan::make(lane);

    const std::int32_t num_jobs = grp.meta[0];
    const std::int32_t h_blks   = hidden >> 7;
    const std::int32_t n_tiles  = hidden >> 4;
    const std::int32_t k_tiles  = intermediate >> 4;
    const std::int32_t total    = num_jobs * h_blks * SplitK;

    bool waited_pdl = false;

    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x); task < total;
         task += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t sk    = task % SplitK;
        const std::int32_t jh    = task / SplitK;
        const std::int32_t job   = jh / h_blks;
        const std::int32_t h_blk = jh - job * h_blks;
        const std::int32_t exp   = grp.job_experts[job];
        const std::int32_t p0    = grp.job_starts[job];
        const std::int32_t cols  = grp.job_counts[job];

        const auto mat = resolve_expert_matrix(down_bank, exp);
        if (!mat.valid) { continue; }

        const std::int32_t kt_begin = (k_tiles * sk) / SplitK;
        const std::int32_t kt_end   = (k_tiles * (sk + 1)) / SplitK;
        if (kt_begin >= kt_end) { continue; }

        if (tid < kTileM) { sXsum[tid] = 0.0F; }
        // Zero unused token rows in both stages ONCE per task
        if (cols < kTileM) {
            const uint2 z = make_uint2(0U, 0U);
            for (int c = cols + warp; c < kTileM; c += kWarps) {
                common::store_vec(sX[0] + c * 128 + common::swizzle_xor_64(c, lane * 4), z);
                common::store_vec(sX[1] + c * 128 + common::swizzle_xor_64(c, lane * 4), z);
            }
        }
        __syncthreads();

        const int nt0 = h_blk * 8 + warp * 2;
        const int nt1 = nt0 + 1;

        float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float acc1[4] = {0.0F, 0.0F, 0.0F, 0.0F};

        auto stage_chunk = [&](int stage, std::int32_t kt0, int chunk_k) {
            for (int c = warp; c < cols; c += kWarps) {
                const int k_elem = lane * 4;
                float local_sum  = 0.0F;
                if (k_elem < chunk_k) {
                    const uint2 packed = common::load_vec<uint2>(
                        mid_had + static_cast<std::int64_t>(p0 + c) * intermediate + kt0 * 16 +
                        k_elem);
                    common::store_vec(sX[stage] + c * 128 + common::swizzle_xor_64(c, k_elem),
                                      packed);
                    const float2 f01 = __half22float2(common::half2_from_bits(packed.x));
                    const float2 f23 = __half22float2(common::half2_from_bits(packed.y));
                    local_sum        = (f01.x + f01.y) + (f23.x + f23.y);
                }
                const float s = common::warp_sum(local_sum);
                if (lane == 0) { sXsum[c] += s; }
            }
        };

        if constexpr (kCoalesceCode) {
            // KMajor B2/B3: 8 contiguous tiles per kt = 32/48 x 16B (exact multiples of 128B!).
            // 4 kts = 128/192 x 16B cooperative cp.async.cg.16 into double-buffered sCode[2]!
            auto issue_cp_code = [&](int cs, std::int32_t kt_base, int kt_rem) {
                const int total_vecs = kt_rem * kVecsPerKt;
                for (int v = tid; v < total_vecs; v += 128) {
                    const int kt_in = v / kVecsPerKt;
                    const int v_in  = v - kt_in * kVecsPerKt;
                    const auto* src =
                        exl3_tile_ptr<Bits, false>(mat.codes, h_blk * 8, kt_base + kt_in, n_tiles,
                                                   k_tiles) +
                        v_in * 4;
                    common::cp_async<16, Cache::cg>(&sCode[cs][kt_in * kWordsPerKt + v_in * 4], src);
                }
                common::cp_commit();
            };

            // Pre-issue first 4 K-tiles (2 KB B2 / 3 KB B3) BEFORE PDL wait!
            issue_cp_code(0, kt_begin, min(4, kt_end - kt_begin));
            if (!waited_pdl) {
                pdl::wait_for_dependencies();
                waited_pdl = true;
            }
            int stage_x = 0;
            stage_chunk(0, kt_begin, min(8, kt_end - kt_begin) * 16);
            common::cp_wait<0>();
            __syncthreads();

            for (std::int32_t kt_q = kt_begin; kt_q < kt_end; kt_q += 4) {
                const int q_idx        = (kt_q - kt_begin) >> 2;
                const int cs           = q_idx & 1;
                const int kt_rem       = min(4, kt_end - kt_q);
                const bool has_next_q  = (kt_q + 4 < kt_end);
                const bool second_half = ((q_idx & 1) == 1);
                const int kt_off_in_x  = second_half ? 4 : 0;

                if (has_next_q) {
                    issue_cp_code(cs ^ 1, kt_q + 4, min(4, kt_end - (kt_q + 4)));
                }
                if (second_half && has_next_q) {
                    stage_chunk(stage_x ^ 1, kt_q + 4, min(8, kt_end - (kt_q + 4)) * 16);
                }

#pragma unroll
                for (int kt_in = 0; kt_in < 4; ++kt_in) {
                    if (kt_in >= kt_rem) { break; }
                    const int row_base = kt_in * kWordsPerKt + warp * (2 * kWordsPerTile);
                    const std::uint32_t cur0 =
                        (lane < kWordsPerTile) ? sCode[cs][row_base + lane] : 0U;
                    const std::uint32_t cur1 =
                        (lane < kWordsPerTile) ? sCode[cs][row_base + kWordsPerTile + lane] : 0U;

                    unsigned b0, b1;
                    const int bc = (kt_off_in_x + kt_in) * 16 + b_koff;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(sX[stage_x] + b_rin * 128 +
                                          common::swizzle_xor_64(b_rin, bc)));

                    unsigned a0, a1, a2, a3;
                    decode_tile_to_mma_f16_a<Bits>(cur0, lane, b3, a0, a1, a2, a3);
                    common::mma_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    decode_tile_to_mma_f16_a<Bits>(cur1, lane, b3, a0, a1, a2, a3);
                    common::mma_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b0, b1);
                }

                if (has_next_q) {
                    common::cp_wait<0>();
                    __syncthreads();
                    if (second_half) { stage_x ^= 1; }
                }
            }
        } else {
            // B4 (already 128B full-warp coalesced per tile) and NMajor fallback:
            // Pre-issue first 2 K-tiles BEFORE PDL wait!
            std::uint32_t r0a = load_tile_word_cs<Bits>(
                exl3_tile_ptr<Bits, NMajor>(mat.codes, nt0, kt_begin, n_tiles, k_tiles), lane);
            std::uint32_t r1a = load_tile_word_cs<Bits>(
                exl3_tile_ptr<Bits, NMajor>(mat.codes, nt1, kt_begin, n_tiles, k_tiles), lane);
            std::uint32_t r0b =
                (kt_begin + 1 < kt_end)
                    ? load_tile_word_cs<Bits>(exl3_tile_ptr<Bits, NMajor>(
                                                  mat.codes, nt0, kt_begin + 1, n_tiles, k_tiles),
                                              lane)
                    : 0U;
            std::uint32_t r1b =
                (kt_begin + 1 < kt_end)
                    ? load_tile_word_cs<Bits>(exl3_tile_ptr<Bits, NMajor>(
                                                  mat.codes, nt1, kt_begin + 1, n_tiles, k_tiles),
                                              lane)
                    : 0U;

            if (!waited_pdl) {
                pdl::wait_for_dependencies();
                waited_pdl = true;
            }
            int stage = 0;
            stage_chunk(0, kt_begin, min(8, kt_end - kt_begin) * 16);
            __syncthreads();

            for (std::int32_t kt0 = kt_begin; kt0 < kt_end; kt0 += 8) {
                const int chunk_kt     = min(8, kt_end - kt0);
                const int next_stage   = stage ^ 1;
                const bool has_next_ch = (kt0 + 8 < kt_end);

                for (int kt_in = 0; kt_in < chunk_kt; ++kt_in) {
                    const std::uint32_t cur0 = r0a;
                    const std::uint32_t cur1 = r1a;
                    r0a                      = r0b;
                    r1a                      = r1b;
                    const std::int32_t kn    = kt0 + kt_in + 2;
                    if (kn < kt_end) {
                        r0b = load_tile_word_cs<Bits>(
                            exl3_tile_ptr<Bits, NMajor>(mat.codes, nt0, kn, n_tiles, k_tiles),
                            lane);
                        r1b = load_tile_word_cs<Bits>(
                            exl3_tile_ptr<Bits, NMajor>(mat.codes, nt1, kn, n_tiles, k_tiles),
                            lane);
                    }

                    unsigned b0, b1;
                    const int bc = kt_in * 16 + b_koff;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(sX[stage] + b_rin * 128 +
                                          common::swizzle_xor_64(b_rin, bc)));

                    unsigned a0, a1, a2, a3;
                    decode_tile_to_mma_f16_a<Bits>(cur0, lane, b3, a0, a1, a2, a3);
                    common::mma_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    decode_tile_to_mma_f16_a<Bits>(cur1, lane, b3, a0, a1, a2, a3);
                    common::mma_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b0, b1);
                }
                if (has_next_ch) {
                    stage_chunk(next_stage, kt0 + 8, min(8, kt_end - (kt0 + 8)) * 16);
                    __syncthreads();
                    stage = next_stage;
                }
            }
        }

        // Reuse sX (4 KB) as zero-bank-conflict XOR-swizzled float sOut[8 * 128] (4 KB)!
        __syncthreads();
        auto* sOut    = reinterpret_cast<float*>(sX);
        const int r0a = warp * 32 + gid;
        const int r0b = r0a + 8;
        const int r1a = warp * 32 + 16 + gid;
        const int r1b = r1a + 8;
        const int c0  = 2 * lid;
        const int c1  = c0 + 1;
        if (c0 < cols) {
            sOut[c0 * 128 + swz_out_f32(c0, r0a)] = acc0[0];
            sOut[c0 * 128 + swz_out_f32(c0, r0b)] = acc0[2];
            sOut[c0 * 128 + swz_out_f32(c0, r1a)] = acc1[0];
            sOut[c0 * 128 + swz_out_f32(c0, r1b)] = acc1[2];
        }
        if (c1 < cols) {
            sOut[c1 * 128 + swz_out_f32(c1, r0a)] = acc0[1];
            sOut[c1 * 128 + swz_out_f32(c1, r0b)] = acc0[3];
            sOut[c1 * 128 + swz_out_f32(c1, r1a)] = acc1[1];
            sOut[c1 * 128 + swz_out_f32(c1, r1b)] = acc1[3];
        }
        __syncthreads();

        const std::int32_t h0 = h_blk * 128;
        const uint2 svb       = common::load_vec<uint2>(
            reinterpret_cast<const __half*>(mat.scales) + h0 + lane * 4);
        const float2 sv01 = __half22float2(common::half2_from_bits(svb.x));
        const float2 sv23 = __half22float2(common::half2_from_bits(svb.y));
        const float sv[4] = {sv01.x, sv01.y, sv23.x, sv23.y};
        const float s_k   = kMul1InvScale * kInvSqrt128;

        for (int c = warp; c < cols; c += kWarps) {
            const float4 z4 =
                common::load_vec<float4>(sOut + c * 128 + swz_out_f32(c, lane * 4));
            float v[4] = {z4.x, z4.y, z4.z, z4.w};
            fwht_128_contig_unnorm(v, lane);

            const float bias0 = (lane == 0) ? (kSqrt128 * kMul1Bias * sXsum[c]) : 0.0F;
            const float rw    = grp.sorted_weights[p0 + c];
            const float o0    = fmaf(v[0], s_k, bias0) * sv[0] * rw;
            const float o1    = (v[1] * s_k) * sv[1] * rw;
            const float o2    = (v[2] * s_k) * sv[2] * rw;
            const float o3    = (v[3] * s_k) * sv[3] * rw;

            const std::int32_t tok = grp.sorted_tokens[p0 + c];
            red_global_add_v4(routed_sum + static_cast<std::int64_t>(tok) * hidden + h0 + lane * 4,
                              o0, o1, o2, o3);
        }
        __syncthreads();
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

void launch_exl3_small_t_gate_up(const __nv_bfloat16* x, const ExpertBankDeviceView& bank,
                                 const GroupedRoutingBuffers& grp, const MoeFfnSpec& ffn,
                                 float* partial_gu, __half* mid_had, int sm_count,
                                 cudaStream_t stream) {
    const int grid_gu = std::max(1, sm_count * 12);
    const int n_tiles = ffn.intermediate >> 4;
    dispatch_exl3_cfg(ffn.gate_up_qtype, ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
        if constexpr (Bits == 2) {
            if ((n_tiles % 3) == 0) {
                exl3_small_t_gate_up_kernel<2, NMajor, 3><<<grid_gu, 128, 0, stream>>>(
                    x, bank.gate_up, bank.up, grp, partial_gu, ffn.hidden, ffn.intermediate);
            } else {
                exl3_small_t_gate_up_kernel<2, NMajor, 2><<<grid_gu, 128, 0, stream>>>(
                    x, bank.gate_up, bank.up, grp, partial_gu, ffn.hidden, ffn.intermediate);
            }
        } else {
            exl3_small_t_gate_up_kernel<Bits, NMajor, 1><<<grid_gu, 128, 0, stream>>>(
                x, bank.gate_up, bank.up, grp, partial_gu, ffn.hidden, ffn.intermediate);
        }
    });
    CUDA_CHECK(cudaGetLastError());

    const int grid_fin = std::max(1, sm_count * 4);
    CUDA_CHECK(pdl::launch_dependent(
        pdl::LaunchConfig{dim3(grid_fin), dim3(128), 0, stream}, exl3_small_t_finalize_gu_kernel,
        partial_gu, bank.gate_up, bank.up, bank.down, grp, ffn.activation, mid_had,
        ffn.intermediate));
}

void launch_exl3_small_t_down(const __half* mid_had, const ExpertBankDeviceView& bank,
                              const GroupedRoutingBuffers& grp, const MoeFfnSpec& ffn,
                              float* routed_sum, int sm_count, cudaStream_t stream) {
    const int grid_dn  = std::max(1, sm_count * 8);
    const bool split_k = (ffn.intermediate >= 256);
    dispatch_exl3_cfg(ffn.down_qtype, ffn.down_layout, [&]<int Bits, bool NMajor>() {
        if (split_k) {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dim3(grid_dn), dim3(128), 0, stream},
                exl3_small_t_down_kernel<Bits, NMajor, 2>, mid_had, bank.down, grp, routed_sum,
                ffn.hidden, ffn.intermediate));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dim3(grid_dn), dim3(128), 0, stream},
                exl3_small_t_down_kernel<Bits, NMajor, 1>, mid_had, bank.down, grp, routed_sum,
                ffn.hidden, ffn.intermediate));
        }
    });
}

} // namespace ninfer::ops::sm12x::moe
