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
//   - Fuses zero_fp32(routed_sum) BEFORE pdl::wait_for_dependencies() so zeroing completely
//     overlaps moe_group_single_block_kernel (eliminating the standalone zero_fp32 launch!).
//   - Triggers pdl::trigger_dependents() immediately after grouping wait so small_t_down CTAs
//     backfill SMs and pre-issue cold w2 loads during the GateUp tail!
//   - Aliases sAcc over sX per warp (cuts SMEM from 15.6 KB -> 8.3 KB) and software-pipelines
//     batch0 across kb iterations (zero extra registers!).
// Note: partial_gu and routed_sum omit __restrict__ per pdl.cuh memory-qualification invariant.
// ============================================================================
template <int Bits, bool NMajor, int NtPerCta>
__global__ __launch_bounds__(128, 6) void exl3_small_t_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t tokens, ExpertMatrixDeviceView gate_bank,
    ExpertMatrixDeviceView up_bank, GroupedRoutingBuffers grp, float* partial_gu, float* routed_sum,
    std::int32_t hidden, std::int32_t intermediate, bool pdl_wait_grp) {
    constexpr int kWarps = 4;
    constexpr int kTileM = 8;

    union WarpSmem {
        __align__(16) __half sX[kTileM * 128];
        __align__(16) float sAcc[NtPerCta * 16 * kTileM];
    };
    __shared__ WarpSmem sWarp[kWarps];
    __shared__ float sXsum[kWarps][kTileM];
    __shared__ std::int32_t sTok[kTileM];

    const int tid = static_cast<int>(threadIdx.x);

    // Zero routed_sum BEFORE PDL wait so it overlaps completely with moe_group_single_block!
    const std::size_t total_vec4 = (static_cast<std::size_t>(tokens) * hidden) >> 2;
    const std::size_t gtid       = static_cast<std::size_t>(blockIdx.x) * 128U + tid;
    const std::size_t gstride    = static_cast<std::size_t>(gridDim.x) * 128U;
    const float4 z4              = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (std::size_t i = gtid; i < total_vec4; i += gstride) {
        reinterpret_cast<float4*>(routed_sum)[i] = z4;
    }

    if (pdl_wait_grp) { pdl::wait_for_dependencies(); }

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

    if (total == 0 && tid == 0) { pdl::trigger_dependents(); }

    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x); task < total;
         task += static_cast<std::int32_t>(gridDim.x)) {
        if (tid == 0 && task + static_cast<std::int32_t>(gridDim.x) >= total) {
            pdl::trigger_dependents();
        }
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

        // Pre-issue first 4-tile weight batch BEFORE sX zeroing & barrier to hide cold DRAM!
        QuadTileBatch<Bits, NMajor, true> batch0[NtPerCta];
        if (warp < k_blocks) {
#pragma unroll
            for (int ni = 0; ni < NtPerCta; ++ni) {
                batch0[ni].load(mat.codes, nt0 + ni, warp * 8, n_tiles, k_tiles, lane);
            }
        }

        if (tid < kTileM) {
            sTok[tid] = (tid < cols) ? grp.sorted_tokens[p0 + tid] : -1;
        }
        if (lane < kTileM) { sXsum[warp][lane] = 0.0F; }
        if (cols < kTileM) {
            const uint2 z = make_uint2(0U, 0U);
            for (int c = cols; c < kTileM; ++c) {
                common::store_vec(sWarp[warp].sX + c * 128 + common::swizzle_xor_64(c, lane * 4),
                                  z);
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

            float suh_s[4];
            load_suh_scaled4(suh + kb * 128, lane, suh_s);

            for (int c = 0; c < cols; ++c) {
                const __nv_bfloat16* x_blk =
                    x + static_cast<std::int64_t>(sTok[c]) * hidden + kb * 128;
                const float blk_sum = transform_x_block_cached_suh_to_f16(
                    x_blk, suh_s, sWarp[warp].sX + c * 128, c, lane);
                if (lane == 0) { sXsum[warp][c] += blk_sum; }
            }
            // Issue second 4-tile batch BEFORE consuming batch0!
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
                        common::smem_addr(sWarp[warp].sX + b_rin * 128 +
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

            // Software-pipeline next iteration's batch0 BEFORE consuming batch1!
            const std::int32_t kb_next = kb + kWarps;
            if (kb_next < k_blocks) {
#pragma unroll
                for (int ni = 0; ni < NtPerCta; ++ni) {
                    batch0[ni].load(mat.codes, nt0 + ni, kb_next * 8, n_tiles, k_tiles, lane);
                }
            }
            run_quad(batch1, 4);
            __syncwarp();
        }

        // Dump warp partial accumulators into aliased sWarp[warp].sAcc for 4-warp reduction.
#pragma unroll
        for (int ni = 0; ni < NtPerCta; ++ni) {
            const int base                                         = ni * 16 * kTileM;
            sWarp[warp].sAcc[base + gid * kTileM + 2 * lid + 0]    = acc[ni][0];
            sWarp[warp].sAcc[base + gid * kTileM + 2 * lid + 1]    = acc[ni][1];
            sWarp[warp].sAcc[base + (gid + 8) * kTileM + 2 * lid + 0] = acc[ni][2];
            sWarp[warp].sAcc[base + (gid + 8) * kTileM + 2 * lid + 1] = acc[ni][3];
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
                    (sWarp[0].sAcc[idx] + sWarp[1].sAcc[idx]) +
                    (sWarp[2].sAcc[idx] + sWarp[3].sAcc[idx]);
                const float val = fmaf(sum_acc, kMul1InvScale, kMul1Bias * sum_x);
                partial_gu[(static_cast<std::int64_t>(p0 + c) * 2 + proj) * intermediate +
                           (nt0 + ni) * 16 + r] = val;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Small-T Decode Fused Finalize-GU + Down: 128-row Hadamard block per CTA, 4 warps.
//   - Fuses inverse FWHT(gate/up) + activation + forward FWHT(down) DIRECTLY inside stage_chunk
//     from L2-hot partial_gu (eliminating exl3_small_t_finalize_gu_kernel and mid_had roundtrip!).
//   - KMajor B2 & B3: full 128-element kb (8 K-tiles) cooperative cp.async.cg.L2::evict_first
//     into double-buffered sCode[2] -> halves __syncthreads() (9 vs 18), 0 predication
//     (2/3 cp.async per thread), doubles DRAM bytes in flight (4/6 KB), keeps partial_gu L2-hot!
//   - PDL consumer of gate_up: pre-issues first full kb (4/6 KB) of cold w2 BEFORE PDL wait!
// Note: partial_gu and routed_sum omit __restrict__ per pdl.cuh memory-qualification invariant.
// ============================================================================
template <int Bits, bool NMajor, int SplitK>
__global__ __launch_bounds__(128, (!NMajor && Bits == 3) ? 5 : 6) void exl3_small_t_down_kernel(
    const float* partial_gu, ExpertMatrixDeviceView gate_bank, ExpertMatrixDeviceView up_bank,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, MoeActivationSpec act,
    float* routed_sum, std::int32_t hidden, std::int32_t intermediate) {
    constexpr int kWarps         = 4;
    constexpr int kTileM         = 8;
    constexpr bool kCoalesceCode = (!NMajor && (Bits == 2 || Bits == 3));
    constexpr int kWordsPerTile  = 8 * Bits;          // 16 (B2) / 24 (B3)
    constexpr int kWordsPerKt    = 8 * kWordsPerTile; // 128 (B2) / 192 (B3)
    constexpr int kVecsPerKt     = 16 * Bits;         // 32 (B2) / 48 (B3)
    constexpr int kVecsPerKb     = 8 * kVecsPerKt;    // 256 (B2) / 384 (B3)

    __shared__ __align__(16) __half sX[2][kTileM * 128]; // 4 KB; reused as float sOut[8*128]
    __shared__ __align__(16) std::uint32_t
        sCode[kCoalesceCode ? 2 : 1][kCoalesceCode ? (8 * kWordsPerKt) : 1];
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
    const std::int32_t k_blocks = intermediate >> 7;
    const std::int32_t total    = num_jobs * h_blks * SplitK;

    bool waited_pdl = false;

    for (std::int32_t task = static_cast<std::int32_t>(blockIdx.x); task < total;
         task += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t sk    = (SplitK == 1) ? 0 : (task % SplitK);
        const std::int32_t jh    = (SplitK == 1) ? task : (task / SplitK);
        const std::int32_t job   = jh / h_blks;
        const std::int32_t h_blk = jh - job * h_blks;
        const std::int32_t exp   = grp.job_experts[job];
        const std::int32_t p0    = grp.job_starts[job];
        const std::int32_t cols  = grp.job_counts[job];

        const auto w1 = resolve_expert_matrix(gate_bank, exp);
        const auto w3 = resolve_expert_matrix(up_bank, exp);
        const auto w2 = resolve_expert_matrix(down_bank, exp);
        if (!w1.valid || !w3.valid || !w2.valid) { continue; }

        const std::int32_t kb_begin = (SplitK == 1) ? 0 : ((k_blocks * sk) / SplitK);
        const std::int32_t kb_end   = (SplitK == 1) ? k_blocks : ((k_blocks * (sk + 1)) / SplitK);
        if (kb_begin >= kb_end) { continue; }

        if (tid < kTileM) { sXsum[tid] = 0.0F; }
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

        // Fused Finalize-GU: L2-hot partial_gu -> H_128 * svh -> Act -> * suh_w2 -> H_128 -> sX!
        auto stage_kb = [&](int stage, std::int32_t kb) {
            if (warp >= cols) { return; }
            const std::int32_t i0 = kb * 128;
            const uint2 b1        = common::load_vec<uint2>(
                reinterpret_cast<const __half*>(w1.scales) + i0 + lane * 4);
            const uint2 b3s = common::load_vec<uint2>(
                reinterpret_cast<const __half*>(w3.scales) + i0 + lane * 4);
            const uint2 b2 = common::load_vec<uint2>(
                reinterpret_cast<const __half*>(w2.high) + i0 + lane * 4);
            const float2 v1a = __half22float2(common::half2_from_bits(b1.x));
            const float2 v1b = __half22float2(common::half2_from_bits(b1.y));
            const float2 v3a = __half22float2(common::half2_from_bits(b3s.x));
            const float2 v3b = __half22float2(common::half2_from_bits(b3s.y));
            const float2 u2a = __half22float2(common::half2_from_bits(b2.x));
            const float2 u2b = __half22float2(common::half2_from_bits(b2.y));

            const float s1[4] = {v1a.x * kInvSqrt128, v1a.y * kInvSqrt128, v1b.x * kInvSqrt128,
                                 v1b.y * kInvSqrt128};
            const float s3[4] = {v3a.x * kInvSqrt128, v3a.y * kInvSqrt128, v3b.x * kInvSqrt128,
                                 v3b.y * kInvSqrt128};
            const float u2[4] = {u2a.x * kInvSqrt128, u2a.y * kInvSqrt128, u2b.x * kInvSqrt128,
                                 u2b.y * kInvSqrt128};

            for (int c = warp; c < cols; c += kWarps) {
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
                common::store_vec(sX[stage] + c * 128 + common::swizzle_xor_64(c, lane * 4),
                                  packed);

                const float2 f01 = __half22float2(h01);
                const float2 f23 = __half22float2(h23);
                const float s    = common::warp_sum((f01.x + f01.y) + (f23.x + f23.y));
                if (lane == 0) { sXsum[c] += s; }
            }
        };

        if constexpr (kCoalesceCode) {
            const std::uint64_t w_policy = common::l2_streaming_policy();
            // Full 128-element kb (8 K-tiles = 256/384 x 16B = 2/3 cp.async per thread, 0 branch!).
            auto issue_cp_kb = [&](int st, std::int32_t kb) {
                const std::int32_t kt_base = kb * 8;
#pragma unroll
                for (int v = tid; v < kVecsPerKb; v += 128) {
                    const int kt_in = v / kVecsPerKt;
                    const int v_in  = v - kt_in * kVecsPerKt;
                    const auto* src =
                        exl3_tile_ptr<Bits, false>(w2.codes, h_blk * 8, kt_base + kt_in, n_tiles,
                                                   k_tiles) +
                        v_in * 4;
                    common::cp_async_cache_hint<Cache::cg>(
                        &sCode[st][kt_in * kWordsPerKt + v_in * 4], src, 16, w_policy);
                }
                common::cp_commit();
            };

            // Pre-issue first full kb (4 KB B2 / 6 KB B3) of cold w2 BEFORE PDL wait!
            issue_cp_kb(0, kb_begin);
            if (!waited_pdl) {
                pdl::wait_for_dependencies();
                waited_pdl = true;
            }
            stage_kb(0, kb_begin);
            common::cp_wait<0>();
            __syncthreads();

            int st = 0;
            for (std::int32_t kb = kb_begin; kb < kb_end; ++kb) {
                const bool has_next = (kb + 1 < kb_end);
                if (has_next) {
                    issue_cp_kb(st ^ 1, kb + 1);
                    stage_kb(st ^ 1, kb + 1);
                }

#pragma unroll
                for (int kt_in = 0; kt_in < 8; ++kt_in) {
                    const int row_base = kt_in * kWordsPerKt + warp * (2 * kWordsPerTile);
                    const std::uint32_t cur0 =
                        (lane < kWordsPerTile) ? sCode[st][row_base + lane] : 0U;
                    const std::uint32_t cur1 =
                        (lane < kWordsPerTile) ? sCode[st][row_base + kWordsPerTile + lane] : 0U;

                    unsigned b0, b1;
                    const int bc = kt_in * 16 + b_koff;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(sX[st] + b_rin * 128 +
                                          common::swizzle_xor_64(b_rin, bc)));

                    unsigned a0, a1, a2, a3;
                    decode_tile_to_mma_f16_a<Bits>(cur0, lane, b3, a0, a1, a2, a3);
                    common::mma_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    decode_tile_to_mma_f16_a<Bits>(cur1, lane, b3, a0, a1, a2, a3);
                    common::mma_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b0, b1);
                }

                if (has_next) {
                    common::cp_wait<0>();
                    __syncthreads();
                    st ^= 1;
                }
            }
        } else {
            const std::int32_t kt_begin = kb_begin * 8;
            const std::int32_t kt_end   = kb_end * 8;
            // B4 (already 128B full-warp coalesced per tile) and NMajor fallback:
            // Pre-issue first 2 K-tiles BEFORE PDL wait!
            std::uint32_t r0a = load_tile_word_cs<Bits>(
                exl3_tile_ptr<Bits, NMajor>(w2.codes, nt0, kt_begin, n_tiles, k_tiles), lane);
            std::uint32_t r1a = load_tile_word_cs<Bits>(
                exl3_tile_ptr<Bits, NMajor>(w2.codes, nt1, kt_begin, n_tiles, k_tiles), lane);
            std::uint32_t r0b =
                (kt_begin + 1 < kt_end)
                    ? load_tile_word_cs<Bits>(exl3_tile_ptr<Bits, NMajor>(
                                                  w2.codes, nt0, kt_begin + 1, n_tiles, k_tiles),
                                              lane)
                    : 0U;
            std::uint32_t r1b =
                (kt_begin + 1 < kt_end)
                    ? load_tile_word_cs<Bits>(exl3_tile_ptr<Bits, NMajor>(
                                                  w2.codes, nt1, kt_begin + 1, n_tiles, k_tiles),
                                              lane)
                    : 0U;

            if (!waited_pdl) {
                pdl::wait_for_dependencies();
                waited_pdl = true;
            }
            int stage = 0;
            stage_kb(0, kb_begin);
            __syncthreads();

            for (std::int32_t kb = kb_begin; kb < kb_end; ++kb) {
                const std::int32_t kt0 = kb * 8;
                const int next_stage   = stage ^ 1;
                const bool has_next_ch = (kb + 1 < kb_end);

#pragma unroll
                for (int kt_in = 0; kt_in < 8; ++kt_in) {
                    const std::uint32_t cur0 = r0a;
                    const std::uint32_t cur1 = r1a;
                    r0a                      = r0b;
                    r1a                      = r1b;
                    const std::int32_t kn    = kt0 + kt_in + 2;
                    if (kn < kt_end) {
                        r0b = load_tile_word_cs<Bits>(
                            exl3_tile_ptr<Bits, NMajor>(w2.codes, nt0, kn, n_tiles, k_tiles), lane);
                        r1b = load_tile_word_cs<Bits>(
                            exl3_tile_ptr<Bits, NMajor>(w2.codes, nt1, kn, n_tiles, k_tiles), lane);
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
                    stage_kb(next_stage, kb + 1);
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
            reinterpret_cast<const __half*>(w2.scales) + h0 + lane * 4);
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

void launch_exl3_small_t_gate_up(const __nv_bfloat16* x, std::int32_t tokens,
                                 const ExpertBankDeviceView& bank, const GroupedRoutingBuffers& grp,
                                 const MoeFfnSpec& ffn, float* partial_gu, float* routed_sum,
                                 bool pdl_wait_grp, int sm_count, cudaStream_t stream) {
    const int grid_gu = std::max(1, sm_count * 6);
    const int n_tiles = ffn.intermediate >> 4;
    dispatch_exl3_cfg(ffn.gate_up_qtype, ffn.gate_up_layout, [&]<int Bits, bool NMajor>() {
        auto launch_k = [&]<int Nt>() {
            constexpr auto kKernel = exl3_small_t_gate_up_kernel<Bits, NMajor, Nt>;
            if (pdl_wait_grp) {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{dim3(grid_gu), dim3(128), 0, stream}, kKernel, x, tokens,
                    bank.gate_up, bank.up, grp, partial_gu, routed_sum, ffn.hidden,
                    ffn.intermediate, true));
            } else {
                kKernel<<<grid_gu, 128, 0, stream>>>(x, tokens, bank.gate_up, bank.up, grp,
                                                     partial_gu, routed_sum, ffn.hidden,
                                                     ffn.intermediate, false);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if constexpr (Bits == 2) {
            if ((n_tiles % 3) == 0) { launch_k.template operator()<3>(); }
            else { launch_k.template operator()<2>(); }
        } else {
            launch_k.template operator()<1>();
        }
    });
}

void launch_exl3_small_t_down(const float* partial_gu, std::int32_t tokens, std::int32_t top_k,
                              const ExpertBankDeviceView& bank, const GroupedRoutingBuffers& grp,
                              const MoeFfnSpec& ffn, float* routed_sum, int sm_count,
                              cudaStream_t stream) {
    const int grid_dn           = std::max(1, sm_count * 8);
    const std::int32_t k_blocks = ffn.intermediate >> 7;
    const std::int32_t h_blks   = ffn.hidden >> 7;
    const bool split_k =
        (k_blocks >= 2) && (static_cast<std::int64_t>(tokens) * top_k * h_blks <
                            static_cast<std::int64_t>(sm_count) * 4);
    dispatch_exl3_cfg(ffn.down_qtype, ffn.down_layout, [&]<int Bits, bool NMajor>() {
        if (split_k) {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dim3(grid_dn), dim3(128), 0, stream},
                exl3_small_t_down_kernel<Bits, NMajor, 2>, partial_gu, bank.gate_up, bank.up,
                bank.down, grp, ffn.activation, routed_sum, ffn.hidden, ffn.intermediate));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dim3(grid_dn), dim3(128), 0, stream},
                exl3_small_t_down_kernel<Bits, NMajor, 1>, partial_gu, bank.gate_up, bank.up,
                bank.down, grp, ffn.activation, routed_sum, ffn.hidden, ffn.intermediate));
        }
    });
}

} // namespace ninfer::ops::sm12x::moe
