#include "ops/shared/sm12x/moe/fp8/launch.h"

#include "ninfer/core/device.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/launch.h"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/quant/fp8.cuh"
#include "ops/shared/sm12x/moe/core/activation.cuh"
#include "ops/shared/sm12x/moe/core/expert_access.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::moe {
namespace {

constexpr int kTmaKStep  = 128;
constexpr int kTmaCols   = 128;
constexpr int kTmaStages = 2;
constexpr std::size_t kMaxDynamicSmem = 99U * 1024U;

struct alignas(128) Fp8TmaMaps {
    CUtensorMap weights;
    CUtensorMap mid_codes;
};

__device__ __forceinline__ int tma_swizzle_128b(int row, int col_bytes) noexcept {
    return row * kTmaKStep + (col_bytes ^ ((row & 7) << 4));
}

__device__ __forceinline__ void red_global_add_v4(float* out, float x, float y, float z, float w) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(out), "f"(x), "f"(y), "f"(z), "f"(w)
                 : "memory");
}

__device__ __forceinline__ void bulk_load_global(void* dst, const void* src, int bytes,
                                                 std::uint64_t* barrier) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :
        : "r"(common::smem_addr(dst)), "l"(src), "r"(bytes), "r"(common::smem_addr(barrier))
        : "memory");
}

__device__ __forceinline__ std::uint32_t resolve_physical_slot(const ExpertMatrixDeviceView& bank,
                                                               std::int32_t expert) {
    if (expert < 0) { return bank.physical_count; }
    return bank.expert_indices ? bank.expert_indices[expert] : static_cast<std::uint32_t>(expert);
}

// Parameterized Warp-Specialized TMA Shared Memory Layout:
// Supports arbitrary tile shapes (Features = 64/96 for GateUp, 128/192 for Down),
// optional dynamic bulk weight-scale tail (BulkWScales = true), and transposed MMA (Swapped = true).
template <bool Gate, bool IsMxfp8, int Features, int RowWarps, int TokWarps,
          bool BulkWScales = false>
struct alignas(128) Fp8TmaSmem {
    static constexpr int kBranches     = Gate ? 2 : 1;
    static constexpr int kConsWarps    = RowWarps * TokWarps;
    static constexpr int kProdThreads  = Gate ? 128 : 32; // Down uses TMA for both W and mid_codes!
    static constexpr int kTotalThr     = kProdThreads + kConsWarps * 32;
    static constexpr bool kUseRegRedist = (kProdThreads == 128) && ((kConsWarps % 4) == 0);

    alignas(128) std::uint8_t w[kTmaStages][kBranches][Features * kTmaKStep];
    alignas(128) std::uint8_t x[kTmaStages][kTmaCols * kTmaKStep];
    alignas(16) unsigned w_scales[BulkWScales ? 1 : kTmaStages][BulkWScales ? 1 : kBranches]
                                 [BulkWScales ? 1 : Features];
    alignas(16) unsigned x_scales[kTmaStages][kTmaCols][IsMxfp8 ? 1 : 2];
    alignas(16) float row_scales[IsMxfp8 ? 1 : (kBranches * Features)];
    alignas(16) float gate_amax[(Gate && !IsMxfp8) ? kTmaCols : 1][RowWarps];
    std::uint64_t full[kTmaStages];
    std::uint64_t empty[kTmaStages];
    std::int32_t tokens[kTmaCols];
    float coeffs[Gate ? 1 : kTmaCols];
};

template <Fp8ScaleMode Mode>
__device__ __forceinline__ float load_fp8_block_scale(const std::byte* scales, int row, int k64,
                                                      int k_dim) {
    if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
        const int k_blks = (k_dim + 127) >> 7;
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
            scales)[static_cast<std::int64_t>(row >> 7) * k_blks + (k64 >> 1)]);
    } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
        const int k_blks = (k_dim + 127) >> 7;
        return reinterpret_cast<const float*>(
            scales)[static_cast<std::int64_t>(row >> 7) * k_blks + (k64 >> 1)];
    } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
        const int k_blks = (k_dim + 63) >> 6;
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
            scales)[static_cast<std::int64_t>(row >> 6) * k_blks + k64]);
    } else {
        return 1.0F;
    }
}

// ============================================================================
// Warp-Specialized TMA MXFP8 Grouped MMA (GateUp & Down)
// Supports BulkWScales (cp.async.bulk of all K weight scales once at kt==0)
// and Swapped (W as A M16, X as B N8 -> 4x W reuse + 20% fewer ldmatrix in Down).
// ============================================================================
template <bool Gate, int Features, int RowWarps, int TokWarps, bool BulkWScales, bool Swapped,
          class Act>
__global__ __launch_bounds__(
    Fp8TmaSmem<Gate, true, Features, RowWarps, TokWarps, BulkWScales>::kTotalThr, 1)
void mxfp8_tma_grouped_kernel(const __grid_constant__ Fp8TmaMaps maps, ExpertMatrixDeviceView bank,
                              const std::uint8_t* __restrict__ x_codes,
                              const std::uint8_t* __restrict__ x_scales, GroupedRoutingBuffers grp,
                              Act act, std::uint8_t* __restrict__ mid_codes,
                              std::uint8_t* __restrict__ mid_scales, float* __restrict__ routed_sum,
                              std::int32_t hidden, std::int32_t intermediate) {
    using S                    = Fp8TmaSmem<Gate, true, Features, RowWarps, TokWarps, BulkWScales>;
    constexpr int kProdThreads = S::kProdThreads;
    constexpr int kTotalThr    = S::kTotalThr;
    constexpr int kWarpCols    = kTmaCols / TokWarps;
    constexpr int kWarpRows    = Features / RowWarps;
    constexpr int kFragTokens  = Swapped ? 8 : 16;
    constexpr int kFragRows    = Swapped ? 16 : 8;
    constexpr int kMmaTokens   = kWarpCols / kFragTokens;
    constexpr int kMmaRows     = kWarpRows / kFragRows;
    constexpr int kWScaleCount = S::kBranches * Features;

    extern __shared__ __align__(128) std::uint8_t smem_raw[];
    auto& tile                  = *reinterpret_cast<S*>(smem_raw);
    std::uint8_t* bulk_w_scales = smem_raw + sizeof(S);

    const std::int32_t total_jobs = grp.meta[0];
    const std::int32_t rows       = Gate ? intermediate : hidden;
    const std::int32_t k_dim      = Gate ? hidden : intermediate;
    const std::int32_t r_tiles    = rows / Features;
    const std::int32_t k_tiles    = k_dim / kTmaKStep;
    const std::int32_t s_stride   = k_dim >> 5;
    const std::int32_t mid_grps   = intermediate >> 5;

    const std::int32_t job    = static_cast<std::int32_t>(blockIdx.x) / r_tiles;
    const std::int32_t r_tile = static_cast<std::int32_t>(blockIdx.x) - job * r_tiles;
    if (job >= total_jobs) { return; }

    const std::int32_t expert    = grp.job_experts[job];
    const std::int32_t packed    = grp.job_starts[job];
    const std::int32_t columns   = grp.job_counts[job];
    const std::int32_t row_begin = r_tile * Features;
    const std::uint32_t phys     = resolve_physical_slot(bank, expert);
    if (phys >= bank.physical_count) {
        if constexpr (Gate) {
            constexpr int kWordsPerRow = Features / 4;
            for (int idx = threadIdx.x; idx < columns * kWordsPerRow; idx += kTotalThr) {
                const int c = idx / kWordsPerRow;
                const int q = idx - c * kWordsPerRow;
                *reinterpret_cast<unsigned*>(
                    mid_codes + static_cast<std::int64_t>(packed + c) * intermediate + row_begin +
                    q * 4) = 0U;
                if (q < Features / 32) {
                    mid_scales[static_cast<std::int64_t>(packed + c) * mid_grps + (row_begin >> 5) +
                               q] = 127U;
                }
            }
        }
        return;
    }

    const int active_consumers = ((columns + kWarpCols - 1) / kWarpCols) * RowWarps;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kTmaStages; ++s) {
            common::cta_mbarrier_init(&tile.full[s], kProdThreads + 1);
            common::cta_mbarrier_init(&tile.empty[s], active_consumers * 32);
        }
        common::cta_mbarrier_fence_init();
    }
    if (threadIdx.x < columns) {
        tile.tokens[threadIdx.x] = grp.sorted_tokens[packed + threadIdx.x];
        if constexpr (!Gate) {
            tile.coeffs[threadIdx.x] = grp.sorted_weights[packed + threadIdx.x];
        }
    }
    __syncthreads();

    if (threadIdx.x < kProdThreads) {
        if constexpr (S::kUseRegRedist) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        }
        const int tid = threadIdx.x;
        const auto* w_scale_base =
            reinterpret_cast<const std::uint8_t*>(bank.scales) +
            static_cast<std::uint64_t>(phys) * bank.scale_stride;
        const int w_row_base =
            static_cast<int>(static_cast<std::uint64_t>(phys) * (bank.code_stride / k_dim));
        constexpr int kTmaBytes =
            (S::kBranches * Features + (Gate ? 0 : kTmaCols)) * kTmaKStep;
        const int bulk_branch_bytes = Features * s_stride;
        const int bulk_total_bytes  = S::kBranches * bulk_branch_bytes;

        const std::uint8_t* x_src_ptr[8];
        if constexpr (Gate) {
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int item = tid + it * kProdThreads;
                const int col  = item >> 3;
                const int tok  = (col < columns) ? tile.tokens[col] : tile.tokens[0];
                x_src_ptr[it]  = x_codes + static_cast<std::int64_t>(tok) * k_dim;
            }
        }

#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st    = kt & 1;
            const int phase = 1 ^ ((kt >> 1) & 1);
            common::cta_mbarrier_wait(&tile.empty[st], phase);
            auto* full = &tile.full[st];
            if (tid == 0) {
                const int tx = kTmaBytes + ((BulkWScales && kt == 0) ? bulk_total_bytes : 0);
                common::cta_mbarrier_arrive_expect_tx(full, tx);
#pragma unroll
                for (int b = 0; b < S::kBranches; ++b) {
                    common::tma_load_2d(tile.w[st][b], &maps.weights, kt * kTmaKStep,
                                        w_row_base + row_begin + b * rows, full);
                }
                if constexpr (!Gate) {
                    common::tma_load_2d(tile.x[st], &maps.mid_codes, kt * kTmaKStep, packed, full);
                }
                if constexpr (BulkWScales) {
                    if (kt == 0) {
#pragma unroll
                        for (int b = 0; b < S::kBranches; ++b) {
                            bulk_load_global(
                                bulk_w_scales + b * bulk_branch_bytes,
                                w_scale_base +
                                    static_cast<std::int64_t>(row_begin + b * rows) * s_stride,
                                bulk_branch_bytes, full);
                        }
                    }
                }
            }
            if constexpr (!BulkWScales) {
                for (int i = tid; i < kWScaleCount; i += kProdThreads) {
                    const int b   = Gate ? (i / Features) : 0;
                    const int r   = Gate ? (i - b * Features) : i;
                    const int src = row_begin + b * rows + r;
                    common::cp_async<4>(&tile.w_scales[st][b][r],
                                        w_scale_base + static_cast<std::int64_t>(src) * s_stride +
                                            kt * 4);
                }
            }
            // Stage input UE8M0 scales (4 bytes/col)
            for (int c = tid; c < kTmaCols; c += kProdThreads) {
                const int s_row =
                    (c < columns) ? (Gate ? tile.tokens[c] : (packed + c))
                                  : (Gate ? tile.tokens[0] : packed);
                common::cp_async_zfill<4>(&tile.x_scales[st][c][0],
                                          x_scales + static_cast<std::int64_t>(s_row) * s_stride +
                                              kt * 4,
                                          (c < columns) ? 4 : 0);
            }
            // In GateUp, gather input codes via cp.async with L1+L2 caching & 128B swizzle
            if constexpr (Gate) {
                const int k0 = kt * kTmaKStep;
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int item = tid + it * kProdThreads;
                    const int col  = item >> 3;
                    const int seg  = (item & 7) << 4;
                    common::cp_async_zfill<16, Cache::ca>(
                        tile.x[st] + tma_swizzle_128b(col, seg), x_src_ptr[it] + k0 + seg,
                        (col < columns) ? 16 : 0);
                }
            }
            common::cp_commit();
            common::cp_wait<0>();
            common::cta_mbarrier_arrive(full);
        }
        return;
    }

    if constexpr (S::kUseRegRedist) {
        if constexpr (S::kConsWarps == 12) {
            asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" : : : "memory");
        } else {
            asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
        }
    }
    const int c_warp      = (threadIdx.x - kProdThreads) >> 5;
    const int lane        = threadIdx.x & 31;
    const int tok_warp    = c_warp / RowWarps;
    const int row_warp    = c_warp - tok_warp * RowWarps;
    const int first_token = tok_warp * kWarpCols;
    if (first_token >= columns) { return; }

    const int first_row   = row_warp * kWarpRows;
    const int a_row       = (lane & 7) + (lane & 8);
    const int a_col_off   = (lane >> 4) << 4;
    const int b_row_off   = lane & 7;
    const int b_col_off   = (lane & 8) << 1;
    const int bulk_b_step = Features * s_stride;

    float acc[kMmaTokens][S::kBranches][kMmaRows][4]{};

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st    = kt & 1;
        const int phase = (kt >> 1) & 1;
        common::cta_mbarrier_wait(&tile.full[st], phase);

        const int b_scale_off = lane >> 2;
        const int a_scale_off = (lane >> 2) + (((lane & 3) == 1) ? 8 : 0);
        unsigned sx[kMmaTokens];
        if constexpr (Swapped) {
#pragma unroll
            for (int m = 0; m < kMmaTokens; ++m) {
                sx[m] = tile.x_scales[st][first_token + m * 8 + b_scale_off][0];
            }
        } else {
#pragma unroll
            for (int m = 0; m < kMmaTokens; ++m) {
                sx[m] = tile.x_scales[st][first_token + m * 16 + a_scale_off][0];
            }
        }
        unsigned sw[S::kBranches][kMmaRows];
#pragma unroll
        for (int b = 0; b < S::kBranches; ++b) {
#pragma unroll
            for (int n = 0; n < kMmaRows; ++n) {
                const int r = first_row + n * kFragRows + (Swapped ? a_scale_off : b_scale_off);
                if constexpr (BulkWScales) {
                    sw[b][n] = *reinterpret_cast<const unsigned*>(
                        bulk_w_scales + b * bulk_b_step + r * s_stride + kt * 4);
                } else {
                    sw[b][n] = tile.w_scales[st][b][r];
                }
            }
        }

        constexpr int kXWords = Swapped ? 2 : 4;
        constexpr int kWWords = Swapped ? 4 : 2;

        auto load_x = [&](int step, int slot, unsigned (&xf)[2][kMmaTokens][kXWords]) {
#pragma unroll
            for (int m = 0; m < kMmaTokens; ++m) {
                if constexpr (Swapped) {
                    const int col = first_token + m * 8 + b_row_off;
                    const int kb  = step * 32 + b_col_off;
                    common::ldmatrix_x2(
                        xf[slot][m][0], xf[slot][m][1],
                        common::smem_addr(tile.x[st] + tma_swizzle_128b(col, kb)));
                } else {
                    const int col = first_token + m * 16 + a_row;
                    const int kb  = step * 32 + a_col_off;
                    common::ldmatrix_x4(
                        xf[slot][m][0], xf[slot][m][1], xf[slot][m][2], xf[slot][m][3],
                        common::smem_addr(tile.x[st] + tma_swizzle_128b(col, kb)));
                }
            }
        };
        auto load_w = [&](int step, int b, int n, unsigned (&wf)[kWWords]) {
            if constexpr (Swapped) {
                const int r  = first_row + n * 16 + a_row;
                const int kb = step * 32 + a_col_off;
                common::ldmatrix_x4(wf[0], wf[1], wf[2], wf[3],
                                    common::smem_addr(tile.w[st][b] + tma_swizzle_128b(r, kb)));
            } else {
                const int r  = first_row + n * 8 + b_row_off;
                const int kb = step * 32 + b_col_off;
                common::ldmatrix_x2(wf[0], wf[1],
                                    common::smem_addr(tile.w[st][b] + tma_swizzle_128b(r, kb)));
            }
        };

        unsigned xf[2][kMmaTokens][kXWords];
        load_x(0, 0, xf);
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int x_slot = step & 1;
            if (step + 1 < 4) { load_x(step + 1, x_slot ^ 1, xf); }
#pragma unroll
            for (int b = 0; b < S::kBranches; ++b) {
                unsigned wf[2][kWWords];
                load_w(step, b, 0, wf[0]);
#pragma unroll
                for (int n = 0; n < kMmaRows; ++n) {
                    const int w_slot = n & 1;
                    if (n + 1 < kMmaRows) { load_w(step, b, n + 1, wf[w_slot ^ 1]); }
#pragma unroll
                    for (int m = 0; m < kMmaTokens; ++m) {
                        if constexpr (Swapped) {
                            common::mma_fp8_e4m3_scaled(
                                acc[m][b][n][0], acc[m][b][n][1], acc[m][b][n][2], acc[m][b][n][3],
                                wf[w_slot][0], wf[w_slot][1], wf[w_slot][2], wf[w_slot][3],
                                xf[x_slot][m][0], xf[x_slot][m][1], sw[b][n], sx[m], step);
                        } else {
                            common::mma_fp8_e4m3_scaled(
                                acc[m][b][n][0], acc[m][b][n][1], acc[m][b][n][2], acc[m][b][n][3],
                                xf[x_slot][m][0], xf[x_slot][m][1], xf[x_slot][m][2],
                                xf[x_slot][m][3], wf[w_slot][0], wf[w_slot][1], sx[m], sw[b][n],
                                step);
                        }
                    }
                }
            }
        }
        common::cta_mbarrier_arrive(&tile.empty[st]);
    }

    // Zero-SMEM Epilogue!
    if constexpr (Gate) {
        static_assert(!Swapped, "GateUp uses non-swapped layout for 4-lane MXFP8 quant");
        const int base_row = row_begin + first_row + (lane & 3) * 2;
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col   = first_token + m * 16 + p * 8 + (lane >> 2);
                const bool live = (col < columns);
                float2 vals[kMmaRows];
                float amax = 0.0F;
#pragma unroll
                for (int n = 0; n < kMmaRows; ++n) {
                    const float v0 = act(acc[m][0][n][2 * p], acc[m][1][n][2 * p]);
                    const float v1 = act(acc[m][0][n][2 * p + 1], acc[m][1][n][2 * p + 1]);
                    vals[n]        = make_float2(v0, v1);
                    amax           = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                }
                amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
                amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
                const auto sc = common::fp8_ue8m0_scale(amax);
                if (live) {
                    const std::int64_t p_col = static_cast<std::int64_t>(packed + col);
#pragma unroll
                    for (int n = 0; n < kMmaRows; ++n) {
                        const std::uint16_t q2 =
                            common::fp8_quant_code2(vals[n].x, vals[n].y, sc.inverse_scale);
                        *reinterpret_cast<std::uint16_t*>(
                            mid_codes + p_col * intermediate + base_row + n * 8) = q2;
                    }
                    if ((lane & 3) == 0) {
                        mid_scales[p_col * mid_grps + ((row_begin + first_row) >> 5)] = sc.scale;
                    }
                }
            }
        }
    } else if constexpr (Swapped) {
        // Swapped Down: W=A(M16), X=B(N8).
        // 4-shuffle transpose across g=(lane>>2)&3 packs 4 contiguous rows into float4 for red.v4!
        const int g        = (lane >> 2) & 3;
        const int half     = lane >> 4;
        const int col_pair = lane & 3;
        const int row_off  = half * 4 + (g & 2) * 4;
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
            const int c0    = first_token + m * 8 + col_pair * 2;
            const int c1    = c0 + 1;
            const float w0  = (c0 < columns) ? tile.coeffs[c0] : 0.0F;
            const float w1  = (c1 < columns) ? tile.coeffs[c1] : 0.0F;
            const int out_c = c0 + (g & 1);
            const bool live = (out_c < columns);
            const int tok   = live ? tile.tokens[out_c] : 0;
#pragma unroll
            for (int n = 0; n < kMmaRows; ++n) {
                const float d0 = acc[m][0][n][0] * w0;
                const float d1 = acc[m][0][n][1] * w1;
                const float d2 = acc[m][0][n][2] * w0;
                const float d3 = acc[m][0][n][3] * w1;

                const float s0  = __shfl_xor_sync(0xFFFFFFFFU, (g & 1) ? d0 : d1, 4);
                const float s2  = __shfl_xor_sync(0xFFFFFFFFU, (g & 1) ? d2 : d3, 4);
                const float lo0 = (g & 1) ? s0 : d0;
                const float lo1 = (g & 1) ? d1 : s0;
                const float hi0 = (g & 1) ? s2 : d2;
                const float hi1 = (g & 1) ? d3 : s2;

                const float t0 = __shfl_xor_sync(0xFFFFFFFFU, (g & 2) ? lo0 : hi0, 8);
                const float t1 = __shfl_xor_sync(0xFFFFFFFFU, (g & 2) ? lo1 : hi1, 8);

                const float v0 = (g & 2) ? t0 : lo0;
                const float v1 = (g & 2) ? t1 : lo1;
                const float v2 = (g & 2) ? hi0 : t0;
                const float v3 = (g & 2) ? hi1 : t1;
                if (live) {
                    const int r0 = row_begin + first_row + n * 16 + row_off;
                    red_global_add_v4(
                        routed_sum + static_cast<std::int64_t>(tok) * hidden + r0, v0, v1, v2, v3);
                }
            }
        }
    } else {
        const int base_row = row_begin + first_row + (lane & 3) * 2;
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col   = first_token + m * 16 + p * 8 + (lane >> 2);
                const bool live = (col < columns);
                const float coeff = live ? tile.coeffs[col] : 0.0F;
                const int tok     = live ? tile.tokens[col] : 0;
#pragma unroll
                for (int n = 0; n < kMmaRows; ++n) {
                    const float x0 = acc[m][0][n][2 * p] * coeff;
                    const float x1 = acc[m][0][n][2 * p + 1] * coeff;
                    const float p0 = __shfl_xor_sync(0xFFFFFFFFU, x0, 1);
                    const float p1 = __shfl_xor_sync(0xFFFFFFFFU, x1, 1);
                    if (live && ((lane & 1) == 0)) {
                        red_global_add_v4(routed_sum + static_cast<std::int64_t>(tok) * hidden +
                                              base_row + n * 8,
                                          x0, x1, p0, p1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Warp-Specialized TMA FP8 Grouped MMA (Block128Bf16 / Block128Fp32 / Block64Bf16 / RowBf16)
// Uses 16 consumer warps (RowWarps=2, TokWarps=8) for maximal compute occupancy!
// ============================================================================
template <Fp8ScaleMode Mode, bool Gate, int Features, int RowWarps, int TokWarps, class Act>
__global__ __launch_bounds__(Fp8TmaSmem<Gate, false, Features, RowWarps, TokWarps>::kTotalThr, 1)
void fp8_tma_grouped_kernel(const __grid_constant__ Fp8TmaMaps maps, ExpertMatrixDeviceView bank,
                            const std::uint8_t* __restrict__ x_codes,
                            const float* __restrict__ x_scales, std::int32_t x_group_k,
                            GroupedRoutingBuffers grp, Act act, std::uint8_t* __restrict__ mid_codes,
                            float* __restrict__ mid_scales, float* __restrict__ routed_sum,
                            std::int32_t hidden, std::int32_t intermediate) {
    using S                     = Fp8TmaSmem<Gate, false, Features, RowWarps, TokWarps>;
    constexpr int kProdThreads  = S::kProdThreads;
    constexpr int kTotalThr     = S::kTotalThr;
    constexpr int kWarpCols     = kTmaCols / TokWarps;
    constexpr int kMmaTokens    = kWarpCols / 16;
    constexpr int kWarpRows     = Features / RowWarps;
    constexpr int kMmaRows      = kWarpRows / 8;

    extern __shared__ __align__(128) std::uint8_t smem_raw[];
    auto& tile = *reinterpret_cast<S*>(smem_raw);

    const std::int32_t total_jobs = grp.meta[0];
    const std::int32_t rows       = Gate ? intermediate : hidden;
    const std::int32_t k_dim      = Gate ? hidden : intermediate;
    const std::int32_t r_tiles    = rows / Features;
    const std::int32_t k_tiles    = k_dim / kTmaKStep;
    const std::int32_t in_grps    = k_dim / x_group_k;
    const std::int32_t mid_grps   = intermediate >> 6;

    const std::int32_t job    = static_cast<std::int32_t>(blockIdx.x) / r_tiles;
    const std::int32_t r_tile = static_cast<std::int32_t>(blockIdx.x) - job * r_tiles;
    if (job >= total_jobs) { return; }

    const std::int32_t expert    = grp.job_experts[job];
    const std::int32_t packed    = grp.job_starts[job];
    const std::int32_t columns   = grp.job_counts[job];
    const std::int32_t row_begin = r_tile * Features;
    const std::uint32_t phys     = resolve_physical_slot(bank, expert);
    if (phys >= bank.physical_count) {
        if constexpr (Gate) {
            constexpr int kWordsPerRow = Features / 4;
            for (int idx = threadIdx.x; idx < columns * kWordsPerRow; idx += kTotalThr) {
                const int c = idx / kWordsPerRow;
                const int q = idx - c * kWordsPerRow;
                *reinterpret_cast<unsigned*>(
                    mid_codes + static_cast<std::int64_t>(packed + c) * intermediate + row_begin +
                    q * 4) = 0U;
                if (q < Features / 64) {
                    mid_scales[static_cast<std::int64_t>(packed + c) * mid_grps + (row_begin >> 6) +
                               q] = 1.0F;
                }
            }
        }
        return;
    }

    const std::byte* w_scale_base =
        reinterpret_cast<const std::byte*>(bank.scales) +
        static_cast<std::uint64_t>(phys) * bank.scale_stride;
    if constexpr (Mode == Fp8ScaleMode::RowBf16) {
        for (int i = threadIdx.x; i < S::kBranches * Features; i += kTotalThr) {
            const int b = Gate ? (i / Features) : 0;
            const int r = Gate ? (i - b * Features) : i;
            tile.row_scales[i] = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(w_scale_base)[b * rows + row_begin + r]);
        }
    }

    const int active_consumers = ((columns + kWarpCols - 1) / kWarpCols) * RowWarps;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kTmaStages; ++s) {
            common::cta_mbarrier_init(&tile.full[s], kProdThreads + 1);
            common::cta_mbarrier_init(&tile.empty[s], active_consumers * 32);
        }
        common::cta_mbarrier_fence_init();
    }
    if (threadIdx.x < columns) {
        tile.tokens[threadIdx.x] = grp.sorted_tokens[packed + threadIdx.x];
        if constexpr (!Gate) {
            tile.coeffs[threadIdx.x] = grp.sorted_weights[packed + threadIdx.x];
        }
    }
    __syncthreads();

    if (threadIdx.x < kProdThreads) {
        if constexpr (S::kUseRegRedist) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" : : : "memory");
        }
        const int tid = threadIdx.x;
        const int w_row_base =
            static_cast<int>(static_cast<std::uint64_t>(phys) * (bank.code_stride / k_dim));
        constexpr int kTmaBytes =
            (S::kBranches * Features + (Gate ? 0 : kTmaCols)) * kTmaKStep;

        const std::uint8_t* x_src_ptr[8];
        if constexpr (Gate) {
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int item = tid + it * kProdThreads;
                const int col  = item >> 3;
                const int tok  = (col < columns) ? tile.tokens[col] : tile.tokens[0];
                x_src_ptr[it]  = x_codes + static_cast<std::int64_t>(tok) * k_dim;
            }
        }

#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st    = kt & 1;
            const int phase = 1 ^ ((kt >> 1) & 1);
            common::cta_mbarrier_wait(&tile.empty[st], phase);
            auto* full = &tile.full[st];
            if (tid == 0) {
                common::cta_mbarrier_arrive_expect_tx(full, kTmaBytes);
#pragma unroll
                for (int b = 0; b < S::kBranches; ++b) {
                    common::tma_load_2d(tile.w[st][b], &maps.weights, kt * kTmaKStep,
                                        w_row_base + row_begin + b * rows, full);
                }
                if constexpr (!Gate) {
                    common::tma_load_2d(tile.x[st], &maps.mid_codes, kt * kTmaKStep, packed, full);
                }
            }
            for (int c = tid; c < kTmaCols; c += kProdThreads) {
                const int s_row =
                    (c < columns) ? (Gate ? tile.tokens[c] : (packed + c))
                                  : (Gate ? tile.tokens[0] : packed);
                if (x_group_k == 64) {
                    common::cp_async_zfill<8>(
                        &tile.x_scales[st][c][0],
                        x_scales + static_cast<std::int64_t>(s_row) * in_grps + kt * 2,
                        (c < columns) ? 8 : 0);
                } else {
                    common::cp_async_zfill<4>(
                        &tile.x_scales[st][c][0],
                        x_scales + static_cast<std::int64_t>(s_row) * in_grps + kt,
                        (c < columns) ? 4 : 0);
                }
            }
            if constexpr (Gate) {
                const int k0 = kt * kTmaKStep;
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int item = tid + it * kProdThreads;
                    const int col  = item >> 3;
                    const int seg  = (item & 7) << 4;
                    common::cp_async_zfill<16, Cache::ca>(
                        tile.x[st] + tma_swizzle_128b(col, seg), x_src_ptr[it] + k0 + seg,
                        (col < columns) ? 16 : 0);
                }
            }
            common::cp_commit();
            common::cp_wait<0>();
            common::cta_mbarrier_arrive(full);
        }
        return;
    }

    if constexpr (S::kUseRegRedist) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" : : : "memory");
    }
    const int c_warp      = (threadIdx.x - kProdThreads) >> 5;
    const int lane        = threadIdx.x & 31;
    const int tok_warp    = c_warp / RowWarps;
    const int row_warp    = c_warp - tok_warp * RowWarps;
    const int first_token = tok_warp * kWarpCols;
    if (first_token >= columns) { return; }

    const int first_row = row_warp * kWarpRows;
    const int a_row     = (lane & 7) + (lane & 8);
    const int a_col_off = (lane >> 4) << 4;
    const int b_row_off = lane & 7;
    const int b_col_off = (lane & 8) << 1;

    float acc[kMmaTokens][S::kBranches][kMmaRows][4]{};

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st    = kt & 1;
        const int phase = (kt >> 1) & 1;
        common::cta_mbarrier_wait(&tile.full[st], phase);

        auto load_x = [&](int step, int slot, unsigned (&xf)[2][kMmaTokens][4]) {
#pragma unroll
            for (int m = 0; m < kMmaTokens; ++m) {
                const int col = first_token + m * 16 + a_row;
                const int kb  = step * 32 + a_col_off;
                common::ldmatrix_x4(xf[slot][m][0], xf[slot][m][1], xf[slot][m][2],
                                    xf[slot][m][3],
                                    common::smem_addr(tile.x[st] + tma_swizzle_128b(col, kb)));
            }
        };
        auto load_w = [&](int step, int b, int n, unsigned (&wf)[2]) {
            const int r  = first_row + n * 8 + b_row_off;
            const int kb = step * 32 + b_col_off;
            common::ldmatrix_x2(wf[0], wf[1],
                                common::smem_addr(tile.w[st][b] + tma_swizzle_128b(r, kb)));
        };

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64   = kt * 2 + sub;
            const float sw0 = load_fp8_block_scale<Mode>(w_scale_base, row_begin + first_row, k64, k_dim);
            const float sw1 =
                Gate ? load_fp8_block_scale<Mode>(w_scale_base, rows + row_begin + first_row, k64, k_dim)
                     : 1.0F;

            float p[kMmaTokens][S::kBranches][kMmaRows][4]{};
            unsigned xf[2][kMmaTokens][4];
            load_x(sub * 2, 0, xf);
#pragma unroll
            for (int ss = 0; ss < 2; ++ss) {
                const int step   = sub * 2 + ss;
                const int x_slot = ss & 1;
                if (ss == 0) { load_x(step + 1, 1, xf); }
#pragma unroll
                for (int b = 0; b < S::kBranches; ++b) {
                    unsigned wf[2][2];
                    load_w(step, b, 0, wf[0]);
#pragma unroll
                    for (int n = 0; n < kMmaRows; ++n) {
                        const int w_slot = n & 1;
                        if (n + 1 < kMmaRows) { load_w(step, b, n + 1, wf[w_slot ^ 1]); }
#pragma unroll
                        for (int m = 0; m < kMmaTokens; ++m) {
                            common::mma_fp8_e4m3(p[m][b][n][0], p[m][b][n][1], p[m][b][n][2],
                                                 p[m][b][n][3], xf[x_slot][m][0], xf[x_slot][m][1],
                                                 xf[x_slot][m][2], xf[x_slot][m][3], wf[w_slot][0],
                                                 wf[w_slot][1]);
                        }
                    }
                }
            }

            const int xs_idx = (x_group_k == 64) ? sub : 0;
#pragma unroll
            for (int m = 0; m < kMmaTokens; ++m) {
                const int c0_l  = first_token + m * 16 + (lane >> 2);
                const float sx0 = *reinterpret_cast<const float*>(&tile.x_scales[st][c0_l][xs_idx]);
                const float sx1 = *reinterpret_cast<const float*>(&tile.x_scales[st][c0_l + 8][xs_idx]);
                const float f00 = sw0 * sx0;
                const float f01 = sw0 * sx1;
                const float f10 = sw1 * sx0;
                const float f11 = sw1 * sx1;
#pragma unroll
                for (int n = 0; n < kMmaRows; ++n) {
                    acc[m][0][n][0] = fmaf(p[m][0][n][0], f00, acc[m][0][n][0]);
                    acc[m][0][n][1] = fmaf(p[m][0][n][1], f00, acc[m][0][n][1]);
                    acc[m][0][n][2] = fmaf(p[m][0][n][2], f01, acc[m][0][n][2]);
                    acc[m][0][n][3] = fmaf(p[m][0][n][3], f01, acc[m][0][n][3]);
                    if constexpr (Gate) {
                        acc[m][1][n][0] = fmaf(p[m][1][n][0], f10, acc[m][1][n][0]);
                        acc[m][1][n][1] = fmaf(p[m][1][n][1], f10, acc[m][1][n][1]);
                        acc[m][1][n][2] = fmaf(p[m][1][n][2], f11, acc[m][1][n][2]);
                        acc[m][1][n][3] = fmaf(p[m][1][n][3], f11, acc[m][1][n][3]);
                    }
                }
            }
        }
        common::cta_mbarrier_arrive(&tile.empty[st]);
    }

    const int base_row = row_begin + first_row + (lane & 3) * 2;
    if constexpr (Gate) {
        static_assert(Features == 64 && RowWarps == 2,
                      "FP8 GateUp TMA assumes 64-row quantization group across 2 row warps");
        float2 vals[kMmaTokens][2][kMmaRows];
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = first_token + m * 16 + p * 8 + (lane >> 2);
                float amax    = 0.0F;
#pragma unroll
                for (int n = 0; n < kMmaRows; ++n) {
                    float g0 = acc[m][0][n][2 * p];
                    float g1 = acc[m][0][n][2 * p + 1];
                    float u0 = acc[m][1][n][2 * p];
                    float u1 = acc[m][1][n][2 * p + 1];
                    if constexpr (Mode == Fp8ScaleMode::RowBf16) {
                        const int r_loc = first_row + (lane & 3) * 2 + n * 8;
                        g0 *= tile.row_scales[r_loc];
                        g1 *= tile.row_scales[r_loc + 1];
                        u0 *= tile.row_scales[Features + r_loc];
                        u1 *= tile.row_scales[Features + r_loc + 1];
                    }
                    const float v0   = act(g0, u0);
                    const float v1   = act(g1, u1);
                    vals[m][p][n]    = make_float2(v0, v1);
                    amax             = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
                if ((lane & 3) == 0 && col < columns) { tile.gate_amax[col][row_warp] = amax; }
            }
        }
        const int bar_id = 1 + tok_warp;
        asm volatile("bar.sync %0, 64;" : : "r"(bar_id) : "memory");
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = first_token + m * 16 + p * 8 + (lane >> 2);
                if (col < columns) {
                    const float amax =
                        fmaxf(tile.gate_amax[col][0], tile.gate_amax[col][1]);
                    const float sc           = common::fp8_fp32_scale(amax);
                    const float inv_sc       = 1.0F / sc;
                    const std::int64_t p_col = static_cast<std::int64_t>(packed + col);
#pragma unroll
                    for (int n = 0; n < kMmaRows; ++n) {
                        const std::uint16_t q2 = common::fp8_quant_code2(
                            vals[m][p][n].x, vals[m][p][n].y, inv_sc);
                        *reinterpret_cast<std::uint16_t*>(
                            mid_codes + p_col * intermediate + base_row + n * 8) = q2;
                    }
                    if (row_warp == 0 && (lane & 3) == 0) {
                        mid_scales[p_col * mid_grps + (row_begin >> 6)] = sc;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col     = first_token + m * 16 + p * 8 + (lane >> 2);
                const bool live   = (col < columns);
                const float coeff = live ? tile.coeffs[col] : 0.0F;
                const int tok     = live ? tile.tokens[col] : 0;
#pragma unroll
                for (int n = 0; n < kMmaRows; ++n) {
                    float x0 = acc[m][0][n][2 * p];
                    float x1 = acc[m][0][n][2 * p + 1];
                    if constexpr (Mode == Fp8ScaleMode::RowBf16) {
                        const int r_loc = first_row + (lane & 3) * 2 + n * 8;
                        x0 *= tile.row_scales[r_loc];
                        x1 *= tile.row_scales[r_loc + 1];
                    }
                    x0 *= coeff;
                    x1 *= coeff;
                    const float p0 = __shfl_xor_sync(0xFFFFFFFFU, x0, 1);
                    const float p1 = __shfl_xor_sync(0xFFFFFFFFU, x1, 1);
                    if (live && ((lane & 1) == 0)) {
                        red_global_add_v4(routed_sum + static_cast<std::int64_t>(tok) * hidden +
                                              base_row + n * 8,
                                          x0, x1, p0, p1);
                    }
                }
            }
        }
    }
}

CUtensorMap make_fp8_tma_map_2d(const void* ptr, std::uint64_t cols, std::uint64_t rows,
                                std::uint32_t box_cols, std::uint32_t box_rows) {
    CUtensorMap map{};
    const std::uint64_t dims[2]    = {cols, rows};
    const std::uint64_t strides[1] = {cols};
    const std::uint32_t box[2]     = {box_cols, box_rows};
    const std::uint32_t step[2]    = {1U, 1U};
    const CUresult st              = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("ninfer fp8 TMA map encode failed: ") +
                                 (name ? name : "CUDA_ERROR"));
    }
    return map;
}

template <class Fn>
void dispatch_fp8_tma_mode(Fp8ScaleMode m, Fn&& fn) {
    switch (m) {
    case Fp8ScaleMode::Block128Bf16: fn.template operator()<Fp8ScaleMode::Block128Bf16>(); return;
    case Fp8ScaleMode::Block128Fp32: fn.template operator()<Fp8ScaleMode::Block128Fp32>(); return;
    case Fp8ScaleMode::Block64Bf16: fn.template operator()<Fp8ScaleMode::Block64Bf16>(); return;
    case Fp8ScaleMode::RowBf16: fn.template operator()<Fp8ScaleMode::RowBf16>(); return;
    default: throw std::invalid_argument("fp8_tma: unsupported scale mode");
    }
}

bool can_bulk_load_mxfp8_scales(const ExpertMatrixDeviceView& mat, std::size_t static_smem,
                                int branches, int features, int rows, int k_dim) noexcept {
    const std::size_t s_stride = static_cast<std::size_t>(k_dim >> 5);
    const std::size_t b_bytes  = static_cast<std::size_t>(features) * s_stride;
    const std::size_t total    = static_cast<std::size_t>(branches) * b_bytes;
    if (static_smem + total > kMaxDynamicSmem) { return false; }
    if ((b_bytes & 15U) != 0U) { return false; }
    if (((static_cast<std::size_t>(rows) * s_stride) & 15U) != 0U) { return false; }
    if ((mat.scale_stride & 15U) != 0U) { return false; }
    if ((reinterpret_cast<std::uintptr_t>(mat.scales) & 15U) != 0U) { return false; }
    return true;
}

} // namespace

bool can_use_fp8_tma_grouped(const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                             std::int32_t tokens, bool use_atomic) noexcept {
    if (!use_atomic) { return false; }
    const Fp8ScaleMode gu_m_chk = fp8_scale_mode_from_qtype(spec.ffn.gate_up_qtype);
    const std::int64_t avg_load =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / std::max<std::int32_t>(1, spec.experts);
    const std::int64_t min_avg = (gu_m_chk == Fp8ScaleMode::Mxfp8) ? 48 : 64;
    if (avg_load < min_avg) { return false; }
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    if (H < 128 || I < 64 || (H % 128) != 0 || (I % 64) != 0) { return false; }
    if (bank.gate_up.codes == nullptr || bank.down.codes == nullptr) { return false; }
    if (bank.gate_up.offsets != nullptr || bank.down.offsets != nullptr) { return false; }
    if (bank.gate_up.physical_count == 0U || bank.down.physical_count == 0U) { return false; }
    if ((bank.gate_up.code_stride % static_cast<std::size_t>(H)) != 0U) { return false; }
    if ((bank.down.code_stride % static_cast<std::size_t>(I)) != 0U) { return false; }
    if ((reinterpret_cast<std::uintptr_t>(bank.gate_up.codes) & 15U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(bank.down.codes) & 15U) != 0U) {
        return false;
    }
    const std::uint64_t gu_rows =
        static_cast<std::uint64_t>(bank.gate_up.physical_count) *
        static_cast<std::uint64_t>(bank.gate_up.code_stride / static_cast<std::size_t>(H));
    const std::uint64_t dn_rows =
        static_cast<std::uint64_t>(bank.down.physical_count) *
        static_cast<std::uint64_t>(bank.down.code_stride / static_cast<std::size_t>(I));
    if (gu_rows > static_cast<std::uint64_t>(INT_MAX) ||
        dn_rows > static_cast<std::uint64_t>(INT_MAX)) {
        return false;
    }
    const Fp8ScaleMode gu_m = fp8_scale_mode_from_qtype(spec.ffn.gate_up_qtype);
    const Fp8ScaleMode dn_m = fp8_scale_mode_from_qtype(spec.ffn.down_qtype);
    if ((gu_m == Fp8ScaleMode::Mxfp8) != (dn_m == Fp8ScaleMode::Mxfp8)) { return false; }
    if (gu_m == Fp8ScaleMode::Mxfp8 && ((I % 128) != 0)) { return false; }
    if (gu_m != Fp8ScaleMode::Mxfp8 && ((I % 128) != 0)) { return false; }
    return true;
}

void launch_fp8_tma_grouped_pair(const std::uint8_t* in_codes, const void* in_scales,
                                 std::int32_t in_group_k, std::int32_t tokens,
                                 const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                                 const Fp8MoeScratch& scratch, cudaStream_t stream) {
    const int max_jobs = std::min(tokens * spec.top_k, spec.experts) + (tokens * spec.top_k) / kTmaCols;
    const std::int32_t H            = spec.ffn.hidden;
    const std::int32_t I            = spec.ffn.intermediate;
    const std::int32_t total_assign = tokens * spec.top_k;
    const Fp8ScaleMode gu_m         = fp8_scale_mode_from_qtype(spec.ffn.gate_up_qtype);
    const Fp8ScaleMode dn_m         = fp8_scale_mode_from_qtype(spec.ffn.down_qtype);

    const std::uint64_t gu_total_rows =
        static_cast<std::uint64_t>(bank.gate_up.physical_count) *
        static_cast<std::uint64_t>(bank.gate_up.code_stride / static_cast<std::size_t>(H));
    const std::uint64_t dn_total_rows =
        static_cast<std::uint64_t>(bank.down.physical_count) *
        static_cast<std::uint64_t>(bank.down.code_stride / static_cast<std::size_t>(I));

    if (gu_m == Fp8ScaleMode::Mxfp8) {
        const bool wide_gu = ((I % 96) == 0);
        const int gu_feat  = wide_gu ? 96 : 64;
        Fp8TmaMaps gu_maps{};
        gu_maps.weights = make_fp8_tma_map_2d(bank.gate_up.codes, H, gu_total_rows, kTmaKStep,
                                              static_cast<std::uint32_t>(gu_feat));
        const int gu_grid = std::max(1, max_jobs * (I / gu_feat));

        auto launch_gu_mx = [&]<int F, int RW>() {
            using SBulk   = Fp8TmaSmem<true, true, F, RW, 4, true>;
            using SStaged = Fp8TmaSmem<true, true, F, RW, 4, false>;
            const bool use_bulk =
                can_bulk_load_mxfp8_scales(bank.gate_up, sizeof(SBulk), 2, F, I, H);
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                using ActT = decltype(act);
                if (use_bulk) {
                    const std::size_t smem_sz =
                        sizeof(SBulk) + static_cast<std::size_t>(2 * F) * (H >> 5);
                    constexpr auto kGu =
                        mxfp8_tma_grouped_kernel<true, F, RW, 4, true, false, ActT>;
                    CUDA_CHECK(cudaFuncSetAttribute(kGu, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem_sz)));
                    CUDA_CHECK(cudaFuncSetAttribute(
                        kGu, cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared));
                    kGu<<<gu_grid, SBulk::kTotalThr, smem_sz, stream>>>(
                        gu_maps, bank.gate_up, in_codes,
                        static_cast<const std::uint8_t*>(in_scales), scratch.grp, act,
                        scratch.mid_codes, static_cast<std::uint8_t*>(scratch.mid_scales), nullptr,
                        H, I);
                } else {
                    constexpr auto kGu =
                        mxfp8_tma_grouped_kernel<true, F, RW, 4, false, false, ActT>;
                    const int smem = common::prepare_shared<sizeof(SStaged), kGu, true>();
                    kGu<<<gu_grid, SStaged::kTotalThr, smem, stream>>>(
                        gu_maps, bank.gate_up, in_codes,
                        static_cast<const std::uint8_t*>(in_scales), scratch.grp, act,
                        scratch.mid_codes, static_cast<std::uint8_t*>(scratch.mid_scales), nullptr,
                        H, I);
                }
            });
        };
        if (wide_gu) { launch_gu_mx.template operator()<96, 3>(); }
        else { launch_gu_mx.template operator()<64, 2>(); }
        CUDA_CHECK(cudaGetLastError());

        const bool wide_dn = ((H % 192) == 0);
        const int dn_feat  = wide_dn ? 192 : 128;
        Fp8TmaMaps dn_maps{};
        dn_maps.weights = make_fp8_tma_map_2d(bank.down.codes, I, dn_total_rows, kTmaKStep,
                                              static_cast<std::uint32_t>(dn_feat));
        dn_maps.mid_codes = make_fp8_tma_map_2d(
            scratch.mid_codes, I, std::max<std::uint64_t>(total_assign, 128U), kTmaKStep, 128U);
        const int dn_grid = std::max(1, max_jobs * (H / dn_feat));

        auto launch_dn_mx = [&]<int F, int RW, bool Swapped>() {
            using SBulk   = Fp8TmaSmem<false, true, F, RW, 4, true>;
            using SStaged = Fp8TmaSmem<false, true, F, RW, 4, false>;
            const bool use_bulk =
                can_bulk_load_mxfp8_scales(bank.down, sizeof(SBulk), 1, F, H, I);
            if (use_bulk) {
                const std::size_t smem_sz =
                    sizeof(SBulk) + static_cast<std::size_t>(F) * (I >> 5);
                constexpr auto kDn =
                    mxfp8_tma_grouped_kernel<false, F, RW, 4, true, Swapped, SwiGluAct>;
                CUDA_CHECK(cudaFuncSetAttribute(kDn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem_sz)));
                CUDA_CHECK(cudaFuncSetAttribute(kDn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared));
                kDn<<<dn_grid, SBulk::kTotalThr, smem_sz, stream>>>(
                    dn_maps, bank.down, scratch.mid_codes,
                    static_cast<const std::uint8_t*>(scratch.mid_scales), scratch.grp, SwiGluAct{},
                    nullptr, nullptr, scratch.routed_sum, H, I);
            } else {
                constexpr auto kDn =
                    mxfp8_tma_grouped_kernel<false, F, RW, 4, false, Swapped, SwiGluAct>;
                const int smem = common::prepare_shared<sizeof(SStaged), kDn, true>();
                kDn<<<dn_grid, SStaged::kTotalThr, smem, stream>>>(
                    dn_maps, bank.down, scratch.mid_codes,
                    static_cast<const std::uint8_t*>(scratch.mid_scales), scratch.grp, SwiGluAct{},
                    nullptr, nullptr, scratch.routed_sum, H, I);
            }
        };
        if (wide_dn) { launch_dn_mx.template operator()<192, 3, true>(); }
        else { launch_dn_mx.template operator()<128, 2, true>(); }
        CUDA_CHECK(cudaGetLastError());
    } else {
        // FP8 non-MX: 16 consumer warps (RowWarps=2, TokWarps=8) for maximal compute occupancy!
        Fp8TmaMaps gu_maps{};
        gu_maps.weights = make_fp8_tma_map_2d(bank.gate_up.codes, H, gu_total_rows, kTmaKStep, 64U);
        const int gu_grid = std::max(1, max_jobs * (I / 64));

        dispatch_fp8_tma_mode(gu_m, [&]<Fp8ScaleMode M>() {
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                using ActT         = decltype(act);
                using S            = Fp8TmaSmem<true, false, 64, 2, 8>;
                constexpr auto kGu = fp8_tma_grouped_kernel<M, true, 64, 2, 8, ActT>;
                const int smem     = common::prepare_shared<sizeof(S), kGu, true>();
                kGu<<<gu_grid, S::kTotalThr, smem, stream>>>(
                    gu_maps, bank.gate_up, in_codes, static_cast<const float*>(in_scales),
                    in_group_k, scratch.grp, act, scratch.mid_codes,
                    static_cast<float*>(scratch.mid_scales), nullptr, H, I);
            });
        });
        CUDA_CHECK(cudaGetLastError());

        Fp8TmaMaps dn_maps{};
        dn_maps.weights = make_fp8_tma_map_2d(bank.down.codes, I, dn_total_rows, kTmaKStep, 128U);
        dn_maps.mid_codes = make_fp8_tma_map_2d(
            scratch.mid_codes, I, std::max<std::uint64_t>(total_assign, 128U), kTmaKStep, 128U);
        const int dn_grid = std::max(1, max_jobs * (H / 128));

        dispatch_fp8_tma_mode(dn_m, [&]<Fp8ScaleMode M>() {
            using S            = Fp8TmaSmem<false, false, 128, 2, 8>;
            constexpr auto kDn = fp8_tma_grouped_kernel<M, false, 128, 2, 8, SwiGluAct>;
            const int smem     = common::prepare_shared<sizeof(S), kDn, true>();
            kDn<<<dn_grid, S::kTotalThr, smem, stream>>>(
                dn_maps, bank.down, scratch.mid_codes, static_cast<const float*>(scratch.mid_scales),
                64, scratch.grp, SwiGluAct{}, nullptr, nullptr, scratch.routed_sum, H, I);
        });
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::moe
