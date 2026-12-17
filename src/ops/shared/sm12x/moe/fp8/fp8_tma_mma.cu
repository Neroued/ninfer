#include "common/target_hardware.h"
#include "shared/sm12x/moe/fp8/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::moe {
namespace {

constexpr int kTmaKStep               = 128;
constexpr int kTmaCols                = 128;
constexpr std::size_t kMaxDynamicSmem = 99U * 1024U;

struct alignas(128) Fp8TmaMaps {
    CUtensorMap weights;
    CUtensorMap mid_codes;
};

// Down loads a full box from each job start. Clear only the in-bounds tail past
// the current packed prefix during GateUp, before any CTA can exit early.
__device__ __forceinline__ void zero_fp8_mid_tail(std::uint8_t* codes, int stride, int live,
                                                  int capacity) {
    if (live == 0 || live == capacity) { return; }
    const int tail = min(capacity - live, kTmaCols - 1);
    const auto vectors = static_cast<std::int64_t>(tail) * (stride / 16);
    auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::int64_t>(live) * stride);
    for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vectors; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ int tma_swizzle_128b(int row, int col_bytes) noexcept {
    return row * kTmaKStep + (col_bytes ^ ((row & 7) << 4));
}

// Parameterized Warp-Specialized TMA Shared Memory Layout:
// Supports variable pipeline Stages (2 for MXFP8 wide/bulk tiles, 3 for non-MX FP8 64/128 tiles),
// optional dynamic bulk weight-scale tail (BulkWScales = true), and transposed MMA (Swapped = true).
// Input activation scales are loaded directly via __ldg in consumers so non-MX Down and bulk-scale
// MXFP8 Down run 100% pure TMA on producer lane 0 with zero cp.async traffic.
template <bool Gate, bool IsMxfp8, int Features, int RowWarps, int TokWarps, int Stages = 2,
          bool BulkWScales = false>
struct alignas(128) Fp8TmaSmem {
    static constexpr int kStages        = Stages;
    static constexpr int kBranches      = Gate ? 2 : 1;
    static constexpr int kConsWarps     = RowWarps * TokWarps;
    static constexpr int kProdThreads   = (Gate || !IsMxfp8) ? 128 : 32; // Non-MX Down uses 4 prod warps for setmaxnreg (224 consumer regs -> 0 spill!)
    static constexpr int kTotalThr      = kProdThreads + kConsWarps * 32;
    static constexpr bool kUseRegRedist = (kProdThreads == 128) && ((kConsWarps % 4) == 0);
    static constexpr bool kPureTma      = !Gate && (!IsMxfp8 || BulkWScales);
    static constexpr bool kStageWScales = IsMxfp8 && !BulkWScales;

    alignas(128) std::uint8_t w[Stages][kBranches][Features * kTmaKStep];
    alignas(128) std::uint8_t x[Stages][kTmaCols * kTmaKStep];
    alignas(16) unsigned w_scales[kStageWScales ? Stages : 1][kStageWScales ? kBranches : 1]
                                 [kStageWScales ? Features : 1];
    alignas(16) float row_scales[IsMxfp8 ? 1 : (kBranches * Features)];
    alignas(16) float gate_amax[(Gate && !IsMxfp8) ? kTmaCols : 1][RowWarps];
    std::uint64_t full[Stages];
    std::uint64_t empty[Stages];
    std::int32_t tokens[kTmaCols];
    float coeffs[Gate ? 1 : kTmaCols];
};

static_assert(sizeof(Fp8TmaSmem<true, false, 64, 2, 4, 3, false>) <= kMaxDynamicSmem,
              "FP8 GateUp 3-stage SMEM exceeds 99 KiB opt-in limit");
static_assert(sizeof(Fp8TmaSmem<false, false, 128, 2, 4, 3, false>) <= kMaxDynamicSmem,
              "FP8 Down 3-stage SMEM exceeds 99 KiB opt-in limit");

struct Fp8TmaTask {
    std::int32_t expert;
    std::int32_t packed;
    std::int32_t columns;
    std::int32_t row_begin;
    std::uint32_t phys;
};

template <bool Gate, int Features>
__device__ __forceinline__ Fp8TmaTask resolve_fp8_tma_task(
    std::int32_t task, std::int32_t total_jobs, std::int32_t r_tiles, std::int32_t down_row_window,
    const GroupedRoutingBuffers& grp, const ExpertMatrixDeviceView& bank) noexcept {
    std::int32_t j        = 0;
    std::int32_t r_tile   = 0;
    std::int32_t win_base = 0;
    std::int32_t win_w    = r_tiles;
    if constexpr (!Gate) {
        if (down_row_window > 0 && down_row_window < r_tiles) {
            const std::int32_t full_wins  = r_tiles / down_row_window;
            const std::int32_t w_size     = total_jobs * down_row_window;
            const std::int32_t full_tasks = full_wins * w_size;
            if (task < full_tasks) {
                const std::int32_t w_idx = task / w_size;
                const std::int32_t rem   = task - w_idx * w_size;
                j                        = rem / down_row_window;
                win_base                 = w_idx * down_row_window;
                win_w                    = down_row_window;
                r_tile                   = win_base + (rem - j * down_row_window);
            } else {
                const std::int32_t rem = task - full_tasks;
                win_base               = full_wins * down_row_window;
                win_w                  = r_tiles - win_base;
                j                      = rem / win_w;
                r_tile                 = win_base + (rem - j * win_w);
            }
        } else {
            j      = task / r_tiles;
            r_tile = task - j * r_tiles;
        }
    } else {
        j      = task / r_tiles;
        r_tile = task - j * r_tiles;
    }

    const std::int32_t expert = grp.job_experts[j];
    std::int32_t packed       = grp.job_starts[j];
    std::int32_t columns      = grp.job_counts[j];

    // Expert-local W-tile-outer reordering within the active row window:
    // consecutive CTAs for the same multi-tile expert share the exact same W row tile in L2,
    // while single-tile experts (count_tiles == 1) remain identity-mapped to keep X L2-hot.
    const std::int32_t count       = grp.counts[expert];
    const std::int32_t count_tiles = (count + kTmaCols - 1) / kTmaCols;
    if (count_tiles > 1 && (Gate || grp.bucket < 0 || win_w == r_tiles)) {
        const std::int32_t exp_start = grp.offsets[expert];
        const std::int32_t rel_tile  = (packed - exp_start) / kTmaCols;
        const std::int32_t local_r   = r_tile - win_base;
        const std::int32_t idx       = rel_tile * win_w + local_r;
        const std::int32_t new_lr    = idx / count_tiles;
        r_tile                       = win_base + new_lr;
        const std::int32_t new_rel   = (idx - new_lr * count_tiles) * kTmaCols;
        packed                       = exp_start + new_rel;
        columns                      = min(kTmaCols, count - new_rel);
    }

    return {expert, packed, columns, r_tile * Features, resolve_physical_slot(bank, expert)};
}

template <Fp8ScaleMode Mode>
__device__ __forceinline__ float load_fp8_block_scale(const std::byte* scales, int row, int k64,
                                                      int k_dim) {
    if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
        const int k_blks = (k_dim + 127) >> 7;
        return __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(
            scales)[static_cast<std::int64_t>(row >> 7) * k_blks + (k64 >> 1)]));
    } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
        const int k_blks = (k_dim + 127) >> 7;
        return __ldg(&reinterpret_cast<const float*>(
            scales)[static_cast<std::int64_t>(row >> 7) * k_blks + (k64 >> 1)]);
    } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
        const int k_blks = (k_dim + 63) >> 6;
        return __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(
            scales)[static_cast<std::int64_t>(row >> 6) * k_blks + k64]));
    } else {
        return 1.0F;
    }
}

int compute_down_row_window(std::int32_t tokens, std::int32_t hidden, int features) noexcept {
    const int r_tiles = hidden / features;
    if (r_tiles <= 1 || tokens <= 0) { return r_tiles; }
    const std::size_t l2_bytes = common::target_chip_profile().l2_bytes;
    const std::size_t slab_bytes =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(features) * sizeof(float);
    if (slab_bytes == 0U) { return r_tiles; }
    const std::size_t target_bytes = l2_bytes / 2U;
    const int win = static_cast<int>(std::max<std::size_t>(1U, target_bytes / slab_bytes));
    return std::min(r_tiles, win);
}

// ============================================================================
// Warp-Specialized TMA MXFP8 Grouped MMA (GateUp & Down)
// Supports BulkWScales (cp.async.bulk of all K weight scales once at kt==0),
// pure-TMA Down when BulkWScales==true, lane-0 empty mbarrier, and Swapped MMA.
// ============================================================================
template <bool Gate, int Features, int RowWarps, int TokWarps, bool BulkWScales, bool Swapped,
          class Act>
__global__ __launch_bounds__(
    Fp8TmaSmem<Gate, true, Features, RowWarps, TokWarps, 2, BulkWScales>::kTotalThr, 1)
void mxfp8_tma_grouped_kernel(const __grid_constant__ Fp8TmaMaps maps, ExpertMatrixDeviceView bank,
                              const std::uint8_t* __restrict__ x_codes,
                              const std::uint8_t* __restrict__ x_scales, GroupedRoutingBuffers grp,
                              Act act, std::uint8_t* __restrict__ mid_codes,
                              std::uint8_t* __restrict__ mid_scales, float* __restrict__ routed_sum,
                              std::int32_t hidden, std::int32_t intermediate,
                              std::int32_t down_row_window, std::int32_t capacity) {
    using S                    = Fp8TmaSmem<Gate, true, Features, RowWarps, TokWarps, 2, BulkWScales>;
    constexpr int kStages      = S::kStages;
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

    const std::int32_t total_jobs = grp.select_jobs();
    const std::int32_t rows       = Gate ? intermediate : hidden;
    const std::int32_t k_dim      = Gate ? hidden : intermediate;
    const std::int32_t r_tiles    = rows / Features;
    const std::int32_t k_tiles    = k_dim / kTmaKStep;
    const std::int32_t s_stride   = k_dim >> 5;
    const std::int32_t mid_grps   = intermediate >> 5;

    if constexpr (Gate) {
        zero_fp8_mid_tail(mid_codes, intermediate, grp.meta[1], capacity);
    }
    const std::int32_t task = static_cast<std::int32_t>(blockIdx.x);
    if (task >= total_jobs * r_tiles) { return; }

    const Fp8TmaTask t           = resolve_fp8_tma_task<Gate, Features>(task, total_jobs, r_tiles,
                                                                        down_row_window, grp, bank);
    const std::int32_t packed    = t.packed;
    const std::int32_t columns   = t.columns;
    const std::int32_t row_begin = t.row_begin;
    const std::uint32_t phys     = t.phys;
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
        for (int s = 0; s < kStages; ++s) {
            common::cta_mbarrier_init(&tile.full[s], S::kPureTma ? 1 : (kProdThreads + 1));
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

        if constexpr (S::kPureTma) {
            if (tid == 0) {
                int st    = 0;
                int phase = 1;
#pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                    common::cta_mbarrier_wait(&tile.empty[st], phase);
                    auto* full   = &tile.full[st];
                    const int tx = kTmaBytes + ((kt == 0) ? bulk_total_bytes : 0);
                    common::cta_mbarrier_arrive_expect_tx(full, tx);
                    common::tma_load_2d(tile.w[st][0], &maps.weights, kt * kTmaKStep,
                                        w_row_base + row_begin, full);
                    common::tma_load_2d(tile.x[st], &maps.mid_codes, kt * kTmaKStep, packed, full);
                    if (kt == 0) {
                        common::bulk_load_global(
                            bulk_w_scales,
                            w_scale_base + static_cast<std::int64_t>(row_begin) * s_stride,
                            bulk_branch_bytes, full);
                    }
                    if (++st == kStages) {
                        st = 0;
                        phase ^= 1;
                    }
                }
            }
        } else {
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

        int st    = 0;
        int phase = 1;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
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
                            common::bulk_load_global(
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
                if (++st == kStages) {
                    st = 0;
                    phase ^= 1;
                }
            }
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
    const int b_scale_off = lane >> 2;
    const int a_scale_off = (lane >> 2) + (((lane & 3) == 1) ? 8 : 0);

    std::int64_t x_scale_base[kMmaTokens];
#pragma unroll
    for (int m = 0; m < kMmaTokens; ++m) {
        const int c = first_token + m * kFragTokens + (Swapped ? b_scale_off : a_scale_off);
        const int r = (c < columns) ? (Gate ? tile.tokens[c] : (packed + c)) : -1;
        x_scale_base[m] = (r >= 0) ? (static_cast<std::int64_t>(r) * s_stride) : -1;
    }

    float acc[kMmaTokens][S::kBranches][kMmaRows][4]{};

    int st    = 0;
    int phase = 0;
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        common::cta_mbarrier_wait(&tile.full[st], phase);

        unsigned sx[kMmaTokens];
#pragma unroll
        for (int m = 0; m < kMmaTokens; ++m) {
            sx[m] = (x_scale_base[m] >= 0)
                        ? __ldg(reinterpret_cast<const unsigned*>(x_scales + x_scale_base[m] +
                                                                  kt * 4))
                        : 0U;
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
        if (++st == kStages) {
            st = 0;
            phase ^= 1;
        }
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
                const int col     = first_token + m * 16 + p * 8 + (lane >> 2);
                const bool live   = (col < columns);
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
// 3-stage pipeline, 8 consumer warps (RowWarps=2, TokWarps=4 -> kMmaTokens=2 -> 2x W reuse,
// zero register spill), direct __ldg x_scales, 100% pure-TMA Down, lane-0 empty mbarrier,
// and expert-local W-tile-outer + L2-slab Down rasterization.
// ============================================================================
template <Fp8ScaleMode Mode, bool Gate, int Features, int RowWarps, int TokWarps, int Stages,
          class Act>
__global__ __launch_bounds__(
    Fp8TmaSmem<Gate, false, Features, RowWarps, TokWarps, Stages, false>::kTotalThr, 1)
void fp8_tma_grouped_kernel(const __grid_constant__ Fp8TmaMaps maps, ExpertMatrixDeviceView bank,
                            const std::uint8_t* __restrict__ x_codes,
                            const float* __restrict__ x_scales, std::int32_t x_group_k,
                            GroupedRoutingBuffers grp, Act act, std::uint8_t* __restrict__ mid_codes,
                            float* __restrict__ mid_scales, float* __restrict__ routed_sum,
                            std::int32_t hidden, std::int32_t intermediate,
                            std::int32_t down_row_window, std::int32_t capacity) {
    using S                    = Fp8TmaSmem<Gate, false, Features, RowWarps, TokWarps, Stages, false>;
    constexpr int kStages      = S::kStages;
    constexpr int kProdThreads = S::kProdThreads;
    constexpr int kTotalThr    = S::kTotalThr;
    constexpr int kWarpCols    = kTmaCols / TokWarps;
    constexpr int kMmaTokens   = kWarpCols / 16;
    constexpr int kWarpRows    = Features / RowWarps;
    constexpr int kMmaRows     = kWarpRows / 8;

    extern __shared__ __align__(128) std::uint8_t smem_raw[];
    auto& tile = *reinterpret_cast<S*>(smem_raw);

    const std::int32_t total_jobs = grp.select_jobs();
    const std::int32_t rows       = Gate ? intermediate : hidden;
    const std::int32_t k_dim      = Gate ? hidden : intermediate;
    const std::int32_t r_tiles    = rows / Features;
    const std::int32_t k_tiles    = k_dim / kTmaKStep;
    const std::int32_t in_grps    = (x_group_k > 0) ? (k_dim / x_group_k) : 1;
    const std::int32_t mid_grps   = intermediate >> 6;

    if constexpr (Gate) {
        zero_fp8_mid_tail(mid_codes, intermediate, grp.meta[1], capacity);
    }
    const std::int32_t task = static_cast<std::int32_t>(blockIdx.x);
    if (task >= total_jobs * r_tiles) { return; }

    const Fp8TmaTask t           = resolve_fp8_tma_task<Gate, Features>(task, total_jobs, r_tiles,
                                                                        down_row_window, grp, bank);
    const std::int32_t packed    = t.packed;
    const std::int32_t columns   = t.columns;
    const std::int32_t row_begin = t.row_begin;
    const std::uint32_t phys     = t.phys;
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
        for (int s = 0; s < kStages; ++s) {
            common::cta_mbarrier_init(&tile.full[s], S::kPureTma ? 1 : (kProdThreads + 1));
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
            asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" : : : "memory");
        }
        const int tid = threadIdx.x;
        const int w_row_base =
            static_cast<int>(static_cast<std::uint64_t>(phys) * (bank.code_stride / k_dim));
        constexpr int kTmaBytes =
            (S::kBranches * Features + (Gate ? 0 : kTmaCols)) * kTmaKStep;

        if constexpr (S::kPureTma) {
            if (tid == 0) {
                int st    = 0;
                int phase = 1;
#pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                    common::cta_mbarrier_wait(&tile.empty[st], phase);
                    auto* full = &tile.full[st];
                    common::cta_mbarrier_arrive_expect_tx(full, kTmaBytes);
                    common::tma_load_2d(tile.w[st][0], &maps.weights, kt * kTmaKStep,
                                        w_row_base + row_begin, full);
                    common::tma_load_2d(tile.x[st], &maps.mid_codes, kt * kTmaKStep, packed, full);
                    if (++st == kStages) {
                        st = 0;
                        phase ^= 1;
                    }
                }
            }
        } else {
            const std::uint8_t* x_src_ptr[8];
#pragma unroll
            for (int it = 0; it < 8; ++it) {
            const int item = tid + it * kProdThreads;
            const int col  = item >> 3;
            const int tok  = (col < columns) ? tile.tokens[col] : tile.tokens[0];
            x_src_ptr[it]  = x_codes + static_cast<std::int64_t>(tok) * k_dim;
        }

        int st    = 0;
        int phase = 1;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            common::cta_mbarrier_wait(&tile.empty[st], phase);
            auto* full = &tile.full[st];
            if (tid == 0) {
                common::cta_mbarrier_arrive_expect_tx(full, kTmaBytes);
#pragma unroll
                for (int b = 0; b < S::kBranches; ++b) {
                    common::tma_load_2d(tile.w[st][b], &maps.weights, kt * kTmaKStep,
                                        w_row_base + row_begin + b * rows, full);
                }
            }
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
            common::cp_commit();
            common::cp_wait<0>();
                common::cta_mbarrier_arrive(full);
                if (++st == kStages) {
                    st = 0;
                    phase ^= 1;
                }
            }
        }
        return;
    }

    if constexpr (S::kUseRegRedist) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 224;" : : : "memory");
    }
    const int c_warp      = (threadIdx.x - kProdThreads) >> 5;
    const int lane        = threadIdx.x & 31;
    const int tok_warp    = c_warp / RowWarps;
    const int row_warp    = c_warp - tok_warp * RowWarps;
    const int first_token = tok_warp * kWarpCols;
    if (first_token >= columns) { return; }

    constexpr bool kSwapped    = !Gate;
    constexpr int kFragTokens  = kSwapped ? 8 : 16;
    constexpr int kFragRows    = kSwapped ? 16 : 8;
    constexpr int kEffMmaToks  = kWarpCols / kFragTokens;
    constexpr int kEffMmaRows  = kWarpRows / kFragRows;
    constexpr int kXWords      = kSwapped ? 2 : 4;
    constexpr int kWWords      = kSwapped ? 4 : 2;

    const int first_row = row_warp * kWarpRows;
    const int a_row     = (lane & 7) + (lane & 8);
    const int a_col_off = (lane >> 4) << 4;
    const int b_row_off = lane & 7;
    const int b_col_off = (lane & 8) << 1;

    std::int64_t x_scale_base0[kEffMmaToks];
    std::int64_t x_scale_base1[kEffMmaToks];
#pragma unroll
    for (int m = 0; m < kEffMmaToks; ++m) {
        if constexpr (kSwapped) {
            const int c0     = first_token + m * 8 + (lane & 3) * 2;
            const int c1     = c0 + 1;
            const int r0     = (c0 < columns) ? (packed + c0) : -1;
            const int r1     = (c1 < columns) ? (packed + c1) : -1;
            x_scale_base0[m] = (r0 >= 0) ? (static_cast<std::int64_t>(r0) * in_grps) : -1;
            x_scale_base1[m] = (r1 >= 0) ? (static_cast<std::int64_t>(r1) * in_grps) : -1;
        } else {
            const int c0     = first_token + m * 16 + (lane >> 2);
            const int c1     = c0 + 8;
            const int r0     = (c0 < columns) ? tile.tokens[c0] : -1;
            const int r1     = (c1 < columns) ? tile.tokens[c1] : -1;
            x_scale_base0[m] = (r0 >= 0) ? (static_cast<std::int64_t>(r0) * in_grps) : -1;
            x_scale_base1[m] = (r1 >= 0) ? (static_cast<std::int64_t>(r1) * in_grps) : -1;
        }
    }

    float acc[kEffMmaToks][S::kBranches][kEffMmaRows][4]{};

    int st    = 0;
    int phase = 0;
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        common::cta_mbarrier_wait(&tile.full[st], phase);

        auto load_x = [&](int step, int slot, unsigned (&xf)[2][kEffMmaToks][kXWords]) {
#pragma unroll
            for (int m = 0; m < kEffMmaToks; ++m) {
                if constexpr (kSwapped) {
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
            if constexpr (kSwapped) {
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

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64   = kt * 2 + sub;
            const float sw0 = load_fp8_block_scale<Mode>(w_scale_base, row_begin + first_row, k64, k_dim);
            const float sw1 =
                Gate ? load_fp8_block_scale<Mode>(w_scale_base, rows + row_begin + first_row, k64, k_dim)
                     : 1.0F;

            float p[kEffMmaToks][S::kBranches][kEffMmaRows][4]{};
            unsigned xf[2][kEffMmaToks][kXWords];
            load_x(sub * 2, 0, xf);
#pragma unroll
            for (int ss = 0; ss < 2; ++ss) {
                const int step   = sub * 2 + ss;
                const int x_slot = ss & 1;
                if (ss == 0) { load_x(step + 1, 1, xf); }
#pragma unroll
                for (int b = 0; b < S::kBranches; ++b) {
                    unsigned wf[2][kWWords];
                    load_w(step, b, 0, wf[0]);
#pragma unroll
                    for (int n = 0; n < kEffMmaRows; ++n) {
                        const int w_slot = n & 1;
                        if (n + 1 < kEffMmaRows) { load_w(step, b, n + 1, wf[w_slot ^ 1]); }
#pragma unroll
                        for (int m = 0; m < kEffMmaToks; ++m) {
                            if constexpr (kSwapped) {
                                common::mma_fp8_e4m3(
                                    p[m][b][n][0], p[m][b][n][1], p[m][b][n][2], p[m][b][n][3],
                                    wf[w_slot][0], wf[w_slot][1], wf[w_slot][2], wf[w_slot][3],
                                    xf[x_slot][m][0], xf[x_slot][m][1]);
                            } else {
                                common::mma_fp8_e4m3(
                                    p[m][b][n][0], p[m][b][n][1], p[m][b][n][2], p[m][b][n][3],
                                    xf[x_slot][m][0], xf[x_slot][m][1], xf[x_slot][m][2],
                                    xf[x_slot][m][3], wf[w_slot][0], wf[w_slot][1]);
                            }
                        }
                    }
                }
            }

            const int xs_col = (x_group_k == 64) ? k64 : ((x_group_k == 128) ? kt : 0);
#pragma unroll
            for (int m = 0; m < kEffMmaToks; ++m) {
                const float sx0 =
                    (x_scale_base0[m] >= 0) ? __ldg(x_scales + x_scale_base0[m] + xs_col) : 0.0F;
                const float sx1 =
                    (x_scale_base1[m] >= 0) ? __ldg(x_scales + x_scale_base1[m] + xs_col) : 0.0F;
                const float f00 = sw0 * sx0;
                const float f01 = sw0 * sx1;
                const float f10 = sw1 * sx0;
                const float f11 = sw1 * sx1;
#pragma unroll
                for (int n = 0; n < kEffMmaRows; ++n) {
                    if constexpr (kSwapped) {
                        acc[m][0][n][0] = fmaf(p[m][0][n][0], f00, acc[m][0][n][0]);
                        acc[m][0][n][1] = fmaf(p[m][0][n][1], f01, acc[m][0][n][1]);
                        acc[m][0][n][2] = fmaf(p[m][0][n][2], f00, acc[m][0][n][2]);
                        acc[m][0][n][3] = fmaf(p[m][0][n][3], f01, acc[m][0][n][3]);
                    } else {
                        acc[m][0][n][0] = fmaf(p[m][0][n][0], f00, acc[m][0][n][0]);
                        acc[m][0][n][1] = fmaf(p[m][0][n][1], f00, acc[m][0][n][1]);
                        acc[m][0][n][2] = fmaf(p[m][0][n][2], f01, acc[m][0][n][2]);
                        acc[m][0][n][3] = fmaf(p[m][0][n][3], f01, acc[m][0][n][3]);
                        acc[m][1][n][0] = fmaf(p[m][1][n][0], f10, acc[m][1][n][0]);
                        acc[m][1][n][1] = fmaf(p[m][1][n][1], f10, acc[m][1][n][1]);
                        acc[m][1][n][2] = fmaf(p[m][1][n][2], f11, acc[m][1][n][2]);
                        acc[m][1][n][3] = fmaf(p[m][1][n][3], f11, acc[m][1][n][3]);
                    }
                }
            }
        }
        common::cta_mbarrier_arrive(&tile.empty[st]);
        if (++st == kStages) {
            st = 0;
            phase ^= 1;
        }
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
        // Swapped Down: W=A(M16), X=B(N8).
        // 4-shuffle transpose across g=(lane>>2)&3 packs 4 contiguous rows into float4 for coalesced red.v4!
        const int g        = (lane >> 2) & 3;
        const int half     = lane >> 4;
        const int col_pair = lane & 3;
        const int row_off  = half * 4 + (g & 2) * 4;
#pragma unroll
        for (int m = 0; m < kEffMmaToks; ++m) {
            const int c0    = first_token + m * 8 + col_pair * 2;
            const int c1    = c0 + 1;
            const float w0  = (c0 < columns) ? tile.coeffs[c0] : 0.0F;
            const float w1  = (c1 < columns) ? tile.coeffs[c1] : 0.0F;
            const int out_c = c0 + (g & 1);
            const bool live = (out_c < columns);
            const int tok   = live ? tile.tokens[out_c] : 0;
#pragma unroll
            for (int n = 0; n < kEffMmaRows; ++n) {
                float d0 = acc[m][0][n][0];
                float d1 = acc[m][0][n][1];
                float d2 = acc[m][0][n][2];
                float d3 = acc[m][0][n][3];
                if constexpr (Mode == Fp8ScaleMode::RowBf16) {
                    const int r_loc0 = first_row + n * 16 + (lane >> 2);
                    const float rs0  = tile.row_scales[r_loc0];
                    const float rs1  = tile.row_scales[r_loc0 + 8];
                    d0 *= rs0;
                    d1 *= rs0;
                    d2 *= rs1;
                    d3 *= rs1;
                }
                d0 *= w0;
                d1 *= w1;
                d2 *= w0;
                d3 *= w1;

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
                             std::int32_t tokens, bool use_atomic, bool dynamic) noexcept {
    if (!use_atomic) { return false; }
    const std::int64_t avg_load =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / std::max<std::int32_t>(1, spec.experts);
    constexpr std::int64_t kMinAvg = 32;
    if (dynamic ? tokens <= 64 : avg_load < kMinAvg) { return false; }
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
    if ((I % 128) != 0) { return false; }
    return true;
}

void launch_fp8_tma_grouped_pair(const std::uint8_t* in_codes, const void* in_scales,
                                 std::int32_t in_group_k, std::int32_t tokens,
                                 const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                                 const Fp8MoeScratch& scratch, int dev, cudaStream_t stream) {
    const int max_jobs = scratch.grp.bucket >= 0 ? tokens * spec.top_k / 64
                              : std::min(tokens * spec.top_k, spec.experts) + (tokens * spec.top_k) / kTmaCols;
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
            using SBulk   = Fp8TmaSmem<true, true, F, RW, 4, 2, true>;
            using SStaged = Fp8TmaSmem<true, true, F, RW, 4, 2, false>;
            const bool use_bulk =
                can_bulk_load_mxfp8_scales(bank.gate_up, sizeof(SBulk), 2, F, I, H);
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                using ActT = decltype(act);
                if (use_bulk) {
                    const std::size_t smem_sz =
                        sizeof(SBulk) + static_cast<std::size_t>(2 * F) * (H >> 5);
                    constexpr auto kGu =
                        mxfp8_tma_grouped_kernel<true, F, RW, 4, true, false, ActT>;
                    common::prepare_shared<kMaxDynamicSmem, kGu, true, true>(dev);
                    kGu<<<gu_grid, SBulk::kTotalThr, smem_sz, stream>>>(
                        gu_maps, bank.gate_up, in_codes,
                        static_cast<const std::uint8_t*>(in_scales), scratch.grp, act,
                        scratch.mid_codes, static_cast<std::uint8_t*>(scratch.mid_scales), nullptr,
                        H, I, 0, total_assign);
                } else {
                    constexpr auto kGu =
                        mxfp8_tma_grouped_kernel<true, F, RW, 4, false, false, ActT>;
                    const int smem = common::prepare_shared<sizeof(SStaged), kGu, true>(dev);
                    kGu<<<gu_grid, SStaged::kTotalThr, smem, stream>>>(
                        gu_maps, bank.gate_up, in_codes,
                        static_cast<const std::uint8_t*>(in_scales), scratch.grp, act,
                        scratch.mid_codes, static_cast<std::uint8_t*>(scratch.mid_scales), nullptr,
                        H, I, 0, total_assign);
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
            scratch.mid_codes, I, static_cast<std::uint64_t>(total_assign), kTmaKStep, 128U);
        const int dn_grid = std::max(1, max_jobs * (H / dn_feat));
        const int dn_win  = compute_down_row_window(tokens, H, dn_feat);

        auto launch_dn_mx = [&]<int F, int RW, bool Swapped>() {
            using SBulk   = Fp8TmaSmem<false, true, F, RW, 4, 2, true>;
            using SStaged = Fp8TmaSmem<false, true, F, RW, 4, 2, false>;
            const bool use_bulk =
                can_bulk_load_mxfp8_scales(bank.down, sizeof(SBulk), 1, F, H, I);
            if (use_bulk) {
                const std::size_t smem_sz =
                    sizeof(SBulk) + static_cast<std::size_t>(F) * (I >> 5);
                constexpr auto kDn =
                    mxfp8_tma_grouped_kernel<false, F, RW, 4, true, Swapped, SwiGluAct>;
                common::prepare_shared<kMaxDynamicSmem, kDn, true, true>(dev);
                kDn<<<dn_grid, SBulk::kTotalThr, smem_sz, stream>>>(
                    dn_maps, bank.down, scratch.mid_codes,
                    static_cast<const std::uint8_t*>(scratch.mid_scales), scratch.grp, SwiGluAct{},
                    nullptr, nullptr, scratch.routed_sum, H, I, dn_win, total_assign);
            } else {
                constexpr auto kDn =
                    mxfp8_tma_grouped_kernel<false, F, RW, 4, false, Swapped, SwiGluAct>;
                const int smem = common::prepare_shared<sizeof(SStaged), kDn, true>(dev);
                kDn<<<dn_grid, SStaged::kTotalThr, smem, stream>>>(
                    dn_maps, bank.down, scratch.mid_codes,
                    static_cast<const std::uint8_t*>(scratch.mid_scales), scratch.grp, SwiGluAct{},
                    nullptr, nullptr, scratch.routed_sum, H, I, dn_win, total_assign);
            }
        };
        if (wide_dn) { launch_dn_mx.template operator()<192, 3, true>(); }
        else { launch_dn_mx.template operator()<128, 2, true>(); }
        CUDA_CHECK(cudaGetLastError());
    } else {
        // Non-MX FP8: 3-stage pipeline + 8 consumer warps (RowWarps=2, TokWarps=4 -> kMmaTokens=2)
        // with direct __ldg x_scales and 100% pure-TMA Down!
        Fp8TmaMaps gu_maps{};
        gu_maps.weights = make_fp8_tma_map_2d(bank.gate_up.codes, H, gu_total_rows, kTmaKStep, 64U);
        const int gu_grid = std::max(1, max_jobs * (I / 64));

        dispatch_fp8_tma_mode(gu_m, [&]<Fp8ScaleMode M>() {
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                using ActT         = decltype(act);
                using S            = Fp8TmaSmem<true, false, 64, 2, 4, 3, false>;
                constexpr auto kGu = fp8_tma_grouped_kernel<M, true, 64, 2, 4, 3, ActT>;
                const int smem     = common::prepare_shared<sizeof(S), kGu, true>(dev);
                kGu<<<gu_grid, S::kTotalThr, smem, stream>>>(
                    gu_maps, bank.gate_up, in_codes, static_cast<const float*>(in_scales),
                    in_group_k, scratch.grp, act, scratch.mid_codes,
                    static_cast<float*>(scratch.mid_scales), nullptr, H, I, 0, total_assign);
            });
        });
        CUDA_CHECK(cudaGetLastError());

        Fp8TmaMaps dn_maps{};
        dn_maps.weights = make_fp8_tma_map_2d(bank.down.codes, I, dn_total_rows, kTmaKStep, 128U);
        dn_maps.mid_codes = make_fp8_tma_map_2d(
            scratch.mid_codes, I, static_cast<std::uint64_t>(total_assign), kTmaKStep, 128U);
        const int dn_grid = std::max(1, max_jobs * (H / 128));
        int dn_win = compute_down_row_window(tokens, H, 128);
        // A wide down projection benefits from weight-local ordering if
        // all output rows fit in half of L2. Otherwise reduce the active
        // output working set and interleave the experts by column.
        if (scratch.grp.bucket >= 0 && tokens > kTmaCols &&
            (I < H / 2 || dn_win < H / 128)) {
            launch_expert_tiles(scratch.grp, spec.experts, kQuantTiles, stream, true);
            dn_win = std::min(4, H / 128);
        }

        dispatch_fp8_tma_mode(dn_m, [&]<Fp8ScaleMode M>() {
            using S            = Fp8TmaSmem<false, false, 128, 2, 4, 3, false>;
            constexpr auto kDn = fp8_tma_grouped_kernel<M, false, 128, 2, 4, 3, SwiGluAct>;
            const int smem     = common::prepare_shared<sizeof(S), kDn, true>(dev);
            kDn<<<dn_grid, S::kTotalThr, smem, stream>>>(
                dn_maps, bank.down, scratch.mid_codes, static_cast<const float*>(scratch.mid_scales),
                64, scratch.grp, SwiGluAct{}, nullptr, nullptr, scratch.routed_sum, H, I, dn_win,
                total_assign);
        });
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace {

template <int MaxChunks>
__global__ __launch_bounds__(256, 4) void fp8_row_shared_quantize_regcache_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t hidden, std::int32_t tokens,
    DeviceValidity validity, std::uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= tokens) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst      = out_codes + static_cast<std::int64_t>(t) * hidden;
    if (!validity.is_valid(t, tokens)) {
        for (int i = tid * 16; i < hidden; i += 256 * 16) {
            common::store_vec(dst + i, make_uint4(0U, 0U, 0U, 0U));
        }
        if (tid == 0) { out_scales[t] = 0.0F; }
        return;
    }

    const auto* src = x + static_cast<std::int64_t>(t) * hidden;
    uint4 cached[MaxChunks];
    float amax = 0.0F;
#pragma unroll
    for (int c = 0; c < MaxChunks; ++c) {
        const int i = (tid + c * 256) * 8;
        if (i < hidden) {
            cached[c]    = common::load_vec<uint4>(src + i);
            const auto p = common::load_vec<common::Bf16x8Pack>(&cached[c]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 v = __bfloat1622float2(p.pair[k]);
                amax           = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
        }
    }
    __shared__ float smax[8];
    __shared__ float sc_s;
    amax = common::warp_max(amax);
    if (lane == 0) { smax[warp] = amax; }
    __syncthreads();
    if (warp == 0) {
        const float top = common::warp_max(lane < 8 ? smax[lane] : 0.0F);
        if (lane == 0) { out_scales[t] = sc_s = top / 448.0F; }
    }
    __syncthreads();

    const float inv = sc_s > 0.0F ? (1.0F / sc_s) : 0.0F;
#pragma unroll
    for (int c = 0; c < MaxChunks; ++c) {
        const int i = (tid + c * 256) * 8;
        if (i < hidden) {
            const auto p = common::load_vec<common::Bf16x8Pack>(&cached[c]);
            alignas(8) std::uint16_t packed[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 v = __bfloat1622float2(p.pair[k]);
                packed[k]      = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv),
                                                          __NV_SATFINITE, __NV_E4M3);
            }
            common::store_vec(dst + i, common::load_vec<uint2>(packed));
        }
    }
}

__global__ __launch_bounds__(256) void fp8_row_shared_quantize_input_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t hidden, std::int32_t tokens,
    DeviceValidity validity, std::uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= tokens) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst      = out_codes + static_cast<std::int64_t>(t) * hidden;
    if (!validity.is_valid(t, tokens)) {
        for (int i = tid * 16; i < hidden; i += 256 * 16) {
            common::store_vec(dst + i, make_uint4(0U, 0U, 0U, 0U));
        }
        if (tid == 0) { out_scales[t] = 0.0F; }
        return;
    }

    const auto* src = x + static_cast<std::int64_t>(t) * hidden;
    float amax      = 0.0F;
    for (int i = tid * 8; i < hidden; i += 256 * 8) {
        const uint4 raw = common::load_vec<uint4>(src + i);
        const auto p    = common::load_vec<common::Bf16x8Pack>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 v = __bfloat1622float2(p.pair[k]);
            amax           = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    }
    __shared__ float smax[8];
    __shared__ float sc_s;
    amax = common::warp_max(amax);
    if (lane == 0) { smax[warp] = amax; }
    __syncthreads();
    if (warp == 0) {
        const float top = common::warp_max(lane < 8 ? smax[lane] : 0.0F);
        if (lane == 0) { out_scales[t] = sc_s = top / 448.0F; }
    }
    __syncthreads();

    const float inv = sc_s > 0.0F ? (1.0F / sc_s) : 0.0F;
    for (int i = tid * 8; i < hidden; i += 256 * 8) {
        const uint4 raw = common::load_vec<uint4>(src + i);
        const auto p    = common::load_vec<common::Bf16x8Pack>(&raw);
        alignas(8) std::uint16_t packed[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 v = __bfloat1622float2(p.pair[k]);
            packed[k]      = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv),
                                                      __NV_SATFINITE, __NV_E4M3);
        }
        common::store_vec(dst + i, common::load_vec<uint2>(packed));
    }
}

struct alignas(128) Fp8RowSharedMaps {
    CUtensorMap x_map;
    CUtensorMap w_map;
};

template <int BT, int BR, int WarpsT, int WarpsR, int Stages, int MinBlocks, class Act>
__global__ __launch_bounds__((WarpsT * WarpsR + 1) * 32, MinBlocks) void
fp8_row_shared_tma_gate_up_kernel(const __grid_constant__ Fp8RowSharedMaps maps,
                                  const float* __restrict__ x_scales,
                                  const __nv_bfloat16* __restrict__ w_scales, Act act,
                                  std::uint8_t* __restrict__ mid_codes,
                                  float* __restrict__ mid_scales, int hidden, int intermediate,
                                  int tokens) {
    constexpr int kBK            = 128;
    constexpr int kConsumerWarps = WarpsT * WarpsR;
    constexpr int kTotalWarps    = kConsumerWarps + 1;
    constexpr int kWarpT         = BT / WarpsT;
    constexpr int kWarpR         = BR / WarpsR;
    constexpr int kMmaT          = kWarpT / 16;
    constexpr int kMmaR          = kWarpR / 8;
    constexpr int kOpBytes       = Stages * (BT + 2 * BR) * kBK;
    constexpr int kOpAligned     = (kOpBytes + 127) / 128 * 128;
    static_assert(BR == 64 && kWarpT % 16 == 0 && kWarpR % 8 == 0);
    static_assert(BT * BR * static_cast<int>(sizeof(float)) <= kOpAligned);

    const int tid     = static_cast<int>(threadIdx.x);
    const int row0    = static_cast<int>(blockIdx.x) * BR;
    const int tok0    = static_cast<int>(blockIdx.y) * BT;
    const int k_steps = hidden / kBK;

    extern __shared__ __align__(128) unsigned char smem[];
    auto* x_buf  = smem;
    auto* wg_buf = x_buf + Stages * BT * kBK;
    auto* wu_buf = wg_buf + Stages * BR * kBK;
    auto* full   = reinterpret_cast<std::uint64_t*>(smem + kOpAligned);
    auto* empty  = full + Stages;

    if (tid == 0) {
#pragma unroll
        for (int st = 0; st < Stages; ++st) {
            common::cta_mbarrier_init(full + st, 1);
            common::cta_mbarrier_init(empty + st, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    float g_acc[kMmaT][kMmaR][4]{};
    float u_acc[kMmaT][kMmaR][4]{};
    if (tid < 32) {
        if (tid == 0) {
            for (int kt = 0; kt < k_steps; ++kt) {
                const int st = kt % Stages;
                if (kt >= Stages) {
                    common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / Stages) & 1U));
                }
                common::cta_mbarrier_arrive_expect_tx(full + st, (BT + 2 * BR) * kBK);
                common::tma_load_2d(x_buf + st * BT * kBK, &maps.x_map, kt * kBK, tok0, full + st);
                common::tma_load_2d(wg_buf + st * BR * kBK, &maps.w_map, kt * kBK, row0, full + st);
                common::tma_load_2d(wu_buf + st * BR * kBK, &maps.w_map, kt * kBK,
                                    intermediate + row0, full + st);
            }
        }
    } else {
        const int c_warp = (tid - 32) >> 5;
        const int lane   = tid & 31;
        const int wt     = c_warp / WarpsR;
        const int wr     = c_warp % WarpsR;
        for (int kt = 0; kt < k_steps; ++kt) {
            const int st   = kt % Stages;
            const auto* xs = x_buf + st * BT * kBK;
            const auto* wg = wg_buf + st * BR * kBK;
            const auto* wu = wu_buf + st * BR * kBK;
            common::cta_mbarrier_wait(full + st, (kt / Stages) & 1U);
#pragma unroll
            for (int step = 0; step < kBK / 32; ++step) {
                unsigned a_frag[kMmaT][4];
#pragma unroll
                for (int mt = 0; mt < kMmaT; ++mt) {
                    const int r = wt * kWarpT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int k = step * 32 + (lane >> 4) * 16;
                    common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                                        common::smem_addr(xs + tma_swizzle_128b(r, k)));
                }
#pragma unroll
                for (int mr = 0; mr < kMmaR; ++mr) {
                    const int r = wr * kWarpR + mr * 8 + (lane & 7);
                    const int k = step * 32 + ((lane >> 3) & 1) * 16;
                    unsigned bg0, bg1, bu0, bu1;
                    common::ldmatrix_x2(bg0, bg1, common::smem_addr(wg + tma_swizzle_128b(r, k)));
                    common::ldmatrix_x2(bu0, bu1, common::smem_addr(wu + tma_swizzle_128b(r, k)));
#pragma unroll
                    for (int mt = 0; mt < kMmaT; ++mt) {
                        auto& g = g_acc[mt][mr];
                        auto& u = u_acc[mt][mr];
                        common::mma_fp8_e4m3(g[0], g[1], g[2], g[3], a_frag[mt][0], a_frag[mt][1],
                                             a_frag[mt][2], a_frag[mt][3], bg0, bg1);
                        common::mma_fp8_e4m3(u[0], u[1], u[2], u[3], a_frag[mt][0], a_frag[mt][1],
                                             a_frag[mt][2], a_frag[mt][3], bu0, bu1);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
        }
    }

    __syncthreads();
    auto* mid_s = reinterpret_cast<float*>(smem);

    if (tid >= 32) {
        const int c_warp = (tid - 32) >> 5;
        const int lane   = tid & 31;
        const int wt     = c_warp / WarpsR;
        const int wr     = c_warp % WarpsR;
        float2 gsc[kMmaR], usc[kMmaR];
#pragma unroll
        for (int mr = 0; mr < kMmaR; ++mr) {
            const int lr = wr * kWarpR + mr * 8 + 2 * (lane & 3);
            gsc[mr] = __bfloat1622float2(common::load_vec<__nv_bfloat162>(w_scales + row0 + lr));
            usc[mr] = __bfloat1622float2(
                common::load_vec<__nv_bfloat162>(w_scales + intermediate + row0 + lr));
        }
#pragma unroll
        for (int mt = 0; mt < kMmaT; ++mt) {
            const int lt0    = wt * kWarpT + mt * 16 + (lane >> 2);
            const int lt1    = lt0 + 8;
            const int t0     = tok0 + lt0;
            const int t1     = tok0 + lt1;
            const float xsc0 = (t0 < tokens) ? x_scales[t0] : 0.0F;
            const float xsc1 = (t1 < tokens) ? x_scales[t1] : 0.0F;
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int lr  = wr * kWarpR + mr * 8 + 2 * (lane & 3);
                const auto& g = g_acc[mt][mr];
                const auto& u = u_acc[mt][mr];
                const float v0 = act(g[0] * xsc0 * gsc[mr].x, u[0] * xsc0 * usc[mr].x);
                const float v1 = act(g[1] * xsc0 * gsc[mr].y, u[1] * xsc0 * usc[mr].y);
                const float v2 = act(g[2] * xsc1 * gsc[mr].x, u[2] * xsc1 * usc[mr].x);
                const float v3 = act(g[3] * xsc1 * gsc[mr].y, u[3] * xsc1 * usc[mr].y);
                common::store_vec(mid_s + lt0 * BR + lr, make_float2(v0, v1));
                common::store_vec(mid_s + lt1 * BR + lr, make_float2(v2, v3));
            }
        }
    }
    __syncthreads();

    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int grp_idx   = row0 >> 6;
    const int num_grps  = intermediate >> 6;
    for (int lt = warp; lt < BT; lt += kTotalWarps) {
        const int t = tok0 + lt;
        if (t >= tokens) { continue; }
        const float2 u  = common::load_vec<float2>(mid_s + lt * BR + lane * 2);
        const float top = common::warp_max(fmaxf(fabsf(u.x), fabsf(u.y)));
        const float sc  = top / 448.0F;
        if (lane == 0) { mid_scales[static_cast<std::int64_t>(t) * num_grps + grp_idx] = sc; }
        const float inv = sc > 0.0F ? (1.0F / sc) : 0.0F;
        const std::uint16_t q2 =
            __nv_cvt_float2_to_fp8x2(make_float2(u.x * inv, u.y * inv), __NV_SATFINITE, __NV_E4M3);
        common::store_vec(mid_codes + static_cast<std::int64_t>(t) * intermediate + row0 + lane * 2,
                          q2);
    }
}

template <int BT, int BR, int WarpsT, int WarpsR, int Stages, int MinBlocks, bool FusedEpilogue = false>
__global__ __launch_bounds__((WarpsT * WarpsR + 1) * 32, MinBlocks) void
fp8_row_shared_tma_down_kernel(const __grid_constant__ Fp8RowSharedMaps maps,
                               const float* __restrict__ mid_scales,
                               const __nv_bfloat16* __restrict__ down_scales,
                               DeviceValidity validity, __nv_bfloat16* __restrict__ out_bf16,
                               int hidden, int intermediate, int tokens,
                               Fp8RowSharedEpilogue ep) {
    constexpr int kBK            = 128;
    constexpr int kConsumerWarps = WarpsT * WarpsR;
    constexpr int kTotalWarps    = kConsumerWarps + 1;
    constexpr int kWarpT         = BT / WarpsT;
    constexpr int kWarpR         = BR / WarpsR;
    constexpr int kMmaT          = kWarpT / 16;
    constexpr int kMmaR          = kWarpR / 8;
    constexpr int kOpBytes       = Stages * (BT + BR) * kBK;
    constexpr int kOpAligned     = (kOpBytes + 127) / 128 * 128;
    constexpr int kOutStride     = BR + 4;
    static_assert(BR == 64 || BR == 128);
    static_assert(BT * kOutStride * static_cast<int>(sizeof(float)) <= kOpAligned);

    const int tid      = static_cast<int>(threadIdx.x);
    const int row0     = static_cast<int>(blockIdx.x) * BR;
    const int tok0     = static_cast<int>(blockIdx.y) * BT;
    const int k_steps  = intermediate / kBK;
    const int num_grps = intermediate >> 6;

    extern __shared__ __align__(128) unsigned char smem[];
    auto* x_buf = smem;
    auto* w_buf = x_buf + Stages * BT * kBK;
    auto* full  = reinterpret_cast<std::uint64_t*>(smem + kOpAligned);
    auto* empty = full + Stages;

    if (tid == 0) {
#pragma unroll
        for (int st = 0; st < Stages; ++st) {
            common::cta_mbarrier_init(full + st, 1);
            common::cta_mbarrier_init(empty + st, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    float acc[kMmaT][kMmaR][4]{};
    if (tid < 32) {
        if (tid == 0) {
            for (int kt = 0; kt < k_steps; ++kt) {
                const int st = kt % Stages;
                if (kt >= Stages) {
                    common::cta_mbarrier_wait(empty + st, 1U ^ ((kt / Stages) & 1U));
                }
                common::cta_mbarrier_arrive_expect_tx(full + st, (BT + BR) * kBK);
                common::tma_load_2d(x_buf + st * BT * kBK, &maps.x_map, kt * kBK, tok0, full + st);
                common::tma_load_2d(w_buf + st * BR * kBK, &maps.w_map, kt * kBK, row0, full + st);
            }
        }
    } else {
        const int c_warp = (tid - 32) >> 5;
        const int lane   = tid & 31;
        const int wt     = c_warp / WarpsR;
        const int wr     = c_warp % WarpsR;

        for (int kt = 0; kt < k_steps; ++kt) {
            const int st   = kt % Stages;
            const auto* xs = x_buf + st * BT * kBK;
            const auto* ws = w_buf + st * BR * kBK;
            common::cta_mbarrier_wait(full + st, (kt / Stages) & 1U);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float p[kMmaT][kMmaR][4]{};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int step = half * 2 + sub;
                    unsigned a_frag[kMmaT][4];
#pragma unroll
                    for (int mt = 0; mt < kMmaT; ++mt) {
                        const int r = wt * kWarpT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        const int k = step * 32 + (lane >> 4) * 16;
                        common::ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2],
                                            a_frag[mt][3],
                                            common::smem_addr(xs + tma_swizzle_128b(r, k)));
                    }
#pragma unroll
                    for (int mr = 0; mr < kMmaR; ++mr) {
                        const int r = wr * kWarpR + mr * 8 + (lane & 7);
                        const int k = step * 32 + ((lane >> 3) & 1) * 16;
                        unsigned b0, b1;
                        common::ldmatrix_x2(b0, b1,
                                            common::smem_addr(ws + tma_swizzle_128b(r, k)));
#pragma unroll
                        for (int mt = 0; mt < kMmaT; ++mt) {
                            auto& d = p[mt][mr];
                            common::mma_fp8_e4m3(d[0], d[1], d[2], d[3], a_frag[mt][0],
                                                 a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b0,
                                                 b1);
                        }
                    }
                }
                const int g_idx = kt * 2 + half;
#pragma unroll
                for (int mt = 0; mt < kMmaT; ++mt) {
                    const int t0 = tok0 + wt * kWarpT + mt * 16 + (lane >> 2);
                    const int t1 = t0 + 8;
                    const float ms0 =
                        (t0 < tokens)
                            ? mid_scales[static_cast<std::int64_t>(t0) * num_grps + g_idx]
                            : 0.0F;
                    const float ms1 =
                        (t1 < tokens)
                            ? mid_scales[static_cast<std::int64_t>(t1) * num_grps + g_idx]
                            : 0.0F;
#pragma unroll
                    for (int mr = 0; mr < kMmaR; ++mr) {
                        acc[mt][mr][0] = fmaf(p[mt][mr][0], ms0, acc[mt][mr][0]);
                        acc[mt][mr][1] = fmaf(p[mt][mr][1], ms0, acc[mt][mr][1]);
                        acc[mt][mr][2] = fmaf(p[mt][mr][2], ms1, acc[mt][mr][2]);
                        acc[mt][mr][3] = fmaf(p[mt][mr][3], ms1, acc[mt][mr][3]);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) { common::cta_mbarrier_arrive(empty + st); }
        }
    }

    // Repurpose SMEM as a row-major FP32 staging tile so epilogue loads (routed_sum, residual)
    // and BF16 output stores execute 100% coalesced across all warps (128B/256B/512B per warp).
    __syncthreads();
    auto* out_s = reinterpret_cast<float*>(smem);

    if (tid >= 32) {
        const int c_warp = (tid - 32) >> 5;
        const int lane   = tid & 31;
        const int wt     = c_warp / WarpsR;
        const int wr     = c_warp % WarpsR;
        float2 wsc[kMmaR];
#pragma unroll
        for (int mr = 0; mr < kMmaR; ++mr) {
            const int lr = wr * kWarpR + mr * 8 + 2 * (lane & 3);
            wsc[mr] = __bfloat1622float2(common::load_vec<__nv_bfloat162>(down_scales + row0 + lr));
        }
#pragma unroll
        for (int mt = 0; mt < kMmaT; ++mt) {
            const int lt0 = wt * kWarpT + mt * 16 + (lane >> 2);
            const int lt1 = lt0 + 8;
#pragma unroll
            for (int mr = 0; mr < kMmaR; ++mr) {
                const int lr  = wr * kWarpR + mr * 8 + 2 * (lane & 3);
                const auto& v = acc[mt][mr];
                common::store_vec(out_s + lt0 * kOutStride + lr,
                                  make_float2(v[0] * wsc[mr].x, v[1] * wsc[mr].y));
                common::store_vec(out_s + lt1 * kOutStride + lr,
                                  make_float2(v[2] * wsc[mr].x, v[3] * wsc[mr].y));
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int lt = warp; lt < BT; lt += kTotalWarps) {
        const int t = tok0 + lt;
        if (t >= tokens) { continue; }
        const bool ok  = validity.is_valid(t, tokens);
        const float sc = (FusedEpilogue && ok && ep.shared_coeff) ? ep.shared_coeff[t] : 1.0F;
        if constexpr (BR == 128) {
            const int col           = lane * 4;
            const std::int64_t off  = static_cast<std::int64_t>(t) * hidden + row0 + col;
            if constexpr (FusedEpilogue) {
                if (ok) {
                    const float4 sv = common::load_vec<float4>(out_s + lt * kOutStride + col);
                    float y0        = sv.x * sc;
                    float y1        = sv.y * sc;
                    float y2        = sv.z * sc;
                    float y3        = sv.w * sc;
                    if (ep.routed_sum) {
                        const float4 rs = common::load_vec<float4>(ep.routed_sum + off);
                        y0 += rs.x;
                        y1 += rs.y;
                        y2 += rs.z;
                        y3 += rs.w;
                    }
                    if (ep.add_residual) {
                        const uint2 rb  = common::load_vec<uint2>(ep.residual + off);
                        const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
                        const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
                        y0 += r0.x;
                        y1 += r0.y;
                        y2 += r1.x;
                        y3 += r1.y;
                    }
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
                    const uint2 packed      = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                         *reinterpret_cast<const unsigned*>(&b1));
                    common::store_vec(out_bf16 + off, packed);
                } else if (ep.add_residual) {
                    if (ep.residual != out_bf16) {
                        common::store_vec(out_bf16 + off,
                                          common::load_vec<uint2>(ep.residual + off));
                    }
                } else {
                    common::store_vec(out_bf16 + off, make_uint2(0U, 0U));
                }
            } else {
                if (ok) {
                    const float4 sv         = common::load_vec<float4>(out_s + lt * kOutStride + col);
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(sv.x, sv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(sv.z, sv.w);
                    const uint2 packed      = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                         *reinterpret_cast<const unsigned*>(&b1));
                    common::store_vec(out_bf16 + off, packed);
                } else {
                    common::store_vec(out_bf16 + off, make_uint2(0U, 0U));
                }
            }
        } else {
            const int col          = lane * 2;
            const std::int64_t off = static_cast<std::int64_t>(t) * hidden + row0 + col;
            if constexpr (FusedEpilogue) {
                if (ok) {
                    const float2 sv = common::load_vec<float2>(out_s + lt * kOutStride + col);
                    float y0        = sv.x * sc;
                    float y1        = sv.y * sc;
                    if (ep.routed_sum) {
                        const float2 rs = common::load_vec<float2>(ep.routed_sum + off);
                        y0 += rs.x;
                        y1 += rs.y;
                    }
                    if (ep.add_residual) {
                        const float2 r2 = __bfloat1622float2(
                            common::load_vec<__nv_bfloat162>(ep.residual + off));
                        y0 += r2.x;
                        y1 += r2.y;
                    }
                    common::store_vec(out_bf16 + off, __floats2bfloat162_rn(y0, y1));
                } else if (ep.add_residual) {
                    if (ep.residual != out_bf16) {
                        common::store_vec(out_bf16 + off,
                                          common::load_vec<__nv_bfloat162>(ep.residual + off));
                    }
                } else {
                    common::store_vec(out_bf16 + off, __floats2bfloat162_rn(0.0F, 0.0F));
                }
            } else {
                const float2 sv =
                    ok ? common::load_vec<float2>(out_s + lt * kOutStride + col)
                       : make_float2(0.0F, 0.0F);
                common::store_vec(out_bf16 + off, __floats2bfloat162_rn(sv.x, sv.y));
            }
        }
    }
}

} // namespace

bool can_use_fp8_row_shared_tma(const MoeFfnSpec& spec,
                                const SharedExpertWeights& weights) noexcept {
    const std::int32_t H = spec.hidden;
    const std::int32_t I = spec.intermediate;
    if (spec.gate_up_qtype != QType::FP8_E4M3FN_ROW_BF16 ||
        spec.down_qtype != QType::FP8_E4M3FN_ROW_BF16) {
        return false;
    }
    if (H < 128 || I < 128 || (H % 128) != 0 || (I % 128) != 0) { return false; }
    if ((reinterpret_cast<std::uintptr_t>(weights.gate_up.qdata) & 15U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(weights.down.qdata) & 15U) != 0U) {
        return false;
    }
    return true;
}

bool launch_fp8_row_shared_tma_gate_up(const __nv_bfloat16* x, std::int32_t tokens,
                                       const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                       DeviceValidity validity, std::uint8_t* in_codes,
                                       float* in_scales, std::uint8_t* mid_codes,
                                       float* mid_scales, int dev, cudaStream_t stream,
                                       bool input_prequantized) {
    if (!can_use_fp8_row_shared_tma(spec, weights)) { return false; }
    const std::int32_t H = spec.hidden;
    const std::int32_t I = spec.intermediate;

    if (!input_prequantized) {
        if (H <= 2048) {
            fp8_row_shared_quantize_regcache_kernel<1><<<tokens, 256, 0, stream>>>(
                x, H, tokens, validity, in_codes, in_scales);
        } else if (H <= 4096) {
            fp8_row_shared_quantize_regcache_kernel<2><<<tokens, 256, 0, stream>>>(
                x, H, tokens, validity, in_codes, in_scales);
        } else {
            fp8_row_shared_quantize_input_kernel<<<tokens, 256, 0, stream>>>(
                x, H, tokens, validity, in_codes, in_scales);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const auto* gu_scales = static_cast<const __nv_bfloat16*>(weights.gate_up.scales);
    auto launch_gu        = [&]<int BT, int WarpsT, int Stages, int MinB>() {
        constexpr int kBR   = 64;
        constexpr int kOpA  = ((Stages * (BT + 2 * kBR) * 128) + 127) / 128 * 128;
        constexpr int kSmem = kOpA + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
        const Fp8RowSharedMaps m{
            make_fp8_tma_map_2d(in_codes, H, tokens, 128U, static_cast<std::uint32_t>(BT)),
            make_fp8_tma_map_2d(weights.gate_up.qdata, H, 2 * I, 128U, kBR),
        };
        const dim3 grid(I / kBR, (tokens + BT - 1) / BT);
        dispatch_moe_activation(spec.activation, [&](auto act) {
            using ActT = decltype(act);
            constexpr auto kGu =
                fp8_row_shared_tma_gate_up_kernel<BT, kBR, WarpsT, 2, Stages, MinB, ActT>;
            const int smem = common::prepare_shared<kSmem, kGu, true>(dev);
            kGu<<<grid, (WarpsT * 2 + 1) * 32, smem, stream>>>(
                m, in_scales, gu_scales, act, mid_codes, mid_scales, H, I, tokens);
        });
        CUDA_CHECK(cudaGetLastError());
    };

    if (tokens <= 256) {
        launch_gu.template operator()<32, 1, 2, 2>();
    } else {
        launch_gu.template operator()<64, 2, 2, 2>();
    }
    return true;
}

bool launch_fp8_row_shared_tma_down(std::int32_t tokens, const MoeFfnSpec& spec,
                                    const SharedExpertWeights& weights, DeviceValidity validity,
                                    const std::uint8_t* mid_codes, const float* mid_scales,
                                    __nv_bfloat16* out_bf16, int dev, cudaStream_t stream,
                                    Fp8RowSharedEpilogue ep) {
    if (!can_use_fp8_row_shared_tma(spec, weights)) { return false; }
    const std::int32_t H  = spec.hidden;
    const std::int32_t I  = spec.intermediate;
    const auto* dn_scales = static_cast<const __nv_bfloat16*>(weights.down.scales);

    const bool fused_ep =
        (ep.routed_sum != nullptr) || (ep.shared_coeff != nullptr) || ep.add_residual;
    if (ep.add_residual && ep.residual == nullptr) { ep.residual = out_bf16; }

    auto launch_dn = [&]<int BT, int BR, int WarpsT, int WarpsR, int Stages, int MinB>() {
        constexpr int kOpA  = ((Stages * (BT + BR) * 128) + 127) / 128 * 128;
        constexpr int kSmem = kOpA + 2 * Stages * static_cast<int>(sizeof(std::uint64_t));
        const Fp8RowSharedMaps m{
            make_fp8_tma_map_2d(mid_codes, I, tokens, 128U, static_cast<std::uint32_t>(BT)),
            make_fp8_tma_map_2d(weights.down.qdata, I, H, 128U, static_cast<std::uint32_t>(BR)),
        };
        const dim3 grid(H / BR, (tokens + BT - 1) / BT);
        auto run_dn = [&]<bool Fused>() {
            constexpr auto kDn =
                fp8_row_shared_tma_down_kernel<BT, BR, WarpsT, WarpsR, Stages, MinB, Fused>;
            const int smem = common::prepare_shared<kSmem, kDn, true>(dev);
            kDn<<<grid, (WarpsT * WarpsR + 1) * 32, smem, stream>>>(
                m, mid_scales, dn_scales, validity, out_bf16, H, I, tokens, ep);
            CUDA_CHECK(cudaGetLastError());
        };
        if (fused_ep) { run_dn.template operator()<true>(); }
        else { run_dn.template operator()<false>(); }
    };

    if (tokens <= 256) {
        launch_dn.template operator()<32, 64, 1, 2, 3, 2>();
    } else {
        launch_dn.template operator()<64, 128, 2, 4, 2, 2>();
    }
    return true;
}

bool launch_fp8_row_shared_tma(const __nv_bfloat16* x, std::int32_t tokens, const MoeFfnSpec& spec,
                               const SharedExpertWeights& weights, DeviceValidity validity,
                               std::uint8_t* in_codes, float* in_scales, std::uint8_t* mid_codes,
                               float* mid_scales, __nv_bfloat16* out_bf16, int dev,
                               cudaStream_t stream, Fp8RowSharedEpilogue ep) {
    if (!launch_fp8_row_shared_tma_gate_up(x, tokens, spec, weights, validity, in_codes, in_scales,
                                           mid_codes, mid_scales, dev, stream, false)) {
        return false;
    }
    return launch_fp8_row_shared_tma_down(tokens, spec, weights, validity, mid_codes, mid_scales,
                                          out_bf16, dev, stream, ep);
}

} // namespace ninfer::ops::sm12x::moe
