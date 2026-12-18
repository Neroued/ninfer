#include "shared/sm12x/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "shared/sm12x/moe/nvfp4/csf_pair.cuh"
#include "common/moe/planner.h"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/csf32.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sm12x::moe {
namespace {

struct alignas(128) Nvfp4TmaMaps {
    CUtensorMap weights;
    CUtensorMap weight_scales;
    CUtensorMap x_codes;
    CUtensorMap x_scales;
};

template <int KStep>
__device__ __forceinline__ int tma_swizzle_nvfp4(int row, int byte_col) noexcept {
    static_assert(KStep == 128 || KStep == 256);
    if constexpr (KStep == 128) {
        return row * 64 + (byte_col ^ (((row >> 1) & 3) << 4));
    } else {
        return row * 128 + (byte_col ^ ((row & 7) << 4));
    }
}

struct Nvfp4ProductGroup {
    uint2 codes;
    std::uint8_t scale;
};

// E4M3 denominators are normal FP32 values in [2^-9,448]. All E2M1
// decision midpoints times such a denominator are exactly representable.
// One FMA residual correction restores exact ties and stays on the correct
// side for adjacent FP32 numerators. Clipping above 6*448 is already in
// the saturated code interval, including overflow in the divisor product.
__device__ __forceinline__ float fp4_quotient(float x, float d, float reciprocal) {
    const float y = fminf(6.F * 448.F, fmaxf(-6.F * 448.F, x));
    const float q = y * reciprocal;
    return fmaf(fmaf(-q, d, y), reciprocal, q);
}

struct ProductScale {
    std::uint8_t code;
    float decoded, reciprocal, divisor;

    __device__ __forceinline__ unsigned encode(float2 v) const {
        const auto pair = make_float2(fp4_quotient(v.x * divisor, decoded, reciprocal),
                                      fp4_quotient(v.y * divisor, decoded, reciprocal));
        return code ? unsigned(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) : 0U;
    }
};

__device__ __forceinline__ ProductScale product_scale(float largest, float divisor) {
    // Multiples of six at adjacent E4M3 midpoints are exact. Keep
    // the residual correction so an approximate reciprocal cannot
    // move a tie across the scale quantization boundary.
    const float scale      = fp4_quotient(largest * divisor, 6.F, 1.F / 6.F);
    const std::uint8_t sc  = __nv_cvt_float_to_fp8(scale, __NV_SATFINITE, __NV_E4M3);
    const float decoded    = common::decode_e4m3(sc);
    const float reciprocal = sc ? common::rcp_approx_ftz(decoded) : 0.F;
    return {sc, decoded, reciprocal, divisor};
}

__device__ __forceinline__ Nvfp4ProductGroup encode_nvfp4_group16(float2 a, float2 b, float divisor,
                                                                  int lane) {
    float largest         = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    largest               = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFU, largest, 1));
    largest               = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFU, largest, 2));
    const auto scale      = product_scale(largest, divisor);
    const unsigned a_code = scale.encode(a);
    const unsigned b_code = scale.encode(b);
    unsigned pair         = (a_code | (b_code << 16)) << (((lane & 3) * 8) & 15);
    pair |= __shfl_xor_sync(0xFFFFFFFFU, pair, 1);
    const unsigned other = __shfl_xor_sync(0xFFFFFFFFU, pair, 2);
    const unsigned lo    = (pair & 0xFFFFU) | (other << 16);
    const unsigned hi    = (pair >> 16) | (other & 0xFFFF0000U);
    return {make_uint2(lo, hi), scale.code};
}

// TMA zero-fills beyond capacity, but the last tile can also read up to tile_cols - 1
// unused rows *inside* the allocation. The live prefix can change on each graph replay.
__device__ __forceinline__ void zero_nvfp4_row(std::uint8_t* base, int row, int stride) {
    auto* dst = reinterpret_cast<uint4*>(base + static_cast<std::int64_t>(row) * stride);
    for (int i = threadIdx.x; i < stride / 16; i += blockDim.x) {
        dst[i] = make_uint4(0, 0, 0, 0);
    }
}

__global__ __launch_bounds__(256, 4) void prepare_nvfp4_tma_rows(
    const std::uint8_t* __restrict__ in_codes, const std::uint8_t* __restrict__ in_scales,
    std::int32_t in_scale_stride, GroupedRoutingBuffers grp,
    std::uint8_t* __restrict__ out_codes, std::uint8_t* __restrict__ out_scales,
    std::int32_t out_scale_stride, std::int32_t hidden, std::uint8_t* mid_codes,
    std::uint8_t* mid_scales, int mid_scale_stride, int intermediate, int capacity, int tile_cols) {
    const std::int32_t total_assign = grp.meta[1];
    if (total_assign == 0 || (grp.bucket >= 0 && !grp.select_jobs())) { return; }
    const int tail = min(capacity - total_assign, tile_cols - 1);
    for (int i = blockIdx.x; i < tail; i += gridDim.x) {
        const int row = total_assign + i;
        zero_nvfp4_row(out_codes, row, hidden >> 1);
        zero_nvfp4_row(out_scales, row, out_scale_stride);
        zero_nvfp4_row(mid_codes, row, intermediate >> 1);
        zero_nvfp4_row(mid_scales, row, mid_scale_stride);
    }

    // Per-assignment quantization already produced the live prefix in expert order.
    if (!in_codes) { return; }
    const std::int32_t code_vec16   = hidden >> 5; // (hidden/2) / 16 bytes
    const std::int32_t scale_vec8   = hidden >> 7; // (hidden/16) / 8 bytes
    const std::int32_t out_vec8     = out_scale_stride >> 3;

    for (std::int32_t p = static_cast<std::int32_t>(blockIdx.x); p < total_assign;
         p += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t tok = grp.sorted_tokens[p];
        const auto* src_c =
            reinterpret_cast<const uint4*>(in_codes + static_cast<std::int64_t>(tok) * (hidden >> 1));
        auto* dst_c =
            reinterpret_cast<uint4*>(out_codes + static_cast<std::int64_t>(p) * (hidden >> 1));
        for (std::int32_t i = threadIdx.x; i < code_vec16; i += blockDim.x) { dst_c[i] = src_c[i]; }

        const auto* src_s = reinterpret_cast<const uint2*>(
            in_scales + static_cast<std::int64_t>(tok) * in_scale_stride);
        auto* dst_s = reinterpret_cast<uint2*>(
            out_scales + static_cast<std::int64_t>(p) * out_scale_stride);
        for (std::int32_t i = threadIdx.x; i < out_vec8; i += blockDim.x) {
            dst_s[i] = (i < scale_vec8) ? src_s[i] : make_uint2(0U, 0U);
        }
    }
}

template <bool Gate, bool IsCsf32, int TmaCols, int Features, int RowWarps, int TokWarps,
          int Stages, int KStep = 128>
struct alignas(128) Nvfp4TmaSmem {
    static_assert(KStep == 128 || KStep == 256);
    static constexpr int kCodeBytes      = KStep / 2;
    static constexpr int kScaleStep      = KStep / 64;        // 2 (K128) or 4 (K256)
    static constexpr int kScaleBoxRows   = kScaleStep * 32;   // 64 or 128
    static constexpr int kScaleBytes     = 16 * kScaleBoxRows; // 1024 or 2048
    static constexpr int kScalePackSteps = 256 / KStep;       // 2 (K128) or 1 (K256)
    static constexpr int kBranches       = Gate ? 2 : 1;
    static constexpr int kScaleTiles     = (Features + 127 - std::gcd(Features, 128) + 128) / 128;
    static constexpr int kConsWarps      = RowWarps * TokWarps;
    static constexpr bool kUseRegRedist  = (Gate || IsCsf32) && (kConsWarps == 8);
    static constexpr int kProdWarps      = (IsCsf32 || kUseRegRedist) ? 4 : 1;
    static constexpr int kProdThreads    = kProdWarps * 32;
    static constexpr int kTotalThr       = kProdThreads + kConsWarps * 32;

    alignas(128) std::uint8_t w[Stages][kBranches][Features * kCodeBytes];
    alignas(128) std::uint8_t x[Stages][TmaCols * kCodeBytes];
    alignas(128) unsigned w_scales[Stages][kBranches][kScaleTiles][kScaleBytes / 4];
    alignas(128) unsigned x_scales[Stages][TmaCols][4]; // 16B per col = 256 K-elements
    std::uint64_t full[Stages];
    std::uint64_t empty[Stages];
    std::int32_t tokens[Gate ? 1 : TmaCols];
    float coeffs[Gate ? 1 : TmaCols];
};

struct TmaTaskJob {
    std::int32_t expert;
    std::int32_t packed;
    std::int32_t columns;
    std::int32_t row_begin;
    std::uint32_t phys;
};

template <int TmaCols, int Features, bool Persistent>
__device__ __forceinline__ TmaTaskJob resolve_tma_job(const GroupedRoutingBuffers& grp,
                                                      const ExpertMatrixDeviceView& bank,
                                                      std::int32_t task, std::int32_t r_tiles,
                                                      std::int32_t num_jobs,
                                                      std::int32_t down_row_window) {
    std::int32_t j      = 0;
    std::int32_t r_tile = 0;
    if constexpr (!Persistent) {
        if (down_row_window > 0 && down_row_window < r_tiles) {
            const std::int32_t full_wins  = r_tiles / down_row_window;
            const std::int32_t full_tasks = full_wins * down_row_window * num_jobs;
            if (task < full_tasks) {
                const std::int32_t w_size = num_jobs * down_row_window;
                const std::int32_t w_idx  = task / w_size;
                const std::int32_t rem    = task - w_idx * w_size;
                j                         = rem / down_row_window;
                r_tile                    = w_idx * down_row_window + (rem - j * down_row_window);
            } else {
                const std::int32_t rem    = task - full_tasks;
                const std::int32_t last_w = r_tiles - full_wins * down_row_window;
                j                         = rem / last_w;
                r_tile                    = full_wins * down_row_window + (rem - j * last_w);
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
    if (Persistent || down_row_window <= 0 || down_row_window >= r_tiles) {
        // Reorder within each expert so consecutive CTAs/tasks share the exact same W row tile in L2!
        const std::int32_t count       = grp.counts[expert];
        const std::int32_t exp_start   = grp.offsets[expert];
        const std::int32_t rel_tile    = (packed - exp_start) / TmaCols;
        const std::int32_t count_tiles = (count + TmaCols - 1) / TmaCols;
        const std::int32_t idx         = rel_tile * r_tiles + r_tile;
        r_tile                         = idx / count_tiles;
        const std::int32_t new_rel     = (idx - r_tile * count_tiles) * TmaCols;
        packed                         = exp_start + new_rel;
        columns                        = min(TmaCols, count - new_rel);
    }
    return {expert, packed, columns, r_tile * Features, resolve_physical_slot(bank, expert)};
}

// ============================================================================
// Warp-Specialized SM120 PURE TMA NVFP4 / NVFP4_MUL Grouped MMA
// - Swizzled (IsCsf32=false): 100% pure TMA (tid==0 only, mbarrier_init=1, ZERO cp.async!)
// - Csf32 (IsCsf32=true): pure TMA for W/X/X_scales + 4-warp batched parallel Csf32 decode!
// - Persistent 2-task L2 reuse when k_tiles is even!
// ============================================================================
template <bool Gate, bool IsCsf32, int TmaCols, int Features, int RowWarps, int TokWarps,
          int Stages, bool Persistent, int KStep, int MinBlocks, class Act>
__global__ __launch_bounds__(
    Nvfp4TmaSmem<Gate, IsCsf32, TmaCols, Features, RowWarps, TokWarps, Stages, KStep>::kTotalThr,
    MinBlocks)
void nvfp4_tma_grouped_kernel(const __grid_constant__ Nvfp4TmaMaps maps, ExpertMatrixDeviceView bank,
                              const __grid_constant__ ExpertActivationCalibration cal,
                              GroupedRoutingBuffers grp, Act act,
                              std::uint8_t* __restrict__ mid_codes,
                              std::uint8_t* __restrict__ mid_scales, std::int32_t mid_scale_stride,
                              float* __restrict__ routed_sum, bool is_mul, std::int32_t hidden,
                              std::int32_t intermediate, std::int32_t down_row_window,
                              int code_row_stride) {
    using S = Nvfp4TmaSmem<Gate, IsCsf32, TmaCols, Features, RowWarps, TokWarps, Stages, KStep>;
    constexpr int kProdThreads    = S::kProdThreads;
    constexpr int kConsWarps      = S::kConsWarps;
    constexpr int kCodeBytes      = S::kCodeBytes;
    constexpr int kScaleStep      = S::kScaleStep;
    constexpr int kScaleBytes     = S::kScaleBytes;
    constexpr int kScalePackSteps = S::kScalePackSteps;
    constexpr int kWarpCols       = TmaCols / TokWarps;
    constexpr int kMmaTokens      = kWarpCols / 16;
    constexpr int kWarpRows       = Features / RowWarps;
    constexpr int kMmaRows        = kWarpRows / 8;
    constexpr int kChunk          = Persistent ? 2 : 1;

    const std::int32_t total_jobs = grp.select_jobs();
    const std::int32_t rows       = Gate ? intermediate : hidden;
    const std::int32_t k_dim      = Gate ? hidden : intermediate;
    const std::int32_t r_tiles    = rows / Features;
    const std::int32_t k_tiles    = k_dim / KStep;
    const std::int32_t k_tiles64  = k_dim >> 6;
    const std::int32_t tasks      = total_jobs * r_tiles;

    auto task_at = [=](std::int32_t item) -> std::int32_t {
        if constexpr (Persistent) {
            return (static_cast<std::int32_t>(blockIdx.x) +
                    (item / kChunk) * static_cast<std::int32_t>(gridDim.x)) *
                       kChunk +
                   (item % kChunk);
        } else {
            return static_cast<std::int32_t>(blockIdx.x);
        }
    };
    if (task_at(0) >= tasks) { return; }

    extern __shared__ __align__(128) std::uint8_t smem_raw[];
    auto& tile = *reinterpret_cast<S*>(smem_raw);

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            common::cta_mbarrier_init(&tile.full[s], IsCsf32 ? (kProdThreads + 1) : 1);
            common::cta_mbarrier_init(&tile.empty[s], kConsWarps * 32);
        }
        common::cta_mbarrier_fence_init();
    }
    if constexpr (!Gate && !Persistent) {
        const auto j0 = resolve_tma_job<TmaCols, Features, false>(grp, bank, task_at(0), r_tiles, total_jobs, down_row_window);
        if (j0.phys < bank.physical_count && threadIdx.x < j0.columns) {
            tile.tokens[threadIdx.x] = grp.sorted_tokens[j0.packed + threadIdx.x];
            tile.coeffs[threadIdx.x] = grp.sorted_weights[j0.packed + threadIdx.x];
        }
    }
    __syncthreads();

    if (threadIdx.x < kProdThreads) {
        if constexpr (S::kUseRegRedist) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" : : : "memory");
        }
        const int tid = threadIdx.x;
        if constexpr (!IsCsf32) {
            if (tid != 0) { return; }
        }
        const int p_warp = tid >> 5;
        const int p_lane = tid & 31;
        constexpr int kBaseTmaBytes =
            (S::kBranches * Features + TmaCols) * kCodeBytes +
            (IsCsf32 ? 0 : (S::kBranches * S::kScaleTiles * kScaleBytes));

        int epoch = 0;
        for (int item = 0;; ++item) {
            const std::int32_t task = task_at(item);
            if (task >= tasks) { break; }
            const auto job = resolve_tma_job<TmaCols, Features, Persistent>(grp, bank, task, r_tiles, total_jobs, down_row_window);
            if (job.phys < bank.physical_count) {
                const int w_code_base = static_cast<int>(job.phys) * code_row_stride;
                const int w_scale_base =
                    IsCsf32 ? 0
                            : static_cast<int>(static_cast<std::uint64_t>(job.phys) *
                                               (bank.scale_stride / 16));

                Csf32ScaleView csf{};
                std::uint8_t csf_base_reg[S::kBranches][S::kScaleTiles];
                if constexpr (IsCsf32) {
                    csf = common::csf32_dev::expert_csf_view(bank.csf,
                                                             static_cast<std::uint64_t>(job.phys));
#pragma unroll
                    for (int b = 0; b < S::kBranches; ++b) {
#pragma unroll
                        for (int st_t = 0; st_t < S::kScaleTiles; ++st_t) {
                            const unsigned r32 = static_cast<unsigned>(
                                job.row_begin + b * rows + st_t * 128 + p_warp * 32);
                            csf_base_reg[b][st_t] =
                                csf.bases[static_cast<unsigned>(csf.row_begin) + r32 + p_lane];
                        }
                    }
                }

#pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int step       = (Persistent ? epoch * k_tiles : 0) + kt;
                    const int st         = step % Stages;
                    const int scale_slot = (step / kScalePackSteps) % Stages;
                    const int phase      = 1 ^ ((step / Stages) & 1);
                    const bool read_xs   = ((kt % kScalePackSteps) == 0);
                    common::cta_mbarrier_wait(&tile.empty[st], phase);
                    auto* full = &tile.full[st];

                    if (tid == 0) {
                        const int tx = kBaseTmaBytes + (read_xs ? (TmaCols * 16) : 0);
                        common::cta_mbarrier_arrive_expect_tx(full, tx);
                        common::tma_load_2d(tile.x[st], &maps.x_codes, kt * kCodeBytes, job.packed,
                                            full);
#pragma unroll
                        for (int b = 0; b < S::kBranches; ++b) {
                            const int row_b = job.row_begin + b * rows;
                            common::tma_load_2d(tile.w[st][b], &maps.weights, kt * kCodeBytes,
                                                w_code_base + row_b, full);
                            if constexpr (!IsCsf32) {
#pragma unroll
                                for (int st_t = 0; st_t < S::kScaleTiles; ++st_t) {
                                    const int s_off =
                                        (((row_b >> 7) + st_t) * k_tiles64 + kt * kScaleStep) * 32;
                                    common::tma_load_2d(tile.w_scales[st][b][st_t],
                                                        &maps.weight_scales, 0,
                                                        w_scale_base + s_off, full);
                                }
                            }
                        }
                        if (read_xs) {
                            common::tma_load_2d(tile.x_scales[scale_slot], &maps.x_scales,
                                                (kt / kScalePackSteps) * 16, job.packed, full);
                        }
                    }

                    if constexpr (IsCsf32) {
                        // Batched high-MLP Csf32 decode: issue all nibble + offset + page_base loads
                        // across (b, st_t, half) upfront so DRAM round-trips overlap instead of serializing!
                        const unsigned cols_s = static_cast<unsigned>(csf.columns);
                        const unsigned pairs  = cols_s >> 1;
                        const unsigned q_cnt  = pairs >> 1;
                        unsigned b0_arr[S::kBranches][S::kScaleTiles][2];
                        unsigned e0_arr[S::kBranches][S::kScaleTiles][2];
                        unsigned b1_arr[S::kBranches][S::kScaleTiles][2];
                        unsigned e1_arr[S::kBranches][S::kScaleTiles][2];
                        std::uint64_t pg_arr[S::kBranches][S::kScaleTiles][2];
                        unsigned w_arr[S::kBranches][S::kScaleTiles][2];
#pragma unroll
                        for (int b = 0; b < S::kBranches; ++b) {
#pragma unroll
                            for (int st_t = 0; st_t < S::kScaleTiles; ++st_t) {
                                const unsigned abs_r32 =
                                    static_cast<unsigned>(csf.row_begin) +
                                    static_cast<unsigned>(job.row_begin + b * rows + st_t * 128 +
                                                          p_warp * 32);
                                const unsigned row_tile = abs_r32 >> 7;
                                const unsigned base     = csf_base_reg[b][st_t];
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    const unsigned quad = static_cast<unsigned>(kt * 2 + half);
                                    const std::uint64_t ord0 =
                                        static_cast<std::uint64_t>(row_tile) * 4ULL * pairs +
                                        static_cast<std::uint64_t>(quad) * 8ULL +
                                        static_cast<std::uint64_t>(p_warp);
                                    const std::uint64_t ord1 = ord0 + 4ULL;
                                    const std::uint64_t page =
                                        (static_cast<std::uint64_t>(row_tile) * q_cnt + quad) >> 5;
                                    const unsigned a0 = __ldg(&csf.nibbles[ord0 * 32ULL + p_lane]);
                                    const unsigned a1 = __ldg(&csf.nibbles[ord1 * 32ULL + p_lane]);
                                    b0_arr[b][st_t][half] = __ldg(&csf.offsets[ord0 + page]);
                                    e0_arr[b][st_t][half] = __ldg(&csf.offsets[ord0 + page + 1ULL]);
                                    b1_arr[b][st_t][half] = __ldg(&csf.offsets[ord1 + page]);
                                    e1_arr[b][st_t][half] = __ldg(&csf.offsets[ord1 + page + 1ULL]);
                                    pg_arr[b][st_t][half] = page;
                                    w_arr[b][st_t][half]  = ((base + (a0 & 15U)) & 255U) |
                                                            (((base + (a0 >> 4)) & 255U) << 8) |
                                                            (((base + (a1 & 15U)) & 255U) << 16) |
                                                            (((base + (a1 >> 4)) & 255U) << 24);
                                }
                            }
                        }
#pragma unroll
                        for (int b = 0; b < S::kBranches; ++b) {
#pragma unroll
                            for (int st_t = 0; st_t < S::kScaleTiles; ++st_t) {
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    tile.w_scales[st][b][st_t][(half * 32 + p_lane) * 4 + p_warp] =
                                        w_arr[b][st_t][half];
                                }
                            }
                        }
                        bool any_exc = false;
#pragma unroll
                        for (int b = 0; b < S::kBranches; ++b) {
#pragma unroll
                            for (int st_t = 0; st_t < S::kScaleTiles; ++st_t) {
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    any_exc = any_exc || (b0_arr[b][st_t][half] != e0_arr[b][st_t][half]) ||
                                              (b1_arr[b][st_t][half] != e1_arr[b][st_t][half]);
                                }
                            }
                        }
                        if (any_exc) {
                            __syncwarp(0xFFFFFFFFU);
#pragma unroll
                            for (int b = 0; b < S::kBranches; ++b) {
#pragma unroll
                                for (int st_t = 0; st_t < S::kScaleTiles; ++st_t) {
#pragma unroll
                                    for (int half = 0; half < 2; ++half) {
                                        const unsigned b0 = b0_arr[b][st_t][half];
                                        const unsigned e0 = e0_arr[b][st_t][half];
                                        const unsigned b1 = b1_arr[b][st_t][half];
                                        const unsigned e1 = e1_arr[b][st_t][half];
                                        if (b0 != e0 || b1 != e1) {
                                            const auto* exc =
                                                csf.exceptions +
                                                (static_cast<std::uint64_t>(
                                                     __ldg(&csf.page_bases[pg_arr[b][st_t][half]])) >>
                                                 1);
                                            for (unsigned idx = b0 + p_lane; idx < e0; idx += 32U) {
                                                const unsigned rec = __ldg(&exc[idx]);
                                                const unsigned pos = rec & 255U;
                                                auto* dst_b = reinterpret_cast<std::uint8_t*>(
                                                    &tile.w_scales[st][b][st_t]
                                                                  [(half * 32 + (pos >> 1)) * 4 +
                                                                   p_warp]);
                                                dst_b[pos & 1U] =
                                                    static_cast<std::uint8_t>(rec >> 8);
                                            }
                                            for (unsigned idx = b1 + p_lane; idx < e1; idx += 32U) {
                                                const unsigned rec = __ldg(&exc[idx]);
                                                const unsigned pos = rec & 255U;
                                                auto* dst_b = reinterpret_cast<std::uint8_t*>(
                                                    &tile.w_scales[st][b][st_t]
                                                                  [(half * 32 + (pos >> 1)) * 4 +
                                                                   p_warp]);
                                                dst_b[2U + (pos & 1U)] =
                                                    static_cast<std::uint8_t>(rec >> 8);
                                            }
                                        }
                                    }
                                }
                            }
                            __syncwarp(0xFFFFFFFFU);
                        }
                        common::cta_mbarrier_arrive(full);
                    }
                }
                ++epoch;
            }
            if constexpr (!Persistent) { break; }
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
    const int first_row   = row_warp * kWarpRows;
    const int a_row       = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte      = (lane >> 4) * 16;
    const int b_row       = lane & 7;
    const int b_byte      = ((lane >> 3) & 1) * 16;
    const int a_scale_off = ((lane & 1) * 8) + (lane >> 2);
    const int b_scale_off = lane >> 2;

    int epoch = 0;
    for (int item = 0;; ++item) {
        const std::int32_t task = task_at(item);
        if (task >= tasks) { break; }
        const auto job = resolve_tma_job<TmaCols, Features, Persistent>(grp, bank, task, r_tiles, total_jobs, down_row_window);

        if (job.phys >= bank.physical_count) {
            if constexpr (Gate) {
                constexpr int kConsThr  = kConsWarps * 32;
                constexpr int kGrpsTile = Features / 16;
                const int c_tid         = threadIdx.x - kProdThreads;
                for (int idx = c_tid; idx < job.columns * kGrpsTile; idx += kConsThr) {
                    const int c     = idx / kGrpsTile;
                    const int g     = idx - c * kGrpsTile;
                    const int p_col = job.packed + c;
                    const int feat  = job.row_begin + (g << 4);
                    *reinterpret_cast<uint2*>(mid_codes +
                                              static_cast<std::int64_t>(p_col) * (intermediate >> 1) +
                                              (feat >> 1)) = make_uint2(0U, 0U);
                    mid_scales[static_cast<std::int64_t>(p_col) * mid_scale_stride + (feat >> 4)] =
                        0U;
                    if (feat + 16 == intermediate) {
                        for (int q = (intermediate >> 4); q < mid_scale_stride; ++q) {
                            mid_scales[static_cast<std::int64_t>(p_col) * mid_scale_stride + q] =
                                0U;
                        }
                    }
                }
            }
            if constexpr (!Persistent) { break; }
            continue;
        }

        float acc[kMmaTokens][S::kBranches][kMmaRows][4]{};
        const int row_mod128 = job.row_begin & 127;

#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int step       = (Persistent ? epoch * k_tiles : 0) + kt;
            const int st         = step % Stages;
            const int scale_slot = (step / kScalePackSteps) % Stages;
            const int phase      = (step / Stages) & 1;
            common::cta_mbarrier_wait(&tile.full[st], phase);

            if (first_token >= job.columns) {
                common::cta_mbarrier_arrive(&tile.empty[st]);
                continue;
            }

            const int xs_base = (kt % kScalePackSteps) * kScaleStep;
#pragma unroll
            for (int half = 0; half < kScaleStep; ++half) {
                unsigned a[kMmaTokens][4];
                unsigned ax[kMmaTokens];
#pragma unroll
                for (int m = 0; m < kMmaTokens; ++m) {
                    const int col0 = first_token + m * 16;
                    common::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        common::smem_addr(tile.x[st] +
                                          tma_swizzle_nvfp4<KStep>(col0 + a_row, half * 32 + a_byte)));
                    ax[m] = tile.x_scales[scale_slot][col0 + a_scale_off][xs_base + half];
                }

#pragma unroll
                for (int b = 0; b < S::kBranches; ++b) {
                    auto load_w = [&](int n) {
                        uint3 frag;
                        const int r0 = first_row + n * 8;
                        common::ldmatrix_x2(
                            frag.x, frag.y,
                            common::smem_addr(tile.w[st][b] +
                                              tma_swizzle_nvfp4<KStep>(r0 + b_row, half * 32 + b_byte)));
                        const int sr = row_mod128 + r0 + b_scale_off;
                        frag.z =
                            tile.w_scales[st][b][sr >> 7][(half * 32 + (sr & 31)) * 4 +
                                                          ((sr & 127) >> 5)];
                        return frag;
                    };
                    uint3 w_cur = load_w(0);
#pragma unroll
                    for (int n = 0; n < kMmaRows; ++n) {
                        const uint3 cur = w_cur;
                        if (n + 1 < kMmaRows) { w_cur = load_w(n + 1); }
#pragma unroll
                        for (int m = 0; m < kMmaTokens; ++m) {
                            auto& d = acc[m][b][n];
                            common::mma_nvfp4_e4m3(d[0], d[1], d[2], d[3], a[m][0], a[m][1],
                                                   a[m][2], a[m][3], cur.x, cur.y, ax[m], cur.z);
                        }
                    }
                }
            }
            common::cta_mbarrier_arrive(&tile.empty[st]);
        }
        ++epoch;

        if (first_token < job.columns) {
            const float w_scale =
                bank.matrix_scales[static_cast<std::uint64_t>(job.phys) * bank.matrix_scale_stride];
            const float in_div = resolve_activation_divisor(cal, !Gate, job.expert);
            if constexpr (Gate) {
                const float alpha = __fdividef(is_mul ? w_scale : 1.F,
                                                is_mul ? in_div : in_div * w_scale);
                const float prod_div = resolve_activation_divisor(cal, true, job.expert);
                const int warp_row   = job.row_begin + first_row;
#pragma unroll
                for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int col = first_token + m * 16 + p * 8 + (lane >> 2);
#pragma unroll
                        for (int n = 0; n < kMmaRows; n += 4) {
                            auto eval_pair = [&](int idx) -> float2 {
                                const float g0 = acc[m][0][idx][2 * p] * alpha;
                                const float u0 = acc[m][1][idx][2 * p] * alpha;
                                const float g1 = acc[m][0][idx][2 * p + 1] * alpha;
                                const float u1 = acc[m][1][idx][2 * p + 1] * alpha;
                                if constexpr (std::is_same_v<Act, ClampedSwiGluAct>) {
                                    auto product = [&](float gate, float up) {
                                        const float g = fminf(gate, act.limit);
                                        const float u = fmaxf(-act.limit, fminf(up, act.limit));
                                        return g * common::rcp_approx_ftz(1.F + __expf(-g)) * u;
                                    };
                                    return make_float2(product(g0, u0), product(g1, u1));
                                } else {
                                    return make_float2(act(g0, u0), act(g1, u1));
                                }
                            };
                            const auto ga = encode_nvfp4_group16(eval_pair(n), eval_pair(n + 1),
                                                                 prod_div, lane);
                            const auto gb = encode_nvfp4_group16(
                                eval_pair(n + 2), eval_pair(n + 3), prod_div, lane);
                            if ((lane & 3) == 0 && col < job.columns) {
                                const std::int64_t p_col =
                                    static_cast<std::int64_t>(job.packed + col);
                                const int out_row = warp_row + n * 8;
                                common::store_vec(
                                    mid_codes + p_col * (intermediate >> 1) + (out_row >> 1),
                                    make_uint4(ga.codes.x, ga.codes.y, gb.codes.x, gb.codes.y));
                                common::store_vec(
                                    mid_scales + p_col * mid_scale_stride + (out_row >> 4),
                                    static_cast<std::uint16_t>(ga.scale | (gb.scale << 8)));
                                if (out_row + 32 == intermediate &&
                                    mid_scale_stride > (intermediate >> 4)) {
                                    for (int q = (intermediate >> 4); q < mid_scale_stride; ++q) {
                                        mid_scales[p_col * mid_scale_stride + q] = 0U;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                const Nvfp4RouteScale route_scale(in_div, w_scale, is_mul);
                const int base_row = job.row_begin + first_row + (lane & 3) * 2;
#pragma unroll
                for (int m = 0; m < kMmaTokens; ++m) {
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int col   = first_token + m * 16 + p * 8 + (lane >> 2);
                        const bool live = (col < job.columns);
                        const int tok   = live ? (Persistent ? grp.sorted_tokens[job.packed + col]
                                                             : tile.tokens[col])
                                               : 0;
                        const float coeff =
                            live ? (Persistent ? grp.sorted_weights[job.packed + col]
                                               : tile.coeffs[col])
                                 : 0.0F;
                        const float weighted = route_scale(coeff);
#pragma unroll
                        for (int n = 0; n < kMmaRows; ++n) {
                            const float x0 = acc[m][0][n][2 * p] * weighted;
                            const float x1 = acc[m][0][n][2 * p + 1] * weighted;
                            const float p0 = __shfl_xor_sync(0xFFFFFFFFU, x0, 1);
                            const float p1 = __shfl_xor_sync(0xFFFFFFFFU, x1, 1);
                            if (live && ((lane & 1) == 0)) {
                                red_global_add_v4(routed_sum +
                                                      static_cast<std::int64_t>(tok) * hidden +
                                                      base_row + n * 8,
                                                  x0, x1, p0, p1);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (!Persistent) { break; }
    }
}

CUtensorMap make_nvfp4_tma_map(const void* ptr, std::uint64_t cols, std::uint64_t rows,
                               std::uint32_t box_cols, std::uint32_t box_rows,
                               CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2) {
    CUtensorMap map{};
    const std::uint64_t dims[2]    = {cols, rows};
    const std::uint64_t strides[1] = {cols};
    const std::uint32_t box[2]     = {box_cols, box_rows};
    const std::uint32_t step[2]    = {1U, 1U};
    const CUresult st              = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("ninfer nvfp4 TMA map encode failed: ") +
                                 (name ? name : "CUDA_ERROR"));
    }
    return map;
}

namespace compressed {

// The row-major MMA fragment spans eight lanes at fixed lane % 4.
__device__ __forceinline__ void store_group(float lo, float hi, float divisor,
                                            std::uint8_t* product, std::uint8_t* scales, int width,
                                            int col, int row) {
    const int lane = threadIdx.x % 32;
    float largest  = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int d = 4; d <= 16; d *= 2)
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffU, largest, d));
    const auto sf         = product_scale(largest, divisor);
    const unsigned packed = sf.encode(make_float2(lo, hi));
    unsigned low = (packed & 15U) << ((lane / 4) * 4), high = (packed >> 4) << ((lane / 4) * 4);
#pragma unroll
    for (int d = 4; d <= 16; d *= 2) {
        low |= __shfl_xor_sync(0xffffffffU, low, d);
        high |= __shfl_xor_sync(0xffffffffU, high, d);
    }
    if (lane < 4 && col >= 0) {
        const auto g                         = std::int64_t(col) * (width / 16) + row / 16;
        reinterpret_cast<uint2*>(product)[g] = make_uint2(low, high);
        scales[g]                            = sf.code;
    }
}

// For a long gate-up panel, a warp restores the full K extent once
// for up to four successive column tiles. Shorter panels and long down
// projections stream scales with the associated weight tile instead.
template <bool Gate, int Columns, bool Cache>
struct Shape {
    static constexpr bool gate = Gate, cache = Cache;
    static constexpr int columns = Columns, features = Gate ? 32 : 64;
    static constexpr int step             = columns <= 64 ? 256 : 128;
    static constexpr int stages           = Cache || columns <= 64 ? 2 : 3;
    static constexpr int producer_threads = 64;
    static constexpr int consumer_threads = Cache && Columns > 64 ? 256 : 128;
    static constexpr int threads          = producer_threads + consumer_threads;
    static constexpr int warp_columns = columns / (consumer_threads / 64), atoms = warp_columns / 8;
    static constexpr int max_k      = Gate ? 4096 : (Columns <= 64 ? 1024 : 2048);
    static constexpr int min_blocks = Columns <= 16 ? 3 : (Columns == 256 ? 1 : 2);
};

struct Maps {
    CUtensorMap weights, inputs, scales;
};

template <class S>
struct Shared {
    static constexpr int length = S::cache ? S::max_k : S::step;

    struct Panel {
        alignas(16) unsigned scales[length];
        unsigned bounds[S::cache ? length / 64 : 1][4], starts[S::cache ? length / 64 : 1][2];
        static constexpr int quads = S::cache ? 1 : S::step / 64;
        alignas(16) std::uint8_t encoded[2][quads][64];
        alignas(4) std::uint16_t intervals[2][quads][2][2];
        unsigned pages[2][quads];
    } recovery[S::stages];

    alignas(16) std::uint8_t bases[2][32];

    struct Destination {
        int token;
        float weight;
    };

    Destination destinations[2][S::gate ? 1 : S::columns];
    std::uint64_t destinations_empty[2];

    alignas(S::step * 4) std::uint8_t weights[S::stages][64 * (S::step / 2)];
    alignas(S::step * 4) std::uint8_t inputs[S::stages][S::columns * (S::step / 2)];
    alignas(128) unsigned input_scales[2][S::columns * 4];
    std::uint64_t full[S::stages], empty[S::stages], scale_full[2], scale_empty[2];
};

template <class S>
__device__ __forceinline__ void restore(typename Shared<S>::Panel& tile, Csf32ScaleView src,
                                        int row0, int intermediate, int quads) {
    const int lane         = threadIdx.x % 32;
    const unsigned rows[2] = {unsigned(row0), unsigned(row0 + (S::gate ? intermediate : 32))};
    auto* packed           = reinterpret_cast<std::uint8_t*>(tile.scales);
    // A commit group never exceeds 16 asynchronous copies per lane.
    for (int j = lane; j < quads * 8; j += 32) {
        const auto loc =
            csf_pair::locate(src, (j & 4) ? rows[1] : rows[0], (j / 8) * 4 + ((j / 2) & 1) * 2);
        common::cp_async<16>(packed + j * 16, src.nibbles + loc.nibbles + (j & 1) * 16);
    }
    common::cp_commit();
    const unsigned base[2] = {src.bases[src.row_begin + rows[0] + lane],
                              src.bases[src.row_begin + rows[1] + lane]};
    for (int j = lane; j < quads * 4; j += 32) {
        const auto loc =
            csf_pair::locate(src, (j & 2) ? rows[1] : rows[0], (j / 4) * 4 + (j & 1) * 2);
        tile.bounds[j / 4][j % 4] =
            unsigned(src.offsets[loc.offset]) | (unsigned(src.offsets[loc.offset + 1]) << 16);
        if (!(j & 1)) tile.starts[j / 4][(j / 2) & 1] = src.page_bases[loc.page] / 2;
    }
    common::cp_wait<0>();
    __syncwarp();
    // Read both halves before expanding from the end. Packed nibbles and
    // unpacked scales occupy the same CTA-local storage.
    for (int q = quads - 1; q >= 0; --q) {
        unsigned words[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const unsigned pair = unsigned(packed[q * 128 + b * 64 + lane]) |
                                  (unsigned(packed[q * 128 + b * 64 + 32 + lane]) << 8);
            const unsigned v = __byte_perm(pair, 0, 0x1100);
            words[b] = ((v & 0x000f000fU) | ((v >> 4) & 0x0f000f00U)) + base[b] * 0x01010101U;
        }
        __syncwarp();
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            tile.scales[csf_pair::scale_word(b * 32 + lane, q)] = words[b];
            const unsigned first = tile.bounds[q][2 * b], second = tile.bounds[q][2 * b + 1];
            if ((first >> 16) != (first & 65535) || (second >> 16) != (second & 65535)) {
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned interval = j ? second : first;
                    for (unsigned i = (interval & 65535) + lane; i < (interval >> 16); i += 32) {
                        const unsigned rec = src.exceptions[std::uint64_t(tile.starts[q][b]) + i];
                        const auto row     = b * 32 + (rec & 255) / 2;
                        packed[4 * csf_pair::scale_word(row, q) + 2 * j + (rec & 1)] = rec >> 8;
                    }
                }
            }
        }
        __syncwarp();
    }
}

// Each short down job consumes the compressed weight panel once. Keep
// the repeatedly read input and the partial sums ahead of it in L2.
template <class S>
__device__ __forceinline__ void load_panel(void* dst, const CUtensorMap* map, int k, int row,
                                           std::uint64_t* barrier, bool weight) {
    if constexpr (S::cache && !S::gate && S::columns <= 64) {
        const auto policy = weight ? common::l2_streaming_policy() : common::l2_retained_policy();
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
                     "[%0], [%1, {%2, %3}], [%4], %5;"
                     :
                     : "r"(common::smem_addr(dst)), "l"(map), "r"(k), "r"(row),
                       "r"(common::smem_addr(barrier)), "l"(policy)
                     : "memory");
    } else {
        common::tma_load_2d(dst, map, k, row, barrier);
    }
}

template <class S>
__device__ __forceinline__ void produce(Shared<S>& tile, const Maps& maps, int row, int row0,
                                        int begin, int rotation, int steps, int intermediate,
                                        int sequence, Csf32ScaleView src) {
    const int tid = threadIdx.x - (S::cache ? 32 : 0), lane = tid % 32, warp = tid / 32;
    constexpr int bytes   = S::step / 2;
    constexpr int groups  = S::step / 64;
    const unsigned origin = row0 + warp * (S::gate ? intermediate : 32);
    const int group = lane / 4, half = (lane / 2) & 1, part = lane & 1;
    const auto physical_tile = [&](int kt) {
        return kt + rotation >= steps ? kt + rotation - steps : kt + rotation;
    };
    const auto interval_end = [&](int physical) -> unsigned {
        if (group >= groups) return 0;
        const auto loc = csf_pair::locate(src, origin, physical * (S::step / 16) + group * 4 + half * 2);
        return src.offsets[loc.offset + part];
    };
    // The interval read is on the critical path of sparse exception recovery.
    // Read one panel ahead while the prior TMA stage is still in flight.
    unsigned next_end = 0;
    if constexpr (!S::cache) next_end = interval_end(rotation);
    unsigned base         = 0;
    if constexpr (!S::cache) {
        if (lane < 2)
            common::cp_async<16>(tile.bases[warp] + lane * 16,
                                 src.bases + src.row_begin + origin + lane * 16);
        common::cp_commit();
    }
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
        const int tick = sequence * steps + kt, stage = tick % S::stages;
        const int physical = physical_tile(kt);
        common::cta_mbarrier_wait(tile.empty + stage, 1 ^ ((tick / S::stages) & 1));
        if (!tid) {
            const bool copy_scale = S::step == 256 || !(kt & 1);
            common::cta_mbarrier_expect_tx(
                tile.full + stage, (64 + S::columns) * bytes + (copy_scale ? S::columns * 16 : 0));
            load_panel<S>(tile.weights[stage], &maps.weights, physical * bytes, row,
                                tile.full + stage, true);
            if constexpr (S::gate)
                common::tma_load_2d(tile.weights[stage] + 32 * bytes, &maps.weights,
                                    physical * bytes, row + intermediate, tile.full + stage);
            load_panel<S>(tile.inputs[stage], &maps.inputs, physical * bytes, begin,
                                tile.full + stage, false);
            if (copy_scale)
                common::tma_load_2d(tile.input_scales[S::step == 256 ? stage : (kt / 2) % 2],
                                    &maps.scales, physical * (S::step / 16) / 16 * 16, begin,
                                    tile.full + stage);
        }
        if constexpr (!S::cache) {
            // One warp owns each 32-row half. Stream all four-column
            // records before waiting, then patch the exceptions in place.
            auto& panel     = tile.recovery[stage];
            const unsigned end = next_end;
            if (kt + 1 < steps) next_end = interval_end(physical_tile(kt + 1));
            if (group < groups) {
                const auto loc =
                    csf_pair::locate(src, origin, physical * (S::step / 16) + group * 4 + half * 2);
                common::cp_async<16>(panel.encoded[warp][group] + half * 32 + part * 16,
                                     src.nibbles + loc.nibbles + part * 16);
                if (!(lane & 3))
                    common::cp_async<4>(&panel.pages[warp][group], src.page_bases + loc.page);
                // Adjacent lanes fetch the two ends of an interval together.
                // The source need only be halfword aligned.
                panel.intervals[warp][group][half][part] = end;
            }
            common::cp_commit();
            common::cp_wait<0>();
            __syncwarp();
            base = tile.bases[warp][lane];
#pragma unroll
            for (int g = 0; g < groups; ++g) {
                const unsigned pair = unsigned(panel.encoded[warp][g][lane]) |
                                      (unsigned(panel.encoded[warp][g][32 + lane]) << 8);
                const auto v = __byte_perm(pair, 0, 0x1100);
                auto* dst    = panel.scales + g * 64 + warp * 32;
                dst[lane]    = ((v & 0x000f000fU) | ((v >> 4) & 0x0f000f00U)) + base * 0x01010101U;
                const auto& bounds = panel.intervals[warp][g];
                if (bounds[0][0] != bounds[0][1] || bounds[1][0] != bounds[1][1]) {
                    __syncwarp();
                    const auto* patch = src.exceptions + panel.pages[warp][g] / 2;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        for (unsigned n = bounds[j][0] + lane; n < bounds[j][1]; n += 32) {
                            const unsigned rec = patch[n];
                            const int off      = 4 * ((rec & 255) / 2) + 2 * j + (rec & 1);
                            reinterpret_cast<std::uint8_t*>(dst)[off] = rec >> 8;
                        }
                    }
                }
            }
        }
        __syncwarp();
        common::cta_mbarrier_arrive(tile.full + stage);
    }
}

template <class S>
__device__ __forceinline__ void consume(Shared<S>& tile, int columns, float (&acc)[2][S::atoms][4],
                                        int sequence, int steps, int rotation) {
    const int consumer = threadIdx.x - S::producer_threads, lane = consumer & 31;
    const int warp = consumer / 32, wm = warp % 2, wn = warp / 2;
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
        const int tick  = sequence * (steps) + kt;
        const int stage = tick % S::stages;
        common::cta_mbarrier_wait(&tile.full[stage], (tick / S::stages) & 1U);
#pragma unroll
        for (int ki = 0; ki < S::step / 64; ++ki) {
            unsigned pb0[2], pb1[2], pbs[2];
            const auto load_b = [&](int n, int slot) {
                const int column = wn * S::warp_columns + n * 8;
                common::ldmatrix_x2(
                    pb0[slot], pb1[slot],
                    common::smem_addr(tile.inputs[stage] +
                                      tma_swizzle_nvfp4<S::step>(
                                          column + (lane & 7), ki * 32 + ((lane >> 3) & 1) * 16)));
                pbs[slot] = tile.input_scales[S::step == 256 ? stage : (kt / 2) % 2]
                                             [(column + (lane >> 2)) * 4 +
                                              (S::step == 256 ? 0 : (kt & 1) * 2) + ki];
            };
            if (wn * S::warp_columns < columns) load_b(0, 0);
            unsigned a[2][4], as[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int base = S::gate ? wm * 16 + m * 32 : wm * 32 + m * 16;
                const int row  = base + (lane & 7) + ((lane >> 3 & 1) * 8),
                          col  = ki * 32 + (lane >> 4) * 16;
                common::ldmatrix_x4(
                    a[m][0], a[m][1], a[m][2], a[m][3],
                    common::smem_addr(tile.weights[stage] + tma_swizzle_nvfp4<S::step>(row, col)));
                const int sr = base + ((lane & 1) << 3) + (lane >> 2);
                if constexpr (S::cache) {
                    const int physical =
                        kt + rotation >= steps ? kt + rotation - steps : kt + rotation;
                    as[m] = tile.recovery[sequence & 1]
                                .scales[csf_pair::scale_word(sr, physical * (S::step / 64) + ki)];
                } else
                    as[m] = tile.recovery[stage].scales[ki * 64 + sr];
            }
#pragma unroll
            for (int n = 0; n < S::atoms; ++n) {
                if (n + 1 < S::atoms && (wn * S::warp_columns + (n + 1) * 8 < columns))
                    load_b(n + 1, (n + 1) & 1);
                if (wn * S::warp_columns + n * 8 < columns) {
#pragma unroll
                    for (int m = 0; m < 2; ++m)
                        common::mma_nvfp4_e4m3(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                               acc[m][n][3], a[m][0], a[m][1], a[m][2], a[m][3],
                                               pb0[n & 1], pb1[n & 1], as[m], pbs[n & 1]);
                }
            }
        }
        // Every consumer releases its shared reads before the producer can reuse the stage.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        common::cta_mbarrier_arrive(&tile.empty[stage]);
    }
}

template <class S, int StaticK>
__global__ __launch_bounds__(S::threads, S::min_blocks) void contract(
    const __grid_constant__ Maps maps, ExpertMatrixDeviceView bank,
    const __grid_constant__ ExpertActivationCalibration calibration, GroupedRoutingBuffers grp,
    std::uint8_t* product, std::uint8_t* scales, float* sum, float limit, int hidden,
    int intermediate, int code_pitch, float input_divisor) {
    if constexpr (StaticK && S::gate) hidden = StaticK;
    if constexpr (StaticK && !S::gate) intermediate = StaticK;
    const int jobs = grp.select_jobs();
    if (!jobs) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = (tid - S::producer_threads) / 32,
              wm = warp % 2, wn = warp / 2;
    extern __shared__ __align__(1024) std::uint8_t workspace[];
    auto& s = *reinterpret_cast<Shared<S>*>(workspace);
    if (!tid) {
#pragma unroll
        for (int slot = 0; slot < S::stages; ++slot) {
            common::cta_mbarrier_init(s.full + slot, S::cache ? 32 : S::producer_threads);
            common::cta_mbarrier_init(s.empty + slot, S::consumer_threads);
            if constexpr (S::cache) {
                common::cta_mbarrier_init(s.scale_full + slot, 32);
                common::cta_mbarrier_init(s.scale_empty + slot, S::consumer_threads);
            }
        }
        if constexpr (!S::gate) {
            common::cta_mbarrier_init(s.destinations_empty, S::consumer_threads);
            common::cta_mbarrier_init(s.destinations_empty + 1, S::consumer_threads);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    const int rows     = (S::gate ? intermediate : hidden) / S::features;
    const int window   = S::gate ? rows : min(8, rows);
    const int k_tiles  = (S::gate ? hidden : intermediate) / S::step;
    const int rotation = (int(blockIdx.x) % (k_tiles / 2)) * 2;
    auto run           = [&]<int Role>() {
        int sequence = 0;
        for (int task = blockIdx.x; task < jobs * rows; task += gridDim.x) {
            const int job    = S::gate ? task / rows : task / window % jobs,
                      expert = grp.job_experts[job];
            const int count = grp.counts[expert];

            const int start = grp.job_starts[job], first = start - grp.offsets[expert];
            const auto phys = resolve_physical_slot(bank, expert);

            const int row0 =
                (S::gate ? task % rows : task % window + task / (jobs * window) * window) *
                S::features;
            if (phys >= bank.physical_count) {
                if constexpr (Role == 2 && S::gate) {
                    const int cols = min(S::cache ? 4 * S::columns : S::columns, count - first);
                    for (int j = tid - S::producer_threads; j < cols * 2;
                         j += S::consumer_threads) {
                        const int off = (start + j / 2) * (intermediate / 16) + row0 / 16 + j % 2;
                        reinterpret_cast<uint2*>(product)[off] = uint2{};
                        scales[off]                            = 0;
                    }
                }
                continue;
            }
            const int slot = sequence & 1, phase = (sequence / 2) & 1;
            if constexpr (Role == 0) {
                common::cta_mbarrier_wait(s.scale_empty + slot, 1 ^ phase);
                const auto view = common::csf32_dev::expert_csf_view(bank.csf, phys);
                restore<S>(s.recovery[slot], view, row0, intermediate, (S::step / 64) * k_tiles);
                __syncwarp();
                common::cta_mbarrier_arrive(s.scale_full + slot);
            } else {
                if constexpr (S::cache && Role == 2)
                    common::cta_mbarrier_wait(s.scale_full + slot, phase);
                for (int nTile = 0; nTile < (S::cache && S::gate ? 4 : 1); ++nTile) {
                    const int begin   = start + nTile * S::columns;
                    const int columns = min(S::columns, count - first - nTile * S::columns);
                    if (columns <= 0) break;
                    if constexpr (Role == 1) {
                        if constexpr (!S::gate) {
                            // Metadata lives through the epilogue, beyond the
                            // release of the final K-stage operands.
                            common::cta_mbarrier_wait(s.destinations_empty + slot, 1 ^ phase);
                            constexpr int decoders = S::cache ? 32 : 0;
                            for (int c = tid - decoders; c < columns;
                                 c += S::producer_threads - decoders) {
                                s.destinations[slot][c] = {grp.sorted_tokens[begin + c],
                                                           grp.sorted_weights[begin + c]};
                            }
                        }
                        Csf32ScaleView view{};
                        if constexpr (!S::cache)
                            view = common::csf32_dev::expert_csf_view(bank.csf, phys);
                        produce<S>(s, maps, int(phys) * code_pitch + row0, row0, begin, rotation,
                                   k_tiles, intermediate, sequence, view);
                    } else {
                        float acc[2][S::atoms][4]{};
                        consume<S>(s, columns, acc, sequence, k_tiles, rotation);
                        const float multiplier =
                            bank.matrix_scales[std::uint64_t(phys) * bank.matrix_scale_stride];
                        const float divisor =
                            S::gate
                                ? resolve_gate_up_input_divisor(input_divisor, calibration, expert)
                                : resolve_activation_divisor(calibration, true, expert);
                        const float product_divisor =
                            resolve_activation_divisor(calibration, true, expert);
#pragma unroll
                        for (int n = 0; n < S::atoms; ++n) {
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const int c = wn * S::warp_columns + n * 8 + (lane & 3) * 2 + j;
                                if constexpr (S::gate) {
                                    const float alpha = __fdividef(multiplier, divisor);
                                    auto eval         = [&](int idx) {
                                        const float g = fminf(acc[0][n][idx] * alpha, limit);
                                        const float u =
                                            fmaxf(-limit, fminf(acc[1][n][idx] * alpha, limit));
                                        return g * common::rcp_approx_ftz(1.F + __expf(-g)) * u;
                                    };
                                    store_group(eval(j), eval(j + 2), product_divisor, product,
                                                scales, intermediate, c < columns ? begin + c : -1,
                                                row0 + wm * 16);
                                } else if (c < columns) {
                                    const auto dest = s.destinations[slot][c];
                                    auto* dst = sum + std::int64_t(dest.token) * hidden;
                                    const float coeff =
                                        Nvfp4RouteScale(divisor, multiplier, true)(dest.weight);
#pragma unroll
                                    for (int m = 0; m < 2; ++m)
#pragma unroll
                                        for (int v = 0; v < 2; ++v)
                                            atomicAdd(dst + row0 + wm * 32 + m * 16 + (lane >> 2) +
                                                          v * 8,
                                                      acc[m][n][j + 2 * v] * coeff);
                                }
                            }
                        }
                    }
                }
                if constexpr (!S::gate && Role == 2)
                    common::cta_mbarrier_arrive(s.destinations_empty + slot);
                if constexpr (S::cache && Role == 2)
                    common::cta_mbarrier_arrive(s.scale_empty + slot);
            }
            ++sequence;
        }
    };
    if constexpr (S::cache) {
        if (tid < 32) {
            run.template operator()<0>();
            return;
        }
    }
    if (tid < S::producer_threads)
        run.template operator()<1>();
    else
        run.template operator()<2>();
}

template <bool Gate>
void launch(const RoutedMoeSpec& spec, const MoeExpertsView& experts, const Nvfp4MoeScratch& sc,
            ExpertTiles tiles, int tokens, int sms, int dev, cudaStream_t stream) {
    const int h = spec.ffn.hidden, i = spec.ffn.intermediate, k = Gate ? h : i;
    const auto& bank = Gate ? experts.bank.gate_up : experts.bank.down;
    const int pitch  = static_cast<int>(bank.code_stride / (k / 2));
    const auto a     = std::uint64_t(tokens) * spec.top_k;
    const auto no    = CU_TENSOR_MAP_L2_PROMOTION_NONE;
    const auto run   = [&]<int Bucket, int Columns, bool Cache = false>() {
        if (tokens <= tiles.upper[Bucket - 1]) return;
        using S             = Shape<Gate, Columns, Cache>;
        constexpr int bytes = S::step / 2;
        const auto sw       = bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
        const auto maps =
            Maps{make_nvfp4_tma_map(bank.codes, k / 2, std::uint64_t(bank.physical_count) * pitch,
                                      bytes, S::features, sw, no),
                 make_nvfp4_tma_map(Gate ? sc.gathered_codes : sc.mid_codes, k / 2, a, bytes,
                                    Columns, sw, no),
                 make_nvfp4_tma_map(Gate ? sc.gathered_scales : sc.mid_scales, k / 16, a, 16,
                                    Columns, CU_TENSOR_MAP_SWIZZLE_NONE, no)};
        auto grp              = sc.grp;
        if (grp.bucket >= 0) { grp.bucket = Bucket; }
        const auto issue = [&]<int StaticK = 0>() {
            constexpr auto kernel = contract<S, StaticK>;
            const int smem        = common::prepare_shared<sizeof(Shared<S>), kernel, true>(dev);
            kernel<<<S::min_blocks * sms, S::threads, smem, stream>>>(
                maps, bank, experts.calibration, grp, sc.mid_codes, sc.mid_scales, sc.routed_sum,
                spec.ffn.activation.clamp_limit, h, i, pitch, 0.F);
        };
        if constexpr (Cache && Columns <= 64) {
            issue.template operator()<1024>();
        } else if constexpr (Columns <= 64) {
            constexpr int depth = Gate ? 4096 : 2048;
            if (k == depth)
                issue.template operator()<depth>();
            else
                issue();
        } else {
            issue();
        }
        CUDA_CHECK(cudaGetLastError());
    };
    // At K=1024 a complete down scale panel fits alongside both TMA
    // stages. Four consumer warps suffice for the short column buckets.
    if (!Gate && k == 1024) {
        run.template operator()<1, 16, true>();
        run.template operator()<2, 64, true>();
    } else {
        run.template operator()<1, 16>();
        run.template operator()<2, 64>();
    }
    if constexpr (!Gate) {
        if (k <= Shape<false, 128, true>::max_k && k >= h / 2)
            run.template operator()<3, 128, true>();
        else
            run.template operator()<3, 128>();
    } else
        run.template operator()<3, 128>();
    if constexpr (Gate) run.template operator()<5, 256, true>();
}

} // namespace compressed

bool matrix_tma_affine(const ExpertMatrixDeviceView& mat, int k_dim) noexcept {
    if (mat.codes == nullptr || mat.offsets != nullptr || mat.physical_count == 0U) { return false; }
    const std::size_t code_str = static_cast<std::size_t>(k_dim >> 1);
    if ((mat.code_stride % code_str) != 0U) { return false; }
    if ((reinterpret_cast<std::uintptr_t>(mat.codes) & 15U) != 0U) { return false; }
    const std::uint64_t code_rows =
        static_cast<std::uint64_t>(mat.physical_count) * (mat.code_stride / code_str);
    if (code_rows > static_cast<std::uint64_t>(INT_MAX)) { return false; }
    if (mat.layout != QuantLayout::Csf32) {
        if (mat.scales == nullptr || (mat.scale_stride & 15U) != 0U) { return false; }
        if ((reinterpret_cast<std::uintptr_t>(mat.scales) & 15U) != 0U) { return false; }
        const std::uint64_t s_rows =
            static_cast<std::uint64_t>(mat.physical_count) * (mat.scale_stride / 16U);
        if (s_rows > static_cast<std::uint64_t>(INT_MAX)) { return false; }
    }
    return true;
}

} // namespace

int select_nvfp4_tma_cols(const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                          std::int32_t preq_scale_tile_tokens, std::int32_t tokens,
                          bool use_atomic, int tma_min_avg_load, bool dynamic) noexcept {
    if (!use_atomic || preq_scale_tile_tokens != 0 || tma_min_avg_load <= 0) { return 0; }
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    if (H < 128 || I < 128 || (H % 128) != 0 || (I % 128) != 0) { return 0; }
    if (!matrix_tma_affine(bank.gate_up, H)) { return 0; }
    if (!matrix_tma_affine(bank.down, I)) { return 0; }
    if (dynamic) {
        if (tokens > 2 && bank.gate_up.layout == QuantLayout::Csf32 &&
            bank.down.layout == QuantLayout::Csf32 && bank.gate_up.format == QType::NVFP4_MUL &&
            bank.down.format == QType::NVFP4_MUL && H % 512 == 0 && I % 512 == 0 &&
            H <= compressed::Shape<true, 256, true>::max_k &&
            spec.ffn.activation.kind == MoeActivationKind::ClampedSwiGlu)
            return 256;
        return tokens > 64 ? 128 : 0;
    }
    const bool any_csf =
        (bank.gate_up.layout == QuantLayout::Csf32) || (bank.down.layout == QuantLayout::Csf32);
    const std::int64_t avg_load =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / std::max<std::int32_t>(1, spec.experts);
    if (any_csf) { return (avg_load >= 24) ? 128 : 0; }
    if (avg_load < tma_min_avg_load) { return 0; }
    if (avg_load >= 48) { return 128; }
    if (avg_load >= 24) { return 64; }
    return 32;
}

void launch_nvfp4_tma_grouped_pair(const std::uint8_t* in_codes, const std::uint8_t* in_scales,
                                   std::int32_t in_scale_stride, float in_quant_div,
                                   std::int32_t mid_scale_stride, std::int32_t tokens,
                                   const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                                   const Nvfp4MoeScratch& scratch, ExpertTiles tiles,
                                   int tma_cols, int sm_count,
                                   std::size_t l2_bytes, int dev, cudaStream_t stream,
                                   bool routed_sum_zeroed) {
    const std::int32_t H            = spec.ffn.hidden;
    const std::int32_t I            = spec.ffn.intermediate;
    const std::int32_t total_assign = tokens * spec.top_k;
    const int eff_cols              = (tma_cols == 32) ? 32 : ((tma_cols == 64) ? 64 : 128);
    const int max_jobs = scratch.grp.bucket >= 0 ? total_assign / 64
                              : std::min(total_assign, spec.experts) + total_assign / eff_cols;

    const auto& gu_bank = experts.bank.gate_up;
    const auto& dn_bank = experts.bank.down;
    const bool gu_mul   = (spec.ffn.gate_up_qtype == QType::NVFP4_MUL);
    const bool dn_mul   = (spec.ffn.down_qtype == QType::NVFP4_MUL);
    const bool gu_csf   = (gu_bank.layout == QuantLayout::Csf32);
    const bool dn_csf   = (dn_bank.layout == QuantLayout::Csf32);
    const CUtensorMapL2promotion w_l2_promo =
        (l2_bytes > (32ULL << 20)) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                   : CU_TENSOR_MAP_L2_PROMOTION_NONE;

    const auto g_scale_stride = static_cast<int>(common::nvfp4_sorted_scale_stride(H));
    const bool gather         = !per_assignment_input(experts.calibration);
    auto dense                = scratch.grp;
    if (tma_cols == 256) {
        auto all   = scratch.grp;
        all.bucket = -1;
        prepare_nvfp4_tma_rows<<<std::min(total_assign, 256), 256, 0, stream>>>(
            nullptr, nullptr, in_scale_stride, all, scratch.gathered_codes, scratch.gathered_scales,
            g_scale_stride, H, scratch.mid_codes, scratch.mid_scales, mid_scale_stride, I,
            total_assign, 256);
        CUDA_CHECK(cudaGetLastError());
        compressed::launch<true>(spec, experts, scratch, tiles, tokens, sm_count, dev, stream);
        compressed::launch<false>(spec, experts, scratch, tiles, tokens, sm_count, dev, stream);
        if (tokens <= tiles.upper[kDenseBucket - 2]) return;
        // The cached gate covers four 256-column panels per job. Run
        // the regular gate on shorter dense jobs. For Down merge both
        // sets into one interleaved queue of 128-column jobs.
        dense.bucket = kDenseBucket - 1;
        tiles.upper[kDenseBucket - 1] = tokens;
    } else {
        const int blocks = std::min(total_assign, gather ? std::max(sm_count * 16, 64) : eff_cols);
        prepare_nvfp4_tma_rows<<<blocks, 256, 0, stream>>>(
            gather ? in_codes : nullptr, gather ? in_scales : nullptr, in_scale_stride, scratch.grp,
            scratch.gathered_codes, scratch.gathered_scales, g_scale_stride, H, scratch.mid_codes,
            scratch.mid_scales, mid_scale_stride, I, total_assign, eff_cols);
        CUDA_CHECK(cudaGetLastError());
    }

    // TMA zero-fills past the allocation even when the first box is taller than it.
    const auto x_rows = static_cast<std::uint64_t>(total_assign);
    const std::int64_t avg_load =
        static_cast<std::int64_t>(total_assign) / std::max<std::int32_t>(1, spec.experts);

    // 1. GateUp Pure TMA
    {
        const bool gu_k256 =
            (eff_cols == 128) && !gu_csf && ((H % 256) == 0) && ((I % 64) == 0);
        const int gu_kstep = gu_k256 ? 256 : 128;
        const int gu_feat  = (eff_cols <= 64 || gu_k256) ? 64 : 128;
        const std::uint32_t gu_cbytes = static_cast<std::uint32_t>(gu_kstep / 2);
        const std::uint32_t gu_sbox   = static_cast<std::uint32_t>((gu_kstep / 64) * 32);
        const auto gu_swz =
            gu_k256 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
        const int gu_row_stride = static_cast<int>(gu_bank.code_stride / (H >> 1));
        const std::uint64_t gu_code_rows =
            static_cast<std::uint64_t>(gu_bank.physical_count) * gu_row_stride;
        Nvfp4TmaMaps gu_maps{};
        gu_maps.weights = make_nvfp4_tma_map(
            gu_bank.codes, static_cast<std::uint64_t>(H >> 1), gu_code_rows, gu_cbytes,
            static_cast<std::uint32_t>(gu_feat), gu_swz, w_l2_promo);
        gu_maps.x_codes = make_nvfp4_tma_map(
            scratch.gathered_codes, static_cast<std::uint64_t>(H >> 1), x_rows, gu_cbytes,
            static_cast<std::uint32_t>(eff_cols), gu_swz, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        gu_maps.x_scales = make_nvfp4_tma_map(
            scratch.gathered_scales, static_cast<std::uint64_t>(g_scale_stride), x_rows, 16U,
            static_cast<std::uint32_t>(eff_cols), CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_NONE);
        if (!gu_csf) {
            const std::uint64_t gu_scale_rows =
                static_cast<std::uint64_t>(gu_bank.physical_count) * (gu_bank.scale_stride / 16U);
            gu_maps.weight_scales = make_nvfp4_tma_map(
                gu_bank.scales, 16U, gu_scale_rows, 16U, gu_sbox, CU_TENSOR_MAP_SWIZZLE_NONE,
                w_l2_promo);
        }

        const int gu_tasks  = std::max(1, max_jobs * (I / gu_feat));
        const bool use_pers = (eff_cols == 128) && (((H / gu_kstep) & 1) == 0) && (avg_load >= 64) && scratch.grp.bucket < 0;

        // A packet divisor overrides a uniform input calibration only.
        // Bind it once so the consumer need not keep two alternatives live
        // across the contraction.
        auto calibration = experts.calibration;
        if (calibration.gate_up_count <= 1 && in_quant_div > 0.F) {
            calibration.gate_up_scales = nullptr;
            calibration.gate_up_count  = 0;
            calibration.gate_up_scalar = in_quant_div;
        }
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            using ActT = decltype(act);
            auto run_gu = [&]<bool IsCsf, int TC, int F, int RW, int TW, int Stg, bool Pers,
                              int KStep, int MinB>() {
                using S = Nvfp4TmaSmem<true, IsCsf, TC, F, RW, TW, Stg, KStep>;
                constexpr auto kGu =
                    nvfp4_tma_grouped_kernel<true, IsCsf, TC, F, RW, TW, Stg, Pers, KStep, MinB,
                                             ActT>;
                const int smem   = common::prepare_shared<sizeof(S), kGu, true>(dev);
                const int blocks = Pers ? std::min((gu_tasks + 1) / 2, sm_count) : gu_tasks;
                kGu<<<std::max(blocks, 1), S::kTotalThr, smem, stream>>>(
                    gu_maps, gu_bank, calibration, dense, act,
                    scratch.mid_codes, scratch.mid_scales, mid_scale_stride, nullptr, gu_mul, H, I,
                    0, gu_row_stride);
            };
            if (eff_cols == 32) {
                run_gu.template operator()<false, 32, 64, 2, 1, 2, false, 128, 2>();
            } else if (eff_cols == 64) {
                run_gu.template operator()<false, 64, 64, 2, 2, 3, false, 128, 1>();
            } else if (gu_csf) {
                if (use_pers) { run_gu.template operator()<true, 128, 128, 4, 2, 3, true, 128, 1>(); }
                else { run_gu.template operator()<true, 128, 128, 4, 2, 3, false, 128, 1>(); }
            } else if (gu_k256) {
                if (use_pers) { run_gu.template operator()<false, 128, 64, 2, 4, 2, true, 256, 1>(); }
                else { run_gu.template operator()<false, 128, 64, 2, 4, 2, false, 256, 1>(); }
            } else {
                if (use_pers) { run_gu.template operator()<false, 128, 128, 4, 2, 3, true, 128, 1>(); }
                else { run_gu.template operator()<false, 128, 128, 4, 2, 3, false, 128, 1>(); }
            }
        });
        CUDA_CHECK(cudaGetLastError());
    }

    // 1.5 Zero routed_sum only if quantize_input didn't already fuse the zeroing.
    if (!routed_sum_zeroed) {
        launch_zero_fp32_buffer(scratch.routed_sum, static_cast<std::size_t>(tokens) * H, stream);
    }

    // 2. Down Pure TMA
    {
        const bool dn_k256            = (eff_cols == 128) && !dn_csf && ((I % 256) == 0);
        const int dn_kstep            = dn_k256 ? 256 : 128;
        const std::uint32_t dn_cbytes = static_cast<std::uint32_t>(dn_kstep / 2);
        const std::uint32_t dn_sbox   = static_cast<std::uint32_t>((dn_kstep / 64) * 32);
        const auto dn_swz =
            dn_k256 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
        const int dn_feat       = 128;
        const int dn_r_tiles    = (H + dn_feat - 1) / dn_feat;
        const std::size_t sum_b = static_cast<std::size_t>(tokens) * H * sizeof(float);
        int dn_row_win          = 0;
        if (l2_bytes > 0 && sum_b > (l2_bytes / 2U)) {
            const std::size_t tile_b = static_cast<std::size_t>(tokens) * dn_feat * sizeof(float);
            const std::size_t target = std::max<std::size_t>(l2_bytes / 4U, tile_b);
            dn_row_win = std::clamp(static_cast<int>(target / std::max<std::size_t>(tile_b, 1U)),
                                    1, dn_r_tiles);
        }
        const int dn_row_stride = static_cast<int>(dn_bank.code_stride / (I >> 1));
        const std::uint64_t dn_code_rows =
            static_cast<std::uint64_t>(dn_bank.physical_count) * dn_row_stride;

        Nvfp4TmaMaps dn_maps{};
        dn_maps.weights = make_nvfp4_tma_map(
            dn_bank.codes, static_cast<std::uint64_t>(I >> 1), dn_code_rows, dn_cbytes,
            static_cast<std::uint32_t>(dn_feat), dn_swz, w_l2_promo);
        dn_maps.x_codes = make_nvfp4_tma_map(
            scratch.mid_codes, static_cast<std::uint64_t>(I >> 1), x_rows, dn_cbytes,
            static_cast<std::uint32_t>(eff_cols), dn_swz, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        dn_maps.x_scales = make_nvfp4_tma_map(
            scratch.mid_scales, static_cast<std::uint64_t>(mid_scale_stride), x_rows, 16U,
            static_cast<std::uint32_t>(eff_cols), CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_NONE);
        if (!dn_csf) {
            const std::uint64_t dn_scale_rows =
                static_cast<std::uint64_t>(dn_bank.physical_count) * (dn_bank.scale_stride / 16U);
            dn_maps.weight_scales = make_nvfp4_tma_map(
                dn_bank.scales, 16U, dn_scale_rows, 16U, dn_sbox, CU_TENSOR_MAP_SWIZZLE_NONE,
                w_l2_promo);
        }
        // Visit adjacent experts at the same column before moving on to
        // the next column. Keep the destination rows hot for all top-k adds.
        if (scratch.grp.bucket >= 0 && tokens > eff_cols) {
            launch_expert_tiles(scratch.grp, spec.experts, tiles, stream, true);
            dn_row_win = std::min(4, dn_r_tiles);
        }
        const int dn_tasks = std::max(1, max_jobs * (H / dn_feat));
        const bool dn_pers =
            (eff_cols == 128) && (dn_row_win == 0 || dn_row_win >= dn_r_tiles) &&
            (((I / dn_kstep) & 1) == 0) && (avg_load >= 64) && scratch.grp.bucket < 0;

        auto run_dn = [&]<bool IsCsf, int TC, int F, int RW, int TW, int Stg, bool Pers, int KStep,
                          int MinB>() {
            using S = Nvfp4TmaSmem<false, IsCsf, TC, F, RW, TW, Stg, KStep>;
            constexpr auto kDn =
                nvfp4_tma_grouped_kernel<false, IsCsf, TC, F, RW, TW, Stg, Pers, KStep, MinB,
                                         SwiGluAct>;
            const int smem   = common::prepare_shared<sizeof(S), kDn, true>(dev);
            const int blocks = Pers ? std::min((dn_tasks + 1) / 2, sm_count) : dn_tasks;
            kDn<<<std::max(blocks, 1), S::kTotalThr, smem, stream>>>(
                dn_maps, dn_bank, experts.calibration, dense, SwiGluAct{}, nullptr,
                nullptr, mid_scale_stride, scratch.routed_sum, dn_mul, H, I, dn_row_win,
                dn_row_stride);
        };
        if (eff_cols == 32) {
            run_dn.template operator()<false, 32, 128, 4, 1, 2, false, 128, 2>();
        } else if (eff_cols == 64) {
            run_dn.template operator()<false, 64, 128, 4, 2, 3, false, 128, 1>();
        } else if (dn_csf) {
            if (dn_pers) { run_dn.template operator()<true, 128, 128, 2, 4, 4, true, 128, 1>(); }
            else { run_dn.template operator()<true, 128, 128, 2, 4, 4, false, 128, 1>(); }
        } else if (dn_k256) {
            if (dn_pers) { run_dn.template operator()<false, 128, 128, 4, 2, 2, true, 256, 1>(); }
            else { run_dn.template operator()<false, 128, 128, 4, 2, 2, false, 256, 1>(); }
        } else {
            if (dn_pers) { run_dn.template operator()<false, 128, 128, 2, 4, 4, true, 128, 1>(); }
            else { run_dn.template operator()<false, 128, 128, 2, 4, 4, false, 128, 1>(); }
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::moe
