#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/q8/q8_a16_tma.cuh"

#include <type_traits>

namespace ninfer::ops::sm12x::q8 {

// 128x128 output tiles with token-tail predication, K32 computation, and three raw stages.
// K is a multiple of 32; incomplete final three-stage cycles consume only live slots.
// Stored Q8 codes and FP16 scales are consumed without packing or global scratch.
template <int RasterRows, int StaticK, bool BiasedDecode = false>
struct Q8A16TmaK32Schedule {
    static constexpr int kBlockRows = 128, kBlockTokens = 128, kBlockK = 32;
    static constexpr int kWarpRows = 64, kWarpTokens = 32;
    static constexpr int kWarpGridRows = 2, kWarpGridTokens = 4;
    static constexpr int kThreads = 256, kMinBlocksPerSm = 2, kStages = 3;
    static constexpr int kMmaRows = 4, kMmaTokens = 4, kMmaKSteps = 2;
    static constexpr int kRasterRows = RasterRows, kStaticK = StaticK;
    static constexpr bool kBiasedDecode  = BiasedDecode;
    static constexpr bool kPrefetchCodes = false;
    static constexpr int kCodeGroup = 1, kCodeStages = 3, kLookahead = 0;
    static constexpr int kSharedBytes = 45 * 1024;
    static_assert(RasterRows >= 0 && (StaticK == 0 || (StaticK >= 96 && StaticK % 32 == 0)));
};

// Group raw-code transfers independently of the three K32 activation stages.
// One K128 code tile retains two resident CTAs while amortizing TMA requests.
template <int RasterRows, int StaticK, bool BiasedDecode = false, int CodeGroup = 4,
          int CodeStages = 1, int Lookahead = 4>
struct Q8A16TmaK32PrefetchSchedule : Q8A16TmaK32Schedule<RasterRows, StaticK, BiasedDecode> {
    static_assert(CodeGroup == 1 || CodeGroup == 2 || CodeGroup == 4);
    static_assert(CodeStages >= 1 && CodeStages <= 3 && Lookahead > 0);
    static_assert(StaticK == 0 ||
                  (StaticK % (32 * CodeGroup) == 0 && StaticK / (32 * CodeGroup) >= CodeStages));
    static constexpr bool kPrefetchCodes = true;
    static constexpr int kCodeGroup = CodeGroup, kCodeStages = CodeStages, kLookahead = Lookahead;
    static constexpr int kSharedBytes =
        ((128 * 32 * 2 + 3 * 128 * 32 * 2 + CodeStages * 128 * 32 * CodeGroup + 24 +
          CodeStages * 8 + 1023) /
         1024) *
        1024;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <class Cfg>
struct Q8A16TmaK32Storage {
    alignas(1024) __nv_bfloat16 weights[Cfg::kBlockRows * 32];
    alignas(1024) __nv_bfloat16 activations[3][Cfg::kBlockTokens * 32];
    alignas(128) std::uint8_t codes[3][Cfg::kBlockRows * 32];
    alignas(8) std::uint64_t ready[3];
    int tile_m0;
    int tile_n0;
    int partial_slot;
};

template <class Cfg>
struct Q8A16TmaK32PrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[Cfg::kBlockRows * 32];
    alignas(1024) __nv_bfloat16 activations[3][Cfg::kBlockTokens * 32];
    alignas(128) std::uint8_t codes[Cfg::kCodeStages][Cfg::kBlockRows * 32 * Cfg::kCodeGroup];
    alignas(8) std::uint64_t ready[3], codes_ready[Cfg::kCodeStages];
    int tile_m0;
    int tile_n0;
    int partial_slot;
};

// 64-byte TMA swizzling uses address bits [8:7] to permute 16-byte chunks.
// Each BF16 row is 64 bytes; two rows form one 128-byte swizzle row.
__device__ __forceinline__ int q8_tma_swizzle_k32(int row, int column) {
    return column ^ (((row >> 1) & 3) << 3);
}

template <class Cfg, bool Full, class Output, class Epilogue, class RowPolicy,
          common::SplitKMode SplitMode = common::SplitKMode::None>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q8_a16_tma_k32_kernel(
    const __grid_constant__ Q8LinearOperands operands,
    const __grid_constant__ Q8A16TmaDescriptors maps,
    const __grid_constant__ RuntimeTileSchedule sched, const __grid_constant__ Output output,
    const __grid_constant__ Epilogue epilogue, float* __restrict__ split_partials = nullptr) {
    const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tw.valid) { return; }

    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int kOutputRowsPerCta = RowPolicy::kOutputRowsPerCta;
    const RowPolicy row_policy{};

    using Storage = std::conditional_t<Cfg::kPrefetchCodes, Q8A16TmaK32PrefetchStorage<Cfg>,
                                       Q8A16TmaK32Storage<Cfg>>;
    static_assert(sizeof(Storage) == Cfg::kSharedBytes);
    extern __shared__ __align__(1024) unsigned char scratch[];
    auto& storage = *reinterpret_cast<Storage*>(scratch);
    auto& As      = storage.weights;
    auto& Bs      = storage.activations;
    auto& Cr      = storage.codes;

    const int tid          = static_cast<int>(threadIdx.x);
    constexpr int g_step   = Cfg::kPrefetchCodes ? Cfg::kCodeGroup : 1;
    const int k_tile_begin = tw.k_tile_begin * g_step;
    const int nkt          = (tw.k_tile_end - tw.k_tile_begin) * g_step;

    // Pack the 2 FP16 row scales per pipeline slot into one 32-bit register (0 SMEM LDS in
    // dequant_w, 0 warp divergence) while keeping peak live registers <= 128 at 2 CTAs/SM.
    constexpr int kChunksPerRow = BK / 8;
    const int k_full            = Cfg::kStaticK > 0 ? Cfg::kStaticK : operands.k;
    const int init_m0           = tw.tile_m * kOutputRowsPerCta;
    const int init_n0           = tw.tile_n * BN;
    const int row0_global       = row_policy.weight_row(init_m0, tid / kChunksPerRow, operands.rows);
    const std::uint8_t* scale_p0 =
        operands.scales + (std::int64_t(row0_global) * (k_full / 32) + k_tile_begin) * 2;
    const std::int64_t row64_stride = static_cast<std::int64_t>(k_full) << 2;

    if (tid == 0) {
        storage.tile_m0      = init_m0;
        storage.tile_n0      = init_n0;
        storage.partial_slot =
            (SplitMode == common::SplitKMode::Uniform || tw.is_split_partial) ? tw.partial_slot
                                                                              : -1;
#pragma unroll
        for (int stage = 0; stage < Cfg::kStages; ++stage)
            common::cta_mbarrier_init(&storage.ready[stage], 1);
        if constexpr (Cfg::kPrefetchCodes)
            for (int stage = 0; stage < Cfg::kCodeStages; ++stage)
                common::cta_mbarrier_init(&storage.codes_ready[stage], 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    auto issue = [&](int stage, int kt) {
        if (tid == 0) {
            constexpr int bytes = BN * BK * 2 + (Cfg::kPrefetchCodes ? 0 : BM * BK);
            auto* barrier       = &storage.ready[stage];
            common::cta_mbarrier_arrive_expect_tx(barrier, bytes);
            common::tma_load_2d(Bs[stage], &maps.x, (k_tile_begin + kt) * BK, init_n0, barrier);
            if constexpr (!Cfg::kPrefetchCodes) {
#pragma unroll
                for (int panel = 0; panel < BM / RowPolicy::kTmaRowsPerPanel; ++panel) {
                    constexpr int rows = RowPolicy::kTmaRowsPerPanel;
                    common::tma_load_2d(Cr[stage] + panel * rows * BK, &maps.codes,
                                        (k_tile_begin + kt) * BK,
                                        row_policy.weight_row(init_m0, panel * rows, operands.rows),
                                        barrier);
                }
            }
        }
    };

    const auto prefetch_codes = [&](int group) {
        if constexpr (Cfg::kPrefetchCodes) {
            if (tid == 0 && group < nkt / g_step) {
#pragma unroll
                for (int panel = 0; panel < BM / RowPolicy::kTmaRowsPerPanel; ++panel)
                    asm volatile(
                        "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                            &maps.codes),
                        "r"((k_tile_begin + group * Cfg::kCodeGroup) * BK),
                        "r"(row_policy.weight_row(init_m0, panel * RowPolicy::kTmaRowsPerPanel,
                                                  operands.rows))
                        : "memory");
            }
        }
    };
    const auto issue_codes = [&](int stage, int group) {
        if constexpr (Cfg::kPrefetchCodes) {
            prefetch_codes(group + Cfg::kLookahead);
            if (tid == 0) {
                auto* barrier = &storage.codes_ready[stage];
                common::cta_mbarrier_arrive_expect_tx(barrier, BM * BK * Cfg::kCodeGroup);
#pragma unroll
                for (int panel = 0; panel < BM / RowPolicy::kTmaRowsPerPanel; ++panel) {
                    constexpr int rows = RowPolicy::kTmaRowsPerPanel;
                    common::tma_load_2d(Cr[stage] + panel * rows * BK * Cfg::kCodeGroup,
                                        &maps.codes, (k_tile_begin + group * Cfg::kCodeGroup) * BK,
                                        row_policy.weight_row(init_m0, panel * rows, operands.rows),
                                        barrier);
                }
            }
        }
    };

    std::uint32_t scale_packed[3];
    auto stage_scales = [&]<int Slot>(int kt) {
        const std::uint32_t s0 = common::load_ldg<std::uint16_t>(scale_p0 + kt * 2);
        const std::uint32_t s1 = common::load_ldg<std::uint16_t>(scale_p0 + row64_stride + kt * 2);
        scale_packed[Slot]     = s0 | (s1 << 16);
    };
    auto dequant_w = [&]<int Slot>(int kt) {
        const std::uint32_t sp = scale_packed[Slot];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int item     = tid + v * Cfg::kThreads;
            const int row      = item / kChunksPerRow;
            const int col      = (item - row * kChunksPerRow) * 8;
            const uint2 packed = [&] {
                if constexpr (Cfg::kPrefetchCodes)
                    return *reinterpret_cast<const uint2*>(
                        &Cr[(kt / Cfg::kCodeGroup) % Cfg::kCodeStages]
                           [row * BK * Cfg::kCodeGroup + (kt % Cfg::kCodeGroup) * BK + col]);
                else
                    return *reinterpret_cast<const uint2*>(&Cr[Slot][row * BK + col]);
            }();
            const std::uint16_t sb =
                static_cast<std::uint16_t>(v == 0 ? (sp & 0xffffu) : (sp >> 16));
            common::store_vec(&As[row * BK + q8_tma_swizzle_k32(row, col)],
                              q8_tma_decode_eight<Cfg::kBiasedDecode>(packed, sb));
        }
    };

    if (0 < nkt) {
        stage_scales.template operator()<0>(0);
        issue(0, 0);
    }
    if (1 < nkt) {
        stage_scales.template operator()<1>(1);
        issue(1, 1);
    }
    if (2 < nkt) {
        stage_scales.template operator()<2>(2);
        issue(2, 2);
    }
    if constexpr (Cfg::kPrefetchCodes) {
        for (int group = 0; group < Cfg::kLookahead; ++group) prefetch_codes(group);
        for (int stage = 0; stage < Cfg::kCodeStages; ++stage)
            if (stage < nkt / g_step) issue_codes(stage, stage);
    }

    auto compute = [&]<int Slot>(int kt, int phase) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = warp / Cfg::kWarpGridTokens;
        const int wn   = warp % Cfg::kWarpGridTokens;
        if (tid == 0) common::cta_mbarrier_wait(&storage.ready[Slot], phase);
        if constexpr (Cfg::kPrefetchCodes)
            if (kt % Cfg::kCodeGroup == 0 && tid == 0)
                common::cta_mbarrier_wait(
                    &storage.codes_ready[(kt / Cfg::kCodeGroup) % Cfg::kCodeStages],
                    (kt / (Cfg::kCodeGroup * Cfg::kCodeStages)) & 1);
        __syncthreads();
        dequant_w.template operator()<Slot>(kt);
        unsigned reg_b[KSUB][NT][2];
        const int b_rin  = lane & 7;
        const int b_koff = ((lane >> 3) & 1) << 3;
#pragma unroll
        for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + b_rin, bc = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    reg_b[ks][ni][0], reg_b[ks][ni][1],
                    common::smem_addr(&Bs[Slot][br * BK + q8_tma_swizzle_k32(br, bc)]));
            }
        }
        // Order generic Cr/Bs reads before their slot is reused by the TMA writer.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (kt + 3 < nkt) {
            stage_scales.template operator()<Slot>(kt + 3);
            issue(Slot, kt + 3);
        }
        if constexpr (Cfg::kPrefetchCodes)
            if (kt % Cfg::kCodeGroup == Cfg::kCodeGroup - 1 &&
                kt / Cfg::kCodeGroup + Cfg::kCodeStages < nkt / g_step)
                issue_codes((kt / Cfg::kCodeGroup) % Cfg::kCodeStages,
                            kt / Cfg::kCodeGroup + Cfg::kCodeStages);

        // Keep only the current and next A fragment live (64 accumulator regs/thread).
        const int a_mat    = lane >> 3;
        const int a_rowoff = (lane & 7) + ((a_mat & 1) << 3);
        const int a_coloff = (a_mat >> 1) << 3;
        unsigned af[2][4];
        const auto load_a = [&](int slot, int mi, int ks) {
            const int ar = wm * WM + mi * 16 + a_rowoff;
            const int ac = ks * 16 + a_coloff;
            common::ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                common::smem_addr(&As[ar * BK + q8_tma_swizzle_k32(ar, ac)]));
        };
        load_a(0, 0, 0);
#pragma unroll
        for (int fragment = 0; fragment < KSUB * MT; ++fragment) {
            const int slot = fragment & 1, mi = fragment % MT, ks = fragment / MT;
            if (fragment + 1 < KSUB * MT)
                load_a(slot ^ 1, (fragment + 1) % MT, (fragment + 1) / MT);
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                 reg_b[ks][ni][0], reg_b[ks][ni][1]);
            }
        }
    };
    int phase = 0;
#pragma unroll 1
    for (int kt = 0; kt + 2 < nkt; kt += 3) {
        compute.template operator()<0>(kt, phase);
        compute.template operator()<1>(kt + 1, phase);
        compute.template operator()<2>(kt + 2, phase);
        phase ^= 1;
    }
    const int complete = (nkt / 3) * 3;
    if (nkt - complete > 0) compute.template operator()<0>(complete, phase);
    if (nkt - complete > 1) compute.template operator()<1>(complete + 1, phase);

    // Reload tile coordinates from SMEM (written once by tid == 0) so epilogue needs no
    // register-heavy re-decoding while acc[MT][NT][4] is live.
    const int m0           = storage.tile_m0;
    const int n0           = storage.tile_n0;
    const int partial_slot = storage.partial_slot;
    const int m            = operands.rows;
    const int n            = operands.tokens;
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int wm           = warp / Cfg::kWarpGridTokens;
    const int wn           = warp % Cfg::kWarpGridTokens;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;

    if constexpr (SplitMode == common::SplitKMode::Uniform) {
        if (tid == 0) { pdl::trigger_dependents(); }
        const std::int64_t m64 = static_cast<std::int64_t>(m);
        const std::int64_t split_base =
            static_cast<std::int64_t>(partial_slot) * m64 * static_cast<std::int64_t>(n);
        const int r_base = m0 + wm * WM + gid;
        const int c_base = n0 + wn * WN + 2 * lid;
        float* base_p    = split_partials + split_base + static_cast<std::int64_t>(c_base) * m64 +
                           r_base;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int c0 = c_base + ni * 8;
            float* col0  = base_p + static_cast<std::int64_t>(ni * 8) * m64;
            if (Full || c0 < n) {
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    col0[mi * 16]     = acc[mi][ni][0];
                    col0[mi * 16 + 8] = acc[mi][ni][2];
                }
            }
            if (Full || c0 + 1 < n) {
                float* col1 = col0 + m64;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    col1[mi * 16]     = acc[mi][ni][1];
                    col1[mi * 16 + 8] = acc[mi][ni][3];
                }
            }
        }
        return;
    } else {
        if constexpr (SplitMode == common::SplitKMode::TailWave) {
            if (partial_slot >= 0) {
                if (tid == 0) { pdl::trigger_dependents(); }
                float* tile_base =
                    split_partials + static_cast<std::size_t>(partial_slot) * BM * BN;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const int lr0 = wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        const int lc0  = wn * WN + ni * 8 + 2 * lid;
                        const float* a = acc[mi][ni];
                        if (Full || n0 + lc0 < n) {
                            tile_base[lc0 * BM + lr0]     = a[0];
                            tile_base[lc0 * BM + lr0 + 8] = a[2];
                        }
                        if (Full || n0 + lc0 + 1 < n) {
                            tile_base[(lc0 + 1) * BM + lr0]     = a[1];
                            tile_base[(lc0 + 1) * BM + lr0 + 8] = a[3];
                        }
                    }
                }
                return;
            }
        }
        const auto output_tile = q8_bind_output(output, m0);
        using OutTileT         = std::decay_t<decltype(output_tile)>;
        if constexpr (std::is_same_v<OutTileT, ContiguousBf16Output> ||
                      std::is_same_v<OutTileT, ShiftedContiguousBf16Output>) {
            // Stage the 128x128 BF16 tile in already-allocated scratch SMEM (34 KiB <= 45 KiB)
            // for 128-bit coalesced STG.128 stores and zero register spills at 2 CTAs/SM.
            constexpr int kOutStride    = BM + 8;
            constexpr int kVecsPerToken = BM / 8;
            static_assert(kOutStride * BN * static_cast<int>(sizeof(__nv_bfloat16)) <=
                          Cfg::kSharedBytes);
            static_assert((BN * kVecsPerToken) % Cfg::kThreads == 0);
            __syncthreads();
            if (tid == 0) { pdl::trigger_dependents(); }
            auto* out_s = reinterpret_cast<__nv_bfloat16*>(scratch);
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int lr = wm * WM + mi * 16 + gid;
                const int gr = m0 + lr;
                float b0 = 0.0f, b8 = 0.0f;
                if constexpr (Epilogue::kHasBias) {
                    b0 = __bfloat162float(epilogue.bias[gr]);
                    b8 = __bfloat162float(epilogue.bias[gr + 8]);
                }
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int lt   = wn * WN + ni * 8 + 2 * lid;
                    const int gt   = n0 + lt;
                    const float* a = acc[mi][ni];
                    float v0 = a[0] + b0, v1 = a[1] + b0, v2 = a[2] + b8, v3 = a[3] + b8;
                    if constexpr (Epilogue::kHasResidual) {
                        if (Full || gt < n) {
                            v0 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt) * epilogue.ld +
                                                  gr]);
                            v2 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt) * epilogue.ld +
                                                  gr + 8]);
                        }
                        if (Full || gt + 1 < n) {
                            v1 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt + 1) * epilogue.ld +
                                                  gr]);
                            v3 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt + 1) * epilogue.ld +
                                                  gr + 8]);
                        }
                    }
                    out_s[lt * kOutStride + lr]           = __float2bfloat16_rn(v0);
                    out_s[lt * kOutStride + lr + 8]       = __float2bfloat16_rn(v2);
                    out_s[(lt + 1) * kOutStride + lr]     = __float2bfloat16_rn(v1);
                    out_s[(lt + 1) * kOutStride + lr + 8] = __float2bfloat16_rn(v3);
                }
            }
            __syncthreads();
            const bool vec8_ok =
                ((output_tile.ld & 7) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(output_tile.at(m0, 0)) & 15U) == 0);
#pragma unroll
            for (int iter = 0; iter < (BN * kVecsPerToken) / Cfg::kThreads; ++iter) {
                const int vec = iter * Cfg::kThreads + tid;
                const int lt  = vec / kVecsPerToken;
                const int lr  = (vec - lt * kVecsPerToken) * 8;
                const int gt  = n0 + lt;
                if (Full || gt < n) {
                    if (vec8_ok) {
                        output_tile.store_vector(
                            m0 + lr, gt, common::load_vec<uint4>(&out_s[lt * kOutStride + lr]));
                    } else {
                        const __nv_bfloat16* src = &out_s[lt * kOutStride + lr];
#pragma unroll
                        for (int i = 0; i < 8; ++i) { *output_tile.at(m0 + lr + i, gt) = src[i]; }
                    }
                }
            }
        } else if constexpr (requires {
                                 epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc,
                                                                          m0, n0, m, n);
                             }) {
            epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0, m, n);
        } else {
            if (tid == 0) { pdl::trigger_dependents(); }
            const auto store = [&](int row, int token, float value) {
                if (Full || (row < m && token < n))
                    output_tile.store(row, token, epilogue.apply(row, token, value));
            };
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                    const float* a = acc[mi][ni];
                    store(r0, c0, a[0]);
                    store(r0, c0 + 1, a[1]);
                    store(r0 + 8, c0, a[2]);
                    store(r0 + 8, c0 + 1, a[3]);
                }
            }
        }
    }
}

template <class Schedule, class RowPolicy = Q8MmaIdentityRows<Schedule>, class Output,
          class Epilogue, class ScalarEpilogue = Epilogue>
void launch_q8_a16_tma_k32(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                           int dev, cudaStream_t stream, int raster_order = -1, int group_size = 1,
                           float* split_partials = nullptr,
                           const RuntimeTileSchedule* sched = nullptr,
                           ScalarEpilogue scalar_epilogue   = {}) {
    constexpr bool kRowPaired = []() constexpr {
        if constexpr (requires { RowPolicy::kPaired; }) { return RowPolicy::kPaired; }
        return false;
    }();
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (operands.tokens % Schedule::kBlockTokens) == 0;
        const auto mode = (!kRowPaired && sched != nullptr) ? sched->split_k_mode
                                                            : common::SplitKMode::None;
        auto probe      = [&]<bool Full>() {
            if constexpr (!kRowPaired) {
                if (mode == common::SplitKMode::Uniform) {
                    (void)sm12x::maybe_capture_occ(
                        q8_a16_tma_k32_kernel<Schedule, Full, Q8SplitKNullTag, Q8SplitKNullTag,
                                              RowPolicy, common::SplitKMode::Uniform>,
                        Schedule::kThreads, Schedule::kSharedBytes);
                    return;
                }
                if (mode == common::SplitKMode::TailWave) {
                    (void)sm12x::maybe_capture_occ(
                        q8_a16_tma_k32_kernel<Schedule, Full, Output, Epilogue, RowPolicy,
                                              common::SplitKMode::TailWave>,
                        Schedule::kThreads, q8_mma_shared_bytes<Schedule, Epilogue, Output>);
                    return;
                }
            }
            (void)sm12x::maybe_capture_occ(
                q8_a16_tma_k32_kernel<Schedule, Full, Output, Epilogue, RowPolicy,
                                      common::SplitKMode::None>,
                Schedule::kThreads, q8_mma_shared_bytes<Schedule, Epilogue, Output>);
        };
        if (full) probe.template operator()<true>();
        else probe.template operator()<false>();
        return;
    }

    validate_q8_operands(operands);
    if (operands.rows % Schedule::kBlockRows != 0)
        throw std::invalid_argument("Q8 A16 K32 TMA requires complete row tiles");
    const int min_k = Schedule::kPrefetchCodes ? Schedule::kBlockK * Schedule::kCodeGroup * 2 : 96;
    const int k_mul =
        Schedule::kPrefetchCodes ? Schedule::kBlockK * Schedule::kCodeGroup : Schedule::kBlockK;
    if (operands.k != operands.padded_k || operands.k < min_k || operands.k % k_mul != 0)
        throw std::invalid_argument("Q8 A16 K32 TMA requires padding-free aligned K");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK)
            throw std::invalid_argument("Q8 A16 K32 TMA static K mismatch");
    }

    constexpr int ratio = Schedule::kBlockRows / RowPolicy::kOutputRowsPerCta;
    Q8A16TmaDescriptors maps;
    maps.x = q8_a16_tensor_map(const_cast<__nv_bfloat16*>(operands.x),
                               CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, operands.k, operands.tokens,
                               std::uint64_t(operands.k) * 2, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    maps.codes = q8_a16_tensor_map(
        const_cast<std::uint8_t*>(operands.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8, operands.k,
        operands.rows, operands.k,
        Schedule::kPrefetchCodes ? Schedule::kBlockK * Schedule::kCodeGroup : Schedule::kBlockK,
        RowPolicy::kTmaRowsPerPanel, CU_TENSOR_MAP_SWIZZLE_NONE);

    const common::RasterPlan fallback_raster =
        (raster_order >= 0)
            ? common::RasterPlan{static_cast<common::RasterOrder>(raster_order),
                                 std::max<int>(1, group_size)}
            : (Schedule::kRasterRows > 0
                   ? common::RasterPlan{common::RasterOrder::GroupedRows, Schedule::kRasterRows}
                   : common::RasterPlan{common::RasterOrder::RowFast, 1});
    constexpr int g_step    = Schedule::kPrefetchCodes ? Schedule::kCodeGroup : 1;
    constexpr int min_for_3 = (3 + g_step - 1) / g_step;
    constexpr int min_chunks =
        Schedule::kPrefetchCodes
            ? (Schedule::kCodeStages > min_for_3 ? Schedule::kCodeStages : min_for_3)
            : min_for_3;
    const int tot_chunks                = operands.k / (Schedule::kBlockK * g_step);
    const RuntimeTileSchedule eff_sched = q8_make_chunked_schedule(
        operands.rows / ratio, operands.tokens, RowPolicy::kOutputRowsPerCta,
        Schedule::kBlockTokens, tot_chunks, min_chunks,
        !kRowPaired && split_partials != nullptr && sched != nullptr, sched, fallback_raster);

    const bool full = (operands.tokens % Schedule::kBlockTokens) == 0;
    const dim3 grid(static_cast<unsigned>(eff_sched.grid_ctas));

    if constexpr (!kRowPaired) {
        if (eff_sched.split_k_mode == common::SplitKMode::Uniform) {
            const auto launch_u = [&]<bool Full>() {
                constexpr auto kernel =
                    q8_a16_tma_k32_kernel<Schedule, Full, Q8SplitKNullTag, Q8SplitKNullTag,
                                          RowPolicy, common::SplitKMode::Uniform>;
                constexpr int bytes = Schedule::kSharedBytes;
                static_assert(bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, eff_sched, Q8SplitKNullTag{}, Q8SplitKNullTag{}, split_partials);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full) launch_u.template operator()<true>();
            else launch_u.template operator()<false>();
            launch_q8_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, scalar_epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (eff_sched.split_k_mode == common::SplitKMode::TailWave) {
            const auto launch_tw = [&]<bool Full>() {
                constexpr auto kernel =
                    q8_a16_tma_k32_kernel<Schedule, Full, Output, Epilogue, RowPolicy,
                                          common::SplitKMode::TailWave>;
                constexpr int bytes = q8_mma_shared_bytes<Schedule, Epilogue, Output>;
                static_assert(bytes >= Schedule::kSharedBytes && bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>(dev);
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                    operands, maps, eff_sched, output, epilogue, split_partials);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full) launch_tw.template operator()<true>();
            else launch_tw.template operator()<false>();
            launch_q8_split_k_reduce<Schedule::kBlockRows, Schedule::kBlockTokens>(
                eff_sched, split_partials, operands.rows, operands.tokens, output, scalar_epilogue,
                stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const auto launch_none = [&]<bool Full>() {
        constexpr auto kernel =
            q8_a16_tma_k32_kernel<Schedule, Full, Output, Epilogue, RowPolicy,
                                  common::SplitKMode::None>;
        constexpr int bytes = q8_mma_shared_bytes<Schedule, Epilogue, Output>;
        static_assert(bytes >= Schedule::kSharedBytes && bytes <= 99 * 1024);
        (void)common::prepare_shared<bytes, kernel>(dev);
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(operands, maps, eff_sched, output,
                                                            epilogue, nullptr);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full) launch_none.template operator()<true>();
    else launch_none.template operator()<false>();
}
} // namespace ninfer::ops::sm12x::q8
