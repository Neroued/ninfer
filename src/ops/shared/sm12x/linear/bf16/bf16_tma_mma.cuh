#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "pdl.cuh"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/spec.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::bf16 {

struct alignas(128) Bf16TmaDescriptors {
    CUtensorMap weight;
    CUtensorMap activation;
};

template <int BlockK>
__device__ __forceinline__ int bf16_tma128_col(int row, int col) {
    const int chunk = (row * BlockK + col) / 64;
    return (col & ~63) + ((((col & 63) >> 3) ^ (chunk & 7)) << 3) + (col & 7);
}

template <int BlockK, bool PredicatedK>
inline CUtensorMap make_bf16_tma_map(const __nv_bfloat16* ptr, int rows, int k, int block_rows) {
    CUtensorMap result{};
    std::uint64_t dims[3]{64, static_cast<std::uint64_t>(k / 64), static_cast<std::uint64_t>(rows)};
    std::uint64_t strides[2]{128, static_cast<std::uint64_t>(k) * 2};
    std::uint32_t box[3]{64, static_cast<std::uint32_t>(BlockK / 64),
                         static_cast<std::uint32_t>(block_rows)};
    if constexpr (PredicatedK) {
        static_assert(BlockK == 64, "Predicated-K BF16 TMA requires BK=64");
        dims[0]    = static_cast<std::uint64_t>(k);
        dims[1]    = static_cast<std::uint64_t>(rows);
        strides[0] = static_cast<std::uint64_t>(k) * 2;
        box[1]     = static_cast<std::uint32_t>(block_rows);
    }
    const std::uint32_t steps[3]{1, 1, 1};
    const auto l2_promo = (BlockK >= 128) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                          : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, PredicatedK ? 2 : 3,
        const_cast<__nv_bfloat16*>(ptr), dims, strides, box, steps,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2_promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("BF16 TMA descriptor failed: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

template <bool PredicatedK>
__device__ __forceinline__ void issue_bf16_tma(void* dst, const CUtensorMap* map, int k_sector,
                                               int row, std::uint64_t* barrier) {
    if constexpr (PredicatedK) {
        common::tma_load_2d(dst, map, k_sector * 64, row, barrier);
    } else {
        common::tma_load_3d(dst, map, 0, k_sector, row, barrier);
    }
}

template <GemmKernelSpec Spec>
SM12X_HD constexpr int bf16_tma_tensor_bytes() {
    if constexpr (Spec.tma_pipe == TmaPipeMode::RegisterB) {
        return (2 * Spec.tile.m + Spec.tile.n) * Spec.tile.k * 2;
    } else {
        return Spec.pipe.stages * (Spec.tile.m + Spec.tile.n) * Spec.tile.k * 2;
    }
}

template <GemmKernelSpec Spec>
SM12X_HD constexpr int bf16_tma_epilogue_bytes() {
    return ((Spec.tile.m + 63) / 64 * 64) * Spec.tile.n * 2;
}

template <GemmKernelSpec Spec, bool DirectWarpStore = false>
SM12X_HD constexpr int bf16_tma_scratch_bytes() {
    constexpr int tb = bf16_tma_tensor_bytes<Spec>();
    constexpr int eb = DirectWarpStore ? 0 : bf16_tma_epilogue_bytes<Spec>();
    return ((tb > eb ? tb : eb) + 127) / 128 * 128;
}

template <GemmKernelSpec Spec>
SM12X_HD constexpr int bf16_tma_barrier_bytes() {
    if constexpr (Spec.tma_pipe == TmaPipeMode::RegisterB) {
        return 3 * static_cast<int>(sizeof(std::uint64_t));
    } else {
        return 2 * Spec.pipe.stages * static_cast<int>(sizeof(std::uint64_t));
    }
}

template <GemmKernelSpec Spec, int ProdThreads = 0>
struct Bf16TmaSpecSchedule {
    static constexpr int kBlockRows       = Spec.tile.m;
    static constexpr int kBlockTokens     = Spec.tile.n;
    static constexpr int kWarpRows        = Spec.warp.m;
    static constexpr int kWarpTokens      = Spec.warp.n;
    static constexpr int kMmaRows         = Spec.mma_m();
    static constexpr int kMmaTokens       = Spec.mma_n();
    static constexpr int kThreads         = Spec.threads();
    static constexpr int kProducerThreads = ProdThreads;
    static constexpr int kConsumerThreads = Spec.threads() - ProdThreads;
    static constexpr int kMinBlocksPerSm  = Spec.pipe.min_blocks;
    static constexpr bool kConsumerSubset = false;
};

template <GemmKernelSpec Spec, bool DirectWarpStore = false>
SM12X_HD constexpr int bf16_tma_total_smem_bytes() {
    return bf16_tma_scratch_bytes<Spec, DirectWarpStore>() + bf16_tma_barrier_bytes<Spec>();
}

template <GemmKernelSpec Spec, bool DirectWarpStore, class Output, class Epilogue, bool Paired>
SM12X_HD constexpr int bf16_tma_scratch_bytes_ex() {
    if constexpr (Paired) {
        constexpr int tb = bf16_tma_tensor_bytes<Spec>();
        constexpr int eb = Epilogue::template kSharedBytesFor<
            Bf16TmaSpecSchedule<Spec, Spec.producer_warps() * 32>, Output>;
        return ((tb > eb ? tb : eb) + 127) / 128 * 128;
    } else {
        return bf16_tma_scratch_bytes<Spec, DirectWarpStore>();
    }
}

template <GemmKernelSpec Spec, bool DirectWarpStore, class Output, class Epilogue, bool Paired>
SM12X_HD constexpr int bf16_tma_total_smem_bytes_ex() {
    return bf16_tma_scratch_bytes_ex<Spec, DirectWarpStore, Output, Epilogue, Paired>() +
           bf16_tma_barrier_bytes<Spec>();
}

template <GemmKernelSpec Spec, int WideUnroll = 0>
__device__ __forceinline__ void
bf16_tma_compute_stage(const __nv_bfloat16* as, const __nv_bfloat16* bs,
                       float (&acc)[Spec.mma_m()][Spec.mma_n()][4], int warp, int lane) {
    constexpr int BK      = Spec.tile.k;
    constexpr int WM      = Spec.warp.m;
    constexpr int WN      = Spec.warp.n;
    constexpr int kWarpsN = Spec.warps_n();
    constexpr int kMmaM   = Spec.mma_m();
    constexpr int kMmaN   = Spec.mma_n();
    constexpr int kKSteps = BK / 16;

    const int wm     = warp / kWarpsN;
    const int wn     = warp - wm * kWarpsN;
    const int a_mat  = lane >> 3;
    const int a_rin  = lane & 7;
    const int a_roff = a_rin + ((a_mat & 1) << 3);
    const int a_coff = (a_mat >> 1) << 3;
    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    auto load_frags = [&](int ks, unsigned (&af)[kMmaM][4], unsigned (&bf)[kMmaN][2]) {
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int lr  = wm * WM + mi * 16 + a_roff;
            const int col = ks * 16 + a_coff;
            common::ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                common::smem_addr(as + lr * BK + bf16_tma128_col<BK>(lr, col)));
        }
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int lt  = wn * WN + ni * 8 + b_rin;
            const int col = ks * 16 + b_koff;
            common::ldmatrix_x2(bf[ni][0], bf[ni][1],
                                common::smem_addr(bs + lt * BK + bf16_tma128_col<BK>(lt, col)));
        }
    };

    // Large tiles with a collective epilogue need more
    // live addresses. Stream one operand there to bound register pressure.
    if constexpr (kMmaM * kMmaN >= 32 && WideUnroll == 0) {
        if constexpr (kMmaM >= kMmaN) {
            unsigned b_frag[kMmaN][2];
#pragma unroll 1
            for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    const int lt  = wn * WN + ni * 8 + b_rin;
                    const int col = ks * 16 + b_koff;
                    common::ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                                        common::smem_addr(bs + lt * BK + bf16_tma128_col<BK>(lt, col)));
                }
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    unsigned af[4];
                    const int lr  = wm * WM + mi * 16 + a_roff;
                    const int col = ks * 16 + a_coff;
                    common::ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        common::smem_addr(as + lr * BK + bf16_tma128_col<BK>(lr, col)));
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         af[0], af[1], af[2], af[3], b_frag[ni][0], b_frag[ni][1]);
                    }
                }
            }
        } else {
            unsigned a_frag[kMmaM][4];
#pragma unroll 1
            for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int lr  = wm * WM + mi * 16 + a_roff;
                    const int col = ks * 16 + a_coff;
                    common::ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                        common::smem_addr(as + lr * BK + bf16_tma128_col<BK>(lr, col)));
                }
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    unsigned bf[2];
                    const int lt  = wn * WN + ni * 8 + b_rin;
                    const int col = ks * 16 + b_koff;
                    common::ldmatrix_x2(bf[0], bf[1],
                                        common::smem_addr(bs + lt * BK + bf16_tma128_col<BK>(lt, col)));
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                         bf[0], bf[1]);
                    }
                }
            }
        }
    } else if constexpr (kMmaM * kMmaN >= 16 && (Spec.pipe.min_blocks >= 2 || WideUnroll == 1) &&
                         WideUnroll != 4) {
        unsigned a_frag[kMmaM][4];
        unsigned b_frag[kMmaN][2];
        // Limit live fragments on schedules without register redistribution.
        constexpr int kUnroll = WideUnroll > 0 ? WideUnroll : kKSteps;
#pragma unroll kUnroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            load_frags(ks, a_frag, b_frag);
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b_frag[ni][0], b_frag[ni][1]);
                }
            }
        }
    } else {
        unsigned a_frag[2][kMmaM][4];
        unsigned b_frag[2][kMmaN][2];
        load_frags(0, a_frag[0], b_frag[0]);
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < kKSteps) { load_frags(ks + 1, a_frag[cur ^ 1], b_frag[cur ^ 1]); }
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2],
                                     a_frag[cur][mi][3], b_frag[cur][ni][0], b_frag[cur][ni][1]);
                }
            }
        }
    }
}

// Eight consumer warps holding 104-128 FP32 accumulators can also keep both
// operand buffers live if a full producer warpgroup donates its registers.
// The CTA then needs 128 * 40 + 256 * 232 = 64512 registers.
// Works across ALL 4 epilogues (Identity/Bias/Residual/BiasResidual) and CTA-bound SingleSegSplit!
template <GemmKernelSpec Spec, class Output, class Epilogue, bool Paired>
inline constexpr bool kRedistributeBf16Registers =
    !Paired &&
    (std::is_same_v<Output, ContiguousBf16Output> || kIsBf16SingleSegOutput<Output>) &&
    Spec.consumer_warps() == 8 && Spec.mma_m() * Spec.mma_n() >= 24 &&
    Spec.mma_m() * Spec.mma_n() <= 32 && Spec.tile.k == 64 && Spec.pipe.stages == 2 &&
    Spec.tma_pipe == TmaPipeMode::WarpSpecialized &&
    Spec.archetype == sm12x::KernelArchetype::TmaMma &&
    Spec.split_k == common::SplitKCapability::None;

template <GemmKernelSpec Spec, class Output, class Epilogue, bool Paired>
inline constexpr int kBf16TmaThreads =
    kRedistributeBf16Registers<Spec, Output, Epilogue, Paired> ? 384 : Spec.threads();

// ============================================================================
// Mode A & C: Warp-Specialized TMA MMA (Static Grid OR Persistent CTA + Split-K!)
// ============================================================================
template <GemmKernelSpec Spec, bool FullTokens, bool PredicatedRows, bool PredicatedK,
          bool ShiftTail, bool IsSplitK, class Output, class Epilogue, bool Paired = false>
__global__ __launch_bounds__((kBf16TmaThreads<Spec, Output, Epilogue, Paired>),
                             Spec.pipe.min_blocks) void bf16_tma_warpspec_kernel(
    const __grid_constant__ Bf16TmaDescriptors desc, const __grid_constant__ Output output,
    Epilogue epilogue, float* __restrict__ split_partials, RuntimeTileSchedule sched,
    std::int32_t rows, std::int32_t tokens) {
    constexpr int BM              = Spec.tile.m;
    constexpr int BN              = Spec.tile.n;
    constexpr int BK              = Spec.tile.k;
    constexpr int S               = Spec.pipe.stages;
    constexpr bool kRedistribute  = kRedistributeBf16Registers<Spec, Output, Epilogue, Paired>;
    constexpr int kProdThreads    = kRedistribute ? 128 : Spec.producer_warps() * 32;
    constexpr int kConsumerWarps  = Spec.consumer_warps();
    constexpr bool kIsPersistent  = (Spec.archetype == sm12x::KernelArchetype::PersistentTmaMma);
    constexpr bool kUseDirectWarpStore =
        !Paired && (std::is_same_v<Output, ContiguousBf16Output> || kIsBf16SingleSegOutput<Output>);
    static_assert(kProdThreads == 32 || kRedistribute);
    static_assert(bf16_tma_total_smem_bytes_ex<Spec, kUseDirectWarpStore, Output, Epilogue, Paired>() <=
                  99 * 1024);

    extern __shared__ __align__(128) unsigned char storage[];
    auto* a_smem = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* b_smem = a_smem + S * BM * BK;
    auto* full = reinterpret_cast<std::uint64_t*>(
        storage + bf16_tma_scratch_bytes_ex<Spec, kUseDirectWarpStore, Output, Epilogue, Paired>());
    auto* empty = full + S;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int tid  = static_cast<int>(threadIdx.x) - kProdThreads;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (!kIsPersistent && !IsSplitK && (kUseDirectWarpStore || Paired)) {
        const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
        if (!tw.valid) { return; }
        const int half_rows = rows >> 1;
        const int row0      = tw.tile_m * (Paired ? (BM / 2) : BM);
        const int first_tok = tw.tile_n * BN;
        const int tok0      = (ShiftTail && tokens >= BN) ? min(first_tok, tokens - BN) : first_tok;
        const int k_begin   = tw.k_tile_begin;
        const int k_count   = tw.k_tile_end - tw.k_tile_begin;
        const int phase =
            (!kRedistribute && sched.k_phase_stride > 0 && k_count > 1)
                ? static_cast<int>((static_cast<std::int64_t>(tw.tile_m) * sched.k_phase_stride) %
                                   k_count)
                : 0;
        if (static_cast<int>(threadIdx.x) < kProdThreads) {
            if constexpr (kRedistribute) {
                asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
            }
            if (threadIdx.x == 0) {
                auto issue_w = [&](__nv_bfloat16* dst, int k_sector, std::uint64_t* barrier) {
                    if constexpr (Paired) {
                        issue_bf16_tma<PredicatedK>(dst, &desc.weight, k_sector, row0, barrier);
                        issue_bf16_tma<PredicatedK>(dst + (BM / 2) * BK, &desc.weight, k_sector,
                                                    row0 + half_rows, barrier);
                    } else {
                        issue_bf16_tma<PredicatedK>(dst, &desc.weight, k_sector, row0, barrier);
                    }
                };
                int i        = 0;
                unsigned par = 0U;
                for (; i + S <= k_count; i += S) {
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        common::cta_mbarrier_wait(empty + s, 1U ^ par);
                        common::cta_mbarrier_arrive_expect_tx(full + s, (BM + BN) * BK * 2);
                        int oi = (i + s) + phase;
                        if (oi >= k_count) { oi -= k_count; }
                        const int k_sector = (k_begin + oi) * (BK / 64);
                        issue_w(a_smem + s * BM * BK, k_sector, full + s);
                        issue_bf16_tma<PredicatedK>(b_smem + s * BN * BK, &desc.activation,
                                                    k_sector, tok0, full + s);
                    }
                    par ^= 1U;
                }
                for (int s = 0; i < k_count; ++i, ++s) {
                    common::cta_mbarrier_wait(empty + s, 1U ^ par);
                    common::cta_mbarrier_arrive_expect_tx(full + s, (BM + BN) * BK * 2);
                    int oi = i + phase;
                    if (oi >= k_count) { oi -= k_count; }
                    const int k_sector = (k_begin + oi) * (BK / 64);
                    issue_w(a_smem + s * BM * BK, k_sector, full + s);
                    issue_bf16_tma<PredicatedK>(b_smem + s * BN * BK, &desc.activation, k_sector,
                                                tok0, full + s);
                }
            }
            return;
        }
        if constexpr (kRedistribute) {
            asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
        }
        float acc[Spec.mma_m()][Spec.mma_n()][4] = {};
        if constexpr ((Spec.mma_m() * Spec.mma_n() >= 24) && (S == 2)) {
#pragma unroll 1
            for (int i = 0; i < k_count; ++i) {
                const int s = i & 1;
                common::cta_mbarrier_wait(full + s, (i >> 1) & 1U);
                bf16_tma_compute_stage<Spec, kRedistribute ? 4 : 0>(
                    a_smem + s * BM * BK, b_smem + s * BN * BK, acc, warp, lane);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
            }
        } else {
            constexpr bool kHasRes = []() constexpr {
                if constexpr (requires { Epilogue::kHasResidual; }) {
                    return Epilogue::kHasResidual;
                } else {
                    return false;
                }
            }();
            constexpr bool kHasBias = []() constexpr {
                if constexpr (requires { Epilogue::kHasBias; }) {
                    return Epilogue::kHasBias;
                } else {
                    return false;
                }
            }();
            constexpr int kStageUnroll =
                (Paired || (Spec.mma_m() * Spec.mma_n() >= 20 && (kHasBias || kHasRes)) ||
                 (Spec.mma_m() * Spec.mma_n() >= 16 && ShiftTail && kHasRes))
                    ? 1
                    : 0;
            int i        = 0;
            unsigned par = 0U;
            for (; i + S <= k_count; i += S) {
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    common::cta_mbarrier_wait(full + s, par);
                    bf16_tma_compute_stage<Spec, kStageUnroll>(
                        a_smem + s * BM * BK, b_smem + s * BN * BK, acc, warp, lane);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
                }
                par ^= 1U;
            }
            for (int s = 0; i < k_count; ++i, ++s) {
                common::cta_mbarrier_wait(full + s, par);
                bf16_tma_compute_stage<Spec, kStageUnroll>(
                    a_smem + s * BM * BK, b_smem + s * BN * BK, acc, warp, lane);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
            }
        }
        if constexpr (Paired) {
            epilogue.template finish_token_window<Bf16TmaSpecSchedule<Spec, kProdThreads>,
                                                  FullTokens && !PredicatedRows>(
                output, storage, acc, row0, tok0, rows, tokens, first_tok);
        } else {
            // Prevent compiler from hoisting bias/residual loads or tile-bind ahead of the K-loop.
            asm volatile("" ::: "memory");
            const ContiguousBf16Output tile_out = bind_bf16_tile_output(output, row0);
            const int out_row0                  = kIsBf16SingleSegOutput<Output> ? 0 : row0;
            const int out_rows                  = kIsBf16SingleSegOutput<Output> ? BM : rows;
            const int wm                        = warp / Spec.warps_n();
            const int wn                        = warp - wm * Spec.warps_n();
            const int gid                       = lane >> 2;
            const int lid                       = lane & 3;
#pragma unroll
            for (int mi = 0; mi < Spec.mma_m(); ++mi) {
                const int lr    = wm * Spec.warp.m + mi * 16 + gid;
                const int out_r = out_row0 + lr;
                const int ep_r  = row0 + lr;
#pragma unroll
                for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                    const int gt = tok0 + wn * Spec.warp.n + ni * 8 + 2 * lid;
                    // Large tiles stream output stores to keep activation/weight stripes resident.
                    store_bf16_mma_fragment_warp<(BN >= 208 || BM >= 256), ShiftTail,
                                                 PredicatedRows>(
                        tile_out, epilogue, out_r, ep_r, gt,
                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]),
                        out_rows, rows, tokens, first_tok);
                }
            }
        }
        return;
    }

    // Carried (stage, par) keeps mbarrier phases valid across Persistent tiles with ZERO % S / S!
    int p_stage        = 0;
    unsigned p_par     = 0U;
    const int start_cta = static_cast<int>(blockIdx.x);
    const int cta_step  = kIsPersistent ? static_cast<int>(gridDim.x) : sched.grid_ctas;

    for (int cta_id = start_cta; cta_id < sched.grid_ctas; cta_id += cta_step) {
        const TileWork tw = decode_tile_work(sched, cta_id);
        if (!tw.valid) { break; }

        const int half_rows  = rows >> 1;
        const int row0       = tw.tile_m * (Paired ? (BM / 2) : BM);
        const int first_tok  = tw.tile_n * BN;
        auto issue_weight = [&](__nv_bfloat16* dst, int k_sector, std::uint64_t* barrier) {
            if constexpr (Paired) {
                issue_bf16_tma<PredicatedK>(dst, &desc.weight, k_sector, row0, barrier);
                issue_bf16_tma<PredicatedK>(dst + (BM / 2) * BK, &desc.weight, k_sector,
                                            row0 + half_rows, barrier);
            } else {
                issue_bf16_tma<PredicatedK>(dst, &desc.weight, k_sector, row0, barrier);
            }
        };
        const int tok0       = (ShiftTail && tokens >= BN) ? min(first_tok, tokens - BN) : first_tok;
        const int k_begin    = tw.k_tile_begin;
        const int k_count    = tw.k_tile_end - tw.k_tile_begin;
        const int phase =
            (sched.k_phase_stride > 0 && k_count > 1)
                ? static_cast<int>((static_cast<std::int64_t>(tw.tile_m) * sched.k_phase_stride) %
                                   k_count)
                : 0;

        float acc[Spec.mma_m()][Spec.mma_n()][4] = {};

        if (static_cast<int>(threadIdx.x) < kProdThreads) {
            if (threadIdx.x == 0) {
                if constexpr (!kIsPersistent) {
                    // Compile-time S-unrolled main loop: ZERO runtime % S / S, constant SMEM stage offsets!
                    int i = 0;
                    unsigned par = 0U;
                    for (; i + S <= k_count; i += S) {
#pragma unroll
                        for (int s = 0; s < S; ++s) {
                            common::cta_mbarrier_wait(empty + s, 1U ^ par);
                            common::cta_mbarrier_arrive_expect_tx(full + s, (BM + BN) * BK * 2);
                            int oi = (i + s) + phase;
                            if (oi >= k_count) { oi -= k_count; }
                            const int k_sector = (k_begin + oi) * (BK / 64);
                            issue_weight(a_smem + s * BM * BK, k_sector, full + s);
                            issue_bf16_tma<PredicatedK>(b_smem + s * BN * BK, &desc.activation,
                                                        k_sector, tok0, full + s);
                        }
                        par ^= 1U;
                    }
                    for (int s = 0; i < k_count; ++i, ++s) {
                        common::cta_mbarrier_wait(empty + s, 1U ^ par);
                        common::cta_mbarrier_arrive_expect_tx(full + s, (BM + BN) * BK * 2);
                        int oi = i + phase;
                        if (oi >= k_count) { oi -= k_count; }
                        const int k_sector = (k_begin + oi) * (BK / 64);
                        issue_weight(a_smem + s * BM * BK, k_sector, full + s);
                        issue_bf16_tma<PredicatedK>(b_smem + s * BN * BK, &desc.activation,
                                                    k_sector, tok0, full + s);
                    }
                } else {
                    int oi = phase;
                    for (int i = 0; i < k_count; ++i) {
                        common::cta_mbarrier_wait(empty + p_stage, 1U ^ p_par);
                        common::cta_mbarrier_arrive_expect_tx(full + p_stage, (BM + BN) * BK * 2);
                        const int k_sector = (k_begin + oi) * (BK / 64);
                        issue_weight(a_smem + p_stage * BM * BK, k_sector, full + p_stage);
                        issue_bf16_tma<PredicatedK>(b_smem + p_stage * BN * BK, &desc.activation,
                                                    k_sector, tok0, full + p_stage);
                        if (++oi == k_count) { oi = 0; }
                        if (++p_stage == S) {
                            p_stage = 0;
                            p_par ^= 1U;
                        }
                    }
                }
            }
            if constexpr (!kIsPersistent && kUseDirectWarpStore) {
                return;
            }
        } else {
            constexpr bool kHasRes = []() constexpr {
                if constexpr (requires { Epilogue::kHasResidual; }) {
                    return Epilogue::kHasResidual;
                } else {
                    return false;
                }
            }();
            constexpr bool kHasBias = []() constexpr {
                if constexpr (requires { Epilogue::kHasBias; }) {
                    return Epilogue::kHasBias;
                } else {
                    return false;
                }
            }();
            constexpr int kLoopUnroll =
                (Paired || (Spec.mma_m() * Spec.mma_n() >= 20 && (kHasBias || kHasRes || ShiftTail)) ||
                 (Spec.mma_m() * Spec.mma_n() >= 16 && ShiftTail && kHasRes))
                    ? 1
                    : 0;
            if constexpr (!kIsPersistent && (Spec.mma_m() * Spec.mma_n() >= 24) && (S == 2)) {
                // Non-unrolled power-of-2 stage loop for 104-128-acc tiles: zero div/mod AND zero register bloat!
#pragma unroll 1
                for (int i = 0; i < k_count; ++i) {
                    const int s = i & 1;
                    common::cta_mbarrier_wait(full + s, (i >> 1) & 1U);
                    bf16_tma_compute_stage<Spec, 0>(a_smem + s * BM * BK, b_smem + s * BN * BK, acc,
                                                    warp, lane);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
                }
            } else if constexpr (!kIsPersistent) {
                // Compile-time S-unrolled consumer loop: matches StaticK SASS with zero runtime mod/div!
                int i = 0;
                unsigned par = 0U;
                for (; i + S <= k_count; i += S) {
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        common::cta_mbarrier_wait(full + s, par);
                        bf16_tma_compute_stage<Spec, kLoopUnroll>(
                            a_smem + s * BM * BK, b_smem + s * BN * BK, acc, warp, lane);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
                    }
                    par ^= 1U;
                }
                for (int s = 0; i < k_count; ++i, ++s) {
                    common::cta_mbarrier_wait(full + s, par);
                    bf16_tma_compute_stage<Spec, kLoopUnroll>(
                        a_smem + s * BM * BK, b_smem + s * BN * BK, acc, warp, lane);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + s); }
                }
            } else if constexpr (S == 2) {
                for (int i = 0; i < k_count; ++i) {
                    common::cta_mbarrier_wait(full + p_stage, p_par);
                    bf16_tma_compute_stage<Spec, kLoopUnroll>(
                        a_smem + p_stage * BM * BK, b_smem + p_stage * BN * BK, acc, warp, lane);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + p_stage); }
                    p_stage ^= 1;
                    if (p_stage == 0) { p_par ^= 1U; }
                }
            } else {
                const auto* a_ptr = a_smem + p_stage * BM * BK;
                const auto* b_ptr = b_smem + p_stage * BN * BK;
                for (int i = 0; i < k_count; ++i) {
                    common::cta_mbarrier_wait(full + p_stage, p_par);
                    bf16_tma_compute_stage<Spec, kLoopUnroll>(a_ptr, b_ptr, acc, warp, lane);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) { common::cta_mbarrier_arrive(empty + p_stage); }
                    if (++p_stage == S) {
                        p_stage = 0;
                        p_par ^= 1U;
                        a_ptr = a_smem;
                        b_ptr = b_smem;
                    } else {
                        a_ptr += BM * BK;
                        b_ptr += BN * BK;
                    }
                }
            }
        }

        if constexpr (kUseDirectWarpStore) {
            if (static_cast<int>(threadIdx.x) >= kProdThreads) {
                const int wm  = warp / Spec.warps_n();
                const int wn  = warp - wm * Spec.warps_n();
                const int gid = lane >> 2;
                const int lid = lane & 3;
                if constexpr (IsSplitK) {
                    if (tid == 0) { pdl::trigger_dependents(); }
                    if (tw.is_split_partial) {
                        if (sched.split_k_mode == common::SplitKMode::Uniform) {
                            UniformSplitKPartialOutput po{split_partials, rows, tokens,
                                                          tw.partial_slot};
#pragma unroll
                            for (int mi = 0; mi < Spec.mma_m(); ++mi) {
                                const int gr = row0 + wm * Spec.warp.m + mi * 16 + gid;
#pragma unroll
                                for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                                    const int gt = tok0 + wn * Spec.warp.n + ni * 8 + 2 * lid;
                                    store_mma_fragment_scalar<!PredicatedRows, FullTokens, ShiftTail>(
                                        po, IdentityEpilogue{}, gr, gt,
                                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                                    acc[mi][ni][3]),
                                        rows, tokens, first_tok);
                                }
                            }
                        } else {
                            TailWavePartialOutput po{split_partials, tw.partial_slot, BM, BN, row0,
                                                     first_tok};
#pragma unroll
                            for (int mi = 0; mi < Spec.mma_m(); ++mi) {
                                const int gr = row0 + wm * Spec.warp.m + mi * 16 + gid;
#pragma unroll
                                for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                                    const int gt = tok0 + wn * Spec.warp.n + ni * 8 + 2 * lid;
                                    store_mma_fragment_scalar<!PredicatedRows, FullTokens, ShiftTail>(
                                        po, IdentityEpilogue{}, gr, gt,
                                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                                    acc[mi][ni][3]),
                                        rows, tokens, first_tok);
                                }
                            }
                        }
                        return;
                    }
                }
                asm volatile("" ::: "memory");
                const ContiguousBf16Output tile_out = bind_bf16_tile_output(output, row0);
                const int out_row0                  = kIsBf16SingleSegOutput<Output> ? 0 : row0;
                const int out_rows                  = kIsBf16SingleSegOutput<Output> ? BM : rows;
#pragma unroll
                for (int mi = 0; mi < Spec.mma_m(); ++mi) {
                    const int lr    = wm * Spec.warp.m + mi * 16 + gid;
                    const int out_r = out_row0 + lr;
                    const int ep_r  = row0 + lr;
#pragma unroll
                    for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                        const int gt = tok0 + wn * Spec.warp.n + ni * 8 + 2 * lid;
                        store_bf16_mma_fragment_warp<false, ShiftTail, PredicatedRows>(
                            tile_out, epilogue, out_r, ep_r, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            out_rows, rows, tokens, first_tok);
                    }
                }
            }
        } else {
            __syncthreads();
            if constexpr (IsSplitK) {
                if (tw.is_split_partial) {
                    if (static_cast<int>(threadIdx.x) >= kProdThreads) {
                        if (tid == 0) { pdl::trigger_dependents(); }
                        const int wm  = warp / Spec.warps_n();
                        const int wn  = warp - wm * Spec.warps_n();
                        const int gid = lane >> 2;
                        const int lid = lane & 3;
                        if (sched.split_k_mode == common::SplitKMode::Uniform) {
                            UniformSplitKPartialOutput po{split_partials, rows, tokens,
                                                          tw.partial_slot};
#pragma unroll
                            for (int mi = 0; mi < Spec.mma_m(); ++mi) {
                                const int lr = wm * Spec.warp.m + mi * 16 + gid;
                                const int gr = Paired
                                                   ? ((lr < BM / 2) ? (row0 + lr)
                                                                    : (half_rows + row0 + (lr - BM / 2)))
                                                   : (row0 + lr);
#pragma unroll
                                for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                                    const int gt = tok0 + wn * Spec.warp.n + ni * 8 + 2 * lid;
                                    store_mma_fragment_scalar<!PredicatedRows, FullTokens,
                                                              ShiftTail>(
                                        po, IdentityEpilogue{}, gr, gt,
                                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                                    acc[mi][ni][3]),
                                        rows, tokens, first_tok);
                                }
                            }
                        } else {
                            TailWavePartialOutput po{split_partials, tw.partial_slot, BM, BN, row0,
                                                     first_tok};
#pragma unroll
                            for (int mi = 0; mi < Spec.mma_m(); ++mi) {
                                const int gr = row0 + wm * Spec.warp.m + mi * 16 + gid;
#pragma unroll
                                for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                                    const int gt = tok0 + wn * Spec.warp.n + ni * 8 + 2 * lid;
                                    store_mma_fragment_scalar<!PredicatedRows, FullTokens,
                                                              ShiftTail>(
                                        po, IdentityEpilogue{}, gr, gt,
                                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                                    acc[mi][ni][3]),
                                        rows, tokens, first_tok);
                                }
                            }
                        }
                    }
                    return;
                }
            }
            if constexpr (Paired) {
                if (static_cast<int>(threadIdx.x) >= kProdThreads) {
                    epilogue.template finish_token_window<Bf16TmaSpecSchedule<Spec, kProdThreads>,
                                                          FullTokens && !PredicatedRows>(
                        output, storage, acc, row0, tok0, rows, tokens, first_tok);
                }
            } else {
                finish_mma_tile_vectorized<BM, BN, Spec.warp.m, Spec.warp.n, kProdThreads,
                                           Spec.threads(), FullTokens, PredicatedRows, ShiftTail>(
                    output, epilogue, storage, acc, row0, tok0, rows, tokens, first_tok);
            }
            if constexpr (kIsPersistent) {
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// Mode B: Register-B All-Compute TMA MMA (2 Weight stages + 1 Activation stage!)
// Saves 33% SMEM -> achieves 2 CTAs/SM residency on SM12x 99 KiB SMEM!
// ============================================================================
template <GemmKernelSpec Spec, bool FullTokens, bool PredicatedRows, bool PredicatedK,
          bool ShiftTail, class Output, class Epilogue, bool Paired = false>
__global__ __launch_bounds__(Spec.threads(), Spec.pipe.min_blocks) void bf16_tma_regb_kernel(
    const __grid_constant__ Bf16TmaDescriptors desc, const __grid_constant__ Output output,
    Epilogue epilogue, float* __restrict__ split_partials, RuntimeTileSchedule sched,
    std::int32_t rows, std::int32_t tokens) {
    constexpr int BM      = Spec.tile.m;
    constexpr int BN      = Spec.tile.n;
    constexpr int BK      = Spec.tile.k;
    constexpr int WM      = Spec.warp.m;
    constexpr int WN      = Spec.warp.n;
    constexpr int kWarpsN = Spec.warps_n();
    constexpr int kMmaM   = Spec.mma_m();
    constexpr int kMmaN   = Spec.mma_n();
    constexpr int kKSteps = BK / 16;
    static_assert(Spec.producer_warps() == 0);
    constexpr bool kUseDirectWarpStore =
        !Paired && (std::is_same_v<Output, ContiguousBf16Output> || kIsBf16SingleSegOutput<Output>);
    static_assert(bf16_tma_total_smem_bytes_ex<Spec, kUseDirectWarpStore, Output, Epilogue, Paired>() <=
                  99 * 1024);

    const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tw.valid) { return; }

    const int half_rows = rows >> 1;
    const int row0      = tw.tile_m * (Paired ? (BM / 2) : BM);
    const int first_tok = tw.tile_n * BN;
    const int tok0      = (ShiftTail && tokens >= BN) ? min(first_tok, tokens - BN) : first_tok;
    const int k_begin   = tw.k_tile_begin;
    const int k_count   = tw.k_tile_end - tw.k_tile_begin;

    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int wm     = warp / kWarpsN;
    const int wn     = warp - wm * kWarpsN;
    const int a_mat  = lane >> 3;
    const int a_rin  = lane & 7;
    const int a_roff = a_rin + ((a_mat & 1) << 3);
    const int a_coff = (a_mat >> 1) << 3;
    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* a_smem  = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* b_smem  = a_smem + 2 * BM * BK;
    auto* a_ready = reinterpret_cast<std::uint64_t*>(
        storage + bf16_tma_scratch_bytes_ex<Spec, kUseDirectWarpStore, Output, Epilogue, Paired>());
    auto* b_ready = a_ready + 2;

    if (threadIdx.x == 0) {
        common::cta_mbarrier_init(a_ready, 1);
        common::cta_mbarrier_init(a_ready + 1, 1);
        common::cta_mbarrier_init(b_ready, 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    auto issue_a = [&](int stage, int kt) {
        if (threadIdx.x == 0) {
            common::cta_mbarrier_arrive_expect_tx(a_ready + stage, BM * BK * 2);
            if constexpr (Paired) {
                issue_bf16_tma<PredicatedK>(a_smem + stage * BM * BK, &desc.weight, kt * (BK / 64),
                                            row0, a_ready + stage);
                issue_bf16_tma<PredicatedK>(a_smem + stage * BM * BK + (BM / 2) * BK, &desc.weight,
                                            kt * (BK / 64), row0 + half_rows, a_ready + stage);
            } else {
                issue_bf16_tma<PredicatedK>(a_smem + stage * BM * BK, &desc.weight, kt * (BK / 64),
                                            row0, a_ready + stage);
            }
        }
    };
    auto issue_b = [&](int kt) {
        if (threadIdx.x == 0) {
            common::cta_mbarrier_arrive_expect_tx(b_ready, BN * BK * 2);
            issue_bf16_tma<PredicatedK>(b_smem, &desc.activation, kt * (BK / 64), tok0, b_ready);
        }
    };

    float acc[kMmaM][kMmaN][4] = {};
    if (k_count > 0) {
        issue_a(0, k_begin);
        if (k_count > 1) { issue_a(1, k_begin + 1); }
        issue_b(k_begin);
    }

#pragma unroll 1
    for (int i = 0; i < k_count; ++i) {
        const int stage = i & 1;
        // Wait for current A and B tiles; A(i+1) is already in flight in the alternate stage.
        common::cta_mbarrier_wait(a_ready + stage, (i >> 1) & 1U);
        common::cta_mbarrier_wait(b_ready, i & 1U);
        unsigned b_regs[kKSteps][kMmaN][2];
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int lt  = wn * WN + ni * 8 + b_rin;
                const int col = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    b_regs[ks][ni][0], b_regs[ks][ni][1],
                    common::smem_addr(b_smem + lt * BK + bf16_tma128_col<BK>(lt, col)));
            }
        }
        // Retire every generic-proxy B read before its next async-proxy write.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();

        // Overlap B(i+1) TMA with the full MMA body for K-tile i.
        if (i + 1 < k_count) { issue_b(k_begin + i + 1); }

        const auto* as = a_smem + stage * BM * BK;
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                unsigned a_frag[4];
                const int lr  = wm * WM + mi * 16 + a_roff;
                const int col = ks * 16 + a_coff;
                common::ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                                    common::smem_addr(as + lr * BK + bf16_tma128_col<BK>(lr, col)));
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_frag[0], a_frag[1], a_frag[2], a_frag[3], b_regs[ks][ni][0], b_regs[ks][ni][1]);
                }
            }
        }
        // Retire every generic-proxy A[stage] read before prefetching A(i+2) into this stage.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (i + 2 < k_count) { issue_a(stage, k_begin + i + 2); }
    }

    if constexpr (Paired) {
        if (tw.is_split_partial) {
            const int gid = lane >> 2;
            const int lid = lane & 3;
            if (sched.split_k_mode == common::SplitKMode::Uniform) {
                UniformSplitKPartialOutput po{split_partials, rows, tokens, tw.partial_slot};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int lr = wm * WM + mi * 16 + gid;
                    const int gr = (lr < BM / 2) ? (row0 + lr) : (half_rows + row0 + (lr - BM / 2));
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<!PredicatedRows, FullTokens, ShiftTail>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            rows, tokens, first_tok);
                    }
                }
            } else {
                TailWavePartialOutput po{split_partials, tw.partial_slot, BM, BN, row0, first_tok};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<!PredicatedRows, FullTokens, ShiftTail>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            rows, tokens, first_tok);
                    }
                }
            }
            return;
        }
        // The predicated store shortens the 128x128 gate/up live ranges
        // enough to sustain two RegB CTAs per SM without register spills.
        constexpr bool full_store = FullTokens && !PredicatedRows && BN != 128;
        epilogue.template finish_token_window<Bf16TmaSpecSchedule<Spec, 0>, full_store>(
            output, storage, acc, row0, tok0, rows, tokens, first_tok);
    } else {
        if (tw.is_split_partial) {
            if (threadIdx.x == 0) { pdl::trigger_dependents(); }
            const int gid = lane >> 2;
            const int lid = lane & 3;
            if (sched.split_k_mode == common::SplitKMode::Uniform) {
                UniformSplitKPartialOutput po{split_partials, rows, tokens, tw.partial_slot};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<!PredicatedRows, FullTokens, ShiftTail>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]),
                            rows, tokens, first_tok);
                    }
                }
            } else {
                TailWavePartialOutput po{split_partials, tw.partial_slot, BM, BN, row0, first_tok};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<!PredicatedRows, FullTokens, ShiftTail>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]),
                            rows, tokens, first_tok);
                    }
                }
            }
            return;
        }

        asm volatile("" ::: "memory");
        const ContiguousBf16Output tile_out = bind_bf16_tile_output(output, row0);
        const int out_row0                  = kIsBf16SingleSegOutput<Output> ? 0 : row0;
        const int out_rows                  = kIsBf16SingleSegOutput<Output> ? BM : rows;
        const int gid                       = lane >> 2;
        const int lid                       = lane & 3;
#pragma unroll
        for (int mi = 0; mi < Spec.mma_m(); ++mi) {
            const int lr    = wm * WM + mi * 16 + gid;
            const int out_r = out_row0 + lr;
            const int ep_r  = row0 + lr;
#pragma unroll
            for (int ni = 0; ni < Spec.mma_n(); ++ni) {
                const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                store_bf16_mma_fragment_warp<false, ShiftTail, PredicatedRows>(
                    tile_out, epilogue, out_r, ep_r, gt,
                    make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]),
                    out_rows, rows, tokens, first_tok);
            }
        }
    }
}

template <GemmKernelSpec Spec, bool Paired = false, class Output, class Epilogue>
inline void launch_bf16_tma_mma(const __nv_bfloat16* x, const __nv_bfloat16* w, Output output,
                                Epilogue epilogue, float* split_partials,
                                const RuntimeTileSchedule& sched, std::int32_t m, std::int32_t k,
                                std::int32_t n, int sm_count, int dev, cudaStream_t stream) {
    constexpr int BK       = Spec.tile.k;
    constexpr int kThreads = kBf16TmaThreads<Spec, Output, Epilogue, Paired>;
    constexpr bool kDirect =
        !Paired && (std::is_same_v<Output, ContiguousBf16Output> || kIsBf16SingleSegOutput<Output>);
    constexpr int kSmem = bf16_tma_total_smem_bytes_ex<Spec, kDirect, Output, Epilogue, Paired>();

    const bool pred_rows = (m % Spec.tile.m) != 0;
    const bool pred_k    = (k % BK) != 0;
    const bool full_toks = (n % Spec.tile.n) == 0;
    const bool shift_tail =
        (!full_toks) && (n > Spec.tile.n) && (sched.split_k_mode != common::SplitKMode::TailWave);

    const unsigned grid_x =
        (Spec.archetype == sm12x::KernelArchetype::PersistentTmaMma &&
         sched.split_k_mode == common::SplitKMode::None)
            ? static_cast<unsigned>(std::min<int>(sched.grid_ctas, sm_count * Spec.pipe.min_blocks))
            : static_cast<unsigned>(sched.grid_ctas);
    const dim3 grid(grid_x, 1, 1);
    const dim3 block(static_cast<unsigned>(kThreads), 1, 1);

    bool probed   = false;
    auto dispatch = [&]<bool FT, bool PR, bool PK, bool ST>() {
        auto launch_kernel = [&]<auto Kernel>() {
            if (sm12x::maybe_capture_occ(Kernel, kThreads, kSmem)) {
                probed = true;
                return;
            }
            const Bf16TmaDescriptors desc{
                make_bf16_tma_map<BK, PK>(w, m, k, Paired ? (Spec.tile.m / 2) : Spec.tile.m),
                make_bf16_tma_map<BK, PK>(x, n, k, Spec.tile.n),
            };
            common::prepare_shared<kSmem, Kernel, true>(dev);
            Kernel<<<grid, block, kSmem, stream>>>(desc, output, epilogue, split_partials, sched, m,
                                                   n);
            CUDA_CHECK(cudaGetLastError());
        };
        if constexpr (Spec.tma_pipe == TmaPipeMode::RegisterB) {
            launch_kernel.template operator()<
                bf16_tma_regb_kernel<Spec, FT, PR, PK, ST, Output, Epilogue, Paired>>();
        } else if constexpr (Spec.split_k == common::SplitKCapability::None) {
            launch_kernel.template operator()<
                bf16_tma_warpspec_kernel<Spec, FT, PR, PK, ST, false, Output, Epilogue, Paired>>();
        } else if (sched.split_k_mode == common::SplitKMode::None) {
            launch_kernel.template operator()<
                bf16_tma_warpspec_kernel<Spec, FT, PR, PK, ST, false, Output, Epilogue, Paired>>();
        } else {
            launch_kernel.template operator()<
                bf16_tma_warpspec_kernel<Spec, FT, PR, PK, ST, true, Output, Epilogue, Paired>>();
        }
    };

    if (!pred_rows && !pred_k) {
        if (full_toks) {
            dispatch.template operator()<true, false, false, false>();
        } else if (shift_tail) {
            dispatch.template operator()<true, false, false, true>();
        } else {
            dispatch.template operator()<false, false, false, false>();
        }
    } else if (!pred_k) {
        if (full_toks) {
            dispatch.template operator()<true, true, false, false>();
        } else {
            dispatch.template operator()<false, true, false, false>();
        }
    } else {
        if constexpr (BK == 64) {
            if (full_toks) {
                dispatch.template operator()<true, true, true, false>();
            } else {
                dispatch.template operator()<false, true, true, false>();
            }
        } else {
            throw std::invalid_argument("BF16 TMA BK>64 requires K % BK == 0");
        }
    }
    if (probed) { return; }

    if (sched.split_k_mode != common::SplitKMode::None) {
        if constexpr (Paired) {
            launch_split_k_swiglu_reduce(sched, split_partials, m / 2, n, Spec.tile.m, Spec.tile.n,
                                         output.data, epilogue.product, stream);
        } else {
            launch_bf16_split_k_reduce<Spec.tile.m, Spec.tile.n>(
                sched, split_partials, m, n, output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::sm12x::bf16
