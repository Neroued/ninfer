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
#include "shared/sm12x/linear/epilogue/epilogue.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::bf16 {

__device__ __forceinline__ int bf16_xor64_col(int row, int col) {
    return (col & ~63) + ((((col & 63) >> 3) ^ (row & 7)) << 3) + (col & 7);
}

template <GemmKernelSpec Spec>
constexpr int bf16_sliced_k_smem_bytes() {
    constexpr int kBlockK        = Spec.tile.k * Spec.warp.k_warps;
    constexpr int kStageElems    = (Spec.tile.m + Spec.tile.n) * kBlockK;
    constexpr int kStageBytes    = Spec.pipe.stages * kStageElems * 2;
    constexpr int kReduceBytes   = Spec.warp.k_warps * Spec.tile.m * Spec.tile.n * 4;
    return kStageBytes > kReduceBytes ? kStageBytes : kReduceBytes;
}

template <GemmKernelSpec Spec, bool FullM, bool FullN, bool FullK, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(Spec.threads(), Spec.pipe.min_blocks) void bf16_sliced_k_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, Output output,
    Epilogue epilogue, RuntimeTileSchedule sched, std::int32_t rows, std::int32_t runtime_k,
    std::int32_t tokens) {
    constexpr int BM       = Spec.tile.m;
    constexpr int BN       = Spec.tile.n;
    constexpr int kWarpK   = Spec.tile.k;
    constexpr int kKWarps  = Spec.warp.k_warps;
    constexpr int kBlockK  = kWarpK * kKWarps;
    constexpr int S        = Spec.pipe.stages;
    constexpr int kMmaM    = BM / 16;
    constexpr int kMmaN    = BN / 8;
    constexpr int kThreads = Spec.threads();
    static_assert(BM % 16 == 0 && BN % 8 == 0 && kWarpK % 16 == 0);
    static_assert(kKWarps >= 2 && kKWarps <= 16);

    const TileWork tw = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tw.valid) { return; }

    const int k         = Spec.static_k > 0 ? Spec.static_k : runtime_k;
    const int half_rows = rows >> 1;
    const int k_groups  = common::div_up(k, kBlockK);
    const int row0      = tw.tile_m * (Paired ? (BM / 2) : BM);
    const int tok0      = tw.tile_n * BN;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* staging = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* partial = reinterpret_cast<float*>(smem_raw);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_k0  = warp * kWarpK;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_roff   = a_rin + ((a_mat & 1) << 3);
    const int a_coff   = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const int phase =
        (sched.k_phase_stride > 0 && k_groups > 1)
            ? static_cast<int>((static_cast<std::int64_t>(tw.tile_m) * sched.k_phase_stride) %
                               k_groups)
            : 0;

    constexpr int kStageElems = (BM + BN) * kBlockK;

    auto stage_group = [&](int stage, int g) {
        int og = g + phase;
        if (og >= k_groups) { og -= k_groups; }
        const int k0 = og * kBlockK;
        auto* as     = staging + stage * kStageElems;
        auto* bs     = as + BM * kBlockK;

        constexpr int kWVecs = BM * (kBlockK / 8);
        for (int item = tid; item < kWVecs; item += kThreads) {
            const int lr  = item / (kBlockK / 8);
            const int k8  = (item - lr * (kBlockK / 8)) * 8;
            const int lr_out = Paired ? ((lr < BM / 2) ? lr : (lr - BM / 2)) : lr;
            const int out_r  = row0 + lr_out;
            const int gr     = Paired ? ((lr < BM / 2) ? out_r : (half_rows + out_r)) : out_r;
            const int kk     = k0 + k8;
            auto* dst        = as + lr * kBlockK + bf16_xor64_col(lr, k8);
            if constexpr (FullM && FullK) {
                common::cp_async<16, Spec.weight_cache>(
                    dst, w + static_cast<std::int64_t>(gr) * k + kk);
            } else {
                const bool ok_r = FullM || (out_r < (Paired ? half_rows : rows));
                const int valid = ok_r && (FullK || kk < k) ? (FullK ? 16 : min(8, k - kk) * 2) : 0;
                common::cp_async_zfill<16, Spec.weight_cache>(
                    dst,
                    w + static_cast<std::int64_t>(ok_r ? gr : 0) * k + (kk < k ? kk : 0), valid);
            }
        }
        constexpr int kXVecs = BN * (kBlockK / 8);
        for (int item = tid; item < kXVecs; item += kThreads) {
            const int lt  = item / (kBlockK / 8);
            const int k8  = (item - lt * (kBlockK / 8)) * 8;
            const int gt  = tok0 + lt;
            const int kk  = k0 + k8;
            auto* dst     = bs + lt * kBlockK + bf16_xor64_col(lt, k8);
            if constexpr (FullN && FullK) {
                common::cp_async<16, Spec.act_cache>(
                    dst, x + static_cast<std::int64_t>(gt) * k + kk);
            } else {
                const bool ok_t = FullN || gt < tokens;
                const int valid = ok_t && (FullK || kk < k) ? (FullK ? 16 : min(8, k - kk) * 2) : 0;
                common::cp_async_zfill<16, Spec.act_cache>(
                    dst,
                    x + static_cast<std::int64_t>(ok_t ? gt : 0) * k + (kk < k ? kk : 0), valid);
            }
        }
    };

    float acc[kMmaM][kMmaN][4] = {};

    const int prefetch_n = min(S - 1, k_groups);
    for (int s = 0; s < prefetch_n; ++s) {
        stage_group(s, s);
        common::cp_commit();
    }

    for (int g = 0; g < k_groups; ++g) {
        const int next_g = g + S - 1;
        if (next_g < k_groups) {
            stage_group(next_g % S, next_g);
            common::cp_commit();
            common::cp_wait<S - 1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        const int stage = g % S;
        const auto* as  = staging + stage * kStageElems;
        const auto* bs  = as + BM * kBlockK;

        constexpr int kKSteps = kWarpK / 16;
        unsigned a_frag[2][kMmaM][4];
        unsigned b_frag[2][kMmaN][2];

        auto load_step = [&](int ks, int buf) {
            const int k_base = warp_k0 + ks * 16;
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int lr  = mi * 16 + a_roff;
                const int col = k_base + a_coff;
                common::ldmatrix_x4(a_frag[buf][mi][0], a_frag[buf][mi][1], a_frag[buf][mi][2],
                                    a_frag[buf][mi][3],
                                    common::smem_addr(as + lr * kBlockK + bf16_xor64_col(lr, col)));
            }
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int lt  = ni * 8 + b_rin;
                const int col = k_base + b_koff;
                common::ldmatrix_x2(b_frag[buf][ni][0], b_frag[buf][ni][1],
                                    common::smem_addr(bs + lt * kBlockK + bf16_xor64_col(lt, col)));
            }
        };

        load_step(0, 0);
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < kKSteps) { load_step(ks + 1, cur ^ 1); }
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2], a_frag[cur][mi][3], b_frag[cur][ni][0], b_frag[cur][ni][1]);
                }
            }
        }
        __syncthreads();
    }

    // Reduce k_warps partial fragments in SMEM
    constexpr int kTileElems = BM * BN;
    auto* my_slot            = partial + warp * kTileElems;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int lr = mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int lt                        = ni * 8 + 2 * lid;
            my_slot[lt * BM + lr]               = acc[mi][ni][0];
            my_slot[(lt + 1) * BM + lr]         = acc[mi][ni][1];
            my_slot[lt * BM + (lr + 8)]         = acc[mi][ni][2];
            my_slot[(lt + 1) * BM + (lr + 8)]   = acc[mi][ni][3];
        }
    }
    __syncthreads();

    if constexpr (requires { epilogue.template finish_sliced<Spec>(output, partial, row0, tok0, tokens); }) {
        epilogue.template finish_sliced<Spec>(output, partial, row0, tok0, tokens);
    } else if constexpr (Paired) {
        constexpr int kHalfM    = BM / 2;
        constexpr int kOutElems = kHalfM * BN;
        for (int idx = tid; idx < kOutElems; idx += kThreads) {
            const int lt = idx / kHalfM;
            const int lr = idx - lt * kHalfM;
            const int gr = row0 + lr;
            const int gt = tok0 + lt;
            if ((FullM || gr < half_rows) && (FullN || gt < tokens)) {
                const int g_off = lt * BM + lr;
                const int u_off = g_off + kHalfM;
                float g_sum     = partial[g_off];
                float u_sum     = partial[u_off];
#pragma unroll
                for (int kw = 1; kw < kKWarps; ++kw) {
                    g_sum += partial[kw * kTileElems + g_off];
                    u_sum += partial[kw * kTileElems + u_off];
                }
                output.store(gr, gt, epilogue.apply_pair(gr, gt, g_sum, u_sum));
            }
        }
    } else {
        if (tid == 0) { pdl::trigger_dependents(); }
        // A thread reduces the same output row in each pass. Segment
        // boundaries may be inside the CTA, so bind at row granularity.
        static_assert(kThreads % BM == 0);
        const auto& dst = [&]() -> decltype(auto) {
            if constexpr (std::is_same_v<Output, SplitBf16Output>) {
                return output.bind_tile(row0 + tid % BM, 1).as_shifted();
            } else {
                return output;
            }
        }();
        for (int idx = tid; idx < kTileElems; idx += kThreads) {
            const int lt = idx / BM;
            const int lr = idx - lt * BM;
            const int gr = row0 + lr;
            const int gt = tok0 + lt;
            if ((FullM || gr < rows) && (FullN || gt < tokens)) {
                float sum = partial[idx];
#pragma unroll
                for (int kw = 1; kw < kKWarps; ++kw) { sum += partial[kw * kTileElems + idx]; }
                dst.store(gr, gt, epilogue.apply(gr, gt, sum));
            }
        }
    }
}

template <GemmKernelSpec Spec, bool Paired = false, class Output, class Epilogue>
inline void launch_bf16_sliced_k_mma(const __nv_bfloat16* x, const __nv_bfloat16* w, Output output,
                                     Epilogue epilogue, const RuntimeTileSchedule& sched,
                                     std::int32_t m, std::int32_t k, std::int32_t n,
                                     int dev, cudaStream_t stream) {
    constexpr int kBlockK  = Spec.tile.k * Spec.warp.k_warps;
    constexpr int kSmem    = bf16_sliced_k_smem_bytes<Spec>();
    if (sm12x::maybe_capture_occ(
            bf16_sliced_k_mma_kernel<Spec, true, true, true, Output, Epilogue, Paired>,
            Spec.threads(), kSmem)) {
        return;
    }
    const bool full_m      = (m % Spec.tile.m) == 0;
    const bool full_n      = (n % Spec.tile.n) == 0;
    const bool full_k      = (k % kBlockK) == 0;
    const dim3 grid(static_cast<unsigned>(sched.grid_ctas), 1, 1);
    const dim3 block(static_cast<unsigned>(Spec.threads()), 1, 1);

    auto run = [&]<bool FM, bool FN, bool FK>() {
        constexpr auto kernel =
            bf16_sliced_k_mma_kernel<Spec, FM, FN, FK, Output, Epilogue, Paired>;
        common::prepare_shared<kSmem, kernel>(dev);
        kernel<<<grid, block, kSmem, stream>>>(x, w, output, epilogue, sched, m, k, n);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full_m && full_n && full_k) {
        run.template operator()<true, true, true>();
    } else if (full_m && full_k) {
        run.template operator()<true, false, true>();
    } else {
        run.template operator()<false, false, false>();
    }
}

} // namespace ninfer::ops::sm12x::bf16
