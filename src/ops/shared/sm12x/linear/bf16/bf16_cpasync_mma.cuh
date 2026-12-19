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

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::bf16 {

__device__ __forceinline__ int bf16_cpasync_xor64_col(int row, int col) {
    return (col & ~63) + ((((col & 63) >> 3) ^ (row & 7)) << 3) + (col & 7);
}

template <GemmKernelSpec Spec, int ProdThreads = 0>
struct Bf16SpecSchedule {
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

template <GemmKernelSpec Spec>
constexpr int bf16_cpasync_smem_bytes() {
    constexpr int kStageBytes = Spec.pipe.stages * (Spec.tile.m + Spec.tile.n) * Spec.tile.k * 2;
    return kStageBytes;
}

template <GemmKernelSpec Spec, class Epilogue, bool Paired>
constexpr int bf16_cpasync_smem_bytes_paired() {
    constexpr int sb = bf16_cpasync_smem_bytes<Spec>();
    if constexpr (Paired) {
        constexpr int eb = Epilogue::template kSharedBytes<Bf16SpecSchedule<Spec, 0>>;
        return sb > eb ? sb : eb;
    } else {
        return sb;
    }
}

template <GemmKernelSpec Spec, bool FullM, bool FullN, bool FullK, class Output, class Epilogue,
          bool Paired = false, bool Streaming = false>
__device__ __forceinline__ void
bf16_cpasync_mma_body(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                      const Output& output, Epilogue epilogue, float* __restrict__ split_partials,
                      RuntimeTileSchedule sched, TileWork tw, std::int32_t rows,
                      std::int32_t runtime_k, std::int32_t tokens) {
    constexpr int BM       = Spec.tile.m;
    constexpr int BN       = Spec.tile.n;
    constexpr int BK       = Spec.tile.k;
    constexpr int WM       = Spec.warp.m;
    constexpr int WN       = Spec.warp.n;
    constexpr int S        = Spec.pipe.stages;
    constexpr int kWarpsN  = BN / WN;
    constexpr int kMmaM    = WM / 16;
    constexpr int kMmaN    = WN / 8;
    constexpr int kKSteps  = BK / 16;
    constexpr int kThreads = Spec.threads();
    static_assert(BM % WM == 0 && BN % WN == 0 && BK % 64 == 0);

    const int k         = Spec.static_k > 0 ? Spec.static_k : runtime_k;
    const int half_rows = rows >> 1;
    const int row0      = tw.tile_m * (Paired ? (BM / 2) : BM);
    const int tok0      = tw.tile_n * BN;
    const int k_begin   = tw.k_tile_begin;
    const int k_count   = tw.k_tile_end - tw.k_tile_begin;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto* a_base = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* b_base = a_base + S * BM * BK;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp / kWarpsN;
    const int wn     = warp - wm * kWarpsN;
    const int a_mat  = lane >> 3;
    const int a_rin  = lane & 7;
    const int a_roff = a_rin + ((a_mat & 1) << 3);
    const int a_coff = (a_mat >> 1) << 3;
    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    auto stage_tile = [&](int stage, int kt) {
        const int k0         = kt * BK;
        auto* as             = a_base + stage * BM * BK;
        auto* bs             = b_base + stage * BN * BK;
        constexpr int kWVecs = BM * (BK / 8);
        for (int item = tid; item < kWVecs; item += kThreads) {
            const int lr     = item / (BK / 8);
            const int k8     = (item - lr * (BK / 8)) * 8;
            const int lr_out = Paired ? ((lr < BM / 2) ? lr : (lr - BM / 2)) : lr;
            const int out_r  = row0 + lr_out;
            const int gr     = Paired ? ((lr < BM / 2) ? out_r : (half_rows + out_r)) : out_r;
            const int kk     = k0 + k8;
            auto* dst        = as + lr * BK + bf16_cpasync_xor64_col(lr, k8);
            if constexpr (FullM && FullK) {
                common::cp_async<16, Spec.weight_cache>(dst,
                                                        w + static_cast<std::int64_t>(gr) * k + kk);
            } else {
                const bool ok_r = FullM || (out_r < (Paired ? half_rows : rows));
                const int valid = ok_r && (FullK || kk < k) ? (FullK ? 16 : min(8, k - kk) * 2) : 0;
                if (valid == 16 &&
                    (reinterpret_cast<std::uintptr_t>(w + static_cast<std::int64_t>(gr) * k + kk) &
                     15U) == 0U) {
                    common::cp_async<16, Spec.weight_cache>(
                        dst, w + static_cast<std::int64_t>(gr) * k + kk);
                } else {
                    // Arbitrary alignment fallback (handles odd K like K=333 safely!)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst[i] = (ok_r && kk + i < k)
                                     ? w[static_cast<std::int64_t>(gr) * k + kk + i]
                                     : __float2bfloat16_rn(0.0F);
                    }
                }
            }
        }
        constexpr int kXVecs = BN * (BK / 8);
        for (int item = tid; item < kXVecs; item += kThreads) {
            const int lt = item / (BK / 8);
            const int k8 = (item - lt * (BK / 8)) * 8;
            const int gt = tok0 + lt;
            const int kk = k0 + k8;
            auto* dst    = bs + lt * BK + bf16_cpasync_xor64_col(lt, k8);
            if constexpr (FullN && FullK) {
                common::cp_async<16, Spec.act_cache>(dst,
                                                     x + static_cast<std::int64_t>(gt) * k + kk);
            } else {
                const bool ok_t = FullN || gt < tokens;
                const int valid = ok_t && (FullK || kk < k) ? (FullK ? 16 : min(8, k - kk) * 2) : 0;
                if (valid == 16 &&
                    (reinterpret_cast<std::uintptr_t>(x + static_cast<std::int64_t>(gt) * k + kk) &
                     15U) == 0U) {
                    common::cp_async<16, Spec.act_cache>(
                        dst, x + static_cast<std::int64_t>(gt) * k + kk);
                } else if (!ok_t) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst[i] = (kk + i < k) ? x[static_cast<std::int64_t>(gt) * k + kk + i]
                                              : __float2bfloat16_rn(0.0F);
                    }
                }
            }
        }
    };

    float acc[kMmaM][kMmaN][4] = {};

    const int pref = min(S - 1, k_count);
    for (int i = 0; i < pref; ++i) {
        stage_tile(i, k_begin + i);
        common::cp_commit();
    }

    for (int i = 0; i < k_count; ++i) {
        const int next_i = i + S - 1;
        if (next_i < k_count) {
            stage_tile(next_i % S, k_begin + next_i);
            common::cp_commit();
            common::cp_wait<S - 1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        const int stage = i % S;
        const auto* as  = a_base + stage * BM * BK;
        const auto* bs  = b_base + stage * BN * BK;

        unsigned a_frag[2][kMmaM][4];
        unsigned b_frag[2][kMmaN][2];
        auto load_step = [&](int ks, int buf) {
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int lr  = wm * WM + mi * 16 + a_roff;
                const int col = ks * 16 + a_coff;
                common::ldmatrix_x4(
                    a_frag[buf][mi][0], a_frag[buf][mi][1], a_frag[buf][mi][2], a_frag[buf][mi][3],
                    common::smem_addr(as + lr * BK + bf16_cpasync_xor64_col(lr, col)));
            }
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int lt  = wn * WN + ni * 8 + b_rin;
                const int col = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    b_frag[buf][ni][0], b_frag[buf][ni][1],
                    common::smem_addr(bs + lt * BK + bf16_cpasync_xor64_col(lt, col)));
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
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     a_frag[cur][mi][0], a_frag[cur][mi][1], a_frag[cur][mi][2],
                                     a_frag[cur][mi][3], b_frag[cur][ni][0], b_frag[cur][ni][1]);
                }
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int lid = lane & 3;
    if constexpr (Paired) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
        if (tw.is_split_partial) {
            if (sched.split_k_mode == common::SplitKMode::Uniform) {
                UniformSplitKPartialOutput po{split_partials, rows, tokens, tw.partial_slot};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int lr = wm * WM + mi * 16 + gid;
                    const int gr = (lr < BM / 2) ? (row0 + lr) : (half_rows + row0 + (lr - BM / 2));
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<FullM, FullN>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            rows, tokens);
                    }
                }
            } else {
                TailWavePartialOutput po{split_partials, tw.partial_slot, BM, BN, row0, tok0};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<FullM, FullN>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            rows, tokens);
                    }
                }
            }
            return;
        }
        common::cp_wait<0>();
        __syncthreads();
        epilogue.template finish_tile<Bf16SpecSchedule<Spec, 0>, FullM && FullN>(
            output, smem_raw, acc, row0, tok0, rows, tokens);
    } else {
        if (tw.is_split_partial) {
            if (threadIdx.x == 0) { pdl::trigger_dependents(); }
            if (sched.split_k_mode == common::SplitKMode::Uniform) {
                UniformSplitKPartialOutput po{split_partials, rows, tokens, tw.partial_slot};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<FullM, FullN>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            rows, tokens);
                    }
                }
            } else {
                TailWavePartialOutput po{split_partials, tw.partial_slot, BM, BN, row0, tok0};
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int gr = row0 + wm * WM + mi * 16 + gid;
#pragma unroll
                    for (int ni = 0; ni < kMmaN; ++ni) {
                        const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                        store_mma_fragment_scalar<FullM, FullN>(
                            po, IdentityEpilogue{}, gr, gt,
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                        acc[mi][ni][3]),
                            rows, tokens);
                    }
                }
            }
            return;
        }

        const auto tile_out = bind_bf16_tile_output(output, row0);
        const int out_row0  = kIsBf16SingleSegOutput<Output> ? 0 : row0;
        const int out_rows  = kIsBf16SingleSegOutput<Output> ? BM : rows;
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int lr    = wm * WM + mi * 16 + gid;
            const int out_r = out_row0 + lr;
            const int ep_r  = row0 + lr;
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int gt = tok0 + wn * WN + ni * 8 + 2 * lid;
                const float4 v =
                    make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                if constexpr (std::is_same_v<Output, ContiguousBf16Output> ||
                              kIsBf16SingleSegOutput<Output>) {
                    store_bf16_mma_fragment_warp<Streaming, false, !FullM>(
                        tile_out, epilogue, out_r, ep_r, gt, v, out_rows, rows, tokens);
                } else {
                    // Custom stores such as router scores retain the FP32 accumulator.
                    store_mma_fragment_scalar<FullM, FullN>(tile_out, epilogue, out_r, gt, v,
                                                            out_rows, tokens);
                }
            }
        }
    }
}

template <GemmKernelSpec Spec, bool FullM, bool FullN, bool FullK, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(Spec.threads(), Spec.pipe.min_blocks) void bf16_cpasync_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __grid_constant__ Output output, Epilogue epilogue, float* __restrict__ split_partials,
    RuntimeTileSchedule sched, std::int32_t rows, std::int32_t runtime_k, std::int32_t tokens) {
    const auto tile = decode_tile_work(sched, static_cast<int>(blockIdx.x));
    if (!tile.valid) { return; }
    bf16_cpasync_mma_body<Spec, FullM, FullN, FullK, Output, Epilogue, Paired>(
        x, w, output, epilogue, split_partials, sched, tile, rows, runtime_k, tokens);
}

template <GemmKernelSpec Spec, bool Paired = false, class Output, class Epilogue>
inline void launch_bf16_cpasync_mma(const __nv_bfloat16* x, const __nv_bfloat16* w, Output output,
                                    Epilogue epilogue, float* split_partials,
                                    const RuntimeTileSchedule& sched, std::int32_t m,
                                    std::int32_t k, std::int32_t n, int dev, cudaStream_t stream) {
    constexpr int kSmem = bf16_cpasync_smem_bytes_paired<Spec, Epilogue, Paired>();
    const bool full_m   = (m % Spec.tile.m) == 0;
    const bool full_n   = (n % Spec.tile.n) == 0;
    const bool full_k   = (k % Spec.tile.k) == 0;
    const dim3 grid(static_cast<unsigned>(sched.grid_ctas), 1, 1);
    const dim3 block(static_cast<unsigned>(Spec.threads()), 1, 1);

    bool probed = false;
    auto run    = [&]<bool FM, bool FN, bool FK>() {
        constexpr auto kernel = bf16_cpasync_mma_kernel<Spec, FM, FN, FK, Output, Epilogue, Paired>;
        if (sm12x::maybe_capture_occ(kernel, Spec.threads(), kSmem)) {
            probed = true;
            return;
        }
        common::prepare_shared<kSmem, kernel>(dev);
        kernel<<<grid, block, kSmem, stream>>>(x, w, output, epilogue, split_partials, sched, m, k,
                                                  n);
        CUDA_CHECK(cudaGetLastError());
    };
    if (full_m && full_n && full_k) {
        run.template operator()<true, true, true>();
    } else if (full_m && full_k) {
        run.template operator()<true, false, true>();
    } else {
        run.template operator()<false, false, false>();
    }
    if (probed) { return; }

    if (sched.split_k_mode != common::SplitKMode::None) {
        if constexpr (Paired) {
            launch_split_k_swiglu_reduce(sched, split_partials, m / 2, n, Spec.tile.m, Spec.tile.n,
                                         output.data, epilogue.product, stream);
        } else {
            launch_bf16_split_k_reduce<Spec.tile.m, Spec.tile.n>(sched, split_partials, m, n,
                                                                 output, epilogue, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::sm12x::bf16
