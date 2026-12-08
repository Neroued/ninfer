#pragma once
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"

#include "ops/shared/sm12x/linear/core/tile_scheduler.cuh"
#include "ops/shared/sm12x/linear/epilogue/epilogue.cuh"
#include "ops/shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"
#include "ops/shared/sm12x/linear/fp8_common/native_common.cuh"
#include "ops/shared/sm12x/linear/fp8_common/native_schedule.cuh"
#include "ops/shared/sm12x/linear/mxfp8/mxfp8_operands.cuh"
#include "ops/shared/sm12x/linear/mxfp8/mxfp8_pool.cuh"

#include <algorithm>
#include <type_traits>

namespace ninfer::ops::sm12x::mxfp8 {
using namespace ninfer::ops::sm12x::fp8_native;
using fp8_row::Fp8IdentityRows;
using fp8_row::Fp8TmaDescriptors;
using fp8_row::fp8_tma_map;

template <int Rows, int Tokens, int K, int Stages, bool TmaScales, bool DirectLdgScales = false>
struct Mxfp8TmaStageStorage {
    static constexpr int kScaleStages = (TmaScales && !DirectLdgScales) ? 2 : 0;
    static constexpr int kScaleBytes =
        DirectLdgScales
            ? 0
            : (TmaScales ? kScaleStages * (Rows + Tokens) * 16 : Stages * (Rows + Tokens) * (K / 32));
    static constexpr int kStorageBytes = Stages * (Rows + Tokens) * K + kScaleBytes;
    static constexpr int kBarrierBytes = 2 * (Stages + kScaleStages) * sizeof(std::uint64_t);
    static constexpr int kSharedBytes  = (kStorageBytes + 127) / 128 * 128 + kBarrierBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BlockRows, int BlockTokens, int BlockK = 128, int WarpRows = 32, int WarpTokens = 32,
          int Stages = 2, int MinBlocksPerSm = 1, int RasterGroupRows = 8, bool TmaScales = false,
          int FragmentStages = 2, int RasterGroupTokens = 0, bool DirectLdgScales = false>
struct Mxfp8A8TmaSchedule
    : NativeFp8MmaSchedule<BlockRows, BlockTokens, BlockK, WarpRows, WarpTokens, Stages,
                           MinBlocksPerSm, RasterGroupRows>,
      Mxfp8TmaStageStorage<BlockRows, BlockTokens, BlockK, Stages, TmaScales, DirectLdgScales> {
    static constexpr int kConsumerWarps      = (BlockRows / WarpRows) * (BlockTokens / WarpTokens);
    static constexpr int kConsumerThreads    = kConsumerWarps * 32;
    static constexpr int kProducerThreads    = 32;
    static constexpr int kThreads            = kConsumerThreads + kProducerThreads;
    static constexpr bool kTmaScales         = TmaScales && !DirectLdgScales;
    static constexpr bool kDirectLdgScales   = DirectLdgScales;
    static constexpr int kFragmentStages     = FragmentStages;
    static constexpr int kRasterGroupTokens  = RasterGroupTokens;
    static_assert(BlockK == 128 || BlockK == 256);
    static_assert(BlockRows <= 256 && BlockTokens <= 256);
    static_assert(kThreads <= 1024 && (FragmentStages == 1 || FragmentStages == 2));
};

struct NullSplitKTag {};

struct Mxfp8ScaledTmaDescriptors {
    CUtensorMap activation, weight, activation_scales, weight_scales;
};

template <bool TmaScales>
using Mxfp8TmaDescriptors =
    std::conditional_t<TmaScales, Mxfp8ScaledTmaDescriptors, Fp8TmaDescriptors>;

inline CUtensorMap mxfp8_scale_tma_map(const std::uint8_t* pointer, int rows, int k,
                                       int block_rows) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{static_cast<std::uint64_t>(k / 32),
                                     static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[]{static_cast<std::uint64_t>(k / 32)};
    const std::uint32_t box[]{16, static_cast<std::uint32_t>(block_rows)}, steps[]{1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
        strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("MXFP8 scale TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

template <class S>
struct Mxfp8TmaConsumerSchedule : S {
    static constexpr int kThreads         = S::kConsumerThreads;
    static constexpr int kProducerThreads = 0;
};

template <class S, class Rows>
inline constexpr int mxfp8_tma_panel_rows = [] {
    if constexpr (requires { Rows::kTmaRowsPerPanel; })
        return Rows::kTmaRowsPerPanel;
    else if constexpr (Rows::kPaired)
        return S::kBlockRows / 2;
    else
        return S::kBlockRows;
}();

template <class S, bool TmaScales>
using Mxfp8TmaStorage = Mxfp8TmaStageStorage<S::kBlockRows, S::kBlockTokens, S::kBlockK, S::kStages,
                                             TmaScales, S::kDirectLdgScales>;

template <class S, class Epilogue, bool TmaScales = S::kTmaScales>
inline constexpr int mxfp8_tma_scratch_bytes = [] {
    constexpr int epilogue = linear_epilogue_bytes<Mxfp8TmaConsumerSchedule<S>, Epilogue>;
    constexpr int staging  = Mxfp8TmaStorage<S, TmaScales>::kStorageBytes;
    constexpr int bytes    = staging > epilogue ? staging : epilogue;
    return (bytes + 127) / 128 * 128;
}();

template <int Rows>
__device__ __forceinline__ int mxfp8_tma_code_offset(int row, int col) {
    return (col / 128) * Rows * 128 + row * 128 + ((col & 127) ^ ((row & 7) * 16));
}

template <class S, class Rows>
__device__ __forceinline__ void
mxfp8_tma_scale_stage(const Mxfp8ScaledTmaDescriptors& maps, const Rows& rows, int row_begin,
                      int token_begin, int row_count, int group, unsigned char* weight_scales,
                      unsigned char* input_scales, std::uint64_t* full, std::uint64_t* empty) {
    constexpr int BR     = S::kBlockRows;
    constexpr int BT     = S::kBlockTokens;
    constexpr int Panels = mxfp8_tma_panel_rows<S, Rows>;
    const int slot       = group & 1;
    common::cta_mbarrier_wait(empty + slot, 1U ^ ((group / 2) & 1U));
    common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * 16);
    common::tma_load_2d(input_scales + slot * BT * 16, &maps.activation_scales, group * 16,
                        token_begin, full + slot);
#pragma unroll
    for (int row = 0; row < BR; row += Panels)
        common::tma_load_2d(weight_scales + slot * BR * 16 + row * 16, &maps.weight_scales,
                            group * 16, rows.weight_row(row_begin, row, row_count), full + slot);
}

template <class S, bool Full, bool TmaScales, bool SplitK, class Output, class Epilogue, class Rows>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void mxfp8_a8_tma_kernel(
    const __grid_constant__ Mxfp8TmaDescriptors<TmaScales> maps, Mxfp8A8Operands p, Output output,
    Epilogue epilogue, Rows rows, float* __restrict__ split_partials) {
    constexpr int BR              = S::kBlockRows;
    constexpr int BT              = S::kBlockTokens;
    constexpr int BK              = S::kBlockK;
    constexpr int ST              = S::kStages;
    constexpr int Groups          = BK / 32;
    constexpr int Words           = BK / 128;
    constexpr int SFSteps         = 512 / BK;
    constexpr int FS              = S::kFragmentStages;
    constexpr bool DirectLdg      = S::kDirectLdgScales;
    using Storage                 = Mxfp8TmaStorage<S, TmaScales>;
    constexpr int SC              = Storage::kScaleStages;
    constexpr int Panels          = mxfp8_tma_panel_rows<S, Rows>;
    using Consumer                = Mxfp8TmaConsumerSchedule<S>;
    constexpr int code_bytes      = ST * (BR + BT) * BK;
    constexpr int barrier_offset  = SplitK ? ((Storage::kStorageBytes + 127) / 128 * 128)
                                           : mxfp8_tma_scratch_bytes<S, Epilogue, TmaScales>;

    extern __shared__ __align__(128) unsigned char storage[];
    auto* weights       = storage;
    auto* inputs        = weights + ST * BR * BK;
    auto* weight_scales = storage + code_bytes;
    auto* input_scales  = weight_scales + (TmaScales ? SC * BR * 16 : ST * BR * Groups);
    auto* full          = reinterpret_cast<std::uint64_t*>(storage + barrier_offset);
    auto* empty         = full + ST;
    auto* sf_full       = empty + ST;
    auto* sf_empty      = sf_full + SC;

    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const bool producer = tid >= S::kConsumerThreads;
    int row_tile, token_tile;
    native_fp8_tile<S>(blockIdx.x, p.rows, p.tokens, row_tile, token_tile);
    const int row_begin   = row_tile * (BR / (Rows::kPaired ? 2 : 1));
    const int token_begin = token_tile * BT;
    if constexpr (!SplitK) {
        if constexpr (requires { output.clear_if_empty(0, 0, 0, 0); })
            if (output.clear_if_empty(row_begin, token_begin, min(BR, p.rows - row_begin),
                                      min(BT, p.tokens - token_begin)))
                return;
    }

    const int k             = S::kStaticK ? S::kStaticK : p.k;
    const int total_k_tiles = k / BK;
    int split_idx           = 0;
    int kt_begin            = 0;
    int k_tiles             = total_k_tiles;
    if constexpr (SplitK) {
        split_idx        = static_cast<int>(blockIdx.y);
        const int splits = static_cast<int>(gridDim.y);
        kt_begin         = (total_k_tiles * split_idx) / splits;
        const int kt_end = (total_k_tiles * (split_idx + 1)) / splits;
        k_tiles          = kt_end - kt_begin;
    }

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            common::cta_mbarrier_init(full + s, (TmaScales || DirectLdg) ? 1 : 33);
            common::cta_mbarrier_init(empty + s,
                                      (TmaScales || DirectLdg) ? S::kConsumerWarps : S::kConsumerThreads);
        }
#pragma unroll
        for (int s = 0; s < SC; ++s) {
            common::cta_mbarrier_init(sf_full + s, 1);
            common::cta_mbarrier_init(sf_empty + s, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    float accum[S::kMmaRows][S::kMmaTokens][4]{};
    if (producer) {
        if constexpr (TmaScales) {
            // Note: TmaScales is only enabled when !SplitK (since SplitK starts at arbitrary kt_begin)
            if (lane == 0)
                for (int group = 0; group < SC && group * SFSteps < k_tiles; ++group)
                    mxfp8_tma_scale_stage<S>(maps, rows, row_begin, token_begin, p.rows, group,
                                             weight_scales, input_scales, sf_full, sf_empty);
        }
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int kt_global = kt_begin + kt;
            const int slot      = kt % ST;
            common::cta_mbarrier_wait(empty + slot, 1U ^ ((kt / ST) & 1U));
            if (lane == 0) {
                if constexpr (TmaScales) {
                    if (kt % SFSteps == 0 && kt / SFSteps >= SC)
                        mxfp8_tma_scale_stage<S>(maps, rows, row_begin, token_begin, p.rows,
                                                 kt / SFSteps, weight_scales, input_scales, sf_full,
                                                 sf_empty);
                }
                common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + BT) * BK);
#pragma unroll
                for (int sector = 0; sector < Words; ++sector) {
                    common::tma_load_2d(inputs + slot * BT * BK + sector * BT * 128,
                                        &maps.activation, kt_global * BK + sector * 128,
                                        token_begin, full + slot);
#pragma unroll
                    for (int row = 0; row < BR; row += Panels) {
                        common::tma_load_2d(weights + slot * BR * BK + sector * BR * 128 +
                                                row * 128,
                                            &maps.weight, kt_global * BK + sector * 128,
                                            rows.weight_row(row_begin, row, p.rows), full + slot);
                    }
                }
            }
            if constexpr (!TmaScales && !DirectLdg) {
                for (int item = lane; item < BR * Words; item += 32) {
                    const int row        = item / Words;
                    const int word       = item % Words;
                    const int source_row = rows.weight_row(row_begin, row, p.rows);
                    const bool valid     = source_row < p.rows;
                    common::cp_async_zfill<4>(
                        weight_scales + slot * BR * Groups + item * 4,
                        p.scales + (valid ? static_cast<std::int64_t>(source_row) * (k / 32) +
                                                kt_global * Groups + word * 4
                                          : 0),
                        valid ? 4 : 0);
                }
                for (int item = lane; item < BT * Words; item += 32) {
                    const int token  = token_begin + item / Words;
                    const int word   = item % Words;
                    const bool valid = Full || token < p.tokens;
                    common::cp_async_zfill<4>(
                        input_scales + slot * BT * Groups + item * 4,
                        p.x_scales + (valid ? static_cast<std::int64_t>(token) * (k / 32) +
                                                  kt_global * Groups + word * 4
                                            : 0),
                        valid ? 4 : 0);
                }
                common::cp_commit();
                common::cp_wait<0>();
                common::cta_mbarrier_arrive(full + slot);
            }
        }
    } else {
        const int warp = tid >> 5;
        const int wr = warp / S::kWarpsTokens, wt = warp % S::kWarpsTokens;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int kt_global = kt_begin + kt;
            const int slot      = kt % ST;
            common::cta_mbarrier_wait(full + slot, (kt / ST) & 1U);
            const int sf_group = kt / SFSteps, sf_slot = sf_group & 1;
            if constexpr (TmaScales)
                if (kt % SFSteps == 0)
                    common::cta_mbarrier_wait(sf_full + sf_slot, (sf_group / 2) & 1U);
            const auto* ws = weights + slot * BR * BK;
            const auto* xs = inputs + slot * BT * BK;
            unsigned sw[S::kMmaRows][Words], sx[S::kMmaTokens][Words];
#pragma unroll
            for (int mi = 0; mi < S::kMmaRows; ++mi) {
                const int row =
                    wr * S::kWarpRows + mi * 16 + (lane >> 2) + ((lane & 3) == 1 ? 8 : 0);
#pragma unroll
                for (int word = 0; word < Words; ++word) {
                    if constexpr (DirectLdg) {
                        const int src_row = rows.weight_row(row_begin, row, p.rows);
                        sw[mi][word]      = (Full || src_row < p.rows)
                                                ? common::load_ldg<unsigned>(
                                                      p.scales +
                                                      static_cast<std::int64_t>(src_row) * (k / 32) +
                                                      kt_global * Groups + word * 4)
                                                : 0U;
                    } else {
                        sw[mi][word] = common::load_vec<unsigned>(
                            weight_scales +
                            (TmaScales ? sf_slot * BR * 16 + row * 16 + (kt % SFSteps) * Groups
                                       : slot * BR * Groups + row * Groups) +
                            word * 4);
                    }
                }
            }
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                const int token = wt * S::kWarpTokens + ni * 8 + (lane >> 2);
#pragma unroll
                for (int word = 0; word < Words; ++word) {
                    if constexpr (DirectLdg) {
                        const int src_tok = token_begin + token;
                        sx[ni][word]      = (Full || src_tok < p.tokens)
                                                ? common::load_ldg<unsigned>(
                                                      p.x_scales +
                                                      static_cast<std::int64_t>(src_tok) * (k / 32) +
                                                      kt_global * Groups + word * 4)
                                                : 0U;
                    } else {
                        sx[ni][word] = common::load_vec<unsigned>(
                            input_scales +
                            (TmaScales ? sf_slot * BT * 16 + token * 16 + (kt % SFSteps) * Groups
                                       : slot * BT * Groups + token * Groups) +
                            word * 4);
                    }
                }
            }

            if constexpr (S::kMmaRows * S::kMmaTokens >= 32 && FS == 1) {
                // Stream bf[2][2] (4 regs instead of 16) so 256x128 / 128x256 stay STACK:0!
                unsigned af[S::kMmaRows][4];
                unsigned bf[2][2];
                auto load_b = [&](int buf, int step, int ni) {
                    const int token = wt * S::kWarpTokens + ni * 8 + (lane & 7);
                    const int col   = step * 32 + ((lane >> 3) & 1) * 16;
                    common::ldmatrix_x2(bf[buf][0], bf[buf][1],
                                        common::smem_addr(xs + mxfp8_tma_code_offset<BT>(token, col)));
                };
#pragma unroll
                for (int step = 0; step < Groups; ++step) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int row =
                            wr * S::kWarpRows + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        const int col = step * 32 + (lane >> 4) * 16;
                        common::ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                            common::smem_addr(ws + mxfp8_tma_code_offset<BR>(row, col)));
                    }
                    load_b(0, step, 0);
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int cur = ni & 1;
                        if (ni + 1 < S::kMmaTokens) { load_b(cur ^ 1, step, ni + 1); }
                        const unsigned sb = sx[ni][step / 4];
#pragma unroll
                        for (int mi = 0; mi < S::kMmaRows; ++mi) {
                            const unsigned sa = sw[mi][step / 4];
                            auto& a           = accum[mi][ni];
                            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[mi][0], af[mi][1],
                                                        af[mi][2], af[mi][3], bf[cur][0], bf[cur][1],
                                                        sa, sb, step % 4);
                        }
                    }
                }
            } else {
                unsigned af[FS][S::kMmaRows][4], bf[FS][S::kMmaTokens][2];
                const auto load = [&](int frag, int step) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int row =
                            wr * S::kWarpRows + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        const int col = step * 32 + (lane >> 4) * 16;
                        common::ldmatrix_x4(
                            af[frag][mi][0], af[frag][mi][1], af[frag][mi][2], af[frag][mi][3],
                            common::smem_addr(ws + mxfp8_tma_code_offset<BR>(row, col)));
                    }
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int token = wt * S::kWarpTokens + ni * 8 + (lane & 7);
                        const int col   = step * 32 + ((lane >> 3) & 1) * 16;
                        common::ldmatrix_x2(
                            bf[frag][ni][0], bf[frag][ni][1],
                            common::smem_addr(xs + mxfp8_tma_code_offset<BT>(token, col)));
                    }
                };
                if constexpr (FS == 2) load(0, 0);
#pragma unroll
                for (int step = 0; step < Groups; ++step) {
                    const int frag = FS == 1 ? 0 : step & 1;
                    if constexpr (FS == 1)
                        load(0, step);
                    else if (step + 1 < Groups)
                        load(frag ^ 1, step + 1);
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const unsigned sa = sw[mi][step / 4];
#pragma unroll
                        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                            const unsigned sb = sx[ni][step / 4];
                            auto& a           = accum[mi][ni];
                            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], af[frag][mi][0],
                                                        af[frag][mi][1], af[frag][mi][2],
                                                        af[frag][mi][3], bf[frag][ni][0],
                                                        bf[frag][ni][1], sa, sb, step % 4);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if constexpr (!TmaScales && !DirectLdg) {
                common::cta_mbarrier_arrive(empty + slot);
            } else if (lane == 0) {
                common::cta_mbarrier_arrive(empty + slot);
                if constexpr (TmaScales) {
                    if (kt % SFSteps == SFSteps - 1) common::cta_mbarrier_arrive(sf_empty + sf_slot);
                }
            }
        }
    }
    __syncthreads();
    if (producer) return;

    if constexpr (SplitK) {
        const int warp = tid >> 5;
        const int wr = warp / S::kWarpsTokens, wt = warp % S::kWarpsTokens;
        const std::int64_t split_base =
            static_cast<std::int64_t>(split_idx) * static_cast<std::int64_t>(p.rows) * p.tokens;
        const auto store_p = [&](int r, int tok, float val) {
            if (Full || (r < p.rows && tok < p.tokens)) {
                split_partials[split_base + static_cast<std::int64_t>(tok) * p.rows + r] = val;
            }
        };
#pragma unroll
        for (int mi = 0; mi < S::kMmaRows; ++mi) {
            const int r0 = row_begin + wr * S::kWarpRows + mi * 16 + (lane >> 2);
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                const int t0 = token_begin + wt * S::kWarpTokens + ni * 8 + ((lane & 3) << 1);
                const auto& a = accum[mi][ni];
                store_p(r0, t0, a[0]);
                store_p(r0, t0 + 1, a[1]);
                store_p(r0 + 8, t0, a[2]);
                store_p(r0 + 8, t0 + 1, a[3]);
            }
        }
    } else {
        native_fp8_finish<Consumer, Full>(output, epilogue, storage, accum, row_begin, token_begin,
                                          p.rows, p.tokens);
    }
}

template <class S, bool PaddedCodes = false, class Output, class Epilogue,
          class Rows = Fp8IdentityRows>
void launch_mxfp8_a8_tma(const Mxfp8A8Operands& p, Output output, Epilogue epilogue,
                         float* split_partials, const RuntimeTileSchedule& sched,
                         cudaStream_t stream, Rows rows = {}) {
    constexpr int panel = mxfp8_tma_panel_rows<S, Rows>;
    static_assert(panel > 0 && panel % 8 == 0 && S::kBlockRows % panel == 0);
    validate_native_fp8<S>(p);
    if (!p.x_scales || reinterpret_cast<std::uintptr_t>(p.x) % 16 ||
        reinterpret_cast<std::uintptr_t>(p.codes) % 16 ||
        reinterpret_cast<std::uintptr_t>(p.x_scales) % 4 ||
        reinterpret_cast<std::uintptr_t>(p.scales) % 4 || p.k % S::kBlockK)
        throw std::invalid_argument("MXFP8 TMA requires aligned codes/scales and complete K tiles");
    const auto blocks = static_cast<std::int64_t>(common::div_up(p.rows, S::kBlockRows)) *
                        common::div_up(p.tokens, S::kBlockTokens);
    if (blocks > 2147483647LL) throw std::invalid_argument("MXFP8 TMA grid exceeds CUDA grid.x");

    const int k_tiles    = p.k / S::kBlockK;
    int effective_splits = 1;
    if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::Uniform &&
        sched.uniform_splits > 1) {
        effective_splits = std::min<int>(sched.uniform_splits, k_tiles);
    }

    if (effective_splits >= 2) {
        const auto launch_sk = [&]<bool Full>(std::bool_constant<Full>) {
            const int code_tokens =
                PaddedCodes ? mxfp8_a8_padded_tokens(p.tokens, S::kBlockTokens) : p.tokens;
            const Fp8TmaDescriptors maps{
                fp8_tma_map(p.x, code_tokens, p.k, S::kBlockTokens, 128),
                fp8_tma_map(p.codes, p.rows, p.k, panel, 128),
            };
            constexpr auto kernel = mxfp8_a8_tma_kernel<S, Full, false, true, NullSplitKTag, NullSplitKTag, Rows>;
            constexpr int bytes   = Mxfp8TmaStorage<S, false>::kSharedBytes;
            const auto shared     = common::prepare_shared<bytes, kernel, true>();
            const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(effective_splits));
            kernel<<<grid, S::kThreads, shared, stream>>>(maps, p, NullSplitKTag{}, NullSplitKTag{}, rows,
                                                          split_partials);
            CUDA_CHECK(cudaGetLastError());
        };
        if (p.tokens % S::kBlockTokens == 0 && p.rows % S::kBlockRows == 0)
            launch_sk(std::true_type{});
        else
            launch_sk(std::false_type{});

        RuntimeTileSchedule eff_sched = sched;
        eff_sched.split_k_mode        = common::SplitKMode::Uniform;
        eff_sched.uniform_splits      = effective_splits;
        launch_split_k_reduce(eff_sched, split_partials, p.rows, p.tokens, S::kBlockRows,
                              S::kBlockTokens, output, epilogue, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto dispatch_unsplit = [&](auto active_ep) {
        using ActiveEp = decltype(active_ep);
        const auto launch = [&]<bool TmaScales, bool Full>(std::bool_constant<TmaScales>,
                                                           std::bool_constant<Full>) {
            const auto maps = [&] {
                const int code_tokens =
                    PaddedCodes ? mxfp8_a8_padded_tokens(p.tokens, S::kBlockTokens) : p.tokens;
                const auto xmap = fp8_tma_map(p.x, code_tokens, p.k, S::kBlockTokens, 128);
                const auto wmap = fp8_tma_map(p.codes, p.rows, p.k, panel, 128);
                if constexpr (TmaScales)
                    return Mxfp8ScaledTmaDescriptors{
                        xmap, wmap, mxfp8_scale_tma_map(p.x_scales, p.tokens, p.k, S::kBlockTokens),
                        mxfp8_scale_tma_map(p.scales, p.rows, p.k, panel)};
                else
                    return Fp8TmaDescriptors{xmap, wmap};
            }();
            constexpr auto kernel =
                mxfp8_a8_tma_kernel<S, Full, TmaScales, false, Output, ActiveEp, Rows>;
            constexpr int bytes = mxfp8_tma_scratch_bytes<S, ActiveEp, TmaScales> +
                                  Mxfp8TmaStorage<S, TmaScales>::kBarrierBytes;
            const auto shared = common::prepare_shared<bytes, kernel, true>();
            kernel<<<static_cast<unsigned>(blocks), S::kThreads, shared, stream>>>(
                maps, p, output, active_ep, rows, nullptr);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto selected = [&]<bool TmaScales>(std::bool_constant<TmaScales> ts) {
            if (p.tokens % S::kBlockTokens == 0 && p.rows % S::kBlockRows == 0)
                launch(ts, std::true_type{});
            else
                launch(ts, std::false_type{});
        };
        if constexpr (S::kTmaScales) {
            if (p.k % 512 == 0 && reinterpret_cast<std::uintptr_t>(p.scales) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(p.x_scales) % 16 == 0) {
                selected(std::true_type{});
                return;
            }
        }
        selected(std::false_type{});
    };

    if ((p.rows & 15) == 0) {
        dispatch_unsplit(make_warp_fragment_store<true, true>(epilogue));
    } else {
        dispatch_unsplit(epilogue);
    }
}

} // namespace ninfer::ops::sm12x::mxfp8
