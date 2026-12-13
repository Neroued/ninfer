#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

// Unified native row-split TMA Prefetch MMA kernel for Q4_G64_FP16, Q5_G64_FP16,
// and Q6_G64_FP16 with optional Uniform Split-K support.
// Independent raw-code and activation TMA pipelines consume native row-split weights;
// scales (and high bits for Q5/Q6) stay in registers while only the current decoded
// BF16 weight tile lives in shared memory.

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/launch.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::sm12x::row_split {

struct NullSplitKTag {};

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks = 1, int StaticK = 4096,
          int CodeGroup = 2, int RasterRows = 16, int Lookahead = 4, int KPhaseStride = 1,
          int BlockK = 64, int InputStages = 2>
struct RowSplitA16TmaPrefetchSchedule {
    static constexpr int kBlockRows = Rows, kBlockTokens = Tokens, kBlockK = BlockK,
                         kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int kWarpGridRows = Rows / WarpRows, kWarpGridTokens = Tokens / WarpTokens;
    static constexpr int kWarps = kWarpGridRows * kWarpGridTokens, kThreads = kWarps * 32;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8,
                         kMmaKSteps      = BlockK / 16;
    static constexpr int kMinBlocksPerSm = MinBlocks, kStaticK = StaticK, kCodeGroup = CodeGroup,
                         kPhaseStride = KPhaseStride, kCodeStages = 2, kRasterRows = RasterRows,
                         kLookahead = Lookahead, kInputStages = InputStages;
    static constexpr int kSharedBytes =
        ((BlockK * (2 * Rows + 2 * InputStages * Tokens + Rows * CodeGroup) +
          8 * (InputStages + kCodeStages) + 1023) /
         1024) *
        1024;
    static_assert(Rows > 0 && Tokens > 0 && MinBlocks > 0 && Lookahead > 0 && RasterRows >= 0);
    static_assert(CodeGroup == 1 || CodeGroup == 2);
    static_assert(KPhaseStride >= 0);
    static_assert(Rows % WarpRows == 0 && Tokens % WarpTokens == 0 && WarpRows % 16 == 0 &&
                  WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(InputStages == 1 || InputStages == 2);
    static_assert(StaticK == 0 || (StaticK >= 256 && StaticK % (2 * BlockK * CodeGroup) == 0));
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class S>
struct RowSplitA16TmaPrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[S::kBlockRows * S::kBlockK];
    alignas(1024) __nv_bfloat16 activations[S::kInputStages][S::kBlockTokens * S::kBlockK];
    alignas(
        128) std::uint8_t codes[S::kCodeStages][S::kBlockRows * (S::kBlockK / 2) * S::kCodeGroup];
    alignas(8) std::uint64_t ready[S::kInputStages], codes_ready[S::kCodeStages];
};

template <int BlockK, int Rows>
__device__ __forceinline__ int row_split_tma_shared_index(int row, int col) {
    if constexpr (BlockK == 64) return row * 64 + common::swizzle_xor_64(row, col);
    return ((col / 64) * Rows + row) * 64 + common::swizzle_xor_64(row, col % 64);
}

union alignas(16) RowSplitTmaBf16x8Bits {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

struct alignas(128) RowSplitA16TmaDescriptors {
    CUtensorMap x, codes;
};

inline CUtensorMap row_split_a16_tensor_map(const char* label, void* address,
                                            CUtensorMapDataType type, std::uint64_t columns,
                                            std::uint64_t rows, std::uint64_t stride,
                                            std::uint32_t tile_columns, std::uint32_t tile_rows,
                                            CUtensorMapSwizzle swizzle) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{columns, rows}, strides[]{stride};
    const std::uint32_t box[]{tile_columns, tile_rows}, step[]{1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, type, 2, address, dimensions, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string(label) + " A16 TMA descriptor: " +
                                 (name ? name : "CUDA driver error"));
    }
    return result;
}

template <class Traits, class Cfg, bool Full, bool SplitK, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void row_split_a16_tma_prefetch_kernel(
    typename Traits::Operands operands, const __grid_constant__ RowSplitA16TmaDescriptors maps,
    Output output, Epilogue epilogue, float* __restrict__ split_partials, int token_begin,
    int token_count) {
    const int m = operands.rows, k = Cfg::kStaticK > 0 ? Cfg::kStaticK : operands.k,
              n                     = token_begin + token_count;
    const int half_m                = m >> 1;
    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int kOutputRowsPerCta = Paired ? (BM / 2) : BM;

    using Storage = RowSplitA16TmaPrefetchStorage<Cfg>;
    static_assert(sizeof(Storage) == Cfg::kSharedBytes);
    extern __shared__ __align__(1024) unsigned char scratch[];
    auto& storage     = *reinterpret_cast<Storage*>(scratch);
    auto& As          = storage.weights;
    auto& Bs          = storage.activations;
    auto& Cr          = storage.codes;
    auto& ready       = storage.ready;
    auto& codes_ready = storage.codes_ready;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / Cfg::kWarpGridTokens;
    const int wn   = warp % Cfg::kWarpGridTokens;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    int bx = blockIdx.x, by = blockIdx.y;
    if constexpr (Cfg::kRasterRows > 0) {
        const int linear = int(blockIdx.y) * int(gridDim.x) + int(blockIdx.x);
        const int span   = Cfg::kRasterRows * int(gridDim.y);
        const int group  = linear / span;
        const int first  = group * Cfg::kRasterRows;
        const int active = min(Cfg::kRasterRows, int(gridDim.x) - first);
        const int within = linear - group * span;
        bx               = first + within % active;
        by               = within / active;
    }
    const int m0           = bx * kOutputRowsPerCta;
    const int n0           = token_begin + by * BN;
    const int kg           = k / 64;
    constexpr int Group    = Cfg::kCodeGroup, Stages = Cfg::kCodeStages;
    const int total_groups = k / (BK * Group);

    int group_begin  = 0;
    int slice_groups = total_groups;
    int split_idx    = 0;
    if constexpr (SplitK) {
        split_idx            = static_cast<int>(blockIdx.z);
        const int splits     = static_cast<int>(gridDim.z);
        constexpr int g_step = (Group == 1) ? 2 : 1;
        const int pair_units = total_groups / g_step;
        group_begin          = ((pair_units * split_idx) / splits) * g_step;
        const int group_end  = ((pair_units * (split_idx + 1)) / splits) * g_step;
        slice_groups         = group_end - group_begin;
    }
    const int nkt        = slice_groups * Group;
    const int tile_begin = group_begin * Group;

    // Rotate complete quantization groups within this slice while pairing codes, scales, and X.
    const int phase_group = (bx * Cfg::kPhaseStride) % slice_groups;
    const int phase_tile  = phase_group * Group;
    const auto k_index    = [&](int tile) {
        const int idx = tile + phase_tile;
        return tile_begin + (idx >= nkt ? idx - nkt : idx);
    };
    const auto code_index = [&](int group) {
        const int idx = group + phase_group;
        return group_begin + (idx >= slice_groups ? idx - slice_groups : idx);
    };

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

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    if (tid == 0) {
        for (int i = 0; i < Cfg::kInputStages; ++i) common::cta_mbarrier_init(&ready[i], 1);
        for (int i = 0; i < Stages; ++i) common::cta_mbarrier_init(&codes_ready[i], 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    auto issue_x = [&](int stage, int kt) {
        if (tid == 0) {
            auto* barrier = &ready[stage];
            common::cta_mbarrier_arrive_expect_tx(barrier, BN * BK * 2);
#pragma unroll
            for (int sector = 0; sector < BK / 64; ++sector)
                common::tma_load_2d(Bs[stage] + sector * BN * 64, &maps.x,
                                    k_index(kt) * BK + sector * 64, n0, barrier);
        }
    };
    auto prefetch_codes = [&](int group) {
        if (group < slice_groups) {
            if (tid == 0) {
                const int c_col = code_index(group) * Group * BK / 2;
                asm volatile(
                    "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                        &maps.codes),
                    "r"(c_col), "r"(m0)
                    : "memory");
                if constexpr (Paired) {
                    asm volatile(
                        "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                            &maps.codes),
                        "r"(c_col), "r"(m0 + half_m)
                        : "memory");
                }
            }
        }
    };
    for (int group = 0; group < Cfg::kLookahead; ++group) prefetch_codes(group);
    auto issue_codes = [&](int stage, int group) {
        prefetch_codes(group + Cfg::kLookahead);
        if (tid == 0) {
            auto* barrier = &codes_ready[stage];
            const int c_col = code_index(group) * Group * BK / 2;
            common::cta_mbarrier_arrive_expect_tx(barrier, BM * (BK / 2) * Group);
            if constexpr (Paired) {
                common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
                common::tma_load_2d(Cr[stage] + (BM / 2) * (BK / 2) * Group, &maps.codes, c_col,
                                    m0 + half_m, barrier);
            } else {
                common::tma_load_2d(Cr[stage], &maps.codes, c_col, m0, barrier);
            }
        }
    };

    constexpr int ScaleVecs = (BM * (BK / 8) + Cfg::kThreads - 1) / Cfg::kThreads;
    typename Traits::template StageState<ScaleVecs> state;
    auto stage_scales = [&]<int Slot>(int kt) {
        const bool valid = (kt < nkt);
        const int k_tile = valid ? k_index(kt) : 0;
#pragma unroll
        for (int v = 0; v < ScaleVecs; ++v) {
            const int item = tid + v * Cfg::kThreads;
            if (item < BM * (BK / 8)) {
                const int row   = item / (BK / 8);
                const int chunk = item - row * (BK / 8);
                const int grow  = Paired
                                      ? ((row < BM / 2) ? (m0 + row)
                                                        : (m0 + half_m + (row - BM / 2)))
                                      : (m0 + row);
                Traits::template stage_item<Slot, BK>(operands, state, v, grow, kg, k, k_tile,
                                                      chunk, valid);
            }
        }
    };
    auto dequant_w = [&]<int Slot>(int kt) {
        constexpr int kChunksPerRow = BK / 8;
#pragma unroll
        for (int v = 0; v < ScaleVecs; ++v) {
            const int item = tid + v * Cfg::kThreads;
            if (item >= BM * kChunksPerRow) continue;
            const int row         = item / kChunksPerRow;
            const int chunk       = item - row * kChunksPerRow;
            const int col         = chunk * 8;
            const unsigned packed = *reinterpret_cast<const unsigned*>(
                &Cr[(kt / Group) % Stages][row * BK * Group / 2 + (kt % Group) * BK / 2 + col / 2]);
            common::store_vec(
                &As[row_split_tma_shared_index<BK, BM>(row, col)],
                Traits::template decode_eight<Slot>(packed, state, v));
        }
    };

    stage_scales.template operator()<0>(0);
    stage_scales.template operator()<1>(1);
    for (int stage = 0; stage < Cfg::kInputStages; ++stage) {
        if (stage < nkt) issue_x(stage, stage);
    }
    for (int stage = 0; stage < Stages; ++stage) {
        if (stage < slice_groups) issue_codes(stage, stage);
    }

    auto compute = [&]<int Slot>(int kt) {
        constexpr int InputSlot = Slot % Cfg::kInputStages;
        if (tid == 0) common::cta_mbarrier_wait(&ready[InputSlot], (kt / Cfg::kInputStages) & 1);
        if (kt % Group == 0 && tid == 0)
            common::cta_mbarrier_wait(&codes_ready[(kt / Group) % Stages],
                                      ((kt / Group) / Stages) & 1);
        __syncthreads();
        dequant_w.template operator()<Slot>(kt);
        unsigned reg_b[KSUB][NT][2];
#pragma unroll
        for (int ks = 0; ks < KSUB; ++ks) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + b_rin, bc = ks * 16 + b_koff;
                common::ldmatrix_x2(
                    reg_b[ks][ni][0], reg_b[ks][ni][1],
                    common::smem_addr(&Bs[InputSlot][row_split_tma_shared_index<BK, BN>(br, bc)]));
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (kt + 2 < nkt) stage_scales.template operator()<Slot>(kt + 2);
        if (kt + Cfg::kInputStages < nkt) issue_x(InputSlot, kt + Cfg::kInputStages);
        if (kt % Group == Group - 1 && kt / Group + Stages < slice_groups)
            issue_codes((kt / Group) % Stages, kt / Group + Stages);

        {
            unsigned af[2][4];
            const auto load_a = [&](int slot, int mi, int ks) {
                const int ar = wm * WM + mi * 16 + a_rowoff, ac = ks * 16 + a_coloff;
                common::ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                    common::smem_addr(&As[row_split_tma_shared_index<BK, BM>(ar, ac)]));
            };
            load_a(0, 0, 0);
#pragma unroll
            for (int fragment = 0; fragment < KSUB * MT; ++fragment) {
                const int slot = fragment & 1, mi = fragment % MT, ks = fragment / MT;
                if (fragment + 1 < KSUB * MT)
                    load_a(slot ^ 1, (fragment + 1) % MT, (fragment + 1) / MT);
#pragma unroll
                for (int ni = 0; ni < NT; ++ni)
                    common::mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                     af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                     reg_b[ks][ni][0], reg_b[ks][ni][1]);
            }
        }
    };
#pragma unroll 1
    for (int kt = 0; kt < nkt; kt += 2) {
        compute.template operator()<0>(kt);
        compute.template operator()<1>(kt + 1);
    }

    if constexpr (SplitK) {
        const std::int64_t split_base =
            static_cast<std::int64_t>(split_idx) * static_cast<std::int64_t>(m) * operands.tokens;
        const auto store_partial = [&](int row, int token, float value) {
            if (Full || (row < m && token < n)) {
                split_partials[split_base + static_cast<std::int64_t>(token) * m + row] = value;
            }
        };
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int c0   = n0 + wn * WN + ni * 8 + 2 * lid;
                const float* a = acc[mi][ni];
                store_partial(r0, c0, a[0]);
                store_partial(r0, c0 + 1, a[1]);
                store_partial(r0 + 8, c0, a[2]);
                store_partial(r0 + 8, c0 + 1, a[3]);
            }
        }
    } else if constexpr (Paired) {
        epilogue.template finish_tile<Cfg, Full>(output, scratch, acc, m0, n0, m, n);
    } else {
        const auto& output_tile = linear_output_tile<kOutputRowsPerCta>(output, m0);
        if constexpr (requires {
                          epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0,
                                                                   m, n);
                      }) {
            epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0, m, n);
        } else {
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

template <class Traits, class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_row_split_a16_tma_prefetch(const typename Traits::Operands& operands, Output output,
                                       Epilogue epilogue, float* split_partials,
                                       const RuntimeTileSchedule& sched, int dev, cudaStream_t stream) {
    if (sm12x::occ_probe_active()) [[unlikely]] {
        if constexpr (!Paired) {
            constexpr int bytes = linear_mma_shared_bytes<Schedule, Epilogue>;
            (void)sm12x::maybe_capture_occ(
                row_split_a16_tma_prefetch_kernel<Traits, Schedule, true, false, Output, Epilogue, false>,
                Schedule::kThreads, bytes);
        }
        return;
    }
    Traits::validate(operands);
    if ((Schedule::kStaticK > 0 && operands.k != Schedule::kStaticK) ||
        operands.padded_k != operands.k || operands.k < 256 ||
        operands.k % (2 * Schedule::kBlockK * Schedule::kCodeGroup) != 0)
        throw std::invalid_argument(std::string(Traits::kLabel) +
                                    " A16 prefetched TMA requires matching padding-free K");
    if (operands.rows % Schedule::kBlockRows != 0)
        throw std::invalid_argument(std::string(Traits::kLabel) +
                                    " A16 prefetched TMA requires complete row tiles");

    RowSplitA16TmaDescriptors maps;
    maps.x = row_split_a16_tensor_map(Traits::kLabel, const_cast<__nv_bfloat16*>(operands.x),
                                      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, operands.k, operands.tokens,
                                      std::uint64_t(operands.k) * 2, 64, Schedule::kBlockTokens,
                                      CU_TENSOR_MAP_SWIZZLE_128B);
    maps.codes = row_split_a16_tensor_map(
        Traits::kLabel, const_cast<std::uint8_t*>(operands.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        operands.k / 2, operands.rows, operands.k / 2,
        (Schedule::kBlockK / 2) * Schedule::kCodeGroup,
        Paired ? (Schedule::kBlockRows / 2) : Schedule::kBlockRows,
        CU_TENSOR_MAP_SWIZZLE_NONE);

    int effective_splits = 1;
    if constexpr (!Paired) {
        if (split_partials != nullptr && sched.split_k_mode == common::SplitKMode::Uniform &&
            sched.uniform_splits > 1) {
            const int total_groups = operands.k / (Schedule::kBlockK * Schedule::kCodeGroup);
            constexpr int g_step   = (Schedule::kCodeGroup == 1) ? 2 : 1;
            const int pair_units   = total_groups / g_step;
            effective_splits       = std::min<int>(sched.uniform_splits, pair_units);
        }
    }

    if constexpr (!Paired) {
        if (effective_splits >= 2) {
            common::for_each_token_slice(
                operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
                    const dim3 grid(operands.rows / Schedule::kBlockRows,
                                    common::div_up(count, Schedule::kBlockTokens), effective_splits);
                    const auto launch = [&]<bool Full>(std::bool_constant<Full>) {
                        constexpr auto kernel =
                            row_split_a16_tma_prefetch_kernel<Traits, Schedule, Full, true,
                                                              NullSplitKTag, NullSplitKTag, false>;
                        constexpr int bytes = Schedule::kSharedBytes;
                        static_assert(bytes == sizeof(RowSplitA16TmaPrefetchStorage<Schedule>) &&
                                      bytes <= 99 * 1024);
                        (void)common::prepare_shared<bytes, kernel>(dev);
                        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                            operands, maps, NullSplitKTag{}, NullSplitKTag{}, split_partials,
                            offset, count);
                        CUDA_CHECK(cudaGetLastError());
                    };
                    if (count % Schedule::kBlockTokens == 0)
                        launch(std::true_type{});
                    else
                        launch(std::false_type{});
                });
            RuntimeTileSchedule eff_sched = sched;
            eff_sched.split_k_mode        = common::SplitKMode::Uniform;
            eff_sched.uniform_splits      = effective_splits;
            launch_split_k_reduce(eff_sched, split_partials, operands.rows, operands.tokens,
                                  Schedule::kBlockRows, Schedule::kBlockTokens, output, epilogue,
                                  stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    auto dispatch = [&](auto active_ep) {
        using ActiveEp = decltype(active_ep);
        common::for_each_token_slice(
            operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
                const dim3 grid(operands.rows / Schedule::kBlockRows,
                                common::div_up(count, Schedule::kBlockTokens));
                const auto launch = [&]<bool Full>(std::bool_constant<Full>) {
                    constexpr auto kernel =
                        row_split_a16_tma_prefetch_kernel<Traits, Schedule, Full, false, Output,
                                                          ActiveEp, Paired>;
                    constexpr int bytes = []() constexpr {
                        if constexpr (Paired) {
                            constexpr int s = Schedule::kSharedBytes;
                            constexpr int e = ActiveEp::template kSharedBytes<Schedule>;
                            constexpr int m = s > e ? s : e;
                            return ((m + 1023) / 1024) * 1024;
                        } else {
                            return linear_mma_shared_bytes<Schedule, ActiveEp>;
                        }
                    }();
                    static_assert(bytes >= sizeof(RowSplitA16TmaPrefetchStorage<Schedule>) &&
                                  bytes <= 99 * 1024);
                    (void)common::prepare_shared<bytes, kernel>(dev);
                    kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                        operands, maps, output, active_ep, nullptr, offset, count);
                    CUDA_CHECK(cudaGetLastError());
                };
                if (count % Schedule::kBlockTokens == 0)
                    launch(std::true_type{});
                else
                    launch(std::false_type{});
            });
    };
    if constexpr (Paired) {
        dispatch(epilogue);
    } else {
        dispatch(make_cta_warp_store<true>(epilogue));
    }
}

} // namespace ninfer::ops::sm12x::row_split
