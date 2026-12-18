#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

#include "pdl.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_operands.cuh"
#include "shared/sm12x/linear/fp8_common/native_common.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"
#include <cuda.h>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::fp8_block {
using namespace ninfer::ops::sm12x::fp8_native;
using fp8_row::Fp8TmaDescriptors;
using fp8_row::fp8_tma_map;
using fp8_row::fp8_mma_shared_byte;

enum class Bf16MmaSwizzle : std::uint8_t { Plain, Tma128 };

template <class Schedule>
__device__ __forceinline__ int bf16_mma_shared_col(int row, int col) {
    const int chunk = (row * Schedule::kBlockK + col) / 64;
    return (col & ~63) + ((((col & 63) >> 3) ^ (chunk & 7)) << 3) + (col & 7);
}

template <class Schedule>
inline CUtensorMap bf16_tma_map(const __nv_bfloat16* pointer, int rows, int k, int block_rows,
                                int block_k) {
    CUtensorMap result{};
    const std::uint64_t dimensions[]{64, static_cast<std::uint64_t>(k / 64),
                                     static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[]{128, static_cast<std::uint64_t>(k) * 2};
    const std::uint32_t box[]{64, static_cast<std::uint32_t>(block_k / 64),
                              static_cast<std::uint32_t>(block_rows)};
    const std::uint32_t steps[]{1, 1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<__nv_bfloat16*>(pointer),
        dimensions, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("FP8 block BF16 TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

template <int BR, int BT, int BK, int WR, int WT, int ST, int GR = 8>
struct Fp8BlockA16TmaSchedule : NativeFp8MmaSchedule<BR, BT, BK, WR, WT, ST, 1, GR> {
    static constexpr int kConsumerWarps   = (BR / WR) * (BT / WT);
    static constexpr int kConsumerThreads = kConsumerWarps * 32;
    // A full producer group can return its unused registers to the two
    // consumer groups holding both scaled and unscaled accumulators.
    static constexpr int kProducerThreads = kConsumerWarps == 8 && BK == 128 ? 128 : 32;
    static constexpr int kThreads         = kConsumerThreads + kProducerThreads;
    static constexpr bool kTmaSwizzle     = true;
    static constexpr int kSegmentsPerRow  = BK / 16;
    static constexpr auto kSwizzle        = Bf16MmaSwizzle::Tma128;
    static constexpr int kStorageBytes    = ST * (BR + 2 * BT) * BK;
    static_assert(128 % BR == 0 && BT <= 256 && kThreads <= 1024);
    static_assert(BK == 64 || BK == 128);
};

template <class S>
struct Fp8BlockTmaConsumerSchedule : S {
    static constexpr int kThreads         = S::kConsumerThreads;
    static constexpr int kProducerThreads = 0;
    static constexpr bool kConsumerSubset = true;
};
template <class S, class E>
inline constexpr int fp8_block_tma_scratch_bytes = [] {
    constexpr int bytes =
        linear_epilogue_bytes<Fp8BlockTmaConsumerSchedule<S>, E> > S::kStorageBytes
            ? linear_epilogue_bytes<Fp8BlockTmaConsumerSchedule<S>, E>
            : S::kStorageBytes;
    return (bytes + 127) / 128 * 128;
}();

template <class S, bool Full, bool Partial, class O, class E, bool PairedRows = false>
__device__ __forceinline__ void
fp8_block_a16_tma_body(const Fp8TmaDescriptors& maps, Fp8BlockA16Operands<> p, O output, E epilogue,
                       int token_offset, int ri, int ti, int first_k_tile, int tiles,
                       float* partials) {
    constexpr int BR = S::kBlockRows, BT = S::kBlockTokens, BK = S::kBlockK, ST = S::kStages;
    static_assert(!PairedRows || (!Partial && (S::kWarpsRows % 2) == 0));
    extern __shared__ __align__(128) unsigned char raw[];
    auto* weights = raw;
    auto* inputs  = reinterpret_cast<__nv_bfloat16*>(raw + ST * BR * BK);
    auto* full    = reinterpret_cast<std::uint64_t*>(raw + fp8_block_tma_scratch_bytes<S, E>);
    auto* empty   = full + ST;
    const int rb = ri * (PairedRows ? BR / 2 : BR), tb = token_offset + ti * BT,
              K   = S::kStaticK ? S::kStaticK : p.k;
    const int tid = threadIdx.x, lane = tid & 31;
    const bool producer = tid >= S::kConsumerThreads;
    if (tid == 0) {
#pragma unroll
        for (int slot = 0; slot < ST; ++slot) {
            common::cta_mbarrier_init(full + slot, 1);
            common::cta_mbarrier_init(empty + slot, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (producer) {
        if constexpr (S::kProducerThreads == 128) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
            if (tid >= S::kConsumerThreads + 32) { return; }
        }
#pragma unroll 1
        for (int kt = 0; kt < tiles; ++kt) {
            int slot = kt % ST;
            common::cta_mbarrier_wait(empty + slot, 1U ^ ((kt / ST) & 1U));
            if (lane == 0) {
                common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + 2 * BT) * BK);
                common::tma_load_2d(weights + slot * BR * BK, &maps.weight,
                                    (kt + first_k_tile) * BK, rb, full + slot);
                if constexpr (PairedRows)
                    common::tma_load_2d(weights + slot * BR * BK + BR / 2 * BK, &maps.weight,
                                        (kt + first_k_tile) * BK, rb + p.rows / 2, full + slot);
                common::tma_load_3d(inputs + slot * BT * BK, &maps.activation, 0,
                                    (kt + first_k_tile) * (BK / 64), tb, full + slot);
            }
        }
        return;
    }
    if constexpr (S::kProducerThreads == 128) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    }
    float accum[S::kMmaRows][S::kMmaTokens][4]{};
    {
        const int warp = tid >> 5, wr = warp / S::kWarpsTokens, wt = warp % S::kWarpsTokens;
        // Keep the unscaled FP32 sum across both K64 transfers. Apply the represented
        // scale only after the complete K128 group, matching the K128 arithmetic.
        float partial[S::kMmaRows][S::kMmaTokens][4]{};
#pragma unroll 1
        for (int kt = 0; kt < tiles; ++kt) {
            int slot = kt % ST;
            common::cta_mbarrier_wait(full + slot, (kt / ST) & 1U);
            const auto* ws = weights + slot * BR * BK;
            const auto* xs = inputs + slot * BT * BK;
            unsigned af[S::kMmaRows][4], bf[S::kMmaTokens][2];
            const auto load = [&](int kk) {
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const int row   = wr * S::kWarpRows + r * 16 + (lane >> 2),
                              col   = kk + (lane & 3) * 2;
                    const auto pair = [&](int row, int col) {
                        return common::fp8_e4m3x2_to_bf16x2_bits(common::load_vec<std::uint16_t>(
                            ws + row * BK + fp8_mma_shared_byte<S>(row, col)));
                    };
                    af[r][0] = pair(row, col);
                    af[r][1] = pair(row + 8, col);
                    af[r][2] = pair(row, col + 8);
                    af[r][3] = pair(row + 8, col + 8);
                }
#pragma unroll
                for (int t = 0; t < S::kMmaTokens; ++t) {
                    const int row = wt * S::kWarpTokens + t * 8 + (lane & 7),
                              col = kk + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x2(
                        bf[t][0], bf[t][1],
                        common::smem_addr(xs + row * BK + bf16_mma_shared_col<S>(row, col)));
                }
            };
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                load(kk);
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
#pragma unroll
                    for (int t = 0; t < S::kMmaTokens; ++t) {
                        auto& a = partial[r][t];
                        common::mma_bf16(a[0], a[1], a[2], a[3], af[r][0], af[r][1], af[r][2],
                                         af[r][3], bf[t][0], bf[t][1]);
                    }
                }
            }
            if ((kt + 1) % (128 / BK) == 0) {
                // Each row warp stays within a represented N128 scale group. Paired
                // tiles load the second half from its own physical row range.
                const int scale_row = rb + (PairedRows && wr >= S::kWarpsRows / 2 ? p.rows / 2 : 0);
                const float scale = load_fp8_block_scale(
                    p.scales,
                    std::int64_t(scale_row / 128) * (K / 128) + (kt + first_k_tile) * BK / 128,
                    p.scale_is_bf16);
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
#pragma unroll
                    for (int t = 0; t < S::kMmaTokens; ++t) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            accum[r][t][j]   = fmaf(partial[r][t][j], scale, accum[r][t][j]);
                            partial[r][t][j] = 0;
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) common::cta_mbarrier_arrive(empty + slot);
        }
    }
    asm volatile("bar.sync 1, %0;" ::"r"(S::kConsumerThreads) : "memory");

    if (tid == 0) { pdl::trigger_dependents(); }
    if constexpr (Partial) {
#pragma unroll
        for (int r = 0; r < S::kMmaRows; ++r)
#pragma unroll
            for (int t = 0; t < S::kMmaTokens; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    partials[((r * S::kMmaTokens + t) * 4 + j) * S::kConsumerThreads + tid] =
                        accum[r][t][j];
    } else if constexpr (std::is_same_v<O, SplitBf16Output>) {
        // Single-segment invariant guaranteed by router (split_bm_gcd % BR == 0).
        const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, rb);
        const ShiftedContiguousBf16Output fast_out{bound.data, bound.ld, -rb};
        native_fp8_finish<Fp8BlockTmaConsumerSchedule<S>, Full>(
            fast_out, epilogue, raw, accum, rb, tb, p.rows, token_offset + p.tokens);
    } else {
        native_fp8_finish<Fp8BlockTmaConsumerSchedule<S>, Full>(
            output, epilogue, raw, accum, rb, tb, p.rows, token_offset + p.tokens);
    }
}

template <class S, bool Full, class O, class E, bool PairedRows = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void fp8_block_a16_tma_kernel(
    const __grid_constant__ Fp8TmaDescriptors maps, Fp8BlockA16Operands<> p, O output, E epilogue,
    int token_offset) {
    const int k = S::kStaticK ? S::kStaticK : p.k;
    int ri = 0, ti = 0;
    native_fp8_tile<S>(static_cast<int>(blockIdx.x), p.rows, p.tokens, ri, ti);
    fp8_block_a16_tma_body<S, Full, false, O, E, PairedRows>(
        maps, p, output, epilogue, token_offset, ri, ti, 0, k / S::kBlockK, nullptr);
}

template <class S, bool Full, class O, class E, bool PairedRows = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void fp8_block_a16_tma_scheduled_kernel(
    const __grid_constant__ Fp8TmaDescriptors maps, Fp8BlockA16Operands<> p, O output, E epilogue,
    int token_offset, RuntimeTileSchedule sched) {
    const int k = S::kStaticK ? S::kStaticK : p.k;
    int ri = 0, ti = 0;
    decode_raster_coords(sched, static_cast<int>(blockIdx.x), ri, ti);
    fp8_block_a16_tma_body<S, Full, false, O, E, PairedRows>(
        maps, p, output, epilogue, token_offset, ri, ti, 0, k / S::kBlockK, nullptr);
}

template <class S, bool PairedRows = false>
Fp8TmaDescriptors fp8_block_a16_tma_descriptors(const Fp8BlockA16Operands<>& p) {
    validate_native_fp8<S>(p);
    if (p.rows % 128)
        throw std::invalid_argument("FP8 block TMA requires N aligned to 128");
    return Fp8TmaDescriptors{
        bf16_tma_map<S>(p.x, p.tokens, p.k, S::kBlockTokens, S::kBlockK),
        fp8_tma_map(p.codes, p.rows, p.k, S::kBlockRows / (PairedRows ? 2 : 1), S::kBlockK)};
}

template <class S, class E>
inline constexpr int fp8_block_a16_tma_bytes =
    fp8_block_tma_scratch_bytes<S, E> + 2 * S::kStages * sizeof(std::uint64_t);

// Descriptors and scratch are launch-owned. Transfer slices cannot split a K128 scale group.
template <class S, bool PairedRows = false, class O, class E>
void launch_fp8_block_a16_tma(const Fp8BlockA16Operands<>& p, O output, E epilogue,
                              const RuntimeTileSchedule& sched, int dev, cudaStream_t stream) {
    constexpr int bytes = fp8_block_a16_tma_bytes<S, E>;
    static_assert(bytes <= 99 * 1024);
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full_tokens = (p.tokens % S::kBlockTokens) == 0;
        if (full_tokens) {
            (void)sm12x::maybe_capture_occ(
                fp8_block_a16_tma_scheduled_kernel<S, true, O, E, PairedRows>, S::kThreads, bytes);
        } else {
            (void)sm12x::maybe_capture_occ(
                fp8_block_a16_tma_scheduled_kernel<S, false, O, E, PairedRows>, S::kThreads, bytes);
        }
        return;
    }
    const auto maps = fp8_block_a16_tma_descriptors<S, PairedRows>(p);
    const common::RasterPlan rp{sched.raster_order,
                                sched.group_size > 0 ? sched.group_size : S::kRasterGroupRows};
    common::for_each_token_slice(p.tokens, S::kBlockTokens, [&](int offset, int count) {
        auto slice       = p;
        slice.tokens     = count;
        const auto s_sch = make_runtime_schedule(p.rows, count, p.k, S::kBlockRows,
                                                 S::kBlockTokens, S::kBlockK, rp, {});
        const auto blocks = static_cast<unsigned>(s_sch.grid_ctas);
        const auto run = [&]<bool Full>() {
            constexpr auto fn = fp8_block_a16_tma_scheduled_kernel<S, Full, O, E, PairedRows>;
            common::prepare_shared<bytes, fn, true>(dev);
            fn<<<blocks, S::kThreads, bytes, stream>>>(maps, slice, output, epilogue, offset,
                                                       s_sch);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % S::kBlockTokens == 0)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    });
}

template <class S, bool PairedRows = false, class O, class E>
void launch_fp8_block_a16_tma(const Fp8BlockA16Operands<>& p, O output, E epilogue,
                              int dev, cudaStream_t stream) {
    RuntimeTileSchedule default_sched{};
    default_sched.raster_order = common::RasterOrder::GroupedRows;
    default_sched.group_size   = S::kRasterGroupRows;
    launch_fp8_block_a16_tma<S, PairedRows>(p, output, epilogue, default_sched, dev, stream);
}
} // namespace ninfer::ops::sm12x::fp8_block
