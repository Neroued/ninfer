#pragma once

// Independent raw-code TMA and activation TMA pipelines consume native row-split Q6.
// Scales and high bits stay pipelined in registers; only the current scaled BF16 weight tile is shared.
// No weight repack, device allocation, or global workspace is needed.
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/shared/sm12x/linear/epilogue/compat.cuh"
#include "ops/shared/sm12x/linear/q6/q6_operands.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <string>

namespace ninfer::ops::sm12x::q6 {
template <int Rows, int Tokens, int WarpRows, int WarpTokens, int MinBlocks = 1, int StaticK = 0,
          int CodeGroup = 2, int RasterRows = 16, int Lookahead = 4, int KPhaseStride = 1,
          int BlockK = 64, int InputStages = 2>
struct Q6A16TmaPrefetchSchedule {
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
struct Q6A16TmaPrefetchStorage {
    alignas(1024) __nv_bfloat16 weights[S::kBlockRows * S::kBlockK];
    alignas(1024) __nv_bfloat16 activations[S::kInputStages][S::kBlockTokens * S::kBlockK];
    alignas(
        128) std::uint8_t codes[S::kCodeStages][S::kBlockRows * (S::kBlockK / 2) * S::kCodeGroup];
    alignas(8) std::uint64_t ready[S::kInputStages], codes_ready[S::kCodeStages];
};

template <int BlockK, int Rows>
__device__ __forceinline__ int q6_tma_shared_index(int row, int col) {
    if constexpr (BlockK == 64) return row * 64 + common::swizzle_xor_64(row, col);
    return ((col / 64) * Rows + row) * 64 + common::swizzle_xor_64(row, col % 64);
}

union alignas(16) Q6TmaBf16x8Bits {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

__device__ __forceinline__ uint4 q6_tma_decode_eight(unsigned packed, std::uint16_t high_bits,
                                                     std::uint16_t scale_bits) {
    const float scale      = __half2float(__ushort_as_half(scale_bits));
    const float bias       = -32800.0f * scale;
    const unsigned h0      = static_cast<unsigned>(high_bits);
    const unsigned h1      = h0 >> 2;
    const unsigned even_hi = ((h0 & 0x0003u) << 4) | ((h0 & 0x0030u) << 8) |
                             ((h0 & 0x0300u) << 12) | ((h0 & 0x3000u) << 16);
    const unsigned odd_hi  = ((h1 & 0x0003u) << 4) | ((h1 & 0x0030u) << 8) |
                             ((h1 & 0x0300u) << 12) | ((h1 & 0x3000u) << 16);
    const unsigned even    = ((packed & 0x0f0f0f0fu) | even_hi) ^ 0x20202020u;
    const unsigned odd     = (((packed >> 4) & 0x0f0f0f0fu) | odd_hi) ^ 0x20202020u;
    const auto value       = [&](unsigned word, unsigned selector) {
        return __fmaf_rn(__uint_as_float(__byte_perm(word, 0x47000000u, selector)), scale, bias);
    };
    Q6TmaBf16x8Bits decoded;
    decoded.pair[0] = __floats2bfloat162_rn(value(even, 0x7504), value(odd, 0x7504));
    decoded.pair[1] = __floats2bfloat162_rn(value(even, 0x7514), value(odd, 0x7514));
    decoded.pair[2] = __floats2bfloat162_rn(value(even, 0x7524), value(odd, 0x7524));
    decoded.pair[3] = __floats2bfloat162_rn(value(even, 0x7534), value(odd, 0x7534));
    return decoded.raw;
}

struct alignas(128) Q6A16TmaDescriptors {
    CUtensorMap x, codes;
};

inline CUtensorMap q6_a16_tensor_map(void* address, CUtensorMapDataType type, std::uint64_t columns,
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
        throw std::runtime_error(std::string("Q6 A16 TMA descriptor: ") +
                                 (name ? name : "CUDA driver error"));
    }
    return result;
}

template <class S>
inline CUtensorMap q6_tma_activation_map(const Q6LinearOperands& p) {
    return q6_a16_tensor_map(const_cast<__nv_bfloat16*>(p.x), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.k,
                             p.tokens, std::uint64_t(p.k) * 2, 64, S::kBlockTokens,
                             CU_TENSOR_MAP_SWIZZLE_128B);
}

template <class Cfg, bool Full, class Output, class Epilogue>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q6_a16_tma_prefetch_kernel(
    Q6LinearOperands operands, const __grid_constant__ Q6A16TmaDescriptors maps, Output output,
    Epilogue epilogue, int token_begin, int token_count) {
    const auto* __restrict__ scales = operands.scales;
    const auto* __restrict__ high   = operands.high;
    const int m = operands.rows, k = Cfg::kStaticK > 0 ? Cfg::kStaticK : operands.k,
              n                     = token_begin + token_count;
    constexpr int BM                = Cfg::kBlockRows;
    constexpr int BN                = Cfg::kBlockTokens;
    constexpr int BK                = Cfg::kBlockK;
    constexpr int WM                = Cfg::kWarpRows;
    constexpr int WN                = Cfg::kWarpTokens;
    constexpr int MT                = Cfg::kMmaRows;
    constexpr int NT                = Cfg::kMmaTokens;
    constexpr int KSUB              = Cfg::kMmaKSteps;
    constexpr int kOutputRowsPerCta = BM;

    using Storage = Q6A16TmaPrefetchStorage<Cfg>;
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
    const int m0        = bx * kOutputRowsPerCta;
    const int n0        = token_begin + by * BN;
    const int kg        = k / 64;
    constexpr int Group = Cfg::kCodeGroup, Stages = Cfg::kCodeStages;
    const int part_groups = k / (BK * Group);
    const int part_tiles  = part_groups * Group;

    const int phase_group = (bx * Cfg::kPhaseStride) % part_groups;
    const int phase_tile  = phase_group * Group;
    const auto k_index    = [&](int tile) {
        const int idx = tile + phase_tile;
        return idx >= part_tiles ? idx - part_tiles : idx;
    };
    const auto code_index = [&](int group) {
        const int idx = group + phase_group;
        return idx >= part_groups ? idx - part_groups : idx;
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
        if (group < part_groups) {
            if (tid == 0)
                asm volatile(
                    "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(
                        &maps.codes),
                    "r"(code_index(group) * Group * BK / 2), "r"(m0)
                    : "memory");
        }
    };
    for (int group = 0; group < Cfg::kLookahead; ++group) prefetch_codes(group);
    auto issue_codes = [&](int stage, int group) {
        prefetch_codes(group + Cfg::kLookahead);
        if (tid == 0) {
            auto* barrier = &codes_ready[stage];
            common::cta_mbarrier_arrive_expect_tx(barrier, BM * BK * Group / 2);
            common::tma_load_2d(Cr[stage], &maps.codes, code_index(group) * Group * BK / 2, m0,
                                barrier);
        }
    };

    constexpr int ScaleVecs = (BM * (BK / 8) + Cfg::kThreads - 1) / Cfg::kThreads;
    std::uint16_t scale_regs[2][ScaleVecs];
    std::uint16_t high_regs[2][ScaleVecs];
    auto stage_scales = [&]<int Slot>(int kt) {
        const int k_tile = kt < k / BK ? k_index(kt) : 0;
#pragma unroll
        for (int v = 0; v < ScaleVecs; ++v) {
            const int item = tid + v * Cfg::kThreads;
            if (item < BM * (BK / 8)) {
                const int row   = item / (BK / 8);
                const int chunk = item - row * (BK / 8);
                const int grow  = m0 + row;
                if (kt < k / BK) {
                    scale_regs[Slot][v] = common::load_ldg<std::uint16_t>(
                        scales + (std::int64_t(grow) * kg + k_tile * (BK / 64) + (chunk >> 3)) * 2);
                    high_regs[Slot][v] = common::load_ldg<std::uint16_t>(high + (std::int64_t(grow) * (k / 8) + k_tile * (BK / 8) + chunk) * 2);
                } else {
                    scale_regs[Slot][v] = 0;
                    high_regs[Slot][v]  = 0;
                }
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
                &As[q6_tma_shared_index<BK, BM>(row, col)],
                q6_tma_decode_eight(packed, high_regs[Slot][v], scale_regs[Slot][v]));
        }
    };

    const int nkt = part_tiles;
    stage_scales.template operator()<0>(0);
    stage_scales.template operator()<1>(1);
    for (int stage = 0; stage < Cfg::kInputStages; ++stage) issue_x(stage, stage);
    for (int stage = 0; stage < Stages; ++stage) issue_codes(stage, stage);
    auto compute = [&]<int Slot>(int kt) {
        constexpr int InputSlot = Slot % Cfg::kInputStages;
        if (tid == 0) common::cta_mbarrier_wait(&ready[InputSlot], (kt / Cfg::kInputStages) & 1);
        if (kt % Group == 0 && tid == 0)
            common::cta_mbarrier_wait(&codes_ready[(kt / Group) % Stages],
                                      (kt / (Group * Stages)) & 1);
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
                    common::smem_addr(&Bs[InputSlot][q6_tma_shared_index<BK, BN>(br, bc)]));
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (kt + 2 < nkt) stage_scales.template operator()<Slot>(kt + 2);
        if (kt + Cfg::kInputStages < nkt) issue_x(InputSlot, kt + Cfg::kInputStages);
        if (kt % Group == Group - 1 && kt / Group + Stages < part_groups)
            issue_codes((kt / Group) % Stages, kt / Group + Stages);

        {
            unsigned af[2][4];
            const auto load_a = [&](int slot, int mi, int ks) {
                const int ar = wm * WM + mi * 16 + a_rowoff, ac = ks * 16 + a_coloff;
                common::ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3],
                                    common::smem_addr(&As[q6_tma_shared_index<BK, BM>(ar, ac)]));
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

    const auto output_tile = linear_output_tile<kOutputRowsPerCta>(output, m0);
    if constexpr (requires {
                      epilogue.template finish_tile<Cfg, Full>(output_tile, scratch, acc, m0, n0, m,
                                                               n);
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

template <class Schedule, class Output, class Epilogue>
void launch_q6_a16_tma_prefetch(const Q6LinearOperands& operands, Output output, Epilogue epilogue,
                                cudaStream_t stream) {
    validate_q6_operands(operands);
    if ((Schedule::kStaticK > 0 && operands.k != Schedule::kStaticK) ||
        operands.padded_k != operands.k || operands.k < 256 ||
        operands.k % (2 * Schedule::kBlockK * Schedule::kCodeGroup) != 0)
        throw std::invalid_argument(
            "Q6 A16 prefetched TMA requires matching padding-free static K");
    if (operands.rows % Schedule::kBlockRows != 0)
        throw std::invalid_argument("Q6 A16 prefetched TMA requires complete row tiles");
    Q6A16TmaDescriptors maps;
    maps.x     = q6_tma_activation_map<Schedule>(operands);
    maps.codes = q6_a16_tensor_map(const_cast<std::uint8_t*>(operands.codes),
                                   CU_TENSOR_MAP_DATA_TYPE_UINT8, operands.k / 2, operands.rows,
                                   operands.k / 2, (Schedule::kBlockK / 2) * Schedule::kCodeGroup,
                                   Schedule::kBlockRows, CU_TENSOR_MAP_SWIZZLE_NONE);
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(operands.rows / Schedule::kBlockRows,
                            common::div_up(count, Schedule::kBlockTokens));
            const auto launch = [&]<bool Full>() {
                constexpr auto kernel =
                    q6_a16_tma_prefetch_kernel<Schedule, Full, Output, Epilogue>;
                constexpr int bytes = linear_mma_shared_bytes<Schedule, Epilogue>;
                static_assert(bytes >= sizeof(Q6A16TmaPrefetchStorage<Schedule>) &&
                              bytes <= 99 * 1024);
                (void)common::prepare_shared<bytes, kernel>();
                kernel<<<grid, Schedule::kThreads, bytes, stream>>>(operands, maps, output,
                                                                    epilogue, offset, count);
                CUDA_CHECK(cudaGetLastError());
            };
            if (count % Schedule::kBlockTokens == 0)
                launch.template operator()<true>();
            else
                launch.template operator()<false>();
        });
}
} // namespace ninfer::ops::sm12x::q6
