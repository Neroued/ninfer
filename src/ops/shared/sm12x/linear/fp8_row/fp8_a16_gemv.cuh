#pragma once

#include "pdl.cuh"

#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/primitives/convert.cuh"

// Reusable row-scaled FP8 T=1 CUDA-core mainloop. Each warp owns contiguous output rows and reads
// naturally aligned E4M3 code packs. The persistent codes are decoded exactly, multiplied by the
// represented BF16 activation with FP32 FMA, reduced within the warp, and scaled once by the
// owning BF16 row multiplier. Output owns the physical row mapping so fused projections reuse the
// same weight/decode mainloop without materializing a packed parent output.

#include "shared/sm12x/linear/fp8_common/fp8_schedule.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_operands.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::sm12x::fp8_row {

template <int Values>
struct alignas(Values) Fp8CodePack {
    static_assert(Values == 8 || Values == 16 || Values == 32);
    std::uint32_t words[Values / 4];
};

static_assert(sizeof(Fp8CodePack<8>) == 8);
static_assert(sizeof(Fp8CodePack<16>) == 16);
static_assert(sizeof(Fp8CodePack<32>) == 32);

template <Fp8CodeCache Cache, int Values>
__device__ __forceinline__ Fp8CodePack<Values> load_fp8_codes(const std::uint8_t* pointer) {
    if constexpr (Values == 32) {
        Fp8CodePack<Values> result;
        const Fp8CodePack<16> low  = load_fp8_codes<Cache, 16>(pointer);
        const Fp8CodePack<16> high = load_fp8_codes<Cache, 16>(pointer + 16);
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            result.words[word]     = low.words[word];
            result.words[word + 4] = high.words[word];
        }
        return result;
    } else if constexpr (Cache == Fp8CodeCache::Default) {
        Fp8CodePack<Values> result;
        if constexpr (Values == 8) {
            const uint2 v   = common::load_ldg<uint2>(pointer);
            result.words[0] = v.x;
            result.words[1] = v.y;
        } else {
            const uint4 v   = common::load_ldg<uint4>(pointer);
            result.words[0] = v.x;
            result.words[1] = v.y;
            result.words[2] = v.z;
            result.words[3] = v.w;
        }
        return result;
    } else if constexpr (Values == 8) {
        Fp8CodePack<Values> result;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(result.words[0]), "=r"(result.words[1])
                     : "l"(pointer));
        return result;
    } else {
        Fp8CodePack<Values> result;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                       "=r"(result.words[3])
                     : "l"(pointer));
        return result;
    }
}

__device__ __forceinline__ float2 decode_fp8_e4m3x2(std::uint16_t storage) {
    __nv_fp8x2_e4m3 value;
    value.__x = storage;
    return static_cast<float2>(value);
}

template <int Values, int Rows, int AccumulatorChains>
__device__ __forceinline__ void accumulate_rows(const Fp8CodePack<Values> (&codes)[Rows],
                                                const std::uint32_t* activation_pairs,
                                                float (&accumulators)[Rows][AccumulatorChains]) {
    constexpr int kChainMask = AccumulatorChains - 1;
#pragma unroll
    for (int pair = 0; pair < Values / 2; ++pair) {
        const float2 value = common::bf16x2_bits_to_float2(activation_pairs[pair]);
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const std::uint32_t word   = codes[row].words[pair >> 1];
            const std::uint16_t packed = static_cast<std::uint16_t>(word >> ((pair & 1) * 16));
            const float2 weight        = decode_fp8_e4m3x2(packed);
            accumulators[row][(2 * pair) & kChainMask] =
                fmaf(weight.x, value.x, accumulators[row][(2 * pair) & kChainMask]);
            accumulators[row][(2 * pair + 1) & kChainMask] =
                fmaf(weight.y, value.y, accumulators[row][(2 * pair + 1) & kChainMask]);
        }
    }
}

template <class Schedule, class Output, class Epilogue, class RowPolicy>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, Output output, Epilogue epilogue,
    RowPolicy row_policy, int rows, int input_rows) {
    constexpr bool PairRows       = RowPolicy::kPaired;
    const int K                   = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    constexpr int kValuesPerPhase = common::kWarpSize * Schedule::kValuesPerLane;
    static_assert(!PairRows || (Schedule::kRowsPerWarp % 2) == 0);
    const int kPhases = K / kValuesPerPhase;
    constexpr int kStoredRowsPerWarp =
        PairRows ? Schedule::kRowsPerWarp / 2 : Schedule::kRowsPerWarp;
    constexpr int kStoredRowsPerCta = Schedule::kWarpsPerCta * kStoredRowsPerWarp;

    const int lane = static_cast<int>(threadIdx.x) & (common::kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / common::kWarpSize;
    const int row_begin =
        static_cast<int>(blockIdx.x) * kStoredRowsPerCta + warp * kStoredRowsPerWarp;
    const auto* activation_pairs = reinterpret_cast<const std::uint32_t*>(x);
    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};

#pragma unroll Schedule::kPhaseUnroll
    for (int phase = 0; phase < kPhases; ++phase) {
        const int value_begin = phase * kValuesPerPhase + lane * Schedule::kValuesPerLane;
        Fp8CodePack<Schedule::kValuesPerLane> row_codes[Schedule::kRowsPerWarp];
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            const int weight_row = row_policy.weight_row(row_begin, local_row, rows);
            const auto* source =
                weight_codes + static_cast<std::int64_t>(weight_row) * K + value_begin;
            if constexpr (Schedule::kCodeCache == Fp8CodeCache::Default &&
                          Schedule::kValuesPerLane <= 16)
                row_codes[local_row] =
                    common::load_vec<Fp8CodePack<Schedule::kValuesPerLane>>(source);
            else
                row_codes[local_row] =
                    load_fp8_codes<Schedule::kCodeCache, Schedule::kValuesPerLane>(source);
        }
        accumulate_rows(row_codes, activation_pairs + value_begin / 2, accumulators);
    }

    const int cta_row0 = static_cast<int>(blockIdx.x) * kStoredRowsPerCta;
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    if constexpr (PairRows) {
        const auto& destination = linear_output_tile<kStoredRowsPerCta>(output, cta_row0);
        float totals[Schedule::kRowsPerWarp];
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            float total = 0.0F;
#pragma unroll
            for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
                total += accumulators[local_row][chain];
            }
            totals[local_row] = common::warp_reduce_sum(total);
        }
        if (lane == 0) {
#pragma unroll
            for (int local_row = 0; local_row < kStoredRowsPerWarp; ++local_row) {
                const int gate_row = row_policy.weight_row(row_begin, local_row, rows);
                const int up_row =
                    row_policy.weight_row(row_begin, kStoredRowsPerWarp + local_row, rows);
                const float gate =
                    totals[local_row] * __bfloat162float(__ldg(row_scales + gate_row));
                const float up = totals[kStoredRowsPerWarp + local_row] *
                                 __bfloat162float(__ldg(row_scales + up_row));
                epilogue.apply_pair(destination, row_begin + local_row, 0, gate, up);
            }
        }
    } else if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
        const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, cta_row0);
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            float total = 0.0F;
#pragma unroll
            for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
                total += accumulators[local_row][chain];
            }
            total = common::warp_reduce_sum(total);
            if (lane == 0) {
                const int parent_row = row_policy.weight_row(row_begin, local_row, rows);
                const float val      = total * __bfloat162float(__ldg(row_scales + parent_row));
                bound.store(parent_row - cta_row0, 0, epilogue.apply(parent_row, 0, val));
            }
        }
    } else {
        const auto& destination = linear_output_tile<kStoredRowsPerCta>(output, cta_row0);
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            float total = 0.0F;
#pragma unroll
            for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
                total += accumulators[local_row][chain];
            }
            total = common::warp_reduce_sum(total);
            if (lane == 0) {
                const int parent_row = row_policy.weight_row(row_begin, local_row, rows);
                const float values[1]{total * __bfloat162float(__ldg(row_scales + parent_row))};
                linear_finish_row(destination, epilogue, parent_row, 0, values, 1);
            }
        }
    }
}

// Intra-CTA warp-split-K T=1 FP8 GEMV: KWarps warps cooperate on each output row across K and
// reduce in a tiny shared array (zero workspace, zero extra launches). Saturates wide-SM GPUs
// at small N (e.g. N=2048, K=4096/6144 o_proj) where 1-warp-per-row under-occupies SMs.
template <int Rows, int KWarps, int Values, class Output, class Epilogue>
__global__ __launch_bounds__(Rows* KWarps * 32) void fp8_a16_split_k_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, Output output, Epilogue epilogue, int rows,
    int k_dim) {
    static_assert(Values == 8 || Values == 16);
    constexpr int kWarpTile = 32 * Values;
    constexpr int kStepK    = KWarps * kWarpTile;
    __shared__ float partials[Rows][KWarps];

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int local_row = warp / KWarps;
    const int part      = warp % KWarps;
    const int row       = static_cast<int>(blockIdx.x) * Rows + local_row;
    if (row >= rows) { return; }

    const std::uint8_t* codes = weight_codes + static_cast<std::int64_t>(row) * k_dim;
    const auto* act_pairs     = reinterpret_cast<const std::uint32_t*>(x);
    float sums[1][4]{};

    for (int k = part * kWarpTile + lane * Values; k < k_dim; k += kStepK) {
        const Fp8CodePack<Values> packed[1]{
            load_fp8_codes<Fp8CodeCache::Default, Values>(codes + k)};
        accumulate_rows(packed, act_pairs + (k >> 1), sums);
    }

    const float total =
        common::warp_reduce_sum((sums[0][0] + sums[0][1]) + (sums[0][2] + sums[0][3]));
    if (lane == 0) { partials[local_row][part] = total; }
    __syncthreads();
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    if (lane == 0 && part == 0) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < KWarps; ++i) { sum += partials[local_row][i]; }
        const int cta_row0 = static_cast<int>(blockIdx.x) * Rows;
        const float scaled = sum * __bfloat162float(__ldg(row_scales + row));
        if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
            const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, cta_row0);
            bound.store(local_row, 0, epilogue.apply(row, 0, scaled));
        } else {
            const auto& dst = linear_output_tile<Rows>(output, cta_row0);
            const float values[1]{scaled};
            linear_finish_row(dst, epilogue, row, 0, values, 1);
        }
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
