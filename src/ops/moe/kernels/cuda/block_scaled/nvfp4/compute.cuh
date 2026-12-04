#pragma once

#include "core/pdl.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"
#include "ops/moe/kernels/cuda/block_scaled/output.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"

#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4 {
using common::load_vec;
using common::warp_reduce_sum;
using common::silu;
using common::bf16x2_bits_to_float2;
using common::cp_async;
using common::cp_async_zfill;
using common::cp_commit;
using common::cp_wait;
using common::smem_addr;
using common::mma_nvfp4_e4m3;
using common::ldmatrix_x2;
using common::ldmatrix_x4;
using common::nvfp4_scale_byte_offset;
using common::nvfp4_activation_scale;
using common::quantize_nvfp4_activation_pair;
using common::nvfp4_dequant_f16x16;

template <int Columns, bool Gate, int Stages = 2, int KStep = 128, int Eviction = 0,
          int Intermediate = kIntermediate>
struct Schedule {
    static constexpr bool gate        = Gate;
    static constexpr int columns      = Columns;
    static constexpr int stages       = Stages;
    static constexpr int k_step       = KStep;
    static constexpr int eviction     = Eviction;
    static constexpr int threads      = Columns >= 64 ? 256 : 128;
    static constexpr int warp_columns = Columns >= 64 ? Columns / 2 : Columns;
    static constexpr int mma_columns  = warp_columns / 8;
    static constexpr int rows         = Gate ? 64 : 128;
    static constexpr int k            = Gate ? kHidden : Intermediate;
    static constexpr int intermediate = Intermediate;
    static constexpr int min_blocks   = Columns == 128 ? 2 : Columns == 64 ? 3 : 1;
};

template <class S>
struct TileStorage {
    alignas(16) std::uint8_t weight[S::stages][128 * (S::k_step / 2)];
    alignas(16) std::uint8_t input[S::stages][S::columns * (S::k_step / 2)];
    alignas(16) unsigned weight_scales[S::stages][128 * (S::k_step / 64)];
    alignas(16) unsigned input_scales[S::stages][S::columns * (S::k_step / 64)];
    int sources[S::columns];
    int output_tokens[S::gate ? 1 : S::columns];
    float output_coefficients[S::gate ? 1 : S::columns];
};

template <class S>
__device__ __forceinline__ int swizzle(int row, int byte) {
    // A 64-byte row stride already toggles the high bank bit.
    constexpr int shift = (S::k_step / 128) & 1;
    return byte ^ (((row >> shift) & (shift ? 3 : 7)) << 4);
}

template <class S, bool Gate>
__device__ __forceinline__ void
stage_inputs(TileStorage<S>& tile, int stage, int kt, int row0, Matrix weight,
             const std::uint8_t* x, const std::uint8_t* scales, int cache_policy,
             std::uint64_t stream, std::uint64_t retained, int active_columns) {
    for (int task = threadIdx.x; task < 128 * (S::k_step / 32); task += S::threads) {
        const int row = task / (S::k_step / 32), segment = task % (S::k_step / 32);
        const int wr     = row0 + (Gate ? (row < 64 ? row : row - 64 + S::intermediate) : row);
        const bool valid = S::k % S::k_step == 0 || kt * S::k_step + segment * 32 < S::k;
        if constexpr (S::eviction & 4) {
            if (cache_policy & 1)
                common::cp_async_cache_hint<Cache::cg>(
                    tile.weight[stage] + row * (S::k_step / 2) + swizzle<S>(row, segment * 16),
                    weight.codes + std::int64_t(wr) * (S::k / 2) +
                        (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                    valid ? 16 : 0, stream);
            else
                common::cp_async_cache_hint<Cache::ca>(
                    tile.weight[stage] + row * (S::k_step / 2) + swizzle<S>(row, segment * 16),
                    weight.codes + std::int64_t(wr) * (S::k / 2) +
                        (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                    valid ? 16 : 0, stream);
        } else if (cache_policy & 1)
            cp_async_zfill<16, Cache::cg>(tile.weight[stage] + row * (S::k_step / 2) +
                                              swizzle<S>(row, segment * 16),
                                          weight.codes + std::int64_t(wr) * (S::k / 2) +
                                              (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                                          valid ? 16 : 0);
        else
            cp_async_zfill<16>(tile.weight[stage] + row * (S::k_step / 2) +
                                   swizzle<S>(row, segment * 16),
                               weight.codes + std::int64_t(wr) * (S::k / 2) +
                                   (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                               valid ? 16 : 0);
    }
    constexpr int parts = Gate ? 2 : 1;
    constexpr int bytes = Gate ? 8 : 16;
    for (int task = threadIdx.x; task < (S::k_step / 64) * parts * 32; task += S::threads) {
        const int row = task % 32, part = (task / 32) % parts, k64 = task / (32 * parts);
        const int wr      = row0 + row + (Gate ? part * S::intermediate : 0);
        auto* destination = reinterpret_cast<std::uint8_t*>(tile.weight_scales[stage]) + k64 * 512 +
                            row * 16 + part * bytes;
        const bool valid = S::k % S::k_step == 0 || kt * S::k_step + k64 * 64 < S::k;
        cp_async_zfill<bytes>(
            destination,
            weight.scales +
                nvfp4_scale_byte_offset(wr, valid ? kt * (S::k_step / 16) + k64 * 4 : 0, S::k),
            valid ? bytes : 0);
    }
    for (int task = threadIdx.x; task < active_columns * (S::k_step / 32); task += S::threads) {
        const int row = task / (S::k_step / 32), segment = task % (S::k_step / 32);
        const int source = tile.sources[row];
        const bool valid =
            source >= 0 && (S::k % S::k_step == 0 || kt * S::k_step + segment * 32 < S::k);
        if constexpr (S::eviction & 8) {
            if (cache_policy & 2)
                common::cp_async_cache_hint<Cache::cg>(
                    tile.input[stage] + row * (S::k_step / 2) + swizzle<S>(row, segment * 16),
                    x + std::int64_t(source >= 0 ? source : 0) * (S::k / 2) +
                        (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                    valid ? 16 : 0, retained);
            else
                common::cp_async_cache_hint<Cache::ca>(
                    tile.input[stage] + row * (S::k_step / 2) + swizzle<S>(row, segment * 16),
                    x + std::int64_t(source >= 0 ? source : 0) * (S::k / 2) +
                        (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                    valid ? 16 : 0, retained);
        } else if (cache_policy & 2)
            cp_async_zfill<16, Cache::cg>(tile.input[stage] + row * (S::k_step / 2) +
                                              swizzle<S>(row, segment * 16),
                                          x + std::int64_t(source >= 0 ? source : 0) * (S::k / 2) +
                                              (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                                          valid ? 16 : 0);
        else
            cp_async_zfill<16>(tile.input[stage] + row * (S::k_step / 2) +
                                   swizzle<S>(row, segment * 16),
                               x + std::int64_t(source >= 0 ? source : 0) * (S::k / 2) +
                                   (valid ? kt * (S::k_step / 2) + segment * 16 : 0),
                               valid ? 16 : 0);
    }
    constexpr int scale_stride = nvfp4_activation_scale_stride(S::k);
    for (int task = threadIdx.x; task < active_columns * (S::k_step / 128); task += S::threads) {
        const int row = task / (S::k_step / 128), part = task % (S::k_step / 128);
        const int source = tile.sources[row];
        const bool valid =
            source >= 0 && (S::k % S::k_step == 0 || kt * S::k_step + part * 128 < S::k);
        cp_async_zfill<8>(&tile.input_scales[stage][row * (S::k_step / 64) + part * 2],
                          scales + std::int64_t(source >= 0 ? source : 0) * scale_stride +
                              (valid ? kt * (S::k_step / 16) + part * 8 : 0),
                          valid ? 8 : 0);
    }
    cp_commit();
}

template <int Intermediate>
__device__ __forceinline__ void store_product(float lo, float hi, float divisor,
                                              std::uint8_t* codes, std::uint8_t* scales,
                                              int assignment, int feature) {
    const int lane = threadIdx.x & 31, r = lane >> 2;
    float maximum = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int delta = 4; delta <= 16; delta *= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    }
    const auto scale      = nvfp4_activation_scale(maximum, divisor);
    const unsigned packed = quantize_nvfp4_activation_pair(make_float2(lo, hi), divisor, scale);
    unsigned low = (packed & 15) << (r * 4), high = (packed >> 4) << (r * 4);
#pragma unroll
    for (int delta = 4; delta <= 16; delta *= 2) {
        low |= __shfl_xor_sync(0xffffffff, low, delta);
        high |= __shfl_xor_sync(0xffffffff, high, delta);
    }
    if (!r && assignment >= 0) {
        *reinterpret_cast<uint2*>(codes + std::int64_t(assignment) * (Intermediate / 2) +
                                  feature / 2) = make_uint2(low, high);
        constexpr int stride                   = nvfp4_activation_scale_stride(Intermediate);
        auto* row_scales                       = scales + std::int64_t(assignment) * stride;
        row_scales[feature / 16]               = scale;
        if constexpr (Intermediate % 128 != 0) {
            if (feature == Intermediate - 16)
                *reinterpret_cast<unsigned*>(row_scales + Intermediate / 16) = 0;
        }
    }
}

template <class S, bool Gate, bool FullColumns = false>
__device__ __forceinline__ void
contract_tile(TileStorage<S>& tile, int row0, Matrix weight, const std::uint8_t* input,
              const std::uint8_t* input_scales, int begin, int end, int cache_policy,
              std::uint64_t stream, std::uint64_t retained, float (&acc)[2][S::mma_columns][4]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp % 4, warp_n = warp / 4;
    const int active_columns =
        FullColumns || S::columns <= 32 ? S::columns : min(S::columns, (end - begin + 7) / 8 * 8);
#pragma unroll
    for (int stage = 0; stage < S::stages; ++stage) {
        stage_inputs<S, Gate>(tile, stage, stage, row0, weight, input, input_scales, cache_policy,
                              stream, retained, active_columns);
    }
#pragma unroll 1
    for (int kt = 0; kt < ((S::k + S::k_step - 1) / S::k_step); ++kt) {
        const int stage = kt % S::stages;
        cp_wait<S::stages - 1>();
        __syncthreads();
#pragma unroll
        for (int ki = 0; ki < S::k_step / 64; ++ki) {
            if constexpr (S::k % S::k_step != 0)
                if (kt * S::k_step + ki * 64 >= S::k) break;
            unsigned a[2][4], as[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int row_base = Gate ? warp_m * 16 + m * 64 : warp_m * 32 + m * 16;
                const int row      = row_base + (lane & 7) + ((lane >> 3 & 1) * 8);
                const int col      = ki * 32 + (lane >> 4) * 16;
                ldmatrix_x4(
                    a[m][0], a[m][1], a[m][2], a[m][3],
                    smem_addr(tile.weight[stage] + row * (S::k_step / 2) + swizzle<S>(row, col)));
                const int sr = row_base + ((lane & 1) << 3) + (lane >> 2);
                as[m]        = tile.weight_scales[stage][ki * 128 + (sr % 32) * 4 + sr / 32];
            }
#pragma unroll
            for (int n = 0; n < S::mma_columns; ++n) {
                const int column = warp_n * S::warp_columns + n * 8;
                if (FullColumns || begin + column < end) {
                    const int row = column + (lane & 7);
                    const int col = ki * 32 + ((lane >> 3) & 1) * 16;
                    unsigned b[2];
                    ldmatrix_x2(b[0], b[1],
                                smem_addr(tile.input[stage] + row * (S::k_step / 2) +
                                          swizzle<S>(row, col)));
                    const auto bs =
                        tile.input_scales[stage][(column + (lane >> 2)) * (S::k_step / 64) + ki];
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        mma_nvfp4_e4m3(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                       a[m][0], a[m][1], a[m][2], a[m][3], b[0], b[1], as[m], bs);
                    }
                }
            }
        }
        __syncthreads();
        const int next = kt + S::stages;
        if (next < ((S::k + S::k_step - 1) / S::k_step)) {
            stage_inputs<S, Gate>(tile, stage, next, row0, weight, input, input_scales,
                                  cache_policy, stream, retained, active_columns);
        } else {
            // Empty groups drain the fixed-distance pipeline without reusing a live stage.
            cp_commit();
        }
    }
    cp_wait<0>();
}

template <int Columns, bool Gate, bool Atomic = false, int Stages = 2, int KStep = 128,
          int Eviction = 0, bool CachedExpertMajor = true, int Intermediate = kIntermediate,
          bool VectorAtomic = false, bool FullTileSpecialization = false>
__global__ __launch_bounds__(
    Schedule<Columns, Gate, Stages, KStep, Eviction, Intermediate>::threads,
    Schedule<Columns, Gate, Stages, KStep, Eviction, Intermediate>::
        min_blocks) void grouped_mma(const std::uint8_t* __restrict__ input,
                                     const std::uint8_t* __restrict__ input_scales,
                                     ExpertMatrixDeviceView bank, float activation_divisor,
                                     float product_divisor, Groups groups,
                                     std::uint8_t* __restrict__ product,
                                     std::uint8_t* __restrict__ product_scales,
                                     float* __restrict__ contributions,
                                     const float* __restrict__ coefficients,
                                     float* __restrict__ routed_sum, int subtiles,
                                     int feature_rows = 0, int cache_policy = 0,
                                     int minimum_expert_count = 0,
                                     int maximum_expert_count = 0x7fffffff,
                                     int pool_expert_limit = 0, int pool_min_experts = 0,
                                     int pool_token_threshold = 0) {
    using S = Schedule<Columns, Gate, Stages, KStep, Eviction, Intermediate>;
    if constexpr (!Gate) {
        if (pool_expert_limit && groups.load_range[2] > pool_min_experts &&
            groups.load_range[2] <= pool_expert_limit)
            return;
    }
    static_assert(!CachedExpertMajor || (Stages == 2 && KStep == 128 && Eviction == 0));
    static_assert(S::stages <= (S::k + S::k_step - 1) / S::k_step);
    if (groups.load_range && (groups.load_range[1] <= minimum_expert_count ||
                              groups.load_range[0] > maximum_expert_count))
        return;
    if constexpr (CachedExpertMajor) cache_policy = 0;
    const auto stream   = (S::eviction & 4) ? common::l2_streaming_policy() : 0;
    const auto retained = (S::eviction & 8) ? common::l2_retained_policy() : 0;
    auto& tile =
        *reinterpret_cast<TileStorage<S>*>(common::shared_storage<sizeof(TileStorage<S>)>());
    constexpr int row_tiles = (Gate ? Intermediate : kHidden) / S::rows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp % 4, warp_n = warp / 4;
    const int subtile_bits = 31 - __clz(unsigned(subtiles));
    const int window =
        Gate || CachedExpertMajor || feature_rows == 0 ? row_tiles : min(feature_rows, row_tiles);
    const int rounded_rows = (row_tiles + window - 1) / window * window;
    const int count        = *groups.jobs * rounded_rows * subtiles;
    for (int task = blockIdx.x; task < count; task += gridDim.x) {
        int job, row0, subtile;
        if constexpr (Gate || CachedExpertMajor) {
            job     = (task / row_tiles) >> subtile_bits;
            row0    = (task % row_tiles) * S::rows;
            subtile = (task / row_tiles) & (subtiles - 1);
        } else {
            const int jobs = *groups.jobs;
            job            = (task / (window * subtiles)) % jobs;
            row0           = (task % window + task / (jobs * subtiles * window) * window) * S::rows;
            subtile        = (task / window) % subtiles;
        }
        if (row0 >= row_tiles * S::rows) continue;
        const int expert = groups.job_experts[job];
        const int offset = groups.offsets[expert], end = groups.offsets[expert + 1];
        const int expert_count = end - offset;
        if (expert_count <= minimum_expert_count || expert_count > maximum_expert_count) continue;
        if constexpr (!Gate) {
            if (pool_token_threshold && groups.load_range[2] > pool_min_experts &&
                expert_count >= pool_token_threshold)
                continue;
        }
        const int begin = offset + groups.job_columns[job] + subtile * Columns;
        if (begin >= end) { continue; }
        const auto weight = resolve(bank, expert);
        if (threadIdx.x < Columns) {
            const int packed = begin + threadIdx.x;
            tile.sources[threadIdx.x] =
                packed < end ? (Gate ? groups.assignments[packed] / kTopK : packed) : -1;
            if constexpr (!Gate && Atomic) {
                const int assignment            = packed < end ? groups.assignments[packed] : -1;
                tile.output_tokens[threadIdx.x] = assignment >= 0 ? assignment / kTopK : 0;
                tile.output_coefficients[threadIdx.x] =
                    assignment >= 0 ? coefficients[assignment] : 0;
            }
        }
        __syncthreads();
        float acc[2][S::mma_columns][4] = {};
        const auto contract             = [&]<bool FullColumns>() {
            contract_tile<S, Gate, FullColumns>(tile, row0, weight, input, input_scales, begin, end,
                                                            cache_policy, stream, retained, acc);
        };
        if constexpr ((CachedExpertMajor || FullTileSpecialization) && Columns >= 128) {
            if (end - begin >= Columns)
                contract.template operator()<true>();
            else
                contract.template operator()<false>();
        } else {
            contract.template operator()<false>();
        }
        const float factor = 1.0F / (activation_divisor * weight.divisor);
        if constexpr (!Gate && Atomic && VectorAtomic) {
#pragma unroll
            for (int n = 0; n < S::mma_columns; ++n) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const auto quad = common::mma_row_quad(
                        make_float4(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]));
                    const int column = warp_n * S::warp_columns + n * 8 + quad.column;
                    if (begin + column < end) {
                        const int row = row0 + warp_m * 32 + m * 16 + quad.row;
                        auto* target =
                            routed_sum + std::int64_t(tile.output_tokens[column]) * kHidden + row;
                        const float coefficient = tile.output_coefficients[column];
                        atomicAdd(reinterpret_cast<float4*>(target),
                                  make_float4(quad.values.x * factor * coefficient,
                                              quad.values.y * factor * coefficient,
                                              quad.values.z * factor * coefficient,
                                              quad.values.w * factor * coefficient));
                    }
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < S::mma_columns; ++n) {
                if (begin + warp_n * S::warp_columns + n * 8 >= end) { continue; }
                const int column = begin + warp_n * S::warp_columns + n * 8 + 2 * (lane & 3);
                if constexpr (Gate) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const float g0 = acc[0][n][t] * factor, g1 = acc[0][n][t + 2] * factor;
                        const float h0 = silu(g0) * (acc[1][n][t] * factor);
                        const float h1 = silu(g1) * (acc[1][n][t + 2] * factor);
                        store_product<Intermediate>(
                            h0, h1, product_divisor, product, product_scales,
                            column + t < end ? column + t : -1, row0 + warp_m * 16);
                    }
                } else {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int c = column + t;
                        if (c >= end) continue;
                        float* target;
                        float coefficient = 1;
                        if constexpr (Atomic) {
                            target =
                                routed_sum + std::int64_t(tile.output_tokens[c - begin]) * kHidden;
                            coefficient = tile.output_coefficients[c - begin];
                        } else {
                            target = contributions + std::int64_t(c) * kHidden;
                        }
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int v = t + 2 * half;
                                const int row =
                                    row0 + warp_m * 32 + m * 16 + (lane >> 2) + half * 8;
                                if constexpr (Atomic)
                                    atomicAdd(target + row, acc[m][n][v] * factor * coefficient);
                                else
                                    target[row] = acc[m][n][v] * factor;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int Columns, int Intermediate>
struct PoolContraction {
    using S                      = Schedule<Columns, false, 2, 128, 0, Intermediate>;
    using Tile                   = TileStorage<S>;
    static constexpr int threads = S::threads;
    const std::uint8_t* input;
    const std::uint8_t* scales;
    ExpertMatrixDeviceView bank;
    float divisor;

    __device__ __forceinline__ float operator()(Tile& tile, int row, int expert, int begin, int end,
                                                float (&acc)[2][S::mma_columns][4]) const {
        const auto weight   = resolve(bank, expert);
        const auto contract = [&]<bool FullColumns>() {
            contract_tile<S, false, FullColumns>(tile, row, weight, input, scales, begin, end, 0, 0,
                                                 0, acc);
        };
        if constexpr (Columns >= 128) {
            if (end - begin >= Columns)
                contract.template operator()<true>();
            else
                contract.template operator()<false>();
        } else {
            contract.template operator()<false>();
        }
        return 1.F / (divisor * weight.divisor);
    }
};

__device__ __forceinline__ void expand_group(Matrix weight, int row, int group, int k,
                                             float* values) {
    const auto decoded =
        nvfp4_dequant_f16x16(weight.codes + std::int64_t(row) * (k / 2) + group * 8,
                             weight.scales[nvfp4_scale_byte_offset(row, group, k)]);
    const int words[8] = {decoded.lo.x, decoded.lo.y, decoded.lo.z, decoded.lo.w,
                          decoded.hi.x, decoded.hi.y, decoded.hi.z, decoded.hi.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto pair   = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
        values[2 * i]     = pair.x;
        values[2 * i + 1] = pair.y;
    }
}

template <int Intermediate>
__device__ __forceinline__ int vector_product_row(int row) {
    // Across a down warp, each lane gets one K16 group via four coalesced FP32 vectors.
    return (row / 16 + (row % 16 / 4) * (Intermediate / 16)) * 4 + row % 4;
}

template <int Intermediate = kIntermediate, int Hidden = kHidden, int TopK = kTopK,
          bool Programmatic = false, bool InterleavedProduct = false, bool Persistent = false>
__global__ void vector_gate(const __nv_bfloat16* x, ExpertMatrixDeviceView bank, const int* ids,
                            ExpertSubsetKind kind, const int* mask, float* activation,
                            const int* selected = nullptr, int vector_route = 0,
                            int assignments = 0) {
    if constexpr (Programmatic) pdl::wait_for_dependencies();
    if (selected && *selected != vector_route) return;
    const int end = Persistent ? assignments : blockIdx.y + 1;
    for (int assignment = blockIdx.y; assignment < end; assignment += gridDim.y) {
        const int expert = ids[assignment];
        if (!expert_in_subset(kind, mask, expert)) continue;
        const auto weight = resolve<Hidden == 2048>(bank, expert);
        const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
        const auto* input = x + std::int64_t(assignment / TopK) * Hidden;
        float gate = 0, up = 0;
#pragma unroll
        for (int group = lane; group < Hidden / 16; group += 32) {
            float g[16], u[16];
            expand_group(weight, row, group, Hidden, g);
            expand_group(weight, row + Intermediate, group, Hidden, u);
            const auto x0           = load_vec<uint4>(input + group * 16);
            const auto x1           = load_vec<uint4>(input + group * 16 + 8);
            const unsigned words[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                const float2 v = bf16x2_bits_to_float2(words[pair]);
                gate           = fmaf(g[pair * 2], v.x, gate);
                gate           = fmaf(g[pair * 2 + 1], v.y, gate);
                up             = fmaf(u[pair * 2], v.x, up);
                up             = fmaf(u[pair * 2 + 1], v.y, up);
            }
        }
        gate = warp_reduce_sum(gate) / weight.divisor;
        up   = warp_reduce_sum(up) / weight.divisor;
        if (!lane) {
            const int feature = InterleavedProduct ? vector_product_row<Intermediate>(row) : row;
            activation[std::int64_t(assignment) * Intermediate + feature] = silu(gate) * up;
        }
    }
}

struct NoVectorShared {};

template <int Intermediate, int Rows, int Warps = kTopK, int Hidden = kHidden, int TopK = kTopK,
          bool InterleavedProduct = false, bool Persistent = false, class Output,
          class Shared = NoVectorShared>
__global__ void vector_down(const float* activation, ExpertMatrixDeviceView bank, const int* ids,
                            const float* coefficients, ExpertSubsetKind kind, const int* mask,
                            Output output, const int* selected = nullptr, int vector_route = 0,
                            Shared shared = {}, int tokens = 0) {
    constexpr bool has_shared = !std::is_same_v<Shared, NoVectorShared>;
    if (selected && *selected != vector_route) return;
    __shared__ float values[Warps + int(has_shared)][Rows];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int end = Persistent ? tokens : blockIdx.y + 1;
    for (int token = blockIdx.y; token < end; token += gridDim.y) {
        float total[Rows] = {};
        // Share route slots across a small warp set before the CTA reduction.
        for (int route = warp; route < TopK; route += Warps) {
            const int assignment = token * TopK + route, expert = ids[assignment];
            float sum[Rows] = {};
            if (expert_in_subset(kind, mask, expert)) {
                const auto weight = resolve<Hidden == 2048>(bank, expert);
                for (int group = lane; group < Intermediate / 16; group += 32) {
                    float x[16];
                    const auto* product = activation + std::int64_t(assignment) * Intermediate;
                    if constexpr (InterleavedProduct) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const auto v = load_vec<float4>(
                                product + vector_product_row<Intermediate>(group * 16 + i * 4));
                            x[i * 4]     = v.x;
                            x[i * 4 + 1] = v.y;
                            x[i * 4 + 2] = v.z;
                            x[i * 4 + 3] = v.w;
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 16; ++i) x[i] = product[group * 16 + i];
                    }
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        float w[16];
                        expand_group(weight, blockIdx.x * Rows + r, group, Intermediate, w);
#pragma unroll
                        for (int i = 0; i < 16; ++i) sum[r] = fmaf(x[i], w[i], sum[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    total[r] +=
                        warp_reduce_sum(sum[r]) * (coefficients[assignment] / weight.divisor);
            }
        }
        if constexpr (has_shared) {
            static_assert(Warps == TopK);
            if (warp == Warps) shared.template accumulate<Rows>(token, blockIdx.x * Rows, total);
        }
        if (!lane) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) values[warp][r] = total[r];
        }
        __syncthreads();
        if (threadIdx.x < Rows) {
            float result = 0;
#pragma unroll
            for (int j = 0; j < Warps + int(has_shared); ++j) result += values[j][threadIdx.x];
            const int i     = token * Hidden + blockIdx.x * Rows + threadIdx.x;
            const bool live = output.is_live(token);
            output.store(i, output.initial(i, live) + result, live);
        }
        if constexpr (Persistent) __syncthreads();
    }
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4
