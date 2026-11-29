#pragma once

#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/nvfp4/activation_quant.cuh"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/swiglu_activation.cuh"

#include <numeric>

namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4::tma {

using clamped::nvfp4::ActivationQuantizer;
using clamped::nvfp4::ActivationScale;

struct alignas(128) Maps {
    CUtensorMap codes, weights, input_scales, weight_scales;
};

template <int Hidden, int Intermediate, int TopK, class ActivationFn, bool Divisors, bool Gate,
          int Columns, int Features, int Stages, int RowWarps, int TokenWarps,
          bool Persistent = false, int Step = 128, bool Coalesced = false,
          bool RowMajorDown = false, int MinBlocks = 1, bool GatherInput = false>
struct Shape {
    static constexpr bool gate = Gate, divisors = Divisors, coalesced = Coalesced;
    static constexpr bool gather_input    = Gate && GatherInput;
    static constexpr int min_blocks       = MinBlocks;
    static constexpr int epilogue_columns = MinBlocks > 1 ? 8 : 16;
    static constexpr int hidden = Hidden, intermediate = Intermediate, top_k = TopK;
    // The scale tensor map loads 16-byte chunks per packed assignment.
    static constexpr int product_scale_stride = ((Intermediate + 255) / 256) * 16;
    using Activation                          = ActivationFn;
    static_assert(Step == 128 || Step == 256);
    static constexpr bool persistent = Persistent;
    static constexpr bool row_major_down = !Gate && RowMajorDown;

    static_assert(Stages >= 2);
    static constexpr int columns = Columns, features = Features, stages = Stages;
    static constexpr int k      = Gate ? hidden : intermediate;
    static constexpr int step_k = Step, code_bytes = step_k / 2, steps = k / step_k;
    static constexpr int scale_step = step_k / 64, scale_box_rows = scale_step * 32;
    static constexpr int scale_box_bytes  = 16 * scale_box_rows;
    static constexpr int scale_pack_steps = 256 / Step;
    static_assert(!Persistent || steps % 2 == 0);
    static constexpr int rows     = Gate ? intermediate : hidden;
    static constexpr int branches = Gate ? 2 : 1, row_warps = RowWarps;
    static constexpr int warps                   = RowWarps * TokenWarps;
    static constexpr bool redistribute_registers = warps == 16;
    static constexpr int producer_warps          = redistribute_registers ? 4 : 1;
    static constexpr int threads                 = (warps + producer_warps) * 32;
    static constexpr int warp_columns = Columns / TokenWarps, warp_features = Features / RowWarps;
    static constexpr int mmas_tokens = warp_columns / 16, mmas_rows = warp_features / 8;
    // A feature tile can start partway through a 128-row block of weight scales.
    static constexpr int scale_tiles = (Features + 127 - std::gcd(Features, 128) + 128) / 128;
    static constexpr int input_scale_stride = Gate ? hidden / 16 : product_scale_stride;
    static_assert(rows % Features == 0 && warp_columns % 16 == 0);
    static_assert(warp_features % (Gate ? 16 : 8) == 0);
};

template <class S>
struct alignas(128) Tile {
    alignas(128) std::uint8_t input[S::stages][S::columns * S::code_bytes];
    alignas(128) std::uint8_t weights[S::stages][S::branches][S::features * S::code_bytes];
    alignas(128) unsigned input_scales[S::gather_input ? 1 : S::stages]
                                      [S::gather_input ? 1 : S::columns][4];
    alignas(
        128) unsigned weight_scales[S::stages][S::branches][S::scale_tiles][S::scale_box_bytes / 4];
    std::uint64_t full[S::stages], empty[S::stages];
    int gather_tokens[S::gather_input ? S::columns : 1];
};

template <class S>
struct Destinations {
    int tokens[S::gate ? 1 : S::columns];
    float coefficients[S::gate ? 1 : S::columns];
};

inline CUtensorMap make_map(const void* storage, std::uint64_t columns, std::uint64_t rows,
                            std::uint32_t box_columns, std::uint32_t box_rows,
                            CUtensorMapSwizzle swizzle,
                            CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    CUtensorMap map{};
    const std::uint64_t dimensions[]{columns, rows}, strides[]{columns};
    const std::uint32_t box[]{box_columns, box_rows}, steps[]{1, 1};
    if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(storage),
                               dimensions, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               swizzle, promotion,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("routed SwiGLU: failed to encode NVFP4 TMA descriptor");
    return map;
}

inline bool affine(const ExpertMatrixDeviceView& bank, int k, int rows) {
    return !bank.offsets && bank.physical_count && bank.code_stride % (k / 2) == 0 &&
           bank.scale_stride % 16 == 0 &&
           (bank.physical_count - 1) * (bank.code_stride / (k / 2)) + rows <= INT_MAX &&
           (bank.physical_count - 1) * (bank.scale_stride / 16) + rows * k / 256 <= INT_MAX;
}

template <class S>
__device__ __forceinline__ int swizzle(int row, int column) {
    if constexpr (S::step_k == 128)
        return row * 64 + (((column / 16) ^ ((row / 2) & 3)) * 16);
    else
        return row * 128 + (((column / 16) ^ (row & 7)) * 16);
}

struct Job {
    int expert, relative, packed, columns, row_begin;
    unsigned physical;
};

__device__ __forceinline__ void tma_load_2d_gather4(void* destination, const CUtensorMap* map,
                                                    int column, int row0, int row1, int row2,
                                                    int row3, std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4."
                 "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                 :
                 : "r"(common::smem_addr(destination)), "l"(map), "r"(column), "r"(row0),
                   "r"(row1), "r"(row2), "r"(row3), "r"(common::smem_addr(barrier))
                 : "memory");
}

template <class S>
__device__ void produce(Tile<S>& tile, const Maps& maps, const clamped::Groups& groups,
                        const Job& job, int input_begin, int code_row, int scale_row, int epoch) {
    constexpr int bytes = (S::columns + S::branches * S::features) * S::code_bytes +
                          S::branches * S::scale_tiles * S::scale_box_bytes;
    if constexpr (S::gather_input) {
        for (int c = 0; c < S::columns; ++c) {
            tile.gather_tokens[c] =
                c < job.columns ? groups.assignments[job.packed + c] / S::top_k : -1;
        }
    }
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step       = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage      = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        const int phase      = 1 ^ ((step / S::stages) & 1);
        common::cta_mbarrier_wait(&tile.empty[stage], phase);
        const bool read_scales = !S::gather_input && (kt % S::scale_pack_steps == 0);
        auto* full             = &tile.full[stage];
        common::cta_mbarrier_arrive_expect_tx(full, bytes + (read_scales ? S::columns * 16 : 0));
        if constexpr (S::gather_input) {
#pragma unroll 4
            for (int c = 0; c < S::columns; c += 4) {
                tma_load_2d_gather4(tile.input[stage] + c * S::code_bytes, &maps.codes,
                                    kt * S::code_bytes, tile.gather_tokens[c],
                                    tile.gather_tokens[c + 1], tile.gather_tokens[c + 2],
                                    tile.gather_tokens[c + 3], full);
            }
        } else {
            common::tma_load_2d(tile.input[stage], &maps.codes, kt * S::code_bytes, input_begin,
                                full);
        }
#pragma unroll
        for (int b = 0; b < S::branches; ++b) {
            const int row = job.row_begin + b * S::rows;
            common::tma_load_2d(tile.weights[stage][b], &maps.weights, kt * S::code_bytes,
                                code_row + row, full);
#pragma unroll
            for (int m = 0; m < S::scale_tiles; ++m) {
                const int scale = ((row / 128 + m) * (S::k / 64) + kt * S::scale_step) * 32;
                common::tma_load_2d(tile.weight_scales[stage][b][m], &maps.weight_scales, 0,
                                    scale_row + scale, full);
            }
        }
        // Each input scale load represents 256 features. For the K128 schedule,
        // its next write is two stage cycles later and cannot overtake the odd reader.
        if (read_scales)
            common::tma_load_2d(tile.input_scales[scale_slot], &maps.input_scales,
                                (kt / S::scale_pack_steps) * 16, input_begin, full);
    }
}

template <class S>
__device__ void consume(Tile<S>& tile, const clamped::Groups& groups, const Job& job,
                        const std::uint8_t* token_scales, int lane, int warp,
                        float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4], int epoch) {
    const int warp_m = warp / S::row_warps, warp_n = warp % S::row_warps;
    const int a_row  = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte = (lane >> 4) * 16;
    const int b_row = lane & 7, b_byte = ((lane >> 3) & 1) * 16;
    const int a_scale_row  = ((lane & 1) * 8) + (lane >> 2);
    const int b_scale_row  = lane >> 2;
    const int column_begin = warp_m * S::warp_columns;
    const int columns      = job.columns;
    const int row_begin    = job.row_begin;
    int my_tok[S::gather_input ? S::mmas_tokens : 1];
    if constexpr (S::gather_input) {
        if (column_begin < columns) {
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int col = column_begin + m * 16 + a_scale_row;
                my_tok[m]     = col < columns ? groups.assignments[job.packed + col] / S::top_k : -1;
            }
        }
    }
    constexpr bool pack_gather_scales = S::gather_input && (S::input_scale_stride % 16 == 0);
    uint4 ax_pack[pack_gather_scales ? S::mmas_tokens : 1]{};
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step       = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage      = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        if constexpr (pack_gather_scales) {
            if (column_begin < columns && (kt % S::scale_pack_steps == 0)) {
#pragma unroll
                for (int m = 0; m < S::mmas_tokens; ++m) {
                    const int tok = my_tok[m];
                    ax_pack[m]    = tok >= 0 ? common::load_vec<uint4>(
                                                token_scales + tok * S::input_scale_stride +
                                                (kt / S::scale_pack_steps) * 16)
                                             : make_uint4(0, 0, 0, 0);
                }
            }
        }
        common::cta_mbarrier_wait(&tile.full[stage], (step / S::stages) & 1);
        if (column_begin >= columns) {
            if (!lane) common::cta_mbarrier_arrive(&tile.empty[stage]);
            continue;
        }
#pragma unroll
        for (int half = 0; half < S::scale_step; ++half) {
            unsigned a[S::mmas_tokens][4], ax[S::mmas_tokens];
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int base = column_begin + m * 16;
                if (base >= columns) continue;
                const auto* ptr = tile.input[stage] + swizzle<S>(base + a_row, half * 32 + a_byte);
                common::ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], common::smem_addr(ptr));
                if constexpr (pack_gather_scales) {
                    const int slot = (kt % S::scale_pack_steps) * S::scale_step + half;
                    ax[m]          = slot == 0 ? ax_pack[m].x
                                     : slot == 1 ? ax_pack[m].y
                                     : slot == 2 ? ax_pack[m].z
                                                 : ax_pack[m].w;
                } else if constexpr (S::gather_input) {
                    const int tok = my_tok[m];
                    ax[m] = tok >= 0 ? common::load_vec<unsigned>(
                                           token_scales + tok * S::input_scale_stride +
                                           (kt * S::scale_step + half) * 4)
                                     : 0;
                } else {
                    ax[m] = tile.input_scales[scale_slot][base + a_scale_row]
                                             [(kt % S::scale_pack_steps) * S::scale_step + half];
                }
            }
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
                const auto load_weight = [&](int n) {
                    uint3 fragment;
                    const int base = warp_n * S::warp_features + n * 8;
                    const auto* ptr =
                        tile.weights[stage][b] + swizzle<S>(base + b_row, half * 32 + b_byte);
                    common::ldmatrix_x2(fragment.x, fragment.y, common::smem_addr(ptr));
                    const int row   = (row_begin & 127) + base + b_scale_row;
                    const int index = (half * 32 + (row & 31)) * 4 + ((row & 127) / 32);
                    fragment.z      = tile.weight_scales[stage][b][row / 128][index];
                    return fragment;
                };
                auto weight = load_weight(0);
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const auto current = weight;
                    if (n + 1 < S::mmas_rows) weight = load_weight(n + 1);
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        if (column_begin + m * 16 >= columns) continue;
                        auto& d = acc[m][b][n];
                        common::mma_nvfp4_e4m3(d[0], d[1], d[2], d[3], a[m][0], a[m][1], a[m][2],
                                               a[m][3], current.x, current.y, ax[m], current.z);
                    }
                }
            }
        }
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&tile.empty[stage]);
    }
}

struct DivisorQuantizer {
    float divisor;

    __device__ std::uint8_t scale(float maximum) const {
        return common::nvfp4_activation_scale(maximum, divisor);
    }

    __device__ unsigned pair(float2 values, std::uint8_t scale) const {
        return common::quantize_nvfp4_activation_pair(values, divisor, scale);
    }
};

template <class S>
__device__ float scale_wide(float value, float input, float weight, float coefficient = 1.F) {
    if constexpr (S::divisors)
        return static_cast<float>(static_cast<double>(value) * coefficient / input / weight);
    else
        return scale_accumulator_wide(value, input, weight, coefficient);
}

struct ProductGroup {
    uint2 codes;
    std::uint8_t scale;
};

__device__ __forceinline__ ProductGroup encode_product(float2 a, float2 b, auto quantizer,
                                                       int lane) {
    float largest     = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    largest           = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, 1));
    largest           = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, 2));
    const auto scale  = quantizer.scale(largest);
    const auto a_code = quantizer.pair(a, scale), b_code = quantizer.pair(b, scale);
    unsigned pair = (a_code | (b_code << 16)) << ((lane & 3) * 8 % 16);
    // Each four-lane subgroup holds two groups of eight features in the two MMAs.
    pair |= __shfl_xor_sync(0xffffffff, pair, 1);
    const unsigned other = __shfl_xor_sync(0xffffffff, pair, 2);
    const auto lo        = (pair & 65535) | (other << 16);
    const auto hi        = (pair >> 16) | (other & 0xffff0000);
    return {make_uint2(lo, hi), scale};
}

__device__ __forceinline__ void add_output(float* destination, float x, float y, float z, float w) {
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(destination), "f"(x), "f"(y), "f"(z), "f"(w)
                 : "memory");
}

template <class S>
__device__ __forceinline__ Job get_job(clamped::Groups groups, ExpertMatrixDeviceView bank,
                                       int task) {
    constexpr int row_tiles = S::rows / S::features;
    const int j = S::row_major_down ? task % *groups.jobs : task / row_tiles;
    const int e = groups.job_experts[j], count = groups.counts[e];
    int relative = groups.job_columns[j], row = S::row_major_down ? task / *groups.jobs : task % row_tiles;
    if constexpr (S::persistent && !S::row_major_down) {
        // Within an expert, let adjacent work share a weight row tile.
        const int grouped_tiles = (count + S::columns - 1) / S::columns;
        const int index         = (relative / S::columns) * row_tiles + row;
        row                     = index / grouped_tiles;
        relative                = index % grouped_tiles * S::columns;
    }
    return {e,
            relative,
            groups.offsets[e] + relative,
            min(S::columns, count - relative),
            row * S::features,
            bank.expert_indices ? bank.expert_indices[e] : unsigned(e)};
}

template <class S>
__device__ __forceinline__ void
emit_tile(const Job job, const ExpertMatrixDeviceView& bank, const Destinations<S>& destinations,
          ActivationScale input_scale, ActivationScale product_scale,
          typename S::Activation activation, std::uint8_t* product, std::uint8_t* scales,
          float* output, int lane, int warp,
          const float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    const auto [expert, relative, packed, columns, row_begin, physical] = job;
    const int warp_column = (warp / S::row_warps) * S::warp_columns + lane / 4;
    const int warp_row    = row_begin + (warp % S::row_warps) * S::warp_features;
    if ((warp / S::row_warps) * S::warp_columns >= columns) return;
    const float input_multiplier  = input_scale.get(expert);
    const float weight_multiplier = bank.matrix_scales[physical * bank.matrix_scale_stride];
    const float product_scale_f   = input_multiplier * weight_multiplier;
    const float factor            = S::divisors ? 1.F / product_scale_f : product_scale_f;
    const bool fast_factor =
        isfinite(product_scale_f) && isfinite(factor) &&
        ((input_multiplier == 0.F || weight_multiplier == 0.F) || (product_scale_f != 0.F && factor != 0.F));
    if constexpr (S::gate) {
        const auto quantizer = [&] {
            if constexpr (requires { activation.quantizer(product_scale.scalar); })
                return activation.quantizer(product_scale.scalar);
            else if constexpr (S::divisors)
                return DivisorQuantizer{product_scale.scalar};
            else
                return ActivationQuantizer(product_scale.get(expert));
        }();
        const auto emit_products = [&]<bool Wide>() {
            const auto rescale = [&](float value) {
                if constexpr (Wide)
                    return scale_wide<S>(value, input_multiplier, weight_multiplier);
                return value * factor;
            };
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int column = warp_column + m * 16 + p * 8;
                    static_assert(S::mmas_rows % 4 == 0);
#pragma unroll
                    for (int n = 0; n < S::mmas_rows; n += 4) {
                        const auto pair = [&](int row) {
                            const auto& gate = acc[m][0][row];
                            const auto& up   = acc[m][1][row];
                            return make_float2(
                                activation(rescale(gate[2 * p]), rescale(up[2 * p])),
                                activation(rescale(gate[2 * p + 1]), rescale(up[2 * p + 1])));
                        };
                        const auto a = encode_product(pair(n), pair(n + 1), quantizer, lane);
                        const auto b = encode_product(pair(n + 2), pair(n + 3), quantizer, lane);
                        if (!(lane & 3) && column < columns) {
                            const int out = packed + column;
                            const int row = warp_row + n * 8;
                            common::store_vec(
                                product + out * (S::intermediate / 2) + row / 2,
                                make_uint4(a.codes.x, a.codes.y, b.codes.x, b.codes.y));
                            common::store_vec(scales + out * S::product_scale_stride + row / 16,
                                              std::uint16_t(a.scale | (b.scale << 8)));
                        }
                    }
                }
        };
        if (__builtin_expect(fast_factor, true))
            emit_products.template operator()<false>();
        else
            emit_products.template operator()<true>();
    } else {
#pragma unroll
        for (int m = 0; m < S::mmas_tokens; ++m)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int column           = warp_column + m * 16 + p * 8;
                const bool live            = column < columns;
                const int token            = live ? destinations.tokens[column] : 0;
                const float coefficient    = live ? destinations.coefficients[column] : 0;
                const float weighted       = live ? coefficient * factor : 0;
                const bool finite_weighted =
                    fast_factor && isfinite(weighted) && (coefficient == 0.F || weighted != 0.F);
                const auto emit_rows       = [&]<bool Wide>() {
                    const auto rescale = [&](float value) {
                        if constexpr (Wide)
                            if (!finite_weighted)
                                return scale_wide<S>(value, input_multiplier, weight_multiplier,
                                                           coefficient);
                        return value * weighted;
                    };
#pragma unroll
                    for (int n = 0; n < S::mmas_rows; ++n) {
                        const float x = rescale(acc[m][0][n][2 * p]);
                        const float y = rescale(acc[m][0][n][2 * p + 1]);
                        const int row = warp_row + n * 8 + (lane & 3) * 2;
                        const float z = __shfl_xor_sync(0xffffffff, x, 1);
                        const float w = __shfl_xor_sync(0xffffffff, y, 1);
                        if (live && !(lane & 1))
                            add_output(output + token * S::hidden + row, x, y, z, w);
                    }
                };
                if (__builtin_expect(__all_sync(0xffffffff, finite_weighted), true))
                    emit_rows.template operator()<false>();
                else
                    emit_rows.template operator()<true>();
            }
    }
}

// One warp stages an 8- or 16-token fragment at a time in the retired TMA buffer.
template <class S>
__device__ __forceinline__ void
emit_coalesced(const Job job, const ExpertMatrixDeviceView& bank,
               const Destinations<S>& destinations, ActivationScale input_scale, float* output,
               float* scratch, int lane, int warp,
               const float (&acc)[S::mmas_tokens][1][S::mmas_rows][4]) {

    constexpr int rows    = S::warp_features;
    constexpr int stride  = rows + 4;
    constexpr int entries = S::epilogue_columns * stride;
    static_assert(S::persistent || entries * S::warps * sizeof(float) <= sizeof(Tile<S>));
    const int first_col = (warp / S::row_warps) * S::warp_columns;
    const int first_row = job.row_begin + (warp % S::row_warps) * rows;
    if (first_col >= job.columns) return;
    const float input_divisor  = input_scale.get(job.expert);
    const float matrix_divisor = bank.matrix_scales[job.physical * bank.matrix_scale_stride];
    const float factor         = 1.F / (input_divisor * matrix_divisor);
    float* tile                = scratch + warp * entries;
    if constexpr (S::epilogue_columns == 8) {
#pragma unroll
        for (int m = 0; m < S::mmas_tokens; ++m) {
            const int base = first_col + m * 16;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int fragment_col  = lane / 4;
                const int col           = base + p * 8 + fragment_col;
                const bool live         = col < job.columns;
                const float coefficient = live ? destinations.coefficients[col] : 0;
                const float weighted    = coefficient * factor;
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const float x = acc[m][0][n][p * 2], y = acc[m][0][n][p * 2 + 1];
                    const float2 products =
                        isfinite(weighted)
                            ? make_float2(weighted * x, weighted * y)
                            : make_float2(
                                  scale_wide<S>(x, input_divisor, matrix_divisor, coefficient),
                                  scale_wide<S>(y, input_divisor, matrix_divisor, coefficient));
                    *reinterpret_cast<float2*>(tile + fragment_col * stride + n * 8 +
                                               (lane & 3) * 2) = products;
                }
                __syncwarp();
#pragma unroll
                for (int index = lane; index < 8 * (rows / 4); index += 32) {
                    const int local_col = index / (rows / 4), row = (index % (rows / 4)) * 4;
                    const int out_col = base + p * 8 + local_col;
                    if (out_col < job.columns) {
                        const auto value =
                            common::load_vec<float4>(tile + local_col * stride + row);
                        const int token = destinations.tokens[out_col];
                        add_output(output + token * S::hidden + first_row + row, value.x, value.y,
                                   value.z, value.w);
                    }
                }
                __syncwarp();
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < S::mmas_tokens; ++m) {
            const int base = first_col + m * 16;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int fragment_col  = lane / 4 + p * 8;
                const int col           = base + fragment_col;
                const bool live         = col < job.columns;
                const float coefficient = live ? destinations.coefficients[col] : 0;
                const float weighted    = coefficient * factor;
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const float x = acc[m][0][n][p * 2], y = acc[m][0][n][p * 2 + 1];
                    const float2 products =
                        isfinite(weighted)
                            ? make_float2(weighted * x, weighted * y)
                            : make_float2(
                                  scale_wide<S>(x, input_divisor, matrix_divisor, coefficient),
                                  scale_wide<S>(y, input_divisor, matrix_divisor, coefficient));
                    *reinterpret_cast<float2*>(tile + fragment_col * stride + n * 8 +
                                               (lane & 3) * 2) = products;
                }
            }
            __syncwarp();
#pragma unroll
            for (int index = lane; index < 16 * (rows / 4); index += 32) {
                const int local_col = index / (rows / 4), row = (index % (rows / 4)) * 4;
                const int col = base + local_col;
                if (col < job.columns) {
                    const auto value = common::load_vec<float4>(tile + local_col * stride + row);
                    const int token  = destinations.tokens[col];
                    add_output(output + token * S::hidden + first_row + row, value.x, value.y,
                               value.z, value.w);
                }
            }
            __syncwarp();
        }
    }
}

template <class S>
__global__ __launch_bounds__(S::threads, S::redistribute_registers ? 1 : S::min_blocks) void kernel(
#if defined(_MSC_VER)
    // MSVC rejects the over-aligned (alignas(128)) maps as a by-value kernel parameter
    // (C2719), so they travel as a device pointer on Windows; other compilers keep
    // the __grid_constant__ by-value parameter. The body reads either spelling.
    const Maps* maps,
#else
    const __grid_constant__ Maps maps,
#endif
    const __grid_constant__ ExpertMatrixDeviceView bank,
    const __grid_constant__ clamped::Groups groups,
    const __grid_constant__ ActivationScale input_scale,
    const __grid_constant__ ActivationScale product_scale,
    const __grid_constant__ typename S::Activation activation, const float* coefficients,
    const std::uint8_t* token_scales, std::uint8_t* product, std::uint8_t* scales, float* output,
    int tokens, bool broadcast, const int* selected, int a4_route) {
#if defined(_MSC_VER)
    const Maps& maps_view = *maps;
#define NINFER_TMA_MAPS maps_view
#else
#define NINFER_TMA_MAPS maps
#endif
    if (selected && *selected != a4_route) return;
    constexpr int row_tiles = S::rows / S::features;
    const int tasks         = *groups.jobs * row_tiles;
    constexpr int chunk     = S::persistent ? 2 : 1;
    const auto task_at      = [=](int item) {
        return (blockIdx.x + item / chunk * gridDim.x) * chunk + item % chunk;
    };
    if (task_at(0) >= tasks) return;
    // The software fragment addresses require a zero-phase TMA swizzle base.
    extern __shared__ __align__(S::code_bytes == 64 ? 512 : 1024) std::uint8_t buffer[];
    auto& tile = *reinterpret_cast<Tile<S>*>(buffer);
    __shared__ Destinations<S> destinations;
    if constexpr (!S::gate && !S::persistent) {
        const auto job = get_job<S>(groups, bank, task_at(0));
        if (job.physical != UINT32_MAX && threadIdx.x < job.columns) {
            const int assignment                   = groups.assignments[job.packed + threadIdx.x];
            destinations.tokens[threadIdx.x]       = assignment / S::top_k;
            destinations.coefficients[threadIdx.x] = coefficients[assignment];
        }
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S::stages; ++stage) {
            common::cta_mbarrier_init(&tile.full[stage], 1);
            common::cta_mbarrier_init(&tile.empty[stage], S::warps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    const bool shared_input = broadcast && groups.load_range[0] == tokens;
    if (threadIdx.x < S::producer_warps * 32) {
        if constexpr (S::redistribute_registers) {
            if constexpr (S::gather_input)
                asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" : : : "memory");
            else
                asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" : : : "memory");
        }
        if (threadIdx.x != 0) return;
        int epoch = 0;
        // Keep the stage phase across jobs so this warp can fill the next tile
        // as soon as a consumer finishes a stage, including during the epilogue.
        for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
            const auto job = get_job<S>(groups, bank, task);
            if (job.physical != UINT32_MAX)
                produce<S>(tile, NINFER_TMA_MAPS, groups, job,
                           shared_input ? job.relative : job.packed,
                           job.physical * (bank.code_stride / (S::k / 2)),
                           job.physical * (bank.scale_stride / 16), epoch++);
            if constexpr (!S::persistent) break;
        }
        return;
    }
    if constexpr (S::redistribute_registers)
        asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" : : : "memory");
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32 - S::producer_warps;
    int epoch = 0;
    for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
        const auto job = get_job<S>(groups, bank, task);
        if (job.physical != UINT32_MAX) {
            float acc[S::mmas_tokens][S::branches][S::mmas_rows][4]{};
            if constexpr (!S::gate && S::persistent) {
                constexpr int consumers = S::warps * 32;
                const int tid           = threadIdx.x - S::producer_warps * 32;
                for (int col = tid; col < job.columns; col += consumers) {
                    const int a                    = groups.assignments[job.packed + col];
                    destinations.tokens[col]       = a / S::top_k;
                    destinations.coefficients[col] = coefficients[a];
                }
                asm volatile("bar.sync 1, %0;" : : "r"(consumers) : "memory");
            }
            consume<S>(tile, groups, job, token_scales, lane, warp, acc, epoch++);
            if constexpr (S::coalesced) {
                constexpr int consumers = S::warps * 32;
                if constexpr (!S::persistent)
                    asm volatile("bar.sync 1, %0;" : : "r"(consumers) : "memory");
                auto* epilogue = buffer + (S::persistent ? sizeof(Tile<S>) : 0);
                emit_coalesced<S>(job, bank, destinations, input_scale, output,
                                  reinterpret_cast<float*>(epilogue), lane, warp, acc);
            } else {
                emit_tile<S>(job, bank, destinations, input_scale, product_scale, activation,
                             product, scales, output, lane, warp, acc);
            }
            if constexpr (!S::gate && S::persistent)
                asm volatile("bar.sync 1, %0;" : : "r"(S::warps * 32) : "memory");
        } else if constexpr (S::gate) {
            constexpr int threads = S::warps * 32;
            const int tid         = threadIdx.x - S::producer_warps * 32;
            for (int v = tid; v < job.columns * (S::features / 16); v += threads) {
                const int c = job.packed + v / (S::features / 16);
                const int r = job.row_begin / 16 + v % (S::features / 16);
                *reinterpret_cast<uint2*>(product + c * (S::intermediate / 2) + r * 8) = {};
                scales[c * S::product_scale_stride + r]                                = 0;
            }
        }
        if constexpr (!S::persistent) break;
    }
#undef NINFER_TMA_MAPS
}

template <class S, CUtensorMapL2promotion WeightPromotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
          int BlocksPerSm = 2>
void launch(const ExpertMatrixDeviceView& bank, ActivationScale input_scale,
            ActivationScale product_scale, typename S::Activation activation,
            const clamped::Storage& storage, const float* coefficients, int jobs, int tokens,
            bool broadcast, CudaExecutionView execution, const int* selected = nullptr,
            int a4_route = 0) {
    constexpr int k = S::k, rows = S::rows * S::branches;
    const auto slots      = bank.physical_count - 1;
    const int assignments = tokens * S::top_k;

    constexpr auto code_swizzle =
        S::step_k == 128 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    const int input_rows = S::gather_input ? tokens : assignments;
    const std::uint32_t input_box_rows = S::gather_input ? 1u : std::uint32_t(S::columns);
    Maps maps{make_map(S::gate ? storage.input_codes : storage.product_codes, k / 2, input_rows,
                       S::code_bytes, input_box_rows, code_swizzle),
              make_map(bank.codes, k / 2, slots * (bank.code_stride / (k / 2)) + rows,
                       S::code_bytes, S::features, code_swizzle, WeightPromotion),
              make_map(S::gate ? storage.input_scales : storage.product_scales,
                       S::input_scale_stride, input_rows, 16, input_box_rows,
                       CU_TENSOR_MAP_SWIZZLE_NONE),
              make_map(bank.scales, 16, slots * (bank.scale_stride / 16) + rows * k / 256, 16,
                       S::scale_box_rows, CU_TENSOR_MAP_SWIZZLE_NONE, WeightPromotion)};
    constexpr int epilogue =
        S::persistent && S::coalesced
            ? S::epilogue_columns * (S::warp_features + 4) * S::warps * sizeof(float)
            : 0;
    const int shared = common::prepare_shared<sizeof(Tile<S>) + epilogue, kernel<S>, true>();
    const int tasks  = jobs * (S::rows / S::features);
    const int blocks = S::persistent ? std::min(common::div_up(tasks, 2),
                                                BlocksPerSm * execution.multiprocessor_count())
                                     : tasks;
#if defined(_MSC_VER)
    // MSVC cannot pass the over-aligned maps by value (C2719); stage them in device
    // memory and reference the kernel template directly.
    Maps* device_maps = nullptr;
    CUDA_CHECK(cudaMallocAsync(&device_maps, sizeof(Maps), execution.stream()));
    CUDA_CHECK(cudaMemcpyAsync(device_maps, &maps, sizeof(Maps), cudaMemcpyHostToDevice,
                               execution.stream()));
    kernel<S><<<blocks, S::threads, shared, execution.stream()>>>(
        device_maps, bank, storage.groups, input_scale, product_scale, activation, coefficients,
        static_cast<const std::uint8_t*>(storage.input_scales), storage.product_codes,
        static_cast<std::uint8_t*>(storage.product_scales), storage.routed_sum, tokens, broadcast,
        selected, a4_route);
    CUDA_CHECK(cudaFreeAsync(device_maps, execution.stream()));
#else
    kernel<S><<<blocks, S::threads, shared, execution.stream()>>>(
        maps, bank, storage.groups, input_scale, product_scale, activation, coefficients,
        static_cast<const std::uint8_t*>(storage.input_scales), storage.product_codes,
        static_cast<std::uint8_t*>(storage.product_scales), storage.routed_sum, tokens, broadcast,
        selected, a4_route);
#endif
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4::tma
