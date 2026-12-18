#include "cuda_bridge.h"
#include "shared/sm12x/moe/nvfp4/launch.h"
#include "shared/sm12x/moe/nvfp4/bf16_dot.cuh"

#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <algorithm>

namespace ninfer::ops::sm12x::moe {
namespace {

// One FP32-sized row per packed assignment. SIMT reads FP32 directly.
// For MMA the row stores either two compensated BF16 planes or a scaled
// FP16 prefix and its inverse exponent in the unused second half.
struct Product {
    std::uint16_t* values;
    int width;

    __device__ std::uint16_t* row(int column) const {
        return values + std::int64_t(column) * 2 * width;
    }

    template <bool Fp16>
    __device__ void store(int column, int feature, float value) const {
        auto* p = row(column);
        if constexpr (Fp16) {
            reinterpret_cast<float*>(p)[feature] = value;
        } else {
            auto* high            = reinterpret_cast<__nv_bfloat16*>(p);
            const auto rounded    = __float2bfloat16_rn(value);
            high[feature]         = rounded;
            high[width + feature] = __float2bfloat16_rn(value - __bfloat162float(rounded));
        }
    }

    __device__ float inverse(int column) const {
        const auto exponent = *reinterpret_cast<const std::uint8_t*>(row(column) + width);
        return __uint_as_float(unsigned(127 - exponent) << 23);
    }
};

// Cache up to two 1024-feature stripes in registers, so the ordinary
// case performs one read and one compacting write per value.
template <int CachedStripes>
__global__ void normalize_product(Product product, GroupedRoutingBuffers grp, const int* ids) {
    constexpr bool CacheRow = CachedStripes > 0;
    __shared__ float maxima[8];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    if (grp.meta[3] <= 2) return;
    for (int col = blockIdx.x; col < grp.meta[1]; col += gridDim.x) {
        if (grp.meta[5] && grp.counts[ids[grp.sorted_assign[col]]] <= 2) continue;
        auto* row       = product.row(col);
        const auto* src = reinterpret_cast<const float4*>(row);
        float maximum   = 0.F;
        float4 cached[CacheRow ? CachedStripes : 1]{};
        const int stripes = CacheRow ? CachedStripes : (product.width + 1023) / 1024;
#pragma unroll 2
        for (int part = 0; part < stripes; ++part) {
            const int idx = part * 256 + tid;
            if (idx >= product.width / 4) continue;
            const auto v = src[idx];
            if constexpr (CacheRow) cached[part] = v;
            maximum =
                fmaxf(maximum, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        maximum = common::warp_max(maximum);
        if (lane == 0) maxima[warp] = maximum;
        __syncthreads();
        maximum = common::warp_max(lane < 8 ? maxima[lane] : 0.F);
        // Clamped SwiGLU has magnitude at most 100. Power-of-two
        // normalization makes the FP16 conversion safe for tiny products.
        const int exponent = min(120, 141 - int((__float_as_uint(maximum) >> 23) & 255));
        const float scale  = __uint_as_float(unsigned(127 + exponent) << 23);
#pragma unroll 2
        for (int part = 0; part < stripes; ++part) {
            const int i = part * 256 + tid;
            float4 v{};
            if constexpr (CacheRow) {
                v = cached[part];
            } else {
                if (i < product.width / 4) v = src[i];
                __syncthreads();
            }
            if (i < product.width / 4)
                common::store_vec(row + 4 * i,
                                  make_uint2(common::pack_f16x2(v.x * scale, v.y * scale),
                                             common::pack_f16x2(v.z * scale, v.w * scale)));
            if constexpr (!CacheRow) __syncthreads();
        }
        if constexpr (CacheRow) __syncthreads();
        if (!tid)
            *reinterpret_cast<std::uint8_t*>(row + product.width) =
                static_cast<std::uint8_t>(exponent);
    }
}

__device__ __forceinline__ float gated_product(ClampedSwiGluAct act, float g, float u) {
    g = fminf(g, act.limit);
    u = fmaxf(-act.limit, fminf(u, act.limit));
    return g * common::rcp_approx_ftz(1.F + __expf(-g)) * u;
}

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    Csf32ScaleView csf;
    float multiplier;
    int k;
    int intermediate;
};

__device__ Matrix matrix(ExpertMatrixDeviceView bank, int expert, int k, int intermediate) {
    const auto mat = resolve_expert_matrix(bank, expert);
    return {reinterpret_cast<const std::uint8_t*>(mat.codes),
            reinterpret_cast<const std::uint8_t*>(mat.scales),
            mat.csf,
            bank.format == QType::NVFP4_MUL ? mat.matrix_scale : 1.F / mat.matrix_scale,
            k,
            intermediate};
}

template <bool Gate, int Rows, int Columns, int KStep, int Stages, bool Fp16, bool RegisterPipeline>
struct Schedule {
    static constexpr bool gate = Gate;
    static constexpr int rows = Rows, columns = Columns, k_step = KStep, stages = Stages;
    static constexpr int feature_rows       = Gate ? Rows / 2 : Rows;
    static constexpr int threads            = Rows;
    static constexpr int mma_tokens         = Columns / 8;
    static constexpr bool fp16_product      = Fp16;
    static constexpr bool bf16_weights      = Gate || !Fp16;
    static constexpr int planes             = Gate || Fp16 ? 1 : 2;
    static constexpr bool register_pipeline = RegisterPipeline;
};

template <class S>
struct Tile {
    alignas(16) std::uint16_t inputs[S::stages][S::planes][S::columns * S::k_step];
    alignas(16) std::uint8_t codes[S::stages][S::rows * (S::k_step / 2)];
    alignas(16) std::uint8_t scales[S::stages][S::register_pipeline ? 1 : 128 * (S::k_step / 16)];
    int sources[S::columns];
};

template <bool Bf16>
__device__ __forceinline__ unsigned scale_pair(unsigned bits) {
    if constexpr (Bf16) {
        return common::fp8_e4m3x2_to_bf16x2_bits(bits);
    } else {
        unsigned value;
        asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(value) : "h"(static_cast<std::uint16_t>(bits)));
        return value;
    }
}

template <bool Bf16>
__device__ __forceinline__ unsigned weight_pair(std::uint8_t code, unsigned scale) {
    if constexpr (Bf16) {
        return common::nvfp4_pair_bf16_scaled(code, scale);
    } else {
        unsigned value, result;
        asm("{.reg .b8 p;mov.b32 {p,_,_,_},%1;cvt.rn.f16x2.e2m1x2 %0,p;}"
            : "=r"(value)
            : "r"(unsigned(code)));
        asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(result) : "r"(value), "r"(scale));
        return result;
    }
}

template <class S>
__device__ __forceinline__ int weight_row(int row0, int row, int intermediate) {
    return row0 + row + (S::gate && row >= S::rows / 2 ? intermediate - S::rows / 2 : 0);
}

template <class S>
__device__ __forceinline__ int code_offset(int row, int byte) {
    const int offset = row * (S::k_step / 2) + byte;
    if constexpr (S::register_pipeline) {
        static_assert(S::k_step == 128);
        // Permute aligned 16-byte chunks within each 128-byte row pair so
        // lanes caching different rows do not all hit the same banks.
        return offset ^ ((row & 7) * 16);
    }
    return offset;
}

template <class S, bool Compressed, bool CopyCodes = true, bool CopyInputs = true>
__device__ __forceinline__ void stage(Tile<S>& tile, int slot, int kt, int row0, Matrix weight,
                                      const __nv_bfloat16* x, Product product, int active_columns) {
    const int tid = threadIdx.x, k0 = kt * S::k_step;
    if constexpr (CopyCodes) {
        for (int v = tid; v < S::rows * (S::k_step / 32); v += S::threads) {
            const int row = v / (S::k_step / 32), k = v % (S::k_step / 32) * 32;
            common::cp_async<16, Cache::cg>(
                tile.codes[slot] + code_offset<S>(row, k / 2),
                weight.codes +
                    std::int64_t(weight_row<S>(row0, row, weight.intermediate)) * (weight.k / 2) +
                    (k0 + k) / 2);
        }
        if constexpr (Compressed) {
            const int warp = tid / 32;
            for (int b = warp; b < (S::rows / 32) * (S::k_step / 32); b += S::threads / 32) {
                const int row   = b / (S::k_step / 32) * 32;
                const int group = b % (S::k_step / 32) * 2;
                common::csf32_dev::decode_block_32x2_to_linear(
                    weight.csf, weight_row<S>(row0, row, weight.intermediate), k0 / 16 + group,
                    tile.scales[slot] + common::nvfp4_scale_byte_offset(row, group, S::k_step), 16);
            }
        } else if constexpr (!S::register_pipeline) {
            for (int v = tid; v < S::rows * (S::k_step / 64); v += S::threads) {
                const int row = v / (S::k_step / 64), group = v % (S::k_step / 64) * 4;
                common::cp_async<4>(
                    tile.scales[slot] + common::nvfp4_scale_byte_offset(row, group, S::k_step),
                    weight.scales + common::nvfp4_scale_byte_offset(
                                        weight_row<S>(row0, row, weight.intermediate),
                                        k0 / 16 + group, weight.k));
            }
        }
    }
    if constexpr (CopyInputs) {
        for (int v = tid; v < active_columns * (S::k_step / 8); v += S::threads) {
            const int column = v / (S::k_step / 8), k = v % (S::k_step / 8) * 8;
            const int source      = tile.sources[column];
            const int destination = column * S::k_step + common::swizzle_xor_64(column, k);
            if constexpr (S::gate) {
                common::cp_async_zfill<16>(tile.inputs[slot][0] + destination,
                                           x + std::int64_t(source >= 0 ? source : 0) * weight.k +
                                               k0 + k,
                                           source >= 0 ? 16 : 0);
            } else {
                const auto offset = std::int64_t(source >= 0 ? source : 0) * weight.k * 2 + k0 + k;
                common::cp_async_zfill<16>(tile.inputs[slot][0] + destination,
                                           product.values + offset, source >= 0 ? 16 : 0);
                if constexpr (S::planes == 2)
                    common::cp_async_zfill<16>(tile.inputs[slot][1] + destination,
                                               product.values + offset + weight.k,
                                               source >= 0 ? 16 : 0);
            }
        }
    }
    common::cp_commit();
}

template <class S, bool Compressed>
__device__ __forceinline__ void contract(Tile<S>& tile, int row0, Matrix weight,
                                         const __nv_bfloat16* x, Product product, int valid_columns,
                                         float (&acc)[2][S::mma_tokens][4]) {
    const int lane = threadIdx.x % 32, wm = threadIdx.x / 32;
#pragma unroll
    for (int i = 0; i < S::stages; ++i) {
        if constexpr (S::register_pipeline) {
            stage<S, Compressed, true, false>(tile, i, i, row0, weight, x, product,
                                              (valid_columns + 7) / 8 * 8);
            stage<S, Compressed, false, true>(tile, i, i, row0, weight, x, product,
                                              (valid_columns + 7) / 8 * 8);
        } else {
            stage<S, Compressed>(tile, i, i, row0, weight, x, product, (valid_columns + 7) / 8 * 8);
        }
    }
#pragma unroll 1
    for (int kt = 0; kt < weight.k / S::k_step; ++kt) {
        const int slot      = kt % S::stages;
        const int owned_row = S::gate ? wm * 16 + (lane & 15) + (lane >> 4) * (S::rows / 2)
                                      : wm * 32 + (lane & 15) + (lane >> 4) * 16;
        unsigned scale_words[S::k_step / 64];
        if constexpr (S::register_pipeline) {
#pragma unroll
            for (int word = 0; word < S::k_step / 64; ++word)
                scale_words[word] = common::load_vec<unsigned>(
                    weight.scales + common::nvfp4_scale_byte_offset(
                                        weight_row<S>(row0, owned_row, weight.intermediate),
                                        kt * (S::k_step / 16) + word * 4, weight.k));
        }
        // The register pipeline commits codes and inputs as separate groups.
        common::cp_wait<(S::register_pipeline ? 2 : 1) * (S::stages - 1)>();
        __syncthreads();
        unsigned code_words[S::k_step / 8];
        const int next = kt + S::stages;
        if constexpr (S::register_pipeline) {
#pragma unroll
            for (int part = 0; part < S::k_step / 32; ++part) {
                const auto v             = common::load_vec<uint4>(tile.codes[slot] +
                                                                   code_offset<S>(owned_row, part * 16));
                code_words[part * 4]     = v.x;
                code_words[part * 4 + 1] = v.y;
                code_words[part * 4 + 2] = v.z;
                code_words[part * 4 + 3] = v.w;
            }
            // All lanes own their code row now; reuse its shared slot while
            // contracting. The copy wrappers do not carry a memory clobber.
            __syncthreads();
            asm volatile("" ::: "memory");
            if (next < weight.k / S::k_step)
                stage<S, Compressed, true, false>(tile, slot, next, row0, weight, x, product,
                                                  (valid_columns + 7) / 8 * 8);
            else
                common::cp_commit();
        }
#pragma unroll
        for (int k = 0; k < S::k_step; k += 16) {
            unsigned a[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int base   = S::gate ? wm * 16 + m * (S::rows / 2) : wm * 32 + m * 16;
                const int row    = base + (lane >> 2);
                const int column = k + (lane & 3) * 2;
                const auto scale = [&](int half) {
                    if constexpr (S::register_pipeline)
                        return static_cast<std::uint8_t>(
                            __shfl_sync(0xffffffff, scale_words[k / 64],
                                        m * 16 + half * 8 + (lane >> 2)) >>
                            (8 * ((k / 16) & 3)));
                    else
                        return tile.scales[slot][common::nvfp4_scale_byte_offset(
                            row + half * 8, k / 16, S::k_step)];
                };
                const auto low_scale  = scale(0);
                const auto high_scale = scale(1);
                const unsigned low_factor =
                    scale_pair<S::bf16_weights>(unsigned(low_scale) * 0x101U);
                const unsigned high_factor =
                    scale_pair<S::bf16_weights>(unsigned(high_scale) * 0x101U);
                if constexpr (S::register_pipeline) {
                    const auto code = [&](int half, int part) {
                        return static_cast<std::uint8_t>(
                            __shfl_sync(0xffffffff, code_words[k / 8 + part],
                                        m * 16 + half * 8 + (lane >> 2)) >>
                            (8 * (lane & 3)));
                    };
                    a[m][0] = weight_pair<S::bf16_weights>(code(0, 0), low_factor);
                    a[m][1] = weight_pair<S::bf16_weights>(code(1, 0), high_factor);
                    a[m][2] = weight_pair<S::bf16_weights>(code(0, 1), low_factor);
                    a[m][3] = weight_pair<S::bf16_weights>(code(1, 1), high_factor);
                } else {
                    const auto* low  = tile.codes[slot] + row * (S::k_step / 2) + column / 2;
                    const auto* high = tile.codes[slot] + (row + 8) * (S::k_step / 2) + column / 2;
                    a[m][0]          = weight_pair<S::bf16_weights>(low[0], low_factor);
                    a[m][1]          = weight_pair<S::bf16_weights>(high[0], high_factor);
                    a[m][2]          = weight_pair<S::bf16_weights>(low[4], low_factor);
                    a[m][3]          = weight_pair<S::bf16_weights>(high[4], high_factor);
                }
            }
            // High and low input contractions share one FP32 accumulator.
#pragma unroll
            for (int plane = 0; plane < S::planes; ++plane)
#pragma unroll
                for (int n = 0; n < S::mma_tokens; ++n) {
                    if (n * 8 >= valid_columns) continue;
                    const int row    = n * 8 + (lane & 7);
                    const int column = k + ((lane >> 3) & 1) * 8;
                    unsigned b[2];
                    common::ldmatrix_x2(b[0], b[1],
                                        common::smem_addr(tile.inputs[slot][plane] +
                                                          row * S::k_step +
                                                          common::swizzle_xor_64(row, column)));
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        if constexpr (S::bf16_weights)
                            common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                             a[m][0], a[m][1], a[m][2], a[m][3], b[0], b[1]);
                        else
                            common::mma_f16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                            a[m][0], a[m][1], a[m][2], a[m][3], b[0], b[1]);
                    }
                }
        }
        __syncthreads();
        if (next < weight.k / S::k_step) {
            if constexpr (S::register_pipeline)
                stage<S, Compressed, false, true>(tile, slot, next, row0, weight, x, product,
                                                  (valid_columns + 7) / 8 * 8);
            else
                stage<S, Compressed>(tile, slot, next, row0, weight, x, product,
                                     (valid_columns + 7) / 8 * 8);
        } else
            common::cp_commit();
    }
    common::cp_wait<0>();
}

template <class S, bool Compressed, int Subtiles, int StaticHidden = 0>
__global__
__launch_bounds__(S::threads,
                  S::fp16_product&& S::columns == 64 && S::k_step == 128 && S::stages == 1
                      ? 3
                      : 0) void grouped(const __nv_bfloat16* x, ExpertMatrixDeviceView bank,
                                        GroupedRoutingBuffers groups, Product product, float* sum,
                                        int hidden, ClampedSwiGluAct activation, int row_window) {
    constexpr bool Gate = S::gate;
    if constexpr (StaticHidden) {
        hidden        = StaticHidden;
        product.width = StaticHidden / 4;
    }
    const int jobs      = groups.select_jobs();
    const int row_tiles = (Gate ? product.width : hidden) / S::feature_rows;
    // Keep the full down projection together for short, imbalanced
    // workloads where revisiting weights for each window is expensive.
    const bool mixed = (groups.meta[3] - 1) * groups.meta[2] > groups.meta[1];
    const int window = Gate || (mixed && S::k_step == 128 && product.width >= hidden / 2)
                           ? row_tiles
                           : min(row_tiles, row_window);
    const int tasks  = jobs * ((row_tiles + window - 1) / window) * window * Subtiles;
    auto& tile       = *reinterpret_cast<Tile<S>*>(common::shared_storage<sizeof(Tile<S>)>());
    const int lane = threadIdx.x % 32, wm = threadIdx.x / 32;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        // Keep the two halves of a wide job next to one another on Down.
        // Adjacent CTAs can share a panel of weights through L2.
        const int stripe = task / (window * Subtiles);
        const int row_tile =
            stripe / jobs * window + (Gate ? task % window : task / Subtiles % window);
        if (row_tile >= row_tiles) continue;
        const int job    = stripe % jobs;
        const int offset = (Gate ? task / window % Subtiles : task % Subtiles) * S::columns;
        const int begin  = groups.job_starts[job] + offset;
        const int count  = min(S::columns, groups.job_counts[job] - offset);
        if constexpr (Subtiles > 1 && S::k_step == 64) {
            if (count <= 0) continue;
        }
        const int end    = begin + count;
        const int row0   = row_tile * S::feature_rows;
        auto weight =
            matrix(bank, groups.job_experts[job], Gate ? hidden : product.width, product.width);
        if (!weight.codes) {
            if constexpr (Gate) {
                for (int i = threadIdx.x; i < count * S::feature_rows; i += S::threads)
                    product.store<S::fp16_product>(begin + i / S::feature_rows,
                                                   row0 + i % S::feature_rows, 0.F);
            }
            continue;
        }
        for (int col = threadIdx.x; col < S::columns; col += S::threads)
            tile.sources[col] =
                col < count ? (Gate ? groups.sorted_tokens[begin + col] : begin + col) : -1;
        __syncthreads();
        float acc[2][S::mma_tokens][4]{};
        contract<S, Compressed>(tile, row0, weight, x, product, count, acc);
#pragma unroll
        for (int n = 0; n < S::mma_tokens; ++n) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int col = begin + n * 8 + (lane & 3) * 2 + t;
                if (col >= end) continue;
                if constexpr (Gate) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int r   = row0 + wm * 16 + (lane >> 2) + half * 8;
                        const float g = acc[0][n][t + 2 * half] * weight.multiplier;
                        const float u = acc[1][n][t + 2 * half] * weight.multiplier;
                        product.store<S::fp16_product>(col, r, gated_product(activation, g, u));
                    }
                } else {
                    const float inverse = S::fp16_product ? product.inverse(col) : 1.F;
                    const float factor  = weight.multiplier * groups.sorted_weights[col];
                    auto* dst           = sum + std::int64_t(groups.sorted_tokens[col]) * hidden;
#pragma unroll
                    for (int m = 0; m < 2; ++m)
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int r = row0 + wm * 32 + m * 16 + (lane >> 2) + half * 8;
                            atomicAdd(dst + r, (acc[m][n][t + half * 2] * inverse) * factor);
                        }
                }
            }
        }
        __syncthreads();
    }
}

template <bool Compressed>
__device__ std::uint8_t read_scale(Matrix mat, int row, int group) {
    if constexpr (Compressed) return common::csf32_dev::decode_single_scale(mat.csf, row, group);
    return mat.scales[common::nvfp4_scale_byte_offset(row, group, mat.k)];
}

template <bool Compressed>
__global__ __launch_bounds__(128) void vector_gate(const __nv_bfloat16* x,
                                                   ExpertMatrixDeviceView bank,
                                                   GroupedRoutingBuffers groups, Product product,
                                                   int Hidden, ClampedSwiGluAct activation) {
    constexpr int MaxColumns = 2;
    const int Intermediate   = product.width;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int jobs = groups.select_jobs();
    for (int task = blockIdx.x; task < jobs * (Intermediate / 4); task += gridDim.x) {
        const int job = task / (Intermediate / 4), row = task % (Intermediate / 4) * 4 + warp;
        const int expert = groups.job_experts[job];
        const int begin = groups.offsets[expert], end = groups.offsets[expert + 1];

        auto weight = matrix(bank, expert, Hidden, Intermediate);
        if (!weight.codes) {
            if (!lane)
                for (int col = begin; col < end; ++col) product.store<true>(col, row, 0.F);
            continue;
        }
        const auto* first = x + std::int64_t(groups.sorted_tokens[begin]) * Hidden;
        const auto* second_token =
            begin + 1 < end ? x + std::int64_t(groups.sorted_tokens[begin + 1]) * Hidden : first;
        float gate[MaxColumns]{}, up[MaxColumns]{}, gate_odd[MaxColumns]{}, up_odd[MaxColumns]{};
        for (int group = lane; group < Hidden / 16; group += 32) {
            const auto* gc = weight.codes + std::int64_t(row) * (Hidden / 2) + group * 8;
            const auto* uc = gc + std::int64_t(Intermediate) * (Hidden / 2);
            unsigned g[8], u[8];
            decode_nvfp4_group_bf16(common::load_vec<int2>(gc),
                                    read_scale<Compressed>(weight, row, group), g);
            decode_nvfp4_group_bf16(common::load_vec<int2>(uc),
                                    read_scale<Compressed>(weight, row + Intermediate, group), u);
#pragma unroll
            for (int col = 0; col < MaxColumns; ++col) {
                if (begin + col >= end) continue;
                const auto* ptr = (col ? second_token : first) + group * 16;
                const auto low  = common::load_vec<uint4>(ptr);
                const auto high = common::load_vec<uint4>(ptr + 8);
                dot_nvfp4_bf16_dual(g, low, high, gate[col], gate_odd[col]);
                dot_nvfp4_bf16_dual(u, low, high, up[col], up_odd[col]);
            }
        }
#pragma unroll
        for (int col = 0; col < MaxColumns; ++col) {
            const float g = common::warp_reduce_sum(gate[col] + gate_odd[col]) * weight.multiplier;
            const float u = common::warp_reduce_sum(up[col] + up_odd[col]) * weight.multiplier;
            if (!lane && begin + col < end)
                product.store<true>(begin + col, row, gated_product(activation, g, u));
        }
    }
}

template <bool Compressed>
__global__ __launch_bounds__(128) void vector_down(ExpertMatrixDeviceView bank,
                                                   GroupedRoutingBuffers groups, Product product,
                                                   int Hidden, float* sum) {
    constexpr int MaxColumns = 2;
    const int Intermediate   = product.width;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int jobs = groups.select_jobs();
    for (int task = blockIdx.x; task < jobs * (Hidden / 8); task += gridDim.x) {
        const int job = task / (Hidden / 8), flat = task % (Hidden / 8) * 8 + warp * 2;
        const int expert = groups.job_experts[job];
        const int begin = groups.offsets[expert], end = groups.offsets[expert + 1];

        const auto weight = matrix(bank, expert, Intermediate, Intermediate);
        if (!weight.codes) continue;
        int rows[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int index = flat + r;
            rows[r]         = index / 128 * 128 + ((index & 127) >> 2) + (index & 3) * 32;
        }
        float accum[2][MaxColumns]{};
        for (int group = lane; group < Intermediate / 16; group += 32) {
            int2 codes[2];
            unsigned scales[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const auto* address =
                    weight.codes + std::int64_t(rows[r]) * (Intermediate / 2) + group * 8;
                asm("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                    : "=r"(codes[r].x), "=r"(codes[r].y)
                    : "l"(address));
                const unsigned scale = read_scale<Compressed>(weight, rows[r], group);
                scales[r]            = scale_pair<true>(scale | (scale << 8));
            }
            unsigned high[MaxColumns][16];
#pragma unroll
            for (int col = 0; col < MaxColumns; ++col) {
                if (begin + col >= end) continue;
                const auto offset = std::int64_t(begin + col) * Intermediate + group * 16;
                // Short expert groups keep the original FP32 product. SIMT
                // needs no FP16 staging or separate normalization pass.
#pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const auto v = common::load_vec<uint4>(
                        reinterpret_cast<const float*>(product.values) + offset + part * 4);
                    high[col][part * 4]     = v.x;
                    high[col][part * 4 + 1] = v.y;
                    high[col][part * 4 + 2] = v.z;
                    high[col][part * 4 + 3] = v.w;
                }
            }
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                unsigned values[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned word = pair < 4 ? codes[r].x : codes[r].y;
                    const auto code     = static_cast<std::uint8_t>(word >> (8 * (pair & 3)));
                    values[r]           = weight_pair<true>(code, scales[r]);
                }
#pragma unroll
                for (int col = 0; col < MaxColumns; ++col) {
                    if (begin + col >= end) continue;
                    const float x = __uint_as_float(high[col][2 * pair]);
                    const float y = __uint_as_float(high[col][2 * pair + 1]);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const auto w  = common::bf16x2_bits_to_float2(values[r]);
                        accum[r][col] = fmaf(w.x, x, accum[r][col]);
                        accum[r][col] = fmaf(w.y, y, accum[r][col]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int col = 0; col < MaxColumns; ++col) {
                const float dot = common::warp_reduce_sum(accum[r][col]);
                if (!lane && begin + col < end) {
                    const int col_idx = begin + col;
                    atomicAdd(sum + std::int64_t(groups.sorted_tokens[col_idx]) * Hidden + rows[r],
                              (dot * weight.multiplier) * groups.sorted_weights[col_idx]);
                }
            }
    }
}

} // namespace

void launch_nvfp4_grouped_a16(const __nv_bfloat16* x, int tokens, const RoutedMoeSpec& spec,
                              const ExpertBankDeviceView& bank, const int* ids, const float* coeff,
                              DeviceSubset subset, DeviceValidity validity, MoeHitCounter hits,
                              GroupedRoutingBuffers grp, float* mid, float* sum, int sms, int dev,
                              cudaStream_t stream, bool wait_route_pdl) {
    const int h = spec.ffn.hidden, i = spec.ffn.intermediate;
    const Product product{reinterpret_cast<std::uint16_t*>(mid), i};
    const ClampedSwiGluAct activation{spec.ffn.activation.clamp_limit};
    const bool csf  = bank.gate_up.layout == QuantLayout::Csf32;
    const bool half = !csf && activation.limit <= 10.F;
    constexpr ExpertTiles ordinary{{2, 8, 32, 128, 192}, {2, 8, 32, 64, 64, 64}};
    auto tiles      = ordinary;
    const bool wide = half && i >= h / 2;
    // For the short 4:1 projection, specialize the two-panel contraction
    // so both strides are constants in the dequantization and MMA loop.
    constexpr int short_hidden = 4096;
    const bool paired          = wide || (half && h == short_hidden && i == h / 4 && tokens <= 128);
    if (paired) {
        // Both 64-column halves are live. Keep them in a single descriptor.
        tiles.upper[2] = tiles.columns[2] = 64;
        tiles.columns[3]                  = 128;
    } else if (half) {
        tiles.columns[5] = 128;
    }
    launch_moe_grouping(ids, coeff, tokens, spec.experts, spec.top_k, tokens <= 2 ? 2 : 0, subset,
                        validity, hits, grp, stream, wait_route_pdl);
    if (tokens > 2) launch_expert_tiles(grp, spec.experts, tiles, stream);
    launch_zero_fp32_buffer(sum, static_cast<std::size_t>(tokens) * h, stream);
    const auto phase = [&]<bool Gate, bool Compressed, bool Fp16>() {
        const auto& weights = Gate ? bank.gate_up : bank.down;
        grp.bucket          = tokens <= 2 ? -1 : 0;
        if constexpr (Gate)
            vector_gate<Compressed>
                <<<6 * sms, 128, 0, stream>>>(x, weights, grp, product, h, activation);
        else
            vector_down<Compressed><<<6 * sms, 128, 0, stream>>>(weights, grp, product, h, sum);
        CUDA_CHECK(cudaGetLastError());
        auto run = [&]<int B, int Rows, int KStep, int Stages, int Columns = 0, int Subtiles = 1,
                       bool Reg = false, int Hidden = 0>() {
            if (tokens <= tiles.upper[B - 1]) return;
            constexpr int width   = Columns ? Columns : ordinary.columns[B];
            using S               = Schedule<Gate, Rows, width, KStep, Stages, Fp16, Reg>;

            grp.bucket            = B;
            // Keep related column tiles close in L2. Rotate partial jobs
            // across CTAs when the number of columns is not a tile multiple.
            const int queue = Subtiles == 2 ? 6 : B >= 4 || (B == 3 && i < h / 2) ? 3 : 6;
            const int window      = B == 3 && Subtiles == 2 && wide ? 8 : 4;
            constexpr auto kernel = grouped<S, Compressed, Subtiles, Hidden>;
            const int shared      = common::prepare_shared<sizeof(Tile<S>), kernel>(dev);
            kernel<<<queue * sms - (B >= 3), S::threads, shared, stream>>>(
                x, weights, grp, product, sum, h, activation, window);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens <= 8 && h >= 256 && i >= 256)
            run.template operator()<1, 64, 128, 2>();
        else
            run.template operator()<1, 128, 128, 1>();
        if constexpr (Fp16) {
            if (paired) {
                run.template operator()<2, 128, 128, 1, 64>();
                if (wide)
                    run.template operator()<3, 128, 128, 1, 64, 2, Gate>();
                else
                    run.template operator()<3, 128, 128, 1, 64, 2, false, short_hidden>();
            } else {
                run.template operator()<2, 128, 128, 1>();
                run.template operator()<3, 128, 128, 1>();
            }
        } else {
            run.template operator()<2, 128, 128, 1>();
            run.template operator()<3, 128, 128, 1>();
        }
        // Three full 64-column tiles avoid a half-empty final 128-column tile.
        run.template operator()<4, 128, 64, 1>();
        if (Fp16 && !wide)
            run.template operator()<5, 128, 64, 2, 64, 2>();
        else
            run.template operator()<5, 128, 64, 1>();
    };
    const auto project = [&]<bool Compressed, bool Fp16>() {
        phase.template operator()<true, Compressed, Fp16>();
        if constexpr (Fp16) {
            if (tokens > 2) {
                const int blocks = std::min(tokens * spec.top_k, 6 * sms);
                if (i <= 1024)
                    normalize_product<1><<<blocks, 256, 0, stream>>>(product, grp, ids);
                else if (i <= 2048)
                    normalize_product<2><<<blocks, 256, 0, stream>>>(product, grp, ids);
                else
                    normalize_product<0><<<blocks, 256, 0, stream>>>(product, grp, ids);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        if (tokens > 64) launch_expert_tiles(grp, spec.experts, tiles, stream, true);
        phase.template operator()<false, Compressed, Fp16>();
    };
    if (csf)
        project.template operator()<true, false>();
    else if (half)
        project.template operator()<false, true>();
    else
        project.template operator()<false, false>();
}
} // namespace ninfer::ops::sm12x::moe
