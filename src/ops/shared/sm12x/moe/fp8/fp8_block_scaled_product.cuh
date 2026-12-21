#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/sm12x/linear/fp8_block/fp8_block_a16_tma.cuh"
#include "shared/sm12x/linear/fp8_common/native_a16_sliced_k.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"
#include "shared/sm12x/moe/fp8/launch.h"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::sm12x::moe::fp8_block_shared {

using namespace fp8_block;
using namespace fp8_native;

struct SharedSwiGluProduct {
    float limit = 0.0F;

    __device__ __forceinline__ float operator()(float gate, float up) const {
        if (limit > 0.0F) {
            gate = fminf(gate, limit);
            up   = fmaxf(-limit, fminf(up, limit));
        }
        return gate * common::rcp_approx_ftz(1.0F + __expf(-gate)) * up;
    }
};

__device__ __forceinline__ unsigned scaled_product_half2_bits(__half2 value) {
    const __half2_raw raw = value;
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

// Private block-floating FP16 product; per-column groups retain FP32 range.
struct ScaledF16Output {
    __half* values;
    float* scales;
    int rows;
};

template <int Group>
__device__ __forceinline__ void store_scaled_f16_product(ScaledF16Output output, float4 v, int row,
                                                         int token, bool valid) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int d = Group / 8; d; d >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d, Group / 4));
    }
    if (m == 0.0F) m = 1.0F;
    const bool normal = m >= 1e-30F && m <= 1e30F;
    const auto divide = [&](float value) {
        return normal ? __fdividef(value, m) : __fdiv_rn(value, m);
    };
    const auto h0 = __floats2half2_rn(divide(v.x), divide(v.y));
    const auto h1 = __floats2half2_rn(divide(v.z), divide(v.w));
    if (valid) {
        common::store_vec(output.values + std::int64_t(token) * output.rows + row,
                          make_uint2(scaled_product_half2_bits(h0), scaled_product_half2_bits(h1)));
        if (row % Group == 0) {
            output.scales[std::int64_t(token) * (output.rows / Group) + row / Group] = m;
        }
    }
}

struct FloatProductOutput {
    float* data;
    int rows;
};

struct SwiGluFloatSlicedEpilogue {
    static constexpr bool kSwizzleRowStorage = true;
    SharedSwiGluProduct product;
    DeviceValidity validity;

    template <class S, class Tile>
    __device__ void finish_rows(FloatProductOutput output, Tile tile, int rb, int tb, int rows,
                                int tokens) const {
        constexpr int Half = S::kBlockRows / 2;
        for (int i = threadIdx.x; i < S::kBlockTokens * Half; i += S::kThreads) {
            const int r     = i % Half;
            const int t     = i / Half;
            const int row   = rb + r;
            const int token = tb + t;
            if (row < rows / 2 && token < tokens) {
                const float val = validity.is_valid(token, tokens)
                                      ? product(tile.at(r, t), tile.at(r + Half, t))
                                      : 0.0F;
                output.data[std::int64_t(token) * output.rows + row] = val;
            }
        }
    }
};

// The sliced-K contraction reduces both branches into its FP32 tile.
// One four-lane group normalizes sixteen products before any observable rounding.
struct ScaledF16SlicedProductEpilogue {
    static constexpr bool kSwizzleRowStorage = true;
    SharedSwiGluProduct product;
    int physical_tokens;

    template <class S, class Tile>
    __device__ void finish_rows(ScaledF16Output output, Tile tile, int rb, int tb, int rows,
                                int) const {
        constexpr int Group = S::kBlockRows / 2;
        static_assert(Group == 16);
        for (int i = threadIdx.x; i < S::kBlockTokens * (Group / 4); i += S::kThreads) {
            const int t = i / (Group / 4), r = (i % (Group / 4)) * 4;
            const float4 value{product(tile.at(r, t), tile.at(r + Group, t)),
                               product(tile.at(r + 1, t), tile.at(r + 1 + Group, t)),
                               product(tile.at(r + 2, t), tile.at(r + 2 + Group, t)),
                               product(tile.at(r + 3, t), tile.at(r + 3 + Group, t))};
            store_scaled_f16_product<Group>(output, value, rb + r, tb + t,
                                            rb + r + 3 < rows / 2 && tb + t < physical_tokens);
        }
    }
};

template <bool Joined>
struct SlicedDownEpilogue {
    static constexpr bool kSwizzleRowStorage = true;
    Fp8RowSharedEpilogue join;
    DeviceValidity validity;

    template <class S, class Tile>
    __device__ void finish_rows(ContiguousBf16Output output, Tile tile, int rb, int tb, int rows,
                                int tokens) const {
        constexpr int Pairs = S::kBlockRows / 2;
        const bool inplace_res =
            Joined && join.add_residual && (!join.residual || join.residual == output.data);
        for (int i = threadIdx.x; i < Pairs * S::kBlockTokens; i += S::kThreads) {
            const int r     = (i % Pairs) * 2;
            const int t     = i / Pairs;
            const int row   = rb + r;
            const int token = tb + t;
            if (row + 1 >= rows || token >= tokens) continue;
            auto* dst = output.at(row, token);
            if (!validity.is_valid(token, tokens)) {
                if constexpr (Joined) {
                    if (join.add_residual) {
                        if (!inplace_res) {
                            const auto* src = join.residual + std::int64_t(token) * rows + row;
                            common::store_vec(dst, common::load_vec<unsigned>(src));
                        }
                        continue;
                    }
                }
                common::store_vec(dst, 0U);
                continue;
            }
            float x = tile.at(r, t);
            float y = tile.at(r + 1, t);
            if constexpr (Joined) {
                if (join.shared_coeff) {
                    const float c = join.shared_coeff[token];
                    x *= c;
                    y *= c;
                }
                if (join.routed_sum) {
                    const float2 rs =
                        common::load_vec<float2>(join.routed_sum + std::int64_t(token) * rows + row);
                    x += rs.x;
                    y += rs.y;
                }
                if (join.add_residual) {
                    const auto* rptr =
                        (join.residual ? join.residual : output.data) + std::int64_t(token) * rows + row;
                    const float2 rv = __bfloat1622float2(common::load_vec<__nv_bfloat162>(rptr));
                    x += rv.x;
                    y += rv.y;
                }
            }
            common::store_vec(dst, __floats2bfloat162_rn(x, y));
        }
    }
};

template <int Group>
struct ScaledF16ProductEpilogue {
    SharedSwiGluProduct product;
    template <class C>
    static constexpr int kSharedBytes = C::kBlockRows / 2 * C::kBlockTokens * 4;

    template <class C, bool Full>
    __device__ void finish_tile(ScaledF16Output output, unsigned char* scratch,
                                float (&acc)[C::kMmaRows][C::kMmaTokens][4], int rb, int tb,
                                int rows, int tokens) const {
        constexpr int P = C::kBlockRows / 2;
        static_assert(C::kWarpsRows == 2 && P % 32 == 0);
        auto* tile = reinterpret_cast<float*>(scratch);
        const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
        const int wr = warp / C::kWarpsTokens, wt = warp % C::kWarpsTokens;
        auto at = [&](int r, int t) -> float& { return tile[t * P + (r ^ ((t & 6) << 2))]; };
        if (wr == 1) {
#pragma unroll
            for (int mi = 0; mi < C::kMmaRows; ++mi) {
#pragma unroll
                for (int ni = 0; ni < C::kMmaTokens; ++ni) {
                    const int r = mi * 16 + (lane >> 2);
                    const int t = wt * C::kWarpTokens + ni * 8 + 2 * (lane & 3);
                    const auto& a = acc[mi][ni];
                    at(r, t)         = a[0];
                    at(r, t + 1)     = a[1];
                    at(r + 8, t)     = a[2];
                    at(r + 8, t + 1) = a[3];
                }
            }
        }
        // Producer warp has already exited in fp8_block_a16_tma_body; sync only consumers.
        asm volatile("bar.sync 1, %0;" ::"r"(C::kThreads) : "memory");
        if (wr == 0) {
#pragma unroll
            for (int mi = 0; mi < C::kMmaRows; ++mi) {
#pragma unroll
                for (int ni = 0; ni < C::kMmaTokens; ++ni) {
                    const int r = mi * 16 + (lane >> 2);
                    const int t = wt * C::kWarpTokens + ni * 8 + 2 * (lane & 3);
                    const auto& a = acc[mi][ni];
                    at(r, t)         = product(a[0], at(r, t));
                    at(r, t + 1)     = product(a[1], at(r, t + 1));
                    at(r + 8, t)     = product(a[2], at(r + 8, t));
                    at(r + 8, t + 1) = product(a[3], at(r + 8, t + 1));
                }
            }
        }
        asm volatile("bar.sync 1, %0;" ::"r"(C::kThreads) : "memory");
        for (int i = tid; i < C::kBlockTokens * (P / 4); i += C::kThreads) {
            const int t  = i / (P / 4);
            const int r  = (i % (P / 4)) * 4;
            const auto v = common::load_vec<float4>(&at(r, t));
            store_scaled_f16_product<Group>(output, v, rb + r, tb + t,
                                            rb + r + 3 < rows / 2 && (Full || tb + t < tokens));
        }
    }
};

// Native DeviceValidity-aware FP8 Block-128 Sliced-K kernel (supports BF16 or FP32 inputs,
// BF16 or FP32 block scales, Paired gate+up or identity down, and zero-overhead invalid masking).
template <class S, class Input, bool Paired, class Output, class Epilogue>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void fp8_block_sliced_k_kernel(
    const Input* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const void* __restrict__ scales, int n, int input_rows, int tokens, bool scale_is_bf16,
    DeviceValidity validity, Output output, Epilogue epilogue) {
    constexpr int BR = S::kBlockRows, BT = S::kBlockTokens, WK = S::kWarpK;
    constexpr int BK = S::kBlockK, KW = S::kKWarps, ST = S::kStages;
    constexpr int MR = S::kMmaRows, MT = S::kMmaTokens;
    constexpr bool fp32_input = std::is_same_v<Input, float>;
    using Storage             = NativeFp8SlicedKStorage<S, Input, float>;
    constexpr int planes      = Storage::kPlanes;
    using RowTile             = NativeFp8SlicedRowTile<S, true>;

    const int token_tiles = (tokens + BT - 1) / BT;
    const int row_tile    = int(blockIdx.x) / token_tiles;
    const int token_begin = (int(blockIdx.x) % token_tiles) * BT;

    auto* raw         = common::shared_storage<Storage::kBytes>();
    auto* code_shared = raw;
    auto* activation  = reinterpret_cast<__nv_bfloat16*>(raw + Storage::kCodes);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int k         = S::kStaticK ? S::kStaticK : input_rows;
    const int row_begin = row_tile * (Paired ? BR / 2 : BR);
    const int groups    = (k + BK - 1) / BK;

    auto weight_row = [&](int lr) -> int {
        if constexpr (Paired) {
            constexpr int Half = BR / 2;
            return row_begin + (lr % Half) + (lr >= Half ? n / 2 : 0);
        } else {
            return row_begin + lr;
        }
    };

    float accum[MR][MT][4]{};
    const auto stage = [&](int slot, int group) {
        const int kb = group * BK;
        for (int item = tid; item < BR * (BK / 16); item += S::kThreads) {
            const int lr     = item / (BK / 16);
            const int chunk  = item % (BK / 16);
            const int row    = weight_row(lr);
            const bool valid = row < n && kb + chunk * 16 < k;
            common::cp_async_zfill<16, Cache::cg>(
                code_shared + slot * BR * BK + lr * BK + (chunk ^ (lr & 7)) * 16,
                codes + (valid ? std::int64_t(row) * k + kb + chunk * 16 : 0), valid ? 16 : 0);
        }
        for (int item = lane; item < BT * (WK / 8); item += 32) {
            const int lt    = item / (WK / 8);
            const int col   = (item % (WK / 8)) * 8;
            const int token = token_begin + lt;
            const int kk    = kb + warp * WK + col;
            const bool valid =
                token < tokens && kk < k && (fp32_input || validity.is_valid(token, tokens));
            auto* dst         = activation + (slot * KW * planes + warp * planes) * BT * WK;
            const int at      = lt * WK + common::swizzle_xor_64(lt, col);
            const auto offset = valid ? std::int64_t(token) * k + kk : 0;
            if constexpr (fp32_input) {
                const float4 first  = valid ? common::load_vec<float4>(x + offset) : float4{};
                const float4 second = valid ? common::load_vec<float4>(x + offset + 4) : float4{};
                const float values[]{first.x,  first.y,  first.z,  first.w,
                                     second.x, second.y, second.z, second.w};
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const auto hi        = __floats2bfloat162_rn(values[i], values[i + 1]);
                    const auto hi_values = __bfloat1622float2(hi);
                    const auto lo =
                        __floats2bfloat162_rn(values[i] - hi_values.x, values[i + 1] - hi_values.y);
                    common::store_vec(dst + at + i, hi);
                    common::store_vec(dst + BT * WK + at + i, lo);
                }
            } else {
                common::cp_async_zfill<16, Cache::ca>(dst + at, x + offset, valid ? 16 : 0);
            }
        }
    };

#pragma unroll
    for (int slot = 0; slot < ST; ++slot) {
        if (slot < groups) {
            stage(slot, slot);
            common::cp_commit();
        }
    }
#pragma unroll 1
    for (int group = 0; group < groups; ++group) {
        if (group + ST <= groups)
            common::cp_wait<ST - 1>();
        else
            common::cp_wait<0>();
        __syncthreads();
        const int slot   = group % ST;
        const int warp_k = group * BK + warp * WK;
        const auto* xs   = activation + (slot * KW * planes + warp * planes) * BT * WK;
        const auto pair  = [&](int lr, int col) -> unsigned {
            if constexpr (BR < 16)
                if (lr >= BR) return 0u;
            const int column = warp * WK + col;
            const int byte   = ((column / 16) ^ (lr & 7)) * 16 + (column & 15);
            const auto bits =
                common::load_vec<std::uint16_t>(code_shared + slot * BR * BK + lr * BK + byte);
            return common::fp8_e4m3x2_to_bf16x2_bits(bits);
        };
#pragma unroll
        for (int scale_group = 0; scale_group < WK; scale_group += 128) {
            float partial[MR][MT][4]{};
#pragma unroll
            for (int kk = scale_group; kk < scale_group + 128; kk += 16) {
                unsigned af[MR][4];
#pragma unroll
                for (int mi = 0; mi < MR; ++mi) {
                    const int lr = mi * 16 + gid, col = kk + lid * 2;
                    af[mi][0] = pair(lr, col);
                    af[mi][1] = pair(lr + 8, col);
                    af[mi][2] = pair(lr, col + 8);
                    af[mi][3] = pair(lr + 8, col + 8);
                }
#pragma unroll
                for (int plane = 0; plane < planes; ++plane) {
                    unsigned bf[MT][2];
#pragma unroll
                    for (int ni = 0; ni < MT; ++ni) {
                        const int lt  = BT < 8 || BT % 8 == 0 ? ni * 8 + (lane & 7) % BT
                                                              : (ni * 8 + (lane & 7)) % BT;
                        const int col = kk + ((lane >> 3) & 1) * 8;
                        common::ldmatrix_x2(bf[ni][0], bf[ni][1],
                                            common::smem_addr(xs + plane * BT * WK + lt * WK +
                                                              common::swizzle_xor_64(lt, col)));
                    }
#pragma unroll
                    for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
                        for (int ni = 0; ni < MT; ++ni) {
                            auto& a = partial[mi][ni];
                            common::mma_bf16(a[0], a[1], a[2], a[3], af[mi][0], af[mi][1],
                                             af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                        }
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < MR; ++mi) {
                const int row0   = weight_row(mi * 16 + gid);
                const int row1   = weight_row(mi * 16 + gid + 8);
                const int column = warp_k + scale_group;
                const auto load_s = [&](int r) -> float {
                    if (r >= n || column >= k) return 0.0F;
                    return load_fp8_block_scale(scales, std::int64_t(r / 128) * (k / 128) + column / 128,
                                                scale_is_bf16);
                };
                const float s0 = load_s(row0);
                const float s1 = (BR >= 16) ? load_s(row1) : 0.0F;
#pragma unroll
                for (int ni = 0; ni < MT; ++ni) {
                    auto& a       = accum[mi][ni];
                    const auto& b = partial[mi][ni];
                    a[0]          = fmaf(b[0], s0, a[0]);
                    a[1]          = fmaf(b[1], s0, a[1]);
                    a[2]          = fmaf(b[2], s1, a[2]);
                    a[3]          = fmaf(b[3], s1, a[3]);
                }
            }
        }
        __syncthreads();
        if (group + ST < groups) {
            stage(slot, group + ST);
            common::cp_commit();
        }
    }

    auto* partial = reinterpret_cast<float*>(raw);
    if (warp != 0) {
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                const auto& a = accum[mi][ni];
                common::store_vec(partial + ((warp * MR * MT + mi * MT + ni) * 32 + lane) * 4,
                                  make_float4(a[0], a[1], a[2], a[3]));
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int mi = 0; mi < MR; ++mi) {
#pragma unroll
            for (int ni = 0; ni < MT; ++ni) {
                auto& a = accum[mi][ni];
#pragma unroll
                for (int split = 1; split < KW; ++split) {
                    const float4 b = common::load_vec<float4>(
                        partial + ((split * MR * MT + mi * MT + ni) * 32 + lane) * 4);
                    a[0] += b.x;
                    a[1] += b.y;
                    a[2] += b.z;
                    a[3] += b.w;
                }
                const int lr = mi * 16 + gid, lt = ni * 8 + 2 * lid;
                if (lt < BT) {
                    partial[RowTile::offset(lr, lt)] = a[0];
                    if constexpr (BR >= 16) partial[RowTile::offset(lr + 8, lt)] = a[2];
                }
                if (lt + 1 < BT) {
                    partial[RowTile::offset(lr, lt + 1)] = a[1];
                    if constexpr (BR >= 16) partial[RowTile::offset(lr + 8, lt + 1)] = a[3];
                }
            }
        }
    }
    __syncthreads();
    epilogue.template finish_rows<S>(output, RowTile{partial}, row_begin, token_begin, n, tokens);
    pdl::trigger_dependents();
}

template <class S, bool Paired, class Input, class Output, class Epilogue>
void launch_fp8_block_sliced_k(const Fp8BlockA16Operands<Input>& p, DeviceValidity validity,
                               Output output, Epilogue epilogue, int dev, cudaStream_t stream) {
    constexpr int bytes   = NativeFp8SlicedKStorage<S, Input, float>::kBytes;
    constexpr auto kernel = fp8_block_sliced_k_kernel<S, Input, Paired, Output, Epilogue>;
    const int blocks =
        common::div_up(p.rows, S::kBlockRows) * common::div_up(p.tokens, S::kBlockTokens);
    const auto shared = common::prepare_shared<bytes, kernel>(dev);
    kernel<<<static_cast<unsigned>(blocks), S::kThreads, shared, stream>>>(
        p.x, p.codes, p.scales, p.rows, p.k, p.tokens, p.scale_is_bf16, validity, output, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Scaled-FP16 TMA Down Contraction + Warp-Shuffle Join Epilogue
// ============================================================================

struct ScaledF16BlockOperands {
    const __half* x;
    const std::uint8_t* codes;
    const void* scales;
    const float* input_scales;
    int rows, k, tokens;
    bool scale_is_bf16;
};

template <class S>
Fp8TmaDescriptors scaled_f16_block_maps(const ScaledF16BlockOperands& p) {
    validate_native_fp8<S>(p);
    CUtensorMap activation{};
    const std::uint64_t dims[]{64, std::uint64_t(p.k / 64), std::uint64_t(p.tokens)};
    const std::uint64_t strides[]{128, std::uint64_t(p.k) * 2};
    const std::uint32_t box[]{64, std::uint32_t(S::kBlockK / 64), std::uint32_t(S::kBlockTokens)};
    const std::uint32_t steps[]{1, 1, 1};
    const auto status = cuTensorMapEncodeTiled(
        &activation, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<__half*>(p.x), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("scaled F16 FFN TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return {activation, fp8_tma_map(p.codes, p.rows, p.k, S::kBlockRows, S::kBlockK)};
}

template <bool Joined>
struct DownEpilogue {
    int logical_tokens;
    Fp8RowSharedEpilogue join;
    DeviceValidity validity;

    __device__ __forceinline__ void store_fragment(ContiguousBf16Output output, int row, int token,
                                                   float4 value, int rows, int tokens) const {
        const int end          = min(tokens, logical_tokens);
        const unsigned lane    = threadIdx.x & 31U;
        const int rb           = row - int(lane >> 2);
        const int tb           = token - 2 * int(lane & 3U);
        const unsigned source  = (lane & 3U) * 8U + (lane >> 3);
        const int rr           = rb + 2 * int(lane & 7U);
        const int tt           = tb + 2 * int(lane >> 3);
        if constexpr (!Joined) {
            const auto encode_col = [&](int t, float v0, float v8) -> unsigned {
                if (t >= end || !validity.is_valid(t, end)) return 0U;
                return common::pack_bf16x2(v0, v8);
            };
            const unsigned even  = encode_col(token, value.x, value.z);
            const unsigned odd   = encode_col(token + 1, value.y, value.w);
            const unsigned shift = (lane & 4U) * 4U;
            const unsigned e0    = __shfl_sync(0xffffffffU, even, source);
            const unsigned e1    = __shfl_sync(0xffffffffU, even, source + 4);
            const unsigned o0    = __shfl_sync(0xffffffffU, odd, source);
            const unsigned o1    = __shfl_sync(0xffffffffU, odd, source + 4);
            const unsigned ev    = ((e0 >> shift) & 0xffffU) | (((e1 >> shift) & 0xffffU) << 16);
            const unsigned od    = ((o0 >> shift) & 0xffffU) | (((o1 >> shift) & 0xffffU) << 16);
            if (tt < end) common::store_vec(output.at(rr, tt), ev);
            if (tt + 1 < end) common::store_vec(output.at(rr, tt + 1), od);
        } else {
            // Shuffle into contiguous (rr, rr+1) pairs before reading routed_sum / residual so
            // 8 lanes load 64B (float2) / 32B (bf16x2) coalesced sectors with half the instructions.
            const float ex0 = __shfl_sync(0xffffffffU, value.x, source);
            const float ex1 = __shfl_sync(0xffffffffU, value.x, source + 4);
            const float ez0 = __shfl_sync(0xffffffffU, value.z, source);
            const float ez1 = __shfl_sync(0xffffffffU, value.z, source + 4);
            const float ey0 = __shfl_sync(0xffffffffU, value.y, source);
            const float ey1 = __shfl_sync(0xffffffffU, value.y, source + 4);
            const float ew0 = __shfl_sync(0xffffffffU, value.w, source);
            const float ew1 = __shfl_sync(0xffffffffU, value.w, source + 4);
            const bool hi   = (lane & 4U) != 0U;
            const float2 ev = make_float2(hi ? ez0 : ex0, hi ? ez1 : ex1);
            const float2 od = make_float2(hi ? ew0 : ey0, hi ? ew1 : ey1);
            const bool inplace_res =
                join.add_residual && (!join.residual || join.residual == output.data);

            const auto store_col = [&](int t, float2 v) {
                if (t >= end) return;
                auto* dst = output.at(rr, t);
                if (!validity.is_valid(t, end)) {
                    if (join.add_residual) {
                        if (!inplace_res) {
                            const auto* src = join.residual + std::int64_t(t) * rows + rr;
                            common::store_vec(dst, common::load_vec<unsigned>(src));
                        }
                        return;
                    }
                    common::store_vec(dst, 0U);
                    return;
                }
                if (join.shared_coeff) {
                    const float c = join.shared_coeff[t];
                    v.x *= c;
                    v.y *= c;
                }
                if (join.routed_sum) {
                    const float2 rs =
                        common::load_vec<float2>(join.routed_sum + std::int64_t(t) * rows + rr);
                    v.x += rs.x;
                    v.y += rs.y;
                }
                if (join.add_residual) {
                    const auto* rptr =
                        (join.residual ? join.residual : output.data) + std::int64_t(t) * rows + rr;
                    const float2 rv = __bfloat1622float2(common::load_vec<__nv_bfloat162>(rptr));
                    v.x += rv.x;
                    v.y += rv.y;
                }
                common::store_vec(dst, __floats2bfloat162_rn(v.x, v.y));
            };
            store_col(tt, ev);
            store_col(tt + 1, od);
        }
    }
};

template <class S, class O, class E>
__device__ __forceinline__ void scaled_f16_block_tma_body(const Fp8TmaDescriptors& maps,
                                                          ScaledF16BlockOperands p, O output,
                                                          E epilogue, int tile_idx) {
    constexpr int BR = S::kBlockRows, BT = S::kBlockTokens, BK = S::kBlockK, ST = S::kStages;
    constexpr int Group = S::kInputGroup;
    static_assert(S::kBlockRows <= 128 && 128 % S::kBlockRows == 0);
    static_assert(Group == 16 || Group == 32 || Group == 64 || Group == 128);
    extern __shared__ __align__(128) unsigned char raw[];
    auto* weights = raw;
    auto* inputs  = reinterpret_cast<__half*>(raw + ST * BR * BK);
    auto* full    = reinterpret_cast<std::uint64_t*>(raw + fp8_block_tma_scratch_bytes<S, E>);
    auto* empty   = full + ST;
    int ri = 0, ti = 0;
    native_fp8_tile<S>(tile_idx, p.rows, p.tokens, ri, ti);
    const int rb = ri * BR, tb = ti * BT, K = S::kStaticK ? S::kStaticK : p.k;
    const int tiles     = K / BK;
    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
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
            const int slot = kt % ST;
            common::cta_mbarrier_wait(empty + slot, 1U ^ ((kt / ST) & 1U));
            if (lane == 0) {
                common::cta_mbarrier_arrive_expect_tx(full + slot, (BR + 2 * BT) * BK);
                common::tma_load_2d(weights + slot * BR * BK, &maps.weight, kt * BK, rb,
                                    full + slot);
                common::tma_load_3d(inputs + slot * BT * BK, &maps.activation, 0, kt * (BK / 64),
                                    tb, full + slot);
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
        float partial[S::kMmaRows][S::kMmaTokens][4]{};
#pragma unroll 1
        for (int kt = 0; kt < tiles; ++kt) {
            const int slot = kt % ST;
            common::cta_mbarrier_wait(full + slot, (kt / ST) & 1U);
            const auto* ws = weights + slot * BR * BK;
            const auto* xs = inputs + slot * BT * BK;
            unsigned af[S::kMmaRows][4], bf[S::kMmaTokens][2];
            const auto load = [&](int kk) {
#pragma unroll
                for (int r = 0; r < S::kMmaRows; ++r) {
                    const int row   = wr * S::kWarpRows + r * 16 + (lane >> 2);
                    const int col   = kk + (lane & 3) * 2;
                    const auto pair = [&](int rw, int cl) {
                        const auto bits = common::fp8_code2_to_half2(common::load_vec<std::uint16_t>(
                            ws + rw * BK + fp8_mma_shared_byte<S>(rw, cl)));
                        return scaled_product_half2_bits(bits);
                    };
                    af[r][0] = pair(row, col);
                    af[r][1] = pair(row + 8, col);
                    af[r][2] = pair(row, col + 8);
                    af[r][3] = pair(row + 8, col + 8);
                }
#pragma unroll
                for (int t = 0; t < S::kMmaTokens; ++t) {
                    const int row = wt * S::kWarpTokens + t * 8 + (lane & 7);
                    const int col = kk + ((lane >> 3) & 1) * 8;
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
                        common::mma_f16(a[0], a[1], a[2], a[3], af[r][0], af[r][1], af[r][2],
                                        af[r][3], bf[t][0], bf[t][1]);
                    }
                }
                if (((kt * BK + kk + 16) % Group) == 0) {
                    const float weight_scale = load_fp8_block_scale(
                        p.scales, std::int64_t(rb / 128) * (K / 128) + (kt * BK) / 128,
                        p.scale_is_bf16);
                    const int group = (kt * BK + kk) / Group;
#pragma unroll
                    for (int t = 0; t < S::kMmaTokens; ++t) {
                        const int token = tb + wt * S::kWarpTokens + t * 8 + 2 * (lane & 3);
                        const float sx =
                            token < p.tokens
                                ? p.input_scales[std::int64_t(token) * (K / Group) + group]
                                : 0.F;
                        const float sy =
                            token + 1 < p.tokens
                                ? p.input_scales[std::int64_t(token + 1) * (K / Group) + group]
                                : 0.F;
#pragma unroll
                        for (int r = 0; r < S::kMmaRows; ++r) {
                            accum[r][t][0] =
                                fmaf(partial[r][t][0] * sx, weight_scale, accum[r][t][0]);
                            accum[r][t][1] =
                                fmaf(partial[r][t][1] * sy, weight_scale, accum[r][t][1]);
                            accum[r][t][2] =
                                fmaf(partial[r][t][2] * sx, weight_scale, accum[r][t][2]);
                            accum[r][t][3] =
                                fmaf(partial[r][t][3] * sy, weight_scale, accum[r][t][3]);
#pragma unroll
                            for (int j = 0; j < 4; ++j) partial[r][t][j] = 0.F;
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
    native_fp8_finish<Fp8BlockTmaConsumerSchedule<S>, true>(output, epilogue, raw, accum, rb, tb,
                                                            p.rows, p.tokens);
}

template <class S, class O, class E>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void scaled_f16_block_tma_kernel(
    const __grid_constant__ Fp8TmaDescriptors maps, ScaledF16BlockOperands p, O output,
    E epilogue) {
    scaled_f16_block_tma_body<S>(maps, p, output, epilogue, int(blockIdx.x));
}

} // namespace ninfer::ops::sm12x::moe::fp8_block_shared
