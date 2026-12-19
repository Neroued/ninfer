#pragma once

#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/epilogue/swiglu_packet.h"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x {

// ============================================================================
// SwiGLU Product Functors (2 compact instantiations: Plain vs General)
// ============================================================================
__device__ __forceinline__ float swiglu_fast_silu_mul(float gate, float up) {
    float inv_denom;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_denom) : "f"(1.0F + __expf(-gate)));
    return (gate * inv_denom) * up;
}

struct SwiGluPlainProduct {
    __device__ __forceinline__ float operator()(int, float gate, float up) const {
        return swiglu_fast_silu_mul(gate, up);
    }
};

struct SwiGluGeneralProduct {
    const __nv_bfloat16* bias = nullptr;
    std::int32_t half_rows    = 0;
    float clamp_limit         = 0.0F;

    __device__ __forceinline__ float operator()(int row, float gate, float up) const {
        if (row >= half_rows) { return 0.0F; }
        if (bias != nullptr) {
            gate += __bfloat162float(bias[row]);
            up += __bfloat162float(bias[row + half_rows]);
        }
        if (clamp_limit > 0.0F) {
            gate = fminf(gate, clamp_limit);
            up   = fmaxf(-clamp_limit, fminf(up, clamp_limit));
        }
        return swiglu_fast_silu_mul(gate, up);
    }
};

template <class Fn>
inline void with_swiglu_product(const __nv_bfloat16* bias, std::int32_t half_rows,
                                float clamp_limit, Fn&& fn) {
    if (bias == nullptr && clamp_limit <= 0.0F) {
        fn(SwiGluPlainProduct{});
    } else {
        fn(SwiGluGeneralProduct{bias, half_rows, clamp_limit});
    }
}

// ============================================================================
// CTA-Local Quantized Packet Sinks (NVFP4 RowMajor/Tiled128/Tiled256 + MXFP8)
// ============================================================================
template <nvfp4::Nvfp4ScaleLayout Layout>
struct Nvfp4PacketOutput {
    static constexpr nvfp4::Nvfp4ScaleLayout kLayout = Layout;
    std::uint8_t* codes        = nullptr;
    std::uint8_t* scales       = nullptr;
    __nv_bfloat16* opt_bf16    = nullptr;
    std::int32_t half_rows     = 0;
    std::int32_t tokens        = 0;
    std::int32_t padded_tokens = 0;
    float input_scale          = 1.0F;
};

struct Mxfp8PacketOutput {
    std::uint8_t* codes     = nullptr;
    std::uint8_t* scales    = nullptr;
    __nv_bfloat16* opt_bf16 = nullptr;
    std::int32_t half_rows  = 0;
    std::int32_t tokens     = 0;
};

template <class T>
struct IsNvfp4PacketOutput : std::false_type {};
template <nvfp4::Nvfp4ScaleLayout L>
struct IsNvfp4PacketOutput<Nvfp4PacketOutput<L>> : std::true_type {};

template <class T>
inline constexpr bool is_packet_output_v =
    IsNvfp4PacketOutput<T>::value || std::is_same_v<T, Mxfp8PacketOutput>;

template <nvfp4::Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t swiglu_nvfp4_scale_offset(int token, int group,
                                                                  int groups_per_row) {
    if constexpr (Layout == nvfp4::Nvfp4ScaleLayout::RowMajor) {
        return static_cast<std::int64_t>(token) * groups_per_row + group;
    } else {
        constexpr int kGroupsPerTile = nvfp4::kNvfp4ScaleTileGroups;
        constexpr int kBlockTokens   = nvfp4::kNvfp4ScaleTileTokens<Layout>;
        const int tiles_per_plane    = groups_per_row / kGroupsPerTile;
        const int token_tile         = token / kBlockTokens;
        const int group_tile         = group / kGroupsPerTile;
        const int tile               = token_tile * tiles_per_plane + group_tile;
        return static_cast<std::int64_t>(tile) * kBlockTokens * kGroupsPerTile +
               static_cast<std::int64_t>(token - token_tile * kBlockTokens) * kGroupsPerTile +
               (group - group_tile * kGroupsPerTile);
    }
}

// Drain a [TileTokens, HalfRows] BF16 SMEM tile (stride >= HalfRows, 16B aligned per row)
// into either ContiguousBf16Output, Nvfp4PacketOutput<L>, or Mxfp8PacketOutput.
template <int TileTokens, int HalfRows, int Threads, bool FullTokens, class Output>
__device__ __forceinline__ void
swiglu_drain_smem_tile(const Output& output, const __nv_bfloat16* __restrict__ tile, int stride,
                       int row_begin, int token_begin, int half_rows, int token_end, int tid,
                       int owned_token_begin = 0) {
    if constexpr (IsNvfp4PacketOutput<Output>::value) {
        static_assert((HalfRows % 16) == 0, "NVFP4 packet output requires HalfRows % 16 == 0");
        constexpr int kGroupsPerTile = HalfRows / 16;
        const int groups_per_row     = output.half_rows >> 4;
        const int code_bytes_per_row = output.half_rows >> 1;
        const int group_begin        = row_begin >> 4;
        for (int item = tid; item < TileTokens * kGroupsPerTile; item += Threads) {
            const int lt = item / kGroupsPerTile;
            const int lg = item - lt * kGroupsPerTile;
            const int gt = token_begin + lt;
            const int gg = group_begin + lg;
            if (gg >= groups_per_row || gt < owned_token_begin) { continue; }
            if (FullTokens || gt < output.tokens) {
                const auto* src = tile + lt * stride + lg * 16;
                const common::Nvfp4QuantizedK16 q =
                    common::quantize_nvfp4_k16(src, output.input_scale);
                common::store_vec(
                    output.codes + static_cast<std::int64_t>(gt) * code_bytes_per_row + gg * 8,
                    make_uint2(q.codes_lo, q.codes_hi));
                output.scales[swiglu_nvfp4_scale_offset<Output::kLayout>(gt, gg, groups_per_row)] =
                    q.scale;
                if (output.opt_bf16 != nullptr) {
                    const std::int64_t dst_off =
                        static_cast<std::int64_t>(gt) * output.half_rows + (gg * 16);
                    common::store_vec(output.opt_bf16 + dst_off, common::load_vec<uint4>(src));
                    common::store_vec(output.opt_bf16 + dst_off + 8,
                                      common::load_vec<uint4>(src + 8));
                }
            } else if constexpr (Output::kLayout != nvfp4::Nvfp4ScaleLayout::RowMajor) {
                if (gt < output.padded_tokens) {
                    output.scales[swiglu_nvfp4_scale_offset<Output::kLayout>(
                        gt, gg, groups_per_row)] = 0;
                }
            }
        }
    } else if constexpr (std::is_same_v<Output, Mxfp8PacketOutput>) {
        static_assert((HalfRows % 32) == 0, "MXFP8 packet output requires HalfRows % 32 == 0");
        static_assert((Threads % 32) == 0, "MXFP8 packet output requires whole warps");
        constexpr int kGroupsPerTile = HalfRows / 32;
        constexpr int kTotalGroups   = TileTokens * kGroupsPerTile;
        constexpr int kGroupsPerIter = Threads >> 2;
#pragma unroll 1
        for (int item = tid >> 2; item < kTotalGroups; item += kGroupsPerIter) {
            const int lt = item / kGroupsPerTile;
            const int lg = item - lt * kGroupsPerTile;
            const int gt = token_begin + lt;
            if (gt < owned_token_begin || (!FullTokens && gt >= output.tokens)) {
                continue;
            }
            const int groups_per_row = output.half_rows >> 5;
            const int gg             = (row_begin >> 5) + lg;
            const int lane           = tid & 31;
            const int part           = tid & 3;
            const bool grp_ok        = (gg < groups_per_row);
            unsigned sc_byte         = 0U;
            if (grp_ok) {
                const auto* src = tile + lt * stride + lg * 32 + part * 8;
                const uint4 p   = common::load_vec<uint4>(src);
                const unsigned words[4]{p.x, p.y, p.z, p.w};
                float maximum = 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = common::bf16x2_bits_to_float2(words[i]);
                    maximum        = fmaxf(maximum, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                const unsigned mask4 = 0xFU << (lane & 28);
                maximum = fmaxf(maximum, __shfl_xor_sync(mask4, maximum, 1, 4));
                maximum = fmaxf(maximum, __shfl_xor_sync(mask4, maximum, 2, 4));
                const auto sc           = common::fp8_ue8m0_scale(maximum);
                sc_byte                 = static_cast<unsigned>(sc.scale);
                const std::int64_t gidx = static_cast<std::int64_t>(gt) * groups_per_row + gg;
                unsigned c0, c1, c2, c3;
                {
                    const float2 f0 = common::bf16x2_bits_to_float2(p.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(p.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(p.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(p.w);
                    c0              = common::fp8_quant_code2(f0.x, f0.y, sc.inverse_scale);
                    c1              = common::fp8_quant_code2(f1.x, f1.y, sc.inverse_scale);
                    c2              = common::fp8_quant_code2(f2.x, f2.y, sc.inverse_scale);
                    c3              = common::fp8_quant_code2(f3.x, f3.y, sc.inverse_scale);
                }
                common::store_vec(output.codes + gidx * 32 + part * 8,
                                  make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
                if (output.opt_bf16 != nullptr) {
                    const std::int64_t dst_off =
                        static_cast<std::int64_t>(gt) * output.half_rows + (gg * 32) + part * 8;
                    common::store_vec(output.opt_bf16 + dst_off, common::load_vec<uint4>(src));
                }
            }
            if constexpr ((kGroupsPerTile & 3) == 0) {
                const unsigned mask16        = 0xFFFFU << (lane & 16);
                const unsigned s1            = __shfl_down_sync(mask16, sc_byte, 4, 16);
                const unsigned s2            = __shfl_down_sync(mask16, sc_byte, 8, 16);
                const unsigned s3            = __shfl_down_sync(mask16, sc_byte, 12, 16);
                const int g0                 = gg - (lg & 3);
                const std::int64_t base_gidx = static_cast<std::int64_t>(gt) * groups_per_row + g0;
                const bool vec4_ok =
                    (g0 + 3 < groups_per_row) &&
                    ((reinterpret_cast<std::uintptr_t>(output.scales + base_gidx) & 3U) == 0U);
                if (vec4_ok) {
                    if ((lane & 15) == 0) {
                        const std::uint32_t packed =
                            sc_byte | (s1 << 8) | (s2 << 16) | (s3 << 24);
                        common::store_vec(output.scales + base_gidx, packed);
                    }
                } else if (part == 0 && grp_ok) {
                    output.scales[static_cast<std::int64_t>(gt) * groups_per_row + gg] =
                        static_cast<std::uint8_t>(sc_byte);
                }
            } else if constexpr ((kGroupsPerTile & 1) == 0) {
                const unsigned mask8         = 0xFFU << (lane & 24);
                const unsigned s1            = __shfl_down_sync(mask8, sc_byte, 4, 8);
                const int g0                 = gg - (lg & 1);
                const std::int64_t base_gidx = static_cast<std::int64_t>(gt) * groups_per_row + g0;
                const bool vec2_ok =
                    (g0 + 1 < groups_per_row) &&
                    ((reinterpret_cast<std::uintptr_t>(output.scales + base_gidx) & 1U) == 0U);
                if (vec2_ok) {
                    if ((lane & 7) == 0) {
                        const std::uint16_t packed =
                            static_cast<std::uint16_t>(sc_byte | (s1 << 8));
                        common::store_vec(output.scales + base_gidx, packed);
                    }
                } else if (part == 0 && grp_ok) {
                    output.scales[static_cast<std::int64_t>(gt) * groups_per_row + gg] =
                        static_cast<std::uint8_t>(sc_byte);
                }
            } else if (part == 0 && grp_ok) {
                output.scales[static_cast<std::int64_t>(gt) * groups_per_row + gg] =
                    static_cast<std::uint8_t>(sc_byte);
            }
        }
    } else {
        static_assert((HalfRows % 8) == 0, "BF16 vector drain requires HalfRows % 8 == 0");
        constexpr int kVecsPerToken = HalfRows / 8;
        const bool vec_aligned      = ((half_rows & 7) == 0);
        for (int item = tid; item < TileTokens * kVecsPerToken; item += Threads) {
            const int lt = item / kVecsPerToken;
            const int lr = (item - lt * kVecsPerToken) * 8;
            const int gt = token_begin + lt;
            if (gt >= owned_token_begin && (FullTokens || gt < token_end)) {
                if (vec_aligned && (row_begin + lr + 7 < half_rows)) {
                    linear_store_bf16_vector(output, row_begin + lr, gt,
                                             common::load_vec<uint4>(tile + lt * stride + lr));
                } else if (row_begin + lr < half_rows) {
                    const int base_row       = row_begin + lr;
                    const __nv_bfloat16* src = tile + lt * stride + lr;
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        if (base_row + j < half_rows) { *output.at(base_row + j, gt) = src[j]; }
                    }
                }
            }
        }
    }
}

template <nvfp4::Nvfp4ScaleLayout Layout>
__global__ void nvfp4_swiglu_zero_pad_scales_kernel(std::uint8_t* __restrict__ scales, int tokens,
                                                    int padded_tokens, int groups_per_row) {
    const std::int64_t total =
        static_cast<std::int64_t>(padded_tokens - tokens) *
        static_cast<std::int64_t>(groups_per_row);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
             static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x)) {
        const int tok = tokens + static_cast<int>(idx / groups_per_row);
        const int grp = static_cast<int>(idx % groups_per_row);
        scales[swiglu_nvfp4_scale_offset<Layout>(tok, grp, groups_per_row)] = 0;
    }
}

template <class Output>
inline void maybe_zero_nvfp4_swiglu_pad_scales(const Output& output, cudaStream_t stream) {
    if (occ_probe_active()) [[unlikely]] { return; }
    if constexpr (IsNvfp4PacketOutput<Output>::value) {
        if constexpr (Output::kLayout != nvfp4::Nvfp4ScaleLayout::RowMajor) {
            if (output.padded_tokens > output.tokens) {
                const int groups_per_row = output.half_rows >> 4;
                const std::int64_t total =
                    static_cast<std::int64_t>(output.padded_tokens - output.tokens) *
                    groups_per_row;
                const unsigned blocks =
                    static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
                nvfp4_swiglu_zero_pad_scales_kernel<Output::kLayout><<<blocks, 256, 0, stream>>>(
                    output.scales, output.tokens, output.padded_tokens, groups_per_row);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
}

// ============================================================================
// Sync helper safe for both normal CTAs and warp-specialized consumer subsets
// ============================================================================
template <class S>
inline constexpr bool swiglu_is_consumer_subset_v = []() constexpr {
    if constexpr (requires { S::kConsumerSubset; }) {
        if constexpr (S::kConsumerSubset) return true;
    }
    return false;
}();

template <class S>
inline constexpr int swiglu_producer_threads_v = []() constexpr {
    if constexpr (requires { S::kProducerThreads; }) {
        return S::kProducerThreads;
    } else {
        return 0;
    }
}();

template <class S>
inline constexpr int swiglu_active_threads_v = []() constexpr {
    if constexpr (requires { S::kConsumerThreads; }) {
        return S::kConsumerThreads;
    } else {
        return S::kThreads - swiglu_producer_threads_v<S>;
    }
}();

template <class S>
__device__ __forceinline__ void swiglu_sync_consumers() {
    if constexpr (swiglu_is_consumer_subset_v<S> || swiglu_producer_threads_v<S> > 0) {
        asm volatile("bar.sync 1, %0;" ::"r"(swiglu_active_threads_v<S>) : "memory");
    } else {
        __syncthreads();
    }
}

template <class S>
__device__ __forceinline__ int swiglu_consumer_tid() {
    if constexpr (swiglu_producer_threads_v<S> > 0 && !swiglu_is_consumer_subset_v<S>) {
        return static_cast<int>(threadIdx.x) - swiglu_producer_threads_v<S>;
    } else {
        return static_cast<int>(threadIdx.x);
    }
}

// ============================================================================
// Paired Row Policies
// ============================================================================
template <int RowsPerBranch>
struct SwiGluBranchRows {
    static_assert(RowsPerBranch > 0 && (RowsPerBranch & (RowsPerBranch - 1)) == 0);
    static constexpr bool kPaired          = true;
    static constexpr int kOutputRowsPerCta = RowsPerBranch;

    __device__ __forceinline__ int weight_row(int begin, int row, int rows) const {
        return begin + (row % RowsPerBranch) + (row >= RowsPerBranch ? (rows / 2) : 0);
    }
};

template <class Schedule>
struct SwiGluTokenMajorMmaRows {
    static_assert(Schedule::kWarpRows % 16 == 0);
    static constexpr bool kPaired          = true;
    static constexpr bool kWarpPaired      = true;
    static constexpr bool kContiguous      = false;
    static constexpr bool kContiguousPairs = true;
    static constexpr int kOutputRowsPerCta = Schedule::kBlockRows / 2;

    __device__ __forceinline__ int weight_row(int begin, int local_row, int rows) const {
        constexpr int half_warp = Schedule::kWarpRows / 2;
        const int warp          = local_row / Schedule::kWarpRows;
        const int within        = local_row - warp * Schedule::kWarpRows;
        return begin + warp * half_warp + (within % half_warp) +
               (within >= half_warp ? (rows / 2) : 0);
    }
};

template <class Schedule>
struct SwiGluRowMajorMmaRows {
    static_assert(Schedule::kBlockRows % 16 == 0);
    static constexpr bool kPaired          = true;
    static constexpr bool kContiguous      = false;
    static constexpr int kOutputRowsPerCta = Schedule::kBlockRows / 2;
    static constexpr int kTmaRowsPerPanel  = Schedule::kBlockRows / 2;

    __device__ __forceinline__ int weight_row(int row0, int local_row, int rows) const {
        constexpr int kHalf = Schedule::kBlockRows / 2;
        return row0 + (local_row < kHalf ? local_row : (local_row - kHalf + rows / 2));
    }
};

// 2-argument weight_row policy for Q8 / Q4 / Q5 Sliced-K MMA (16 rows = 8 Gate + 8 Up)
template <int BlockRows = 16>
struct SwiGluSlicedKRows {
    static_assert((BlockRows % 16) == 0 && BlockRows >= 16);
    static constexpr bool kPaired          = true;
    static constexpr int kOutputRowsPerCta = BlockRows / 2;
    std::int32_t half_rows                 = 0;

    [[nodiscard]] __host__ __device__ int output_rows(int) const { return half_rows; }

    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        const int mi  = local_row >> 4;
        const int r16 = local_row & 15;
        const int out = output_row0 + mi * 8 + (r16 & 7);
        if (out >= half_rows) return half_rows * 2;
        return (r16 < 8) ? out : (half_rows + out);
    }
};
using SwiGluSlicedK8Rows = SwiGluSlicedKRows<16>;

// ============================================================================
// 1. Pair Epilogue (GEMV / SIMT / Sliced-K / FP8_ROW TMA Split-K)
// ============================================================================
template <class Product>
struct SwiGluPairEpilogue {
    Product product{};

    template <class Output>
    __device__ __forceinline__ void apply_pair(const Output& output, int row, int token,
                                               float gate, float up) const {
        output.store(row, token, product(row, gate, up));
    }

    __device__ __forceinline__ float apply_pair(int row, int, float gate, float up) const {
        return product(row, gate, up);
    }
};

// 1b. Sliced-K Fragment Epilogue (Q8 / Q4 / Q5 Sliced-K MMA store_fragment)
template <class Product>
struct SwiGluSlicedKFragmentEpilogue {
    Product product{};

    template <class Output>
    __device__ __forceinline__ void store_fragment(const Output& output, int row, int token,
                                                   float4 value, int rows, int tokens) const {
        if (row >= rows / 2) { return; }
        if (token < tokens) { output.store(row, token, product(row, value.x, value.z)); }
        if (token + 1 < tokens) { output.store(row, token + 1, product(row, value.y, value.w)); }
    }
};

// ============================================================================
// 2. Token-Major Warp-Paired MMA Epilogue (NVFP4 A4 TMA/MMA, FP8_ROW A8 TMA/MMA)
// ============================================================================
template <class Product>
struct SwiGluTokenMajorMmaEpilogue {
    Product product{};

    template <class Schedule>
    static constexpr int kSharedBytes =
        Schedule::kBlockTokens * (Schedule::kBlockRows / 2 + 8) * static_cast<int>(sizeof(__nv_bfloat16));

    __device__ __forceinline__ float apply_pair(int row, int, float gate, float up) const {
        return product(row, gate, up);
    }

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(const Output& output, unsigned char* scratch,
                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin, int token_begin,
                int rows, int token_end) const {
        static_assert((S::kMmaRows % 2) == 0);
        constexpr int kHalfRows      = S::kBlockRows / 2;
        constexpr int kStride        = kHalfRows + 8;
        constexpr int kGateFragments = S::kMmaRows / 2;
        constexpr int kThreads       = swiglu_active_threads_v<S>;
        const int tid                = swiglu_consumer_tid<S>();
        const int warp               = tid >> 5;
        const int lane               = tid & 31;
        const int wt                 = warp / S::kWarpsRows;
        const int wr                 = warp - wt * S::kWarpsRows;
        auto* final_tile             = reinterpret_cast<__nv_bfloat16*>(scratch);

        swiglu_sync_consumers<S>();
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
#pragma unroll
            for (int mr = 0; mr < kGateFragments; ++mr) {
                const int row    = wr * (S::kWarpRows / 2) + mr * 8 + 2 * (lane & 3);
                const auto& gate = acc[mt][mr];
                const auto& up   = acc[mt][mr + kGateFragments];
                if (Full || token_begin + token < token_end) {
                    *reinterpret_cast<__nv_bfloat162*>(final_tile + token * kStride + row) =
                        __floats2bfloat162_rn(product(row_begin + row, gate[0], up[0]),
                                              product(row_begin + row + 1, gate[1], up[1]));
                }
                if (Full || token_begin + token + 8 < token_end) {
                    *reinterpret_cast<__nv_bfloat162*>(final_tile + (token + 8) * kStride + row) =
                        __floats2bfloat162_rn(product(row_begin + row, gate[2], up[2]),
                                              product(row_begin + row + 1, gate[3], up[3]));
                }
            }
        }
        swiglu_sync_consumers<S>();
        swiglu_drain_smem_tile<S::kBlockTokens, kHalfRows, kThreads, Full>(
            output, final_tile, kStride, row_begin, token_begin, rows / 2, token_end, tid);
    }
};

// ============================================================================
// 2b. Token-Major Split-Warp MMA Epilogue (FP8_BLOCK A8 TMA: warps 0..WR/2-1 Gate,
//     warps WR/2..WR-1 Up -> zero extra register pressure in mainloop!)
// ============================================================================
template <class Product>
struct SwiGluTokenMajorSplitWarpEpilogue {
    Product product{};

    template <class S>
    static constexpr int kTokenPasses = []() constexpr {
        constexpr int kHalf = S::kBlockRows / 2;
        constexpr int kFull =
            kHalf * S::kBlockTokens * static_cast<int>(sizeof(float)) +
            S::kBlockTokens * (kHalf + 8) * static_cast<int>(sizeof(__nv_bfloat16));
        return (kFull > 48 * 1024 && (S::kBlockTokens % 2) == 0 &&
                (S::kBlockTokens / S::kWarpTokens) >= 2 &&
                ((S::kBlockTokens / S::kWarpTokens) % 2) == 0)
                   ? 2
                   : 1;
    }();

    template <class S>
    static constexpr int kSharedBytes = []() constexpr {
        constexpr int kHalf  = S::kBlockRows / 2;
        constexpr int kChunk = S::kBlockTokens / kTokenPasses<S>;
        return kHalf * kChunk * static_cast<int>(sizeof(float)) +
               kChunk * (kHalf + 8) * static_cast<int>(sizeof(__nv_bfloat16));
    }();

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(const Output& output, unsigned char* scratch,
                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin, int token_begin,
                int rows, int token_end) const {
        static_assert((S::kBlockRows % 16) == 0);
        constexpr int kHalf    = S::kBlockRows / 2;
        constexpr int kStride  = kHalf + 8;
        constexpr int kPasses  = kTokenPasses<S>;
        constexpr int kChunkT  = S::kBlockTokens / kPasses;
        constexpr int kThreads = swiglu_active_threads_v<S>;
        const int tid          = swiglu_consumer_tid<S>();
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int wt           = warp / S::kWarpsRows;
        const int wr           = warp - wt * S::kWarpsRows;
        const int ar           = lane >> 2;
        const int ac           = 2 * (lane & 3);
        auto* up_buf           = reinterpret_cast<float*>(scratch);
        auto* out_tile         = reinterpret_cast<__nv_bfloat16*>(
            scratch + kHalf * kChunkT * static_cast<int>(sizeof(float)));

#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int pass_t0 = pass * kChunkT;
            const int wt_t0   = wt * S::kWarpTokens;
            const bool in_pass = (kPasses == 1) || (wt_t0 >= pass_t0 && wt_t0 < pass_t0 + kChunkT);
            swiglu_sync_consumers<S>();
            if (in_pass) {
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int m_base = wr * S::kWarpRows + mr * 8;
                    if (m_base < kHalf) { continue; }
                    const int lr = (m_base - kHalf) + ac;
#pragma unroll
                    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                        const int lt0 = (wt_t0 - pass_t0) + mt * 16 + ar;
                        const int lt1 = lt0 + 8;
                        const auto& a = acc[mt][mr];
                        *reinterpret_cast<float2*>(up_buf + lt0 * kHalf + lr) =
                            make_float2(a[0], a[1]);
                        *reinterpret_cast<float2*>(up_buf + lt1 * kHalf + lr) =
                            make_float2(a[2], a[3]);
                    }
                }
            }
            swiglu_sync_consumers<S>();
            if (in_pass) {
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int m_base = wr * S::kWarpRows + mr * 8;
                    if (m_base >= kHalf) { continue; }
                    const int lr = m_base + ac;
#pragma unroll
                    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                        const int lt0 = (wt_t0 - pass_t0) + mt * 16 + ar;
                        const int lt1 = lt0 + 8;
                        const auto& g = acc[mt][mr];
                        if (Full || token_begin + pass_t0 + lt0 < token_end) {
                            const float2 u0 =
                                *reinterpret_cast<const float2*>(up_buf + lt0 * kHalf + lr);
                            *reinterpret_cast<__nv_bfloat162*>(out_tile + lt0 * kStride + lr) =
                                __floats2bfloat162_rn(product(row_begin + lr, g[0], u0.x),
                                                      product(row_begin + lr + 1, g[1], u0.y));
                        }
                        if (Full || token_begin + pass_t0 + lt1 < token_end) {
                            const float2 u1 =
                                *reinterpret_cast<const float2*>(up_buf + lt1 * kHalf + lr);
                            *reinterpret_cast<__nv_bfloat162*>(out_tile + lt1 * kStride + lr) =
                                __floats2bfloat162_rn(product(row_begin + lr, g[2], u1.x),
                                                      product(row_begin + lr + 1, g[3], u1.y));
                        }
                    }
                }
            }
            swiglu_sync_consumers<S>();
            swiglu_drain_smem_tile<kChunkT, kHalf, kThreads, Full>(
                output, out_tile, kStride, row_begin, token_begin + pass_t0, rows / 2, token_end,
                tid);
        }
    }
};

// ============================================================================
// 3. Row-Major MMA Epilogue (NVFP4 A16 MMA, FP8_ROW A16 MMA, MXFP8 A8 TMA/MMA,
//    FP8_BLOCK A16 TMA/MMA, Q8 TMA/MMA, Q4/Q5/Q6 MMA/TMA, BF16 MMA/TMA)
//    Supports kWarpsRows == 1 (16-row single-MMA or multi-MMA), == 2, == 3, == 4...
//    and drains to BOTH ContiguousBf16Output and Nvfp4/Mxfp8 PacketOutputs!
// ============================================================================
template <class Product>
struct SwiGluRowMajorMmaEpilogue {
    Product product{};

    template <class S, class Output>
    static constexpr bool kWarpDirectBf16 =
        std::is_same_v<Output, ContiguousBf16Output> && (((S::kBlockRows / 2) % 16) == 0);

    template <class S>
    static constexpr int kUpStride = (S::kBlockRows / 2) + 1;

    __host__ __device__ static constexpr int up_tok_stride(int chunk_t) {
        return ((chunk_t + 15) / 16) * 16 + 8;
    }

    template <class S, class Output>
    static constexpr int kTokenPassesFor = []() constexpr {
        constexpr int kWarpsRows   = S::kBlockRows / S::kWarpRows;
        constexpr int kWarpsTokens = S::kBlockTokens / S::kWarpTokens;
        if constexpr (kWarpsRows <= 1 || kWarpsTokens < 2 || (kWarpsTokens % 2) != 0) {
            return 1;
        } else {
            constexpr int kHalf    = S::kBlockRows / 2;
            constexpr int kStride  = kHalf + 8;
            constexpr int kUpFull  = kWarpDirectBf16<S, Output>
                                         ? (((kHalf * up_tok_stride(S::kBlockTokens) *
                                                  static_cast<int>(sizeof(float)) +
                                              15) /
                                             16) *
                                            16)
                                         : (((kUpStride<S> * S::kBlockTokens *
                                                  static_cast<int>(sizeof(float)) +
                                              15) /
                                             16) *
                                            16);
            constexpr int kOutFull = kWarpDirectBf16<S, Output>
                                         ? 0
                                         : (S::kBlockTokens * kStride * static_cast<int>(sizeof(__nv_bfloat16)));
            constexpr int kFull    = kUpFull + kOutFull;
            constexpr int kCap     = []() constexpr {
                if constexpr (requires { S::kMinBlocksPerSm; }) {
                    return (S::kMinBlocksPerSm >= 2) ? (48 * 1024) : (96 * 1024);
                } else {
                    return 48 * 1024;
                }
            }();
            return (kFull > kCap) ? 2 : 1;
        }
    }();

    template <class S>
    static constexpr int kTokenPasses = kTokenPassesFor<S, Mxfp8PacketOutput>;

    template <class S, class Output>
    static constexpr int kSharedBytesFor = []() constexpr {
        constexpr int kHalf    = S::kBlockRows / 2;
        constexpr int kStride  = kHalf + 8;
        constexpr int kChunkT  = S::kBlockTokens / kTokenPassesFor<S, Output>;
        constexpr int kUpBytes =
            (S::kBlockRows / S::kWarpRows > 1)
                ? (kWarpDirectBf16<S, Output>
                       ? (((kHalf * up_tok_stride(kChunkT) * static_cast<int>(sizeof(float)) + 15) /
                           16) *
                          16)
                       : (((kUpStride<S> * kChunkT * static_cast<int>(sizeof(float)) + 15) / 16) *
                          16))
                : 0;
        constexpr int kOutBytes = kWarpDirectBf16<S, Output>
                                      ? 0
                                      : (kChunkT * kStride * static_cast<int>(sizeof(__nv_bfloat16)));
        return kUpBytes + kOutBytes;
    }();

    template <class S>
    static constexpr int kSharedBytes = kSharedBytesFor<S, Mxfp8PacketOutput>;

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_token_window(const Output& output, unsigned char* scratch,
                        float (&acc)[S::kMmaRows][S::kMmaTokens][4], int row_begin, int token_begin,
                        int rows, int tokens, int owned_token_begin) const {
        constexpr int kBlockRows   = S::kBlockRows;
        constexpr int kBlockTokens = S::kBlockTokens;
        constexpr int kHalf        = kBlockRows / 2;
        constexpr int kStride      = kHalf + 8;
        constexpr int kWarpsRows   = kBlockRows / S::kWarpRows;
        constexpr int kWarpsTokens = kBlockTokens / S::kWarpTokens;
        constexpr int kThreads     = swiglu_active_threads_v<S>;
        const int tid              = swiglu_consumer_tid<S>();
        const int warp             = tid >> 5;
        const int lane             = tid & 31;
        const int wr               = warp / kWarpsTokens;
        const int wt               = warp - wr * kWarpsTokens;
        const int gid              = lane >> 2;
        const int lid              = lane & 3;

        if constexpr (kWarpsRows == 1 && S::kMmaRows == 1) {
            // Single 16-row MMA: rows 0..7 are Gate (a[0]/a[1]), rows 8..15 are Up (a[2]/a[3])!
            static_assert(!is_packet_output_v<Output>, "BR=16 cannot emit 16/32-row packet directly");
            const int r0 = row_begin + gid;
            if (r0 < rows / 2) {
#pragma unroll
                for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                    const int c0 = token_begin + wt * S::kWarpTokens + ni * 8 + 2 * lid;
                    const int c1 = c0 + 1;
                    const auto& a = acc[0][ni];
                    if (c0 >= owned_token_begin && (Full || c0 < tokens)) {
                        output.store(r0, c0, product(r0, a[0], a[2]));
                    }
                    if (c1 >= owned_token_begin && (Full || c1 < tokens)) {
                        output.store(r0, c1, product(r0, a[1], a[3]));
                    }
                }
            }
        } else if constexpr (kWarpsRows == 1) {
            static_assert((S::kMmaRows % 2) == 0);
            constexpr int kGateMt = S::kMmaRows / 2;
            if constexpr (!is_packet_output_v<Output>) {
#pragma unroll
                for (int mi = 0; mi < kGateMt; ++mi) {
                    const int r0 = row_begin + mi * 16 + gid;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int c0   = token_begin + wt * S::kWarpTokens + ni * 8 + 2 * lid;
                        const int c1   = c0 + 1;
                        const float* g = acc[mi][ni];
                        const float* u = acc[mi + kGateMt][ni];
                        if (r0 < rows / 2) {
                            if (c0 >= owned_token_begin && (Full || c0 < tokens))
                                output.store(r0, c0, product(r0, g[0], u[0]));
                            if (c1 >= owned_token_begin && (Full || c1 < tokens))
                                output.store(r0, c1, product(r0, g[1], u[1]));
                        }
                        if (r1 < rows / 2) {
                            if (c0 >= owned_token_begin && (Full || c0 < tokens))
                                output.store(r1, c0, product(r1, g[2], u[2]));
                            if (c1 >= owned_token_begin && (Full || c1 < tokens))
                                output.store(r1, c1, product(r1, g[3], u[3]));
                        }
                    }
                }
            } else {
                auto* result = reinterpret_cast<__nv_bfloat16*>(scratch);
                swiglu_sync_consumers<S>();
#pragma unroll
                for (int mi = 0; mi < kGateMt; ++mi) {
                    const int lr0 = mi * 16 + gid;
                    const int lr1 = lr0 + 8;
#pragma unroll
                    for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                        const int lt0  = wt * S::kWarpTokens + ni * 8 + 2 * lid;
                        const int lt1  = lt0 + 1;
                        const float* g = acc[mi][ni];
                        const float* u = acc[mi + kGateMt][ni];
                        if (Full || token_begin + lt0 < tokens) {
                            result[lt0 * kStride + lr0] =
                                __float2bfloat16_rn(product(row_begin + lr0, g[0], u[0]));
                            result[lt0 * kStride + lr1] =
                                __float2bfloat16_rn(product(row_begin + lr1, g[2], u[2]));
                        }
                        if (Full || token_begin + lt1 < tokens) {
                            result[lt1 * kStride + lr0] =
                                __float2bfloat16_rn(product(row_begin + lr0, g[1], u[1]));
                            result[lt1 * kStride + lr1] =
                                __float2bfloat16_rn(product(row_begin + lr1, g[3], u[3]));
                        }
                    }
                }
                swiglu_sync_consumers<S>();
                swiglu_drain_smem_tile<kBlockTokens, kHalf, kThreads, Full>(
                    output, result, kStride, row_begin, token_begin, rows / 2, tokens, tid,
                    owned_token_begin);
            }
        } else if constexpr (kWarpDirectBf16<S, Output>) {
            // Fast 1-barrier float2-vectorized warp-shuffle direct BF16 epilogue:
            // STS.64/LDS.64 bank-conflict-free up_buf[lr * kUpTokStr + lt], NO out_tile, NO drain!
            constexpr int kPasses   = kTokenPassesFor<S, Output>;
            constexpr int kChunkT   = kBlockTokens / kPasses;
            constexpr int kUpTokStr = up_tok_stride(kChunkT);
            auto* up_buf            = reinterpret_cast<float*>(scratch);
            const auto up_pair_ptr  = [&](int lr, int lt) -> float2* {
                return reinterpret_cast<float2*>(up_buf + lr * kUpTokStr + lt);
            };
#pragma unroll 1
            for (int pass = 0; pass < kPasses; ++pass) {
                const int pass_t0  = pass * kChunkT;
                const int wt_t0    = wt * S::kWarpTokens;
                const bool in_pass = (kPasses == 1) || (wt_t0 >= pass_t0 && wt_t0 < pass_t0 + kChunkT);
                swiglu_sync_consumers<S>();
                if (in_pass) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int m_base = wr * S::kWarpRows + mi * 16;
                        if (m_base < kHalf) { continue; }
                        const int lr0 = m_base - kHalf + gid;
                        const int lr1 = lr0 + 8;
#pragma unroll
                        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                            const int lt0 = (wt_t0 - pass_t0) + ni * 8 + 2 * lid;
                            const auto& a = acc[mi][ni];
                            *up_pair_ptr(lr0, lt0) = make_float2(a[0], a[1]);
                            *up_pair_ptr(lr1, lt0) = make_float2(a[2], a[3]);
                        }
                    }
                }
                swiglu_sync_consumers<S>();
                if (in_pass) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int m_base = wr * S::kWarpRows + mi * 16;
                        if (m_base >= kHalf) { continue; }
                        const int lr0 = m_base + gid;
                        const int lr1 = lr0 + 8;
                        const int gr0 = row_begin + lr0;
                        const int gr1 = row_begin + lr1;
#pragma unroll
                        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                            const int lt0 = (wt_t0 - pass_t0) + ni * 8 + 2 * lid;
                            const int gt0 = token_begin + pass_t0 + lt0;
                            const auto& a = acc[mi][ni];
                            const float2 u0 = *up_pair_ptr(lr0, lt0);
                            const float2 u1 = *up_pair_ptr(lr1, lt0);
                            const float4 v = make_float4(
                                product(gr0, a[0], u0.x),
                                product(gr0, a[1], u0.y),
                                product(gr1, a[2], u1.x),
                                product(gr1, a[3], u1.y));
                            store_mma_fragment_warp_bf16<false, true, !Full>(
                                output, IdentityEpilogue{}, gr0, gt0, v, rows / 2, tokens,
                                owned_token_begin);
                        }
                    }
                }
            }
        } else {
            // General path (PacketOutput CTA quantization, or non-16-aligned kHalf like BR=48)
            constexpr int kPasses  = kTokenPassesFor<S, Output>;
            constexpr int kChunkT  = kBlockTokens / kPasses;
            constexpr int kUpStr   = kUpStride<S>;
            constexpr int kUpBytes = ((kUpStr * kChunkT * static_cast<int>(sizeof(float)) + 15) / 16) * 16;
            auto* up_buf           = reinterpret_cast<float*>(scratch);
            auto* out_tile         = reinterpret_cast<__nv_bfloat16*>(scratch + kUpBytes);
            const auto up_at = [&](int lr, int lt) -> float& {
                return up_buf[lt * kUpStr + lr];
            };
#pragma unroll 1
            for (int pass = 0; pass < kPasses; ++pass) {
                const int pass_t0  = pass * kChunkT;
                const int wt_t0    = wt * S::kWarpTokens;
                const bool in_pass = (kPasses == 1) || (wt_t0 >= pass_t0 && wt_t0 < pass_t0 + kChunkT);
                swiglu_sync_consumers<S>();
                if (in_pass) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int m_base = wr * S::kWarpRows + mi * 16;
                        if (m_base + 16 <= kHalf) { continue; }
                        const int lr0 = m_base + gid;
                        const int lr1 = lr0 + 8;
#pragma unroll
                        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                            const int lt0 = (wt_t0 - pass_t0) + ni * 8 + 2 * lid;
                            const auto& a = acc[mi][ni];
                            if (m_base >= kHalf) {
                                up_at(lr0 - kHalf, lt0)     = a[0];
                                up_at(lr0 - kHalf, lt0 + 1) = a[1];
                            }
                            if (m_base + 8 >= kHalf) {
                                up_at(lr1 - kHalf, lt0)     = a[2];
                                up_at(lr1 - kHalf, lt0 + 1) = a[3];
                            }
                        }
                    }
                }
                swiglu_sync_consumers<S>();
                if (in_pass) {
#pragma unroll
                    for (int mi = 0; mi < S::kMmaRows; ++mi) {
                        const int m_base = wr * S::kWarpRows + mi * 16;
                        if (m_base >= kHalf) { continue; }
                        const int lr0 = m_base + gid;
                        const int lr1 = lr0 + 8;
#pragma unroll
                        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                            const int lt0 = (wt_t0 - pass_t0) + ni * 8 + 2 * lid;
                            const int lt1 = lt0 + 1;
                            const auto& a = acc[mi][ni];
                            if (Full || token_begin + pass_t0 + lt0 < tokens) {
                                out_tile[lt0 * kStride + lr0] = __float2bfloat16_rn(
                                    product(row_begin + lr0, a[0], up_at(lr0, lt0)));
                                if (m_base + 8 < kHalf) {
                                    out_tile[lt0 * kStride + lr1] = __float2bfloat16_rn(
                                        product(row_begin + lr1, a[2], up_at(lr1, lt0)));
                                }
                            }
                            if (Full || token_begin + pass_t0 + lt1 < tokens) {
                                out_tile[lt1 * kStride + lr0] = __float2bfloat16_rn(
                                    product(row_begin + lr0, a[1], up_at(lr0, lt1)));
                                if (m_base + 8 < kHalf) {
                                    out_tile[lt1 * kStride + lr1] = __float2bfloat16_rn(
                                        product(row_begin + lr1, a[3], up_at(lr1, lt1)));
                                }
                            }
                        }
                    }
                }
                swiglu_sync_consumers<S>();
                swiglu_drain_smem_tile<kChunkT, kHalf, kThreads, Full>(
                    output, out_tile, kStride, row_begin, token_begin + pass_t0, rows / 2, tokens,
                    tid, owned_token_begin);
            }
        }
    }

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(const Output& output, unsigned char* scratch,
                float (&acc)[S::kMmaRows][S::kMmaTokens][4], int row_begin, int token_begin,
                int rows, int tokens) const {
        finish_token_window<S, Full>(output, scratch, acc, row_begin, token_begin, rows, tokens, 0);
    }
};

// ============================================================================
// 4. Unified Split-K Reduce Kernel with Fused FP32 SwiGLU (0 BF16 tmp!)
// ============================================================================
template <int FixedSplits, class Product>
__global__ void uniform_split_k_swiglu_reduce_kernel(const float* __restrict__ partials,
                                                     __nv_bfloat16* __restrict__ out,
                                                     Product product, std::int32_t half_rows,
                                                     std::int32_t tokens,
                                                     std::int32_t runtime_splits) {
    const std::int32_t full_rows  = half_rows * 2;
    const std::int64_t full_plane = static_cast<std::int64_t>(full_rows) * tokens;
    const std::int64_t half_elems = static_cast<std::int64_t>(half_rows) * tokens;
    const int splits              = FixedSplits > 0 ? FixedSplits : runtime_splits;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < half_elems; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok            = static_cast<int>(idx / half_rows);
        const int row            = static_cast<int>(idx - static_cast<std::int64_t>(tok) * half_rows);
        const std::int64_t g_off = static_cast<std::int64_t>(tok) * full_rows + row;
        const std::int64_t u_off = g_off + half_rows;
        float g_sum              = partials[g_off];
        float u_sum              = partials[u_off];
        if constexpr (FixedSplits > 0) {
#pragma unroll
            for (int s = 1; s < FixedSplits; ++s) {
                g_sum += partials[static_cast<std::int64_t>(s) * full_plane + g_off];
                u_sum += partials[static_cast<std::int64_t>(s) * full_plane + u_off];
            }
        } else {
            for (int s = 1; s < splits; ++s) {
                g_sum += partials[static_cast<std::int64_t>(s) * full_plane + g_off];
                u_sum += partials[static_cast<std::int64_t>(s) * full_plane + u_off];
            }
        }
        out[idx] = __float2bfloat16_rn(product(row, g_sum, u_sum));
    }
}

template <class Product>
inline void launch_uniform_split_k_swiglu_reduce(const float* partials, __nv_bfloat16* out,
                                                 Product product, std::int32_t half_rows,
                                                 std::int32_t tokens, std::int32_t splits,
                                                 cudaStream_t stream) {
    const std::int64_t half_elems = static_cast<std::int64_t>(half_rows) * tokens;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((half_elems + 255) / 256, 65535));
    if (splits == 2) {
        uniform_split_k_swiglu_reduce_kernel<2>
            <<<blocks, 256, 0, stream>>>(partials, out, product, half_rows, tokens, 2);
    } else if (splits == 4) {
        uniform_split_k_swiglu_reduce_kernel<4>
            <<<blocks, 256, 0, stream>>>(partials, out, product, half_rows, tokens, 4);
    } else if (splits == 8) {
        uniform_split_k_swiglu_reduce_kernel<8>
            <<<blocks, 256, 0, stream>>>(partials, out, product, half_rows, tokens, 8);
    } else {
        uniform_split_k_swiglu_reduce_kernel<0>
            <<<blocks, 256, 0, stream>>>(partials, out, product, half_rows, tokens, splits);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Product>
__global__ void tail_wave_split_k_swiglu_reduce_kernel(const float* __restrict__ tail_partials,
                                                       RuntimeTileSchedule sched, std::int32_t bm,
                                                       std::int32_t bn, std::int32_t half_rows,
                                                       std::int32_t tokens,
                                                       __nv_bfloat16* __restrict__ out,
                                                       Product product) {
    const int tail_idx = static_cast<int>(blockIdx.x);
    if (tail_idx >= sched.tail_tiles) { return; }
    int tile_m = 0, tile_n = 0;
    decode_raster_coords(sched, sched.full_tiles + tail_idx, tile_m, tile_n);
    const int half_bm             = bm / 2;
    const int row0                = tile_m * half_bm;
    const int token0              = tile_n * bn;
    const int first_slot          = tail_wave_first_slot_for_tile(sched, tail_idx);
    const int parts               = tail_wave_parts_for_tile(sched, tail_idx);
    const std::int64_t tile_elems = static_cast<std::int64_t>(bm) * bn;

    for (int elem = static_cast<int>(threadIdx.x); elem < half_bm * bn;
         elem += static_cast<int>(blockDim.x)) {
        const int lt = elem / half_bm;
        const int lr = elem - lt * half_bm;
        const int gr = row0 + lr;
        const int gt = token0 + lt;
        if (gr < half_rows && gt < tokens) {
            const int g_off = lt * bm + lr;
            const int u_off = g_off + half_bm;
            float g_sum     = 0.0F;
            float u_sum     = 0.0F;
            for (int p = 0; p < parts; ++p) {
                const std::int64_t base = static_cast<std::int64_t>(first_slot + p) * tile_elems;
                g_sum += tail_partials[base + g_off];
                u_sum += tail_partials[base + u_off];
            }
            out[static_cast<std::int64_t>(gt) * half_rows + gr] =
                __float2bfloat16_rn(product(gr, g_sum, u_sum));
        }
    }
}

template <class Product>
inline void launch_split_k_swiglu_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                         std::int32_t half_rows, std::int32_t tokens,
                                         std::int32_t bm, std::int32_t bn, __nv_bfloat16* out,
                                         Product product, cudaStream_t stream) {
    if (sched.split_k_mode == common::SplitKMode::Uniform) {
        launch_uniform_split_k_swiglu_reduce(partials, out, product, half_rows, tokens,
                                             sched.uniform_splits, stream);
    } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
        tail_wave_split_k_swiglu_reduce_kernel<<<static_cast<unsigned>(sched.tail_tiles), 256, 0,
                                                 stream>>>(partials, sched, bm, bn, half_rows,
                                                           tokens, out, product);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x
