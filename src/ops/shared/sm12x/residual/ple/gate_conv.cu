#include "shared/sm12x/residual/ple/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::residual::ple {
namespace {

constexpr int kStreams = kPleStreams;
constexpr int kHistory = kPleConvHistory;

inline const __nv_bfloat16* state_src_base(const PleConvStateView& v) noexcept {
    return reinterpret_cast<const __nv_bfloat16*>(
        reinterpret_cast<const std::uint8_t*>(v.state.arena_base.data) +
        v.history_field.offset_bytes +
        static_cast<std::size_t>(v.layer_idx) * v.history_field.layer_stride_bytes);
}

inline __nv_bfloat16* state_dst_base(const PleConvStateView& v) noexcept {
    return reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<std::uint8_t*>(v.state.arena_base.data) +
        v.history_field.offset_bytes +
        static_cast<std::size_t>(v.layer_idx) * v.history_field.layer_stride_bytes);
}

inline bool tensor_aligned(const Tensor& t, std::size_t align) noexcept {
    if (reinterpret_cast<std::uintptr_t>(t.data) % align != 0U) { return false; }
    for (int d = 1; d < 4; ++d) {
        if (t.ne[d] > 1 && (static_cast<std::size_t>(t.nb[d]) % align != 0U)) { return false; }
    }
    return true;
}

inline bool state_aligned(const PleConvStateView& v, std::size_t align) noexcept {
    const auto base = reinterpret_cast<std::uintptr_t>(state_src_base(v));
    return (base % align) == 0U && (v.state.image_bytes % align) == 0U &&
           (v.history_field.layer_stride_bytes % align) == 0U;
}

__device__ __forceinline__ int find_seq_cu(const std::int32_t* cu, int num_seqs, int col) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= col) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ============================================================================
// 1. PLE Gate
// ============================================================================

struct GateArgs {
    const __nv_bfloat16 *key, *value, *residual, *norm_key, *norm_query, *norm_conv;
    __nv_bfloat16 *gated, *records;
    float* scales;
    const std::int32_t *valid, *offsets;
    std::int64_t key_token, key_batch, value_token, value_batch, record_token, record_batch;
    int features, tokens, batch;
    float epsilon;
};

template <int StaticH, int Block, int Width, bool WriteGated, bool WriteScale, class Consumer>
__device__ __forceinline__ void gate_column_static(const GateArgs& a, int b, int t, int s,
                                                   std::int64_t base, Consumer consume) {
    constexpr int kItems = (StaticH + Block * Width - 1) / (Block * Width);
    constexpr int kWarps = Block / common::kWarpSize;
    using Vec            = common::Bf16Vector<Width>;
    __shared__ float sums[3][kWarps];
    __shared__ float scalar;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const auto* kp = a.key + static_cast<std::int64_t>(b) * a.key_batch +
                     static_cast<std::int64_t>(t) * a.key_token + static_cast<std::int64_t>(s) * StaticH;
    float kk = 0.0F, qq = 0.0F, dot = 0.0F;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int d = (tid + i * Block) * Width;
        if (d < StaticH) {
            const auto k  = Vec::load(kp + d);
            const auto q  = Vec::load(a.residual + base + d);
            const auto wk = Vec::load(a.norm_key + s * StaticH + d);
            const auto wq = Vec::load(a.norm_query + s * StaticH + d);
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                const float x = __bfloat162float(k.word[v]);
                const float y = __bfloat162float(q.word[v]);
                kk            = fmaf(x, x, kk);
                qq            = fmaf(y, y, qq);
                dot           = fmaf(x * (1.0F + __bfloat162float(wk.word[v])),
                                     y * (1.0F + __bfloat162float(wq.word[v])), dot);
            }
        }
    }
    kk  = common::warp_reduce_sum(kk);
    qq  = common::warp_reduce_sum(qq);
    dot = common::warp_reduce_sum(dot);
    if (lane == 0) {
        sums[0][warp] = kk;
        sums[1][warp] = qq;
        sums[2][warp] = dot;
    }
    __syncthreads();
    if (warp == 0) {
        kk  = common::warp_reduce_sum(lane < kWarps ? sums[0][lane] : 0.0F);
        qq  = common::warp_reduce_sum(lane < kWarps ? sums[1][lane] : 0.0F);
        dot = common::warp_reduce_sum(lane < kWarps ? sums[2][lane] : 0.0F);
        if (lane == 0) {
            const float inv_k = rsqrtf(kk * (1.0F / StaticH) + a.epsilon);
            const float inv_q = rsqrtf(qq * (1.0F / StaticH) + a.epsilon);
            const float score = dot * inv_k * inv_q * rsqrtf(static_cast<float>(StaticH));
            const float sign  = static_cast<float>(score > 0.0F) - static_cast<float>(score < 0.0F);
            scalar            = common::sigmoid(sign * sqrtf(fmaxf(fabsf(score), 1e-6F)));
        }
    }
    __syncthreads();
    const float gate = scalar;
    if constexpr (WriteScale) {
        if (tid == 0) { a.scales[base / StaticH] = gate; }
    }

    const auto* vp = a.value + static_cast<std::int64_t>(b) * a.value_batch +
                     static_cast<std::int64_t>(t) * a.value_token;
    Vec values[kItems];
    float uu = 0.0F;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int d = (tid + i * Block) * Width;
        if (d < StaticH) {
            const auto v = Vec::load(vp + d);
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                values[i].word[j] = __float2bfloat16_rn(gate * __bfloat162float(v.word[j]));
                const float u     = __bfloat162float(values[i].word[j]);
                uu                = fmaf(u, u, uu);
            }
            if constexpr (WriteGated) { values[i].store(a.gated + base + d); }
        }
    }
    uu = common::block_reduce_sum<Block>(uu, sums[0]);
    if (tid == 0) { scalar = rsqrtf(uu * (1.0F / StaticH) + a.epsilon); }
    __syncthreads();
    const float inv = scalar;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int d = (tid + i * Block) * Width;
        if (d < StaticH) {
            const auto weight = Vec::load(a.norm_conv + s * StaticH + d);
            Vec out;
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                out.word[v] = __float2bfloat16_rn(__bfloat162float(values[i].word[v]) * inv *
                                                  (1.0F + __bfloat162float(weight.word[v])));
            }
            consume(i, d, values[i], out);
        }
    }
}

template <int StaticH, int Block, int Width, bool Ragged, bool WriteGated, bool WriteScale>
__global__ __launch_bounds__(Block) void ple_gate_static_kernel(const __grid_constant__ GateArgs a) {
    constexpr int kChannels  = StaticH * kStreams;
    const std::int64_t work  = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const std::int64_t col = job / kStreams;
        const int s            = static_cast<int>(job % kStreams);
        const int b            = Ragged ? 0 : static_cast<int>(col / a.tokens);
        const int t            = Ragged ? static_cast<int>(col) : static_cast<int>(col % a.tokens);
        const std::int64_t base = col * kChannels + static_cast<std::int64_t>(s) * StaticH;
        if (!Ragged && t >= a.valid[b]) {
            if constexpr (WriteGated) {
                for (int d = static_cast<int>(threadIdx.x) * Width; d < StaticH; d += Block * Width) {
                    common::Bf16Vector<Width>{}.store(a.gated + base + d);
                }
            }
            if constexpr (WriteScale) {
                if (threadIdx.x == 0) { a.scales[base / StaticH] = 0.0F; }
            }
            continue;
        }
        const std::int64_t rec_col =
            Ragged ? col
                   : static_cast<std::int64_t>(a.offsets ? a.offsets[b] : 0) + t;
        __nv_bfloat16* rec_dst = a.records + static_cast<std::int64_t>(b) * a.record_batch +
                                 rec_col * a.record_token + static_cast<std::int64_t>(s) * StaticH;
        gate_column_static<StaticH, Block, Width, WriteGated, WriteScale>(
            a, b, t, s, base,
            [&](int, int d, common::Bf16Vector<Width>, common::Bf16Vector<Width> n) {
                n.store(rec_dst + d);
            });
        __syncthreads();
    }
}

template <int Block, int Width, bool Ragged, bool WriteGated, bool WriteScale>
__global__ __launch_bounds__(Block) void ple_gate_generic_kernel(const __grid_constant__ GateArgs a) {
    constexpr int kWarps = Block / common::kWarpSize;
    using Vec            = common::Bf16Vector<Width>;
    __shared__ float sums[3][kWarps];
    __shared__ float scalar;

    const int H            = a.features;
    const int D            = H * kStreams;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;

    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const std::int64_t col = job / kStreams;
        const int s            = static_cast<int>(job % kStreams);
        const int b            = Ragged ? 0 : static_cast<int>(col / a.tokens);
        const int t            = Ragged ? static_cast<int>(col) : static_cast<int>(col % a.tokens);
        const std::int64_t base = col * D + static_cast<std::int64_t>(s) * H;
        if (!Ragged && t >= a.valid[b]) {
            if constexpr (WriteGated) {
                for (int d = tid * Width; d < H; d += Block * Width) {
                    Vec{}.store(a.gated + base + d);
                }
            }
            if constexpr (WriteScale) {
                if (tid == 0) { a.scales[base / H] = 0.0F; }
            }
            continue;
        }
        const auto* kp = a.key + static_cast<std::int64_t>(b) * a.key_batch +
                         static_cast<std::int64_t>(t) * a.key_token + static_cast<std::int64_t>(s) * H;
        float kk = 0.0F, qq = 0.0F, dot = 0.0F;
        for (int d = tid * Width; d < H; d += Block * Width) {
            const auto k  = Vec::load(kp + d);
            const auto q  = Vec::load(a.residual + base + d);
            const auto wk = Vec::load(a.norm_key + static_cast<std::int64_t>(s) * H + d);
            const auto wq = Vec::load(a.norm_query + static_cast<std::int64_t>(s) * H + d);
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                const float x = __bfloat162float(k.word[v]);
                const float y = __bfloat162float(q.word[v]);
                kk            = fmaf(x, x, kk);
                qq            = fmaf(y, y, qq);
                dot           = fmaf(x * (1.0F + __bfloat162float(wk.word[v])),
                                     y * (1.0F + __bfloat162float(wq.word[v])), dot);
            }
        }
        kk  = common::warp_reduce_sum(kk);
        qq  = common::warp_reduce_sum(qq);
        dot = common::warp_reduce_sum(dot);
        if (lane == 0) {
            sums[0][warp] = kk;
            sums[1][warp] = qq;
            sums[2][warp] = dot;
        }
        __syncthreads();
        if (warp == 0) {
            kk  = common::warp_reduce_sum(lane < kWarps ? sums[0][lane] : 0.0F);
            qq  = common::warp_reduce_sum(lane < kWarps ? sums[1][lane] : 0.0F);
            dot = common::warp_reduce_sum(lane < kWarps ? sums[2][lane] : 0.0F);
            if (lane == 0) {
                const float inv_k = rsqrtf(kk / static_cast<float>(H) + a.epsilon);
                const float inv_q = rsqrtf(qq / static_cast<float>(H) + a.epsilon);
                const float score = dot * inv_k * inv_q * rsqrtf(static_cast<float>(H));
                const float sign =
                    static_cast<float>(score > 0.0F) - static_cast<float>(score < 0.0F);
                scalar = common::sigmoid(sign * sqrtf(fmaxf(fabsf(score), 1e-6F)));
            }
        }
        __syncthreads();
        const float gate = scalar;
        if constexpr (WriteScale) {
            if (tid == 0) { a.scales[base / H] = gate; }
        }
        const auto* vp = a.value + static_cast<std::int64_t>(b) * a.value_batch +
                         static_cast<std::int64_t>(t) * a.value_token;
        float uu = 0.0F;
        for (int d = tid * Width; d < H; d += Block * Width) {
            const auto v = Vec::load(vp + d);
            Vec u_vec;
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                u_vec.word[j] = __float2bfloat16_rn(gate * __bfloat162float(v.word[j]));
                const float u = __bfloat162float(u_vec.word[j]);
                uu            = fmaf(u, u, uu);
            }
            if constexpr (WriteGated) { u_vec.store(a.gated + base + d); }
        }
        uu = common::block_reduce_sum<Block>(uu, sums[0]);
        if (tid == 0) { scalar = rsqrtf(uu / static_cast<float>(H) + a.epsilon); }
        __syncthreads();
        const float inv = scalar;
        const std::int64_t rec_col =
            Ragged ? col
                   : static_cast<std::int64_t>(a.offsets ? a.offsets[b] : 0) + t;
        __nv_bfloat16* rec_dst = a.records + static_cast<std::int64_t>(b) * a.record_batch +
                                 rec_col * a.record_token + static_cast<std::int64_t>(s) * H;
        for (int d = tid * Width; d < H; d += Block * Width) {
            const auto v = Vec::load(vp + d);
            const auto w = Vec::load(a.norm_conv + static_cast<std::int64_t>(s) * H + d);
            Vec out;
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                const float u = __bfloat162float(__float2bfloat16_rn(gate * __bfloat162float(v.word[j])));
                out.word[j] =
                    __float2bfloat16_rn(u * inv * (1.0F + __bfloat162float(w.word[j])));
            }
            out.store(rec_dst + d);
        }
        __syncthreads();
    }
}

template <bool Ragged, bool WriteGated, bool WriteScale>
void dispatch_gate(const GateArgs& a, bool wide, const common::ChipHardwareProfile& hw,
                   cudaStream_t stream) {
    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
    const int blocks =
        static_cast<int>(std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
    if (wide) {
        if (a.features == 2048) {
            ple_gate_static_kernel<2048, 256, 8, Ragged, WriteGated, WriteScale>
                <<<blocks, 256, 0, stream>>>(a);
        } else if (a.features == 2560) {
            ple_gate_static_kernel<2560, 256, 8, Ragged, WriteGated, WriteScale>
                <<<blocks, 256, 0, stream>>>(a);
        } else {
            ple_gate_generic_kernel<256, 8, Ragged, WriteGated, WriteScale>
                <<<blocks, 256, 0, stream>>>(a);
        }
    } else {
        ple_gate_generic_kernel<256, 1, Ragged, WriteGated, WriteScale>
            <<<blocks, 256, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 2. PLE Dilated Conv1d + SiLU + Residual Add (+ Optional Next HC Norm)
// ============================================================================

struct ConvArgs {
    const __nv_bfloat16 *residual, *gated, *kernel, *history, *records, *norm, *value;
    __nv_bfloat16 *updated, *normalized;
    const float* scales;
    const std::int32_t *valid, *offsets, *cu_seqlens;
    const std::int64_t* state_offsets;
    std::int64_t history_col, record_col, record_batch, value_token, value_batch;
    int features, tokens, batch, num_seqs;
    float epsilon;
};

struct ConvWindow {
    const __nv_bfloat16 *history, *records;
    std::int64_t history_col, record_col;

    __device__ __forceinline__ const __nv_bfloat16* at(int c, int pos) const {
        return (pos < 0) ? (history + static_cast<std::int64_t>(pos + kHistory) * history_col + c)
                         : (records + static_cast<std::int64_t>(pos) * record_col + c);
    }
};

template <bool Ragged>
__device__ __forceinline__ ConvWindow make_window(const ConvArgs& a, int token, int seq,
                                                  int start = 0) {
    const std::int64_t first =
        Ragged ? static_cast<std::int64_t>(start) * a.record_col
               : static_cast<std::int64_t>(seq) * a.record_batch +
                     static_cast<std::int64_t>(a.offsets ? a.offsets[seq] : 0) * a.record_col;
    const __nv_bfloat16* hist =
        (token < kHistory) ? (a.history + a.state_offsets[seq] / 2) : nullptr;
    return {hist, a.records + first, a.history_col, a.record_col};
}

template <int Width, bool Scale>
__device__ __forceinline__ common::Bf16Vector<Width> load_gated_vec(const ConvArgs& a,
                                                                    std::int64_t col, int c) {
    using Vec   = common::Bf16Vector<Width>;
    const int H = a.features;
    const int D = H * kStreams;
    if constexpr (!Scale) {
        return Vec::load(a.gated + col * D + c);
    } else {
        const std::int64_t b = col / a.tokens;
        const std::int64_t t = col % a.tokens;
        const auto* vp       = a.value + b * a.value_batch + t * a.value_token;
        const float sc       = a.scales[col * kStreams + (c / H)];
        auto u               = Vec::load(vp + (c % H));
#pragma unroll
        for (int v = 0; v < Width; ++v) {
            u.word[v] = __float2bfloat16_rn(sc * __bfloat162float(u.word[v]));
        }
        return u;
    }
}

template <int Width, bool Scale>
__device__ __forceinline__ common::Bf16Vector<Width>
conv_step_vec(const ConvArgs& a, const ConvWindow& src, std::int64_t col, int t, int c) {
    using Vec   = common::Bf16Vector<Width>;
    const int D = a.features * kStreams;
    float conv[Width]{};
#pragma unroll
    for (int tap = 0; tap < kPleConvTaps; ++tap) {
        const auto n = Vec::load(src.at(c, t - kHistory + tap * kPleConvDilation));
        const auto w = Vec::load(a.kernel + static_cast<std::int64_t>(tap) * D + c);
#pragma unroll
        for (int v = 0; v < Width; ++v) {
            conv[v] = fmaf(__bfloat162float(w.word[v]), __bfloat162float(n.word[v]), conv[v]);
        }
    }
    const std::int64_t off = col * D + c;
    const auto res         = Vec::load(a.residual + off);
    const auto u           = load_gated_vec<Width, Scale>(a, col, c);
    Vec out;
#pragma unroll
    for (int v = 0; v < Width; ++v) {
        out.word[v] = __float2bfloat16_rn(__bfloat162float(res.word[v]) +
                                          __bfloat162float(u.word[v]) + common::silu(conv[v]));
    }
    return out;
}

template <int Block, int Width, bool Ragged, bool Scale>
__global__ __launch_bounds__(Block) void conv_add_kernel(const __grid_constant__ ConvArgs a) {
    const int D             = a.features * kStreams;
    const int tiles         = (D + Block * Width - 1) / (Block * Width);
    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * tiles;
    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const std::int64_t col = job / tiles;
        const int c            = (static_cast<int>(job % tiles) * Block +
                       static_cast<int>(threadIdx.x)) *
                      Width;
        if (c >= D) { continue; }
        const int seq =
            Ragged ? find_seq_cu(a.cu_seqlens, a.num_seqs, static_cast<int>(col))
                   : static_cast<int>(col / a.tokens);
        const int start = Ragged ? a.cu_seqlens[seq] : 0;
        const int t     = Ragged ? (static_cast<int>(col) - start)
                                 : static_cast<int>(col % a.tokens);
        common::Bf16Vector<Width> out{};
        if (Ragged || t < a.valid[seq]) {
            out = conv_step_vec<Width, Scale>(a, make_window<Ragged>(a, t, seq, start), col, t, c);
        }
        out.store(a.updated + col * D + c);
    }
}

template <int Width>
__device__ __forceinline__ void load_ring_history(float (&hist)[kHistory][Width],
                                                  const ConvWindow& src, int c, int t, int rot) {
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
        const auto n = common::Bf16Vector<Width>::load(src.at(c, t - kHistory + j));
#pragma unroll
        for (int v = 0; v < Width; ++v) {
            hist[(rot + j) % kHistory][v] = __bfloat162float(n.word[v]);
        }
    }
}

template <int Block, int Width, int Tile, bool Ragged, bool Scale>
__global__ __launch_bounds__(Block) void conv_add_tiled_kernel(const __grid_constant__ ConvArgs a) {
    const int D                  = a.features * kStreams;
    const int c_tiles            = (D + Block * Width - 1) / (Block * Width);
    const std::int64_t t_tiles   = (static_cast<std::int64_t>(a.tokens) + Tile - 1) / Tile;
    const std::int64_t work      = t_tiles * a.batch * c_tiles;
    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const int c = (static_cast<int>(job % c_tiles) * Block + static_cast<int>(threadIdx.x)) *
                      Width;
        if (c >= D) { continue; }
        const std::int64_t bt = job / c_tiles;
        const int b           = Ragged ? 0 : static_cast<int>(bt / t_tiles);
        const int first       = static_cast<int>(Ragged ? bt : (bt % t_tiles)) * Tile;
        const int valid       = Ragged ? a.tokens : a.valid[b];

        float hist[kHistory][Width];
        float wt[kPleConvTaps][Width];
        ConvWindow src{};
        if (first < valid) {
            if constexpr (!Ragged) {
                src = make_window<false>(a, first, b);
                load_ring_history(hist, src, c, first, 0);
            }
#pragma unroll
            for (int j = 0; j < kPleConvTaps; ++j) {
                const auto w =
                    common::Bf16Vector<Width>::load(a.kernel + static_cast<std::int64_t>(j) * D + c);
#pragma unroll
                for (int v = 0; v < Width; ++v) { wt[j][v] = __bfloat162float(w.word[v]); }
            }
        }
#pragma unroll
        for (int i = 0; i < Tile; ++i) {
            const int col_local = first + i;
            if (col_local >= a.tokens) { break; }
            const std::int64_t col = static_cast<std::int64_t>(b) * a.tokens + col_local;
            common::Bf16Vector<Width> y{};
            if (Ragged || col_local < valid) {
                int t = col_local;
                if constexpr (Ragged) {
                    const int seq   = find_seq_cu(a.cu_seqlens, a.num_seqs, col_local);
                    const int start = a.cu_seqlens[seq];
                    t               = col_local - start;
                    if (i == 0 || t == 0) {
                        src = make_window<true>(a, t, seq, start);
                        load_ring_history(hist, src, c, t, i);
                    }
                }
                const auto n = common::Bf16Vector<Width>::load(src.at(c, t));
                const auto h = common::Bf16Vector<Width>::load(a.residual + col * D + c);
                const auto u = load_gated_vec<Width, Scale>(a, col, c);
#pragma unroll
                for (int v = 0; v < Width; ++v) {
                    float sum = fmaf(wt[0][v], hist[i % 9][v], 0.0F);
                    sum       = fmaf(wt[1][v], hist[(i + 3) % 9][v], sum);
                    sum       = fmaf(wt[2][v], hist[(i + 6) % 9][v], sum);
                    const float nv = __bfloat162float(n.word[v]);
                    sum       = fmaf(wt[3][v], nv, sum);
                    y.word[v] = __float2bfloat16_rn(__bfloat162float(h.word[v]) +
                                                    __bfloat162float(u.word[v]) +
                                                    common::silu(sum));
                    hist[i % 9][v] = nv;
                }
            }
            y.store(a.updated + col * D + c);
        }
    }
}

template <int Block, int Width, bool Ragged, bool Scale>
__global__ __launch_bounds__(Block) void conv_norm_kernel(const __grid_constant__ ConvArgs a) {
    using Vec            = common::Bf16Vector<Width>;
    const int H          = a.features;
    const int D          = H * kStreams;
    const int tid        = static_cast<int>(threadIdx.x);
    __shared__ float sums[Block / 32];
    __shared__ float inv_s;

    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const std::int64_t col = job / kStreams;
        const int s            = static_cast<int>(job % kStreams);
        int t                  = 0;
        ConvWindow src{};
        if constexpr (Ragged) {
            const int seq   = find_seq_cu(a.cu_seqlens, a.num_seqs, static_cast<int>(col));
            const int start = a.cu_seqlens[seq];
            t               = static_cast<int>(col) - start;
            src             = make_window<true>(a, t, seq, start);
        } else {
            const int b = static_cast<int>(col / a.tokens);
            t           = static_cast<int>(col % a.tokens);
            if (t >= a.valid[b]) {
                for (int d = tid * Width; d < H; d += Block * Width) {
                    const std::int64_t off = col * D + static_cast<std::int64_t>(s) * H + d;
                    Vec{}.store(a.updated + off);
                    Vec{}.store(a.normalized + off);
                }
                continue;
            }
            src = make_window<false>(a, t, b);
        }

        float ss = 0.0F;
        for (int d = tid * Width; d < H; d += Block * Width) {
            const int c    = s * H + d;
            const auto yv  = conv_step_vec<Width, Scale>(a, src, col, t, c);
            yv.store(a.updated + col * D + c);
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                const float y = __bfloat162float(yv.word[v]);
                ss            = fmaf(y, y, ss);
            }
        }
        ss = common::block_reduce_sum<Block>(ss, sums);
        if (tid == 0) { inv_s = rsqrtf(ss / static_cast<float>(H) + a.epsilon); }
        __syncthreads();
        const float inv = inv_s;
        for (int d = tid * Width; d < H; d += Block * Width) {
            const int c    = s * H + d;
            const auto yv  = Vec::load(a.updated + col * D + c);
            const auto nw  = Vec::load(a.norm + c);
            Vec out;
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                out.word[v] = __float2bfloat16_rn(__bfloat162float(yv.word[v]) * inv *
                                                  (1.0F + __bfloat162float(nw.word[v])));
            }
            out.store(a.normalized + col * D + c);
        }
        __syncthreads();
    }
}

template <bool Ragged, bool Scale>
void dispatch_conv(const ConvArgs& a, bool wide, bool has_norm,
                   const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const auto launch_w = [&]<int Width>() {
        if (has_norm) {
            const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
            const int blocks        = static_cast<int>(
                std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
            conv_norm_kernel<256, Width, Ragged, Scale><<<blocks, 256, 0, stream>>>(a);
        } else if (a.tokens >= 16) {
            constexpr int kTile     = 16;
            const int D             = a.features * kStreams;
            const int c_tiles       = (D + 256 * Width - 1) / (256 * Width);
            const std::int64_t work = ((static_cast<std::int64_t>(a.tokens) + kTile - 1) / kTile) *
                                      a.batch * c_tiles;
            const int blocks = static_cast<int>(
                std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
            conv_add_tiled_kernel<256, Width, kTile, Ragged, Scale><<<blocks, 256, 0, stream>>>(a);
        } else {
            const int D             = a.features * kStreams;
            const int tiles         = (D + 256 * Width - 1) / (256 * Width);
            const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * tiles;
            const int blocks        = static_cast<int>(
                std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
            conv_add_kernel<256, Width, Ragged, Scale><<<blocks, 256, 0, stream>>>(a);
        }
    };
    if (wide) {
        launch_w.template operator()<8>();
    } else {
        launch_w.template operator()<1>();
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 3. Fused SM12x Thread Block Cluster Gate + Dilated Conv + Add (+ Norm/State)
// ============================================================================

struct FusedArgs {
    GateArgs gate;
    const __nv_bfloat16 *kernel, *history, *weight;
    __nv_bfloat16 *updated, *normalized, *after;
    const std::int64_t *source, *destination;
    const std::int32_t* live;
    float epsilon;
};

template <int StaticH, int Width, int Cluster, int Block>
__global__ __launch_bounds__(Block) void gate_conv_cluster_static(
    const __grid_constant__ FusedArgs a) {
    constexpr int kItems    = (StaticH + Block * Width - 1) / (Block * Width);
    constexpr int kChannels = StaticH * kStreams;
    using Vec               = common::Bf16Vector<Width>;
    __shared__ __align__(16) __nv_bfloat16 recent[StaticH];
    __shared__ float sums[Block / 32];
    __shared__ float inv_s;

    const auto cluster = cooperative_groups::this_cluster();
    const int t        = (Cluster == 1) ? 0 : static_cast<int>(cluster.block_rank());
    const int s        = static_cast<int>(blockIdx.x) / Cluster;
    const int b        = static_cast<int>(blockIdx.y);
    const auto& g      = a.gate;
    const int count    = g.valid[b];
    const std::int64_t base =
        (static_cast<std::int64_t>(b) * g.tokens + t) * kChannels + static_cast<std::int64_t>(s) * StaticH;

    Vec gated[kItems];
    Vec values[kItems]{};
    if (t < count) {
        gate_column_static<StaticH, Block, Width, false, false>(
            g, b, t, s, base, [&](int i, int d, Vec u, Vec n) {
                gated[i] = u;
                n.store(recent + d);
                if (g.records != nullptr) {
                    n.store(g.records + static_cast<std::int64_t>(b) * g.record_batch +
                            (static_cast<std::int64_t>(g.offsets[b]) + t) * g.record_token +
                            static_cast<std::int64_t>(s) * StaticH + d);
                }
            });
    }
    if constexpr (Cluster > 1) { cluster.sync(); }

    const bool update   = (a.after != nullptr) && (a.live == nullptr || a.live[b] != 0);
    const auto* history = (count > 0 || update)
                              ? (a.history + a.source[b] / 2 + static_cast<std::int64_t>(s) * StaticH)
                              : nullptr;
    const auto column = [&](int pos) -> const __nv_bfloat16* {
        if (pos < 0) { return history + static_cast<std::int64_t>(pos + kHistory) * kChannels; }
        if constexpr (Cluster > 1) {
            if (pos != t) { return cluster.map_shared_rank(recent, pos); }
        }
        return recent;
    };

    float yy = 0.0F;
    if (t < count) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
            if (d >= StaticH) { continue; }
            float conv[Width]{};
#pragma unroll
            for (int tap = 0; tap < kPleConvTaps; ++tap) {
                const auto n = Vec::load(column(t - kHistory + kPleConvDilation * tap) + d);
                const auto w =
                    Vec::load(a.kernel + static_cast<std::int64_t>(tap) * kChannels + s * StaticH + d);
#pragma unroll
                for (int j = 0; j < Width; ++j) {
                    conv[j] =
                        fmaf(__bfloat162float(w.word[j]), __bfloat162float(n.word[j]), conv[j]);
                }
            }
            const auto h = Vec::load(g.residual + base + d);
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                values[i].word[j] = __float2bfloat16_rn(__bfloat162float(h.word[j]) +
                                                        __bfloat162float(gated[i].word[j]) +
                                                        common::silu(conv[j]));
                const float y = __bfloat162float(values[i].word[j]);
                yy            = fmaf(y, y, yy);
            }
        }
        if (a.normalized != nullptr) {
            yy = common::block_reduce_sum<Block>(yy, sums);
            if (threadIdx.x == 0) { inv_s = rsqrtf(yy * (1.0F / StaticH) + a.epsilon); }
            __syncthreads();
        }
    }

    if (t < g.tokens) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
            if (d >= StaticH) { continue; }
            values[i].store(a.updated + base + d);
            if (a.normalized != nullptr) {
                Vec z{};
                if (t < count) {
                    const auto w = Vec::load(a.weight + s * StaticH + d);
#pragma unroll
                    for (int j = 0; j < Width; ++j) {
                        z.word[j] = __float2bfloat16_rn(__bfloat162float(values[i].word[j]) *
                                                         inv_s *
                                                         (1.0F + __bfloat162float(w.word[j])));
                    }
                }
                z.store(a.normalized + base + d);
            }
        }
    }

    auto* after = update ? (a.after + a.destination[b] / 2 + static_cast<std::int64_t>(s) * StaticH)
                         : nullptr;
    if constexpr (Cluster == 1) {
        if (update) {
            for (int j = 0; j < kHistory; ++j) {
                for (int d = static_cast<int>(threadIdx.x) * Width; d < StaticH;
                     d += Block * Width) {
                    Vec::load(column(count - kHistory + j) + d)
                        .store(after + static_cast<std::int64_t>(j) * kChannels + d);
                }
            }
        }
    } else {
        constexpr int kColsPerCta = (kHistory + Cluster - 1) / Cluster;
        Vec tail[kColsPerCta][kItems];
        if (update) {
#pragma unroll
            for (int c = 0; c < kColsPerCta; ++c) {
                const int j = c * Cluster + t;
                if (j >= kHistory) { continue; }
                const auto* from = column(count - kHistory + j);
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
                    if (d < StaticH) { tail[c][i] = Vec::load(from + d); }
                }
            }
        }
        cluster.sync();
        if (update) {
#pragma unroll
            for (int c = 0; c < kColsPerCta; ++c) {
                const int j = c * Cluster + t;
                if (j >= kHistory) { continue; }
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
                    if (d < StaticH) {
                        tail[c][i].store(after + static_cast<std::int64_t>(j) * kChannels + d);
                    }
                }
            }
        }
    }
}

template <int StaticH, int Width, int Cluster, int Block>
void launch_cluster_static(const FusedArgs& a, cudaStream_t stream) {
    const dim3 grid(Cluster * kStreams, a.gate.batch);
    if constexpr (Cluster == 1) {
        gate_conv_cluster_static<StaticH, Width, 1, Block><<<grid, Block, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    } else {
        cudaLaunchAttribute attr{};
        attr.id             = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {static_cast<unsigned int>(Cluster), 1U, 1U};
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = grid;
        cfg.blockDim = dim3(Block);
        cfg.stream   = stream;
        cfg.attrs    = &attr;
        cfg.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, gate_conv_cluster_static<StaticH, Width, Cluster, Block>,
                                      a));
    }
}

template <int StaticH>
void dispatch_cluster_static(const FusedArgs& a, bool wide, const common::ChipHardwareProfile& hw,
                             cudaStream_t stream) {
    const auto run = [&]<int Cluster>() {
        if (wide) {
            // Higher-warp 512-thread layout helps smaller-SM targets saturate with in-place state update.
            if (hw.sm_count <= 64 && StaticH == 2048 && Cluster > 1 && a.after != nullptr) {
                launch_cluster_static<StaticH, 4, Cluster, 512>(a, stream);
                return;
            }
            launch_cluster_static<StaticH, 8, Cluster, 256>(a, stream);
        } else {
            launch_cluster_static<StaticH, 1, Cluster, 256>(a, stream);
        }
    };
    if (a.gate.tokens == 1) {
        run.template operator()<1>();
    } else if (a.gate.tokens == 2) {
        run.template operator()<2>();
    } else if (a.gate.tokens <= 4) {
        run.template operator()<4>();
    } else {
        run.template operator()<8>();
    }
}

// ============================================================================
// 4. Exact BF16 Bit-Preserving Trailing-9 State Extraction
// ============================================================================

struct ExtractArgs {
    const std::uint16_t *before, *records;
    std::uint16_t* after;
    const std::int64_t *source, *destination;
    const std::int32_t *accepted, *live, *cu_seqlens;
    std::int64_t before_col, record_col, record_batch, after_col;
    int channels;
};

template <class Word, bool Ragged>
__global__ void extract_kernel(const __grid_constant__ ExtractArgs a) {
    constexpr int kW = static_cast<int>(sizeof(Word) / 2);
    const int c      = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                   static_cast<int>(threadIdx.x)) *
                  kW;
    if (c >= a.channels) { return; }
    const int b = static_cast<int>(blockIdx.y);
    if (a.live != nullptr && a.live[b] == 0) { return; }

    const int accepted =
        Ragged ? (a.cu_seqlens[b + 1] - a.cu_seqlens[b]) : a.accepted[b];
    const auto* before = a.before + a.source[b] / 2 + c;
    auto* after        = a.after + a.destination[b] / 2 + c;
    if (accepted == 0 && before == after) { return; }

    const std::int64_t rec_start =
        Ragged ? static_cast<std::int64_t>(a.cu_seqlens[b]) * a.record_col
               : static_cast<std::int64_t>(b) * a.record_batch;
    const auto* records = a.records + rec_start + c;

    // Load all 9 columns before writing to support exact in-place aliasing.
    Word vals[kHistory];
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
        const int k         = accepted - kHistory + j;
        const auto* src_ptr = (k < 0) ? (before + static_cast<std::int64_t>(k + kHistory) * a.before_col)
                                      : (records + static_cast<std::int64_t>(k) * a.record_col);
        vals[j]             = *reinterpret_cast<const Word*>(src_ptr);
    }
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
        *reinterpret_cast<Word*>(after + static_cast<std::int64_t>(j) * a.after_col) = vals[j];
    }
}

template <class Word, bool Ragged>
void dispatch_extract(const ExtractArgs& args, int batch, cudaStream_t stream) {
    constexpr int kW       = static_cast<int>(sizeof(Word) / 2);
    constexpr int kThreads = (sizeof(Word) == 16) ? 128 : (sizeof(Word) == 4 ? 128 : 256);
    const int x_blocks     = (args.channels + kThreads * kW - 1) / (kThreads * kW);
    common::for_each_token_slice(batch, 1, [&](int offset, int count) {
        auto slice = args;
        slice.source += offset;
        slice.destination += offset;
        if (slice.accepted != nullptr) { slice.accepted += offset; }
        if (slice.live != nullptr) { slice.live += offset; }
        if constexpr (Ragged) {
            slice.cu_seqlens += offset;
        } else {
            slice.records += static_cast<std::int64_t>(offset) * args.record_batch;
        }
        extract_kernel<Word, Ragged><<<dim3(x_blocks, count), kThreads, 0, stream>>>(slice);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_ple_gate(const PleProjectionView& projected, const Tensor& residual,
                     const PleGateParameters& parameters, const Tensor* valid_columns,
                     const RaggedBatchView* ragged, const Tensor& record_values,
                     const Tensor* record_offsets, Tensor& gated_value,
                     const common::ValidatedPleGateOperands& v,
                     const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const GateArgs a{
        static_cast<const __nv_bfloat16*>(projected.key.data),
        static_cast<const __nv_bfloat16*>(projected.value.data),
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(parameters.norm_key.data),
        static_cast<const __nv_bfloat16*>(parameters.norm_query.data),
        static_cast<const __nv_bfloat16*>(parameters.norm_conv.data),
        static_cast<__nv_bfloat16*>(gated_value.data),
        static_cast<__nv_bfloat16*>(record_values.data),
        nullptr,
        valid_columns ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr,
        record_offsets ? static_cast<const std::int32_t*>(record_offsets->data) : nullptr,
        v.is_ragged ? (projected.key.nb[2] / 2) : (projected.key.nb[2] / 2),
        v.is_ragged ? 0 : (projected.key.nb[3] / 2),
        projected.value.nb[1] / 2,
        v.is_ragged ? 0 : (projected.value.nb[2] / 2),
        record_values.nb[1] / 2,
        v.is_ragged ? 0 : (record_values.nb[2] / 2),
        v.hidden_size,
        v.tokens,
        v.batch,
        parameters.rms_epsilon,
    };
    const bool wide = tensor_aligned(projected.key, 16) && tensor_aligned(projected.value, 16) &&
                      tensor_aligned(record_values, 16);
    if (v.is_ragged) {
        (void)ragged;
        dispatch_gate<true, true, false>(a, wide, hw, stream);
    } else {
        dispatch_gate<false, true, false>(a, wide, hw, stream);
    }
}

void launch_ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                         const Tensor* valid_columns, const RaggedBatchView* ragged,
                         const PleConvStateView& before, const Tensor& current_values,
                         const Tensor* current_offsets, Tensor& updated_residual,
                         const PleConvNormOutput* norm,
                         const common::ValidatedPleConvOperands& v,
                         const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const ConvArgs a{
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(gated_value.data),
        static_cast<const __nv_bfloat16*>(kernel.data),
        state_src_base(before),
        static_cast<const __nv_bfloat16*>(current_values.data),
        norm ? static_cast<const __nv_bfloat16*>(norm->weight.data) : nullptr,
        nullptr,
        static_cast<__nv_bfloat16*>(updated_residual.data),
        norm ? static_cast<__nv_bfloat16*>(norm->normalized.data) : nullptr,
        nullptr,
        valid_columns ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr,
        current_offsets ? static_cast<const std::int32_t*>(current_offsets->data) : nullptr,
        ragged ? static_cast<const std::int32_t*>(ragged->cu_seqlens.data) : nullptr,
        static_cast<const std::int64_t*>(before.state.src_offsets.data),
        static_cast<std::int64_t>(v.channels),
        current_values.nb[1] / 2,
        v.is_ragged ? 0 : (current_values.nb[2] / 2),
        0,
        0,
        v.hidden_size,
        v.tokens,
        v.batch,
        v.num_seqs,
        norm ? norm->epsilon : 0.0F,
    };
    const bool wide = state_aligned(before, 16) && tensor_aligned(kernel, 16) &&
                      tensor_aligned(current_values, 16);
    if (v.is_ragged) {
        dispatch_conv<true, false>(a, wide, v.has_norm, hw, stream);
    } else {
        dispatch_conv<false, false>(a, wide, v.has_norm, hw, stream);
    }
}

void launch_ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                              const PleGateParameters& parameters, const Tensor& kernel,
                              const Tensor& valid_columns, const PleConvStateView& before,
                              const PleConvRecordWindowView* record_dest,
                              const PleConvStateView* state_after, const Tensor* live_rows,
                              Tensor& updated_residual, const PleConvNormOutput* norm,
                              WorkspaceArena& workspace,
                              const common::ValidatedPleConvOperands& v,
                              const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const std::int64_t cols  = static_cast<std::int64_t>(v.tokens) * v.batch;
    const bool use_cluster =
        (v.hidden_size == 2048 || v.hidden_size == 2560) && v.tokens <= 8 && cols <= 32;

    if (use_cluster) {
        const GateArgs g{
            static_cast<const __nv_bfloat16*>(projected.key.data),
            static_cast<const __nv_bfloat16*>(projected.value.data),
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(parameters.norm_key.data),
            static_cast<const __nv_bfloat16*>(parameters.norm_query.data),
            static_cast<const __nv_bfloat16*>(parameters.norm_conv.data),
            nullptr,
            record_dest ? static_cast<__nv_bfloat16*>(record_dest->values.data) : nullptr,
            nullptr,
            static_cast<const std::int32_t*>(valid_columns.data),
            record_dest ? static_cast<const std::int32_t*>(record_dest->offsets.data) : nullptr,
            projected.key.nb[2] / 2,
            projected.key.nb[3] / 2,
            projected.value.nb[1] / 2,
            projected.value.nb[2] / 2,
            record_dest ? (record_dest->values.nb[1] / 2) : 0,
            record_dest ? (record_dest->values.nb[2] / 2) : 0,
            v.hidden_size,
            v.tokens,
            v.batch,
            parameters.rms_epsilon,
        };
        const FusedArgs fa{
            g,
            static_cast<const __nv_bfloat16*>(kernel.data),
            state_src_base(before),
            norm ? static_cast<const __nv_bfloat16*>(norm->weight.data) : nullptr,
            static_cast<__nv_bfloat16*>(updated_residual.data),
            norm ? static_cast<__nv_bfloat16*>(norm->normalized.data) : nullptr,
            state_after ? state_dst_base(*state_after) : nullptr,
            static_cast<const std::int64_t*>(before.state.src_offsets.data),
            state_after ? static_cast<const std::int64_t*>(state_after->state.dst_offsets.data)
                        : nullptr,
            (live_rows && live_rows->data) ? static_cast<const std::int32_t*>(live_rows->data)
                                           : nullptr,
            norm ? norm->epsilon : 0.0F,
        };
        const bool wide = state_aligned(before, 16) &&
                          (!state_after || state_aligned(*state_after, 16)) &&
                          tensor_aligned(projected.key, 16) &&
                          tensor_aligned(projected.value, 16) && tensor_aligned(kernel, 16) &&
                          (!record_dest || tensor_aligned(record_dest->values, 16));
        if (v.hidden_size == 2048) {
            dispatch_cluster_static<2048>(fa, wide, hw, stream);
        } else {
            dispatch_cluster_static<2560>(fa, wide, hw, stream);
        }
        return;
    }

    // Separated compact-scale path: arbitrary H % 8 == 0, arbitrary T, arbitrary B!
    // Stores only FP32 scales [4, T, B] instead of BF16 gated [H, 4, T, B] (4x less HBM traffic).
    auto scope      = workspace.scope();
    Tensor scales   = workspace.alloc_tensor(DType::FP32, {kStreams, v.tokens, v.batch});
    Tensor rec_buf{};
    const Tensor* rec_ptr = nullptr;
    const Tensor* off_ptr = nullptr;
    if (record_dest != nullptr) {
        rec_ptr = &record_dest->values;
        off_ptr = &record_dest->offsets;
    } else {
        rec_buf = workspace.alloc_tensor(DType::BF16, {v.channels, v.tokens, v.batch});
        rec_ptr = &rec_buf;
        off_ptr = nullptr; // null offsets == 0
    }

    const GateArgs ga{
        static_cast<const __nv_bfloat16*>(projected.key.data),
        static_cast<const __nv_bfloat16*>(projected.value.data),
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(parameters.norm_key.data),
        static_cast<const __nv_bfloat16*>(parameters.norm_query.data),
        static_cast<const __nv_bfloat16*>(parameters.norm_conv.data),
        nullptr,
        static_cast<__nv_bfloat16*>(rec_ptr->data),
        static_cast<float*>(scales.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        off_ptr ? static_cast<const std::int32_t*>(off_ptr->data) : nullptr,
        projected.key.nb[2] / 2,
        projected.key.nb[3] / 2,
        projected.value.nb[1] / 2,
        projected.value.nb[2] / 2,
        rec_ptr->nb[1] / 2,
        rec_ptr->nb[2] / 2,
        v.hidden_size,
        v.tokens,
        v.batch,
        parameters.rms_epsilon,
    };
    const bool gate_wide = tensor_aligned(projected.key, 16) &&
                           tensor_aligned(projected.value, 16) && tensor_aligned(*rec_ptr, 16);
    dispatch_gate<false, false, true>(ga, gate_wide, hw, stream);

    const ConvArgs ca{
        static_cast<const __nv_bfloat16*>(residual.data),
        nullptr,
        static_cast<const __nv_bfloat16*>(kernel.data),
        state_src_base(before),
        static_cast<const __nv_bfloat16*>(rec_ptr->data),
        norm ? static_cast<const __nv_bfloat16*>(norm->weight.data) : nullptr,
        static_cast<const __nv_bfloat16*>(projected.value.data),
        static_cast<__nv_bfloat16*>(updated_residual.data),
        norm ? static_cast<__nv_bfloat16*>(norm->normalized.data) : nullptr,
        static_cast<const float*>(scales.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        off_ptr ? static_cast<const std::int32_t*>(off_ptr->data) : nullptr,
        nullptr,
        static_cast<const std::int64_t*>(before.state.src_offsets.data),
        static_cast<std::int64_t>(v.channels),
        rec_ptr->nb[1] / 2,
        rec_ptr->nb[2] / 2,
        projected.value.nb[1] / 2,
        projected.value.nb[2] / 2,
        v.hidden_size,
        v.tokens,
        v.batch,
        v.batch,
        norm ? norm->epsilon : 0.0F,
    };
    const bool conv_wide = state_aligned(before, 16) && tensor_aligned(kernel, 16) &&
                           tensor_aligned(*rec_ptr, 16) && tensor_aligned(projected.value, 16);
    dispatch_conv<false, true>(ca, conv_wide, v.has_norm, hw, stream);

    if (state_after != nullptr) {
        const common::ValidatedPleExtractOperands ev{v.channels, v.batch, v.tokens, false};
        launch_ple_state_extract(before, *rec_ptr, &valid_columns, nullptr, *state_after, live_rows,
                                 ev, stream);
    }
}

void launch_ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                              const Tensor* accepted_columns, const RaggedBatchView* ragged,
                              const PleConvStateView& after, const Tensor* live_rows,
                              const common::ValidatedPleExtractOperands& v, cudaStream_t stream) {
    const ExtractArgs a{
        reinterpret_cast<const std::uint16_t*>(state_src_base(before)),
        static_cast<const std::uint16_t*>(record_values.data),
        reinterpret_cast<std::uint16_t*>(state_dst_base(after)),
        static_cast<const std::int64_t*>(before.state.src_offsets.data),
        static_cast<const std::int64_t*>(after.state.dst_offsets.data),
        accepted_columns ? static_cast<const std::int32_t*>(accepted_columns->data) : nullptr,
        (live_rows && live_rows->data) ? static_cast<const std::int32_t*>(live_rows->data)
                                       : nullptr,
        ragged ? static_cast<const std::int32_t*>(ragged->cu_seqlens.data) : nullptr,
        static_cast<std::int64_t>(v.channels),
        record_values.nb[1] / 2,
        v.is_ragged ? 0 : (record_values.nb[2] / 2),
        static_cast<std::int64_t>(v.channels),
        v.channels,
    };
    const bool align16 = state_aligned(before, 16) && state_aligned(after, 16) &&
                         tensor_aligned(record_values, 16) && ((v.channels % 8) == 0);
    const bool align4 = state_aligned(before, 4) && state_aligned(after, 4) &&
                        tensor_aligned(record_values, 4) && ((v.channels % 2) == 0);
    if (v.is_ragged) {
        if (align16) {
            dispatch_extract<uint4, true>(a, v.batch, stream);
        } else if (align4) {
            dispatch_extract<std::uint32_t, true>(a, v.batch, stream);
        } else {
            dispatch_extract<std::uint16_t, true>(a, v.batch, stream);
        }
    } else {
        if (align16) {
            dispatch_extract<uint4, false>(a, v.batch, stream);
        } else if (align4) {
            dispatch_extract<std::uint32_t, false>(a, v.batch, stream);
        } else {
            dispatch_extract<std::uint16_t, false>(a, v.batch, stream);
        }
    }
}

} // namespace ninfer::ops::sm12x::residual::ple
