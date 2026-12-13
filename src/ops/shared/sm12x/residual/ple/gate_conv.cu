#include "shared/sm12x/residual/ple/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "pdl.cuh"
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

template <int Warps>
constexpr int kWarpReduceWidth =
    (Warps <= 1) ? 1 : (Warps <= 2) ? 2 : (Warps <= 4) ? 4 : (Warps <= 8) ? 8 : (Warps <= 16) ? 16 : 32;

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

// Device offsets can change between graph replays. Only disjoint arenas rule
// out a tail write racing a different CTA's history read in the ring kernel.
bool disjoint_arenas(MemorySpan src, MemorySpan dst) noexcept {
    const auto a = reinterpret_cast<std::uintptr_t>(src.data);
    const auto b = reinterpret_cast<std::uintptr_t>(dst.data);
    return a < b ? b - a >= src.bytes : a - b >= dst.bytes;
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

template <int StaticH, int Block, int Width, bool WriteGated, bool WriteScale, bool KeepResidual,
          class Consumer>
__device__ __forceinline__ void gate_column_static(const GateArgs& a, int b, int t, int s,
                                                   std::int64_t base, Consumer consume) {
    constexpr int kItems  = (StaticH + Block * Width - 1) / (Block * Width);
    constexpr bool kExact = (StaticH == Block * Width);
    constexpr int kWarps  = Block / common::kWarpSize;
    constexpr int kRW     = kWarpReduceWidth<kWarps>;
    using Vec             = common::Bf16Vector<Width>;
    __shared__ float sums[3][kWarps];
    __shared__ float scalar;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const auto* kp = a.key + static_cast<std::int64_t>(b) * a.key_batch +
                     static_cast<std::int64_t>(t) * a.key_token + static_cast<std::int64_t>(s) * StaticH;
    const auto* vp = a.value + static_cast<std::int64_t>(b) * a.value_batch +
                     static_cast<std::int64_t>(t) * a.value_token;

    Vec v_raw[kItems];
    Vec q_keep[KeepResidual ? kItems : 1];
    float kk = 0.0F, qq = 0.0F, dot = 0.0F;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int d = (tid + i * Block) * Width;
        if (kExact || d < StaticH) {
            const auto k  = Vec::load(kp + d);
            const auto q  = Vec::load(a.residual + base + d);
            const auto wk = Vec::load(a.norm_key + s * StaticH + d);
            const auto wq = Vec::load(a.norm_query + s * StaticH + d);
            v_raw[i]      = Vec::load(vp + d);
            if constexpr (KeepResidual) { q_keep[i] = q; }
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
        kk  = common::warp_reduce_sum<kRW>(lane < kWarps ? sums[0][lane] : 0.0F);
        qq  = common::warp_reduce_sum<kRW>(lane < kWarps ? sums[1][lane] : 0.0F);
        dot = common::warp_reduce_sum<kRW>(lane < kWarps ? sums[2][lane] : 0.0F);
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

    Vec values[kItems];
    Vec w_nc[kItems];
    float uu = 0.0F;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int d = (tid + i * Block) * Width;
        if (kExact || d < StaticH) {
            w_nc[i] = Vec::load(a.norm_conv + s * StaticH + d);
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                values[i].word[j] = __float2bfloat16_rn(gate * __bfloat162float(v_raw[i].word[j]));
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
        if (kExact || d < StaticH) {
            Vec out;
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                out.word[v] = __float2bfloat16_rn(__bfloat162float(values[i].word[v]) * inv *
                                                  (1.0F + __bfloat162float(w_nc[i].word[v])));
            }
            if constexpr (KeepResidual) {
                consume(i, d, q_keep[i], values[i], out);
            } else {
                consume(i, d, Vec{}, values[i], out);
            }
        }
    }
}

template <int StaticH, int Block, int Width, bool Ragged, bool WriteGated, bool WriteScale,
          bool PdlTrigger>
__global__ __launch_bounds__(Block) void ple_gate_static_kernel(const __grid_constant__ GateArgs a) {
    if constexpr (PdlTrigger) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    constexpr int kChannels = StaticH * kStreams;
    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const std::int64_t col  = job / kStreams;
        const int s             = static_cast<int>(job % kStreams);
        const int b             = Ragged ? 0 : static_cast<int>(col / a.tokens);
        const int t             = Ragged ? static_cast<int>(col) : static_cast<int>(col % a.tokens);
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
        gate_column_static<StaticH, Block, Width, WriteGated, WriteScale, false>(
            a, b, t, s, base,
            [&](int, int d, common::Bf16Vector<Width>, common::Bf16Vector<Width>,
                common::Bf16Vector<Width> n) { n.store(rec_dst + d); });
        __syncthreads();
    }
}

template <int Block, int Width, bool Ragged, bool WriteGated, bool WriteScale, bool PdlTrigger>
__global__ __launch_bounds__(Block) void ple_gate_generic_kernel(const __grid_constant__ GateArgs a) {
    if constexpr (PdlTrigger) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    constexpr int kWarps = Block / common::kWarpSize;
    constexpr int kRW    = kWarpReduceWidth<kWarps>;
    using Vec            = common::Bf16Vector<Width>;
    __shared__ float sums[3][kWarps];
    __shared__ float scalar;

    const int H             = a.features;
    const int D             = H * kStreams;
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;

    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const std::int64_t col  = job / kStreams;
        const int s             = static_cast<int>(job % kStreams);
        const int b             = Ragged ? 0 : static_cast<int>(col / a.tokens);
        const int t             = Ragged ? static_cast<int>(col) : static_cast<int>(col % a.tokens);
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
            kk  = common::warp_reduce_sum<kRW>(lane < kWarps ? sums[0][lane] : 0.0F);
            qq  = common::warp_reduce_sum<kRW>(lane < kWarps ? sums[1][lane] : 0.0F);
            dot = common::warp_reduce_sum<kRW>(lane < kWarps ? sums[2][lane] : 0.0F);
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

template <bool Ragged, bool WriteGated, bool WriteScale, bool PdlTrigger = false>
void dispatch_gate(const GateArgs& a, bool wide, const common::ChipHardwareProfile& hw,
                   cudaStream_t stream) {
    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
    const int blocks =
        static_cast<int>(std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
    if (wide) {
        if (a.features == 2048) {
            ple_gate_static_kernel<2048, 256, 8, Ragged, WriteGated, WriteScale, PdlTrigger>
                <<<blocks, 256, 0, stream>>>(a);
        } else if (a.features == 2560) {
            ple_gate_static_kernel<2560, 320, 8, Ragged, WriteGated, WriteScale, PdlTrigger>
                <<<blocks, 320, 0, stream>>>(a);
        } else {
            ple_gate_generic_kernel<256, 8, Ragged, WriteGated, WriteScale, PdlTrigger>
                <<<blocks, 256, 0, stream>>>(a);
        }
    } else {
        ple_gate_generic_kernel<256, 1, Ragged, WriteGated, WriteScale, PdlTrigger>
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

template <class T>
__device__ __forceinline__ T* state_ptr(T* base, std::int64_t offset, int channel = 0) {
    return offset == static_cast<std::int64_t>(context::kInvalidByteOffset)
               ? nullptr
               : base + offset / 2 + channel;
}

template <class Vec>
__device__ __forceinline__ Vec load_history(const __nv_bfloat16* history, std::int64_t index) {
    return history ? Vec::load(history + index) : Vec{};
}

struct ConvWindow {
    const __nv_bfloat16 *history, *records;
    std::int64_t history_col, record_col;

    template <int Width>
    __device__ __forceinline__ common::Bf16Vector<Width> load(int c, int pos) const {
        using Vec = common::Bf16Vector<Width>;
        return pos < 0 ? load_history<Vec>(history, (pos + kHistory) * history_col + c)
                       : Vec::load(records + pos * record_col + c);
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
        (token < kHistory) ? state_ptr(a.history, a.state_offsets[seq]) : nullptr;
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
        const auto n = src.load<Width>(c, t - kHistory + tap * kPleConvDilation);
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

template <int Block, int Width, bool Ragged, bool Scale, bool PdlWait, bool PdlTrigger>
__global__ __launch_bounds__(Block) void conv_add_kernel(const __grid_constant__ ConvArgs a) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
    if constexpr (PdlTrigger) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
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
        const auto n = src.load<Width>(c, t - kHistory + j);
#pragma unroll
        for (int v = 0; v < Width; ++v) {
            hist[(rot + j) % kHistory][v] = __bfloat162float(n.word[v]);
        }
    }
}

template <int Block, int Width, int Tile, bool Ragged, bool Scale, bool PdlWait, bool PdlTrigger>
__global__ __launch_bounds__(Block) void conv_add_tiled_kernel(const __grid_constant__ ConvArgs a) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
    if constexpr (PdlTrigger) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    const int D                = a.features * kStreams;
    const int c_tiles          = (D + Block * Width - 1) / (Block * Width);
    const std::int64_t t_tiles = (static_cast<std::int64_t>(a.tokens) + Tile - 1) / Tile;
    const std::int64_t work    = t_tiles * a.batch * c_tiles;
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
                const auto n = src.load<Width>(c, t);
                const auto h = common::Bf16Vector<Width>::load(a.residual + col * D + c);
                const auto u = load_gated_vec<Width, Scale>(a, col, c);
#pragma unroll
                for (int v = 0; v < Width; ++v) {
                    float sum      = fmaf(wt[0][v], hist[i % 9][v], 0.0F);
                    sum            = fmaf(wt[1][v], hist[(i + 3) % 9][v], sum);
                    sum            = fmaf(wt[2][v], hist[(i + 6) % 9][v], sum);
                    const float nv = __bfloat162float(n.word[v]);
                    sum            = fmaf(wt[3][v], nv, sum);
                    y.word[v]      = __float2bfloat16_rn(__bfloat162float(h.word[v]) +
                                                    __bfloat162float(u.word[v]) +
                                                    common::silu(sum));
                    hist[i % 9][v] = nv;
                }
            }
            y.store(a.updated + col * D + c);
        }
    }
}

// Specialized zero-reload static-H conv+norm kernel (kItems == 1 exact for H=2048/2560).
// Holds updated yv in registers across RMSNorm (eliminates global reload of a.updated),
// preloads independent tensors before PDL wait, and avoids divisions on Scale path.
template <int StaticH, int Block, int Width, bool Ragged, bool Scale, bool PdlWait, bool PdlTrigger>
__global__ __launch_bounds__(Block) void conv_norm_static_kernel(const __grid_constant__ ConvArgs a) {
    static_assert(StaticH == Block * Width);
    constexpr int kChannels = StaticH * kStreams;
    using Vec               = common::Bf16Vector<Width>;
    const int tid           = static_cast<int>(threadIdx.x);
    const int d             = tid * Width;
    __shared__ float sums[Block / 32];
    __shared__ float inv_s;

    const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;

    bool preloaded = false;
    Vec p_w[kPleConvTaps];
    Vec p_res{}, p_nw{}, p_u{};
    if constexpr (PdlWait) {
        const std::int64_t job0 = blockIdx.x;
        if (job0 < work) {
            const std::int64_t col0 = job0 / kStreams;
            const int s0            = static_cast<int>(job0 % kStreams);
            const int c0            = s0 * StaticH + d;
            const int b0            = Ragged ? 0 : static_cast<int>(col0 / a.tokens);
            const int t0            = Ragged ? static_cast<int>(col0) : static_cast<int>(col0 % a.tokens);
            if (Ragged || t0 < a.valid[b0]) {
                preloaded = true;
#pragma unroll
                for (int tap = 0; tap < kPleConvTaps; ++tap) {
                    p_w[tap] = Vec::load(a.kernel + static_cast<std::int64_t>(tap) * kChannels + c0);
                }
                p_res = Vec::load(a.residual + col0 * kChannels + c0);
                p_nw  = Vec::load(a.norm + c0);
                if constexpr (Scale) {
                    p_u = Vec::load(a.value + static_cast<std::int64_t>(b0) * a.value_batch +
                                    static_cast<std::int64_t>(t0) * a.value_token + d);
                } else {
                    p_u = Vec::load(a.gated + col0 * kChannels + c0);
                }
            }
        }
        pdl::wait_for_dependencies();
    }
    if constexpr (PdlTrigger) {
        if (tid == 0) { pdl::trigger_dependents(); }
    }

    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const bool use_pre     = PdlWait && (job == static_cast<std::int64_t>(blockIdx.x)) && preloaded;
        const std::int64_t col = job / kStreams;
        const int s            = static_cast<int>(job % kStreams);
        const int c            = s * StaticH + d;
        const std::int64_t off = col * kChannels + c;
        int b                  = 0;
        int t                  = 0;
        ConvWindow src{};
        if constexpr (Ragged) {
            const int seq   = find_seq_cu(a.cu_seqlens, a.num_seqs, static_cast<int>(col));
            const int start = a.cu_seqlens[seq];
            t               = static_cast<int>(col) - start;
            src             = make_window<true>(a, t, seq, start);
        } else {
            b = static_cast<int>(col / a.tokens);
            t = static_cast<int>(col % a.tokens);
            if (t >= a.valid[b]) {
                Vec{}.store(a.updated + off);
                Vec{}.store(a.normalized + off);
                continue;
            }
            src = make_window<false>(a, t, b);
        }

        float conv[Width]{};
#pragma unroll
        for (int tap = 0; tap < kPleConvTaps; ++tap) {
            const auto n = src.load<Width>(c, t - kHistory + tap * kPleConvDilation);
            const auto w = use_pre ? p_w[tap]
                                   : Vec::load(a.kernel + static_cast<std::int64_t>(tap) * kChannels + c);
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                conv[v] = fmaf(__bfloat162float(w.word[v]), __bfloat162float(n.word[v]), conv[v]);
            }
        }
        const auto res = use_pre ? p_res : Vec::load(a.residual + off);
        const auto nw  = use_pre ? p_nw : Vec::load(a.norm + c);
        Vec u;
        if constexpr (!Scale) {
            u = use_pre ? p_u : Vec::load(a.gated + off);
        } else {
            const float sc = a.scales[col * kStreams + s];
            u              = use_pre ? p_u
                                     : Vec::load(a.value + static_cast<std::int64_t>(b) * a.value_batch +
                                                 static_cast<std::int64_t>(t) * a.value_token + d);
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                u.word[v] = __float2bfloat16_rn(sc * __bfloat162float(u.word[v]));
            }
        }

        Vec yv;
        float ss = 0.0F;
#pragma unroll
        for (int v = 0; v < Width; ++v) {
            yv.word[v] = __float2bfloat16_rn(__bfloat162float(res.word[v]) +
                                             __bfloat162float(u.word[v]) + common::silu(conv[v]));
            const float y = __bfloat162float(yv.word[v]);
            ss            = fmaf(y, y, ss);
        }
        yv.store(a.updated + off);

        ss = common::block_reduce_sum<Block>(ss, sums);
        if (tid == 0) { inv_s = rsqrtf(ss * (1.0F / StaticH) + a.epsilon); }
        __syncthreads();
        const float inv = inv_s;

        Vec out;
#pragma unroll
        for (int v = 0; v < Width; ++v) {
            out.word[v] = __float2bfloat16_rn(__bfloat162float(yv.word[v]) * inv *
                                              (1.0F + __bfloat162float(nw.word[v])));
        }
        out.store(a.normalized + off);
        __syncthreads();
    }
}

template <int Block, int Width, bool Ragged, bool Scale, bool PdlWait, bool PdlTrigger>
__global__ __launch_bounds__(Block) void conv_norm_kernel(const __grid_constant__ ConvArgs a) {
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
    if constexpr (PdlTrigger) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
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
            const int c   = s * H + d;
            const auto yv = conv_step_vec<Width, Scale>(a, src, col, t, c);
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
            const int c   = s * H + d;
            const auto yv = Vec::load(a.updated + col * D + c);
            const auto nw = Vec::load(a.norm + c);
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

template <bool Ragged, bool Scale, bool PdlWait = false, bool PdlTrigger = false>
void dispatch_conv(const ConvArgs& a, bool wide, bool has_norm,
                   const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const auto launch_k = [&](int blocks, int threads, auto* kernel) {
        if constexpr (PdlWait) {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dim3(blocks), dim3(threads), 0, stream}, kernel, a));
        } else {
            kernel<<<blocks, threads, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto launch_w = [&]<int Width>() {
        if (has_norm) {
            const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * kStreams;
            const int blocks        = static_cast<int>(
                std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
            if constexpr (Width == 8) {
                if (a.features == 2048) {
                    launch_k(blocks, 256,
                             conv_norm_static_kernel<2048, 256, 8, Ragged, Scale, PdlWait, PdlTrigger>);
                    return;
                }
                if (a.features == 2560) {
                    launch_k(blocks, 320,
                             conv_norm_static_kernel<2560, 320, 8, Ragged, Scale, PdlWait, PdlTrigger>);
                    return;
                }
            }
            launch_k(blocks, 256, conv_norm_kernel<256, Width, Ragged, Scale, PdlWait, PdlTrigger>);
        } else if (a.tokens >= 16) {
            constexpr int kTile     = 16;
            const int D             = a.features * kStreams;
            const int c_tiles       = (D + 256 * Width - 1) / (256 * Width);
            const std::int64_t work = ((static_cast<std::int64_t>(a.tokens) + kTile - 1) / kTile) *
                                      a.batch * c_tiles;
            const int blocks = static_cast<int>(
                std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
            launch_k(blocks, 256,
                     conv_add_tiled_kernel<256, Width, kTile, Ragged, Scale, PdlWait, PdlTrigger>);
        } else {
            const int D             = a.features * kStreams;
            const int tiles         = (D + 256 * Width - 1) / (256 * Width);
            const std::int64_t work = static_cast<std::int64_t>(a.tokens) * a.batch * tiles;
            const int blocks        = static_cast<int>(
                std::min<std::int64_t>(work, static_cast<std::int64_t>(hw.sm_count) * 16));
            launch_k(blocks, 256, conv_add_kernel<256, Width, Ragged, Scale, PdlWait, PdlTrigger>);
        }
    };
    if (wide) {
        launch_w.template operator()<8>();
    } else {
        launch_w.template operator()<1>();
    }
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

// Reuse one zero column for every cold sequence, stream and tap. Selecting
// base and stride once keeps the vector loads independent of the sentinel.
constexpr int kLargestStaticH = 5120;
__device__ __align__(16) const std::uint16_t kColdHistory[kLargestStaticH]{};

template <int StaticH, int Width, int Cluster, int Block>
__global__ __launch_bounds__(Block) void gate_conv_cluster_static(
    const __grid_constant__ FusedArgs a) {
    constexpr int kItems    = (StaticH + Block * Width - 1) / (Block * Width);
    constexpr bool kExact   = (StaticH == Block * Width);
    constexpr int kChannels = StaticH * kStreams;
    using Vec               = common::Bf16Vector<Width>;
    __shared__ __align__(16) __nv_bfloat16 recent[Cluster > 1 ? StaticH : 1];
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

    static_assert(StaticH <= kLargestStaticH);
    const auto* source = state_ptr(a.history, a.source[b], s * StaticH);
    const auto* history = source ? source : reinterpret_cast<const __nv_bfloat16*>(kColdHistory);
    const int history_stride = source ? kChannels : 0;
    auto* after = a.after ? state_ptr(a.after, a.destination[b], s * StaticH) : nullptr;
    const bool update = after && (!a.live || a.live[b]);

    // Spread the four tap prefetches across the cluster during gate reduction.
    if constexpr (Cluster >= kPleConvTaps && kExact) {
        if (t < kPleConvTaps && threadIdx.x < StaticH / 64) {
            common::prefetch_l2(a.kernel, kPleConvTaps * kChannels * 2,
                                (t * kChannels + s * StaticH) * 2 + threadIdx.x * 128);
        }
    }

    Vec res_vec[kItems];
    Vec gated[kItems];
    Vec cur_n[Cluster == 1 ? kItems : 1];
    Vec values[kItems]{};
    Vec w_norm[kItems];

    if (t < count) {
        gate_column_static<StaticH, Block, Width, false, false, true>(
            g, b, t, s, base, [&](int i, int d, Vec q, Vec u, Vec n) {
                res_vec[i] = q;
                gated[i]   = u;
                if constexpr (Cluster == 1) {
                    cur_n[i] = n;
                } else {
                    n.store(recent + d);
                }
                if (g.records != nullptr) {
                    n.store(g.records + static_cast<std::int64_t>(b) * g.record_batch +
                            (static_cast<std::int64_t>(g.offsets[b]) + t) * g.record_token +
                            static_cast<std::int64_t>(s) * StaticH + d);
                }
            });
    }
    if constexpr (Cluster > 1) { cluster.sync(); }

    const auto column = [&](int pos) -> const __nv_bfloat16* {
        if (pos < 0) { return history + static_cast<std::int64_t>(pos + kHistory) * history_stride; }
        if constexpr (Cluster > 1) {
            if (pos != t) { return cluster.map_shared_rank(recent, pos); }
        }
        return recent;
    };

    // For Cluster == 1 (T == 1, kItems == 1): keep history[3], history[6] from conv and
    // preload history[1,2,4,5,7,8] concurrently before yy reduction -> 1 HBM roundtrip total.
    Vec h_shift[Cluster == 1 && kItems == 1 ? (kHistory - 1) : 1];
    constexpr int kColsPerCta = (kHistory + Cluster - 1) / Cluster;
    Vec tail[Cluster > 1 ? kColsPerCta : 1][Cluster > 1 ? kItems : 1];

    float yy = 0.0F;
    if (t < count) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
            if (!kExact && d >= StaticH) { continue; }
            float conv[Width]{};
#pragma unroll
            for (int tap = 0; tap < kPleConvTaps; ++tap) {
                Vec n;
                if constexpr (Cluster == 1) {
                    if (tap == 3) {
                        n = cur_n[i];
                    } else {
                        n = Vec::load(history + static_cast<std::int64_t>(tap * kPleConvDilation) * history_stride +
                                      d);
                        if constexpr (kItems == 1) {
                            if (tap == 1) { h_shift[2] = n; }
                            if (tap == 2) { h_shift[5] = n; }
                        }
                    }
                } else {
                    n = Vec::load(column(t - kHistory + kPleConvDilation * tap) + d);
                }
                const auto w =
                    Vec::load(a.kernel + static_cast<std::int64_t>(tap) * kChannels + s * StaticH + d);
#pragma unroll
                for (int j = 0; j < Width; ++j) {
                    conv[j] =
                        fmaf(__bfloat162float(w.word[j]), __bfloat162float(n.word[j]), conv[j]);
                }
            }
            if (a.normalized != nullptr) {
                w_norm[i] = Vec::load(a.weight + s * StaticH + d);
            }
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                values[i].word[j] = __float2bfloat16_rn(__bfloat162float(res_vec[i].word[j]) +
                                                        __bfloat162float(gated[i].word[j]) +
                                                        common::silu(conv[j]));
                const float y = __bfloat162float(values[i].word[j]);
                yy            = fmaf(y, y, yy);
            }
        }
    }

    // Issue history-shift loads BEFORE yy reduction & updated/normalized writes so all HBM/DSMEM
    // fetches fly in parallel behind reduction + output stores.
    if constexpr (Cluster == 1 && kItems == 1) {
        if (update && count == 1) {
            const int d = static_cast<int>(threadIdx.x) * Width;
            if (kExact || d < StaticH) {
                h_shift[0] = Vec::load(history + static_cast<std::int64_t>(1) * history_stride + d);
                h_shift[1] = Vec::load(history + static_cast<std::int64_t>(2) * history_stride + d);
                h_shift[3] = Vec::load(history + static_cast<std::int64_t>(4) * history_stride + d);
                h_shift[4] = Vec::load(history + static_cast<std::int64_t>(5) * history_stride + d);
                h_shift[6] = Vec::load(history + static_cast<std::int64_t>(7) * history_stride + d);
                h_shift[7] = Vec::load(history + static_cast<std::int64_t>(8) * history_stride + d);
            }
        }
    } else if constexpr (Cluster > 1) {
        if (update) {
#pragma unroll
            for (int c = 0; c < kColsPerCta; ++c) {
                const int j = c * Cluster + t;
                if (j >= kHistory) { continue; }
                const auto* from = column(count - kHistory + j);
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
                    if (kExact || d < StaticH) { tail[c][i] = Vec::load(from + d); }
                }
            }
        }
    }

    if (t < count && a.normalized != nullptr) {
        yy = common::block_reduce_sum<Block>(yy, sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(yy * (1.0F / StaticH) + a.epsilon); }
        __syncthreads();
    }

    if (t < g.tokens) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
            if (!kExact && d >= StaticH) { continue; }
            values[i].store(a.updated + base + d);
            if (a.normalized != nullptr) {
                Vec z{};
                if (t < count) {
#pragma unroll
                    for (int j = 0; j < Width; ++j) {
                        z.word[j] = __float2bfloat16_rn(__bfloat162float(values[i].word[j]) *
                                                         inv_s *
                                                         (1.0F + __bfloat162float(w_norm[i].word[j])));
                    }
                }
                z.store(a.normalized + base + d);
            }
        }
    }

    if constexpr (Cluster == 1) {
        if (update) {
            if (count == 1) {
                if constexpr (kItems == 1) {
                    const int d = static_cast<int>(threadIdx.x) * Width;
                    if (kExact || d < StaticH) {
#pragma unroll
                        for (int j = 0; j < kHistory - 1; ++j) {
                            h_shift[j].store(after + static_cast<std::int64_t>(j) * kChannels + d);
                        }
                        cur_n[0].store(after + static_cast<std::int64_t>(kHistory - 1) * kChannels + d);
                    }
                } else {
                    for (int i = 0; i < kItems; ++i) {
                        const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
                        if (d >= StaticH) { continue; }
                        Vec buf[kHistory - 1];
#pragma unroll
                        for (int j = 0; j < kHistory - 1; ++j) {
                            buf[j] = Vec::load(history + static_cast<std::int64_t>(j + 1) * history_stride + d);
                        }
#pragma unroll
                        for (int j = 0; j < kHistory - 1; ++j) {
                            buf[j].store(after + static_cast<std::int64_t>(j) * kChannels + d);
                        }
                        cur_n[i].store(after + static_cast<std::int64_t>(kHistory - 1) * kChannels + d);
                    }
                }
            } else if (after != history) {
                for (int i = 0; i < kItems; ++i) {
                    const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
                    if (!kExact && d >= StaticH) { continue; }
                    Vec buf[kHistory];
#pragma unroll
                    for (int j = 0; j < kHistory; ++j) {
                        buf[j] = Vec::load(history + static_cast<std::int64_t>(j) * history_stride + d);
                    }
#pragma unroll
                    for (int j = 0; j < kHistory; ++j) {
                        buf[j].store(after + static_cast<std::int64_t>(j) * kChannels + d);
                    }
                }
            }
        }
    } else {
        // Every rank has loaded its tail (including shifted old columns)
        // before any rank overwrites an in-place history slot.
        cluster.sync();
        if (update) {
#pragma unroll
            for (int c = 0; c < kColsPerCta; ++c) {
                const int j = c * Cluster + t;
                if (j >= kHistory) { continue; }
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
                    if (kExact || d < StaticH) {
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
            if constexpr (StaticH == 5120) {
                if constexpr (Cluster == 1) {
                    launch_cluster_static<5120, 8, 1, 640>(a, stream);
                } else {
                    launch_cluster_static<5120, 8, Cluster, 320>(a, stream);
                }
            } else if constexpr (StaticH == 2560) {
                launch_cluster_static<2560, 8, Cluster, 320>(a, stream);
            } else {
                if constexpr (Cluster > 1) {
                    if (hw.sm_count <= 64 && a.after != nullptr) {
                        launch_cluster_static<StaticH, 4, Cluster, 512>(a, stream);
                        return;
                    }
                }
                launch_cluster_static<StaticH, 8, Cluster, 256>(a, stream);
            }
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
// 3B. Single-Pass Register-Ring Dilated-Residue Fused Prefill Kernel (T > 8)
//     Exploits kPleConvDilation == 3: the 3 residue classes t % 3 in {0, 1, 2}
//     are 100% independent, so each CTA keeps ONLY 3 register-resident ring
//     entries (12 regs/thread, ZERO dynamic SMEM, ZERO intermediate HBM rec
//     buffer!), with a 3-token halo prelude and exact state_after extraction!
// ============================================================================
template <int StaticH, int Width, int Block>
__global__ __launch_bounds__(Block) void gate_conv_prefill_ring_static(
    const __grid_constant__ FusedArgs a, int step_chunk, int chunks_per_res) {
    static_assert(kPleConvTaps == 4 && kPleConvDilation == 3 && kHistory == 9);
    constexpr int kItems    = (StaticH + Block * Width - 1) / (Block * Width);
    constexpr bool kExact   = (StaticH == Block * Width);
    constexpr int kChannels = StaticH * kStreams;
    constexpr int kWarps    = Block / common::kWarpSize;
    using Vec               = common::Bf16Vector<Width>;

    const auto& g      = a.gate;
    const int tid      = static_cast<int>(threadIdx.x);
    const int s        = static_cast<int>(blockIdx.x) % kStreams;
    const int res_cls  = (static_cast<int>(blockIdx.x) / kStreams) % kPleConvDilation;
    const int chunk_id = static_cast<int>(blockIdx.x) / (kStreams * kPleConvDilation);
    const int b        = static_cast<int>(blockIdx.y);

    const int raw_valid = g.valid[b];
    const int count     = raw_valid < 0 ? 0 : (raw_valid > g.tokens ? g.tokens : raw_valid);
    const int step_lo   = chunk_id * step_chunk;
    const int step_hi   = min(step_lo + step_chunk, (g.tokens - res_cls + 2) / 3);
    if (step_lo >= step_hi && chunk_id > 0) { return; }

    static_assert(StaticH <= kLargestStaticH);
    const auto* source = state_ptr(a.history, a.source[b], s * StaticH);
    const auto* history = source ? source : reinterpret_cast<const __nv_bfloat16*>(kColdHistory);
    const int history_stride = source ? kChannels : 0;
    __nv_bfloat16* after =
        a.after != nullptr
            ? state_ptr(a.after, a.destination[b], s * StaticH)
            : nullptr;
    const bool update_state = (after != nullptr) && (a.live == nullptr || a.live[b] != 0);

    // Preload conv kernel weights (4 taps) and optional post-norm weight into registers once!
    Vec w_conv[kPleConvTaps][kItems];
    Vec w_norm[kItems];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int d = (tid + i * Block) * Width;
        if (kExact || d < StaticH) {
            const int c = s * StaticH + d;
#pragma unroll
            for (int tap = 0; tap < kPleConvTaps; ++tap) {
                w_conv[tap][i] = Vec::load(a.kernel + static_cast<std::int64_t>(tap) * kChannels + c);
            }
            if (a.weight != nullptr) { w_norm[i] = Vec::load(a.weight + c); }
        }
    }

    __shared__ float sums[kWarps];
    __shared__ float inv_s;

    // 3-slot register ring holding rec[t-9], rec[t-6], rec[t-3] for this residue class
    Vec r0[kItems], r1[kItems], r2[kItems];

    // Helper: compute rec[t] (and optionally keep residual & gated value) via gate_column_static
    auto eval_gate_only = [&](int t, Vec (&out_rec)[kItems]) {
        const std::int64_t base =
            (static_cast<std::int64_t>(b) * g.tokens + t) * kChannels + static_cast<std::int64_t>(s) * StaticH;
        gate_column_static<StaticH, Block, Width, false, false, false>(
            g, b, t, s, base,
            [&](int i, int, Vec, Vec, Vec rec_v) { out_rec[i] = rec_v; });
    };

    auto load_history_slot = [&](int neg_t, Vec (&dst)[kItems]) {
        const int slot = kHistory + neg_t; // in [0..8]
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (tid + i * Block) * Width;
            if (kExact || d < StaticH) {
                dst[i] = Vec::load(history + slot * history_stride + d);
            }
        }
    };

    // Determine exact count of valid steps in this residue class:
    const int valid_steps = (count > res_cls) ? ((count - 1 - res_cls) / 3 + 1) : 0;
    const bool is_tail_chunk =
        (valid_steps == 0) ? (chunk_id == 0)
                           : (step_lo < valid_steps && valid_steps <= step_hi);

    // Populate 3-token halo [t_first - 9, t_first - 6, t_first - 3] if any valid step or tail state needed
    const bool need_work = (step_lo < valid_steps) || (is_tail_chunk && update_state);
    if (need_work) {
        const int t_first = res_cls + step_lo * 3;
        const int h_t[3]  = {t_first - 9, t_first - 6, t_first - 3};
        if (h_t[0] < 0) { load_history_slot(h_t[0], r0); }
        else { eval_gate_only(h_t[0], r0); }
        if (h_t[1] < 0) { load_history_slot(h_t[1], r1); }
        else { eval_gate_only(h_t[1], r1); }
        if (h_t[2] < 0) { load_history_slot(h_t[2], r2); }
        else { eval_gate_only(h_t[2], r2); }
    }

    const int rec_off = (g.records != nullptr && g.offsets != nullptr) ? g.offsets[b] : 0;
    const int end_step = min(step_hi, (g.tokens - res_cls + 2) / 3);
    for (int st = step_lo; st < end_step; ++st) {
        const int t = res_cls + st * 3;
        const std::int64_t base =
            (static_cast<std::int64_t>(b) * g.tokens + t) * kChannels + static_cast<std::int64_t>(s) * StaticH;
        if (t >= count) {
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                const int d = (tid + i * Block) * Width;
                if (kExact || d < StaticH) {
                    Vec{}.store(a.updated + base + d);
                    if (a.normalized != nullptr) { Vec{}.store(a.normalized + base + d); }
                }
            }
            continue;
        }

        Vec q_vec[kItems], u_vec[kItems], cur_rec[kItems];
        gate_column_static<StaticH, Block, Width, false, false, true>(
            g, b, t, s, base, [&](int i, int, Vec qv, Vec uv, Vec rv) {
                q_vec[i]   = qv;
                u_vec[i]   = uv;
                cur_rec[i] = rv;
            });

        if (g.records != nullptr) {
            const std::int64_t rec_base =
                static_cast<std::int64_t>(b) * g.record_batch +
                static_cast<std::int64_t>(rec_off + t) * g.record_token +
                static_cast<std::int64_t>(s) * StaticH;
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                const int d = (tid + i * Block) * Width;
                if (kExact || d < StaticH) { cur_rec[i].store(g.records + rec_base + d); }
            }
        }

        Vec y_vec[kItems];
        float yy = 0.0F;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (tid + i * Block) * Width;
            if (kExact || d < StaticH) {
#pragma unroll
                for (int j = 0; j < Width; ++j) {
                    float cv = __bfloat162float(w_conv[0][i].word[j]) * __bfloat162float(r0[i].word[j]);
                    cv = fmaf(__bfloat162float(w_conv[1][i].word[j]), __bfloat162float(r1[i].word[j]), cv);
                    cv = fmaf(__bfloat162float(w_conv[2][i].word[j]), __bfloat162float(r2[i].word[j]), cv);
                    cv = fmaf(__bfloat162float(w_conv[3][i].word[j]), __bfloat162float(cur_rec[i].word[j]), cv);
                    y_vec[i].word[j] = __float2bfloat16_rn(__bfloat162float(q_vec[i].word[j]) +
                                                           __bfloat162float(u_vec[i].word[j]) +
                                                           common::silu(cv));
                    const float yv = __bfloat162float(y_vec[i].word[j]);
                    yy             = fmaf(yv, yv, yy);
                }
                y_vec[i].store(a.updated + base + d);
            }
            // Shift 3-slot register ring!
            r0[i] = r1[i];
            r1[i] = r2[i];
            r2[i] = cur_rec[i];
        }

        if (a.normalized != nullptr) {
            yy = common::block_reduce_sum<Block>(yy, sums);
            if (tid == 0) { inv_s = rsqrtf(yy * (1.0F / StaticH) + a.epsilon); }
            __syncthreads();
            const float inv = inv_s;
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                const int d = (tid + i * Block) * Width;
                if (kExact || d < StaticH) {
                    Vec out;
#pragma unroll
                    for (int j = 0; j < Width; ++j) {
                        out.word[j] = __float2bfloat16_rn(__bfloat162float(y_vec[i].word[j]) * inv *
                                                          (1.0F + __bfloat162float(w_norm[i].word[j])));
                    }
                    out.store(a.normalized + base + d);
                }
            }
            __syncthreads();
        }
    }

    // Exact state_after update from the final 3 register-ring slots of this residue class!
    if (is_tail_chunk && update_state) {
        // The 3 valid slots in [count - 9 .. count - 1] with residue res_cls are at offsets j0, j1, j2:
        const int last_t = (valid_steps > 0) ? (res_cls + (valid_steps - 1) * 3) : (res_cls - 3);
        const int j2     = last_t - (count - kHistory);
        const int j1     = j2 - 3;
        const int j0     = j2 - 6;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int d = (tid + i * Block) * Width;
            if (kExact || d < StaticH) {
                r0[i].store(after + static_cast<std::int64_t>(j0) * kChannels + d);
                r1[i].store(after + static_cast<std::int64_t>(j1) * kChannels + d);
                r2[i].store(after + static_cast<std::int64_t>(j2) * kChannels + d);
            }
        }
    }
    (void)chunks_per_res;
}

template <int StaticH>
void dispatch_prefill_ring_static(const FusedArgs& a, bool wide,
                                  const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    // Choose step_chunk (in steps of 3 tokens) to saturate all SMs while keeping 3-token halo < 10%:
    const int max_steps = (a.gate.tokens + 2) / 3;
    const int base_ctas = kStreams * kPleConvDilation * a.gate.batch; // 12 * B
    const int max_chunks = std::max(1, max_steps / 16);
    int waves            = (StaticH == 5120) ? 2 : ((hw.sm_count >= 128) ? 2 : 4);
    int chunks_per_res   = std::max(1, (waves * hw.sm_count) / base_ctas);
    if (chunks_per_res > max_chunks) { chunks_per_res = max_chunks; }
    int step_chunk       = std::max(1, (max_steps + chunks_per_res - 1) / chunks_per_res);
    chunks_per_res       = std::max(1, (max_steps + step_chunk - 1) / step_chunk);
    const dim3 grid(static_cast<unsigned>(kStreams * kPleConvDilation * chunks_per_res),
                    static_cast<unsigned>(a.gate.batch));
    if (wide) {
        if constexpr (StaticH == 5120) {
            gate_conv_prefill_ring_static<5120, 8, 640><<<grid, 640, 0, stream>>>(a, step_chunk, chunks_per_res);
        } else if constexpr (StaticH == 2560) {
            gate_conv_prefill_ring_static<2560, 8, 320><<<grid, 320, 0, stream>>>(a, step_chunk, chunks_per_res);
        } else {
            gate_conv_prefill_ring_static<2048, 8, 256><<<grid, 256, 0, stream>>>(a, step_chunk, chunks_per_res);
        }
    } else {
        gate_conv_prefill_ring_static<StaticH, 1, 256><<<grid, 256, 0, stream>>>(a, step_chunk, chunks_per_res);
    }
    CUDA_CHECK(cudaGetLastError());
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

template <class Word, bool Ragged, bool PdlWait>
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
    auto* after = state_ptr(a.after, a.destination[b], c);
    if (!after) { return; }
    const auto* before = state_ptr(a.before, a.source[b], c);
    if (accepted == 0 && before == after) { return; }

    const std::int64_t rec_start =
        Ragged ? static_cast<std::int64_t>(a.cu_seqlens[b]) * a.record_col
               : static_cast<std::int64_t>(b) * a.record_batch;
    const auto* records = a.records + rec_start + c;

    // Load all 9 columns before writing to support exact in-place aliasing.
    // Under PDL, reads of before+records overlap with conv's tail (gate already retired
    // before conv triggered dependents), then wait_for_dependencies guarantees conv has
    // finished all reads of before prior to writing after.
    Word vals[kHistory];
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
        const int k = accepted - kHistory + j;
        if (k < 0 && !before) {
            vals[j] = Word{};
            continue;
        }
        const auto* src_ptr = (k < 0) ? (before + static_cast<std::int64_t>(k + kHistory) * a.before_col)
                                      : (records + static_cast<std::int64_t>(k) * a.record_col);
        vals[j]             = *reinterpret_cast<const Word*>(src_ptr);
    }
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
        *reinterpret_cast<Word*>(after + static_cast<std::int64_t>(j) * a.after_col) = vals[j];
    }
}

template <class Word, bool Ragged, bool PdlWait = false>
void dispatch_extract(const ExtractArgs& args, int batch, cudaStream_t stream) {
    constexpr int kW       = static_cast<int>(sizeof(Word) / 2);
    constexpr int kThreads = (sizeof(Word) == 16) ? 128 : (sizeof(Word) == 4 ? 128 : 256);
    const int x_blocks     = (args.channels + kThreads * kW - 1) / (kThreads * kW);
    if constexpr (PdlWait) {
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{dim3(x_blocks, batch), dim3(kThreads), 0, stream},
            extract_kernel<Word, Ragged, true>, args));
        return;
    }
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
        extract_kernel<Word, Ragged, false><<<dim3(x_blocks, count), kThreads, 0, stream>>>(slice);
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_extract_impl(const PleConvStateView& before, const Tensor& record_values,
                         const Tensor* accepted_columns, const RaggedBatchView* ragged,
                         const PleConvStateView& after, const Tensor* live_rows,
                         const common::ValidatedPleExtractOperands& v, bool pdl_wait,
                         cudaStream_t stream) {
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
            dispatch_extract<uint4, true, false>(a, v.batch, stream);
        } else if (align4) {
            dispatch_extract<std::uint32_t, true, false>(a, v.batch, stream);
        } else {
            dispatch_extract<std::uint16_t, true, false>(a, v.batch, stream);
        }
    } else if (pdl_wait && v.batch <= 65535) {
        if (align16) {
            dispatch_extract<uint4, false, true>(a, v.batch, stream);
        } else if (align4) {
            dispatch_extract<std::uint32_t, false, true>(a, v.batch, stream);
        } else {
            dispatch_extract<std::uint16_t, false, true>(a, v.batch, stream);
        }
    } else {
        if (align16) {
            dispatch_extract<uint4, false, false>(a, v.batch, stream);
        } else if (align4) {
            dispatch_extract<std::uint32_t, false, false>(a, v.batch, stream);
        } else {
            dispatch_extract<std::uint16_t, false, false>(a, v.batch, stream);
        }
    }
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
        projected.key.nb[2] / 2,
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
    const bool is_static_h =
        (v.hidden_size == 2048 || v.hidden_size == 2560 || v.hidden_size == 5120);
    const bool use_cluster = is_static_h && v.tokens <= 8 && v.batch <= 65535;
    // Adjacent ring chunks recompute their halo from the original residual.
    // For aliasing calls, materialize all gate scales and records before
    // writing residuals, then extract history after the last convolution read.
    const bool use_prefill_ring =
        is_static_h && v.tokens >= 256 && v.batch <= 65535 &&
        residual.data != updated_residual.data &&
        (!state_after || disjoint_arenas(before.state.arena_base, state_after->state.arena_base));

    if (use_cluster || use_prefill_ring) {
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
        if (use_cluster) {
            if (v.hidden_size == 2048) {
                dispatch_cluster_static<2048>(fa, wide, hw, stream);
            } else if (v.hidden_size == 2560) {
                dispatch_cluster_static<2560>(fa, wide, hw, stream);
            } else {
                dispatch_cluster_static<5120>(fa, wide, hw, stream);
            }
        } else {
            if (v.hidden_size == 2048) {
                dispatch_prefill_ring_static<2048>(fa, wide, hw, stream);
            } else if (v.hidden_size == 2560) {
                dispatch_prefill_ring_static<2560>(fa, wide, hw, stream);
            } else {
                dispatch_prefill_ring_static<5120>(fa, wide, hw, stream);
            }
        }
        return;
    }

    // Separated compact-scale PDL-chained path: arbitrary H % 8 == 0, arbitrary T, arbitrary B.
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
        off_ptr = nullptr;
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
    dispatch_gate<false, false, true, true>(ga, gate_wide, hw, stream);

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
    const bool extract_pdl = (state_after != nullptr) && (v.batch <= 65535);
    if (extract_pdl) {
        dispatch_conv<false, true, true, true>(ca, conv_wide, v.has_norm, hw, stream);
    } else {
        dispatch_conv<false, true, true, false>(ca, conv_wide, v.has_norm, hw, stream);
    }

    if (state_after != nullptr) {
        const common::ValidatedPleExtractOperands ev{v.channels, v.batch, v.tokens, false};
        launch_extract_impl(before, *rec_ptr, &valid_columns, nullptr, *state_after, live_rows, ev,
                            extract_pdl, stream);
    }
}

void launch_ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                              const Tensor* accepted_columns, const RaggedBatchView* ragged,
                              const PleConvStateView& after, const Tensor* live_rows,
                              const common::ValidatedPleExtractOperands& v, cudaStream_t stream) {
    launch_extract_impl(before, record_values, accepted_columns, ragged, after, live_rows, v, false,
                        stream);
}

} // namespace ninfer::ops::sm12x::residual::ple
