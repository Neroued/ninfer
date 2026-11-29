#include "ninfer/ops/moe_ep.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// === Device-driven L2 EP kernels (fused, vectorized, trap-free, Graph-capturable) ===

__device__ __forceinline__ std::size_t align16_dev(std::size_t n) {
    return (n + 15U) & ~std::size_t(15U);
}

// Fast ZeroSource path: single 1-warp launch clears all dispatch/diagnostic fields.
__global__ void init_dispatch_meta_zero_kernel(EpDeviceMeta* meta, std::uint32_t ep_size) {
    const std::uint32_t p = threadIdx.x;
    if (p < ep_size) {
        meta->send_unique[p]         = 0U;
        meta->send_routes[p]         = 0U;
        meta->dispatch_send_bytes[p] = 0U;
        meta->dispatch_recv_bytes[p] = 0U;
        meta->peer_route_cursor[p]   = 0U;
    }
    if (p == 0U) {
        meta->live_recv_tokens = 0U;
        meta->overflow_flag    = 0U;
    }
}

// Fused single-CTA count + header finalize for Decode / small chunks (owned_count <= 256):
// replaces 3 separate launches (init + count + finalize) with 1 cooperative CTA!
__global__ void dispatch_count_and_meta_small_kernel(
    const std::int32_t* route_ids, const std::int32_t* owner_table, std::uint32_t owned_begin,
    std::uint32_t owned_count, std::uint32_t top_k, std::uint32_t ep_rank, std::uint32_t ep_size,
    EpDeviceMeta* meta, std::int32_t* peer_token_index, std::int32_t* unique_to_token,
    std::byte* send_buf, std::byte* recv_buf, std::size_t peer_stride, std::size_t tok_wire,
    std::uint32_t wire_format) {
    const std::uint32_t tid = threadIdx.x;
    if (tid < ep_size) {
        meta->send_unique[tid]         = 0U;
        meta->send_routes[tid]         = 0U;
        meta->dispatch_send_bytes[tid] = 0U;
        meta->dispatch_recv_bytes[tid] = 0U;
        meta->peer_route_cursor[tid]   = 0U;
    }
    if (tid == 0U) {
        meta->live_recv_tokens = 0U;
        meta->overflow_flag    = 0U;
    }
    __syncthreads();

    if (tid < owned_count) {
        const std::uint32_t t = owned_begin + tid;
        for (std::uint32_t p = 0; p < ep_size; ++p) peer_token_index[p * owned_count + tid] = -1;
        const std::int32_t* ids = route_ids + std::size_t(t) * top_k;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            const std::int32_t e = ids[k];
            if (e < 0) continue;
            const std::uint32_t p = static_cast<std::uint32_t>(owner_table[e]);
            atomicAdd(&meta->send_routes[p], 1U);
            std::int32_t& slot = peer_token_index[p * owned_count + tid];
            if (slot < 0) {
                const std::uint32_t u                = atomicAdd(&meta->send_unique[p], 1U);
                slot                                 = static_cast<std::int32_t>(u);
                unique_to_token[p * owned_count + u] = static_cast<std::int32_t>(t);
            }
        }
    }
    __syncthreads();

    if (tid < ep_size) {
        const std::uint32_t su  = meta->send_unique[tid];
        const std::uint32_t sr  = meta->send_routes[tid];
        const std::size_t st_b  = align16_dev(std::size_t(su) * tok_wire);
        const std::size_t sr_b  = align16_dev(std::size_t(sr) * sizeof(EpWireRoute));
        const std::uint64_t tot = su ? static_cast<std::uint64_t>(sizeof(EpWireHeader) + st_b + sr_b)
                                     : 0U;
        meta->dispatch_send_bytes[tid] = tot;
        if (tid == ep_rank) meta->dispatch_recv_bytes[tid] = tot;
        if (su > 0U) {
            auto* dst = ((tid == ep_rank) ? recv_buf : send_buf) + std::size_t(tid) * peer_stride;
            *reinterpret_cast<EpWireHeader*>(dst) = EpWireHeader{su, sr, wire_format, 0U};
        }
    }
}

__global__ void count_dispatch_device_kernel(const std::int32_t* route_ids,
                                             const std::int32_t* owner_table,
                                             std::uint32_t owned_begin, std::uint32_t owned_count,
                                             std::uint32_t top_k, std::uint32_t ep_size,
                                             EpDeviceMeta* meta, std::int32_t* peer_token_index,
                                             std::int32_t* unique_to_token) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= owned_count) return;
    const std::uint32_t t = owned_begin + idx;
    for (std::uint32_t p = 0; p < ep_size; ++p) peer_token_index[p * owned_count + idx] = -1;
    const std::int32_t* ids = route_ids + std::size_t(t) * top_k;
    for (std::uint32_t k = 0; k < top_k; ++k) {
        const std::int32_t e = ids[k];
        if (e < 0) continue;
        const std::uint32_t p = static_cast<std::uint32_t>(owner_table[e]);
        atomicAdd(&meta->send_routes[p], 1U);
        std::int32_t& slot = peer_token_index[p * owned_count + idx];
        if (slot < 0) {
            const std::uint32_t u                = atomicAdd(&meta->send_unique[p], 1U);
            slot                                 = static_cast<std::int32_t>(u);
            unique_to_token[p * owned_count + u] = static_cast<std::int32_t>(t);
        }
    }
}

__global__ void finalize_dispatch_meta_kernel(EpDeviceMeta* meta, std::byte* send_buf,
                                              std::byte* recv_buf, std::size_t peer_stride,
                                              std::size_t tok_wire, std::uint32_t ep_rank,
                                              std::uint32_t ep_size, std::uint32_t wire_format) {
    const std::uint32_t p = threadIdx.x;
    if (p >= ep_size) return;
    const std::uint32_t su  = meta->send_unique[p];
    const std::uint32_t sr  = meta->send_routes[p];
    const std::size_t st_b  = align16_dev(std::size_t(su) * tok_wire);
    const std::size_t sr_b  = align16_dev(std::size_t(sr) * sizeof(EpWireRoute));
    const std::uint64_t tot = su ? static_cast<std::uint64_t>(sizeof(EpWireHeader) + st_b + sr_b)
                                 : 0U;
    meta->dispatch_send_bytes[p] = tot;
    if (p == ep_rank) meta->dispatch_recv_bytes[p] = tot;
    if (su > 0U) {
        auto* dst = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride;
        *reinterpret_cast<EpWireHeader*>(dst) = EpWireHeader{su, sr, wire_format, 0U};
    }
}

// Helper: quantize one BF16 token [hidden] into per-128-group FP8 E4M3FN + FP32 scales.
// Requires blockDim.x == 256 (two 128-thread half-blocks, 4 warps per half-block).
__device__ __forceinline__ void quantize_token_fp8_group128(const __nv_bfloat16* src,
                                                            std::byte* dst_tok,
                                                            std::uint32_t hidden) {
    __shared__ float half_max[2][4];
    const std::uint32_t groups  = (hidden + kEpFp8GroupSize - 1U) / kEpFp8GroupSize;
    const std::uint32_t half_id = threadIdx.x >> 7;        // 0 or 1
    const std::uint32_t lane128 = threadIdx.x & 127U;      // 0..127
    const std::uint32_t warp_in = lane128 >> 5;            // 0..3
    const std::uint32_t lane32  = lane128 & 31U;           // 0..31

    auto* dst_fp8    = reinterpret_cast<__nv_fp8_e4m3*>(dst_tok);
    auto* dst_scales = reinterpret_cast<float*>(dst_tok + align16_dev(hidden));

    const std::uint32_t iters = (groups + 1U) / 2U;
    for (std::uint32_t iter = 0; iter < iters; ++iter) {
        const std::uint32_t g = iter * 2U + half_id;
        const bool active     = (g < groups);
        const std::uint32_t h = g * kEpFp8GroupSize + lane128;
        const float val       = (active && h < hidden) ? __bfloat162float(src[h]) : 0.0f;
        float wmax            = fabsf(val);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffff, wmax, offset));
        if (lane32 == 0U) half_max[half_id][warp_in] = wmax;
        __syncthreads();

        if (active) {
            float gmax = half_max[half_id][0];
            gmax       = fmaxf(gmax, half_max[half_id][1]);
            gmax       = fmaxf(gmax, half_max[half_id][2]);
            gmax       = fmaxf(gmax, half_max[half_id][3]);
            const float scale = fmaxf(gmax / 448.0f, 1e-12f);
            const float inv   = 1.0f / scale;
            if (lane128 == 0U) dst_scales[g] = scale;
            if (h < hidden) dst_fp8[h] = __nv_fp8_e4m3(val * inv);
        }
        __syncthreads();
    }
}

// Fused token + route packer: packs BOTH unique tokens (BF16 uint4 or FP8-E4M3 group-128)
// AND EpWireRoute records in a SINGLE kernel launch!
template <bool Fp8Wire>
__global__ void pack_tokens_and_routes_fused_kernel(
    const __nv_bfloat16* x_bf16, const std::int32_t* route_ids, const float* route_weights,
    const std::int32_t* owner_table, const std::int32_t* peer_token_index,
    const std::int32_t* unique_to_token, EpDeviceMeta* meta, std::byte* send_buf,
    std::byte* recv_buf, std::size_t peer_stride, std::size_t tok_wire, std::uint32_t hidden,
    std::uint32_t owned_begin, std::uint32_t owned_count, std::uint32_t top_k,
    std::uint32_t ep_rank, std::uint32_t ep_size) {
    if (blockIdx.x < owned_count) {
        const std::uint32_t p = blockIdx.y;
        const std::uint32_t u = blockIdx.x;
        if (p >= ep_size || u >= meta->send_unique[p]) return;
        const std::uint32_t t = static_cast<std::uint32_t>(unique_to_token[p * owned_count + u]);
        const __nv_bfloat16* src = x_bf16 + std::size_t(t) * hidden;
        std::byte* base          = ((p == ep_rank) ? recv_buf : send_buf) +
                                   std::size_t(p) * peer_stride + sizeof(EpWireHeader);
        if constexpr (Fp8Wire) {
            quantize_token_fp8_group128(src, base + std::size_t(u) * tok_wire, hidden);
        } else {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(base) + std::size_t(u) * hidden;
            const bool aligned16 =
                ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) &
                 15U) == 0U;
            if (aligned16) {
                const std::uint32_t vec_cnt = hidden / 8U;
                const auto* src_v           = reinterpret_cast<const uint4*>(src);
                auto* dst_v                 = reinterpret_cast<uint4*>(dst);
                for (std::uint32_t i = threadIdx.x; i < vec_cnt; i += blockDim.x) dst_v[i] = src_v[i];
                for (std::uint32_t h = vec_cnt * 8U + threadIdx.x; h < hidden; h += blockDim.x)
                    dst[h] = src[h];
            } else {
                for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
            }
        }
        return;
    }

    // Route packing blocks (run once on blockIdx.y == 0).
    if (blockIdx.y != 0U) return;
    const std::uint32_t gid = (blockIdx.x - owned_count) * blockDim.x + threadIdx.x;
    if (gid >= owned_count * top_k) return;
    const std::uint32_t idx = gid / top_k;
    const std::uint32_t k   = gid % top_k;
    const std::uint32_t t   = owned_begin + idx;
    const std::int32_t e    = route_ids[std::size_t(t) * top_k + k];
    if (e < 0) return;
    const std::uint32_t p   = static_cast<std::uint32_t>(owner_table[e]);
    const std::uint32_t u   = static_cast<std::uint32_t>(peer_token_index[p * owned_count + idx]);
    const float w           = route_weights[std::size_t(t) * top_k + k];
    const std::uint32_t pos = atomicAdd(&meta->peer_route_cursor[p], 1U);
    const std::size_t st_b  = align16_dev(std::size_t(meta->send_unique[p]) * tok_wire);
    std::byte* base         = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride +
                              sizeof(EpWireHeader) + st_b;
    reinterpret_cast<EpWireRoute*>(base)[pos] = EpWireRoute{u, e, w};
}

// Parallel 1-warp prefix scan over received EpWireHeaders (ZERO <<<1,1>>>, ZERO __trap()!).
__global__ void finalize_recv_meta_warp_kernel(const std::byte* recv_buf, std::size_t peer_stride,
                                               EpDeviceMeta* meta, std::uint32_t ep_size,
                                               std::uint32_t hidden, std::uint32_t recv_cap) {
    const std::uint32_t p = threadIdx.x; // 0..31 (ep_size <= kEpMaxPeers == 32)
    std::uint32_t ru      = 0U;
    std::uint32_t rr      = 0U;
    if (p < ep_size && meta->dispatch_recv_bytes[p] > 0U) {
        const auto* hdr =
            reinterpret_cast<const EpWireHeader*>(recv_buf + std::size_t(p) * peer_stride);
        ru = hdr->unique_count;
        rr = hdr->route_count;
    }

    // Parallel warp inclusive prefix scan over ru and rr.
    std::uint32_t inc_u = ru;
    std::uint32_t inc_r = rr;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t prev_u = __shfl_up_sync(0xffffffff, inc_u, offset);
        const std::uint32_t prev_r = __shfl_up_sync(0xffffffff, inc_r, offset);
        if (p >= static_cast<std::uint32_t>(offset)) {
            inc_u += prev_u;
            inc_r += prev_r;
        }
    }
    const std::uint32_t exc_u = inc_u - ru;
    const std::uint32_t exc_r = inc_r - rr;

    if (p < ep_size) {
        const std::uint32_t clamped_exc_u = exc_u < recv_cap ? exc_u : recv_cap;
        const std::uint32_t clamped_ru =
            (exc_u < recv_cap) ? ((ru <= recv_cap - exc_u) ? ru : (recv_cap - exc_u)) : 0U;
        meta->recv_unique[p]          = clamped_ru;
        meta->recv_routes[p]          = rr;
        meta->unique_offsets[p]       = clamped_exc_u;
        meta->route_offsets[p]        = exc_r;
        meta->combine_send_bytes[p]   = std::uint64_t(clamped_ru) * std::uint64_t(hidden) * 2U;
        meta->combine_send_offsets[p] = std::uint64_t(clamped_exc_u) * std::uint64_t(hidden) * 2U;
        meta->combine_recv_bytes[p] =
            std::uint64_t(meta->send_unique[p]) * std::uint64_t(hidden) * 2U;
    }
    if (p == ep_size - 1U) {
        const std::uint32_t live = inc_u <= recv_cap ? inc_u : recv_cap;
        meta->unique_offsets[ep_size] = live;
        meta->route_offsets[ep_size]  = inc_r;
        meta->live_recv_tokens        = live;
        meta->overflow_flag           = (inc_u > recv_cap) ? 1U : 0U;
    }
}

__device__ __forceinline__ std::uint32_t find_offset_peer(const std::uint32_t* offsets,
                                                          std::uint32_t ep_size,
                                                          std::uint32_t global_idx) {
    for (std::uint32_t p = 0; p < ep_size; ++p) {
        if (global_idx < offsets[p + 1]) return p;
    }
    return ep_size - 1U;
}

template <bool Fp8Wire>
__global__ void unpack_routed_tokens_device_kernel(
    const std::byte* recv_buf, std::size_t peer_stride, std::size_t tok_wire,
    const EpDeviceMeta* meta, std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k,
    std::uint32_t recv_cap, std::uint32_t* token_route_cursor, __nv_bfloat16* x_recv_bf16,
    std::int32_t* recv_route_ids, float* recv_route_weights) {
    const std::uint32_t g_u = blockIdx.x;
    if (g_u >= recv_cap) return;
    const std::uint32_t live = meta->live_recv_tokens;
    // Fast early exit for inactive slots: only zero route IDs if caller didn't use active_tokens_dev,
    // wait: writing -1 for inactive slots is tiny (K ints) ONLY when needed, but if g_u >= live
    // we still clear route_ids = -1 so both active_tokens_dev AND fallback sliced paths stay 100% safe.
    for (std::uint32_t k = threadIdx.x; k < top_k; k += blockDim.x) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = -1;
        recv_route_weights[std::size_t(g_u) * top_k + k] = 0.0f;
    }
    if (g_u >= live) return;
    if (threadIdx.x == 0U) token_route_cursor[g_u] = 0U;
    const std::uint32_t p = find_offset_peer(meta->unique_offsets, ep_size, g_u);
    const std::uint32_t u = g_u - meta->unique_offsets[p];
    const std::byte* base = recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader);
    auto* dst             = x_recv_bf16 + std::size_t(g_u) * hidden;

    if constexpr (Fp8Wire) {
        const std::byte* src_tok = base + std::size_t(u) * tok_wire;
        const auto* src_fp8      = reinterpret_cast<const __nv_fp8_e4m3*>(src_tok);
        const auto* src_scales   = reinterpret_cast<const float*>(src_tok + align16_dev(hidden));
        for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
            const std::uint32_t g = h / kEpFp8GroupSize;
            dst[h] = __float2bfloat16_rn(static_cast<float>(src_fp8[h]) * src_scales[g]);
        }
    } else {
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(base) + std::size_t(u) * hidden;
        const bool aligned16 =
            ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) &
             15U) == 0U;
        if (aligned16) {
            const std::uint32_t vecs = hidden / 8U;
            const auto* src_v        = reinterpret_cast<const uint4*>(src);
            auto* dst_v              = reinterpret_cast<uint4*>(dst);
            for (std::uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) dst_v[i] = src_v[i];
            for (std::uint32_t h = vecs * 8U + threadIdx.x; h < hidden; h += blockDim.x)
                dst[h] = src[h];
        } else {
            for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
        }
    }
}

__global__ void scatter_recv_routes_device_kernel(
    const std::byte* recv_buf, std::size_t peer_stride, const EpDeviceMeta* meta,
    std::size_t tok_wire, std::uint32_t ep_size, std::uint32_t top_k,
    std::uint32_t* token_route_cursor, std::int32_t* recv_route_ids, float* recv_route_weights) {
    const std::uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= meta->route_offsets[ep_size]) return;
    const std::uint32_t p  = find_offset_peer(meta->route_offsets, ep_size, g);
    const std::uint32_t r  = g - meta->route_offsets[p];
    const auto* hdr =
        reinterpret_cast<const EpWireHeader*>(recv_buf + std::size_t(p) * peer_stride);
    const std::size_t rt_b = align16_dev(std::size_t(hdr->unique_count) * tok_wire);
    const auto* routes     = reinterpret_cast<const EpWireRoute*>(
        recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader) + rt_b);
    const auto rec          = routes[r];
    const std::uint32_t g_u = meta->unique_offsets[p] + rec.unique_u;
    if (g_u >= meta->live_recv_tokens) return;
    const std::uint32_t k = atomicAdd(&token_route_cursor[g_u], 1U);
    if (k < top_k) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = rec.expert;
        recv_route_weights[std::size_t(g_u) * top_k + k] = rec.weight;
    }
}

// Vectorized 8xBF16 (uint4) combine kernel with scalar tail fallback.
__global__ void combine_outputs_bf16_device_kernel(
    const __nv_bfloat16* shared_out, const __nv_bfloat16* local_partial_bf16,
    const EpDeviceMeta* meta, const std::byte* recv_buf, std::size_t peer_stride,
    const std::int32_t* peer_token_index, __nv_bfloat16* output, std::uint32_t hidden,
    std::uint32_t local_tokens, std::uint32_t owned_begin, std::uint32_t owned_count,
    std::uint32_t ep_rank, std::uint32_t ep_size, bool add_residual,
    const std::int32_t* valid_columns, std::uint32_t tokens_per_row) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) return;
    const std::size_t base = std::size_t(t) * hidden;
    if (valid_columns && tokens_per_row > 0U) {
        const std::uint32_t row = t / tokens_per_row;
        const std::uint32_t col = t % tokens_per_row;
        if (static_cast<std::int32_t>(col) >= valid_columns[row]) {
            if (!add_residual) {
                const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
                for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x)
                    output[base + h] = zero;
            }
            return;
        }
    }
    const bool is_owned          = (t >= owned_begin && t < owned_begin + owned_count);
    const std::uint32_t idx      = is_owned ? (t - owned_begin) : 0U;
    const std::uint32_t loc_base = meta->unique_offsets[ep_rank];

    // Fast vectorized path (8 BF16 elements per thread via uint4 loads/stores).
    const bool vec_ok = (hidden % 8U == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(output + base) & 15U) == 0U) &&
                        (!shared_out ||
                         ((reinterpret_cast<std::uintptr_t>(shared_out + base) & 15U) == 0U));
    if (vec_ok) {
        const std::uint32_t vecs = hidden / 8U;
        for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (shared_out) {
                const uint4 sv = reinterpret_cast<const uint4*>(shared_out + base)[v];
                const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = __bfloat162float(sb[j]);
            }
            if (is_owned) {
                for (std::uint32_t p = 0; p < ep_size; ++p) {
                    const std::int32_t u = peer_token_index[p * owned_count + idx];
                    if (u < 0) continue;
                    const __nv_bfloat16* src_row =
                        (p == ep_rank) ? (local_partial_bf16 + std::size_t(loc_base + u) * hidden)
                                       : (reinterpret_cast<const __nv_bfloat16*>(
                                              recv_buf + std::size_t(p) * peer_stride) +
                                          std::size_t(u) * hidden);
                    const uint4 pv = reinterpret_cast<const uint4*>(src_row)[v];
                    const auto* pb = reinterpret_cast<const __nv_bfloat16*>(&pv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] += __bfloat162float(pb[j]);
                }
            }
            if (add_residual) {
                const uint4 rv = reinterpret_cast<const uint4*>(output + base)[v];
                const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] += __bfloat162float(rb[j]);
            }
            uint4 out_v;
            auto* ob = reinterpret_cast<__nv_bfloat16*>(&out_v);
#pragma unroll
            for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16_rn(acc[j]);
            reinterpret_cast<uint4*>(output + base)[v] = out_v;
        }
        return;
    }

    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = shared_out ? __bfloat162float(shared_out[base + h]) : 0.0f;
        if (is_owned) {
            for (std::uint32_t p = 0; p < ep_size; ++p) {
                const std::int32_t u = peer_token_index[p * owned_count + idx];
                if (u < 0) continue;
                if (p == ep_rank) {
                    acc += __bfloat162float(
                        local_partial_bf16[std::size_t(loc_base + u) * hidden + h]);
                } else {
                    const auto* peer_buf = reinterpret_cast<const __nv_bfloat16*>(
                        recv_buf + std::size_t(p) * peer_stride);
                    acc += __bfloat162float(peer_buf[std::size_t(u) * hidden + h]);
                }
            }
        }
        if (add_residual) acc += __bfloat162float(output[base + h]);
        output[base + h] = __float2bfloat16_rn(acc);
    }
}

__global__ void add_shared_and_epilogue_bf16_kernel(
    const __nv_bfloat16* routed, const __nv_bfloat16* shared_out, __nv_bfloat16* output,
    std::uint32_t hidden, std::uint32_t local_tokens, bool add_residual,
    const std::int32_t* valid_columns, std::uint32_t tokens_per_row) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) return;
    const std::size_t base = std::size_t(t) * hidden;
    if (valid_columns && tokens_per_row > 0U) {
        const std::uint32_t row = t / tokens_per_row;
        const std::uint32_t col = t % tokens_per_row;
        if (static_cast<std::int32_t>(col) >= valid_columns[row]) {
            if (!add_residual) {
                const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
                for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x)
                    output[base + h] = zero;
            }
            return;
        }
    }
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = __bfloat162float(routed[base + h]);
        if (shared_out) acc += __bfloat162float(shared_out[base + h]);
        if (add_residual) acc += __bfloat162float(output[base + h]);
        output[base + h] = __float2bfloat16_rn(acc);
    }
}

} // namespace

void ep_prepare_dispatch_device(const void* x_bf16, const std::int32_t* route_ids,
                                const float* route_weights, const std::int32_t* owner_table,
                                std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                                void* send_buf, void* recv_buf, std::size_t peer_stride,
                                EpDeviceMeta* meta, std::uint32_t hidden,
                                std::uint32_t owned_begin, std::uint32_t owned_count,
                                std::uint32_t top_k, std::uint32_t ep_rank, std::uint32_t ep_size,
                                CudaExecutionView execution, EpWireFormat wire_format) {
    if (!ep_size || ep_size > kEpMaxPeers)
        throw std::invalid_argument("ep_prepare_dispatch_device: ep_size out of range");
    const auto stream       = execution.stream();
    const std::size_t tok_w = ep_wire_token_bytes(hidden, wire_format);
    auto* send_b            = static_cast<std::byte*>(send_buf);
    auto* recv_b            = static_cast<std::byte*>(recv_buf);
    const auto fmt_u32      = static_cast<std::uint32_t>(wire_format);

    if (owned_count == 0U) {
        init_dispatch_meta_zero_kernel<<<1, 32, 0, stream>>>(meta, ep_size);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (owned_count <= 256U) {
        dispatch_count_and_meta_small_kernel<<<1, 256, 0, stream>>>(
            route_ids, owner_table, owned_begin, owned_count, top_k, ep_rank, ep_size, meta,
            peer_token_index, unique_to_token, send_b, recv_b, peer_stride, tok_w, fmt_u32);
        CUDA_CHECK(cudaGetLastError());
    } else {
        init_dispatch_meta_zero_kernel<<<1, 32, 0, stream>>>(meta, ep_size);
        CUDA_CHECK(cudaGetLastError());
        count_dispatch_device_kernel<<<(owned_count + 255U) / 256U, 256, 0, stream>>>(
            route_ids, owner_table, owned_begin, owned_count, top_k, ep_size, meta,
            peer_token_index, unique_to_token);
        CUDA_CHECK(cudaGetLastError());
        finalize_dispatch_meta_kernel<<<1, 32, 0, stream>>>(meta, send_b, recv_b, peer_stride,
                                                            tok_w, ep_rank, ep_size, fmt_u32);
        CUDA_CHECK(cudaGetLastError());
    }

    const std::uint32_t route_blocks = (owned_count * top_k + 255U) / 256U;
    const dim3 fused_grid(owned_count + route_blocks, ep_size);
    if (wire_format == EpWireFormat::Fp8E4m3) {
        pack_tokens_and_routes_fused_kernel<true><<<fused_grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), route_ids, route_weights, owner_table,
            peer_token_index, unique_to_token, meta, send_b, recv_b, peer_stride, tok_w, hidden,
            owned_begin, owned_count, top_k, ep_rank, ep_size);
    } else {
        pack_tokens_and_routes_fused_kernel<false><<<fused_grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), route_ids, route_weights, owner_table,
            peer_token_index, unique_to_token, meta, send_b, recv_b, peer_stride, tok_w, hidden,
            owned_begin, owned_count, top_k, ep_rank, ep_size);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ep_unpack_recv_device(const void* recv_buf, std::size_t peer_stride, EpDeviceMeta* meta,
                           std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k,
                           std::uint32_t recv_cap, std::uint32_t* token_route_cursor,
                           void* x_recv_bf16, std::int32_t* recv_route_ids,
                           float* recv_route_weights, CudaExecutionView execution,
                           EpWireFormat wire_format) {
    if (!ep_size || ep_size > kEpMaxPeers)
        throw std::invalid_argument("ep_unpack_recv_device: ep_size out of range");
    const auto stream       = execution.stream();
    const std::size_t tok_w = ep_wire_token_bytes(hidden, wire_format);
    const auto* recv_b      = static_cast<const std::byte*>(recv_buf);

    finalize_recv_meta_warp_kernel<<<1, 32, 0, stream>>>(recv_b, peer_stride, meta, ep_size, hidden,
                                                         recv_cap);
    CUDA_CHECK(cudaGetLastError());
    if (recv_cap == 0U) return;

    if (wire_format == EpWireFormat::Fp8E4m3) {
        unpack_routed_tokens_device_kernel<true><<<recv_cap, 256, 0, stream>>>(
            recv_b, peer_stride, tok_w, meta, ep_size, hidden, top_k, recv_cap, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    } else {
        unpack_routed_tokens_device_kernel<false><<<recv_cap, 256, 0, stream>>>(
            recv_b, peer_stride, tok_w, meta, ep_size, hidden, top_k, recv_cap, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    }
    CUDA_CHECK(cudaGetLastError());

    const std::uint32_t max_routes = recv_cap * top_k;
    if (max_routes > 0U) {
        scatter_recv_routes_device_kernel<<<(max_routes + 255U) / 256U, 256, 0, stream>>>(
            recv_b, peer_stride, meta, tok_w, ep_size, top_k, token_route_cursor, recv_route_ids,
            recv_route_weights);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ep_combine_outputs_bf16_device(const void* shared_out_bf16, const void* local_partial_bf16,
                                    const EpDeviceMeta* meta, const void* recv_buf,
                                    std::size_t peer_stride, const std::int32_t* peer_token_index,
                                    void* output_bf16, std::uint32_t hidden,
                                    std::uint32_t local_tokens, std::uint32_t owned_begin,
                                    std::uint32_t owned_count, std::uint32_t ep_rank,
                                    std::uint32_t ep_size, MoeEpilogue epilogue,
                                    CudaExecutionView execution, MoeTokenValidity validity) {
    if (local_tokens == 0U) return;
    const std::int32_t* valid_columns = nullptr;
    std::uint32_t tokens_per_row      = 0U;
    if (validity.valid_columns.data) {
        if (validity.tokens_per_row <= 0 || local_tokens % validity.tokens_per_row != 0U)
            throw std::invalid_argument(
                "ep_combine_outputs_bf16_device: token validity differs from flattened input");
        valid_columns  = static_cast<const std::int32_t*>(validity.valid_columns.data);
        tokens_per_row = static_cast<std::uint32_t>(validity.tokens_per_row);
    }
    combine_outputs_bf16_device_kernel<<<local_tokens, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<const __nv_bfloat16*>(local_partial_bf16), meta,
        static_cast<const std::byte*>(recv_buf), peer_stride, peer_token_index,
        static_cast<__nv_bfloat16*>(output_bf16), hidden, local_tokens, owned_begin, owned_count,
        ep_rank, ep_size, epilogue == MoeEpilogue::AddResidual, valid_columns, tokens_per_row);
    CUDA_CHECK(cudaGetLastError());
}

void ep_add_shared_and_epilogue_bf16_device(const void* routed_bf16, const void* shared_out_bf16,
                                            void* output_bf16, std::uint32_t hidden,
                                            std::uint32_t local_tokens, MoeEpilogue epilogue,
                                            CudaExecutionView execution,
                                            MoeTokenValidity validity) {
    if (local_tokens == 0U) return;
    const std::int32_t* valid_columns = nullptr;
    std::uint32_t tokens_per_row      = 0U;
    if (validity.valid_columns.data) {
        if (validity.tokens_per_row <= 0 || local_tokens % validity.tokens_per_row != 0U)
            throw std::invalid_argument(
                "ep_add_shared_and_epilogue_bf16_device: token validity differs from input");
        valid_columns  = static_cast<const std::int32_t*>(validity.valid_columns.data);
        tokens_per_row = static_cast<std::uint32_t>(validity.tokens_per_row);
    }
    add_shared_and_epilogue_bf16_kernel<<<local_tokens, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(routed_bf16),
        static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<__nv_bfloat16*>(output_bf16), hidden, local_tokens,
        epilogue == MoeEpilogue::AddResidual, valid_columns, tokens_per_row);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
