#include "cuda_bridge.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "common/moe/bucket_hash.h"
#include "common/moe/operands.h"
#include "common/moe/planner.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__device__ __forceinline__ std::size_t align16_dev(std::size_t n) {
    return (n + 15U) & ~std::size_t(15U);
}

__device__ __forceinline__ std::uint32_t
resolve_owner_peer(const EpOwnerMap& map, std::int32_t expert, std::uint32_t token_idx) {
    if (!map.a2a_headers) { return static_cast<std::uint32_t>(map.primary_owner[expert]); }
    const auto header = map.a2a_headers[expert];
    unsigned idx      = 0;
    if (header.max_r > 1U) {
        const auto wake         = static_cast<std::uint32_t>(header.t_wake_div8) << 3;
        const auto tokens       = map.global_active_tokens_dev ? *map.global_active_tokens_dev : 0U;
        const unsigned replicas = header.max_r;
        const auto active       = wake ? min(replicas, 1U + tokens / wake) : replicas;
        if (active > 1U) {
            idx = common::moe_bucket32(map.global_token_offset + token_idx, expert) % active;
        }
    }
    return map.a2a_owner_ranks[header.owner_offset + idx];
}

// Fast ZeroSource / general meta init kernel (scales to arbitrary ep_size).
__global__ void init_dispatch_meta_kernel(EpDispatchMetaView meta) {
    const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < meta.ep_size) {
        meta.send_unique[p]         = 0U;
        meta.send_routes[p]         = 0U;
        meta.dispatch_send_bytes[p] = 0U;
        meta.dispatch_recv_bytes[p] = 0U;
        meta.peer_route_cursor[p]   = 0U;
    }
    if (p == 0U) {
        *meta.live_recv_tokens = 0;
        *meta.overflow_flag    = 0U;
    }
}

// Fused single-CTA count + header finalize for Decode / small chunks (owned_count <= 256, ep_size <= 256).
__global__ void dispatch_count_and_meta_small_kernel(
    const std::int32_t* route_ids, EpOwnerMap owner_map, std::uint32_t owned_begin,
    std::uint32_t owned_count, std::uint32_t top_k, std::uint32_t ep_rank, EpDispatchMetaView meta,
    std::int32_t* peer_token_index, std::int32_t* unique_to_token, std::byte* send_buf,
    std::byte* recv_buf, std::size_t peer_stride, std::size_t tok_wire, std::uint32_t wire_format) {
    const std::uint32_t tid     = threadIdx.x;
    const std::uint32_t ep_size = meta.ep_size;
    if (tid < ep_size) {
        meta.send_unique[tid]         = 0U;
        meta.send_routes[tid]         = 0U;
        meta.dispatch_send_bytes[tid] = 0U;
        meta.dispatch_recv_bytes[tid] = 0U;
        meta.peer_route_cursor[tid]   = 0U;
    }
    if (tid == 0U) {
        *meta.live_recv_tokens = 0;
        *meta.overflow_flag    = 0U;
    }
    __syncthreads();

    if (tid < owned_count) {
        const std::uint32_t t = owned_begin + tid;
        for (std::uint32_t p = 0; p < ep_size; ++p) {
            peer_token_index[std::size_t(p) * owned_count + tid] = -1;
        }
        const std::int32_t* ids = route_ids + std::size_t(t) * top_k;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            const std::int32_t e = ids[k];
            if (e < 0) { continue; }
            const std::uint32_t p = resolve_owner_peer(owner_map, e, t);
            atomicAdd(&meta.send_routes[p], 1U);
            std::int32_t& slot = peer_token_index[std::size_t(p) * owned_count + tid];
            if (slot < 0) {
                const std::uint32_t u = atomicAdd(&meta.send_unique[p], 1U);
                slot                  = static_cast<std::int32_t>(u);
                unique_to_token[std::size_t(p) * owned_count + u] = static_cast<std::int32_t>(t);
            }
        }
    }
    __syncthreads();

    if (tid < ep_size) {
        const std::uint32_t su  = meta.send_unique[tid];
        const std::uint32_t sr  = meta.send_routes[tid];
        const std::size_t st_b  = align16_dev(std::size_t(su) * tok_wire);
        const std::size_t sr_b  = align16_dev(std::size_t(sr) * sizeof(EpWireRoute));
        const std::uint64_t tot = su ? static_cast<std::uint64_t>(sizeof(EpWireHeader) + st_b + sr_b)
                                     : 0ULL;
        meta.dispatch_send_bytes[tid] = tot;
        if (tid == ep_rank) { meta.dispatch_recv_bytes[tid] = tot; }
        if (su > 0U) {
            auto* dst = ((tid == ep_rank) ? recv_buf : send_buf) + std::size_t(tid) * peer_stride;
            *reinterpret_cast<EpWireHeader*>(dst) = EpWireHeader{su, sr, wire_format, 0U};
            const std::size_t sr_raw              = std::size_t(sr) * sizeof(EpWireRoute);
            for (std::size_t pad = sr_raw; pad < sr_b; pad += sizeof(std::uint32_t)) {
                *reinterpret_cast<std::uint32_t*>(dst + sizeof(EpWireHeader) + st_b + pad) = 0U;
            }
        }
    }
}

__global__ void count_dispatch_device_kernel(const std::int32_t* route_ids, EpOwnerMap owner_map,
                                             std::uint32_t owned_begin, std::uint32_t owned_count,
                                             std::uint32_t top_k, EpDispatchMetaView meta,
                                             std::int32_t* peer_token_index,
                                             std::int32_t* unique_to_token) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= owned_count) { return; }
    const std::uint32_t ep_size = meta.ep_size;
    const std::uint32_t t       = owned_begin + idx;
    for (std::uint32_t p = 0; p < ep_size; ++p) {
        peer_token_index[std::size_t(p) * owned_count + idx] = -1;
    }
    const std::int32_t* ids = route_ids + std::size_t(t) * top_k;
    for (std::uint32_t k = 0; k < top_k; ++k) {
        const std::int32_t e = ids[k];
        if (e < 0) { continue; }
        const std::uint32_t p = resolve_owner_peer(owner_map, e, t);
        atomicAdd(&meta.send_routes[p], 1U);
        std::int32_t& slot = peer_token_index[std::size_t(p) * owned_count + idx];
        if (slot < 0) {
            const std::uint32_t u = atomicAdd(&meta.send_unique[p], 1U);
            slot                  = static_cast<std::int32_t>(u);
            unique_to_token[std::size_t(p) * owned_count + u] = static_cast<std::int32_t>(t);
        }
    }
}

__global__ void finalize_dispatch_meta_kernel(EpDispatchMetaView meta, std::byte* send_buf,
                                              std::byte* recv_buf, std::size_t peer_stride,
                                              std::size_t tok_wire, std::uint32_t ep_rank,
                                              std::uint32_t wire_format) {
    const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= meta.ep_size) { return; }
    const std::uint32_t su  = meta.send_unique[p];
    const std::uint32_t sr  = meta.send_routes[p];
    const std::size_t st_b  = align16_dev(std::size_t(su) * tok_wire);
    const std::size_t sr_b  = align16_dev(std::size_t(sr) * sizeof(EpWireRoute));
    const std::uint64_t tot = su ? static_cast<std::uint64_t>(sizeof(EpWireHeader) + st_b + sr_b)
                                 : 0ULL;
    meta.dispatch_send_bytes[p] = tot;
    if (p == ep_rank) { meta.dispatch_recv_bytes[p] = tot; }
    if (su > 0U) {
        auto* dst = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride;
        *reinterpret_cast<EpWireHeader*>(dst) = EpWireHeader{su, sr, wire_format, 0U};
        const std::size_t sr_raw              = std::size_t(sr) * sizeof(EpWireRoute);
        for (std::size_t pad = sr_raw; pad < sr_b; pad += sizeof(std::uint32_t)) {
            *reinterpret_cast<std::uint32_t*>(dst + sizeof(EpWireHeader) + st_b + pad) = 0U;
        }
    }
}

// Quantize one BF16 token [hidden] into per-128-group FP8 E4M3FN + FP32 scales.
// Requires blockDim.x == 256 (two 128-thread half-blocks, 4 warps per half-block).
__device__ __forceinline__ void quantize_token_fp8_group128(const __nv_bfloat16* src,
                                                            std::byte* dst_tok,
                                                            std::uint32_t hidden) {
    __shared__ float half_max[2][4];
    const std::uint32_t groups  = (hidden + kEpFp8GroupSize - 1U) / kEpFp8GroupSize;
    const std::uint32_t half_id = threadIdx.x >> 7;
    const std::uint32_t lane128 = threadIdx.x & 127U;
    const std::uint32_t warp_in = lane128 >> 5;
    const std::uint32_t lane32  = lane128 & 31U;

    auto* dst_fp8    = reinterpret_cast<__nv_fp8_e4m3*>(dst_tok);
    auto* dst_scales = reinterpret_cast<float*>(dst_tok + align16_dev(hidden));

    const std::uint32_t iters = (groups + 1U) / 2U;
    for (std::uint32_t iter = 0; iter < iters; ++iter) {
        const std::uint32_t g = iter * 2U + half_id;
        const bool active     = (g < groups);
        const std::uint32_t h = g * kEpFp8GroupSize + lane128;
        const float val       = (active && h < hidden) ? __bfloat162float(src[h]) : 0.0F;
        float wmax            = fabsf(val);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffU, wmax, offset));
        }
        if (lane32 == 0U) { half_max[half_id][warp_in] = wmax; }
        __syncthreads();

        if (active) {
            float gmax = half_max[half_id][0];
            gmax       = fmaxf(gmax, half_max[half_id][1]);
            gmax       = fmaxf(gmax, half_max[half_id][2]);
            gmax       = fmaxf(gmax, half_max[half_id][3]);
            const float scale = fmaxf(gmax / 448.0F, 1e-12F);
            const float inv   = 1.0F / scale;
            if (lane128 == 0U) { dst_scales[g] = scale; }
            if (h < hidden) { dst_fp8[h] = __nv_fp8_e4m3(val * inv); }
        }
        __syncthreads();
    }
    const std::uint32_t scale_slots =
        static_cast<std::uint32_t>(align16_dev(std::size_t(groups) * sizeof(float)) / sizeof(float));
    if (threadIdx.x < scale_slots - groups) { dst_scales[groups + threadIdx.x] = 0.0F; }
    const std::uint32_t fp8_pad = static_cast<std::uint32_t>(align16_dev(hidden)) - hidden;
    if (threadIdx.x < fp8_pad) { dst_fp8[hidden + threadIdx.x] = __nv_fp8_e4m3(0.0F); }
}

// The MoE hidden width, wire header and peer stride preserve uint4 alignment.
__device__ __forceinline__ void copy_bf16_token(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                                std::uint32_t hidden) {
    const auto* src_v = reinterpret_cast<const uint4*>(src);
    auto* dst_v       = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t i = threadIdx.x; i < hidden / 8U; i += blockDim.x) { dst_v[i] = src_v[i]; }
}

template <bool Fp8Wire>
__global__ void pack_tokens_and_routes_fused_kernel(
    const __nv_bfloat16* x_bf16, const std::int32_t* route_ids, const float* route_weights,
    EpOwnerMap owner_map, const std::int32_t* peer_token_index, const std::int32_t* unique_to_token,
    EpDispatchMetaView meta, std::byte* send_buf, std::byte* recv_buf, std::size_t peer_stride,
    std::size_t tok_wire, std::uint32_t hidden, std::uint32_t owned_begin,
    std::uint32_t owned_count, std::uint32_t top_k, std::uint32_t ep_rank) {
    const std::uint32_t ep_size = meta.ep_size;
    if (blockIdx.x < owned_count) {
        const std::uint32_t p = blockIdx.y;
        const std::uint32_t u = blockIdx.x;
        if (p >= ep_size || u >= meta.send_unique[p]) { return; }
        const std::uint32_t t =
            static_cast<std::uint32_t>(unique_to_token[std::size_t(p) * owned_count + u]);
        const __nv_bfloat16* src = x_bf16 + std::size_t(t) * hidden;
        std::byte* base          = ((p == ep_rank) ? recv_buf : send_buf) +
                                   std::size_t(p) * peer_stride + sizeof(EpWireHeader);
        if constexpr (Fp8Wire) {
            quantize_token_fp8_group128(src, base + std::size_t(u) * tok_wire, hidden);
        } else {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(base) + std::size_t(u) * hidden;
            copy_bf16_token(src, dst, hidden);
        }
        return;
    }

    if (blockIdx.y != 0U) { return; }
    const std::uint32_t gid = (blockIdx.x - owned_count) * blockDim.x + threadIdx.x;
    if (gid >= owned_count * top_k) { return; }
    const std::uint32_t idx = gid / top_k;
    const std::uint32_t k   = gid % top_k;
    const std::uint32_t t   = owned_begin + idx;
    const std::int32_t e    = route_ids[std::size_t(t) * top_k + k];
    if (e < 0) { return; }
    const std::uint32_t p = resolve_owner_peer(owner_map, e, t);
    const std::uint32_t u =
        static_cast<std::uint32_t>(peer_token_index[std::size_t(p) * owned_count + idx]);
    const float w           = route_weights[std::size_t(t) * top_k + k];
    const std::uint32_t pos = atomicAdd(&meta.peer_route_cursor[p], 1U);
    const std::size_t st_b  = align16_dev(std::size_t(meta.send_unique[p]) * tok_wire);
    std::byte* base         = ((p == ep_rank) ? recv_buf : send_buf) +
                              std::size_t(p) * peer_stride + sizeof(EpWireHeader) + st_b;
    reinterpret_cast<EpWireRoute*>(base)[pos] = EpWireRoute{u, e, w};
}

// Block-wide tiled inclusive/exclusive prefix scan over arbitrary ep_size (1 .. 65535+).
// Single 256-thread CTA (8 warps); zero kEpMaxPeers cap, zero <<<1,1>>>.
__global__ void finalize_recv_meta_kernel(const std::byte* recv_buf, std::size_t peer_stride,
                                          EpDispatchMetaView meta, std::uint32_t hidden,
                                          std::uint32_t recv_cap) {
    __shared__ std::uint32_t warp_u[8];
    __shared__ std::uint32_t warp_r[8];
    __shared__ std::uint32_t tile_carry_u;
    __shared__ std::uint32_t tile_carry_r;

    const std::uint32_t tid     = threadIdx.x; // 0..255
    const std::uint32_t warp_id = tid >> 5;    // 0..7
    const std::uint32_t lane    = tid & 31U;   // 0..31
    const std::uint32_t ep_size = meta.ep_size;

    if (tid == 0U) {
        tile_carry_u = 0U;
        tile_carry_r = 0U;
    }
    __syncthreads();

    for (std::uint32_t base = 0U; base < ep_size; base += 256U) {
        const std::uint32_t p = base + tid;
        std::uint32_t ru      = 0U;
        std::uint32_t rr      = 0U;
        if (p < ep_size && meta.dispatch_recv_bytes[p] >= sizeof(EpWireHeader)) {
            const auto* hdr =
                reinterpret_cast<const EpWireHeader*>(recv_buf + std::size_t(p) * peer_stride);
            ru = hdr->unique_count;
            rr = hdr->route_count;
        }
        if (p < ep_size) {
            meta.recv_unique[p] = ru;
            meta.recv_routes[p] = rr;
        }

        // Intra-warp inclusive scan.
        std::uint32_t inc_u = ru;
        std::uint32_t inc_r = rr;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t pu = __shfl_up_sync(0xffffffffU, inc_u, off);
            const std::uint32_t pr = __shfl_up_sync(0xffffffffU, inc_r, off);
            if (lane >= static_cast<std::uint32_t>(off)) {
                inc_u += pu;
                inc_r += pr;
            }
        }
        if (lane == 31U) {
            warp_u[warp_id] = inc_u;
            warp_r[warp_id] = inc_r;
        }
        __syncthreads();

        // Warp 0 scans the 8 warp totals.
        if (warp_id == 0U && lane < 8U) {
            std::uint32_t wu = warp_u[lane];
            std::uint32_t wr = warp_r[lane];
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const std::uint32_t pwu = __shfl_up_sync(0xffU, wu, off);
                const std::uint32_t pwr = __shfl_up_sync(0xffU, wr, off);
                if (lane >= static_cast<std::uint32_t>(off)) {
                    wu += pwu;
                    wr += pwr;
                }
            }
            warp_u[lane] = wu;
            warp_r[lane] = wr;
        }
        __syncthreads();

        const std::uint32_t carry_u = tile_carry_u + (warp_id > 0U ? warp_u[warp_id - 1U] : 0U);
        const std::uint32_t carry_r = tile_carry_r + (warp_id > 0U ? warp_r[warp_id - 1U] : 0U);
        const std::uint32_t total_inc_u = carry_u + inc_u;
        const std::uint32_t total_exc_u = total_inc_u - ru;
        const std::uint32_t total_exc_r = carry_r + inc_r - rr;

        if (p < ep_size) {
            const std::uint32_t clamped_exc_u =
                total_exc_u <= recv_cap ? total_exc_u : recv_cap;
            const std::uint32_t clamped_inc_u =
                total_inc_u <= recv_cap ? total_inc_u : recv_cap;
            const std::uint32_t clamped_ru = clamped_inc_u - clamped_exc_u;

            meta.unique_offsets[p]       = clamped_exc_u;
            meta.route_offsets[p]        = total_exc_r;
            meta.combine_send_bytes[p]   = std::uint64_t(clamped_ru) * std::uint64_t(hidden) * 2ULL;
            meta.combine_send_offsets[p] = std::uint64_t(clamped_exc_u) * std::uint64_t(hidden) * 2ULL;
            meta.combine_recv_bytes[p] =
                std::uint64_t(meta.send_unique[p]) * std::uint64_t(hidden) * 2ULL;
        }
        __syncthreads();
        if (tid == 0U) {
            tile_carry_u += warp_u[7];
            tile_carry_r += warp_r[7];
        }
        __syncthreads();
    }

    if (tid == 0U) {
        const std::uint32_t total_u = tile_carry_u;
        const std::uint32_t total_r = tile_carry_r;
        const std::uint32_t live    = total_u <= recv_cap ? total_u : recv_cap;
        meta.unique_offsets[ep_size] = live;
        meta.route_offsets[ep_size]  = total_r;
        *meta.live_recv_tokens       = static_cast<std::int32_t>(live);
        *meta.overflow_flag          = (total_u > recv_cap) ? 1U : 0U;
    }
}

// O(log ep_size) binary search: returns smallest peer p in [0, ep_size) with
// offsets[p] <= global_idx < offsets[p + 1] (handles empty zero-length peers cleanly).
__device__ __forceinline__ std::uint32_t find_offset_peer(const std::uint32_t* offsets,
                                                          std::uint32_t ep_size,
                                                          std::uint32_t global_idx) {
    std::uint32_t lo = 0U;
    std::uint32_t hi = ep_size;
    while (lo + 1U < hi) {
        const std::uint32_t mid = lo + ((hi - lo) >> 1U);
        if (offsets[mid] <= global_idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <bool Fp8Wire>
__global__ void unpack_routed_tokens_device_kernel(
    const std::byte* recv_buf, std::size_t peer_stride, std::size_t tok_wire,
    EpDispatchMetaView meta, std::uint32_t hidden, std::uint32_t top_k, std::uint32_t recv_cap,
    std::uint32_t* token_route_cursor, __nv_bfloat16* x_recv_bf16, std::int32_t* recv_route_ids,
    float* recv_route_weights) {
    const std::uint32_t g_u = blockIdx.x;
    if (g_u >= recv_cap) { return; }
    const std::int32_t live_i = *meta.live_recv_tokens;
    const std::uint32_t live  = (live_i > 0) ? static_cast<std::uint32_t>(live_i) : 0U;
    for (std::uint32_t k = threadIdx.x; k < top_k; k += blockDim.x) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = -1;
        recv_route_weights[std::size_t(g_u) * top_k + k] = 0.0F;
    }
    if (g_u >= live) { return; }
    if (threadIdx.x == 0U) { token_route_cursor[g_u] = 0U; }
    const std::uint32_t p = find_offset_peer(meta.unique_offsets, meta.ep_size, g_u);
    const std::uint32_t u = g_u - meta.unique_offsets[p];
    const std::byte* base = recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader);
    auto* dst             = x_recv_bf16 + std::size_t(g_u) * hidden;

    if constexpr (Fp8Wire) {
        const std::byte* src_tok = base + std::size_t(u) * tok_wire;
        const auto* src_fp8      = reinterpret_cast<const __nv_fp8_e4m3*>(src_tok);
        const auto* src_scales   = reinterpret_cast<const float*>(src_tok + align16_dev(hidden));
        for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
            const std::uint32_t g = h / kEpFp8GroupSize;
            dst[h]                = __float2bfloat16_rn(static_cast<float>(src_fp8[h]) * src_scales[g]);
        }
    } else {
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(base) + std::size_t(u) * hidden;
        copy_bf16_token(src, dst, hidden);
    }
}

__global__ void scatter_recv_routes_device_kernel(
    const std::byte* recv_buf, std::size_t peer_stride, EpDispatchMetaView meta,
    std::size_t tok_wire, std::uint32_t top_k, std::uint32_t* token_route_cursor,
    std::int32_t* recv_route_ids, float* recv_route_weights) {
    const std::uint32_t total_routes = meta.route_offsets[meta.ep_size];
    const std::int32_t live_i        = *meta.live_recv_tokens;
    const std::uint32_t live         = (live_i > 0) ? static_cast<std::uint32_t>(live_i) : 0U;
    const std::uint32_t stride       = gridDim.x * blockDim.x;
    for (std::uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < total_routes; g += stride) {
        const std::uint32_t p = find_offset_peer(meta.route_offsets, meta.ep_size, g);
        const std::uint32_t r = g - meta.route_offsets[p];
        const auto* hdr =
            reinterpret_cast<const EpWireHeader*>(recv_buf + std::size_t(p) * peer_stride);
        const std::size_t rt_b = align16_dev(std::size_t(hdr->unique_count) * tok_wire);
        const auto* routes     = reinterpret_cast<const EpWireRoute*>(
            recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader) + rt_b);
        const auto rec          = routes[r];
        const std::uint32_t g_u = meta.unique_offsets[p] + rec.unique_u;
        if (g_u >= live) { continue; }
        const std::uint32_t k = atomicAdd(&token_route_cursor[g_u], 1U);
        if (k < top_k) {
            recv_route_ids[std::size_t(g_u) * top_k + k]     = rec.expert;
            recv_route_weights[std::size_t(g_u) * top_k + k] = rec.weight;
        }
    }
}

__device__ __forceinline__ bool is_token_valid_ep(std::uint32_t t,
                                                  const std::int32_t* valid_columns,
                                                  std::uint32_t stride_per_row,
                                                  const std::int32_t* active_limit,
                                                  std::uint32_t active_offset) noexcept {
    if (active_limit != nullptr) {
        const std::int32_t lim = *active_limit;
        if (lim <= 0 || static_cast<std::uint32_t>(lim) <= active_offset) { return false; }
        if (t >= static_cast<std::uint32_t>(lim) - active_offset) { return false; }
    }
    if (valid_columns != nullptr) {
        const std::uint32_t row = t / stride_per_row;
        const std::uint32_t col = t % stride_per_row;
        if (static_cast<std::int32_t>(col) >= valid_columns[row]) { return false; }
    }
    return true;
}

__global__ void combine_outputs_bf16_device_kernel(
    const __nv_bfloat16* shared_out, const __nv_bfloat16* local_partial_bf16,
    EpDispatchMetaView meta, const std::byte* recv_buf, std::size_t peer_stride,
    const std::int32_t* peer_token_index, __nv_bfloat16* output,
    const __nv_bfloat16* aux_residual, std::uint32_t hidden, std::uint32_t local_tokens,
    std::uint32_t owned_begin, std::uint32_t owned_count, std::uint32_t ep_rank, bool add_residual,
    const std::int32_t* valid_columns, std::uint32_t stride_per_row,
    const std::int32_t* active_limit, std::uint32_t active_offset) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) { return; }
    const std::size_t base = std::size_t(t) * hidden;
    const __nv_bfloat16* res_src = aux_residual != nullptr ? aux_residual : output;

    if (!is_token_valid_ep(t, valid_columns, stride_per_row, active_limit, active_offset)) {
        if (!add_residual) {
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
            for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
                output[base + h] = zero;
            }
        } else if (aux_residual != nullptr) {
            for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
                output[base + h] = aux_residual[base + h];
            }
        }
        return;
    }

    const bool is_owned          = (owned_count > 0U && t >= owned_begin && t < owned_begin + owned_count);
    const std::uint32_t idx      = is_owned ? (t - owned_begin) : 0U;
    const std::uint32_t ep_size  = meta.ep_size;
    const std::uint32_t loc_base = meta.unique_offsets[ep_rank];
    const std::int32_t live_i    = *meta.live_recv_tokens;
    const std::uint32_t live     = (live_i > 0) ? static_cast<std::uint32_t>(live_i) : 0U;

    const std::uint32_t vecs = hidden / 8U;
    for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (shared_out != nullptr) {
            const uint4 sv = reinterpret_cast<const uint4*>(shared_out + base)[v];
            const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[j] = __bfloat162float(sb[j]); }
        }
        if (is_owned) {
            for (std::uint32_t p = 0; p < ep_size; ++p) {
                const std::int32_t u = peer_token_index[std::size_t(p) * owned_count + idx];
                if (u < 0) { continue; }
                const __nv_bfloat16* src_row = nullptr;
                if (p == ep_rank) {
                    const std::uint32_t g_u = loc_base + static_cast<std::uint32_t>(u);
                    if (g_u >= live) { continue; }
                    src_row = local_partial_bf16 + std::size_t(g_u) * hidden;
                } else {
                    src_row = reinterpret_cast<const __nv_bfloat16*>(
                                  recv_buf + std::size_t(p) * peer_stride) +
                              std::size_t(u) * hidden;
                }
                const uint4 pv = reinterpret_cast<const uint4*>(src_row)[v];
                const auto* pb = reinterpret_cast<const __nv_bfloat16*>(&pv);
#pragma unroll
                for (int j = 0; j < 8; ++j) { acc[j] += __bfloat162float(pb[j]); }
            }
        }
        if (add_residual) {
            const uint4 rv = reinterpret_cast<const uint4*>(res_src + base)[v];
            const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[j] += __bfloat162float(rb[j]); }
        }
        uint4 out_v;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&out_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) { ob[j] = __float2bfloat16_rn(acc[j]); }
        reinterpret_cast<uint4*>(output + base)[v] = out_v;
    }
}

__global__ void add_shared_and_epilogue_bf16_kernel(
    const __nv_bfloat16* routed, const __nv_bfloat16* shared_out, __nv_bfloat16* output,
    const __nv_bfloat16* aux_residual, std::uint32_t hidden, std::uint32_t local_tokens,
    bool add_residual, const std::int32_t* valid_columns, std::uint32_t stride_per_row,
    const std::int32_t* active_limit, std::uint32_t active_offset) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) { return; }
    const std::size_t base       = std::size_t(t) * hidden;
    const __nv_bfloat16* res_src = aux_residual != nullptr ? aux_residual : output;

    if (!is_token_valid_ep(t, valid_columns, stride_per_row, active_limit, active_offset)) {
        if (!add_residual) {
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
            for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
                output[base + h] = zero;
            }
        } else if (aux_residual != nullptr) {
            for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
                output[base + h] = aux_residual[base + h];
            }
        }
        return;
    }

    const std::uint32_t vecs = hidden / 8U;
    for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (routed != nullptr) {
            const uint4 rv = reinterpret_cast<const uint4*>(routed + base)[v];
            const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[j] += __bfloat162float(rb[j]); }
        }
        if (shared_out != nullptr) {
            const uint4 sv = reinterpret_cast<const uint4*>(shared_out + base)[v];
            const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[j] += __bfloat162float(sb[j]); }
        }
        if (add_residual) {
            const uint4 av = reinterpret_cast<const uint4*>(res_src + base)[v];
            const auto* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
#pragma unroll
            for (int j = 0; j < 8; ++j) { acc[j] += __bfloat162float(ab[j]); }
        }
        uint4 out_v;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&out_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) { ob[j] = __float2bfloat16_rn(acc[j]); }
        reinterpret_cast<uint4*>(output + base)[v] = out_v;
    }
}

// Contiguous routes need no token division. For long prefixes, aggregate in shared
// memory and issue at most one coalesced update per expert and block.
template <unsigned Items>
__global__ void observe_flat_routes_kernel(const int* ids, unsigned top_k, unsigned experts,
                                           unsigned begin, unsigned count, const int* limit,
                                           unsigned offset, MoeHitCounter counter,
                                           unsigned sample_begin, unsigned sample_count) {
    extern __shared__ unsigned bins[];
    const auto bank  = counter.bank_dev ? *counter.bank_dev & 1U : 0U;
    const unsigned a = blockIdx.x * blockDim.x + threadIdx.x;
    if (limit && count) {
        const auto last = static_cast<unsigned>(max(*limit, 0));
        const auto live = last > offset ? last - offset : 0U;
        count           = live > begin ? min(count, live - begin) : 0U;
        sample_count    = live > sample_begin ? min(sample_count, live - sample_begin) : 0U;
    }
    // Load the block's whole stripe before issuing any dependent increments.
    unsigned ids_in_lane[Items];
#pragma unroll
    for (unsigned i = 0; i < Items; ++i) {
        const auto j   = a + i * gridDim.x * blockDim.x;
        ids_in_lane[i] = j < count * top_k ? static_cast<unsigned>(ids[begin * top_k + j]) : ~0U;
    }
    if constexpr (Items > 1) {
        for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) { bins[e] = 0; }
        __syncthreads();
    }
    if (!a && counter.valid_token_count && count) {
        atomicAdd(counter.valid_token_count + bank, count);
    }
    if (counter.coact_sample_dev) {
        const unsigned slots = counter.coact_sample_tokens * top_k;
        if (a < slots) {
            int e = -1;
            if (a < sample_count * top_k) {
                e = sample_begin == begin && a < count * top_k ? static_cast<int>(ids_in_lane[0])
                                                               : ids[sample_begin * top_k + a];
            }
            counter.coact_sample_dev[a] = e;
        }
        for (unsigned j = a + gridDim.x * blockDim.x; j < slots; j += gridDim.x * blockDim.x) {
            counter.coact_sample_dev[j] =
                j < sample_count * top_k ? ids[sample_begin * top_k + j] : -1;
        }
    }
    if (!counter.base) { return; }
    auto* hits = counter.base + std::size_t(bank) * counter.bank_stride;
#pragma unroll
    for (unsigned i = 0; i < Items; ++i) {
        const auto e = ids_in_lane[i];
        if (e < experts) {
            if constexpr (Items == 1) {
                atomicAdd(hits + e, 1U);
            } else {
                atomicAdd(bins + e, 1U);
            }
        }
    }
    if constexpr (Items > 1) {
        __syncthreads();
        for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
            if (bins[e]) { atomicAdd(hits + e, bins[e]); }
        }
    }
}

// The IDs in a token packet are contiguous within each token but separated by a
// packet stride. Read them in place while they still belong to the source rank.
__global__ void observe_routes_kernel(const std::int32_t* ids, std::uint32_t stride,
                                      std::uint32_t top_k, std::uint32_t experts,
                                      std::uint32_t begin, std::uint32_t count,
                                      const std::int32_t* columns, std::uint32_t width,
                                      const std::int32_t* limit, std::uint32_t offset,
                                      MoeHitCounter counter, std::uint32_t sample_begin,
                                      std::uint32_t sample_count) {
    const unsigned bank = counter.bank_dev ? *counter.bank_dev & 1U : 0U;
    const unsigned a    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t    = begin + a / top_k;
    const unsigned k    = a % top_k;
    unsigned end        = begin + count;
    unsigned sample_end = sample_begin + sample_count;
    if (limit && count) {
        const auto last = static_cast<unsigned>(max(*limit, 0));
        const auto live = last > offset ? last - offset : 0U;
        end             = min(end, live);
        sample_end      = min(sample_end, live);
    }
    const bool valid = t < end && is_token_valid_ep(t, columns, width, nullptr, 0);
    if (valid && counter.base) {
        const auto e = static_cast<unsigned>(ids[std::size_t(t) * stride + k]);
        if (e < experts) {
            atomicAdd(counter.base + std::size_t(bank) * counter.bank_stride + e, 1U);
        }
    }

    // A contiguous prefix has a known length. Publish the count once, and let each
    // route lane copy its own sample element, including padding for short sources.
    if (!columns) {
        if (a == 0 && counter.valid_token_count && end > begin) {
            atomicAdd(counter.valid_token_count + bank, end - begin);
        }
        if (counter.coact_sample_dev) {
            for (unsigned j = a; j < counter.coact_sample_tokens * top_k;
                 j += gridDim.x * blockDim.x) {
                const auto src = sample_begin + j / top_k;
                counter.coact_sample_dev[j] =
                    src < sample_end ? ids[std::size_t(src) * stride + j % top_k] : -1;
            }
        }
        return;
    }
    if (counter.valid_token_count || (blockIdx.x == 0 && counter.coact_sample_dev)) {
        __shared__ unsigned s_valid_count;
        if (threadIdx.x == 0) { s_valid_count = 0U; }
        __syncthreads();
        if (counter.valid_token_count && valid && k == 0) {
            atomicAdd(&s_valid_count, 1U);
        }
        __syncthreads();
        if (counter.valid_token_count && threadIdx.x == 0 && s_valid_count) {
            atomicAdd(counter.valid_token_count + bank, s_valid_count);
        }
        if (blockIdx.x == 0 && counter.coact_sample_dev) {
            constexpr unsigned kSampleChunk = 32U;
            __shared__ unsigned s_tok[kSampleChunk];
            __shared__ unsigned s_got;
            __shared__ unsigned s_cursor;
            if (threadIdx.x == 0) { s_cursor = sample_begin; }
            __syncthreads();
            const unsigned cap = counter.coact_sample_tokens;
            unsigned dst       = 0U;
            while (dst < cap) {
                if (threadIdx.x == 0) {
                    unsigned got        = 0U;
                    unsigned src        = s_cursor;
                    const unsigned want = min(kSampleChunk, cap - dst);
                    while (src < sample_end && got < want) {
                        if (is_token_valid_ep(src, columns, width, nullptr, 0)) {
                            s_tok[got++] = src;
                        }
                        ++src;
                    }
                    s_cursor = src;
                    s_got    = got;
                }
                __syncthreads();
                const unsigned got = s_got;
                if (got == 0U) { break; }
                const unsigned copy_elems = got * top_k;
                for (unsigned j = threadIdx.x; j < copy_elems; j += blockDim.x) {
                    const unsigned tok = s_tok[j / top_k];
                    counter.coact_sample_dev[(dst + j / top_k) * top_k + (j % top_k)] =
                        ids[std::size_t(tok) * stride + (j % top_k)];
                }
                dst += got;
                __syncthreads();
            }
            for (unsigned j = dst * top_k + threadIdx.x; j < cap * top_k; j += blockDim.x) {
                counter.coact_sample_dev[j] = -1;
            }
        }
    }
}

bool observing(const MoeHitCounter& counter) {
    return counter.base || counter.valid_token_count || counter.coact_sample_dev;
}

void launch_observer(const std::int32_t* ids, std::uint32_t stride, std::uint32_t tokens,
                     std::uint32_t top_k, std::uint32_t experts, const TokenValidity& validity,
                     MoeHitCounter counter, const ExecutionView& exec, std::uint32_t begin,
                     std::uint32_t count, bool sample_full_batch) {
    if (!observing(counter) || (!count && !counter.coact_sample_dev)) { return; }
    if (!exec.valid() || !top_k || !experts || (count && !ids) ||
        (count && (begin >= tokens || count > tokens - begin))) {
        throw std::invalid_argument("observe_moe_routes: invalid route domain");
    }
    common::validate_moe_hit_counter(counter, experts);
    if (count) { common::validate_token_validity(validity, tokens, true, exec.device_id()); }
    const auto* limit = static_cast<const int*>(validity.active_limit.data);
    const auto sample_begin = sample_full_batch ? 0U : begin;
    const auto sample_count = sample_full_batch && count ? tokens : count;
    if (!validity.valid_columns.data && stride == top_k) {
        const unsigned assignments = count * top_k;
        constexpr unsigned threads = 256;
        constexpr unsigned items   = 8;
        if (counter.base && assignments >= 8192 && experts <= 1024) {
            const unsigned blocks = (assignments + threads * items - 1) / (threads * items);
            observe_flat_routes_kernel<items>
                <<<blocks, threads, experts * 4, cuda_stream_of(exec)>>>(
                    ids, top_k, experts, begin, count, limit, validity.active_offset, counter,
                    sample_begin, sample_count);
        } else {
            const unsigned blocks =
                (counter.base && assignments) ? (assignments + 127U) / 128U : 1U;
            observe_flat_routes_kernel<1><<<blocks, 128, 0, cuda_stream_of(exec)>>>(
                ids, top_k, experts, begin, count, limit, validity.active_offset, counter,
                sample_begin, sample_count);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto blocks = count ? (count * top_k + 127U) / 128U : 1U;
    observe_routes_kernel<<<blocks, 128, 0, cuda_stream_of(exec)>>>(
        ids, stride, top_k, experts, begin, count,
        static_cast<const std::int32_t*>(validity.valid_columns.data), validity.stride_per_row,
        limit, validity.active_offset, counter, sample_begin, sample_count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void observe_moe_routes(const std::int32_t* route_ids, std::uint32_t tokens, std::uint32_t top_k,
                        std::uint32_t experts, TokenValidity validity, MoeHitCounter hit_counter,
                        const ExecutionView& exec) {
    launch_observer(route_ids, top_k, tokens, top_k, experts, validity, hit_counter, exec, 0U,
                    tokens, false);
}

void observe_moe_routes(const MoeTokenPacket& packet, std::uint32_t tokens, std::uint32_t experts,
                        TokenValidity validity, MoeHitCounter hit_counter,
                        const ExecutionView& exec) {
    if (!observing(hit_counter)) { return; }
    const auto layout = common::compute_moe_token_packet_layout(packet.hidden, packet.top_k,
                                                                packet.opaque_encoding_tag);
    if (layout.bytes_per_token != packet.bytes_per_token || !packet.opaque_storage.data ||
        tokens > static_cast<std::uint32_t>(packet.tokens) ||
        tokens * layout.bytes_per_token > packet.opaque_storage.bytes) {
        throw std::invalid_argument("observe_moe_routes: invalid token packet");
    }
    const auto* ids =
        reinterpret_cast<const std::int32_t*>(packet.opaque_storage.data + layout.id_offset);
    launch_observer(ids, layout.bytes_per_token / sizeof(*ids), tokens, packet.top_k, experts,
                    validity, hit_counter, exec, 0U, tokens, false);
}

void observe_owned_moe_routes(const std::int32_t* route_ids, std::uint32_t tokens,
                              std::uint32_t top_k, std::uint32_t experts, TokenValidity validity,
                              MoeHitCounter hit_counter, const ExecutionView& exec,
                              std::uint32_t owned_begin, std::uint32_t owned_count,
                              bool sample_full_batch) {
    launch_observer(route_ids, top_k, tokens, top_k, experts, validity, hit_counter, exec,
                    owned_begin, owned_count, sample_full_batch);
}

void ep_prepare_dispatch(const void* x_bf16, const std::int32_t* route_ids,
                         const float* route_weights, const EpOwnerMap& owner_map,
                         std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                         void* send_buf, void* recv_buf, std::size_t peer_stride,
                         const EpDispatchMetaView& meta, std::uint32_t hidden,
                         std::uint32_t owned_begin, std::uint32_t owned_count,
                         std::uint32_t top_k, std::uint32_t ep_rank, const ExecutionView& exec,
                         EpWireFormat wire_format) {
    if (!exec.valid()) { throw std::invalid_argument("ep_prepare_dispatch: invalid ExecutionView"); }
    if (!meta.valid() || ep_rank >= meta.ep_size) {
        throw std::invalid_argument("ep_prepare_dispatch: invalid meta or ep_rank");
    }
    const auto stream = cuda_stream_of(exec);
    if (owned_count == 0U) {
        const std::uint32_t blocks = (meta.ep_size + 255U) / 256U;
        init_dispatch_meta_kernel<<<blocks, 256U, 0, stream>>>(meta);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (x_bf16 == nullptr || route_ids == nullptr || route_weights == nullptr ||
        (owner_map.a2a_headers ? !owner_map.a2a_owner_ranks : !owner_map.primary_owner) ||
        peer_token_index == nullptr ||
        unique_to_token == nullptr || send_buf == nullptr || recv_buf == nullptr ||
        hidden == 0U || top_k == 0U) {
        throw std::invalid_argument("ep_prepare_dispatch: null pointer or zero dimension");
    }

    const std::size_t tok_w = ep_wire_token_bytes(hidden, wire_format);
    auto* send_b            = static_cast<std::byte*>(send_buf);
    auto* recv_b            = static_cast<std::byte*>(recv_buf);
    const auto fmt_u32      = static_cast<std::uint32_t>(wire_format);

    if (owned_count <= 256U && meta.ep_size <= 256U) {
        dispatch_count_and_meta_small_kernel<<<1U, 256U, 0, stream>>>(
            route_ids, owner_map, owned_begin, owned_count, top_k, ep_rank, meta, peer_token_index,
            unique_to_token, send_b, recv_b, peer_stride, tok_w, fmt_u32);
    } else {
        const std::uint32_t peer_blocks = (meta.ep_size + 255U) / 256U;
        init_dispatch_meta_kernel<<<peer_blocks, 256U, 0, stream>>>(meta);
        CUDA_CHECK(cudaGetLastError());
        count_dispatch_device_kernel<<<(owned_count + 255U) / 256U, 256U, 0, stream>>>(
            route_ids, owner_map, owned_begin, owned_count, top_k, meta, peer_token_index,
            unique_to_token);
        CUDA_CHECK(cudaGetLastError());
        finalize_dispatch_meta_kernel<<<peer_blocks, 256U, 0, stream>>>(
            meta, send_b, recv_b, peer_stride, tok_w, ep_rank, fmt_u32);
    }
    CUDA_CHECK(cudaGetLastError());

    const std::uint32_t route_blocks = (owned_count * top_k + 255U) / 256U;
    const dim3 pack_grid(owned_count + route_blocks, meta.ep_size);
    if (wire_format == EpWireFormat::Fp8E4m3) {
        pack_tokens_and_routes_fused_kernel<true><<<pack_grid, 256U, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), route_ids, route_weights, owner_map,
            peer_token_index, unique_to_token, meta, send_b, recv_b, peer_stride, tok_w, hidden,
            owned_begin, owned_count, top_k, ep_rank);
    } else {
        pack_tokens_and_routes_fused_kernel<false><<<pack_grid, 256U, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), route_ids, route_weights, owner_map,
            peer_token_index, unique_to_token, meta, send_b, recv_b, peer_stride, tok_w, hidden,
            owned_begin, owned_count, top_k, ep_rank);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ep_unpack_recv(const void* recv_buf, std::size_t peer_stride, const EpDispatchMetaView& meta,
                    std::uint32_t hidden, std::uint32_t top_k, std::uint32_t recv_cap,
                    std::uint32_t* token_route_cursor, void* x_recv_bf16,
                    std::int32_t* recv_route_ids, float* recv_route_weights,
                    const ExecutionView& exec, EpWireFormat wire_format) {
    if (!exec.valid()) { throw std::invalid_argument("ep_unpack_recv: invalid ExecutionView"); }
    if (!meta.valid() || recv_buf == nullptr || hidden == 0U) {
        throw std::invalid_argument("ep_unpack_recv: invalid arguments");
    }
    const auto stream       = cuda_stream_of(exec);
    const std::size_t tok_w = ep_wire_token_bytes(hidden, wire_format);
    const auto* recv_b      = static_cast<const std::byte*>(recv_buf);

    finalize_recv_meta_kernel<<<1U, 256U, 0, stream>>>(recv_b, peer_stride, meta, hidden, recv_cap);
    CUDA_CHECK(cudaGetLastError());
    if (recv_cap == 0U) { return; }

    if (token_route_cursor == nullptr || x_recv_bf16 == nullptr || recv_route_ids == nullptr ||
        recv_route_weights == nullptr || top_k == 0U) {
        throw std::invalid_argument("ep_unpack_recv: null output buffer for recv_cap > 0");
    }

    if (wire_format == EpWireFormat::Fp8E4m3) {
        unpack_routed_tokens_device_kernel<true><<<recv_cap, 256U, 0, stream>>>(
            recv_b, peer_stride, tok_w, meta, hidden, top_k, recv_cap, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    } else {
        unpack_routed_tokens_device_kernel<false><<<recv_cap, 256U, 0, stream>>>(
            recv_b, peer_stride, tok_w, meta, hidden, top_k, recv_cap, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    }
    CUDA_CHECK(cudaGetLastError());

    const std::uint32_t max_routes = recv_cap * top_k;
    if (max_routes > 0U) {
        scatter_recv_routes_device_kernel<<<(max_routes + 255U) / 256U, 256U, 0, stream>>>(
            recv_b, peer_stride, meta, tok_w, top_k, token_route_cursor, recv_route_ids,
            recv_route_weights);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ep_combine_outputs(const void* shared_out_bf16, const void* local_partial_bf16,
                        const EpDispatchMetaView& meta, const void* recv_buf,
                        std::size_t peer_stride, const std::int32_t* peer_token_index,
                        void* output_bf16, std::uint32_t hidden, std::uint32_t local_tokens,
                        std::uint32_t owned_begin, std::uint32_t owned_count,
                        std::uint32_t ep_rank, MoeEpilogue epilogue, const ExecutionView& exec,
                        TokenValidity validity, const void* aux_residual_bf16) {
    if (!exec.valid()) { throw std::invalid_argument("ep_combine_outputs: invalid ExecutionView"); }
    if (!meta.valid() || ep_rank >= meta.ep_size) {
        throw std::invalid_argument("ep_combine_outputs: invalid meta or ep_rank");
    }
    if (local_tokens == 0U) { return; }
    if (output_bf16 == nullptr || hidden == 0U) {
        throw std::invalid_argument("ep_combine_outputs: null output or zero hidden");
    }
    if (owned_count > 0U && peer_token_index == nullptr) {
        throw std::invalid_argument("ep_combine_outputs: null peer_token_index for owned_count > 0");
    }
    common::validate_token_validity(validity, static_cast<std::int32_t>(local_tokens), true,
                                    exec.device_id());
    const auto* valid_columns =
        validity.valid_columns.data != nullptr
            ? static_cast<const std::int32_t*>(validity.valid_columns.data)
            : nullptr;
    const std::uint32_t stride_per_row =
        valid_columns != nullptr ? static_cast<std::uint32_t>(validity.stride_per_row) : 0U;
    const auto* active_limit =
        validity.active_limit.data != nullptr
            ? static_cast<const std::int32_t*>(validity.active_limit.data)
            : nullptr;
    combine_outputs_bf16_device_kernel<<<local_tokens, 256U, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<const __nv_bfloat16*>(local_partial_bf16), meta,
        static_cast<const std::byte*>(recv_buf), peer_stride, peer_token_index,
        static_cast<__nv_bfloat16*>(output_bf16),
        static_cast<const __nv_bfloat16*>(aux_residual_bf16), hidden, local_tokens, owned_begin,
        owned_count, ep_rank, epilogue == MoeEpilogue::AddResidual, valid_columns, stride_per_row,
        active_limit, validity.active_offset);
    CUDA_CHECK(cudaGetLastError());
}

void ep_add_shared_and_epilogue(const void* routed_bf16, const void* shared_out_bf16,
                                void* output_bf16, std::uint32_t hidden,
                                std::uint32_t local_tokens, MoeEpilogue epilogue,
                                const ExecutionView& exec, TokenValidity validity,
                                const void* aux_residual_bf16) {
    if (!exec.valid()) {
        throw std::invalid_argument("ep_add_shared_and_epilogue: invalid ExecutionView");
    }
    if (local_tokens == 0U) { return; }
    if (output_bf16 == nullptr || hidden == 0U) {
        throw std::invalid_argument("ep_add_shared_and_epilogue: null output or zero hidden");
    }
    common::validate_token_validity(validity, static_cast<std::int32_t>(local_tokens), true,
                                    exec.device_id());
    const auto* valid_columns =
        validity.valid_columns.data != nullptr
            ? static_cast<const std::int32_t*>(validity.valid_columns.data)
            : nullptr;
    const std::uint32_t stride_per_row =
        valid_columns != nullptr ? static_cast<std::uint32_t>(validity.stride_per_row) : 0U;
    const auto* active_limit =
        validity.active_limit.data != nullptr
            ? static_cast<const std::int32_t*>(validity.active_limit.data)
            : nullptr;
    add_shared_and_epilogue_bf16_kernel<<<local_tokens, 256U, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(routed_bf16),
        static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        static_cast<const __nv_bfloat16*>(aux_residual_bf16), hidden, local_tokens,
        epilogue == MoeEpilogue::AddResidual, valid_columns, stride_per_row, active_limit,
        validity.active_offset);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void slice_token_validity_kernel(const std::int32_t* valid_columns,
                                            std::int32_t tokens_per_row, std::int32_t col_begin,
                                            std::int32_t local_tokens, std::int32_t* local_valid) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= local_tokens) { return; }
    const std::int32_t g   = col_begin + t;
    const std::int32_t row = g / tokens_per_row;
    const std::int32_t col = g % tokens_per_row;
    local_valid[t]         = (col < valid_columns[row]) ? 1 : 0;
}
} // namespace

void slice_token_validity(const Tensor& valid_columns, std::int32_t tokens_per_row,
                          std::int32_t col_begin, Tensor& local_valid,
                          const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("slice_token_validity: invalid ExecutionView"); }
    if (tokens_per_row <= 0 || col_begin < 0) {
        throw std::invalid_argument("slice_token_validity: invalid tokens_per_row or col_begin");
    }
    if (valid_columns.data == nullptr || valid_columns.dtype != DType::I32 ||
        valid_columns.ne[1] != 1 || valid_columns.ne[2] != 1 || valid_columns.ne[3] != 1 ||
        !valid_columns.is_contiguous() || !is_device_memory(valid_columns.memory_kind) ||
        valid_columns.device_id != exec.device_id() || valid_columns.ne[0] <= 0) {
        throw std::invalid_argument("slice_token_validity: invalid valid_columns tensor");
    }
    if (local_valid.data == nullptr || local_valid.dtype != DType::I32 ||
        local_valid.ne[1] != 1 || local_valid.ne[2] != 1 || local_valid.ne[3] != 1 ||
        !local_valid.is_contiguous() || !is_device_memory(local_valid.memory_kind) ||
        local_valid.device_id != exec.device_id()) {
        throw std::invalid_argument("slice_token_validity: invalid local_valid tensor");
    }
    const std::int32_t local_tokens = local_valid.ne[0];
    if (local_tokens <= 0) { return; }
    const std::int64_t total_cols =
        static_cast<std::int64_t>(valid_columns.ne[0]) * static_cast<std::int64_t>(tokens_per_row);
    const std::int64_t slice_end =
        static_cast<std::int64_t>(col_begin) + static_cast<std::int64_t>(local_tokens);
    if (slice_end > total_cols) {
        throw std::invalid_argument("slice_token_validity: slice exceeds valid_columns domain");
    }
    const std::uint32_t grid = (static_cast<std::uint32_t>(local_tokens) + 127U) / 128U;
    slice_token_validity_kernel<<<grid, 128U, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::int32_t*>(valid_columns.data), tokens_per_row, col_begin,
        local_tokens, static_cast<std::int32_t*>(local_valid.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
