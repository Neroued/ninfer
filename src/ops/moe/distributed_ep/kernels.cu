#include "ninfer/ops/moe_ep.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// === Device-driven L2 EP kernels (zero Host sync, CUDA Graph capturable) ===

__device__ __forceinline__ std::size_t align16_dev(std::size_t n) {
    return (n + 15U) & ~std::size_t(15U);
}

__global__ void init_dispatch_meta_kernel(EpDeviceMeta* meta, std::uint32_t ep_size) {
    const std::uint32_t p = threadIdx.x;
    if (p < ep_size) {
        meta->send_unique[p]         = 0U;
        meta->send_routes[p]         = 0U;
        meta->dispatch_send_bytes[p] = 0U;
        meta->dispatch_recv_bytes[p] = 0U;
        meta->peer_route_cursor[p]   = 0U;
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
                                              std::uint32_t ep_size) {
    const std::uint32_t p = threadIdx.x;
    if (p >= ep_size) return;
    const std::uint32_t su   = meta->send_unique[p];
    const std::uint32_t sr   = meta->send_routes[p];
    const std::size_t st_b   = align16_dev(std::size_t(su) * tok_wire);
    const std::size_t sr_b   = align16_dev(std::size_t(sr) * sizeof(EpWireRoute));
    const std::uint64_t tot  = su ? static_cast<std::uint64_t>(sizeof(EpWireHeader) + st_b + sr_b)
                                  : 0U;
    meta->dispatch_send_bytes[p] = tot;
    if (p == ep_rank) meta->dispatch_recv_bytes[p] = tot;
    if (su > 0) {
        auto* dst = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride;
        *reinterpret_cast<EpWireHeader*>(dst) = EpWireHeader{su, sr, 0U, 0U};
    }
}

__global__ void pack_unique_device_bf16_kernel(const __nv_bfloat16* x_bf16,
                                               const std::int32_t* unique_to_token,
                                               const EpDeviceMeta* meta, std::byte* send_buf,
                                               std::byte* recv_buf, std::size_t peer_stride,
                                               std::uint32_t hidden, std::uint32_t owned_count,
                                               std::uint32_t ep_rank, std::uint32_t ep_size) {
    const std::uint32_t p = blockIdx.y;
    const std::uint32_t u = blockIdx.x;
    if (p >= ep_size || u >= meta->send_unique[p]) return;
    const std::uint32_t t       = static_cast<std::uint32_t>(unique_to_token[p * owned_count + u]);
    const __nv_bfloat16* src    = x_bf16 + std::size_t(t) * hidden;
    std::byte* base             = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride +
                                  sizeof(EpWireHeader);
    auto* dst                   = reinterpret_cast<__nv_bfloat16*>(base) + std::size_t(u) * hidden;
    const std::uint32_t vec_cnt = hidden / 8U;
    const auto* src_v           = reinterpret_cast<const uint4*>(src);
    auto* dst_v                 = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t i = threadIdx.x; i < vec_cnt; i += blockDim.x) dst_v[i] = src_v[i];
    for (std::uint32_t h = vec_cnt * 8U + threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
}

__global__ void pack_unique_device_fp8_kernel(const __nv_bfloat16* x_bf16,
                                              const std::int32_t* unique_to_token,
                                              const EpDeviceMeta* meta, std::byte* send_buf,
                                              std::byte* recv_buf, std::size_t peer_stride,
                                              std::uint32_t hidden, std::uint32_t owned_count,
                                              std::uint32_t ep_rank, std::uint32_t ep_size) {
    const std::uint32_t p = blockIdx.y;
    const std::uint32_t u = blockIdx.x;
    if (p >= ep_size || u >= meta->send_unique[p]) return;
    const std::uint32_t t       = static_cast<std::uint32_t>(unique_to_token[p * owned_count + u]);
    const __nv_bfloat16* src    = x_bf16 + std::size_t(t) * hidden;
    const std::uint32_t groups  = (hidden + 127U) / 128U;
    const std::size_t tok_bytes = std::size_t(hidden) + std::size_t(groups) * sizeof(float);
    std::byte* base             = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride +
                                  sizeof(EpWireHeader);
    auto* dst_base              = reinterpret_cast<std::uint8_t*>(base) + std::size_t(u) * tok_bytes;
    auto* dst_scales            = reinterpret_cast<float*>(dst_base + hidden);
    const std::uint32_t warp    = threadIdx.x >> 5;
    const std::uint32_t lane    = threadIdx.x & 31;
    const std::uint32_t warps   = blockDim.x >> 5;
    for (std::uint32_t g = warp; g < groups; g += warps) {
        const std::uint32_t h0 = g * 128U;
        float vals[4]          = {0.0f, 0.0f, 0.0f, 0.0f};
        float amax             = 0.0f;
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
            const std::uint32_t h = h0 + lane * 4U + j;
            if (h < hidden) {
                vals[j] = __bfloat162float(src[h]);
                amax    = fmaxf(amax, fabsf(vals[j]));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
        const float scale = fmaxf(amax / 448.0f, 1e-12f);
        const float inv   = 1.0f / scale;
        if (lane == 0) dst_scales[g] = scale;
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
            const std::uint32_t h = h0 + lane * 4U + j;
            if (h < hidden) {
                dst_base[h] = static_cast<std::uint8_t>(
                    __nv_cvt_float_to_fp8(vals[j] * inv, __NV_SATFINITE, __NV_E4M3));
            }
        }
    }
}

__global__ void pack_routes_device_kernel(const std::int32_t* route_ids, const float* route_weights,
                                          const std::int32_t* owner_table,
                                          const std::int32_t* peer_token_index, EpDeviceMeta* meta,
                                          std::byte* send_buf, std::byte* recv_buf,
                                          std::size_t peer_stride, std::size_t tok_wire,
                                          std::uint32_t owned_begin, std::uint32_t owned_count,
                                          std::uint32_t top_k, std::uint32_t ep_rank) {
    const std::uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= owned_count * top_k) return;
    const std::uint32_t idx = gid / top_k;
    const std::uint32_t k   = gid % top_k;
    const std::uint32_t t   = owned_begin + idx;
    const std::int32_t e    = route_ids[std::size_t(t) * top_k + k];
    if (e < 0) return;
    const std::uint32_t p    = static_cast<std::uint32_t>(owner_table[e]);
    const std::uint32_t u    = static_cast<std::uint32_t>(peer_token_index[p * owned_count + idx]);
    const float w            = route_weights[std::size_t(t) * top_k + k];
    const std::uint32_t pos  = atomicAdd(&meta->peer_route_cursor[p], 1U);
    const std::size_t st_b   = align16_dev(std::size_t(meta->send_unique[p]) * tok_wire);
    std::byte* base          = ((p == ep_rank) ? recv_buf : send_buf) + std::size_t(p) * peer_stride +
                               sizeof(EpWireHeader) + st_b;
    reinterpret_cast<EpWireRoute*>(base)[pos] = EpWireRoute{u, e, w};
}

__global__ void finalize_recv_meta_kernel(const std::byte* recv_buf, std::size_t peer_stride,
                                          EpDeviceMeta* meta, std::uint32_t ep_size,
                                          std::uint32_t hidden, std::uint32_t recv_cap) {
    if (threadIdx.x != 0) return;
    std::uint32_t acc_u = 0U;
    std::uint32_t acc_r = 0U;
    for (std::uint32_t p = 0; p < ep_size; ++p) {
        std::uint32_t ru = 0U;
        std::uint32_t rr = 0U;
        if (meta->dispatch_recv_bytes[p] > 0U) {
            const auto* hdr =
                reinterpret_cast<const EpWireHeader*>(recv_buf + std::size_t(p) * peer_stride);
            ru = hdr->unique_count;
            rr = hdr->route_count;
        }
        meta->recv_unique[p]          = ru;
        meta->recv_routes[p]          = rr;
        meta->unique_offsets[p]       = acc_u;
        meta->route_offsets[p]        = acc_r;
        meta->combine_send_bytes[p]   = std::uint64_t(ru) * std::uint64_t(hidden) * 2U;
        meta->combine_send_offsets[p] = std::uint64_t(acc_u) * std::uint64_t(hidden) * 2U;
        meta->combine_recv_bytes[p]   =
            std::uint64_t(meta->send_unique[p]) * std::uint64_t(hidden) * 2U;
        acc_u += ru;
        acc_r += rr;
    }
    meta->unique_offsets[ep_size] = acc_u;
    meta->route_offsets[ep_size]  = acc_r;
    if (acc_u > recv_cap) __trap();
}

__device__ __forceinline__ std::uint32_t find_offset_peer(const std::uint32_t* offsets,
                                                          std::uint32_t ep_size,
                                                          std::uint32_t global_idx) {
    for (std::uint32_t p = 0; p < ep_size; ++p) {
        if (global_idx < offsets[p + 1]) return p;
    }
    return ep_size - 1U;
}

__global__ void unpack_routed_tokens_device_bf16_kernel(
    const std::byte* recv_buf, std::size_t peer_stride, const EpDeviceMeta* meta,
    std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k, std::uint32_t recv_cap,
    std::uint32_t* token_route_cursor, __nv_bfloat16* x_recv_bf16, std::int32_t* recv_route_ids,
    float* recv_route_weights) {
    const std::uint32_t g_u = blockIdx.x;
    if (g_u >= recv_cap) return;
    for (std::uint32_t k = threadIdx.x; k < top_k; k += blockDim.x) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = -1;
        recv_route_weights[std::size_t(g_u) * top_k + k] = 0.0f;
    }
    if (g_u >= meta->unique_offsets[ep_size]) return;
    if (threadIdx.x == 0) token_route_cursor[g_u] = 0U;
    const std::uint32_t p    = find_offset_peer(meta->unique_offsets, ep_size, g_u);
    const std::uint32_t u    = g_u - meta->unique_offsets[p];
    const std::byte* base    = recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader);
    const auto* src          = reinterpret_cast<const __nv_bfloat16*>(base) + std::size_t(u) * hidden;
    auto* dst                = x_recv_bf16 + std::size_t(g_u) * hidden;
    const std::uint32_t vecs = hidden / 8U;
    const auto* src_v        = reinterpret_cast<const uint4*>(src);
    auto* dst_v              = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) dst_v[i] = src_v[i];
    for (std::uint32_t h = vecs * 8U + threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
}

__global__ void unpack_routed_tokens_device_fp8_kernel(
    const std::byte* recv_buf, std::size_t peer_stride, const EpDeviceMeta* meta,
    std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k, std::uint32_t recv_cap,
    std::uint32_t* token_route_cursor, __nv_bfloat16* x_recv_bf16, std::int32_t* recv_route_ids,
    float* recv_route_weights) {
    const std::uint32_t g_u = blockIdx.x;
    if (g_u >= recv_cap) return;
    for (std::uint32_t k = threadIdx.x; k < top_k; k += blockDim.x) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = -1;
        recv_route_weights[std::size_t(g_u) * top_k + k] = 0.0f;
    }
    if (g_u >= meta->unique_offsets[ep_size]) return;
    if (threadIdx.x == 0) token_route_cursor[g_u] = 0U;
    const std::uint32_t p       = find_offset_peer(meta->unique_offsets, ep_size, g_u);
    const std::uint32_t u       = g_u - meta->unique_offsets[p];
    const std::uint32_t groups  = (hidden + 127U) / 128U;
    const std::size_t tok_bytes = std::size_t(hidden) + std::size_t(groups) * sizeof(float);
    const std::byte* base       = recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader);
    const auto* src_base        = reinterpret_cast<const std::uint8_t*>(base) + std::size_t(u) * tok_bytes;
    const auto* src_scales      = reinterpret_cast<const float*>(src_base + hidden);
    auto* dst                   = x_recv_bf16 + std::size_t(g_u) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        const float s = src_scales[h >> 7];
        const float v = __half2float(__nv_cvt_fp8_to_halfraw(src_base[h], __NV_E4M3)) * s;
        dst[h]        = __float2bfloat16_rn(v);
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
    const std::size_t rt_b = align16_dev(std::size_t(meta->recv_unique[p]) * tok_wire);
    const auto* routes = reinterpret_cast<const EpWireRoute*>(
        recv_buf + std::size_t(p) * peer_stride + sizeof(EpWireHeader) + rt_b);
    const auto rec          = routes[r];
    const std::uint32_t g_u = meta->unique_offsets[p] + rec.unique_u;
    const std::uint32_t k   = atomicAdd(&token_route_cursor[g_u], 1U);
    if (k < top_k) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = rec.expert;
        recv_route_weights[std::size_t(g_u) * top_k + k] = rec.weight;
    }
}

__global__ void combine_outputs_bf16_device_kernel(
    const __nv_bfloat16* shared_out, const float* shared_coeff,
    const __nv_bfloat16* local_partial_bf16, const EpDeviceMeta* meta, const std::byte* recv_buf,
    std::size_t peer_stride, const std::int32_t* peer_token_index, __nv_bfloat16* output,
    std::uint32_t hidden, std::uint32_t local_tokens, std::uint32_t owned_begin,
    std::uint32_t owned_count, std::uint32_t ep_rank, std::uint32_t ep_size, bool add_residual) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) return;
    const float sh_c              = shared_out ? (shared_coeff ? shared_coeff[t] : 1.0f) : 0.0f;
    const bool is_owned           = (t >= owned_begin && t < owned_begin + owned_count);
    const std::uint32_t idx       = is_owned ? (t - owned_begin) : 0U;
    const std::uint32_t loc_base  = meta->unique_offsets[ep_rank];
    const std::size_t base        = std::size_t(t) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = shared_out ? sh_c * __bfloat162float(shared_out[base + h]) : 0.0f;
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

} // namespace

void ep_prepare_dispatch_device(const void* x_bf16, const std::int32_t* route_ids,
                                const float* route_weights, const std::int32_t* owner_table,
                                std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                                void* send_buf, void* recv_buf, std::size_t peer_stride,
                                EpDeviceMeta* meta, std::uint32_t hidden,
                                std::uint32_t owned_begin, std::uint32_t owned_count,
                                std::uint32_t top_k, std::uint32_t ep_rank, std::uint32_t ep_size,
                                EpWireCompression compression, CudaExecutionView execution) {
    if (!ep_size || ep_size > kEpMaxPeers)
        throw std::invalid_argument("ep_prepare_dispatch_device: ep_size out of range");
    const auto stream        = execution.stream();
    const std::size_t tok_w  = ep_wire_token_bytes(hidden, compression);
    auto* send_b             = static_cast<std::byte*>(send_buf);
    auto* recv_b             = static_cast<std::byte*>(recv_buf);

    init_dispatch_meta_kernel<<<1, 32, 0, stream>>>(meta, ep_size);
    CUDA_CHECK(cudaGetLastError());
    if (owned_count > 0) {
        count_dispatch_device_kernel<<<(owned_count + 255U) / 256U, 256, 0, stream>>>(
            route_ids, owner_table, owned_begin, owned_count, top_k, ep_size, meta,
            peer_token_index, unique_to_token);
        CUDA_CHECK(cudaGetLastError());
    }
    finalize_dispatch_meta_kernel<<<1, 32, 0, stream>>>(meta, send_b, recv_b, peer_stride, tok_w,
                                                        ep_rank, ep_size);
    CUDA_CHECK(cudaGetLastError());
    if (owned_count > 0) {
        const dim3 tok_grid(owned_count, ep_size);
        if (compression == EpWireCompression::Fp8Group128) {
            pack_unique_device_fp8_kernel<<<tok_grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), unique_to_token, meta, send_b, recv_b,
                peer_stride, hidden, owned_count, ep_rank, ep_size);
        } else {
            pack_unique_device_bf16_kernel<<<tok_grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), unique_to_token, meta, send_b, recv_b,
                peer_stride, hidden, owned_count, ep_rank, ep_size);
        }
        CUDA_CHECK(cudaGetLastError());
        const std::uint32_t total_slots = owned_count * top_k;
        pack_routes_device_kernel<<<(total_slots + 255U) / 256U, 256, 0, stream>>>(
            route_ids, route_weights, owner_table, peer_token_index, meta, send_b, recv_b,
            peer_stride, tok_w, owned_begin, owned_count, top_k, ep_rank);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ep_unpack_recv_device(const void* recv_buf, std::size_t peer_stride, EpDeviceMeta* meta,
                           std::uint32_t ep_size, std::uint32_t hidden, std::uint32_t top_k,
                           std::uint32_t recv_cap, EpWireCompression compression,
                           std::uint32_t* token_route_cursor, void* x_recv_bf16,
                           std::int32_t* recv_route_ids, float* recv_route_weights,
                           CudaExecutionView execution) {
    if (!ep_size || ep_size > kEpMaxPeers)
        throw std::invalid_argument("ep_unpack_recv_device: ep_size out of range");
    const auto stream       = execution.stream();
    const std::size_t tok_w = ep_wire_token_bytes(hidden, compression);
    const auto* recv_b      = static_cast<const std::byte*>(recv_buf);

    finalize_recv_meta_kernel<<<1, 1, 0, stream>>>(recv_b, peer_stride, meta, ep_size, hidden,
                                                   recv_cap);
    CUDA_CHECK(cudaGetLastError());
    if (recv_cap == 0) return;
    if (compression == EpWireCompression::Fp8Group128) {
        unpack_routed_tokens_device_fp8_kernel<<<recv_cap, 256, 0, stream>>>(
            recv_b, peer_stride, meta, ep_size, hidden, top_k, recv_cap, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    } else {
        unpack_routed_tokens_device_bf16_kernel<<<recv_cap, 256, 0, stream>>>(
            recv_b, peer_stride, meta, ep_size, hidden, top_k, recv_cap, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    }
    CUDA_CHECK(cudaGetLastError());
    const std::uint32_t max_routes = recv_cap * top_k;
    if (max_routes > 0) {
        scatter_recv_routes_device_kernel<<<(max_routes + 255U) / 256U, 256, 0, stream>>>(
            recv_b, peer_stride, meta, tok_w, ep_size, top_k, token_route_cursor, recv_route_ids,
            recv_route_weights);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ep_combine_outputs_bf16_device(const void* shared_out_bf16, const float* shared_coeff,
                                    const void* local_partial_bf16, const EpDeviceMeta* meta,
                                    const void* recv_buf, std::size_t peer_stride,
                                    const std::int32_t* peer_token_index, void* output_bf16,
                                    std::uint32_t hidden, std::uint32_t local_tokens,
                                    std::uint32_t owned_begin, std::uint32_t owned_count,
                                    std::uint32_t ep_rank, std::uint32_t ep_size,
                                    MoeEpilogue epilogue, CudaExecutionView execution) {
    if (local_tokens == 0) return;
    combine_outputs_bf16_device_kernel<<<local_tokens, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(shared_out_bf16), shared_coeff,
        static_cast<const __nv_bfloat16*>(local_partial_bf16), meta,
        static_cast<const std::byte*>(recv_buf), peer_stride, peer_token_index,
        static_cast<__nv_bfloat16*>(output_bf16), hidden, local_tokens, owned_begin, owned_count,
        ep_rank, ep_size, epilogue == MoeEpilogue::AddResidual);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
