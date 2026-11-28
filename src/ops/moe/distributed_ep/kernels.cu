#include "ninfer/ops/moe_ep.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__global__ void count_dispatch_kernel(const std::int32_t* route_ids,
                                      const std::int32_t* owner_table, std::uint32_t owned_begin,
                                      std::uint32_t owned_count, std::uint32_t top_k,
                                      std::uint32_t ep_size, std::uint32_t* meta_local,
                                      std::int32_t* peer_token_index,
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
        atomicAdd(&meta_local[ep_size + p], 1U);
        std::int32_t& slot = peer_token_index[p * owned_count + idx];
        if (slot < 0) {
            const std::uint32_t u              = atomicAdd(&meta_local[p], 1U);
            slot                               = static_cast<std::int32_t>(u);
            unique_to_token[p * owned_count + u] = static_cast<std::int32_t>(t);
        }
    }
}

__global__ void pack_unique_bf16_kernel(const __nv_bfloat16* x_bf16,
                                        const std::int32_t* unique_to_token,
                                        EpPeerPackTable table, std::uint32_t hidden,
                                        std::uint32_t owned_count, std::uint32_t ep_size) {
    const std::uint32_t p = blockIdx.y;
    const std::uint32_t u = blockIdx.x;
    if (p >= ep_size || u >= table.send_unique[p]) return;
    const std::uint32_t t        = static_cast<std::uint32_t>(unique_to_token[p * owned_count + u]);
    const __nv_bfloat16* src     = x_bf16 + std::size_t(t) * hidden;
    auto* dst                    = static_cast<__nv_bfloat16*>(table.token_dst[p]) + std::size_t(u) * hidden;
    const std::uint32_t vec_cnt  = hidden / 8U;
    const auto* src_v            = reinterpret_cast<const uint4*>(src);
    auto* dst_v                  = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t i = threadIdx.x; i < vec_cnt; i += blockDim.x) dst_v[i] = src_v[i];
    for (std::uint32_t h = vec_cnt * 8U + threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
}

__global__ void pack_unique_fp8_kernel(const __nv_bfloat16* x_bf16,
                                       const std::int32_t* unique_to_token,
                                       EpPeerPackTable table, std::uint32_t hidden,
                                       std::uint32_t owned_count, std::uint32_t ep_size) {
    const std::uint32_t p = blockIdx.y;
    const std::uint32_t u = blockIdx.x;
    if (p >= ep_size || u >= table.send_unique[p]) return;
    const std::uint32_t t       = static_cast<std::uint32_t>(unique_to_token[p * owned_count + u]);
    const __nv_bfloat16* src    = x_bf16 + std::size_t(t) * hidden;
    const std::uint32_t groups  = (hidden + 127U) / 128U;
    const std::size_t tok_bytes = std::size_t(hidden) + std::size_t(groups) * sizeof(float);
    auto* dst_base              = static_cast<std::uint8_t*>(table.token_dst[p]) + std::size_t(u) * tok_bytes;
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

__global__ void pack_routes_kernel(const std::int32_t* route_ids, const float* route_weights,
                                   const std::int32_t* owner_table,
                                   const std::int32_t* peer_token_index,
                                   std::uint32_t* peer_route_cursor, EpPeerPackTable table,
                                   std::uint32_t owned_begin, std::uint32_t owned_count,
                                   std::uint32_t top_k) {
    const std::uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= owned_count * top_k) return;
    const std::uint32_t idx = gid / top_k;
    const std::uint32_t k   = gid % top_k;
    const std::uint32_t t   = owned_begin + idx;
    const std::int32_t e    = route_ids[std::size_t(t) * top_k + k];
    if (e < 0) return;
    const std::uint32_t p = static_cast<std::uint32_t>(owner_table[e]);
    const std::uint32_t u = static_cast<std::uint32_t>(peer_token_index[p * owned_count + idx]);
    const float w         = route_weights[std::size_t(t) * top_k + k];
    const std::uint32_t pos = atomicAdd(&peer_route_cursor[p], 1U);
    auto* dst               = static_cast<EpWireRoute*>(table.route_dst[p]);
    dst[pos]                = EpWireRoute{u, e, w};
}

__device__ __forceinline__ std::uint32_t find_route_peer(const EpPeerRecvTable& table,
                                                         std::uint32_t ep_size,
                                                         std::uint32_t global_r) {
    for (std::uint32_t p = 0; p < ep_size; ++p) {
        if (global_r < table.route_offsets[p + 1]) return p;
    }
    return ep_size - 1U;
}

__global__ void count_chunk_experts_kernel(EpPeerRecvTable table, std::uint32_t ep_size,
                                           std::uint32_t chunk_begin, std::uint32_t chunk_routes,
                                           std::int32_t* expert_counts) {
    const std::uint32_t local_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_i >= chunk_routes) return;
    const std::uint32_t g = chunk_begin + local_i;
    const std::uint32_t p = find_route_peer(table, ep_size, g);
    const std::uint32_t r = g - table.route_offsets[p];
    const auto* routes    = static_cast<const EpWireRoute*>(table.route_src[p]);
    atomicAdd(&expert_counts[routes[r].expert], 1);
}

__global__ void scan_experts_kernel(const std::int32_t* counts, std::int32_t* offsets,
                                    std::int32_t* cursors, std::uint32_t experts) {
    __shared__ std::int32_t warp_sums[32];
    const std::uint32_t tid  = threadIdx.x;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t warp = tid >> 5;
    const std::int32_t val   = tid < experts ? counts[tid] : 0;
    std::int32_t incl        = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const std::int32_t up = __shfl_up_sync(0xffffffffU, incl, d);
        if (lane >= static_cast<std::uint32_t>(d)) incl += up;
    }
    if (lane == 31U) warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        std::int32_t ws = lane < 32U ? warp_sums[lane] : 0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::int32_t up = __shfl_up_sync(0xffffffffU, ws, d);
            if (lane >= static_cast<std::uint32_t>(d)) ws += up;
        }
        warp_sums[lane] = ws;
    }
    __syncthreads();
    const std::int32_t base = warp > 0 ? warp_sums[warp - 1] : 0;
    const std::int32_t excl = base + incl - val;
    if (tid < experts) {
        offsets[tid] = excl;
        cursors[tid] = excl;
    }
    if (tid == experts - 1U) {
        offsets[experts] = base + incl;
    }
}

__global__ void scatter_chunk_routes_kernel(EpPeerRecvTable table, std::uint32_t ep_size,
                                            std::uint32_t chunk_begin, std::uint32_t chunk_routes,
                                            std::int32_t* expert_cursors,
                                            std::uint32_t* packed_dest_unique, float* packed_weight,
                                            std::uint32_t* packed_src_peer,
                                            std::uint32_t* packed_src_u) {
    const std::uint32_t local_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_i >= chunk_routes) return;
    const std::uint32_t g = chunk_begin + local_i;
    const std::uint32_t p = find_route_peer(table, ep_size, g);
    const std::uint32_t r = g - table.route_offsets[p];
    const auto rec        = static_cast<const EpWireRoute*>(table.route_src[p])[r];
    const std::uint32_t slot = static_cast<std::uint32_t>(atomicAdd(&expert_cursors[rec.expert], 1));
    packed_dest_unique[slot] = table.unique_offsets[p] + rec.unique_u;
    packed_weight[slot]      = rec.weight;
    packed_src_peer[slot]    = p;
    packed_src_u[slot]       = rec.unique_u;
}

__global__ void expand_packed_bf16_kernel(EpPeerRecvTable table, const std::uint32_t* src_peer,
                                          const std::uint32_t* src_u, __nv_bfloat16* x_packed,
                                          std::uint32_t hidden, std::uint32_t chunk_routes) {
    const std::uint32_t slot = blockIdx.x;
    if (slot >= chunk_routes) return;
    const std::uint32_t p    = src_peer[slot];
    const std::uint32_t u    = src_u[slot];
    const auto* src          = static_cast<const __nv_bfloat16*>(table.token_src[p]) + std::size_t(u) * hidden;
    auto* dst                = x_packed + std::size_t(slot) * hidden;
    const std::uint32_t vecs = hidden / 8U;
    const auto* src_v        = reinterpret_cast<const uint4*>(src);
    auto* dst_v              = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) dst_v[i] = src_v[i];
    for (std::uint32_t h = vecs * 8U + threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
}

__global__ void expand_packed_fp8_kernel(EpPeerRecvTable table, const std::uint32_t* src_peer,
                                         const std::uint32_t* src_u, __nv_bfloat16* x_packed,
                                         std::uint32_t hidden, std::uint32_t chunk_routes) {
    const std::uint32_t slot = blockIdx.x;
    if (slot >= chunk_routes) return;
    const std::uint32_t p       = src_peer[slot];
    const std::uint32_t u       = src_u[slot];
    const std::uint32_t groups  = (hidden + 127U) / 128U;
    const std::size_t tok_bytes = std::size_t(hidden) + std::size_t(groups) * sizeof(float);
    const auto* src_base        = static_cast<const std::uint8_t*>(table.token_src[p]) + std::size_t(u) * tok_bytes;
    const auto* src_scales      = reinterpret_cast<const float*>(src_base + hidden);
    auto* dst                   = x_packed + std::size_t(slot) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        const float s = src_scales[h >> 7];
        const float v = __half2float(__nv_cvt_fp8_to_halfraw(src_base[h], __NV_E4M3)) * s;
        dst[h]        = __float2bfloat16_rn(v);
    }
}

__global__ void accumulate_partial_kernel(const float* y_packed_fp32,
                                          const std::uint32_t* packed_dest_unique,
                                          const float* packed_weight, float* partial_sum_fp32,
                                          std::uint32_t hidden, std::uint32_t chunk_routes) {
    const std::uint32_t slot = blockIdx.x;
    if (slot >= chunk_routes) return;
    const std::uint32_t dst_u = packed_dest_unique[slot];
    const float w             = packed_weight[slot];
    const float* src          = y_packed_fp32 + std::size_t(slot) * hidden;
    float* dst                = partial_sum_fp32 + std::size_t(dst_u) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) atomicAdd(&dst[h], w * src[h]);
}

__global__ void cast_partial_bf16_kernel(const float* src_fp32, __nv_bfloat16* dst_bf16,
                                         std::size_t elements) {
    const std::size_t i = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 2U;
    if (i + 1 < elements) {
        const float2 v = *reinterpret_cast<const float2*>(src_fp32 + i);
        *reinterpret_cast<__nv_bfloat162*>(dst_bf16 + i) = __floats2bfloat162_rn(v.x, v.y);
    } else if (i < elements) {
        dst_bf16[i] = __float2bfloat16_rn(src_fp32[i]);
    }
}

__global__ void combine_outputs_kernel(const __nv_bfloat16* shared_out, const float* shared_coeff,
                                       const float* local_partial_fp32,
                                       std::uint32_t local_unique_base,
                                       EpPeerReturnTable ret_table,
                                       const std::int32_t* peer_token_index,
                                       __nv_bfloat16* output, std::uint32_t hidden,
                                       std::uint32_t local_tokens, std::uint32_t owned_begin,
                                       std::uint32_t owned_count, std::uint32_t ep_rank,
                                       std::uint32_t ep_size, bool add_residual) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) return;
    const float sh_c      = shared_out ? (shared_coeff ? shared_coeff[t] : 1.0f) : 0.0f;
    const bool is_owned   = (t >= owned_begin && t < owned_begin + owned_count);
    const std::uint32_t idx = is_owned ? (t - owned_begin) : 0U;
    const std::size_t base  = std::size_t(t) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = shared_out ? sh_c * __bfloat162float(shared_out[base + h]) : 0.0f;
        if (is_owned) {
            for (std::uint32_t p = 0; p < ep_size; ++p) {
                const std::int32_t u = peer_token_index[p * owned_count + idx];
                if (u < 0) continue;
                if (p == ep_rank) {
                    acc += local_partial_fp32[std::size_t(local_unique_base + u) * hidden + h];
                } else {
                    const auto* peer_buf = static_cast<const __nv_bfloat16*>(ret_table.recv_bf16[p]);
                    acc += __bfloat162float(peer_buf[std::size_t(u) * hidden + h]);
                }
            }
        }
        if (add_residual) acc += __bfloat162float(output[base + h]);
        output[base + h] = __float2bfloat16_rn(acc);
    }
}

__device__ __forceinline__ std::uint32_t find_unique_peer(const EpPeerRecvTable& table,
                                                          std::uint32_t ep_size,
                                                          std::uint32_t global_u) {
    for (std::uint32_t p = 0; p < ep_size; ++p) {
        if (global_u < table.unique_offsets[p + 1]) return p;
    }
    return ep_size - 1U;
}

__global__ void unpack_routed_tokens_bf16_kernel(EpPeerRecvTable table, std::uint32_t ep_size,
                                                 std::uint32_t hidden, std::uint32_t top_k,
                                                 std::uint32_t total_recv_u,
                                                 std::uint32_t* token_route_cursor,
                                                 __nv_bfloat16* x_recv_bf16,
                                                 std::int32_t* recv_route_ids,
                                                 float* recv_route_weights) {
    const std::uint32_t g_u = blockIdx.x;
    if (g_u >= total_recv_u) return;
    if (threadIdx.x == 0) token_route_cursor[g_u] = 0U;
    for (std::uint32_t k = threadIdx.x; k < top_k; k += blockDim.x) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = -1;
        recv_route_weights[std::size_t(g_u) * top_k + k] = 0.0f;
    }
    const std::uint32_t p    = find_unique_peer(table, ep_size, g_u);
    const std::uint32_t u    = g_u - table.unique_offsets[p];
    const auto* src          = static_cast<const __nv_bfloat16*>(table.token_src[p]) + std::size_t(u) * hidden;
    auto* dst                = x_recv_bf16 + std::size_t(g_u) * hidden;
    const std::uint32_t vecs = hidden / 8U;
    const auto* src_v        = reinterpret_cast<const uint4*>(src);
    auto* dst_v              = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) dst_v[i] = src_v[i];
    for (std::uint32_t h = vecs * 8U + threadIdx.x; h < hidden; h += blockDim.x) dst[h] = src[h];
}

__global__ void unpack_routed_tokens_fp8_kernel(EpPeerRecvTable table, std::uint32_t ep_size,
                                                std::uint32_t hidden, std::uint32_t top_k,
                                                std::uint32_t total_recv_u,
                                                std::uint32_t* token_route_cursor,
                                                __nv_bfloat16* x_recv_bf16,
                                                std::int32_t* recv_route_ids,
                                                float* recv_route_weights) {
    const std::uint32_t g_u = blockIdx.x;
    if (g_u >= total_recv_u) return;
    if (threadIdx.x == 0) token_route_cursor[g_u] = 0U;
    for (std::uint32_t k = threadIdx.x; k < top_k; k += blockDim.x) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = -1;
        recv_route_weights[std::size_t(g_u) * top_k + k] = 0.0f;
    }
    const std::uint32_t p       = find_unique_peer(table, ep_size, g_u);
    const std::uint32_t u       = g_u - table.unique_offsets[p];
    const std::uint32_t groups  = (hidden + 127U) / 128U;
    const std::size_t tok_bytes = std::size_t(hidden) + std::size_t(groups) * sizeof(float);
    const auto* src_base        = static_cast<const std::uint8_t*>(table.token_src[p]) + std::size_t(u) * tok_bytes;
    const auto* src_scales      = reinterpret_cast<const float*>(src_base + hidden);
    auto* dst                   = x_recv_bf16 + std::size_t(g_u) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        const float s = src_scales[h >> 7];
        const float v = __half2float(__nv_cvt_fp8_to_halfraw(src_base[h], __NV_E4M3)) * s;
        dst[h]        = __float2bfloat16_rn(v);
    }
}

__global__ void scatter_recv_routes_kernel(EpPeerRecvTable table, std::uint32_t ep_size,
                                           std::uint32_t top_k, std::uint32_t total_recv_r,
                                           std::uint32_t* token_route_cursor,
                                           std::int32_t* recv_route_ids,
                                           float* recv_route_weights) {
    const std::uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_recv_r) return;
    const std::uint32_t p   = find_route_peer(table, ep_size, g);
    const std::uint32_t r   = g - table.route_offsets[p];
    const auto rec          = static_cast<const EpWireRoute*>(table.route_src[p])[r];
    const std::uint32_t g_u = table.unique_offsets[p] + rec.unique_u;
    const std::uint32_t k   = atomicAdd(&token_route_cursor[g_u], 1U);
    if (k < top_k) {
        recv_route_ids[std::size_t(g_u) * top_k + k]     = rec.expert;
        recv_route_weights[std::size_t(g_u) * top_k + k] = rec.weight;
    }
}

__global__ void combine_outputs_bf16_kernel(const __nv_bfloat16* shared_out,
                                            const float* shared_coeff,
                                            const __nv_bfloat16* local_partial_bf16,
                                            std::uint32_t local_unique_base,
                                            EpPeerReturnTable ret_table,
                                            const std::int32_t* peer_token_index,
                                            __nv_bfloat16* output, std::uint32_t hidden,
                                            std::uint32_t local_tokens, std::uint32_t owned_begin,
                                            std::uint32_t owned_count, std::uint32_t ep_rank,
                                            std::uint32_t ep_size, bool add_residual) {
    const std::uint32_t t = blockIdx.x;
    if (t >= local_tokens) return;
    const float sh_c        = shared_out ? (shared_coeff ? shared_coeff[t] : 1.0f) : 0.0f;
    const bool is_owned     = (t >= owned_begin && t < owned_begin + owned_count);
    const std::uint32_t idx = is_owned ? (t - owned_begin) : 0U;
    const std::size_t base  = std::size_t(t) * hidden;
    for (std::uint32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = shared_out ? sh_c * __bfloat162float(shared_out[base + h]) : 0.0f;
        if (is_owned) {
            for (std::uint32_t p = 0; p < ep_size; ++p) {
                const std::int32_t u = peer_token_index[p * owned_count + idx];
                if (u < 0) continue;
                if (p == ep_rank) {
                    acc += __bfloat162float(
                        local_partial_bf16[std::size_t(local_unique_base + u) * hidden + h]);
                } else {
                    const auto* peer_buf = static_cast<const __nv_bfloat16*>(ret_table.recv_bf16[p]);
                    acc += __bfloat162float(peer_buf[std::size_t(u) * hidden + h]);
                }
            }
        }
        if (add_residual) acc += __bfloat162float(output[base + h]);
        output[base + h] = __float2bfloat16_rn(acc);
    }
}

} // namespace

void ep_count_dispatch(const std::int32_t* route_ids, const std::int32_t* owner_table,
                       std::uint32_t owned_begin, std::uint32_t owned_count, std::uint32_t top_k,
                       std::uint32_t ep_size, std::uint32_t* meta_local,
                       std::int32_t* peer_token_index, std::int32_t* unique_to_token,
                       CudaExecutionView execution) {
    if (!ep_size || ep_size > kEpMaxPeers)
        throw std::invalid_argument("ep_count_dispatch: ep_size out of range");
    CUDA_CHECK(cudaMemsetAsync(meta_local, 0, std::size_t(2U) * ep_size * sizeof(std::uint32_t),
                               execution.stream()));
    if (owned_count == 0) return;
    const std::uint32_t blocks = (owned_count + 255U) / 256U;
    count_dispatch_kernel<<<blocks, 256, 0, execution.stream()>>>(
        route_ids, owner_table, owned_begin, owned_count, top_k, ep_size, meta_local,
        peer_token_index, unique_to_token);
    CUDA_CHECK(cudaGetLastError());
}

void ep_pack_dispatch(const void* x_bf16, const std::int32_t* route_ids,
                      const float* route_weights, const std::int32_t* owner_table,
                      const std::int32_t* peer_token_index, const std::int32_t* unique_to_token,
                      std::uint32_t* peer_route_cursor, const EpPeerPackTable& table,
                      std::uint32_t hidden, std::uint32_t owned_begin, std::uint32_t owned_count,
                      std::uint32_t top_k, std::uint32_t ep_size, EpWireCompression compression,
                      CudaExecutionView execution) {
    if (owned_count == 0) return;
    std::uint32_t max_u = 0;
    for (std::uint32_t p = 0; p < ep_size; ++p)
        if (table.send_unique[p] > max_u) max_u = table.send_unique[p];
    if (max_u == 0) return;
    CUDA_CHECK(
        cudaMemsetAsync(peer_route_cursor, 0, ep_size * sizeof(std::uint32_t), execution.stream()));
    const dim3 tok_grid(max_u, ep_size);
    if (compression == EpWireCompression::Fp8Group128) {
        pack_unique_fp8_kernel<<<tok_grid, 256, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), unique_to_token, table, hidden, owned_count,
            ep_size);
    } else {
        pack_unique_bf16_kernel<<<tok_grid, 256, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), unique_to_token, table, hidden, owned_count,
            ep_size);
    }
    CUDA_CHECK(cudaGetLastError());
    const std::uint32_t total_slots = owned_count * top_k;
    pack_routes_kernel<<<(total_slots + 255U) / 256U, 256, 0, execution.stream()>>>(
        route_ids, route_weights, owner_table, peer_token_index, peer_route_cursor, table,
        owned_begin, owned_count, top_k);
    CUDA_CHECK(cudaGetLastError());
}

void ep_unpack_group_chunk(const EpPeerRecvTable& table, std::uint32_t ep_size,
                           std::uint32_t hidden, std::uint32_t experts,
                           std::uint32_t chunk_begin, std::uint32_t chunk_routes,
                           EpWireCompression compression, std::int32_t* expert_counts,
                           std::int32_t* expert_offsets, std::int32_t* expert_cursors,
                           std::uint32_t* packed_dest_unique, float* packed_weight,
                           std::uint32_t* packed_src_peer, std::uint32_t* packed_src_u,
                           void* x_packed_bf16, CudaExecutionView execution) {
    if (chunk_routes == 0) return;
    if (!experts || experts > 1024U)
        throw std::invalid_argument("ep_unpack_group_chunk: experts must be in [1, 1024]");
    const auto stream = execution.stream();
    CUDA_CHECK(cudaMemsetAsync(expert_counts, 0, experts * sizeof(std::int32_t), stream));
    const std::uint32_t blocks = (chunk_routes + 255U) / 256U;
    count_chunk_experts_kernel<<<blocks, 256, 0, stream>>>(table, ep_size, chunk_begin,
                                                           chunk_routes, expert_counts);
    CUDA_CHECK(cudaGetLastError());
    const std::uint32_t scan_threads = ((experts + 31U) / 32U) * 32U;
    scan_experts_kernel<<<1, scan_threads, 0, stream>>>(expert_counts, expert_offsets,
                                                        expert_cursors, experts);
    CUDA_CHECK(cudaGetLastError());
    scatter_chunk_routes_kernel<<<blocks, 256, 0, stream>>>(
        table, ep_size, chunk_begin, chunk_routes, expert_cursors, packed_dest_unique,
        packed_weight, packed_src_peer, packed_src_u);
    CUDA_CHECK(cudaGetLastError());
    if (compression == EpWireCompression::Fp8Group128) {
        expand_packed_fp8_kernel<<<chunk_routes, 256, 0, stream>>>(
            table, packed_src_peer, packed_src_u, static_cast<__nv_bfloat16*>(x_packed_bf16),
            hidden, chunk_routes);
    } else {
        expand_packed_bf16_kernel<<<chunk_routes, 256, 0, stream>>>(
            table, packed_src_peer, packed_src_u, static_cast<__nv_bfloat16*>(x_packed_bf16),
            hidden, chunk_routes);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ep_accumulate_partial(const float* y_packed_fp32, const std::uint32_t* packed_dest_unique,
                           const float* packed_weight, float* partial_sum_fp32,
                           std::uint32_t hidden, std::uint32_t chunk_routes,
                           CudaExecutionView execution) {
    if (chunk_routes == 0) return;
    accumulate_partial_kernel<<<chunk_routes, 256, 0, execution.stream()>>>(
        y_packed_fp32, packed_dest_unique, packed_weight, partial_sum_fp32, hidden, chunk_routes);
    CUDA_CHECK(cudaGetLastError());
}

void ep_cast_partial_bf16(const float* src_fp32, void* dst_bf16, std::uint32_t hidden,
                          std::uint32_t count, CudaExecutionView execution) {
    if (count == 0) return;
    const std::size_t elements = std::size_t(count) * hidden;
    const std::size_t pairs    = (elements + 1U) / 2U;
    cast_partial_bf16_kernel<<<static_cast<unsigned>((pairs + 255U) / 256U), 256, 0,
                               execution.stream()>>>(src_fp32, static_cast<__nv_bfloat16*>(dst_bf16),
                                                     elements);
    CUDA_CHECK(cudaGetLastError());
}

void ep_combine_outputs(const void* shared_out_bf16, const float* shared_coeff,
                        const float* local_partial_fp32, std::uint32_t local_unique_base,
                        const EpPeerReturnTable& ret_table, const std::int32_t* peer_token_index,
                        void* output_bf16, std::uint32_t hidden, std::uint32_t local_tokens,
                        std::uint32_t owned_begin, std::uint32_t owned_count,
                        std::uint32_t ep_rank, std::uint32_t ep_size, MoeEpilogue epilogue,
                        CudaExecutionView execution) {
    if (local_tokens == 0) return;
    combine_outputs_kernel<<<local_tokens, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(shared_out_bf16), shared_coeff, local_partial_fp32,
        local_unique_base, ret_table, peer_token_index, static_cast<__nv_bfloat16*>(output_bf16),
        hidden, local_tokens, owned_begin, owned_count, ep_rank, ep_size,
        epilogue == MoeEpilogue::AddResidual);
    CUDA_CHECK(cudaGetLastError());
}

void ep_unpack_routed_tokens(const EpPeerRecvTable& table, std::uint32_t ep_size,
                             std::uint32_t hidden, std::uint32_t top_k,
                             std::uint32_t total_recv_u, std::uint32_t total_recv_r,
                             EpWireCompression compression, std::uint32_t* token_route_cursor,
                             void* x_recv_bf16, std::int32_t* recv_route_ids,
                             float* recv_route_weights, CudaExecutionView execution) {
    if (total_recv_u == 0) return;
    const auto stream = execution.stream();
    if (compression == EpWireCompression::Fp8Group128) {
        unpack_routed_tokens_fp8_kernel<<<total_recv_u, 256, 0, stream>>>(
            table, ep_size, hidden, top_k, total_recv_u, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    } else {
        unpack_routed_tokens_bf16_kernel<<<total_recv_u, 256, 0, stream>>>(
            table, ep_size, hidden, top_k, total_recv_u, token_route_cursor,
            static_cast<__nv_bfloat16*>(x_recv_bf16), recv_route_ids, recv_route_weights);
    }
    CUDA_CHECK(cudaGetLastError());
    if (total_recv_r > 0) {
        scatter_recv_routes_kernel<<<(total_recv_r + 255U) / 256U, 256, 0, stream>>>(
            table, ep_size, top_k, total_recv_r, token_route_cursor, recv_route_ids,
            recv_route_weights);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ep_combine_outputs_bf16(const void* shared_out_bf16, const float* shared_coeff,
                             const void* local_partial_bf16, std::uint32_t local_unique_base,
                             const EpPeerReturnTable& ret_table,
                             const std::int32_t* peer_token_index, void* output_bf16,
                             std::uint32_t hidden, std::uint32_t local_tokens,
                             std::uint32_t owned_begin, std::uint32_t owned_count,
                             std::uint32_t ep_rank, std::uint32_t ep_size, MoeEpilogue epilogue,
                             CudaExecutionView execution) {
    if (local_tokens == 0) return;
    combine_outputs_bf16_kernel<<<local_tokens, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(shared_out_bf16), shared_coeff,
        static_cast<const __nv_bfloat16*>(local_partial_bf16), local_unique_base, ret_table,
        peer_token_index, static_cast<__nv_bfloat16*>(output_bf16), hidden, local_tokens,
        owned_begin, owned_count, ep_rank, ep_size, epilogue == MoeEpilogue::AddResidual);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
