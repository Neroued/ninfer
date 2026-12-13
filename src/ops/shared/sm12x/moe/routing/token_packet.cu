#include "cuda_bridge.h"
#include "shared/sm12x/moe/routing/launch.h"

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_fp8.h>

namespace ninfer::ops::sm12x::moe {
namespace {

__global__ void pack_token_packet_kernel(const __nv_bfloat16* __restrict__ x,
                                         const std::int32_t* __restrict__ route_ids,
                                         const float* __restrict__ route_weights,
                                         std::int32_t tokens, std::int32_t hidden,
                                         std::int32_t top_k, common::MoeTokenPacketLayout layout,
                                         float nvfp4_input_scale, DeviceValidity validity,
                                         std::byte* __restrict__ out_packets) {
    const std::int32_t t = blockIdx.x;
    if (t >= tokens) { return; }
    const int tid = threadIdx.x;
    std::byte* pkt = out_packets + static_cast<std::size_t>(t) * layout.bytes_per_token;
    const __nv_bfloat16* xt = x + static_cast<std::int64_t>(t) * hidden;
    const bool valid        = validity.is_valid(t, tokens);

    // 1. Pack routes (ids = -1, weights = 0 for inactive tokens)
    auto* w_dst  = reinterpret_cast<float*>(pkt + layout.weight_offset);
    auto* id_dst = reinterpret_cast<std::int32_t*>(pkt + layout.id_offset);
    for (int k = tid; k < top_k; k += blockDim.x) {
        if (valid) {
            w_dst[k]  = route_weights[static_cast<std::int64_t>(t) * top_k + k];
            id_dst[k] = route_ids[static_cast<std::int64_t>(t) * top_k + k];
        } else {
            w_dst[k]  = 0.0F;
            id_dst[k] = -1;
        }
    }

    // 2. Pack activation payload according to opaque layout tag
    std::size_t act_written   = 0;
    std::size_t scale_written = 0;
    if (layout.tag == common::kMoePacketTagBf16) {
        auto* dst4       = reinterpret_cast<uint4*>(pkt + layout.act_offset);
        const auto* src4 = reinterpret_cast<const uint4*>(xt);
        const int vecs   = hidden / 8;
        for (int i = tid; i < vecs; i += blockDim.x) {
            dst4[i] = valid ? src4[i] : make_uint4(0, 0, 0, 0);
        }
        act_written = static_cast<std::size_t>(vecs) * sizeof(uint4);
    } else if (layout.tag == common::kMoePacketTagFp8Group128) {
        // 1 warp per 128-element group (4 elements per lane)
        auto* q_dst       = reinterpret_cast<std::uint8_t*>(pkt + layout.act_offset);
        auto* s_dst       = reinterpret_cast<float*>(pkt + layout.scale_offset);
        const int groups  = hidden / 128;
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        const int nwarps  = blockDim.x >> 5;
        for (int g = warp; g < groups; g += nwarps) {
            const int base = g * 128 + lane * 4;
            float vals[4]  = {0.0F, 0.0F, 0.0F, 0.0F};
            if (valid) {
                const uint2 raw = common::load_vec<uint2>(xt + base);
                const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                vals[0]         = f0.x;
                vals[1]         = f0.y;
                vals[2]         = f1.x;
                vals[3]         = f1.y;
            }
            float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                               fmaxf(fabsf(vals[2]), fabsf(vals[3])));
            amax       = common::warp_max(amax);
            const float scale = amax > 0.0F ? (amax / 448.0F) : 1.0F;
            const float inv   = amax > 0.0F ? (448.0F / amax) : 0.0F;
            if (lane == 0) { s_dst[g] = scale; }
            std::uint8_t b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j] = __nv_cvt_float_to_fp8(vals[j] * inv, __NV_SATFINITE, __NV_E4M3);
            }
            *reinterpret_cast<std::uint32_t*>(q_dst + base) =
                static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
                (static_cast<std::uint32_t>(b[2]) << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
        }
        act_written   = static_cast<std::size_t>(groups) * 128U;
        scale_written = static_cast<std::size_t>(groups) * sizeof(float);
    } else if (layout.tag == common::kMoePacketTagMxfp8) {
        // 1 thread per 32-element MXFP8 group
        auto* q_dst      = reinterpret_cast<std::uint8_t*>(pkt + layout.act_offset);
        auto* s_dst      = reinterpret_cast<std::uint8_t*>(pkt + layout.scale_offset);
        const int groups = hidden / 32;
        for (int g = tid; g < groups; g += blockDim.x) {
            const int base = g * 32;
            float vals[32];
            float amax = 0.0F;
            if (valid) {
#pragma unroll
                for (int j = 0; j < 32; j += 4) {
                    const uint2 raw = common::load_vec<uint2>(xt + base + j);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    vals[j + 0]     = f0.x;
                    vals[j + 1]     = f0.y;
                    vals[j + 2]     = f1.x;
                    vals[j + 3]     = f1.y;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) { vals[j] = 0.0F; }
            }
            const auto qs          = common::fp8_ue8m0_scale(amax);
            s_dst[g]               = qs.scale;
            const float inv        = qs.inverse_scale;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                q_dst[base + j] = __nv_cvt_float_to_fp8(vals[j] * inv, __NV_SATFINITE, __NV_E4M3);
            }
        }
        act_written   = static_cast<std::size_t>(groups) * 32U;
        scale_written = static_cast<std::size_t>(groups);
    } else if (layout.tag == common::kMoePacketTagNvfp4) {
        auto* q_dst      = reinterpret_cast<std::uint8_t*>(pkt + layout.act_offset);
        auto* s_dst      = reinterpret_cast<std::uint8_t*>(pkt + layout.scale_offset);
        const int groups = hidden / 16;
        for (int g = tid; g < groups; g += blockDim.x) {
            if (valid) {
                const auto q = common::quantize_nvfp4_k16(xt + g * 16, nvfp4_input_scale);
                *reinterpret_cast<uint2*>(q_dst + g * 8) = make_uint2(q.codes_lo, q.codes_hi);
                s_dst[g]                                 = q.scale;
            } else {
                *reinterpret_cast<uint2*>(q_dst + g * 8) = make_uint2(0, 0);
                s_dst[g]                                 = 0;
            }
        }
        act_written   = static_cast<std::size_t>(groups) * 8U;
        scale_written = static_cast<std::size_t>(groups);
    }

    // 3. Zero alignment padding so whole-packet AllGather never reads uninitialized bytes.
    for (std::size_t b = act_written + static_cast<std::size_t>(tid); b < layout.act_bytes;
         b += blockDim.x) {
        pkt[layout.act_offset + b] = std::byte{0};
    }
    for (std::size_t b = scale_written + static_cast<std::size_t>(tid); b < layout.scale_bytes;
         b += blockDim.x) {
        pkt[layout.scale_offset + b] = std::byte{0};
    }
    const std::size_t tail_begin =
        layout.id_offset + static_cast<std::size_t>(top_k) * sizeof(std::int32_t);
    for (std::size_t b = tail_begin + static_cast<std::size_t>(tid); b < layout.bytes_per_token;
         b += blockDim.x) {
        pkt[b] = std::byte{0};
    }
}

__global__ void unpack_token_packet_kernel(const std::byte* __restrict__ packets,
                                           std::int32_t tokens, std::int32_t hidden,
                                           std::int32_t top_k, common::MoeTokenPacketLayout layout,
                                           float nvfp4_input_scale,
                                           std::int32_t* __restrict__ out_ids,
                                           float* __restrict__ out_weights,
                                           __nv_bfloat16* __restrict__ out_x_bf16,
                                           std::uint8_t* __restrict__ out_qcodes,
                                           void* __restrict__ out_qscales) {
    const std::int32_t t = blockIdx.x;
    if (t >= tokens) { return; }
    const int tid          = threadIdx.x;
    const std::byte* pkt   = packets + static_cast<std::size_t>(t) * layout.bytes_per_token;

    if (out_ids && out_weights) {
        const auto* w_src  = reinterpret_cast<const float*>(pkt + layout.weight_offset);
        const auto* id_src = reinterpret_cast<const std::int32_t*>(pkt + layout.id_offset);
        for (int k = tid; k < top_k; k += blockDim.x) {
            out_weights[static_cast<std::int64_t>(t) * top_k + k] = w_src[k];
            out_ids[static_cast<std::int64_t>(t) * top_k + k]     = id_src[k];
        }
    }

    if (layout.tag == common::kMoePacketTagBf16) {
        if (out_x_bf16) {
            const auto* src4 = reinterpret_cast<const uint4*>(pkt + layout.act_offset);
            auto* dst4       = reinterpret_cast<uint4*>(out_x_bf16 + static_cast<std::int64_t>(t) * hidden);
            for (int i = tid; i < hidden / 8; i += blockDim.x) { dst4[i] = src4[i]; }
        }
    } else if (layout.tag == common::kMoePacketTagFp8Group128) {
        const auto* q_src = reinterpret_cast<const std::uint8_t*>(pkt + layout.act_offset);
        const auto* s_src = reinterpret_cast<const float*>(pkt + layout.scale_offset);
        if (out_qcodes && out_qscales) {
            const int vecs = hidden / 16;
            const auto* src4 = reinterpret_cast<const uint4*>(q_src);
            auto* dst4 = reinterpret_cast<uint4*>(out_qcodes + static_cast<std::int64_t>(t) * hidden);
            for (int i = tid; i < vecs; i += blockDim.x) { dst4[i] = src4[i]; }
            const int grps = hidden / 128;
            auto* sd       = static_cast<float*>(out_qscales) + static_cast<std::int64_t>(t) * grps;
            for (int g = tid; g < grps; g += blockDim.x) { sd[g] = s_src[g]; }
        }
        if (out_x_bf16) {
            __nv_bfloat16* dst = out_x_bf16 + static_cast<std::int64_t>(t) * hidden;
            for (int i = tid * 2; i < hidden; i += blockDim.x * 2) {
                const float s   = s_src[i >> 7];
                const float v0  = common::decode_e4m3(q_src[i]) * s;
                const float v1  = common::decode_e4m3(q_src[i + 1]) * s;
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<unsigned*>(dst + i) = *reinterpret_cast<const unsigned*>(&p);
            }
        }
    } else if (layout.tag == common::kMoePacketTagMxfp8) {
        const auto* q_src = reinterpret_cast<const std::uint8_t*>(pkt + layout.act_offset);
        const auto* s_src = reinterpret_cast<const std::uint8_t*>(pkt + layout.scale_offset);
        if (out_qcodes && out_qscales) {
            const int vecs   = hidden / 16;
            const auto* src4 = reinterpret_cast<const uint4*>(q_src);
            auto* dst4 = reinterpret_cast<uint4*>(out_qcodes + static_cast<std::int64_t>(t) * hidden);
            for (int i = tid; i < vecs; i += blockDim.x) { dst4[i] = src4[i]; }
            const int grps = hidden / 32;
            auto* sd = static_cast<std::uint8_t*>(out_qscales) + static_cast<std::int64_t>(t) * grps;
            for (int g = tid; g < grps; g += blockDim.x) { sd[g] = s_src[g]; }
        }
        if (out_x_bf16) {
            __nv_bfloat16* dst = out_x_bf16 + static_cast<std::int64_t>(t) * hidden;
            for (int i = tid * 2; i < hidden; i += blockDim.x * 2) {
                const float s   = common::ue8m0_to_float(s_src[i >> 5]);
                const float v0  = common::decode_e4m3(q_src[i]) * s;
                const float v1  = common::decode_e4m3(q_src[i + 1]) * s;
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<unsigned*>(dst + i) = *reinterpret_cast<const unsigned*>(&p);
            }
        }
    } else if (layout.tag == common::kMoePacketTagNvfp4) {
        const auto* q_src = reinterpret_cast<const std::uint8_t*>(pkt + layout.act_offset);
        const auto* s_src = reinterpret_cast<const std::uint8_t*>(pkt + layout.scale_offset);
        if (out_qcodes && out_qscales) {
            const int vecs   = (hidden / 2) / 16;
            const auto* src4 = reinterpret_cast<const uint4*>(q_src);
            auto* dst4 =
                reinterpret_cast<uint4*>(out_qcodes + static_cast<std::int64_t>(t) * (hidden / 2));
            for (int i = tid; i < vecs; i += blockDim.x) { dst4[i] = src4[i]; }
            const int grps = hidden / 16;
            auto* sd = static_cast<std::uint8_t*>(out_qscales) + static_cast<std::int64_t>(t) * grps;
            for (int g = tid; g < grps; g += blockDim.x) { sd[g] = s_src[g]; }
        }
        if (out_x_bf16) {
            __nv_bfloat16* dst  = out_x_bf16 + static_cast<std::int64_t>(t) * hidden;
            const float inv_div = 1.0F / (nvfp4_input_scale > 0.0F ? nvfp4_input_scale : 1.0F);
            for (int i = tid * 2; i < hidden; i += blockDim.x * 2) {
                const float s          = common::decode_e4m3(s_src[i >> 4]) * inv_div;
                const float2 v         = common::decode_nvfp4_e2m1x2(q_src[i >> 1]);
                const __nv_bfloat162 p = __floats2bfloat162_rn(v.x * s, v.y * s);
                *reinterpret_cast<unsigned*>(dst + i) = *reinterpret_cast<const unsigned*>(&p);
            }
        }
    }
}

} // namespace

void launch_pack_token_packet(const __nv_bfloat16* x, const std::int32_t* route_ids,
                              const float* route_weights, std::int32_t tokens,
                              std::int32_t hidden, std::int32_t top_k,
                              const common::MoeTokenPacketLayout& layout,
                              float nvfp4_input_scale, DeviceValidity validity,
                              std::byte* out_packets, cudaStream_t stream) {
    pack_token_packet_kernel<<<tokens, 256, 0, stream>>>(
        x, route_ids, route_weights, tokens, hidden, top_k, layout, nvfp4_input_scale, validity,
        out_packets);
    CUDA_CHECK(cudaGetLastError());
}

void launch_unpack_token_packet(const std::byte* packets, std::int32_t tokens,
                                std::int32_t hidden, std::int32_t top_k,
                                const common::MoeTokenPacketLayout& layout,
                                float nvfp4_input_scale, std::int32_t* out_ids,
                                float* out_weights, __nv_bfloat16* out_x_bf16,
                                std::uint8_t* out_qcodes, void* out_qscales,
                                cudaStream_t stream) {
    unpack_token_packet_kernel<<<tokens, 256, 0, stream>>>(
        packets, tokens, hidden, top_k, layout, nvfp4_input_scale, out_ids, out_weights,
        out_x_bf16, out_qcodes, out_qscales);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
