#pragma once

#include "cuda_bridge.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/activation_packet.h"
#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::cuda_detail {

// Exact match to sm12x/linear/nvfp4/nvfp4_a4_quantize.cu
template <int BlockTokens>
__device__ __forceinline__ std::int64_t nvfp4_tiled_scale_offset(int token, int group,
                                                                 int groups_per_row) {
    constexpr int kGroupsPerTile = 16;
    const int tiles_per_plane    = groups_per_row / kGroupsPerTile;
    const int token_tile         = token / BlockTokens;
    const int group_tile         = group / kGroupsPerTile;
    const int tile               = token_tile * tiles_per_plane + group_tile;
    return static_cast<std::int64_t>(tile) * BlockTokens * kGroupsPerTile +
           static_cast<std::int64_t>(token - token_tile * BlockTokens) * kGroupsPerTile +
           (group - group_tile * kGroupsPerTile);
}

struct BoundPacketTarget {
    std::uint32_t runtime_kind = common::kPktTagBf16Alias;
    float nvfp4_input_scale    = 1.0F;
    std::uint8_t* codes        = nullptr;
    void* scales               = nullptr; // float* for FP8_ROW/FP8_BLOCK; uint8_t* for MXFP8/NVFP4
    __nv_bfloat16* bf16_out    = nullptr;
    std::int32_t padded_tokens = 0;
};

inline BoundPacketTarget bind_fused_packet_target(const ActivationPacketPlan& plan,
                                                  ActivationPacket& out_packet, std::int32_t k,
                                                  std::int32_t tokens, bool force_write_bf16,
                                                  std::int32_t exec_device, const char* op_name) {
    if (k <= 0 || tokens <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": k and tokens must be > 0");
    }
    const std::uint32_t plan_kind = common::packet_tag_kind(plan.opaque_encoding_tag);
    std::uint32_t rt_kind         = plan_kind;
    float nvfp4_scale             = 1.0F;
    if (cuda_detail::is_nvfp4_packet_kind(plan_kind)) {
        if ((k % 64) != 0) {
            throw std::invalid_argument(std::string(op_name) + ": NVFP4 packet requires K % 64 == 0");
        }
        rt_kind     = cuda_detail::resolve_runtime_nvfp4_packet_kind(plan_kind, tokens, k);
        nvfp4_scale = common::packet_tag_scale(plan.opaque_encoding_tag);
    } else if (plan_kind == common::kPktTagFp8RowA8 || plan_kind == common::kPktTagMxfp8A8) {
        if ((k % 32) != 0) {
            throw std::invalid_argument(std::string(op_name) + ": FP8/MXFP8 packet requires K % 32 == 0");
        }
    } else if (plan_kind == common::kPktTagFp8BlockA8) {
        if ((k % 128) != 0) {
            throw std::invalid_argument(std::string(op_name) + ": FP8_BLOCK packet requires K % 128 == 0");
        }
    }

    const bool is_bf16_only =
        (rt_kind == common::kPktTagBf16Alias || rt_kind == common::kPktTagBf16Copy);
    const bool need_bf16 = is_bf16_only || plan.requires_bf16 || force_write_bf16;
    const auto sub       = cuda_detail::compute_cuda_packet_subbuffers(rt_kind, tokens, k);
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) * 2ULL;

    BoundPacketTarget target{};
    target.runtime_kind      = rt_kind;
    target.nvfp4_input_scale = nvfp4_scale;
    target.padded_tokens     = sub.padded_tokens;

    if (!is_bf16_only) {
        if (!out_packet.opaque_storage.data || !is_device_memory(out_packet.opaque_storage.kind) ||
            (exec_device >= 0 && out_packet.opaque_storage.device_id != exec_device) ||
            out_packet.opaque_storage.bytes < sub.quant_bytes) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": insufficient or invalid opaque_storage for packet");
        }
        target.codes  = reinterpret_cast<std::uint8_t*>(out_packet.opaque_storage.data);
        target.scales = out_packet.opaque_storage.subspan(sub.scale_offset, sub.scale_bytes).data;
    }

    if (need_bf16) {
        if (out_packet.bf16_view.data != nullptr) {
            if (out_packet.bf16_view.dtype != DType::BF16 || !out_packet.bf16_view.is_contiguous() ||
                out_packet.bf16_view.ne[0] != k || out_packet.bf16_view.ne[1] != tokens ||
                out_packet.bf16_view.ne[2] != 1 || out_packet.bf16_view.ne[3] != 1 ||
                !is_device_memory(out_packet.bf16_view.memory_kind) ||
                (exec_device >= 0 && out_packet.bf16_view.device_id != exec_device)) {
                throw std::invalid_argument(std::string(op_name) + ": invalid pre-bound bf16_view");
            }
            target.bf16_out = static_cast<__nv_bfloat16*>(out_packet.bf16_view.data);
        } else if (out_packet.opaque_storage.data != nullptr &&
                   is_device_memory(out_packet.opaque_storage.kind) &&
                   (exec_device < 0 || out_packet.opaque_storage.device_id == exec_device) &&
                   out_packet.opaque_storage.bytes >= sub.quant_bytes + bf16_bytes) {
            auto bf16_span       = out_packet.opaque_storage.subspan(sub.quant_bytes, bf16_bytes);
            out_packet.bf16_view = Tensor(bf16_span, DType::BF16, {k, tokens});
            target.bf16_out      = reinterpret_cast<__nv_bfloat16*>(bf16_span.data);
        } else {
            throw std::invalid_argument(
                std::string(op_name) +
                ": BF16 output required by plan/options, but bf16_view is empty and opaque_storage lacks BF16 room");
        }
    } else {
        out_packet.bf16_view = Tensor{};
    }

    out_packet.k                   = k;
    out_packet.tokens              = tokens;
    out_packet.opaque_encoding_tag = cuda_detail::is_nvfp4_packet_kind(rt_kind)
                                         ? common::encode_packet_tag(rt_kind, nvfp4_scale)
                                         : common::encode_packet_tag(rt_kind);
    return target;
}

// Quantize a 16-element FP32 group already in registers into Nvfp4QuantizedK16.
__device__ __forceinline__ common::Nvfp4QuantizedK16
quantize_nvfp4_k16_regs(const float (&vals)[16], float input_scale) {
    float max_abs = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i) { max_abs = fmaxf(max_abs, fabsf(vals[i])); }
    common::Nvfp4QuantizedK16 result{};
    result.scale = common::nvfp4_activation_scale(max_abs, input_scale);
    if (result.scale == 0) { return result; }
    const float decoded = common::decode_e4m3(result.scale);
    float2 pairs[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        pairs[p] = common::nvfp4_activation_values(make_float2(vals[2 * p], vals[2 * p + 1]),
                                                   input_scale, decoded);
    }
    common::pack_nvfp4_e2m1x16(pairs, result.codes_lo, result.codes_hi);
    return result;
}

template <int TileTokens>
__global__ void zero_nvfp4_pad_scales_kernel(std::uint8_t* __restrict__ scales, int tokens,
                                             int padded_tokens, int groups_per_row) {
    const std::int64_t pad_rows = static_cast<std::int64_t>(padded_tokens - tokens);
    const std::int64_t total    = pad_rows * groups_per_row;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = tokens + static_cast<int>(idx / groups_per_row);
        const int grp = static_cast<int>(idx % groups_per_row);
        scales[nvfp4_tiled_scale_offset<TileTokens>(tok, grp, groups_per_row)] = 0;
    }
}

inline void zero_nvfp4_pad_scales(std::uint32_t rt_kind, std::uint8_t* scales, int tokens,
                                  int padded_tokens, int k, cudaStream_t stream) {
    if (padded_tokens <= tokens) { return; }
    const int groups_per_row = k / 16;
    const std::int64_t total = static_cast<std::int64_t>(padded_tokens - tokens) * groups_per_row;
    const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    if (rt_kind == cuda_detail::kPktTagNvfp4Tiled128) {
        zero_nvfp4_pad_scales_kernel<128><<<blocks, 256, 0, stream>>>(scales, tokens, padded_tokens,
                                                                      groups_per_row);
    } else if (rt_kind == cuda_detail::kPktTagNvfp4Tiled256) {
        zero_nvfp4_pad_scales_kernel<256><<<blocks, 256, 0, stream>>>(scales, tokens, padded_tokens,
                                                                      groups_per_row);
    }
}

} // namespace ninfer::ops::cuda_detail
