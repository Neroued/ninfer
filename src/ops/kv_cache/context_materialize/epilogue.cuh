#pragma once

#include "ops/kv_cache/context_materialize/dispatch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/kv_cache/kernels/layout.cuh"
#include "ops/rope/kernels/phase.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::detail::context_kv {

constexpr int kLayers = static_cast<int>(kContextKVMaterializeLayers);

__device__ __forceinline__ int context_column(int column, int width, int prefix) {
    return width == prefix ? column : column / prefix * width + column % prefix;
}

struct DeviceLayerView {
    const std::uint8_t* key_codes;
    const std::uint8_t* key_scales;
    const std::uint8_t* value_codes;
    const std::uint8_t* value_scales;
    const __nv_bfloat16* key_norm;
    __nv_bfloat16* cache_k;
    __half* cache_v;
    std::int32_t padded_capacity;
    const std::int64_t* offsets;
};

struct DeviceLayers {
    DeviceLayerView layer[kContextKVMaterializeLayers];
    float epsilon;
    RopeD128Frequencies frequencies;
};

inline DeviceLayers make_device_layers(
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    const ContextKVMaterializeProfile& profile) {
    DeviceLayers result{};
    result.epsilon     = profile.epsilon;
    result.frequencies = rope_d128_frequencies(profile.theta);
    for (int index = 0; index < kLayers; ++index) {
        const auto& source  = layers[index];
        result.layer[index] = {
            static_cast<const std::uint8_t*>(source.key_weight.qdata),
            static_cast<const std::uint8_t*>(source.key_weight.scales),
            static_cast<const std::uint8_t*>(source.value_weight.qdata),
            static_cast<const std::uint8_t*>(source.value_weight.scales),
            static_cast<const __nv_bfloat16*>(source.key_norm_weight.data),
            common::operand::state_field_base<__nv_bfloat16>(source.cache.k),
            common::operand::state_field_base<__half>(source.cache.v),
            std::int32_t(source.cache.padded_capacity),
            static_cast<const std::int64_t*>(source.cache.k.records.byte_offsets.data)};
    }
    return result;
}

__device__ __forceinline__ void store_key_head(const float* input, DeviceLayerView layer,
                                               const int* positions, const std::int64_t* offsets,
                                               int column, int request, int head, float epsilon,
                                               const RopeD128Frequencies& frequencies) {
    const int lane = threadIdx.x & 31;
    const int j    = lane * 2;
    float x0 = input[j], x1 = input[j + 1], y0 = input[j + 64], y1 = input[j + 65];
    float sum           = common::warp_reduce_sum(x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1);
    const float inverse = rsqrtf(__shfl_sync(0xffffffffU, sum, 0) / 128.0f + epsilon);
    x0 *= inverse * __bfloat162float(layer.key_norm[j]);
    x1 *= inverse * __bfloat162float(layer.key_norm[j + 1]);
    y0 *= inverse * __bfloat162float(layer.key_norm[j + 64]);
    y1 *= inverse * __bfloat162float(layer.key_norm[j + 65]);
    float sin0, cos0, sin1, cos1;
    rope_d128_sincos(frequencies, positions[column], j, &sin0, &cos0);
    rope_d128_sincos(frequencies, positions[column], j + 1, &sin1, &cos1);
    const auto dst =
        offsets[request] / sizeof(__nv_bfloat16) +
        kv::cyclic_offset<kHeadDim, kCapacity>(positions[column], head, layer.padded_capacity);
    auto* out      = reinterpret_cast<__nv_bfloat162*>(layer.cache_k + dst);
    out[lane]      = __floats2bfloat162_rn(x0 * cos0 - y0 * sin0, x1 * cos1 - y1 * sin1);
    out[lane + 32] = __floats2bfloat162_rn(y0 * cos0 + x0 * sin0, y1 * cos1 + x1 * sin1);
}

__device__ __forceinline__ void store_value(int row, int column, std::int64_t offset,
                                            const int* positions, DeviceLayerView layer,
                                            float result) {
    const auto dst = offset / sizeof(__half) +
                     kv::cyclic_offset<kHeadDim, kCapacity>(positions[column], row / kHeadDim,
                                                            layer.padded_capacity, row % kHeadDim);
    layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
}

template <int KVHeads>
__device__ __forceinline__ std::int64_t key_scratch_column(int packed_column, int prefix, int batch,
                                                           int layer_index) {
    return (KVHeads * kHeadDim) * (packed_column + std::int64_t(prefix) * batch * layer_index);
}

template <int KVHeads>
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* token_to_seq;
    const std::int64_t* offsets;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int column =
            token_to_seq ? packed_column : context_column(packed_column, width, max_count);
        const int request = token_to_seq ? token_to_seq[column] : (column / width);
        if (!token_to_seq) {
            const int count = counts[request];
            if (count < min_count || count > max_count || column % width >= count) return;
        }
        if (!value)
            scratch[row + key_scratch_column<KVHeads>(packed_column, max_count, batch,
                                                      layer_index)] = result;
        else { store_value(row, column, offsets[request], positions, layer, result); }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix;

    __device__ __forceinline__ int operator()(int column) const {
        return context_column(column, width, prefix);
    }
};


} // namespace ninfer::ops::detail::context_kv
