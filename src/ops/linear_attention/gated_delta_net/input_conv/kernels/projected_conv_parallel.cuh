#pragma once

#include "ops/linear_attention/gated_delta_net/input_conv/projected_conv.h"
#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/conv.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"
#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail {
using ConvGeometry = GdnConvGeometry<6144>;

namespace gdn_projected_parallel {

template <class ConvGeometry, int WarpsPerCta, int TokenTile, bool Sharded, class Publish>
__global__ __launch_bounds__(WarpsPerCta * 32) void gdn_projected_conv_parallel_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* conv_states, const std::int64_t* __restrict__ source_offsets,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t tokens,
    Publish publish) {
    static_assert((ConvGeometry::channels % 32) == 0);

    struct Shared {
        float initial[3][32];
        float weight[4][32];
    };

    __shared__ Shared shared;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row      = static_cast<int>(blockIdx.x) * 32 + lane;
    std::int32_t valid = valid_columns == nullptr ? tokens : *valid_columns;
    valid              = valid < 0 ? 0 : (valid > tokens ? tokens : valid);
    int first_tile     = 0;
    int last_tile      = 1 + (tokens - 1) / TokenTile;
    if constexpr (Sharded) {
        // A snapshot may overwrite its source history. In that case the first block loads
        // the entire history for its rows before any block can publish those rows.
        const auto aliases_history = [&] {
            if (!valid) return false;
            const auto source = reinterpret_cast<std::uintptr_t>(conv_states) + *source_offsets;
            const auto first  = reinterpret_cast<std::uintptr_t>(
                publish.state_write +
                std::int64_t(*publish.snapshot_bases) * publish.snapshot_stride);
            const auto bytes =
                std::uint64_t(valid) * publish.snapshot_stride * sizeof(__nv_bfloat16);
            return source >= first && source - first < bytes;
        };
        if (aliases_history()) {
            if (blockIdx.y != 0) return;
        } else {
            const int tiles_per_block = 1 + (last_tile - 1) / gridDim.y;
            first_tile                = static_cast<int>(blockIdx.y) * tiles_per_block;
            last_tile                 = min(last_tile, first_tile + tiles_per_block);
        }
    }
    if (!valid) {
        const auto destination =
            CausalConvSplitOutput3<__nv_bfloat16, ConvGeometry::query_rows, ConvGeometry::key_rows,
                                   ConvGeometry::value_rows>{query, key, value}
                .column(row);
        const auto stop = min(std::int64_t(tokens), std::int64_t(last_tile) * TokenTile);
        for (auto token = std::int64_t(first_tile) * TokenTile + warp; token < stop;
             token += WarpsPerCta)
            *destination.at(token) = __float2bfloat16_rn(0.0F);
        return;
    }
    if (warp == 0) {
        if (first_tile == 0) {
            const std::int64_t initial_base = *source_offsets / 2;
#pragma unroll
            for (int history = 0; history < 3; ++history) {
                shared.initial[history][lane] = __bfloat162float(
                    conv_states[initial_base + std::int64_t(history) * ConvGeometry::channels +
                                row]);
            }
        }
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            shared.weight[tap][lane] = __bfloat162float(
                conv_weight[static_cast<std::int64_t>(tap) * ConvGeometry::channels + row]);
        }
    }
    __syncthreads();

    const float w0 = shared.weight[0][lane];
    const float w1 = shared.weight[1][lane];
    const float w2 = shared.weight[2][lane];
    const float w3 = shared.weight[3][lane];

    __nv_bfloat16* output;
    std::int32_t output_rows;
    std::int32_t output_row;
    if (row < ConvGeometry::query_rows) {
        output      = query;
        output_rows = ConvGeometry::query_rows;
        output_row  = row;
    } else if (row < ConvGeometry::query_rows + ConvGeometry::key_rows) {
        output      = key;
        output_rows = ConvGeometry::key_rows;
        output_row  = row - ConvGeometry::query_rows;
    } else {
        output      = value;
        output_rows = ConvGeometry::value_rows;
        output_row  = row - ConvGeometry::query_rows - ConvGeometry::key_rows;
    }

    for (int tile = first_tile + warp; tile < last_tile; tile += WarpsPerCta) {
        const int token0        = tile * TokenTile;
        const auto load_history = [&](int token) {
            if (token < 0) { return shared.initial[token + 3][lane]; }
            return __bfloat162float(
                projected[static_cast<std::int64_t>(token) * ConvGeometry::channels + row]);
        };
        float s0 = load_history(token0 - 3);
        float s1 = load_history(token0 - 2);
        float s2 = load_history(token0 - 1);

#pragma unroll
        for (int local_token = 0; local_token < TokenTile; ++local_token) {
            const int token = token0 + local_token;
            if (token < tokens) {
                const std::int64_t projected_base =
                    static_cast<std::int64_t>(token) * ConvGeometry::channels;
                if (token >= valid) {
                    output[static_cast<std::int64_t>(token) * output_rows + output_row] =
                        __float2bfloat16_rn(0.0F);
                    continue;
                }
                const float p = __bfloat162float(projected[projected_base + row]);
                output[static_cast<std::int64_t>(token) * output_rows + output_row] =
                    causal_conv4_silu(w0, w1, w2, w3, s0, s1, s2, p);
                publish.publish(token, 0, row, s1, s2, p);
                s0 = s1;
                s1 = s2;
                s2 = p;
            }
        }
    }
}

template <int WarpsPerCta, class ConvGeometry = GdnConvGeometry<6144>, int TokensPerBlock = 0,
          class Publish>
void launch(const Tensor& projected, const Tensor& conv_weight,
            const ConstStateFieldView& conv_states, const Tensor& valid_columns, Tensor& query,
            Tensor& key, Tensor& value, Publish publish, cudaStream_t stream) {
    constexpr int kTileTokens = 8;
    constexpr int kRowBlocks  = ConvGeometry::channels / 32;
    constexpr bool sharded    = TokensPerBlock > 0;
    int token_blocks          = 1;
    if constexpr (sharded)
        token_blocks = std::min(65535, 1 + (projected.ne[1] - 1) / TokensPerBlock);
    gdn_projected_conv_parallel_kernel<ConvGeometry, WarpsPerCta, kTileTokens, sharded>
        <<<dim3(kRowBlocks, token_blocks), WarpsPerCta * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(projected.data),
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            reinterpret_cast<const __nv_bfloat16*>(
                (static_cast<const std::byte*>(conv_states.records.storage.data) +
                 conv_states.field.tensor.region.offset)),
            static_cast<const std::int64_t*>(conv_states.records.byte_offsets.data),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data), projected.ne[1], publish);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace gdn_projected_parallel

} // namespace ninfer::ops::detail
