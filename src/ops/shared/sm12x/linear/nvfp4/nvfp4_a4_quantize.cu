#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/quant/nvfp4.cuh"
#include "ops/shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

template <Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_tiled_scale_offset_rt(int token, int group,
                                                                    int groups_per_row) {
    constexpr int kGroupsPerTile = kNvfp4ScaleTileGroups;
    constexpr int kBlockTokens   = kNvfp4ScaleTileTokens<Layout>;
    const int tiles_per_plane    = groups_per_row / kGroupsPerTile;
    const int token_tile         = token / kBlockTokens;
    const int group_tile         = group / kGroupsPerTile;
    const int tile               = token_tile * tiles_per_plane + group_tile;
    return static_cast<std::int64_t>(tile) * kBlockTokens * kGroupsPerTile +
           static_cast<std::int64_t>(token - token_tile * kBlockTokens) * kGroupsPerTile +
           (group - group_tile * kGroupsPerTile);
}

template <int Threads, Nvfp4ScaleLayout Layout, bool Programmatic>
__global__ __launch_bounds__(Threads, 512 / Threads) void nvfp4_a4_quantize_rt_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t k, std::int32_t tokens,
    std::int32_t written_tokens, float input_scale) {
    if constexpr (Programmatic) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    const int groups_per_row     = k >> 4;
    const int code_bytes_per_row = k >> 1;
    const std::int64_t task =
        static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
        static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t tasks = static_cast<std::int64_t>(tokens) * groups_per_row;
    if (task >= tasks) {
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = static_cast<int>(task / groups_per_row);
            if (pad_token < written_tokens) {
                const int pad_group =
                    static_cast<int>(task - static_cast<std::int64_t>(pad_token) * groups_per_row);
                scales[nvfp4_tiled_scale_offset_rt<Layout>(pad_token, pad_group, groups_per_row)] =
                    0;
            }
        }
        return;
    }

    const int token = static_cast<int>(task / groups_per_row);
    const int group = static_cast<int>(task - static_cast<std::int64_t>(token) * groups_per_row);
    const common::Nvfp4QuantizedK16 q = common::quantize_nvfp4_k16(
        input + static_cast<std::int64_t>(token) * k + group * 16, input_scale);
    common::store_vec(codes + static_cast<std::int64_t>(token) * code_bytes_per_row + group * 8,
                      make_uint2(q.codes_lo, q.codes_hi));
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scales[nvfp4_tiled_scale_offset_rt<Layout>(token, group, groups_per_row)] = q.scale;
    } else {
        scales[static_cast<std::int64_t>(token) * groups_per_row + group] = q.scale;
    }
}

} // namespace

void launch_nvfp4_a4_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                              float input_scale, Nvfp4A4Workspace workspace,
                              Nvfp4ScaleLayout layout, cudaStream_t stream, bool programmatic) {
    if (!x || !workspace.codes || !workspace.scales || tokens <= 0 || k <= 0 || (k % 64) != 0) {
        throw std::invalid_argument("nvfp4_a4_quantize: invalid operands or alignment");
    }
    if (layout != Nvfp4ScaleLayout::RowMajor) {
        if ((k % 256) != 0) {
            throw std::invalid_argument("nvfp4_a4_quantize: tiled scales require K % 256 == 0");
        }
        const std::size_t needed = nvfp4_a4_scale_bytes(tokens, k, layout);
        if (workspace.scale_bytes < needed) {
            throw std::invalid_argument("nvfp4_a4_quantize: scale plane too small for tiled layout");
        }
    }
    constexpr int kThreads = 256;
    const std::int32_t written_tokens =
        layout != Nvfp4ScaleLayout::RowMajor ? nvfp4_a4_padded_tokens(tokens, layout) : tokens;
    const std::int64_t tasks = static_cast<std::int64_t>(written_tokens) * (k / 16);
    const unsigned blocks    = static_cast<unsigned>((tasks + kThreads - 1) / kThreads);

    auto launch = [&]<Nvfp4ScaleLayout L>() {
        if (programmatic) {
            nvfp4_a4_quantize_rt_kernel<kThreads, L, true><<<blocks, kThreads, 0, stream>>>(
                x, workspace.codes, workspace.scales, k, tokens, written_tokens, input_scale);
        } else {
            nvfp4_a4_quantize_rt_kernel<kThreads, L, false><<<blocks, kThreads, 0, stream>>>(
                x, workspace.codes, workspace.scales, k, tokens, written_tokens, input_scale);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (layout == Nvfp4ScaleLayout::RowMajor) {
        launch.template operator()<Nvfp4ScaleLayout::RowMajor>();
    } else if (layout == Nvfp4ScaleLayout::Tiled128) {
        launch.template operator()<Nvfp4ScaleLayout::Tiled128>();
    } else {
        launch.template operator()<Nvfp4ScaleLayout::Tiled256>();
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
