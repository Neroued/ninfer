#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_pool.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x::nvfp4 {
namespace {

// Zero-division 2D-grid NVFP4 dynamic quantizer with 16B coalesced scale writes and PDL trigger.
// Each block of 256 threads processes 256 K16-groups (= 4096 elements) of one token (blockIdx.y).
// Every 16 consecutive threads (half-warp) correspond to one K256 scale tile row (16 contiguous bytes),
// packed in SMEM and written via 16B coalesced uint4 stores instead of 1-byte scattered writes.
template <Nvfp4ScaleLayout Layout, bool Programmatic>
__global__ __launch_bounds__(256, 4) void nvfp4_a4_quantize_2d_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t k, std::int32_t tokens,
    std::int32_t written_tokens, float input_scale) {
    if constexpr (Programmatic) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    __shared__ __align__(16) std::uint8_t s_scales[256];

    const int token          = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const int group          = static_cast<int>(blockIdx.x) * 256 + tid;
    const int groups_per_row = k >> 4;
    if (token >= written_tokens) { return; }

    std::uint8_t sc = 0;
    if (token < tokens && group < groups_per_row) {
        const common::Nvfp4QuantizedK16 q = common::quantize_nvfp4_k16(
            input + static_cast<std::int64_t>(token) * k + static_cast<std::int64_t>(group) * 16,
            input_scale);
        common::store_vec(
            codes + static_cast<std::int64_t>(token) * (k >> 1) + static_cast<std::int64_t>(group) * 8,
            make_uint2(q.codes_lo, q.codes_hi));
        sc = q.scale;
    }

    if constexpr (Layout == Nvfp4ScaleLayout::RowMajor) {
        if (token < tokens) {
            s_scales[tid] = sc;
            __syncthreads();
            // 16B coalesced uint4 writes when aligned (k % 256 == 0 or full 16-group chunks)
            const int chunk_base = static_cast<int>(blockIdx.x) * 256;
            const int rem_groups = min(256, groups_per_row - chunk_base);
            if ((rem_groups & 15) == 0) {
                const int n_vec = rem_groups >> 4;
                if (tid < n_vec) {
                    const uint4 v = reinterpret_cast<const uint4*>(s_scales)[tid];
                    common::store_vec(
                        scales + static_cast<std::int64_t>(token) * groups_per_row + chunk_base +
                            (tid << 4),
                        v);
                }
            } else if (group < groups_per_row) {
                scales[static_cast<std::int64_t>(token) * groups_per_row + group] = sc;
            }
        }
    } else {
        // Tiled128 (token_shift=7) or Tiled256 (token_shift=8): k % 256 == 0 => groups_per_row % 16 == 0.
        s_scales[tid] = sc;
        __syncthreads();
        constexpr int kTokShift = (Layout == Nvfp4ScaleLayout::Tiled128) ? 7 : 8;
        constexpr int kBlockTok = 1 << kTokShift;
        constexpr int kBlockMask = kBlockTok - 1;
        const int tiles_per_plane = groups_per_row >> 4;
        const int token_tile      = token >> kTokShift;
        const int local_tok       = token & kBlockMask;
        const int gtile_base      = static_cast<int>(blockIdx.x) << 4;
        const int n_gtiles        = min(16, tiles_per_plane - gtile_base);
        if (tid < n_gtiles) {
            const int gtile = gtile_base + tid;
            const std::int64_t tile_idx =
                static_cast<std::int64_t>(token_tile) * tiles_per_plane + gtile;
            const std::int64_t dst_off =
                (tile_idx << (kTokShift + 4)) + (static_cast<std::int64_t>(local_tok) << 4);
            const uint4 v = reinterpret_cast<const uint4*>(s_scales)[tid];
            common::store_vec(scales + dst_off, v);
        }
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
    const std::int32_t written_tokens =
        layout != Nvfp4ScaleLayout::RowMajor ? nvfp4_a4_padded_tokens(tokens, layout) : tokens;
    const int groups_per_row = k >> 4;
    const unsigned grid_x    = static_cast<unsigned>((groups_per_row + 255) / 256);

    auto run_slice = [&](int tok_off, int slice_written) {
        const int slice_valid = std::max(0, std::min(tokens - tok_off, slice_written));
        const dim3 grid(grid_x, static_cast<unsigned>(slice_written));
        // For Tiled layouts, tok_off must be a multiple of kBlockTokens so tile indexing stays valid;
        // slice_written is at most 65280 (multiple of 256), covering up to 65280 tokens per launch.
        const __nv_bfloat16* x_sub = x + static_cast<std::int64_t>(tok_off) * k;
        std::uint8_t* c_sub        = workspace.codes + static_cast<std::int64_t>(tok_off) * (k >> 1);
        std::uint8_t* s_sub        = workspace.scales + static_cast<std::int64_t>(tok_off) * groups_per_row;
        auto launch = [&]<Nvfp4ScaleLayout L>() {
            if (programmatic) {
                nvfp4_a4_quantize_2d_kernel<L, true><<<grid, 256, 0, stream>>>(
                    x_sub, c_sub, s_sub, k, slice_valid, slice_written, input_scale);
            } else {
                nvfp4_a4_quantize_2d_kernel<L, false><<<grid, 256, 0, stream>>>(
                    x_sub, c_sub, s_sub, k, slice_valid, slice_written, input_scale);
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
    };

    constexpr int kMaxGridY = 65280; // multiple of 256 and < 65535
    for (int off = 0; off < written_tokens; off += kMaxGridY) {
        run_slice(off, std::min(kMaxGridY, written_tokens - off));
    }
}

} // namespace ninfer::ops::sm12x::nvfp4
