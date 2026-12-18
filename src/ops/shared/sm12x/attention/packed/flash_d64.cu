#include "cuda_bridge.h"
#include "shared/sm12x/attention/packed/flash_kernel.cuh"

namespace ninfer::ops::sm12x_attn {
namespace {

template <int Vector>
__global__ void singleton64_copy_kernel(const __nv_bfloat16* __restrict__ v,
                                        std::int64_t v_stride, int tokens, int q_heads,
                                        int group_size, __nv_bfloat16* __restrict__ out) {
    const int width = 64 * q_heads;
    for (std::int64_t tok = blockIdx.x; tok < tokens; tok += gridDim.x) {
        if (group_size == 1) {
            for (int f = static_cast<int>(threadIdx.x) * Vector; f < width;
                 f += static_cast<int>(blockDim.x) * Vector) {
                common::Bf16Vector<Vector>::load(v + tok * v_stride + f)
                    .store(out + tok * width + f);
            }
        } else {
            for (int f = static_cast<int>(threadIdx.x) * Vector; f < width;
                 f += static_cast<int>(blockDim.x) * Vector) {
                const int h   = f >> 6;
                const int d   = f & 63;
                const int kvh = h / group_size;
                common::Bf16Vector<Vector>::load(v + tok * v_stride + kvh * 64 + d)
                    .store(out + tok * width + f);
            }
        }
    }
}

} // namespace

void launch_noncausal_d64(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                          const PackedAttentionTile* tiles, std::int32_t query_tiles,
                          std::int32_t uniform_seg, std::int32_t tile_size, bool causal,
                          float* lse_out, Tensor& out, cudaStream_t stream) {
    if (tile_size == 1 && lse_out == nullptr) {
        const unsigned blocks = desc.tokens < 65535 ? static_cast<unsigned>(desc.tokens) : 65535U;
        const auto align = reinterpret_cast<std::uintptr_t>(v.data) |
                           reinterpret_cast<std::uintptr_t>(out.data) |
                           static_cast<std::uintptr_t>(v.nb[2]);
        if ((align & 15U) == 0U) {
            singleton64_copy_kernel<8><<<blocks, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(v.data), desc.v_stride, desc.tokens,
                g.query_heads, g.group_size(), static_cast<__nv_bfloat16*>(out.data));
        } else {
            singleton64_copy_kernel<1><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(v.data), desc.v_stride, desc.tokens,
                g.query_heads, g.group_size(), static_cast<__nv_bfloat16*>(out.data));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto dispatch = [&]<bool C>() {
        switch (tile_size) {
        case 16:
            launch_packed_flash_mma<16, 16, 64, 4, 64, C>(q, k, v, desc, g, tiles, query_tiles,
                                                          uniform_seg, lse_out, out, stream);
            return;
        case 32:
            launch_packed_flash_mma<32, 32, 64, 2, 64, C>(q, k, v, desc, g, tiles, query_tiles,
                                                          uniform_seg, lse_out, out, stream);
            return;
        case 128:
            launch_packed_flash_mma<128, 128, 64, 2, 64, C>(q, k, v, desc, g, tiles, query_tiles,
                                                            uniform_seg, lse_out, out, stream);
            return;
        default:
            // Limit registers to keep four non-causal tiles resident per SM.
            launch_packed_flash_mma<64, 64, 64, C ? 2 : 4, 64, C>(
                q, k, v, desc, g, tiles, query_tiles, uniform_seg, lse_out, out, stream);
            return;
        }
    };
    if (causal) {
        dispatch.template operator()<true>();
    } else {
        dispatch.template operator()<false>();
    }
}

} // namespace ninfer::ops::sm12x_attn
