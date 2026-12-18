#include "cuda_bridge.h"
#include "shared/sm12x/attention/packed/flash_kernel.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_noncausal_d72(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                          const PackedAttentionTile* tiles, std::int32_t query_tiles,
                          std::int32_t uniform_seg, std::int32_t tile_size, bool causal,
                          float* lse_out, Tensor& out, cudaStream_t stream) {
    // With at least eight K/V tiles, reuse each tile across eight query warps.
    // Only uniform segments can change query rows without rebuilding descriptors.
    if (!causal && uniform_seg >= 512) {
        const int count = (desc.tokens / uniform_seg) * common::div_up(uniform_seg, 128);
        launch_packed_flash_mma<128, 64, 96, 2, 72, false>(q, k, v, desc, g, nullptr, count,
                                                           uniform_seg, lse_out, out, stream);
        return;
    }

    auto dispatch = [&]<bool C>() {
        // A power-of-two pitch aligns the short non-causal tile loads to half warps.
        constexpr int pitch = C ? 96 : 128;
        switch (tile_size) {
        case 16:
            launch_packed_flash_mma<16, 16, pitch, C ? 4 : 8, 72, C>(
                q, k, v, desc, g, tiles, query_tiles, uniform_seg, lse_out, out, stream);
            return;
        case 32:
            launch_packed_flash_mma<32, 32, pitch, C ? 2 : 4, 72, C>(
                q, k, v, desc, g, tiles, query_tiles, uniform_seg, lse_out, out, stream);
            return;
        default:
            if (uniform_seg > 0 && !C) {
                launch_packed_flash_mma<64, 64, 128, 2, 72, C>(q, k, v, desc, g, tiles, query_tiles,
                                                               uniform_seg, lse_out, out, stream);
                return;
            }
            launch_packed_flash_mma<64, 64, 96, 2, 72, C>(q, k, v, desc, g, tiles, query_tiles,
                                                          uniform_seg, lse_out, out, stream);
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
