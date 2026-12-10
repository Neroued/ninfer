#include "cuda_bridge.h"
#include "shared/sm12x/attention/packed/flash_kernel.cuh"

namespace ninfer::ops::sm12x_attn {

void launch_noncausal_d72(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                          const PackedAttentionTile* tiles, std::int32_t query_tiles,
                          std::int32_t uniform_seg, std::int32_t tile_size, bool causal,
                          float* lse_out, Tensor& out, cudaStream_t stream) {
    auto dispatch = [&]<bool C>() {
        switch (tile_size) {
        case 16:
            launch_packed_flash_mma<16, 16, 96, 4, 72, C>(q, k, v, desc, g, tiles, query_tiles,
                                                          uniform_seg, lse_out, out, stream);
            return;
        case 32:
            launch_packed_flash_mma<32, 32, 96, 2, 72, C>(q, k, v, desc, g, tiles, query_tiles,
                                                          uniform_seg, lse_out, out, stream);
            return;
        default:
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
