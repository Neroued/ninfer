#include "ninfer/core/device.h"
#include "ops/shared/sm12x/attention/noncausal/launch.h"

namespace ninfer::ops::sm12x_attn {
namespace {

__global__ void prepare_packed_tiles_kernel(const std::int32_t* __restrict__ cu_seqlens,
                                            std::int32_t segments, std::int32_t query_rows,
                                            PackedAttentionTile* __restrict__ tiles,
                                            std::int32_t max_tiles, std::int32_t tokens) {
    for (int t = static_cast<int>(threadIdx.x); t < max_tiles; t += static_cast<int>(blockDim.x)) {
        tiles[t] = {-1, 0, 0, 0};
    }
    __syncthreads();
    for (int s = static_cast<int>(threadIdx.x); s < segments; s += static_cast<int>(blockDim.x)) {
        const int begin = cu_seqlens[s];
        const int end   = cu_seqlens[s + 1];
        if (begin < 0 || end <= begin || end > tokens) { continue; }
        int next = begin / query_rows + s;
        for (int q0 = begin; q0 < end && next < max_tiles; q0 += query_rows) {
            tiles[next++] = {q0, begin, end, 0};
        }
    }
}

} // namespace

void launch_prepare_packed_tiles(const std::int32_t* cu_seqlens, std::int32_t segments,
                                 std::int32_t query_rows, PackedAttentionTile* tiles,
                                 std::int32_t max_tiles, std::int32_t tokens, cudaStream_t stream) {
    prepare_packed_tiles_kernel<<<1, 256, 0, stream>>>(cu_seqlens, segments, query_rows, tiles,
                                                       max_tiles, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x_attn
