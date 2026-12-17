#include "cuda_bridge.h"
#include "shared/sm12x/attention/packed/launch.h"

namespace ninfer::ops::sm12x_attn {
namespace {

__global__ void prepare_packed_tiles_kernel(const std::int32_t* __restrict__ cu_seqlens,
                                            std::int32_t segments, std::int32_t query_rows,
                                            PackedAttentionTile* __restrict__ tiles,
                                            std::int32_t max_tiles, std::int32_t tokens) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    __shared__ int warp_sums[kWarps];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int running_base = 0;
    for (int base_s = 0; base_s < segments; base_s += kThreads) {
        const int s = base_s + tid;
        int begin   = 0;
        int end     = 0;
        int count   = 0;
        if (s < segments) {
            begin = cu_seqlens[s];
            end   = cu_seqlens[s + 1];
            if (begin >= 0 && end > begin && end <= tokens) {
                count = (end - begin + query_rows - 1) / query_rows;
            }
        }

        int val = count;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xFFFFFFFFU, val, offset);
            if (lane >= offset) { val += other; }
        }
        if (lane == 31) { warp_sums[warp] = val; }
        __syncthreads();

        if (warp == 0) {
            int wval = (lane < kWarps) ? warp_sums[lane] : 0;
#pragma unroll
            for (int offset = 1; offset < kWarps; offset <<= 1) {
                const int other = __shfl_up_sync(0xFFFFFFFFU, wval, offset);
                if (lane >= offset) { wval += other; }
            }
            if (lane < kWarps) { warp_sums[lane] = wval; }
        }
        __syncthreads();

        const int warp_prefix = (warp > 0) ? warp_sums[warp - 1] : 0;
        const int seg_offset  = running_base + warp_prefix + (val - count);
        for (int i = 0; i < count && (seg_offset + i) < max_tiles; ++i) {
            tiles[seg_offset + i] = {begin + i * query_rows, begin, end, 0};
        }
        running_base += warp_sums[kWarps - 1];
        __syncthreads();
    }

    for (int t = running_base + tid; t < max_tiles; t += kThreads) {
        tiles[t] = {-1, 0, 0, 0};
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
