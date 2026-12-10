#include "cuda_bridge.h"
#include "shared/sm12x/linear_attention/core/ragged_index.cuh"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"

#include <cub/block/block_scan.cuh>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {
namespace {

struct RaggedScanCounts {
    std::int32_t short_cnt;
    std::int32_t chunked_cnt;
    std::int32_t chunk_cnt;
    std::int32_t max_len;
};

struct RaggedScanOp {
    __device__ __forceinline__ RaggedScanCounts operator()(const RaggedScanCounts& a,
                                                           const RaggedScanCounts& b) const {
        return {a.short_cnt + b.short_cnt, a.chunked_cnt + b.chunked_cnt, a.chunk_cnt + b.chunk_cnt,
                a.max_len > b.max_len ? a.max_len : b.max_len};
    }
};

__global__ void build_ragged_chunk_index_kernel(
    const std::int32_t* __restrict__ cu_seqlens, std::int32_t num_seqs, std::int32_t first_chunked,
    common::RaggedChunkHeader* __restrict__ header, std::int32_t* __restrict__ short_segments,
    common::RaggedChunkEntry* __restrict__ chunked_entries) {
    constexpr int kThreads = 256;
    using BlockScan        = cub::BlockScan<RaggedScanCounts, kThreads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename BlockScan::TempStorage storage;

    const int tid = static_cast<int>(threadIdx.x);
    RaggedScanCounts carry{0, 0, 0, 0};

    for (std::int32_t base = 0; base < num_seqs; base += kThreads) {
        const std::int32_t s = base + tid;
        std::int32_t begin   = 0;
        std::int32_t len     = 0;
        if (s < num_seqs) {
            begin = cu_seqlens[s];
            len   = cu_seqlens[s + 1] - begin;
        }
        const bool is_short   = (s < num_seqs) && (len >= 0) && (len < first_chunked);
        const bool is_chunked = (s < num_seqs) && (len >= first_chunked);
        const std::int32_t nc = is_chunked ? ((len + common::kLinearChunkSize - 1) /
                                              common::kLinearChunkSize)
                                           : 0;
        const RaggedScanCounts item{is_short ? 1 : 0, is_chunked ? 1 : 0, nc,
                                    is_chunked ? len : 0};
        RaggedScanCounts prefix{}, block_total{};
        BlockScan(storage).ExclusiveScan(item, prefix, RaggedScanCounts{0, 0, 0, 0}, RaggedScanOp{},
                                         block_total);
        if (is_short) { short_segments[carry.short_cnt + prefix.short_cnt] = s; }
        if (is_chunked) {
            chunked_entries[carry.chunked_cnt + prefix.chunked_cnt] = {
                s, carry.chunk_cnt + prefix.chunk_cnt, nc, begin};
        }
        carry = RaggedScanOp{}(carry, block_total);
        __syncthreads();
    }

    if (tid == 0) {
        header->num_short       = carry.short_cnt;
        header->num_chunked     = carry.chunked_cnt;
        header->total_chunks    = carry.chunk_cnt;
        header->max_chunked_len = carry.max_len;
    }
    pdl::trigger_dependents();
}

} // namespace

void launch_build_ragged_chunk_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                     std::int32_t first_chunked, common::RaggedChunkHeader* header,
                                     std::int32_t* short_segments,
                                     common::RaggedChunkEntry* chunked_entries,
                                     cudaStream_t stream) {
    build_ragged_chunk_index_kernel<<<1, 256, 0, stream>>>(
        cu_seqlens, num_seqs, first_chunked, header, short_segments, chunked_entries);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::linear_attn
