#include "cuda_bridge.h"
#pragma once

#include "common/linear_attention/planner.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {

// Single-definition launcher for the pure-Device 1-CTA Ragged Chunk Index builder (in core/ragged_index.cu).
void launch_build_ragged_chunk_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                     std::int32_t first_chunked,
                                     common::RaggedChunkHeader* header,
                                     std::int32_t* short_segments,
                                     common::RaggedChunkEntry* chunked_entries,
                                     cudaStream_t stream);

// Device binary search mapping global chunk index -> entry in chunked_entries[0..num_chunked).
__device__ __forceinline__ int find_ragged_chunk_index(const common::RaggedChunkEntry* entries,
                                                       std::int32_t num_chunked,
                                                       std::int32_t global_chunk) {
    std::int32_t lo = 0;
    std::int32_t hi = num_chunked;
    while (lo + 1 < hi) {
        const std::int32_t mid = lo + ((hi - lo) >> 1);
        if (entries[mid].first_chunk <= global_chunk) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ common::RaggedChunkEntry
find_ragged_chunk_entry(const common::RaggedChunkEntry* entries, std::int32_t num_chunked,
                        std::int32_t global_chunk) {
    return entries[find_ragged_chunk_index(entries, num_chunked, global_chunk)];
}

} // namespace ninfer::ops::sm12x::linear_attn
