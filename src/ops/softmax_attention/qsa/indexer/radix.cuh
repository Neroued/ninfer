#pragma once

#include "ops/softmax_attention/kernels/topk_512.cuh"

namespace ninfer::ops::detail::qsa {

// Upper score words are ordered FP32 encodings. Cover the top four exponent
// intervals with 256 monotone bins, then rank the complete boundary bin by
// score and ID. Wide boundary bins use the general exact radix selection.
template <int Items, int Bits, int Copies, class Store>
__device__ void indexer_select_top512(std::uint64_t (&keys)[Items], int count,
                                      Top512Storage<Bits, Copies>& s, Store store) {
    static_assert(Items <= 16 && Bits == 8);
    if (count <= 512) {
        select_top512(keys, count, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, unsigned(keys[j] >> 32));
    highest = __reduce_max_sync(~0u, highest);
    if (lane == 0) s.temp.differences[tid / 32] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(~0u, tid < 8 ? s.temp.differences[tid] : 0);
        if (tid == 0) s.anchor = highest - (4u << 23);
    }
    __syncthreads();
    const auto base    = unsigned(s.anchor);
    const auto bin_for = [&](std::uint64_t key) {
        const unsigned score = unsigned(key >> 32);
        return min(255u, (max(base, score) - base) >> 17);
    };
    for (int i = tid; i < Copies * 256; i += 256) s.temp.histogram[i / 256][i % 256] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid / 32) % Copies][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < Copies; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int below;
    Top512Scan(s.temp.scan).ExclusiveSum(n, below);
    const int above = count - below - n;
    if (above < 512 && above + n >= 512) {
        s.shift          = tid;
        s.remaining      = 512 - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    if (boundary > 128 && keep != boundary) {
        select_top512(keys, count, s, store);
        return;
    }
    unsigned in = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const auto bin = bin_for(keys[j]);
        if (keys[j] && (bin > cutoff || (keep == boundary && bin == cutoff))) in |= 1u << j;
        if (keys[j] && bin == cutoff && keep != boundary) equal |= 1u << j;
    }
    int rank;
    // A partition has at most 4096 entries, so the two prefix counts fit
    // independently in the high and low halfwords of an integer scan.
    Top512Scan(s.temp.scan).ExclusiveSum((__popc(in) << 16) + __popc(equal), rank);
    __syncthreads();
    auto* ties = reinterpret_cast<std::uint64_t*>(s.temp.histogram);
    int i = rank >> 16, t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in & (1u << j)) store(i++, keys[j]);
        if (equal & (1u << j)) ties[t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const auto key = ties[tid];
        int better     = 0;
        for (int p = 0; p < boundary; ++p) better += ties[p] > key;
        if (better < keep) store(512 - keep + better, key);
    }
}
} // namespace ninfer::ops::detail::qsa
