#pragma once

#include "shared/sm12x/linear/fp8_common/native_a16.cuh"

namespace ninfer::ops::sm12x::fp8_native {

template <class S>
struct RegisterWeights : S {
    static constexpr bool kRegisterWeights = true;
};

// The two row halves of an m16n8 fragment belong to the same lane.
// Interleave the two projection branches in groups of eight during
// staging, so every lane holds both operands of its output product.
struct PairedMmaRows {
    static constexpr bool kPaired = true;
    static constexpr int kTmaRowsPerPanel = 8;

    __device__ int weight_row(int begin, int local, int rows) const {
        const int output = begin + (local / 16) * 8 + (local & 7);
        if (output >= rows / 2) { return rows; }
        return output + ((local & 8) ? rows / 2 : 0);
    }
};

template <class Product>
struct PairedMmaProduct {
    Product product;

    template <class S, bool Full, class Output>
    __device__ void finish_tile(Output dst, unsigned char*,
                                float (&acc)[S::kMmaRows][S::kMmaTokens][4],
                                int row_begin, int token_begin, int rows, int tokens) const {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int first_row = row_begin + (warp / S::kWarpsTokens) * (S::kWarpRows / 2) + (lane >> 2);
        const int first_t = token_begin + (warp % S::kWarpsTokens) * S::kWarpTokens + (lane & 3) * 2;
#pragma unroll
        for (int i = 0; i < S::kMmaRows; ++i) {
            const int row = first_row + i * 8;
            if (!Full && row >= rows / 2) { continue; }
#pragma unroll
            for (int j = 0; j < S::kMmaTokens; ++j) {
                const int t = first_t + j * 8;
                const auto& pair = acc[i][j];
                if (Full || t < tokens) { dst.store(row, t, product(row, pair[0], pair[2])); }
                if (Full || t + 1 < tokens) { dst.store(row, t + 1, product(row, pair[1], pair[3])); }
            }
        }
    }
};

} // namespace ninfer::ops::sm12x::fp8_native
