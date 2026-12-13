#pragma once

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/epilogue/output.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x {

template <int TileRows, class Output>
__device__ __forceinline__ const Output& linear_output_tile(const Output& output, int row_begin) {
    (void)row_begin;
    return output;
}

template <class Output>
__device__ __forceinline__ void linear_store_bf16_vector(const Output& output, int row, int token,
                                                         uint4 values) {
    if constexpr (requires { output.store_vector(row, token, values); }) {
        output.store_vector(row, token, values);
    } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
        const SplitTileBinding b = output.bind_tile(row, 8);
        if (b.vec8_ok) {
            b.as_shifted().store_vector(row, token, values);
        } else {
            const unsigned words[4]{values.x, values.y, values.z, values.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto bits = static_cast<unsigned short>(words[i >> 1] >> ((i & 1) * 16));
                *output.at(row + i, token) = __ushort_as_bfloat16(bits);
            }
        }
    } else {
        const unsigned words[4]{values.x, values.y, values.z, values.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto bits = static_cast<unsigned short>(words[i >> 1] >> ((i & 1) * 16));
            output.store(row + i, token, __bfloat162float(__ushort_as_bfloat16(bits)));
        }
    }
}

__device__ __forceinline__ void
linear_store_bf16_vector_split_bound(const SplitBf16Output& output, const SplitTileBinding& b,
                                     int row, int token, uint4 values) {
    if (b.vec8_ok) {
        b.as_shifted().store_vector(row, token, values);
    } else {
        linear_store_bf16_vector(output, row, token, values);
    }
}

template <class Output, class Epilogue, int Tokens>
__device__ __forceinline__ void linear_finish_row(const Output& output, const Epilogue& epilogue,
                                                  int row, int token_begin,
                                                  const float (&values)[Tokens],
                                                  int active_tokens) {
    if constexpr (requires {
                      epilogue.apply_row(output, row, token_begin, values, active_tokens);
                  }) {
        epilogue.apply_row(output, row, token_begin, values, active_tokens);
    } else {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            if (token < active_tokens) {
                const int global_token = token_begin + token;
                output.store(row, global_token, epilogue.apply(row, global_token, values[token]));
            }
        }
    }
}

template <bool FullTokens, class Output, class Epilogue, bool FullRows = true>
__device__ __forceinline__ void linear_finish_mma_fragment(const Output& output,
                                                           const Epilogue& epilogue, int row,
                                                           int token, float4 value, int rows,
                                                           int tokens) {
    if constexpr (requires { epilogue.store_fragment(output, row, token, value, rows, tokens); }) {
        static_assert(FullRows, "row-tail MMA requires scalar epilogue");
        epilogue.store_fragment(output, row, token, value, rows, tokens);
    } else {
        dispatch_store_mma_fragment<false, FullRows, false>(output, epilogue, row, token, value,
                                                            rows, tokens, 0);
    }
}

template <class Schedule, class Epilogue>
inline constexpr int linear_epilogue_bytes = [] {
    if constexpr (requires { Epilogue::template kSharedBytes<Schedule>; }) {
        return static_cast<int>(Epilogue::template kSharedBytes<Schedule>);
    } else {
        return 0;
    }
}();

template <class Schedule, class Epilogue>
inline constexpr int linear_mma_shared_bytes =
    Schedule::kSharedBytes > linear_epilogue_bytes<Schedule, Epilogue>
        ? Schedule::kSharedBytes
        : linear_epilogue_bytes<Schedule, Epilogue>;

} // namespace ninfer::ops::sm12x
