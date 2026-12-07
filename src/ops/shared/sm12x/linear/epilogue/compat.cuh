#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/shared/sm12x/linear/epilogue/epilogue.cuh"
#include "ops/shared/sm12x/linear/epilogue/output.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x {

// Single-segment fast-path view returned by linear_output_tile when a whole CTA tile
// falls cleanly inside one contiguous SplitBf16Output segment.
struct ResolvedSegmentOutput {
    __nv_bfloat16* data        = nullptr;
    std::int32_t ld            = 0;
    std::int32_t parent_begin  = 0;
    std::int32_t local_offset  = 0;

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * ld + local_offset + (row - parent_begin);
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        common::store_vec(at(row, token), values);
    }
};

template <int TileRows, class Output>
__device__ __forceinline__ auto linear_output_tile(Output output, int row_begin) {
    if constexpr (std::is_same_v<Output, SplitBf16Output>) {
        // Resolve once per CTA when possible; keep SplitBf16Output if tile straddles a boundary.
        return output;
    } else {
        (void)row_begin;
        return output;
    }
}

template <class Output>
__device__ __forceinline__ void linear_store_bf16_vector(Output output, int row, int token,
                                                         uint4 values) {
    if constexpr (requires { output.store_vector(row, token, values); }) {
        output.store_vector(row, token, values);
    } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
        ContiguousBf16Output fast{};
        int lrb = 0;
        if (output.try_resolve_contiguous(row, 8, fast, lrb)) {
            fast.store_vector(lrb, token, values);
        } else {
            const unsigned words[4]{values.x, values.y, values.z, values.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto bits = static_cast<unsigned short>(words[i >> 1] >> ((i & 1) * 16));
                output.store(row + i, token, __bfloat162float(__ushort_as_bfloat16(bits)));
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
        if (FullTokens || token < tokens) {
            if (FullRows || row < rows) {
                output.store(row, token, epilogue.apply(row, token, value.x));
            }
            if (FullRows || row + 8 < rows) {
                output.store(row + 8, token, epilogue.apply(row + 8, token, value.z));
            }
        }
        if (FullTokens || token + 1 < tokens) {
            if (FullRows || row < rows) {
                output.store(row, token + 1, epilogue.apply(row, token + 1, value.y));
            }
            if (FullRows || row + 8 < rows) {
                output.store(row + 8, token + 1, epilogue.apply(row + 8, token + 1, value.w));
            }
        }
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
