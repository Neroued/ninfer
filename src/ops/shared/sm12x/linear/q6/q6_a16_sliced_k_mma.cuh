#pragma once
#include "pdl.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"

#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/q6/q6_operands.cuh"
#include "shared/sm12x/linear/q6/q6_schedule.cuh"

#include <type_traits>

namespace ninfer::ops::sm12x::q6 {

// Q6 integers [-32, 31] are exactly representable in BF16 (128 + (q + 32) - 160).
// Scaling each 64-element contraction in FP32 avoids scaled-weight BF16 materialization
// and eliminates I2F / F2FP conversion instructions in the inner K loop.
__device__ __forceinline__ unsigned q6_sliced_k_integer_pair(std::uint8_t code, std::uint8_t high,
                                                             int shift) {
    const unsigned h  = static_cast<unsigned>(high) >> shift;
    const unsigned u0 = ((static_cast<unsigned>(code) & 0x0fu) | ((h & 3u) << 4)) ^ 0x20u;
    const unsigned u1 = ((static_cast<unsigned>(code) >> 4) | ((h & 0x0cu) << 2)) ^ 0x20u;

    union PairBits {
        __nv_bfloat162 value;
        unsigned bits;
    };

    PairBits biased, bias, result;
    biased.bits  = (u0 | 0x4300u) | ((u1 | 0x4300u) << 16);
    bias.bits    = 0x43204320u;
    result.value = __hsub2_rn(biased.value, bias.value);
    return result.bits;
}

__device__ __forceinline__ int q6_sliced_k_swizzle(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

template <int RowsPerCta>
struct Q6IdentityRows {
    static constexpr bool kPaired          = false;
    static constexpr int kOutputRowsPerCta = RowsPerCta;
    [[nodiscard]] __host__ __device__ int output_rows(int rows) const { return rows; }
    __device__ __forceinline__ int weight_row(int row_begin, int local_row) const {
        return row_begin + local_row;
    }
};

template <class Schedule, bool Full, class Output, class Epilogue,
          class RowPolicy = Q6IdentityRows<Schedule::kBlockRows>, bool SplitK = false>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q6_a16_sliced_k_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    const __grid_constant__ Output output, Epilogue epilogue, int rows, int k, int tokens,
    int padded_k, int token_begin, RowPolicy row_policy = {},
    float* __restrict__ split_partials = nullptr, int total_tokens = 0) {
    constexpr int R  = Schedule::kBlockRows;
    constexpr int T  = Schedule::kBlockTokens;
    constexpr int W  = Schedule::kKWarps;
    constexpr int S  = Schedule::kStages;
    constexpr int MT = Schedule::kMmaRows;
    constexpr int NT = Schedule::kMmaTokens;

    union SharedStorage {
        struct {
            alignas(16) std::uint8_t codes[S][R][W][32];
            alignas(16) std::uint8_t high[S][R][W][16];
            alignas(16) std::uint16_t scales[S][R][W];
            alignas(16) __nv_bfloat16 x[S][W][T][64];
        } staging;

        float partial[W][MT][NT][32][4];
    };

    static_assert(sizeof(SharedStorage) == Schedule::kSharedBytes);
    __shared__ SharedStorage shared;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const int row_begin  = static_cast<int>(blockIdx.x) * RowPolicy::kOutputRowsPerCta;
    const int token0     = static_cast<int>(blockIdx.y) * T;
    const int groups     = k / 64;
    const int row_groups = padded_k / 64;
    const int tiles      = (groups + W - 1) / W;
    int tile_begin       = 0;
    int tile_end         = tiles;
    if constexpr (SplitK) {
        const int split_idx = static_cast<int>(blockIdx.z);
        const int splits    = static_cast<int>(gridDim.z);
        const int per       = tiles / splits;
        const int rem       = tiles - per * splits;
        tile_begin          = split_idx * per + (split_idx < rem ? split_idx : rem);
        tile_end            = tile_begin + per + (split_idx < rem ? 1 : 0);
    }

    const auto stage_inputs = [&](int slot, int tile) {
        const int first_group = tile * W;
        for (int item = tid; item < R * W * 2; item += Schedule::kThreads) {
            const int half   = item & 1;
            const int group  = (item >> 1) % W;
            const int row    = item / (W * 2);
            const int wrow   = row_policy.weight_row(row_begin, row);
            const bool valid = Full || (wrow < rows && first_group + group < groups);
            const std::int64_t index =
                valid ? std::int64_t(wrow) * row_groups + first_group + group : 0;
            common::cp_async_zfill<16, Schedule::kWeightCache>(
                &shared.staging.codes[slot][row][group][half * 16], codes + index * 32 + half * 16,
                valid ? 16 : 0);
        }
        for (int item = tid; item < R * W; item += Schedule::kThreads) {
            const int group  = item % W;
            const int row    = item / W;
            const int wrow   = row_policy.weight_row(row_begin, row);
            const bool valid = Full || (wrow < rows && first_group + group < groups);
            const std::int64_t index =
                valid ? std::int64_t(wrow) * row_groups + first_group + group : 0;
            common::cp_async_zfill<16, Schedule::kWeightCache>(
                &shared.staging.high[slot][row][group][0], high + index * 16, valid ? 16 : 0);
        }
        if constexpr (Full) {
            for (int row = tid; row < R; row += Schedule::kThreads) {
                const std::int64_t index =
                    std::int64_t(row_policy.weight_row(row_begin, row)) * row_groups + first_group;
                common::cp_async<W * 2>(&shared.staging.scales[slot][row][0], scales + index * 2);
            }
        } else {
            // Partial K tiles only guarantee scale-pair alignment of each stored row.
            for (int item = tid; item < R * (W / 2); item += Schedule::kThreads) {
                const int row    = item / (W / 2);
                const int pair   = (item % (W / 2)) * 2;
                const int wrow   = row_policy.weight_row(row_begin, row);
                const bool valid = wrow < rows && first_group + pair < groups;
                const std::int64_t index =
                    valid ? std::int64_t(wrow) * row_groups + first_group + pair : 0;
                common::cp_async_zfill<4>(&shared.staging.scales[slot][row][pair],
                                          scales + index * 2, valid ? 4 : 0);
            }
        }
        for (int item = lane; item < T * 8; item += 32) {
            const int token  = item / 8;
            const int k8     = (item % 8) * 8;
            const bool valid = Full || (token0 + token < tokens && first_group + warp < groups);
            const std::int64_t index =
                valid ? std::int64_t(token0 + token) * k + (first_group + warp) * 64 + k8 : 0;
            common::cp_async_zfill<16, Schedule::kActivationCache>(
                &shared.staging.x[slot][warp][token][q6_sliced_k_swizzle(token, k8)], x + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    float acc[MT][NT][4] = {};
#pragma unroll
    for (int slot = 0; slot < S; ++slot) {
        if (tile_begin + slot < tile_end)
            stage_inputs(slot, tile_begin + slot);
        else
            common::cp_commit();
    }
#pragma unroll 1
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int slot = (tile - tile_begin) % S;
        common::cp_wait<S - 1>();
        __syncthreads();
        float group_acc[MT][NT][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r0      = mi * 16 + gid;
                const int byte0   = ks * 8 + lid;
                const auto decode = [&](int row, int byte) {
                    return q6_sliced_k_integer_pair(shared.staging.codes[slot][row][warp][byte],
                                                    shared.staging.high[slot][row][warp][byte / 2],
                                                    (byte & 1) * 4);
                };
                const unsigned a0 = decode(r0, byte0);
                const unsigned a1 = decode(r0 + 8, byte0);
                const unsigned a2 = decode(r0, byte0 + 4);
                const unsigned a3 = decode(r0 + 8, byte0 + 4);
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int br = ni * 8 + (lane & 7);
                    const int bk = ks * 16 + (((lane >> 3) & 1) * 8);
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &shared.staging.x[slot][warp][br][q6_sliced_k_swizzle(br, bk)]));
                    common::mma_bf16(group_acc[mi][ni][0], group_acc[mi][ni][1],
                                     group_acc[mi][ni][2], group_acc[mi][ni][3], a0, a1, a2, a3, b0,
                                     b1);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const float top =
                __half2float(__ushort_as_half(shared.staging.scales[slot][mi * 16 + gid][warp]));
            const float bottom = __half2float(
                __ushort_as_half(shared.staging.scales[slot][mi * 16 + gid + 8][warp]));
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                acc[mi][ni][0] = fmaf(group_acc[mi][ni][0], top, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(group_acc[mi][ni][1], top, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(group_acc[mi][ni][2], bottom, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(group_acc[mi][ni][3], bottom, acc[mi][ni][3]);
            }
        }
        __syncthreads();
        if (tile + S < tile_end)
            stage_inputs(slot, tile + S);
        else
            common::cp_commit();
    }
    common::cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            common::store_vec(
                shared.partial[warp][mi][ni][lane],
                make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]));
        }
    }
    __syncthreads();
    if (tid == 0) { pdl::trigger_dependents(); }
    if (warp == 0) {
        constexpr bool kRowPaired = []() constexpr {
            if constexpr (requires { RowPolicy::kPaired; }) return RowPolicy::kPaired;
            else return false;
        }();
        ContiguousBf16Output bound_split{};
        if constexpr (!SplitK && !kRowPaired && std::is_same_v<Output, Q6SingleSegOutput>) {
            bound_split = SingleSegTileBind{}(output.plan, row_begin);
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                float4 sum = common::load_vec<float4>(shared.partial[0][mi][ni][lane]);
#pragma unroll
                for (int part = 1; part < W; ++part) {
                    const float4 value =
                        common::load_vec<float4>(shared.partial[part][mi][ni][lane]);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                const int r0        = row_begin + mi * (kRowPaired ? 8 : 16) + gid;
                const int t0        = token0 + ni * 8 + 2 * lid;
                const int token_end = token_begin + min(tokens, token0 + T);
                if constexpr (!SplitK &&
                              requires {
                                  epilogue.store_fragment(output, r0, token_begin + t0, sum, rows,
                                                          token_end);
                              }) {
                    epilogue.store_fragment(output, r0, token_begin + t0, sum, rows, token_end);
                } else {
                    const auto store = [&](int row, int token, float value) {
                        if (Full || (row < rows && token < tokens)) {
                            const int global_token = token_begin + token;
                            if constexpr (SplitK) {
                                const std::int64_t split_base =
                                    static_cast<std::int64_t>(blockIdx.z) *
                                    static_cast<std::int64_t>(rows) * total_tokens;
                                split_partials[split_base +
                                               static_cast<std::int64_t>(global_token) * rows +
                                               row] = value;
                            } else {
                                const float v = epilogue.apply(row, global_token, value);
                                if constexpr (std::is_same_v<Output, Q6SingleSegOutput>) {
                                    bound_split.store(row - row_begin, global_token, v);
                                } else {
                                    output.store(row, global_token, v);
                                }
                            }
                        }
                    };
                    store(r0, t0, sum.x);
                    store(r0, t0 + 1, sum.y);
                    store(r0 + 8, t0, sum.z);
                    store(r0 + 8, t0 + 1, sum.w);
                }
            }
        }
    }
}

} // namespace ninfer::ops::sm12x::q6
