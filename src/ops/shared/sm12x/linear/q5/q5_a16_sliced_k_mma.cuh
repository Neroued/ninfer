#pragma once
#include "shared/sm12x/primitives/pipeline.cuh"

#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/linear/q5/q5_schedule.cuh"
#include "shared/sm12x/primitives/mma.cuh"

namespace ninfer::ops::sm12x::q5 {

enum class Q5SlicedSplitMode : int {
    None     = 0,
    Uniform  = 1,
    TailWave = 2,
};

template <int BlockRows>
struct Q5IdentityRows {
    static constexpr int kOutputRowsPerCta = BlockRows;

    __host__ __device__ int output_rows(int rows) const { return rows; }

    __device__ __forceinline__ int weight_row(int row_begin, int local_row) const {
        return row_begin + local_row;
    }
};

// Bit-exact I2F-free BF16 integer unpack for Q5_G64_FP16:
// Flipping the 5th (sign) bit maps q in [-16, 15] to u in [0, 31].
// In BF16, 0x4300 | u == 128.0 + u exactly; subtracting 0x4310 (144.0) via native
// sub.rn.bf16x2 produces exact bf16x2(q0, q1) with zero I2F/F2FP ALU stalls.
__device__ __forceinline__ unsigned q5_sliced_k_integer_pair(std::uint8_t code, std::uint8_t high,
                                                             int pair) {
    const unsigned nh  = (static_cast<unsigned>(high) ^ 0xffu) >> (pair * 2);
    const unsigned u0  = (static_cast<unsigned>(code) & 0x0fu) | ((nh & 1u) << 4);
    const unsigned u1  = (static_cast<unsigned>(code) >> 4) | ((nh & 2u) << 3);
    const unsigned raw = 0x43004300u | u0 | (u1 << 16);
    unsigned out;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x43104310u));
    return out;
}

__device__ __forceinline__ int q5_sliced_k_swizzle(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

template <class Schedule, bool Full, bool FullTokens, class Output, class Epilogue, class RowPolicy,
          Q5SlicedSplitMode SplitMode = Q5SlicedSplitMode::None>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q5_a16_sliced_k_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    const __grid_constant__ Output output, Epilogue epilogue, int rows, int k, int tokens,
    int padded_k, int token_begin, RowPolicy row_policy, RuntimeTileSchedule sched,
    float* __restrict__ split_partials = nullptr, int total_tokens = 0) {
    constexpr int R     = Schedule::kBlockRows;
    constexpr int T     = Schedule::kBlockTokens;
    constexpr int T_cap = Schedule::kTokenCapacity;
    constexpr int W     = Schedule::kKWarps;
    constexpr int S     = Schedule::kStages;
    constexpr int MT    = Schedule::kMmaRows;
    constexpr int NT    = Schedule::kMmaTokens;

    const TileWork tw = decode_tile_work(sched, static_cast<std::int32_t>(blockIdx.x));
    if (!tw.valid) { return; }

    union SharedStorage {
        struct {
            alignas(16) std::uint8_t codes[S][R][W][32];
            alignas(16) std::uint8_t high[S][R][W][8];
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
    const int row_begin  = tw.tile_m * RowPolicy::kOutputRowsPerCta;
    const int token0     = tw.tile_n * T_cap;
    const int logical_k  = Schedule::kStaticK ? Schedule::kStaticK : k;
    const int groups     = (logical_k + 63) / 64;
    const int row_groups = (Schedule::kStaticK ? Schedule::kStaticK : padded_k) / 64;
    const int tile_begin = tw.k_tile_begin;
    const int tile_end   = tw.k_tile_end;

    const auto stage_inputs = [&](int slot, int tile) {
        const int first_group = tile * W;
        for (int item = tid; item < R * W * 2; item += Schedule::kThreads) {
            const int half   = item & 1;
            const int group  = (item >> 1) % W;
            const int row    = item / (W * 2);
            const bool valid = Full || (row_policy.weight_row(row_begin, row) < rows &&
                                        first_group + group < groups);
            const std::int64_t index =
                valid ? std::int64_t(row_policy.weight_row(row_begin, row)) * row_groups +
                            first_group + group
                      : 0;
            common::cp_async_zfill<16, Schedule::kWeightCache>(
                &shared.staging.codes[slot][row][group][half * 16], codes + index * 32 + half * 16,
                valid ? 16 : 0);
        }
        for (int item = tid; item < R * (W / 2); item += Schedule::kThreads) {
            const int row    = item / (W / 2);
            const int pair   = (item % (W / 2)) * 2;
            const bool valid = Full || (row_policy.weight_row(row_begin, row) < rows &&
                                        first_group + pair < groups);
            const auto index =
                valid ? std::int64_t(row_policy.weight_row(row_begin, row)) * row_groups +
                            first_group + pair
                      : 0;
            common::cp_async_zfill<16, Schedule::kWeightCache>(
                &shared.staging.high[slot][row][pair][0], high + index * 8, valid ? 16 : 0);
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
                const int row  = item / (W / 2);
                const int pair = (item % (W / 2)) * 2;
                const bool valid =
                    row_policy.weight_row(row_begin, row) < rows && first_group + pair < groups;
                const std::int64_t index =
                    valid ? std::int64_t(row_policy.weight_row(row_begin, row)) * row_groups +
                                first_group + pair
                          : 0;
                common::cp_async_zfill<4>(&shared.staging.scales[slot][row][pair],
                                          scales + index * 2, valid ? 4 : 0);
            }
        }
        for (int item = lane; item < T_cap * 8; item += 32) {
            const int token  = item / 8;
            const int k8     = (item % 8) * 8;
            const bool valid = (FullTokens || token0 + token < tokens) &&
                               (Full || (first_group + warp) * 64 + k8 + 8 <= logical_k);
            const std::int64_t index =
                valid ? std::int64_t(token0 + token) * logical_k + (first_group + warp) * 64 + k8
                      : 0;
            common::cp_async_zfill<16, Schedule::kActivationCache>(
                &shared.staging.x[slot][warp][token][q5_sliced_k_swizzle(token, k8)], x + index,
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
    constexpr int kUnroll =
        (SplitMode == Q5SlicedSplitMode::None && Schedule::kStaticK)
            ? (Schedule::kStaticK / 64 + W - 1) / W
            : 1;
#pragma unroll kUnroll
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
                    return q5_sliced_k_integer_pair(shared.staging.codes[slot][row][warp][byte],
                                                    shared.staging.high[slot][row][warp][byte / 4],
                                                    byte % 4);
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
                            &shared.staging.x[slot][warp][br][q5_sliced_k_swizzle(br, bk)]));
                    common::mma_bf16(group_acc[mi][ni][0], group_acc[mi][ni][1],
                                     group_acc[mi][ni][2], group_acc[mi][ni][3], a0, a1, a2, a3, b0,
                                     b1);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const bool valid_group = Full || tile * W + warp < groups;
            const float top        = !valid_group ? 0.0f
                                                  : __half2float(__ushort_as_half(
                                                 shared.staging.scales[slot][mi * 16 + gid][warp]));
            const float bottom     = !valid_group
                                         ? 0.0f
                                         : __half2float(__ushort_as_half(
                                           shared.staging.scales[slot][mi * 16 + gid + 8][warp]));
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                acc[mi][ni][0] = fmaf(group_acc[mi][ni][0], top, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(group_acc[mi][ni][1], top, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(group_acc[mi][ni][2], bottom, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(group_acc[mi][ni][3], bottom, acc[mi][ni][3]);
            }
        }
        if (tile + S < tile_end) {
            // Only a reused stage needs a barrier here. The final reduction
            // barrier covers the drained stages without an extra CTA stall.
            __syncthreads();
            stage_inputs(slot, tile + S);
        } else if constexpr (S > 1) {
            common::cp_commit();
        }
    }
    common::cp_wait<0>();
    __syncthreads();
    constexpr bool kPairwise = Schedule::kReduction == Q5SlicedKReduction::Pairwise;
    if (!kPairwise || (warp & 1) != 0) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                common::store_vec(
                    shared.partial[warp][mi][ni][lane],
                    make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]));
            }
        }
    }
    __syncthreads();
    if constexpr (kPairwise) {
        if ((warp & 1) == 0) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const float4 partner =
                        common::load_vec<float4>(shared.partial[warp + 1][mi][ni][lane]);
                    acc[mi][ni][0] += partner.x;
                    acc[mi][ni][1] += partner.y;
                    acc[mi][ni][2] += partner.z;
                    acc[mi][ni][3] += partner.w;
                    if (warp != 0)
                        common::store_vec(shared.partial[warp][mi][ni][lane],
                                          make_float4(acc[mi][ni][0], acc[mi][ni][1],
                                                      acc[mi][ni][2], acc[mi][ni][3]));
                }
            }
        }
        __syncthreads();
    }
    if (warp == 0) {
        constexpr bool kRowPaired = []() constexpr {
            if constexpr (requires { RowPolicy::kPaired; }) return RowPolicy::kPaired;
            else return false;
        }();
        auto out_tile = [&]() {
            if constexpr (SplitMode == Q5SlicedSplitMode::Uniform || kRowPaired) {
                return output;
            } else {
                return bind_q5_shifted_output(output, row_begin);
            }
        }();
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                float4 sum;
                if constexpr (kPairwise)
                    sum =
                        make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                else
                    sum = common::load_vec<float4>(shared.partial[0][mi][ni][lane]);
#pragma unroll
                for (int part = kPairwise ? 2 : 1; part < W; part += kPairwise ? 2 : 1) {
                    const float4 value =
                        common::load_vec<float4>(shared.partial[part][mi][ni][lane]);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                const int lr0       = mi * (kRowPaired ? 8 : 16) + gid;
                const int r0        = row_begin + lr0;
                const int lt0       = ni * 8 + 2 * lid;
                const int t0        = token0 + lt0;
                const int token_end = token_begin + min(tokens, token0 + T_cap);
                if constexpr (SplitMode == Q5SlicedSplitMode::Uniform) {
                    const std::int64_t split_base =
                        static_cast<std::int64_t>(tw.partial_slot) *
                        static_cast<std::int64_t>(rows) * total_tokens;
                    const auto store_part = [&](int row, int token, float value) {
                        if (token - token0 < T_cap && (Full || row < rows) &&
                            (FullTokens || token < tokens)) {
                            split_partials[split_base +
                                           static_cast<std::int64_t>(token_begin + token) * rows +
                                           row] = value;
                        }
                    };
                    store_part(r0, t0, sum.x);
                    store_part(r0, t0 + 1, sum.y);
                    store_part(r0 + 8, t0, sum.z);
                    store_part(r0 + 8, t0 + 1, sum.w);
                } else if constexpr (SplitMode == Q5SlicedSplitMode::TailWave) {
                    if (tw.is_split_partial) {
                        const std::int64_t slot_base =
                            static_cast<std::int64_t>(tw.partial_slot) *
                            static_cast<std::int64_t>(R) * T_cap;
                        if (lt0 < T_cap) {
                            split_partials[slot_base + lt0 * R + lr0]       = sum.x;
                            split_partials[slot_base + lt0 * R + (lr0 + 8)] = sum.z;
                        }
                        if (lt0 + 1 < T_cap) {
                            split_partials[slot_base + (lt0 + 1) * R + lr0]       = sum.y;
                            split_partials[slot_base + (lt0 + 1) * R + (lr0 + 8)] = sum.w;
                        }
                    } else {
                        const auto store = [&](int row, int token, float value) {
                            if (token - token0 < T_cap && (Full || row < rows) &&
                                (FullTokens || token < tokens)) {
                                const int global_token = token_begin + token;
                                out_tile.store(row, global_token,
                                               epilogue.apply(row, global_token, value));
                            }
                        };
                        store(r0, t0, sum.x);
                        store(r0, t0 + 1, sum.y);
                        store(r0 + 8, t0, sum.z);
                        store(r0 + 8, t0 + 1, sum.w);
                    }
                } else if constexpr (requires {
                                         epilogue.store_fragment(output, r0, token_begin + t0, sum,
                                                                 rows, token_end);
                                     }) {
                    epilogue.store_fragment(output, r0, token_begin + t0, sum, rows, token_end);
                } else {
                    const auto store = [&](int row, int token, float value) {
                        if (token - token0 < T_cap && (Full || row < rows) &&
                            (FullTokens || token < tokens)) {
                            const int global_token = token_begin + token;
                            out_tile.store(row, global_token,
                                           epilogue.apply(row, global_token, value));
                        }
                    };
                    store(r0, t0, sum.x);
                    store(r0, t0 + 1, sum.y);
                    store(r0 + 8, t0, sum.z);
                    store(r0 + 8, t0 + 1, sum.w);
                }
            }
        }
        if (lane == 0) {
            if constexpr (SplitMode == Q5SlicedSplitMode::Uniform) {
                pdl::trigger_dependents();
            } else if constexpr (SplitMode == Q5SlicedSplitMode::TailWave) {
                if (tw.is_split_partial) { pdl::trigger_dependents(); }
            }
        }
    }
}

} // namespace ninfer::ops::sm12x::q5
